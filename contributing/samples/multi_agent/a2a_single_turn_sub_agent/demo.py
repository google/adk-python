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

"""Uses a RemoteA2aAgent as a ``single_turn`` sub-agent.

Starts a real A2A server on localhost (an ADK agent served with ``to_a2a``)
and attaches a ``RemoteA2aAgent(mode='single_turn')`` to a parent through
``sub_agents``. The framework exposes it to the parent as a tool. Runs offline
with scripted models. It prints what the remote server received (only the
tool-call argument, not the parent's conversation) and the tool result.

  python contributing/samples/multi_agent/a2a_single_turn_sub_agent/demo.py
"""

import asyncio, socket, threading, time
import uvicorn
from google.adk.a2a.utils.agent_to_a2a import to_a2a
from google.adk.agents.llm_agent import LlmAgent
from google.adk.agents.remote_a2a_agent import RemoteA2aAgent
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.genai import types


class Scripted(BaseLlm):
  model: str = 's'
  responses: list[types.Part]
  index: int = 0
  seen: list = []

  async def generate_content_async(self, req, stream=False):
    self.seen.append(
        ' | '.join(
            f'{c.role}:' + ''.join(p.text or '' for p in c.parts or [])
            for c in req.contents
        )
    )
    p = self.responses[self.index]
    self.index += 1
    yield LlmResponse(content=types.Content(role='model', parts=[p]))


s = socket.socket()
s.bind(('127.0.0.1', 0))
port = s.getsockname()[1]
s.close()
remote_model = Scripted(
    responses=[types.Part(text='remote answer: 42')], seen=[]
)
remote_impl = LlmAgent(
    name='remote_researcher',
    description='Remote researcher.',
    model=remote_model,
)
app = to_a2a(remote_impl, host='127.0.0.1', port=port)
threading.Thread(
    target=uvicorn.Server(
        uvicorn.Config(app, host='127.0.0.1', port=port, log_level='error')
    ).run,
    daemon=True,
).start()
time.sleep(2)


async def main():
  remote = RemoteA2aAgent(
      name='remote_researcher',
      description='Remote researcher.',
      mode='single_turn',
      agent_card=f'http://127.0.0.1:{port}/.well-known/agent-card.json',
  )
  parent_model = Scripted(
      responses=[
          types.Part.from_function_call(
              name='remote_researcher', args={'request': 'look it up'}
          ),
          types.Part(text='remote said: 42'),
      ],
      seen=[],
  )
  parent = LlmAgent(name='parent', model=parent_model, sub_agents=[remote])
  print('parent tools:', [getattr(t, 'name', t) for t in parent.tools])
  r = InMemoryRunner(agent=parent)
  sess = await r.session_service.create_session(
      app_name=r.app_name, user_id='u'
  )
  async for e in r.run_async(
      user_id='u',
      session_id=sess.id,
      new_message=types.Content(
          role='user', parts=[types.Part(text='please research X')]
      ),
  ):
    for p in (e.content.parts if e.content else []) or []:
      if p.function_response:
        print('tool result:', p.function_response.response)
      elif p.text and e.author == 'parent':
        print('parent says:', p.text)
  print('remote server received:', remote_model.seen)


asyncio.run(main())
