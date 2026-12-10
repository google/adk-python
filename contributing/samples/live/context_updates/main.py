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

"""Changes the instruction and tools of a live session from the application."""

import asyncio

import agent
from dotenv import load_dotenv
from google.adk.agents.run_config import RunConfig
from google.adk.live import LiveRequest
from google.adk.live import LiveRequestQueue
from google.adk.runners import InMemoryRunner
from google.genai import types

load_dotenv(override=True)

APP_NAME = 'context_updates'
USER_ID = 'user'


def text(message: str) -> types.Content:
  return types.Content(role='user', parts=[types.Part.from_text(text=message)])


async def main():
  runner = InMemoryRunner(agent=agent.root_agent, app_name=APP_NAME)
  session = await runner.session_service.create_session(
      app_name=APP_NAME, user_id=USER_ID
  )
  queue = LiveRequestQueue()
  replies = asyncio.Queue()

  async def receive():
    words = []
    async for event in runner.run_live(
        user_id=USER_ID,
        session_id=session.id,
        live_request_queue=queue,
        run_config=RunConfig(response_modalities=['AUDIO']),
    ):
      for call in event.get_function_calls():
        print(f'  [tool call] {call.name}')
      transcription = event.output_transcription
      if transcription and transcription.text and not event.partial:
        words.append(transcription.text)
      if event.turn_complete and words:
        await replies.put(' '.join(words))
        words.clear()

  async def say(message: str, state_delta: dict | None = None):
    print(f'User: {message}')
    queue.send(LiveRequest(content=text(message), state_delta=state_delta))
    print(f'Agent: {await asyncio.wait_for(replies.get(), 60)}')

  async def converse():
    print('\n# The application changes the instruction with state_delta.')
    await say('What can you help me with?', state_delta={'language': 'French'})

    print('\n# The application changes the tools with state_delta.')
    queue.send(LiveRequest(state_delta={'verified': True}))
    await say("What's my balance?")

    print('\n# Data outside session state changes the instruction and tools.')
    agent.BANKERS_AVAILABLE = True
    await say('Can I talk to a banker?')

    queue.close()

  async with asyncio.TaskGroup() as tasks:
    tasks.create_task(receive())
    tasks.create_task(converse())


if __name__ == '__main__':
  asyncio.run(main())
