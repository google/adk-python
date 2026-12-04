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
"""Runs the self-healing SQL analyst sample from the command line.

Usage:
    export GOOGLE_API_KEY=...   # or set up Vertex AI credentials
    python -m contributing.samples.self_healing_sql_agent.main \
        "Who are the top 2 earners in Engineering?"
"""

from __future__ import annotations

import asyncio
import sys

from google.adk.runners import InMemoryRunner
from google.genai import types

from . import agent

APP_NAME = "self_healing_sql_agent"
USER_ID = "sample_user"

DEFAULT_QUESTION = "Who are the top 2 earners in Engineering?"


async def main(question: str) -> None:
  runner = InMemoryRunner(agent=agent.root_agent, app_name=APP_NAME)
  session = await runner.session_service.create_session(
      app_name=APP_NAME, user_id=USER_ID
  )

  content = types.Content(role="user", parts=[types.Part(text=question)])
  print(f"Question: {question}\n")

  async for event in runner.run_async(
      user_id=USER_ID, session_id=session.id, new_message=content
  ):
    if event.content and event.content.parts:
      for part in event.content.parts:
        if part.text:
          print(f"[{event.author}] {part.text}")


if __name__ == "__main__":
  user_question = " ".join(sys.argv[1:]) or DEFAULT_QUESTION
  asyncio.run(main(user_question))
