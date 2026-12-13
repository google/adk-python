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

from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.memory.in_memory_memory_service import InMemoryMemoryService
from google.adk.sessions.session import Session
from google.genai import types
import pytest


def _event(event_id, word):
  return Event(
      id=event_id,
      invocation_id=event_id,
      author="user",
      content=types.Content(parts=[types.Part(text=word)]),
  )


@pytest.mark.asyncio
async def test_older_snapshot_does_not_replace_newer_memory():
  memory = InMemoryMemoryService()
  old = Session(
      app_name="app", user_id="user", id="session", last_update_time=1,
      events=[_event("first", "orchid")],
  )
  new = old.model_copy(deep=True)
  new.last_update_time = 2
  new.events.append(_event("second", "sapphire"))
  await memory.add_session_to_memory(new)
  await memory.add_session_to_memory(old)
  result = await memory.search_memory(
      app_name="app", user_id="user", query="sapphire"
  )
  assert [entry.id for entry in result.memories] == ["second"]

  # A newer full snapshot with an intentional rewind still replaces history.
  rewound = new.model_copy(deep=True)
  rewound.last_update_time = 3
  rewound.events.append(
      Event(
          invocation_id="rewind",
          author="agent",
          actions=EventActions(rewind_before_invocation_id="second"),
      )
  )
  await memory.add_session_to_memory(rewound)
  await memory.add_session_to_memory(new)
  result = await memory.search_memory(
      app_name="app", user_id="user", query="sapphire"
  )
  assert not result.memories
