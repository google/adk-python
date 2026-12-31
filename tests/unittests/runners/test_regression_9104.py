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

"""Regression test for listing artifacts after Runner.rewind_async."""

from google.adk.agents.base_agent import BaseAgent
from google.adk.artifacts.in_memory_artifact_service import InMemoryArtifactService
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.genai import types


async def test_list_artifact_keys_omits_artifacts_removed_by_rewind():
  runner = Runner(
      app_name="app",
      agent=BaseAgent(name="agent"),
      session_service=InMemorySessionService(),
      artifact_service=InMemoryArtifactService(),
  )
  user_id = "u"
  session_id = "s"
  session = await runner.session_service.create_session(
      app_name="app", user_id=user_id, session_id=session_id
  )

  await runner.artifact_service.save_artifact(
      app_name="app",
      user_id=user_id,
      session_id=session_id,
      filename="old.txt",
      artifact=types.Part(text="old content"),
  )
  await runner.session_service.append_event(
      session=session,
      event=Event(
          invocation_id="invocation1",
          author="agent",
          actions=EventActions(artifact_delta={"old.txt": 0}),
      ),
  )

  await runner.artifact_service.save_artifact(
      app_name="app",
      user_id=user_id,
      session_id=session_id,
      filename="new.txt",
      artifact=types.Part(text="new content"),
  )
  await runner.session_service.append_event(
      session=session,
      event=Event(
          invocation_id="invocation2",
          author="agent",
          actions=EventActions(artifact_delta={"new.txt": 0}),
      ),
  )

  await runner.rewind_async(
      user_id=user_id,
      session_id=session_id,
      rewind_before_invocation_id="invocation2",
  )

  listed = await runner.artifact_service.list_artifact_keys(
      app_name="app", user_id=user_id, session_id=session_id
  )
  assert listed == ["old.txt"]
  assert (
      await runner.artifact_service.load_artifact(
          app_name="app",
          user_id=user_id,
          session_id=session_id,
          filename="new.txt",
      )
      is None
  )
  old = await runner.artifact_service.load_artifact(
      app_name="app", user_id=user_id, session_id=session_id, filename="old.txt"
  )
  assert old is not None and old.text == "old content"
