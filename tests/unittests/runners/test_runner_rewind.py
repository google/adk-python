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

"""Tests for runner.rewind_async."""

import logging
from typing import Any

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.run_config import RunConfig
from google.adk.artifacts.base_artifact_service import ensure_part
from google.adk.artifacts.in_memory_artifact_service import InMemoryArtifactService
from google.adk.events.event import Event
from google.adk.events.event import EventActions
from google.adk.runners import Runner
from google.adk.sessions.base_session_service import GetSessionConfig
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.sessions.session import Session
from google.genai import types
import pytest


class _NoFileDataArtifactService(InMemoryArtifactService):
  """Artifact service that rejects file_data parts, like GCS/File services."""

  async def save_artifact(
      self,
      *,
      app_name: str,
      user_id: str,
      filename: str,
      artifact: types.Part | dict[str, Any],
      session_id: str | None = None,
      custom_metadata: dict[str, Any] | None = None,
  ) -> int:
    artifact = ensure_part(artifact)
    if artifact.file_data:
      raise NotImplementedError(
          "Saving artifact with file_data is not supported."
      )
    return await super().save_artifact(
        app_name=app_name,
        user_id=user_id,
        filename=filename,
        artifact=artifact,
        session_id=session_id,
        custom_metadata=custom_metadata,
    )


class TestRunnerRewind:
  """Tests for runner.rewind_async."""

  runner: Runner

  def setup_method(self):
    """Set up test fixtures."""
    root_agent = BaseAgent(name="test_agent")
    session_service = InMemorySessionService()
    artifact_service = InMemoryArtifactService()
    self.runner = Runner(
        app_name="test_app",
        agent=root_agent,
        session_service=session_service,
        artifact_service=artifact_service,
    )

  @pytest.mark.asyncio
  @pytest.mark.parametrize("initial_text", ["f1v0", ""])
  async def test_rewind_async_with_state_and_artifacts(self, initial_text):
    """Tests rewind_async rewinds state and artifacts."""
    runner = self.runner
    user_id = "test_user"
    session_id = "test_session"

    # 1. Setup session and initial artifacts
    session = await runner.session_service.create_session(
        app_name=runner.app_name, user_id=user_id, session_id=session_id
    )

    # invocation1
    await runner.artifact_service.save_artifact(
        app_name=runner.app_name,
        user_id=user_id,
        session_id=session_id,
        filename="f1",
        artifact=types.Part.from_text(text=initial_text),
    )
    event1 = Event(
        invocation_id="invocation1",
        author="agent",
        content=types.Content(parts=[types.Part.from_text(text="event1")]),
        actions=EventActions(
            state_delta={"k1": "v1"}, artifact_delta={"f1": 0}
        ),
    )
    await runner.session_service.append_event(session=session, event=event1)

    # invocation2
    await runner.artifact_service.save_artifact(
        app_name=runner.app_name,
        user_id=user_id,
        session_id=session_id,
        filename="f1",
        artifact=types.Part.from_text(text="f1v1"),
    )
    await runner.artifact_service.save_artifact(
        app_name=runner.app_name,
        user_id=user_id,
        session_id=session_id,
        filename="f2",
        artifact=types.Part.from_text(text="f2v0"),
    )
    event2 = Event(
        invocation_id="invocation2",
        author="agent",
        content=types.Content(parts=[types.Part.from_text(text="event2")]),
        actions=EventActions(
            state_delta={"k1": "v2", "k2": "v2"},
            artifact_delta={"f1": 1, "f2": 0},
        ),
    )
    await runner.session_service.append_event(session=session, event=event2)

    # invocation3
    event3 = Event(
        invocation_id="invocation3",
        author="agent",
        content=types.Content(parts=[types.Part.from_text(text="event3")]),
        actions=EventActions(state_delta={"k2": "v3"}),
    )
    await runner.session_service.append_event(session=session, event=event3)

    session = await runner.session_service.get_session(
        app_name=runner.app_name, user_id=user_id, session_id=session_id
    )
    assert session.state == {"k1": "v2", "k2": "v3"}
    assert await runner.artifact_service.load_artifact(
        app_name=runner.app_name,
        user_id=user_id,
        session_id=session_id,
        filename="f1",
    ) == types.Part.from_text(text="f1v1")
    assert await runner.artifact_service.load_artifact(
        app_name=runner.app_name,
        user_id=user_id,
        session_id=session_id,
        filename="f2",
    ) == types.Part.from_text(text="f2v0")

    # 2. Rewind before invocation2
    await runner.rewind_async(
        user_id=user_id,
        session_id=session_id,
        rewind_before_invocation_id="invocation2",
    )

    # 3. Verify state and artifacts are rewound
    session = await runner.session_service.get_session(
        app_name=runner.app_name, user_id=user_id, session_id=session_id
    )
    # After rewind before invocation2, only event1 state delta should apply.
    assert session.state["k1"] == "v1"
    assert not session.state["k2"]
    # f1 should be rewound to v0
    assert await runner.artifact_service.load_artifact(
        app_name=runner.app_name,
        user_id=user_id,
        session_id=session_id,
        filename="f1",
    ) == types.Part.from_text(text=initial_text)
    # f2 should not exist
    assert (
        await runner.artifact_service.load_artifact(
            app_name=runner.app_name,
            user_id=user_id,
            session_id=session_id,
            filename="f2",
        )
        is None
    )

  @pytest.mark.asyncio
  async def test_rewind_async_not_first_invocation(self):
    """Tests rewind_async rewinds state and artifacts to invocation2."""
    runner = self.runner
    user_id = "test_user"
    session_id = "test_session"

    # 1. Setup session and initial artifacts
    session = await runner.session_service.create_session(
        app_name=runner.app_name, user_id=user_id, session_id=session_id
    )
    # invocation1
    await runner.artifact_service.save_artifact(
        app_name=runner.app_name,
        user_id=user_id,
        session_id=session_id,
        filename="f1",
        artifact=types.Part.from_text(text="f1v0"),
    )
    event1 = Event(
        invocation_id="invocation1",
        author="agent",
        content=types.Content(parts=[types.Part.from_text(text="event1")]),
        actions=EventActions(
            state_delta={"k1": "v1"}, artifact_delta={"f1": 0}
        ),
    )
    await runner.session_service.append_event(session=session, event=event1)

    # invocation2
    await runner.artifact_service.save_artifact(
        app_name=runner.app_name,
        user_id=user_id,
        session_id=session_id,
        filename="f1",
        artifact=types.Part.from_text(text="f1v1"),
    )
    await runner.artifact_service.save_artifact(
        app_name=runner.app_name,
        user_id=user_id,
        session_id=session_id,
        filename="f2",
        artifact=types.Part.from_text(text="f2v0"),
    )
    event2 = Event(
        invocation_id="invocation2",
        author="agent",
        content=types.Content(parts=[types.Part.from_text(text="event2")]),
        actions=EventActions(
            state_delta={"k1": "v2", "k2": "v2"},
            artifact_delta={"f1": 1, "f2": 0},
        ),
    )
    await runner.session_service.append_event(session=session, event=event2)

    # invocation3
    event3 = Event(
        invocation_id="invocation3",
        author="agent",
        content=types.Content(parts=[types.Part.from_text(text="event3")]),
        actions=EventActions(state_delta={"k2": "v3"}),
    )
    await runner.session_service.append_event(session=session, event=event3)

    # 2. Rewind before invocation3
    await runner.rewind_async(
        user_id=user_id,
        session_id=session_id,
        rewind_before_invocation_id="invocation3",
    )

    # 3. Verify state and artifacts are rewound
    session = await runner.session_service.get_session(
        app_name=runner.app_name, user_id=user_id, session_id=session_id
    )
    # After rewind before invocation3, event1 and event2 state deltas should apply.
    assert session.state == {"k1": "v2", "k2": "v2"}
    # f1 should be v1
    assert await runner.artifact_service.load_artifact(
        app_name=runner.app_name,
        user_id=user_id,
        session_id=session_id,
        filename="f1",
    ) == types.Part.from_text(text="f1v1")
    # f2 should be v0
    assert await runner.artifact_service.load_artifact(
        app_name=runner.app_name,
        user_id=user_id,
        session_id=session_id,
        filename="f2",
    ) == types.Part.from_text(text="f2v0")

  async def test_rewind_async_preserves_artifact_custom_metadata(self):
    """The version a rewind restores keeps the rewind-point custom metadata.

    Setup: invocation1 saves route.csv with unit=km; invocation2 overwrites
      it with unit=mi.
    Act: rewind before invocation2.
    Assert: the new current version has the invocation1 data and unit=km.
    """
    runner = self.runner
    user_id = "test_user"
    session_id = "test_session"
    session = await runner.session_service.create_session(
        app_name=runner.app_name, user_id=user_id, session_id=session_id
    )
    for invocation_id, text, unit in (
        ("invocation1", "Riverside,5", "km"),
        ("invocation2", "Lakeside,8", "mi"),
    ):
      version = await runner.artifact_service.save_artifact(
          app_name=runner.app_name,
          user_id=user_id,
          session_id=session_id,
          filename="route.csv",
          artifact=types.Part.from_text(text=text),
          custom_metadata={"unit": unit},
      )
      await runner.session_service.append_event(
          session=session,
          event=Event(
              invocation_id=invocation_id,
              author="agent",
              actions=EventActions(artifact_delta={"route.csv": version}),
          ),
      )

    await runner.rewind_async(
        user_id=user_id,
        session_id=session_id,
        rewind_before_invocation_id="invocation2",
    )

    restored = await runner.artifact_service.get_artifact_version(
        app_name=runner.app_name,
        user_id=user_id,
        session_id=session_id,
        filename="route.csv",
    )
    assert restored is not None
    assert restored.version == 2
    assert restored.custom_metadata == {"unit": "km"}
    assert await runner.artifact_service.load_artifact(
        app_name=runner.app_name,
        user_id=user_id,
        session_id=session_id,
        filename="route.csv",
    ) == types.Part.from_text(text="Riverside,5")

  @pytest.mark.asyncio
  async def test_rewind_async_preserves_initial_session_state(self) -> None:
    """Rewind keeps state passed to create_session and undoes later events.

    Setup: session created with initial state; invocation1 sets k1 and
      invocation2 sets k2.
    Act: rewind before invocation2.
    Assert: initial state and k1 are kept, k2 is cleared.
    """
    runner = self.runner
    user_id = "test_user"
    session_id = "test_session"
    session = await runner.session_service.create_session(
        app_name=runner.app_name,
        user_id=user_id,
        session_id=session_id,
        state={"tenant_id": "t1", "user_pref": "dark"},
    )
    for invocation_id, state_delta in (
        ("invocation1", {"k1": "v1"}),
        ("invocation2", {"k2": "v2"}),
    ):
      await runner.session_service.append_event(
          session=session,
          event=Event(
              invocation_id=invocation_id,
              author="agent",
              actions=EventActions(state_delta=state_delta),
          ),
      )

    await runner.rewind_async(
        user_id=user_id,
        session_id=session_id,
        rewind_before_invocation_id="invocation2",
    )

    rewound_session = await runner.session_service.get_session(
        app_name=runner.app_name, user_id=user_id, session_id=session_id
    )
    assert rewound_session is not None
    assert rewound_session.state == {
        "tenant_id": "t1",
        "user_pref": "dark",
        "k1": "v1",
        "k2": None,
    }

  @pytest.mark.asyncio
  async def test_rewind_async_before_first_invocation_preserves_initial_state(
      self,
  ) -> None:
    """Rewinding before the first invocation keeps create_session state."""
    runner = self.runner
    user_id = "test_user"
    session_id = "test_session"
    session = await runner.session_service.create_session(
        app_name=runner.app_name,
        user_id=user_id,
        session_id=session_id,
        state={"config_key": "config_val"},
    )
    await runner.session_service.append_event(
        session=session,
        event=Event(
            invocation_id="invocation1",
            author="agent",
            actions=EventActions(state_delta={"k1": "v1"}),
        ),
    )

    await runner.rewind_async(
        user_id=user_id,
        session_id=session_id,
        rewind_before_invocation_id="invocation1",
    )

    rewound_session = await runner.session_service.get_session(
        app_name=runner.app_name, user_id=user_id, session_id=session_id
    )
    assert rewound_session is not None
    assert rewound_session.state == {"config_key": "config_val", "k1": None}

  @pytest.mark.asyncio
  async def test_rewind_async_ignores_get_session_config(self):
    """Rewind computes deltas from the full history, not recent events."""
    runner = self.runner
    user_id = "test_user"
    session_id = "test_session"

    session = await runner.session_service.create_session(
        app_name=runner.app_name, user_id=user_id, session_id=session_id
    )
    await runner.session_service.append_event(
        session=session,
        event=Event(
            invocation_id="invocation1",
            author="agent",
            actions=EventActions(state_delta={"k1": "v1"}),
        ),
    )
    await runner.session_service.append_event(
        session=session,
        event=Event(
            invocation_id="invocation2",
            author="agent",
            actions=EventActions(state_delta={"k2": "v2"}),
        ),
    )

    # With only the most recent event loaded, invocation1's state_delta
    # would be missing and k1 would be wrongly reverted.
    await runner.rewind_async(
        user_id=user_id,
        session_id=session_id,
        rewind_before_invocation_id="invocation2",
        run_config=RunConfig(
            get_session_config=GetSessionConfig(num_recent_events=1)
        ),
    )

    session = await runner.session_service.get_session(
        app_name=runner.app_name, user_id=user_id, session_id=session_id
    )
    assert session.events[-1].actions.state_delta == {"k2": None}
    assert session.state["k1"] == "v1"

  @pytest.mark.asyncio
  async def test_rewind_async_warns_on_get_session_config(
      self, caplog: pytest.LogCaptureFixture
  ):
    """rewind_async warns that it ignores run_config.get_session_config."""
    runner = self.runner
    session = await runner.session_service.create_session(
        app_name=runner.app_name, user_id="u1", session_id="s1"
    )
    await runner.session_service.append_event(
        session=session, event=Event(invocation_id="inv1", author="user")
    )

    with caplog.at_level(logging.WARNING):
      await runner.rewind_async(
          user_id="u1",
          session_id="s1",
          rewind_before_invocation_id="inv1",
          run_config=RunConfig(
              get_session_config=GetSessionConfig(num_recent_events=1)
          ),
      )

    assert any(
        "ignores run_config.get_session_config" in record.getMessage()
        for record in caplog.records
    )


class TestRunnerRewindNoFileData:
  """Tests that rewind works with artifact services that reject file_data."""

  @pytest.mark.asyncio
  async def test_rewind_uses_load_artifact_not_file_data(self):
    """Rewind must not construct file_data parts for artifact restoration.

    GCS and File artifact services reject file_data parts. The runner
    should use load_artifact to get inline_data instead.
    """
    root_agent = BaseAgent(name="test_agent")
    session_service = InMemorySessionService()
    artifact_service = _NoFileDataArtifactService()
    runner = Runner(
        app_name="test_app",
        agent=root_agent,
        session_service=session_service,
        artifact_service=artifact_service,
    )
    user_id = "test_user"
    session_id = "test_session"

    session = await runner.session_service.create_session(
        app_name=runner.app_name, user_id=user_id, session_id=session_id
    )

    # invocation1: create artifact f1 v0
    await runner.artifact_service.save_artifact(
        app_name=runner.app_name,
        user_id=user_id,
        session_id=session_id,
        filename="f1",
        artifact=types.Part.from_text(text="f1v0"),
    )
    event1 = Event(
        invocation_id="invocation1",
        author="agent",
        content=types.Content(parts=[types.Part.from_text(text="e1")]),
        actions=EventActions(
            state_delta={"k1": "v1"}, artifact_delta={"f1": 0}
        ),
    )
    await runner.session_service.append_event(session=session, event=event1)

    # invocation2: update artifact f1 to v1
    await runner.artifact_service.save_artifact(
        app_name=runner.app_name,
        user_id=user_id,
        session_id=session_id,
        filename="f1",
        artifact=types.Part.from_text(text="f1v1"),
    )
    event2 = Event(
        invocation_id="invocation2",
        author="agent",
        content=types.Content(parts=[types.Part.from_text(text="e2")]),
        actions=EventActions(artifact_delta={"f1": 1}),
    )
    await runner.session_service.append_event(session=session, event=event2)

    session = await runner.session_service.get_session(
        app_name=runner.app_name, user_id=user_id, session_id=session_id
    )

    # Rewind before invocation2 — this would raise NotImplementedError
    # with the old code that constructed file_data parts.
    await runner.rewind_async(
        user_id=user_id,
        session_id=session_id,
        rewind_before_invocation_id="invocation2",
    )

    # f1 should be restored to v0 content
    restored = await runner.artifact_service.load_artifact(
        app_name=runner.app_name,
        user_id=user_id,
        session_id=session_id,
        filename="f1",
    )
    assert restored == types.Part.from_text(text="f1v0")

  async def test_rewind_async_honors_subclass_delta_override(self):
    """Subclass overrides of _compute_state_delta_for_rewind are executed by rewind_async."""

    class CustomRunner(Runner):

      async def _compute_state_delta_for_rewind(
          self, session: Session, rewind_event_index: int
      ) -> dict[str, Any]:
        return {"overridden": True}

    runner = CustomRunner(
        app_name="app",
        agent=BaseAgent(name="test_agent"),
        session_service=InMemorySessionService(),
    )
    user_id = "u1"
    session_id = "s1"
    session = await runner.session_service.create_session(
        app_name=runner.app_name, user_id=user_id, session_id=session_id
    )
    event = Event(invocation_id="inv1", author="user")
    await runner.session_service.append_event(session=session, event=event)

    await runner.rewind_async(
        user_id=user_id,
        session_id=session_id,
        rewind_before_invocation_id="inv1",
    )

    rewound_session = await runner.session_service.get_session(
        app_name=runner.app_name, user_id=user_id, session_id=session_id
    )
    last_event = rewound_session.events[-1]
    assert last_event.actions.state_delta == {"overridden": True}
