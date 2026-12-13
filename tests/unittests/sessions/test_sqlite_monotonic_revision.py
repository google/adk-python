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

from google.adk.errors._stale_session_error import StaleSessionError
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.sessions.sqlite_session_service import SqliteSessionService
import pytest


@pytest.mark.asyncio
@pytest.mark.parametrize("offset", [-1.0, 0.0])
async def test_session_revision_advances_for_delayed_or_equal_event(
    tmp_path, offset
):
  service = SqliteSessionService(str(tmp_path / "sessions.db"))
  session = await service.create_session(app_name="app", user_id="user")
  stale = session.model_copy(deep=True)
  initial_revision = session.last_update_time
  event = Event(
      invocation_id="first",
      author="agent",
      timestamp=initial_revision + offset,
      actions=EventActions(state_delta={"step": 1}),
  )
  await service.append_event(session, event)
  assert session.last_update_time > initial_revision
  loaded = await service.get_session(
      app_name="app", user_id="user", session_id=session.id
  )
  assert loaded is not None
  assert loaded.last_update_time == session.last_update_time
  assert loaded.events[0].timestamp == event.timestamp

  with pytest.raises(StaleSessionError):
    await service.append_event(
        stale,
        Event(
            invocation_id="stale",
            author="agent",
            actions=EventActions(state_delta={"step": 2}),
        ),
    )
  latest = await service.get_session(
      app_name="app", user_id="user", session_id=session.id
  )
  assert latest is not None
  assert latest.state["step"] == 1
  assert len(latest.events) == 1
