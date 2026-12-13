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

import sqlite3

import aiosqlite
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.sessions.sqlite_session_service import SqliteSessionService
import pytest


@pytest.mark.asyncio
async def test_get_session_reads_one_snapshot(tmp_path, monkeypatch):
  """A committed WAL write cannot mix two revisions in a session read."""
  db_path = str(tmp_path / "sessions.db")
  with sqlite3.connect(db_path) as conn:
    conn.execute("PRAGMA journal_mode=WAL")
  reader = SqliteSessionService(db_path)
  writer = SqliteSessionService(db_path)
  session = await reader.create_session(
      app_name="app", user_id="user", state={"step": 1}
  )
  key = dict(app_name="app", user_id="user", session_id=session.id)
  fresh = await writer.get_session(**key)
  assert fresh is not None
  original = aiosqlite.Connection.execute_fetchall
  wrote = False

  async def interleave(connection, sql, parameters=None):
    nonlocal wrote
    if not wrote and "SELECT event_data FROM events" in sql:
      wrote = True
      await writer.append_event(
          fresh,
          Event(
              invocation_id="update",
              author="agent",
              actions=EventActions(state_delta={"step": 2}),
          ),
      )
    return await original(connection, sql, parameters)

  monkeypatch.setattr(aiosqlite.Connection, "execute_fetchall", interleave)
  snapshot = await reader.get_session(**key)
  assert wrote
  assert snapshot is not None
  assert snapshot.state["step"] == 1
  assert snapshot.events == []
  assert snapshot.last_update_time == session.last_update_time
  latest = await reader.get_session(**key)
  assert latest is not None
  assert latest.state["step"] == 2
  assert len(latest.events) == 1
