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

import asyncio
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


def _service(tmp_path, journal_mode: str) -> SqliteSessionService:
  if journal_mode == "memory":
    return SqliteSessionService(":memory:")
  db_path = str(tmp_path / "sessions.db")
  if journal_mode == "wal":
    with sqlite3.connect(db_path) as conn:
      conn.execute("PRAGMA journal_mode=WAL")
  return SqliteSessionService(db_path)


@pytest.mark.asyncio
@pytest.mark.parametrize("journal_mode", ["default", "wal", "memory"])
async def test_concurrent_reads_never_mix_revisions(tmp_path, journal_mode):
  """Reader tasks racing a writer task always see one revision."""
  service = _service(tmp_path, journal_mode)
  session = await service.create_session(
      app_name="app",
      user_id="user",
      state={"step": 0, "app:step": 0, "user:step": 0},
  )
  key = dict(app_name="app", user_id="user", session_id=session.id)
  writes = 40
  done = False
  reads = {"get": 0, "list": 0}
  mixed: list[str] = []

  async def write():
    nonlocal done
    fresh = await service.get_session(**key)
    for step in range(1, writes + 1):
      await service.append_event(
          fresh,
          Event(
              invocation_id=f"update-{step}",
              author="agent",
              actions=EventActions(
                  state_delta={
                      "step": step,
                      "app:step": step,
                      "user:step": step,
                  }
              ),
          ),
      )
      await asyncio.sleep(0)
    done = True

  async def read_session():
    while not done:
      loaded = await service.get_session(**key)
      reads["get"] += 1
      state = loaded.state
      if not (
          state["step"]
          == state["app:step"]
          == state["user:step"]
          == len(loaded.events)
      ):
        mixed.append(f"get_session: {state}, {len(loaded.events)} events")

  async def read_list():
    while not done:
      response = await service.list_sessions(app_name="app", user_id="user")
      reads["list"] += 1
      state = response.sessions[0].state
      if not state["step"] == state["app:step"] == state["user:step"]:
        mixed.append(f"list_sessions: {state}")

  await asyncio.wait_for(
      asyncio.gather(
          write(), read_session(), read_session(), read_list(), read_list()
      ),
      timeout=60,
  )
  await service.close()
  assert reads["get"] and reads["list"]
  assert mixed == []


@pytest.mark.asyncio
async def test_missing_session_releases_read_transaction():
  service = SqliteSessionService(":memory:")
  await service.create_session(app_name="app", user_id="user")
  missing = await service.get_session(
      app_name="app", user_id="user", session_id="missing"
  )
  assert missing is None
  assert service._memory_conn is not None
  assert not service._memory_conn.in_transaction
  await service.list_sessions(app_name="app")
  assert not service._memory_conn.in_transaction
  await service.close()
