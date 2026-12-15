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

"""Behavior of native sessions at the Spanner client boundary."""

from datetime import datetime
from datetime import timezone
from unittest.mock import MagicMock

from google.adk.errors._stale_session_error import StaleSessionError
from google.adk.errors.already_exists_error import AlreadyExistsError
from google.adk.errors.session_not_found_error import SessionNotFoundError
from google.adk.events import Event
from google.adk.events import EventActions
from google.adk.integrations.spanner import SpannerSessionService
from google.adk.sessions import Session
from google.adk.sessions.base_session_service import GetSessionConfig
from google.api_core.exceptions import AlreadyExists
from google.cloud.spanner_v1 import JsonObject
from google.cloud.spanner_v1.database import Database
from google.cloud.spanner_v1.transaction import Transaction
import pytest

pytestmark = pytest.mark.asyncio
_NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)
_IDS = dict(app_name="app", user_id="alice", session_id="one")
_ROW = ("app", "alice", "one", {"x": 1}, _NOW, {"a": 2}, {"u": 3})


@pytest.fixture
def database() -> MagicMock:
  db = MagicMock(spec=Database)
  db.transaction = MagicMock(spec=Transaction)
  db.run_in_transaction.side_effect = lambda callback: callback(db.transaction)
  return db


async def test_create_merges_scopes_and_handles_duplicate(
    database: MagicMock,
) -> None:
  tx = database.transaction
  tx.read.side_effect = [[(JsonObject({"shared": 1}),)], []]
  service = SpannerSessionService(database=database)
  session = await service.create_session(
      **_IDS, state={"user:mode": "dark", "task": "ok", "temp:key": 1}
  )
  assert session.state == {"task": "ok", "app:shared": 1, "user:mode": "dark"}
  assert tx.insert.call_args.args[2][0][3] == {"task": "ok"}
  assert tx.insert_or_update.call_args.args[2][0][2] == {"mode": "dark"}
  database.run_in_transaction.side_effect = AlreadyExists("conflict")
  with pytest.raises(AlreadyExistsError):
    await service.create_session(**_IDS)


async def test_read_session_uses_one_snapshot_and_restores_event_order(
    database: MagicMock,
) -> None:
  snapshot = database.snapshot.return_value.__enter__.return_value
  snapshot.execute_sql.side_effect = [
      [_ROW],
      [
          ("b", "run", _NOW, {"author": "agent", "timestamp": 123.5}),
          ("a", "run", _NOW, {"author": "agent", "timestamp": 123.4}),
      ],
  ]
  service = SpannerSessionService(database=database)
  session = await service.get_session(
      **_IDS, config=GetSessionConfig(num_recent_events=2, after_timestamp=100)
  )
  assert session is not None
  assert session.state == {"x": 1, "app:a": 2, "user:u": 3}
  assert [(e.id, e.timestamp) for e in session.events] == [
      ("a", 123.4),
      ("b", 123.5),
  ]
  database.snapshot.assert_called_once_with(multi_use=True)
  query = snapshot.execute_sql.call_args
  assert query.kwargs["params"]["count"] == 2
  assert query.kwargs["params"]["since"].timestamp() == 100
  assert "ORDER BY timestamp DESC, id DESC" in query.args[0]
  database.run_in_transaction.assert_not_called()


async def test_metadata_and_listing_skip_event_reads(
    database: MagicMock,
) -> None:
  snapshot = database.snapshot.return_value.__enter__.return_value
  snapshot.execute_sql.side_effect = [[], [_ROW], [_ROW]]
  service = SpannerSessionService(database=database)
  assert await service.get_session(**_IDS) is None
  s = await service.get_session(
      **_IDS, config=GetSessionConfig(num_recent_events=0)
  )
  assert s is not None and not s.events
  listed = await service.list_sessions(app_name="app")
  assert listed.sessions == [s]
  assert snapshot.execute_sql.call_count == 3
  snapshot.read.return_value = [({"mode": "dark"},)]
  assert await service.get_user_state(app_name="app", user_id="alice") == {
      "mode": "dark"
  }
  database.run_in_transaction.assert_not_called()


async def test_append_applies_local_changes_only_after_commit(
    database: MagicMock,
) -> None:
  service = SpannerSessionService(database=database)
  session = Session(
      app_name="app",
      user_id="alice",
      id="one",
      last_update_time=_NOW.timestamp(),
  )
  event = Event(
      author="agent",
      actions=EventActions(state_delta={"x": 4, "user:u": 5, "temp:local": 6}),
  )
  tx = database.transaction
  tx.read.side_effect = [[], [({}, _NOW)], [({"x": 1}, _NOW)], [({"u": 3},)]]
  with pytest.raises(SessionNotFoundError):
    await service.append_event(session, event)
  session.last_update_time = 0
  with pytest.raises(StaleSessionError):
    await service.append_event(session, event)
  assert not session.events and not session.state
  assert event.actions.state_delta["temp:local"] == 6
  tx.insert.assert_not_called()

  session.last_update_time = _NOW.timestamp()
  await service.append_event(session, event)
  assert session.state == {"x": 4, "user:u": 5, "temp:local": 6}
  assert session.events == [event]
  assert tx.update.call_args.args[2][0][3] == {"x": 4}
  assert tx.insert_or_update.call_args.args[2][0][2] == {"u": 5}
  saved = tx.insert.call_args.args[2][0][-1]
  assert saved["actions"]["state_delta"] == {"x": 4, "user:u": 5}


async def test_partial_event_and_scoped_delete(database: MagicMock) -> None:
  service = SpannerSessionService(database=database)
  session = Session(app_name="app", user_id="alice", id="one")
  event = Event(author="agent", partial=True)
  assert await service.append_event(session, event) is event
  database.run_in_transaction.assert_not_called()
  await service.delete_session(**_IDS)
  table, keys = database.transaction.delete.call_args.args
  assert table == "sessions"
  assert keys.keys == [("app", "alice", "one")]
