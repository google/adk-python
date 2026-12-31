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

"""Tests for `check_ready` on the session services."""

from __future__ import annotations

from google.adk.sessions import BufferedSessionService
from google.adk.sessions import DatabaseSessionService
from google.adk.sessions import InMemorySessionService
import pytest
from sqlalchemy.exc import OperationalError


async def test_in_memory_service_is_always_ready():
  """The in-memory service has no store to reach, so it is always ready."""
  await InMemorySessionService().check_ready()


async def test_database_service_is_ready_when_the_database_answers():
  """A reachable database passes the check."""
  async with DatabaseSessionService("sqlite+aiosqlite:///:memory:") as service:
    await service.check_ready()


async def test_database_service_is_not_ready_when_the_database_is_unreachable(
    tmp_path,
):
  """A database that cannot be opened fails the check."""
  url = f"sqlite+aiosqlite:///{tmp_path}/missing-dir/sessions.db"
  async with DatabaseSessionService(url) as service:
    with pytest.raises(OperationalError):
      await service.check_ready()


async def test_database_check_creates_no_session_tables(tmp_path):
  """The check does not set up the schema or touch session data."""
  url = f"sqlite+aiosqlite:///{tmp_path}/sessions.db"
  async with DatabaseSessionService(url) as service:
    await service.check_ready()

  async with DatabaseSessionService(url) as service:
    async with service.db_engine.connect() as conn:
      tables = await conn.run_sync(
          lambda sync_conn: sync_conn.dialect.get_table_names(sync_conn)
      )
  assert tables == []


async def test_buffered_service_reports_the_wrapped_services_readiness(
    tmp_path,
):
  """The buffered service is only as ready as the service it writes to."""
  url = f"sqlite+aiosqlite:///{tmp_path}/missing-dir/sessions.db"
  async with DatabaseSessionService(url) as unreachable:
    buffered = BufferedSessionService(unreachable)
    with pytest.raises(OperationalError):
      await buffered.check_ready()

  await BufferedSessionService(InMemorySessionService()).check_ready()
