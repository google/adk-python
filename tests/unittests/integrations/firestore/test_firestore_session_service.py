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

from __future__ import annotations

import asyncio
from collections.abc import Mapping
import contextlib
import copy
from datetime import date
from datetime import datetime
from datetime import timedelta
from datetime import timezone
import decimal
import enum
import json
import os
import time
from unittest import mock
import uuid

from google.adk import version
from google.adk.errors import StaleSessionError
from google.adk.errors.already_exists_error import AlreadyExistsError
from google.adk.errors.session_not_found_error import SessionNotFoundError
from google.adk.events.event import Event
from google.adk.events.event import EventActions
from google.adk.integrations.firestore.firestore_session_service import FirestoreSessionService
from google.adk.sessions.base_session_service import GetSessionConfig
from google.adk.sessions.session import Session
from google.adk.utils import _client_labels_utils
from google.api_core.exceptions import ServiceUnavailable
from google.api_core.gapic_v1 import client_info as gapic_client_info
from google.cloud import firestore
from google.cloud.firestore_v1 import _helpers as firestore_helpers
from google.cloud.firestore_v1.vector import Vector
from google.genai import types
import google.protobuf
from pydantic import BaseModel
import pytest


def _where_filter(where_mock):
  """Returns (field, op, value) of the FieldFilter passed as `filter=`."""
  field_filter = where_mock.call_args.kwargs["filter"]
  return field_filter.field_path, field_filter.op_string, field_filter.value


def _stored_snapshot(data: Mapping[str, object]) -> mock.MagicMock:
  """Returns a snapshot of an existing document holding `data`."""
  snapshot = mock.MagicMock()
  snapshot.exists = True
  snapshot.to_dict.return_value = data
  return snapshot


@pytest.fixture
def mock_firestore_client():
  client = mock.MagicMock()
  collection_ref = mock.MagicMock()
  doc_ref = mock.MagicMock()
  subcollection_ref = mock.MagicMock()
  subdoc_ref = mock.MagicMock()
  sessions_coll_ref = mock.MagicMock()
  sessions_doc_ref = mock.MagicMock()

  client.collection.return_value = collection_ref
  collection_ref.document.return_value = doc_ref
  doc_ref.collection.return_value = subcollection_ref
  subcollection_ref.document.return_value = subdoc_ref
  subdoc_ref.collection.return_value = sessions_coll_ref
  sessions_coll_ref.document.return_value = sessions_doc_ref

  doc_snapshot = mock.MagicMock()
  doc_snapshot.exists = False
  doc_snapshot.to_dict.return_value = {}

  subdoc_ref.get = mock.AsyncMock(return_value=doc_snapshot)
  sessions_doc_ref.get = mock.AsyncMock(return_value=doc_snapshot)
  doc_ref.get = mock.AsyncMock(return_value=doc_snapshot)

  sessions_doc_ref.set = mock.AsyncMock()
  sessions_doc_ref.delete = mock.AsyncMock()

  events_collection_ref = mock.MagicMock()
  sessions_doc_ref.collection.return_value = events_collection_ref
  events_collection_ref.order_by.return_value = events_collection_ref
  events_collection_ref.where.return_value = events_collection_ref
  events_collection_ref.limit_to_last.return_value = events_collection_ref
  events_collection_ref.get = mock.AsyncMock(return_value=[])

  sessions_coll_ref.get = mock.AsyncMock(return_value=[])
  sessions_coll_ref.where.return_value = sessions_coll_ref

  client.collection_group.return_value = collection_ref

  batch = mock.MagicMock()
  client.batch.return_value = batch
  batch.commit = mock.AsyncMock()

  return client


def test_session_service_is_importable_from_package():
  """FirestoreSessionService can be imported from the integration package."""
  from google.adk.integrations import firestore as firestore_integration

  assert (
      firestore_integration.FirestoreSessionService is FirestoreSessionService
  )


@pytest.mark.asyncio
async def test_create_session(mock_firestore_client):

  service = FirestoreSessionService(client=mock_firestore_client)
  app_name = "test_app"
  user_id = "test_user"

  with mock.patch("google.cloud.firestore.async_transactional", lambda x: x):
    session = await service.create_session(app_name=app_name, user_id=user_id)

  assert session.app_name == app_name
  assert session.user_id == user_id
  assert session.id
  assert session._storage_update_marker == "0"

  mock_firestore_client.collection.assert_any_call("adk-session")
  mock_firestore_client.collection.assert_any_call("app_states")
  mock_firestore_client.collection.assert_any_call("user_states")

  root_coll = mock_firestore_client.collection.return_value
  app_ref = root_coll.document.return_value
  users_coll = app_ref.collection.return_value
  user_ref = users_coll.document.return_value
  sessions_ref = user_ref.collection.return_value
  session_doc_ref = sessions_ref.document.return_value

  transaction = mock_firestore_client.transaction.return_value
  transaction.set.assert_called_once()
  args, kwargs = transaction.set.call_args
  assert args[0] == session_doc_ref
  assert args[1]["id"] == session.id
  assert args[1]["appName"] == app_name
  assert args[1]["userId"] == user_id
  assert json.loads(args[1]["state"]) == {}
  assert args[1]["createTime"] == firestore.SERVER_TIMESTAMP
  assert args[1]["updateTime"] == firestore.SERVER_TIMESTAMP


@pytest.mark.asyncio
async def test_get_session_not_found(mock_firestore_client):
  service = FirestoreSessionService(client=mock_firestore_client)
  app_name = "test_app"
  user_id = "test_user"
  session_id = "test_session"

  session = await service.get_session(
      app_name=app_name, user_id=user_id, session_id=session_id
  )

  assert session is None

  mock_firestore_client.collection.assert_called_with("adk-session")
  root_coll = mock_firestore_client.collection.return_value
  root_coll.document.assert_called_with(app_name)
  app_ref = root_coll.document.return_value
  app_ref.collection.assert_called_with("users")
  users_coll = app_ref.collection.return_value
  users_coll.document.assert_called_with(user_id)
  user_ref = users_coll.document.return_value
  user_ref.collection.assert_called_with("sessions")
  sessions_ref = user_ref.collection.return_value
  sessions_ref.document.assert_called_with(session_id)


@pytest.mark.asyncio
async def test_get_session_found(mock_firestore_client):
  service = FirestoreSessionService(client=mock_firestore_client)
  app_name = "test_app"
  user_id = "test_user"
  session_id = "test_session"

  root_coll = mock_firestore_client.collection.return_value
  app_ref = root_coll.document.return_value
  users_coll = app_ref.collection.return_value
  user_ref = users_coll.document.return_value
  sessions_ref = user_ref.collection.return_value
  sessions_doc_ref = sessions_ref.document.return_value

  session_snap = mock.MagicMock()
  session_snap.exists = True
  session_snap.to_dict.return_value = {
      "id": session_id,
      "appName": app_name,
      "userId": user_id,
      "state": {"key": "value"},
      "updateTime": 1234567890.0,
  }
  sessions_doc_ref.get.return_value = session_snap

  # Decouple app and user documents so they do not duplicate values
  app_state_coll = mock_firestore_client.collection.return_value
  app_doc_ref = app_state_coll.document.return_value
  app_snap = mock.MagicMock()
  app_snap.exists = False
  app_snap.to_dict.return_value = {}
  app_doc_ref.get.return_value = app_snap

  user_state_coll = mock_firestore_client.collection.return_value
  user_doc_ref = user_state_coll.document.return_value
  user_snap = mock.MagicMock()
  user_snap.exists = False
  user_snap.to_dict.return_value = {}
  user_doc_ref.get.return_value = user_snap

  events_collection_ref = (
      mock_firestore_client.collection.return_value.document.return_value.collection.return_value.document.return_value.collection.return_value.document.return_value.collection.return_value
  )
  event_doc = mock.MagicMock()
  event_doc.to_dict.return_value = {
      "event_data": {"invocation_id": "test_inv", "author": "user"}
  }
  events_collection_ref.get = mock.AsyncMock(return_value=[event_doc])

  session = await service.get_session(
      app_name=app_name, user_id=user_id, session_id=session_id
  )

  assert session is not None
  assert session.id == session_id
  assert session.state == {"key": "value"}
  assert len(session.events) == 1
  assert session.events[0].invocation_id == "test_inv"
  assert session._storage_update_marker == "0"


@pytest.mark.asyncio
async def test_delete_session(mock_firestore_client):
  service = FirestoreSessionService(client=mock_firestore_client)
  app_name = "test_app"
  user_id = "test_user"
  session_id = "test_session"

  events_ref = (
      mock_firestore_client.collection.return_value.document.return_value.collection.return_value.document.return_value.collection.return_value.document.return_value.collection.return_value
  )
  event_doc = mock.AsyncMock()

  async def to_async_iter(iterable):
    for item in iterable:
      yield item

  events_ref.stream.return_value = to_async_iter([event_doc])

  with mock.patch("google.cloud.firestore.async_transactional", lambda x: x):
    await service.delete_session(
        app_name=app_name, user_id=user_id, session_id=session_id
    )

  events_ref.stream.assert_called_once()
  mock_firestore_client.batch.assert_called_once()
  batch = mock_firestore_client.batch.return_value
  batch.delete.assert_called_once_with(event_doc.reference)
  batch.commit.assert_called_once()

  session_doc_ref = (
      mock_firestore_client.collection.return_value.document.return_value.collection.return_value.document.return_value.collection.return_value.document.return_value
  )
  session_doc_ref.delete.assert_called_once()


@pytest.mark.asyncio
async def test_append_event(mock_firestore_client):
  service = FirestoreSessionService(client=mock_firestore_client)
  app_name = "test_app"
  user_id = "test_user"
  session = Session(id="test_session", app_name=app_name, user_id=user_id)
  event = Event(invocation_id="test_inv", author="user")

  session_doc_snapshot = mock.MagicMock()
  session_doc_snapshot.exists = True
  session_doc_snapshot.to_dict.return_value = {"revision": 0}

  root_coll = mock_firestore_client.collection.return_value
  app_ref = root_coll.document.return_value
  users_coll = app_ref.collection.return_value
  user_ref = users_coll.document.return_value
  sessions_ref = user_ref.collection.return_value
  session_doc_ref = sessions_ref.document.return_value
  session_doc_ref.get = mock.AsyncMock(return_value=session_doc_snapshot)

  with mock.patch("google.cloud.firestore.async_transactional", lambda x: x):
    await service.append_event(session, event)

  transaction = mock_firestore_client.transaction.return_value
  transaction.set.assert_called()  # Invoked for events appends
  transaction.update.assert_called_once()  # Invoked for session revisions

  args, kwargs = transaction.update.call_args
  assert args[1]["revision"] == 1
  assert args[1]["updateTime"] == firestore.SERVER_TIMESTAMP
  assert session.last_update_time == event.timestamp


@pytest.mark.asyncio
async def test_append_event_stores_the_event_timestamp(mock_firestore_client):
  """The stored event time is Event.timestamp, not the Firestore write time."""
  service = FirestoreSessionService(client=mock_firestore_client)
  session = Session(id="test_session", app_name="test_app", user_id="test_user")
  event = Event(
      invocation_id="test_inv", author="user", timestamp=1700000000.123456
  )

  root_coll = mock_firestore_client.collection.return_value
  user_ref = (
      root_coll.document.return_value.collection.return_value.document.return_value
  )
  session_doc_ref = user_ref.collection.return_value.document.return_value
  session_doc_ref.get = mock.AsyncMock(
      return_value=_stored_snapshot({"revision": 0})
  )
  event_ref = session_doc_ref.collection.return_value.document.return_value

  with mock.patch("google.cloud.firestore.async_transactional", lambda x: x):
    await service.append_event(session, event)

  transaction = mock_firestore_client.transaction.return_value
  writes = {
      call.args[0]: call.args[1] for call in transaction.set.call_args_list
  }
  assert writes[event_ref]["timestamp"] == datetime.fromtimestamp(
      1700000000.123456, tz=timezone.utc
  )


@pytest.mark.asyncio
async def test_append_event_session_not_found(mock_firestore_client):
  service = FirestoreSessionService(client=mock_firestore_client)
  session = Session(id="test_session", app_name="test_app", user_id="test_user")
  event = Event(invocation_id="test_inv", author="user")

  session_doc_snapshot = mock.MagicMock()
  session_doc_snapshot.exists = False

  root_coll = mock_firestore_client.collection.return_value
  app_ref = root_coll.document.return_value
  users_coll = app_ref.collection.return_value
  user_ref = users_coll.document.return_value
  sessions_ref = user_ref.collection.return_value
  session_doc_ref = sessions_ref.document.return_value
  session_doc_ref.get = mock.AsyncMock(return_value=session_doc_snapshot)

  with mock.patch("google.cloud.firestore.async_transactional", lambda x: x):
    with pytest.raises(SessionNotFoundError):
      await service.append_event(session, event)


@pytest.mark.asyncio
async def test_append_event_rejects_stale_revision(mock_firestore_client):
  service = FirestoreSessionService(client=mock_firestore_client)
  session = Session(id="test_session", app_name="test_app", user_id="test_user")
  session._storage_update_marker = "0"
  event = Event(invocation_id="test_inv", author="user")

  session_doc_snapshot = mock.MagicMock()
  session_doc_snapshot.exists = True
  session_doc_snapshot.to_dict.return_value = {"revision": 1}
  session_doc_ref = (
      mock_firestore_client.collection.return_value.document.return_value.collection.return_value.document.return_value.collection.return_value.document.return_value
  )
  session_doc_ref.get = mock.AsyncMock(return_value=session_doc_snapshot)

  with mock.patch("google.cloud.firestore.async_transactional", lambda x: x):
    with pytest.raises(StaleSessionError, match="modified in storage"):
      await service.append_event(session, event)

  transaction = mock_firestore_client.transaction.return_value
  transaction.set.assert_not_called()
  transaction.update.assert_not_called()


@pytest.mark.asyncio
async def test_append_event_with_state_delta(mock_firestore_client):
  service = FirestoreSessionService(client=mock_firestore_client)
  app_name = "test_app"
  user_id = "test_user"
  session = Session(id="test_session", app_name=app_name, user_id=user_id)

  event = mock.MagicMock()
  event.partial = False
  event.id = "test_event_id"
  event.actions.state_delta = {
      "_app_my_key": "app_val",
      "_user_my_key": "user_val",
      "session_key": "session_val",
  }
  event.model_dump.return_value = {"id": "test_event_id", "author": "user"}

  service._update_app_state_transactional = mock.AsyncMock()
  service._update_user_state_transactional = mock.AsyncMock()

  session_doc_snapshot = mock.MagicMock()
  session_doc_snapshot.exists = True
  session_doc_snapshot.to_dict.return_value = {"revision": 0}

  root_coll = mock_firestore_client.collection.return_value
  app_ref = root_coll.document.return_value
  users_coll = app_ref.collection.return_value
  user_ref = users_coll.document.return_value
  sessions_ref = user_ref.collection.return_value
  session_doc_ref = sessions_ref.document.return_value
  session_doc_ref.get = mock.AsyncMock(return_value=session_doc_snapshot)

  with mock.patch("google.cloud.firestore.async_transactional", lambda x: x):
    await service.append_event(session, event)

  transaction = mock_firestore_client.transaction.return_value
  transaction.set.assert_called()

  assert session.state["session_key"] == "session_val"

  transaction.update.assert_called_once()
  args, kwargs = transaction.update.call_args
  assert json.loads(args[1]["state"]) == session.state
  assert args[1]["updateTime"] == firestore.SERVER_TIMESTAMP


@pytest.mark.asyncio
async def test_append_event_repeated_non_serializable_state_delta(
    mock_firestore_client,
):
  """The raw delta the base class merges back must not break a later append."""
  service = FirestoreSessionService(client=mock_firestore_client)
  session = Session(id="test_session", app_name="test_app", user_id="test_user")

  session_doc_snapshot = mock.MagicMock()
  session_doc_snapshot.exists = True
  session_doc_snapshot.to_dict.side_effect = [{"revision": 0}, {"revision": 1}]

  root_coll = mock_firestore_client.collection.return_value
  app_ref = root_coll.document.return_value
  users_coll = app_ref.collection.return_value
  user_ref = users_coll.document.return_value
  sessions_ref = user_ref.collection.return_value
  session_doc_ref = sessions_ref.document.return_value
  session_doc_ref.get = mock.AsyncMock(return_value=session_doc_snapshot)

  # The second delta does not mention "callback", so the only copy of it left
  # for the second write is the raw one the base class merged into the session.
  deltas = [{"callback": lambda: 1, "ok": 2}, {"turn": 3}]

  with mock.patch("google.cloud.firestore.async_transactional", lambda x: x):
    for state_delta in deltas:
      await service.append_event(
          session,
          Event(
              invocation_id="test_inv",
              author="user",
              actions=EventActions(state_delta=state_delta),
          ),
      )

  transaction = mock_firestore_client.transaction.return_value
  assert transaction.update.call_count == 2
  persisted_state = json.loads(transaction.update.call_args[0][1]["state"])
  assert persisted_state["ok"] == 2
  assert persisted_state["turn"] == 3
  assert isinstance(persisted_state["callback"], str)


@pytest.mark.asyncio
async def test_append_event_keeps_app_and_user_state_native(
    mock_firestore_client,
):
  """App and user state are written natively, so a datetime stays a datetime."""
  service = FirestoreSessionService(client=mock_firestore_client)
  session = Session(id="test_session", app_name="test_app", user_id="test_user")
  when = datetime(2024, 6, 15, 10, 30, tzinfo=timezone.utc)

  session_doc_snapshot = mock.MagicMock()
  session_doc_snapshot.exists = True
  session_doc_snapshot.to_dict.return_value = {"revision": 0}

  root_coll = mock_firestore_client.collection.return_value
  app_ref = root_coll.document.return_value
  users_coll = app_ref.collection.return_value
  user_ref = users_coll.document.return_value
  sessions_ref = user_ref.collection.return_value
  session_doc_ref = sessions_ref.document.return_value
  session_doc_ref.get = mock.AsyncMock(return_value=session_doc_snapshot)

  with mock.patch("google.cloud.firestore.async_transactional", lambda x: x):
    await service.append_event(
        session,
        Event(
            invocation_id="test_inv",
            author="user",
            actions=EventActions(
                state_delta={
                    "app:started": when,
                    "user:seen": when,
                    "session_key": when,
                }
            ),
        ),
    )

  transaction = mock_firestore_client.transaction.return_value
  written = {
      call.args[0]: call.args[1] for call in transaction.set.call_args_list
  }
  assert written[app_ref]["started"] == when
  assert written[user_ref]["seen"] == when
  # The session bucket is json.dumps'd, so it is still coerced.
  persisted_state = json.loads(transaction.update.call_args[0][1]["state"])
  assert isinstance(persisted_state["session_key"], str)


@pytest.mark.asyncio
async def test_create_session_keeps_app_and_user_state_native(
    mock_firestore_client,
):
  """create_session writes app and user state without coercing it."""
  service = FirestoreSessionService(client=mock_firestore_client)
  when = datetime(2024, 6, 15, 10, 30, tzinfo=timezone.utc)

  with mock.patch("google.cloud.firestore.async_transactional", lambda x: x):
    await service.create_session(
        app_name="test_app",
        user_id="test_user",
        state={
            "app:started": when,
            "user:seen": when,
            "session_key": when,
        },
    )

  root_coll = mock_firestore_client.collection.return_value
  app_ref = root_coll.document.return_value
  users_coll = app_ref.collection.return_value
  user_ref = users_coll.document.return_value

  transaction = mock_firestore_client.transaction.return_value
  written = {
      call.args[0]: call.args[1] for call in transaction.set.call_args_list
  }
  assert written[app_ref]["started"] == when
  assert written[user_ref]["seen"] == when
  sessions_ref = user_ref.collection.return_value
  session_doc_ref = sessions_ref.document.return_value
  persisted_state = json.loads(written[session_doc_ref]["state"])
  assert isinstance(persisted_state["session_key"], str)


class _Plan(BaseModel):
  name: str
  due: date
  grid: list[list[int]]


class _Tier(enum.Enum):
  GOLD = 1


# Values the Firestore client cannot encode, each with the JSON-safe form that
# the session bucket, and the other session services, persist for it.
_NON_NATIVE_STATE_VALUES = [
    pytest.param(date(2024, 6, 15), "2024-06-15", id="date"),
    pytest.param(
        uuid.UUID(int=1), "00000000-0000-0000-0000-000000000001", id="uuid"
    ),
    pytest.param(decimal.Decimal("1.50"), "1.50", id="decimal"),
    pytest.param(_Tier.GOLD, 1, id="enum"),
    pytest.param(
        _Plan(name="trip", due=date(2024, 1, 2), grid=[[1, 2], [3]]),
        {"name": "trip", "due": "2024-01-02", "grid": [[1, 2], [3]]},
        id="pydantic_model",
    ),
    pytest.param({1: "a"}, {"1": "a"}, id="non_str_key"),
]


def _store_in_firestore(data: Mapping[str, object]) -> dict[str, object]:
  """Returns `data` as Firestore would store and return it.

  Encoding is what the real client does in `transaction.set`, so a value it
  cannot encode raises TypeError here as it would abort the transaction. The
  client does not reject nested arrays, Firestore does server-side, so that is
  asserted separately.
  """
  assert not _has_nested_array(data)
  return firestore_helpers.decode_dict(
      firestore_helpers.encode_dict(data), client=None
  )


async def _read_back_user_state(
    service: FirestoreSessionService,
    client: mock.MagicMock,
    stored: Mapping[str, object],
) -> dict[str, object]:
  """Returns the user state `get_user_state` reads from a stored document."""
  users_coll = client.collection.return_value.document.return_value.collection
  users_coll.return_value.document.return_value.get = mock.AsyncMock(
      return_value=_stored_snapshot(stored)
  )
  return await service.get_user_state(app_name="test_app", user_id="test_user")


@pytest.mark.asyncio
@pytest.mark.parametrize(("value", "expected"), _NON_NATIVE_STATE_VALUES)
async def test_append_event_stores_non_native_app_and_user_state(
    mock_firestore_client, value, expected
):
  """A value Firestore cannot encode is stored as in the session bucket."""
  service = FirestoreSessionService(client=mock_firestore_client)
  session = Session(id="test_session", app_name="test_app", user_id="test_user")

  session_doc_snapshot = mock.MagicMock()
  session_doc_snapshot.exists = True
  session_doc_snapshot.to_dict.return_value = {"revision": 0}

  root_coll = mock_firestore_client.collection.return_value
  app_ref = root_coll.document.return_value
  users_coll = app_ref.collection.return_value
  user_ref = users_coll.document.return_value
  sessions_ref = user_ref.collection.return_value
  session_doc_ref = sessions_ref.document.return_value
  session_doc_ref.get = mock.AsyncMock(return_value=session_doc_snapshot)

  with mock.patch("google.cloud.firestore.async_transactional", lambda x: x):
    await service.append_event(
        session,
        Event(
            invocation_id="test_inv",
            author="user",
            actions=EventActions(
                state_delta={
                    "app:value": value,
                    "user:value": value,
                    "session_value": value,
                }
            ),
        ),
    )

  transaction = mock_firestore_client.transaction.return_value
  written = {
      call.args[0]: call.args[1] for call in transaction.set.call_args_list
  }
  stored_app = _store_in_firestore(written[app_ref])
  stored_user = _store_in_firestore(written[user_ref])
  user_state = await _read_back_user_state(
      service, mock_firestore_client, stored_user
  )
  session_state = json.loads(transaction.update.call_args[0][1]["state"])

  assert stored_app == stored_user
  assert user_state["value"] == expected
  assert session_state["session_value"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(("value", "expected"), _NON_NATIVE_STATE_VALUES)
async def test_create_session_stores_non_native_app_and_user_state(
    mock_firestore_client, value, expected
):
  """create_session stores a value Firestore cannot encode as JSON-safe."""
  service = FirestoreSessionService(client=mock_firestore_client)

  with mock.patch("google.cloud.firestore.async_transactional", lambda x: x):
    session = await service.create_session(
        app_name="test_app",
        user_id="test_user",
        state={
            "app:value": value,
            "user:value": value,
            "session_value": value,
        },
    )

  root_coll = mock_firestore_client.collection.return_value
  app_ref = root_coll.document.return_value
  user_ref = app_ref.collection.return_value.document.return_value
  session_doc_ref = user_ref.collection.return_value.document.return_value

  transaction = mock_firestore_client.transaction.return_value
  written = {
      call.args[0]: call.args[1] for call in transaction.set.call_args_list
  }
  stored_app = _store_in_firestore(written[app_ref])
  stored_user = _store_in_firestore(written[user_ref])
  user_state = await _read_back_user_state(
      service, mock_firestore_client, stored_user
  )
  session_state = json.loads(written[session_doc_ref]["state"])

  assert stored_app == stored_user
  assert user_state["value"] == expected
  assert session_state["session_value"] == expected
  assert session.state == {
      "app:value": expected,
      "user:value": expected,
      "session_value": expected,
  }


@pytest.mark.asyncio
async def test_create_session_keeps_firestore_native_app_and_user_state(
    mock_firestore_client,
):
  """Values Firestore stores natively are not coerced to JSON-safe forms."""
  service = FirestoreSessionService(client=mock_firestore_client)
  point = firestore.GeoPoint(51.5, -0.12)
  mock_firestore_client._database_string = "projects/p/databases/(default)"
  reference = firestore.DocumentReference(
      "users", "alice", client=mock_firestore_client
  )
  state = {
      "point": point,
      "reference": reference,
      "blob": b"\x00\xff",
      "when": [datetime(2024, 1, 1)],
      "vector": Vector([1.0, 2.0]),
  }

  with mock.patch("google.cloud.firestore.async_transactional", lambda x: x):
    await service.create_session(
        app_name="test_app",
        user_id="test_user",
        state={f"user:{key}": value for key, value in state.items()},
    )

  root_coll = mock_firestore_client.collection.return_value
  user_ref = root_coll.document.return_value.collection.return_value
  user_ref = user_ref.document.return_value
  transaction = mock_firestore_client.transaction.return_value
  written = {
      call.args[0]: call.args[1] for call in transaction.set.call_args_list
  }

  assert written[user_ref] == state


@pytest.mark.asyncio
async def test_append_event_replaces_nested_app_and_user_state(
    mock_firestore_client,
):
  """A dict-valued app/user delta replaces the stored dict, dropping old keys."""
  service = FirestoreSessionService(client=mock_firestore_client)
  session = Session(id="test_session", app_name="test_app", user_id="test_user")
  old_value = {"name": "alice", "role": "admin"}
  new_value = {"name": "bob"}

  root_coll = mock_firestore_client.collection.return_value
  app_ref = root_coll.document.return_value
  users_coll = app_ref.collection.return_value
  user_ref = users_coll.document.return_value
  session_doc_ref = user_ref.collection.return_value.document.return_value
  session_doc_ref.get = mock.AsyncMock(
      return_value=_stored_snapshot({"revision": 0})
  )
  app_ref.get = mock.AsyncMock(
      return_value=_stored_snapshot({"cfg": old_value})
  )
  user_ref.get = mock.AsyncMock(
      return_value=_stored_snapshot({"cfg": old_value})
  )

  with mock.patch("google.cloud.firestore.async_transactional", lambda x: x):
    await service.append_event(
        session,
        Event(
            invocation_id="test_inv",
            author="user",
            actions=EventActions(
                state_delta={"app:cfg": new_value, "user:cfg": new_value}
            ),
        ),
    )

  transaction = mock_firestore_client.transaction.return_value
  writes = {call.args[0]: call for call in transaction.set.call_args_list}
  for ref in (app_ref, user_ref):
    assert writes[ref].args[1] == {"cfg": new_value}
    assert not writes[ref].kwargs.get("merge")


@pytest.mark.asyncio
async def test_create_session_replaces_nested_app_and_user_state(
    mock_firestore_client,
):
  """Initial app and user state replace stored dict values instead of merging."""
  service = FirestoreSessionService(client=mock_firestore_client)
  old_value = {"name": "alice", "role": "admin"}

  root_coll = mock_firestore_client.collection.return_value
  app_ref = root_coll.document.return_value
  user_ref = app_ref.collection.return_value.document.return_value
  app_ref.get = mock.AsyncMock(
      return_value=_stored_snapshot({"cfg": old_value})
  )
  user_ref.get = mock.AsyncMock(
      return_value=_stored_snapshot({"cfg": old_value})
  )

  with mock.patch("google.cloud.firestore.async_transactional", lambda x: x):
    session = await service.create_session(
        app_name="test_app",
        user_id="test_user",
        state={"app:cfg": {"name": "bob"}, "user:cfg": {"name": "bob"}},
    )

  transaction = mock_firestore_client.transaction.return_value
  writes = {call.args[0]: call for call in transaction.set.call_args_list}
  for ref in (app_ref, user_ref):
    assert writes[ref].args[1] == {"cfg": {"name": "bob"}}
    assert not writes[ref].kwargs.get("merge")
  assert session.state["app:cfg"] == {"name": "bob"}
  assert session.state["user:cfg"] == {"name": "bob"}


@pytest.mark.asyncio
async def test_append_event_with_temp_state(mock_firestore_client):
  service = FirestoreSessionService(client=mock_firestore_client)
  app_name = "test_app"
  user_id = "test_user"
  session = Session(id="test_session", app_name=app_name, user_id=user_id)

  event = Event(
      invocation_id="test_inv",
      author="user",
      actions=EventActions(
          state_delta={"temp:k1": "v1", "session_key": "session_val"}
      ),
  )

  session_doc_snapshot = mock.MagicMock()
  session_doc_snapshot.exists = True
  session_doc_snapshot.to_dict.return_value = {"revision": 0}

  root_coll = mock_firestore_client.collection.return_value
  app_ref = root_coll.document.return_value
  users_coll = app_ref.collection.return_value
  user_ref = users_coll.document.return_value
  sessions_ref = user_ref.collection.return_value
  session_doc_ref = sessions_ref.document.return_value
  session_doc_ref.get = mock.AsyncMock(return_value=session_doc_snapshot)

  with mock.patch("google.cloud.firestore.async_transactional", lambda x: x):
    await service.append_event(session, event)

  # 1. Verify it was applied in-memory
  assert session.state["temp:k1"] == "v1"
  assert session.state["session_key"] == "session_val"

  # 2. Verify it was trimmed before Firestore save
  transaction = mock_firestore_client.transaction.return_value
  transaction.set.assert_called()

  # Filter calls for the one that actually sets the event data
  event_set_calls = [
      call
      for call in transaction.set.call_args_list
      if len(call[0]) > 1
      and isinstance(call[0][1], dict)
      and "event_data" in call[0][1]
  ]
  assert len(event_set_calls) == 1
  raw_event_data = event_set_calls[0][0][1]["event_data"]
  assert isinstance(raw_event_data, str)
  event_data = json.loads(raw_event_data)

  # Temporary keys should be deleted from delta before snapshot
  assert "temp:k1" not in event_data["actions"]["state_delta"]
  assert event_data["actions"]["state_delta"]["session_key"] == "session_val"

  # 3. Verify temp keys are NOT written to session state in Firestore
  transaction.update.assert_called_once()
  update_args, _ = transaction.update.call_args
  persisted_state = update_args[1]["state"]
  assert (
      "temp:k1" not in persisted_state
  ), "temp: keys must not be persisted to Firestore session state"
  assert "session_key" in persisted_state


@pytest.mark.asyncio
async def test_list_sessions_with_user_id(mock_firestore_client):
  service = FirestoreSessionService(client=mock_firestore_client)
  app_name = "test_app"
  user_id = "test_user"

  session_doc = mock.MagicMock()
  session_doc.to_dict.return_value = {
      "id": "session1",
      "appName": app_name,
      "userId": user_id,
      "state": {"session_key": "session_val"},
      "updateTime": 1234567890.0,
  }

  app_state_coll = mock.MagicMock()
  user_state_coll = mock.MagicMock()
  sessions_coll = mock.MagicMock()

  def collection_side_effect(name):
    if name == service.app_state_collection:
      return app_state_coll
    elif name == service.user_state_collection:
      return user_state_coll
    elif name == service.root_collection:
      return sessions_coll
    return mock.MagicMock()

  mock_firestore_client.collection.side_effect = collection_side_effect

  app_doc = mock.MagicMock()
  app_doc.exists = True
  app_doc.to_dict.return_value = {
      "app_key": "app_val",
      "grid": [{"_adk_list": [1, 2]}],
  }
  app_doc_ref = mock.MagicMock()
  app_state_coll.document.return_value = app_doc_ref
  app_doc_ref.get = mock.AsyncMock(return_value=app_doc)

  user_doc = mock.MagicMock()
  user_doc.exists = True
  user_doc.to_dict.return_value = {
      "user_key": "user_val",
      "grid": [{"_adk_list": [3, 4]}],
  }
  user_app_doc = mock.MagicMock()
  user_state_coll.document.return_value = user_app_doc
  users_coll = mock.MagicMock()
  user_app_doc.collection.return_value = users_coll
  user_doc_ref = mock.MagicMock()
  users_coll.document.return_value = user_doc_ref
  user_doc_ref.get = mock.AsyncMock(return_value=user_doc)

  app_doc_in_root = mock.MagicMock()
  sessions_coll.document.return_value = app_doc_in_root
  users_coll = mock.MagicMock()
  app_doc_in_root.collection.return_value = users_coll
  user_doc_in_users = mock.MagicMock()
  users_coll.document.return_value = user_doc_in_users
  sessions_subcoll = mock.MagicMock()
  user_doc_in_users.collection.return_value = sessions_subcoll
  sessions_query = mock.MagicMock()
  sessions_subcoll.where.return_value = sessions_query
  sessions_query.get = mock.AsyncMock(return_value=[session_doc])

  response = await service.list_sessions(app_name=app_name, user_id=user_id)

  assert len(response.sessions) == 1
  session = response.sessions[0]
  assert session.id == "session1"
  assert session.state["session_key"] == "session_val"
  assert session.state["app:app_key"] == "app_val"
  assert session.state["user:user_key"] == "user_val"
  assert session.state["app:grid"] == [[1, 2]]
  assert session.state["user:grid"] == [[3, 4]]
  assert session.last_update_time == 1234567890.0


@pytest.mark.asyncio
async def test_list_sessions_preserves_datetime_update_time(
    mock_firestore_client,
):
  """list_sessions converts datetime updateTime to last_update_time."""
  service = FirestoreSessionService(client=mock_firestore_client)
  app_name = "test_app"
  user_id = "test_user"
  update_time = datetime(2024, 6, 15, 10, 30, 0, tzinfo=timezone.utc)

  session_doc = mock.MagicMock()
  session_doc.to_dict.return_value = {
      "id": "session1",
      "appName": app_name,
      "userId": user_id,
      "state": {},
      "updateTime": update_time,
  }

  app_state_coll = mock.MagicMock()
  user_state_coll = mock.MagicMock()
  sessions_coll = mock.MagicMock()

  def collection_side_effect(name):
    if name == service.app_state_collection:
      return app_state_coll
    elif name == service.user_state_collection:
      return user_state_coll
    elif name == service.root_collection:
      return sessions_coll
    return mock.MagicMock()

  mock_firestore_client.collection.side_effect = collection_side_effect

  app_doc = mock.MagicMock()
  app_doc.exists = False
  app_doc.to_dict.return_value = {}
  app_doc_ref = mock.MagicMock()
  app_state_coll.document.return_value = app_doc_ref
  app_doc_ref.get = mock.AsyncMock(return_value=app_doc)

  user_doc = mock.MagicMock()
  user_doc.exists = False
  user_doc.to_dict.return_value = {}
  user_app_doc = mock.MagicMock()
  user_state_coll.document.return_value = user_app_doc
  users_coll = mock.MagicMock()
  user_app_doc.collection.return_value = users_coll
  user_doc_ref = mock.MagicMock()
  users_coll.document.return_value = user_doc_ref
  user_doc_ref.get = mock.AsyncMock(return_value=user_doc)

  app_doc_in_root = mock.MagicMock()
  sessions_coll.document.return_value = app_doc_in_root
  users_coll = mock.MagicMock()
  app_doc_in_root.collection.return_value = users_coll
  user_doc_in_users = mock.MagicMock()
  users_coll.document.return_value = user_doc_in_users
  sessions_subcoll = mock.MagicMock()
  user_doc_in_users.collection.return_value = sessions_subcoll
  sessions_query = mock.MagicMock()
  sessions_subcoll.where.return_value = sessions_query
  sessions_query.get = mock.AsyncMock(return_value=[session_doc])

  response = await service.list_sessions(app_name=app_name, user_id=user_id)

  assert len(response.sessions) == 1
  assert response.sessions[0].last_update_time == update_time.timestamp()


@pytest.mark.asyncio
async def test_list_sessions_without_user_id(mock_firestore_client):
  service = FirestoreSessionService(client=mock_firestore_client)
  app_name = "test_app"

  session_doc = mock.MagicMock()
  session_doc.to_dict.return_value = {
      "id": "session1",
      "appName": app_name,
      "userId": "user1",
      "state": {"session_key": "session_val"},
      "updateTime": 1234567890.0,
  }

  mock_firestore_client.collection_group.return_value.where.return_value.get = (
      mock.AsyncMock(return_value=[session_doc])
  )

  app_state_coll = mock.MagicMock()
  user_state_coll = mock.MagicMock()

  def collection_side_effect(name):
    if name == service.app_state_collection:
      return app_state_coll
    elif name == service.user_state_collection:
      return user_state_coll
    return mock.MagicMock()

  mock_firestore_client.collection.side_effect = collection_side_effect

  app_doc = mock.MagicMock()
  app_doc.exists = True
  app_doc.to_dict.return_value = {
      "app_key": "app_val",
      "grid": [{"_adk_list": [1, 2]}],
  }
  app_doc_ref = mock.MagicMock()
  app_state_coll.document.return_value = app_doc_ref
  app_doc_ref.get = mock.AsyncMock(return_value=app_doc)

  user_doc = mock.MagicMock()
  user_doc.id = "user1"
  user_doc.exists = True
  user_doc.to_dict.return_value = {
      "user_key": "user_val",
      "grid": [{"_adk_list": [3, 4]}],
  }
  user_app_doc = mock.MagicMock()
  user_state_coll.document.return_value = user_app_doc
  users_coll = mock.MagicMock()
  user_app_doc.collection.return_value = users_coll
  user_doc_ref = mock.MagicMock()
  users_coll.document.return_value = user_doc_ref

  async def mock_get_all(refs):
    yield user_doc

  mock_firestore_client.get_all = mock_get_all

  response = await service.list_sessions(app_name=app_name)

  assert len(response.sessions) == 1
  session = response.sessions[0]
  assert session.id == "session1"
  assert session.state["app:app_key"] == "app_val"
  assert session.state["user:user_key"] == "user_val"
  assert session.state["app:grid"] == [[1, 2]]
  assert session.state["user:grid"] == [[3, 4]]
  assert session.last_update_time == 1234567890.0

  mock_firestore_client.collection_group.assert_called_once_with("sessions")
  where = mock_firestore_client.collection_group.return_value.where
  where.assert_called_once()
  assert _where_filter(where) == ("appName", "==", app_name)


@pytest.mark.asyncio
async def test_list_sessions_filters_other_apps(mock_firestore_client):
  service = FirestoreSessionService(client=mock_firestore_client)
  app_name = "test_app"

  session_doc = mock.MagicMock()
  session_doc.to_dict.return_value = {
      "id": "session1",
      "appName": app_name,
      "userId": "user1",
      "state": {"session_key": "session_val"},
  }

  mock_firestore_client.collection_group.return_value.where.return_value.get = (
      mock.AsyncMock(return_value=[session_doc])
  )

  app_state_coll = mock.MagicMock()
  user_state_coll = mock.MagicMock()

  def collection_side_effect(name):
    if name == service.app_state_collection:
      return app_state_coll
    elif name == service.user_state_collection:
      return user_state_coll
    return mock.MagicMock()

  mock_firestore_client.collection.side_effect = collection_side_effect

  app_doc = mock.MagicMock()
  app_doc.exists = True
  app_doc.to_dict.return_value = {"app_key": "app_val"}
  app_doc_ref = mock.MagicMock()
  app_state_coll.document.return_value = app_doc_ref
  app_doc_ref.get = mock.AsyncMock(return_value=app_doc)

  user_doc = mock.MagicMock()
  user_doc.id = "user1"
  user_doc.exists = True
  user_doc.to_dict.return_value = {"user_key": "user_val"}
  user_app_doc = mock.MagicMock()
  user_state_coll.document.return_value = user_app_doc
  users_coll = mock.MagicMock()
  user_app_doc.collection.return_value = users_coll
  user_doc_ref = mock.MagicMock()
  users_coll.document.return_value = user_doc_ref

  async def mock_get_all(refs):
    yield user_doc

  mock_firestore_client.get_all = mock_get_all

  response = await service.list_sessions(app_name=app_name)

  assert len(response.sessions) == 1
  assert response.sessions[0].id == "session1"
  assert response.sessions[0].app_name == app_name

  mock_firestore_client.collection_group.assert_called_once_with("sessions")
  where = mock_firestore_client.collection_group.return_value.where
  where.assert_called_once()
  assert _where_filter(where) == ("appName", "==", app_name)


@pytest.mark.asyncio
async def test_list_sessions_with_empty_user_id_returns_no_sessions(
    mock_firestore_client,
):
  """list_sessions(user_id="") returns no sessions without querying Firestore.

  The collection_group and get_all stubs serve the all-users path only, so the
  test fails if user_id="" falls through to it.
  """
  service = FirestoreSessionService(client=mock_firestore_client)
  other_user_session = _stored_snapshot({
      "id": "s-alice",
      "appName": "test_app",
      "userId": "alice",
      "state": {},
  })
  mock_firestore_client.collection_group.return_value.where.return_value.get = (
      mock.AsyncMock(return_value=[other_user_session])
  )

  async def mock_get_all(refs):
    for _ in refs:
      yield mock.MagicMock(exists=False)

  mock_firestore_client.get_all = mock_get_all

  response = await service.list_sessions(app_name="test_app", user_id="")

  assert response.sessions == []
  mock_firestore_client.collection_group.assert_not_called()
  mock_firestore_client.collection.assert_not_called()


@pytest.mark.asyncio
async def test_get_user_state_returns_stored_user_state(mock_firestore_client):
  """get_user_state returns the user_states document for the app and user."""
  service = FirestoreSessionService(client=mock_firestore_client)
  root_coll = mock_firestore_client.collection.return_value
  users_coll = root_coll.document.return_value.collection.return_value
  users_coll.document.return_value.get = mock.AsyncMock(
      return_value=_stored_snapshot(
          {"theme": "dark", "grid": [{"_adk_list": [1, 2]}]}
      )
  )

  state = await service.get_user_state(app_name="test_app", user_id="alice")

  assert state == {"theme": "dark", "grid": [[1, 2]]}
  mock_firestore_client.collection.assert_called_with("user_states")
  root_coll.document.assert_called_with("test_app")
  users_coll.document.assert_called_with("alice")


@pytest.mark.asyncio
async def test_get_user_state_is_empty_when_nothing_is_stored(
    mock_firestore_client,
):
  """get_user_state returns an empty dict for a user without stored state."""
  service = FirestoreSessionService(client=mock_firestore_client)

  state = await service.get_user_state(app_name="test_app", user_id="alice")

  assert state == {}


@pytest.mark.asyncio
async def test_create_session_already_exists(mock_firestore_client):
  service = FirestoreSessionService(client=mock_firestore_client)
  app_name = "test_app"
  user_id = "test_user"

  doc_snapshot = (
      mock_firestore_client.collection.return_value.document.return_value.collection.return_value.document.return_value.get.return_value
  )
  doc_snapshot.exists = True

  with mock.patch("google.cloud.firestore.async_transactional", lambda x: x):
    with pytest.raises(AlreadyExistsError):
      await service.create_session(
          app_name=app_name, user_id=user_id, session_id="existing_id"
      )


@pytest.mark.asyncio
async def test_get_session_with_config(mock_firestore_client):
  service = FirestoreSessionService(client=mock_firestore_client)
  app_name = "test_app"
  user_id = "test_user"
  session_id = "test_session"

  doc_snapshot = (
      mock_firestore_client.collection.return_value.document.return_value.collection.return_value.document.return_value.get.return_value
  )
  doc_snapshot.exists = True
  doc_snapshot.to_dict.return_value = {
      "id": session_id,
      "appName": app_name,
      "userId": user_id,
  }

  events_collection_ref = (
      mock_firestore_client.collection.return_value.document.return_value.collection.return_value.document.return_value.collection.return_value.document.return_value.collection.return_value
  )

  config = GetSessionConfig(after_timestamp=1234567890.0, num_recent_events=5)

  await service.get_session(
      app_name=app_name, user_id=user_id, session_id=session_id, config=config
  )

  events_collection_ref.where.assert_called_once()
  events_collection_ref.limit_to_last.assert_called_once_with(5)


@pytest.mark.asyncio
async def test_get_session_with_zero_recent_events(mock_firestore_client):
  """Requesting zero events returns none of them, not the whole transcript.

  Callers use a count of zero to check whether a session exists without
  paying for its history, so the events query must be skipped entirely.
  """
  service = FirestoreSessionService(client=mock_firestore_client)
  app_name = "test_app"
  user_id = "test_user"
  session_id = "test_session"

  doc_snapshot = (
      mock_firestore_client.collection.return_value.document.return_value.collection.return_value.document.return_value.get.return_value
  )
  doc_snapshot.exists = True
  doc_snapshot.to_dict.return_value = {
      "id": session_id,
      "appName": app_name,
      "userId": user_id,
  }

  events_collection_ref = (
      mock_firestore_client.collection.return_value.document.return_value.collection.return_value.document.return_value.collection.return_value.document.return_value.collection.return_value
  )
  stored_event_doc = mock.MagicMock()
  stored_event_doc.to_dict.return_value = {
      "event_data": (
          Event(invocation_id="inv", author="user").model_dump(mode="json")
      )
  }
  events_collection_ref.get = mock.AsyncMock(return_value=[stored_event_doc])

  session = await service.get_session(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      config=GetSessionConfig(num_recent_events=0),
  )

  assert session is not None
  assert session.events == []
  events_collection_ref.get.assert_not_called()
  events_collection_ref.limit_to_last.assert_not_called()


@contextlib.contextmanager
def _pinned_local_timezone(name: str):
  """Pins the process timezone for the duration of the block.

  ``time.tzset`` is POSIX-only, so on other platforms the block runs in the
  host zone instead. Restoring ``TZ`` without a second ``tzset`` would leave
  the C library pinned for the rest of the session, so both are undone.
  """
  if not hasattr(time, "tzset"):
    yield
    return
  previous = os.environ.get("TZ")
  os.environ["TZ"] = name
  time.tzset()
  try:
    yield
  finally:
    if previous is None:
      os.environ.pop("TZ", None)
    else:
      os.environ["TZ"] = previous
    time.tzset()


def _wire_epoch(value: datetime) -> float:
  """The epoch the Firestore client encodes for ``value``.

  The client reads a naive datetime as UTC rather than as local time, so a
  naive cursor lands on the wire shifted by the host's UTC offset.
  """
  if value.tzinfo is None:
    value = value.replace(tzinfo=timezone.utc)
  return value.timestamp()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "after_timestamp", [1234567890.0, 0.0], ids=["recent", "epoch"]
)
async def test_get_session_after_timestamp_cursor_is_utc_aware(
    mock_firestore_client, after_timestamp
):
  """The after_timestamp cursor must be an aware UTC datetime.

  Events are written with an aware UTC timestamp, so a naive local
  cursor is compared against them shifted by the host's UTC offset: it
  replays events west of UTC and silently drops them east of it.
  """
  service = FirestoreSessionService(client=mock_firestore_client)
  app_name = "test_app"
  user_id = "test_user"
  session_id = "test_session"

  doc_snapshot = (
      mock_firestore_client.collection.return_value.document.return_value.collection.return_value.document.return_value.get.return_value
  )
  doc_snapshot.exists = True
  doc_snapshot.to_dict.return_value = {
      "id": session_id,
      "appName": app_name,
      "userId": user_id,
  }

  events_collection_ref = (
      mock_firestore_client.collection.return_value.document.return_value.collection.return_value.document.return_value.collection.return_value.document.return_value.collection.return_value
  )

  # Pinned east of UTC so a naive cursor is skewed even on a UTC host.
  with _pinned_local_timezone("Asia/Tokyo"):
    await service.get_session(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id,
        config=GetSessionConfig(after_timestamp=after_timestamp),
    )

  events_collection_ref.where.assert_called_once()
  field, operator, cursor = _where_filter(events_collection_ref.where)
  assert (field, operator) == ("timestamp", ">=")
  assert cursor.utcoffset() == timedelta(0), f"cursor is not UTC: {cursor!r}"
  assert _wire_epoch(cursor) == after_timestamp


@pytest.mark.asyncio
async def test_delete_session_batching(mock_firestore_client):
  service = FirestoreSessionService(client=mock_firestore_client)
  app_name = "test_app"
  user_id = "test_user"
  session_id = "test_session"

  events_ref = (
      mock_firestore_client.collection.return_value.document.return_value.collection.return_value.document.return_value.collection.return_value.document.return_value.collection.return_value
  )

  dummy_docs = [mock.MagicMock() for _ in range(501)]

  async def to_async_iter(iterable):
    for item in iterable:
      yield item

  events_ref.stream.return_value = to_async_iter(dummy_docs)

  batch = mock_firestore_client.batch.return_value

  with mock.patch("google.cloud.firestore.async_transactional", lambda x: x):
    await service.delete_session(
        app_name=app_name, user_id=user_id, session_id=session_id
    )

  assert batch.commit.call_count == 2
  assert batch.delete.call_count == 501


@pytest.mark.asyncio
async def test_append_event_partial(mock_firestore_client):
  service = FirestoreSessionService(client=mock_firestore_client)

  session = Session(id="test_session", app_name="test_app", user_id="test_user")

  event = Event(invocation_id="test_inv", author="user", partial=True)

  result = await service.append_event(session, event)

  assert result == event
  mock_firestore_client.batch.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.asyncio
async def test_get_session_empty_data(mock_firestore_client):
  service = FirestoreSessionService(client=mock_firestore_client)
  app_name = "test_app"
  user_id = "test_user"
  session_id = "test_session"

  doc_snapshot = (
      mock_firestore_client.collection.return_value.document.return_value.collection.return_value.document.return_value.get.return_value
  )
  doc_snapshot.exists = True
  doc_snapshot.to_dict.return_value = {}

  session = await service.get_session(
      app_name=app_name, user_id=user_id, session_id=session_id
  )

  assert session is None


@pytest.mark.asyncio
async def test_list_sessions_missing_states(mock_firestore_client):
  service = FirestoreSessionService(client=mock_firestore_client)
  app_name = "test_app"
  user_id = "test_user"

  session_doc = mock.MagicMock()
  session_doc.to_dict.return_value = {
      "id": "session1",
      "appName": app_name,
      "userId": user_id,
      "state": {"session_key": "session_val"},
  }

  app_state_coll = mock.MagicMock()
  user_state_coll = mock.MagicMock()
  sessions_coll = mock.MagicMock()

  def collection_side_effect(name):
    if name == service.app_state_collection:
      return app_state_coll
    elif name == service.user_state_collection:
      return user_state_coll
    elif name == service.root_collection:
      return sessions_coll
    return mock.MagicMock()

  mock_firestore_client.collection.side_effect = collection_side_effect

  app_doc = mock.MagicMock()
  app_doc.exists = False
  app_doc_ref = mock.MagicMock()
  app_state_coll.document.return_value = app_doc_ref
  app_doc_ref.get = mock.AsyncMock(return_value=app_doc)

  user_doc = mock.MagicMock()
  user_doc.exists = False
  user_app_doc = mock.MagicMock()
  user_state_coll.document.return_value = user_app_doc
  users_coll = mock.MagicMock()
  user_app_doc.collection.return_value = users_coll
  user_doc_ref = mock.MagicMock()
  users_coll.document.return_value = user_doc_ref
  user_doc_ref.get = mock.AsyncMock(return_value=user_doc)

  app_doc_in_root = mock.MagicMock()
  sessions_coll.document.return_value = app_doc_in_root
  users_coll = mock.MagicMock()
  app_doc_in_root.collection.return_value = users_coll
  user_doc_in_users = mock.MagicMock()
  users_coll.document.return_value = user_doc_in_users
  sessions_subcoll = mock.MagicMock()
  user_doc_in_users.collection.return_value = sessions_subcoll
  sessions_query = mock.MagicMock()
  sessions_subcoll.where.return_value = sessions_query
  sessions_query.get = mock.AsyncMock(return_value=[session_doc])

  response = await service.list_sessions(app_name=app_name, user_id=user_id)

  assert len(response.sessions) == 1
  session = response.sessions[0]
  assert session.id == "session1"
  assert session.state["session_key"] == "session_val"
  assert "_app_app_key" not in session.state
  assert "_user_user_key" not in session.state


@pytest.mark.parametrize(
    "bad_user_id",
    [
        "alice/sessions/s",  # even number of '/': passes verify_path, injects
        "a/b/c/d",
        "..",
        "",
        "__reserved__",
        "____",
        "__x__",
    ],
)
@pytest.mark.asyncio
async def test_create_session_rejects_path_breaking_user_id(
    mock_firestore_client, bad_user_id
):
  """A user_id that would alter the Firestore document path is rejected."""
  service = FirestoreSessionService(client=mock_firestore_client)

  with mock.patch("google.cloud.firestore.async_transactional", lambda x: x):
    with pytest.raises(ValueError):
      await service.create_session(app_name="test_app", user_id=bad_user_id)


@pytest.mark.parametrize(
    "bad_session_id",
    [
        "x/sessions/y",  # even number of '/': passes verify_path, injects
        "s/users/other/sessions/s",
        "..",
        "__reserved__",
    ],
)
@pytest.mark.asyncio
async def test_create_session_rejects_path_breaking_session_id(
    mock_firestore_client, bad_session_id
):
  """A caller-supplied session_id that alters the document path is rejected."""
  service = FirestoreSessionService(client=mock_firestore_client)

  with mock.patch("google.cloud.firestore.async_transactional", lambda x: x):
    with pytest.raises(ValueError):
      await service.create_session(
          app_name="test_app", user_id="alice", session_id=bad_session_id
      )


@pytest.mark.asyncio
async def test_get_session_rejects_path_breaking_identity(
    mock_firestore_client,
):
  """Read paths validate identity components too."""
  service = FirestoreSessionService(client=mock_firestore_client)

  with pytest.raises(ValueError):
    await service.get_session(
        app_name="test_app", user_id="alice/sessions/s", session_id="s"
    )


@pytest.mark.asyncio
async def test_delete_session_rejects_path_breaking_identity(
    mock_firestore_client,
):
  """Delete paths validate identity components too."""
  service = FirestoreSessionService(client=mock_firestore_client)

  with pytest.raises(ValueError):
    await service.delete_session(
        app_name="test_app", user_id="alice", session_id="x/sessions/y"
    )


@pytest.mark.parametrize(
    "ok_identity",
    [
        "alice",
        "alice@example.com",  # email user_id (contains '.') must still work
        "user-123_abc",
        "a.b.c",
    ],
)
@pytest.mark.asyncio
async def test_create_session_accepts_normal_identity(
    mock_firestore_client, ok_identity
):
  """Legitimate identity components (including emails) are not rejected."""
  service = FirestoreSessionService(client=mock_firestore_client)

  with mock.patch("google.cloud.firestore.async_transactional", lambda x: x):
    session = await service.create_session(
        app_name="test_app", user_id=ok_identity
    )

  assert session.user_id == ok_identity
  assert session.id


@pytest.mark.asyncio
async def test_create_session_rejects_path_breaking_app_name(
    mock_firestore_client,
):
  """An app_name that would alter the Firestore document path is rejected."""
  service = FirestoreSessionService(client=mock_firestore_client)

  with mock.patch("google.cloud.firestore.async_transactional", lambda x: x):
    with pytest.raises(ValueError):
      await service.create_session(app_name="a/users/b", user_id="alice")


@pytest.mark.asyncio
async def test_list_sessions_rejects_path_breaking_user_id(
    mock_firestore_client,
):
  """Listing one user's sessions validates the user_id."""
  service = FirestoreSessionService(client=mock_firestore_client)

  with pytest.raises(ValueError):
    await service.list_sessions(app_name="test_app", user_id="alice/sessions/s")


@pytest.mark.asyncio
async def test_list_sessions_without_user_id_rejects_path_breaking_app_name(
    mock_firestore_client,
):
  """Listing all users' sessions still validates the app_name."""
  service = FirestoreSessionService(client=mock_firestore_client)

  with pytest.raises(ValueError):
    await service.list_sessions(app_name="a/users/b")

  mock_firestore_client.collection_group.assert_not_called()


@pytest.mark.asyncio
async def test_append_event_rejects_path_breaking_session_id(
    mock_firestore_client,
):
  """A session_id that reaches another session's event is rejected."""
  service = FirestoreSessionService(client=mock_firestore_client)
  session = Session(id="s/events/e", app_name="test_app", user_id="alice")
  event = Event(invocation_id="test_inv", author="user")

  with mock.patch("google.cloud.firestore.async_transactional", lambda x: x):
    with pytest.raises(ValueError):
      await service.append_event(session, event)

  mock_firestore_client.transaction.assert_not_called()


@pytest.mark.parametrize(
    ("app_name", "user_id"),
    [
        ("test_app", "alice/x/y"),
        ("a/users/b", "alice"),
    ],
)
@pytest.mark.asyncio
async def test_get_user_state_rejects_path_breaking_identity(
    mock_firestore_client, app_name, user_id
):
  """get_user_state validates the components of the user_states path."""
  service = FirestoreSessionService(client=mock_firestore_client)

  with pytest.raises(ValueError):
    await service.get_user_state(app_name=app_name, user_id=user_id)


@pytest.mark.parametrize(
    "short_underscore_id",
    [
        "__",  # too short to match __.*__
        "___",
        "__alice",
        "alice__",
    ],
)
@pytest.mark.asyncio
async def test_create_session_accepts_non_reserved_underscore_identity(
    mock_firestore_client, short_underscore_id
):
  """Underscore ids that do not fully match __.*__ are accepted."""
  service = FirestoreSessionService(client=mock_firestore_client)

  with mock.patch("google.cloud.firestore.async_transactional", lambda x: x):
    session = await service.create_session(
        app_name="test_app", user_id=short_underscore_id
    )

  assert session.user_id == short_underscore_id


def _has_nested_array(value: object, *, in_list: bool = False) -> bool:
  if isinstance(value, dict):
    return any(_has_nested_array(v) for v in value.values())
  if isinstance(value, (list, tuple, set, frozenset)):
    return in_list or any(_has_nested_array(v, in_list=True) for v in value)
  return False


_SENTINEL_ITEMS = [
    {"_adk_list": [1]},
    {"_adk_list": "x"},
    {"_adk_dict": {"_adk_list": [[2]]}},
]


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ([[1, 2], [3, 4]], [[1, 2], [3, 4]]),
        ([[[0.0, 1.0], [2.0, 3.0]]], [[[0.0, 1.0], [2.0, 3.0]]]),
        (((1, 2), {3}, frozenset({4})), [[1, 2], [3], [4]]),
        ([{"rows": [[1]]}], [{"rows": [[1]]}]),
        (_SENTINEL_ITEMS, _SENTINEL_ITEMS),
    ],
)
@pytest.mark.asyncio
async def test_create_session_round_trips_nested_lists_in_app_and_user_state(
    mock_firestore_client: mock.MagicMock, value: object, expected: object
) -> None:
  """Nested lists are stored without arrays in arrays and read back unchanged."""
  service = FirestoreSessionService(client=mock_firestore_client)
  app_ref = mock_firestore_client.collection.return_value.document.return_value
  user_ref = app_ref.collection.return_value.document.return_value
  session_ref = user_ref.collection.return_value.document.return_value
  stored = {"old": [{"_adk_list": [9]}]}
  app_ref.get = mock.AsyncMock(return_value=_stored_snapshot(stored))
  user_ref.get = mock.AsyncMock(return_value=_stored_snapshot(stored))

  with mock.patch.object(firestore, "async_transactional", lambda x: x):
    created = await service.create_session(
        app_name="test_app",
        user_id="test_user",
        session_id="s1",
        state={"app:v": value, "user:v": value},
    )

  transaction = mock_firestore_client.transaction.return_value
  written = {
      call.args[0]: call.args[1] for call in transaction.set.call_args_list
  }
  for ref in (app_ref, user_ref):
    assert not _has_nested_array(written[ref])
    assert written[ref]["old"] == stored["old"]
    ref.get = mock.AsyncMock(return_value=_stored_snapshot(written[ref]))
  session_ref.get = mock.AsyncMock(
      return_value=_stored_snapshot(written[session_ref])
  )
  loaded = await service.get_session(
      app_name="test_app", user_id="test_user", session_id="s1"
  )

  assert created.state["app:old"] == [[9]]
  assert created.state["user:old"] == [[9]]
  assert loaded is not None
  assert loaded.state["app:v"] == expected
  assert loaded.state["user:v"] == expected
  assert loaded.state["app:old"] == [[9]]


@pytest.mark.asyncio
async def test_append_event_round_trips_nested_lists(
    mock_firestore_client: mock.MagicMock,
) -> None:
  """Nested lists in event content and app and user state survive a write."""
  service = FirestoreSessionService(client=mock_firestore_client)
  session = Session(id="test_session", app_name="test_app", user_id="test_user")
  app_ref = mock_firestore_client.collection.return_value.document.return_value
  user_ref = app_ref.collection.return_value.document.return_value
  session_ref = user_ref.collection.return_value.document.return_value
  events_ref = session_ref.collection.return_value
  session_ref.get = mock.AsyncMock(
      return_value=_stored_snapshot({"revision": 0})
  )
  stored = {"old": [{"_adk_list": [9]}]}
  app_ref.get = mock.AsyncMock(return_value=_stored_snapshot(stored))
  user_ref.get = mock.AsyncMock(return_value=_stored_snapshot(stored))
  event = Event(
      invocation_id="test_inv",
      author="model",
      content=types.Content(
          role="model",
          parts=[
              types.Part.from_function_call(
                  name="rotate", args={"matrix": [[1, 2], [3, 4]]}
              )
          ],
      ),
      actions=EventActions(
          state_delta={"app:grid": [[5, 6]], "user:grid": [[7, 8]]}
      ),
  )

  with mock.patch.object(firestore, "async_transactional", lambda x: x):
    await service.append_event(session, event)

  transaction = mock_firestore_client.transaction.return_value
  written = {
      call.args[0]: call.args[1] for call in transaction.set.call_args_list
  }
  event_doc = written[events_ref.document.return_value]
  assert not _has_nested_array(event_doc)
  assert written[app_ref] == {
      "old": [{"_adk_list": [9]}],
      "grid": [{"_adk_list": [5, 6]}],
  }
  assert written[user_ref] == {
      "old": [{"_adk_list": [9]}],
      "grid": [{"_adk_list": [7, 8]}],
  }

  for ref in (app_ref, user_ref):
    ref.get = mock.AsyncMock(return_value=_stored_snapshot(written[ref]))
  events_ref.get = mock.AsyncMock(return_value=[_stored_snapshot(event_doc)])
  loaded = await service.get_session(
      app_name="test_app", user_id="test_user", session_id="test_session"
  )

  assert loaded is not None
  assert loaded.events == [event]
  assert loaded.state["app:grid"] == [[5, 6]]
  assert loaded.state["user:grid"] == [[7, 8]]


@pytest.mark.asyncio
async def test_get_user_state_reads_documents_written_before_list_wrapping(
    mock_firestore_client: mock.MagicMock,
) -> None:
  """Older state documents, including sentinel-named keys, read unchanged."""
  service = FirestoreSessionService(client=mock_firestore_client)
  users_coll = (
      mock_firestore_client.collection.return_value.document.return_value.collection.return_value
  )
  legacy = {
      "tags": ["a", "b"],
      "cfg": {"_adk_list": [1, 2]},
      "rows": [{"_adk_list": "raw"}, {"id": 1}],
  }
  users_coll.document.return_value.get = mock.AsyncMock(
      return_value=_stored_snapshot(legacy)
  )

  assert (
      await service.get_user_state(app_name="test_app", user_id="alice")
      == legacy
  )


_TRACKING_ENV_VARS = (
    "GOOGLE_CLOUD_AGENT_ENGINE_ID",
    "K_SERVICE",
    "CLOUD_RUN_JOB",
    "KUBERNETES_SERVICE_HOST",
    "FIRESTORE_EMULATOR_HOST",
)


def _clear_tracking_env(monkeypatch: pytest.MonkeyPatch) -> None:
  for name in _TRACKING_ENV_VARS:
    monkeypatch.delenv(name, raising=False)


def test_init_default_client_sets_adk_client_info(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Default client includes ADK framework and Firestore session user-agent."""
  _clear_tracking_env(monkeypatch)
  with mock.patch(
      "google.cloud.firestore.AsyncClient", autospec=True
  ) as mock_client_class:
    service = FirestoreSessionService()

  assert service.client is mock_client_class.return_value
  mock_client_class.assert_called_once()
  kwargs = mock_client_class.call_args.kwargs
  assert set(kwargs) == {"client_info"}
  client_info = kwargs["client_info"]
  assert isinstance(client_info, gapic_client_info.ClientInfo)
  assert client_info.user_agent == (
      f"google-adk/{version.__version__} "
      f"google-adk-firestore-session/{version.__version__}"
  )
  assert client_info.client_library_version == firestore.__version__
  assert client_info.gapic_version == firestore.__version__
  assert client_info.protobuf_runtime_version == google.protobuf.__version__
  assert client_info.to_user_agent().count("gl-python/") == 1


@pytest.mark.parametrize(
    ("env_var", "expected_tag"),
    [
        ("GOOGLE_CLOUD_AGENT_ENGINE_ID", "remote_reasoning_engine"),
        ("K_SERVICE", "cloud_run"),
        ("CLOUD_RUN_JOB", "cloud_run"),
        ("KUBERNETES_SERVICE_HOST", "k8s"),
    ],
)
def test_init_default_client_includes_runtime_tag(
    monkeypatch: pytest.MonkeyPatch,
    env_var: str,
    expected_tag: str,
) -> None:
  """Default client attaches the hosting runtime tag to google-adk."""
  _clear_tracking_env(monkeypatch)
  monkeypatch.setenv(env_var, "runtime-value")
  with mock.patch(
      "google.cloud.firestore.AsyncClient", autospec=True
  ) as mock_client_class:
    FirestoreSessionService()

  client_info = mock_client_class.call_args.kwargs["client_info"]
  assert client_info.user_agent == (
      f"google-adk/{version.__version__}+{expected_tag} "
      f"google-adk-firestore-session/{version.__version__}"
  )


def test_init_default_client_omits_runtime_tag_for_emulator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Default client drops the runtime tag when targeting the local emulator."""
  _clear_tracking_env(monkeypatch)
  monkeypatch.setenv("K_SERVICE", "my-service")
  monkeypatch.setenv("FIRESTORE_EMULATOR_HOST", "localhost:8080")
  with mock.patch(
      "google.cloud.firestore.AsyncClient", autospec=True
  ) as mock_client_class:
    FirestoreSessionService()

  client_info = mock_client_class.call_args.kwargs["client_info"]
  assert client_info.user_agent == (
      f"google-adk/{version.__version__} "
      f"google-adk-firestore-session/{version.__version__}"
  )


def test_init_default_client_ignores_scoped_client_label_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Scoped client labels are not persisted onto the long-lived client."""
  _clear_tracking_env(monkeypatch)
  with (
      _client_labels_utils.client_label_context(
          _client_labels_utils.EVAL_CLIENT_LABEL
      ),
      mock.patch(
          "google.cloud.firestore.AsyncClient", autospec=True
      ) as mock_client_class,
  ):
    FirestoreSessionService()

  client_info = mock_client_class.call_args.kwargs["client_info"]
  assert client_info.user_agent == (
      f"google-adk/{version.__version__} "
      f"google-adk-firestore-session/{version.__version__}"
  )


class _DeleteGuardFakeSnapshot:

  def __init__(self, exists: bool, data: dict[str, object] | None = None):
    self.exists = exists
    self._data = copy.deepcopy(data)

  def to_dict(self) -> dict[str, object] | None:
    return copy.deepcopy(self._data)


class _DeleteGuardFakeEventRef:

  def __init__(self, backend: "_DeleteGuardFakeBackend", event_id: str):
    self.backend = backend
    self.id = event_id


class _DeleteGuardFakeEventSnap:

  def __init__(self, reference: _DeleteGuardFakeEventRef):
    self.reference = reference


class _DeleteGuardFakeEventsCollection:

  def __init__(self, backend: "_DeleteGuardFakeBackend"):
    self.backend = backend

  def document(self, event_id: str) -> _DeleteGuardFakeEventRef:
    return _DeleteGuardFakeEventRef(self.backend, event_id)

  async def stream(self):
    self.backend.stream_calls += 1
    for event_id in list(self.backend.events):
      yield _DeleteGuardFakeEventSnap(self.document(event_id))


class _DeleteGuardFakeSessionRef:

  def __init__(self, backend: "_DeleteGuardFakeBackend"):
    self.backend = backend

  def collection(self, name: str) -> _DeleteGuardFakeEventsCollection:
    assert name == "events"
    return self.backend.event_collection

  async def get(self, transaction=None) -> _DeleteGuardFakeSnapshot:
    del transaction
    return _DeleteGuardFakeSnapshot(
        self.backend.session_exists, self.backend.session_doc
    )

  async def delete(self) -> None:
    self.backend.parent_delete_started.set()
    await self.backend.allow_parent_delete.wait()
    self.backend.session_exists = False
    self.backend.session_doc = None


class _DeleteGuardFakeGenericRef:

  def collection(self, name: str) -> "_DeleteGuardFakeGenericRef":
    del name
    return _DeleteGuardFakeGenericRef()

  def document(self, name: str) -> "_DeleteGuardFakeGenericRef":
    del name
    return _DeleteGuardFakeGenericRef()


class _DeleteGuardFakeCollection:

  def __init__(
      self, backend: "_DeleteGuardFakeBackend", path: tuple[str, ...] = ()
  ):
    self.backend = backend
    self.path = path

  def document(self, name: str):
    next_path = self.path + (name,)
    if next_path == (
        "adk-session",
        "app",
        "users",
        "user",
        "sessions",
        "session",
    ):
      return self.backend.session_ref
    if next_path[0] == "adk-session":
      return _DeleteGuardFakeCollection(self.backend, next_path)
    return _DeleteGuardFakeGenericRef()

  def collection(self, name: str) -> "_DeleteGuardFakeCollection":
    return _DeleteGuardFakeCollection(self.backend, self.path + (name,))


class _DeleteGuardFakeBatch:

  def __init__(self, backend: "_DeleteGuardFakeBackend"):
    self.backend = backend
    self.deletions: list[_DeleteGuardFakeEventRef] = []

  def delete(self, reference: _DeleteGuardFakeEventRef) -> None:
    self.deletions.append(reference)

  async def commit(self) -> None:
    for reference in self.deletions:
      self.backend.events.pop(reference.id, None)


class _DeleteGuardFakeTransaction:
  _max_attempts = 1
  _read_only = False

  def __init__(self, backend: "_DeleteGuardFakeBackend", number: int):
    self.backend = backend
    self.number = number
    self.updates: list[tuple[object, dict[str, object]]] = []
    self.sets: list[tuple[object, dict[str, object]]] = []
    self._id: str | None = None

  def _clean_up(self) -> None:
    self.updates.clear()
    self.sets.clear()

  async def _begin(self, retry_id=None) -> str:
    del retry_id
    self._id = f"txn-{self.number}"
    return self._id

  def update(self, reference: object, values: dict[str, object]) -> None:
    self.updates.append((reference, copy.deepcopy(values)))

  def set(self, reference: object, values: dict[str, object]) -> None:
    self.sets.append((reference, copy.deepcopy(values)))

  async def _commit(self) -> None:
    if self.backend.fail_delete_guard and self.number == 1:
      raise ServiceUnavailable("failed to mark session DELETING")
    for reference, values in self.updates:
      if reference is self.backend.session_ref:
        assert self.backend.session_doc is not None
        self.backend.session_doc.update(values)
    for reference, values in self.sets:
      if isinstance(reference, _DeleteGuardFakeEventRef):
        self.backend.events[reference.id] = copy.deepcopy(values)

  async def _rollback(self) -> None:
    self._clean_up()


class _DeleteGuardFakeBackend:

  def __init__(self, *, fail_delete_guard: bool, session_exists: bool = True):
    self.fail_delete_guard = fail_delete_guard
    self.session_exists = session_exists
    self.session_doc: dict[str, object] | None = (
        {"revision": 0} if session_exists else None
    )
    self.events: dict[str, dict[str, object]] = {
        "old-event": {"event_data": "old"}
    }
    self.stream_calls = 0
    self.parent_delete_started = asyncio.Event()
    self.allow_parent_delete = asyncio.Event()
    self.event_collection = _DeleteGuardFakeEventsCollection(self)
    self.session_ref = _DeleteGuardFakeSessionRef(self)
    self.transaction_count = 0

  def collection(self, name: str) -> _DeleteGuardFakeCollection:
    return _DeleteGuardFakeCollection(self, (name,))

  def batch(self) -> _DeleteGuardFakeBatch:
    return _DeleteGuardFakeBatch(self)

  def transaction(self) -> _DeleteGuardFakeTransaction:
    self.transaction_count += 1
    return _DeleteGuardFakeTransaction(self, self.transaction_count)


@pytest.mark.asyncio
async def test_delete_session_aborts_when_deleting_guard_fails():
  """A failed DELETING-guard transaction aborts delete_session without deleting."""
  backend = _DeleteGuardFakeBackend(fail_delete_guard=True)
  backend.allow_parent_delete.set()
  service = FirestoreSessionService(client=backend)

  with pytest.raises(
      ServiceUnavailable, match="failed to mark session DELETING"
  ):
    await service.delete_session(
        app_name="app", user_id="user", session_id="session"
    )

  assert backend.session_exists is True
  assert backend.session_doc == {"revision": 0}
  assert backend.stream_calls == 0
  assert list(backend.events) == ["old-event"]


@pytest.mark.asyncio
async def test_delete_session_guard_blocks_concurrent_append():
  """When the DELETING guard commits, a concurrent append fails and leaves no orphan."""
  backend = _DeleteGuardFakeBackend(fail_delete_guard=False)
  service = FirestoreSessionService(client=backend)
  session = Session(id="session", app_name="app", user_id="user")

  delete_task = asyncio.create_task(
      service.delete_session(
          app_name="app", user_id="user", session_id="session"
      )
  )
  await asyncio.wait_for(backend.parent_delete_started.wait(), timeout=2)
  assert not backend.events

  with pytest.raises(ValueError, match="currently being deleted"):
    await service.append_event(
        session,
        Event(id="new-event", invocation_id="invocation", author="user"),
    )

  backend.allow_parent_delete.set()
  await asyncio.wait_for(delete_task, timeout=2)

  assert backend.session_exists is False
  assert not backend.events


@pytest.mark.asyncio
async def test_delete_session_nonexistent_session_cleans_up_idempotently():
  """Deleting a missing session does not fail the guard and still sweeps events."""
  backend = _DeleteGuardFakeBackend(
      fail_delete_guard=False, session_exists=False
  )
  backend.allow_parent_delete.set()
  service = FirestoreSessionService(client=backend)

  await service.delete_session(
      app_name="app", user_id="user", session_id="session"
  )

  assert backend.session_exists is False
  assert backend.stream_calls == 1
  assert not backend.events
