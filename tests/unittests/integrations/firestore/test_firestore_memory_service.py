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

from unittest import mock

from google.adk import version
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.integrations.firestore.firestore_memory_service import FirestoreMemoryService
from google.adk.sessions.session import Session
from google.api_core.gapic_v1 import client_info as gapic_client_info
from google.cloud import firestore
from google.genai import types
import google.protobuf
import pytest


@pytest.fixture
def mock_firestore_client():
  client = mock.MagicMock()
  collection_ref = mock.MagicMock()
  client.collection.return_value = collection_ref

  collection_ref.where.return_value = collection_ref
  collection_ref.select.return_value = collection_ref

  doc_snapshot = mock.MagicMock()
  doc_snapshot.to_dict.return_value = {}

  collection_ref.get = mock.AsyncMock(return_value=[doc_snapshot])

  return client


def test_memory_service_is_importable_from_package():
  """FirestoreMemoryService can be imported from the integration package."""
  from google.adk.integrations import firestore as firestore_integration

  assert firestore_integration.FirestoreMemoryService is FirestoreMemoryService


def test_extract_keywords(mock_firestore_client):
  service = FirestoreMemoryService(client=mock_firestore_client)
  text = "The quick brown fox jumps over the lazy dog."
  keywords = service._extract_keywords(text)

  assert "the" not in keywords
  assert "over" not in keywords
  assert "quick" in keywords
  assert "brown" in keywords
  assert "fox" in keywords
  assert "jumps" in keywords
  assert "lazy" in keywords
  assert "dog" in keywords


@pytest.mark.asyncio
async def test_search_memory_empty_query(mock_firestore_client):
  service = FirestoreMemoryService(client=mock_firestore_client)
  response = await service.search_memory(
      app_name="test_app", user_id="test_user", query=""
  )
  assert not response.memories
  mock_firestore_client.collection.assert_not_called()


@pytest.mark.asyncio
async def test_search_memory_with_results(mock_firestore_client):
  service = FirestoreMemoryService(client=mock_firestore_client)
  app_name = "test_app"
  user_id = "test_user"
  query = "quick fox"

  doc_snapshot = mock_firestore_client.collection.return_value.where.return_value.where.return_value.where.return_value.get.return_value[
      0
  ]

  content = types.Content(parts=[types.Part.from_text(text="quick fox jumps")])

  doc_snapshot.to_dict.return_value = {
      "appName": app_name,
      "userId": user_id,
      "author": "user",
      "content": content.model_dump(exclude_none=True, mode="json"),
      "timestamp": 1234567890.0,
  }

  response = await service.search_memory(
      app_name=app_name, user_id=user_id, query=query
  )

  assert response.memories
  assert len(response.memories) == 1
  assert response.memories[0].author == "user"

  mock_firestore_client.collection.assert_called_with("memories")
  collection_ref = mock_firestore_client.collection.return_value

  assert collection_ref.get.await_count == 1
  assert collection_ref.where.call_count == 3
  filters = [
      (filt.field_path, filt.op_string, filt.value)
      for call in collection_ref.where.call_args_list
      if (filt := call.kwargs.get("filter")) is not None
  ]
  assert filters == [
      ("appName", "==", app_name),
      ("userId", "==", user_id),
      ("keywords", "array_contains_any", ["quick", "fox"]),
  ]


@pytest.mark.asyncio
async def test_search_memory_deduplication(mock_firestore_client):
  service = FirestoreMemoryService(client=mock_firestore_client)
  app_name = "test_app"
  user_id = "test_user"
  query = "quick fox"

  content = types.Content(parts=[types.Part.from_text(text="quick fox jumps")])

  doc_snapshot1 = mock.MagicMock()
  doc_snapshot1.to_dict.return_value = {
      "appName": app_name,
      "userId": user_id,
      "author": "user",
      "content": content.model_dump(exclude_none=True, mode="json"),
      "timestamp": 1234567890.0,
  }

  doc_snapshot2 = mock.MagicMock()
  doc_snapshot2.to_dict.return_value = {
      "appName": app_name,
      "userId": user_id,
      "author": "user",
      "content": content.model_dump(exclude_none=True, mode="json"),
      "timestamp": 1234567890.0,
  }

  get_mock = mock.AsyncMock(return_value=[doc_snapshot1, doc_snapshot2])

  mock_firestore_client.collection.return_value.where.return_value.where.return_value.where.return_value.get = (
      get_mock
  )

  response = await service.search_memory(
      app_name=app_name, user_id=user_id, query=query
  )

  assert response.memories
  assert len(response.memories) == 1
  assert response.memories[0].author == "user"


@pytest.mark.asyncio
async def test_search_memory_parsing_error(mock_firestore_client, caplog):
  service = FirestoreMemoryService(client=mock_firestore_client)
  app_name = "test_app"
  user_id = "test_user"
  query = "quick"

  doc_snapshot = mock_firestore_client.collection.return_value.where.return_value.where.return_value.where.return_value.get.return_value[
      0
  ]
  doc_snapshot.to_dict.return_value = {"content": "invalid_data"}

  response = await service.search_memory(
      app_name=app_name, user_id=user_id, query=query
  )

  assert not response.memories
  assert "Failed to parse memory entry" in caplog.text


@pytest.mark.asyncio
async def test_search_memory_only_stop_words(mock_firestore_client):
  service = FirestoreMemoryService(client=mock_firestore_client)
  response = await service.search_memory(
      app_name="test_app", user_id="test_user", query="the and or"
  )
  assert not response.memories
  mock_firestore_client.collection.assert_not_called()


@pytest.mark.asyncio
async def test_search_memory_propagates_query_error(mock_firestore_client):
  service = FirestoreMemoryService(client=mock_firestore_client)
  coll_ref = mock_firestore_client.collection.return_value
  coll_ref.get = mock.AsyncMock(side_effect=RuntimeError("Firestore failure"))

  with pytest.raises(RuntimeError, match="Firestore failure"):
    await service.search_memory(
        app_name="test_app", user_id="test_user", query="fox quick"
    )


def _unique_keywords(count: int) -> list[str]:
  return [
      f"kw{chr(ord('a') + i // 26)}{chr(ord('a') + i % 26)}"
      for i in range(count)
  ]


@pytest.mark.asyncio
async def test_search_memory_deduplicates_and_preserves_keyword_order(
    mock_firestore_client,
):
  service = FirestoreMemoryService(client=mock_firestore_client)
  await service.search_memory(
      app_name="test_app",
      user_id="test_user",
      query="the Fox quick fox AND Brown QUICK",
  )

  coll_ref = mock_firestore_client.collection.return_value
  assert coll_ref.get.await_count == 1
  keyword_filter = coll_ref.where.call_args_list[2].kwargs["filter"]
  assert keyword_filter.op_string == "array_contains_any"
  assert keyword_filter.value == ["fox", "quick", "brown"]


@pytest.mark.asyncio
@pytest.mark.parametrize("keyword_count", [30, 31, 200])
async def test_search_memory_caps_keywords_in_single_query(
    mock_firestore_client, keyword_count
):
  service = FirestoreMemoryService(client=mock_firestore_client)
  words = _unique_keywords(keyword_count)
  # Interleave stop words and duplicates so they do not consume the 30-word cap.
  query_tokens = []
  for word in words:
    query_tokens.extend(["the", word, word.upper(), "and"])

  await service.search_memory(
      app_name="test_app", user_id="test_user", query=" ".join(query_tokens)
  )

  coll_ref = mock_firestore_client.collection.return_value
  assert coll_ref.get.await_count == 1
  assert coll_ref.where.call_count == 3
  keyword_filter = coll_ref.where.call_args_list[2].kwargs["filter"]
  assert keyword_filter.field_path == "keywords"
  assert keyword_filter.op_string == "array_contains_any"
  assert keyword_filter.value == words[:30]


@pytest.mark.asyncio
async def test_search_memory_no_matching_docs(mock_firestore_client):
  service = FirestoreMemoryService(client=mock_firestore_client)
  coll_ref = mock_firestore_client.collection.return_value
  coll_ref.get.return_value = []

  response = await service.search_memory(
      app_name="test_app", user_id="test_user", query="quick"
  )

  assert not response.memories
  assert coll_ref.get.await_count == 1


@pytest.mark.asyncio
async def test_search_memory_skips_oversized_keywords(mock_firestore_client):
  service = FirestoreMemoryService(client=mock_firestore_client)
  exact = "a" * 1499
  too_long = "b" * 1500
  huge = "c" * 5000
  expected = [exact, *_unique_keywords(29)]
  query = " ".join([too_long, *expected, huge, "extra"])

  await service.search_memory(
      app_name="test_app", user_id="test_user", query=query
  )

  coll_ref = mock_firestore_client.collection.return_value
  assert coll_ref.get.await_count == 1
  keyword_filter = coll_ref.where.call_args_list[2].kwargs["filter"]
  assert keyword_filter.op_string == "array_contains_any"
  assert keyword_filter.value == expected


@pytest.mark.asyncio
async def test_search_memory_only_oversized_keywords(mock_firestore_client):
  service = FirestoreMemoryService(client=mock_firestore_client)
  response = await service.search_memory(
      app_name="test_app",
      user_id="test_user",
      query=f"{'a' * 1500} {'b' * 3000}",
  )

  assert not response.memories
  mock_firestore_client.collection.assert_not_called()


@pytest.mark.asyncio
async def test_add_session_to_memory_keeps_more_than_query_keyword_cap(
    mock_firestore_client,
):
  service = FirestoreMemoryService(client=mock_firestore_client)
  batch = _mock_batch(mock_firestore_client)
  words = _unique_keywords(45)
  session = Session(
      id="s1",
      app_name="test_app",
      user_id="test_user",
      events=[_text_event(" ".join(words), "e1")],
  )

  await service.add_session_to_memory(session)

  stored_keywords = set(batch.set.call_args.args[1]["keywords"])
  assert stored_keywords == set(words)


def test_init_default_client(monkeypatch: pytest.MonkeyPatch):
  """Default client includes ADK framework and Firestore memory user-agent."""
  for name in (
      "GOOGLE_CLOUD_AGENT_ENGINE_ID",
      "K_SERVICE",
      "CLOUD_RUN_JOB",
      "KUBERNETES_SERVICE_HOST",
      "FIRESTORE_EMULATOR_HOST",
  ):
    monkeypatch.delenv(name, raising=False)

  with mock.patch(
      "google.cloud.firestore.AsyncClient", autospec=True
  ) as mock_client_class:
    mock_instance = mock.MagicMock()
    mock_client_class.return_value = mock_instance

    service = FirestoreMemoryService()

    mock_client_class.assert_called_once()
    assert service.client == mock_instance
    kwargs = mock_client_class.call_args.kwargs
    assert set(kwargs) == {"client_info"}
    client_info = kwargs["client_info"]
    assert isinstance(client_info, gapic_client_info.ClientInfo)
    assert client_info.user_agent == (
        f"google-adk/{version.__version__} "
        f"google-adk-firestore-memory/{version.__version__}"
    )
    assert client_info.client_library_version == firestore.__version__
    assert client_info.gapic_version == firestore.__version__
    assert client_info.protobuf_runtime_version == google.protobuf.__version__
    assert client_info.to_user_agent().count("gl-python/") == 1


@pytest.mark.asyncio
async def test_add_session_to_memory(mock_firestore_client):
  service = FirestoreMemoryService(client=mock_firestore_client)

  from google.adk.sessions.session import Session

  session = Session(id="test_session", app_name="test_app", user_id="test_user")

  content = types.Content(parts=[types.Part.from_text(text="quick brown fox")])
  event = Event(
      invocation_id="test_inv",
      author="user",
      content=content,
      timestamp=1234567890.0,
  )
  session.events.append(event)

  batch = mock.MagicMock()
  mock_firestore_client.batch.return_value = batch
  batch.commit = mock.AsyncMock()

  doc_ref = mock.MagicMock()
  mock_firestore_client.collection.return_value.document.return_value = doc_ref

  await service.add_session_to_memory(session)

  mock_firestore_client.batch.assert_called_once()
  mock_firestore_client.collection.assert_called_with("memories")
  batch.set.assert_called_once()
  batch.commit.assert_called_once()

  args, kwargs = batch.set.call_args
  assert args[0] == doc_ref
  data = args[1]
  assert data["appName"] == "test_app"
  assert data["userId"] == "test_user"
  assert "quick" in data["keywords"]
  assert data["author"] == "user"
  assert data["timestamp"] == 1234567890.0


def _mock_batch(client):
  batch = mock.MagicMock()
  batch.commit = mock.AsyncMock()
  client.batch.return_value = batch
  return batch


@pytest.mark.asyncio
async def test_add_session_to_memory_keeps_thoughts_out(mock_firestore_client):
  """Keywords and stored content come only from non-thought parts."""
  service = FirestoreMemoryService(client=mock_firestore_client)
  batch = _mock_batch(mock_firestore_client)
  session = Session(id="s1", app_name="test_app", user_id="test_user")
  session.events.append(
      Event(
          invocation_id="inv",
          author="model",
          content=types.Content(
              role="model",
              parts=[
                  types.Part(
                      text="weighing the hidden escalation", thought=True
                  ),
                  types.Part.from_text(text="quick brown fox"),
              ],
          ),
      )
  )

  await service.add_session_to_memory(session)

  data = batch.set.call_args.args[1]
  assert set(data["keywords"]) == {"quick", "brown", "fox"}
  assert data["content"]["parts"] == [{"text": "quick brown fox"}]


@pytest.mark.asyncio
async def test_add_session_to_memory_skips_thought_only_events(
    mock_firestore_client,
):
  """An event whose only text is a thought is not stored."""
  service = FirestoreMemoryService(client=mock_firestore_client)
  batch = _mock_batch(mock_firestore_client)
  session = Session(id="s1", app_name="test_app", user_id="test_user")
  session.events.append(
      Event(
          invocation_id="inv",
          author="model",
          content=types.Content(
              role="model",
              parts=[types.Part(text="planning the reply", thought=True)],
          ),
      )
  )

  await service.add_session_to_memory(session)

  batch.set.assert_not_called()


@pytest.mark.asyncio
async def test_search_memory_drops_stored_thought_parts(mock_firestore_client):
  """Search results omit thought parts already stored in a memory."""
  service = FirestoreMemoryService(client=mock_firestore_client)
  doc_snapshot = mock_firestore_client.collection.return_value.get.return_value[
      0
  ]
  # A memory written before thoughts were filtered at ingest.
  content = types.Content(
      role="model",
      parts=[
          types.Part(text="weighing the hidden escalation", thought=True),
          types.Part.from_text(text="quick brown fox"),
      ],
  )
  doc_snapshot.to_dict.return_value = {
      "appName": "test_app",
      "userId": "test_user",
      "author": "model",
      "content": content.model_dump(exclude_none=True, mode="json"),
      "timestamp": 1234567890.0,
  }
  thought_only_snapshot = mock.MagicMock()
  thought_only_snapshot.to_dict.return_value = {
      **doc_snapshot.to_dict.return_value,
      "content": (
          types.Content(
              role="model",
              parts=[types.Part(text="the fox is a decoy", thought=True)],
          ).model_dump(exclude_none=True, mode="json")
      ),
  }
  mock_firestore_client.collection.return_value.get.return_value = [
      doc_snapshot,
      thought_only_snapshot,
  ]

  response = await service.search_memory(
      app_name="test_app", user_id="test_user", query="fox"
  )

  assert len(response.memories) == 1
  assert [p.text for p in response.memories[0].content.parts] == [
      "quick brown fox"
  ]


def _text_event(text, event_id):
  return Event(
      id=event_id,
      invocation_id="test_inv",
      author="user",
      content=types.Content(parts=[types.Part.from_text(text=text)]),
  )


def _written_doc_ids(client):
  memories = client.collection.return_value
  return [call.args[0] for call in memories.document.call_args_list]


@pytest.mark.asyncio
async def test_add_session_to_memory_twice_overwrites_instead_of_duplicating(
    mock_firestore_client,
):
  """Re-adding a session writes to the same memory documents as before."""
  from google.adk.sessions.session import Session

  service = FirestoreMemoryService(client=mock_firestore_client)
  mock_firestore_client.batch.return_value.commit = mock.AsyncMock()
  session = Session(
      id="s1",
      app_name="test_app",
      user_id="test_user",
      events=[
          _text_event("quick brown fox", "e1"),
          _text_event("lazy dog", "e2"),
      ],
  )

  await service.add_session_to_memory(session)
  first_ids = _written_doc_ids(mock_firestore_client)
  await service.add_session_to_memory(session)
  all_ids = _written_doc_ids(mock_firestore_client)

  assert len(set(first_ids)) == 2
  assert all_ids == first_ids + first_ids


@pytest.mark.asyncio
async def test_add_session_to_memory_records_the_session_id(
    mock_firestore_client,
):
  """Each memory document stores the ID of the session it came from."""
  from google.adk.sessions.session import Session

  service = FirestoreMemoryService(client=mock_firestore_client)
  batch = mock_firestore_client.batch.return_value
  batch.commit = mock.AsyncMock()
  session = Session(
      id="s1",
      app_name="test_app",
      user_id="test_user",
      events=[_text_event("quick brown fox", "e1")],
  )

  await service.add_session_to_memory(session)

  assert batch.set.call_args.args[1]["sessionId"] == "s1"


@pytest.mark.asyncio
async def test_same_session_id_for_different_users_does_not_collide(
    mock_firestore_client,
):
  """Users sharing a session ID get separate memory documents."""
  from google.adk.sessions.session import Session

  service = FirestoreMemoryService(client=mock_firestore_client)
  mock_firestore_client.batch.return_value.commit = mock.AsyncMock()
  event = _text_event("quick brown fox", "e1")

  for user_id in ("alice", "bob"):
    await service.add_session_to_memory(
        Session(id="s1", app_name="test_app", user_id=user_id, events=[event])
    )

  alice_id, bob_id = _written_doc_ids(mock_firestore_client)
  assert alice_id != bob_id


@pytest.mark.asyncio
async def test_add_events_to_memory_writes_the_given_events(
    mock_firestore_client,
):
  """add_events_to_memory stores each given event under the app and user."""
  service = FirestoreMemoryService(client=mock_firestore_client)
  batch = mock_firestore_client.batch.return_value
  batch.commit = mock.AsyncMock()

  await service.add_events_to_memory(
      app_name="test_app",
      user_id="test_user",
      session_id="s1",
      events=[_text_event("quick brown fox", "e1")],
  )

  data = batch.set.call_args.args[1]
  assert data["appName"] == "test_app"
  assert data["userId"] == "test_user"
  assert data["sessionId"] == "s1"
  assert "quick" in data["keywords"]


@pytest.mark.asyncio
async def test_add_events_to_memory_without_session_id(mock_firestore_client):
  """Events added without a session ID are stored with no session ID."""
  service = FirestoreMemoryService(client=mock_firestore_client)
  batch = mock_firestore_client.batch.return_value
  batch.commit = mock.AsyncMock()

  await service.add_events_to_memory(
      app_name="test_app",
      user_id="test_user",
      events=[_text_event("quick brown fox", "e1")],
  )

  assert batch.set.call_args.args[1]["sessionId"] is None
  batch.commit.assert_called_once()


@pytest.mark.asyncio
async def test_add_events_then_session_does_not_duplicate(
    mock_firestore_client,
):
  """An event added as a delta and later with its session keeps one entry."""
  from google.adk.sessions.session import Session

  service = FirestoreMemoryService(client=mock_firestore_client)
  mock_firestore_client.batch.return_value.commit = mock.AsyncMock()
  event = _text_event("quick brown fox", "e1")

  await service.add_events_to_memory(
      app_name="test_app", user_id="test_user", session_id="s1", events=[event]
  )
  await service.add_session_to_memory(
      Session(id="s1", app_name="test_app", user_id="test_user", events=[event])
  )

  delta_id, session_id = _written_doc_ids(mock_firestore_client)
  assert delta_id == session_id


@pytest.mark.asyncio
async def test_add_events_to_memory_deduplicates_repeated_event_ids(
    mock_firestore_client,
):
  """Repeated event IDs in one call write once, avoiding duplicate batch writes."""
  service = FirestoreMemoryService(client=mock_firestore_client)
  batch = mock_firestore_client.batch.return_value
  batch.commit = mock.AsyncMock()

  await service.add_events_to_memory(
      app_name="test_app",
      user_id="test_user",
      session_id="s1",
      events=[
          _text_event("quick brown fox", "e1"),
          _text_event("quick brown fox again", "e1"),
      ],
  )

  assert len(_written_doc_ids(mock_firestore_client)) == 1
  assert batch.set.call_count == 1


@pytest.mark.asyncio
async def test_add_session_to_memory_deduplicates_repeated_event_ids(
    mock_firestore_client,
):
  """A session with repeated event IDs writes each event once."""
  from google.adk.sessions.session import Session

  service = FirestoreMemoryService(client=mock_firestore_client)
  batch = mock_firestore_client.batch.return_value
  batch.commit = mock.AsyncMock()
  session = Session(
      id="s1",
      app_name="test_app",
      user_id="test_user",
      events=[
          _text_event("quick brown fox", "e1"),
          _text_event("lazy dog", "e1"),
      ],
  )

  await service.add_session_to_memory(session)

  assert len(_written_doc_ids(mock_firestore_client)) == 1
  assert batch.set.call_count == 1


@pytest.mark.asyncio
async def test_add_session_to_memory_no_events(mock_firestore_client):
  service = FirestoreMemoryService(client=mock_firestore_client)

  from google.adk.sessions.session import Session

  session = Session(id="test_session", app_name="test_app", user_id="test_user")

  batch = mock.MagicMock()
  mock_firestore_client.batch.return_value = batch

  await service.add_session_to_memory(session)

  mock_firestore_client.batch.assert_called_once()
  batch.set.assert_not_called()
  batch.commit.assert_not_called()


@pytest.mark.asyncio
async def test_add_session_to_memory_no_keywords(mock_firestore_client):
  service = FirestoreMemoryService(client=mock_firestore_client)

  from google.adk.sessions.session import Session

  session = Session(id="test_session", app_name="test_app", user_id="test_user")

  content = types.Content(parts=[types.Part.from_text(text="the and or")])
  event = Event(invocation_id="test_inv", author="user", content=content)
  session.events.append(event)

  batch = mock.MagicMock()
  mock_firestore_client.batch.return_value = batch

  await service.add_session_to_memory(session)

  mock_firestore_client.batch.assert_called_once()
  batch.set.assert_not_called()
  batch.commit.assert_not_called()


@pytest.mark.asyncio
async def test_add_session_to_memory_commit_error(mock_firestore_client):
  service = FirestoreMemoryService(client=mock_firestore_client)

  from google.adk.sessions.session import Session

  session = Session(id="test_session", app_name="test_app", user_id="test_user")

  content = types.Content(parts=[types.Part.from_text(text="quick brown fox")])
  event = Event(invocation_id="test_inv", author="user", content=content)
  session.events.append(event)

  batch = mock.MagicMock()
  mock_firestore_client.batch.return_value = batch
  batch.commit = mock.AsyncMock(
      side_effect=Exception("Firestore commit failed")
  )

  with pytest.raises(Exception, match="Firestore commit failed"):
    await service.add_session_to_memory(session)


@pytest.mark.asyncio
async def test_add_session_to_memory_exceeds_batch_limit(mock_firestore_client):
  service = FirestoreMemoryService(client=mock_firestore_client)

  from google.adk.sessions.session import Session

  session = Session(id="test_session", app_name="test_app", user_id="test_user")

  for i in range(501):
    content = types.Content(
        parts=[types.Part.from_text(text=f"event keyword {i}")]
    )
    event = Event(
        invocation_id=f"test_inv_{i}",
        author="user",
        content=content,
        timestamp=1234567890.0 + i,
    )
    session.events.append(event)

  batch1 = mock.MagicMock()
  batch2 = mock.MagicMock()
  batch1.commit = mock.AsyncMock()
  batch2.commit = mock.AsyncMock()
  mock_firestore_client.batch.side_effect = [batch1, batch2]

  await service.add_session_to_memory(session)

  assert mock_firestore_client.batch.call_count == 2
  assert batch1.set.call_count == 500
  batch1.commit.assert_called_once()
  assert batch2.set.call_count == 1
  batch2.commit.assert_called_once()


@pytest.mark.asyncio
async def test_add_session_to_memory_skips_rewound_events(
    mock_firestore_client,
):
  """Turns a rewind took back are not written to the memories collection."""
  service = FirestoreMemoryService(client=mock_firestore_client)

  session = Session(id="test_session", app_name="test_app", user_id="test_user")
  session.events += [
      Event(
          id="kept",
          invocation_id="inv_kept",
          author="user",
          content=types.Content(parts=[types.Part.from_text(text="paris")]),
      ),
      Event(
          id="rewound",
          invocation_id="inv_rewound",
          author="user",
          content=types.Content(parts=[types.Part.from_text(text="baker")]),
      ),
      Event(
          invocation_id="inv_rewind",
          author="user",
          actions=EventActions(rewind_before_invocation_id="inv_rewound"),
      ),
  ]
  batch = mock.MagicMock()
  mock_firestore_client.batch.return_value = batch
  batch.commit = mock.AsyncMock()

  await service.add_session_to_memory(session)

  keywords = [call.args[1]["keywords"] for call in batch.set.call_args_list]
  assert keywords == [["paris"]]


def _ref_per_doc_id(client):
  """Gives each memory document ID its own ref, keyed by the ID."""
  refs = {}
  client.collection.return_value.document.side_effect = (
      lambda doc_id: refs.setdefault(doc_id, mock.MagicMock(name=doc_id))
  )
  return refs


@pytest.mark.asyncio
async def test_add_session_to_memory_deletes_previously_stored_rewound_events(
    mock_firestore_client,
):
  """A turn memorized before it was rewound is deleted on the next add."""
  service = FirestoreMemoryService(client=mock_firestore_client)
  batch = mock_firestore_client.batch.return_value
  batch.commit = mock.AsyncMock()
  refs = _ref_per_doc_id(mock_firestore_client)
  rewound = _text_event("baker", "rewound")
  rewound.invocation_id = "inv_rewound"
  session = Session(
      id="s1",
      app_name="test_app",
      user_id="test_user",
      events=[_text_event("paris", "kept"), rewound],
  )
  await service.add_session_to_memory(session)
  kept_id, rewound_id = _written_doc_ids(mock_firestore_client)

  session.events.append(
      Event(
          invocation_id="inv_rewind",
          author="user",
          actions=EventActions(rewind_before_invocation_id="inv_rewound"),
      )
  )
  await service.add_session_to_memory(session)

  deleted = [call.args[0] for call in batch.delete.call_args_list]
  assert refs[rewound_id] in deleted
  assert refs[kept_id] not in deleted


@pytest.mark.asyncio
async def test_add_session_to_memory_keeps_turns_outside_a_truncated_session(
    mock_firestore_client,
):
  """Turns missing from a session loaded with num_recent_events stay stored."""
  service = FirestoreMemoryService(client=mock_firestore_client)
  batch = mock_firestore_client.batch.return_value
  batch.commit = mock.AsyncMock()
  refs = _ref_per_doc_id(mock_firestore_client)
  older = _text_event("paris", "older")
  recent = _text_event("london", "recent")
  session = Session(
      id="s1", app_name="test_app", user_id="test_user", events=[older, recent]
  )
  await service.add_session_to_memory(session)
  memories = mock_firestore_client.collection.return_value
  memories.stream.return_value.__aiter__.return_value = [
      mock.MagicMock(id=doc_id, reference=ref) for doc_id, ref in refs.items()
  ]

  session.events = [recent]
  await service.add_session_to_memory(session)

  batch.delete.assert_not_called()


def _rewind_event(rewound_invocation_id):
  return Event(
      invocation_id="inv_rewind",
      author="user",
      actions=EventActions(rewind_before_invocation_id=rewound_invocation_id),
  )


@pytest.mark.asyncio
@pytest.mark.parametrize("ingestion", ["events", "session"])
async def test_rewind_deletes_turns_added_as_events(
    mock_firestore_client, ingestion
):
  """A later rewind deletes stored turns, sent as events or with its session."""
  service = FirestoreMemoryService(client=mock_firestore_client)
  batch = mock_firestore_client.batch.return_value
  batch.commit = mock.AsyncMock()
  refs = _ref_per_doc_id(mock_firestore_client)
  kept = _text_event("paris", "kept")
  rewound = _text_event("baker", "rewound")
  rewound.invocation_id = "inv_rewound"
  await service.add_events_to_memory(
      app_name="test_app",
      user_id="test_user",
      session_id="s1",
      events=[kept, rewound],
  )
  kept_id, rewound_id = _written_doc_ids(mock_firestore_client)
  mock_firestore_client.collection.return_value.get.return_value = [
      mock.MagicMock(
          reference=call.args[0], **{"to_dict.return_value": call.args[1]}
      )
      for call in batch.set.call_args_list
  ]
  rewind = _rewind_event("inv_rewound")

  if ingestion == "session":
    await service.add_session_to_memory(
        Session(
            id="s1",
            app_name="test_app",
            user_id="test_user",
            events=[kept, rewound, rewind],
        )
    )
  else:
    await service.add_events_to_memory(
        app_name="test_app",
        user_id="test_user",
        session_id="s1",
        events=[rewind],
    )

  deleted = [call.args[0] for call in batch.delete.call_args_list]
  assert refs[rewound_id] in deleted
  assert refs[kept_id] not in deleted


@pytest.mark.asyncio
async def test_rewind_deletes_only_turns_from_the_rewound_one_to_itself(
    mock_firestore_client,
):
  """A rewind deletes only the turns it took back, stored or sent with it."""
  service = FirestoreMemoryService(client=mock_firestore_client)
  batch = mock_firestore_client.batch.return_value
  batch.commit = mock.AsyncMock()
  memories = mock_firestore_client.collection.return_value
  memories.document.return_value = "sent"
  memories.get.return_value = [
      mock.MagicMock(
          reference=name,
          **{
              "to_dict.return_value": {
                  "invocationId": f"inv_{name}",
                  "timestamp": timestamp,
              }
          },
      )
      for name, timestamp in [
          ("kept", 1.0),
          ("rewound", 2.0),
          ("later", 2.5),
          ("after", 4.0),
      ]
  ]
  sent = _text_event("rome", "sent")
  sent.invocation_id = "inv_sent"
  sent.timestamp = 2.7
  rewind = _rewind_event("inv_rewound")
  rewind.timestamp = 3.0

  await service.add_events_to_memory(
      app_name="test_app",
      user_id="test_user",
      session_id="s1",
      events=[sent, rewind],
  )

  deleted = [call.args[0] for call in batch.delete.call_args_list]
  assert sorted(deleted) == ["later", "rewound", "sent"]
  filters = [call.kwargs["filter"] for call in memories.where.call_args_list]
  assert {(f.field_path, f.op_string, f.value) for f in filters} == {
      ("appName", "==", "test_app"),
      ("userId", "==", "test_user"),
      ("sessionId", "==", "s1"),
  }
  memories.select.assert_called_once_with(["invocationId", "timestamp"])


@pytest.mark.asyncio
async def test_rewind_in_the_same_call_skips_the_turns_it_took_back(
    mock_firestore_client,
):
  """A rewind sent with the turns it took back keeps them out of memory."""
  service = FirestoreMemoryService(client=mock_firestore_client)
  batch = mock_firestore_client.batch.return_value
  batch.commit = mock.AsyncMock()
  rewound = _text_event("baker", "rewound")
  rewound.invocation_id = "inv_rewound"

  await service.add_events_to_memory(
      app_name="test_app",
      user_id="test_user",
      session_id="s1",
      events=[
          _text_event("paris", "kept"),
          rewound,
          _rewind_event("inv_rewound"),
      ],
  )

  keywords = [call.args[1]["keywords"] for call in batch.set.call_args_list]
  assert keywords == [["paris"]]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "session_id, events",
    [
        ("s1", [_text_event("paris", "kept")]),
        (None, [_rewind_event("inv_rewound")]),
    ],
    ids=["no_rewind", "no_session_id"],
)
async def test_add_events_to_memory_reads_stored_turns_only_for_a_rewind(
    mock_firestore_client, session_id, events
):
  """Stored turns are read only for a rewind sent with a session ID."""
  service = FirestoreMemoryService(client=mock_firestore_client)
  mock_firestore_client.batch.return_value.commit = mock.AsyncMock()

  await service.add_events_to_memory(
      app_name="test_app",
      user_id="test_user",
      session_id=session_id,
      events=events,
  )

  mock_firestore_client.collection.return_value.get.assert_not_called()
