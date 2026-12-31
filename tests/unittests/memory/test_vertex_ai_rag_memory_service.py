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
import json
import logging
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.memory.vertex_ai_rag_memory_service import _build_source_display_name
from google.adk.memory.vertex_ai_rag_memory_service import _MAX_RAG_FILE_PAGES
from google.adk.memory.vertex_ai_rag_memory_service import _SOURCE_DISPLAY_NAME_PREFIX
from google.adk.memory.vertex_ai_rag_memory_service import VertexAiRagMemoryService
from google.adk.sessions.session import Session
from google.genai import types
import pytest
from pytest_mock import MockerFixture


def _rag_context(source_display_name: str, text: str) -> SimpleNamespace:
  return SimpleNamespace(
      source_display_name=source_display_name,
      text=json.dumps({"author": "user", "timestamp": 1, "text": text}),
  )


def _rag_file(rag_file_id: str, source_display_name: str) -> SimpleNamespace:
  # A listing entry reports the full resource name, not the bare file id.
  return SimpleNamespace(
      name=(
          "projects/test-project/locations/us-central1/ragCorpora/1/ragFiles/"
          + rag_file_id
      ),
      display_name=source_display_name,
  )


def _memory_texts(response) -> list[str]:
  return [memory.content.parts[0].text for memory in response.memories]


def _retrieved_store(fake_client) -> types.VertexRagStore:
  return fake_client.rag.retrieve_contexts.call_args.kwargs["vertex_rag_store"]


def _async_client(mocker):
  """A client on the SDK async surface, where every RAG call is awaited."""
  fake_client = mocker.Mock()
  fake_client.aclose = mocker.AsyncMock()
  fake_client.rag.list_files = mocker.AsyncMock()
  fake_client.rag.retrieve_contexts = mocker.AsyncMock()
  fake_client.rag.upload_file = mocker.AsyncMock()
  return fake_client


def _unlistable_client(mocker):
  """A client for the tests that exercise the unscoped retrieval path."""
  fake_client = _async_client(mocker)
  fake_client.rag.list_files.side_effect = PermissionError("cannot list files")
  return fake_client


def _session() -> Session:
  return Session(
      app_name="demo.app",
      user_id="alice.smith",
      id="session.secret",
      last_update_time=1,
      events=[
          Event(
              id="event-1",
              author="user",
              timestamp=1,
              content=types.Content(
                  parts=[types.Part(text="sensitive memory")]
              ),
          )
      ],
  )


@pytest.fixture(name="temp_dir")
def _temp_dir(tmp_path, monkeypatch):
  """Redirects NamedTemporaryFile so a leaked transcript is observable."""
  monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
  return tmp_path


@pytest.mark.asyncio
@pytest.mark.parametrize("configured_top_k", [7, None])
async def test_search_memory_forwards_similarity_top_k(
    mocker: MockerFixture,
    configured_top_k: int | None,
) -> None:
  memory_service = VertexAiRagMemoryService(
      rag_corpus="unused",
      similarity_top_k=configured_top_k,
  )
  fake_client = _unlistable_client(mocker)
  fake_client.rag.retrieve_contexts.return_value = SimpleNamespace(
      contexts=SimpleNamespace(contexts=[])
  )
  mocker.patch(
      "agentplatform.Client", return_value=mocker.Mock(aio=fake_client)
  )

  await memory_service.search_memory(
      app_name="demo", user_id="alice", query="memory"
  )

  fake_client.rag.retrieve_contexts.assert_awaited_once()
  kwargs = fake_client.rag.retrieve_contexts.call_args.kwargs
  assert kwargs["query"].similarity_top_k == configured_top_k
  # retrieveContexts reads top-k from the query; sending it on the store
  # would put an undefined field on the request.
  assert kwargs["vertex_rag_store"].similarity_top_k is None


@pytest.mark.asyncio
async def test_search_memory_scopes_retrieval_to_tenant_files(mocker):
  """Ranking happens over only the requesting app and user's files."""
  memory_service = VertexAiRagMemoryService(
      rag_corpus="corpus", similarity_top_k=5
  )

  fake_client = _async_client(mocker)
  fake_client.rag.list_files.side_effect = [
      SimpleNamespace(
          rag_files=[
              _rag_file(
                  "alice-1",
                  _build_source_display_name("demo", "alice", "session-1"),
              ),
              _rag_file(
                  "bob-1",
                  _build_source_display_name("demo", "bob", "session-2"),
              ),
          ],
          next_page_token="page-2",
      ),
      SimpleNamespace(
          rag_files=[
              _rag_file("alice-2", "demo.alice.legacy-session"),
              _rag_file(
                  "other-app-1",
                  _build_source_display_name("other", "alice", "session-3"),
              ),
          ],
          next_page_token=None,
      ),
  ]
  fake_client.rag.retrieve_contexts.return_value = SimpleNamespace(
      contexts=SimpleNamespace(
          contexts=[
              _rag_context(
                  _build_source_display_name("demo", "alice", "session-1"),
                  "ALICE_MEMORY",
              )
          ]
      )
  )
  mocker.patch(
      "agentplatform.Client", return_value=mocker.Mock(aio=fake_client)
  )

  response = await memory_service.search_memory(
      app_name="demo", user_id="alice", query="memory"
  )

  assert _memory_texts(response) == ["ALICE_MEMORY"]
  retrieve_kwargs = fake_client.rag.retrieve_contexts.call_args.kwargs
  scoped_store = retrieve_kwargs["vertex_rag_store"]
  scoped_resources = scoped_store.rag_resources
  assert [resource.rag_corpus for resource in scoped_resources] == ["corpus"]
  assert scoped_resources[0].rag_file_ids == ["alice-1", "alice-2"]
  # Rebuilding the store keeps top-k on the query and off the store.
  assert retrieve_kwargs["query"].similarity_top_k == 5
  assert scoped_store.similarity_top_k is None
  assert fake_client.rag.list_files.await_count == 2
  assert (
      fake_client.rag.list_files.call_args_list[1].kwargs["config"].page_token
      == "page-2"
  )


@pytest.mark.asyncio
async def test_search_memory_skips_retrieval_without_tenant_files(mocker):
  memory_service = VertexAiRagMemoryService(rag_corpus="corpus")

  fake_client = _async_client(mocker)
  fake_client.rag.list_files.return_value = SimpleNamespace(
      rag_files=[
          _rag_file(
              "bob-1",
              _build_source_display_name("demo", "bob", "session-2"),
          )
      ],
      next_page_token=None,
  )
  mocker.patch(
      "agentplatform.Client", return_value=mocker.Mock(aio=fake_client)
  )

  response = await memory_service.search_memory(
      app_name="demo", user_id="alice", query="memory"
  )

  assert response.memories == []
  fake_client.rag.retrieve_contexts.assert_not_awaited()


@pytest.mark.asyncio
async def test_search_memory_retrieves_unscoped_when_listing_fails(mocker):
  """A deployment that cannot list files still retrieves its own memories."""
  memory_service = VertexAiRagMemoryService(rag_corpus="corpus")

  fake_client = _unlistable_client(mocker)
  fake_client.rag.retrieve_contexts.return_value = SimpleNamespace(
      contexts=SimpleNamespace(
          contexts=[
              _rag_context(
                  _build_source_display_name("demo", "alice", "session-1"),
                  "ALICE_MEMORY",
              ),
              _rag_context(
                  _build_source_display_name("demo", "bob", "session-2"),
                  "BOB_MEMORY",
              ),
          ]
      )
  )
  mocker.patch(
      "agentplatform.Client", return_value=mocker.Mock(aio=fake_client)
  )

  response = await memory_service.search_memory(
      app_name="demo", user_id="alice", query="memory"
  )

  assert _memory_texts(response) == ["ALICE_MEMORY"]
  assert _retrieved_store(fake_client).rag_resources[0].rag_file_ids is None


@pytest.mark.asyncio
async def test_search_memory_retrieves_unscoped_when_corpus_is_too_large(
    mocker, caplog
):
  """Listing is capped so search cost stays independent of corpus size."""
  memory_service = VertexAiRagMemoryService(rag_corpus="corpus")

  fake_client = _async_client(mocker)
  fake_client.rag.list_files.return_value = SimpleNamespace(
      rag_files=[
          _rag_file(
              "alice-1",
              _build_source_display_name("demo", "alice", "session-1"),
          )
      ],
      next_page_token="another-page",
  )
  fake_client.rag.retrieve_contexts.return_value = SimpleNamespace(
      contexts=SimpleNamespace(contexts=[])
  )
  mocker.patch(
      "agentplatform.Client", return_value=mocker.Mock(aio=fake_client)
  )

  with caplog.at_level(logging.WARNING):
    await memory_service.search_memory(
        app_name="demo", user_id="alice", query="memory"
    )

  assert fake_client.rag.list_files.await_count == _MAX_RAG_FILE_PAGES
  assert _retrieved_store(fake_client).rag_resources[0].rag_file_ids is None
  assert "not scoped to the requesting app and user" in caplog.text


@pytest.mark.asyncio
async def test_search_memory_rejects_ambiguous_legacy_display_names(mocker):
  """Ensures dotted user IDs cannot match another user's legacy memory."""
  memory_service = VertexAiRagMemoryService(rag_corpus="unused")

  fake_client = _unlistable_client(mocker)
  fake_client.rag.retrieve_contexts.return_value = SimpleNamespace(
      contexts=SimpleNamespace(
          contexts=[
              _rag_context(
                  "demo.alice.smith.session_secret",
                  "SECRET_FROM_ALICE_SMITH",
              ),
              _rag_context(
                  _build_source_display_name("demo", "alice", "session_ok"),
                  "NORMAL_ALICE_MEMORY",
              ),
              _rag_context(
                  "demo.alice.legacy_session",
                  "LEGACY_ALICE_MEMORY",
              ),
              _rag_context("demo.bob.session_other", "BOB_MEMORY"),
          ]
      )
  )

  mocker.patch(
      "agentplatform.Client", return_value=mocker.Mock(aio=fake_client)
  )

  response = await memory_service.search_memory(
      app_name="demo", user_id="alice", query="secret"
  )

  texts = [memory.content.parts[0].text for memory in response.memories]
  assert texts == ["NORMAL_ALICE_MEMORY", "LEGACY_ALICE_MEMORY"]


@pytest.mark.asyncio
async def test_add_and_search_memory_uses_unambiguous_display_names(
    mocker, temp_dir
):
  memory_service = VertexAiRagMemoryService(rag_corpus="unused")

  fake_client = _unlistable_client(mocker)
  client_cls = mocker.patch(
      "agentplatform.Client", return_value=mocker.Mock(aio=fake_client)
  )

  await memory_service.add_session_to_memory(_session())

  display_name = fake_client.rag.upload_file.call_args.kwargs["display_name"]
  assert display_name.startswith(_SOURCE_DISPLAY_NAME_PREFIX)
  assert display_name != "demo.app.alice.smith.session.secret"

  fake_client.rag.retrieve_contexts.return_value = SimpleNamespace(
      contexts=SimpleNamespace(
          contexts=[_rag_context(display_name, "sensitive memory")]
      )
  )

  response = await memory_service.search_memory(
      app_name="demo.app", user_id="alice.smith", query="sensitive"
  )

  assert [memory.content.parts[0].text for memory in response.memories] == [
      "sensitive memory"
  ]
  client_cls.assert_called_once()
  fake_client.aclose.assert_not_awaited()
  assert not list(temp_dir.iterdir())


@pytest.mark.asyncio
async def test_add_session_upload_does_not_block_event_loop(mocker, temp_dir):
  upload_started = asyncio.Event()
  allow_upload_to_finish = asyncio.Event()
  uploaded_path: str | None = None

  async def upload_file(*, path: str, **_kwargs: object) -> None:
    nonlocal uploaded_path
    uploaded_path = path
    upload_started.set()
    await allow_upload_to_finish.wait()

  fake_client = mocker.Mock()
  fake_client.rag.upload_file = mocker.AsyncMock(side_effect=upload_file)
  mocker.patch(
      "agentplatform.Client", return_value=mocker.Mock(aio=fake_client)
  )
  memory_service = VertexAiRagMemoryService(rag_corpus="corpus")

  add_session = asyncio.create_task(
      memory_service.add_session_to_memory(_session())
  )
  await upload_started.wait()

  assert not add_session.done()
  assert uploaded_path and os.path.exists(uploaded_path)
  allow_upload_to_finish.set()
  await add_session
  assert not list(temp_dir.iterdir())


@pytest.mark.asyncio
async def test_add_session_cleans_temp_file_after_partial_upload_failure(
    mocker, temp_dir
):
  attempted_corpora: list[str] = []

  async def upload_file(*, corpus_name: str, **_kwargs: object) -> None:
    attempted_corpora.append(corpus_name)
    if corpus_name == "second":
      raise RuntimeError("upload failed")

  fake_client = mocker.Mock()
  fake_client.rag.upload_file = mocker.AsyncMock(side_effect=upload_file)
  mocker.patch(
      "agentplatform.Client", return_value=mocker.Mock(aio=fake_client)
  )
  memory_service = VertexAiRagMemoryService(rag_corpus="first")
  memory_service._vertex_rag_store.rag_resources = [  # pylint: disable=protected-access
      types.VertexRagStoreRagResource(rag_corpus="first"),
      types.VertexRagStoreRagResource(rag_corpus="second"),
      types.VertexRagStoreRagResource(rag_corpus="third"),
  ]

  with pytest.raises(RuntimeError, match="upload failed"):
    await memory_service.add_session_to_memory(_session())

  assert attempted_corpora == ["first", "second"]
  assert not list(temp_dir.iterdir())


@pytest.mark.asyncio
async def test_failed_temp_file_removal_does_not_mask_the_upload_error(
    mocker, temp_dir
):
  """Cleanup runs in a finally, so it must not displace the real exception.

  A read-only mount, a permissions problem, or a cancelled upload whose worker
  thread still holds the file all make the remove fail. Raising from the
  finally block would replace the exception already propagating.
  """
  fake_client = _async_client(mocker)
  fake_client.rag.upload_file.side_effect = RuntimeError("upload failed")
  mocker.patch(
      "agentplatform.Client", return_value=mocker.Mock(aio=fake_client)
  )
  mocker.patch(
      "google.adk.memory.vertex_ai_rag_memory_service.os.remove",
      side_effect=PermissionError("file still in use"),
  )
  memory_service = VertexAiRagMemoryService(rag_corpus="corpus")

  with pytest.raises(RuntimeError, match="upload failed"):
    await memory_service.add_session_to_memory(_session())

  # The transcript is still there, so the removal really did fail.
  assert list(temp_dir.iterdir())


@pytest.mark.asyncio
async def test_add_session_cleans_temp_file_when_cancelled(mocker, temp_dir):
  upload_started = asyncio.Event()

  async def upload_file(**_kwargs: object) -> None:
    upload_started.set()
    await asyncio.Event().wait()

  fake_client = mocker.Mock()
  fake_client.rag.upload_file = mocker.AsyncMock(side_effect=upload_file)
  mocker.patch(
      "agentplatform.Client", return_value=mocker.Mock(aio=fake_client)
  )
  memory_service = VertexAiRagMemoryService(rag_corpus="corpus")
  add_session = asyncio.create_task(
      memory_service.add_session_to_memory(_session())
  )
  await upload_started.wait()

  add_session.cancel()
  with pytest.raises(asyncio.CancelledError):
    await add_session

  assert not list(temp_dir.iterdir())


@pytest.mark.asyncio
async def test_searches_reuse_one_client_per_event_loop(mocker):
  """A client per call would reload credentials and refetch a token."""
  fake_client = _unlistable_client(mocker)
  fake_client.rag.retrieve_contexts.return_value = SimpleNamespace(
      contexts=SimpleNamespace(contexts=[])
  )
  client_cls = mocker.patch(
      "agentplatform.Client", return_value=mocker.Mock(aio=fake_client)
  )
  memory_service = VertexAiRagMemoryService(
      rag_corpus="corpus", project="test-project", location="us-central1"
  )

  for _ in range(5):
    await memory_service.search_memory(
        app_name="demo", user_id="alice", query="q"
    )

  client_cls.assert_called_once_with(
      project="test-project",
      location="us-central1",
      http_options=types.HttpOptions(timeout=60_000),
  )
  assert fake_client.rag.retrieve_contexts.await_count == 5
  fake_client.aclose.assert_not_awaited()


def test_each_event_loop_gets_its_own_client(mocker):
  clients = []

  def build(**_kwargs):
    fake_client = _unlistable_client(mocker)
    fake_client.rag.retrieve_contexts.return_value = SimpleNamespace(
        contexts=SimpleNamespace(contexts=[])
    )
    clients.append(fake_client)
    return mocker.Mock(aio=fake_client)

  mocker.patch("agentplatform.Client", side_effect=build)
  memory_service = VertexAiRagMemoryService(rag_corpus="corpus")

  async def search_twice():
    for _ in range(2):
      await memory_service.search_memory(
          app_name="demo", user_id="alice", query="q"
      )

  asyncio.run(search_twice())
  asyncio.run(search_twice())

  assert len(clients) == 2
  assert [c.rag.retrieve_contexts.await_count for c in clients] == [2, 2]


def test_cached_client_closes_on_its_own_loop(mocker):
  memory_service = VertexAiRagMemoryService(rag_corpus="corpus")
  opened_on = []
  closed_on = []

  async def record_close():
    await asyncio.sleep(0)
    closed_on.append(asyncio.get_running_loop())

  def build_client():
    opened_on.append(asyncio.get_running_loop())
    fake_client = _unlistable_client(mocker)
    fake_client.rag.retrieve_contexts.return_value = SimpleNamespace(
        contexts=SimpleNamespace(contexts=[])
    )
    fake_client.aclose.side_effect = record_close
    return fake_client

  async def search_twice():
    for _ in range(2):
      await memory_service.search_memory(
          app_name="demo", user_id="alice", query="q"
      )
    assert asyncio.get_running_loop() not in closed_on

  mocker.patch.object(
      memory_service, "_build_api_client", side_effect=build_client
  )
  for loop_count in (1, 2):
    asyncio.run(search_twice())
    assert len(opened_on) == loop_count
    assert closed_on == opened_on


def test_get_api_client_override_keeps_ownership_of_client(mocker):
  memory_service = VertexAiRagMemoryService(rag_corpus="corpus")
  fake_client = _unlistable_client(mocker)
  fake_client.rag.retrieve_contexts.return_value = SimpleNamespace(
      contexts=SimpleNamespace(contexts=[])
  )
  mocker.patch.object(
      memory_service, "_get_api_client", return_value=fake_client
  )
  asyncio.run(
      memory_service.search_memory(app_name="demo", user_id="alice", query="q")
  )
  fake_client.aclose.assert_not_awaited()


@pytest.mark.asyncio
async def test_add_session_leaves_no_temp_file_when_corpus_missing(temp_dir):
  memory_service = VertexAiRagMemoryService(rag_corpus=None)

  with pytest.raises(ValueError, match="rag_corpus must be set"):
    await memory_service.add_session_to_memory(_session())

  assert not list(temp_dir.iterdir())


@pytest.mark.asyncio
async def test_add_session_to_memory_skips_thought_parts(
    mocker: MockerFixture,
    temp_dir: Path,
) -> None:
  """Thought parts are omitted when a session is added to RAG memory."""
  memory_service = VertexAiRagMemoryService(rag_corpus="corpus")
  uploaded: dict[str, str] = {}

  async def upload_file(
      *, path: str, display_name: str, **_kwargs: object
  ) -> None:
    with open(path, encoding="utf-8") as transcript:
      uploaded["display_name"] = display_name
      uploaded["text"] = transcript.read()

  fake_client = _unlistable_client(mocker)
  fake_client.rag.upload_file.side_effect = upload_file
  fake_client.rag.retrieve_contexts.side_effect = (
      lambda **_kwargs: SimpleNamespace(
          contexts=SimpleNamespace(
              contexts=[
                  SimpleNamespace(
                      source_display_name=uploaded["display_name"],
                      text=uploaded["text"],
                  )
              ]
          )
      )
  )
  mocker.patch(
      "agentplatform.Client", return_value=mocker.Mock(aio=fake_client)
  )
  session = Session(
      app_name="demo",
      user_id="alice",
      id="session-1",
      events=[
          Event(
              id="thought-only",
              author="model",
              timestamp=1.0,
              content=types.Content(
                  role="model",
                  parts=[
                      types.Part(text="Internal thought only", thought=True)
                  ],
              ),
          ),
          Event(
              id="mixed",
              author="model",
              timestamp=2.0,
              content=types.Content(
                  role="model",
                  parts=[
                      types.Part(text="Consider a zeppelin.", thought=True),
                      types.Part(text="Take the train to Paris."),
                  ],
              ),
          ),
      ],
  )

  await memory_service.add_session_to_memory(session)
  response = await memory_service.search_memory(
      app_name="demo", user_id="alice", query="Paris"
  )

  assert _memory_texts(response) == ["Take the train to Paris."]
  assert not list(temp_dir.iterdir())


@pytest.mark.asyncio
async def test_add_session_to_memory_skips_rewound_events(mocker, temp_dir):
  """Turns a rewind took back are not uploaded to the RAG corpus."""
  uploaded: list[str] = []

  async def upload_file(*, path: str, **_kwargs: object) -> None:
    with open(path, encoding="utf-8") as f:
      uploaded.append(f.read())

  fake_client = _async_client(mocker)
  fake_client.rag.upload_file.side_effect = upload_file
  mocker.patch(
      "agentplatform.Client", return_value=mocker.Mock(aio=fake_client)
  )
  memory_service = VertexAiRagMemoryService(rag_corpus="corpus")
  session = _session()
  session.events[0].invocation_id = "inv-kept"
  session.events += [
      Event(
          id="event-2",
          invocation_id="inv-rewound",
          author="user",
          timestamp=2,
          content=types.Content(parts=[types.Part(text="rewound memory")]),
      ),
      Event(
          id="event-3",
          invocation_id="inv-rewind",
          author="user",
          timestamp=3,
          actions=EventActions(rewind_before_invocation_id="inv-rewound"),
      ),
  ]

  await memory_service.add_session_to_memory(session)

  assert len(uploaded) == 1
  assert "sensitive memory" in uploaded[0]
  assert "rewound memory" not in uploaded[0]


@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        pytest.param(
            [[(1, "user", "question")], [(1, "model", "answer")]],
            [("user", "question"), ("model", "answer")],
            id="same-timestamp-different-author-and-text",
        ),
        pytest.param(
            [[(1, "user", "first")], [(1, "user", "second")]],
            [("user", "first"), ("user", "second")],
            id="same-timestamp-different-text",
        ),
        pytest.param(
            [[(1, "user", "hello")], [(1, "model", "hello")]],
            [("user", "hello"), ("model", "hello")],
            id="same-timestamp-different-author",
        ),
        pytest.param(
            [[(1, "user", "question")], [(1, "user", "question")]],
            [("user", "question")],
            id="exact-overlap",
        ),
        pytest.param(
            [
                [(2, "user", "question")],
                [(2, "user", "question"), (2, "model", "answer")],
                [(2, "model", "answer"), (3, "model", "later")],
                [(1, "user", "earlier"), (2, "user", "question")],
            ],
            [
                ("user", "earlier"),
                ("user", "question"),
                ("model", "answer"),
                ("model", "later"),
            ],
            id="transitive-overlap-with-stable-timestamp-order",
        ),
        pytest.param(
            [
                [(1, "user", "first")],
                [(3, "model", "last")],
                [(1, "user", "first"), (2, "model", "middle")],
                [(2, "model", "middle"), (3, "model", "last")],
            ],
            [("user", "first"), ("model", "middle"), ("model", "last")],
            id="bridge-merges-previously-disjoint-chunks",
        ),
        pytest.param(
            [[(3, "user", "ranked-first")], [(1, "model", "ranked-second")]],
            [("user", "ranked-first"), ("model", "ranked-second")],
            id="disjoint-chunks-keep-retrieval-order",
        ),
    ],
)
async def test_search_memory_preserves_distinct_events_across_chunks(
    mocker: MockerFixture,
    chunks: list[list[tuple[int, str, str]]],
    expected: list[tuple[str, str]],
) -> None:
  """Only identical transcript events are removed from overlapping chunks."""
  memory_service = VertexAiRagMemoryService(rag_corpus="corpus")
  source = _build_source_display_name("demo", "alice", "session-1")
  fake_client = _async_client(mocker)
  fake_client.rag.list_files.return_value = SimpleNamespace(
      rag_files=[_rag_file("file-1", source)], next_page_token=None
  )
  fake_client.rag.retrieve_contexts.return_value = SimpleNamespace(
      contexts=SimpleNamespace(
          contexts=[
              SimpleNamespace(
                  source_display_name=source,
                  text="\n".join(
                      json.dumps({
                          "timestamp": timestamp,
                          "author": author,
                          "text": text,
                      })
                      for timestamp, author, text in chunk
                  ),
              )
              for chunk in chunks
          ]
      )
  )
  mocker.patch(
      "agentplatform.Client", return_value=mocker.Mock(aio=fake_client)
  )

  response = await memory_service.search_memory(
      app_name="demo", user_id="alice", query="memory"
  )

  assert [
      (memory.author, memory.content.parts[0].text)
      for memory in response.memories
  ] == expected
