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

from collections.abc import Collection
from collections.abc import Mapping
from collections.abc import Sequence
import hashlib
import logging
import re
from typing import TYPE_CHECKING

from google.cloud.firestore_v1.base_query import FieldFilter
from google.genai import types
from typing_extensions import override

from . import _client
from ...events._rewind_events import get_active_events
from ...memory import _utils
from ...memory.base_memory_service import BaseMemoryService
from ...memory.base_memory_service import SearchMemoryResponse
from ...memory.memory_entry import MemoryEntry
from ._stop_words import DEFAULT_STOP_WORDS

if TYPE_CHECKING:
  from google.cloud import firestore

  from ...events.event import Event
  from ...sessions.session import Session

logger = logging.getLogger("google_adk." + __name__)

DEFAULT_EVENTS_COLLECTION = "events"
DEFAULT_MEMORIES_COLLECTION = "memories"
# Firestore allows at most 30 comparison values in an array_contains_any filter.
_MAX_QUERY_KEYWORDS = 30
# Firestore Standard Edition rejects query filter strings over 1500 bytes
# (UTF-8 length plus 1 byte), so cap ASCII [A-Za-z]+ tokens at 1499 chars.
_MAX_QUERY_KEYWORD_LENGTH = 1499


def _memory_doc_id(
    *, app_name: str, user_id: str, session_id: str | None, event_id: str
) -> str:
  """Returns a stable memory document ID for an event.

  Hashed because app names and user IDs may contain characters that are not
  allowed in document IDs, such as "/".
  """
  key = "\x00".join((app_name, user_id, session_id or "", event_id))
  return hashlib.sha256(key.encode("utf-8")).hexdigest()


class FirestoreMemoryService(BaseMemoryService):  # type: ignore[misc]
  """Memory service that uses Google Cloud Firestore as the backend.

  It uses the existing session data to create memories in a top-level memory
  collection.
  """

  def __init__(
      self,
      client: firestore.AsyncClient | None = None,
      events_collection: str | None = None,
      stop_words: set[str] | None = None,
      memories_collection: str | None = None,
  ):
    """Initializes the Firestore memory service.

    Args:
      client: An optional Firestore AsyncClient. If not provided, a new one
        will be created.
      events_collection: The name of the events collection or collection group.
        Defaults to 'events'.
      stop_words: A set of words to ignore when extracting keywords. Defaults to
        a standard English stop words list.
      memories_collection: The name of the memories collection. Defaults to
        'memories'.
    """
    self.client = _client.resolve_firestore_client(
        client=client,
        component=_client.MEMORY_SERVICE_COMPONENT,
    )
    self.events_collection = events_collection or DEFAULT_EVENTS_COLLECTION
    self.memories_collection = (
        memories_collection or DEFAULT_MEMORIES_COLLECTION
    )
    self.stop_words = (
        stop_words if stop_words is not None else DEFAULT_STOP_WORDS
    )

  @override
  async def add_session_to_memory(self, session: Session) -> None:
    """Stores live events and deletes those a rewind took back."""
    live_events = get_active_events(session.events)
    live_ids = {event.id for event in live_events}
    await self._write_memories(
        app_name=session.app_name,
        user_id=session.user_id,
        session_id=session.id,
        events=live_events,
        rewound_event_ids={
            event.id for event in session.events if event.id not in live_ids
        },
    )

  @override
  async def add_events_to_memory(
      self,
      *,
      app_name: str,
      user_id: str,
      events: Sequence[Event],
      session_id: str | None = None,
      custom_metadata: Mapping[str, object] | None = None,
  ) -> None:
    """Adds events, such as the latest turn, to the memories collection.

    Re-adding an event with the same session ID overwrites its entry. A rewind
    among the events deletes the turns it took back, including turns stored by
    an earlier call when session_id is set.
    """
    _ = custom_metadata
    await self._write_memories(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id,
        events=_apply_rewinds(list(events)),
        rewinds=[
            (event.actions.rewind_before_invocation_id, event.timestamp)
            for event in events
            if session_id
            and event.actions
            and event.actions.rewind_before_invocation_id
        ],
    )

  async def _write_memories(
      self,
      *,
      app_name: str,
      user_id: str,
      session_id: str | None,
      events: Sequence[Event],
      rewound_event_ids: Collection[str] = (),
      rewinds: Sequence[tuple[str, float]] = (),
  ) -> None:
    """Writes one memory document per event that has text keywords."""
    batch = self.client.batch()
    count = 0
    seen_event_ids = set()
    written = []

    for event in events:
      if event.id in seen_event_ids:
        continue
      seen_event_ids.add(event.id)

      if not event.content or not event.content.parts:
        continue

      # Thoughts are the model's hidden reasoning, not conversation.
      parts = [part for part in event.content.parts if not part.thought]
      text = " ".join([part.text for part in parts if part.text])
      if not text:
        continue

      keywords = self._extract_keywords(text)
      if not keywords:
        continue

      doc_ref = self.client.collection(self.memories_collection).document(
          _memory_doc_id(
              app_name=app_name,
              user_id=user_id,
              session_id=session_id,
              event_id=event.id,
          )
      )
      memory = {
          "appName": app_name,
          "userId": user_id,
          "sessionId": session_id,
          "keywords": list(keywords),
          "author": event.author,
          "content": (
              event.content.model_copy(update={"parts": parts}).model_dump(
                  exclude_none=True, mode="json"
              )
          ),
          "timestamp": event.timestamp,
          "invocationId": event.invocation_id,
      }
      batch.set(doc_ref, memory)
      written.append((doc_ref, memory))
      count += 1
      if count >= 500:
        await batch.commit()
        batch = self.client.batch()
        count = 0

    stale_refs = [
        self.client.collection(self.memories_collection).document(
            _memory_doc_id(
                app_name=app_name,
                user_id=user_id,
                session_id=session_id,
                event_id=event_id,
            )
        )
        for event_id in rewound_event_ids
    ]
    if rewinds:
      docs = await (
          self.client.collection(self.memories_collection)
          .where(filter=FieldFilter("appName", "==", app_name))
          .where(filter=FieldFilter("userId", "==", user_id))
          .where(filter=FieldFilter("sessionId", "==", session_id))
          .select(["invocationId", "timestamp"])
          .get()
      )
      stored = [(doc.reference, doc.to_dict() or {}) for doc in docs] + written
      for invocation_id, rewind_timestamp in rewinds:
        starts = [
            data.get("timestamp", 0.0)
            for _, data in stored
            if data.get("invocationId") == invocation_id
        ]
        if not starts:
          continue
        start = min(starts)
        stale_refs += [
            doc_ref
            for doc_ref, data in stored
            if data.get("invocationId") == invocation_id
            or start < data.get("timestamp", 0.0) < rewind_timestamp
        ]

    for doc_ref in stale_refs:
      batch.delete(doc_ref)
      count += 1
      if count >= 500:
        await batch.commit()
        batch = self.client.batch()
        count = 0

    if count > 0:
      await batch.commit()

  def _extract_keywords(self, text: str) -> set[str]:
    """Extracts keywords from text, ignoring stop words."""
    words = re.findall(r"[A-Za-z]+", text.lower())
    return {word for word in words if word not in self.stop_words}

  def _extract_query_keywords(self, text: str) -> list[str]:
    """Extracts up to `_MAX_QUERY_KEYWORDS` indexable keywords in order."""
    keywords: list[str] = []
    seen: set[str] = set()
    for match in re.finditer(r"[A-Za-z]+", text):
      if match.end() - match.start() > _MAX_QUERY_KEYWORD_LENGTH:
        continue
      word = match.group(0).lower()
      if word in self.stop_words or word in seen:
        continue
      seen.add(word)
      keywords.append(word)
      if len(keywords) == _MAX_QUERY_KEYWORDS:
        break
    return keywords

  @override
  async def search_memory(
      self, *, app_name: str, user_id: str, query: str
  ) -> SearchMemoryResponse:
    """Searches memory for events matching up to 30 leading query keywords."""
    keywords = self._extract_query_keywords(query)
    if not keywords:
      return SearchMemoryResponse()

    firestore_query = (
        self.client.collection(self.memories_collection)
        .where(filter=FieldFilter("appName", "==", app_name))
        .where(filter=FieldFilter("userId", "==", user_id))
        .where(filter=FieldFilter("keywords", "array_contains_any", keywords))
    )
    docs = await firestore_query.get()
    if not docs:
      return SearchMemoryResponse()

    seen: set[tuple[str | None, str, str | None]] = set()
    memories: list[MemoryEntry] = []
    for doc in docs:
      data = doc.to_dict()
      if not data or "content" not in data:
        continue
      try:
        content = types.Content.model_validate(data["content"])
        # Memories written before thoughts were filtered at ingest may
        # still hold them.
        if content.parts:
          content.parts = [part for part in content.parts if not part.thought]
          if not content.parts:
            continue
        entry = MemoryEntry(
            content=content,
            author=data.get("author", ""),
            timestamp=_utils.format_timestamp(data.get("timestamp", 0.0)),
        )
      except Exception as e:
        logger.warning("Failed to parse memory entry: %s", e)
        continue

      content_text = ""
      if entry.content and entry.content.parts:
        content_text = " ".join(
            [part.text for part in entry.content.parts if part.text]
        )
      key = (entry.author, content_text, entry.timestamp)
      if key not in seen:
        seen.add(key)
        memories.append(entry)

    return SearchMemoryResponse(memories=memories)
