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

from collections.abc import Mapping
from collections.abc import Sequence
import threading
from typing import TYPE_CHECKING
import unicodedata

from typing_extensions import override

from . import _utils
from ..events._rewind_events import get_active_events
from ..events.event import Event
from .base_memory_service import BaseMemoryService
from .base_memory_service import SearchMemoryResponse
from .memory_entry import MemoryEntry

if TYPE_CHECKING:
  from ..sessions.session import Session

_MAX_SEARCH_RESULTS = 10


def _user_key(app_name: str, user_id: str) -> tuple[str, str]:
  return (app_name, user_id)


def _extract_words_lower(text: str) -> set[str]:
  """Extracts Unicode-aware tokens from a string in lowercase."""
  text = unicodedata.normalize("NFC", text)
  return set(word.lower() for word in _utils.extract_word_tokens(text))


def _extract_searchable_words(text: str) -> set[str]:
  """Extracts the words a query or an event is matched on, in lowercase.

  The tokens of _extract_words_lower, plus, for a token that mixes Latin and
  non-Latin scripts, each of its single-script runs. Japanese and Chinese are
  written without spaces, so 私はPythonを使う is a single token and a query
  for Python matches nothing. Splitting on the boundary between Latin and
  non-Latin scripts makes the embedded Latin word a token of its own, while
  still keeping a partial word such as thon from matching. Queries and events
  go through this same function, so a query such as Pythonについて教えて finds
  an English memory about Python too.

  Args:
    text: The text of a query or an event.
  """
  words: set[str] = set()
  for word in _utils.extract_word_tokens(unicodedata.normalize("NFC", text)):
    words.add(word.lower())
    if not word.isascii():
      # Split before lowercasing: "İ".lower() is "i" plus U+0307, which is
      # not Latin, so splitting afterwards yields a stray "i" word.
      for run in _utils.split_script_runs(word):
        words.add(run.lower())
  return words


def _anchor(event: Event) -> Event:
  """Returns a contentless stand-in that keeps the event's place for rewinds."""
  return Event(id=event.id, invocation_id=event.invocation_id)


def _merge_events(
    stored_events: list[Event],
    events: Sequence[Event],
    deleted_ids: set[str],
    rewound_ids: dict[str, frozenset[str]],
) -> list[Event]:
  """Appends events to stored_events and returns the ones rewinds left live.

  Payloads are deduplicated by id. An event without parts or a deleted or
  rewound payload is kept as an anchor only when it starts its invocation, so
  a later rewind can still find where that invocation began.

  rewound_ids maps the id of each event a rewind took back to the ids of the
  rewind events of the call that took it back, so a snapshot taken before the
  rewind cannot bring the event back when it is added afterwards. An id is
  dropped again once events carries all of those rewind events and shows the
  event live, which is the case after the rewind is undone.
  """
  rewind_ids = frozenset(
      event.id
      for event in events
      if event.actions and event.actions.rewind_before_invocation_id
  )
  if rewind_ids and rewound_ids:
    live_ids = {event.id for event in get_active_events(list(events))}
    for event_id in [
        event_id
        for event_id, rewound_by in rewound_ids.items()
        if event_id in live_ids and rewound_by <= rewind_ids
    ]:
      del rewound_ids[event_id]
  # Stored events are already copies or anchors, so they are kept as they are.
  stored_ids = {id(event) for event in stored_events}
  all_events = [*stored_events, *events]
  active_events = get_active_events(all_events)
  active_ids = {event.id for event in active_events}
  for event in all_events:
    if event.id not in active_ids and not (
        event.actions and event.actions.rewind_before_invocation_id
    ):
      rewound_ids[event.id] = rewind_ids
  merged: list[Event] = []
  payload_ids: set[str] = set()
  invocation_ids: set[str] = set()
  for event in active_events:
    if id(event) in stored_ids:
      merged.append(event)
      if event.content:
        payload_ids.add(event.id)
      invocation_ids.add(event.invocation_id)
    elif event.id in payload_ids:
      continue
    elif (
        event.content
        and event.content.parts
        and event.id not in deleted_ids
        and event.id not in rewound_ids
    ):
      merged.append(event.model_copy(deep=True))
      payload_ids.add(event.id)
      invocation_ids.add(event.invocation_id)
    elif event.invocation_id and event.invocation_id not in invocation_ids:
      merged.append(_anchor(event))
      invocation_ids.add(event.invocation_id)
  return merged


class InMemoryMemoryService(BaseMemoryService):
  """An in-memory memory service for prototyping purpose only.

  Uses keyword matching instead of semantic search. A search returns at most
  ten memories, the ones sharing the most words with the query.

  This class is thread-safe, however, it should be used for testing and
  development only.
  """

  def __init__(self) -> None:
    self._lock = threading.Lock()

    self._session_events: dict[
        tuple[str, str], dict[str | None, list[Event]]
    ] = {}
    """Keys are (app_name, user_id). Values are dicts of session_id to
    session event lists. Events added without a session ID are kept under the
    None key, which no caller-provided session ID can alias.
    """
    self._deleted_memory_ids: dict[tuple[str, str], set[str]] = {}
    """Keys are (app_name, user_id). Values are sets of deleted memory_ids
    (event IDs) to prevent re-ingestion from subsequent session additions.
    """
    self._rewound_event_ids: dict[
        tuple[str, str, str | None], dict[str, frozenset[str]]
    ] = {}
    """Keys are (app_name, user_id, session_id). Values map the id of each
    event a rewind took back to the ids of the rewind events that took it
    back, so that a session snapshot taken before the rewind does not restore
    it when it is added afterwards. Sessions without such events have no entry.
    """

  def _set_rewound_ids(
      self,
      key: tuple[str, str, str | None],
      rewound_ids: dict[str, frozenset[str]],
  ) -> None:
    """Stores rewound_ids under key, or drops the entry when it is empty."""
    if rewound_ids:
      self._rewound_event_ids[key] = rewound_ids
    else:
      self._rewound_event_ids.pop(key, None)

  @override
  async def add_session_to_memory(self, session: Session) -> None:
    user_key = _user_key(session.app_name, session.user_id)

    with self._lock:
      deleted_ids = self._deleted_memory_ids.get(user_key, set())
      self._session_events[user_key] = self._session_events.get(user_key, {})
      # Merged into what is stored, so turns outside a session loaded with
      # num_recent_events are kept. Stored copies of session events are left
      # out, so rewinds walk the session order and cannot drop a live turn.
      session_ids = {event.id for event in session.events}
      rewound_key = (session.app_name, session.user_id, session.id)
      rewound_ids = self._rewound_event_ids.get(rewound_key, {})
      self._session_events[user_key][session.id] = _merge_events(
          [
              event
              for event in self._session_events[user_key].get(session.id, [])
              if event.id not in session_ids
          ],
          session.events,
          deleted_ids,
          rewound_ids,
      )
      self._set_rewound_ids(rewound_key, rewound_ids)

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
    _ = custom_metadata
    user_key = _user_key(app_name, user_id)
    scoped_session_id = session_id or None

    with self._lock:
      deleted_ids = self._deleted_memory_ids.get(user_key, set())
      self._session_events[user_key] = self._session_events.get(user_key, {})
      rewound_key = (app_name, user_id, scoped_session_id)
      rewound_ids = self._rewound_event_ids.get(rewound_key, {})
      self._session_events[user_key][scoped_session_id] = _merge_events(
          self._session_events[user_key].get(scoped_session_id, []),
          events,
          deleted_ids,
          rewound_ids,
      )
      self._set_rewound_ids(rewound_key, rewound_ids)

  @override
  async def search_memory(
      self, *, app_name: str, user_id: str, query: str
  ) -> SearchMemoryResponse:
    user_key = _user_key(app_name, user_id)

    with self._lock:
      # Copy the events into a stable snapshot while holding the lock. Iterating
      # a live reference outside the lock would race with concurrent writers
      # (add_session_to_memory / add_events_to_memory) mutating the same dict
      # and lists, raising "dictionary changed size during iteration".
      session_event_lists = [
          list(events)
          for events in self._session_events.get(user_key, {}).values()
      ]

    whole_words_in_query = _extract_words_lower(query)
    words_in_query = _extract_searchable_words(query)
    scored_memories: list[tuple[int, MemoryEntry]] = []

    for session_events in session_event_lists:
      for event in session_events:
        if not event.content or not event.content.parts:
          continue
        visible_parts = [
            part for part in event.content.parts if not part.thought
        ]
        event_text = " ".join(
            [part.text for part in visible_parts if part.text]
        )
        words_in_event = _extract_searchable_words(event_text)
        if not words_in_event:
          continue

        event_text_lower = unicodedata.normalize("NFC", event_text).lower()
        matched_words = sum(
            1
            for query_word in words_in_query
            if query_word in words_in_event
            # A script run split out of a query word, such as と from
            # Pythonと, would match nearly any Japanese text as a substring.
            or (
                query_word in whole_words_in_query
                and not query_word.isascii()
                and query_word in event_text_lower
            )
        )
        if matched_words:
          scored_memories.append((
              matched_words,
              MemoryEntry(
                  id=event.id,
                  content=event.content.model_copy(
                      deep=True,
                      update={
                          "parts": [
                              part.model_copy(deep=True)
                              for part in visible_parts
                          ]
                      },
                  ),
                  author=event.author,
                  timestamp=_utils.format_timestamp(event.timestamp),
              ),
          ))

    # Almost any two sentences share a word, so returning every event that
    # matches at least one query word returns most of the store, and callers
    # such as the preload_memory tool put all of it in the prompt. Keep the
    # events matching the most query words. The sort key reads only the count,
    # so it is stable and events matching equally stay in insertion order.
    scored_memories.sort(key=lambda scored_memory: -scored_memory[0])
    return SearchMemoryResponse(
        memories=[memory for _, memory in scored_memories[:_MAX_SEARCH_RESULTS]]
    )

  @override
  async def delete_memory(
      self,
      *,
      app_name: str,
      user_id: str,
      memory_id: str | None = None,
  ) -> None:
    if not memory_id:
      return
    user_key = _user_key(app_name, user_id)
    with self._lock:
      buckets = self._session_events.get(user_key, {})
      for session_id, events in buckets.items():
        if any(event.id == memory_id and event.content for event in events):
          deleted_ids = self._deleted_memory_ids.setdefault(user_key, set())
          deleted_ids.add(memory_id)
          kept: list[Event] = []
          invocation_ids: set[str] = set()
          for event in events:
            starts_invocation = event.invocation_id not in invocation_ids
            invocation_ids.add(event.invocation_id)
            if event.id != memory_id or not event.content:
              kept.append(event)
            elif event.invocation_id and starts_invocation:
              kept.append(_anchor(event))
          buckets[session_id] = kept
