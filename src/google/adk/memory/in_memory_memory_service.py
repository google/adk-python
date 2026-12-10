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

from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
import itertools
import threading
from typing import TYPE_CHECKING
import unicodedata

from typing_extensions import override

from . import _utils
from ..events._rewind_events import get_active_events
from .base_memory_service import BaseMemoryService
from .base_memory_service import SearchMemoryResponse
from .memory_entry import MemoryEntry

if TYPE_CHECKING:
  from ..events.event import Event
  from ..sessions.session import Session

_MAX_SEARCH_RESULTS = 10


def _user_key(app_name: str, user_id: str) -> tuple[str, str]:
  return (app_name, user_id)


def _is_latin(c: str) -> bool:
  if c.isascii():
    return c.isalnum() or c == '_'
  return unicodedata.name(c, '').startswith('LATIN')


def _is_mark(c: str) -> bool:
  return unicodedata.category(c).startswith('M')


# The zero-width non-joiner and joiner. Bengali, Hindi and Persian, among
# others, use them inside a word to pick a glyph form, such as the ZWJ
# between র and ্যাব in the Bengali word RAB.
_JOINERS = '\u200c\u200d'


# Combining marks and joiners count as word characters: \w alone would split
# a word at them, such as the Thai vowel and tone marks in ข้าว. This matches
# the tokenizer of SqliteMemoryService.
def _is_word_char(c: str) -> bool:
  return c.isalnum() or c == '_' or _is_mark(c) or c in _JOINERS


def _trim_word(chars: Iterable[str]) -> str:
  """Joins chars, dropping leading marks and joiners and trailing joiners."""
  # Marks with no letter before them are dropped: the emoji variation
  # selector U+FE0F is a mark, and as a word it would match any emoji. A
  # joiner at the start or end of a word is dropped too, so the ZWJs that
  # join the emoji of a family emoji are not words either.
  word = ''.join(
      itertools.dropwhile(lambda c: _is_mark(c) or c in _JOINERS, chars)
  )
  return word.rstrip(_JOINERS)


def _find_words(text: str) -> list[str]:
  """Returns the words of an NFC-normalized text, marks included."""
  words = []
  for is_word, group in itertools.groupby(text, _is_word_char):
    if not is_word:
      continue
    word = _trim_word(group)
    if word:
      words.append(word)
  return words


def _extract_words_lower(text: str) -> set[str]:
  """Extracts Unicode-aware tokens from a string in lowercase."""
  text = unicodedata.normalize('NFC', text)
  return set(word.lower() for word in _find_words(text))


def _extract_searchable_words(text: str) -> set[str]:
  r"""Extracts the words a query or an event is matched on, in lowercase.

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
  for word in _find_words(unicodedata.normalize('NFC', text)):
    words.add(word.lower())
    if not word.isascii():
      # Split before lowercasing: "İ".lower() is "i" plus U+0307, which is
      # not Latin, so splitting afterwards yields a stray "i" word.
      for _, group in itertools.groupby(word, _is_latin):
        # A combining mark on a Latin letter is not Latin itself, so it can
        # form a run of its own; like a leading mark, it is not a word.
        run = _trim_word(group)
        if run:
          words.add(run.lower())
  return words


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

  @override
  async def add_session_to_memory(self, session: Session) -> None:
    user_key = _user_key(session.app_name, session.user_id)

    with self._lock:
      deleted_ids = self._deleted_memory_ids.get(user_key, set())
      self._session_events[user_key] = self._session_events.get(user_key, {})
      self._session_events[user_key][session.id] = [
          event.model_copy(deep=True)
          for event in get_active_events(session.events)
          if event.content
          and event.content.parts
          and event.id not in deleted_ids
      ]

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
    events_to_add = [
        event for event in events if event.content and event.content.parts
    ]

    with self._lock:
      deleted_ids = self._deleted_memory_ids.get(user_key, set())
      self._session_events[user_key] = self._session_events.get(user_key, {})
      existing_events = self._session_events[user_key].get(
          scoped_session_id, []
      )
      existing_ids = {event.id for event in existing_events}
      for event in events_to_add:
        if event.id not in existing_ids and event.id not in deleted_ids:
          existing_events.append(event.model_copy(deep=True))
          existing_ids.add(event.id)
      self._session_events[user_key][scoped_session_id] = existing_events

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
        event_text = ' '.join(
            [part.text for part in visible_parts if part.text]
        )
        words_in_event = _extract_searchable_words(event_text)
        if not words_in_event:
          continue

        event_text_lower = unicodedata.normalize('NFC', event_text).lower()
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
                          'parts': [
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
      for session_id, events in self._session_events.get(user_key, {}).items():
        kept = [event for event in events if event.id != memory_id]
        if len(kept) != len(events):
          self._session_events[user_key][session_id] = kept
          self._deleted_memory_ids.setdefault(user_key, set()).add(memory_id)
