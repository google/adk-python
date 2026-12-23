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
import threading
import unicodedata

from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.memory import SqliteMemoryService
from google.adk.memory.base_memory_service import BaseMemoryService
from google.adk.memory.base_memory_service import SearchMemoryResponse
from google.adk.memory.in_memory_memory_service import InMemoryMemoryService
from google.adk.platform import thread as platform_thread
from google.adk.sessions.session import Session
from google.genai import types
import pytest

MOCK_APP_NAME = 'test-app'
MOCK_USER_ID = 'test-user'
MOCK_OTHER_USER_ID = 'another-user'

MOCK_SESSION_1 = Session(
    app_name=MOCK_APP_NAME,
    user_id=MOCK_USER_ID,
    id='session-1',
    last_update_time=1000,
    events=[
        Event(
            id='event-1a',
            invocation_id='inv-1',
            author='user',
            timestamp=12345,
            content=types.Content(
                parts=[types.Part(text='The ADK is a great toolkit.')]
            ),
        ),
        # Event with no content, should be ignored by the service
        Event(
            id='event-1b',
            invocation_id='inv-2',
            author='user',
            timestamp=12346,
        ),
        Event(
            id='event-1c',
            invocation_id='inv-3',
            author='model',
            timestamp=12347,
            content=types.Content(
                parts=[
                    types.Part(
                        text='I agree. The Agent Development Kit (ADK) rocks!'
                    )
                ]
            ),
        ),
    ],
)

MOCK_SESSION_2 = Session(
    app_name=MOCK_APP_NAME,
    user_id=MOCK_USER_ID,
    id='session-2',
    last_update_time=2000,
    events=[
        Event(
            id='event-2a',
            invocation_id='inv-4',
            author='user',
            timestamp=54321,
            content=types.Content(
                parts=[types.Part(text='I like to code in Python.')]
            ),
        ),
    ],
)

MOCK_SESSION_DIFFERENT_USER = Session(
    app_name=MOCK_APP_NAME,
    user_id=MOCK_OTHER_USER_ID,
    id='session-3',
    last_update_time=3000,
    events=[
        Event(
            id='event-3a',
            invocation_id='inv-5',
            author='user',
            timestamp=60000,
            content=types.Content(parts=[types.Part(text='This is a secret.')]),
        ),
    ],
)

MOCK_SESSION_WITH_NO_EVENTS = Session(
    app_name=MOCK_APP_NAME,
    user_id=MOCK_USER_ID,
    id='session-4',
    last_update_time=4000,
)


@pytest.mark.asyncio
async def test_add_session_to_memory():
  """Tests that a session with events is correctly added to memory."""
  memory_service = InMemoryMemoryService()
  await memory_service.add_session_to_memory(MOCK_SESSION_1)

  user_key = (MOCK_APP_NAME, MOCK_USER_ID)
  assert user_key in memory_service._session_events
  session_memory = memory_service._session_events[user_key]
  assert MOCK_SESSION_1.id in session_memory
  # The event with no content is kept only as a contentless rewind anchor.
  stored = session_memory[MOCK_SESSION_1.id]
  assert [e.id for e in stored] == ['event-1a', 'event-1b', 'event-1c']
  assert [e.content is None for e in stored] == [False, True, False]


@pytest.mark.asyncio
async def test_add_events_to_memory_with_explicit_events():
  """Tests that add_events_to_memory can ingest an explicit event list."""
  memory_service = InMemoryMemoryService()
  await memory_service.add_events_to_memory(
      app_name=MOCK_SESSION_1.app_name,
      user_id=MOCK_SESSION_1.user_id,
      session_id=MOCK_SESSION_1.id,
      events=[MOCK_SESSION_1.events[0]],
  )

  user_key = (MOCK_APP_NAME, MOCK_USER_ID)
  session_memory = memory_service._session_events[user_key]
  assert len(session_memory[MOCK_SESSION_1.id]) == 1
  assert session_memory[MOCK_SESSION_1.id][0].id == 'event-1a'


@pytest.mark.asyncio
async def test_add_events_to_memory_without_session_id_uses_default_bucket():
  """Tests add_events_to_memory when no session_id is provided."""
  memory_service = InMemoryMemoryService()
  await memory_service.add_events_to_memory(
      app_name=MOCK_SESSION_1.app_name,
      user_id=MOCK_SESSION_1.user_id,
      events=[MOCK_SESSION_1.events[0]],
  )

  user_key = (MOCK_APP_NAME, MOCK_USER_ID)
  session_memory = memory_service._session_events[user_key]
  assert len(session_memory) == 1
  unknown_session_events = next(iter(session_memory.values()))
  assert len(unknown_session_events) == 1
  assert unknown_session_events[0].id == 'event-1a'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'session_id', ['ordinary-session', '__unknown_session_id__']
)
async def test_add_session_to_memory_keeps_sessionless_memories(session_id):
  """A session must not replace events added without a session ID."""
  memory_service = InMemoryMemoryService()
  await memory_service.add_events_to_memory(
      app_name=MOCK_APP_NAME,
      user_id=MOCK_USER_ID,
      events=[MOCK_SESSION_1.events[0]],
  )

  await memory_service.add_session_to_memory(
      Session(
          app_name=MOCK_APP_NAME,
          user_id=MOCK_USER_ID,
          id=session_id,
          last_update_time=1000,
      )
  )

  result = await memory_service.search_memory(
      app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, query='toolkit'
  )
  assert [memory.id for memory in result.memories] == ['event-1a']


@pytest.mark.asyncio
async def test_add_events_to_memory_alias_is_supported():
  """Tests that add_events_to_memory remains a compatibility alias."""
  memory_service = InMemoryMemoryService()
  await memory_service.add_events_to_memory(
      app_name=MOCK_SESSION_1.app_name,
      user_id=MOCK_SESSION_1.user_id,
      session_id=MOCK_SESSION_1.id,
      events=[MOCK_SESSION_1.events[0]],
  )

  user_key = (MOCK_APP_NAME, MOCK_USER_ID)
  session_memory = memory_service._session_events[user_key]
  assert [event.id for event in session_memory[MOCK_SESSION_1.id]] == [
      'event-1a'
  ]


@pytest.mark.asyncio
async def test_add_events_to_memory_appends_without_replacing():
  """Tests that add_events_to_memory appends events rather than replacing."""
  memory_service = InMemoryMemoryService()
  await memory_service.add_session_to_memory(MOCK_SESSION_1)

  new_event = Event(
      id='event-1d',
      invocation_id='inv-6',
      author='user',
      timestamp=12348,
      content=types.Content(parts=[types.Part(text='A new fact.')]),
  )
  await memory_service.add_events_to_memory(
      app_name=MOCK_SESSION_1.app_name,
      user_id=MOCK_SESSION_1.user_id,
      session_id=MOCK_SESSION_1.id,
      events=[new_event],
  )

  user_key = (MOCK_APP_NAME, MOCK_USER_ID)
  session_memory = memory_service._session_events[user_key]
  assert [event.id for event in session_memory[MOCK_SESSION_1.id]] == [
      'event-1a',
      'event-1b',
      'event-1c',
      'event-1d',
  ]


@pytest.mark.asyncio
async def test_add_events_to_memory_deduplicates_event_ids():
  """Tests that duplicate event IDs are not appended multiple times."""
  memory_service = InMemoryMemoryService()
  await memory_service.add_session_to_memory(MOCK_SESSION_1)

  duplicate_event = Event(
      id='event-1a',
      invocation_id='inv-7',
      author='user',
      timestamp=12349,
      content=types.Content(parts=[types.Part(text='Updated duplicate text.')]),
  )
  await memory_service.add_events_to_memory(
      app_name=MOCK_SESSION_1.app_name,
      user_id=MOCK_SESSION_1.user_id,
      session_id=MOCK_SESSION_1.id,
      events=[duplicate_event],
  )

  user_key = (MOCK_APP_NAME, MOCK_USER_ID)
  session_memory = memory_service._session_events[user_key]
  assert [event.id for event in session_memory[MOCK_SESSION_1.id]] == [
      'event-1a',
      'event-1b',
      'event-1c',
  ]


@pytest.mark.asyncio
async def test_add_session_with_no_events_to_memory():
  """Tests that adding a session with no events does not cause an error."""
  memory_service = InMemoryMemoryService()
  await memory_service.add_session_to_memory(MOCK_SESSION_WITH_NO_EVENTS)

  user_key = (MOCK_APP_NAME, MOCK_USER_ID)
  assert user_key in memory_service._session_events
  session_memory = memory_service._session_events[user_key]
  assert MOCK_SESSION_WITH_NO_EVENTS.id in session_memory
  assert not session_memory[MOCK_SESSION_WITH_NO_EVENTS.id]


@pytest.mark.asyncio
async def test_search_memory_simple_match():
  """Tests a simple keyword search that should find a match."""
  memory_service = InMemoryMemoryService()
  await memory_service.add_session_to_memory(MOCK_SESSION_1)
  await memory_service.add_session_to_memory(MOCK_SESSION_2)

  result = await memory_service.search_memory(
      app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, query='Python'
  )

  assert len(result.memories) == 1
  assert result.memories[0].content.parts[0].text == 'I like to code in Python.'
  assert result.memories[0].author == 'user'


@pytest.mark.asyncio
async def test_search_memory_case_insensitive_match():
  """Tests that search is case-insensitive."""
  memory_service = InMemoryMemoryService()
  await memory_service.add_session_to_memory(MOCK_SESSION_1)

  result = await memory_service.search_memory(
      app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, query='development'
  )

  assert len(result.memories) == 1
  assert (
      result.memories[0].content.parts[0].text
      == 'I agree. The Agent Development Kit (ADK) rocks!'
  )


@pytest.mark.asyncio
async def test_search_memory_multiple_matches():
  """Tests that a query can match multiple events."""
  memory_service = InMemoryMemoryService()
  await memory_service.add_session_to_memory(MOCK_SESSION_1)

  result = await memory_service.search_memory(
      app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, query='How about ADK?'
  )

  assert len(result.memories) == 2
  texts = {memory.content.parts[0].text for memory in result.memories}
  assert 'The ADK is a great toolkit.' in texts
  assert 'I agree. The Agent Development Kit (ADK) rocks!' in texts


@pytest.mark.asyncio
async def test_search_memory_no_match():
  """Tests a search query that should not match any memories."""
  memory_service = InMemoryMemoryService()
  await memory_service.add_session_to_memory(MOCK_SESSION_1)

  result = await memory_service.search_memory(
      app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, query='nonexistent'
  )

  assert not result.memories


@pytest.mark.asyncio
async def test_search_memory_is_scoped_by_user():
  """Tests that search results are correctly scoped to the user_id."""
  memory_service = InMemoryMemoryService()
  await memory_service.add_session_to_memory(MOCK_SESSION_1)
  await memory_service.add_session_to_memory(MOCK_SESSION_DIFFERENT_USER)

  # Search for "secret", which only exists for MOCK_OTHER_USER_ID,
  # but search as MOCK_USER_ID.
  result = await memory_service.search_memory(
      app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, query='secret'
  )

  # No results should be returned for MOCK_USER_ID
  assert not result.memories

  # The result should be found when searching as the correct user
  result_other_user = await memory_service.search_memory(
      app_name=MOCK_APP_NAME, user_id=MOCK_OTHER_USER_ID, query='secret'
  )
  assert len(result_other_user.memories) == 1
  assert (
      result_other_user.memories[0].content.parts[0].text == 'This is a secret.'
  )


@pytest.mark.asyncio
async def test_search_memory_does_not_collide_on_slash_in_identifiers():
  """Tests that a slash in app_name cannot alias another app/user pair."""
  memory_service = InMemoryMemoryService()
  await memory_service.add_session_to_memory(
      Session(
          app_name='app/other-user',
          user_id='user',
          id='session-slashed-app',
          last_update_time=1000,
          events=[
              Event(
                  id='event-slashed-app',
                  invocation_id='inv-slashed-app',
                  author='user',
                  timestamp=12345,
                  content=types.Content(
                      parts=[types.Part(text='This is a secret.')]
                  ),
              ),
          ],
      )
  )

  result = await memory_service.search_memory(
      app_name='app', user_id='other-user/user', query='secret'
  )

  assert not result.memories


# --- Non-Latin language tests ---


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'event_text,query,expected_count',
    [
        # Japanese (no space delimiters — substring fallback)
        ('私の名前は太郎です', '太郎', 1),
        ('私の名前は太郎です', '天気', 0),
        # Chinese (no space delimiters — substring fallback)
        ('我喜欢机器学习', '机器学习', 1),
        ('我喜欢机器学习', '天气预报', 0),
        # Korean (space-delimited — token match)
        ('제 이름은 민수입니다', '민수입니다', 1),
        # Cyrillic (space-delimited — token match)
        ('Меня зовут Алексей', 'Алексей', 1),
        # Mixed: non-Latin substring + Latin token in same event
        ('太郎 works at ABC Corp', '太郎', 1),
        ('太郎 works at ABC Corp', 'ABC', 1),
        # Latin word inside an unspaced script (no space to tokenize on)
        ('私はPythonでADKを使っています', 'Python', 1),
        ('私はPythonでADKを使っています', 'adk', 1),
        ('我用Python写代码', 'python', 1),
        ('私はPythonでADKを使っています', '使って', 1),
        ('私はPythonでADKを使っています', 'Java', 0),
        ('私はmy_var_nameを使う', 'my_var_name', 1),
        ('私はcafé_1を使う', 'café_1', 1),
        # Latin word inside an unspaced-script query, e.g. a user message
        # that preload_memory searches with
        ('I write my backend in Python.', 'Pythonについて教えて', 1),
        ('I write my backend in Python.', '我用Python写代码', 1),
        ('I visited İstanbul last year.', 'İstanbul旅行', 1),
        ('I write my backend in Python.', 'Javaについて教えて', 0),
        ('I write my backend in Python.', 'thonについて教えて', 0),
        # A run split out of a query word matches whole words only
        ('私と犬', 'Pythonと', 0),
        # "İ".lower() is "i" plus U+0307: no stray "i" word to match on
        ('I like cats.', 'İstanbul旅行', 0),
        # Combining marks are part of a word: Thai vowel and tone marks,
        # Devanagari vowel signs
        ('ข้าวผัดอร่อยมาก', 'ข้าว', 1),
        ('ขอบคุณครับ', 'ข้าว', 0),
        ('मुझे हिंदी पसंद है', 'हिंदी', 1),
        ('मैं हैदराबाद में रहता हूँ', 'हिंदी', 0),
        # A mark with no letter before it, such as the emoji variation
        # selector U+FE0F, is not a word
        ('I love cats ❤️', 'Dogs ❤️', 0),
        # Bengali and Tamil vowel signs and virama
        ('আমি ভাত খাই', 'ভাত', 1),
        ('ভালো আছি', 'ভাত', 0),
        ('தமிழ் எனக்கு பிடிக்கும்', 'தமிழ்', 1),
        ('நான் சாதம் சாப்பிடுகிறேன்', 'தமிழ்', 0),
        # Latin word inside Thai text
        ('ฉันใช้Pythonเขียนโปรแกรม', 'Python', 1),
        ('ฉันใช้Pythonเขียนโปรแกรม', 'เขียน', 1),
        ('ฉันใช้Pythonเขียนโปรแกรม', 'ข้าว', 0),
        # Keycap emoji: 1, U+FE0F and the enclosing keycap mark U+20E3
        ('Room 1️⃣ is free', '1️⃣', 1),
        ('Room 1 is free', '1️⃣', 0),
        ('Room 2 is busy', '1️⃣', 0),
        # Latin word with non-precomposed combining marks must not split
        ('ọ̀rọ̀ Yorùbá', 'ọ̀rọ̀', 1),
        ('ọmọ Yorùbá', 'ọ̀rọ̀', 0),
        # Latin partial-word must NOT match (regression guard)
        ('I like to code in Python.', 'thon', 0),
        ('私はPythonでADKを使っています', 'thon', 0),
        # Decomposed (NFD) text: NFC normalization ensures match
        (
            unicodedata.normalize('NFD', '私はCaféでADKを使っています'),
            'Café',
            1,
        ),
        (
            unicodedata.normalize('NFD', '私はCaféでADKを使っています'),
            'café',
            1,
        ),
        (
            unicodedata.normalize('NFD', '私はCaféでADKを使っています'),
            'Ruby',
            0,
        ),
        (unicodedata.normalize('NFD', 'Meet at the Café'), 'Café', 1),
        ('Meet at the Café', unicodedata.normalize('NFD', 'Café'), 1),
        (
            unicodedata.normalize('NFD', 'プログラミングを学ぶ'),
            'プログラミング',
            1,
        ),
        (unicodedata.normalize('NFD', '제 이름은 민수입니다'), '민수입니다', 1),
    ],
)
async def test_search_memory_non_latin(event_text, query, expected_count):
  """Tests search_memory with non-Latin scripts and mixed content."""
  session = Session(
      app_name=MOCK_APP_NAME,
      user_id=MOCK_USER_ID,
      id='session-i18n',
      last_update_time=7000,
      events=[
          Event(
              id='event-i18n',
              invocation_id='inv-i18n',
              author='user',
              timestamp=90000,
              content=types.Content(parts=[types.Part(text=event_text)]),
          ),
      ],
  )
  memory_service = InMemoryMemoryService()
  await memory_service.add_session_to_memory(session)

  result = await memory_service.search_memory(
      app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, query=query
  )
  assert len(result.memories) == expected_count


def _text_event(tag: str, text: str) -> Event:
  return Event(
      id=f'event-{tag}',
      invocation_id=f'inv-{tag}',
      author='user',
      timestamp=1.0,
      content=types.Content(parts=[types.Part(text=text)]),
  )


@pytest.mark.asyncio
async def test_search_memory_ranks_by_number_of_matching_words():
  """Tests that the events matching the most query words come first."""
  memory_service = InMemoryMemoryService()
  await memory_service.add_session_to_memory(
      Session(
          app_name=MOCK_APP_NAME,
          user_id=MOCK_USER_ID,
          id='session-ranked',
          last_update_time=1000,
          events=[
              _text_event('ranked-a', 'The deploy is ready.'),
              _text_event('ranked-b', 'Ready.'),
              _text_event('ranked-c', 'The deploy status is ready.'),
          ],
      )
  )

  result = await memory_service.search_memory(
      app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, query='deploy status ready'
  )

  assert [memory.content.parts[0].text for memory in result.memories] == [
      'The deploy status is ready.',
      'The deploy is ready.',
      'Ready.',
  ]


@pytest.mark.asyncio
async def test_search_memory_returns_at_most_ten_memories():
  """Tests that a word shared with the whole store cannot return the store."""
  memory_service = InMemoryMemoryService()
  events = [_text_event(f'note-{i}', f'note {i} about work') for i in range(20)]
  events.append(_text_event('backlog', 'the backlog note about work'))
  await memory_service.add_session_to_memory(
      Session(
          app_name=MOCK_APP_NAME,
          user_id=MOCK_USER_ID,
          id='session-many',
          last_update_time=1000,
          events=events,
      )
  )

  result = await memory_service.search_memory(
      app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, query='work backlog note'
  )

  texts = [memory.content.parts[0].text for memory in result.memories]
  # The best match is stored last but ranks first, and the rest tie, so they
  # keep the order they were added in.
  assert texts == ['the backlog note about work'] + [
      f'note {i} about work' for i in range(9)
  ]


def _make_event(tag: str) -> Event:
  return Event(
      id=f'event-{tag}',
      invocation_id=f'inv-{tag}',
      author='user',
      timestamp=1.0,
      content=types.Content(parts=[types.Part(text=f'fact about {tag}')]),
  )


def _make_session(tag: str) -> Session:
  return Session(
      app_name=MOCK_APP_NAME,
      user_id=MOCK_USER_ID,
      id=f'session-{tag}',
      last_update_time=1,
      events=[_make_event(tag)],
  )


def test_search_memory_is_thread_safe_against_concurrent_writes():
  """Searching while other threads add memory must not crash.

  InMemoryMemoryService documents itself as thread-safe. search_memory must
  therefore iterate a stable snapshot taken under the lock; iterating a live
  reference to the shared store while a concurrent writer mutates it raises
  "RuntimeError: dictionary changed size during iteration".
  """
  memory_service = InMemoryMemoryService()
  seed_loop = asyncio.new_event_loop()
  try:
    for i in range(50):
      seed_loop.run_until_complete(
          memory_service.add_session_to_memory(_make_session(f'seed-{i}'))
      )
  finally:
    seed_loop.close()

  errors = []
  stop = threading.Event()
  writer_done = threading.Event()
  barrier = threading.Barrier(3)

  def writer():
    loop = asyncio.new_event_loop()
    barrier.wait()
    try:
      for i in range(500):
        if stop.is_set():
          return
        loop.run_until_complete(
            memory_service.add_session_to_memory(_make_session(f'writer-{i}'))
        )
    except Exception as e:  # pylint: disable=broad-except
      errors.append(e)
      stop.set()
    finally:
      writer_done.set()
      loop.close()

  def reader():
    loop = asyncio.new_event_loop()
    barrier.wait()
    try:
      for i in range(500):
        if stop.is_set() or (writer_done.is_set() and i > 0):
          return
        loop.run_until_complete(
            memory_service.search_memory(
                app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, query='fact'
            )
        )
    except Exception as e:  # pylint: disable=broad-except
      errors.append(e)
      stop.set()
    finally:
      loop.close()

  threads = [
      platform_thread.create_thread(writer),
      platform_thread.create_thread(reader),
      platform_thread.create_thread(reader),
  ]
  for thread in threads:
    thread.start()
  for thread in threads:
    thread.join()

  assert (
      not errors
  ), f'search_memory raced with concurrent writes: {errors[0]!r}'


def _event_without_parts(tag: str) -> Event:
  return Event(
      id=f'event-{tag}', author='user', content=types.Content(parts=None)
  )


@pytest.mark.asyncio
async def test_add_session_to_memory_skips_events_without_parts():
  """An event without parts is not stored, so its id stays free."""
  memory_service = InMemoryMemoryService()
  await memory_service.add_session_to_memory(
      Session(
          app_name=MOCK_APP_NAME,
          user_id=MOCK_USER_ID,
          id='session-empty',
          events=[_event_without_parts('reused-id')],
      )
  )

  await memory_service.add_events_to_memory(
      app_name=MOCK_APP_NAME,
      user_id=MOCK_USER_ID,
      session_id='session-empty',
      events=[_text_event('reused-id', 'stored later')],
  )

  result = await memory_service.search_memory(
      app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, query='later'
  )
  assert [m.content.parts[0].text for m in result.memories] == ['stored later']


@pytest.mark.asyncio
async def test_add_events_to_memory_skips_events_without_parts():
  """An added event without parts is not stored, so its id stays free."""
  memory_service = InMemoryMemoryService()
  await memory_service.add_events_to_memory(
      app_name=MOCK_APP_NAME,
      user_id=MOCK_USER_ID,
      events=[
          Event(id='event-no-content', author='user', content=None),
          _event_without_parts('reused-id'),
      ],
  )

  await memory_service.add_events_to_memory(
      app_name=MOCK_APP_NAME,
      user_id=MOCK_USER_ID,
      events=[_text_event('reused-id', 'stored later')],
  )

  result = await memory_service.search_memory(
      app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, query='later'
  )
  assert [m.content.parts[0].text for m in result.memories] == ['stored later']


@pytest.mark.asyncio
async def test_add_events_to_memory_empty_and_none_session_id_share_bucket():
  """session_id '' and None write to one bucket, deduplicated by event id."""
  memory_service = InMemoryMemoryService()
  await memory_service.add_events_to_memory(
      app_name=MOCK_APP_NAME,
      user_id=MOCK_USER_ID,
      session_id='',
      events=[_text_event('shared-id', 'first copy')],
  )
  await memory_service.add_events_to_memory(
      app_name=MOCK_APP_NAME,
      user_id=MOCK_USER_ID,
      session_id=None,
      events=[_text_event('shared-id', 'second copy')],
  )

  result = await memory_service.search_memory(
      app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, query='copy'
  )
  assert [m.content.parts[0].text for m in result.memories] == ['first copy']


def _blob_part() -> types.Part:
  return types.Part(inline_data=types.Blob(data=b'abc', mime_type='text/plain'))


@pytest.mark.asyncio
async def test_search_memory_ignores_parts_without_text():
  """A part without text does not stop the event's text from matching."""
  memory_service = InMemoryMemoryService()
  event = _text_event('mixed', 'hello world')
  event.content.parts.insert(0, _blob_part())
  await memory_service.add_events_to_memory(
      app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, events=[event]
  )

  result = await memory_service.search_memory(
      app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, query='hello'
  )
  assert len(result.memories) == 1


@pytest.mark.asyncio
async def test_search_memory_continues_past_event_without_words():
  """An event with no searchable words does not end the search."""
  memory_service = InMemoryMemoryService()
  blob_only = Event(
      id='event-blob',
      author='user',
      content=types.Content(parts=[_blob_part()]),
  )
  await memory_service.add_events_to_memory(
      app_name=MOCK_APP_NAME,
      user_id=MOCK_USER_ID,
      events=[blob_only, _text_event('later', 'hello world')],
  )

  result = await memory_service.search_memory(
      app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, query='hello'
  )
  assert len(result.memories) == 1


@pytest.mark.asyncio
async def test_search_memory_skips_thought_parts() -> None:
  """Thought parts are neither matched by nor returned from a search."""
  memory_service = InMemoryMemoryService()
  await memory_service.add_events_to_memory(
      app_name=MOCK_APP_NAME,
      user_id=MOCK_USER_ID,
      events=[
          Event(
              id='thought-only',
              author='model',
              content=types.Content(
                  role='model',
                  parts=[
                      types.Part(text='Secret plan', thought=True),
                      types.Part.from_function_call(name='lookup', args={}),
                  ],
              ),
          ),
          Event(
              id='mixed',
              author='model',
              content=types.Content(
                  role='model',
                  parts=[
                      types.Part(text='Secret internal note', thought=True),
                      types.Part(text='Take the train to Paris.'),
                  ],
              ),
          ),
      ],
  )

  secret_search = await memory_service.search_memory(
      app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, query='Secret'
  )

  assert not secret_search.memories

  paris_search = await memory_service.search_memory(
      app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, query='Paris'
  )

  assert [memory.content.parts for memory in paris_search.memories] == [
      [types.Part(text='Take the train to Paris.')]
  ]


@pytest.mark.asyncio
async def test_delete_memory():
  """Tests that delete_memory purges a single memory entry by its id."""
  memory_service = InMemoryMemoryService()
  await memory_service.add_session_to_memory(MOCK_SESSION_1)
  await memory_service.add_session_to_memory(MOCK_SESSION_2)

  res = await memory_service.search_memory(
      app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, query='ADK'
  )
  assert len(res.memories) == 2
  assert all(m.id for m in res.memories)

  target_id = res.memories[0].id
  surviving_id = res.memories[1].id

  await memory_service.delete_memory(
      app_name=MOCK_APP_NAME,
      user_id=MOCK_USER_ID,
      memory_id=target_id,
  )

  res_after = await memory_service.search_memory(
      app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, query='ADK'
  )
  assert len(res_after.memories) == 1
  assert res_after.memories[0].id == surviving_id

  # Re-ingesting the session (e.g. after the next turn in an agent callback)
  # must not restore the deleted memory entry.
  await memory_service.add_session_to_memory(MOCK_SESSION_1)
  res_reingest = await memory_service.search_memory(
      app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, query='ADK'
  )
  assert len(res_reingest.memories) == 1
  assert res_reingest.memories[0].id == surviving_id

  # Re-ingesting via add_events_to_memory must not restore the deleted entry.
  deleted_event = next(e for e in MOCK_SESSION_1.events if e.id == target_id)
  await memory_service.add_events_to_memory(
      app_name=MOCK_APP_NAME,
      user_id=MOCK_USER_ID,
      events=[deleted_event],
      session_id=MOCK_SESSION_1.id,
  )
  res_reingest_events = await memory_service.search_memory(
      app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, query='ADK'
  )
  assert len(res_reingest_events.memories) == 1
  assert res_reingest_events.memories[0].id == surviving_id

  # Adding new events to the same session proceeds normally while deleted
  # entries stay excluded.
  new_turn_event = Event(
      id='event-1d',
      invocation_id='inv-new',
      author='user',
      timestamp=12348,
      content=types.Content(
          parts=[types.Part(text='ADK handles memory deletion cleanly.')]
      ),
  )
  session_with_new_turn = Session(
      app_name=MOCK_APP_NAME,
      user_id=MOCK_USER_ID,
      id=MOCK_SESSION_1.id,
      events=[*MOCK_SESSION_1.events, new_turn_event],
  )
  await memory_service.add_session_to_memory(session_with_new_turn)
  res_new_turn = await memory_service.search_memory(
      app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, query='ADK'
  )
  assert len(res_new_turn.memories) == 2
  result_ids = {m.id for m in res_new_turn.memories}
  assert target_id not in result_ids
  assert surviving_id in result_ids
  assert 'event-1d' in result_ids


@pytest.mark.asyncio
async def test_delete_memory_nonexistent_is_noop():
  """Tests that deleting a nonexistent memory ID or user does not error."""
  memory_service = InMemoryMemoryService()

  await memory_service.delete_memory(
      app_name=MOCK_APP_NAME,
      user_id='nonexistent-user',
      memory_id='nonexistent-id',
  )
  await memory_service.delete_memory(
      app_name=MOCK_APP_NAME,
      user_id=MOCK_USER_ID,
      memory_id='event-1a',
  )

  await memory_service.add_session_to_memory(MOCK_SESSION_1)
  await memory_service.delete_memory(
      app_name=MOCK_APP_NAME,
      user_id=MOCK_USER_ID,
      memory_id='nonexistent-id',
  )
  await memory_service.delete_memory(
      app_name=MOCK_APP_NAME,
      user_id=MOCK_USER_ID,
      memory_id=None,
  )
  res = await memory_service.search_memory(
      app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, query='ADK'
  )
  assert len(res.memories) == 2


@pytest.mark.asyncio
async def test_base_memory_service_default_delete_memory():
  """Tests that BaseMemoryService.delete_memory raises NotImplementedError."""

  class _DummyMemoryService(BaseMemoryService):

    async def add_session_to_memory(self, session: Session) -> None:
      pass

    async def search_memory(
        self, *, app_name: str, user_id: str, query: str
    ) -> SearchMemoryResponse:
      return SearchMemoryResponse()

  dummy = _DummyMemoryService()
  with pytest.raises(
      NotImplementedError,
      match='does not support deleting individual memories',
  ):
    await dummy.delete_memory(
        app_name=MOCK_APP_NAME,
        user_id=MOCK_USER_ID,
        memory_id='mem-1',
    )


def test_delete_memory_is_thread_safe_against_concurrent_searches():
  """Deleting memory while other threads search must not crash."""
  memory_service = InMemoryMemoryService()
  seed_loop = asyncio.new_event_loop()
  memory_ids = []
  try:
    for i in range(50):
      seed_loop.run_until_complete(
          memory_service.add_session_to_memory(_make_session(f'seed-{i}'))
      )
    search_res = seed_loop.run_until_complete(
        memory_service.search_memory(
            app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, query='fact'
        )
    )
    memory_ids = [m.id for m in search_res.memories if m.id]
  finally:
    seed_loop.close()

  errors = []
  stop = threading.Event()
  deleter_done = threading.Event()
  barrier = threading.Barrier(3)

  def deleter():
    loop = asyncio.new_event_loop()
    barrier.wait()
    try:
      for mid in memory_ids:
        if stop.is_set():
          return
        loop.run_until_complete(
            memory_service.delete_memory(
                app_name=MOCK_APP_NAME,
                user_id=MOCK_USER_ID,
                memory_id=mid,
            )
        )
    except Exception as e:
      errors.append(e)
      stop.set()
    finally:
      deleter_done.set()
      loop.close()

  def reader():
    loop = asyncio.new_event_loop()
    barrier.wait()
    try:
      for i in range(500):
        if stop.is_set() or (deleter_done.is_set() and i > 0):
          return
        loop.run_until_complete(
            memory_service.search_memory(
                app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, query='fact'
            )
        )
    except Exception as e:
      errors.append(e)
      stop.set()
    finally:
      loop.close()

  threads = [
      platform_thread.create_thread(deleter),
      platform_thread.create_thread(reader),
      platform_thread.create_thread(reader),
  ]
  for thread in threads:
    thread.start()
  for thread in threads:
    thread.join()

  assert (
      not errors
  ), f'search_memory raced with concurrent deletes: {errors[0]!r}'


@pytest.mark.parametrize('ingest_session', [True, False])
async def test_ingested_events_are_detached_from_the_caller(
    ingest_session: bool,
) -> None:
  """Changing an ingested event must not rewrite stored memory."""
  service = InMemoryMemoryService()
  session = MOCK_SESSION_1.model_copy(deep=True)
  event = session.events[0]
  original_content = event.content.model_copy(deep=True)
  if ingest_session:
    await service.add_session_to_memory(session)
  else:
    await service.add_events_to_memory(
        app_name=session.app_name,
        user_id=session.user_id,
        session_id=session.id,
        events=[event],
    )

  event.id = 'changed-id'
  event.content.parts[0].text = 'replaced by the caller'
  result = await service.search_memory(
      app_name=session.app_name, user_id=session.user_id, query='toolkit'
  )

  assert len(result.memories) == 1
  assert result.memories[0].id == 'event-1a'
  assert result.memories[0].content == original_content


@pytest.mark.parametrize('ingest_session', [True, False])
async def test_search_results_are_detached_from_stored_memory(
    ingest_session: bool,
) -> None:
  """Editing returned content must not affect memory or the source session."""
  service = InMemoryMemoryService()
  session = MOCK_SESSION_1.model_copy(deep=True)
  event = session.events[0]
  event.content.parts.append(
      types.Part.from_function_call(
          name='lookup', args={'options': {'color': 'blue'}}
      )
  )
  original_content = event.content.model_copy(deep=True)
  if ingest_session:
    await service.add_session_to_memory(session)
  else:
    await service.add_events_to_memory(
        app_name=session.app_name,
        user_id=session.user_id,
        session_id=session.id,
        events=[event],
    )
  result = await service.search_memory(
      app_name=session.app_name, user_id=session.user_id, query='toolkit'
  )

  returned_content = result.memories[0].content
  returned_content.parts[0].text = 'replaced by the caller'
  returned_content.parts[1].function_call.args['options']['color'] = 'red'
  returned_content.parts.append(types.Part(text='extra content'))
  repeated = await service.search_memory(
      app_name=session.app_name, user_id=session.user_id, query='toolkit'
  )

  assert len(repeated.memories) == 1
  assert repeated.memories[0].content == original_content
  assert event.content == original_content


def _rewind_event(
    rewind_before_invocation_id: str, *, invocation_id: str = 'inv-rewind'
) -> Event:
  return Event(
      invocation_id=invocation_id,
      author='user',
      actions=EventActions(
          rewind_before_invocation_id=rewind_before_invocation_id
      ),
  )


@pytest.mark.asyncio
async def test_add_session_to_memory_skips_rewound_events():
  """Turns a rewind took back are not stored, also when added before it."""
  memory_service = InMemoryMemoryService()
  session = Session(
      app_name=MOCK_APP_NAME,
      user_id=MOCK_USER_ID,
      id='session-rewound',
      events=[
          _text_event('kept', 'trip to paris'),
          _text_event('rewound', 'address is baker street'),
      ],
  )
  await memory_service.add_session_to_memory(session)

  session.events.append(_rewind_event('inv-rewound'))
  await memory_service.add_session_to_memory(session)

  rewound = await memory_service.search_memory(
      app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, query='baker'
  )
  kept = await memory_service.search_memory(
      app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, query='paris'
  )
  assert not rewound.memories
  assert [m.content.parts[0].text for m in kept.memories] == ['trip to paris']


def _boundary_event(event_id: str, invocation_id: str) -> Event:
  return Event(id=event_id, invocation_id=invocation_id, author='user')


async def _ingest_deltas(
    memory_service: InMemoryMemoryService,
    events: list[Event],
    session_id: str | None = None,
) -> None:
  for event in events:
    await memory_service.add_events_to_memory(
        app_name=MOCK_APP_NAME,
        user_id=MOCK_USER_ID,
        session_id=session_id,
        events=[event],
    )


_BAKER = _text_event('baker', 'address is baker street')
_PADDINGTON = _text_event('paddington', 'station is paddington')
_START = _boundary_event('event-start', 'inv-start')
_GREEN = _text_event('green', 'favourite colour is green')


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'steps',
    [
        pytest.param(
            [(
                'add',
                [_GREEN, _BAKER, _PADDINGTON, _rewind_event('inv-baker')],
            )],
            id='rewound_and_later_turns',
        ),
        pytest.param(
            [(
                'add',
                [
                    _GREEN,
                    _START,
                    _BAKER,
                    _PADDINGTON,
                    _rewind_event('inv-start'),
                ],
            )],
            id='contentless_invocation_from_delta',
        ),
        pytest.param(
            [
                ('session', [_GREEN, _START, _BAKER, _PADDINGTON]),
                ('add', [_rewind_event('inv-start')]),
            ],
            id='contentless_invocation_from_session',
        ),
        pytest.param(
            [
                ('add', [_GREEN, _BAKER, _PADDINGTON]),
                ('delete', _BAKER.id),
                ('add', [_rewind_event('inv-baker')]),
            ],
            id='deleted_invocation',
        ),
        pytest.param(
            [
                ('add', [_GREEN, _BAKER]),
                ('delete', _BAKER.id),
                ('add', [_BAKER, _PADDINGTON, _rewind_event('inv-baker')]),
            ],
            id='deleted_payload_redelivered',
        ),
    ],
)
async def test_add_events_to_memory_rewind_delta_removes_rewound_turns(steps):
  """A rewind delta removes its target and every later turn, not earlier."""
  memory_service = InMemoryMemoryService()
  for action, arg in steps:
    if action == 'session':
      await memory_service.add_session_to_memory(
          Session(
              app_name=MOCK_APP_NAME,
              user_id=MOCK_USER_ID,
              id='session-rewind',
              events=arg,
          )
      )
    elif action == 'delete':
      await memory_service.delete_memory(
          app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, memory_id=arg
      )
    else:
      await _ingest_deltas(memory_service, arg, session_id='session-rewind')

  for query in ('baker', 'paddington'):
    result = await memory_service.search_memory(
        app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, query=query
    )
    assert not result.memories
  kept = await memory_service.search_memory(
      app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, query='green'
  )
  assert [memory.id for memory in kept.memories] == [_GREEN.id]


@pytest.mark.asyncio
async def test_add_events_to_memory_rewind_delta_stays_in_its_session():
  """A rewind delta only resolves against its own session bucket."""
  memory_service = InMemoryMemoryService()
  await _ingest_deltas(memory_service, [_BAKER], session_id='session-a')
  await _ingest_deltas(
      memory_service,
      [_BAKER, _rewind_event('inv-baker')],
      session_id='session-b',
  )

  user_key = (MOCK_APP_NAME, MOCK_USER_ID)
  session_memory = memory_service._session_events[user_key]
  assert [e.id for e in session_memory['session-a']] == ['event-baker']
  assert not session_memory['session-b']


@pytest.mark.asyncio
async def test_add_events_to_memory_keeps_minimal_anchors():
  """Anchors keep only id and invocation, once per invocation, never an id."""
  memory_service = InMemoryMemoryService()
  boundary = Event(
      id='reused', invocation_id='inv-a', author='user', output='kept out'
  )
  no_invocation = Event(id='no-invocation', author='user')
  await _ingest_deltas(memory_service, [boundary, boundary, no_invocation])
  payload = Event(
      id='reused',
      invocation_id='inv-a',
      author='user',
      content=types.Content(parts=[types.Part(text='station is paddington')]),
  )
  await _ingest_deltas(memory_service, [payload])

  bucket = memory_service._session_events[(MOCK_APP_NAME, MOCK_USER_ID)][None]
  assert [event.id for event in bucket] == ['reused', 'reused']
  assert [event.content is None for event in bucket] == [True, False]
  assert bucket[0].output is None
  assert not bucket[0].author


@pytest.mark.asyncio
async def test_delete_memory_on_anchor_does_not_block_its_payload():
  """Deleting an id held only by an anchor records nothing as deleted."""
  memory_service = InMemoryMemoryService()
  await _ingest_deltas(memory_service, [_boundary_event('reused', 'inv-a')])
  await memory_service.delete_memory(
      app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, memory_id='reused'
  )
  payload = Event(
      id='reused',
      invocation_id='inv-a',
      author='user',
      content=types.Content(parts=[types.Part(text='station is paddington')]),
  )
  await _ingest_deltas(memory_service, [payload])

  result = await memory_service.search_memory(
      app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, query='paddington'
  )
  assert [memory.id for memory in result.memories] == ['reused']


@pytest.mark.asyncio
async def test_delete_memory_drops_payload_inside_invocation_without_anchor():
  """A deleted payload that does not start its invocation leaves no anchor."""
  memory_service = InMemoryMemoryService()
  second = _BAKER.model_copy(update={'id': 'event-baker-2'})
  await _ingest_deltas(memory_service, [_BAKER, second])
  await memory_service.delete_memory(
      app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, memory_id=second.id
  )

  bucket = memory_service._session_events[(MOCK_APP_NAME, MOCK_USER_ID)][None]
  assert [event.id for event in bucket] == [_BAKER.id]


@pytest.fixture(params=['in_memory', 'sqlite'])
async def windowed_memory_service(request, tmp_path):
  """InMemory and Sqlite memory services, which store windowed adds alike."""
  if request.param == 'in_memory':
    yield InMemoryMemoryService()
    return
  service = SqliteMemoryService(tmp_path / 'memory.db')
  yield service
  await service.close()


def _session_with(events: list[Event]) -> Session:
  return Session(
      app_name=MOCK_APP_NAME,
      user_id=MOCK_USER_ID,
      id='session-windowed',
      events=list(events),
  )


async def _texts_for(memory_service: BaseMemoryService, query: str):
  result = await memory_service.search_memory(
      app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, query=query
  )
  return sorted(m.content.parts[0].text for m in result.memories)


_OLDER = _text_event('older', 'trip to paris')
_BAKER_STREET = _text_event('target', 'address is baker street')
_LATER = _text_event('later', 'flight to london')


@pytest.mark.parametrize(
    ('stored_events', 'window_events', 'expected'),
    [
        pytest.param(
            [_OLDER, _BAKER_STREET],
            [_LATER],
            {
                'paris': ['trip to paris'],
                'baker': ['address is baker street'],
                'london': ['flight to london'],
            },
            id='turns_outside_the_window_stay',
        ),
        pytest.param(
            [_OLDER],
            [],
            {'paris': ['trip to paris']},
            id='no_recent_events_removes_nothing',
        ),
        pytest.param(
            [_OLDER, _BAKER_STREET],
            [_OLDER, _BAKER_STREET],
            {'paris': ['trip to paris'], 'baker': ['address is baker street']},
            id='full_session_added_again_stores_events_once',
        ),
        pytest.param(
            [_OLDER, _BAKER_STREET],
            [_BAKER_STREET, _rewind_event('inv-target')],
            {'paris': ['trip to paris'], 'baker': []},
            id='rewind_inside_the_window',
        ),
        pytest.param(
            [_OLDER, _BAKER_STREET, _LATER],
            [
                _BAKER_STREET,
                _rewind_event('inv-target'),
                _LATER,
                _rewind_event('inv-later'),
            ],
            {'paris': ['trip to paris'], 'baker': [], 'london': []},
            id='rewind_skipped_by_a_later_rewind',
        ),
        pytest.param(
            [_BAKER_STREET],
            [_OLDER, _BAKER_STREET, _rewind_event('inv-target')],
            {'paris': ['trip to paris'], 'baker': []},
            id='rewind_target_stored_before_an_earlier_turn',
        ),
    ],
)
@pytest.mark.asyncio
async def test_add_session_to_memory_with_a_truncated_session(
    windowed_memory_service, stored_events, window_events, expected
):
  """A session loaded with num_recent_events keeps what lies outside it."""
  await windowed_memory_service.add_session_to_memory(
      _session_with(stored_events)
  )

  await windowed_memory_service.add_session_to_memory(
      _session_with(window_events)
  )

  for query, texts in expected.items():
    assert await _texts_for(windowed_memory_service, query) == texts


@pytest.mark.asyncio
async def test_delete_memory_then_windowed_add_does_not_restore_it():
  """A deleted memory stays deleted when a truncated session is re-added."""
  memory_service = InMemoryMemoryService()
  older = _text_event('older', 'trip to paris')
  deleted = _text_event('deleted', 'paris address is baker street')
  recent = _text_event('recent', 'flight to london')
  await memory_service.add_session_to_memory(
      _session_with([older, deleted, recent])
  )

  await memory_service.delete_memory(
      app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, memory_id=deleted.id
  )
  # Re-added once with the deleted event in the window, once without it.
  await memory_service.add_session_to_memory(_session_with([deleted, recent]))
  await memory_service.add_session_to_memory(_session_with([recent]))

  assert await _texts_for(memory_service, 'paris') == ['trip to paris']
  assert await _texts_for(memory_service, 'london') == ['flight to london']


@pytest.mark.asyncio
async def test_add_events_and_windowed_session_adds_share_one_session(
    windowed_memory_service,
):
  """Events added directly and windowed session adds on one session coexist."""
  direct = _text_event('direct', 'note about paris museums')
  turn_1 = _text_event('t1', 'trip to paris')
  turn_2 = _text_event('t2', 'flight to london')
  await windowed_memory_service.add_events_to_memory(
      app_name=MOCK_APP_NAME,
      user_id=MOCK_USER_ID,
      events=[direct],
      session_id='session-windowed',
  )
  await windowed_memory_service.add_session_to_memory(_session_with([turn_1]))

  # A windowed add that holds only the next turn keeps both earlier entries,
  # and adding the same events again stores each of them once.
  await windowed_memory_service.add_session_to_memory(_session_with([turn_2]))
  await windowed_memory_service.add_events_to_memory(
      app_name=MOCK_APP_NAME,
      user_id=MOCK_USER_ID,
      events=[direct, turn_2],
      session_id='session-windowed',
  )
  await windowed_memory_service.add_session_to_memory(_session_with([turn_2]))

  assert await _texts_for(windowed_memory_service, 'paris') == [
      'note about paris museums',
      'trip to paris',
  ]
  assert await _texts_for(windowed_memory_service, 'london') == [
      'flight to london'
  ]


@pytest.mark.asyncio
async def test_windowed_add_rewinds_an_invocation_started_outside_the_window():
  """A rewind whose target starts before the window drops the stored turns."""
  memory_service = InMemoryMemoryService()
  await memory_service.add_session_to_memory(
      _session_with([_OLDER, _BAKER_STREET, _LATER])
  )

  await memory_service.add_session_to_memory(
      _session_with([_LATER, _rewind_event('inv-target')])
  )

  assert not await _texts_for(memory_service, 'baker')
  assert not await _texts_for(memory_service, 'london')
  assert await _texts_for(memory_service, 'paris') == ['trip to paris']


_REWIND_TARGET = _rewind_event('inv-target')
_NEWER = _text_event('newer', 'visit to rome')


@pytest.mark.parametrize(
    'stale_events',
    [
        pytest.param([_OLDER, _BAKER_STREET], id='full_snapshot'),
        pytest.param([_BAKER_STREET], id='truncated_snapshot'),
        pytest.param(
            [_OLDER, _BAKER_STREET, _LATER], id='snapshot_with_a_new_turn'
        ),
    ],
)
@pytest.mark.parametrize('rewind_added_with_session', [True, False])
@pytest.mark.asyncio
async def test_snapshot_from_before_a_rewind_does_not_restore_rewound_turns(
    stale_events, rewind_added_with_session
):
  """A stale snapshot keeps the rewound turn out and later turns in."""
  memory_service = InMemoryMemoryService()
  await memory_service.add_session_to_memory(
      _session_with([_OLDER, _BAKER_STREET])
  )
  if rewind_added_with_session:
    await memory_service.add_session_to_memory(
        _session_with([_OLDER, _BAKER_STREET, _REWIND_TARGET])
    )
  else:
    await memory_service.add_events_to_memory(
        app_name=MOCK_APP_NAME,
        user_id=MOCK_USER_ID,
        events=[_REWIND_TARGET],
        session_id='session-windowed',
    )

  await memory_service.add_session_to_memory(_session_with(stale_events))
  await memory_service.add_events_to_memory(
      app_name=MOCK_APP_NAME,
      user_id=MOCK_USER_ID,
      events=[_NEWER, _REWIND_TARGET],
      session_id='session-windowed',
  )

  assert not await _texts_for(memory_service, 'baker')
  assert await _texts_for(memory_service, 'paris') == ['trip to paris']
  assert await _texts_for(memory_service, 'rome') == ['visit to rome']
  if _LATER in stale_events:
    assert await _texts_for(memory_service, 'london') == ['flight to london']


_TARGET_REPLY = _text_event('target-reply', 'baker street noted').model_copy(
    update={'invocation_id': 'inv-target'}
)


@pytest.mark.parametrize(
    'rewind_events',
    [
        pytest.param(
            [_TARGET_REPLY, _REWIND_TARGET], id='rewind_after_a_later_event'
        ),
        pytest.param([_REWIND_TARGET], id='rewind_alone'),
    ],
)
@pytest.mark.asyncio
async def test_snapshot_does_not_restore_unseen_events_of_a_rewound_turn(
    rewind_events,
):
  """Events of a rewound invocation stay out even if the rewind missed them."""
  memory_service = InMemoryMemoryService()
  await memory_service.add_session_to_memory(_session_with([_OLDER]))
  await memory_service.add_events_to_memory(
      app_name=MOCK_APP_NAME,
      user_id=MOCK_USER_ID,
      events=rewind_events,
      session_id='session-windowed',
  )

  await memory_service.add_session_to_memory(
      _session_with([_OLDER, _BAKER_STREET, _TARGET_REPLY])
  )

  assert not await _texts_for(memory_service, 'baker')
  assert await _texts_for(memory_service, 'paris') == ['trip to paris']


@pytest.mark.asyncio
async def test_dropped_sibling_event_does_not_hide_its_live_turn():
  """A rewind that drops one event of a live turn keeps that turn stored."""
  memory_service = InMemoryMemoryService()
  older_state = Event(
      id='event-older-state', invocation_id='inv-older', author='user'
  )
  events = [_OLDER, older_state, _BAKER_STREET, _REWIND_TARGET]
  await memory_service.add_session_to_memory(_session_with(events[:3]))
  await memory_service.add_events_to_memory(
      app_name=MOCK_APP_NAME,
      user_id=MOCK_USER_ID,
      events=events,
      session_id='session-windowed',
  )

  await memory_service.add_session_to_memory(_session_with(events))

  assert not await _texts_for(memory_service, 'baker')
  assert await _texts_for(memory_service, 'paris') == ['trip to paris']


@pytest.mark.asyncio
async def test_rewound_turn_stays_out_when_added_again_as_events():
  """add_events_to_memory does not restore a turn a rewind took back."""
  memory_service = InMemoryMemoryService()
  await memory_service.add_session_to_memory(
      _session_with([_OLDER, _BAKER_STREET, _REWIND_TARGET, _LATER])
  )

  await memory_service.add_events_to_memory(
      app_name=MOCK_APP_NAME,
      user_id=MOCK_USER_ID,
      events=[_BAKER_STREET],
      session_id='session-windowed',
  )

  assert not await _texts_for(memory_service, 'baker')
  assert await _texts_for(memory_service, 'paris') == ['trip to paris']
  assert await _texts_for(memory_service, 'london') == ['flight to london']


@pytest.mark.asyncio
async def test_rewound_event_id_in_another_session_is_still_stored():
  """A rewind in one session does not hide the same event id in another."""
  memory_service = InMemoryMemoryService()
  await memory_service.add_session_to_memory(
      _session_with([_OLDER, _BAKER_STREET, _REWIND_TARGET])
  )

  await memory_service.add_session_to_memory(
      Session(
          app_name=MOCK_APP_NAME,
          user_id=MOCK_USER_ID,
          id='session-other',
          events=[_BAKER_STREET],
      )
  )

  assert await _texts_for(memory_service, 'baker') == [
      'address is baker street'
  ]


@pytest.mark.asyncio
async def test_events_added_directly_survive_an_older_full_snapshot():
  """A snapshot without a directly added event leaves that event stored."""
  memory_service = InMemoryMemoryService()
  await memory_service.add_session_to_memory(
      _session_with([_OLDER, _BAKER_STREET])
  )
  await memory_service.add_events_to_memory(
      app_name=MOCK_APP_NAME,
      user_id=MOCK_USER_ID,
      events=[_LATER],
      session_id='session-windowed',
  )

  await memory_service.add_session_to_memory(
      _session_with([_OLDER, _BAKER_STREET])
  )

  assert await _texts_for(memory_service, 'london') == ['flight to london']
  assert await _texts_for(memory_service, 'paris') == ['trip to paris']


@pytest.mark.asyncio
async def test_rewind_of_a_turn_stored_ahead_of_older_turns_keeps_them():
  """A rewind drops only its target when older turns were added after it."""
  memory_service = InMemoryMemoryService()
  await memory_service.add_session_to_memory(_session_with([_LATER]))
  await memory_service.add_session_to_memory(
      _session_with([_OLDER, _BAKER_STREET])
  )

  await memory_service.add_session_to_memory(
      _session_with([_LATER, _rewind_event('inv-later')])
  )

  assert not await _texts_for(memory_service, 'london')
  assert await _texts_for(memory_service, 'paris') == ['trip to paris']
  assert await _texts_for(memory_service, 'baker') == [
      'address is baker street'
  ]


@pytest.mark.asyncio
async def test_undone_rewind_restores_the_turn() -> None:
  """A turn is stored again once the rewind that took it back is undone."""
  memory_service = InMemoryMemoryService()
  rewind = _rewind_event('inv-target')
  undo = _rewind_event(rewind.invocation_id, invocation_id='inv-undo')
  await memory_service.add_session_to_memory(
      _session_with([_OLDER, _BAKER_STREET])
  )
  await memory_service.add_session_to_memory(
      _session_with([_OLDER, _BAKER_STREET, rewind])
  )
  assert not await _texts_for(memory_service, 'baker')

  await memory_service.add_session_to_memory(
      _session_with([_OLDER, _BAKER_STREET, rewind, undo])
  )

  assert await _texts_for(memory_service, 'baker') == [
      'address is baker street'
  ]
  assert await _texts_for(memory_service, 'paris') == ['trip to paris']


@pytest.mark.asyncio
async def test_snapshot_with_only_an_earlier_rewind_keeps_the_turn_out():
  """A stale snapshot carrying another rewind does not restore the turn."""
  memory_service = InMemoryMemoryService()
  earlier_rewind = _rewind_event(
      'inv-later', invocation_id='inv-earlier-rewind'
  )
  rewind = _rewind_event('inv-target')
  await memory_service.add_session_to_memory(
      _session_with([_OLDER, _BAKER_STREET, _LATER, earlier_rewind, rewind])
  )

  await memory_service.add_session_to_memory(
      _session_with([_OLDER, _BAKER_STREET, _LATER, earlier_rewind])
  )

  assert not await _texts_for(memory_service, 'baker')
  assert not await _texts_for(memory_service, 'london')
  assert await _texts_for(memory_service, 'paris') == ['trip to paris']


@pytest.mark.parametrize('rewind_added_with_session', [True, False])
@pytest.mark.asyncio
async def test_full_snapshot_restores_turns_a_misordered_rewind_dropped(
    rewind_added_with_session: bool,
) -> None:
  """Live turns dropped over out-of-order stored events come back."""
  memory_service = InMemoryMemoryService()
  rewind = _rewind_event('inv-later')
  await memory_service.add_session_to_memory(_session_with([_LATER]))
  await memory_service.add_session_to_memory(
      _session_with([_OLDER, _BAKER_STREET])
  )
  if rewind_added_with_session:
    await memory_service.add_session_to_memory(_session_with([rewind]))
  else:
    await memory_service.add_events_to_memory(
        app_name=MOCK_APP_NAME,
        user_id=MOCK_USER_ID,
        events=[rewind],
        session_id='session-windowed',
    )

  await memory_service.add_session_to_memory(
      _session_with([_OLDER, _BAKER_STREET, _LATER, rewind])
  )

  assert not await _texts_for(memory_service, 'london')
  assert await _texts_for(memory_service, 'paris') == ['trip to paris']
  assert await _texts_for(memory_service, 'baker') == [
      'address is baker street'
  ]


@pytest.mark.asyncio
async def test_rewound_ids_are_kept_only_for_sessions_with_a_rewind() -> None:
  """No bookkeeping entry is created for a session without rewound events."""
  memory_service = InMemoryMemoryService()
  rewind = _rewind_event('inv-target')
  undo = _rewind_event(rewind.invocation_id, invocation_id='inv-undo')
  await memory_service.add_session_to_memory(
      _session_with([_OLDER, _BAKER_STREET])
  )
  await memory_service.add_events_to_memory(
      app_name=MOCK_APP_NAME, user_id=MOCK_USER_ID, events=[_LATER]
  )
  assert not memory_service._rewound_ids

  await memory_service.add_session_to_memory(
      _session_with([_OLDER, _BAKER_STREET, rewind])
  )
  assert list(memory_service._rewound_ids) == [
      (MOCK_APP_NAME, MOCK_USER_ID, 'session-windowed')
  ]

  await memory_service.add_session_to_memory(
      _session_with([_OLDER, _BAKER_STREET, rewind, undo])
  )
  assert not memory_service._rewound_ids


@pytest.mark.asyncio
async def test_window_after_a_rewind_keeps_later_rewound_turns_out() -> None:
  """A window that holds the rewind but not its target restores nothing."""
  memory_service = InMemoryMemoryService()
  rewind = _rewind_event('inv-target')
  await memory_service.add_session_to_memory(
      _session_with([_OLDER, _BAKER_STREET, _LATER])
  )
  await memory_service.add_session_to_memory(
      _session_with([_OLDER, _BAKER_STREET, _LATER, rewind])
  )

  await memory_service.add_session_to_memory(_session_with([_LATER, rewind]))

  assert not await _texts_for(memory_service, 'london')
  assert not await _texts_for(memory_service, 'baker')
  assert await _texts_for(memory_service, 'paris') == ['trip to paris']


@pytest.mark.asyncio
async def test_window_with_only_the_rewind_keeps_the_turn_out() -> None:
  """A [rewind] window does not let a later pre-rewind snapshot restore it."""
  memory_service = InMemoryMemoryService()
  await memory_service.add_session_to_memory(
      _session_with([_OLDER, _BAKER_STREET])
  )
  await memory_service.add_session_to_memory(
      _session_with([_OLDER, _BAKER_STREET, _REWIND_TARGET])
  )
  await memory_service.add_session_to_memory(_session_with([_REWIND_TARGET]))

  await memory_service.add_session_to_memory(
      _session_with([_OLDER, _BAKER_STREET])
  )

  assert not await _texts_for(memory_service, 'baker')
  assert await _texts_for(memory_service, 'paris') == ['trip to paris']


@pytest.mark.asyncio
async def test_undo_restores_a_turn_first_seen_after_its_rewind() -> None:
  """A rewind received alone can be undone even for a previously unseen turn."""
  memory_service = InMemoryMemoryService()
  undo = _rewind_event(_REWIND_TARGET.invocation_id, invocation_id='inv-undo')
  await memory_service.add_session_to_memory(_session_with([_REWIND_TARGET]))
  await memory_service.add_session_to_memory(
      _session_with([_BAKER_STREET, _TARGET_REPLY])
  )
  assert not await _texts_for(memory_service, 'baker')

  await memory_service.add_events_to_memory(
      app_name=MOCK_APP_NAME,
      user_id=MOCK_USER_ID,
      session_id='session-windowed',
      events=[_BAKER_STREET, _TARGET_REPLY, _REWIND_TARGET, undo],
  )

  assert await _texts_for(memory_service, 'baker') == [
      'address is baker street',
      'baker street noted',
  ]


@pytest.mark.parametrize('latest_rewind_only', [False, True])
@pytest.mark.asyncio
async def test_replaying_an_older_undo_cannot_cancel_a_second_rewind(
    latest_rewind_only: bool,
) -> None:
  """Replaying an earlier rewind and its undo preserves the later rewind."""
  memory_service = InMemoryMemoryService()
  first = [_OLDER, _BAKER_STREET, _REWIND_TARGET]
  undo = _rewind_event(_REWIND_TARGET.invocation_id, invocation_id='inv-undo')
  second = _rewind_event('inv-target', invocation_id='inv-second')
  latest = [second] if latest_rewind_only else [*first, undo, second]
  await memory_service.add_session_to_memory(_session_with(latest))

  await memory_service.add_session_to_memory(_session_with(first))
  await memory_service.add_session_to_memory(_session_with([*first, undo]))

  assert not await _texts_for(memory_service, 'baker')
  assert await _texts_for(memory_service, 'paris') == ['trip to paris']
