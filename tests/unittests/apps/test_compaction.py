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
import unittest
from unittest.mock import AsyncMock
from unittest.mock import Mock

from google.adk.agents.base_agent import BaseAgent
from google.adk.apps import compaction as compaction_module
from google.adk.apps.app import App
from google.adk.apps.app import EventsCompactionConfig
from google.adk.apps.base_events_summarizer import BaseEventsSummarizer
from google.adk.apps.compaction import _run_compaction_for_sliding_window
from google.adk.apps.llm_event_summarizer import LlmEventSummarizer
from google.adk.auth.auth_schemes import CustomAuthScheme
from google.adk.auth.auth_tool import AuthConfig
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.events.event_actions import EventCompaction
from google.adk.flows.llm_flows import contents as _contents
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.sessions.base_session_service import BaseSessionService
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.sessions.session import Session
from google.adk.tools.tool_confirmation import ToolConfirmation
from google.genai import _extra_utils as genai_extra_utils
from google.genai import errors as genai_errors
from google.genai import types
from google.genai.types import Content
from google.genai.types import Part
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode
from pydantic import ValidationError
import pytest


class _StubSummarizer(BaseEventsSummarizer):

  def __init__(
      self, compacted_event: Event | None, error: Exception | None = None
  ):
    self._compacted_event = compacted_event
    self._error = error
    self.called_with_events = None

  async def maybe_summarize_events(
      self, *, events: list[Event]
  ) -> Event | None:
    self.called_with_events = events
    if self._error is not None:
      raise self._error
    return self._compacted_event


def _create_trace_test_event(
    *,
    timestamp: float,
    invocation_id: str,
    text: str,
    prompt_token_count: int | None = None,
) -> Event:
  usage_metadata = None
  if prompt_token_count is not None:
    usage_metadata = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=prompt_token_count
    )
  return Event(
      timestamp=timestamp,
      invocation_id=invocation_id,
      author='user',
      content=Content(role='user', parts=[Part(text=text)]),
      usage_metadata=usage_metadata,
  )


def _create_trace_compacted_event(
    *, start_ts: float, end_ts: float, summary_text: str
) -> Event:
  compaction = EventCompaction(
      start_timestamp=start_ts,
      end_timestamp=end_ts,
      compacted_content=Content(role='model', parts=[Part(text=summary_text)]),
  )
  return Event(
      id='compacted-event-id',
      timestamp=end_ts,
      author='compactor',
      content=compaction.compacted_content,
      actions=EventActions(compaction=compaction),
      invocation_id='compacted-invocation-id',
  )


@pytest.fixture
def span_exporter(monkeypatch: pytest.MonkeyPatch) -> InMemorySpanExporter:
  tracer_provider = TracerProvider()
  span_exporter = InMemorySpanExporter()
  tracer_provider.add_span_processor(SimpleSpanProcessor(span_exporter))
  real_tracer = tracer_provider.get_tracer(__name__)
  monkeypatch.setattr(
      compaction_module.tracer,
      'start_as_current_span',
      real_tracer.start_as_current_span,
  )
  return span_exporter


@pytest.mark.parametrize(
    'env_variables', ['GOOGLE_AI', 'VERTEX'], indirect=True
)
class TestCompaction(unittest.IsolatedAsyncioTestCase):

  def setUp(self):
    self.mock_session_service = AsyncMock(spec=BaseSessionService)
    self.mock_compactor = AsyncMock(spec=LlmEventSummarizer)

  def _create_event(
      self,
      timestamp: float,
      invocation_id: str,
      text: str,
      prompt_token_count: int | None = None,
      thought: bool = False,
  ) -> Event:
    usage_metadata = None
    if prompt_token_count is not None:
      usage_metadata = types.GenerateContentResponseUsageMetadata(
          prompt_token_count=prompt_token_count
      )
    return Event(
        timestamp=timestamp,
        invocation_id=invocation_id,
        author='user',
        content=Content(role='user', parts=[Part(text=text, thought=thought)]),
        usage_metadata=usage_metadata,
    )

  def _create_function_call_event(
      self,
      timestamp: float,
      invocation_id: str,
      function_call_id: str,
      long_running_tool_ids: set[str] | None = None,
  ) -> Event:
    return Event(
        timestamp=timestamp,
        invocation_id=invocation_id,
        author='agent',
        content=Content(
            role='model',
            parts=[
                Part(
                    function_call=types.FunctionCall(
                        id=function_call_id, name='tool', args={}
                    )
                )
            ],
        ),
        long_running_tool_ids=long_running_tool_ids,
    )

  def _create_function_response_event(
      self,
      timestamp: float,
      invocation_id: str,
      function_call_id: str,
      prompt_token_count: int | None = None,
  ) -> Event:
    usage_metadata = None
    if prompt_token_count is not None:
      usage_metadata = types.GenerateContentResponseUsageMetadata(
          prompt_token_count=prompt_token_count
      )
    return Event(
        timestamp=timestamp,
        invocation_id=invocation_id,
        author='agent',
        content=Content(
            role='user',
            parts=[
                Part(
                    function_response=types.FunctionResponse(
                        id=function_call_id,
                        name='tool',
                        response={'result': 'ok'},
                    )
                )
            ],
        ),
        usage_metadata=usage_metadata,
    )

  def _create_compacted_event(
      self,
      start_ts: float,
      end_ts: float,
      summary_text: str,
      appended_ts: float | None = None,
  ) -> Event:
    compaction = EventCompaction(
        start_timestamp=start_ts,
        end_timestamp=end_ts,
        compacted_content=Content(
            role='model', parts=[Part(text=summary_text)]
        ),
    )
    return Event(
        timestamp=appended_ts if appended_ts is not None else end_ts,
        author='compactor',
        content=compaction.compacted_content,
        actions=EventActions(compaction=compaction),
        invocation_id=Event.new_id(),
    )

  async def _run_sliding_window(self, app, session, session_service, **kwargs):
    """Drains the sliding-window generator, appending like the runner loop.

    Compaction now yields its event instead of appending it, so the runner is
    the single append site. This mirrors that behavior so the existing append
    assertions still exercise the produce-then-persist path.
    """
    async for compaction_event in _run_compaction_for_sliding_window(
        app, session, session_service, **kwargs
    ):
      await session_service.append_event(
          session=session, event=compaction_event
      )

  async def test_run_compaction_for_sliding_window_no_events(self):
    app = App(name='test', root_agent=Mock(spec=BaseAgent))
    session = Session(app_name='test', user_id='u1', id='s1', events=[])
    await self._run_sliding_window(app, session, self.mock_session_service)
    self.mock_compactor.maybe_summarize_events.assert_not_called()
    self.mock_session_service.append_event.assert_not_called()

  async def test_sliding_window_yields_event_without_appending(self):
    app = App(
        name='test',
        root_agent=Mock(spec=BaseAgent),
        events_compaction_config=EventsCompactionConfig(
            summarizer=self.mock_compactor,
            compaction_interval=2,
            overlap_size=1,
        ),
    )
    events = [
        self._create_event(1.0, 'inv1', 'e1'),
        self._create_event(2.0, 'inv2', 'e2'),
        self._create_event(3.0, 'inv3', 'e3'),
        self._create_event(4.0, 'inv4', 'e4'),
    ]
    session = Session(app_name='test', user_id='u1', id='s1', events=events)
    mock_compacted_event = self._create_compacted_event(
        1.0, 4.0, 'Summary inv1-inv4'
    )
    self.mock_compactor.maybe_summarize_events.return_value = (
        mock_compacted_event
    )

    yielded = [
        event
        async for event in _run_compaction_for_sliding_window(
            app, session, self.mock_session_service
        )
    ]

    # The compaction event is yielded to the caller (the runner loop), and the
    # function itself never appends -- persistence is the runner's job.
    self.assertEqual(yielded, [mock_compacted_event])
    self.mock_session_service.append_event.assert_not_called()

  async def test_sliding_window_yields_nothing_when_no_compaction(self):
    app = App(
        name='test',
        root_agent=Mock(spec=BaseAgent),
        events_compaction_config=EventsCompactionConfig(
            summarizer=self.mock_compactor,
            compaction_interval=3,
            overlap_size=1,
        ),
    )
    session = Session(
        app_name='test',
        user_id='u1',
        id='s1',
        events=[
            self._create_event(1.0, 'inv1', 'e1'),
            self._create_event(2.0, 'inv2', 'e2'),
        ],
    )

    yielded = [
        event
        async for event in _run_compaction_for_sliding_window(
            app, session, self.mock_session_service
        )
    ]

    self.assertEqual(yielded, [])
    self.mock_session_service.append_event.assert_not_called()

  async def test_run_compaction_for_sliding_window_not_enough_new_invocations(
      self,
  ):
    app = App(
        name='test',
        root_agent=Mock(spec=BaseAgent),
        events_compaction_config=EventsCompactionConfig(
            summarizer=self.mock_compactor,
            compaction_interval=3,
            overlap_size=1,
        ),
    )
    # Only two new invocations ('inv1', 'inv2'), less than compaction_interval=3.
    session = Session(
        app_name='test',
        user_id='u1',
        id='s1',
        events=[
            self._create_event(1.0, 'inv1', 'e1'),
            self._create_event(2.0, 'inv2', 'e2'),
        ],
    )
    await self._run_sliding_window(app, session, self.mock_session_service)
    self.mock_compactor.maybe_summarize_events.assert_not_called()
    self.mock_session_service.append_event.assert_not_called()

  async def test_run_compaction_for_sliding_window_first_compaction(self):
    app = App(
        name='test',
        root_agent=Mock(spec=BaseAgent),
        events_compaction_config=EventsCompactionConfig(
            summarizer=self.mock_compactor,
            compaction_interval=2,
            overlap_size=1,
        ),
    )
    events = [
        self._create_event(1.0, 'inv1', 'e1'),
        self._create_event(2.0, 'inv2', 'e2'),
        self._create_event(3.0, 'inv3', 'e3'),
        self._create_event(4.0, 'inv4', 'e4'),
    ]
    session = Session(app_name='test', user_id='u1', id='s1', events=events)

    mock_compacted_event = self._create_compacted_event(
        1.0, 4.0, 'Summary inv1-inv4'
    )
    self.mock_compactor.maybe_summarize_events.return_value = (
        mock_compacted_event
    )

    await self._run_sliding_window(app, session, self.mock_session_service)

    # Expected events to compact: inv1, inv2, inv3, inv4
    compacted_events_arg = self.mock_compactor.maybe_summarize_events.call_args[
        1
    ]['events']
    self.assertEqual(
        [e.invocation_id for e in compacted_events_arg],
        ['inv1', 'inv2', 'inv3', 'inv4'],
    )
    self.mock_session_service.append_event.assert_called_once_with(
        session=session, event=mock_compacted_event
    )

  async def test_run_compaction_for_sliding_window_with_overlap(self):
    app = App(
        name='test',
        root_agent=Mock(spec=BaseAgent),
        events_compaction_config=EventsCompactionConfig(
            summarizer=self.mock_compactor,
            compaction_interval=2,
            overlap_size=1,
        ),
    )
    # inv1-inv2 are already compacted. Last compacted end timestamp is 2.0.
    initial_events = [
        self._create_event(1.0, 'inv1', 'e1'),
        self._create_event(2.0, 'inv2', 'e2'),
        self._create_compacted_event(1.0, 2.0, 'Summary inv1-inv2'),
    ]
    # Add new invocations inv3, inv4, inv5
    new_events = [
        self._create_event(3.0, 'inv3', 'e3'),
        self._create_event(4.0, 'inv4', 'e4'),
        self._create_event(5.0, 'inv5', 'e5'),
    ]
    session = Session(
        app_name='test',
        user_id='u1',
        id='s1',
        events=initial_events + new_events,
    )

    mock_compacted_event = self._create_compacted_event(
        2.0, 5.0, 'Summary inv2-inv5'
    )
    self.mock_compactor.maybe_summarize_events.return_value = (
        mock_compacted_event
    )

    await self._run_sliding_window(app, session, self.mock_session_service)

    # New invocations are inv3, inv4, inv5 (3 new) > threshold (2).
    # Overlap size is 1, so start from 1 inv before inv3, which is inv2.
    # Compact range: inv2 to inv5.
    compacted_events_arg = self.mock_compactor.maybe_summarize_events.call_args[
        1
    ]['events']
    self.assertEqual(
        [e.invocation_id for e in compacted_events_arg],
        ['inv2', 'inv3', 'inv4', 'inv5'],
    )
    self.mock_session_service.append_event.assert_called_once_with(
        session=session, event=mock_compacted_event
    )

  async def test_run_compaction_for_sliding_window_no_compaction_event_returned(
      self,
  ):
    app = App(
        name='test',
        root_agent=Mock(spec=BaseAgent),
        events_compaction_config=EventsCompactionConfig(
            summarizer=self.mock_compactor,
            compaction_interval=1,
            overlap_size=0,
        ),
    )
    events = [self._create_event(1.0, 'inv1', 'e1')]
    session = Session(app_name='test', user_id='u1', id='s1', events=events)

    self.mock_compactor.maybe_summarize_events.return_value = None

    await self._run_sliding_window(app, session, self.mock_session_service)

    self.mock_compactor.maybe_summarize_events.assert_called_once()
    self.mock_session_service.append_event.assert_not_called()

  def test_events_compaction_config_accepts_token_fields(self):
    config = EventsCompactionConfig(
        compaction_interval=2,
        overlap_size=1,
        token_threshold=50_000,
        event_retention_size=5,
    )
    self.assertEqual(config.compaction_interval, 2)
    self.assertEqual(config.overlap_size, 1)
    self.assertEqual(config.token_threshold, 50_000)
    self.assertEqual(config.event_retention_size, 5)

  def test_events_compaction_config_accepts_sliding_window_fields(self):
    config = EventsCompactionConfig(
        compaction_interval=2,
        overlap_size=1,
    )
    self.assertEqual(config.compaction_interval, 2)
    self.assertEqual(config.overlap_size, 1)
    self.assertIsNone(config.token_threshold)
    self.assertIsNone(config.event_retention_size)

  def test_events_compaction_config_rejects_partial_token_fields(
      self,
  ):
    with pytest.raises(ValidationError):
      EventsCompactionConfig(
          compaction_interval=2,
          overlap_size=1,
          token_threshold=50_000,
      )

  def test_events_compaction_config_rejects_partial_sliding_fields(
      self,
  ):
    with pytest.raises(ValidationError, match='must be set together'):
      EventsCompactionConfig(
          compaction_interval=2,
      )

    with pytest.raises(ValidationError, match='must be set together'):
      EventsCompactionConfig(
          overlap_size=0,
      )

  def test_events_compaction_config_rejects_missing_modes(self):
    with pytest.raises(
        ValidationError, match='At least one compaction trigger'
    ):
      EventsCompactionConfig()

  def test_events_compaction_config_accepts_token_only_without_sliding_window(
      self,
  ):
    config = EventsCompactionConfig(
        token_threshold=160_000,
        event_retention_size=50,
    )
    self.assertIsNone(config.compaction_interval)
    self.assertIsNone(config.overlap_size)
    self.assertEqual(config.token_threshold, 160_000)
    self.assertEqual(config.event_retention_size, 50)

  def test_events_compaction_config_rejects_zero_compaction_interval(self):
    with pytest.raises(ValidationError):
      EventsCompactionConfig(compaction_interval=0, overlap_size=1)

  def test_latest_prompt_token_count_fallback_applies_compaction(self):
    events = [
        self._create_event(1.0, 'inv1', 'a' * 40),
        self._create_event(2.0, 'inv2', 'b' * 40),
        self._create_compacted_event(1.0, 2.0, 'S'),
        self._create_event(3.0, 'inv3', 'c' * 20),
    ]

    estimated_token_count = compaction_module._latest_prompt_token_count(events)

    # Visible text after compaction is: 'S' + ('c' * 20) = 21 chars.
    self.assertEqual(estimated_token_count, 21 // 4)

  def test_latest_prompt_token_count_stops_at_compaction_event(self):
    events = [
        self._create_event(1.0, 'inv1', 'a' * 40, prompt_token_count=1000),
        self._create_compacted_event(1.0, 1.0, 'S'),
        self._create_event(2.0, 'inv2', 'b' * 20),
    ]

    estimated_token_count = compaction_module._latest_prompt_token_count(events)

    # Prompt token count recorded before compaction describes the replaced prompt
    # and must not be picked up; falls back to estimated count ('S' + 20 chars).
    self.assertEqual(estimated_token_count, 21 // 4)

    events_with_post_count = [
        self._create_event(1.0, 'inv1', 'a' * 40, prompt_token_count=1000),
        self._create_compacted_event(1.0, 1.0, 'S'),
        self._create_event(2.0, 'inv2', 'b' * 20, prompt_token_count=50),
    ]
    # The count misses the event that reports it, so its 20 chars are added.
    self.assertEqual(
        compaction_module._latest_prompt_token_count(events_with_post_count),
        50 + 20 // 4,
    )

  def test_latest_prompt_token_count_fallback_uses_effective_contents(self):
    events = [
        self._create_event(1.0, 'inv1', 'visible'),
        Event(
            timestamp=2.0,
            invocation_id='inv2',
            author='model',
            content=Content(
                role='model',
                parts=[Part(text='hidden-thought', thought=True)],
            ),
        ),
    ]

    estimated_token_count = compaction_module._latest_prompt_token_count(events)

    # Thought-only events are filtered by contents processing.
    self.assertEqual(estimated_token_count, len('visible') // 4)

  def _create_agent_event(
      self,
      timestamp: float,
      author: str,
      prompt_token_count: int,
  ) -> Event:
    return Event(
        timestamp=timestamp,
        invocation_id='inv1',
        author=author,
        content=Content(role='model', parts=[Part(text='response')]),
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=prompt_token_count
        ),
    )

  def test_latest_prompt_token_count_ignores_other_agents(self):
    events = [
        self._create_agent_event(1.0, 'worker', 5000),
        self._create_agent_event(2.0, 'formatter', 100),
    ]

    token_count = compaction_module._latest_prompt_token_count(
        events, agent_name='worker'
    )

    # The worker's count, plus an estimate for the events from it onward.
    self.assertGreaterEqual(token_count, 5000)

  def test_latest_prompt_token_count_without_agent_name_uses_latest(self):
    events = [
        self._create_agent_event(1.0, 'worker', 5000),
        self._create_agent_event(2.0, 'formatter', 100),
    ]

    token_count = compaction_module._latest_prompt_token_count(events)

    # The formatter's count, plus its own 'response' text.
    self.assertEqual(token_count, 100 + len('response') // 4)

  def test_latest_prompt_token_count_counts_resumed_long_running_response(
      self,
  ):
    long_running_call = types.FunctionCall(id='lr1', name='approve', args={})
    events = [
        self._create_event(1.0, 'inv1', 'hi'),
        Event(
            timestamp=2.0,
            invocation_id='inv1',
            author='agent',
            content=Content(
                role='model', parts=[Part(function_call=long_running_call)]
            ),
            long_running_tool_ids={'lr1'},
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=100
            ),
        ),
        Event(
            timestamp=3.0,
            invocation_id='inv1',
            author='agent',
            content=Content(
                role='user',
                parts=[
                    Part(
                        function_response=types.FunctionResponse(
                            id='lr1',
                            name='approve',
                            response={'status': 'pending'},
                        )
                    )
                ],
            ),
        ),
        Event(
            timestamp=4.0,
            invocation_id='inv1',
            author='agent',
            content=Content(
                role='model', parts=[Part(text='waiting for approval')]
            ),
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=150
            ),
        ),
        Event(
            timestamp=5.0,
            invocation_id='inv2',
            author='user',
            content=Content(
                role='user',
                parts=[
                    Part(
                        function_response=types.FunctionResponse(
                            id='lr1',
                            name='approve',
                            response={'result': 'a' * 4000},
                        )
                    )
                ],
            ),
        ),
    ]

    with self.assertNoLogs('google_adk', level='WARNING'):
      token_count = compaction_module._latest_prompt_token_count(
          events, agent_name='agent'
      )

    # The resumed result answers a call made before the latest count.
    self.assertGreaterEqual(token_count, 150 + 4000 // 4)

  async def test_summarizer_failure_does_not_end_the_invocation(self):
    app = App(
        name='test',
        root_agent=Mock(spec=BaseAgent),
        events_compaction_config=EventsCompactionConfig(
            summarizer=self.mock_compactor,
            compaction_interval=1,
            overlap_size=0,
        ),
    )
    session = Session(
        app_name='test',
        user_id='u1',
        id='s1',
        events=[
            self._create_event(1.0, 'inv1', 'e1'),
            self._create_event(2.0, 'inv2', 'e2'),
        ],
    )
    self.mock_compactor.maybe_summarize_events.side_effect = RuntimeError(
        'summarizer model is unavailable'
    )

    await self._run_sliding_window(app, session, self.mock_session_service)

    self.mock_session_service.append_event.assert_not_called()

  async def test_run_compaction_for_token_threshold_keeps_retention_events(
      self,
  ):
    app = App(
        name='test',
        root_agent=Mock(spec=BaseAgent),
        events_compaction_config=EventsCompactionConfig(
            summarizer=self.mock_compactor,
            compaction_interval=999,
            overlap_size=0,
            token_threshold=50,
            event_retention_size=2,
        ),
    )
    session = Session(
        app_name='test',
        user_id='u1',
        id='s1',
        events=[
            self._create_event(1.0, 'inv1', 'e1'),
            self._create_event(2.0, 'inv2', 'e2'),
            self._create_event(3.0, 'inv3', 'e3'),
            self._create_event(4.0, 'inv4', 'e4'),
            self._create_event(5.0, 'inv5', 'e5', prompt_token_count=100),
        ],
    )

    mock_compacted_event = self._create_compacted_event(
        1.0, 3.0, 'Summary inv1-inv3'
    )
    self.mock_compactor.maybe_summarize_events.return_value = (
        mock_compacted_event
    )

    await self._run_sliding_window(app, session, self.mock_session_service)

    compacted_events_arg = self.mock_compactor.maybe_summarize_events.call_args[
        1
    ]['events']
    self.assertEqual(
        [e.invocation_id for e in compacted_events_arg],
        ['inv1', 'inv2', 'inv3'],
    )
    self.mock_session_service.append_event.assert_called_once_with(
        session=session, event=mock_compacted_event
    )

  async def test_run_compaction_for_token_threshold_keeps_tool_call_pair(
      self,
  ):
    app = App(
        name='test',
        root_agent=Mock(spec=BaseAgent),
        events_compaction_config=EventsCompactionConfig(
            summarizer=self.mock_compactor,
            compaction_interval=999,
            overlap_size=0,
            token_threshold=50,
            event_retention_size=1,
        ),
    )
    session = Session(
        app_name='test',
        user_id='u1',
        id='s1',
        events=[
            self._create_event(1.0, 'inv1', 'e1'),
            self._create_function_call_event(2.0, 'inv2', 'tool-call-1'),
            self._create_function_response_event(
                3.0,
                'inv2',
                'tool-call-1',
                prompt_token_count=100,
            ),
        ],
    )

    mock_compacted_event = self._create_compacted_event(
        1.0, 1.0, 'Summary inv1'
    )
    self.mock_compactor.maybe_summarize_events.return_value = (
        mock_compacted_event
    )

    await self._run_sliding_window(app, session, self.mock_session_service)

    compacted_events_arg = self.mock_compactor.maybe_summarize_events.call_args[
        1
    ]['events']
    self.assertEqual(
        [e.invocation_id for e in compacted_events_arg],
        ['inv1'],
    )
    self.mock_session_service.append_event.assert_called_once_with(
        session=session, event=mock_compacted_event
    )

  async def test_run_compaction_for_token_threshold_equal_threshold_compacts(
      self,
  ):
    app = App(
        name='test',
        root_agent=Mock(spec=BaseAgent),
        events_compaction_config=EventsCompactionConfig(
            summarizer=self.mock_compactor,
            compaction_interval=999,
            overlap_size=0,
            token_threshold=100,
            event_retention_size=1,
        ),
    )
    session = Session(
        app_name='test',
        user_id='u1',
        id='s1',
        events=[
            self._create_event(1.0, 'inv1', 'e1'),
            self._create_event(2.0, 'inv2', 'e2', prompt_token_count=100),
        ],
    )

    mock_compacted_event = self._create_compacted_event(
        1.0, 1.0, 'Summary inv1'
    )
    self.mock_compactor.maybe_summarize_events.return_value = (
        mock_compacted_event
    )

    await self._run_sliding_window(app, session, self.mock_session_service)

    compacted_events_arg = self.mock_compactor.maybe_summarize_events.call_args[
        1
    ]['events']
    self.assertEqual(
        [e.invocation_id for e in compacted_events_arg],
        ['inv1'],
    )
    self.mock_session_service.append_event.assert_called_once_with(
        session=session, event=mock_compacted_event
    )

  async def test_run_compaction_for_token_threshold_seeds_previous_compaction(
      self,
  ):
    app = App(
        name='test',
        root_agent=Mock(spec=BaseAgent),
        events_compaction_config=EventsCompactionConfig(
            summarizer=self.mock_compactor,
            compaction_interval=999,
            overlap_size=0,
            token_threshold=50,
            event_retention_size=2,
        ),
    )
    session = Session(
        app_name='test',
        user_id='u1',
        id='s1',
        events=[
            self._create_event(1.0, 'inv1', 'e1'),
            self._create_event(2.0, 'inv2', 'e2'),
            self._create_compacted_event(1.0, 2.0, 'Summary 1-2'),
            self._create_event(3.0, 'inv3', 'e3'),
            self._create_event(4.0, 'inv4', 'e4'),
            self._create_event(5.0, 'inv5', 'e5'),
            self._create_event(6.0, 'inv6', 'e6', prompt_token_count=100),
        ],
    )

    mock_compacted_event = self._create_compacted_event(1.0, 4.0, 'Summary 1-4')
    self.mock_compactor.maybe_summarize_events.return_value = (
        mock_compacted_event
    )

    await self._run_sliding_window(app, session, self.mock_session_service)

    compacted_events_arg = self.mock_compactor.maybe_summarize_events.call_args[
        1
    ]['events']
    self.assertEqual(
        [e.content.parts[0].text for e in compacted_events_arg],
        ['Summary 1-2', 'e3', 'e4'],
    )
    self.assertEqual(compacted_events_arg[0].timestamp, 1.0)
    self.assertEqual(
        [e.invocation_id for e in compacted_events_arg[1:]],
        ['inv3', 'inv4'],
    )
    self.mock_session_service.append_event.assert_called_once_with(
        session=session, event=mock_compacted_event
    )

  async def test_run_compaction_for_token_threshold_with_zero_retention(
      self,
  ):
    app = App(
        name='test',
        root_agent=Mock(spec=BaseAgent),
        events_compaction_config=EventsCompactionConfig(
            summarizer=self.mock_compactor,
            compaction_interval=999,
            overlap_size=0,
            token_threshold=50,
            event_retention_size=0,
        ),
    )
    session = Session(
        app_name='test',
        user_id='u1',
        id='s1',
        events=[
            self._create_event(1.0, 'inv1', 'e1'),
            self._create_event(2.0, 'inv2', 'e2'),
            self._create_event(3.0, 'inv3', 'e3', prompt_token_count=100),
        ],
    )

    mock_compacted_event = self._create_compacted_event(
        1.0, 3.0, 'Summary inv1-inv3'
    )
    self.mock_compactor.maybe_summarize_events.return_value = (
        mock_compacted_event
    )

    await self._run_sliding_window(app, session, self.mock_session_service)

    compacted_events_arg = self.mock_compactor.maybe_summarize_events.call_args[
        1
    ]['events']
    self.assertEqual(
        [e.invocation_id for e in compacted_events_arg],
        ['inv1', 'inv2', 'inv3'],
    )
    self.mock_session_service.append_event.assert_called_once_with(
        session=session, event=mock_compacted_event
    )

  async def test_run_compaction_for_token_threshold_with_retention_and_overlap(
      self,
  ):
    app = App(
        name='test',
        root_agent=Mock(spec=BaseAgent),
        events_compaction_config=EventsCompactionConfig(
            summarizer=self.mock_compactor,
            compaction_interval=999,
            overlap_size=0,
            token_threshold=50,
            event_retention_size=3,
        ),
    )
    session = Session(
        app_name='test',
        user_id='u1',
        id='s1',
        events=[
            self._create_event(1.0, 'inv1', 'e1'),
            self._create_event(2.0, 'inv2', 'e2'),
            self._create_event(3.0, 'inv3', 'e3'),
            self._create_event(4.0, 'inv4', 'e4'),
            self._create_compacted_event(
                1.0, 1.0, 'Summary 1', appended_ts=5.0
            ),
            self._create_event(6.0, 'inv6', 'e6'),
            self._create_event(7.0, 'inv7', 'e7'),
            self._create_compacted_event(
                1.0, 3.0, 'Summary 1-3', appended_ts=8.0
            ),
            self._create_event(9.0, 'inv9', 'e9', prompt_token_count=100),
        ],
    )

    mock_compacted_event = self._create_compacted_event(1.0, 4.0, 'Summary 1-4')
    self.mock_compactor.maybe_summarize_events.return_value = (
        mock_compacted_event
    )

    await self._run_sliding_window(app, session, self.mock_session_service)

    compacted_events_arg = self.mock_compactor.maybe_summarize_events.call_args[
        1
    ]['events']
    self.assertEqual(
        [e.content.parts[0].text for e in compacted_events_arg],
        ['Summary 1-3', 'e4'],
    )
    self.assertEqual(compacted_events_arg[0].timestamp, 1.0)
    self.assertEqual(compacted_events_arg[1].invocation_id, 'inv4')
    self.mock_session_service.append_event.assert_called_once_with(
        session=session, event=mock_compacted_event
    )

  async def test_run_compaction_for_token_threshold_uses_latest_ordered_seed(
      self,
  ):
    app = App(
        name='test',
        root_agent=Mock(spec=BaseAgent),
        events_compaction_config=EventsCompactionConfig(
            summarizer=self.mock_compactor,
            compaction_interval=999,
            overlap_size=0,
            token_threshold=50,
            event_retention_size=1,
        ),
    )
    session = Session(
        app_name='test',
        user_id='u1',
        id='s1',
        events=[
            self._create_event(1.0, 'inv1', 'e1'),
            self._create_event(2.0, 'inv2', 'e2'),
            self._create_event(3.0, 'inv3', 'e3'),
            self._create_event(4.0, 'inv4', 'e4'),
            self._create_event(5.0, 'inv5', 'e5'),
            self._create_event(15.0, 'inv6', 'e6'),
            self._create_event(20.0, 'inv7', 'e7'),
            self._create_compacted_event(
                15.0, 20.0, 'Summary 15-20', appended_ts=21.0
            ),
            self._create_compacted_event(
                1.0, 5.0, 'Summary 1-5', appended_ts=22.0
            ),
            self._create_event(23.0, 'inv8', 'e8'),
            self._create_event(24.0, 'inv9', 'e9', prompt_token_count=120),
        ],
    )

    mock_compacted_event = self._create_compacted_event(
        1.0, 23.0, 'Summary 1-23'
    )
    self.mock_compactor.maybe_summarize_events.return_value = (
        mock_compacted_event
    )

    await self._run_sliding_window(app, session, self.mock_session_service)

    compacted_events_arg = self.mock_compactor.maybe_summarize_events.call_args[
        1
    ]['events']
    self.assertEqual(
        compacted_events_arg[0].content.parts[0].text, 'Summary 1-5'
    )
    self.assertEqual(
        [e.invocation_id for e in compacted_events_arg[1:]],
        ['inv6', 'inv7', 'inv8'],
    )
    self.mock_session_service.append_event.assert_called_once_with(
        session=session, event=mock_compacted_event
    )

  def test_get_contents_with_multiple_compactions(self):

    # Event timestamps: 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0
    # Compaction 1: covers 1.0 to 4.0 (summary at 4.0)
    # Compaction 2: covers 6.0 to 9.0 (summary at 9.0)
    events = [
        self._create_event(1.0, 'inv1', 'Event 1'),
        self._create_event(2.0, 'inv2', 'Event 2'),
        self._create_event(3.0, 'inv3', 'Event 3'),
        self._create_event(4.0, 'inv4', 'Event 4'),
        self._create_compacted_event(1.0, 4.0, 'Summary 1-4'),
        self._create_event(5.0, 'inv5', 'Event 5'),
        self._create_event(6.0, 'inv6', 'Event 6'),
        self._create_event(7.0, 'inv7', 'Event 7'),
        self._create_event(8.0, 'inv8', 'Event 8'),
        self._create_event(9.0, 'inv9', 'Event 9'),
        self._create_compacted_event(6.0, 9.0, 'Summary 6-9'),
        self._create_event(10.0, 'inv10', 'Event 10'),
    ]

    result_contents = _contents._get_contents(None, events)

    # Expected contents:
    # Summary 1-4 (at timestamp 4.0)
    # Event 5 (at timestamp 5.0)
    # Summary 6-9 (at timestamp 9.0)
    # Event 10 (at timestamp 10.0)
    expected_texts = [
        'Summary 1-4',
        'Event 5',
        'Summary 6-9',
        'Event 10',
    ]
    actual_texts = [c.parts[0].text for c in result_contents]
    self.assertEqual(actual_texts, expected_texts)
    # Verify timestamps are in order

  def test_get_contents_subsumed_compaction_is_hidden(self):
    events = [
        self._create_event(1.0, 'inv1', 'Event 1'),
        self._create_event(2.0, 'inv2', 'Event 2'),
        self._create_event(3.0, 'inv3', 'Event 3'),
        self._create_event(4.0, 'inv4', 'Event 4'),
        self._create_compacted_event(1.0, 1.0, 'Summary 1'),
        self._create_event(6.0, 'inv6', 'Event 6'),
        self._create_event(7.0, 'inv7', 'Event 7'),
        self._create_compacted_event(1.0, 3.0, 'Summary 1-3'),
        self._create_event(9.0, 'inv9', 'Event 9'),
    ]

    result_contents = _contents._get_contents(None, events)
    expected_texts = [
        'Summary 1-3',
        'Event 4',
        'Event 6',
        'Event 7',
        'Event 9',
    ]
    actual_texts = [c.parts[0].text for c in result_contents]
    self.assertEqual(actual_texts, expected_texts)

  def test_get_contents_compaction_appended_late_keeps_newer_events(self):
    events = [
        self._create_event(1.0, 'inv1', 'Event 1'),
        self._create_event(2.0, 'inv2', 'Event 2'),
        self._create_event(3.0, 'inv3', 'Event 3'),
        self._create_event(4.0, 'inv4', 'Event 4'),
        self._create_event(5.0, 'inv5', 'Event 5'),
        self._create_compacted_event(1.0, 3.0, 'Summary 1-3', appended_ts=6.0),
    ]

    result_contents = _contents._get_contents(None, events)
    expected_texts = ['Summary 1-3', 'Event 4', 'Event 5']
    actual_texts = [c.parts[0].text for c in result_contents]
    self.assertEqual(actual_texts, expected_texts)

  def test_get_contents_no_compaction(self):

    events = [
        self._create_event(1.0, 'inv1', 'Event 1'),
        self._create_event(2.0, 'inv2', 'Event 2'),
        self._create_event(3.0, 'inv3', 'Event 3'),
    ]

    result_contents = _contents._get_contents(None, events)
    expected_texts = ['Event 1', 'Event 2', 'Event 3']
    actual_texts = [c.parts[0].text for c in result_contents]
    self.assertEqual(actual_texts, expected_texts)

  def test_get_contents_single_compaction_at_start(self):

    events = [
        self._create_event(1.0, 'inv1', 'Event 1'),
        self._create_event(2.0, 'inv2', 'Event 2'),
        self._create_compacted_event(1.0, 2.0, 'Summary 1-2'),
        self._create_event(3.0, 'inv3', 'Event 3'),
    ]

    result_contents = _contents._get_contents(None, events)
    expected_texts = ['Summary 1-2', 'Event 3']
    actual_texts = [c.parts[0].text for c in result_contents]
    self.assertEqual(actual_texts, expected_texts)

  def test_get_contents_single_compaction_in_middle(self):

    events = [
        self._create_event(1.0, 'inv1', 'Event 1'),
        self._create_event(2.0, 'inv2', 'Event 2'),
        self._create_compacted_event(1.0, 2.0, 'Summary 1-2'),
        self._create_event(3.0, 'inv3', 'Event 3'),
        self._create_event(4.0, 'inv4', 'Event 4'),
        self._create_compacted_event(3.0, 4.0, 'Summary 3-4'),
        self._create_event(5.0, 'inv5', 'Event 5'),
    ]

    result_contents = _contents._get_contents(None, events)
    expected_texts = ['Summary 1-2', 'Summary 3-4', 'Event 5']
    actual_texts = [c.parts[0].text for c in result_contents]
    self.assertEqual(actual_texts, expected_texts)

  def test_get_contents_compaction_at_end(self):

    events = [
        self._create_event(1.0, 'inv1', 'Event 1'),
        self._create_event(2.0, 'inv2', 'Event 2'),
        self._create_event(3.0, 'inv3', 'Event 3'),
        self._create_compacted_event(2.0, 3.0, 'Summary 2-3'),
    ]

    result_contents = _contents._get_contents(None, events)
    expected_texts = ['Event 1', 'Summary 2-3']
    actual_texts = [c.parts[0].text for c in result_contents]
    self.assertEqual(actual_texts, expected_texts)

  def test_get_contents_compaction_at_beginning(self):

    events = [
        self._create_compacted_event(1.0, 2.0, 'Summary 1-2'),
        self._create_event(3.0, 'inv3', 'Event 3'),
        self._create_event(4.0, 'inv4', 'Event 4'),
    ]

    result_contents = _contents._get_contents(None, events)
    expected_texts = ['Summary 1-2', 'Event 3', 'Event 4']
    actual_texts = [c.parts[0].text for c in result_contents]
    self.assertEqual(actual_texts, expected_texts)

  async def test_sliding_window_excludes_pending_function_call_events(self):
    """Sliding-window compaction stops before pending function calls."""
    app = App(
        name='test',
        root_agent=Mock(spec=BaseAgent),
        events_compaction_config=EventsCompactionConfig(
            summarizer=self.mock_compactor,
            compaction_interval=2,
            overlap_size=0,
        ),
    )
    # inv1: normal text, inv2: pending function call (no response)
    events = [
        self._create_event(1.0, 'inv1', 'e1'),
        self._create_function_call_event(2.0, 'inv2', 'pending-call-1'),
        self._create_event(3.0, 'inv3', 'e3'),
    ]
    session = Session(app_name='test', user_id='u1', id='s1', events=events)

    mock_compacted_event = self._create_compacted_event(
        1.0, 3.0, 'Summary without pending'
    )
    self.mock_compactor.maybe_summarize_events.return_value = (
        mock_compacted_event
    )

    await self._run_sliding_window(app, session, self.mock_session_service)

    compacted_events_arg = self.mock_compactor.maybe_summarize_events.call_args[
        1
    ]['events']
    compacted_inv_ids = [e.invocation_id for e in compacted_events_arg]
    self.assertEqual(compacted_inv_ids, ['inv1'])

  async def test_sliding_window_pending_function_call_remains_in_contents(
      self,
  ):
    """Sliding-window compaction keeps pending long-running tool calls in history."""
    app = App(
        name='test',
        root_agent=Mock(spec=BaseAgent),
        events_compaction_config=EventsCompactionConfig(
            summarizer=self.mock_compactor,
            compaction_interval=2,
            overlap_size=0,
        ),
    )
    events = [
        self._create_event(1.0, 'inv1', 'e1'),
        self._create_function_call_event(
            2.0,
            'inv2',
            'pending-call-1',
            long_running_tool_ids={'pending-call-1'},
        ),
        self._create_event(3.0, 'inv3', 'e3'),
    ]
    session = Session(app_name='test', user_id='u1', id='s1', events=events)
    self.mock_compactor.maybe_summarize_events.side_effect = (
        lambda *, events: self._create_compacted_event(
            events[0].timestamp,
            events[-1].timestamp,
            'Summary safe prefix',
        )
    )

    await self._run_sliding_window(app, session, self.mock_session_service)

    appended_event = self.mock_session_service.append_event.call_args[1][
        'event'
    ]
    self.assertEqual(appended_event.actions.compaction.start_timestamp, 1.0)
    self.assertEqual(appended_event.actions.compaction.end_timestamp, 1.0)

    result_contents = _contents._get_contents(None, events + [appended_event])
    self.assertEqual(result_contents[0].parts[0].text, 'Summary safe prefix')
    self.assertEqual(
        result_contents[1].parts[0].function_call.name,
        'tool',
    )
    self.assertEqual(result_contents[2].parts[0].text, 'e3')

  async def test_sliding_window_plain_orphaned_function_call_dropped_from_contents(
      self,
  ):
    """Compaction spares plain pending call, but get_contents prunes it as orphan."""
    app = App(
        name='test',
        root_agent=Mock(spec=BaseAgent),
        events_compaction_config=EventsCompactionConfig(
            summarizer=self.mock_compactor,
            compaction_interval=2,
            overlap_size=0,
        ),
    )
    events = [
        self._create_event(1.0, 'inv1', 'e1'),
        self._create_function_call_event(
            2.0,
            'inv2',
            'unanswered-call-1',
        ),
        self._create_event(3.0, 'inv3', 'e3'),
    ]
    session = Session(app_name='test', user_id='u1', id='s1', events=events)
    self.mock_compactor.maybe_summarize_events.side_effect = (
        lambda *, events: self._create_compacted_event(
            events[0].timestamp,
            events[-1].timestamp,
            'Summary safe prefix',
        )
    )

    await self._run_sliding_window(app, session, self.mock_session_service)

    appended_event = self.mock_session_service.append_event.call_args[1][
        'event'
    ]
    self.assertEqual(appended_event.actions.compaction.start_timestamp, 1.0)
    self.assertEqual(appended_event.actions.compaction.end_timestamp, 1.0)

    result_contents = _contents._get_contents(None, events + [appended_event])
    # The plain unanswered call is pruned as an orphan; e3 survives.
    self.assertEqual(result_contents[0].parts[0].text, 'Summary safe prefix')
    self.assertEqual(result_contents[1].parts[0].text, 'e3')

  async def test_contents_handles_parallel_timestamp_ordering_after_compaction(
      self,
  ):
    """Compaction preserves pairs across out-of-order parallel timestamps."""
    app = App(
        name='test',
        root_agent=Mock(spec=BaseAgent),
        events_compaction_config=EventsCompactionConfig(
            summarizer=self.mock_compactor,
            compaction_interval=999,
            overlap_size=0,
            token_threshold=50,
            event_retention_size=2,
        ),
    )
    analyzer_branch = 'root.parallel.analyzer'
    reproducer_branch = 'root.parallel.reproducer'

    def _branch_event(event, branch, author):
      event.branch = branch
      event.author = author
      return event

    events = [
        self._create_event(1.0, 'inv-user', 'task'),
        # The reproducer starts later but completes and appends first.
        _branch_event(
            self._create_function_call_event(3.0, 'inv-reproducer', 'b1'),
            reproducer_branch,
            'reproducer',
        ),
        _branch_event(
            self._create_function_response_event(4.0, 'inv-reproducer', 'b1'),
            reproducer_branch,
            'reproducer',
        ),
        # The analyzer started earlier, so its call has an earlier timestamp,
        # but its event is appended after the reproducer's completed pair.
        _branch_event(
            self._create_function_call_event(2.0, 'inv-analyzer', 'a1'),
            analyzer_branch,
            'analyzer',
        ),
        _branch_event(
            self._create_function_response_event(
                5.0, 'inv-analyzer', 'a1', prompt_token_count=100
            ),
            analyzer_branch,
            'analyzer',
        ),
    ]
    session = Session(app_name='test', user_id='u1', id='s1', events=events)
    self.mock_compactor.maybe_summarize_events.side_effect = (
        lambda *, events: self._create_compacted_event(
            events[0].timestamp,
            events[-1].timestamp,
            'summary',
            appended_ts=6.0,
        )
    )

    await self._run_sliding_window(app, session, self.mock_session_service)

    appended_event = self.mock_session_service.append_event.call_args[1][
        'event'
    ]
    self.assertEqual(appended_event.actions.compaction.start_timestamp, 1.0)
    self.assertEqual(appended_event.actions.compaction.end_timestamp, 4.0)

    contents = _contents._get_contents(
        analyzer_branch,
        events + [appended_event],
        'analyzer',
        preserve_function_call_ids=True,
    )
    parts = [part for content in contents for part in content.parts]

    call_indices = [
        index
        for index, part in enumerate(parts)
        if part.function_call and part.function_call.id == 'a1'
    ]
    response_indices = [
        index
        for index, part in enumerate(parts)
        if part.function_response and part.function_response.id == 'a1'
    ]
    self.assertEqual(len(call_indices), 1)
    self.assertEqual(len(response_indices), 1)
    self.assertLess(call_indices[0], response_indices[0])

  async def test_sliding_window_orphaned_call_after_prior_compaction_does_not_block_forever(
      self,
  ):
    """An orphaned call in an older invocation does not block compaction."""
    app = App(
        name='test',
        root_agent=Mock(spec=BaseAgent),
        events_compaction_config=EventsCompactionConfig(
            summarizer=self.mock_compactor,
            compaction_interval=2,
            overlap_size=0,
        ),
    )
    events = [
        self._create_compacted_event(1.0, 2.0, 'Summary 1-2'),
        self._create_event(2.5, 'inv3', 'user-msg-3'),
        self._create_function_call_event(3.0, 'inv3', 'orphan-call-1'),
        self._create_event(4.0, 'inv4', 'e4'),
    ]
    session = Session(app_name='test', user_id='u1', id='s1', events=events)
    self.mock_compactor.maybe_summarize_events.side_effect = (
        lambda *, events: self._create_compacted_event(
            events[0].timestamp,
            events[-1].timestamp,
            'Summary inv3-inv4',
        )
    )

    await self._run_sliding_window(app, session, self.mock_session_service)

    self.mock_session_service.append_event.assert_called_once()
    appended_event = self.mock_session_service.append_event.call_args[1][
        'event'
    ]
    self.assertEqual(appended_event.actions.compaction.start_timestamp, 2.5)
    self.assertEqual(appended_event.actions.compaction.end_timestamp, 4.0)

  async def test_abandoned_hitl_confirmation_does_not_block_compaction(
      self,
  ):
    """An abandoned HITL confirmation turn does not block compaction."""
    app = App(
        name='test',
        root_agent=Mock(spec=BaseAgent),
        events_compaction_config=EventsCompactionConfig(
            summarizer=self.mock_compactor,
            compaction_interval=2,
            overlap_size=0,
        ),
    )
    events = [
        self._create_compacted_event(1.0, 2.0, 'Summary 1-2'),
        self._create_function_call_event(3.0, 'inv3', 'call-1'),
        self._create_request_confirmation_call_event(
            3.2, 'inv3', 'confirm-1', 'call-1'
        ),
        self._create_hitl_confirmation_event(3.5, 'inv3', 'call-1'),
        self._create_event(4.0, 'inv4', 'e4'),
    ]
    session = Session(app_name='test', user_id='u1', id='s1', events=events)
    self.mock_compactor.maybe_summarize_events.side_effect = (
        lambda *, events: self._create_compacted_event(
            events[0].timestamp,
            events[-1].timestamp,
            'Summary inv3-inv4',
        )
    )

    await self._run_sliding_window(app, session, self.mock_session_service)

    self.mock_session_service.append_event.assert_called_once()
    appended_event = self.mock_session_service.append_event.call_args[1][
        'event'
    ]
    self.assertEqual(appended_event.actions.compaction.start_timestamp, 3.0)
    self.assertEqual(appended_event.actions.compaction.end_timestamp, 4.0)

  def test_longest_self_contained_prefix_prunes_dead_calls_only_with_session(
      self,
  ):
    """Without the whole session, an unanswered call still ends the prefix."""
    events = [
        self._create_event(1.0, 'inv1', 'e1'),
        self._create_function_call_event(2.0, 'inv1', 'orphan-call'),
        self._create_event(3.0, 'inv2', 'e3'),
    ]

    self.assertEqual(
        compaction_module._longest_self_contained_prefix(events), events[:1]
    )
    self.assertEqual(
        compaction_module._longest_self_contained_prefix(
            events, all_events=events
        ),
        events,
    )

  async def test_token_threshold_excludes_pending_function_call_events(self):
    """Token-threshold compaction stays contiguous before pending calls."""
    app = App(
        name='test',
        root_agent=Mock(spec=BaseAgent),
        events_compaction_config=EventsCompactionConfig(
            summarizer=self.mock_compactor,
            compaction_interval=999,
            overlap_size=0,
            token_threshold=50,
            event_retention_size=0,
        ),
    )
    # inv1: text, inv2: pending function call, inv3: text with token count
    events = [
        self._create_event(1.0, 'inv1', 'e1'),
        self._create_function_call_event(2.0, 'inv2', 'pending-call-1'),
        self._create_event(3.0, 'inv3', 'e3', prompt_token_count=100),
    ]
    session = Session(app_name='test', user_id='u1', id='s1', events=events)

    mock_compacted_event = self._create_compacted_event(
        1.0, 1.0, 'Summary inv1'
    )
    self.mock_compactor.maybe_summarize_events.return_value = (
        mock_compacted_event
    )

    await self._run_sliding_window(app, session, self.mock_session_service)

    compacted_events_arg = self.mock_compactor.maybe_summarize_events.call_args[
        1
    ]['events']
    compacted_inv_ids = [e.invocation_id for e in compacted_events_arg]
    self.assertEqual(compacted_inv_ids, ['inv1'])

  async def test_token_threshold_pending_function_call_remains_in_contents(
      self,
  ):
    """Token-threshold compaction keeps pending long-running tool calls visible."""
    app = App(
        name='test',
        root_agent=Mock(spec=BaseAgent),
        events_compaction_config=EventsCompactionConfig(
            summarizer=self.mock_compactor,
            compaction_interval=999,
            overlap_size=0,
            token_threshold=50,
            event_retention_size=0,
        ),
    )
    events = [
        self._create_event(1.0, 'inv1', 'e1'),
        self._create_function_call_event(
            2.0,
            'inv2',
            'pending-call-1',
            long_running_tool_ids={'pending-call-1'},
        ),
        self._create_event(3.0, 'inv3', 'e3', prompt_token_count=100),
    ]
    session = Session(app_name='test', user_id='u1', id='s1', events=events)
    self.mock_compactor.maybe_summarize_events.side_effect = (
        lambda *, events: self._create_compacted_event(
            events[0].timestamp,
            events[-1].timestamp,
            'Summary safe prefix',
        )
    )

    await self._run_sliding_window(app, session, self.mock_session_service)

    appended_event = self.mock_session_service.append_event.call_args[1][
        'event'
    ]
    self.assertEqual(appended_event.actions.compaction.start_timestamp, 1.0)
    self.assertEqual(appended_event.actions.compaction.end_timestamp, 1.0)

    result_contents = _contents._get_contents(None, events + [appended_event])
    self.assertEqual(result_contents[0].parts[0].text, 'Summary safe prefix')
    self.assertEqual(
        result_contents[1].parts[0].function_call.name,
        'tool',
    )
    self.assertEqual(result_contents[2].parts[0].text, 'e3')

  async def test_completed_function_call_pair_is_still_compacted(self):
    """Completed function call/response pairs must still be compacted."""
    app = App(
        name='test',
        root_agent=Mock(spec=BaseAgent),
        events_compaction_config=EventsCompactionConfig(
            summarizer=self.mock_compactor,
            compaction_interval=2,
            overlap_size=0,
        ),
    )
    # inv1: text, inv2: completed call+response pair, inv3: text
    events = [
        self._create_event(1.0, 'inv1', 'e1'),
        self._create_function_call_event(2.0, 'inv2', 'completed-call-1'),
        self._create_function_response_event(3.0, 'inv2', 'completed-call-1'),
        self._create_event(4.0, 'inv3', 'e3'),
    ]
    session = Session(app_name='test', user_id='u1', id='s1', events=events)

    mock_compacted_event = self._create_compacted_event(
        1.0, 4.0, 'Summary with completed pair'
    )
    self.mock_compactor.maybe_summarize_events.return_value = (
        mock_compacted_event
    )

    await self._run_sliding_window(app, session, self.mock_session_service)

    compacted_events_arg = self.mock_compactor.maybe_summarize_events.call_args[
        1
    ]['events']
    compacted_inv_ids = [e.invocation_id for e in compacted_events_arg]
    # Both the call and response events for inv2 should be compacted.
    self.assertIn('inv1', compacted_inv_ids)
    self.assertEqual(compacted_inv_ids.count('inv2'), 2)
    self.assertIn('inv3', compacted_inv_ids)

  def _create_hitl_confirmation_event(
      self,
      timestamp: float,
      invocation_id: str,
      function_call_id: str,
  ) -> Event:
    """Creates a function response event with a tool confirmation request."""
    return Event(
        timestamp=timestamp,
        invocation_id=invocation_id,
        author='agent',
        content=Content(
            role='user',
            parts=[
                Part(
                    function_response=types.FunctionResponse(
                        id=function_call_id,
                        name='tool',
                        response={
                            'error': 'This tool call requires confirmation.'
                        },
                    )
                )
            ],
        ),
        actions=EventActions(
            requested_tool_confirmations={
                function_call_id: ToolConfirmation(
                    hint='Please confirm this action.'
                )
            },
        ),
    )

  def _create_hitl_auth_event(
      self,
      timestamp: float,
      invocation_id: str,
      function_call_id: str,
  ) -> Event:
    """Creates a function response event with an auth credential request."""
    return Event(
        timestamp=timestamp,
        invocation_id=invocation_id,
        author='agent',
        content=Content(
            role='user',
            parts=[
                Part(
                    function_response=types.FunctionResponse(
                        id=function_call_id,
                        name='tool',
                        response={'error': 'Auth required.'},
                    )
                )
            ],
        ),
        actions=EventActions(
            requested_auth_configs={
                function_call_id: AuthConfig(
                    auth_scheme=CustomAuthScheme(type='custom'),
                )
            },
        ),
    )

  async def test_sliding_window_excludes_hitl_confirmation_events(self):
    """Sliding-window compaction stops before tool confirmation events."""
    app = App(
        name='test',
        root_agent=Mock(spec=BaseAgent),
        events_compaction_config=EventsCompactionConfig(
            summarizer=self.mock_compactor,
            compaction_interval=2,
            overlap_size=0,
        ),
    )
    # inv1: text, inv2: call + HITL confirmation response, inv3: text
    events = [
        self._create_event(1.0, 'inv1', 'e1'),
        self._create_function_call_event(2.0, 'inv2', 'call-1'),
        self._create_hitl_confirmation_event(3.0, 'inv2', 'call-1'),
        self._create_event(4.0, 'inv3', 'e3'),
    ]
    session = Session(app_name='test', user_id='u1', id='s1', events=events)

    mock_compacted_event = self._create_compacted_event(
        1.0, 2.0, 'Summary before hitl'
    )
    self.mock_compactor.maybe_summarize_events.return_value = (
        mock_compacted_event
    )

    await self._run_sliding_window(app, session, self.mock_session_service)

    compacted_events_arg = self.mock_compactor.maybe_summarize_events.call_args[
        1
    ]['events']
    compacted_inv_ids = [e.invocation_id for e in compacted_events_arg]
    # inv2's tool call is still awaiting the final response,
    # so compaction won't summarize it; only the
    # already settled inv1 is compacted.
    self.assertEqual(compacted_inv_ids, ['inv1'])

  async def test_sliding_window_excludes_hitl_auth_events(self):
    """Sliding-window compaction stops before auth credential events."""
    app = App(
        name='test',
        root_agent=Mock(spec=BaseAgent),
        events_compaction_config=EventsCompactionConfig(
            summarizer=self.mock_compactor,
            compaction_interval=2,
            overlap_size=0,
        ),
    )
    events = [
        self._create_event(1.0, 'inv1', 'e1'),
        self._create_function_call_event(2.0, 'inv2', 'call-1'),
        self._create_hitl_auth_event(3.0, 'inv2', 'call-1'),
        self._create_event(4.0, 'inv3', 'e3'),
    ]
    session = Session(app_name='test', user_id='u1', id='s1', events=events)

    mock_compacted_event = self._create_compacted_event(
        1.0, 2.0, 'Summary before auth'
    )
    self.mock_compactor.maybe_summarize_events.return_value = (
        mock_compacted_event
    )

    await self._run_sliding_window(app, session, self.mock_session_service)

    compacted_events_arg = self.mock_compactor.maybe_summarize_events.call_args[
        1
    ]['events']
    compacted_inv_ids = [e.invocation_id for e in compacted_events_arg]
    # inv2's tool call is still awaiting auth approval -- an unfinished
    # call/response pair -- so compaction won't summarize it; only the
    # already settled inv1 is compacted.
    self.assertEqual(compacted_inv_ids, ['inv1'])

  async def test_token_threshold_excludes_hitl_confirmation_events(self):
    """Token-threshold compaction stops before tool confirmation events."""
    app = App(
        name='test',
        root_agent=Mock(spec=BaseAgent),
        events_compaction_config=EventsCompactionConfig(
            summarizer=self.mock_compactor,
            compaction_interval=999,
            overlap_size=0,
            token_threshold=50,
            event_retention_size=0,
        ),
    )
    events = [
        self._create_event(1.0, 'inv1', 'e1'),
        self._create_function_call_event(2.0, 'inv2', 'call-1'),
        self._create_hitl_confirmation_event(3.0, 'inv2', 'call-1'),
        self._create_event(4.0, 'inv3', 'e3', prompt_token_count=100),
    ]
    session = Session(app_name='test', user_id='u1', id='s1', events=events)

    mock_compacted_event = self._create_compacted_event(
        1.0, 2.0, 'Summary inv1-inv2'
    )
    self.mock_compactor.maybe_summarize_events.return_value = (
        mock_compacted_event
    )

    await self._run_sliding_window(app, session, self.mock_session_service)

    compacted_events_arg = self.mock_compactor.maybe_summarize_events.call_args[
        1
    ]['events']
    compacted_inv_ids = [e.invocation_id for e in compacted_events_arg]
    # inv2's tool call is still awaiting confirmation -- an unfinished
    # call/response pair -- so compaction won't summarize it; only the
    # already settled inv1 is compacted.
    self.assertEqual(compacted_inv_ids, ['inv1'])

  async def test_token_threshold_excludes_hitl_auth_events(self):
    """Token-threshold compaction stops before auth credential events."""
    app = App(
        name='test',
        root_agent=Mock(spec=BaseAgent),
        events_compaction_config=EventsCompactionConfig(
            summarizer=self.mock_compactor,
            compaction_interval=999,
            overlap_size=0,
            token_threshold=50,
            event_retention_size=0,
        ),
    )
    events = [
        self._create_event(1.0, 'inv1', 'e1'),
        self._create_function_call_event(2.0, 'inv2', 'call-1'),
        self._create_hitl_auth_event(3.0, 'inv2', 'call-1'),
        self._create_event(4.0, 'inv3', 'e3', prompt_token_count=100),
    ]
    session = Session(app_name='test', user_id='u1', id='s1', events=events)

    mock_compacted_event = self._create_compacted_event(
        1.0, 2.0, 'Summary inv1-inv2'
    )
    self.mock_compactor.maybe_summarize_events.return_value = (
        mock_compacted_event
    )

    await self._run_sliding_window(app, session, self.mock_session_service)

    compacted_events_arg = self.mock_compactor.maybe_summarize_events.call_args[
        1
    ]['events']
    compacted_inv_ids = [e.invocation_id for e in compacted_events_arg]
    # inv2's tool call is still awaiting auth approval -- an unfinished
    # call/response pair -- so compaction won't summarize it; only the
    # already settled inv1 is compacted.
    self.assertEqual(compacted_inv_ids, ['inv1'])

  async def test_hitl_event_at_start_blocks_all_compaction(self):
    """If the first candidate event has HITL, nothing is compacted."""
    app = App(
        name='test',
        root_agent=Mock(spec=BaseAgent),
        events_compaction_config=EventsCompactionConfig(
            summarizer=self.mock_compactor,
            compaction_interval=2,
            overlap_size=0,
        ),
    )
    # The very first event is an HITL confirmation (no preceding function call).
    events = [
        self._create_hitl_confirmation_event(1.0, 'inv1', 'call-1'),
        self._create_event(2.0, 'inv2', 'e2'),
        self._create_event(3.0, 'inv3', 'e3'),
    ]
    session = Session(app_name='test', user_id='u1', id='s1', events=events)

    await self._run_sliding_window(app, session, self.mock_session_service)

    self.mock_compactor.maybe_summarize_events.assert_not_called()
    self.mock_session_service.append_event.assert_not_called()

  async def test_events_before_hitl_are_still_compacted(self):
    """Events before the HITL event are compacted normally."""
    app = App(
        name='test',
        root_agent=Mock(spec=BaseAgent),
        events_compaction_config=EventsCompactionConfig(
            summarizer=self.mock_compactor,
            compaction_interval=2,
            overlap_size=0,
        ),
    )
    # inv1, inv2: text events, inv3: call + HITL confirmation, inv4: text
    # The HITL event at index 3 blocks compaction; events before it are safe.
    events = [
        self._create_event(1.0, 'inv1', 'e1'),
        self._create_event(2.0, 'inv2', 'e2'),
        self._create_function_call_event(3.0, 'inv3', 'call-1'),
        self._create_hitl_confirmation_event(4.0, 'inv3', 'call-1'),
        self._create_event(5.0, 'inv4', 'e4'),
    ]
    session = Session(app_name='test', user_id='u1', id='s1', events=events)

    mock_compacted_event = self._create_compacted_event(
        1.0, 3.0, 'Summary inv1-inv3'
    )
    self.mock_compactor.maybe_summarize_events.return_value = (
        mock_compacted_event
    )

    await self._run_sliding_window(app, session, self.mock_session_service)

    compacted_events_arg = self.mock_compactor.maybe_summarize_events.call_args[
        1
    ]['events']
    compacted_inv_ids = [e.invocation_id for e in compacted_events_arg]
    # inv3's tool call is still awaiting confirmation -- an unfinished
    # call/response pair -- so compaction stops before it; the settled inv1
    # and inv2 are compacted.
    self.assertEqual(compacted_inv_ids, ['inv1', 'inv2'])

  async def test_resolved_hitl_confirmation_is_compactable(self):
    """A HITL confirmation followed by a resolved tool response is compactable."""
    app = App(
        name='test',
        root_agent=Mock(spec=BaseAgent),
        events_compaction_config=EventsCompactionConfig(
            summarizer=self.mock_compactor,
            compaction_interval=2,
            overlap_size=0,
        ),
    )
    # inv1: text, inv2: call + HITL request + resolved response (same call-1
    # id), inv3: text. The resolved HITL is safe to compact.
    events = [
        self._create_event(1.0, 'inv1', 'e1'),
        self._create_function_call_event(2.0, 'inv2', 'call-1'),
        self._create_hitl_confirmation_event(3.0, 'inv2', 'call-1'),
        self._create_function_response_event(4.0, 'inv2', 'call-1'),
        self._create_event(5.0, 'inv3', 'e3'),
    ]
    session = Session(app_name='test', user_id='u1', id='s1', events=events)

    mock_compacted_event = self._create_compacted_event(
        1.0, 5.0, 'Summary including resolved hitl'
    )
    self.mock_compactor.maybe_summarize_events.return_value = (
        mock_compacted_event
    )

    await self._run_sliding_window(app, session, self.mock_session_service)

    compacted_events_arg = self.mock_compactor.maybe_summarize_events.call_args[
        1
    ]['events']
    compacted_inv_ids = [e.invocation_id for e in compacted_events_arg]
    # Resolved HITL doesn't block; all events through inv3 compact together.
    self.assertEqual(
        compacted_inv_ids, ['inv1', 'inv2', 'inv2', 'inv2', 'inv3']
    )

  async def test_resolved_hitl_auth_is_compactable(self):
    """A HITL auth request followed by a resolved tool response is compactable."""
    app = App(
        name='test',
        root_agent=Mock(spec=BaseAgent),
        events_compaction_config=EventsCompactionConfig(
            summarizer=self.mock_compactor,
            compaction_interval=2,
            overlap_size=0,
        ),
    )
    events = [
        self._create_event(1.0, 'inv1', 'e1'),
        self._create_function_call_event(2.0, 'inv2', 'call-1'),
        self._create_hitl_auth_event(3.0, 'inv2', 'call-1'),
        self._create_function_response_event(4.0, 'inv2', 'call-1'),
        self._create_event(5.0, 'inv3', 'e3'),
    ]
    session = Session(app_name='test', user_id='u1', id='s1', events=events)

    mock_compacted_event = self._create_compacted_event(
        1.0, 5.0, 'Summary including resolved auth'
    )
    self.mock_compactor.maybe_summarize_events.return_value = (
        mock_compacted_event
    )

    await self._run_sliding_window(app, session, self.mock_session_service)

    compacted_events_arg = self.mock_compactor.maybe_summarize_events.call_args[
        1
    ]['events']
    compacted_inv_ids = [e.invocation_id for e in compacted_events_arg]
    self.assertEqual(
        compacted_inv_ids, ['inv1', 'inv2', 'inv2', 'inv2', 'inv3']
    )

  def _create_request_confirmation_call_event(
      self,
      timestamp: float,
      invocation_id: str,
      request_confirmation_id: str,
      original_function_call_id: str,
  ) -> Event:
    """Creates the synthetic adk_request_confirmation function-call event."""
    # Mirrors functions.generate_request_confirmation_event: real ADK emits a
    # separate event whose function call has its own distinct id (registered in
    # long_running_tool_ids) and only references the original call id in its
    # args. See tests/unittests/runners/test_run_tool_confirmation.py.
    return Event(
        timestamp=timestamp,
        invocation_id=invocation_id,
        author='agent',
        content=Content(
            role='model',
            parts=[
                Part(
                    function_call=types.FunctionCall(
                        id=request_confirmation_id,
                        name='adk_request_confirmation',
                        args={
                            'originalFunctionCall': {
                                'id': original_function_call_id
                            }
                        },
                    )
                )
            ],
        ),
        long_running_tool_ids={request_confirmation_id},
    )

  def _create_request_confirmation_response_event(
      self,
      timestamp: float,
      invocation_id: str,
      request_confirmation_id: str,
  ) -> Event:
    """Creates the function_response that resolves the confirmation call."""
    return Event(
        timestamp=timestamp,
        invocation_id=invocation_id,
        author='user',
        content=Content(
            role='user',
            parts=[
                Part(
                    function_response=types.FunctionResponse(
                        id=request_confirmation_id,
                        name='adk_request_confirmation',
                        response={'confirmed': True},
                    )
                )
            ],
        ),
    )

  async def test_sliding_window_real_hitl_shape_blocks_compaction(self):
    """Faithful 3-event HITL turn (two ids) that blocks compaction.

    Unlike the other HITL tests, this mirrors the event stream emitted by the
    ADK runtime in functions.generate_request_confirmation_event: a
    confirmation-required call produces function_call(call-1),
    function_call(adk_request_confirmation) with its own distinct
    client-generated id (registered in long_running_tool_ids), then the
    placeholder function_response(call-1) requesting confirmation. Both the tool
    call and the still-unanswered confirmation call are open, so nothing past
    inv1 may be compacted.
    """
    app = App(
        name='test',
        root_agent=Mock(spec=BaseAgent),
        events_compaction_config=EventsCompactionConfig(
            summarizer=self.mock_compactor,
            compaction_interval=2,
            overlap_size=0,
        ),
    )
    events = [
        self._create_event(1.0, 'inv1', 'e1'),
        self._create_function_call_event(2.0, 'inv2', 'call-1'),
        self._create_request_confirmation_call_event(
            3.0, 'inv2', 'confirm-1', 'call-1'
        ),
        self._create_hitl_confirmation_event(4.0, 'inv2', 'call-1'),
        self._create_event(5.0, 'inv3', 'e3'),
    ]
    session = Session(app_name='test', user_id='u1', id='s1', events=events)

    mock_compacted_event = self._create_compacted_event(
        1.0, 1.0, 'Summary inv1'
    )
    self.mock_compactor.maybe_summarize_events.return_value = (
        mock_compacted_event
    )

    await self._run_sliding_window(app, session, self.mock_session_service)

    compacted_events_arg = self.mock_compactor.maybe_summarize_events.call_args[
        1
    ]['events']
    compacted_inv_ids = [e.invocation_id for e in compacted_events_arg]
    # Only inv1 is self-contained: call-1 awaits confirmation and the
    # adk_request_confirmation call (confirm-1) has no response in the window.
    self.assertEqual(compacted_inv_ids, ['inv1'])

  async def test_sliding_window_real_hitl_shape_resolved_is_compactable(self):
    """Faithful resolved HITL turn (both ids closed) compacts fully.

    Adds the two resolving responses seen on resume:
    function_response(adk_request_confirmation) closes the confirmation call and
    function_response(call-1) returns the tool result. With every obligation
    closed, the whole span is safe to compact.
    """
    app = App(
        name='test',
        root_agent=Mock(spec=BaseAgent),
        events_compaction_config=EventsCompactionConfig(
            summarizer=self.mock_compactor,
            compaction_interval=2,
            overlap_size=0,
        ),
    )
    events = [
        self._create_event(1.0, 'inv1', 'e1'),
        self._create_function_call_event(2.0, 'inv2', 'call-1'),
        self._create_request_confirmation_call_event(
            3.0, 'inv2', 'confirm-1', 'call-1'
        ),
        self._create_hitl_confirmation_event(4.0, 'inv2', 'call-1'),
        self._create_request_confirmation_response_event(
            5.0, 'inv3', 'confirm-1'
        ),
        self._create_function_response_event(6.0, 'inv3', 'call-1'),
        self._create_event(7.0, 'inv4', 'e7'),
    ]
    session = Session(app_name='test', user_id='u1', id='s1', events=events)

    mock_compacted_event = self._create_compacted_event(
        1.0, 7.0, 'Summary resolved real hitl'
    )
    self.mock_compactor.maybe_summarize_events.return_value = (
        mock_compacted_event
    )

    await self._run_sliding_window(app, session, self.mock_session_service)

    compacted_events_arg = self.mock_compactor.maybe_summarize_events.call_args[
        1
    ]['events']
    compacted_inv_ids = [e.invocation_id for e in compacted_events_arg]
    # Both call-1 and confirm-1 are resolved, so the full span compacts.
    self.assertEqual(
        compacted_inv_ids,
        ['inv1', 'inv2', 'inv2', 'inv2', 'inv3', 'inv3', 'inv4'],
    )

  async def test_sliding_window_stops_compaction_at_open_obligations(
      self,
  ):
    """Compaction stops at the first still-open call/HITL obligation."""
    app = App(
        name='test',
        root_agent=Mock(spec=BaseAgent),
        events_compaction_config=EventsCompactionConfig(
            summarizer=self.mock_compactor,
            compaction_interval=2,
            overlap_size=0,
        ),
    )
    # inv2's call-a only resolves at inv5, and inv4's call-b never resolves,
    # so no prefix past inv1 is self-contained.
    events = [
        self._create_event(1.0, 'inv1', 'e1'),
        self._create_function_call_event(2.0, 'inv2', 'call-a'),
        self._create_hitl_confirmation_event(3.0, 'inv3', 'call-a'),
        self._create_function_call_event(4.0, 'inv4', 'call-b'),
        self._create_function_response_event(5.0, 'inv5', 'call-a'),
    ]
    session = Session(app_name='test', user_id='u1', id='s1', events=events)

    mock_compacted_event = self._create_compacted_event(
        1.0, 3.0, 'Summary including resolved hitl'
    )
    self.mock_compactor.maybe_summarize_events.return_value = (
        mock_compacted_event
    )

    await self._run_sliding_window(app, session, self.mock_session_service)

    compacted_events_arg = self.mock_compactor.maybe_summarize_events.call_args[
        1
    ]['events']
    compacted_inv_ids = [e.invocation_id for e in compacted_events_arg]
    self.assertEqual(compacted_inv_ids, ['inv1'])

  async def test_token_threshold_resolved_hitl_outside_window_is_compactable(
      self,
  ):
    """Token-threshold: HITL with resolver past the truncation point compacts."""
    app = App(
        name='test',
        root_agent=Mock(spec=BaseAgent),
        events_compaction_config=EventsCompactionConfig(
            summarizer=self.mock_compactor,
            compaction_interval=999,
            overlap_size=0,
            token_threshold=50,
            event_retention_size=0,
        ),
    )
    events = [
        self._create_event(1.0, 'inv1', 'e1'),
        self._create_function_call_event(2.0, 'inv2', 'call-a'),
        self._create_hitl_confirmation_event(3.0, 'inv3', 'call-a'),
        self._create_function_call_event(4.0, 'inv4', 'call-b'),
        self._create_function_response_event(
            5.0, 'inv5', 'call-a', prompt_token_count=100
        ),
    ]
    session = Session(app_name='test', user_id='u1', id='s1', events=events)

    mock_compacted_event = self._create_compacted_event(
        1.0, 3.0, 'Summary including resolved hitl'
    )
    self.mock_compactor.maybe_summarize_events.return_value = (
        mock_compacted_event
    )

    await self._run_sliding_window(app, session, self.mock_session_service)

    compacted_events_arg = self.mock_compactor.maybe_summarize_events.call_args[
        1
    ]['events']
    compacted_inv_ids = [e.invocation_id for e in compacted_events_arg]
    self.assertEqual(compacted_inv_ids, ['inv1'])


@pytest.mark.asyncio
async def test_run_compaction_for_token_threshold_adds_summary_trace(
    span_exporter: InMemorySpanExporter,
):
  session = Session(
      app_name='app',
      user_id='user',
      id='session-id',
      events=[
          _create_trace_test_event(
              timestamp=1.0, invocation_id='inv1', text='e1'
          ),
          _create_trace_test_event(
              timestamp=2.0, invocation_id='inv2', text='e2'
          ),
          _create_trace_test_event(
              timestamp=3.0,
              invocation_id='inv3',
              text='e3',
              prompt_token_count=100,
          ),
      ],
  )
  session_service = AsyncMock(spec=BaseSessionService)
  compacted_event = _create_trace_compacted_event(
      start_ts=1.0, end_ts=2.0, summary_text='summary'
  )
  summarizer = _StubSummarizer(compacted_event)
  config = EventsCompactionConfig(
      summarizer=summarizer,
      compaction_interval=999,
      overlap_size=0,
      token_threshold=50,
      event_retention_size=1,
  )

  compacted = (
      await (
          compaction_module._run_compaction_for_token_threshold_config(
              config=config,
              session=session,
              session_service=session_service,
              agent=Mock(spec=BaseAgent),
          )
      )
  )

  assert compacted is True
  spans = span_exporter.get_finished_spans()
  summary_span = next(
      span for span in spans if span.name == 'compact_events token_threshold'
  )
  assert summary_span.attributes['gen_ai.conversation.id'] == 'session-id'
  assert (
      summary_span.attributes['gen_ai.compaction.trigger'] == 'token_threshold'
  )
  assert summary_span.attributes['gen_ai.compaction.event_count'] == 2
  assert summary_span.attributes['gen_ai.compaction.token_threshold'] == 50
  assert summary_span.attributes['gen_ai.compaction.event_retention_size'] == 1
  assert (
      summary_span.attributes['gen_ai.compaction.result_event_id']
      == 'compacted-event-id'
  )


@pytest.mark.asyncio
async def test_run_compaction_for_token_threshold_with_agent_name():
  """Tests compaction with tool responses and non-empty agent name."""
  # pylint: disable=protected-access
  large_response = {'result': 'a' * 100}
  session = Session(
      app_name='app',
      user_id='user',
      id='session-id',
      events=[
          _create_trace_test_event(
              timestamp=1.0, invocation_id='inv1', text='small'
          ),
          Event(
              timestamp=2.0,
              invocation_id='inv2',
              author='agent',
              content=Content(
                  role='user',
                  parts=[
                      Part(
                          function_response=types.FunctionResponse(
                              id='call1',
                              name='tool',
                              response=large_response,
                          )
                      )
                  ],
              ),
          ),
      ],
  )
  session_service = AsyncMock(spec=BaseSessionService)
  compacted_event = _create_trace_compacted_event(
      start_ts=1.0, end_ts=2.0, summary_text='summary'
  )
  summarizer = _StubSummarizer(compacted_event)
  config = EventsCompactionConfig(
      summarizer=summarizer,
      compaction_interval=999,
      overlap_size=0,
      token_threshold=30,  # Requires ~120 chars.
      event_retention_size=0,
  )

  # Run with agent_name. Tool response should be counted, triggering compaction.
  compacted = (
      await compaction_module._run_compaction_for_token_threshold_config(
          config=config,
          session=session,
          session_service=session_service,
          agent=Mock(spec=BaseAgent),
          agent_name='my_agent',
      )
  )

  assert compacted
  assert summarizer.called_with_events is not None
  # Both events should be compacted.
  assert [e.invocation_id for e in summarizer.called_with_events] == [
      'inv1',
      'inv2',
  ]


@pytest.mark.asyncio
async def test_token_threshold_counts_tool_responses_after_latest_prompt_count():
  """Tool output appended after the last model call counts toward the threshold.

  The last model call measured 200 prompt tokens, under the threshold of 300,
  but the tool response it triggered adds ~500 more, so the next request is
  over the threshold and must be compacted before it is sent.
  """
  # pylint: disable=protected-access
  session = Session(
      app_name='app',
      user_id='user',
      id='session-id',
      events=[
          _create_trace_test_event(
              timestamp=1.0, invocation_id='inv1', text='question'
          ),
          Event(
              timestamp=2.0,
              invocation_id='inv1',
              author='agent',
              content=Content(
                  role='model',
                  parts=[
                      Part(
                          function_call=types.FunctionCall(
                              id='call1', name='read_file', args={}
                          )
                      )
                  ],
              ),
              usage_metadata=types.GenerateContentResponseUsageMetadata(
                  prompt_token_count=200
              ),
          ),
          Event(
              timestamp=3.0,
              invocation_id='inv1',
              author='agent',
              content=Content(
                  role='user',
                  parts=[
                      Part(
                          function_response=types.FunctionResponse(
                              id='call1',
                              name='read_file',
                              response={'result': 'a' * 2000},
                          )
                      )
                  ],
              ),
          ),
      ],
  )
  session_service = AsyncMock(spec=BaseSessionService)
  compacted_event = _create_trace_compacted_event(
      start_ts=1.0, end_ts=3.0, summary_text='summary'
  )
  summarizer = _StubSummarizer(compacted_event)
  config = EventsCompactionConfig(
      summarizer=summarizer,
      compaction_interval=999,
      overlap_size=0,
      token_threshold=300,
      event_retention_size=0,
  )

  compacted = (
      await compaction_module._run_compaction_for_token_threshold_config(
          config=config,
          session=session,
          session_service=session_service,
          agent=Mock(spec=BaseAgent),
          agent_name='agent',
      )
  )

  assert compacted


@pytest.mark.asyncio
async def test_run_compaction_for_sliding_window_adds_summary_trace(
    span_exporter: InMemorySpanExporter,
):
  compacted_event = _create_trace_compacted_event(
      start_ts=1.0, end_ts=4.0, summary_text='summary'
  )
  summarizer = _StubSummarizer(compacted_event)
  app = App(
      name='test',
      root_agent=Mock(spec=BaseAgent),
      events_compaction_config=EventsCompactionConfig(
          summarizer=summarizer,
          compaction_interval=2,
          overlap_size=1,
      ),
  )
  session = Session(
      app_name='test',
      user_id='u1',
      id='session-id',
      events=[
          _create_trace_test_event(
              timestamp=1.0, invocation_id='inv1', text='e1'
          ),
          _create_trace_test_event(
              timestamp=2.0, invocation_id='inv2', text='e2'
          ),
          _create_trace_test_event(
              timestamp=3.0, invocation_id='inv3', text='e3'
          ),
          _create_trace_test_event(
              timestamp=4.0, invocation_id='inv4', text='e4'
          ),
      ],
  )
  session_service = AsyncMock(spec=BaseSessionService)

  async for _ in _run_compaction_for_sliding_window(
      app, session, session_service
  ):
    pass

  spans = span_exporter.get_finished_spans()
  summary_span = next(
      span for span in spans if span.name == 'compact_events sliding_window'
  )
  assert summary_span.attributes['gen_ai.conversation.id'] == 'session-id'
  assert (
      summary_span.attributes['gen_ai.compaction.trigger'] == 'sliding_window'
  )
  assert summary_span.attributes['gen_ai.compaction.event_count'] == 4
  assert summary_span.attributes['gen_ai.compaction.compaction_interval'] == 2
  assert summary_span.attributes['gen_ai.compaction.overlap_size'] == 1
  assert (
      summary_span.attributes['gen_ai.compaction.result_event_id']
      == 'compacted-event-id'
  )
  assert 'error.type' not in summary_span.attributes


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'error, expected_error_type',
    [
        (RuntimeError('summarizer model is unavailable'), 'RuntimeError'),
        (genai_errors.ClientError(429, {'message': 'quota exceeded'}), '429'),
    ],
)
async def test_summarizer_failure_marks_the_compaction_span_as_error(
    span_exporter: InMemorySpanExporter,
    error: Exception,
    expected_error_type: str,
):
  summarizer = _StubSummarizer(None, error=error)
  app = App(
      name='test',
      root_agent=Mock(spec=BaseAgent),
      events_compaction_config=EventsCompactionConfig(
          summarizer=summarizer,
          compaction_interval=2,
          overlap_size=1,
      ),
  )
  session = Session(
      app_name='test',
      user_id='u1',
      id='session-id',
      events=[
          _create_trace_test_event(
              timestamp=1.0, invocation_id='inv1', text='e1'
          ),
          _create_trace_test_event(
              timestamp=2.0, invocation_id='inv2', text='e2'
          ),
      ],
  )
  session_service = AsyncMock(spec=BaseSessionService)

  async for _ in _run_compaction_for_sliding_window(
      app, session, session_service
  ):
    pass

  summary_span = next(
      span
      for span in span_exporter.get_finished_spans()
      if span.name == 'compact_events sliding_window'
  )
  assert summary_span.status.status_code == StatusCode.ERROR
  assert summary_span.status.description == type(error).__name__
  assert summary_span.attributes['error.type'] == expected_error_type


@pytest.mark.asyncio
@pytest.mark.parametrize('summarizer_fails', [False, True])
async def test_compaction_span_records_summarizer_model_and_token_usage(
    span_exporter: InMemorySpanExporter,
    summarizer_fails: bool,
):
  """The compaction span must attribute the summarizer call's cost.

  The summarizer calls its model outside the normal model-call path, so
  without these attributes a trace under-reports tokens and cannot tell a
  failing summarizer from a failing agent model.
  """
  # pylint: disable=protected-access
  mock_llm = AsyncMock(spec=BaseLlm)
  mock_llm.model = 'summarizer-model'

  async def _generate(*args, **kwargs):
    if summarizer_fails:
      raise RuntimeError('summarizer model is unavailable')
    yield LlmResponse(
        content=Content(role='model', parts=[Part(text='summary')]),
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=120,
            candidates_token_count=30,
            thoughts_token_count=5,
            cached_content_token_count=40,
        ),
    )

  mock_llm.generate_content_async.side_effect = _generate
  events = [
      _create_trace_test_event(timestamp=1.0, invocation_id='inv1', text='e1'),
      _create_trace_test_event(timestamp=2.0, invocation_id='inv2', text='e2'),
  ]
  config = EventsCompactionConfig(
      summarizer=LlmEventSummarizer(llm=mock_llm),
      compaction_interval=2,
      overlap_size=0,
  )

  await compaction_module._summarize_events_with_trace(
      session=Session(app_name='app', user_id='user', id='session-id'),
      config=config,
      events=events,
      events_to_compact=events,
      trigger='sliding_window',
  )

  summary_span = next(
      span
      for span in span_exporter.get_finished_spans()
      if span.name == 'compact_events sliding_window'
  )
  assert summary_span.attributes['gen_ai.request.model'] == 'summarizer-model'
  if summarizer_fails:
    assert summary_span.status.status_code == StatusCode.ERROR
    assert 'gen_ai.compaction.usage.input_tokens' not in (
        summary_span.attributes
    )
  else:
    # Namespaced, not gen_ai.usage.*: an auto-instrumented child inference
    # span already carries gen_ai.usage.* for this call, so repeating those
    # keys here would double-count tokens summed across spans.
    assert not any(
        key.startswith('gen_ai.usage.') for key in summary_span.attributes
    )
    assert (
        summary_span.attributes['gen_ai.compaction.usage.input_tokens'] == 120
    )
    # Output sums candidate and reasoning tokens, as on inference spans.
    assert (
        summary_span.attributes['gen_ai.compaction.usage.output_tokens'] == 35
    )
    assert (
        summary_span.attributes[
            'gen_ai.compaction.usage.cache_read.input_tokens'
        ]
        == 40
    )
    assert (
        summary_span.attributes[
            'gen_ai.compaction.usage.reasoning.output_tokens'
        ]
        == 5
    )


@pytest.mark.asyncio
async def test_compaction_span_records_usage_of_discarded_summary(
    span_exporter: InMemorySpanExporter,
):
  """A MAX_TOKENS-discarded summary returns no event but still cost tokens."""
  mock_llm = AsyncMock(spec=BaseLlm)
  mock_llm.model = 'summarizer-model'

  async def _generate(*args, **kwargs):
    yield LlmResponse(
        content=Content(role='model', parts=[Part(text='cut off')]),
        finish_reason=types.FinishReason.MAX_TOKENS,
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=200,
            candidates_token_count=50,
        ),
    )

  mock_llm.generate_content_async.side_effect = _generate
  events = [
      _create_trace_test_event(timestamp=1.0, invocation_id='inv1', text='e1'),
      _create_trace_test_event(timestamp=2.0, invocation_id='inv2', text='e2'),
  ]
  config = EventsCompactionConfig(
      summarizer=LlmEventSummarizer(llm=mock_llm),
      compaction_interval=2,
      overlap_size=0,
  )

  result = await compaction_module._summarize_events_with_trace(
      session=Session(app_name='app', user_id='user', id='session-id'),
      config=config,
      events=events,
      events_to_compact=events,
      trigger='sliding_window',
  )

  assert result is None
  summary_span = next(
      span
      for span in span_exporter.get_finished_spans()
      if span.name == 'compact_events sliding_window'
  )
  assert summary_span.attributes['gen_ai.request.model'] == 'summarizer-model'
  assert summary_span.attributes['gen_ai.compaction.usage.input_tokens'] == 200
  assert summary_span.attributes['gen_ai.compaction.usage.output_tokens'] == 50
  assert 'gen_ai.compaction.result_event_id' not in summary_span.attributes


@pytest.mark.asyncio
async def test_concurrent_compactions_keep_discarded_usage_per_session(
    span_exporter: InMemorySpanExporter,
):
  """A shared summarizer must not mix discarded usage across sessions.

  One summarizer instance serves every session, and two sessions can
  compact at once. Session A's usage-only chunk lands first, session B's
  whole call runs, then A's discarded summary arrives without usage of
  its own -- A's span must still carry A's tokens, not B's.
  """
  mock_llm = AsyncMock(spec=BaseLlm)
  mock_llm.model = 'summarizer-model'
  release_a = asyncio.Event()

  async def _generate(llm_request, stream=False):
    prompt = llm_request.contents[0].parts[0].text
    if 'session-a-marker' in prompt:
      yield LlmResponse(
          usage_metadata=types.GenerateContentResponseUsageMetadata(
              prompt_token_count=200,
              candidates_token_count=50,
          ),
      )
      await release_a.wait()
      yield LlmResponse(
          content=Content(role='model', parts=[Part(text='cut off')]),
          finish_reason=types.FinishReason.MAX_TOKENS,
      )
    else:
      # Set before yielding: the consumer breaks on content and closes
      # this generator, so code after the yield would never run.
      release_a.set()
      yield LlmResponse(
          content=Content(role='model', parts=[Part(text='cut off')]),
          finish_reason=types.FinishReason.MAX_TOKENS,
          usage_metadata=types.GenerateContentResponseUsageMetadata(
              prompt_token_count=300,
              candidates_token_count=60,
          ),
      )

  mock_llm.generate_content_async.side_effect = _generate
  config = EventsCompactionConfig(
      summarizer=LlmEventSummarizer(llm=mock_llm),
      compaction_interval=2,
      overlap_size=0,
  )

  async def _compact(session_id: str, marker: str):
    events = [
        _create_trace_test_event(
            timestamp=1.0, invocation_id='inv1', text=marker
        ),
        _create_trace_test_event(
            timestamp=2.0, invocation_id='inv2', text='e2'
        ),
    ]
    return await compaction_module._summarize_events_with_trace(
        session=Session(app_name='app', user_id='user', id=session_id),
        config=config,
        events=events,
        events_to_compact=events,
        trigger='sliding_window',
    )

  results = await asyncio.gather(
      _compact('session-a', 'session-a-marker'),
      _compact('session-b', 'session-b-marker'),
  )

  assert results == [None, None]
  spans = {
      span.attributes['gen_ai.conversation.id']: span
      for span in span_exporter.get_finished_spans()
      if span.name == 'compact_events sliding_window'
  }
  assert (
      spans['session-a'].attributes['gen_ai.compaction.usage.input_tokens']
      == 200
  )
  assert (
      spans['session-a'].attributes['gen_ai.compaction.usage.output_tokens']
      == 50
  )
  assert (
      spans['session-b'].attributes['gen_ai.compaction.usage.input_tokens']
      == 300
  )
  assert (
      spans['session-b'].attributes['gen_ai.compaction.usage.output_tokens']
      == 60
  )


@pytest.mark.asyncio
@pytest.mark.parametrize('summarized', [True, False])
async def test_summarize_events_with_trace_counts_only_a_produced_summary(
    monkeypatch: pytest.MonkeyPatch, summarized: bool
):
  """A summarizer that returns nothing compacted nothing."""
  # pylint: disable=protected-access
  count_compaction = Mock()
  monkeypatch.setattr(
      compaction_module._instrumentation, 'count_compaction', count_compaction
  )
  summary = None
  if summarized:
    summary = _create_trace_compacted_event(
        start_ts=1.0, end_ts=2.0, summary_text='summary'
    )
  config = EventsCompactionConfig(
      summarizer=_StubSummarizer(summary),
      compaction_interval=2,
      overlap_size=0,
  )

  await compaction_module._summarize_events_with_trace(
      session=Session(app_name='app', user_id='user', id='session-id'),
      config=config,
      events=[],
      events_to_compact=[],
      trigger='sliding_window',
  )

  assert count_compaction.call_count == (1 if summarized else 0)


def test_count_chars_in_content():
  """Tests counting characters in Content objects."""
  # pylint: disable=protected-access
  # 1. Text only
  content = types.Content(role='user', parts=[types.Part(text='hello')])
  assert compaction_module._count_chars_in_content(content) == 5

  # 2. Function Call
  content = types.Content(
      role='model',
      parts=[
          types.Part(
              function_call=types.FunctionCall(
                  id='call1',
                  name='my_tool',
                  args={'arg1': 'val1'},
              )
          )
      ],
  )
  expected_args_len = len(json.dumps({'arg1': 'val1'}))
  assert (
      compaction_module._count_chars_in_content(content)
      == 7 + expected_args_len
  )

  # 3. Function Response (JSON serializable)
  content = types.Content(
      role='user',
      parts=[
          types.Part(
              function_response=types.FunctionResponse(
                  id='call1',
                  name='my_tool',
                  response={'result': 'success'},
              )
          )
      ],
  )
  expected_resp_len = len(json.dumps({'result': 'success'}))
  assert (
      compaction_module._count_chars_in_content(content)
      == 7 + expected_resp_len
  )

  # 4. Function Response (Non-serializable fallback to str)
  class BadObject:

    def __str__(self):
      return 'bad'

    def __repr__(self):
      return 'bad'

  content = types.Content(
      role='user',
      parts=[
          types.Part(
              function_response=types.FunctionResponse(
                  id='call1',
                  name='my_tool',
                  response={'result': BadObject()},
              )
          )
      ],
  )
  # dict __str__ uses repr on values, so:
  # str({"result": BadObject()}) -> "{'result': bad}" (15 chars)
  # "my_tool" (7) + "{'result': bad}" (15) = 22
  assert compaction_module._count_chars_in_content(content) == 7 + 15


def test_count_chars_in_content_non_ascii_response_not_escaped():
  """Non-ASCII tool responses must not be inflated by JSON escaping.

  ``json.dumps`` defaults to ``ensure_ascii=True``, turning each non-ASCII
  character into a 6-character ``\\uXXXX`` escape. Counting the escaped string
  overestimates the prompt size ~2-3x for CJK/Cyrillic/Greek content, so the
  token-threshold compaction fires long before the prompt reaches the limit.
  """
  # pylint: disable=protected-access
  text = (  # "Відповідно"
      '\u0412\u0456\u0434\u043f\u043e\u0432\u0456\u0434\u043d\u043e'
  )
  content = types.Content(
      role='user',
      parts=[
          types.Part(
              function_response=types.FunctionResponse(
                  id='call1',
                  name='my_tool',
                  response={'text': text},
              )
          )
      ],
  )
  # "my_tool" (7) plus the JSON-rendered payload. With ensure_ascii=False the
  # 8 non-ASCII characters stay one character each instead of \uXXXX (6 each).
  unescaped_len = len(json.dumps({'text': text}, ensure_ascii=False))
  escaped_len = len(json.dumps({'text': text}))
  counted = compaction_module._count_chars_in_content(content)
  assert counted == 7 + unescaped_len
  assert counted < 7 + escaped_len


def test_count_chars_in_content_function_call_args_non_ascii():
  """``function_call.args`` is measured without JSON escaping.

  The default ``json.dumps`` escapes every non-ASCII character to a
  six-character ``\\uXXXX`` run; counting the escaped form over-states how
  much prompt space the arguments actually occupy.
  """
  # pylint: disable=protected-access
  args = {
      'query': (
          '\u0412\u0456\u0434\u043f\u043e\u0432\u0456\u0434\u043d\u043e'
          ' \u0434\u043e \u0441\u0442\u0430\u0442\u0442\u0456 242'
      )
  }
  content = types.Content(
      role='model',
      parts=[
          types.Part(
              function_call=types.FunctionCall(
                  id='c1', name='search', args=args
              )
          )
      ],
  )
  unescaped = len(json.dumps(args, ensure_ascii=False))
  escaped = len(json.dumps(args))
  assert escaped > unescaped  # sanity: escaping adds characters
  counted = compaction_module._count_chars_in_content(content)
  assert counted == len('search') + unescaped
  assert counted < len('search') + escaped


_LONG_TURN = 'a turn long enough to be worth summarizing. ' * 50
_SHORT_TURN = 'and one that is not.'


def _overlapping_sliding_window_session(*, newest_turn: str) -> Session:
  """A session whose next sliding-window range re-includes a compacted turn.

  With `overlap_size=1` the range starts one invocation before the new one, and
  that invocation is already inside the previous compaction's range, so the
  request does not carry its raw events any more.

  Args:
    newest_turn: The text of the invocation after the compacted ones.

  Returns:
    The session.
  """
  return Session(
      app_name='test',
      user_id='u1',
      id='session-id',
      events=[
          _create_trace_test_event(
              timestamp=1.0, invocation_id='inv1', text=_LONG_TURN
          ),
          _create_trace_test_event(
              timestamp=2.0, invocation_id='inv2', text=_LONG_TURN
          ),
          _create_trace_compacted_event(
              start_ts=1.0, end_ts=2.0, summary_text='a summary of two turns'
          ),
          _create_trace_test_event(
              timestamp=3.0, invocation_id='inv3', text=newest_turn
          ),
      ],
  )


def test_overlap_invocations_are_worth_nothing_to_compact():
  """An overlapped invocation is already absent from the request.

  Sizing the range directly counts it anyway, which overstates what a
  compaction would save by the whole overlap.
  """
  session = _overlapping_sliding_window_session(newest_turn=_SHORT_TURN)
  overlapped, newest = session.events[1], session.events[3]

  removable = compaction_module._removable_prompt_chars(
      events=session.events, events_to_compact=[overlapped, newest]
  )

  assert removable < compaction_module._serialized_size([newest])
  assert removable < 0.05 * compaction_module._serialized_size(
      [overlapped, newest]
  )


@pytest.mark.asyncio
async def test_sliding_window_skips_a_range_that_only_repeats_a_summary():
  """A range whose new content is smaller than the summary is left alone.

  The summarizer is not called at all: paying for a summary here would grow the
  request, and finding that out afterwards would cost the same call again on
  the next invocation, since nothing about the trigger would have changed.
  """
  summarizer = _StubSummarizer(
      _create_trace_compacted_event(
          start_ts=2.0, end_ts=3.0, summary_text='a summary of two turns'
      )
  )
  app = App(
      name='test',
      root_agent=Mock(spec=BaseAgent),
      events_compaction_config=EventsCompactionConfig(
          summarizer=summarizer, compaction_interval=1, overlap_size=1
      ),
  )
  session = _overlapping_sliding_window_session(newest_turn=_SHORT_TURN)

  yielded = [
      event
      async for event in _run_compaction_for_sliding_window(
          app, session, AsyncMock(spec=BaseSessionService)
      )
  ]

  assert summarizer.called_with_events is None
  assert not yielded


@pytest.mark.asyncio
async def test_sliding_window_compacts_once_the_new_turns_outgrow_the_summary():
  """The same range compacts as soon as its new content is worth replacing."""
  summarizer = _StubSummarizer(
      _create_trace_compacted_event(
          start_ts=2.0, end_ts=3.0, summary_text='a summary of two turns'
      )
  )
  app = App(
      name='test',
      root_agent=Mock(spec=BaseAgent),
      events_compaction_config=EventsCompactionConfig(
          summarizer=summarizer, compaction_interval=1, overlap_size=1
      ),
  )
  session = _overlapping_sliding_window_session(newest_turn=_LONG_TURN)

  yielded = [
      event
      async for event in _run_compaction_for_sliding_window(
          app, session, AsyncMock(spec=BaseSessionService)
      )
  ]

  assert summarizer.called_with_events is not None
  assert len(yielded) == 1


@pytest.mark.asyncio
async def test_token_threshold_counts_the_summary_its_own_summary_replaces():
  """A rolling summary is credited with the summary it supersedes.

  The token path seeds the range with the previous summary so the next one
  takes its place. Judging the range by its new events alone would stall the
  roll forward as soon as the summary grew larger than a turn.
  """
  summarizer = _StubSummarizer(
      _create_trace_compacted_event(
          start_ts=1.0, end_ts=3.0, summary_text='a rolled-up summary'
      )
  )
  app = App(
      name='test',
      root_agent=Mock(spec=BaseAgent),
      events_compaction_config=EventsCompactionConfig(
          summarizer=summarizer, token_threshold=1, event_retention_size=1
      ),
  )
  session = Session(
      app_name='test',
      user_id='u1',
      id='session-id',
      events=[
          _create_trace_test_event(
              timestamp=1.0, invocation_id='inv1', text=_LONG_TURN
          ),
          _create_trace_compacted_event(
              start_ts=1.0, end_ts=1.0, summary_text=_LONG_TURN
          ),
          _create_trace_test_event(
              timestamp=2.0, invocation_id='inv2', text=_SHORT_TURN
          ),
          _create_trace_test_event(
              timestamp=3.0,
              invocation_id='inv3',
              text=_SHORT_TURN,
              prompt_token_count=100,
          ),
      ],
  )

  compacted = (
      await compaction_module._run_compaction_for_token_threshold_config(
          config=app.events_compaction_config,
          session=session,
          session_service=AsyncMock(spec=BaseSessionService),
          agent=app.root_agent,
      )
  )

  assert compacted
  assert summarizer.called_with_events is not None


def test_serialized_size_counts_tool_payloads():
  """Sizing must see tool responses, which are most of a real request.

  Counting only text parts reads a tool-heavy turn as almost empty, and a range
  of such turns as not worth compacting.
  """
  text_event = _create_trace_test_event(
      timestamp=1.0, invocation_id='inv1', text='hi'
  )
  tool_event = Event(
      timestamp=2.0,
      invocation_id='inv1',
      author='agent',
      content=Content(
          role='user',
          parts=[
              Part(
                  function_response=types.FunctionResponse(
                      name='get_log',
                      response={'lines': ['an entry' * 20] * 20},
                  )
              )
          ],
      ),
  )

  assert compaction_module._serialized_size([tool_event]) > (
      20 * compaction_module._serialized_size([text_event])
  )


def test_serialized_size_reads_a_real_summarizer_shaped_event():
  """The shipped summarizer leaves `content` unset.

  `LlmEventSummarizer` returns an Event whose summary lives only in
  `actions.compaction.compacted_content`. Sizing `content` alone reports every
  real summary as zero characters, which would forecast the next summary as
  free and let any range through.
  """
  summary_text = 'a summary long enough to be worth measuring ' * 30
  realistic = Event(
      author='user',
      invocation_id='inv-summary',
      actions=EventActions(
          compaction=EventCompaction(
              start_timestamp=1.0,
              end_timestamp=2.0,
              compacted_content=Content(
                  role='model', parts=[Part(text=summary_text)]
              ),
          )
      ),
  )

  assert realistic.content is None
  assert compaction_module._serialized_size([realistic]) > len(summary_text)


@pytest.mark.asyncio
async def test_sliding_window_compacts_a_tool_response_json_cannot_encode():
  """A tool response holding a value with no JSON form still compacts."""

  class NotJson:
    pass

  summarizer = _StubSummarizer(
      _create_trace_compacted_event(
          start_ts=1.0, end_ts=2.0, summary_text='a summary'
      )
  )
  app = App(
      name='test',
      root_agent=Mock(spec=BaseAgent),
      events_compaction_config=EventsCompactionConfig(
          summarizer=summarizer, compaction_interval=2, overlap_size=0
      ),
  )
  tool_event = Event(
      timestamp=1.5,
      invocation_id='inv1',
      author='agent',
      content=Content(
          role='user',
          parts=[
              Part(
                  function_response=types.FunctionResponse(
                      name='my_tool', response={'result': NotJson()}
                  )
              )
          ],
      ),
  )
  session = Session(
      app_name='test',
      user_id='u1',
      id='session-id',
      events=[
          _create_trace_test_event(
              timestamp=1.0, invocation_id='inv1', text=_LONG_TURN
          ),
          tool_event,
          _create_trace_test_event(
              timestamp=2.0, invocation_id='inv2', text=_LONG_TURN
          ),
      ],
  )

  yielded = [
      event
      async for event in _run_compaction_for_sliding_window(
          app, session, AsyncMock(spec=BaseSessionService)
      )
  ]

  assert summarizer.called_with_events is not None
  assert len(yielded) == 1


@pytest.mark.asyncio
async def test_a_summary_that_grew_the_request_is_reported(
    span_exporter: InMemorySpanExporter,
):
  """A forecast cannot guarantee the summary's size, so record the outcome."""
  summarizer = _StubSummarizer(
      _create_trace_compacted_event(
          start_ts=1.0, end_ts=2.0, summary_text=_LONG_TURN * 4
      )
  )
  app = App(
      name='test',
      root_agent=Mock(spec=BaseAgent),
      events_compaction_config=EventsCompactionConfig(
          summarizer=summarizer, compaction_interval=2, overlap_size=0
      ),
  )
  session = Session(
      app_name='test',
      user_id='u1',
      id='session-id',
      events=[
          _create_trace_test_event(
              timestamp=1.0, invocation_id='inv1', text=_LONG_TURN
          ),
          _create_trace_test_event(
              timestamp=2.0, invocation_id='inv2', text=_LONG_TURN
          ),
      ],
  )

  async for _ in _run_compaction_for_sliding_window(
      app, session, AsyncMock(spec=BaseSessionService)
  ):
    pass

  span = next(
      span
      for span in span_exporter.get_finished_spans()
      if span.name == 'compact_events sliding_window'
  )
  assert span.attributes['gen_ai.compaction.prompt_chars_saved'] < 0


@pytest.mark.asyncio
async def test_sliding_window_compaction_excludes_isolated_scope_events():
  """Sliding-window compaction skips events with a non-None isolation_scope."""
  # Arrange
  summarizer = _StubSummarizer(
      _create_trace_compacted_event(
          start_ts=1.0, end_ts=3.0, summary_text='root summary'
      )
  )
  app = App(
      name='test',
      root_agent=Mock(spec=BaseAgent),
      events_compaction_config=EventsCompactionConfig(
          summarizer=summarizer, compaction_interval=2, overlap_size=0
      ),
  )
  root_ev1 = _create_trace_test_event(
      timestamp=1.0, invocation_id='inv1', text=_LONG_TURN
  )
  isolated_child_ev = _create_trace_test_event(
      timestamp=2.0, invocation_id='inv1', text='secret isolated task step'
  )
  isolated_child_ev.isolation_scope = 'task-scope-1'
  root_ev2 = _create_trace_test_event(
      timestamp=3.0, invocation_id='inv2', text=_LONG_TURN
  )
  session = Session(
      app_name='test',
      user_id='u1',
      id='session-id',
      events=[root_ev1, isolated_child_ev, root_ev2],
  )

  # Act
  yielded = [
      event
      async for event in _run_compaction_for_sliding_window(
          app, session, AsyncMock(spec=BaseSessionService)
      )
  ]

  # Assert
  assert len(yielded) == 1
  assert yielded[0].isolation_scope is None
  assert summarizer.called_with_events == [root_ev1, root_ev2]


@pytest.mark.asyncio
async def test_token_threshold_compaction_scopes_to_target_isolation_scope():
  """Token-threshold compaction filters by isolation_scope and stamps the summary."""
  # Arrange
  from google.adk.apps.compaction import _run_compaction_for_token_threshold_config

  summarizer = _StubSummarizer(
      _create_trace_compacted_event(
          start_ts=2.0, end_ts=2.5, summary_text='child summary'
      )
  )
  config = EventsCompactionConfig(
      summarizer=summarizer, token_threshold=10, event_retention_size=1
  )
  root_ev = _create_trace_test_event(
      timestamp=1.0, invocation_id='inv1', text=_LONG_TURN
  )
  child_ev1 = _create_trace_test_event(
      timestamp=2.0, invocation_id='inv1', text=_LONG_TURN
  )
  child_ev1.isolation_scope = 'task-scope-1'
  child_ev2 = _create_trace_test_event(
      timestamp=2.5, invocation_id='inv1', text=_LONG_TURN
  )
  child_ev2.isolation_scope = 'task-scope-1'
  child_ev3 = _create_trace_test_event(
      timestamp=3.0, invocation_id='inv1', text=_LONG_TURN
  )
  child_ev3.isolation_scope = 'task-scope-1'
  session = Session(
      app_name='test',
      user_id='u1',
      id='session-id',
      events=[root_ev, child_ev1, child_ev2, child_ev3],
  )
  session_service = AsyncMock(spec=BaseSessionService)

  # Act
  compacted = await _run_compaction_for_token_threshold_config(
      config=config,
      session=session,
      session_service=session_service,
      agent=Mock(spec=BaseAgent),
      isolation_scope='task-scope-1',
  )

  # Assert
  assert compacted is True
  assert summarizer.called_with_events == [child_ev1, child_ev2]
  appended_event = session_service.append_event.call_args.kwargs['event']
  assert appended_event.isolation_scope == 'task-scope-1'


def _branch_test_event(
    timestamp: float, branch: str | None, part: str, invocation_id: str
) -> Event:
  """Builds an event whose part is `text`, `call:<id>` or `response:<id>`."""
  kind, _, call_id = part.partition(':')
  if kind == 'call':
    content_part = Part(
        function_call=types.FunctionCall(id=call_id, name='tool', args={})
    )
  elif kind == 'response':
    content_part = Part(
        function_response=types.FunctionResponse(
            id=call_id, name='tool', response={'ok': True}
        )
    )
  else:
    content_part = Part(text=_LONG_TURN)
  return Event(
      timestamp=timestamp,
      invocation_id=invocation_id,
      author='inner',
      branch=branch,
      content=Content(
          role='user' if kind == 'response' else 'model', parts=[content_part]
      ),
  )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('current_branch', 'events', 'retention', 'summarized', 'bounds'),
    [
        pytest.param(
            'workflow_tool@fc-1',
            [
                (None, 'call:fc-1', 'inv1'),
                ('workflow_tool@fc-1', 'text', 'inv1'),
                ('workflow_tool@fc-1', 'call:fc-2', 'inv1'),
                ('workflow_tool@fc-1.helper_tool@fc-2', 'text', 'inv1'),
                ('workflow_tool@fc-1', 'response:fc-2', 'inv1'),
                (None, 'response:fc-1', 'inv1'),
                (None, 'text', 'inv1'),
            ],
            1,
            [0, 1, 2, 4, 5],
            (1.0, 6.0),
            id='tool_below_the_agents_own_tool_branch',
        ),
        pytest.param(
            'workflow_tool@fc-1',
            [
                (None, 'call:fc-0', 'inv1'),
                ('write_report@fc-0', 'text', 'inv1'),
                (None, 'response:fc-0', 'inv1'),
                ('workflow_tool@fc-1', 'text', 'inv1'),
                ('workflow_tool@fc-1', 'text', 'inv1'),
            ],
            1,
            [0, 2, 3],
            (1.0, 4.0),
            id='sibling_tool_branch',
        ),
        pytest.param(
            None,
            [
                (None, 'text', 'inv1'),
                (None, 'call:fc-1', 'inv1'),
                ('write_report@fc-1', 'text', 'inv1'),
                (None, 'text', 'inv2'),
                (None, 'text', 'inv2'),
            ],
            2,
            [0, 1],
            (1.0, 3.0),
            id='dropped_event_ends_the_range',
        ),
    ],
)
async def test_token_threshold_compaction_drops_tool_sub_branch_events(
    current_branch, events, retention, summarized, bounds
):
  """The summarizer gets no tool sub-branch event; the summary spans them all.

  Setup: an agent `inner` on `current_branch` whose session holds tool
    sub-branch events: below its own tool branch, on a sibling tool branch,
    or, from a call that never answered, at the end of the range.
  Act: token-threshold compaction for that agent.
  Assert: the summarizer gets every event in the range except the tool
    sub-branch ones, and the summary keeps the range's first and last
    timestamps.
  """
  # Arrange
  session_events = [
      _branch_test_event(index + 1.0, branch, part, invocation_id)
      for index, (branch, part, invocation_id) in enumerate(events)
  ]
  expected_events = [session_events[index] for index in summarized]
  summary = _create_trace_compacted_event(
      start_ts=expected_events[0].timestamp,
      end_ts=expected_events[-1].timestamp,
      summary_text='inner summary',
  )
  summarizer = _StubSummarizer(summary)
  config = EventsCompactionConfig(
      summarizer=summarizer, token_threshold=10, event_retention_size=retention
  )
  session = Session(
      app_name='test', user_id='u1', id='session-id', events=session_events
  )

  # Act
  compacted = (
      await compaction_module._run_compaction_for_token_threshold_config(
          config=config,
          session=session,
          session_service=AsyncMock(spec=BaseSessionService),
          agent=Mock(spec=BaseAgent),
          agent_name='inner',
          current_branch=current_branch,
      )
  )

  # Assert
  assert compacted is True
  assert summarizer.called_with_events == expected_events
  assert (
      summary.actions.compaction.start_timestamp,
      summary.actions.compaction.end_timestamp,
  ) == bounds


def test_latest_prompt_token_count_includes_parent_task_delegation_input():
  """Token estimation for a child isolation_scope includes the parent task FC args."""
  # Arrange
  from google.adk.apps.compaction import _latest_prompt_token_count

  delegation_ev = Event(
      invocation_id='inv-1',
      author='coordinator',
      content=types.Content(
          role='model',
          parts=[
              types.Part(
                  function_call=types.FunctionCall(
                      id='task-scope-1',
                      name='sub_agent',
                      args={'request': _LONG_TURN},
                  )
              )
          ],
      ),
  )
  child_ev = Event(
      invocation_id='inv-1',
      author='sub_agent',
      isolation_scope='task-scope-1',
      content=types.Content(
          role='model',
          parts=[types.Part.from_text(text='ok')],
      ),
  )

  # Act
  with_delegation = _latest_prompt_token_count(
      [delegation_ev, child_ev],
      agent_name='sub_agent',
      isolation_scope='task-scope-1',
  )
  without_delegation = _latest_prompt_token_count(
      [child_ev],
      agent_name='sub_agent',
      isolation_scope='task-scope-1',
  )

  # Assert
  assert with_delegation is not None
  assert without_delegation is not None
  assert with_delegation > without_delegation


def test_find_active_task_scope_ignores_compaction_events_with_synthetic_invocation_id():
  """Compaction events stamped with isolation_scope do not revive aborted scopes."""
  # Arrange
  from google.adk import runners

  child_ev = _create_trace_test_event(
      timestamp=1.0, invocation_id='inv-aborted', text='paused step'
  )
  child_ev.isolation_scope = 'task-scope-1'
  abort_ev = Event(
      invocation_id='inv-aborted',
      author='sub_agent',
      isolation_scope='task-scope-1',
      error_code='INVOCATION_ABORTED',
  )
  compaction_ev = _create_trace_compacted_event(
      start_ts=1.0, end_ts=1.0, summary_text='summary'
  )
  compaction_ev.invocation_id = 'synthetic-compaction-inv'
  compaction_ev.isolation_scope = 'task-scope-1'
  session = Session(
      app_name='test',
      user_id='u1',
      id='session-id',
      events=[child_ev, abort_ev, compaction_ev],
  )

  # Act / Assert
  assert runners._find_active_task_scope(session) is None


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['sliding', 'token'])
@pytest.mark.parametrize(
    'pre_abort', [False, True], ids=['inflight', 'pre_abort']
)
async def test_compaction_cancels_inflight_summarizer_on_abort(
    mode: str, pre_abort: bool
):
  """Cancels in-flight summarization and skips persisting on abort."""
  # pylint: disable=protected-access
  started, cancelled, sig = asyncio.Event(), asyncio.Event(), asyncio.Event()

  async def _slow(*, events):
    del events
    started.set()
    try:
      await asyncio.sleep(10)
    except asyncio.CancelledError:
      cancelled.set()
      raise

  summarizer = AsyncMock(spec=BaseEventsSummarizer)
  summarizer.maybe_summarize_events.side_effect = _slow
  svc, agent = AsyncMock(spec=BaseSessionService), BaseAgent(name='root')
  ev = _create_trace_test_event(
      timestamp=1.0, invocation_id='inv1', text='x' * 400
  )
  session = Session(app_name='t', user_id='u', id='s', events=[ev])
  cfg = EventsCompactionConfig(
      summarizer=summarizer,
      compaction_interval=1,
      overlap_size=0,
      token_threshold=10 if mode == 'token' else None,
      event_retention_size=0 if mode == 'token' else None,
  )
  app = App(name='t', root_agent=agent, events_compaction_config=cfg)

  async def _drive():
    if mode == 'sliding':
      return [
          e
          async for e in _run_compaction_for_sliding_window(
              app, session, svc, abort_signal=sig
          )
      ]
    return await compaction_module._run_compaction_for_token_threshold_config(
        config=cfg,
        session=session,
        session_service=svc,
        agent=agent,
        abort_signal=sig,
    )

  if pre_abort:
    sig.set()
    assert not await _drive()
    assert not started.is_set()
  else:
    task = asyncio.create_task(_drive())
    await started.wait()
    sig.set()
    assert not await asyncio.wait_for(task, timeout=0.5)
    assert cancelled.is_set()
  svc.append_event.assert_not_called()


def _merge_continuation_usage(
    hop0_prompt_tokens: int, hop1_prompt_tokens: int
) -> types.GenerateContentResponseUsageMetadata:
  """Merges two continuation hops with the GenAI SDK's real model merger."""
  hop0 = types.GenerateContentResponseUsageMetadata(
      prompt_token_count=hop0_prompt_tokens,
      candidates_token_count=65_000,
      total_token_count=hop0_prompt_tokens + 65_000,
  )
  hop1 = types.GenerateContentResponseUsageMetadata(
      prompt_token_count=hop1_prompt_tokens,
      candidates_token_count=60_000,
      total_token_count=hop1_prompt_tokens + 60_000,
  )
  return genai_extra_utils.merge_pydantic_models(hop0, hop1)


def test_latest_prompt_token_count_uses_initial_prompt_on_multihop():
  """Uses hop 0 prompt tokens rather than the cumulative multi-hop total."""
  # pylint: disable=protected-access
  merged_usage = _merge_continuation_usage(80_000, 145_000)
  event = Event(
      timestamp=1.0,
      invocation_id='inv1',
      author='agent',
      content=Content(role='model', parts=[Part(text='done')]),
      usage_metadata=merged_usage,
  )

  token_count = compaction_module._latest_prompt_token_count(
      [event], agent_name='agent'
  )

  assert merged_usage.prompt_token_count == 225_000
  assert token_count == 80_000 + len('done') // 4


@pytest.mark.asyncio
async def test_token_threshold_does_not_compact_on_multihop_sum():
  """Skips compaction when hop 0 plus tail stays below the token threshold."""
  # pylint: disable=protected-access
  merged_usage = _merge_continuation_usage(80_000, 145_000)
  session = Session(
      app_name='app',
      user_id='user',
      id='session-id',
      events=[
          _create_trace_test_event(
              timestamp=1.0, invocation_id='inv1', text='first turn'
          ),
          _create_trace_test_event(
              timestamp=2.0, invocation_id='inv2', text='second turn'
          ),
          Event(
              timestamp=3.0,
              invocation_id='inv3',
              author='agent',
              content=Content(role='model', parts=[Part(text='done')]),
              usage_metadata=merged_usage,
          ),
      ],
  )
  session_service = AsyncMock(spec=BaseSessionService)
  compacted_event = _create_trace_compacted_event(
      start_ts=1.0, end_ts=2.0, summary_text='summary'
  )
  summarizer = _StubSummarizer(compacted_event)
  config = EventsCompactionConfig(
      summarizer=summarizer,
      token_threshold=100_000,
      event_retention_size=1,
  )

  compacted = (
      await compaction_module._run_compaction_for_token_threshold_config(
          config=config,
          session=session,
          session_service=session_service,
          agent=Mock(spec=BaseAgent),
          agent_name='agent',
      )
  )

  assert not compacted
  assert summarizer.called_with_events is None
  session_service.append_event.assert_not_called()


@pytest.mark.asyncio
async def test_in_memory_session_preserves_initial_prompt_token_count():
  """InMemorySessionService keeps hop 0 prompt tokens across reloads."""
  # pylint: disable=protected-access
  merged_usage = _merge_continuation_usage(80_000, 145_000)
  session_service = InMemorySessionService()
  session = await session_service.create_session(
      app_name='app', user_id='user', session_id='s1'
  )
  event = Event(
      timestamp=1.0,
      invocation_id='inv1',
      author='agent',
      content=Content(role='model', parts=[Part(text='done')]),
      usage_metadata=merged_usage,
  )

  await session_service.append_event(session, event)
  reloaded = await session_service.get_session(
      app_name='app', user_id='user', session_id='s1'
  )

  assert reloaded is not None
  assert len(reloaded.events) == 1
  reloaded_usage = reloaded.events[0].usage_metadata
  assert reloaded_usage is not None
  assert reloaded_usage is not merged_usage
  assert reloaded_usage.prompt_token_count == 225_000
  assert reloaded_usage.initial_prompt_token_count == 80_000
  assert (
      compaction_module._latest_prompt_token_count(
          reloaded.events, agent_name='agent'
      )
      == 80_000 + len('done') // 4
  )


@pytest.mark.parametrize('prompt_token_count', [0, 500])
def test_latest_prompt_token_count_single_hop_unchanged(
    prompt_token_count: int,
):
  """Single-hop responses keep using prompt_token_count plus unmeasured tail."""
  # pylint: disable=protected-access
  usage_metadata = types.GenerateContentResponseUsageMetadata(
      prompt_token_count=prompt_token_count,
      candidates_token_count=20,
  )
  event = Event(
      timestamp=1.0,
      invocation_id='inv1',
      author='agent',
      content=Content(role='model', parts=[Part(text='done')]),
      usage_metadata=usage_metadata,
  )

  token_count = compaction_module._latest_prompt_token_count(
      [event], agent_name='agent'
  )

  assert usage_metadata.initial_prompt_token_count == prompt_token_count
  assert token_count == prompt_token_count + len('done') // 4


def test_latest_prompt_token_count_none_prompt_falls_back_to_estimate():
  """Usage metadata with prompt_token_count=None falls back to char estimate."""
  # pylint: disable=protected-access
  event = Event(
      timestamp=1.0,
      invocation_id='inv1',
      author='agent',
      content=Content(role='model', parts=[Part(text='abcdefgh')]),
      usage_metadata=types.GenerateContentResponseUsageMetadata(
          prompt_token_count=None,
          candidates_token_count=20,
      ),
  )

  token_count = compaction_module._latest_prompt_token_count(
      [event], agent_name='agent'
  )

  assert token_count == len('abcdefgh') // 4
