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

import unittest
from unittest.mock import AsyncMock

from fastapi.openapi.models import OAuth2
from fastapi.openapi.models import OAuthFlowAuthorizationCode
from fastapi.openapi.models import OAuthFlows
from google.adk.apps.llm_event_summarizer import LlmEventSummarizer
from google.adk.auth.auth_credential import AuthCredential
from google.adk.auth.auth_credential import AuthCredentialTypes
from google.adk.auth.auth_credential import OAuth2Auth
from google.adk.auth.auth_tool import AuthConfig
from google.adk.auth.auth_tool import AuthToolArguments
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.events.event_actions import EventCompaction
from google.adk.flows.llm_flows.functions import REQUEST_EUC_FUNCTION_CALL_NAME
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from google.genai.types import Content
from google.genai.types import FunctionCall
from google.genai.types import FunctionResponse
from google.genai.types import Part
import pytest


@pytest.mark.parametrize(
    'env_variables', ['GOOGLE_AI', 'VERTEX'], indirect=True
)
class TestLlmEventSummarizer(unittest.IsolatedAsyncioTestCase):

  def setUp(self):
    self.mock_llm = AsyncMock(spec=BaseLlm)
    self.mock_llm.model = 'test-model'
    self.compactor = LlmEventSummarizer(llm=self.mock_llm)

  def _create_event(
      self, timestamp: float, text: str, author: str = 'user'
  ) -> Event:
    return Event(
        timestamp=timestamp,
        author=author,
        content=Content(parts=[Part(text=text)]),
    )

  def test_default_prompt_asks_to_keep_exact_identifiers(self):
    # Summaries replace the original events, so an identifier the summary
    # drops (such as a product ID) is gone, and the model may invent one.
    prompt = self.compactor._DEFAULT_PROMPT_TEMPLATE
    assert 'identifiers and values verbatim' in prompt
    assert 'never shorten, round or invent them' in prompt

  async def test_maybe_compact_events_success(self):
    events = [
        self._create_event(1.0, 'Hello', 'user'),
        self._create_event(2.0, 'Hi there!', 'model'),
    ]
    expected_conversation_history = 'user: Hello\nmodel: Hi there!'
    expected_prompt = self.compactor._DEFAULT_PROMPT_TEMPLATE.format(
        conversation_history=expected_conversation_history
    )
    llm_response = LlmResponse(
        content=Content(parts=[Part(text='Summary')]),
        usage_metadata=None,
    )

    async def async_gen():
      yield llm_response

    self.mock_llm.generate_content_async.return_value = async_gen()

    compacted_event = await self.compactor.maybe_summarize_events(events=events)

    self.assertIsNotNone(compacted_event)
    self.assertEqual(
        compacted_event.actions.compaction.compacted_content.parts[0].text,
        'Summary',
    )
    self.assertEqual(compacted_event.author, 'user')
    self.assertIsNone(compacted_event.usage_metadata)
    self.assertIsNotNone(compacted_event.actions)
    self.assertIsNotNone(compacted_event.actions.compaction)
    self.assertEqual(compacted_event.actions.compaction.start_timestamp, 1.0)
    self.assertEqual(compacted_event.actions.compaction.end_timestamp, 2.0)
    self.assertEqual(
        compacted_event.actions.compaction.compacted_content.parts[0].text,
        'Summary',
    )

    self.mock_llm.generate_content_async.assert_called_once()
    args, kwargs = self.mock_llm.generate_content_async.call_args
    llm_request = args[0]
    self.assertIsInstance(llm_request, LlmRequest)
    self.assertEqual(llm_request.model, 'test-model')
    self.assertEqual(llm_request.contents[0].role, 'user')
    self.assertEqual(llm_request.contents[0].parts[0].text, expected_prompt)
    self.assertFalse(kwargs['stream'])

  async def test_maybe_compact_events_empty_llm_response(self):
    events = [
        self._create_event(1.0, 'Hello', 'user'),
    ]
    llm_response = LlmResponse(content=None, usage_metadata=None)

    async def async_gen():
      yield llm_response

    self.mock_llm.generate_content_async.return_value = async_gen()

    compacted_event = await self.compactor.maybe_summarize_events(events=events)
    self.assertIsNone(compacted_event)

  async def test_maybe_compact_events_rejects_incomplete_summary(self):
    events = [
        self._create_event(1.0, 'The delivery address is 123 Maple Avenue.'),
        self._create_event(2.0, 'Saved.', 'model'),
    ]
    for finish_reason in (
        types.FinishReason.MAX_TOKENS,
        types.FinishReason.SAFETY,
        types.FinishReason.OTHER,
    ):
      with self.subTest(finish_reason=finish_reason.name):
        llm_response = LlmResponse(
            content=Content(parts=[Part(text='The delivery address is')]),
            finish_reason=finish_reason,
        )

        async def async_gen(response=llm_response):
          yield response

        self.mock_llm.generate_content_async.return_value = async_gen()

        compacted_event = await self.compactor.maybe_summarize_events(
            events=events
        )

        self.assertIsNone(compacted_event)

  async def test_maybe_compact_events_accepts_complete_summary(self):
    events = [
        self._create_event(1.0, 'Hello', 'user'),
        self._create_event(2.0, 'Hi there!', 'model'),
    ]
    for finish_reason in (
        None,
        types.FinishReason.STOP,
        types.FinishReason.FINISH_REASON_UNSPECIFIED,
    ):
      with self.subTest(
          finish_reason=(
              finish_reason.name if finish_reason is not None else None
          )
      ):
        llm_response = LlmResponse(
            content=Content(parts=[Part(text='Summary')]),
            finish_reason=finish_reason,
        )

        async def async_gen(response=llm_response):
          yield response

        self.mock_llm.generate_content_async.return_value = async_gen()

        compacted_event = await self.compactor.maybe_summarize_events(
            events=events
        )

        self.assertIsNotNone(compacted_event)
        self.assertEqual(
            compacted_event.actions.compaction.compacted_content.parts[0].text,
            'Summary',
        )

  async def test_maybe_compact_events_rejects_summary_without_text(self):
    events = [
        self._create_event(1.0, 'The delivery address is 123 Maple Avenue.'),
        self._create_event(2.0, 'Saved.', 'model'),
    ]
    for case, parts in (
        ('none', None),
        ('empty', []),
        ('empty_text', [Part(text='')]),
        ('whitespace_text', [Part(text=' \n')]),
        (
            'thought_only',
            [Part(text='Summarizing the conversation.', thought=True)],
        ),
        (
            'function_call_only',
            [Part(function_call=FunctionCall(name='lookup', args={}))],
        ),
    ):
      with self.subTest(case=case):
        llm_response = LlmResponse(
            content=Content(parts=parts),
            finish_reason=types.FinishReason.STOP,
        )

        async def async_gen(response=llm_response):
          yield response

        self.mock_llm.generate_content_async.return_value = async_gen()

        compacted_event = await self.compactor.maybe_summarize_events(
            events=events
        )

        self.assertIsNone(compacted_event)

  async def test_maybe_compact_events_accepts_summary_with_thoughts(self):
    events = [
        self._create_event(1.0, 'Hello', 'user'),
        self._create_event(2.0, 'Hi there!', 'model'),
    ]
    parts = [
        Part(text='Summarizing the conversation.', thought=True),
        Part(text='Summary'),
    ]
    llm_response = LlmResponse(
        content=Content(parts=parts), finish_reason=types.FinishReason.STOP
    )

    async def async_gen():
      yield llm_response

    self.mock_llm.generate_content_async.return_value = async_gen()

    compacted_event = await self.compactor.maybe_summarize_events(events=events)

    self.assertIsNotNone(compacted_event)
    self.assertEqual(
        compacted_event.actions.compaction.compacted_content.parts, parts
    )

  async def test_maybe_compact_events_includes_usage_metadata(self):
    events = [
        self._create_event(1.0, 'Hello', 'user'),
        self._create_event(2.0, 'Hi there!', 'model'),
    ]
    usage_metadata = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=10,
        candidates_token_count=5,
    )
    llm_response = LlmResponse(
        content=Content(parts=[Part(text='Summary')]),
        usage_metadata=usage_metadata,
    )

    async def async_gen():
      yield llm_response

    self.mock_llm.generate_content_async.return_value = async_gen()

    compacted_event = await self.compactor.maybe_summarize_events(events=events)

    self.assertIsNotNone(compacted_event)
    self.assertEqual(compacted_event.usage_metadata, usage_metadata)
    self.assertEqual(compacted_event.usage_metadata.prompt_token_count, 10)
    self.assertEqual(compacted_event.usage_metadata.candidates_token_count, 5)

  async def test_maybe_compact_events_empty_input(self):
    compacted_event = await self.compactor.maybe_summarize_events(events=[])
    self.assertIsNone(compacted_event)
    self.mock_llm.generate_content_async.assert_not_called()

  async def test_maybe_summarize_events_closes_llm_stream_on_early_break(self):
    """Breaking after the first LLM response closes the underlying generator."""
    events = [self._create_event(1.0, 'Hello', 'user')]
    stream_closed = False

    async def multi_chunk_gen():
      nonlocal stream_closed
      try:
        yield LlmResponse(content=Content(parts=[Part(text='Summary')]))
        yield LlmResponse(content=Content(parts=[Part(text='Extra')]))
      finally:
        stream_closed = True

    self.mock_llm.generate_content_async.return_value = multi_chunk_gen()

    compacted_event = await self.compactor.maybe_summarize_events(events=events)

    self.assertIsNotNone(compacted_event)
    self.assertTrue(stream_closed)

  def test_format_events_for_prompt(self):
    events = [
        self._create_event(1.0, 'User says...', 'user'),
        self._create_event(2.0, 'Model replies...', 'model'),
        self._create_event(3.0, 'Another user input', 'user'),
        self._create_event(4.0, 'More model text', 'model'),
        # Event with no content
        Event(timestamp=5.0, author='user'),
        # Event with empty content part
        Event(
            timestamp=6.0,
            author='model',
            content=Content(parts=[Part(text='')]),
        ),
        # Event with function call
        Event(
            timestamp=7.0,
            author='model',
            content=Content(
                parts=[
                    Part(
                        function_call=FunctionCall(
                            id='call_1', name='tool', args={'q': 'x'}
                        )
                    )
                ]
            ),
        ),
        # Event with function response
        Event(
            timestamp=8.0,
            author='model',
            content=Content(
                parts=[
                    Part(
                        function_response=FunctionResponse(
                            id='call_1',
                            name='tool',
                            response={'result': 'done'},
                        )
                    )
                ]
            ),
        ),
    ]
    expected_formatted_history = (
        'user: User says...\nmodel: Model replies...\nuser: Another user'
        ' input\nmodel: More model text\nmodel called tool:'
        " tool({'q': 'x'})\nTool response from tool: {'result': 'done'}"
    )
    formatted_history = self.compactor._format_events_for_prompt(events)
    self.assertEqual(formatted_history, expected_formatted_history)

  def test_format_events_for_prompt_includes_thoughts(self):
    events = [
        self._create_event(1.0, 'What is the weather?', 'user'),
        Event(
            timestamp=2.0,
            author='model',
            content=Content(
                parts=[
                    Part(text='Let me check the tool output.', thought=True),
                    Part(text='It is sunny.'),
                ]
            ),
        ),
    ]
    expected_formatted_history = (
        'user: What is the weather?\nmodel (thought): Let me check the tool'
        ' output.\nmodel: It is sunny.'
    )
    formatted_history = self.compactor._format_events_for_prompt(events)
    self.assertEqual(formatted_history, expected_formatted_history)

  def test_format_events_for_prompt_skips_compaction_event_thought(self):
    events = [
        Event(
            timestamp=1.0,
            author='model',
            content=Content(
                parts=[
                    Part(text='Stale summarizer reasoning.', thought=True),
                    Part(text='Prior summary.'),
                ]
            ),
            actions=EventActions(
                compaction=EventCompaction(
                    start_timestamp=0.0,
                    end_timestamp=1.0,
                    compacted_content=Content(parts=[Part(text='Prior')]),
                )
            ),
        ),
        self._create_event(2.0, 'New user input', 'user'),
    ]
    expected_formatted_history = 'model: Prior summary.\nuser: New user input'
    formatted_history = self.compactor._format_events_for_prompt(events)
    self.assertEqual(formatted_history, expected_formatted_history)

  def test_format_events_for_prompt_skips_credential_request_events(self):
    auth_config = AuthConfig(
        auth_scheme=OAuth2(
            flows=OAuthFlows(
                authorizationCode=OAuthFlowAuthorizationCode(
                    authorizationUrl='https://example.com/auth',
                    tokenUrl='https://example.com/token',
                    scopes={},
                )
            )
        ),
        raw_auth_credential=AuthCredential(
            auth_type=AuthCredentialTypes.OAUTH2,
            oauth2=OAuth2Auth(client_id='client'),
        ),
        exchanged_auth_credential=AuthCredential(
            auth_type=AuthCredentialTypes.OAUTH2,
            oauth2=OAuth2Auth(
                client_id='client',
                code_verifier='pkce-verifier',
            ),
        ),
    )
    events = [
        self._create_event(1.0, 'Read my mail', 'user'),
        Event(
            timestamp=2.0,
            author='model',
            content=Content(
                parts=[
                    Part(
                        function_call=FunctionCall(
                            id='adk-1',
                            name=REQUEST_EUC_FUNCTION_CALL_NAME,
                            args=AuthToolArguments(
                                function_call_id='call_1',
                                auth_config=auth_config,
                            ).model_dump(
                                mode='json', exclude_none=True, by_alias=True
                            ),
                        )
                    )
                ]
            ),
        ),
        Event(
            timestamp=3.0,
            author='user',
            content=Content(
                parts=[
                    Part(
                        function_response=FunctionResponse(
                            id='adk-1',
                            name=REQUEST_EUC_FUNCTION_CALL_NAME,
                            response={
                                'auth_response_uri': (
                                    'https://example.com/callback?code=auth-code'
                                ),
                                'access_token': 'granted-token',
                            },
                        )
                    )
                ]
            ),
        ),
        self._create_event(4.0, 'Here is your mail.', 'model'),
    ]

    formatted_history = self.compactor._format_events_for_prompt(events)

    self.assertNotIn('pkce-verifier', formatted_history)
    self.assertNotIn('auth-code', formatted_history)
    self.assertNotIn('granted-token', formatted_history)
    self.assertEqual(
        formatted_history, 'user: Read my mail\nmodel: Here is your mail.'
    )

  def test_truncate_does_not_split_a_value_on_the_boundary(self):
    limit = self.compactor._MAX_TOOL_CONTENT_CHARS
    # The cut at `limit` would land inside the ID B0TEST0018.
    text = 'x' * (limit - 4) + ' B0TEST0018 more'

    truncated = self.compactor._truncate(text)

    self.assertNotIn('B0TE', truncated)
    self.assertTrue(truncated.startswith('x' * (limit - 4) + ' ... [truncated'))
    self.assertIn(f'[truncated {len(text) - (limit - 3)} chars]', truncated)

  def test_truncate_does_not_split_a_value_in_compact_json(self):
    limit = self.compactor._MAX_TOOL_CONTENT_CHARS
    # Compact JSON has no spaces; the cut at `limit` would land inside the ID.
    head = '{"items":['
    while len(head) < limit - 40:
      head += '{"id":"A1"},'
    filler = 'z' * (limit - 4 - len(head) - len('"f":"","id":"'))
    text = head + '"f":"' + filler + '","id":"B0TEST0018"}]}'

    truncated = self.compactor._truncate(text)

    self.assertNotIn('B0TE', truncated)
    self.assertTrue(truncated.startswith(text[: limit - 4] + '... [truncated'))
    self.assertIn(f'[truncated {len(text) - (limit - 4)} chars]', truncated)

  def test_truncate_does_not_split_a_value_listed_one_per_line(self):
    limit = self.compactor._MAX_TOOL_CONTENT_CHARS
    ids = [f'B0TEST{i:04d}' for i in range(300)]
    # str() writes the newlines as the two characters backslash and n.
    text = str({'result': 'p' * 5 + '\n'.join(ids)})
    assert text[limit - 1].isalnum() and text[limit].isalnum()

    head = self.compactor._truncate(text).split('... [truncated', 1)[0]

    self.assertRegex(head, r'B0TEST\d{4}\Z')

  def test_truncate_keeps_a_windows_path_whole(self):
    limit = self.compactor._MAX_TOOL_CONTENT_CHARS
    path = 'C:\\data\\B0TEST0001.json'
    text = str({'result': 'x' * (limit - 30) + ' ' + path + ' more'})
    assert text.index('C:') < limit < text.index('.json')

    truncated = self.compactor._truncate(text)

    self.assertNotIn('C:', truncated)

  def test_format_events_for_prompt_truncates_large_tool_response(self):
    limit = self.compactor._MAX_TOOL_CONTENT_CHARS
    large_value = 'x' * (limit + 500)
    events = [
        Event(
            timestamp=1.0,
            author='model',
            content=Content(
                parts=[
                    Part(
                        function_response=FunctionResponse(
                            id='call_1',
                            name='search',
                            response={'data': large_value},
                        )
                    )
                ]
            ),
        ),
    ]
    formatted_history = self.compactor._format_events_for_prompt(events)
    self.assertIn('Tool response from search:', formatted_history)
    self.assertIn('... [truncated', formatted_history)
    self.assertLess(len(formatted_history), len(large_value))
