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

"""Tests for interactions_utils.py conversion functions."""

import asyncio
import base64
from collections.abc import AsyncGenerator
from collections.abc import Callable
from datetime import datetime
from datetime import timezone
import json
import logging
import typing
from unittest.mock import AsyncMock
from unittest.mock import MagicMock

from google.adk.agents._streaming_mode import StreamingMode
from google.adk.agents.llm_agent import LlmAgent
from google.adk.agents.run_config import RunConfig
from google.adk.models import interactions_utils
from google.adk.models.google_llm import Gemini
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import InMemoryRunner
from google.genai import Client
from google.genai import interactions
from google.genai import types
from google.genai import version as genai_version
from google.genai.interactions import CodeExecutionResultStep
from google.genai.interactions import ErrorEvent
from google.genai.interactions import FunctionCallStep
from google.genai.interactions import FunctionResultStep
from google.genai.interactions import ImageContent
from google.genai.interactions import Interaction
from google.genai.interactions import InteractionCompletedEvent
from google.genai.interactions import InteractionCreatedEvent
from google.genai.interactions import InteractionSSEEvent
from google.genai.interactions import InteractionSseEventInteraction
from google.genai.interactions import InteractionStatusUpdate
from google.genai.interactions import ModelOutputStep
from google.genai.interactions import StepDelta
from google.genai.interactions import StepDeltaMetadata
from google.genai.interactions import StepStart
from google.genai.interactions import StepStop
from google.genai.interactions import TextContent
from google.genai.interactions import ThoughtStep
from google.genai.interactions import UnknownStepDeltaData
from google.genai.interactions import Usage
from google.genai.interactions import UserInputStep
import pytest


class _MockAsyncIterator:
  """Simple async iterator for streaming interaction events."""

  def __init__(self, sequence: list[object]):
    self._iterator = iter(sequence)

  def __aiter__(self):
    return self

  async def __anext__(self):
    try:
      return next(self._iterator)
    except StopIteration as exc:
      raise StopAsyncIteration from exc


class _FakeInteractions:
  """Fake interactions resource for create() tests.

  Records each create() call's kwargs (including the ``stream`` flag) so tests
  can assert verbatim forwarding. Streaming calls (``stream`` truthy) return an
  async iterator over the configured events; non-streaming calls return the
  configured Interaction. ``_create_interactions`` always passes ``stream``
  explicitly, so there is no need to distinguish "unset" from ``stream=False``.
  """

  def __init__(
      self,
      events: list[object] | None = None,
      *,
      interaction: Interaction | None = None,
      poll_results: list[Interaction] | None = None,
  ):
    self._events = events or []
    self._interaction = interaction
    self._poll_results = list(poll_results or [])
    self.create_calls: list[dict[str, object]] = []
    self.get_calls: list[dict[str, object]] = []

  async def create(self, **kwargs):
    self.create_calls.append(kwargs)
    if kwargs.get('stream'):
      return _MockAsyncIterator(self._events)
    return self._interaction

  async def get(self, interaction_id, **kwargs):
    """Return the next configured poll result.

    ``_wait_for_interaction`` re-reads a pending interaction until it reports a
    final status, so tests supply one Interaction per expected poll.

    Args:
      interaction_id: The id being re-read, recorded for assertions.
      **kwargs: Remaining get() kwargs, also recorded for assertions.

    Returns:
      The next Interaction from the configured poll results.
    """
    self.get_calls.append({'id': interaction_id, **kwargs})
    result = self._poll_results.pop(0)
    # An entry may be an exception, standing in for a failed read.
    if isinstance(result, Exception):
      raise result
    return result


class _FakeAio:
  """Namespace matching the expected api_client.aio shape."""

  def __init__(
      self,
      events: list[object] | None = None,
      *,
      interaction: Interaction | None = None,
      poll_results: list[Interaction] | None = None,
  ):
    self.interactions = _FakeInteractions(
        events, interaction=interaction, poll_results=poll_results
    )


class _FakeApiClient:
  """Minimal fake API client for interactions create() tests.

  Streaming calls return an async iterator over the configured events;
  non-streaming calls return the configured Interaction. ``create_calls``
  exposes the recorded kwargs of each ``interactions.create`` call.
  """

  def __init__(
      self,
      events: list[object] | None = None,
      *,
      interaction: Interaction | None = None,
      poll_results: list[Interaction] | None = None,
  ):
    self.aio = _FakeAio(
        events, interaction=interaction, poll_results=poll_results
    )

  @property
  def create_calls(self) -> list[dict[str, object]]:
    return self.aio.interactions.create_calls

  @property
  def get_calls(self) -> list[dict[str, object]]:
    return self.aio.interactions.get_calls


def _build_llm_request() -> LlmRequest:
  """Build a minimal request for interactions streaming tests."""
  return LlmRequest(
      model='gemini-2.5-flash',
      contents=[
          types.Content(
              role='user',
              parts=[types.Part(text='Weather in Tokyo?')],
          )
      ],
      config=types.GenerateContentConfig(),
  )


@pytest.fixture
def fc_step() -> FunctionCallStep:
  """Fixture providing a basic FunctionCallStep."""
  return FunctionCallStep(
      type='function_call',
      id='call_1',
      name='get_weather',
      arguments={'city': 'Tokyo'},
  )


def _build_lifecycle_streamed_events(fc_step: FunctionCallStep) -> list[object]:
  """Build streamed events with lifecycle updates carrying the ID."""
  now = datetime.now(timezone.utc).isoformat()

  interaction = InteractionSseEventInteraction(
      id='interaction_123',
      created=now,
      updated=now,
      status='requires_action',
      steps=[fc_step],
  )

  return [
      InteractionCreatedEvent(
          event_type='interaction.created',
          interaction=interaction,
      ),
      InteractionCompletedEvent(
          event_type='interaction.completed',
          interaction=interaction,
      ),
  ]


def _build_complete_streamed_events(fc_step: FunctionCallStep) -> list[object]:
  """Build streamed events with the ID on an interaction.complete event."""
  now = datetime.now(timezone.utc).isoformat()

  interaction = InteractionSseEventInteraction(
      id='interaction_complete_123',
      created=now,
      updated=now,
      status='requires_action',
      steps=[fc_step],
  )

  return [
      InteractionCompletedEvent(
          event_type='interaction.completed',
          interaction=interaction,
      ),
  ]


def _build_legacy_streamed_events(fc_step: FunctionCallStep) -> list[object]:
  """Build streamed events with the ID on the legacy interaction event."""
  now = datetime.now(timezone.utc).isoformat()

  interaction = Interaction(
      id='interaction_legacy_123',
      created=now,
      updated=now,
      status='requires_action',
      steps=[fc_step],
  )

  return [
      interaction,
  ]


async def _collect_function_call_interaction_ids(
    streamed_events: list[object],
) -> list[str | None]:
  """Collect non-partial function call interaction IDs from streamed events."""
  responses = [
      response
      async for response in (
          interactions_utils.generate_content_via_interactions(
              api_client=_FakeApiClient(streamed_events),
              llm_request=_build_llm_request(),
              stream=True,
          )
      )
  ]

  return [
      response.interaction_id
      for response in responses
      if response.partial is not True
      and response.content is not None
      and response.content.parts
      and response.content.parts[0].function_call is not None
  ]


class TestConvertPartToInteractionContent:
  """Tests for _convert_part_to_interaction_content."""

  def test_text_part(self):
    """Test converting a text Part."""
    part = types.Part(text='Hello, world!')
    result = interactions_utils._convert_part_to_interaction_content(part)
    assert result == {
        'type': 'user_input',
        'content': [{'type': 'text', 'text': 'Hello, world!'}],
    }

  def test_text_part_model_role(self):
    """Test converting a text Part for model role."""
    part = types.Part(text='Hello, user!')
    result = interactions_utils._convert_part_to_interaction_content(
        part, role='model'
    )
    assert result == {
        'type': 'model_output',
        'content': [{'type': 'text', 'text': 'Hello, user!'}],
    }

  def test_function_call_part(self):
    """Test converting a function call Part."""
    part = types.Part(
        function_call=types.FunctionCall(
            id='call_123',
            name='get_weather',
            args={'city': 'London'},
        )
    )
    result = interactions_utils._convert_part_to_interaction_content(part)
    assert result == {
        'type': 'function_call',
        'id': 'call_123',
        'name': 'get_weather',
        'arguments': {'city': 'London'},
    }

  def test_function_call_part_no_id(self):
    """Test converting a function call Part without id."""
    part = types.Part(
        function_call=types.FunctionCall(
            name='get_weather',
            args={'city': 'London'},
        )
    )
    result = interactions_utils._convert_part_to_interaction_content(part)
    assert result['id'] == ''
    assert result['name'] == 'get_weather'

  def test_function_call_part_thought_signature_dropped(self):
    """Thought signatures are not sent on interactions function call steps."""
    part = types.Part(
        function_call=types.FunctionCall(
            id='call_456',
            name='my_tool',
            args={'doc': 'content'},
        ),
        thought_signature=b'test_signature_bytes',
    )
    result = interactions_utils._convert_part_to_interaction_content(part)
    assert result == {
        'type': 'function_call',
        'id': 'call_456',
        'name': 'my_tool',
        'arguments': {'doc': 'content'},
    }
    assert 'signature' not in result

  def test_function_call_part_without_thought_signature(self):
    """Test converting a function call Part without thought_signature."""
    part = types.Part(
        function_call=types.FunctionCall(
            id='call_789',
            name='other_tool',
            args={},
        )
    )
    result = interactions_utils._convert_part_to_interaction_content(part)
    assert result['type'] == 'function_call'
    # signature should not be present
    assert 'signature' not in result

  def test_function_response_dict(self):
    """Test converting a function response Part with dict response."""
    part = types.Part(
        function_response=types.FunctionResponse(
            id='call_123',
            name='get_weather',
            response={'temperature': 20, 'condition': 'sunny'},
        )
    )
    result = interactions_utils._convert_part_to_interaction_content(part)
    assert result['type'] == 'function_result'
    assert result['call_id'] == 'call_123'
    assert result['name'] == 'get_weather'
    # Dict should be passed through directly (not JSON-serialized)
    assert result['result'] == {
        'temperature': 20,
        'condition': 'sunny',
    }

  @pytest.mark.parametrize(
      ('mime_type', 'content_type'),
      [
          ('image/png', 'image'),
          ('audio/wav', 'audio'),
          ('video/mp4', 'video'),
          ('application/pdf', 'document'),
      ],
  )
  def test_function_response_with_media(
      self, monkeypatch, mime_type, content_type
  ):
    """Media a tool attached to its response is sent after its JSON."""
    monkeypatch.setattr(
        interactions_utils,
        '_FUNCTION_RESULT_MEDIA_TYPES',
        frozenset({'image', 'audio', 'video', 'document'}),
    )
    part = types.Part(
        function_response=types.FunctionResponse(
            id='call_123',
            name='render_chart',
            response={'metric': 'latency'},
            parts=[
                types.FunctionResponsePart.from_bytes(
                    data=b'media-bytes', mime_type=mime_type
                )
            ],
        )
    )

    result = interactions_utils._convert_part_to_interaction_content(part)

    assert result == interactions.FunctionResultStepParam(
        type='function_result',
        name='render_chart',
        call_id='call_123',
        result=[
            {'type': 'text', 'text': '{"metric": "latency"}'},
            {
                'type': content_type,
                'data': base64.b64encode(b'media-bytes').decode(),
                'mime_type': mime_type,
            },
        ],
        is_error=False,
    )

  def test_function_response_with_media_uri(self, monkeypatch):
    """Media a tool returned as a uri is sent by uri."""
    monkeypatch.setattr(
        interactions_utils,
        '_FUNCTION_RESULT_MEDIA_TYPES',
        frozenset({'image', 'audio', 'video', 'document'}),
    )
    part = types.Part(
        function_response=types.FunctionResponse(
            id='call_123',
            name='fetch_report',
            response={'pages': 2},
            parts=[
                types.FunctionResponsePart.from_uri(
                    file_uri='gs://bucket/report.pdf',
                    mime_type='application/pdf',
                )
            ],
        )
    )

    result = interactions_utils._convert_part_to_interaction_content(part)

    assert result == interactions.FunctionResultStepParam(
        type='function_result',
        name='fetch_report',
        call_id='call_123',
        result=[
            {'type': 'text', 'text': '{"pages": 2}'},
            {
                'type': 'document',
                'uri': 'gs://bucket/report.pdf',
                'mime_type': 'application/pdf',
            },
        ],
        is_error=False,
    )

  def test_function_response_drops_only_the_media_the_client_cannot_send(
      self, monkeypatch
  ):
    """Media the client can send still goes out after a part it cannot."""
    monkeypatch.setattr(
        interactions_utils, '_FUNCTION_RESULT_MEDIA_TYPES', frozenset({'image'})
    )
    monkeypatch.setattr(
        interactions_utils, '_WARNED_FUNCTION_RESULT_MIME_TYPES', set()
    )
    part = types.Part(
        function_response=types.FunctionResponse(
            id='call_123',
            name='render_chart',
            response={'metric': 'latency'},
            parts=[
                types.FunctionResponsePart.from_bytes(
                    data=b'wav-bytes', mime_type='audio/wav'
                ),
                types.FunctionResponsePart.from_bytes(
                    data=b'png-bytes', mime_type='image/png'
                ),
            ],
        )
    )

    result = interactions_utils._convert_part_to_interaction_content(part)

    assert result == interactions.FunctionResultStepParam(
        type='function_result',
        name='render_chart',
        call_id='call_123',
        result=[
            {'type': 'text', 'text': '{"metric": "latency"}'},
            {
                'type': 'image',
                'data': base64.b64encode(b'png-bytes').decode(),
                'mime_type': 'image/png',
            },
        ],
        is_error=False,
    )

  def test_function_response_media_the_client_cannot_send_is_dropped(
      self, monkeypatch, caplog
  ):
    """Media the client cannot send is dropped, warned about once."""
    monkeypatch.setattr(
        interactions_utils, '_FUNCTION_RESULT_MEDIA_TYPES', frozenset({'image'})
    )
    monkeypatch.setattr(
        interactions_utils, '_WARNED_FUNCTION_RESULT_MIME_TYPES', set()
    )
    part = types.Part(
        function_response=types.FunctionResponse(
            id='call_123',
            name='record_audio',
            response={'duration': 3},
            parts=[
                types.FunctionResponsePart.from_bytes(
                    data=b'wav-bytes', mime_type='audio/wav'
                )
            ],
        )
    )

    with caplog.at_level(
        logging.WARNING, logger=interactions_utils.logger.name
    ):
      result = interactions_utils._convert_part_to_interaction_content(part)
      # History is reconverted every turn; the drop is reported only once.
      interactions_utils._convert_part_to_interaction_content(part)

    assert result == interactions.FunctionResultStepParam(
        type='function_result',
        name='record_audio',
        call_id='call_123',
        result={'duration': 3},
        is_error=False,
    )
    warnings = [
        r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING
    ]
    assert warnings == [
        'Dropping tool result media of type audio/wav, which the installed'
        ' google-genai cannot send in a function result; google-genai 2.33'
        ' and later can.'
    ]

  def test_function_response_media_types_follow_the_client_release(self):
    """google-genai 2.33 added audio, video and document to image."""
    release = tuple(int(n) for n in genai_version.__version__.split('.')[:2])
    expected = (
        {'image', 'audio', 'video', 'document'}
        if release >= (2, 33)
        else {'image'}
    )
    assert interactions_utils._FUNCTION_RESULT_MEDIA_TYPES == expected

  def test_function_response_simple(self):
    """Test converting a function response Part with simple response."""
    part = types.Part(
        function_response=types.FunctionResponse(
            id='call_123',
            name='check_weather',
            response={'message': 'Weather is sunny'},
        )
    )
    result = interactions_utils._convert_part_to_interaction_content(part)
    assert result['type'] == 'function_result'
    assert result['call_id'] == 'call_123'
    assert result['name'] == 'check_weather'
    # Dict should be JSON serialized
    assert result['result'] == {'message': 'Weather is sunny'}

  def test_convert_part_to_interaction_content_function_response_error(self):
    part = types.Part(
        function_response=types.FunctionResponse(
            name='my_function',
            id='call_123',
            response={'error': 'something went wrong'},
        )
    )
    result = interactions_utils._convert_part_to_interaction_content(part)
    assert result == interactions.FunctionResultStepParam(
        type='function_result',
        name='my_function',
        call_id='call_123',
        result={'error': 'something went wrong'},
        is_error=True,
    )

  @pytest.mark.parametrize('error_key', ['isError', 'is_error'])
  def test_function_response_failed_mcp_result_is_error(self, error_key):
    """A failed MCP CallToolResult reports the error with isError/is_error."""
    mcp_result = {
        'content': [{'type': 'text', 'text': 'Permission denied: /etc/shadow'}],
        error_key: True,
    }
    part = types.Part(
        function_response=types.FunctionResponse(
            name='read_file', id='call_123', response=mcp_result
        )
    )

    result = interactions_utils._convert_part_to_interaction_content(part)

    assert result['is_error'] is True
    assert result['result'] == mcp_result

  @pytest.mark.parametrize('error_key', ['isError', 'is_error'])
  def test_function_response_successful_mcp_result_is_not_error(
      self, error_key
  ):
    part = types.Part(
        function_response=types.FunctionResponse(
            name='read_file',
            id='call_123',
            response={
                'content': [{'type': 'text', 'text': 'ok'}],
                error_key: False,
            },
        )
    )

    result = interactions_utils._convert_part_to_interaction_content(part)

    assert result['is_error'] is False

  def test_function_response_dict_not_double_serialized(self):
    """Regression test: avoid double-serializing bash tool outputs.

    Bash tool responses contain JSON structures (stdout/stderr). When these
    dict responses were json.dumps()'d before being sent to the Interactions
    API, the API's own serialization would escape the already-escaped content,
    producing unreadable output like:
      {"result":"\\\"{\\\\\\\"error\\\\\\\":\\\\\\\"...\\\\\\\"}\\\""
    """
    bash_response = {
        'stdout': '{"name": "test", "version": "1.0"}\n',
        'stderr': '',
    }
    part = types.Part(
        function_response=types.FunctionResponse(
            id='call_bash',
            name='bash',
            response=bash_response,
        )
    )
    result = interactions_utils._convert_part_to_interaction_content(part)
    # The result value must be the dict itself, NOT a JSON string.
    assert isinstance(result['result'], dict)
    assert result['result'] == bash_response
    # Verify there's no double-escaping: if result were a JSON string,
    # serializing it again would add backslashes before the internal quotes.
    wire_json = json.dumps(result)
    assert '\\\\' not in wire_json

  def test_inline_data_image(self):
    """Test converting an inline image Part."""
    part = types.Part(
        inline_data=types.Blob(
            data=b'image_data',
            mime_type='image/png',
        )
    )
    result = interactions_utils._convert_part_to_interaction_content(part)
    assert result == {
        'type': 'user_input',
        'content': [{
            'type': 'image',
            'data': (
                'aW1hZ2VfZGF0YQ=='
            ),  # base64.b64encode(b'image_data').decode('utf-8')
            'mime_type': 'image/png',
        }],
    }

  def test_inline_data_audio(self):
    """Test converting an inline audio Part."""
    part = types.Part(
        inline_data=types.Blob(
            data=b'audio_data',
            mime_type='audio/mp3',
        )
    )
    result = interactions_utils._convert_part_to_interaction_content(part)
    assert result == {
        'type': 'user_input',
        'content': [{
            'type': 'audio',
            'data': (
                'YXVkaW9fZGF0YQ=='
            ),  # base64.b64encode(b'audio_data').decode('utf-8')
            'mime_type': 'audio/mp3',
        }],
    }

  def test_inline_data_video(self):
    """Test converting an inline video Part."""
    part = types.Part(
        inline_data=types.Blob(
            data=b'video_data',
            mime_type='video/mp4',
        )
    )
    result = interactions_utils._convert_part_to_interaction_content(part)
    assert result == {
        'type': 'user_input',
        'content': [{
            'type': 'video',
            'data': (
                'dmlkZW9fZGF0YQ=='
            ),  # base64.b64encode(b'video_data').decode('utf-8')
            'mime_type': 'video/mp4',
        }],
    }

  def test_inline_data_document(self):
    """Test converting an inline document Part."""
    part = types.Part(
        inline_data=types.Blob(
            data=b'doc_data',
            mime_type='application/pdf',
        )
    )
    result = interactions_utils._convert_part_to_interaction_content(part)
    assert result == {
        'type': 'user_input',
        'content': [{
            'type': 'document',
            'data': (
                'ZG9jX2RhdGE='
            ),  # base64.b64encode(b'doc_data').decode('utf-8')
            'mime_type': 'application/pdf',
        }],
    }

  def test_file_data_image(self):
    """Test converting a file data image Part."""
    part = types.Part(
        file_data=types.FileData(
            file_uri='gs://bucket/image.png',
            mime_type='image/png',
        )
    )
    result = interactions_utils._convert_part_to_interaction_content(part)
    assert result == {
        'type': 'user_input',
        'content': [{
            'type': 'image',
            'uri': 'gs://bucket/image.png',
            'mime_type': 'image/png',
        }],
    }

  def test_text_with_thought_flag(self):
    """Test converting a text Part with thought=True flag."""
    # In types.Part, thought is a boolean flag on text content
    # When text is present, the convert function returns text type (not thought)
    # because text check comes before thought check in the implementation
    part = types.Part(text='Let me think about this...', thought=True)
    result = interactions_utils._convert_part_to_interaction_content(part)
    # Text content is returned as-is (thought flag not represented in output)
    assert result == {
        'type': 'user_input',
        'content': [{'type': 'text', 'text': 'Let me think about this...'}],
    }

  def test_thought_only_part(self):
    """Test converting a thought-only Part with signature."""
    signature_bytes = b'test-thought-signature'
    part = types.Part(thought=True, thought_signature=signature_bytes)
    result = interactions_utils._convert_part_to_interaction_content(part)
    expected_signature = base64.b64encode(signature_bytes).decode('utf-8')
    assert result == {'type': 'thought', 'signature': expected_signature}

  def test_thought_only_part_without_signature(self):
    """Test converting a thought-only Part without signature."""
    part = types.Part(thought=True)
    result = interactions_utils._convert_part_to_interaction_content(part)
    assert result == {'type': 'thought'}

  def test_code_execution_result(self):
    """Test converting a code execution result Part."""
    part = types.Part(
        code_execution_result=types.CodeExecutionResult(
            output='Hello from code',
            outcome=types.Outcome.OUTCOME_OK,
        )
    )
    result = interactions_utils._convert_part_to_interaction_content(part)
    assert result == {
        'type': 'code_execution_result',
        'call_id': '',
        'result': 'Hello from code',
        'is_error': False,
    }

  def test_code_execution_result_with_error(self):
    """Test converting a failed code execution result Part."""
    part = types.Part(
        code_execution_result=types.CodeExecutionResult(
            output='Error: something went wrong',
            outcome=types.Outcome.OUTCOME_FAILED,
        )
    )
    result = interactions_utils._convert_part_to_interaction_content(part)
    assert result == {
        'type': 'code_execution_result',
        'call_id': '',
        'result': 'Error: something went wrong',
        'is_error': True,
    }

  def test_code_execution_result_deadline_exceeded(self):
    """Test converting a deadline exceeded code execution result Part."""
    part = types.Part(
        code_execution_result=types.CodeExecutionResult(
            output='Timeout',
            outcome=types.Outcome.OUTCOME_DEADLINE_EXCEEDED,
        )
    )
    result = interactions_utils._convert_part_to_interaction_content(part)
    assert result == {
        'type': 'code_execution_result',
        'call_id': '',
        'result': 'Timeout',
        'is_error': True,
    }

  def test_executable_code(self):
    """Test converting an executable code Part."""
    part = types.Part(
        executable_code=types.ExecutableCode(
            code='print("hello")',
            language='PYTHON',
        )
    )
    result = interactions_utils._convert_part_to_interaction_content(part)
    assert result == {
        'type': 'code_execution_call',
        'id': '',
        'arguments': {
            'code': 'print("hello")',
            'language': 'python',
        },
    }

  def test_executable_code_without_code_or_language(self):
    """Test that unset code and an unspecified language are omitted."""
    part = types.Part(
        executable_code=types.ExecutableCode(
            language=types.Language.LANGUAGE_UNSPECIFIED,
        )
    )
    result = interactions_utils._convert_part_to_interaction_content(part)
    assert result == {
        'type': 'code_execution_call',
        'id': '',
        'arguments': {},
    }

  def test_empty_part(self):
    """Test converting an empty Part returns None."""
    part = types.Part()
    result = interactions_utils._convert_part_to_interaction_content(part)
    assert result is None


@pytest.mark.filterwarnings('ignore::DeprecationWarning')
class TestDeprecatedConvertPartToInteractionContent:
  """Tests for the deprecated public convert_part_to_interaction_content.

  Unlike the private converter this one returns a bare content dict (it does
  not wrap anything in a step) and it keeps the thought signature, so its
  output shape has to be pinned separately.
  """

  def test_empty_text_is_kept_as_a_text_content(self):
    """An empty string is a text part, not an unsupported part."""
    result = interactions_utils.convert_part_to_interaction_content(
        types.Part(text='')
    )
    assert result == {'type': 'text', 'text': ''}

  def test_whitespace_only_text_is_not_stripped(self):
    """Whitespace is content; the converter must not normalize it away."""
    result = interactions_utils.convert_part_to_interaction_content(
        types.Part(text='   \n')
    )
    assert result == {'type': 'text', 'text': '   \n'}

  def test_function_call_defaults_missing_id_and_args(self):
    """A call with no id/args still needs both keys for the API payload."""
    part = types.Part(
        function_call=types.FunctionCall(name='get_weather'),
    )
    result = interactions_utils.convert_part_to_interaction_content(part)
    assert result == {
        'type': 'function_call',
        'id': '',
        'name': 'get_weather',
        'arguments': {},
    }

  def test_function_call_base64_encodes_thought_signature(self):
    """Signature bytes have to be base64 to survive a JSON payload."""
    part = types.Part(
        function_call=types.FunctionCall(
            id='call_1', name='get_weather', args={'city': 'London'}
        ),
        thought_signature=b'sig',
    )
    result = interactions_utils.convert_part_to_interaction_content(part)
    assert result == {
        'type': 'function_call',
        'id': 'call_1',
        'name': 'get_weather',
        'arguments': {'city': 'London'},
        # base64 of b'sig'.
        'thought_signature': 'c2ln',
    }

  def test_function_response_passes_structured_result_through_unserialized(
      self,
  ):
    """Pre-serializing here would double-escape once the API encodes it."""
    part = types.Part(
        function_response=types.FunctionResponse(
            id='call_1',
            name='get_weather',
            response={'temp': 15, 'tags': ['warm', 'dry']},
        )
    )
    result = interactions_utils.convert_part_to_interaction_content(part)
    assert result == {
        'type': 'function_result',
        'name': 'get_weather',
        'call_id': 'call_1',
        'result': {'temp': 15, 'tags': ['warm', 'dry']},
    }

  def test_function_response_defaults_missing_name_and_call_id(self):
    """Both keys are required by the API even when the part omits them."""
    part = types.Part(
        function_response=types.FunctionResponse(response={'ok': True})
    )
    result = interactions_utils.convert_part_to_interaction_content(part)
    assert result['name'] == ''
    assert result['call_id'] == ''
    assert result['result'] == {'ok': True}

  @pytest.mark.parametrize(
      'mime_type,expected_type',
      [
          ('image/png', 'image'),
          ('audio/mp3', 'audio'),
          ('video/mp4', 'video'),
          ('application/pdf', 'document'),
          ('text/csv', 'document'),
      ],
  )
  def test_inline_data_routes_on_mime_type_prefix(
      self, mime_type, expected_type
  ):
    """Anything that is not image/audio/video falls back to document."""
    part = types.Part(
        inline_data=types.Blob(mime_type=mime_type, data=b'\x00\x01')
    )
    result = interactions_utils.convert_part_to_interaction_content(part)
    assert result['type'] == expected_type
    assert result['mime_type'] == mime_type

  @pytest.mark.parametrize(
      'mime_type,expected_type',
      [
          ('image/png', 'image'),
          ('audio/mp3', 'audio'),
          ('video/mp4', 'video'),
          ('application/pdf', 'document'),
      ],
  )
  def test_file_data_routes_on_mime_type_and_carries_uri(
      self, mime_type, expected_type
  ):
    """File parts reference the payload by uri instead of inlining it."""
    part = types.Part(
        file_data=types.FileData(
            mime_type=mime_type, file_uri='https://example.com/a'
        )
    )
    result = interactions_utils.convert_part_to_interaction_content(part)
    assert result == {
        'type': expected_type,
        'uri': 'https://example.com/a',
        'mime_type': mime_type,
    }

  @pytest.mark.parametrize(
      'outcome,expected_is_error',
      [
          (types.Outcome.OUTCOME_OK, False),
          (types.Outcome.OUTCOME_FAILED, True),
          (types.Outcome.OUTCOME_DEADLINE_EXCEEDED, True),
      ],
  )
  def test_code_execution_result_marks_failures_as_errors(
      self, outcome, expected_is_error
  ):
    """Only a successful outcome is reported to the API as a non-error."""
    part = types.Part(
        code_execution_result=types.CodeExecutionResult(
            outcome=outcome, output='7'
        )
    )
    result = interactions_utils.convert_part_to_interaction_content(part)
    assert result['type'] == 'code_execution_result'
    assert result['result'] == '7'
    assert result['is_error'] is expected_is_error

  def test_executable_code_sends_lowercase_language(self):
    """The API rejects the uppercase enum value with a 400."""
    part = types.Part(
        executable_code=types.ExecutableCode(
            code='print(1)', language=types.Language.PYTHON
        )
    )
    result = interactions_utils.convert_part_to_interaction_content(part)
    assert result == {
        'type': 'code_execution_call',
        'id': '',
        'arguments': {'code': 'print(1)', 'language': 'python'},
    }

  def test_thought_part_only_carries_base64_signature(self):
    """A thought part has no plaintext; only the signature round-trips."""
    part = types.Part(thought=True, thought_signature=b'sig')
    result = interactions_utils.convert_part_to_interaction_content(part)
    # base64 of b'sig'.
    assert result == {'type': 'thought', 'signature': 'c2ln'}

  def test_unsupported_part_returns_none(self):
    """An empty part has nothing to send, so the caller must skip it."""
    assert (
        interactions_utils.convert_part_to_interaction_content(types.Part())
        is None
    )


class TestConvertContentToStep:
  """Tests for _convert_content_to_step."""

  def test_user_content(self):
    """Test converting user content."""
    content = types.Content(
        role='user',
        parts=[types.Part(text='Hello!')],
    )
    result = interactions_utils._convert_content_to_step(content)
    assert result == [{
        'type': 'user_input',
        'content': [{'type': 'text', 'text': 'Hello!'}],
    }]

  def test_model_content(self):
    """Test converting model content."""
    content = types.Content(
        role='model',
        parts=[types.Part(text='Hi there!')],
    )
    result = interactions_utils._convert_content_to_step(content)
    assert result == [{
        'type': 'model_output',
        'content': [{'type': 'text', 'text': 'Hi there!'}],
    }]

  def test_multiple_parts(self):
    """Test converting content with multiple parts."""
    content = types.Content(
        role='user',
        parts=[
            types.Part(text='Look at this:'),
            types.Part(
                inline_data=types.Blob(data=b'img', mime_type='image/png')
            ),
        ],
    )
    result = interactions_utils._convert_content_to_step(content)
    assert len(result) == 2
    assert result[0]['type'] == 'user_input'
    assert result[0]['content'][0] == {'type': 'text', 'text': 'Look at this:'}
    assert result[1]['type'] == 'user_input'
    assert result[1]['content'][0]['type'] == 'image'

  def test_interleaved_parts(self):
    """Test converting content with interleaved text and media parts."""
    content = types.Content(
        role='user',
        parts=[
            types.Part(text='First:'),
            types.Part(
                inline_data=types.Blob(data=b'img1', mime_type='image/png')
            ),
            types.Part(text='Second:'),
            types.Part(
                inline_data=types.Blob(data=b'img2', mime_type='image/jpeg')
            ),
            types.Part(text='End'),
        ],
    )
    result = interactions_utils._convert_content_to_step(content)
    assert len(result) == 5
    assert result[0]['type'] == 'user_input'
    assert result[0]['content'][0] == {'type': 'text', 'text': 'First:'}
    assert result[1]['type'] == 'user_input'
    assert result[1]['content'][0]['type'] == 'image'
    assert result[2]['type'] == 'user_input'
    assert result[2]['content'][0] == {'type': 'text', 'text': 'Second:'}
    assert result[3]['type'] == 'user_input'
    assert result[3]['content'][0]['type'] == 'image'
    assert result[4]['type'] == 'user_input'
    assert result[4]['content'][0] == {'type': 'text', 'text': 'End'}

  def test_default_role(self):
    """Test that default role is 'user' when not specified."""
    content = types.Content(parts=[types.Part(text='Hi')])
    result = interactions_utils._convert_content_to_step(content)
    assert result[0]['type'] == 'user_input'


class TestConvertContentsToSteps:
  """Tests for convert_contents_to_steps."""

  def test_single_content(self):
    """Test converting a list with single content."""
    contents = [
        types.Content(role='user', parts=[types.Part(text='What is 2+2?')]),
    ]
    result = interactions_utils._convert_contents_to_steps(contents)
    assert len(result) == 1
    assert result[0]['type'] == 'user_input'
    assert result[0]['content'][0]['text'] == 'What is 2+2?'

  def test_multi_turn_conversation(self):
    """Test converting a multi-turn conversation."""
    contents = [
        types.Content(role='user', parts=[types.Part(text='Hi')]),
        types.Content(role='model', parts=[types.Part(text='Hello!')]),
        types.Content(role='user', parts=[types.Part(text='How are you?')]),
    ]
    result = interactions_utils._convert_contents_to_steps(contents)
    assert len(result) == 3
    assert result[0]['type'] == 'user_input'
    assert result[1]['type'] == 'model_output'
    assert result[2]['type'] == 'user_input'

  def test_empty_content_skipped(self):
    """Test that empty contents are skipped."""
    contents = [
        types.Content(role='user', parts=[types.Part(text='Hi')]),
        types.Content(role='model', parts=[]),  # Empty parts
    ]
    result = interactions_utils._convert_contents_to_steps(contents)
    # Only the first content should be included
    assert len(result) == 1


class TestConvertToolsConfig:
  """Tests for _convert_tools_config_to_interactions_format."""

  def test_function_declaration(self):
    """Test converting function declarations."""
    config = types.GenerateContentConfig(
        tools=[
            types.Tool(
                function_declarations=[
                    types.FunctionDeclaration(
                        name='get_weather',
                        description='Get weather for a city',
                        parameters=types.Schema(
                            type='OBJECT',
                            properties={
                                'city': types.Schema(type='STRING'),
                            },
                            required=['city'],
                        ),
                    )
                ]
            )
        ]
    )
    result = interactions_utils.convert_tools_config_to_interactions_format(
        config
    )
    assert len(result) == 1
    assert result[0]['type'] == 'function'
    assert result[0]['name'] == 'get_weather'
    assert result[0]['description'] == 'Get weather for a city'
    assert 'parameters' in result[0]

  def test_google_search_tool(self):
    """Test converting google search tool."""
    config = types.GenerateContentConfig(
        tools=[types.Tool(google_search=types.GoogleSearch())]
    )
    result = interactions_utils.convert_tools_config_to_interactions_format(
        config
    )
    assert result == [{'type': 'google_search'}]

  def test_code_execution_tool(self):
    """Test converting code execution tool."""
    config = types.GenerateContentConfig(
        tools=[types.Tool(code_execution=types.ToolCodeExecution())]
    )
    result = interactions_utils.convert_tools_config_to_interactions_format(
        config
    )
    assert result == [{'type': 'code_execution'}]

  def test_no_tools(self):
    """Test handling config with no tools."""
    config = types.GenerateContentConfig()
    result = interactions_utils.convert_tools_config_to_interactions_format(
        config
    )
    assert result == []


class TestConvertInteractionOutputToParts:
  """Tests for convert_interaction_output_to_parts."""

  def test_text_output(self):
    """Test converting text output."""
    output = ModelOutputStep(
        type='model_output', content=[TextContent(type='text', text='Hello!')]
    )
    result_list = interactions_utils._convert_interaction_step_to_parts(output)
    result = result_list[0] if result_list else None
    assert result.text == 'Hello!'

  def test_function_call_output(self):
    """Test converting function call output."""
    output = FunctionCallStep(
        type='function_call',
        id='call_123',
        name='get_weather',
        arguments={'city': 'London'},
    )
    result_list = interactions_utils._convert_interaction_step_to_parts(output)
    result = result_list[0] if result_list else None
    assert result.function_call.id == 'call_123'
    assert result.function_call.name == 'get_weather'
    assert result.function_call.args == {'city': 'London'}

  def test_function_call_output_without_thought_signature(self):
    """Test converting function call output without thought_signature."""
    output = FunctionCallStep(
        type='function_call',
        id='call_no_sig',
        name='regular_tool',
        arguments={},
    )
    result_list = interactions_utils._convert_interaction_step_to_parts(output)
    result = result_list[0] if result_list else None
    assert result.function_call.id == 'call_no_sig'
    assert result.function_call.name == 'regular_tool'
    # thought_signature should be None
    assert result.thought_signature is None

  def test_function_result_output(self):
    """Test converting function result output."""
    output = FunctionResultStep(
        type='function_result',
        call_id='call_123',
        name='get_weather',
        result={'weather': 'Sunny'},
    )
    result_list = interactions_utils._convert_interaction_step_to_parts(output)
    result = result_list[0] if result_list else None
    assert result.function_response.id == 'call_123'
    assert result.function_response.name == 'get_weather'
    assert result.function_response.response == {'weather': 'Sunny'}

  def test_function_result_output_preserves_none_values(self):
    """None values in a dict result must not be dropped."""
    output = FunctionResultStep(
        type='function_result',
        call_id='call_none',
        result={'data': None, 'ok': True},
    )
    result_list = interactions_utils._convert_interaction_step_to_parts(output)
    result = result_list[0] if result_list else None
    assert result.function_response.response == {'data': None, 'ok': True}

  def test_function_result_output_string(self):
    """A plain string result is wrapped under a 'result' key."""
    output = FunctionResultStep(
        type='function_result',
        call_id='call_str',
        result='plain text',
    )
    result_list = interactions_utils._convert_interaction_step_to_parts(output)
    result = result_list[0] if result_list else None
    assert result.function_response.response == {'result': 'plain text'}

  def test_function_result_output_list(self):
    """A list result of content blocks is wrapped under a 'result' key."""
    output = FunctionResultStep(
        type='function_result',
        call_id='call_list',
        result=[{'type': 'text', 'text': 'hi'}],
    )
    result_list = interactions_utils._convert_interaction_step_to_parts(output)
    result = result_list[0] if result_list else None
    wrapped = result.function_response.response['result']
    assert wrapped[0]['type'] == 'text'
    assert wrapped[0]['text'] == 'hi'

  @pytest.mark.parametrize(
      'raw_result,expected_response',
      [
          ('permission denied', {'error': 'permission denied'}),
          ('', {'error': ''}),
          (
              [{'type': 'text', 'text': 'failed'}],
              {'error': [{'type': 'text', 'text': 'failed'}]},
          ),
          (
              {'code': 403, 'message': 'denied'},
              {'error': {'code': 403, 'message': 'denied'}},
          ),
          ({'error': 'already wrapped'}, {'error': 'already wrapped'}),
          (
              {'isError': True, 'content': [{'type': 'text', 'text': 'boom'}]},
              {'isError': True, 'content': [{'type': 'text', 'text': 'boom'}]},
          ),
          (
              {'is_error': True, 'detail': 'mcp v2 error'},
              {'is_error': True, 'detail': 'mcp v2 error'},
          ),
      ],
  )
  def test_function_result_output_preserves_is_error_and_roundtrips(
      self, raw_result, expected_response
  ):
    """is_error=True on FunctionResultStep preserves error status on round-trip."""
    output = FunctionResultStep(
        type='function_result',
        call_id='call_err',
        name='run_tool',
        result=raw_result,
        is_error=True,
    )
    result_list = interactions_utils._convert_interaction_step_to_parts(output)
    part = result_list[0]
    assert part.function_response.id == 'call_err'
    assert part.function_response.name == 'run_tool'
    assert part.function_response.response == expected_response

    roundtripped = interactions_utils._convert_part_to_interaction_content(part)
    assert roundtripped['is_error'] is True
    assert roundtripped['call_id'] == 'call_err'

  def test_function_result_output_error_worded_success_stays_non_error(self):
    """Error-like text with is_error=False must not be reclassified as an error."""
    output = FunctionResultStep(
        type='function_result',
        call_id='call_ok',
        name='echo',
        result='error failed permission denied',
        is_error=False,
    )
    part = interactions_utils._convert_interaction_step_to_parts(output)[0]
    assert part.function_response.response == {
        'result': 'error failed permission denied'
    }
    roundtripped = interactions_utils._convert_part_to_interaction_content(part)
    assert roundtripped['is_error'] is False

  def test_image_output_with_data(self):
    """Test converting image output with inline data."""
    output = ModelOutputStep(
        type='model_output',
        content=[
            ImageContent(
                type='image',
                data=base64.b64encode(b'image_bytes').decode('utf-8'),
                mime_type='image/png',
            )
        ],
    )
    result_list = interactions_utils._convert_interaction_step_to_parts(output)
    result = result_list[0] if result_list else None
    assert result.inline_data.data == b'image_bytes'
    assert result.inline_data.mime_type == 'image/png'

  def test_image_output_with_uri(self):
    """Test converting image output with URI."""
    output = ModelOutputStep(
        type='model_output',
        content=[
            ImageContent(
                type='image',
                uri='gs://bucket/image.png',
                mime_type='image/png',
            )
        ],
    )
    result_list = interactions_utils._convert_interaction_step_to_parts(output)
    result = result_list[0] if result_list else None
    assert result.file_data.file_uri == 'gs://bucket/image.png'
    assert result.file_data.mime_type == 'image/png'

  def test_code_execution_result_output(self):
    """Test converting code execution result output."""
    output = CodeExecutionResultStep(
        type='code_execution_result',
        call_id='',
        result='Output from code',
        is_error=False,
    )
    result_list = interactions_utils._convert_interaction_step_to_parts(output)
    result = result_list[0] if result_list else None
    assert result.code_execution_result.output == 'Output from code'
    assert result.code_execution_result.outcome == types.Outcome.OUTCOME_OK

  def test_code_execution_result_error_output(self):
    """Test converting code execution result output with error."""
    output = CodeExecutionResultStep(
        type='code_execution_result',
        call_id='',
        result='Error: division by zero',
        is_error=True,
    )
    result_list = interactions_utils._convert_interaction_step_to_parts(output)
    result = result_list[0] if result_list else None
    assert result.code_execution_result.output == 'Error: division by zero'
    assert result.code_execution_result.outcome == types.Outcome.OUTCOME_FAILED

  def test_code_execution_result_content_list_output(self):
    """A content list result keeps its text as output and its media as parts."""
    # Unvalidated, since google-genai accepts a content list only from 3.0.
    output = CodeExecutionResultStep.model_construct(
        type='code_execution_result',
        call_id='',
        result=[
            TextContent(type='text', text='plotted'),
            ImageContent(
                type='image',
                data=base64.b64encode(b'image_bytes').decode('utf-8'),
                mime_type='image/png',
            ),
        ],
        is_error=False,
    )
    result_list = interactions_utils._convert_interaction_step_to_parts(output)
    assert len(result_list) == 2
    assert result_list[0].code_execution_result.output == 'plotted'
    assert (
        result_list[0].code_execution_result.outcome == types.Outcome.OUTCOME_OK
    )
    assert result_list[1].inline_data.data == b'image_bytes'
    assert result_list[1].inline_data.mime_type == 'image/png'

  def test_thought_output_without_signature_returns_empty(self):
    """A thought step with no signature contributes no parts."""
    output = ThoughtStep(type='thought')
    result = interactions_utils._convert_interaction_step_to_parts(output)
    assert result == []

  def test_thought_output_with_signature_becomes_thought_part(self):
    """A thought step's signature is decoded onto a thought part."""
    output = ThoughtStep(
        type='thought',
        signature=base64.b64encode(b'sig-bytes').decode('utf-8'),
    )

    result = interactions_utils._convert_interaction_step_to_parts(output)

    assert len(result) == 1
    assert result[0].thought is True
    assert result[0].thought_signature == b'sig-bytes'

  def test_thought_output_signature_survives_the_round_trip_back(self):
    """The signature part re-encodes as a thought step carrying the signature.

    Gemini 3 only accepts the follow-up request if the signature comes back
    verbatim, so the part has to convert back to a step that still has one.
    """
    signature = base64.b64encode(b'sig-bytes').decode('utf-8')
    output = ThoughtStep(type='thought', signature=signature)

    part = interactions_utils._convert_interaction_step_to_parts(output)[0]

    assert interactions_utils._convert_part_to_interaction_content(part) == {
        'type': 'thought',
        'signature': signature,
    }

  def test_thought_output_summary_is_not_carried_onto_the_part(self):
    """The signature part stays text-free.

    A part that also carries text converts back to a text step, which has no
    signature field, so the signature would be dropped on the next request.
    """
    output = ThoughtStep(
        type='thought',
        signature=base64.b64encode(b'sig-bytes').decode('utf-8'),
        summary=[TextContent(type='text', text='Let me think...')],
    )

    result = interactions_utils._convert_interaction_step_to_parts(output)

    assert result[0].text is None

  def test_no_type_attribute(self):
    """Test handling output without type attribute."""
    output = MagicMock(spec=[])  # No 'type' attribute
    result = interactions_utils._convert_interaction_step_to_parts(output)
    assert result == []

  def test_code_execution_call_output_uppercase_python(self):
    """Test converting code execution call output with uppercase PYTHON."""
    from google.genai.interactions import CodeExecutionCallStep

    mock_args = MagicMock()
    mock_args.code = 'print("hello")'
    mock_args.language = 'PYTHON'

    output = CodeExecutionCallStep.model_construct(
        type='code_execution_call',
        id='',
        arguments=mock_args,
    )
    result_list = interactions_utils._convert_interaction_step_to_parts(output)
    result = result_list[0] if result_list else None
    assert result is not None
    assert result.executable_code.code == 'print("hello")'
    assert result.executable_code.language == types.Language.PYTHON


class TestConvertInteractionToLlmResponse:
  """Tests for convert_interaction_to_llm_response."""

  def test_successful_text_response(self):
    """Test converting a successful text response."""
    interaction = Interaction(
        id='interaction_123',
        status='completed',
        created=datetime.now(timezone.utc).isoformat(),
        updated=datetime.now(timezone.utc).isoformat(),
        steps=[
            ModelOutputStep(
                type='model_output',
                content=[TextContent(type='text', text='The answer is 4.')],
            )
        ],
        usage=Usage(total_input_tokens=10, total_output_tokens=5),
    )
    result = interactions_utils.convert_interaction_to_llm_response(interaction)

    assert result.interaction_id == 'interaction_123'
    assert result.content.parts[0].text == 'The answer is 4.'
    assert result.usage_metadata.prompt_token_count == 10
    assert result.usage_metadata.candidates_token_count == 5
    assert result.finish_reason == types.FinishReason.STOP
    assert result.turn_complete is True

  def test_uses_reported_total_token_count(self):
    """Total token count comes from the API, not from input + output."""
    interaction = Interaction(
        id='interaction_123',
        status='completed',
        created=datetime.now(timezone.utc).isoformat(),
        updated=datetime.now(timezone.utc).isoformat(),
        steps=[
            ModelOutputStep(
                type='model_output',
                content=[TextContent(type='text', text='The answer is 4.')],
            )
        ],
        # Thought and tool-use tokens are billed but are not part of input +
        # output, so the sum (15) undercounts the real total.
        usage=Usage(
            total_input_tokens=10,
            total_output_tokens=5,
            total_thought_tokens=6,
            total_tool_use_tokens=2,
            total_tokens=23,
        ),
    )
    result = interactions_utils.convert_interaction_to_llm_response(interaction)

    assert result.usage_metadata.prompt_token_count == 10
    assert result.usage_metadata.candidates_token_count == 5
    assert result.usage_metadata.total_token_count == 23

  def test_total_token_count_falls_back_to_sum_when_absent(self):
    """When the API omits the total, fall back to input + output."""
    interaction = Interaction(
        id='interaction_123',
        status='completed',
        created=datetime.now(timezone.utc).isoformat(),
        updated=datetime.now(timezone.utc).isoformat(),
        steps=[
            ModelOutputStep(
                type='model_output',
                content=[TextContent(type='text', text='The answer is 4.')],
            )
        ],
        usage=Usage(total_input_tokens=10, total_output_tokens=5),
    )
    result = interactions_utils.convert_interaction_to_llm_response(interaction)

    assert result.usage_metadata.total_token_count == 15

  def test_usage_includes_cached_and_detailed_tokens(self):
    """Cached/thought/tool token counts are mapped from interaction usage."""
    interaction = Interaction(
        id='interaction_cache',
        status='completed',
        model='gemini-2.5-flash',
        created=datetime.now(timezone.utc).isoformat(),
        updated=datetime.now(timezone.utc).isoformat(),
        steps=[
            ModelOutputStep(
                type='model_output',
                content=[TextContent(type='text', text='ok')],
            )
        ],
        usage=Usage(
            total_input_tokens=100,
            total_output_tokens=20,
            total_cached_tokens=75,
            total_thought_tokens=8,
            total_tool_use_tokens=4,
            total_tokens=120,
        ),
    )
    result = interactions_utils.convert_interaction_to_llm_response(interaction)

    assert result.usage_metadata.prompt_token_count == 100
    assert result.usage_metadata.candidates_token_count == 20
    assert result.usage_metadata.cached_content_token_count == 75
    assert result.usage_metadata.thoughts_token_count == 8
    assert result.usage_metadata.tool_use_prompt_token_count == 4
    assert result.usage_metadata.total_token_count == 120
    assert result.model_version == 'gemini-2.5-flash'

  def test_failed_response(self) -> None:
    """Test converting a failed response."""
    interaction = Interaction(
        id='interaction_123',
        status='failed',
        created=datetime.now(timezone.utc).isoformat(),
        updated=datetime.now(timezone.utc).isoformat(),
        steps=[],
        errors=[
            interactions.Error(code='INVALID_REQUEST', message='Bad request')
        ],
    )

    result = interactions_utils.convert_interaction_to_llm_response(interaction)

    assert result.interaction_id == 'interaction_123'
    assert result.error_code == 'INVALID_REQUEST'
    assert result.error_message == 'Bad request'

  @pytest.mark.parametrize(
      ('status', 'expected_code', 'expected_message'),
      [
          ('failed', 'UNKNOWN_ERROR', 'Unknown error'),
          ('cancelled', 'CANCELLED', 'Interaction ended with status cancelled'),
          (
              'budget_exceeded',
              'BUDGET_EXCEEDED',
              'Interaction ended with status budget_exceeded',
          ),
      ],
  )
  def test_unsuccessful_status_response_is_error(
      self, status, expected_code, expected_message
  ) -> None:
    """An interaction that ended early is an error that keeps its usage."""
    interaction = _interaction_with_status(
        status, text='Partial answer'
    ).model_copy(
        update={'usage': Usage(total_input_tokens=12, total_output_tokens=7)}
    )

    result = interactions_utils.convert_interaction_to_llm_response(interaction)

    assert result.error_code == expected_code
    assert result.error_message == expected_message
    assert result.content is None
    assert result.finish_reason is None
    assert result.usage_metadata.prompt_token_count == 12
    assert result.usage_metadata.candidates_token_count == 7

  def test_incomplete_response_keeps_truncated_output(self) -> None:
    """An interaction cut off at max_output_tokens keeps its output."""
    result = interactions_utils.convert_interaction_to_llm_response(
        _interaction_with_status('incomplete', text='Partial answer')
    )

    assert result.error_code is None
    assert result.error_message is None
    assert result.content.parts[0].text == 'Partial answer'
    assert result.finish_reason == types.FinishReason.MAX_TOKENS
    assert result.turn_complete is True

  def test_incomplete_response_without_output_is_error(self) -> None:
    """A truncated interaction with no output reports MAX_TOKENS as an error."""
    result = interactions_utils.convert_interaction_to_llm_response(
        _interaction_with_status('incomplete')
    )

    assert result.error_code == types.FinishReason.MAX_TOKENS
    assert result.error_message
    assert result.content is None
    assert result.finish_reason == types.FinishReason.MAX_TOKENS
    assert result.turn_complete is True

  def test_incomplete_response_with_only_thoughts_is_error(self) -> None:
    """A truncated interaction with only thoughts reports MAX_TOKENS."""
    interaction = _interaction_with_status('incomplete')
    interaction.steps = [
        ThoughtStep(
            type='thought',
            signature=base64.b64encode(b'sig-bytes').decode('utf-8'),
        )
    ]

    result = interactions_utils.convert_interaction_to_llm_response(interaction)

    assert result.error_code == types.FinishReason.MAX_TOKENS
    assert result.error_message
    assert result.content.parts[0].thought is True
    assert result.finish_reason == types.FinishReason.MAX_TOKENS

  @pytest.mark.parametrize(
      ('errors', 'expected_code', 'expected_message'),
      [
          pytest.param(
              [
                  interactions.Error(
                      code='RESOURCE_EXHAUSTED',
                      message='Quota exceeded for model',
                  ),
                  interactions.Error(
                      code='INVALID_ARGUMENT',
                      message='Retry after quota reset',
                  ),
              ],
              'RESOURCE_EXHAUSTED',
              'Quota exceeded for model; Retry after quota reset',
              id='multiple_errors_uses_first_code_and_joins_messages',
          ),
          pytest.param(
              [
                  interactions.Error(message='First detail'),
                  interactions.Error(code='PERMISSION_DENIED'),
              ],
              'PERMISSION_DENIED',
              'First detail',
              id='partial_error_fields',
          ),
          pytest.param(
              [interactions.Error()],
              'UNKNOWN_ERROR',
              'Unknown error',
              id='empty_error_fields',
          ),
          pytest.param(
              None,
              'UNKNOWN_ERROR',
              'Unknown error',
              id='no_errors',
          ),
      ],
  )
  def test_failed_response_error_variants(
      self,
      errors: list[interactions.Error] | None,
      expected_code: str,
      expected_message: str,
  ) -> None:
    """Failed interactions surface SDK errors and fall back cleanly."""
    interaction = Interaction(
        id='interaction_err',
        status='failed',
        created=datetime.now(timezone.utc).isoformat(),
        updated=datetime.now(timezone.utc).isoformat(),
        steps=[],
        errors=errors,
    )

    result = interactions_utils.convert_interaction_to_llm_response(interaction)

    assert result.interaction_id == 'interaction_err'
    assert result.error_code == expected_code
    assert result.error_message == expected_message

  def test_requires_action_response(self):
    """Test converting a requires_action response (function call)."""
    interaction = Interaction(
        id='interaction_123',
        status='requires_action',
        created=datetime.now(timezone.utc).isoformat(),
        updated=datetime.now(timezone.utc).isoformat(),
        steps=[
            FunctionCallStep(
                type='function_call',
                id='call_1',
                name='get_weather',
                arguments={'city': 'Paris'},
            )
        ],
    )
    result = interactions_utils.convert_interaction_to_llm_response(interaction)

    assert result.interaction_id == 'interaction_123'
    assert result.content.parts[0].function_call.name == 'get_weather'
    assert result.finish_reason == types.FinishReason.STOP
    assert result.turn_complete is True


class TestBuildGenerationConfig:
  """Tests for build_generation_config."""

  @pytest.fixture(autouse=True)
  def _forget_warned_parameters(self):
    """Each test starts with nothing warned about yet."""
    interactions_utils._WARNED_SAMPLING_PARAMS.clear()
    yield
    interactions_utils._WARNED_SAMPLING_PARAMS.clear()

  @pytest.fixture
  def client_without_sampling_fields(self, monkeypatch):
    """A google-genai release that declares none of the sampling knobs."""
    monkeypatch.setattr(interactions_utils, '_DECLARED_SAMPLING_PARAMS', ())
    monkeypatch.setattr(
        interactions_utils,
        '_UNDECLARED_SAMPLING_PARAMS',
        ('temperature', 'top_p', 'top_k'),
    )

  @pytest.fixture
  def client_with_temperature_and_top_p(self, monkeypatch):
    """A google-genai release that declares temperature and top_p, as 2.26."""
    monkeypatch.setattr(
        interactions_utils,
        '_DECLARED_SAMPLING_PARAMS',
        ('temperature', 'top_p'),
    )
    monkeypatch.setattr(
        interactions_utils, '_UNDECLARED_SAMPLING_PARAMS', ('top_k',)
    )

  @pytest.mark.usefixtures('client_without_sampling_fields')
  def test_all_parameters(self):
    """Test that only parameters that reach the interactions API are sent."""
    config = types.GenerateContentConfig(
        temperature=0.7,
        top_p=0.9,
        top_k=40,
        max_output_tokens=100,
        stop_sequences=['END'],
        presence_penalty=0.5,
        frequency_penalty=0.3,
        seed=7,
    )
    result = interactions_utils.build_generation_config(config)
    assert result == {
        'max_output_tokens': 100,
        'stop_sequences': ['END'],
        'seed': 7,
    }

  @pytest.mark.usefixtures('client_with_temperature_and_top_p')
  def test_sampling_parameters_the_client_declares_are_sent(self, caplog):
    """A knob the installed client declares reaches the API, unwarned."""
    config = types.GenerateContentConfig(
        temperature=0.7, top_p=0.9, top_k=40, max_output_tokens=100
    )

    with caplog.at_level(
        logging.WARNING, logger=interactions_utils.logger.name
    ):
      result = interactions_utils.build_generation_config(config)

    assert result == {
        'temperature': 0.7,
        'top_p': 0.9,
        'max_output_tokens': 100,
    }
    warnings = [
        r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING
    ]
    assert len(warnings) == 1
    assert 'top_k' in warnings[0]
    assert 'temperature' not in warnings[0]
    assert 'top_p' not in warnings[0]

  @pytest.mark.usefixtures('client_with_temperature_and_top_p')
  def test_zero_valued_sampling_parameters_are_sent(self):
    """A knob set to zero is a choice to send, not an unset one to skip."""
    config = types.GenerateContentConfig(temperature=0.0, top_p=0.0)

    result = interactions_utils.build_generation_config(config)

    assert result == {'temperature': 0.0, 'top_p': 0.0}

  @pytest.mark.usefixtures('client_without_sampling_fields')
  def test_partial_parameters(self):
    """Test building config with partial parameters."""
    config = types.GenerateContentConfig(
        temperature=0.5,
        max_output_tokens=50,
    )
    result = interactions_utils.build_generation_config(config)
    assert result == {'max_output_tokens': 50}

  def test_empty_config(self):
    """Test building config with no parameters."""
    config = types.GenerateContentConfig()
    result = interactions_utils.build_generation_config(config)
    assert result == {}

  @pytest.mark.parametrize(
      ('level', 'expected'),
      [
          (types.ThinkingLevel.HIGH, {'thinking_level': 'high'}),
          (types.ThinkingLevel.THINKING_LEVEL_UNSPECIFIED, {}),
      ],
  )
  def test_thinking_level(self, level, expected):
    """A thinking level is sent in lowercase; an unspecified one is not."""
    config = types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(thinking_level=level)
    )

    assert interactions_utils.build_generation_config(config) == expected

  def test_every_key_is_a_real_generation_config_field(self):
    """Against the installed client, exactly its declared keys are sent.

    Runs on the real google-genai rather than a stand-in, so it checks the
    split between sent and dropped knobs that this release actually produces.
    """
    config = types.GenerateContentConfig(
        temperature=0.7,
        top_p=0.9,
        top_k=40,
        max_output_tokens=100,
        stop_sequences=['END'],
        presence_penalty=0.5,
        frequency_penalty=0.3,
        seed=7,
        thinking_config=types.ThinkingConfig(
            thinking_level=types.ThinkingLevel.LOW
        ),
    )
    result = interactions_utils.build_generation_config(config)
    supported = set(typing.get_type_hints(interactions.GenerationConfigParam))
    sampling = {'temperature', 'top_p', 'top_k'}
    assert set(result) == {
        'max_output_tokens',
        'stop_sequences',
        'seed',
        'thinking_level',
    } | (sampling & supported)
    assert set(result) <= supported

  def test_dropped_parameters_are_the_ones_the_request_cannot_carry(self):
    """The parameters left out are exactly those with no request field."""
    dropped = set(interactions_utils._UNDECLARED_SAMPLING_PARAMS) | set(
        interactions_utils._UNSUPPORTED_SAMPLING_PARAMS
    )
    supported = set(typing.get_type_hints(interactions.GenerationConfigParam))
    assert dropped.isdisjoint(supported)

  @pytest.mark.usefixtures('client_without_sampling_fields')
  def test_undeclared_parameters_point_at_the_client(self, caplog):
    """A parameter the API applies but the client cannot send blames genai."""
    config = types.GenerateContentConfig(temperature=0.7, top_p=0.9, top_k=40)

    with caplog.at_level(
        logging.WARNING, logger=interactions_utils.logger.name
    ):
      interactions_utils.build_generation_config(config)

    warnings = [
        r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING
    ]
    assert len(warnings) == 1
    assert 'temperature' in warnings[0]
    assert 'top_p' in warnings[0]
    assert 'top_k' in warnings[0]
    assert 'google-genai' in warnings[0]
    assert 'use_interactions_api' not in warnings[0]

  def test_unsupported_parameters_point_at_the_api(self, caplog):
    """A parameter the API rejects tells the caller to unset it instead."""
    config = types.GenerateContentConfig(
        presence_penalty=0.5, frequency_penalty=0.3
    )

    with caplog.at_level(
        logging.WARNING, logger=interactions_utils.logger.name
    ):
      interactions_utils.build_generation_config(config)

    warnings = [
        r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING
    ]
    assert len(warnings) == 1
    assert 'presence_penalty' in warnings[0]
    assert 'frequency_penalty' in warnings[0]
    assert 'use_interactions_api' in warnings[0]

  @pytest.mark.usefixtures('client_without_sampling_fields')
  def test_the_two_causes_are_reported_separately(self, caplog):
    """Test that one cause is not folded into the other's remedy."""
    config = types.GenerateContentConfig(temperature=0.7, presence_penalty=0.5)

    with caplog.at_level(
        logging.WARNING, logger=interactions_utils.logger.name
    ):
      interactions_utils.build_generation_config(config)

    warnings = [
        r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING
    ]
    assert len(warnings) == 2
    client, api = sorted(warnings, key=lambda w: 'use_interactions_api' in w)
    assert 'temperature' in client and 'presence_penalty' not in client
    assert 'presence_penalty' in api and 'temperature' not in api

  @pytest.mark.usefixtures('client_without_sampling_fields')
  def test_dropped_parameters_are_logged_once(self, caplog):
    """Test that a parameter is reported once, not on every model turn."""
    config = types.GenerateContentConfig(temperature=0.7)

    with caplog.at_level(
        logging.WARNING, logger=interactions_utils.logger.name
    ):
      interactions_utils.build_generation_config(config)
      interactions_utils.build_generation_config(config)

    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1

  def test_supported_parameters_only_do_not_warn(self, caplog):
    """Test that a config the API can honor logs nothing."""
    config = types.GenerateContentConfig(
        max_output_tokens=100, stop_sequences=['END'], seed=7
    )

    with caplog.at_level(
        logging.WARNING, logger=interactions_utils.logger.name
    ):
      interactions_utils.build_generation_config(config)

    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


class TestExtractSystemInstruction:
  """Tests for extract_system_instruction."""

  def test_string_instruction(self):
    """Test extracting string system instruction."""
    config = types.GenerateContentConfig(
        system_instruction='You are a helpful assistant.'
    )
    result = interactions_utils.extract_system_instruction(config)
    assert result == 'You are a helpful assistant.'

  def test_content_instruction(self):
    """Test extracting Content system instruction."""
    config = types.GenerateContentConfig(
        system_instruction=types.Content(
            parts=[
                types.Part(text='Be helpful.'),
                types.Part(text='Be concise.'),
            ]
        )
    )
    result = interactions_utils.extract_system_instruction(config)
    assert result == 'Be helpful.\nBe concise.'

  def test_no_instruction(self):
    """Test extracting when no system instruction."""
    config = types.GenerateContentConfig()
    result = interactions_utils.extract_system_instruction(config)
    assert result is None


class TestLlmRequestPreviousInteractionId:
  """Tests for previous_interaction_id field in LlmRequest."""

  def test_previous_interaction_id_default_none(self):
    """Test that previous_interaction_id defaults to None."""
    request = LlmRequest(model='gemini-2.5-flash', contents=[])
    assert request.previous_interaction_id is None

  def test_previous_interaction_id_can_be_set(self):
    """Test that previous_interaction_id can be set."""
    request = LlmRequest(
        model='gemini-2.5-flash',
        contents=[],
        previous_interaction_id='interaction_abc',
    )
    assert request.previous_interaction_id == 'interaction_abc'


class TestLlmResponseInteractionId:
  """Tests for interaction_id field in LlmResponse."""

  def test_interaction_id_in_response(self):
    """Test that interaction_id is properly set in LlmResponse."""
    from google.adk.models.llm_response import LlmResponse

    response = LlmResponse(
        content=types.Content(role='model', parts=[types.Part(text='Hi')]),
        interaction_id='interaction_xyz',
    )
    assert response.interaction_id == 'interaction_xyz'

  def test_interaction_id_default_none(self):
    """Test that interaction_id defaults to None."""
    from google.adk.models.llm_response import LlmResponse

    response = LlmResponse(
        content=types.Content(role='model', parts=[types.Part(text='Hi')]),
    )
    assert response.interaction_id is None


class TestGetLatestUserContents:
  """Tests for _get_latest_user_contents."""

  def test_empty_contents(self):
    """Test with empty contents list."""
    result = interactions_utils._get_latest_user_contents([])
    assert result == []

  def test_single_user_message(self):
    """Test with a single user message."""
    contents = [
        types.Content(role='user', parts=[types.Part(text='Hello')]),
    ]
    result = interactions_utils._get_latest_user_contents(contents)
    assert len(result) == 1
    assert result[0].parts[0].text == 'Hello'

  def test_consecutive_user_messages(self):
    """Test with multiple consecutive user messages at the end."""
    contents = [
        types.Content(role='model', parts=[types.Part(text='Response')]),
        types.Content(role='user', parts=[types.Part(text='First')]),
        types.Content(role='user', parts=[types.Part(text='Second')]),
    ]
    result = interactions_utils._get_latest_user_contents(contents)
    assert len(result) == 2
    assert result[0].parts[0].text == 'First'
    assert result[1].parts[0].text == 'Second'

  def test_stops_at_model_message(self):
    """Test that it stops when encountering a model message."""
    contents = [
        types.Content(role='user', parts=[types.Part(text='First user')]),
        types.Content(role='model', parts=[types.Part(text='Model response')]),
        types.Content(role='user', parts=[types.Part(text='Second user')]),
    ]
    result = interactions_utils._get_latest_user_contents(contents)
    assert len(result) == 1
    assert result[0].parts[0].text == 'Second user'

  def test_all_model_messages(self):
    """Test with only model messages returns empty list."""
    contents = [
        types.Content(role='model', parts=[types.Part(text='Response 1')]),
        types.Content(role='model', parts=[types.Part(text='Response 2')]),
    ]
    result = interactions_utils._get_latest_user_contents(contents)
    assert result == []

  def test_full_conversation(self):
    """Test with a full conversation, returns only latest user turn."""
    contents = [
        types.Content(role='user', parts=[types.Part(text='Hi')]),
        types.Content(role='model', parts=[types.Part(text='Hello!')]),
        types.Content(role='user', parts=[types.Part(text='How are you?')]),
        types.Content(role='model', parts=[types.Part(text='I am fine.')]),
        types.Content(role='user', parts=[types.Part(text='Great')]),
        types.Content(role='user', parts=[types.Part(text='Tell me more')]),
    ]
    result = interactions_utils._get_latest_user_contents(contents)
    assert len(result) == 2
    assert result[0].parts[0].text == 'Great'
    assert result[1].parts[0].text == 'Tell me more'

  def test_signature_from_preceding_model_turn_is_carried_over(self):
    """A tool call's thought signature leads the returned contents.

    The signature sits on the model turn that requested the tool call, one
    step outside the trailing user window, but Gemini 3 rejects the request
    that carries the tool result unless the signature comes back with it.
    """
    contents = [
        types.Content(role='user', parts=[types.Part(text='Weather?')]),
        types.Content(
            role='model',
            parts=[
                types.Part(
                    function_call=types.FunctionCall(name='get_weather'),
                    thought_signature=b'sig-bytes',
                )
            ],
        ),
        types.Content(
            role='user',
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        name='get_weather', response={'temp': 20}
                    )
                )
            ],
        ),
    ]

    result = interactions_utils._get_latest_user_contents(contents)

    assert len(result) == 2
    assert result[0].role == 'model'
    assert result[0].parts[0].thought_signature == b'sig-bytes'
    assert result[1].role == 'user'

  def test_signature_free_parts_of_that_turn_are_left_behind(self):
    """Only the signature-bearing parts of the model turn come across.

    The rest of that turn is already server-side under
    previous_interaction_id, so re-sending it would duplicate it.
    """
    contents = [
        types.Content(
            role='model',
            parts=[
                types.Part(text='Let me check the forecast.'),
                types.Part(thought=True, thought_signature=b'sig-bytes'),
            ],
        ),
        types.Content(role='user', parts=[types.Part(text='Thanks')]),
    ]

    result = interactions_utils._get_latest_user_contents(contents)

    assert len(result[0].parts) == 1
    assert result[0].parts[0].thought_signature == b'sig-bytes'

  def test_signature_carried_across_several_trailing_user_messages(self):
    """The signature part stays ahead of every message in the user window."""
    contents = [
        types.Content(
            role='model',
            parts=[types.Part(thought=True, thought_signature=b'sig-bytes')],
        ),
        types.Content(role='user', parts=[types.Part(text='First')]),
        types.Content(role='user', parts=[types.Part(text='Second')]),
    ]

    result = interactions_utils._get_latest_user_contents(contents)

    assert [content.role for content in result] == ['model', 'user', 'user']
    assert result[0].parts[0].thought_signature == b'sig-bytes'

  def test_partless_preceding_model_turn_is_skipped(self):
    """A model turn with no parts contributes nothing and does not raise."""
    contents = [
        types.Content(role='model'),
        types.Content(role='user', parts=[types.Part(text='Hello')]),
    ]

    result = interactions_utils._get_latest_user_contents(contents)

    assert len(result) == 1
    assert result[0].parts[0].text == 'Hello'


class TestConvertInteractionEventToLlmResponse:
  """Tests for convert_interaction_event_to_llm_response."""

  def test_text_delta_event(self):
    """Test converting a text delta event."""
    event = StepDelta(
        event_type='step.delta',
        index=0,
        delta={'type': 'text', 'text': 'Hello world'},
    )
    state = interactions_utils._StreamState()
    result = interactions_utils.convert_interaction_event_to_llm_response(
        event, state, interaction_id='int_123'
    )

    assert result is not None
    assert result.partial
    assert result.content.parts[0].text == 'Hello world'
    assert result.interaction_id == 'int_123'
    assert len(state.parts) == 1

  def test_image_delta_with_data(self):
    """Test converting an image delta with inline data."""
    event = StepDelta(
        event_type='step.delta',
        index=0,
        delta={
            'type': 'image',
            'data': base64.b64encode(b'image_bytes').decode('utf-8'),
            'mime_type': 'image/png',
        },
    )
    state = interactions_utils._StreamState()
    result = interactions_utils.convert_interaction_event_to_llm_response(
        event, state, interaction_id='int_img'
    )

    assert result is not None
    assert result.partial
    assert result.content.parts[0].inline_data.data == b'image_bytes'
    assert len(state.parts) == 1

  def test_thought_summary_delta(self):
    """thought_summary delta becomes a thought part."""
    event = StepDelta(
        event_type='step.delta',
        index=0,
        delta={
            'type': 'thought_summary',
            'content': {'type': 'text', 'text': 'Let me think...'},
        },
    )
    state = interactions_utils._StreamState()
    result = interactions_utils.convert_interaction_event_to_llm_response(
        event, state, interaction_id='int_t'
    )
    assert result is not None
    assert result.partial is True
    part = result.content.parts[0]
    assert part.text == 'Let me think...'
    assert part.thought is True
    assert len(state.parts) == 1

  def test_thought_summary_delta_ignores_non_text_content(self):
    """A thought summary carrying non-text content emits nothing."""
    event = StepDelta(
        event_type='step.delta',
        index=0,
        delta={
            'type': 'thought_summary',
            'content': {
                'type': 'image',
                'data': 'aW1n',
                'mime_type': 'image/png',
            },
        },
    )
    state = interactions_utils._StreamState()
    result = interactions_utils.convert_interaction_event_to_llm_response(
        event, state, interaction_id='int_t'
    )
    assert result is None
    assert state.parts == []

  def test_thought_signature_delta_after_a_summary_gets_its_own_part(
      self,
  ) -> None:
    """The signature follows the summary on a text-free part of its own.

    A part that also carries text is re-encoded as a text step, which has no
    signature field, so a signature written onto the summary part would be
    dropped on the next request.
    """
    state = interactions_utils._StreamState()
    interactions_utils.convert_interaction_event_to_llm_response(
        StepDelta(
            event_type='step.delta',
            index=0,
            delta={
                'type': 'thought_summary',
                'content': {'type': 'text', 'text': 'reasoning'},
            },
        ),
        state,
        interaction_id='int_ts',
    )
    sig_b64 = base64.b64encode(b'sig-bytes').decode('utf-8')
    result = interactions_utils.convert_interaction_event_to_llm_response(
        StepDelta(
            event_type='step.delta',
            index=0,
            delta={'type': 'thought_signature', 'signature': sig_b64},
        ),
        state,
        interaction_id='int_ts',
    )

    assert result is None
    assert len(state.parts) == 2
    assert state.parts[0].text == 'reasoning'
    assert state.parts[0].thought_signature is None
    assert state.parts[1].thought is True
    assert state.parts[1].text is None
    assert state.parts[1].thought_signature == b'sig-bytes'

  def test_thought_signature_delta_alone_becomes_its_own_part(self):
    """A signature with no preceding thought summary still reaches the stream.

    The model routinely emits a signature without a summary, and dropping it
    would make the next request fail.
    """
    state = interactions_utils._StreamState()

    result = interactions_utils.convert_interaction_event_to_llm_response(
        StepDelta(
            event_type='step.delta',
            index=0,
            delta={
                'type': 'thought_signature',
                'signature': base64.b64encode(b'lone-sig').decode('utf-8'),
            },
        ),
        state,
        interaction_id='int_ts',
    )

    assert result is None
    assert len(state.parts) == 1
    assert state.parts[0].thought is True
    assert state.parts[0].thought_signature == b'lone-sig'

  def test_thought_signature_delta_does_not_attach_to_a_text_part(self):
    """A signature never lands on a text part, which cannot carry one."""
    state = interactions_utils._StreamState()
    interactions_utils.convert_interaction_event_to_llm_response(
        StepDelta(
            event_type='step.delta',
            index=0,
            delta={'type': 'text', 'text': 'The weather is sunny.'},
        ),
        state,
        interaction_id='int_ts',
    )

    interactions_utils.convert_interaction_event_to_llm_response(
        StepDelta(
            event_type='step.delta',
            index=0,
            delta={
                'type': 'thought_signature',
                'signature': base64.b64encode(b'sig-bytes').decode('utf-8'),
            },
        ),
        state,
        interaction_id='int_ts',
    )

    assert state.parts[0].text == 'The weather is sunny.'
    assert state.parts[0].thought_signature is None
    assert state.parts[1].thought_signature == b'sig-bytes'

  def test_thought_signature_delta_without_signature_adds_no_part(self):
    """An empty signature delta leaves the stream state untouched."""
    state = interactions_utils._StreamState()

    result = interactions_utils.convert_interaction_event_to_llm_response(
        StepDelta(
            event_type='step.delta',
            index=0,
            delta={'type': 'thought_signature', 'signature': ''},
        ),
        state,
        interaction_id='int_ts',
    )

    assert result is None
    assert state.parts == []

  def test_thought_signature_deltas_of_two_thought_steps_are_both_kept(
      self,
  ) -> None:
    """Each thought step keeps its own signature, in step order.

    The non-streaming conversion gives every thought step a part of its own,
    so a later step's signature must not overwrite an earlier one's.
    """
    state = interactions_utils._StreamState()
    events: list[InteractionSSEEvent] = [
        StepDelta(
            event_type='step.delta',
            index=0,
            delta={
                'type': 'thought_signature',
                'signature': base64.b64encode(b'first-sig').decode('utf-8'),
            },
        ),
        StepStart(
            event_type='step.start',
            index=1,
            step=FunctionCallStep(
                type='function_call',
                id='call_1',
                name='get_weather',
                arguments={},
            ),
        ),
        StepStop(event_type='step.stop', index=1),
        StepDelta(
            event_type='step.delta',
            index=2,
            delta={
                'type': 'thought_signature',
                'signature': base64.b64encode(b'second-sig').decode('utf-8'),
            },
        ),
        StepStart(
            event_type='step.start',
            index=3,
            step=FunctionCallStep(
                type='function_call',
                id='call_2',
                name='get_time',
                arguments={},
            ),
        ),
        StepStop(event_type='step.stop', index=3),
    ]
    for event in events:
      interactions_utils.convert_interaction_event_to_llm_response(
          event, state, interaction_id='int_ts'
      )

    assert [part.thought_signature for part in state.parts] == [
        b'first-sig',
        None,
        b'second-sig',
        None,
    ]

  def test_audio_delta_with_data(self):
    """audio delta becomes an inline_data part via the shared media handler."""
    event = StepDelta(
        event_type='step.delta',
        index=0,
        delta={
            'type': 'audio',
            'data': base64.b64encode(b'audio_bytes').decode('utf-8'),
            'mime_type': 'audio/wav',
        },
    )
    state = interactions_utils._StreamState()
    result = interactions_utils.convert_interaction_event_to_llm_response(
        event, state, interaction_id='int_a'
    )
    assert result is not None
    assert result.partial is True
    assert result.content.parts[0].inline_data.data == b'audio_bytes'
    assert result.content.parts[0].inline_data.mime_type == 'audio/wav'
    assert len(state.parts) == 1

  def test_code_execution_call_delta(self):
    """code_execution_call delta becomes an executable_code part."""
    event = StepDelta(
        event_type='step.delta',
        index=0,
        delta={
            'type': 'code_execution_call',
            'arguments': {'code': 'print(1)', 'language': 'python'},
        },
    )
    state = interactions_utils._StreamState()
    result = interactions_utils.convert_interaction_event_to_llm_response(
        event, state, interaction_id='int_c'
    )
    assert result is not None
    part = result.content.parts[0]
    assert part.executable_code.code == 'print(1)'
    assert part.executable_code.language == types.Language.PYTHON
    assert len(state.parts) == 1

  def test_code_execution_result_delta(self):
    """code_execution_result delta becomes a code_execution_result part."""
    event = StepDelta(
        event_type='step.delta',
        index=0,
        delta={
            'type': 'code_execution_result',
            'result': '1\n',
            'is_error': False,
        },
    )
    state = interactions_utils._StreamState()
    result = interactions_utils.convert_interaction_event_to_llm_response(
        event, state, interaction_id='int_cr'
    )
    assert result is not None
    part = result.content.parts[0]
    assert part.code_execution_result.output == '1\n'
    assert part.code_execution_result.outcome == types.Outcome.OUTCOME_OK
    assert len(state.parts) == 1

  def test_code_execution_result_error_delta(self):
    """code_execution_result with is_error maps to OUTCOME_FAILED."""
    event = StepDelta(
        event_type='step.delta',
        index=0,
        delta={
            'type': 'code_execution_result',
            'result': 'Traceback (most recent call last): ...',
            'is_error': True,
        },
    )
    state = interactions_utils._StreamState()
    result = interactions_utils.convert_interaction_event_to_llm_response(
        event, state, interaction_id='int_cr_err'
    )
    assert result is not None
    part = result.content.parts[0]
    assert (
        part.code_execution_result.output
        == 'Traceback (most recent call last): ...'
    )
    assert part.code_execution_result.outcome == types.Outcome.OUTCOME_FAILED
    assert len(state.parts) == 1

  def test_google_search_call_delta(self):
    """google_search_call delta emits partial grounding web_search_queries."""
    event = StepDelta(
        event_type='step.delta',
        index=0,
        delta={
            'type': 'google_search_call',
            'arguments': {'queries': ['rocky project hail mary']},
        },
    )
    state = interactions_utils._StreamState()
    result = interactions_utils.convert_interaction_event_to_llm_response(
        event, state, interaction_id='int_s'
    )
    assert result is not None
    assert result.partial is True
    assert result.content is None
    assert result.grounding_metadata.web_search_queries == [
        'rocky project hail mary'
    ]
    assert state.web_search_queries == ['rocky project hail mary']

  def test_google_search_result_delta(self):
    """google_search_result delta emits a partial search_entry_point."""
    event = StepDelta(
        event_type='step.delta',
        index=0,
        delta={
            'type': 'google_search_result',
            'result': [{'search_suggestions': '<div>suggestions</div>'}],
        },
    )
    state = interactions_utils._StreamState()
    result = interactions_utils.convert_interaction_event_to_llm_response(
        event, state, interaction_id='int_sr'
    )
    assert result is not None
    assert result.partial is True
    assert (
        result.grounding_metadata.search_entry_point.rendered_content
        == '<div>suggestions</div>'
    )
    assert state.search_entry_point is not None

  def test_text_annotation_delta(self):
    """url_citation annotations become grounding chunks + supports."""
    event = StepDelta(
        event_type='step.delta',
        index=0,
        delta={
            'type': 'text_annotation_delta',
            'annotations': [{
                'type': 'url_citation',
                'url': 'https://example.com',
                'title': 'Example',
                'start_index': 0,
                'end_index': 5,
            }],
        },
    )
    state = interactions_utils._StreamState()
    result = interactions_utils.convert_interaction_event_to_llm_response(
        event, state, interaction_id='int_an'
    )
    assert result is not None
    assert result.partial is True
    chunk = result.grounding_metadata.grounding_chunks[0]
    assert chunk.web.uri == 'https://example.com'
    assert chunk.web.title == 'Example'
    support = result.grounding_metadata.grounding_supports[0]
    assert support.grounding_chunk_indices == [0]
    assert support.segment.start_index == 0
    assert support.segment.end_index == 5
    assert len(state.grounding_chunks) == 1
    assert len(state.grounding_supports) == 1

  def test_text_annotation_delta_skips_non_url_citations(self):
    """Annotations that are not url_citations contribute no grounding."""
    event = StepDelta(
        event_type='step.delta',
        index=0,
        delta={
            'type': 'text_annotation_delta',
            'annotations': [
                {'type': 'file_citation', 'file_id': 'f1'},
                {'type': 'word_info', 'word': 'hello'},
            ],
        },
    )
    state = interactions_utils._StreamState()
    result = interactions_utils.convert_interaction_event_to_llm_response(
        event, state, interaction_id='int_an'
    )
    assert result is None
    assert state.grounding_chunks == []
    assert state.grounding_supports == []

  def test_function_result_delta(self):
    """function_result delta becomes a function_response part."""
    event = StepDelta(
        event_type='step.delta',
        index=0,
        delta={
            'type': 'function_result',
            'call_id': 'call_9',
            'name': 'get_temperature',
            'result': {'temp': 72},
        },
    )
    state = interactions_utils._StreamState()
    result = interactions_utils.convert_interaction_event_to_llm_response(
        event, state, interaction_id='int_fr'
    )
    assert result is not None
    part = result.content.parts[0]
    assert part.function_response.id == 'call_9'
    assert part.function_response.name == 'get_temperature'
    assert part.function_response.response == {'temp': 72}
    assert len(state.parts) == 1

  def test_function_result_delta_without_call_id_uses_step_start(self):
    """Call id and name come from the step start when the delta omits them."""
    state = interactions_utils._StreamState()
    conv = interactions_utils.convert_interaction_event_to_llm_response
    conv(
        StepStart(
            event_type='step.start',
            index=2,
            step=FunctionResultStep(
                type='function_result',
                call_id='call_7',
                name='get_temperature',
                result='',
            ),
        ),
        state,
        interaction_id='int_fr',
    )
    result = conv(
        StepDelta(
            event_type='step.delta',
            index=2,
            delta={
                'type': 'function_result',
                'result': {'temp': 72},
            },
        ),
        state,
        interaction_id='int_fr',
    )
    assert result is not None
    part = result.content.parts[0]
    assert part.function_response.id == 'call_7'
    assert part.function_response.name == 'get_temperature'
    assert part.function_response.response == {'temp': 72}

  def test_function_result_delta_name_overrides_step_start_name(self):
    """A name on the delta wins over the one from the step start."""
    state = interactions_utils._StreamState()
    conv = interactions_utils.convert_interaction_event_to_llm_response
    conv(
        StepStart(
            event_type='step.start',
            index=2,
            step=FunctionResultStep(
                type='function_result',
                call_id='call_7',
                name='stale_name',
                result='',
            ),
        ),
        state,
        interaction_id='int_fr',
    )
    result = conv(
        StepDelta(
            event_type='step.delta',
            index=2,
            delta={
                'type': 'function_result',
                'name': 'get_temperature',
                'result': {'temp': 72},
            },
        ),
        state,
        interaction_id='int_fr',
    )
    assert result is not None
    assert result.content.parts[0].function_response.name == 'get_temperature'

  def test_function_result_delta_without_any_call_id(self):
    """A delta with no call id anywhere yields an empty id, not an error."""
    event = StepDelta(
        event_type='step.delta',
        index=0,
        delta={
            'type': 'function_result',
            'name': 'get_temperature',
            'result': {'temp': 72},
        },
    )
    state = interactions_utils._StreamState()
    result = interactions_utils.convert_interaction_event_to_llm_response(
        event, state, interaction_id='int_fr'
    )
    assert result is not None
    assert result.content.parts[0].function_response.id == ''

  def test_function_result_delta_preserves_is_error(self):
    """A function_result delta with is_error=True preserves error status."""
    event = StepDelta(
        event_type='step.delta',
        index=0,
        delta={
            'type': 'function_result',
            'call_id': 'call_err_delta',
            'name': 'run_tool',
            'result': 'permission denied',
            'is_error': True,
        },
    )
    state = interactions_utils._StreamState()
    result = interactions_utils.convert_interaction_event_to_llm_response(
        event, state, interaction_id='int_fr'
    )
    assert result is not None
    part = result.content.parts[0]
    assert part.function_response.id == 'call_err_delta'
    assert part.function_response.response == {'error': 'permission denied'}
    roundtripped = interactions_utils._convert_part_to_interaction_content(part)
    assert roundtripped['is_error'] is True

  def test_function_result_delta_inherits_is_error_from_step_start(self):
    """When the delta omits is_error, it inherits is_error from step.start."""
    state = interactions_utils._StreamState()
    conv = interactions_utils.convert_interaction_event_to_llm_response
    conv(
        StepStart(
            event_type='step.start',
            index=2,
            step=FunctionResultStep(
                type='function_result',
                call_id='call_step_err',
                name='run_tool',
                result='',
                is_error=True,
            ),
        ),
        state,
        interaction_id='int_fr',
    )
    result = conv(
        StepDelta(
            event_type='step.delta',
            index=2,
            delta={
                'type': 'function_result',
                'result': {'code': 500},
            },
        ),
        state,
        interaction_id='int_fr',
    )
    assert result is not None
    part = result.content.parts[0]
    assert part.function_response.id == 'call_step_err'
    assert part.function_response.response == {'error': {'code': 500}}
    roundtripped = interactions_utils._convert_part_to_interaction_content(part)
    assert roundtripped['is_error'] is True

  def test_function_result_delta_explicit_false_overrides_step_start_is_error(
      self,
  ):
    """An explicit is_error=False on the delta overrides step.start."""
    state = interactions_utils._StreamState()
    conv = interactions_utils.convert_interaction_event_to_llm_response
    conv(
        StepStart(
            event_type='step.start',
            index=2,
            step=FunctionResultStep(
                type='function_result',
                call_id='call_override',
                name='run_tool',
                result='',
                is_error=True,
            ),
        ),
        state,
        interaction_id='int_fr',
    )
    result = conv(
        StepDelta(
            event_type='step.delta',
            index=2,
            delta={
                'type': 'function_result',
                'result': {'ok': True},
                'is_error': False,
            },
        ),
        state,
        interaction_id='int_fr',
    )
    assert result is not None
    part = result.content.parts[0]
    assert part.function_response.response == {'ok': True}
    roundtripped = interactions_utils._convert_part_to_interaction_content(part)
    assert roundtripped['is_error'] is False

  def test_grounding_accumulated_into_final_event(self):
    """Grounding from partial deltas is reattached to the final event."""
    state = interactions_utils._StreamState()
    conv = interactions_utils.convert_interaction_event_to_llm_response
    conv(
        StepDelta(
            event_type='step.delta',
            index=0,
            delta={
                'type': 'google_search_call',
                'arguments': {'queries': ['q1']},
            },
        ),
        state,
        interaction_id='int_f',
    )
    conv(
        StepDelta(
            event_type='step.delta',
            index=0,
            delta={
                'type': 'google_search_result',
                'result': [{'search_suggestions': '<div>s</div>'}],
            },
        ),
        state,
        interaction_id='int_f',
    )
    conv(
        StepDelta(
            event_type='step.delta',
            index=0,
            delta={'type': 'text', 'text': 'Mark Watney.'},
        ),
        state,
        interaction_id='int_f',
    )
    conv(
        StepDelta(
            event_type='step.delta',
            index=0,
            delta={
                'type': 'text_annotation_delta',
                'annotations': [{
                    'type': 'url_citation',
                    'url': 'https://e.com',
                    'title': 'E',
                    'start_index': 0,
                    'end_index': 4,
                }],
            },
        ),
        state,
        interaction_id='int_f',
    )
    final = conv(
        InteractionCompletedEvent(
            event_type='interaction.completed',
            interaction=InteractionSseEventInteraction(
                id='int_f', status='completed', steps=[]
            ),
        ),
        state,
        interaction_id='int_f',
    )
    assert final is not None
    assert final.partial is False
    assert final.turn_complete is True
    assert final.content.parts[0].text == 'Mark Watney.'
    gm = final.grounding_metadata
    assert gm.web_search_queries == ['q1']
    assert gm.search_entry_point.rendered_content == '<div>s</div>'
    assert gm.grounding_chunks[0].web.uri == 'https://e.com'
    assert gm.grounding_supports[0].grounding_chunk_indices == [0]

  def test_final_event_includes_usage_metadata(self):
    """The streaming final event carries usage_metadata from the interaction."""
    state = interactions_utils._StreamState()
    conv = interactions_utils.convert_interaction_event_to_llm_response
    conv(
        StepDelta(
            event_type='step.delta',
            index=0,
            delta={'type': 'text', 'text': 'Answer.'},
        ),
        state,
        interaction_id='int_u1',
    )
    final = conv(
        InteractionCompletedEvent(
            event_type='interaction.completed',
            interaction=InteractionSseEventInteraction(
                id='int_u1',
                status='completed',
                steps=[],
                usage=Usage(total_input_tokens=12, total_output_tokens=7),
            ),
        ),
        state,
        interaction_id='int_u1',
    )
    assert final is not None
    assert final.partial is False
    assert final.usage_metadata is not None
    assert final.usage_metadata.prompt_token_count == 12
    assert final.usage_metadata.candidates_token_count == 7
    assert final.usage_metadata.total_token_count == 19

  def test_final_event_uses_reported_total_token_count(self):
    """The final event reports the API total, not input + output."""
    state = interactions_utils._StreamState()
    conv = interactions_utils.convert_interaction_event_to_llm_response
    conv(
        StepDelta(
            event_type='step.delta',
            index=0,
            delta={'type': 'text', 'text': 'Answer.'},
        ),
        state,
        interaction_id='int_u3',
    )
    final = conv(
        InteractionCompletedEvent(
            event_type='interaction.completed',
            interaction=InteractionSseEventInteraction(
                id='int_u3',
                status='completed',
                steps=[],
                # Thought and tool-use tokens are billed but are not part of
                # input + output, so the sum (19) undercounts the real total.
                usage=Usage(
                    total_input_tokens=12,
                    total_output_tokens=7,
                    total_thought_tokens=8,
                    total_tool_use_tokens=3,
                    total_tokens=30,
                ),
            ),
        ),
        state,
        interaction_id='int_u3',
    )
    assert final is not None
    assert final.usage_metadata is not None
    assert final.usage_metadata.prompt_token_count == 12
    assert final.usage_metadata.candidates_token_count == 7
    assert final.usage_metadata.total_token_count == 30

  def test_final_event_falls_back_to_step_delta_usage(self):
    """No interaction.usage -> usage comes from step delta metadata."""
    state = interactions_utils._StreamState()
    conv = interactions_utils.convert_interaction_event_to_llm_response
    conv(
        StepDelta(
            event_type='step.delta',
            index=0,
            delta={'type': 'text', 'text': 'Answer.'},
            metadata=StepDeltaMetadata(
                total_usage=Usage(
                    total_input_tokens=5,
                    total_output_tokens=3,
                    total_cached_tokens=2,
                )
            ),
        ),
        state,
        interaction_id='int_u4',
    )
    final = conv(
        InteractionCompletedEvent(
            event_type='interaction.completed',
            interaction=InteractionSseEventInteraction(
                id='int_u4',
                status='completed',
                model='gemini-2.5-flash',
                steps=[],
            ),
        ),
        state,
        interaction_id='int_u4',
    )
    assert final is not None
    assert final.usage_metadata is not None
    assert final.usage_metadata.prompt_token_count == 5
    assert final.usage_metadata.candidates_token_count == 3
    assert final.usage_metadata.cached_content_token_count == 2
    assert final.usage_metadata.total_token_count == 8
    assert final.model_version == 'gemini-2.5-flash'

  def test_final_event_without_parts_falls_back_to_step_delta_usage(self):
    """No parts collected -> usage still comes from step delta metadata."""
    state = interactions_utils._StreamState()
    conv = interactions_utils.convert_interaction_event_to_llm_response
    conv(
        StepDelta(
            event_type='step.delta',
            index=0,
            delta={'type': 'text', 'text': ''},
            metadata=StepDeltaMetadata(
                total_usage=Usage(
                    total_input_tokens=5,
                    total_output_tokens=3,
                    total_cached_tokens=2,
                )
            ),
        ),
        state,
        interaction_id='int_u5',
    )
    assert not state.parts
    final = conv(
        InteractionCompletedEvent(
            event_type='interaction.completed',
            interaction=InteractionSseEventInteraction(
                id='int_u5',
                status='completed',
                model='gemini-2.5-flash',
                steps=[],
            ),
        ),
        state,
        interaction_id='int_u5',
    )
    assert final is not None
    assert final.usage_metadata is not None
    assert final.usage_metadata.prompt_token_count == 5
    assert final.usage_metadata.candidates_token_count == 3
    assert final.usage_metadata.cached_content_token_count == 2

  def test_final_event_without_usage_has_no_usage_metadata(self):
    """No interaction.usage -> final event has usage_metadata None."""
    state = interactions_utils._StreamState()
    conv = interactions_utils.convert_interaction_event_to_llm_response
    conv(
        StepDelta(
            event_type='step.delta',
            index=0,
            delta={'type': 'text', 'text': 'Answer.'},
        ),
        state,
        interaction_id='int_u2',
    )
    final = conv(
        InteractionCompletedEvent(
            event_type='interaction.completed',
            interaction=InteractionSseEventInteraction(
                id='int_u2', status='completed', steps=[]
            ),
        ),
        state,
        interaction_id='int_u2',
    )
    assert final is not None
    assert final.partial is False
    assert final.usage_metadata is None

  def test_final_event_merges_text_deltas_within_step_without_mutating_partials(
      self,
  ) -> None:
    """Text deltas of one step merge on completion; partials stay intact."""
    state = interactions_utils._StreamState()
    conv = interactions_utils.convert_interaction_event_to_llm_response
    partial_1 = conv(
        StepDelta(
            event_type='step.delta',
            index=0,
            delta={'type': 'text', 'text': 'Hello '},
        ),
        state,
        interaction_id='int_m1',
    )
    partial_2 = conv(
        StepDelta(
            event_type='step.delta',
            index=0,
            delta={'type': 'text', 'text': 'world.'},
        ),
        state,
        interaction_id='int_m1',
    )
    final = conv(
        InteractionCompletedEvent(
            event_type='interaction.completed',
            interaction=InteractionSseEventInteraction(
                id='int_m1', status='completed', steps=[]
            ),
        ),
        state,
        interaction_id='int_m1',
    )
    assert partial_1 is not None and partial_1.content is not None
    assert partial_1.content.parts is not None
    assert partial_2 is not None and partial_2.content is not None
    assert partial_2.content.parts is not None
    assert final is not None and final.content is not None
    assert final.content.parts is not None
    assert [p.text for p in final.content.parts] == ['Hello world.']
    assert final.content.parts[0].thought is None
    assert partial_1.content.parts[0].text == 'Hello '
    assert partial_2.content.parts[0].text == 'world.'

  def test_final_event_merges_thought_summary_deltas_and_preserves_signature(
      self,
  ) -> None:
    """Thought summary deltas in one step merge; the signature follows them."""
    state = interactions_utils._StreamState()
    conv = interactions_utils.convert_interaction_event_to_llm_response
    for chunk in ('Let me ', 'think.'):
      conv(
          StepDelta(
              event_type='step.delta',
              index=0,
              delta={
                  'type': 'thought_summary',
                  'content': {'type': 'text', 'text': chunk},
              },
          ),
          state,
          interaction_id='int_m2',
      )
    conv(
        StepDelta(
            event_type='step.delta',
            index=0,
            delta={
                'type': 'thought_signature',
                'signature': base64.b64encode(b'sig-bytes').decode('utf-8'),
            },
        ),
        state,
        interaction_id='int_m2',
    )
    for chunk in ('Sunny ', 'today.'):
      conv(
          StepDelta(
              event_type='step.delta',
              index=1,
              delta={'type': 'text', 'text': chunk},
          ),
          state,
          interaction_id='int_m2',
      )
    final = conv(
        InteractionCompletedEvent(
            event_type='interaction.completed',
            interaction=InteractionSseEventInteraction(
                id='int_m2', status='completed', steps=[]
            ),
        ),
        state,
        interaction_id='int_m2',
    )
    assert final is not None and final.content is not None
    parts = final.content.parts
    assert parts is not None and len(parts) == 3
    assert parts[0].text == 'Let me think.'
    assert parts[0].thought is True
    assert parts[0].thought_signature is None
    assert parts[1].text is None
    assert parts[1].thought is True
    assert parts[1].thought_signature == b'sig-bytes'
    assert parts[2].text == 'Sunny today.'
    assert parts[2].thought is None
    assert parts[2].thought_signature is None

  def test_final_event_keeps_text_deltas_from_different_steps_separate(
      self,
  ) -> None:
    """Text deltas from distinct steps are not merged across step boundaries."""
    state = interactions_utils._StreamState()
    conv = interactions_utils.convert_interaction_event_to_llm_response
    for index, chunks in ((0, ('First ', 'step.')), (1, ('Second ', 'step.'))):
      for chunk in chunks:
        conv(
            StepDelta(
                event_type='step.delta',
                index=index,
                delta={'type': 'text', 'text': chunk},
            ),
            state,
            interaction_id='int_m3',
        )
    final = conv(
        InteractionCompletedEvent(
            event_type='interaction.completed',
            interaction=InteractionSseEventInteraction(
                id='int_m3', status='completed', steps=[]
            ),
        ),
        state,
        interaction_id='int_m3',
    )
    assert final is not None and final.content is not None
    assert final.content.parts is not None
    assert [p.text for p in final.content.parts] == [
        'First step.',
        'Second step.',
    ]

  def test_final_event_keeps_thought_and_text_in_same_step_separate(
      self,
  ) -> None:
    """Thought and regular text deltas sharing a step index stay separate."""
    state = interactions_utils._StreamState()
    conv = interactions_utils.convert_interaction_event_to_llm_response
    for chunk in ('Plan ', 'first.'):
      conv(
          StepDelta(
              event_type='step.delta',
              index=0,
              delta={
                  'type': 'thought_summary',
                  'content': {'type': 'text', 'text': chunk},
              },
          ),
          state,
          interaction_id='int_m4',
      )
    for chunk in ('Answer ', 'next.'):
      conv(
          StepDelta(
              event_type='step.delta',
              index=0,
              delta={'type': 'text', 'text': chunk},
          ),
          state,
          interaction_id='int_m4',
      )
    final = conv(
        InteractionCompletedEvent(
            event_type='interaction.completed',
            interaction=InteractionSseEventInteraction(
                id='int_m4', status='completed', steps=[]
            ),
        ),
        state,
        interaction_id='int_m4',
    )
    assert final is not None and final.content is not None
    parts = final.content.parts
    assert parts is not None and len(parts) == 2
    assert parts[0].text == 'Plan first.'
    assert parts[0].thought is True
    assert parts[1].text == 'Answer next.'
    assert parts[1].thought is None

  def test_final_event_does_not_merge_two_signed_thought_parts_in_same_step(
      self,
  ) -> None:
    """Thought blocks split by signatures are never merged across them."""
    state = interactions_utils._StreamState()
    conv = interactions_utils.convert_interaction_event_to_llm_response
    for chunks, sig in (
        (('first ', 'thought'), b'sig-1'),
        (('second',), b'sig-2'),
    ):
      for text in chunks:
        conv(
            StepDelta(
                event_type='step.delta',
                index=0,
                delta={
                    'type': 'thought_summary',
                    'content': {'type': 'text', 'text': text},
                },
            ),
            state,
            interaction_id='int_m5',
        )
      conv(
          StepDelta(
              event_type='step.delta',
              index=0,
              delta={
                  'type': 'thought_signature',
                  'signature': base64.b64encode(sig).decode('utf-8'),
              },
          ),
          state,
          interaction_id='int_m5',
      )
    final = conv(
        InteractionCompletedEvent(
            event_type='interaction.completed',
            interaction=InteractionSseEventInteraction(
                id='int_m5', status='completed', steps=[]
            ),
        ),
        state,
        interaction_id='int_m5',
    )
    assert final is not None and final.content is not None
    parts = final.content.parts
    assert parts is not None and len(parts) == 4
    assert parts[0].text == 'first thought'
    assert parts[0].thought_signature is None
    assert parts[1].text is None
    assert parts[1].thought_signature == b'sig-1'
    assert parts[2].text == 'second'
    assert parts[2].thought_signature is None
    assert parts[3].text is None
    assert parts[3].thought_signature == b'sig-2'

  def test_final_event_keeps_non_text_and_unindexed_parts_as_boundaries(
      self,
  ) -> None:
    """Non-text parts and text parts without a step index split blocks."""
    state = interactions_utils._StreamState()
    conv = interactions_utils.convert_interaction_event_to_llm_response
    for chunk in ('Before ', 'code.'):
      conv(
          StepDelta(
              event_type='step.delta',
              index=0,
              delta={'type': 'text', 'text': chunk},
          ),
          state,
          interaction_id='int_m6',
      )
    conv(
        StepDelta(
            event_type='step.delta',
            index=0,
            delta={
                'type': 'code_execution_call',
                'arguments': {'code': 'print(1)', 'language': 'python'},
            },
        ),
        state,
        interaction_id='int_m6',
    )
    for chunk in ('After ', 'code.'):
      conv(
          StepDelta(
              event_type='step.delta',
              index=0,
              delta={'type': 'text', 'text': chunk},
          ),
          state,
          interaction_id='int_m6',
      )
    interactions_utils._handle_text(
        interactions.TextDelta(type='text', text='Unindexed 1'),
        state,
        'int_m6',
    )
    interactions_utils._handle_text(
        interactions.TextDelta(type='text', text='Unindexed 2'),
        state,
        'int_m6',
    )
    final = conv(
        InteractionCompletedEvent(
            event_type='interaction.completed',
            interaction=InteractionSseEventInteraction(
                id='int_m6', status='completed', steps=[]
            ),
        ),
        state,
        interaction_id='int_m6',
    )
    assert final is not None and final.content is not None
    parts = final.content.parts
    assert parts is not None and len(parts) == 5
    assert parts[0].text == 'Before code.'
    assert (
        parts[1].executable_code is not None
        and parts[1].executable_code.code == 'print(1)'
    )
    assert parts[2].text == 'After code.'
    assert parts[3].text == 'Unindexed 1'
    assert parts[4].text == 'Unindexed 2'

  def test_known_unhandled_delta_type_logs_debug_and_drops(self, caplog):
    """A known but unhandled delta type logs at debug and emits no event."""
    # 'url_context_call' is a recognized genai delta variant that ADK does not
    # handle yet, so it must fall through to the debug branch (not a warning).
    event = StepDelta(
        event_type='step.delta',
        index=0,
        delta={'type': 'url_context_call', 'arguments': {}},
    )
    state = interactions_utils._StreamState()
    with caplog.at_level(logging.DEBUG, logger=interactions_utils.logger.name):
      result = interactions_utils.convert_interaction_event_to_llm_response(
          event, state, interaction_id='int_u'
      )
    assert result is None
    assert not state.parts
    debug_records = [
        r
        for r in caplog.records
        if r.levelno == logging.DEBUG
        and 'unhandled step delta type' in r.message
    ]
    assert len(debug_records) == 1
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]

  def test_unrecognized_delta_logs_raw_warning_and_drops(self, caplog):
    """A truly-unrecognized delta logs a warning preserving its raw payload."""
    event = StepDelta(
        event_type='step.delta',
        index=0,
        delta=UnknownStepDeltaData(
            raw={'type': 'totally_made_up_xyz', 'foo': 'bar'}
        ),
    )
    state = interactions_utils._StreamState()
    with caplog.at_level(
        logging.WARNING, logger=interactions_utils.logger.name
    ):
      result = interactions_utils.convert_interaction_event_to_llm_response(
          event, state, interaction_id='int_u2'
      )
    assert result is None
    assert not state.parts
    warnings = [
        r
        for r in caplog.records
        if r.levelno == logging.WARNING
        and 'unrecognized step delta' in r.message
    ]
    assert len(warnings) == 1
    assert 'foo' in warnings[0].message
    # The full raw payload (not just delta.type='UNKNOWN') is preserved.
    assert warnings[0].args == {'type': 'totally_made_up_xyz', 'foo': 'bar'}

  def test_unknown_event_type_returns_none(self):
    """Test that unknown event types return None."""
    event = MagicMock()
    event.event_type = 'some_unknown_event'  # Unknown event type

    state = interactions_utils._StreamState()
    result = interactions_utils.convert_interaction_event_to_llm_response(
        event, state, interaction_id='int_other'
    )

    assert result is None
    assert not state.parts

  def test_completed_event_failed_partial_interaction(self):
    """A failed lifecycle event with a partial interaction does not crash."""
    event = InteractionCompletedEvent(
        event_type='interaction.completed',
        interaction=InteractionSseEventInteraction(
            id='int_failed',
            status='failed',
            steps=[],
        ),
    )
    result = interactions_utils.convert_interaction_event_to_llm_response(
        event,
        state=interactions_utils._StreamState(),
        interaction_id='int_failed',
    )
    assert result is not None
    assert result.error_code == 'UNKNOWN_ERROR'
    assert result.interaction_id == 'int_failed'

  @pytest.mark.parametrize(
      ('status', 'event_usage', 'expected_code', 'expected_input_tokens'),
      [
          ('failed', Usage(total_input_tokens=12), 'UNKNOWN_ERROR', 12),
          ('cancelled', Usage(total_input_tokens=12), 'CANCELLED', 12),
          (
              'budget_exceeded',
              Usage(total_input_tokens=12),
              'BUDGET_EXCEEDED',
              12,
          ),
          ('failed', None, 'UNKNOWN_ERROR', 5),
      ],
  )
  def test_status_update_unsuccessful_is_error(
      self, status, event_usage, expected_code, expected_input_tokens
  ):
    """An unsuccessful status update is an error carrying the best usage."""
    result = interactions_utils.convert_interaction_event_to_llm_response(
        InteractionStatusUpdate(
            event_type='interaction.status_update',
            interaction_id='int_failed',
            status=status,
            usage=event_usage,
        ),
        interactions_utils._StreamState(
            total_usage=Usage(total_input_tokens=5)
        ),
        interaction_id='int_failed',
    )
    assert result.error_code == expected_code
    assert result.turn_complete is True
    assert result.interaction_id == 'int_failed'
    assert result.usage_metadata.prompt_token_count == expected_input_tokens

  def test_completed_event_after_unsuccessful_status_update_returns_none(
      self,
  ):
    """A completed event after an error status update is not reported again."""
    state = interactions_utils._StreamState()
    first = interactions_utils.convert_interaction_event_to_llm_response(
        InteractionStatusUpdate(
            event_type='interaction.status_update',
            interaction_id='int_1',
            status='cancelled',
        ),
        state,
        interaction_id='int_1',
    )
    second = interactions_utils.convert_interaction_event_to_llm_response(
        InteractionCompletedEvent(
            event_type='interaction.completed',
            interaction=InteractionSseEventInteraction(
                id='int_1', status='cancelled', steps=[]
            ),
        ),
        state,
        interaction_id='int_1',
    )
    assert first.error_code == 'CANCELLED'
    assert second is None

  @pytest.mark.parametrize('status', ['in_progress', 'incomplete'])
  def test_status_update_not_an_error_returns_none(self, status):
    """A status update that is not an error yields no response."""
    result = interactions_utils.convert_interaction_event_to_llm_response(
        InteractionStatusUpdate(
            event_type='interaction.status_update',
            interaction_id='int_ok',
            status=status,
        ),
        interactions_utils._StreamState(),
        interaction_id='int_ok',
    )
    assert result is None

  @pytest.mark.parametrize(
      ('status', 'expected_code', 'expected_finish_reason'),
      [
          ('failed', 'UNKNOWN_ERROR', None),
          ('cancelled', 'CANCELLED', None),
          ('budget_exceeded', 'BUDGET_EXCEEDED', None),
          ('completed', None, types.FinishReason.STOP),
          ('incomplete', None, types.FinishReason.MAX_TOKENS),
          ('in_progress', None, None),
      ],
  )
  def test_completed_event_after_streamed_parts(
      self, status, expected_code, expected_finish_reason, caplog
  ):
    """Streamed parts are returned only when the interaction finished a turn."""
    state = interactions_utils._StreamState()
    for event in (
        StepDelta(
            event_type='step.delta',
            index=0,
            delta={'type': 'text', 'text': 'Partial answer'},
        ),
        StepStart(
            event_type='step.start',
            index=1,
            step=FunctionCallStep(
                type='function_call',
                id='call_1',
                name='get_weather',
                arguments={},
            ),
        ),
        StepDelta(
            event_type='step.delta',
            index=1,
            delta={'type': 'arguments_delta', 'arguments': '{"city": "Paris"}'},
        ),
        StepStop(event_type='step.stop', index=1),
    ):
      interactions_utils.convert_interaction_event_to_llm_response(
          event, state, interaction_id='int_1'
      )
    caplog.set_level(logging.WARNING, logger=interactions_utils.logger.name)
    result = interactions_utils.convert_interaction_event_to_llm_response(
        InteractionCompletedEvent(
            event_type='interaction.completed',
            interaction=InteractionSseEventInteraction(
                id='int_1',
                status=status,
                steps=[],
                usage=Usage(total_input_tokens=12, total_output_tokens=7),
            ),
        ),
        state,
        interaction_id='int_1',
    )
    assert result.error_code == expected_code
    assert result.finish_reason == expected_finish_reason
    assert result.interaction_id == 'int_1'
    assert result.usage_metadata.prompt_token_count == 12
    if expected_finish_reason is None:
      assert result.content is None
    else:
      assert result.content.parts[0].text == 'Partial answer'
      assert result.content.parts[1].function_call.name == 'get_weather'
    discarded = any(
        'discarded 2 streamed part(s)' in r.getMessage() for r in caplog.records
    )
    assert discarded == (status == 'in_progress')

  def test_completed_event_incomplete_after_only_thoughts_is_error(self):
    """A truncated stream with only a thought signature reports MAX_TOKENS."""
    state = interactions_utils._StreamState()
    interactions_utils.convert_interaction_event_to_llm_response(
        StepDelta(
            event_type='step.delta',
            index=0,
            delta={
                'type': 'thought_signature',
                'signature': base64.b64encode(b'sig-bytes').decode('utf-8'),
            },
        ),
        state,
        interaction_id='int_1',
    )
    result = interactions_utils.convert_interaction_event_to_llm_response(
        InteractionCompletedEvent(
            event_type='interaction.completed',
            interaction=InteractionSseEventInteraction(
                id='int_1', status='incomplete', steps=[]
            ),
        ),
        state,
        interaction_id='int_1',
    )
    assert result.error_code == types.FinishReason.MAX_TOKENS
    assert result.error_message
    assert result.finish_reason == types.FinishReason.MAX_TOKENS
    assert result.content.parts[0].thought is True

  def test_function_call_streaming_flow(self):
    """Test the complete streaming flow for function calls (Start, Delta, Stop)."""
    # 1. StepStart
    start_event = StepStart(
        event_type='step.start',
        index=0,
        step=FunctionCallStep(
            type='function_call',
            id='call_1',
            name='get_weather',
            arguments={},
        ),
    )
    state = interactions_utils._StreamState()
    result1 = interactions_utils.convert_interaction_event_to_llm_response(
        start_event, state, interaction_id='int_123'
    )

    assert result1 is not None
    assert result1.partial is True
    assert len(state.parts) == 1
    fc = state.parts[-1].function_call
    assert fc
    assert fc.name == 'get_weather'
    assert fc.id == 'call_1'
    assert fc.partial_args == []

    # 2. StepDelta
    delta_event1 = StepDelta(
        event_type='step.delta',
        index=0,
        delta={'type': 'arguments_delta', 'arguments': '{"city": '},
    )
    result2 = interactions_utils.convert_interaction_event_to_llm_response(
        delta_event1, state, interaction_id='int_123'
    )

    assert result2 is not None
    assert result2.partial is True
    assert (
        result2.content.parts[0].function_call.partial_args[0].string_value
        == '{"city": '
    )

    delta_event2 = StepDelta(
        event_type='step.delta',
        index=0,
        delta={'type': 'arguments_delta', 'arguments': '"Paris"}'},
    )
    result3 = interactions_utils.convert_interaction_event_to_llm_response(
        delta_event2, state, interaction_id='int_123'
    )

    assert result3 is not None
    assert len(state.parts[0].function_call.partial_args) == 2

    # 3. StepStop
    stop_event = StepStop(
        event_type='step.stop',
        index=0,
    )
    result4 = interactions_utils.convert_interaction_event_to_llm_response(
        stop_event, state, interaction_id='int_123'
    )

    assert result4 is None
    assert state.parts[0].function_call.args == {'city': 'Paris'}
    assert state.parts[0].function_call.partial_args is None

  def test_function_call_streaming_json_parse_error(self, caplog):
    """Test function call streaming returns an error response on JSON parse error."""
    # 1. StepStart
    start_event = StepStart(
        event_type='step.start',
        index=0,
        step=FunctionCallStep(
            type='function_call',
            id='call_err',
            name='bad_json_tool',
            arguments={},
        ),
    )
    state = interactions_utils._StreamState()
    interactions_utils.convert_interaction_event_to_llm_response(
        start_event, state, interaction_id='int_err'
    )

    # 2. StepDelta (invalid JSON)
    delta_event = StepDelta(
        event_type='step.delta',
        index=0,
        delta={'type': 'arguments_delta', 'arguments': '{"broken": "json'},
    )
    interactions_utils.convert_interaction_event_to_llm_response(
        delta_event, state, interaction_id='int_err'
    )

    # 3. StepStop
    stop_event = StepStop(
        event_type='step.stop',
        index=0,
    )
    result = interactions_utils.convert_interaction_event_to_llm_response(
        stop_event, state, interaction_id='int_err'
    )

    # Assert an error LlmResponse is returned
    assert result is not None
    assert result.error_code == 'JSON_PARSE_ERROR'
    assert result.error_message == 'Failed to parse function call arguments'
    assert result.turn_complete is True
    assert result.interaction_id == 'int_err'

    # The logging check can remain to ensure the raw exception is still logged.
    assert 'Failed to parse function call args' in caplog.text
    assert not state.parts
    assert not state.fc_parts_by_index

    completed = interactions_utils.convert_interaction_event_to_llm_response(
        InteractionCompletedEvent(
            event_type='interaction.completed',
            interaction=InteractionSseEventInteraction(
                id='int_err', status='completed', steps=[]
            ),
        ),
        state,
        interaction_id='int_err',
    )
    assert completed is None

  @pytest.mark.parametrize(
      'raw_args',
      ['[1, 2, 3]', '"text"', '42', 'true', 'null'],
  )
  def test_function_call_streaming_non_object_json_returns_parse_error(
      self, raw_args: str, caplog
  ):
    """Non-object JSON function-call arguments fail and are discarded."""
    state = interactions_utils._StreamState()
    conv = interactions_utils.convert_interaction_event_to_llm_response
    conv(
        StepStart(
            event_type='step.start',
            index=0,
            step=FunctionCallStep(
                type='function_call',
                id='call_err',
                name='bad_json_tool',
                arguments={},
            ),
        ),
        state,
        interaction_id='int_err',
    )
    conv(
        StepDelta(
            event_type='step.delta',
            index=0,
            delta={'type': 'arguments_delta', 'arguments': raw_args},
        ),
        state,
        interaction_id='int_err',
    )

    result = conv(
        StepStop(event_type='step.stop', index=0),
        state,
        interaction_id='int_err',
    )
    completed = conv(
        InteractionCompletedEvent(
            event_type='interaction.completed',
            interaction=InteractionSseEventInteraction(
                id='int_err', status='completed', steps=[]
            ),
        ),
        state,
        interaction_id='int_err',
    )

    assert result is not None
    assert result.error_code == 'JSON_PARSE_ERROR'
    assert result.error_message == 'Failed to parse function call arguments'
    assert result.turn_complete is True
    assert result.interaction_id == 'int_err'
    assert 'Failed to parse function call args' in caplog.text
    assert not state.parts
    assert not state.fc_parts_by_index
    assert completed is None

  def test_function_call_parse_error_suppresses_completed_fallback_steps(self):
    """Completion does not emit echoed steps after a function-call parse error."""
    state = interactions_utils._StreamState()
    conv = interactions_utils.convert_interaction_event_to_llm_response
    conv(
        StepStart(
            event_type='step.start',
            index=0,
            step=FunctionCallStep(
                type='function_call',
                id='call_err',
                name='bad_json_tool',
                arguments={},
            ),
        ),
        state,
        interaction_id='int_err',
    )
    conv(
        StepDelta(
            event_type='step.delta',
            index=0,
            delta={'type': 'arguments_delta', 'arguments': '{"broken": '},
        ),
        state,
        interaction_id='int_err',
    )
    error_resp = conv(
        StepStop(event_type='step.stop', index=0),
        state,
        interaction_id='int_err',
    )

    completed = conv(
        InteractionCompletedEvent(
            event_type='interaction.completed',
            interaction=InteractionSseEventInteraction(
                id='int_err',
                status='requires_action',
                steps=[
                    FunctionCallStep(
                        type='function_call',
                        id='call_err',
                        name='bad_json_tool',
                        arguments={},
                    )
                ],
            ),
        ),
        state,
        interaction_id='int_err',
    )

    assert error_resp is not None
    assert error_resp.error_code == 'JSON_PARSE_ERROR'
    assert completed is None

  def test_function_call_parse_error_suppresses_completed_with_prior_parts(
      self,
  ):
    """Completion returns None after a parse error even with prior valid parts."""
    state = interactions_utils._StreamState()
    conv = interactions_utils.convert_interaction_event_to_llm_response
    conv(
        StepDelta(
            event_type='step.delta',
            index=0,
            delta={'type': 'text', 'text': 'Checking.'},
        ),
        state,
        interaction_id='int_mix',
    )
    conv(
        StepStart(
            event_type='step.start',
            index=1,
            step=FunctionCallStep(
                type='function_call',
                id='call_ok',
                name='get_weather',
                arguments={},
            ),
        ),
        state,
        interaction_id='int_mix',
    )
    conv(
        StepDelta(
            event_type='step.delta',
            index=1,
            delta={'type': 'arguments_delta', 'arguments': '{"city": "Paris"}'},
        ),
        state,
        interaction_id='int_mix',
    )
    conv(
        StepStop(event_type='step.stop', index=1),
        state,
        interaction_id='int_mix',
    )
    conv(
        StepStart(
            event_type='step.start',
            index=2,
            step=FunctionCallStep(
                type='function_call',
                id='call_bad',
                name='bad_json_tool',
                arguments={},
            ),
        ),
        state,
        interaction_id='int_mix',
    )
    conv(
        StepDelta(
            event_type='step.delta',
            index=2,
            delta={'type': 'arguments_delta', 'arguments': '{"broken": '},
        ),
        state,
        interaction_id='int_mix',
    )

    error_resp = conv(
        StepStop(event_type='step.stop', index=2),
        state,
        interaction_id='int_mix',
    )
    completed = conv(
        InteractionCompletedEvent(
            event_type='interaction.completed',
            interaction=InteractionSseEventInteraction(
                id='int_mix', status='requires_action', steps=[]
            ),
        ),
        state,
        interaction_id='int_mix',
    )

    assert error_resp is not None
    assert error_resp.error_code == 'JSON_PARSE_ERROR'
    assert len(state.parts) == 2
    assert state.parts[0].text == 'Checking.'
    assert state.parts[1].function_call is not None
    assert state.parts[1].function_call.name == 'get_weather'
    assert completed is None

  def test_function_call_parse_error_suppresses_subsequent_stream_events(self):
    """Events arriving after JSON_PARSE_ERROR return None without mutating state."""
    state = interactions_utils._StreamState()
    conv = interactions_utils.convert_interaction_event_to_llm_response
    conv(
        StepStart(
            event_type='step.start',
            index=0,
            step=FunctionCallStep(
                type='function_call',
                id='call_err',
                name='bad_json_tool',
                arguments={},
            ),
        ),
        state,
        interaction_id='int_multi_err',
    )
    conv(
        StepDelta(
            event_type='step.delta',
            index=0,
            delta={'type': 'arguments_delta', 'arguments': '{"broken": '},
        ),
        state,
        interaction_id='int_multi_err',
    )
    error_resp = conv(
        StepStop(event_type='step.stop', index=0),
        state,
        interaction_id='int_multi_err',
    )

    trailing_events = [
        StepDelta(
            event_type='step.delta',
            index=0,
            delta={'type': 'arguments_delta', 'arguments': '}'},
        ),
        StepDelta(
            event_type='step.delta',
            index=1,
            delta={'type': 'text', 'text': 'trailing text'},
        ),
        StepStart(
            event_type='step.start',
            index=2,
            step=FunctionCallStep(
                type='function_call',
                id='call_next',
                name='follow_up_tool',
                arguments={},
            ),
        ),
        StepDelta(
            event_type='step.delta',
            index=2,
            delta={'type': 'arguments_delta', 'arguments': '{"also_broken": '},
        ),
        StepStop(event_type='step.stop', index=2),
        InteractionCompletedEvent(
            event_type='interaction.completed',
            interaction=InteractionSseEventInteraction(
                id='int_multi_err', status='completed', steps=[]
            ),
        ),
    ]
    trailing_results = [
        conv(event, state, interaction_id='int_multi_err')
        for event in trailing_events
    ]

    assert error_resp is not None
    assert error_resp.error_code == 'JSON_PARSE_ERROR'
    assert all(result is None for result in trailing_results)
    assert not state.parts
    assert not state.fc_parts_by_index

  async def test_generate_content_via_interactions_stream_drops_malformed_call(
      self,
  ):
    """Streaming entry point emits only JSON_PARSE_ERROR as the terminal event."""
    events = [
        StepStart(
            event_type='step.start',
            index=0,
            step=FunctionCallStep(
                type='function_call',
                id='call_err',
                name='bad_json_tool',
                arguments={},
            ),
        ),
        StepDelta(
            event_type='step.delta',
            index=0,
            delta={'type': 'arguments_delta', 'arguments': '{"broken": '},
        ),
        StepStop(event_type='step.stop', index=0),
        InteractionCompletedEvent(
            event_type='interaction.completed',
            interaction=InteractionSseEventInteraction(
                id='int_err', status='completed', steps=[]
            ),
        ),
    ]

    responses = await _drain(
        interactions_utils.generate_content_via_interactions(
            api_client=_FakeApiClient(events),
            llm_request=_build_llm_request(),
            stream=True,
        )
    )

    non_partial = [r for r in responses if not r.partial]
    assert len(non_partial) == 1
    assert non_partial[0].error_code == 'JSON_PARSE_ERROR'
    assert non_partial[0].content is None

  def test_interleaved_function_call_streaming_routes_by_index(self):
    """Interleaved function-call steps route deltas/stops by their index.

    Two calls start at indexes 0 and 1, then arguments for both arrive before
    either stops. Without index-based routing, both deltas would be appended to
    the most recently started call (index 1), so the first call ends up with no
    arguments while the second receives two concatenated JSON objects.
    """
    state = interactions_utils._StreamState()

    # Start two function calls at different indexes.
    for idx, (call_id, name) in enumerate(
        [('call_0', 'get_weather'), ('call_1', 'get_time')]
    ):
      interactions_utils.convert_interaction_event_to_llm_response(
          StepStart(
              event_type='step.start',
              index=idx,
              step=FunctionCallStep(
                  type='function_call', id=call_id, name=name, arguments={}
              ),
          ),
          state,
          interaction_id='int_multi',
      )

    # Interleave argument deltas: index 0 first, then index 1.
    interactions_utils.convert_interaction_event_to_llm_response(
        StepDelta(
            event_type='step.delta',
            index=0,
            delta={'type': 'arguments_delta', 'arguments': '{"city": "Paris"}'},
        ),
        state,
        interaction_id='int_multi',
    )
    interactions_utils.convert_interaction_event_to_llm_response(
        StepDelta(
            event_type='step.delta',
            index=1,
            delta={'type': 'arguments_delta', 'arguments': '{"zone": "UTC"}'},
        ),
        state,
        interaction_id='int_multi',
    )

    # Stop both steps.
    for idx in (0, 1):
      interactions_utils.convert_interaction_event_to_llm_response(
          StepStop(event_type='step.stop', index=idx),
          state,
          interaction_id='int_multi',
      )

    assert state.parts[0].function_call.name == 'get_weather'
    assert state.parts[0].function_call.args == {'city': 'Paris'}
    assert state.parts[1].function_call.name == 'get_time'
    assert state.parts[1].function_call.args == {'zone': 'UTC'}

  def test_step_stop_with_unmatched_index_does_not_finalize_active_function_call(
      self,
  ):
    """An event with an unmatched step index must not resolve to the last function call."""
    state = interactions_utils._StreamState()

    interactions_utils.convert_interaction_event_to_llm_response(
        StepStart(
            event_type='step.start',
            index=0,
            step=FunctionCallStep(
                type='function_call',
                id='call_0',
                name='get_weather',
                arguments={},
            ),
        ),
        state,
        interaction_id='int_multi',
    )

    interactions_utils.convert_interaction_event_to_llm_response(
        StepDelta(
            event_type='step.delta',
            index=0,
            delta={'type': 'arguments_delta', 'arguments': '{"city": '},
        ),
        state,
        interaction_id='int_multi',
    )

    # StepStop for an unrelated step (index 1). It must not finalize step 0's call.
    res = interactions_utils.convert_interaction_event_to_llm_response(
        StepStop(event_type='step.stop', index=1),
        state,
        interaction_id='int_multi',
    )
    assert res is None

    # Step 0 receives the rest of its arguments and stops cleanly.
    interactions_utils.convert_interaction_event_to_llm_response(
        StepDelta(
            event_type='step.delta',
            index=0,
            delta={'type': 'arguments_delta', 'arguments': '"Paris"}'},
        ),
        state,
        interaction_id='int_multi',
    )
    interactions_utils.convert_interaction_event_to_llm_response(
        StepStop(event_type='step.stop', index=0),
        state,
        interaction_id='int_multi',
    )

    assert state.parts[0].function_call.name == 'get_weather'
    assert state.parts[0].function_call.args == {'city': 'Paris'}

  def test_arguments_delta_with_unmatched_index_does_not_alter_active_function_call(
      self, caplog
  ):
    """An arguments delta with an unmatched step index must not resolve to an active function call."""
    state = interactions_utils._StreamState()

    interactions_utils.convert_interaction_event_to_llm_response(
        StepStart(
            event_type='step.start',
            index=0,
            step=FunctionCallStep(
                type='function_call',
                id='call_0',
                name='get_weather',
                arguments={},
            ),
        ),
        state,
        interaction_id='int_multi',
    )

    interactions_utils.convert_interaction_event_to_llm_response(
        StepDelta(
            event_type='step.delta',
            index=0,
            delta={'type': 'arguments_delta', 'arguments': '{"city": '},
        ),
        state,
        interaction_id='int_multi',
    )

    # ArgumentsDelta for an unrelated step (index 1). It must return None, log a
    # warning, and not be appended to step 0's call.
    with caplog.at_level(logging.WARNING):
      res = interactions_utils.convert_interaction_event_to_llm_response(
          StepDelta(
              event_type='step.delta',
              index=1,
              delta={'type': 'arguments_delta', 'arguments': '{"extra": 1}'},
          ),
          state,
          interaction_id='int_multi',
      )
    assert res is None
    assert (
        'Interactions streaming converter dropped an arguments delta: step'
        ' index 1 has no function-call part; skipping.'
        in caplog.text
    )

    # Step 0 receives the rest of its arguments and stops cleanly.
    interactions_utils.convert_interaction_event_to_llm_response(
        StepDelta(
            event_type='step.delta',
            index=0,
            delta={'type': 'arguments_delta', 'arguments': '"Paris"}'},
        ),
        state,
        interaction_id='int_multi',
    )
    interactions_utils.convert_interaction_event_to_llm_response(
        StepStop(event_type='step.stop', index=0),
        state,
        interaction_id='int_multi',
    )

    assert state.parts[0].function_call.name == 'get_weather'
    assert state.parts[0].function_call.args == {'city': 'Paris'}

  def test_arguments_delta_for_finalized_call_logs_warning(self, caplog):
    """An arguments delta arriving after StepStop must log a warning and return None."""
    state = interactions_utils._StreamState()

    interactions_utils.convert_interaction_event_to_llm_response(
        StepStart(
            event_type='step.start',
            index=0,
            step=FunctionCallStep(
                type='function_call',
                id='call_0',
                name='get_weather',
                arguments={},
            ),
        ),
        state,
        interaction_id='int_multi',
    )
    interactions_utils.convert_interaction_event_to_llm_response(
        StepDelta(
            event_type='step.delta',
            index=0,
            delta={'type': 'arguments_delta', 'arguments': '{"city": "Paris"}'},
        ),
        state,
        interaction_id='int_multi',
    )
    interactions_utils.convert_interaction_event_to_llm_response(
        StepStop(event_type='step.stop', index=0),
        state,
        interaction_id='int_multi',
    )
    assert state.parts[0].function_call.partial_args is None
    assert state.parts[0].function_call.args == {'city': 'Paris'}

    # A routine delta with None arguments should be a silent no-op.
    with caplog.at_level(logging.WARNING):
      res_none = interactions_utils.convert_interaction_event_to_llm_response(
          StepDelta(
              event_type='step.delta',
              index=0,
              delta={'type': 'arguments_delta', 'arguments': None},
          ),
          state,
          interaction_id='int_multi',
      )
    assert res_none is None
    assert 'was already finalized' not in caplog.text

    # A late arguments delta for the finalized call must warn and return None.
    with caplog.at_level(logging.WARNING):
      res_late = interactions_utils.convert_interaction_event_to_llm_response(
          StepDelta(
              event_type='step.delta',
              index=0,
              delta={'type': 'arguments_delta', 'arguments': '{"extra": 1}'},
          ),
          state,
          interaction_id='int_multi',
      )
    assert res_late is None
    assert (
        'Interactions streaming converter dropped an arguments delta: step'
        ' index 0 was already finalized; skipping.'
        in caplog.text
    )
    assert state.parts[0].function_call.args == {'city': 'Paris'}


class TestThoughtSignatureRoundTrip:
  """A tool-calling turn's thought signature reaches the request that follows.

  With thought summaries on, the summary streams ahead of the signature. Kept
  on the summary part, the signature is lost on the ``previous_interaction_id``
  path: the summary is echoed back as ``model_output`` text and the signature
  is dropped. A stateless Gemini 3 request carrying the tool result without
  the signature is rejected.
  """

  _SIGNATURE = base64.b64encode(b'sig-bytes').decode('utf-8')
  _SUMMARY = 'I should check the weather.'

  def _streamed_events(self) -> list[InteractionSSEEvent]:
    return [
        StepDelta(
            event_type='step.delta',
            index=0,
            delta={
                'type': 'thought_summary',
                'content': {'type': 'text', 'text': self._SUMMARY},
            },
        ),
        StepDelta(
            event_type='step.delta',
            index=0,
            delta={'type': 'thought_signature', 'signature': self._SIGNATURE},
        ),
        StepStart(
            event_type='step.start',
            index=1,
            step=FunctionCallStep(
                type='function_call',
                id='call_1',
                name='get_weather',
                arguments={},
            ),
        ),
        StepDelta(
            event_type='step.delta',
            index=1,
            delta={'type': 'arguments_delta', 'arguments': '{"city": "Tokyo"}'},
        ),
        StepStop(event_type='step.stop', index=1),
        InteractionCompletedEvent(
            event_type='interaction.completed',
            interaction=InteractionSseEventInteraction(
                id='int_1', status='requires_action', steps=[]
            ),
        ),
    ]

  def _streamed_turn(self) -> types.Content:
    state = interactions_utils._StreamState()
    responses = [
        interactions_utils.convert_interaction_event_to_llm_response(
            event, state, interaction_id='int_1'
        )
        for event in self._streamed_events()
    ]
    final_response = responses[-1]
    assert final_response is not None
    assert final_response.content is not None
    return final_response.content

  def _unary_turn(self) -> types.Content:
    now = datetime.now(timezone.utc).isoformat()
    interaction = Interaction(
        id='int_1',
        created=now,
        updated=now,
        status='requires_action',
        steps=[
            ThoughtStep(
                type='thought',
                signature=self._SIGNATURE,
                summary=[TextContent(type='text', text=self._SUMMARY)],
            ),
            FunctionCallStep(
                type='function_call',
                id='call_1',
                name='get_weather',
                arguments={'city': 'Tokyo'},
            ),
        ],
    )
    response = interactions_utils.convert_interaction_to_llm_response(
        interaction
    )
    assert response.content is not None
    return response.content

  @pytest.mark.parametrize('streamed', [True, False], ids=['streamed', 'unary'])
  def test_signature_is_sent_back_with_the_tool_result(
      self, streamed: bool
  ) -> None:
    """The follow-up request echoes the signature and not the summary."""
    model_turn = self._streamed_turn() if streamed else self._unary_turn()
    contents = [
        types.Content(role='user', parts=[types.Part(text='Weather?')]),
        model_turn,
        types.Content(
            role='user',
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id='call_1',
                        name='get_weather',
                        response={'weather': 'sunny'},
                    )
                )
            ],
        ),
    ]

    steps = interactions_utils._convert_contents_to_steps(
        interactions_utils._get_latest_user_contents(contents)
    )

    assert [step['type'] for step in steps] == ['thought', 'function_result']
    assert steps[0] == {'type': 'thought', 'signature': self._SIGNATURE}

  async def test_runner_sends_the_streamed_signature_back(self) -> None:
    """An agent streaming over the interactions API echoes the signature."""
    client = MagicMock(spec=Client)
    client.vertexai = False
    client.aio.interactions.create = AsyncMock(
        side_effect=[
            _MockAsyncIterator([*self._streamed_events()]),
            _MockAsyncIterator([
                StepDelta(
                    event_type='step.delta',
                    index=0,
                    delta={'type': 'text', 'text': 'It is sunny.'},
                ),
                InteractionCompletedEvent(
                    event_type='interaction.completed',
                    interaction=InteractionSseEventInteraction(
                        id='int_2', status='completed', steps=[]
                    ),
                ),
            ]),
        ]
    )

    def get_weather(city: str) -> dict[str, str]:
      """Returns the weather in a city."""
      del city
      return {'weather': 'sunny'}

    runner = InMemoryRunner(
        agent=LlmAgent(
            name='weather_agent',
            model=Gemini(
                model='gemini-3-flash-preview',
                use_interactions_api=True,
                client=client,
            ),
            tools=[get_weather],
        ),
        app_name='weather_app',
    )
    session = await runner.session_service.create_session(
        app_name='weather_app', user_id='user'
    )
    async for _ in runner.run_async(
        user_id='user',
        session_id=session.id,
        new_message=types.Content(
            role='user', parts=[types.Part(text='Weather in Tokyo?')]
        ),
        run_config=RunConfig(streaming_mode=StreamingMode.SSE),
    ):
      pass

    follow_up = client.aio.interactions.create.call_args_list[1].kwargs
    assert follow_up['previous_interaction_id'] == 'int_1'
    assert [step['type'] for step in follow_up['input']] == [
        'thought',
        'function_result',
    ]
    assert follow_up['input'][0] == {
        'type': 'thought',
        'signature': self._SIGNATURE,
    }


@pytest.mark.parametrize(
    ('streamed_events_factory', 'expected_ids'),
    [
        pytest.param(
            _build_lifecycle_streamed_events,
            ['interaction_123'],
            id='lifecycle-events',
        ),
        pytest.param(
            _build_complete_streamed_events,
            ['interaction_complete_123'],
            id='complete-event',
        ),
        pytest.param(
            _build_legacy_streamed_events,
            ['interaction_legacy_123'],
            id='legacy-event',
        ),
    ],
)
def test_generate_content_via_interactions_stream_extracts_interaction_id(
    streamed_events_factory: Callable[[FunctionCallStep], list[object]],
    expected_ids: list[str],
    fc_step: FunctionCallStep,
):
  """Streamed interaction IDs should be preserved across event variants."""
  streamed_events = streamed_events_factory(fc_step)

  assert (
      asyncio.run(_collect_function_call_interaction_ids(streamed_events))
      == expected_ids
  )


def _build_simple_text_stream() -> list[object]:
  """A minimal streamed interaction: created -> text delta -> completed."""
  now = datetime.now(timezone.utc).isoformat()
  created = InteractionCreatedEvent(
      event_type='interaction.created',
      interaction=InteractionSseEventInteraction(
          id='interaction_xyz',
          created=now,
          updated=now,
          status='requires_action',
          steps=[],
      ),
  )
  step_start = StepStart(
      event_type='step.start',
      index=0,
      step=ModelOutputStep(type='model_output'),
  )
  step_delta = StepDelta(
      event_type='step.delta',
      index=0,
      delta={'type': 'text', 'text': 'Sunny in Tokyo.'},
  )
  step_stop = StepStop(event_type='step.stop', index=0)
  completed = InteractionCompletedEvent(
      event_type='interaction.completed',
      interaction=InteractionSseEventInteraction(
          id='interaction_xyz',
          created=now,
          updated=now,
          status='completed',
          steps=[
              ModelOutputStep(
                  type='model_output',
                  content=[TextContent(type='text', text='Sunny in Tokyo.')],
              )
          ],
      ),
  )
  return [created, step_start, step_delta, step_stop, completed]


async def _collect_stream_responses(events: list[object]):
  api_client = _FakeApiClient(events)
  llm_request = _build_llm_request()
  responses = []
  async for resp in interactions_utils.generate_content_via_interactions(
      api_client, llm_request, stream=True
  ):
    responses.append(resp)
  return responses


async def test_generate_content_via_interactions_stream_characterization():
  """Streaming yields text responses carrying the interaction id."""
  responses = await _collect_stream_responses(_build_simple_text_stream())

  assert responses, 'expected at least one streamed LlmResponse'
  assert all(r.interaction_id == 'interaction_xyz' for r in responses)
  joined = ''.join(
      part.text
      for r in responses
      if r.content and r.content.parts
      for part in r.content.parts
      if part.text
  )
  assert 'Sunny in Tokyo.' in joined


def _build_non_streaming_interaction() -> Interaction:
  """A completed non-streaming Interaction with a single text output."""
  now = datetime.now(timezone.utc).isoformat()
  return Interaction(
      id='interaction_ns',
      status='completed',
      created=now,
      updated=now,
      steps=[
          ModelOutputStep(
              type='model_output',
              content=[TextContent(type='text', text='Sunny in Tokyo.')],
          )
      ],
  )


async def _drain(
    responses: AsyncGenerator[LlmResponse, None],
) -> list[LlmResponse]:
  """Collect all responses yielded by an async generator."""
  return [resp async for resp in responses]


async def test_create_interactions_streaming_forwards_kwargs_and_converts():
  """Streaming forwards create_kwargs verbatim (plus stream) and converts."""
  # Arrange.
  api_client = _FakeApiClient(_build_simple_text_stream())
  create_kwargs = {
      'model': 'gemini-2.5-flash',
      'input': [{
          'type': 'user_input',
          'content': [{'type': 'text', 'text': 'Weather in Tokyo?'}],
      }],
      'previous_interaction_id': None,
  }

  # Act.
  responses = await _drain(
      interactions_utils._create_interactions(
          api_client, create_kwargs=create_kwargs, stream=True
      )
  )

  # Assert: exactly one create() call forwarding kwargs plus the stream flag.
  assert len(api_client.create_calls) == 1
  assert api_client.create_calls[0] == {
      **create_kwargs,
      'stream': True,
      'extra_headers': None,
  }

  # Assert: the streamed events are converted into text responses.
  assert responses, 'expected at least one streamed LlmResponse'
  assert all(r.interaction_id == 'interaction_xyz' for r in responses)
  joined = ''.join(
      part.text
      for r in responses
      if r.content and r.content.parts
      for part in r.content.parts
      if part.text
  )
  assert 'Sunny in Tokyo.' in joined


async def test_create_interactions_non_streaming_forwards_kwargs_and_yields_single_response():
  """Non-streaming forwards kwargs verbatim and yields a single response."""
  # Arrange.
  interaction = _build_non_streaming_interaction()
  api_client = _FakeApiClient(interaction=interaction)
  create_kwargs = {
      'model': 'gemini-2.5-flash',
      'input': [{
          'type': 'user_input',
          'content': [{'type': 'text', 'text': 'Weather in Tokyo?'}],
      }],
      'previous_interaction_id': None,
  }

  # Act.
  responses = await _drain(
      interactions_utils._create_interactions(
          api_client, create_kwargs=create_kwargs, stream=False
      )
  )

  # Assert: exactly one create() call forwarding kwargs plus the stream flag.
  assert len(api_client.create_calls) == 1
  assert api_client.create_calls[0] == {
      **create_kwargs,
      'stream': False,
      'extra_headers': None,
  }

  # Assert: a single converted LlmResponse carrying the interaction output.
  assert len(responses) == 1
  assert responses[0].interaction_id == 'interaction_ns'
  assert responses[0].content.parts[0].text == 'Sunny in Tokyo.'


async def test_generate_content_via_interactions_non_streaming_yields_single_response():
  """The public function yields a single response on the non-streaming path."""
  # Arrange.
  api_client = _FakeApiClient(interaction=_build_non_streaming_interaction())

  # Act.
  responses = await _drain(
      interactions_utils.generate_content_via_interactions(
          api_client, _build_llm_request(), stream=False
      )
  )

  # Assert: a single end-to-end converted LlmResponse with the expected text.
  assert len(responses) == 1
  assert responses[0].interaction_id == 'interaction_ns'
  assert responses[0].content.parts[0].text == 'Sunny in Tokyo.'


@pytest.mark.parametrize('exclude_runtime_tag', [False, True])
async def test_generate_content_via_interactions_runtime_tag(
    monkeypatch, exclude_runtime_tag
):
  """exclude_runtime_tag reaches the headers sent to interactions.create."""
  monkeypatch.setenv('GOOGLE_CLOUD_AGENT_ENGINE_ID', 'engine-id')
  api_client = _FakeApiClient(interaction=_build_non_streaming_interaction())

  await _drain(
      interactions_utils.generate_content_via_interactions(
          api_client,
          _build_llm_request(),
          stream=False,
          exclude_runtime_tag=exclude_runtime_tag,
      )
  )

  headers = api_client.create_calls[0]['extra_headers']
  token = headers['user-agent'].split()[0]
  assert token.endswith('+remote_reasoning_engine') is not exclude_runtime_tag


class TestServiceTier:
  """Tests for forwarding a serving tier on the interactions create call.

  ``deferred`` queues the request to run on off-peak capacity rather than
  being turned away when capacity is tight. The API requires ``background``
  alongside it, and the queued request returns an id instead of a result.
  """

  async def test_no_tier_sends_neither_key(self):
    """An untiered request is unchanged: no tier, no background."""
    # Arrange.
    api_client = _FakeApiClient(interaction=_build_non_streaming_interaction())

    # Act.
    await _drain(
        interactions_utils.generate_content_via_interactions(
            api_client, _build_llm_request(), stream=False
        )
    )

    # Assert.
    assert len(api_client.create_calls) == 1
    assert 'service_tier' not in api_client.create_calls[0]
    assert 'background' not in api_client.create_calls[0]

  async def test_deferred_sends_tier_and_background(self):
    """``deferred`` is forwarded together with ``background=True``.

    ``store`` is deliberately left unset: it already defaults on for a
    background call, and sending ``store=False`` is rejected outright.
    """
    # Arrange.
    api_client = _FakeApiClient(interaction=_build_non_streaming_interaction())

    # Act.
    await _drain(
        interactions_utils.generate_content_via_interactions(
            api_client,
            _build_llm_request(),
            stream=False,
            service_tier='deferred',
        )
    )

    # Assert.
    assert len(api_client.create_calls) == 1
    call = api_client.create_calls[0]
    assert call['service_tier'] == 'deferred'
    assert call['background']
    assert 'store' not in call

  @pytest.mark.parametrize('tier', ['flex', 'standard', 'priority'])
  async def test_other_tiers_send_no_background(self, tier):
    """Only ``deferred`` implies a background call."""
    # Arrange.
    api_client = _FakeApiClient(interaction=_build_non_streaming_interaction())

    # Act.
    await _drain(
        interactions_utils.generate_content_via_interactions(
            api_client,
            _build_llm_request(),
            stream=False,
            service_tier=tier,
        )
    )

    # Assert.
    assert len(api_client.create_calls) == 1
    assert api_client.create_calls[0]['service_tier'] == tier
    assert 'background' not in api_client.create_calls[0]

  async def test_deferred_with_streaming_raises(self):
    """Deferred cannot stream: the create returns an id, not a result."""
    # Arrange.
    api_client = _FakeApiClient(_build_simple_text_stream())

    # Act / Assert.
    with pytest.raises(ValueError, match='cannot be used with streaming'):
      await _drain(
          interactions_utils.generate_content_via_interactions(
              api_client,
              _build_llm_request(),
              stream=True,
              service_tier='deferred',
          )
      )

    # Assert: rejected before reaching the API.
    assert not api_client.create_calls

  async def test_other_tiers_may_stream(self):
    """The streaming guard is specific to deferred."""
    # Arrange.
    api_client = _FakeApiClient(_build_simple_text_stream())

    # Act.
    await _drain(
        interactions_utils.generate_content_via_interactions(
            api_client,
            _build_llm_request(),
            stream=True,
            service_tier='flex',
        )
    )

    # Assert.
    assert len(api_client.create_calls) == 1
    assert api_client.create_calls[0]['service_tier'] == 'flex'


def _build_stream_with_environment() -> list[object]:
  """A streamed interaction whose completed event carries an environment id."""
  now = datetime.now(timezone.utc).isoformat()
  created = InteractionCreatedEvent(
      event_type='interaction.created',
      interaction=InteractionSseEventInteraction(
          id='interaction_env',
          created=now,
          updated=now,
          status='requires_action',
          steps=[],
      ),
  )
  step_start = StepStart(
      event_type='step.start',
      index=0,
      step=ModelOutputStep(type='model_output'),
  )
  step_delta = StepDelta(
      event_type='step.delta',
      index=0,
      delta={'type': 'text', 'text': 'hi'},
  )
  step_stop = StepStop(event_type='step.stop', index=0)
  completed = InteractionCompletedEvent(
      event_type='interaction.completed',
      interaction=InteractionSseEventInteraction(
          id='interaction_env',
          created=now,
          updated=now,
          status='completed',
          environment_id='env_xyz',
          steps=[
              ModelOutputStep(
                  type='model_output',
                  content=[TextContent(type='text', text='hi')],
              )
          ],
      ),
  )
  return [created, step_start, step_delta, step_stop, completed]


def test_create_interactions_surfaces_environment_id():
  api_client = _FakeApiClient(_build_stream_with_environment())

  async def _collect():
    out = []
    async for r in interactions_utils._create_interactions(
        api_client,
        create_kwargs={'agent': 'agents/a', 'input': []},
        stream=True,
    ):
      out.append(r)
    return out

  responses = asyncio.run(_collect())
  assert responses, 'expected streamed responses'
  # The env id arrives only on the completed event, so earlier partial
  # responses carry no environment id.
  assert responses[0].environment_id is None
  assert responses[-1].environment_id == 'env_xyz'


class _FakeNonStreamInteractions:
  """Fake interactions resource returning a full Interaction (non-streaming)."""

  def __init__(self, interaction: Interaction):
    self._interaction = interaction

  async def create(self, **_kwargs):
    return self._interaction


class _FakeNonStreamAio:
  """Namespace matching the expected api_client.aio shape (non-streaming)."""

  def __init__(self, interaction: Interaction):
    self.interactions = _FakeNonStreamInteractions(interaction)


class _FakeNonStreamApiClient:
  """Minimal fake API client whose create() returns a full Interaction."""

  def __init__(self, interaction: Interaction):
    self.aio = _FakeNonStreamAio(interaction)


def test_create_interactions_surfaces_environment_id_non_stream():
  interaction = Interaction(
      id='interaction_ns',
      status='completed',
      created=datetime.now(timezone.utc).isoformat(),
      updated=datetime.now(timezone.utc).isoformat(),
      environment_id='env_ns',
      steps=[
          ModelOutputStep(
              type='model_output',
              content=[TextContent(type='text', text='hi')],
          )
      ],
  )
  api_client = _FakeNonStreamApiClient(interaction)

  async def _collect():
    out = []
    async for r in interactions_utils._create_interactions(
        api_client,
        create_kwargs={'agent': 'agents/a', 'input': []},
        stream=False,
    ):
      out.append(r)
    return out

  responses = asyncio.run(_collect())
  assert len(responses) == 1
  assert responses[-1].environment_id == 'env_ns'


class TestBuildMcpServerParam:
  """Tests for _build_mcp_server_param."""

  def _server(self, **kwargs):
    from google.adk.tools._remote_mcp_server import RemoteMcpServer

    kwargs.setdefault('url', 'https://mcp.example.com/mcp')
    return RemoteMcpServer(**kwargs)

  def test_minimal_url_only(self):
    param = interactions_utils._build_mcp_server_param(self._server(), {})
    assert param == {
        'type': 'mcp_server',
        'url': 'https://mcp.example.com/mcp',
    }

  def test_with_name(self):
    param = interactions_utils._build_mcp_server_param(
        self._server(name='maps'), {}
    )
    assert param['name'] == 'maps'

  def test_with_headers(self):
    param = interactions_utils._build_mcp_server_param(
        self._server(), {'X-Goog-Api-Key': 'k'}
    )
    assert param['headers'] == {'X-Goog-Api-Key': 'k'}

  def test_with_allowed_tools(self):
    param = interactions_utils._build_mcp_server_param(
        self._server(allowed_tools=['search_places']), {}
    )
    assert param['allowed_tools'] == [{'tools': ['search_places']}]

  def test_omits_unset_fields(self):
    param = interactions_utils._build_mcp_server_param(self._server(), {})
    assert 'name' not in param
    assert 'headers' not in param
    assert 'allowed_tools' not in param


async def test_create_interactions_forwards_extra_headers_streaming():
  """extra_headers is forwarded to interactions.create on the streaming path."""
  api_client = _FakeApiClient(_build_simple_text_stream())
  create_kwargs = {
      'model': 'gemini-2.5-flash',
      'input': [],
      'previous_interaction_id': None,
  }

  await _drain(
      interactions_utils._create_interactions(
          api_client,
          create_kwargs=create_kwargs,
          stream=True,
          extra_headers={'x-custom': 'v'},
      )
  )

  assert api_client.create_calls[0]['extra_headers'] == {'x-custom': 'v'}


async def test_create_interactions_forwards_extra_headers_non_streaming():
  """extra_headers is forwarded to interactions.create on the non-stream path."""
  api_client = _FakeApiClient(interaction=_build_non_streaming_interaction())
  create_kwargs = {
      'model': 'gemini-2.5-flash',
      'input': [],
      'previous_interaction_id': None,
  }

  await _drain(
      interactions_utils._create_interactions(
          api_client,
          create_kwargs=create_kwargs,
          stream=False,
          extra_headers={'x-custom': 'v'},
      )
  )

  assert api_client.create_calls[0]['extra_headers'] == {'x-custom': 'v'}


async def test_generate_content_via_interactions_forwards_request_headers():
  """User headers on the request reach interactions.create as extra_headers."""
  api_client = _FakeApiClient(_build_simple_text_stream())
  llm_request = _build_llm_request()
  llm_request.config.http_options = types.HttpOptions(headers={'x-custom': 'v'})

  await _drain(
      interactions_utils.generate_content_via_interactions(
          api_client, llm_request, stream=True
      )
  )

  extra_headers = api_client.create_calls[0]['extra_headers']
  assert extra_headers['x-custom'] == 'v'
  assert 'google-adk/' in extra_headers['x-goog-api-client']


async def test_generate_content_via_interactions_sends_tracking_headers_without_config_headers():
  """With no request headers, tracking headers are still forwarded."""
  from google.adk.utils._google_client_headers import get_tracking_headers

  api_client = _FakeApiClient(_build_simple_text_stream())

  await _drain(
      interactions_utils.generate_content_via_interactions(
          api_client, _build_llm_request(), stream=True
      )
  )

  assert api_client.create_calls[0]['extra_headers'] == get_tracking_headers()


@pytest.mark.parametrize('stream', [True, False])
async def test_generate_content_via_interactions_default_dev_client_uses_v1beta(
    stream: bool,
    recorded_sleeps: list[float],
):
  """Default Developer API clients pass api_version='v1beta' on create and poll."""
  del recorded_sleeps
  if stream:
    api_client = _FakeApiClient(_build_simple_text_stream())
  else:
    queued = _interaction_with_status('in_progress', interaction_id='int_q')
    done = _interaction_with_status(
        'completed', interaction_id='int_q', text='ready'
    )
    api_client = _FakeApiClient(interaction=queued, poll_results=[done])
  api_client.vertexai = False
  api_client.is_default_api_version = True

  await _drain(
      interactions_utils.generate_content_via_interactions(
          api_client, _build_llm_request(), stream=stream
      )
  )

  assert api_client.create_calls[0]['api_version'] == 'v1beta'
  if not stream:
    assert api_client.get_calls[0]['api_version'] == 'v1beta'


@pytest.mark.parametrize(
    ('vertexai', 'is_default', 'request_api_version', 'expected_api_version'),
    [
        (False, False, None, None),
        (False, False, 'v1alpha', None),
        (True, True, None, None),
        (True, True, 'v1beta1', None),
        (False, True, 'v1', 'v1'),
        (False, True, 'v1alpha', 'v1alpha'),
    ],
)
async def test_generate_content_via_interactions_api_version_precedence(
    vertexai: bool,
    is_default: bool,
    request_api_version: str | None,
    expected_api_version: str | None,
):
  """Developer API forwards explicit versions; Vertex and non-default clients omit api_version."""
  api_client = _FakeApiClient(_build_simple_text_stream())
  api_client.vertexai = vertexai
  api_client.is_default_api_version = is_default
  llm_request = _build_llm_request()
  if request_api_version is not None:
    llm_request.config.http_options = types.HttpOptions(
        api_version=request_api_version
    )

  await _drain(
      interactions_utils.generate_content_via_interactions(
          api_client, llm_request, stream=True
      )
  )

  if expected_api_version is None:
    assert 'api_version' not in api_client.create_calls[0]
  else:
    assert api_client.create_calls[0]['api_version'] == expected_api_version


class TestBuildInteractionsRequestLog:
  """Tests for build_interactions_request_log."""

  def test_echoes_call_parameters_and_marks_absent_sections(self):
    """With nothing configured every optional section says so explicitly."""
    log = interactions_utils.build_interactions_request_log(
        model='gemini-2.5-flash',
        input_steps=[],
        system_instruction=None,
        tools=None,
        generation_config=None,
        previous_interaction_id='interaction_prev',
        stream=True,
    )

    assert 'Model: gemini-2.5-flash' in log
    assert 'Stream: True' in log
    assert 'Previous Interaction ID: interaction_prev' in log
    assert 'System Instruction:\n(none)' in log
    assert 'Input Steps:\n(none)' in log
    assert 'Tools:\n(none)' in log

  def test_renders_system_instruction_and_generation_config(self):
    """Both are echoed verbatim so a log line reproduces the call."""
    log = interactions_utils.build_interactions_request_log(
        model='gemini-2.5-flash',
        input_steps=[],
        system_instruction='You are helpful.',
        tools=None,
        generation_config={'temperature': 0.5},
        previous_interaction_id=None,
        stream=False,
    )

    assert 'System Instruction:\nYou are helpful.' in log
    assert json.dumps({'temperature': 0.5}) in log

  def test_short_text_content_is_logged_verbatim(self):
    """Text under the cap must not be altered."""
    steps = interactions_utils._convert_contents_to_steps(
        [types.Content(role='user', parts=[types.Part(text='Hi there')])]
    )

    log = interactions_utils.build_interactions_request_log(
        model='m',
        input_steps=steps,
        system_instruction=None,
        tools=None,
        generation_config=None,
        previous_interaction_id=None,
        stream=False,
    )

    assert 'text: "Hi there"' in log

  def test_long_text_content_is_truncated_to_200_chars(self):
    """A large prompt must not be dumped into the log in full."""
    long_text = 'x' * 500
    steps = interactions_utils._convert_contents_to_steps(
        [types.Content(role='user', parts=[types.Part(text=long_text)])]
    )

    log = interactions_utils.build_interactions_request_log(
        model='m',
        input_steps=steps,
        system_instruction=None,
        tools=None,
        generation_config=None,
        previous_interaction_id=None,
        stream=False,
    )

    assert 'text: "' + 'x' * 200 + '..."' in log
    assert 'x' * 201 not in log

  def test_function_tools_are_logged_with_name_params_and_description(self):
    """A tool line has to identify the tool and its parameter schema."""
    tools = [{
        'type': 'function',
        'name': 'get_weather',
        'description': 'Looks up the weather.',
        'parameters': {'type': 'object'},
    }]

    log = interactions_utils.build_interactions_request_log(
        model='m',
        input_steps=[],
        system_instruction=None,
        tools=tools,
        generation_config=None,
        previous_interaction_id=None,
        stream=False,
    )

    assert 'get_weather({"type": "object"}): Looks up the weather.' in log

  def test_non_function_tools_are_logged_by_type(self):
    """Built-in tools have no name/params, so the type is the whole line."""
    log = interactions_utils.build_interactions_request_log(
        model='m',
        input_steps=[],
        system_instruction=None,
        tools=[{'type': 'google_search'}],
        generation_config=None,
        previous_interaction_id=None,
        stream=False,
    )

    assert 'Tools:\n  google_search\n' in log


class TestBuildInteractionsResponseLog:
  """Tests for build_interactions_response_log."""

  def test_reports_id_status_and_token_usage(self):
    """These three identify the interaction and what it cost."""
    interaction = Interaction(
        id='interaction_1',
        status='completed',
        usage=Usage(total_input_tokens=11, total_output_tokens=7),
    )

    log = interactions_utils.build_interactions_response_log(interaction)

    assert 'Interaction ID: interaction_1' in log
    assert 'Status: completed' in log
    assert 'Usage:\ninput_tokens: 11, output_tokens: 7' in log

  def test_missing_usage_and_steps_are_reported_as_none(self):
    """An empty response still has to produce a readable log."""
    interaction = Interaction(id='interaction_1', status='queued')

    log = interactions_utils.build_interactions_response_log(interaction)

    assert 'Outputs:\n(none)' in log
    assert 'Usage:\n(none)' in log
    assert 'Error:\n(none)' in log

  def test_function_call_step_logs_name_and_arguments(self):
    """A tool call is the part of a response a reader most needs to see."""
    interaction = Interaction(
        id='interaction_1',
        status='requires_action',
        steps=[
            FunctionCallStep(
                type='function_call',
                id='call_1',
                name='get_weather',
                arguments={'city': 'London'},
            )
        ],
    )

    log = interactions_utils.build_interactions_response_log(interaction)

    assert '  function_call: get_weather({"city": "London"})' in log

  def test_model_output_step_logs_text(self):
    """Final answer text is nested in a model_output step."""
    interaction = Interaction(
        id='interaction_1',
        status='completed',
        steps=[
            ModelOutputStep(
                type='model_output',
                content=[TextContent(type='text', text='A short reply.')],
            )
        ],
    )

    log = interactions_utils.build_interactions_response_log(interaction)

    assert 'text: "A short reply."' in log
    assert 'model_output: ...' not in log

  def test_model_output_step_logs_multiple_text_parts_in_order(self):
    interaction = Interaction(
        id='interaction_1',
        status='completed',
        steps=[
            ModelOutputStep(
                type='model_output',
                content=[
                    TextContent(type='text', text='First part.'),
                    TextContent(type='text', text='Second part.'),
                ],
            )
        ],
    )

    log = interactions_utils.build_interactions_response_log(interaction)

    assert log.index('First part.') < log.index('Second part.')

  def test_model_output_step_truncates_long_text(self):
    interaction = Interaction(
        id='interaction_1',
        status='completed',
        steps=[
            ModelOutputStep(
                type='model_output',
                content=[TextContent(type='text', text='x' * 400)],
            )
        ],
    )

    log = interactions_utils.build_interactions_response_log(interaction)

    limit = interactions_utils._MAX_LOGGED_TEXT_CHARS
    assert 'text: "' + 'x' * limit + '..."' in log
    assert 'x' * (limit + 1) not in log

  def test_model_output_step_logs_non_text_content_by_type(self):
    interaction = Interaction(
        id='interaction_1',
        status='completed',
        steps=[
            ModelOutputStep(
                type='model_output',
                content=[
                    ImageContent(
                        type='image', data='aGk=', mime_type='image/png'
                    )
                ],
            )
        ],
    )

    log = interactions_utils.build_interactions_response_log(interaction)

    assert '  image: ...' in log

  @pytest.mark.parametrize(
      ('errors', 'expected_error_section'),
      [
          pytest.param(
              [
                  interactions.Error(
                      code='RESOURCE_EXHAUSTED',
                      message='Quota exceeded for model',
                  )
              ],
              'Error:\nRESOURCE_EXHAUSTED: Quota exceeded for model\n',
              id='single_error',
          ),
          pytest.param(
              [
                  interactions.Error(
                      code='INVALID_ARGUMENT', message='Bad field'
                  ),
                  interactions.Error(),
              ],
              'Error:\nINVALID_ARGUMENT: Bad field\nunknown: unknown\n',
              id='multiple_and_unset_error_fields',
          ),
      ],
  )
  def test_failed_interaction_logs_errors(
      self,
      errors: list[interactions.Error],
      expected_error_section: str,
  ) -> None:
    """Recorded interaction errors are rendered in the Error log section."""
    interaction = Interaction(
        id='interaction_failed',
        status='failed',
        errors=errors,
    )

    log = interactions_utils.build_interactions_response_log(interaction)

    assert expected_error_section in log


class TestBuildInteractionsEventLog:
  """Tests for build_interactions_event_log."""

  def test_text_delta_event_reports_type_and_text(self):
    """Streaming text deltas are logged with their chunk contents."""
    event = StepDelta(index=0, delta=interactions.TextDelta(text='Sunny'))

    assert (
        interactions_utils.build_interactions_event_log(event)
        == 'Interactions SSE Event: step.delta [text: "Sunny"]'
    )

  def test_text_delta_event_truncates_long_text_to_100_chars(self):
    """A single delta must not be able to flood the debug log."""
    event = StepDelta(index=0, delta=interactions.TextDelta(text='y' * 400))

    log = interactions_utils.build_interactions_event_log(event)

    assert log == (
        'Interactions SSE Event: step.delta [text: "' + 'y' * 100 + '..."]'
    )

  def test_non_delta_event_reports_only_its_type(self):
    """Lifecycle events carry no delta, so the details section is empty."""
    event = StepStart(
        index=0,
        step=ModelOutputStep(
            type='model_output',
            content=[TextContent(type='text', text='Sunny')],
        ),
    )

    assert (
        interactions_utils.build_interactions_event_log(event)
        == 'Interactions SSE Event: step.start []'
    )

  @pytest.mark.parametrize('status', ['completed', 'requires_action'])
  def test_completed_event_reports_interaction_status(self, status):
    """The completed event carries its status on the nested interaction."""
    now = datetime.now(timezone.utc).isoformat()
    event = InteractionCompletedEvent(
        event_type='interaction.completed',
        interaction=InteractionSseEventInteraction(
            id='interaction_123', created=now, updated=now, status=status
        ),
    )

    assert (
        interactions_utils.build_interactions_event_log(event)
        == f'Interactions SSE Event: interaction.completed [status: {status}]'
    )

  def test_status_update_event_reports_status(self):
    event = InteractionStatusUpdate(
        event_type='interaction.status_update',
        interaction_id='interaction_123',
        status='in_progress',
    )

    assert (
        interactions_utils.build_interactions_event_log(event)
        == 'Interactions SSE Event: interaction.status_update [status:'
        ' in_progress]'
    )

  def test_error_event_reports_code_and_message(self):
    """The error event nests its code and message under ``error``."""
    event = ErrorEvent(
        event_type='error',
        error={
            'code': 'gateway_timeout',
            'message': 'Deadline expired before operation could complete.',
        },
    )

    assert interactions_utils.build_interactions_event_log(event) == (
        'Interactions SSE Event: error [error: gateway_timeout - Deadline'
        ' expired before operation could complete.]'
    )

  @pytest.mark.parametrize(
      'event',
      [
          ErrorEvent(event_type='error'),
          MagicMock(
              event_type='interaction.error',
              id=None,
              error=None,
              code=None,
              message=None,
          ),
      ],
  )
  def test_error_event_without_details_reports_unknown(self, event):
    assert interactions_utils.build_interactions_event_log(event) == (
        f'Interactions SSE Event: {event.event_type} [error: unknown - unknown]'
    )


def _interaction_with_status(
    status: str, *, interaction_id: str = 'interaction_pending', text: str = ''
) -> Interaction:
  """Build an Interaction carrying ``status`` and optional output text."""
  now = datetime.now(timezone.utc).isoformat()
  steps = None
  if text:
    steps = [
        ModelOutputStep(
            type='model_output',
            content=[TextContent(type='text', text=text)],
        )
    ]
  return Interaction(
      id=interaction_id,
      status=status,
      created=now,
      updated=now,
      steps=steps,
  )


@pytest.fixture(name='recorded_sleeps')
def _recorded_sleeps(monkeypatch) -> list[float]:
  """Replace the inter-poll sleep with a recorder.

  The backoff runs to 30s per poll, so tests must never sleep for real. The
  returned list receives each requested delay in order.
  """
  delays: list[float] = []

  async def _fake_sleep(delay):
    delays.append(delay)

  monkeypatch.setattr(interactions_utils.asyncio, 'sleep', _fake_sleep)
  return delays


class TestWaitForInteraction:
  """Tests for polling a pending interaction to a final status.

  ``interactions.create`` returns once the work is accepted, not once it is
  done, so a deferred request comes back pending with no output.
  ``_wait_for_interaction`` re-reads it until the API reports a final status.
  """

  async def test_polls_until_final_status(self, recorded_sleeps):
    """Keeps re-reading while pending and returns the first final read."""
    # Arrange: two more pending reads, then the answer.
    del recorded_sleeps
    api_client = _FakeApiClient(
        poll_results=[
            _interaction_with_status('queued'),
            _interaction_with_status('in_progress'),
            _interaction_with_status('completed', text='Sunny in Tokyo.'),
        ]
    )

    # Act.
    result = await interactions_utils._wait_for_interaction(
        api_client, _interaction_with_status('queued')
    )

    # Assert.
    assert result.status == 'completed'
    assert len(api_client.get_calls) == 3

  @pytest.mark.parametrize('status', ['queued', 'in_progress'])
  async def test_treats_both_pending_statuses_as_pending(
      self, status, recorded_sleeps
  ):
    """Both pending statuses are polled.

    Agent Engine has been observed returning each of these for a deferred
    create, so treating only ``queued`` as pending would drop the answer.
    """
    # Arrange.
    del recorded_sleeps
    api_client = _FakeApiClient(
        poll_results=[_interaction_with_status('completed', text='Done.')]
    )

    # Act.
    result = await interactions_utils._wait_for_interaction(
        api_client, _interaction_with_status(status)
    )

    # Assert.
    assert len(api_client.get_calls) == 1
    assert result.status == 'completed'

  @pytest.mark.parametrize(
      'status',
      ['completed', 'failed', 'cancelled', 'incomplete', 'budget_exceeded'],
  )
  async def test_does_not_poll_when_already_final(self, status):
    """Every final status short-circuits the wait."""
    # Arrange.
    api_client = _FakeApiClient()

    # Act.
    result = await interactions_utils._wait_for_interaction(
        api_client, _interaction_with_status(status)
    )

    # Assert.
    assert result.status == status
    assert not api_client.get_calls

  async def test_does_not_poll_on_requires_action(self):
    """``requires_action`` is not pending.

    The model has finished and is waiting on tool results that only the caller
    can supply, so polling would never make progress.
    """
    # Arrange.
    api_client = _FakeApiClient()

    # Act.
    result = await interactions_utils._wait_for_interaction(
        api_client, _interaction_with_status('requires_action')
    )

    # Assert.
    assert result.status == 'requires_action'
    assert not api_client.get_calls

  async def test_backs_off_between_polls(self, recorded_sleeps):
    """Delays double from 5s up to a 30s ceiling."""
    # Arrange.
    api_client = _FakeApiClient(
        poll_results=[_interaction_with_status('queued')] * 5
        + [_interaction_with_status('completed', text='Done.')]
    )

    # Act.
    await interactions_utils._wait_for_interaction(
        api_client, _interaction_with_status('queued')
    )

    # Assert.
    assert recorded_sleeps == [5.0, 10.0, 20.0, 30.0, 30.0, 30.0]

  async def test_cancellation_propagates(self, monkeypatch):
    """The sleep between polls is a cancellation point.

    There is no client-side deadline, so cancelling the surrounding task is how
    a caller stops waiting.

    Args:
      monkeypatch: Used to swap in a sleep that blocks until cancelled, rather
        than the recorded_sleeps fixture's immediate one.
    """

    # Arrange: a sleep that blocks until cancelled. This patches the stdlib
    # asyncio module itself, so the test must not call asyncio.sleep while it
    # is in place; Event.wait() is used to hand off control instead.
    entered = asyncio.Event()

    async def _blocking_sleep(delay):
      del delay
      entered.set()
      await asyncio.Event().wait()

    monkeypatch.setattr(interactions_utils.asyncio, 'sleep', _blocking_sleep)
    api_client = _FakeApiClient(
        poll_results=[_interaction_with_status('queued')]
    )
    task = asyncio.create_task(
        interactions_utils._wait_for_interaction(
            api_client, _interaction_with_status('queued')
        )
    )
    await entered.wait()

    # Act.
    task.cancel()

    # Assert: cancelled during the sleep, before any poll was issued.
    with pytest.raises(asyncio.CancelledError):
      await task
    assert not api_client.get_calls

  async def test_absorbs_a_transient_read_failure(self, recorded_sleeps):
    """A failed poll must not forfeit work the server already accepted.

    Args:
      recorded_sleeps: Fixture replacing the inter-poll sleep.
    """
    del recorded_sleeps
    api_client = _FakeApiClient(
        poll_results=[
            ConnectionError('blip'),
            _interaction_with_status('queued'),
            ConnectionError('another blip'),
            _interaction_with_status('completed', text='Sunny in Tokyo.'),
        ]
    )

    result = await interactions_utils._wait_for_interaction(
        api_client, _interaction_with_status('queued')
    )

    assert result.status == 'completed'
    assert len(api_client.get_calls) == 4

  async def test_gives_up_after_repeated_read_failures(self, recorded_sleeps):
    """An endpoint that is genuinely down still surfaces.

    Args:
      recorded_sleeps: Fixture replacing the inter-poll sleep.
    """
    del recorded_sleeps
    api_client = _FakeApiClient(poll_results=[ConnectionError('down')] * 10)

    with pytest.raises(ConnectionError):
      await interactions_utils._wait_for_interaction(
          api_client, _interaction_with_status('queued')
      )

    assert (
        len(api_client.get_calls)
        == interactions_utils._POLL_MAX_CONSECUTIVE_ERRORS
    )

  async def test_error_streak_resets_on_a_good_read(self, recorded_sleeps):
    """Blips spread across a long wait are tolerated, not accumulated.

    Args:
      recorded_sleeps: Fixture replacing the inter-poll sleep.
    """
    del recorded_sleeps
    # More total failures than the cap, but never that many in a row.
    poll_results = []
    for _ in range(3):
      poll_results += [ConnectionError('blip')] * 4
      poll_results.append(_interaction_with_status('queued'))
    poll_results.append(_interaction_with_status('completed', text='Done.'))
    api_client = _FakeApiClient(poll_results=poll_results)

    result = await interactions_utils._wait_for_interaction(
        api_client, _interaction_with_status('queued')
    )

    assert result.status == 'completed'

  async def test_pending_without_id_raises(self, recorded_sleeps):
    """A pending interaction with no id cannot be polled."""
    api_client = _FakeApiClient(
        poll_results=[_interaction_with_status('completed', text='Done.')]
    )
    pending = _interaction_with_status('queued').model_copy(update={'id': None})

    with pytest.raises(ValueError, match='no id to poll'):
      await interactions_utils._wait_for_interaction(api_client, pending)

    assert not api_client.get_calls
    assert not recorded_sleeps

  async def test_forwards_extra_headers_to_each_poll(self, recorded_sleeps):
    """Per-request headers ride along on the polls, not just the create."""
    # Arrange.
    del recorded_sleeps
    api_client = _FakeApiClient(
        poll_results=[
            _interaction_with_status('queued'),
            _interaction_with_status('completed', text='Done.'),
        ]
    )

    # Act.
    await interactions_utils._wait_for_interaction(
        api_client,
        _interaction_with_status('queued'),
        extra_headers={'x-test': '1'},
    )

    # Assert.
    assert len(api_client.get_calls) == 2
    for call in api_client.get_calls:
      assert call['extra_headers'] == {'x-test': '1'}
      assert not call['stream']


class TestCreateInteractionsWaitsForPending:
  """``_create_interactions`` hides the wait from its callers."""

  async def test_waits_out_a_pending_create(self, recorded_sleeps):
    """A create that returns pending is polled before anything is yielded."""
    # Arrange: create returns queued with no output; the answer arrives later.
    del recorded_sleeps
    api_client = _FakeApiClient(
        interaction=_interaction_with_status('queued'),
        poll_results=[
            _interaction_with_status('completed', text='Sunny in Tokyo.')
        ],
    )

    # Act.
    responses = await _drain(
        interactions_utils._create_interactions(
            api_client,
            create_kwargs={'model': 'gemini-2.5-flash'},
            stream=False,
        )
    )

    # Assert: still one response per turn, and it holds the finished result.
    assert len(api_client.get_calls) == 1
    assert len(responses) == 1
    assert responses[0].content.parts[0].text == 'Sunny in Tokyo.'

  async def test_does_not_poll_a_final_create(self):
    """An ordinary create that is already done is not polled at all."""
    # Arrange.
    api_client = _FakeApiClient(interaction=_build_non_streaming_interaction())

    # Act.
    responses = await _drain(
        interactions_utils._create_interactions(
            api_client,
            create_kwargs={'model': 'gemini-2.5-flash'},
            stream=False,
        )
    )

    # Assert.
    assert not api_client.get_calls
    assert len(responses) == 1
    assert responses[0].content.parts[0].text == 'Sunny in Tokyo.'


class TestDebugLogGuards:
  """Debug log builders run only when DEBUG logging is enabled."""

  @pytest.mark.parametrize(
      ('level', 'builds_logs'), [(logging.INFO, False), (logging.DEBUG, True)]
  )
  async def test_streaming_request_and_event_logs_are_built_only_at_debug(
      self, monkeypatch, caplog, level, builds_logs
  ):
    request_log = MagicMock(
        wraps=interactions_utils.build_interactions_request_log
    )
    event_log = MagicMock(wraps=interactions_utils.build_interactions_event_log)
    monkeypatch.setattr(
        interactions_utils, 'build_interactions_request_log', request_log
    )
    monkeypatch.setattr(
        interactions_utils, 'build_interactions_event_log', event_log
    )
    events = [
        StepDelta(index=0, delta=interactions.TextDelta(text='Hello')),
        StepDelta(index=0, delta=interactions.TextDelta(text=' world')),
    ]
    api_client = _FakeApiClient(events=events)
    llm_request = LlmRequest(
        model='gemini-2.5-flash',
        contents=[
            types.Content(role='user', parts=[types.Part.from_text(text='hi')])
        ],
    )

    with caplog.at_level(level, logger=interactions_utils.logger.name):
      await _drain(
          interactions_utils.generate_content_via_interactions(
              api_client, llm_request, stream=True
          )
      )

    assert request_log.call_count == (1 if builds_logs else 0)
    assert event_log.call_count == (len(events) if builds_logs else 0)
    assert builds_logs == any(
        'Interactions SSE Event: step.delta' in r.getMessage()
        for r in caplog.records
    )

  @pytest.mark.parametrize(
      ('level', 'builds_logs'), [(logging.INFO, False), (logging.DEBUG, True)]
  )
  async def test_create_and_poll_response_logs_are_built_only_at_debug(
      self, monkeypatch, caplog, recorded_sleeps, level, builds_logs
  ):
    del recorded_sleeps
    response_log = MagicMock(
        wraps=interactions_utils.build_interactions_response_log
    )
    monkeypatch.setattr(
        interactions_utils, 'build_interactions_response_log', response_log
    )
    api_client = _FakeApiClient(
        interaction=_interaction_with_status('queued'),
        poll_results=[
            _interaction_with_status('completed', text='Sunny in Tokyo.')
        ],
    )

    with caplog.at_level(level, logger=interactions_utils.logger.name):
      await _drain(
          interactions_utils._create_interactions(
              api_client,
              create_kwargs={'model': 'gemini-2.5-flash'},
              stream=False,
          )
      )

    # One response log for the create call and one for the final poll.
    assert response_log.call_count == (2 if builds_logs else 0)


_ECHO_SIGNATURE = base64.b64encode(b'sig-bytes').decode('utf-8')


def _echoed_function_result() -> FunctionResultStep:
  return FunctionResultStep(
      type='function_result',
      call_id='call_1',
      name='get_weather',
      result={'weather': 'sunny'},
  )


def _echoed_user_input(text: str) -> UserInputStep:
  return UserInputStep(
      type='user_input', content=[TextContent(type='text', text=text)]
  )


def _model_text(text: str) -> ModelOutputStep:
  return ModelOutputStep(
      type='model_output', content=[TextContent(type='text', text=text)]
  )


def _interaction_with_steps(
    status: str, steps: list[object], *, interaction_id: str = 'int_polled'
) -> Interaction:
  now = datetime.now(timezone.utc).isoformat()
  return Interaction(
      id=interaction_id,
      status=status,
      created=now,
      updated=now,
      steps=steps,
  )


class TestPolledInteractionDropsEchoedInput:
  """A polled interaction is converted without the request's input steps.

  ``interactions.get`` lists the steps the request sent ahead of the model's
  output. Converting the echoed ``function_result`` put a
  ``function_response`` part on the model's reply, so the turn never read as
  final and a deferred agent called the model until ``max_llm_calls``.
  """

  @pytest.mark.parametrize(
      ('queued', 'steps', 'expected_parts'),
      [
          pytest.param(
              True,
              [
                  _echoed_function_result(),
                  ThoughtStep(type='thought', signature=_ECHO_SIGNATURE),
                  _model_text('It is sunny.'),
              ],
              [
                  types.Part(thought=True, thought_signature=b'sig-bytes'),
                  types.Part(text='It is sunny.'),
              ],
              id='echoed_function_result',
          ),
          pytest.param(
              True,
              [
                  _echoed_function_result(),
                  _echoed_user_input('It is'),
                  _echoed_user_input(' sunny.'),
                  _model_text('Sunny in Tokyo.'),
              ],
              [types.Part(text='Sunny in Tokyo.')],
              id='every_echoed_input_step',
          ),
          pytest.param(
              True,
              [
                  _echoed_user_input('Weather in Tokyo?'),
                  FunctionCallStep(
                      type='function_call',
                      id='call_1',
                      name='get_weather',
                      arguments={'city': 'Tokyo'},
                  ),
              ],
              [
                  types.Part(
                      function_call=types.FunctionCall(
                          id='call_1',
                          name='get_weather',
                          args={'city': 'Tokyo'},
                      )
                  )
              ],
              id='function_call_after_echoed_user_input',
          ),
          pytest.param(
              True,
              [
                  ThoughtStep(type='thought', signature=_ECHO_SIGNATURE),
                  _model_text('Sunny in Tokyo.'),
              ],
              [
                  types.Part(thought=True, thought_signature=b'sig-bytes'),
                  types.Part(text='Sunny in Tokyo.'),
              ],
              id='no_input_steps',
          ),
          # Only the polled read echoes the input, so a final create is kept.
          pytest.param(
              False,
              [_echoed_function_result(), _model_text('Sunny in Tokyo.')],
              [
                  types.Part(
                      function_response=types.FunctionResponse(
                          id='call_1',
                          name='get_weather',
                          response={'weather': 'sunny'},
                      )
                  ),
                  types.Part(text='Sunny in Tokyo.'),
              ],
              id='final_create_unfiltered',
          ),
      ],
  )
  async def test_keeps_only_model_output(
      self, queued, steps, expected_parts, recorded_sleeps
  ):
    """Only the steps after the last echoed input step are converted."""
    del recorded_sleeps
    completed = _interaction_with_steps('completed', steps)
    api_client = (
        _FakeApiClient(
            interaction=_interaction_with_status('queued'),
            poll_results=[completed],
        )
        if queued
        else _FakeApiClient(interaction=completed)
    )

    responses = await _drain(
        interactions_utils._create_interactions(
            api_client,
            create_kwargs={'model': 'gemini-2.5-flash'},
            stream=False,
        )
    )

    assert len(api_client.get_calls) == int(queued)
    assert len(responses) == 1
    assert responses[0].content.parts == expected_parts

  async def test_deferred_agent_finishes_after_a_tool_call(
      self, recorded_sleeps
  ):
    """A deferred agent that calls one tool reaches a final response."""
    del recorded_sleeps
    # Arrange: every create is queued; get returns input + output.
    client = MagicMock(spec=Client)
    client.vertexai = False
    client.aio.interactions.create = AsyncMock(
        side_effect=[
            _interaction_with_status('queued', interaction_id='int_1'),
            _interaction_with_status('queued', interaction_id='int_2'),
        ]
    )
    client.aio.interactions.get = AsyncMock(
        side_effect=[
            _interaction_with_steps(
                'requires_action',
                [
                    _echoed_user_input('Weather in Tokyo?'),
                    ThoughtStep(type='thought', signature=_ECHO_SIGNATURE),
                    FunctionCallStep(
                        type='function_call',
                        id='call_1',
                        name='get_weather',
                        arguments={'city': 'Tokyo'},
                    ),
                ],
                interaction_id='int_1',
            ),
            _interaction_with_steps(
                'completed',
                [
                    _echoed_function_result(),
                    ThoughtStep(type='thought', signature=_ECHO_SIGNATURE),
                    _model_text('It is sunny.'),
                ],
                interaction_id='int_2',
            ),
        ]
    )

    def get_weather(city: str) -> dict[str, str]:
      """Returns the weather in a city."""
      del city
      return {'weather': 'sunny'}

    runner = InMemoryRunner(
        agent=LlmAgent(
            name='weather_agent',
            model=Gemini(
                model='gemini-2.5-flash',
                use_interactions_api=True,
                client=client,
            ),
            tools=[get_weather],
        ),
        app_name='weather_app',
    )
    session = await runner.session_service.create_session(
        app_name='weather_app', user_id='user'
    )

    # Act.
    events = [
        event
        async for event in runner.run_async(
            user_id='user',
            session_id=session.id,
            new_message=types.Content(
                role='user', parts=[types.Part(text='Weather in Tokyo?')]
            ),
            run_config=RunConfig(
                streaming_mode=StreamingMode.NONE,
                service_tier='deferred',
                max_llm_calls=4,
            ),
        )
    ]

    # Assert: two model calls, and the last event is the final text answer.
    assert client.aio.interactions.create.await_count == 2
    assert events[-1].is_final_response()
    assert [part.text for part in events[-1].content.parts if part.text] == [
        'It is sunny.'
    ]
