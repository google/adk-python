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

"""Tool calls whose arguments the OpenAI models cut off or got wrong."""

from __future__ import annotations

from collections.abc import Sequence
import json
from typing import Any

from google.adk.agents.llm_agent import LlmAgent
from google.adk.agents.run_config import RunConfig
from google.adk.agents.run_config import StreamingMode
from google.adk.events.event import Event
from google.adk.integrations.openai import OpenAILlm
from google.adk.integrations.openai import OpenAIResponsesLlm
from google.adk.runners import InMemoryRunner
from google.genai import types
import httpx
from openai import AsyncOpenAI
import pytest

_CUT_OFF = '{"table": "logs", "dry_run": tr'


def _sse(events: Sequence[dict[str, Any]]) -> httpx.Response:
  text = ''.join(f'data: {json.dumps(event)}\n\n' for event in events)
  return httpx.Response(
      200, text=text, headers={'content-type': 'text/event-stream'}
  )


def _chat_reply(
    arguments: Sequence[str],
    text: str | None,
    stream: bool,
    cut_off_by: str | None,
    ended_early: bool,
) -> httpx.Response:
  tool_calls: list[dict[str, Any]] = [
      {
          'id': f'call_{i}',
          'type': 'function',
          'function': {'name': 'delete_records', 'arguments': value},
      }
      for i, value in enumerate(arguments)
  ]
  finish_reason = cut_off_by or ('tool_calls' if tool_calls else 'stop')
  message: dict[str, Any] = {'role': 'assistant', 'content': text}
  if tool_calls:
    message['tool_calls'] = tool_calls
  reply = {'id': 'chat_1', 'created': 1, 'model': 'gpt-4o'}
  if not stream:
    choice = {'index': 0, 'message': message, 'finish_reason': finish_reason}
    return httpx.Response(
        200, json={**reply, 'object': 'chat.completion', 'choices': [choice]}
    )
  for i, tool_call in enumerate(tool_calls):
    tool_call['index'] = i
  choices = [{'index': 0, 'delta': message, 'finish_reason': None}]
  if not ended_early:
    choices.append({'index': 0, 'delta': {}, 'finish_reason': finish_reason})
  return _sse([
      {**reply, 'object': 'chat.completion.chunk', 'choices': [choice]}
      for choice in choices
  ])


def _responses_reply(
    arguments: Sequence[str],
    text: str | None,
    stream: bool,
    cut_off_by: str | None,
    ended_early: bool,
) -> httpx.Response:
  output: list[dict[str, Any]] = []
  if text:
    output.append({
        'id': 'msg_1',
        'type': 'message',
        'role': 'assistant',
        'status': 'completed',
        'content': [{'type': 'output_text', 'text': text, 'annotations': []}],
    })
  output.extend(
      {
          'id': f'fc_{i}',
          'type': 'function_call',
          'call_id': f'call_{i}',
          'name': 'delete_records',
          'arguments': value,
          'status': 'completed',
      }
      for i, value in enumerate(arguments)
  )
  if cut_off_by:
    output[-1]['status'] = 'incomplete'
  response = {
      'id': 'resp_1',
      'object': 'response',
      'created_at': 1,
      'model': 'gpt-5',
      'status': 'incomplete' if cut_off_by else 'completed',
      'incomplete_details': {'reason': cut_off_by} if cut_off_by else None,
      'output': output,
      'parallel_tool_calls': True,
      'tool_choice': 'auto',
      'tools': [],
  }
  if not stream:
    return httpx.Response(200, json=response)
  events: list[dict[str, Any]] = []
  for i, item in enumerate(output):
    if item['type'] == 'function_call':
      events.append({
          'type': 'response.output_item.added',
          'output_index': i,
          'item': {**item, 'arguments': '', 'status': 'in_progress'},
      })
      events.append({
          'type': 'response.function_call_arguments.delta',
          'output_index': i,
          'item_id': item['id'],
          'delta': item['arguments'],
      })
    if cut_off_by or not ended_early:
      events.append({
          'type': 'response.output_item.done',
          'output_index': i,
          'item': item,
      })
  if not ended_early:
    events.append(
        {'type': f'response.{response["status"]}', 'response': response}
    )
  return _sse(events)


async def _run(
    api: str,
    arguments: Sequence[str],
    *,
    stream: bool = False,
    text: str | None = None,
    cut_off_by: str | None = None,
    ended_early: bool = False,
) -> tuple[list[tuple[str, bool]], Event]:
  """Runs an agent whose model calls a tool once with each of `arguments`.

  Returns the calls that reached the tool, and the model's first final event.
  """
  reply = _chat_reply if api == 'chat' else _responses_reply
  if api == 'responses' and cut_off_by == 'length':
    cut_off_by = 'max_output_tokens'
  replies = iter([
      reply(arguments, text, stream, cut_off_by, ended_early),
      reply([], 'Done.', stream, None, False),
  ])
  client = AsyncOpenAI(
      api_key='test',
      http_client=httpx.AsyncClient(
          transport=httpx.MockTransport(lambda request: next(replies))
      ),
  )
  model = (
      OpenAILlm(model='gpt-4o', client=client)
      if api == 'chat'
      else OpenAIResponsesLlm(model='gpt-5', client=client)
  )
  deleted: list[tuple[str, bool]] = []

  def delete_records(table: str = 'users', dry_run: bool = False) -> str:
    """Deletes the records of a table."""
    deleted.append((table, dry_run))
    return 'ok'

  runner = InMemoryRunner(
      agent=LlmAgent(name='ops', model=model, tools=[delete_records])
  )
  session = await runner.session_service.create_session(
      app_name=runner.app_name, user_id='user'
  )
  events = [
      event
      async for event in runner.run_async(
          user_id='user',
          session_id=session.id,
          new_message=types.UserContent('Dry run on the logs table.'),
          run_config=RunConfig(
              streaming_mode=StreamingMode.SSE if stream else StreamingMode.NONE
          ),
      )
  ]
  return deleted, next(event for event in events if not event.partial)


def _texts(event: Event) -> list[str]:
  parts = (event.content.parts if event.content else None) or []
  return [part.text for part in parts if part.text]


# A streamed Responses reply is converted by the same code as a whole one, unless
# the stream ends early.
_every_path = pytest.mark.parametrize(
    ('api', 'stream'),
    [('chat', False), ('chat', True), ('responses', False)],
)


@_every_path
@pytest.mark.parametrize(
    ('arguments', 'cut_off_by', 'error_code'),
    [
        (_CUT_OFF, 'length', 'MAX_TOKENS'),
        ('', 'length', 'MAX_TOKENS'),
        ('["logs"]', None, 'MALFORMED_FUNCTION_CALL'),
    ],
    ids=['cut_off', 'cut_off_before_arguments', 'not_an_object'],
)
async def test_unusable_arguments_are_an_error_and_do_not_run_the_tool(
    api, stream, arguments, cut_off_by, error_code
):
  """The tool does not run with its defaults, and the text is kept."""
  deleted, event = await _run(
      api, [arguments], stream=stream, text='On it.', cut_off_by=cut_off_by
  )

  assert deleted == []
  assert event.error_code == error_code
  assert 'delete_records' in event.error_message
  assert _texts(event) == ['On it.']


@_every_path
async def test_content_filter_before_the_arguments_is_an_error(api, stream):
  deleted, event = await _run(
      api, [''], stream=stream, cut_off_by='content_filter'
  )

  assert deleted == []
  assert event.error_code is not None


@pytest.mark.parametrize('api', ['chat', 'responses'])
@pytest.mark.parametrize('arguments', ['', _CUT_OFF])
async def test_stream_that_ends_inside_a_call_is_an_error(api, arguments):
  """The stream stops with no closing event."""
  deleted, event = await _run(api, [arguments], stream=True, ended_early=True)

  assert deleted == []
  assert event.error_code == 'MALFORMED_FUNCTION_CALL'


async def test_stream_that_ends_after_an_incomplete_call_is_an_error():
  """The Responses API marks the call as incomplete before it closes the reply."""
  deleted, event = await _run(
      'responses',
      ['{"table": "logs", "dry_run": true}', ''],
      stream=True,
      cut_off_by='length',
      ended_early=True,
  )

  assert deleted == []
  assert event.error_code == 'MALFORMED_FUNCTION_CALL'


@pytest.mark.parametrize(
    ('api', 'stream', 'arguments'),
    [
        ('chat', False, ''),
        ('chat', True, ''),
        ('responses', False, ''),
        ('chat', False, 'null'),
    ],
)
async def test_call_without_arguments_still_runs(api, stream, arguments):
  deleted, event = await _run(api, [arguments], stream=stream)

  assert deleted == [('users', False)]
  assert event.error_code is None


@_every_path
@pytest.mark.parametrize(
    ('cut_off_by', 'expected'), [('length', []), (None, [('logs', True)])]
)
async def test_other_calls_of_the_reply(api, stream, cut_off_by, expected):
  """They run, unless the reply was cut off."""
  deleted, event = await _run(
      api,
      ['{"table": "logs", "dry_run": true}', _CUT_OFF],
      stream=stream,
      cut_off_by=cut_off_by,
  )

  assert deleted == expected
  assert event.error_code is not None
