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

"""Tests for GroundingPlugin."""

from __future__ import annotations

from collections.abc import Sequence
import json
from unittest import mock

from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.context import Context
from google.adk.agents.llm_agent import LlmAgent
from google.adk.apps.app import App
from google.adk.integrations.discovery_engine import CheckGroundingClient
from google.adk.integrations.discovery_engine import Fact
from google.adk.integrations.discovery_engine import FactChunk
from google.adk.integrations.discovery_engine import FactScope
from google.adk.integrations.discovery_engine import GroundingLimits
from google.adk.integrations.discovery_engine import GroundingPlugin
from google.adk.integrations.discovery_engine import GroundingResult
from google.adk.integrations.discovery_engine import GroundingStatus
from google.adk.models.llm_response import LlmResponse
from google.adk.sessions.state import State
from google.adk.tools.agent_tool import AgentTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types
from pydantic import BaseModel
import pytest

from tests.unittests import testing_utils

_METADATA = types.GroundingMetadata(
    grounding_supports=[types.GroundingSupport(grounding_chunk_indices=[0])]
)


class _RecordingClient:
  """GroundingClient fake that records the facts each check receives."""

  def __init__(
      self,
      result: GroundingResult | None = None,
      limits: GroundingLimits | None = None,
  ) -> None:
    self.limits = limits or GroundingLimits()
    self.result = result
    self.sent: list[tuple[str, list[FactChunk]]] = []
    self.closed = False

  async def check_grounding_async(
      self, *, answer_candidate: str, facts: Sequence[FactChunk]
  ) -> GroundingResult:
    self.sent.append((answer_candidate, list(facts)))
    return self.result or GroundingResult(
        status=GroundingStatus.OK, num_facts_evaluated=len(facts)
    )

  async def close(self) -> None:
    self.closed = True


async def _respond(
    plugin: GroundingPlugin,
    text: str = 'An answer.',
    partial: bool = False,
    parts: list[types.Part] | None = None,
    metadata: types.GroundingMetadata | None = None,
    context: mock.MagicMock | None = None,
) -> tuple[LlmResponse, LlmResponse | None]:
  """Runs a response through the plugin; returns it and any replacement."""
  response = LlmResponse(
      content=types.Content(
          role='model', parts=parts or [types.Part(text=text)]
      ),
      partial=partial,
      grounding_metadata=metadata,
  )
  replacement = await plugin.after_model_callback(
      callback_context=context or mock.MagicMock(spec=CallbackContext),
      llm_response=response,
  )
  return response, replacement


# Facts


async def _sent_chunks(
    plugin: GroundingPlugin, client: _RecordingClient
) -> list[FactChunk]:
  """Checks one answer and returns the chunks the client received."""
  await _respond(plugin)
  return client.sent[-1][1]


async def test_fact_is_sent_with_its_metadata():
  """A fact passed at construction is sent with title, link and attributes."""
  client = _RecordingClient()
  plugin = GroundingPlugin(
      client=client,
      facts=[
          Fact(
              text='Water boils at 100 C.',
              title='Physics',
              link='https://example.com',
              attributes={'topic': 'heat'},
          )
      ],
  )

  chunks = await _sent_chunks(plugin, client)

  assert chunks == [
      FactChunk(
          text='Water boils at 100 C.',
          title='Physics',
          link='https://example.com',
          attributes={'topic': 'heat'},
      )
  ]


async def test_long_fact_is_split_at_sentence_ends():
  """Text over ``max_fact_chars`` is chunked at the last sentence that fits."""
  client = _RecordingClient(limits=GroundingLimits(max_fact_chars=38))
  plugin = GroundingPlugin(
      client=client,
      facts=[Fact(text='One two three. Four five six. Seven eight nine.')],
  )

  chunks = await _sent_chunks(plugin, client)

  assert [c.text for c in chunks] == [
      'One two three. Four five six.',
      'Seven eight nine.',
  ]


async def test_fact_without_boundaries_is_cut_at_the_limit():
  """Text with no whitespace is cut at exactly ``max_fact_chars``."""
  client = _RecordingClient(limits=GroundingLimits(max_fact_chars=4))
  plugin = GroundingPlugin(client=client, facts=[Fact(text='abcdefghij')])

  chunks = await _sent_chunks(plugin, client)

  assert [c.text for c in chunks] == ['abcd', 'efgh', 'ij']


@pytest.mark.parametrize(
    ('text', 'expected'),
    [
        ('First para.\n\nSecond para.', ['First para.', 'Second para.']),
        ('First line\nsecond line', ['First line', 'second line']),
        ('alpha beta gamma delta', ['alpha beta', 'gamma delta']),
    ],
    ids=['paragraph', 'line', 'word'],
)
async def test_long_fact_prefers_paragraph_then_line_breaks(
    text: str, expected: list[str]
):
  """Paragraph, line, then word breaks are preferred split points."""
  client = _RecordingClient(limits=GroundingLimits(max_fact_chars=14))
  plugin = GroundingPlugin(client=client, facts=[Fact(text=text)])

  chunks = await _sent_chunks(plugin, client)

  assert [c.text for c in chunks] == expected


async def test_identical_facts_are_sent_once():
  """Facts with the same content get the same ID and are sent once."""
  client = _RecordingClient()
  first = Fact(text='Leave is 16 weeks.', title='Handbook')
  second = Fact(text='Leave is 16 weeks.', title='Handbook')
  plugin = GroundingPlugin(client=client, facts=[first, second])

  chunks = await _sent_chunks(plugin, client)

  assert first.id == second.id
  assert [c.text for c in chunks] == ['Leave is 16 weeks.']


async def test_same_text_with_different_attributes_is_kept_twice():
  """Facts that differ only in attributes are separate facts."""
  client = _RecordingClient()
  plugin = GroundingPlugin(
      client=client,
      facts=[
          Fact(text='Leave is 16 weeks.', attributes={'tenant': 'a'}),
          Fact(text='Leave is 16 weeks.', attributes={'tenant': 'b'}),
      ],
  )

  chunks = await _sent_chunks(plugin, client)

  assert [c.attributes for c in chunks] == [{'tenant': 'a'}, {'tenant': 'b'}]


async def test_later_fact_with_the_same_id_replaces_the_earlier_one():
  """Of two facts with the same ID, only the later one is sent."""
  client = _RecordingClient()
  plugin = GroundingPlugin(
      client=client,
      facts=[
          Fact(text='Old policy.', id='policy'),
          Fact(text='New policy.', id='policy'),
      ],
  )

  chunks = await _sent_chunks(plugin, client)

  assert [c.text for c in chunks] == ['New policy.']


def test_facts_needing_more_than_max_facts_chunks_raise_value_error():
  """Facts too large to send in one check are rejected, not dropped."""
  client = _RecordingClient(
      limits=GroundingLimits(max_facts=2, max_fact_chars=4)
  )

  with pytest.raises(ValueError, match='more than max_facts'):
    GroundingPlugin(client=client, facts=[Fact(text='abcdefghij')])


async def test_changing_a_fact_after_construction_does_not_change_what_is_sent():
  """The plugin keeps its own copy of the facts it was given."""
  client = _RecordingClient()
  fact = Fact(text='A fact.')
  plugin = GroundingPlugin(client=client, facts=[fact])

  fact.text = 'Changed.'
  chunks = await _sent_chunks(plugin, client)

  assert [c.text for c in chunks] == ['A fact.']


def test_empty_fact_raises_value_error():
  """Whitespace-only fact text is rejected."""
  with pytest.raises(ValueError, match='must not be empty'):
    Fact(text='  \n')


# Checking responses


async def test_citations_are_attached_to_the_response():
  """Citations from the client become the response's grounding_metadata."""
  plugin = GroundingPlugin(
      facts=[Fact(text='A fact.')],
      client=_RecordingClient(
          GroundingResult(
              status=GroundingStatus.OK,
              num_facts_evaluated=1,
              metadata=_METADATA,
          )
      ),
  )

  response, replacement = await _respond(plugin)

  assert replacement is None
  assert response.grounding_metadata == _METADATA


async def test_citations_are_added_to_metadata_the_model_attached():
  """Search metadata from the model is kept, with the citations added."""
  web = types.GroundingMetadata(
      web_search_queries=['boiling point'],
      grounding_chunks=[types.GroundingChunk()],
      grounding_supports=[types.GroundingSupport(grounding_chunk_indices=[0])],
  )
  plugin = GroundingPlugin(
      facts=[Fact(text='A fact.')],
      client=_RecordingClient(
          GroundingResult(
              status=GroundingStatus.OK,
              num_facts_evaluated=1,
              metadata=types.GroundingMetadata(
                  grounding_chunks=[types.GroundingChunk()],
                  grounding_supports=[
                      types.GroundingSupport(grounding_chunk_indices=[0])
                  ],
              ),
          )
      ),
  )

  response, _ = await _respond(plugin, metadata=web)

  combined = response.grounding_metadata
  assert combined.web_search_queries == ['boiling point']
  assert len(combined.grounding_chunks) == 2
  assert [s.grounding_chunk_indices for s in combined.grounding_supports] == [
      [0],
      [1],
  ]


async def test_answer_without_citations_gets_no_metadata():
  """A check that cites nothing leaves the response's metadata unset."""
  plugin = GroundingPlugin(
      facts=[Fact(text='A fact.')],
      client=_RecordingClient(
          GroundingResult(
              status=GroundingStatus.OK,
              num_facts_evaluated=1,
              metadata=types.GroundingMetadata(),
          )
      ),
  )

  response, _ = await _respond(plugin)

  assert response.grounding_metadata is None


async def test_answer_text_is_sent_unchanged():
  """Surrounding whitespace is kept so citation offsets line up."""
  client = _RecordingClient()
  plugin = GroundingPlugin(facts=[Fact(text='A fact.')], client=client)

  await _respond(plugin, text='\n  An answer.  ')

  assert client.sent[0][0] == '\n  An answer.  '


@pytest.mark.parametrize(
    ('text', 'partial'),
    [('Water boils', True), ('  ', False)],
    ids=['partial', 'blank'],
)
async def test_partial_or_blank_response_is_not_checked(
    text: str, partial: bool
):
  """Streamed partials and responses without text skip the check."""
  client = _RecordingClient()
  plugin = GroundingPlugin(facts=[Fact(text='A fact.')], client=client)

  response, _ = await _respond(plugin, text=text, partial=partial)

  assert client.sent == []
  assert response.grounding_metadata is None


async def test_thoughts_are_not_sent_as_part_of_the_answer():
  """The model's reasoning parts are left out of the checked answer."""
  client = _RecordingClient()
  plugin = GroundingPlugin(facts=[Fact(text='A fact.')], client=client)

  await _respond(
      plugin,
      parts=[
          types.Part(text='Thinking hard.', thought=True),
          types.Part(text='Answer.'),
      ],
  )

  assert client.sent[0][0] == 'Answer.'


async def test_response_that_calls_a_tool_is_not_checked():
  """Text alongside a function call is not the final answer."""
  client = _RecordingClient()
  plugin = GroundingPlugin(facts=[Fact(text='A fact.')], client=client)

  await _respond(
      plugin,
      parts=[
          types.Part(text='Let me look that up.'),
          types.Part(function_call=types.FunctionCall(name='lookup')),
      ],
  )

  assert client.sent == []


def _support(start: int, end: int, text: str) -> types.GroundingMetadata:
  return types.GroundingMetadata(
      grounding_supports=[
          types.GroundingSupport(
              segment=types.Segment(
                  start_index=start, end_index=end, text=text
              ),
              grounding_chunk_indices=[0],
          )
      ]
  )


@pytest.mark.parametrize(
    ('parts', 'support', 'expected'),
    [
        (
            [types.Part(text='Hmm.', thought=True), types.Part(text='Yes.')],
            _support(0, 4, 'Yes.'),
            [(1, 0, 4, 'Yes.')],
        ),
        (
            [types.Part(text='Café. '), types.Part(text='Boils.')],
            _support(7, 13, 'Boils.'),
            [(1, 0, 6, 'Boils.')],
        ),
        (
            [types.Part(text='Water '), types.Part(text='boils.')],
            _support(0, 12, 'Water boils.'),
            [(0, 0, 6, 'Water '), (1, 0, 6, 'boils.')],
        ),
    ],
    ids=['after_thought', 'after_non_ascii', 'spans_parts'],
)
async def test_citation_segments_point_into_the_part_they_cite(
    parts: list[types.Part],
    support: types.GroundingMetadata,
    expected: list[tuple[int, int, int, str]],
):
  """Byte offsets from the joined answer are rebased onto each part."""
  plugin = GroundingPlugin(
      facts=[Fact(text='A fact.')],
      client=_RecordingClient(
          GroundingResult(
              status=GroundingStatus.OK, num_facts_evaluated=1, metadata=support
          )
      ),
  )

  response, _ = await _respond(plugin, parts=parts)

  segments = [s.segment for s in response.grounding_metadata.grounding_supports]
  assert [
      (s.part_index, s.start_index, s.end_index, s.text) for s in segments
  ] == expected


async def test_client_error_leaves_the_response_unchanged():
  """A raising client fails open and reports ``API_ERROR`` to the hook."""
  client = _RecordingClient()
  client.check_grounding_async = mock.AsyncMock(
      side_effect=RuntimeError('boom')
  )
  results = []
  plugin = GroundingPlugin(
      client=client,
      facts=[Fact(text='A fact.')],
      on_result=lambda **kw: results.append(kw['grounding_result']),
  )

  response, replacement = await _respond(plugin)

  assert replacement is None
  assert response.grounding_metadata is None
  assert [(r.status, r.error) for r in results] == [
      (GroundingStatus.API_ERROR, 'boom')
  ]


# on_result hook


async def test_on_result_sees_skipped_check_when_no_facts_are_registered():
  """Without facts the client is not called and the hook sees the skip."""
  client = _RecordingClient()
  results = []
  plugin = GroundingPlugin(
      client=client,
      on_result=lambda *, grounding_result, **_: results.append(
          grounding_result.status
      ),
  )

  await _respond(plugin)

  assert client.sent == []
  assert results == [GroundingStatus.SKIPPED_NO_FACTS]


async def test_on_result_sees_the_response_with_citations_attached():
  """The hook receives the response after metadata is attached."""
  seen = []
  plugin = GroundingPlugin(
      facts=[Fact(text='A fact.')],
      client=_RecordingClient(
          GroundingResult(
              status=GroundingStatus.OK,
              num_facts_evaluated=1,
              metadata=_METADATA,
          )
      ),
      on_result=lambda *, llm_response, **_: seen.append(
          llm_response.grounding_metadata
      ),
  )

  await _respond(plugin)

  assert seen == [_METADATA]


@pytest.mark.parametrize('is_async', [False, True], ids=['sync', 'async'])
async def test_on_result_can_replace_the_response(is_async: bool):
  """A response returned by the hook, sync or async, replaces the original."""
  fallback = LlmResponse(
      content=types.Content(role='model', parts=[types.Part(text='Unsure.')])
  )

  async def async_hook(**_):
    return fallback

  plugin = GroundingPlugin(
      facts=[Fact(text='A fact.')],
      client=_RecordingClient(),
      on_result=async_hook if is_async else (lambda **_: fallback),
  )

  _, replacement = await _respond(plugin)

  assert replacement is fallback


# Lifecycle


def test_default_client_needs_a_project(monkeypatch):
  """Without a client, the plugin builds a CheckGroundingClient."""
  monkeypatch.delenv('GOOGLE_CLOUD_PROJECT', raising=False)

  with pytest.raises(ValueError, match='project_id is required'):
    GroundingPlugin()


async def test_close_leaves_a_client_passed_in_open():
  """A client passed to the plugin is left for its owner to close."""
  client = _RecordingClient()
  plugin = GroundingPlugin(client=client)

  await plugin.close()

  assert not client.closed


async def test_close_closes_the_default_client(monkeypatch):
  """The client the plugin built itself is closed with the plugin."""
  monkeypatch.setenv('GOOGLE_CLOUD_PROJECT', 'test-project')
  close = mock.AsyncMock()
  monkeypatch.setattr(CheckGroundingClient, 'close', close)
  plugin = GroundingPlugin()

  await plugin.close()

  close.assert_awaited_once()


async def test_final_answer_carries_citations_in_a_runner():
  """End to end, the agent's final event carries the grounding metadata."""
  plugin = GroundingPlugin(
      facts=[Fact(text='Water boils at 100 C.')],
      client=_RecordingClient(
          GroundingResult(
              status=GroundingStatus.OK,
              num_facts_evaluated=1,
              metadata=_METADATA,
          )
      ),
  )
  agent = LlmAgent(
      name='assistant',
      model=testing_utils.MockModel.create(responses=['It boils at 100 C.']),
  )
  runner = testing_utils.InMemoryRunner(
      app=App(name='grounded_app', root_agent=agent, plugins=[plugin])
  )

  events = await runner.run_async('When does water boil?')

  assert events[-1].grounding_metadata == _METADATA


async def test_agent_outside_agent_names_is_not_checked():
  """With ``agent_names``, other agents' responses are left unchecked."""
  client = _RecordingClient()
  plugin = GroundingPlugin(
      client=client,
      facts=[Fact(text='Water boils at 100 C.')],
      agent_names={'assistant'},
  )
  context = mock.MagicMock(spec=CallbackContext)
  context.agent_name = 'helper'

  _, replacement = await _respond(plugin, context=context)

  assert replacement is None
  assert not client.sent


async def test_agent_tool_answer_is_skipped_when_not_in_agent_names():
  """Only the listed agent is checked, not the agent an AgentTool wraps."""
  client = _RecordingClient()
  plugin = GroundingPlugin(
      client=client,
      facts=[Fact(text='Water boils at 100 C.')],
      agent_names={'assistant'},
  )
  model = testing_utils.MockModel.create(
      responses=[
          types.Part.from_function_call(
              name='helper', args={'request': 'boiling point'}
          ),
          'Helper says 100 C.',
          'It boils at 100 C.',
      ]
  )
  helper = LlmAgent(name='helper', model=model)
  agent = LlmAgent(name='assistant', model=model, tools=[AgentTool(helper)])
  runner = testing_utils.InMemoryRunner(
      app=App(name='grounded_app', root_agent=agent, plugins=[plugin])
  )

  await runner.run_async('When does water boil?')

  assert [answer for answer, _ in client.sent] == ['It boils at 100 C.']


# Scopes


def _context(
    invocation_id: str = 'inv-1', state: dict | None = None
) -> mock.MagicMock:
  ctx = mock.MagicMock(spec=Context)
  ctx.invocation_id = invocation_id
  ctx.state = State(value={} if state is None else state, delta={})
  return ctx


async def _texts_sent(
    plugin: GroundingPlugin, client: _RecordingClient, ctx: mock.MagicMock
) -> list[str]:
  """Checks one answer in ``ctx`` and returns the fact texts sent."""
  before = len(client.sent)
  await _respond(plugin, context=ctx)
  return (
      [c.text for c in client.sent[-1][1]] if len(client.sent) > before else []
  )


async def test_turn_then_session_then_constructor_facts_are_sent():
  """Facts are sent narrowest scope first."""
  client = _RecordingClient()
  plugin = GroundingPlugin(client=client, facts=[Fact(text='Global.')])
  ctx = _context()
  plugin.register_fact(Fact(text='Session.'), context=ctx)
  plugin.register_fact(Fact(text='Turn.'), scope=FactScope.TURN, context=ctx)

  assert await _texts_sent(plugin, client, ctx) == [
      'Turn.',
      'Session.',
      'Global.',
  ]


async def test_facts_beyond_max_facts_across_scopes_are_not_sent():
  """The narrowest scopes fill the ``max_facts`` budget first."""
  client = _RecordingClient(limits=GroundingLimits(max_facts=2))
  plugin = GroundingPlugin(client=client, facts=[Fact(text='Global.')])
  ctx = _context()
  plugin.register_fact(Fact(text='Session.'), context=ctx)
  plugin.register_fact(Fact(text='Turn.'), scope=FactScope.TURN, context=ctx)

  assert await _texts_sent(plugin, client, ctx) == ['Turn.', 'Session.']


async def test_fact_in_two_scopes_is_sent_once():
  """A fact passed at construction and registered per session is sent once."""
  client = _RecordingClient()
  plugin = GroundingPlugin(client=client, facts=[Fact(text='Shared.')])
  ctx = _context()
  plugin.register_fact(Fact(text='Shared.'), context=ctx)

  assert await _texts_sent(plugin, client, ctx) == ['Shared.']


async def test_session_facts_last_into_the_next_invocation():
  """A session fact is still sent in the session's next turn."""
  client = _RecordingClient()
  plugin = GroundingPlugin(client=client)
  turn_1 = _context('inv-1')
  plugin.register_fact(Fact(text='Session fact.'), context=turn_1)

  turn_2 = _context('inv-2', state=turn_1.state.to_dict())

  assert await _texts_sent(plugin, client, turn_2) == ['Session fact.']


async def test_session_facts_survive_a_json_round_trip_stored_once():
  """Session state is JSON-safe and stores each fact's text once."""
  client = _RecordingClient(limits=GroundingLimits(max_fact_chars=21))
  plugin = GroundingPlugin(client=client)
  ctx = _context()
  plugin.register_fact(
      Fact(text='Alpha bravo charlie. Delta echo foxtrot.', title='Doc'),
      context=ctx,
  )

  stored = json.dumps(ctx.state.to_dict())
  reloaded = _context(state=json.loads(stored))

  assert stored.count('Alpha bravo') == 1
  assert await _texts_sent(plugin, client, reloaded) == [
      'Alpha bravo charlie.',
      'Delta echo foxtrot.',
  ]


async def test_session_facts_work_with_an_app_state_schema():
  """Session facts do not trip an app's state_schema validation."""

  class AppState(BaseModel):
    user_name: str = ''

  client = _RecordingClient()
  plugin = GroundingPlugin(client=client)
  ctx = _context()
  ctx.state = State(value={}, delta={}, schema=AppState)

  plugin.register_fact(Fact(text='A fact.'), context=ctx)

  assert await _texts_sent(plugin, client, ctx) == ['A fact.']


@pytest.mark.parametrize('scope', [FactScope.SESSION, FactScope.TURN])
async def test_oldest_registered_facts_are_dropped_past_max_facts(
    scope: FactScope,
):
  """Past ``max_facts`` chunks in a scope, its oldest facts are dropped."""
  client = _RecordingClient(limits=GroundingLimits(max_facts=2))
  plugin = GroundingPlugin(client=client)
  ctx = _context()
  for text in ('First.', 'Second.', 'Third.'):
    plugin.register_fact(Fact(text=text), scope=scope, context=ctx)

  assert await _texts_sent(plugin, client, ctx) == ['Third.', 'Second.']


@pytest.mark.parametrize('entry', [{'not': 'a fact'}, 'text', None])
async def test_malformed_session_state_entries_are_skipped(entry: object):
  """Corrupt or deleted stored entries are ignored rather than raised."""
  client = _RecordingClient()
  plugin = GroundingPlugin(client=client)
  ctx = _context(state={'grounding:session_fact:bad': entry})
  plugin.register_fact(Fact(text='Valid.'), context=ctx)

  assert await _texts_sent(plugin, client, ctx) == ['Valid.']


@pytest.mark.parametrize('scope', [FactScope.SESSION, FactScope.TURN])
async def test_delete_fact_with_context_removes_a_scoped_fact(
    scope: FactScope,
):
  """With a context, delete reaches the session's and the turn's facts."""
  client = _RecordingClient()
  plugin = GroundingPlugin(client=client)
  ctx = _context()
  fact = Fact(text='Retracted.')
  plugin.register_fact(fact, scope=scope, context=ctx)

  assert plugin.delete_fact(fact.id, context=ctx) is True
  assert await _texts_sent(plugin, client, ctx) == []


async def test_re_registering_a_fact_id_replaces_it_as_the_newest():
  """A fact registered again under its ID replaces the old copy and is kept."""
  client = _RecordingClient(limits=GroundingLimits(max_facts=2))
  plugin = GroundingPlugin(client=client)
  ctx = _context()
  plugin.register_fact(Fact(text='Old A.', id='a'), context=ctx)
  plugin.register_fact(Fact(text='B.', id='b'), context=ctx)

  plugin.register_fact(Fact(text='New A.', id='a'), context=ctx)
  plugin.register_fact(Fact(text='C.', id='c'), context=ctx)

  assert await _texts_sent(plugin, client, ctx) == ['C.', 'New A.']


def test_delete_fact_returns_false_for_a_malformed_entry():
  """A corrupt stored entry is not reported as a deleted fact."""
  plugin = GroundingPlugin(client=_RecordingClient())
  ctx = _context(state={'grounding:session_fact:bad': 'garbage'})

  assert plugin.delete_fact('bad', context=ctx) is False


def test_delete_fact_returns_false_for_an_unknown_id():
  """Deleting a fact that was never registered reports nothing deleted."""
  plugin = GroundingPlugin(client=_RecordingClient())

  assert plugin.delete_fact('missing', context=_context()) is False


def test_registering_a_fact_needing_more_than_max_facts_chunks_raises():
  """A fact too large to send in one check is rejected, not dropped."""
  plugin = GroundingPlugin(
      client=_RecordingClient(
          limits=GroundingLimits(max_facts=2, max_fact_chars=4)
      )
  )

  with pytest.raises(ValueError, match='more than max_facts'):
    plugin.register_fact(Fact(text='abcdefghij'), context=_context())


@pytest.mark.parametrize('scope', [FactScope.SESSION, FactScope.TURN])
async def test_clear_facts_empties_one_scope(scope: FactScope):
  """Clearing a scope leaves the other scopes' facts in place."""
  client = _RecordingClient()
  plugin = GroundingPlugin(client=client, facts=[Fact(text='constructor')])
  ctx = _context()
  for each in FactScope:
    plugin.register_fact(Fact(text=each.value), scope=each, context=ctx)

  plugin.clear_facts(scope, context=ctx)

  remaining = await _texts_sent(plugin, client, ctx)
  assert scope.value not in remaining
  assert len(remaining) == 2


async def test_tool_registered_session_fact_grounds_later_turns_in_a_runner():
  """End to end, a fact a tool registers grounds that session's next turn."""
  client = _RecordingClient()
  plugin = GroundingPlugin(client=client)

  def lookup_policy(tool_context: ToolContext) -> str:
    plugin.register_fact(Fact(text='Leave is 16 weeks.'), context=tool_context)
    return 'found'

  agent = LlmAgent(
      name='assistant',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(name='lookup_policy', args={}),
              'Leave is 16 weeks.',
              'Still 16 weeks.',
          ]
      ),
      tools=[lookup_policy],
  )
  runner = testing_utils.InMemoryRunner(
      app=App(name='grounded_app', root_agent=agent, plugins=[plugin])
  )

  await runner.run_async('What is the leave policy?')
  await runner.run_async('Remind me?')

  assert [[c.text for c in facts] for _, facts in client.sent] == [
      ['Leave is 16 weeks.'],
      ['Leave is 16 weeks.'],
  ]


async def test_turn_fact_from_a_tool_is_gone_in_the_next_run():
  """End to end, a turn fact grounds its own run but not the next one."""
  client = _RecordingClient()
  plugin = GroundingPlugin(client=client)

  def check_stock(tool_context: ToolContext) -> str:
    plugin.register_fact(
        Fact(text='Two units left.'), scope=FactScope.TURN, context=tool_context
    )
    return 'checked'

  agent = LlmAgent(
      name='assistant',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(name='check_stock', args={}),
              'Two units left.',
              'Any left?',
          ]
      ),
      tools=[check_stock],
  )
  runner = testing_utils.InMemoryRunner(
      app=App(name='grounded_app', root_agent=agent, plugins=[plugin])
  )

  await runner.run_async('Is it in stock?')
  await runner.run_async('And now?')

  assert [[c.text for c in facts] for _, facts in client.sent] == [
      ['Two units left.']
  ]


async def test_session_facts_from_parallel_agent_tools_are_all_kept():
  """Sub-agents that register facts in parallel do not overwrite each other.

  Each AgentTool run copies the caller's state and writes its changes back,
  so facts stored together under one key would keep only the last writer's.
  """
  client = _RecordingClient()
  plugin = GroundingPlugin(client=client)

  def sub_agent(name: str, text: str) -> LlmAgent:
    def lookup(tool_context: ToolContext) -> str:
      plugin.register_fact(Fact(text=text), context=tool_context)
      return text

    return LlmAgent(
        name=name,
        description=f'Looks up {name}.',
        model=testing_utils.MockModel.create(
            responses=[
                types.Part.from_function_call(name='lookup', args={}),
                text,
            ]
        ),
        tools=[lookup],
    )

  agent = LlmAgent(
      name='assistant',
      model=testing_utils.MockModel.create(
          responses=[
              [
                  types.Part.from_function_call(
                      name='leave', args={'request': 'leave'}
                  ),
                  types.Part.from_function_call(
                      name='pto', args={'request': 'pto'}
                  ),
              ],
              'Leave is 16 weeks and PTO is 20 days.',
          ]
      ),
      tools=[
          AgentTool(sub_agent('leave', 'Leave is 16 weeks.')),
          AgentTool(sub_agent('pto', 'PTO is 20 days.')),
      ],
  )
  runner = testing_utils.InMemoryRunner(
      app=App(name='grounded_app', root_agent=agent, plugins=[plugin])
  )

  await runner.run_async('What is the leave policy?')

  assert sorted(c.text for c in client.sent[-1][1]) == [
      'Leave is 16 weeks.',
      'PTO is 20 days.',
  ]


async def test_registering_a_session_fact_stores_only_that_fact_in_the_event():
  """Each registration's state change carries one fact, not the whole set."""
  plugin = GroundingPlugin(client=_RecordingClient())
  texts = iter(['Leave is 16 weeks.', 'PTO is 20 days.'])

  def lookup(tool_context: ToolContext) -> str:
    plugin.register_fact(Fact(text=next(texts)), context=tool_context)
    return 'found'

  agent = LlmAgent(
      name='assistant',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(name='lookup', args={}),
              types.Part.from_function_call(name='lookup', args={}),
              'Done.',
          ]
      ),
      tools=[lookup],
  )
  runner = testing_utils.InMemoryRunner(
      app=App(name='grounded_app', root_agent=agent, plugins=[plugin])
  )

  events = await runner.run_async('Look it up twice.')

  deltas = [e.actions.state_delta for e in events if e.actions.state_delta]
  assert len(deltas) == 2
  assert 'Leave is 16 weeks.' not in json.dumps(deltas[1])


async def test_turn_fact_from_a_single_turn_sub_agent_grounds_the_caller():
  """A single-turn sub-agent shares its caller's turn facts."""
  client = _RecordingClient()
  plugin = GroundingPlugin(client=client)

  def check_stock(tool_context: ToolContext) -> str:
    plugin.register_fact(
        Fact(text='Two units left.'), scope=FactScope.TURN, context=tool_context
    )
    return 'Two units left.'

  model = testing_utils.MockModel.create(
      responses=[
          types.Part.from_function_call(
              name='stock_agent', args={'request': 'stock?'}
          ),
          types.Part.from_function_call(name='check_stock', args={}),
          'Two units left.',
          'There are two units left.',
      ]
  )
  stock_agent = LlmAgent(
      name='stock_agent',
      description='Checks stock.',
      mode='single_turn',
      model=model,
      tools=[check_stock],
  )
  agent = LlmAgent(name='assistant', model=model, sub_agents=[stock_agent])
  runner = testing_utils.InMemoryRunner(
      app=App(name='grounded_app', root_agent=agent, plugins=[plugin])
  )

  await runner.run_async('Is it in stock?')

  assert client.sent[-1] == (
      'There are two units left.',
      [FactChunk(text='Two units left.')],
  )
