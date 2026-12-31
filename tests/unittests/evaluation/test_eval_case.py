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

from google.adk.evaluation.conversation_scenarios import ConversationScenario
from google.adk.evaluation.eval_case import EvalCase
from google.adk.evaluation.eval_case import get_all_tool_calls
from google.adk.evaluation.eval_case import get_all_tool_calls_with_responses
from google.adk.evaluation.eval_case import get_all_tool_responses
from google.adk.evaluation.eval_case import get_all_usage_metadata
from google.adk.evaluation.eval_case import IntermediateData
from google.adk.evaluation.eval_case import Invocation
from google.adk.evaluation.eval_case import InvocationEvent
from google.adk.evaluation.eval_case import InvocationEvents
from google.adk.evaluation.eval_case import SessionInput
from google.adk.evaluation.eval_rubrics import Rubric
from google.adk.evaluation.eval_rubrics import RubricContent
from google.adk.events.event import Event
from google.genai import types as genai_types
import pytest


def test_eval_models_preserve_extra_metadata():
  session_input = SessionInput(
      app_name='app',
      user_id='user',
      eval_group='retrieval',
      source='nightly',
  )

  assert session_input.model_extra == {
      'eval_group': 'retrieval',
      'source': 'nightly',
  }
  assert session_input.model_dump()['eval_group'] == 'retrieval'

  eval_case = EvalCase(
      eval_id='case_1',
      conversation=[],
      session_input=session_input,
      owner='platform',
  )

  assert eval_case.model_extra == {'owner': 'platform'}
  dumped = eval_case.model_dump()
  assert dumped['owner'] == 'platform'
  assert dumped['session_input']['source'] == 'nightly'


def test_invocation_event_content_defaults_to_none():
  """An InvocationEvent can be built and round-tripped without content."""
  event = InvocationEvent(author='agent')

  assert event.content is None
  assert InvocationEvent.model_validate(event.model_dump()).content is None


def test_invocation_writes_error_fields_only_when_set():
  """An invocation without an error stays readable by older versions."""
  user_content = genai_types.Content(parts=[genai_types.Part(text='hi')])
  failed = Invocation(
      user_content=user_content, error_code='SAFETY', error_message='Blocked.'
  )

  wire = failed.model_dump_json(by_alias=True)

  assert '"errorCode":"SAFETY","errorMessage":"Blocked."' in wire
  assert Invocation.model_validate_json(wire) == failed
  assert not {'error_code', 'error_message'} & set(
      Invocation(user_content=user_content).model_dump()
  )


def test_eval_case_put_accepts_web_ui_transcript_indices():
  """Saving an eval case ignores UI-only event indices instead of 422ing.

  The adk web eval editor sends invocationIndex/toolUseIndex on each
  InvocationEvent. Those fields are view-model state, not eval schema.
  """
  payload = {
      'evalId': 'Weather_in_chicago',
      'conversation': [{
          'invocationId': 'e-716ee625-05b6-4a47-aeb2-d10a4a0bbdc0',
          'userContent': {
              'parts': [{'text': 'Weather in chicago?'}],
              'role': 'user',
          },
          'finalResponse': {
              'parts': [{
                  'text': (
                      'The current weather in Chicago is clear with a'
                      ' temperature of 24.4 degrees Celsius.'
                  )
              }],
              'role': 'model',
          },
          'intermediateData': {
              'invocationEvents': [
                  {
                      'author': 'research_agent',
                      'content': {
                          'parts': [{
                              'functionCall': {
                                  'id': 'call_xvno6vyr',
                                  'args': {'city': 'chicago'},
                                  'name': 'get_weather',
                              }
                          }],
                          'role': 'model',
                      },
                      'invocationIndex': 0,
                      'toolUseIndex': 0,
                  },
                  {
                      'author': 'research_agent',
                      'content': {
                          'parts': [{
                              'functionResponse': {
                                  'id': 'call_xvno6vyr',
                                  'name': 'get_weather',
                                  'response': {
                                      'status': 'ok',
                                      'location': 'Chicago, United States',
                                  },
                              }
                          }],
                          'role': 'user',
                      },
                      'invocationIndex': 0,
                  },
              ]
          },
          'creationTimestamp': 1788817941.870899,
      }],
      'sessionInput': {
          'appName': 'research_agent',
          'userId': 'user',
          'state': {},
      },
      'creationTimestamp': 1788817991.232703,
  }

  eval_case = EvalCase.model_validate(payload)

  assert eval_case.eval_id == 'Weather_in_chicago'
  invocation = eval_case.conversation[0]
  events = invocation.intermediate_data.invocation_events
  assert events[0].author == 'research_agent'
  dumped_event = events[0].model_dump(by_alias=True, exclude_none=True)
  assert 'invocationIndex' not in dumped_event
  assert 'toolUseIndex' not in dumped_event
  tool_calls = get_all_tool_calls(invocation.intermediate_data)
  assert tool_calls[0].name == 'get_weather'


def test_rubric_content_text_property_defaults_to_none():
  """A RubricContent without text_property round-trips (required-Optional fix)."""
  content = RubricContent(text_property=None)

  assert content.text_property is None
  # Simulates the GET(exclude_none=True) -> PUT cycle: an omitted text_property
  # must still validate (Pydantic v2 treats Optional-without-default as required).
  assert (
      RubricContent.model_validate(
          content.model_dump(exclude_none=True)
      ).text_property
      is None
  )


def test_eval_case_with_rubric_missing_text_property_round_trips():
  """An EvalCase carrying a rubric whose text_property is None survives a

  GET(exclude_none=True) -> PUT round-trip instead of raising a 422.
  """
  rubric = Rubric(
      rubric_id='r1',
      rubric_content=RubricContent(text_property=None),
  )
  eval_case = EvalCase(
      eval_id='case_1',
      conversation=[],
      rubrics=[rubric],
  )

  # response_model_exclude_none=True drops text_property=None from the wire.
  wire = eval_case.model_dump(by_alias=True, exclude_none=True)

  # The PUT re-validates the wire; a required-Optional trap would 422 here.
  revalidated = EvalCase.model_validate(wire)
  assert revalidated.rubrics is not None
  assert revalidated.rubrics[0].rubric_content.text_property is None


def test_session_input_accepts_session_id():
  """Tests that SessionInput accepts a fixed session_id and round-trips it."""
  session_input = SessionInput(app_name='a', user_id='u', session_id='s1')

  assert session_input.session_id == 's1'

  round_tripped = SessionInput.model_validate_json(
      session_input.model_dump_json()
  )
  assert round_tripped.session_id == 's1'


def test_session_input_session_id_defaults_to_none():
  """Tests that session_id is optional and defaults to None."""
  assert SessionInput(app_name='a', user_id='u').session_id is None


def test_session_input_accepts_events():
  """Tests that SessionInput accepts events and round-trips them."""
  event = Event(
      content=genai_types.Content(
          role='user',
          parts=[genai_types.Part.from_text(text='hello')],
      ),
      author='user',
  )
  session_input = SessionInput(app_name='a', user_id='u', events=[event])

  assert session_input.events is not None
  assert len(session_input.events) == 1
  assert session_input.events[0].content.role == 'user'
  assert session_input.events[0].content.parts[0].text == 'hello'

  round_tripped = SessionInput.model_validate_json(
      session_input.model_dump_json()
  )
  assert round_tripped.events is not None
  assert len(round_tripped.events) == 1
  assert round_tripped.events[0].content.role == 'user'
  assert round_tripped.events[0].content.parts[0].text == 'hello'


def test_session_input_events_defaults_to_none():
  """Tests that events is optional and defaults to None."""
  assert SessionInput(app_name='a', user_id='u').events is None


def test_get_all_tool_calls_with_none_input():
  """Tests that an empty list is returned when intermediate_data is None."""
  assert get_all_tool_calls(None) == []


def test_get_all_tool_calls_with_intermediate_data_no_tools():
  """Tests IntermediateData with no tool calls."""
  intermediate_data = IntermediateData(tool_uses=[])
  assert get_all_tool_calls(intermediate_data) == []


def test_get_all_tool_calls_with_intermediate_data():
  """Tests that tool calls are correctly extracted from IntermediateData."""
  tool_call1 = genai_types.FunctionCall(
      name='search', args={'query': 'weather'}
  )
  tool_call2 = genai_types.FunctionCall(name='lookup', args={'id': '123'})
  intermediate_data = IntermediateData(tool_uses=[tool_call1, tool_call2])
  assert get_all_tool_calls(intermediate_data) == [tool_call1, tool_call2]


def test_get_all_tool_calls_with_empty_invocation_events():
  """Tests InvocationEvents with an empty list of invocation events."""
  intermediate_data = InvocationEvents(invocation_events=[])
  assert get_all_tool_calls(intermediate_data) == []


def test_get_all_tool_calls_with_invocation_events_no_tools():
  """Tests InvocationEvents containing events without any tool calls."""
  invocation_event = InvocationEvent(
      author='agent',
      content=genai_types.Content(
          parts=[genai_types.Part(text='Thinking...')], role='model'
      ),
  )
  intermediate_data = InvocationEvents(invocation_events=[invocation_event])
  assert get_all_tool_calls(intermediate_data) == []


def test_get_all_tool_calls_with_invocation_events():
  """Tests that tool calls are correctly extracted from a InvocationSteps object."""
  tool_call1 = genai_types.FunctionCall(
      name='search', args={'query': 'weather'}
  )
  tool_call2 = genai_types.FunctionCall(name='lookup', args={'id': '123'})

  invocation_event1 = InvocationEvent(
      author='agent1',
      content=genai_types.Content(
          parts=[genai_types.Part(function_call=tool_call1)],
          role='model',
      ),
  )
  invocation_event2 = InvocationEvent(
      author='agent2',
      content=genai_types.Content(
          parts=[
              genai_types.Part(text='Found something.'),
              genai_types.Part(function_call=tool_call2),
          ],
          role='model',
      ),
  )
  intermediate_data = InvocationEvents(
      invocation_events=[invocation_event1, invocation_event2]
  )
  assert get_all_tool_calls(intermediate_data) == [tool_call1, tool_call2]


def test_get_all_tool_calls_with_unsupported_type():
  """Tests that a ValueError is raised for unsupported intermediate_data types."""
  with pytest.raises(
      ValueError, match='Unsupported type for intermediate_data'
  ):
    get_all_tool_calls('this is not a valid type')


def test_get_all_tool_responses_with_none_input():
  """Tests that an empty list is returned when intermediate_data is None."""
  assert get_all_tool_responses(None) == []


def test_get_all_tool_responses_with_empty_invocation_events():
  """Tests InvocationEvents with an empty list of events."""
  intermediate_data = InvocationEvents(invocation_events=[])
  assert get_all_tool_responses(intermediate_data) == []


def test_get_all_tool_responses_with_invocation_events_no_tools():
  """Tests InvocationEvents containing events without any tool responses."""
  invocation_event = InvocationEvent(
      author='agent',
      content=genai_types.Content(
          parts=[genai_types.Part(text='Thinking...')], role='model'
      ),
  )
  intermediate_data = InvocationEvents(invocation_events=[invocation_event])
  assert get_all_tool_responses(intermediate_data) == []


def test_get_all_tool_responses_with_invocation_events():
  """Tests that tool responses are correctly extracted from a InvocationEvents object."""
  tool_response1 = genai_types.FunctionResponse(
      name='search', response={'result': 'weather is good'}
  )
  tool_response2 = genai_types.FunctionResponse(
      name='lookup', response={'id': '123'}
  )
  invocation_event1 = InvocationEvent(
      author='agent1',
      content=genai_types.Content(
          parts=[genai_types.Part(function_response=tool_response1)],
          role='model',
      ),
  )
  invocation_event2 = InvocationEvent(
      author='agent2',
      content=genai_types.Content(
          parts=[
              genai_types.Part(text='Found something.'),
              genai_types.Part(function_response=tool_response2),
          ],
          role='model',
      ),
  )
  intermediate_data = InvocationEvents(
      invocation_events=[invocation_event1, invocation_event2]
  )
  assert get_all_tool_responses(intermediate_data) == [
      tool_response1,
      tool_response2,
  ]


def test_get_all_tool_responses_with_unsupported_type():
  """Tests that a ValueError is raised for unsupported intermediate_data types."""
  with pytest.raises(
      ValueError, match='Unsupported type for intermediate_data'
  ):
    get_all_tool_responses('this is not a valid type')


def test_get_all_tool_calls_with_responses_with_none_input():
  """Tests that an empty list is returned when intermediate_data is None."""
  assert get_all_tool_calls_with_responses(None) == []


def test_get_all_tool_calls_with_responses_with_intermediate_data_no_tool_calls():
  """Tests get_all_tool_calls_with_responses with IntermediateData with no tool calls."""
  # No tool calls
  intermediate_data = IntermediateData(tool_uses=[], tool_responses=[])
  assert get_all_tool_calls_with_responses(intermediate_data) == []


def test_get_all_tool_calls_with_responses_with_intermediate_data_with_tool_calls():
  """Tests get_all_tool_calls_with_responses with IntermediateData with tools."""
  # With matching and non-matching tool calls
  tool_call1 = genai_types.FunctionCall(
      name='search', args={'query': 'weather'}, id='call1'
  )
  tool_response1 = genai_types.FunctionResponse(
      name='search', response={'result': 'sunny'}, id='call1'
  )
  tool_call2 = genai_types.FunctionCall(
      name='lookup', args={'id': '123'}, id='call2'
  )
  intermediate_data = IntermediateData(
      tool_uses=[tool_call1, tool_call2], tool_responses=[tool_response1]
  )
  assert get_all_tool_calls_with_responses(intermediate_data) == [
      (tool_call1, tool_response1),
      (tool_call2, None),
  ]


def test_get_all_tool_calls_with_responses_with_steps_no_tool_calls():
  """Tests get_all_tool_calls_with_responses with Steps that don't have tool calls."""
  # No tool calls
  intermediate_data = InvocationEvents(invocation_events=[])
  assert get_all_tool_calls_with_responses(intermediate_data) == []


def test_get_all_tool_calls_with_responses_with_invocation_events():
  """Tests get_all_tool_calls_with_responses with InvocationEvents."""
  # No tools
  intermediate_data = InvocationEvents(invocation_events=[])
  assert get_all_tool_calls_with_responses(intermediate_data) == []

  # With matching and non-matching tool calls
  tool_call1 = genai_types.FunctionCall(
      name='search', args={'query': 'weather'}, id='call1'
  )
  tool_response1 = genai_types.FunctionResponse(
      name='search', response={'result': 'sunny'}, id='call1'
  )
  tool_call2 = genai_types.FunctionCall(
      name='lookup', args={'id': '123'}, id='call2'
  )
  invocation_event1 = InvocationEvent(
      author='agent',
      content=genai_types.Content(
          parts=[
              genai_types.Part(function_call=tool_call1),
              genai_types.Part(function_call=tool_call2),
          ],
          role='model',
      ),
  )
  invocation_event2 = InvocationEvent(
      author='tool',
      content=genai_types.Content(
          parts=[genai_types.Part(function_response=tool_response1)],
          role='tool',
      ),
  )
  intermediate_data = InvocationEvents(
      invocation_events=[invocation_event1, invocation_event2]
  )
  assert get_all_tool_calls_with_responses(intermediate_data) == [
      (tool_call1, tool_response1),
      (tool_call2, None),
  ]


def test_conversation_and_conversation_scenario_mutual_exclusion():
  """Tests the ensure_conversation_xor_conversation_scenario validator."""
  test_conversation_scenario = ConversationScenario(
      starting_prompt='', conversation_plan=''
  )

  with pytest.raises(
      ValueError,
      match=(
          'Exactly one of conversation and conversation_scenario must be'
          ' provided in an EvalCase.'
      ),
  ):
    EvalCase(eval_id='test_id')

  with pytest.raises(
      ValueError,
      match=(
          'Exactly one of conversation and conversation_scenario must be'
          ' provided in an EvalCase.'
      ),
  ):
    EvalCase(
        eval_id='test_id',
        conversation=[],
        conversation_scenario=test_conversation_scenario,
    )

  # these two should not cause exceptions
  EvalCase(eval_id='test_id', conversation=[])
  EvalCase(eval_id='test_id', conversation_scenario=test_conversation_scenario)


def test_get_all_usage_metadata():
  """Tests get_all_usage_metadata extraction from InvocationEvents."""
  # No intermediate data
  inv_none = Invocation(user_content=genai_types.Content(parts=[]))
  assert get_all_usage_metadata(inv_none) == []

  # IntermediateData (legacy) returns []
  inv_legacy = Invocation(
      user_content=genai_types.Content(parts=[]),
      intermediate_data=IntermediateData(tool_uses=[]),
  )
  assert get_all_usage_metadata(inv_legacy) == []

  # InvocationEvents with usage metadata
  usage1 = genai_types.GenerateContentResponseUsageMetadata(
      total_token_count=10
  )
  usage2 = genai_types.GenerateContentResponseUsageMetadata(
      total_token_count=20
  )
  inv_events = Invocation(
      user_content=genai_types.Content(parts=[]),
      intermediate_data=InvocationEvents(
          invocation_events=[
              InvocationEvent(author='agent', usage_metadata=usage1),
              InvocationEvent(author='tool'),
              InvocationEvent(author='agent', usage_metadata=usage2),
          ]
      ),
  )
  assert get_all_usage_metadata(inv_events) == [usage1, usage2]


@pytest.mark.parametrize(
    'client_call_name',
    ['adk_request_confirmation', 'adk_request_credential'],
)
def test_get_all_tool_calls_excludes_client_function_calls(client_call_name):
  """Framework-emitted client calls are not model tool calls."""
  invocation_events = InvocationEvents(
      invocation_events=[
          InvocationEvent(
              author='agent',
              content=genai_types.Content(
                  parts=[
                      genai_types.Part(
                          function_call=genai_types.FunctionCall(
                              id='1', name='cancel_order', args={}
                          )
                      ),
                      genai_types.Part(
                          function_call=genai_types.FunctionCall(
                              id='2', name=client_call_name, args={}
                          )
                      ),
                  ]
              ),
          ),
          InvocationEvent(
              author='user',
              content=genai_types.Content(
                  parts=[
                      genai_types.Part(
                          function_response=genai_types.FunctionResponse(
                              id='1', name='cancel_order', response={}
                          )
                      ),
                      genai_types.Part(
                          function_response=genai_types.FunctionResponse(
                              id='2', name=client_call_name, response={}
                          )
                      ),
                  ]
              ),
          ),
      ]
  )

  assert [c.name for c in get_all_tool_calls(invocation_events)] == [
      'cancel_order'
  ]
  assert [r.name for r in get_all_tool_responses(invocation_events)] == [
      'cancel_order'
  ]


def test_get_all_tool_calls_excludes_client_calls_in_intermediate_data():
  """Client calls recorded in IntermediateData are excluded too."""
  intermediate_data = IntermediateData(
      tool_uses=[
          genai_types.FunctionCall(id='1', name='cancel_order', args={}),
          genai_types.FunctionCall(
              id='2', name='adk_request_confirmation', args={}
          ),
      ],
      tool_responses=[
          genai_types.FunctionResponse(
              id='1', name='cancel_order', response={}
          ),
          genai_types.FunctionResponse(
              id='2', name='adk_request_confirmation', response={}
          ),
      ],
  )

  assert [c.name for c in get_all_tool_calls(intermediate_data)] == [
      'cancel_order'
  ]
  assert [r.name for r in get_all_tool_responses(intermediate_data)] == [
      'cancel_order'
  ]


def test_get_all_tool_calls_keeps_model_chosen_request_input():
  """The model-chosen request_input tool is a real tool call."""
  intermediate_data = IntermediateData(
      tool_uses=[
          genai_types.FunctionCall(id='1', name='adk_request_input', args={}),
      ],
      tool_responses=[
          genai_types.FunctionResponse(
              id='1', name='adk_request_input', response={}
          ),
      ],
  )

  assert [c.name for c in get_all_tool_calls(intermediate_data)] == [
      'adk_request_input'
  ]
  assert [r.name for r in get_all_tool_responses(intermediate_data)] == [
      'adk_request_input'
  ]
