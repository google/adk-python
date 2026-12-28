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

from google.adk.models._transient_user_content import append_tool_content
from google.adk.models.llm_request import LlmRequest
from google.adk.tools._function_response_utils import find_function_responses
from google.genai import types


def _function_response_part(name: str, response: dict) -> types.Part:
  return types.Part(
      function_response=types.FunctionResponse(name=name, response=response)
  )


def test_find_function_responses_scans_past_the_first_part():
  content = types.Content(
      role='user',
      parts=[
          _function_response_part('get_data', {'rows': 1}),
          _function_response_part(
              'load_artifacts', {'artifact_names': ['a.txt']}
          ),
      ],
  )
  function_responses = find_function_responses(
      LlmRequest(contents=[content]), name='load_artifacts'
  )
  assert [r.response for r in function_responses] == [
      {'artifact_names': ['a.txt']}
  ]


def test_find_function_responses_returns_every_call_of_the_same_tool():
  content = types.Content(
      role='user',
      parts=[
          _function_response_part(
              'load_artifacts', {'artifact_names': ['a.txt']}
          ),
          _function_response_part('get_data', {'rows': 1}),
          _function_response_part(
              'load_artifacts', {'artifact_names': ['b.txt']}
          ),
      ],
  )
  function_responses = find_function_responses(
      LlmRequest(contents=[content]), name='load_artifacts'
  )
  assert [r.response for r in function_responses] == [
      {'artifact_names': ['a.txt']},
      {'artifact_names': ['b.txt']},
  ]


def test_find_function_responses_skips_tool_appended_and_transient_contents():
  function_response_content = types.Content(
      role='user',
      parts=[
          _function_response_part(
              'load_artifacts', {'artifact_names': ['a.txt']}
          ),
      ],
  )
  llm_request = LlmRequest(contents=[function_response_content])
  llm_request._insert_transient_user_content([
      types.Content(
          role='user',
          parts=[
              types.Part(text='<PAST_CONVERSATIONS>...</PAST_CONVERSATIONS>')
          ],
      )
  ])
  append_tool_content(
      llm_request,
      types.Content(
          role='user',
          parts=[
              types.Part(text='Resource res1 is:'),
              types.Part(text='hello'),
          ],
      ),
  )
  function_responses = find_function_responses(
      llm_request, name='load_artifacts'
  )
  assert [r.response for r in function_responses] == [
      {'artifact_names': ['a.txt']}
  ]


def test_find_function_responses_does_not_skip_real_user_content():
  llm_request = LlmRequest(
      contents=[
          types.Content(role='user', parts=[types.Part(text='read a.txt')]),
          types.Content(
              role='model',
              parts=[
                  types.Part(
                      function_call=types.FunctionCall(
                          name='load_artifacts',
                          args={'artifact_names': ['a.txt']},
                      )
                  )
              ],
          ),
          types.Content(
              role='user',
              parts=[
                  _function_response_part(
                      'load_artifacts', {'artifact_names': ['a.txt']}
                  ),
              ],
          ),
          types.Content(
              role='user', parts=[types.Part(text='unrelated question')]
          ),
      ]
  )
  assert find_function_responses(llm_request, name='load_artifacts') == []


def test_find_function_responses_stops_at_real_user_behind_transient_or_appended():
  function_response = types.Content(
      role='user',
      parts=[
          _function_response_part(
              'load_artifacts', {'artifact_names': ['a.txt']}
          ),
      ],
  )
  real_user = types.Content(
      role='user', parts=[types.Part(text='follow-up question')]
  )

  with_transient = LlmRequest(
      contents=[
          function_response,
          real_user,
          types.Content(role='user', parts=[types.Part(text='transient note')]),
      ]
  )
  with_transient._transient_user_contents.append(with_transient.contents[-1])
  assert find_function_responses(with_transient, name='load_artifacts') == []

  with_appended = LlmRequest(contents=[function_response, real_user])
  append_tool_content(
      with_appended,
      types.Content(role='user', parts=[types.Part(text='Resource res1 is:')]),
  )
  assert find_function_responses(with_appended, name='load_artifacts') == []


def test_find_function_responses_stops_at_the_preceding_model_turn():
  earlier_turn = types.Content(
      role='user',
      parts=[
          _function_response_part(
              'load_artifacts', {'artifact_names': ['a.txt']}
          ),
      ],
  )
  model_answer = types.Content(
      role='model', parts=[types.Part(text='here it is')]
  )

  bare = LlmRequest(contents=[earlier_turn, model_answer])
  assert find_function_responses(bare, name='load_artifacts') == []

  with_transient = LlmRequest(contents=[earlier_turn, model_answer])
  with_transient._insert_transient_user_content([
      types.Content(role='user', parts=[types.Part(text='dynamic instruction')])
  ])
  assert find_function_responses(with_transient, name='load_artifacts') == []

  with_appended = LlmRequest(contents=[earlier_turn, model_answer])
  append_tool_content(
      with_appended,
      types.Content(role='user', parts=[types.Part(text='Resource res1 is:')]),
  )
  assert find_function_responses(with_appended, name='load_artifacts') == []


def test_find_function_responses_with_role_unset():
  content = types.Content(
      parts=[
          _function_response_part(
              'load_artifacts', {'artifact_names': ['a.txt']}
          ),
      ],
  )
  function_responses = find_function_responses(
      LlmRequest(contents=[content]), name='load_artifacts'
  )
  assert [r.response for r in function_responses] == [
      {'artifact_names': ['a.txt']}
  ]


def test_find_function_responses_with_none_parts_returns_empty():
  content = types.Content(role='user', parts=None)
  assert (
      find_function_responses(
          LlmRequest(contents=[content]), name='load_artifacts'
      )
      == []
  )


def test_find_function_responses_all_transient_or_appended_returns_empty():
  transient_only = LlmRequest()
  transient_only._insert_transient_user_content([
      types.Content(role='user', parts=[types.Part(text='dynamic instruction')])
  ])
  assert find_function_responses(transient_only, name='load_artifacts') == []

  appended_only = LlmRequest()
  append_tool_content(
      appended_only,
      types.Content(role='user', parts=[types.Part(text='Artifact a.txt is:')]),
  )
  assert find_function_responses(appended_only, name='load_artifacts') == []


def test_find_function_responses_unmatched_name_returns_empty():
  content = types.Content(
      role='user',
      parts=[
          types.Part(text='here you go'),
          _function_response_part('get_data', {'rows': 1}),
      ],
  )
  assert (
      find_function_responses(
          LlmRequest(contents=[content]), name='load_artifacts'
      )
      == []
  )


def test_find_function_responses_no_contents_returns_empty():
  assert find_function_responses(LlmRequest(), name='load_artifacts') == []
