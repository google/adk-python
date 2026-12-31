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

from google.adk.agents.llm_agent import Agent
from google.adk.tools.tool_context import ToolContext
from google.genai.types import Part
from pydantic import BaseModel

from ... import testing_utils


def test_output_schema():
  class CustomOutput(BaseModel):
    custom_field: str

  response = [
      '{"custom_field": "response1"}',
  ]
  mockModel = testing_utils.MockModel.create(responses=response)
  root_agent = Agent(
      name='root_agent',
      model=mockModel,
      output_schema=CustomOutput,
      disallow_transfer_to_parent=True,
      disallow_transfer_to_peers=True,
  )

  runner = testing_utils.InMemoryRunner(root_agent)

  assert testing_utils.simplify_events(runner.run('test1')) == [
      ('root_agent', '{"custom_field": "response1"}'),
  ]
  assert len(mockModel.requests) == 1
  assert mockModel.requests[0].config.response_schema == CustomOutput
  assert mockModel.requests[0].config.response_mime_type == 'application/json'
  assert mockModel.requests[0].config.labels == {'adk_agent_name': 'root_agent'}


def test_session_id_is_set_on_llm_request():
  mock_model = testing_utils.MockModel.create(responses=['response1'])
  root_agent = Agent(name='root_agent', model=mock_model)

  runner = testing_utils.InMemoryRunner(root_agent)
  runner.run('test1')

  assert len(mock_model.requests) == 1
  assert mock_model.requests[0]._session_id == runner.session.id


def test_session_id_is_the_same_for_a_transferred_sub_agent():
  sub_model = testing_utils.MockModel.create(responses=['sub response'])
  sub_agent = Agent(name='sub_agent', model=sub_model)
  root_model = testing_utils.MockModel.create(
      responses=[
          Part.from_function_call(
              name='transfer_to_agent', args={'agent_name': 'sub_agent'}
          )
      ]
  )
  root_agent = Agent(
      name='root_agent', model=root_model, sub_agents=[sub_agent]
  )

  runner = testing_utils.InMemoryRunner(root_agent)
  runner.run('test1')

  assert len(root_model.requests) == 1
  assert len(sub_model.requests) == 1
  assert root_model.requests[0]._session_id == runner.session.id
  assert sub_model.requests[0]._session_id == runner.session.id


def test_session_id_is_visible_and_clearable_in_before_model_callback():
  seen: list[str | None] = []

  def before_model_callback(callback_context, llm_request):
    del callback_context
    seen.append(llm_request._session_id)
    llm_request._session_id = None
    return None

  mock_model = testing_utils.MockModel.create(responses=['response1'])
  root_agent = Agent(
      name='root_agent',
      model=mock_model,
      before_model_callback=before_model_callback,
  )

  runner = testing_utils.InMemoryRunner(root_agent)
  runner.run('test1')

  assert seen == [runner.session.id]
  assert mock_model.requests[0]._session_id is None


def test_session_id_override_in_before_model_callback_is_preserved():
  def before_model_callback(callback_context, llm_request):
    del callback_context
    llm_request._session_id = 'custom-session'
    return None

  mock_model = testing_utils.MockModel.create(responses=['response1'])
  root_agent = Agent(
      name='root_agent',
      model=mock_model,
      before_model_callback=before_model_callback,
  )

  runner = testing_utils.InMemoryRunner(root_agent)
  runner.run('test1')

  assert mock_model.requests[0]._session_id == 'custom-session'
