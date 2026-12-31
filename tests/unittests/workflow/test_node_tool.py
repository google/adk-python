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

import copy
from typing import Any

from google.adk.agents.context import Context
from google.adk.agents.llm_agent import LlmAgent
from google.adk.apps.app import App
from google.adk.apps.app import ResumabilityConfig
from google.adk.events._interrupts import extract_event_interrupt_ids
from google.adk.events.event import Event
from google.adk.events.request_input import RequestInput
from google.adk.flows.llm_flows.functions import REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
from google.adk.tools._node_tool import NodeTool
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.long_running_tool import LongRunningFunctionTool
from google.adk.utils._function_call_names import REQUEST_INPUT_FUNCTION_CALL_NAME
from google.adk.workflow import JoinNode
from google.adk.workflow import node
from google.adk.workflow import START
from google.adk.workflow._base_node import BaseNode
from google.adk.workflow._function_node import FunctionNode
from google.adk.workflow._node_status import NodeStatus
from google.adk.workflow._workflow import Workflow
from google.adk.workflow.utils._workflow_hitl_utils import create_request_input_response
from google.genai import types
from pydantic import BaseModel
from pydantic import Field
import pytest

from . import workflow_testing_utils
from .. import testing_utils
from .workflow_testing_utils import RequestInputNode


class UserInfo(BaseModel):
  name: str
  age: int


class DummyRequest(BaseModel):
  request: str = ''


def test_node_tool_requires_input_schema():
  """NodeTool raises ValueError if wrapped node has no input_schema."""
  wf = Workflow(name='no_schema_wf', edges=[])
  with pytest.raises(ValueError, match='does not have an input_schema defined'):
    NodeTool(node=wf)


@pytest.mark.parametrize('resumable', [False, True])
@pytest.mark.parametrize('questions', [1, 2])
async def test_single_turn_delegate_waits_for_workflow_input(
    resumable, questions
):
  """Delegation waits for every workflow answer, then returns its result."""

  def ask_first(node_input):
    yield RequestInput(interrupt_id='first', message='First answer?')

  def ask_second(node_input):
    yield RequestInput(interrupt_id='second', message='Second answer?')

  def after(node_input):
    yield Event(output='workflow done', state={'answer': node_input})

  steps = [START, ask_first]
  if questions == 2:
    steps.append(ask_second)
  steps.append(after)
  workflow = Workflow(
      name='classify', input_schema=DummyRequest, edges=[tuple(steps)]
  )
  helper_model = testing_utils.MockModel.create(
      responses=[
          types.Part.from_function_call(
              name='classify', args={'request': 'item'}
          ),
          'helper done',
      ]
  )
  helper = LlmAgent(
      name='helper', mode='single_turn', model=helper_model, tools=[workflow]
  )
  root_model = testing_utils.MockModel.create(
      responses=[
          types.Part.from_function_call(
              name='helper', args={'request': 'item'}
          ),
          'root done',
      ]
  )
  runner = testing_utils.InMemoryRunner(
      app=App(
          name='delegation_test',
          root_agent=LlmAgent(
              name='root', model=root_model, sub_agents=[helper]
          ),
          resumability_config=ResumabilityConfig(is_resumable=True)
          if resumable
          else None,
      )
  )
  events = await runner.run_async('start')
  for index in range(questions):
    assert len(root_model.requests) == 1
    assert len(helper_model.requests) == 1
    assert not runner.session.state.get('answer')
    assert not any(
        response.name == 'helper'
        for event in events
        for response in event.get_function_responses()
    )
    question = workflow_testing_utils.find_function_call_event(
        events, REQUEST_INPUT_FUNCTION_CALL_NAME
    )
    assert question is not None
    [interrupt_id] = extract_event_interrupt_ids(question)
    events = await runner.run_async(
        testing_utils.UserContent(
            create_request_input_response(
                interrupt_id, {'text': f'answer {index}'}
            )
        )
    )
  assert runner.session.state['answer'] == {'text': f'answer {questions - 1}'}
  assert len(helper_model.requests) == 2
  assert len(root_model.requests) == 2
  responses = [
      response
      for event in events
      for response in event.get_function_responses()
      if response.name == 'helper'
  ]
  assert len(responses) == 1
  assert responses[0].response == {'result': 'helper done'}
  assert any(
      event.author == 'root'
      and event.content
      and any(part.text == 'root done' for part in event.content.parts or [])
      for event in events
  )


@pytest.mark.asyncio
async def test_workflow_as_tool_hitl_resume(request: pytest.FixtureRequest):
  """Workflow-as-a-tool suspends on RequestInput and resumes successfully.

  Setup:
    - LlmAgent 'parent_agent' uses WorkflowTool 'collect_user_info_tool'.
    - The tool wraps 'sub_workflow' which has a RequestInputNode and a
    format_response node.
  Act:
    - Turn 1: Run with 'Start task'. The model calls the tool, which suspends.
    - Turn 2: Resume with the user input response to the interrupt.
  Assert:
    - Turn 1: Event history contains the RequestInput function call.
    - Turn 2: The workflow tool resumes and finishes, and parent agent produces
    final text response.
  """
  # 1. Define the sub-workflow that has an input interrupt
  input_node = RequestInputNode(
      name='input_node',
      message='What is your name and age?',
      response_schema=UserInfo.model_json_schema(),
  )

  def format_response(node_input: dict[str, Any]):
    yield Event(
        output=f"User {node_input['name']} is {node_input['age']} years old."
    )

  sub_workflow = Workflow(
      name='sub_workflow',
      edges=[
          (START, input_node),
          (input_node, format_response),
      ],
  )
  sub_workflow.input_schema = DummyRequest

  # 2. Wrap the sub-workflow as a WorkflowTool
  wf_tool = NodeTool(
      node=sub_workflow,
      name='collect_user_info_tool',
      description='Call this tool to collect customer name and age.',
  )

  # 3. Define the parent agent that calls this tool
  # In the first turn, the model decides to call the tool.
  # In the second turn, after the tool resumes and returns output, the model replies to the user.
  parent_agent = LlmAgent(
      name='parent_agent',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name='collect_user_info_tool',
                  args={},
              ),
              types.Part.from_text(
                  text='Thank you! I received the user details.'
              ),
          ]
      ),
      tools=[wf_tool],
  )

  # 4. Wrap the parent agent in an App with resumability enabled
  app = App(
      name=request.function.__name__,
      root_agent=parent_agent,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  # Turn 1: Run the agent, triggering the tool call.
  # The sub-workflow starts, hits the RequestInputNode, and suspends.
  user_event = testing_utils.get_user_content('Start task')
  events1 = await runner.run_async(user_event)

  simplified_events1 = (
      workflow_testing_utils.simplify_events_with_node_and_agent_state(
          copy.deepcopy(events1),
      )
  )

  # Verify that we got a RequestInput event
  request_input_event = workflow_testing_utils.find_function_call_event(
      events1, REQUEST_INPUT_FUNCTION_CALL_NAME
  )
  assert request_input_event is not None
  args = request_input_event.content.parts[0].function_call.args
  assert args['message'] == 'What is your name and age?'

  [interrupt_id] = extract_event_interrupt_ids(request_input_event)
  invocation_id = request_input_event.invocation_id

  # Turn 2: Resume with the user input resolving the interrupt.
  user_input = create_request_input_response(
      interrupt_id, {'name': 'Alice', 'age': 25}
  )
  events2 = await runner.run_async(
      new_message=testing_utils.UserContent(user_input),
      invocation_id=invocation_id,
  )

  simplified_events2 = (
      workflow_testing_utils.simplify_events_with_node_and_agent_state(
          copy.deepcopy(events2),
      )
  )

  # Verify the tool workflow finished executing, returned the output,
  # and the parent agent LLM produced its final response.
  text_responses = [
      event.content.parts[0].text
      for event in events2
      if event.content and event.content.parts and event.content.parts[0].text
  ]
  assert 'Thank you! I received the user details.' in text_responses


@pytest.mark.asyncio
async def test_workflow_as_tool_hitl_resume_non_resumable_app(
    request: pytest.FixtureRequest,
):
  """Workflow-as-a-tool suspends and resumes successfully even when the App has resumability disabled."""
  # 1. Define the sub-workflow that has an input interrupt
  input_node = RequestInputNode(
      name='input_node',
      message='What is your name and age?',
      response_schema=UserInfo.model_json_schema(),
  )

  def format_response(node_input: dict[str, Any]):
    yield Event(
        output=f"User {node_input['name']} is {node_input['age']} years old."
    )

  sub_workflow = Workflow(
      name='sub_workflow',
      edges=[
          (START, input_node),
          (input_node, format_response),
      ],
  )
  sub_workflow.input_schema = DummyRequest

  # 2. Wrap the sub-workflow as a WorkflowTool
  wf_tool = NodeTool(
      node=sub_workflow,
      name='collect_user_info_tool',
      description='Call this tool to collect customer name and age.',
  )

  # 3. Define the parent agent that calls this tool
  parent_agent = LlmAgent(
      name='parent_agent',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name='collect_user_info_tool',
                  args={},
              ),
              types.Part.from_text(
                  text='Thank you! I received the user details.'
              ),
          ]
      ),
      tools=[wf_tool],
  )

  # 4. Wrap the parent agent in an App with resumability disabled
  app = App(
      name=request.function.__name__,
      root_agent=parent_agent,
      resumability_config=None,
  )
  runner = testing_utils.InMemoryRunner(app=app)

  # Turn 1: Run the agent, triggering the tool call.
  user_event = testing_utils.get_user_content('Start task')
  events1 = await runner.run_async(user_event)

  # Verify that we got a RequestInput event
  request_input_event = workflow_testing_utils.find_function_call_event(
      events1, REQUEST_INPUT_FUNCTION_CALL_NAME
  )
  assert request_input_event is not None
  args = request_input_event.content.parts[0].function_call.args
  assert args['message'] == 'What is your name and age?'

  [interrupt_id] = extract_event_interrupt_ids(request_input_event)
  invocation_id = request_input_event.invocation_id

  # Turn 2: Resume with the user input resolving the interrupt.
  user_input = create_request_input_response(
      interrupt_id, {'name': 'Alice', 'age': 25}
  )
  events2 = await runner.run_async(
      new_message=testing_utils.UserContent(user_input),
      invocation_id=invocation_id,
  )

  # Verify the tool workflow finished executing, returned the output,
  # and the parent agent LLM produced its final response.
  tool_responses = [
      part.function_response.response
      for event in events2
      if event.content and event.content.parts
      for part in event.content.parts
      if (
          part.function_response
          and part.function_response.name == 'collect_user_info_tool'
      )
  ]
  assert tool_responses == [{'result': 'User Alice is 25 years old.'}]

  text_responses = [
      event.content.parts[0].text
      for event in events2
      if event.content and event.content.parts and event.content.parts[0].text
  ]
  assert 'Thank you! I received the user details.' in text_responses


def test_node_tool_rejects_agent():
  """NodeTool raises ValueError if initialized with any BaseAgent."""
  agent = LlmAgent(
      name='my_agent',
      instruction='Answer questions',
  )
  with pytest.raises(ValueError, match='cannot be wrapped as a NodeTool'):
    NodeTool(node=agent)


class GreetRequest(BaseModel):
  request: str


@pytest.mark.asyncio
async def test_function_node_wrapped_as_tool_returns_output(
    request: pytest.FixtureRequest,
):
  """NodeTool wraps a function node and returns expected output."""

  @node
  def greet_node(request: str) -> str:
    return f'Hello, {request}!'

  greet_node.input_schema = GreetRequest
  greet_tool = NodeTool(node=greet_node, name='greet_tool')

  parent_agent = LlmAgent(
      name='parent_agent',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name='greet_tool',
                  args={'request': 'world'},
              ),
              types.Part.from_text(text='Processed greet.'),
          ]
      ),
      tools=[greet_tool],
  )

  app = App(
      name=request.function.__name__,
      root_agent=parent_agent,
  )
  runner = testing_utils.InMemoryRunner(app=app)
  events = await runner.run_async(testing_utils.get_user_content('Greet world'))

  func_response_events = [
      e
      for e in events
      if e.content and e.content.parts and e.content.parts[0].function_response
  ]
  assert len(func_response_events) == 1
  assert func_response_events[0].content.parts[
      0
  ].function_response.response == {'result': 'Hello, world!'}


@pytest.mark.asyncio
async def test_function_node_wrapped_as_tool_no_output(
    request: pytest.FixtureRequest,
):
  """NodeTool wrapping a function node that returns None completes with None result."""

  @node
  def no_output_node(request: str):
    yield Event(output=None)

  no_output_node.input_schema = GreetRequest
  no_output_tool = NodeTool(node=no_output_node, name='no_output_tool')

  parent_agent = LlmAgent(
      name='parent_agent',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name='no_output_tool',
                  args={'request': 'world'},
              ),
              types.Part.from_text(text='Processed no output.'),
          ]
      ),
      tools=[no_output_tool],
  )

  app = App(
      name=request.function.__name__,
      root_agent=parent_agent,
  )
  runner = testing_utils.InMemoryRunner(app=app)
  events = await runner.run_async(
      testing_utils.get_user_content('Run no output')
  )

  func_response_events = [
      e
      for e in events
      if e.content and e.content.parts and e.content.parts[0].function_response
  ]
  assert len(func_response_events) == 1
  assert func_response_events[0].content.parts[
      0
  ].function_response.response == {'result': None}


@pytest.mark.asyncio
async def test_workflow_tool_with_join_node(request: pytest.FixtureRequest):
  """WorkflowTool containing a JoinNode works correctly when wrapped as a tool."""
  node_a = workflow_testing_utils.TestingNode(name='NodeA', output={'a': 1})
  node_b = workflow_testing_utils.TestingNode(name='NodeB', output={'b': 2})
  node_join = JoinNode(name='NodeJoin')

  def format_response(node_input: dict[str, Any]):
    yield Event(
        output=(
            f"A is {node_input['NodeA']['a']} and B is"
            f" {node_input['NodeB']['b']}."
        )
    )

  sub_workflow = Workflow(
      name='sub_workflow',
      edges=[
          (START, node_a),
          (START, node_b),
          (node_a, node_join),
          (node_b, node_join),
          (node_join, format_response),
      ],
  )
  sub_workflow.input_schema = DummyRequest

  wf_tool = NodeTool(
      node=sub_workflow,
      name='my_join_tool',
      description='Collect parallel items.',
  )

  parent_agent = LlmAgent(
      name='parent_agent',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name='my_join_tool',
                  args={},
              ),
              types.Part.from_text(text='Done.'),
          ]
      ),
      tools=[wf_tool],
  )

  app = App(
      name=request.function.__name__,
      root_agent=parent_agent,
  )
  runner = testing_utils.InMemoryRunner(app=app)
  events = await runner.run_async(testing_utils.get_user_content('Run join'))

  func_response_events = [
      e
      for e in events
      if e.content and e.content.parts and e.content.parts[0].function_response
  ]
  assert len(func_response_events) == 1
  assert func_response_events[0].content.parts[
      0
  ].function_response.response == {'result': 'A is 1 and B is 2.'}


@pytest.mark.asyncio
async def test_workflow_tool_with_dynamic_node(request: pytest.FixtureRequest):
  """WorkflowTool containing a dynamic node schedules and executes it correctly."""

  @node
  async def child(*, ctx, node_input):
    yield f'child got: {node_input}'

  @node(rerun_on_resume=True)
  async def parent_node(*, ctx, node_input):
    result = await ctx.run_node(child, node_input='hello')
    yield f'parent got: {result}'

  sub_workflow = Workflow(
      name='sub_workflow',
      edges=[
          (START, parent_node),
      ],
  )
  sub_workflow.input_schema = DummyRequest

  wf_tool = NodeTool(
      node=sub_workflow,
      name='my_dynamic_tool',
      description='Call dynamic node.',
  )

  parent_agent = LlmAgent(
      name='parent_agent',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name='my_dynamic_tool',
                  args={},
              ),
              types.Part.from_text(text='Done.'),
          ]
      ),
      tools=[wf_tool],
  )

  app = App(
      name=request.function.__name__,
      root_agent=parent_agent,
  )
  runner = testing_utils.InMemoryRunner(app=app)
  events = await runner.run_async(testing_utils.get_user_content('Run dynamic'))

  func_response_events = [
      e
      for e in events
      if e.content and e.content.parts and e.content.parts[0].function_response
  ]
  assert len(func_response_events) == 1
  assert func_response_events[0].content.parts[
      0
  ].function_response.response == {'result': 'parent got: child got: hello'}


@pytest.mark.asyncio
async def test_workflow_tool_with_nested_workflows(
    request: pytest.FixtureRequest,
):
  """WorkflowTool wrapping a nested workflow executes successfully."""
  inner_node = workflow_testing_utils.TestingNode(
      name='inner_node', output='inner_output'
  )
  inner_wf = Workflow(
      name='inner_wf',
      edges=[
          (START, inner_node),
      ],
  )
  inner_wf.input_schema = None

  outer_node = workflow_testing_utils.TestingNode(
      name='outer_node', output='outer_output'
  )
  outer_wf = Workflow(
      name='outer_wf',
      edges=[
          (START, outer_node, inner_wf),
      ],
  )
  outer_wf.input_schema = DummyRequest

  wf_tool = NodeTool(
      node=outer_wf,
      name='nested_wf_tool',
      description='Call nested workflow.',
  )

  parent_agent = LlmAgent(
      name='parent_agent',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name='nested_wf_tool',
                  args={},
              ),
              types.Part.from_text(text='Done.'),
          ]
      ),
      tools=[wf_tool],
  )

  app = App(
      name=request.function.__name__,
      root_agent=parent_agent,
  )
  runner = testing_utils.InMemoryRunner(app=app)
  events = await runner.run_async(testing_utils.get_user_content('Run nested'))

  func_response_events = [
      e
      for e in events
      if e.content and e.content.parts and e.content.parts[0].function_response
  ]
  assert len(func_response_events) == 1
  assert func_response_events[0].content.parts[
      0
  ].function_response.response == {'result': 'inner_output'}


@pytest.mark.asyncio
async def test_workflow_tool_with_dynamic_node_hitl_resume(
    request: pytest.FixtureRequest,
):
  """WorkflowTool with a dynamic node containing HITL suspends and resumes successfully."""
  # 1. Define dynamic node calling a child RequestInputNode
  input_node = RequestInputNode(
      name='input_node',
      message='Enter value:',
      response_schema=UserInfo.model_json_schema(),
  )

  @node(rerun_on_resume=True)
  async def parent_node(*, ctx, node_input):
    result = await ctx.run_node(input_node)
    yield f'parent got: {result["name"]}'

  sub_workflow = Workflow(
      name='sub_workflow',
      edges=[
          (START, parent_node),
      ],
  )
  sub_workflow.input_schema = DummyRequest

  # 2. Wrap as WorkflowTool
  wf_tool = NodeTool(
      node=sub_workflow,
      name='my_dynamic_hitl_tool',
      description='Call dynamic HITL node.',
  )

  # 3. Define parent agent
  parent_agent = LlmAgent(
      name='parent_agent',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name='my_dynamic_hitl_tool',
                  args={},
              ),
              types.Part.from_text(text='Task completed.'),
          ]
      ),
      tools=[wf_tool],
  )

  # 4. App with resumability enabled
  app = App(
      name=request.function.__name__,
      root_agent=parent_agent,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  # Turn 1: Run the agent, triggering the tool call and dynamic node suspend.
  user_event = testing_utils.get_user_content('Start')
  events1 = await runner.run_async(user_event)

  request_input_event = workflow_testing_utils.find_function_call_event(
      events1, REQUEST_INPUT_FUNCTION_CALL_NAME
  )
  assert request_input_event is not None
  [interrupt_id] = extract_event_interrupt_ids(request_input_event)
  invocation_id = request_input_event.invocation_id

  # Turn 2: Resume with the user input response.
  user_input = create_request_input_response(
      interrupt_id, {'name': 'Bob', 'age': 30}
  )
  events2 = await runner.run_async(
      new_message=testing_utils.UserContent(user_input),
      invocation_id=invocation_id,
  )

  # Verify the tool workflow finished executing, returned output,
  # and parent agent replied.
  text_responses = [
      event.content.parts[0].text
      for event in events2
      if event.content and event.content.parts and event.content.parts[0].text
  ]
  assert 'Task completed.' in text_responses


@pytest.mark.asyncio
async def test_workflow_as_tool_nested_hitl(request: pytest.FixtureRequest):
  """Parent LLM agent -> workflow -> LLM agent -> NodeTool(HITL) propagation."""

  # 1. Define the deepest node that raises RequestInput
  @node(name='deep_input_node', rerun_on_resume=True)
  def input_node(ctx: Context):
    resume_input = ctx.resume_inputs.get('deep_input_id')
    if not resume_input:
      yield RequestInput(
          interrupt_id='deep_input_id',
          message='Give me some input:',
          response_schema={
              'type': 'object',
              'properties': {'val': {'type': 'string'}},
          },
      )
      return
    user_val = (
        resume_input.get('val')
        if isinstance(resume_input, dict)
        else resume_input
    )
    yield Event(output=f'Processed: {user_val}')

  # 2. Wrap it as a NodeTool
  input_node.input_schema = DummyRequest
  node_tool = NodeTool(node=input_node, name='my_node_tool')

  # 3. Define the child agent that uses this NodeTool
  child_agent = LlmAgent(
      name='child_agent',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name='my_node_tool',
                  args={},
              ),
              types.Part.from_text(text='Child agent processed.'),
          ]
      ),
      tools=[node_tool],
  )

  # 4. Define the sub-workflow containing the child agent
  sub_workflow = Workflow(
      name='sub_workflow',
      edges=[
          (START, child_agent),
      ],
  )
  sub_workflow.input_schema = DummyRequest

  # 5. Wrap the sub-workflow as a WorkflowTool
  wf_tool = NodeTool(
      node=sub_workflow,
      name='my_wf_tool',
      description='Call sub workflow.',
  )

  # 6. Define the parent agent that calls the WorkflowTool
  parent_agent = LlmAgent(
      name='parent_agent',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name='my_wf_tool',
                  args={},
              ),
              types.Part.from_text(text='Parent agent finished successfully.'),
          ]
      ),
      tools=[wf_tool],
  )

  # 7. Wrap in App and Runner
  app = App(
      name=request.function.__name__,
      root_agent=parent_agent,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  # Turn 1: Run
  events1 = await runner.run_async(testing_utils.get_user_content('Start task'))

  # Assert Turn 1: Expect RequestInput event
  request_input_event = workflow_testing_utils.find_function_call_event(
      events1, REQUEST_INPUT_FUNCTION_CALL_NAME
  )
  assert request_input_event is not None
  args = request_input_event.content.parts[0].function_call.args
  assert args['message'] == 'Give me some input:'

  [interrupt_id] = extract_event_interrupt_ids(request_input_event)
  invocation_id = request_input_event.invocation_id

  # Turn 2: Resume
  user_input = create_request_input_response(interrupt_id, {'val': 'hello'})
  events2 = await runner.run_async(
      new_message=testing_utils.UserContent(user_input),
      invocation_id=invocation_id,
  )

  # Assert Turn 2: Expect completion
  text_responses = [
      event.content.parts[0].text
      for event in events2
      if event.content and event.content.parts and event.content.parts[0].text
  ]
  assert 'Parent agent finished successfully.' in text_responses


@pytest.mark.asyncio
async def test_workflow_as_tool_nested_multi_hitl(
    request: pytest.FixtureRequest,
):
  """Parent LLM agent -> workflow -> LLM agent -> NodeTool(HITL) twice."""

  # 1. Define the deepest node that raises RequestInput
  @node(name='deep_input_node', rerun_on_resume=True)
  def input_node(ctx: Context):
    resume_input_1 = ctx.resume_inputs.get('deep_input_id_1')
    resume_input_2 = ctx.resume_inputs.get('deep_input_id_2')
    if not resume_input_1:
      yield RequestInput(
          interrupt_id='deep_input_id_1',
          message='Give me some input:',
          response_schema={
              'type': 'object',
              'properties': {'val': {'type': 'string'}},
          },
      )
      return
    if not resume_input_2:
      yield RequestInput(
          interrupt_id='deep_input_id_2',
          message='Give me some input:',
          response_schema={
              'type': 'object',
              'properties': {'val': {'type': 'string'}},
          },
      )
      return
    user_val = (
        resume_input_2.get('val')
        if isinstance(resume_input_2, dict)
        else resume_input_2
    )
    yield Event(output=f'Processed: {user_val}')

  # 2. Wrap it as a NodeTool
  input_node.input_schema = DummyRequest
  node_tool = NodeTool(node=input_node, name='my_node_tool')

  # 3. Define the child agent that uses this NodeTool twice
  child_agent = LlmAgent(
      name='child_agent',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name='my_node_tool',
                  args={},
              ),
              types.Part.from_text(text='Child agent finished.'),
          ]
      ),
      tools=[node_tool],
  )

  # 4. Define the sub-workflow containing the child agent
  sub_workflow = Workflow(
      name='sub_workflow',
      edges=[
          (START, child_agent),
      ],
  )
  sub_workflow.input_schema = DummyRequest

  # 5. Wrap the sub-workflow as a WorkflowTool
  wf_tool = NodeTool(
      node=sub_workflow,
      name='my_wf_tool',
      description='Call sub workflow.',
  )

  # 6. Define the parent agent that calls the WorkflowTool
  parent_agent = LlmAgent(
      name='parent_agent',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name='my_wf_tool',
                  args={},
              ),
              types.Part.from_text(text='Parent agent finished successfully.'),
          ]
      ),
      tools=[wf_tool],
  )

  # 7. Wrap in App and Runner
  app = App(
      name=request.function.__name__,
      root_agent=parent_agent,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  # Turn 1: Run -> triggers first HITL
  events1 = await runner.run_async(testing_utils.get_user_content('Start task'))
  request_input_event1 = workflow_testing_utils.find_function_call_event(
      events1, REQUEST_INPUT_FUNCTION_CALL_NAME
  )
  assert request_input_event1 is not None
  [interrupt_id1] = extract_event_interrupt_ids(request_input_event1)
  invocation_id = request_input_event1.invocation_id

  # Turn 2: Resume first HITL -> triggers second HITL
  user_input1 = create_request_input_response(interrupt_id1, {'val': 'hello'})
  events2 = await runner.run_async(
      new_message=testing_utils.UserContent(user_input1),
      invocation_id=invocation_id,
  )

  request_input_event2 = workflow_testing_utils.find_function_call_event(
      events2, REQUEST_INPUT_FUNCTION_CALL_NAME
  )
  assert request_input_event2 is not None
  [interrupt_id2] = extract_event_interrupt_ids(request_input_event2)
  assert interrupt_id1 != interrupt_id2

  # Turn 3: Resume second HITL -> finishes
  user_input2 = create_request_input_response(interrupt_id2, {'val': 'world'})
  events3 = await runner.run_async(
      new_message=testing_utils.UserContent(user_input2),
      invocation_id=invocation_id,
  )

  # Assert Turn 3: Expect completion
  text_responses = [
      event.content.parts[0].text
      for event in events3
      if event.content and event.content.parts and event.content.parts[0].text
  ]
  assert 'Parent agent finished successfully.' in text_responses


@pytest.mark.asyncio
async def test_workflow_as_tool_nested_lro(request: pytest.FixtureRequest):
  """Parent LLM agent -> workflow -> LLM agent -> LRO tool."""

  # 1. Define LRO tool function
  def my_lro_func():
    return None

  # 2. Define child agent with LRO tool
  child_agent = LlmAgent(
      name='child_agent',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name='my_lro_func',
                  args={},
              ),
              types.Part.from_text(text='Child agent finished after LRO.'),
          ]
      ),
      tools=[LongRunningFunctionTool(func=my_lro_func)],
  )

  # 3. Define sub-workflow
  sub_workflow = Workflow(
      name='sub_workflow',
      edges=[
          (START, child_agent),
      ],
  )
  sub_workflow.input_schema = DummyRequest

  # 4. Wrap as WorkflowTool
  wf_tool = NodeTool(
      node=sub_workflow,
      name='my_wf_tool',
      description='Call sub workflow.',
  )

  # 5. Define parent agent
  parent_agent = LlmAgent(
      name='parent_agent',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name='my_wf_tool',
                  args={},
              ),
              types.Part.from_text(text='Parent agent finished successfully.'),
          ]
      ),
      tools=[wf_tool],
  )

  # 6. Wrap in App and Runner
  app = App(
      name=request.function.__name__,
      root_agent=parent_agent,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  # Turn 1: Run -> should pause on LRO
  events1 = await runner.run_async(testing_utils.get_user_content('Start task'))
  assert any(e.long_running_tool_ids for e in events1)

  invocation_id = events1[0].invocation_id
  fc_event = workflow_testing_utils.find_function_call_event(
      events1, 'my_lro_func'
  )
  assert fc_event is not None
  function_call_id = fc_event.content.parts[0].function_call.id

  # Turn 2: Resume with LRO response
  tool_response = testing_utils.UserContent(
      types.Part(
          function_response=types.FunctionResponse(
              id=function_call_id,
              name='my_lro_func',
              response={'result': 'LRO finished'},
          )
      )
  )
  events2 = await runner.run_async(
      new_message=tool_response,
      invocation_id=invocation_id,
  )

  # Assert Turn 2: Expect completion
  text_responses = [
      event.content.parts[0].text
      for event in events2
      if event.content and event.content.parts and event.content.parts[0].text
  ]
  assert 'Parent agent finished successfully.' in text_responses


def test_node_tool_auto_converts_function_node_binding():
  """NodeTool automatically converts FunctionNode parameter_binding to 'node_input'."""

  @node
  def my_func_node(request: str) -> str:
    """A dummy node."""
    return f'Result: {request}'

  # Originally it is 'state' mode by default
  assert my_func_node.parameter_binding == 'state'
  # input_schema is originally None
  assert getattr(my_func_node, 'input_schema', None) is None

  # Wrap it
  tool = NodeTool(node=my_func_node)

  # Check that the wrapped node copy is converted to 'node_input' mode
  assert tool.node.parameter_binding == 'node_input'
  # And input_schema is automatically inferred
  schema = tool.node.input_schema
  assert 'request' in schema['properties']


@pytest.mark.asyncio
async def test_node_tool_primitive_input_schema(request: pytest.FixtureRequest):
  """NodeTool automatically wraps primitive input_schema to object in declaration and unwraps in run."""

  def echo_func(node_input: str):
    yield Event(output=f'Echo: {node_input}')

  sub_workflow = Workflow(
      name='sub_workflow',
      edges=[
          (START, echo_func),
      ],
  )
  sub_workflow.input_schema = str
  tool = NodeTool(node=sub_workflow, name='primitive_tool')

  # 1. Check declaration is wrapped to object schema
  decl = tool._get_declaration()
  assert decl.parameters_json_schema is not None
  assert decl.parameters_json_schema['type'] == 'object'
  assert 'request' in decl.parameters_json_schema['properties']
  assert (
      decl.parameters_json_schema['properties']['request']['type'] == 'string'
  )

  # 2. Run the tool (passing wrapped argument) and check execution
  parent_agent = LlmAgent(
      name='parent_agent',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name='primitive_tool',
                  args={'request': 'hello_world'},
              ),
              types.Part.from_text(text='Finished.'),
          ]
      ),
      tools=[tool],
  )
  app = App(
      name=request.function.__name__,
      root_agent=parent_agent,
  )
  runner = testing_utils.InMemoryRunner(app=app)
  events = await runner.run_async(testing_utils.get_user_content('Run'))

  func_response_events = [
      e
      for e in events
      if e.content and e.content.parts and e.content.parts[0].function_response
  ]
  assert len(func_response_events) == 1
  assert func_response_events[0].content.parts[
      0
  ].function_response.response == {'result': 'Echo: hello_world'}


@pytest.mark.parametrize('has_context', [False, True])
@pytest.mark.asyncio
async def test_node_tool_wraps_zero_argument_function(
    request: pytest.FixtureRequest,
    has_context: bool,
):
  """NodeTool supports FunctionNode taking no arguments or only context."""

  if has_context:

    @node
    def get_constant(ctx: Context) -> str:
      """Returns a constant value."""
      return 'constant_val'

  else:

    @node
    def get_constant() -> str:
      """Returns a constant value."""
      return 'constant_val'

  tool = NodeTool(node=get_constant)
  decl = tool._get_declaration()
  assert decl.name == 'get_constant'
  assert decl.parameters_json_schema is None

  parent_agent = LlmAgent(
      name='parent_agent',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name='get_constant',
                  args={},
              ),
              types.Part.from_text(text='Finished.'),
          ]
      ),
      tools=[get_constant],
  )
  app = App(
      name=f'{request.function.__name__}_{has_context}',
      root_agent=parent_agent,
  )
  runner = testing_utils.InMemoryRunner(app=app)
  events = await runner.run_async(testing_utils.get_user_content('Run'))

  func_response_events = [
      e
      for e in events
      if e.content and e.content.parts and e.content.parts[0].function_response
  ]
  assert len(func_response_events) == 1
  assert func_response_events[0].content.parts[
      0
  ].function_response.response == {'result': 'constant_val'}


@pytest.mark.parametrize('tool_confirmed', [True, False])
@pytest.mark.asyncio
async def test_workflow_as_tool_nested_tool_confirmation(
    request: pytest.FixtureRequest, tool_confirmed: bool
):
  """Workflow-as-a-tool pauses on nested tool confirmation and resumes after user decision.

  Setup:
    - Parent agent calls a WorkflowTool wrapping an inner workflow.
    - Inner workflow runs a child agent that calls a tool requiring
    confirmation.
  Act:
    - Turn 1: Run task. Child agent requests confirmation, pausing execution.
    - Turn 2: User responds to the confirmation request.
  Assert:
    - Turn 1: adk_request_confirmation function call event is yielded on
    sub-branch.
    - Turn 2: Confirmed tool executes (or rejection is handled), and parent
    finishes.
  """
  tool_executed = False

  def my_sensitive_action(action: str) -> dict[str, str]:
    nonlocal tool_executed
    tool_executed = True
    return {'result': f'Executed: {action}'}

  child_agent = LlmAgent(
      name='child_agent',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name='my_sensitive_action',
                  args={'action': 'perform_transfer'},
              ),
              types.Part.from_text(
                  text=(
                      'Child agent executed action successfully.'
                      if tool_confirmed
                      else 'Child agent handled rejection gracefully.'
                  )
              ),
          ]
      ),
      tools=[
          FunctionTool(
              func=my_sensitive_action,
              require_confirmation=True,
          )
      ],
  )

  sub_workflow = Workflow(
      name='sub_workflow',
      edges=[(START, child_agent)],
  )
  sub_workflow.input_schema = DummyRequest

  wf_tool = NodeTool(
      node=sub_workflow,
      name='my_wf_tool',
      description='Call sub workflow.',
  )

  parent_agent = LlmAgent(
      name='parent_agent',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name='my_wf_tool',
                  args={},
              ),
              types.Part.from_text(text='Parent agent finished successfully.'),
          ]
      ),
      tools=[wf_tool],
  )

  app = App(
      name=f'{request.function.__name__}_{tool_confirmed}',
      root_agent=parent_agent,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  # Turn 1: Run -> should pause and request confirmation
  events1 = await runner.run_async(testing_utils.get_user_content('Start task'))

  fc_event = workflow_testing_utils.find_function_call_event(
      events1, REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
  )
  assert fc_event is not None, 'Did not find confirmation request event'
  confirmation_fc = [
      p.function_call
      for p in fc_event.content.parts
      if p.function_call
      and p.function_call.name == REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
  ][0]
  assert not tool_executed
  assert 'my_wf_tool@' in fc_event.branch

  invocation_id = events1[0].invocation_id
  confirmation_call_id = confirmation_fc.id

  # Turn 2: User responds to tool confirmation
  user_confirmation = testing_utils.UserContent(
      types.Part(
          function_response=types.FunctionResponse(
              id=confirmation_call_id,
              name=REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
              response={'confirmed': tool_confirmed},
          )
      )
  )
  events2 = await runner.run_async(
      new_message=user_confirmation,
      invocation_id=invocation_id,
  )

  if tool_confirmed:
    assert tool_executed, 'Tool should have executed after confirmation'
  else:
    assert not tool_executed, 'Tool should not execute when rejected'

  text_responses = [
      p.text
      for e in events2
      if e.content and e.content.parts
      for p in e.content.parts
      if p.text
  ]
  assert 'Parent agent finished successfully.' in text_responses


@pytest.mark.asyncio
async def test_concurrent_node_tool_isolation(request: pytest.FixtureRequest):
  """Concurrent calls to the same NodeTool maintain isolated branch execution and events.

  Setup:
    - Parent agent configured with a NodeTool wrapping a workflow.
  Act:
    - Model emits two parallel function calls to the same NodeTool in one turn.
  Assert:
    - Each call runs on a separate sub-branch scoped by its function call ID.
    - Intermediate events are isolated to their respective sub-branches.
    - Function responses correctly match their corresponding call IDs.
  """

  class ItemRequest(BaseModel):
    item_id: str

  def process_item(node_input: dict[str, Any]):
    yield Event(output=f'Step 1 for {node_input["item_id"]}')

  sub_workflow = Workflow(
      name='process_workflow',
      edges=[(START, process_item)],
  )
  sub_workflow.input_schema = ItemRequest

  proc_tool = NodeTool(
      node=sub_workflow,
      name='process_tool',
      description='Process an item.',
  )

  parent_agent = LlmAgent(
      name='parent_agent',
      model=testing_utils.MockModel.create(
          responses=[
              # Turn 1: parallel function calls to the SAME tool
              [
                  types.Part(
                      function_call=types.FunctionCall(
                          name='process_tool',
                          args={'item_id': 'alpha'},
                          id='fc_alpha',
                      )
                  ),
                  types.Part(
                      function_call=types.FunctionCall(
                          name='process_tool',
                          args={'item_id': 'beta'},
                          id='fc_beta',
                      )
                  ),
              ],
              # Turn 2: final model response after both tools return
              types.Part.from_text(text='Finished processing alpha and beta.'),
          ]
      ),
      tools=[proc_tool],
  )

  app = App(
      name=request.function.__name__,
      root_agent=parent_agent,
  )
  runner = testing_utils.InMemoryRunner(app=app)

  events = await runner.run_async(
      testing_utils.get_user_content('Process alpha and beta')
  )

  # Verify intermediate events have distinct branches
  intermediate_events = [
      e for e in events if e.output and 'Step 1 for' in str(e.output)
  ]
  assert len(intermediate_events) == 2

  alpha_events = [e for e in intermediate_events if 'alpha' in str(e.output)]
  beta_events = [e for e in intermediate_events if 'beta' in str(e.output)]
  assert len(alpha_events) == 1
  assert len(beta_events) == 1

  assert 'process_tool@fc_alpha' in alpha_events[0].branch
  assert 'process_tool@fc_beta' in beta_events[0].branch
  assert alpha_events[0].branch != beta_events[0].branch

  # Verify function responses
  fr_events = [e for e in events if e.get_function_responses()]
  fr_map = {
      fr.id: fr.response for e in fr_events for fr in e.get_function_responses()
  }
  assert fr_map['fc_alpha'] == {'result': 'Step 1 for alpha'}
  assert fr_map['fc_beta'] == {'result': 'Step 1 for beta'}

  # Verify parent agent final text
  text_responses = [
      p.text
      for e in events
      if e.content and e.content.parts
      for p in e.content.parts
      if p.text
  ]
  assert 'Finished processing alpha and beta.' in text_responses


@pytest.mark.asyncio
async def test_node_tool_returns_structured_dict(
    request: pytest.FixtureRequest,
):
  """NodeTool returns structured dictionary from wrapped @node function."""

  class UserProfileInput(BaseModel):
    user_id: str

  @node
  def get_user_profile(user_id: str) -> dict[str, Any]:
    return {'id': user_id, 'role': 'admin'}

  get_user_profile.input_schema = UserProfileInput
  user_tool = NodeTool(node=get_user_profile, name='get_user_profile')

  parent_agent = LlmAgent(
      name='parent_agent',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name='get_user_profile',
                  args={'user_id': 'user_123'},
              ),
              types.Part.from_text(text='Received user profile.'),
          ]
      ),
      tools=[user_tool],
  )
  app = App(
      name=request.function.__name__,
      root_agent=parent_agent,
  )
  runner = testing_utils.InMemoryRunner(app=app)

  events = await runner.run_async(
      testing_utils.get_user_content('Lookup profile')
  )

  function_responses = [fr for e in events for fr in e.get_function_responses()]
  assert len(function_responses) == 1
  assert function_responses[0].response == {'id': 'user_123', 'role': 'admin'}


@pytest.mark.asyncio
async def test_function_node_with_arguments_as_tool_in_llm_agent(
    request: pytest.FixtureRequest,
):
  """FunctionNode with arguments is automatically adapted and executed as an LlmAgent tool."""

  @node
  def calculate_sum(x: int, y: int) -> int:
    """Calculates the sum of two integers.

    Args:
      x: The first integer.
      y: The second integer.
    """
    return x + y

  # Given an LlmAgent configured with the @node directly in tools
  agent = LlmAgent(
      name='math_agent',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name='calculate_sum',
                  args={'x': 3, 'y': 5},
              ),
              types.Part.from_text(text='The sum is 8.'),
          ]
      ),
      tools=[calculate_sum],
  )

  # When the agent runs a turn triggering the tool call
  app = App(
      name=request.function.__name__,
      root_agent=agent,
  )
  runner = testing_utils.InMemoryRunner(app=app)
  events = await runner.run_async(
      testing_utils.get_user_content('Calculate 3 + 5')
  )

  # Then the tool response event contains the computed result
  func_response_events = [
      e
      for e in events
      if e.content and e.content.parts and e.content.parts[0].function_response
  ]
  assert len(func_response_events) == 1
  assert func_response_events[0].content.parts[
      0
  ].function_response.response == {'result': 8}


def test_node_tool_infers_schema_from_function_node():
  """NodeTool automatically infers declaration and parameter schema from FunctionNode."""

  def calculate(x: int, y: int) -> int:
    """Calculates the sum of two integers.

    Args:
      x: The first integer.
      y: The second integer.
    """
    return x + y

  fn_node = FunctionNode(func=calculate, name='calc')
  tool = NodeTool(node=fn_node)
  decl = tool._get_declaration()

  assert decl is not None
  assert decl.name == 'calc'
  assert 'Calculates the sum' in (decl.description or '')
  assert decl.parameters_json_schema is not None
  assert 'x' in decl.parameters_json_schema['properties']
  assert 'y' in decl.parameters_json_schema['properties']
  assert decl.parameters_json_schema['required'] == ['x', 'y']


def test_node_tool_declaration_with_pydantic_schemas_and_overrides():
  """NodeTool generates FunctionDeclaration from input_schema and output_schema and respects overrides."""

  class QueryInput(BaseModel):
    query: str

  class QueryResult(BaseModel):
    result: str

  class CustomNode(BaseNode):

    async def _run_impl(self, *, ctx, node_input):
      yield node_input

  node_instance = CustomNode(
      name='backend_node',
      description='Original description',
      input_schema=QueryInput,
      output_schema=QueryResult,
  )
  tool = NodeTool(
      node=node_instance,
      name='custom_tool_alias',
      description='Custom tool description',
  )
  decl = tool._get_declaration()

  assert decl is not None
  assert decl.name == 'custom_tool_alias'
  assert decl.description == 'Custom tool description'
  assert decl.parameters_json_schema is not None
  assert 'query' in decl.parameters_json_schema['properties']
  assert decl.response_json_schema is not None
  assert 'result' in decl.response_json_schema['properties']


@pytest.mark.parametrize('resumable', [False, True])
@pytest.mark.parametrize('node_result', [3, 0, '', {}])
@pytest.mark.asyncio
async def test_node_tool_synchronous_result_answers_the_call(
    resumable: bool, node_result: Any
):
  """A node tool that returns right away is not treated as long-running.

  The model's call event is not flagged as a long-running pause, and even a
  falsy result is answered with a function response so the agent continues.
  """

  def add(a: int, b: int) -> Any:
    del a, b
    return node_result

  agent = LlmAgent(
      name='agent',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(name='add', args={'a': 1, 'b': 2}),
              types.Part.from_text(text='done'),
          ]
      ),
      tools=[FunctionNode(func=add)],
  )
  app = App(
      name='test_app',
      root_agent=agent,
      resumability_config=(
          ResumabilityConfig(is_resumable=True) if resumable else None
      ),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  events = await runner.run_async('go')

  call_event = next(e for e in events if e.get_function_calls())
  assert not call_event.long_running_tool_ids
  assert not call_event.is_final_response()
  responses = [fr.response for e in events for fr in e.get_function_responses()]
  expected_response = (
      node_result if isinstance(node_result, dict) else {'result': node_result}
  )
  assert responses == [expected_response]
  texts = [
      part.text
      for e in events
      if e.content and e.content.parts
      for part in e.content.parts
      if part.text
  ]
  assert texts == ['done']


def _function_responses(events: list[Event]) -> list[Any]:
  return [
      part.function_response.response
      for event in events
      if event.content and event.content.parts
      for part in event.content.parts
      if part.function_response
  ]


def _texts(events: list[Event]) -> list[str]:
  return [
      part.text
      for event in events
      if event.content and event.content.parts
      for part in event.content.parts
      if part.text
  ]


def _runner_calling(
    workflow: Workflow,
    args: dict[str, Any],
    *,
    resumable: bool = False,
    check_invariants: bool = True,
) -> testing_utils.InMemoryRunner:
  """A runner whose agent calls ``workflow`` as a tool, then answers 'done'."""
  agent = LlmAgent(
      name='agent',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(name=workflow.name, args=args),
              'done',
          ]
      ),
      tools=[workflow],
  )
  app = App(
      name='test_app',
      root_agent=agent,
      resumability_config=(
          ResumabilityConfig(is_resumable=True) if resumable else None
      ),
  )
  return testing_utils.InMemoryRunner(
      app=app, check_invariants=check_invariants
  )


@pytest.mark.parametrize('resumable', [False, True])
@pytest.mark.parametrize('last_step', ['function', 'workflow', 'run_node'])
async def test_workflow_tool_that_finishes_without_output_answers_the_call(
    resumable: bool, last_step: str
):
  """The agent goes on when its workflow tool's last step returns nothing."""

  def find() -> str:
    return 'found'

  def save() -> None:
    return None

  @node(rerun_on_resume=True)
  async def run_inner(ctx: Context) -> Any:
    return await ctx.run_node(Workflow(name='inner', edges=[(START, save)]))

  last = {
      'function': save,
      'workflow': Workflow(name='nested', edges=[(START, save)]),
      'run_node': run_inner,
  }[last_step]
  workflow = Workflow(name='find_and_save', edges=[(START, find), (find, last)])
  runner = _runner_calling(workflow, {}, resumable=resumable)

  events = await runner.run_async('go')

  assert _function_responses(events) == [{'result': None}]
  assert _texts(events) == ['done']


@pytest.mark.parametrize('resumable', [False, True])
async def test_workflow_tool_that_pauses_then_finishes_without_output_answers_the_call(
    resumable: bool,
):
  """The user's answer resumes the workflow, and then the agent goes on."""

  @node(rerun_on_resume=True)
  async def ask(ctx: Context):
    if 'ok' not in ctx.resume_inputs:
      yield RequestInput(interrupt_id='ok', message='Save it?')
      return
    yield 'yes'

  def save() -> None:
    return None

  workflow = Workflow(name='ask_and_save', edges=[(START, ask), (ask, save)])
  runner = _runner_calling(workflow, {}, resumable=resumable)
  events = await runner.run_async('go')
  assert _function_responses(events) == []

  events = await runner.run_async(
      testing_utils.UserContent(
          create_request_input_response('ok', {'text': 'yes'})
      )
  )

  assert {'result': None} in _function_responses(events)
  assert _texts(events) == ['done']


async def test_workflow_tool_answers_once_a_waiting_node_got_all_it_needs():
  """Only a node's latest run decides whether the workflow is still waiting."""
  received = []

  def first() -> str:
    return 'a'

  def second() -> str:
    return 'b'

  @node
  async def collect(node_input: str):
    received.append(node_input)
    if len(received) == 2:
      yield Event(output='both')

  collect.wait_for_output = True

  def save() -> None:
    return None

  workflow = Workflow(
      name='collect_and_save',
      edges=[
          (START, (first, second)),
          (first, collect),
          (second, collect),
          (collect, save),
      ],
  )
  runner = _runner_calling(workflow, {})

  events = await runner.run_async('go')

  assert sorted(received) == ['a', 'b']
  assert _function_responses(events) == [{'result': None}]
  assert _texts(events) == ['done']


@pytest.mark.parametrize('resumable', [False, True])
@pytest.mark.parametrize(
    'place', ['node', 'nested_workflow', 'run_node', 'run_node_raise_on_wait']
)
async def test_workflow_tool_with_a_waiting_task_agent_leaves_the_call_open(
    resumable: bool, place: str
):
  """The agent stops when a task agent inside the workflow asks the user."""
  task_agent = LlmAgent(
      name='task_agent',
      model=testing_utils.MockModel.create(responses=['What is your zip?']),
      mode='task',
  )

  @node(rerun_on_resume=True)
  async def driver(ctx: Context, node_input: str) -> Any:
    return await ctx.run_node(
        task_agent,
        node_input=node_input,
        raise_on_wait=place == 'run_node_raise_on_wait',
    )

  step = {
      'node': task_agent,
      'nested_workflow': Workflow(name='nested', edges=[(START, task_agent)]),
  }.get(place, driver)
  workflow = Workflow(name='ask_zip', edges=[(START, step)])
  # The checker expects every call to be answered, unless an interrupt is open.
  runner = _runner_calling(
      workflow, {'request': 'go'}, resumable=resumable, check_invariants=False
  )

  events = await runner.run_async('go')

  assert _function_responses(events) == []
  assert _texts(events) == ['What is your zip?']


async def test_workflow_tool_waits_for_a_task_agent_in_a_nested_agents_tool():
  """A question from a tool of the workflow's own agent also stops the caller."""
  task_agent = LlmAgent(
      name='task_agent',
      model=testing_utils.MockModel.create(responses=['What is your zip?']),
      mode='task',
  )
  helper = LlmAgent(
      name='helper',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name='ask_zip', args={'request': 'go'}
              ),
              'helper done',
          ]
      ),
      mode='single_turn',
      tools=[Workflow(name='ask_zip', edges=[(START, task_agent)])],
  )
  workflow = Workflow(name='delegate', edges=[(START, helper)])
  # The checker expects every call to be answered, unless an interrupt is open.
  runner = _runner_calling(workflow, {'request': 'go'}, check_invariants=False)

  events = await runner.run_async('go')

  assert _function_responses(events) == []
  assert _texts(events) == ['What is your zip?']


async def test_aborted_workflow_tool_is_not_answered_as_finished():
  """A workflow stopped by an abort did not finish without output."""

  def stop(ctx: Context) -> None:
    ctx._invocation_context.abort()  # pylint: disable=protected-access

  def save() -> None:
    return None

  workflow = Workflow(name='stop_early', edges=[(START, stop), (stop, save)])
  runner = _runner_calling(workflow, {})

  events = await runner.run_async('go')

  assert _function_responses(events) == [
      {'error': 'Invocation was aborted by client.'}
  ]


class _TypedInput(BaseModel):
  x: int


@pytest.mark.asyncio
async def test_node_tool_validation_error_returns_error_dict(
    request: pytest.FixtureRequest,
):
  """Invalid LLM args yield an {'error': ...} response, like FunctionTool."""

  def typed(node_input: _TypedInput) -> int:
    return node_input.x

  typed_node = FunctionNode(func=typed)
  typed_node.input_schema = _TypedInput
  agent = LlmAgent(
      name='agent',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(name='typed', args={'x': 'abc'}),
              types.Part.from_text(text='done'),
          ]
      ),
      tools=[typed_node],
  )
  runner = testing_utils.InMemoryRunner(
      app=App(name=request.function.__name__, root_agent=agent)
  )

  events = await runner.run_async(testing_utils.get_user_content('go'))

  responses = _function_responses(events)
  assert len(responses) == 1
  assert set(responses[0]) == {'error'}
  assert 'argument validation errors' in responses[0]['error']


@pytest.mark.asyncio
async def test_node_tool_function_node_validation_error_returns_error_dict(
    request: pytest.FixtureRequest,
):
  """FunctionNode tool returns {'error': ...} when arguments fail validation."""

  def calculate(x: int) -> int:
    return x

  calc_node = FunctionNode(func=calculate)
  agent = LlmAgent(
      name='agent',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name='calculate', args={'x': 'abc'}
              ),
              types.Part.from_text(text='done'),
          ]
      ),
      tools=[calc_node],
  )
  runner = testing_utils.InMemoryRunner(
      app=App(name=request.function.__name__, root_agent=agent)
  )

  events = await runner.run_async(testing_utils.get_user_content('go'))

  responses = _function_responses(events)
  assert len(responses) == 1
  assert set(responses[0]) == {'error'}
  assert 'argument validation errors' in responses[0]['error']


@pytest.mark.asyncio
async def test_node_tool_failure_reaches_on_tool_error_callback(
    request: pytest.FixtureRequest,
):
  """A failing node surfaces its original error to on_tool_error callbacks."""
  seen_errors: list[Exception] = []

  def boom(x: int) -> int:
    raise ValueError(f'kaboom {x}')

  def on_tool_error(tool, args, tool_context, error):
    seen_errors.append(error)
    return {'handled': True}

  agent = LlmAgent(
      name='agent',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(name='boom', args={'x': 1}),
              types.Part.from_text(text='done'),
          ]
      ),
      tools=[FunctionNode(func=boom)],
      on_tool_error_callback=on_tool_error,
  )
  runner = testing_utils.InMemoryRunner(
      app=App(name=request.function.__name__, root_agent=agent)
  )

  events = await runner.run_async(testing_utils.get_user_content('go'))

  assert len(seen_errors) == 1
  assert isinstance(seen_errors[0], ValueError)
  assert str(seen_errors[0]) == 'kaboom 1'
  assert _function_responses(events) == [{'handled': True}]


@pytest.mark.asyncio
async def test_node_tool_unhandled_failure_propagates(
    request: pytest.FixtureRequest,
):
  """Without on_tool_error, a node failure propagates like a FunctionTool's."""

  def boom(x: int) -> int:
    raise ValueError(f'kaboom {x}')

  agent = LlmAgent(
      name='agent',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(name='boom', args={'x': 1}),
              types.Part.from_text(text='done'),
          ]
      ),
      tools=[FunctionNode(func=boom)],
  )
  runner = testing_utils.InMemoryRunner(
      app=App(name=request.function.__name__, root_agent=agent)
  )

  with pytest.raises(ValueError, match='kaboom 1'):
    await runner.run_async(testing_utils.get_user_content('go'))


@pytest.mark.asyncio
async def test_node_tool_function_node_none_arg_for_non_optional_returns_error_dict(
    request: pytest.FixtureRequest,
):
  """Passing None to a non-optional parameter returns validation error dict."""

  def calculate(x: int) -> int:
    return x

  calc_node = FunctionNode(func=calculate)
  agent = LlmAgent(
      name='agent',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(name='calculate', args={'x': None}),
              types.Part.from_text(text='done'),
          ]
      ),
      tools=[calc_node],
  )
  runner = testing_utils.InMemoryRunner(
      app=App(name=request.function.__name__, root_agent=agent)
  )

  events = await runner.run_async(testing_utils.get_user_content('go'))

  responses = _function_responses(events)
  assert len(responses) == 1
  assert set(responses[0]) == {'error'}
  assert 'argument validation errors' in responses[0]['error']


@pytest.mark.asyncio
async def test_node_tool_function_node_missing_node_input_param_returns_error_dict(
    request: pytest.FixtureRequest,
):
  """Missing a required node_input parameter returns validation error dict."""

  def process(node_input: str) -> str:
    return node_input

  proc_node = FunctionNode(func=process)
  agent = LlmAgent(
      name='agent',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(name='process', args={}),
              types.Part.from_text(text='done'),
          ]
      ),
      tools=[proc_node],
  )
  runner = testing_utils.InMemoryRunner(
      app=App(name=request.function.__name__, root_agent=agent)
  )

  events = await runner.run_async(testing_utils.get_user_content('go'))

  responses = _function_responses(events)
  assert len(responses) == 1
  assert set(responses[0]) == {'error'}
  assert 'argument validation errors' in responses[0]['error']
  assert 'Missing value for parameter "node_input"' in responses[0]['error']


@pytest.mark.asyncio
async def test_node_tool_non_dict_input_schema_happy_path(
    request: pytest.FixtureRequest,
):
  """FunctionNode tool with non-dict input_schema successfully coerces node_input."""

  def typed(node_input: _TypedInput) -> int:
    return node_input.x * 2

  typed_node = FunctionNode(func=typed)
  typed_node.input_schema = _TypedInput
  agent = LlmAgent(
      name='agent',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(name='typed', args={'x': 21}),
              types.Part.from_text(text='done'),
          ]
      ),
      tools=[typed_node],
  )
  runner = testing_utils.InMemoryRunner(
      app=App(name=request.function.__name__, root_agent=agent)
  )

  events = await runner.run_async(testing_utils.get_user_content('go'))

  responses = _function_responses(events)
  assert responses == [{'result': 42}]


@pytest.mark.asyncio
async def test_node_tool_skip_summarization_returns_workflow_output_directly(
    request: pytest.FixtureRequest,
):
  """Setting ctx.actions.skip_summarization=True inside a workflow node tool emits output directly as final text without a second LLM turn."""

  def run_parallel_report(node_input: GreetRequest, ctx: Context) -> str:
    ctx.actions.skip_summarization = True
    return f'Exact workflow report for {node_input.request}'

  sub_workflow = Workflow(
      name='report_workflow',
      description='Generates an exact report.',
      input_schema=GreetRequest,
      edges=[(START, run_parallel_report)],
  )

  mock_model = testing_utils.MockModel.create(
      responses=[
          types.Part.from_function_call(
              name='report_workflow',
              args={'request': 'Project X'},
          ),
          types.Part.from_text(
              text='Should never be reached because summarization is skipped.'
          ),
      ]
  )

  parent_agent = LlmAgent(
      name='parent_agent',
      model=mock_model,
      tools=[sub_workflow],
  )

  app = App(name=request.function.__name__, root_agent=parent_agent)
  runner = testing_utils.InMemoryRunner(app=app)

  events = await runner.run_async(testing_utils.get_user_content('Report X'))

  parent_final_events = [
      e for e in events if e.author == 'parent_agent' and e.is_final_response()
  ]
  assert len(parent_final_events) == 1
  last_event = events[-1]
  assert last_event == parent_final_events[0]
  assert last_event.actions.skip_summarization is True
  assert any(p.function_response for p in last_event.content.parts)
  text_parts = [p.text for p in last_event.content.parts if p.text]
  assert text_parts == ['Exact workflow report for Project X']
  assert len(mock_model.requests) == 1


@pytest.mark.asyncio
async def test_function_node_tool_skip_summarization_returns_output_directly(
    request: pytest.FixtureRequest,
):
  """Setting ctx.actions.skip_summarization=True inside a @node tool emits output directly as final text."""

  @node
  def generate_report(project: str, ctx: Context) -> str:
    """Generates a report for a project."""
    ctx.actions.skip_summarization = True
    return f'Report for {project}: Ready'

  mock_model = testing_utils.MockModel.create(
      responses=[
          types.Part.from_function_call(
              name='generate_report',
              args={'project': 'Apollo'},
          ),
          types.Part.from_text(
              text='Should never be reached because summarization is skipped.'
          ),
      ]
  )

  parent_agent = LlmAgent(
      name='parent_agent',
      model=mock_model,
      tools=[generate_report],
  )

  app = App(name=request.function.__name__, root_agent=parent_agent)
  runner = testing_utils.InMemoryRunner(app=app)

  events = await runner.run_async(
      testing_utils.get_user_content('Report Apollo')
  )

  last_event = events[-1]
  assert last_event.author == 'parent_agent'
  assert last_event.is_final_response()
  assert last_event.actions.skip_summarization is True
  text_parts = [p.text for p in last_event.content.parts if p.text]
  assert text_parts == ['Report for Apollo: Ready']
  assert len(mock_model.requests) == 1


@pytest.mark.asyncio
async def test_single_turn_workflow_agent_keeps_tool_response_after_tool_messages(
    request: pytest.FixtureRequest,
):
  """A single_turn agent in a Workflow keeps its turn when a NodeTool publishes messages."""

  @node
  async def analyze(query: str):
    yield Event(message=f'Starting {query}...')
    yield Event(message=f'Finished {query}.')
    yield {'rows': 42}

  mock_model = testing_utils.MockModel.create(
      responses=[
          types.Part.from_function_call(
              name='analyze', args={'query': 'sales'}
          ),
          types.Part.from_text(text='All done.'),
      ]
  )
  worker = LlmAgent(
      name='worker', model=mock_model, tools=[NodeTool(node=analyze)]
  )
  app = App(
      name=request.function.__name__,
      root_agent=Workflow(name='wf', edges=[(START, worker)]),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  await runner.run_async(testing_utils.get_user_content('run sales'))

  assert len(mock_model.requests) == 2
  second_req = mock_model.requests[1].contents
  parts = [p for c in second_req for p in c.parts or []]
  assert any(p.text and 'run sales' in p.text for p in parts)
  assert any(
      p.function_call and p.function_call.name == 'analyze' for p in parts
  )
  assert any(
      p.function_response and p.function_response.response == {'rows': 42}
      for p in parts
  )
  assert '] said:' not in str(second_req)
  assert 'Finished sales' not in str(second_req)


@pytest.mark.asyncio
async def test_root_agent_excludes_fan_out_messages_from_node_tool_workflow(
    request: pytest.FixtureRequest,
):
  """Messages from fan-out branches inside a NodeTool workflow stay out of the caller's next turn."""

  @node
  async def branch_a():
    yield Event(message='Branch A progress')
    yield {'a': 1}

  @node
  async def branch_b():
    yield Event(message='Branch B progress')
    yield {'b': 2}

  def combine(node_input: dict[str, Any]):
    yield Event(
        output=node_input['branch_a']['a'] + node_input['branch_b']['b']
    )

  join = JoinNode(name='join')
  sub_wf = Workflow(
      name='sub_wf',
      edges=[
          (START, branch_a),
          (START, branch_b),
          (branch_a, join),
          (branch_b, join),
          (join, combine),
      ],
  )
  sub_wf.input_schema = DummyRequest
  fan_out_tool = NodeTool(
      node=sub_wf, name='fan_out_tool', description='Runs two branches.'
  )
  mock_model = testing_utils.MockModel.create(
      responses=[
          types.Part.from_function_call(name='fan_out_tool', args={}),
          types.Part.from_text(text='Done.'),
          types.Part.from_text(text='Still done.'),
      ]
  )
  parent = LlmAgent(name='parent', model=mock_model, tools=[fan_out_tool])
  app = App(name=request.function.__name__, root_agent=parent)
  runner = testing_utils.InMemoryRunner(app=app)

  events = await runner.run_async(testing_utils.get_user_content('run it'))

  nested_leaves = {
      e.branch.split('.')[-1] for e in events if e.branch and '.' in e.branch
  }
  assert {'branch_a@1', 'branch_b@1'} <= nested_leaves

  await runner.run_async(testing_utils.get_user_content('and now?'))

  assert len(mock_model.requests) == 3
  next_turn_req = str(mock_model.requests[2].contents)
  assert 'Branch A progress' not in next_turn_req
  assert 'Branch B progress' not in next_turn_req
  parts = [p for c in mock_model.requests[2].contents for p in c.parts or []]
  assert any(
      p.function_response and p.function_response.response == {'result': 3}
      for p in parts
  )


@pytest.mark.asyncio
async def test_agent_inside_node_tool_keeps_its_own_tool_history(
    request: pytest.FixtureRequest,
):
  """An agent running on a NodeTool's branch still sees its own function calls."""

  def add(a: int, b: int) -> int:
    """Adds two numbers."""
    return a + b

  inner_model = testing_utils.MockModel.create(
      responses=[
          types.Part.from_function_call(name='add', args={'a': 1, 'b': 2}),
          types.Part.from_text(text='The sum is 3.'),
      ]
  )
  inner = LlmAgent(name='inner', model=inner_model, tools=[add])
  sub_wf = Workflow(name='sub_wf', edges=[(START, inner)])
  sub_wf.input_schema = DummyRequest
  sub_wf_tool = NodeTool(
      node=sub_wf, name='sub_wf_tool', description='Adds numbers.'
  )
  parent = LlmAgent(
      name='parent',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name='sub_wf_tool', args={'request': 'add 1 and 2'}
              ),
              types.Part.from_text(text='Done.'),
          ]
      ),
      tools=[sub_wf_tool],
  )
  app = App(name=request.function.__name__, root_agent=parent)
  runner = testing_utils.InMemoryRunner(app=app)

  await runner.run_async(testing_utils.get_user_content('add 1 and 2'))

  assert len(inner_model.requests) == 2
  first_content = inner_model.requests[0].contents[0]
  assert first_content.role == 'user'
  assert 'add 1 and 2' in str(first_content)
  assert '] said:' not in str(first_content)
  second_parts = [
      p for c in inner_model.requests[1].contents for p in c.parts or []
  ]
  assert any(
      p.function_call and p.function_call.name == 'add' for p in second_parts
  )
  assert any(
      p.function_response and p.function_response.response == {'result': 3}
      for p in second_parts
  )


@pytest.mark.asyncio
async def test_node_tool_repeated_calls_do_not_share_resume_input(
    request: pytest.FixtureRequest,
):
  """A second call of the same NodeTool pauses for its own input instead of reusing the first call's resume input."""

  async def ask_and_analyze(ctx: Context, query: str):
    clarification = ctx.resume_inputs.get('clarify_region')
    if clarification is None:
      yield RequestInput(
          interrupt_id='clarify_region', message=f'Which region for {query}?'
      )
      return
    yield {'query': query, 'region': clarification['text']}

  tool = NodeTool(FunctionNode(func=ask_and_analyze, name='ask_and_analyze'))
  parent_agent = LlmAgent(
      name='parent_agent',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name='ask_and_analyze', args={'query': 'sales'}
              ),
              types.Part.from_function_call(
                  name='ask_and_analyze', args={'query': 'marketing'}
              ),
              types.Part.from_text(text='Both analyzed.'),
          ]
      ),
      tools=[tool],
  )
  app = App(
      name=request.function.__name__,
      root_agent=parent_agent,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  events1 = await runner.run_async(testing_utils.get_user_content('start'))
  req1 = workflow_testing_utils.find_function_call_event(
      events1, REQUEST_INPUT_FUNCTION_CALL_NAME
  )
  [req1_interrupt_id] = extract_event_interrupt_ids(req1)
  events2 = await runner.run_async(
      new_message=testing_utils.UserContent(
          create_request_input_response(req1_interrupt_id, {'text': 'APAC'})
      ),
      invocation_id=req1.invocation_id,
  )
  req2 = workflow_testing_utils.find_function_call_event(
      events2, REQUEST_INPUT_FUNCTION_CALL_NAME
  )

  assert req2 is not None
  assert req1.node_info.path != req2.node_info.path
  responses2 = [
      p.function_response.response
      for e in events2
      for p in (e.content.parts if e.content and e.content.parts else [])
      if p.function_response and p.function_response.name == 'ask_and_analyze'
  ]
  assert responses2 == [{'query': 'sales', 'region': 'APAC'}]


@pytest.mark.asyncio
async def test_node_tool_infers_workflow_schema_from_typed_start_node(
    request: pytest.FixtureRequest,
):
  """NodeTool infers a Workflow's input_schema from its START successor node."""

  def format_user(node_input: UserInfo) -> str:
    return f'{node_input.name}:{node_input.age}'

  wf = Workflow(name='format_user_wf', edges=[(START, format_user)])
  tool = NodeTool(node=wf)
  decl = tool._get_declaration()

  assert decl is not None
  assert decl.parameters_json_schema is not None
  assert 'name' in decl.parameters_json_schema['properties']
  assert 'age' in decl.parameters_json_schema['properties']
  assert wf.input_schema is None

  parent_agent = LlmAgent(
      name='parent_agent',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name='format_user_wf', args={'name': 'Alice', 'age': 30}
              ),
              types.Part.from_text(text='Done.'),
          ]
      ),
      tools=[wf],
  )
  runner = testing_utils.InMemoryRunner(
      app=App(name=request.function.__name__, root_agent=parent_agent)
  )
  events = await runner.run_async(testing_utils.get_user_content('run'))
  responses = [
      p.function_response.response
      for e in events
      for p in (e.content.parts if e.content and e.content.parts else [])
      if p.function_response and p.function_response.name == 'format_user_wf'
  ]
  assert responses == [{'result': 'Alice:30'}]


@pytest.mark.asyncio
async def test_node_tool_infers_zero_arg_workflow(
    request: pytest.FixtureRequest,
):
  """NodeTool allows a Workflow whose START node does not consume node_input."""

  def step_one(ctx: Context) -> str:
    del ctx
    return 'zero_arg_ok'

  wf = Workflow(name='zero_arg_wf', edges=[(START, step_one)])
  tool = NodeTool(node=wf)
  decl = tool._get_declaration()

  assert decl is not None
  assert decl.parameters_json_schema is None

  parent_agent = LlmAgent(
      name='parent_agent',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(name='zero_arg_wf', args={}),
              types.Part.from_text(text='Done.'),
          ]
      ),
      tools=[wf],
  )
  runner = testing_utils.InMemoryRunner(
      app=App(name=request.function.__name__, root_agent=parent_agent)
  )
  events = await runner.run_async(testing_utils.get_user_content('run'))
  responses = [
      p.function_response.response
      for e in events
      for p in (e.content.parts if e.content and e.content.parts else [])
      if p.function_response and p.function_response.name == 'zero_arg_wf'
  ]
  assert responses == [{'result': 'zero_arg_ok'}]


def test_node_tool_infers_workflow_schema_from_agent_start_node():
  """NodeTool infers a string request schema when a Workflow starts with an LlmAgent."""
  agent_wf = Workflow(
      name='agent_wf',
      edges=[(START, LlmAgent(name='child', model='gemini-2.5-flash'))],
  )
  decl = NodeTool(node=agent_wf)._get_declaration()

  assert decl is not None
  assert decl.parameters_json_schema == {
      'type': 'object',
      'properties': {'request': {'type': 'string'}},
      'required': ['request'],
  }


def test_node_tool_infers_workflow_schema_from_tool_start_node():
  """NodeTool infers input_schema when a Workflow starts with a BaseTool."""

  def lookup(city: str) -> str:
    return city

  tool_wf = Workflow(
      name='tool_wf',
      edges=[(START, FunctionTool(lookup))],
  )
  decl = NodeTool(node=tool_wf)._get_declaration()

  assert decl is not None
  assert decl.parameters_json_schema is not None
  assert 'city' in decl.parameters_json_schema['properties']


def test_node_tool_infers_workflow_schema_from_parallel_worker_start_node():
  """NodeTool infers an array request schema when a Workflow starts with a parallel_worker node."""

  @node(parallel_worker=True)
  def double(node_input: int) -> int:
    return node_input * 2

  parallel_wf = Workflow(
      name='parallel_wf',
      edges=[(START, double)],
  )
  decl = NodeTool(node=parallel_wf)._get_declaration()

  assert decl is not None
  assert decl.parameters_json_schema == {
      'type': 'object',
      'properties': {
          'request': {'type': 'array', 'items': {'type': 'integer'}},
      },
      'required': ['request'],
  }


@pytest.mark.asyncio
async def test_node_tool_infers_workflow_schema_from_nested_workflow_start_node(
    request: pytest.FixtureRequest,
):
  """NodeTool infers input_schema when a Workflow starts with a nested Workflow."""

  def inner_step(node_input: UserInfo) -> str:
    return f'nested:{node_input.name}:{node_input.age}'

  inner_wf = Workflow(name='inner_wf', edges=[(START, inner_step)])
  outer_wf = Workflow(name='outer_wf', edges=[(START, inner_wf)])

  decl = NodeTool(node=outer_wf)._get_declaration()

  assert decl is not None
  assert decl.parameters_json_schema is not None
  assert 'name' in decl.parameters_json_schema['properties']
  assert 'age' in decl.parameters_json_schema['properties']
  assert outer_wf.input_schema is None

  parent_agent = LlmAgent(
      name='parent_agent',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name='outer_wf', args={'name': 'Bob', 'age': 25}
              ),
              types.Part.from_text(text='Done.'),
          ]
      ),
      tools=[outer_wf],
  )
  runner = testing_utils.InMemoryRunner(
      app=App(name=request.function.__name__, root_agent=parent_agent)
  )
  events = await runner.run_async(testing_utils.get_user_content('run'))
  responses = [
      p.function_response.response
      for e in events
      for p in (e.content.parts if e.content and e.content.parts else [])
      if p.function_response and p.function_response.name == 'outer_wf'
  ]
  assert responses == [{'result': 'nested:Bob:25'}]


def test_node_tool_infers_workflow_schema_from_parallel_worker_types_schema():
  """NodeTool infers array schema when a Workflow starts with a parallel_worker having a types.Schema."""

  def step(node_input):
    return node_input

  sub_wf = Workflow(
      name='sub_wf',
      input_schema=types.Schema(type=types.Type.STRING),
      edges=[(START, step)],
  )
  worker = node(sub_wf, parallel_worker=True)
  parallel_wf = Workflow(
      name='parallel_types_schema_wf',
      edges=[(START, worker)],
  )
  decl = NodeTool(node=parallel_wf)._get_declaration()

  assert decl is not None
  assert decl.parameters_json_schema == {
      'type': 'object',
      'properties': {
          'request': {'type': 'array', 'items': {'type': 'string'}},
      },
      'required': ['request'],
  }


class _OpaqueInput:
  pass


def _untyped_start_workflow() -> Workflow:
  def untyped_step(node_input):
    return node_input

  return Workflow(name='untyped_wf', edges=[(START, untyped_step)])


def _unserializable_hint_start_workflow() -> Workflow:
  def opaque_step(node_input: _OpaqueInput) -> str:
    return str(node_input)

  return Workflow(name='opaque_wf', edges=[(START, opaque_step)])


def _declarationless_tool_start_workflow() -> Workflow:
  class _NoDeclTool(BaseTool):

    def __init__(self):
      super().__init__(name='no_decl', description='No declaration')

  return Workflow(name='no_decl_wf', edges=[(START, _NoDeclTool())])


def _conflicting_start_workflow() -> Workflow:
  def step_a(node_input: UserInfo) -> str:
    return node_input.name

  def step_b(node_input: DummyRequest) -> str:
    return node_input.request

  return Workflow(name='conflicting_wf', edges=[(START, (step_a, step_b))])


@pytest.mark.parametrize(
    'wf_factory',
    [
        _untyped_start_workflow,
        _unserializable_hint_start_workflow,
        _declarationless_tool_start_workflow,
        _conflicting_start_workflow,
    ],
    ids=[
        'untyped_node_input',
        'unserializable_type_hint',
        'tool_without_declaration',
        'conflicting_start_nodes',
    ],
)
def test_node_tool_rejects_workflow_with_unresolvable_start_schema(wf_factory):
  """NodeTool raises ValueError when a Workflow's START schema is missing, unserializable, or conflicting."""
  wf = wf_factory()
  with pytest.raises(ValueError, match='does not have an input_schema defined'):
    NodeTool(node=wf)


_ARG_ERROR = object()
"""Expected response marker: the tool returned an argument-validation error."""


def _compute(city: str, count: int = 10) -> str:
  return f'{city}:{count}'


def _node_input_entry_workflow() -> Workflow:
  def compute(city: str, count: int) -> str:
    return f'{city}:{count}'

  entry = FunctionNode(func=compute, parameter_binding='node_input')
  return Workflow(name='compute_wf', edges=[(START, entry)])


def _defaults_entry_workflow() -> Workflow:
  entry = FunctionNode(
      func=_compute, name='compute', parameter_binding='node_input'
  )
  return Workflow(name='compute_wf', edges=[(START, entry)])


def _primitive_request_workflow() -> Workflow:
  def double(node_input: int) -> int:
    return node_input * 2

  return Workflow(name='double_wf', edges=[(START, double)])


def _join_from_start_workflow() -> Workflow:
  def compute(city: str, count: int) -> UserInfo:
    return UserInfo(name=city, age=count)

  entry = FunctionNode(func=compute, parameter_binding='node_input')
  join_node = JoinNode(name='join_node')
  return Workflow(
      name='join_start_wf',
      edges=[(START, entry), (START, join_node), (entry, join_node)],
  )


def _parallel_worker_workflow() -> Workflow:
  entry = FunctionNode(
      func=_compute, name='compute', parameter_binding='node_input'
  )
  return Workflow(
      name='parallel_wf', edges=[(START, node(entry, parallel_worker=True))]
  )


def _parallel_start_workflow() -> Workflow:
  def zero_arg() -> str:
    return 'ok'

  branch_a = FunctionNode(
      func=_compute, name='compute', parameter_binding='node_input'
  )
  branch_b = FunctionNode(func=zero_arg, parameter_binding='node_input')
  join_node = JoinNode(name='join_node')
  return Workflow(
      name='fanout_wf',
      edges=[(START, (branch_a, branch_b)), ((branch_a, branch_b), join_node)],
  )


def _parallel_start_distinct_coercions_workflow() -> Workflow:
  def as_str(count: str) -> str:
    return f'str:{count}'

  def as_int(count: int) -> int:
    return count + 1

  branch_str = FunctionNode(func=as_str, parameter_binding='node_input')
  branch_int = FunctionNode(func=as_int, parameter_binding='node_input')
  join_node = JoinNode(name='join_node')
  return Workflow(
      name='coercion_fanout_wf',
      input_schema={
          'type': 'object',
          'properties': {'count': {'type': 'string'}},
      },
      edges=[
          (START, (branch_str, branch_int)),
          ((branch_str, branch_int), join_node),
      ],
  )


def _dict_schema_state_node_input_workflow() -> Workflow:
  def sum_scores(node_input: dict[str, int]) -> int:
    assert all(isinstance(v, int) for v in node_input.values())
    return sum(node_input.values())

  return Workflow(
      name='scores_wf',
      input_schema={
          'type': 'object',
          'properties': {
              'a': {'type': 'integer'},
              'b': {'type': 'integer'},
          },
      },
      edges=[(START, sum_scores)],
  )


@pytest.mark.parametrize(
    ('wf_factory', 'calls'),
    [
        (
            _node_input_entry_workflow,
            [
                ({'city': 'NYC', 'count': 'invalid'}, _ARG_ERROR),
                ({'city': 'NYC'}, _ARG_ERROR),
                ({'city': 'NYC', 'count': 3}, {'result': 'NYC:3'}),
            ],
        ),
        (
            _defaults_entry_workflow,
            [
                ({'city': 'NYC', 'count': '3'}, {'result': 'NYC:3'}),
                ({'city': 'Tokyo'}, {'result': 'Tokyo:10'}),
            ],
        ),
        (
            _primitive_request_workflow,
            [
                ({}, _ARG_ERROR),
                ({'request': None}, _ARG_ERROR),
                ({'request': 'not_an_int'}, _ARG_ERROR),
                ({'request': 21}, {'result': 42}),
            ],
        ),
        (
            _join_from_start_workflow,
            [
                ({'city': 'NYC', 'count': 'bad'}, _ARG_ERROR),
                (
                    {'city': 'NYC', 'count': 5},
                    {
                        START.name: {'city': 'NYC', 'count': 5},
                        'compute': {'name': 'NYC', 'age': 5},
                    },
                ),
            ],
        ),
        (
            _parallel_worker_workflow,
            [
                ({'request': [{'city': 'NYC', 'count': 'bad'}]}, _ARG_ERROR),
                (
                    {
                        'request': [
                            {'city': 'NYC', 'count': '3'},
                            {'city': 'Tokyo'},
                        ]
                    },
                    {'result': ['NYC:3', 'Tokyo:10']},
                ),
            ],
        ),
        (
            _parallel_start_workflow,
            [
                ({'city': 'NYC', 'count': 'bad'}, _ARG_ERROR),
                ({'city': 'NYC'}, {'compute': 'NYC:10', 'zero_arg': 'ok'}),
            ],
        ),
        (
            _parallel_start_distinct_coercions_workflow,
            [
                ({'count': 'not_an_int'}, _ARG_ERROR),
                ({'count': '3'}, {'as_str': 'str:3', 'as_int': 4}),
            ],
        ),
        (
            _dict_schema_state_node_input_workflow,
            [
                ({'a': 'not_an_int'}, _ARG_ERROR),
                ({'a': '2', 'b': 3}, {'result': 5}),
            ],
        ),
    ],
    ids=[
        'node_input_entry',
        'coerces_and_fills_defaults',
        'primitive_request',
        'join_from_start_is_skipped',
        'parallel_worker_items',
        'parallel_start_validates_all_branches',
        'parallel_start_distinct_coercions',
        'dict_schema_state_node_input',
    ],
)
@pytest.mark.asyncio
async def test_node_tool_workflow_entry_args_are_validated_before_run(
    request: pytest.FixtureRequest,
    wf_factory: Any,
    calls: list[tuple[dict[str, Any], Any]],
):
  """Bad tool args for a Workflow's START nodes come back as an error dict the model can retry on; good args are coerced and run."""
  wf = wf_factory()
  agent = LlmAgent(
      name='agent',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(name=wf.name, args=args)
              for args, _ in calls
          ]
          + [types.Part.from_text(text='done')]
      ),
      tools=[wf],
  )
  runner = testing_utils.InMemoryRunner(
      app=App(name=request.function.__name__, root_agent=agent)
  )

  events = await runner.run_async(testing_utils.get_user_content('go'))

  responses = _function_responses(events)
  assert len(responses) == len(calls)
  for response, (_, expected) in zip(responses, calls):
    if expected is _ARG_ERROR:
      assert 'argument validation errors' in response['error']
    else:
      assert response == expected


@pytest.mark.asyncio
async def test_node_tool_workflow_downstream_error_hits_on_tool_error(
    request: pytest.FixtureRequest,
):
  """Errors raised past the entry node still reach on_tool_error, not the arg-validation error dict."""
  seen_errors: list[Exception] = []

  def step_one(node_input: UserInfo) -> str:
    return node_input.name

  def step_two(missing_state_var: str) -> str:
    return missing_state_var

  def on_tool_error(tool, args, tool_context, error):
    del tool, args, tool_context
    seen_errors.append(error)
    return {'handled_internal_error': True}

  wf = Workflow(
      name='two_step_wf',
      edges=[(START, step_one), (step_one, step_two)],
  )
  agent = LlmAgent(
      name='agent',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name='two_step_wf', args={'name': 'Alice', 'age': 30}
              ),
              types.Part.from_text(text='done'),
          ]
      ),
      tools=[wf],
      on_tool_error_callback=on_tool_error,
  )
  runner = testing_utils.InMemoryRunner(
      app=App(name=request.function.__name__, root_agent=agent)
  )

  events = await runner.run_async(testing_utils.get_user_content('go'))

  assert len(seen_errors) == 1
  assert _function_responses(events) == [{'handled_internal_error': True}]


def test_node_tool_nullable_declaration_matches_gemini_schema():
  """A NodeTool declaration keeps `nullable` and `enum` for Gemini."""
  schema = types.Schema(
      type=types.Type.OBJECT,
      properties={
          'choice': types.Schema(
              type=types.Type.STRING, nullable=True, enum=['x', 'y']
          ),
      },
  )
  tool = NodeTool(node=Workflow(name='lookup', edges=[], input_schema=schema))

  declaration = tool._get_declaration()

  assert declaration.model_dump_json(by_alias=True, exclude_none=True) == (
      '{"description":"Executes the node: lookup","name":"lookup",'
      '"parametersJsonSchema":{"properties":{"choice":{"enum":["x","y"],'
      '"nullable":true,"type":"string"}},"type":"object"}}'
  )
