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

"""Testings for the Workflow HITL scenarios."""

import asyncio
from collections.abc import Iterator
import copy
import functools
import json
from typing import Any
from typing import AsyncGenerator
from unittest import mock

from google.adk.agents.context import Context
from google.adk.agents.llm_agent import LlmAgent
from google.adk.agents.parallel_agent import ParallelAgent
from google.adk.apps.app import App
from google.adk.apps.app import ResumabilityConfig
from google.adk.artifacts.in_memory_artifact_service import InMemoryArtifactService
from google.adk.events._interrupts import extract_event_interrupt_ids
from google.adk.events.event import Event
from google.adk.events.request_input import RequestInput
from google.adk.memory.in_memory_memory_service import InMemoryMemoryService
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.long_running_tool import LongRunningFunctionTool
from google.adk.utils import _function_call_names
from google.adk.utils._function_call_names import REQUEST_EUC_FUNCTION_CALL_NAME
from google.adk.utils._function_call_names import REQUEST_INPUT_FUNCTION_CALL_NAME
from google.adk.workflow import BaseNode
from google.adk.workflow import Edge
from google.adk.workflow import JoinNode
from google.adk.workflow import node
from google.adk.workflow import RetryConfig
from google.adk.workflow import START
from google.adk.workflow._node_status import NodeStatus
from google.adk.workflow._workflow import Workflow
from google.adk.workflow.utils import _replay_manager
from google.adk.workflow.utils import _replay_sequence_barrier
from google.adk.workflow.utils._rehydration_utils import _wrap_response
from google.adk.workflow.utils._workflow_hitl_utils import create_request_input_response
from google.genai import types
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
import pytest
from typing_extensions import override

from . import workflow_testing_utils
from .. import testing_utils
from .workflow_testing_utils import InputCapturingNode
from .workflow_testing_utils import RequestInputNode

ANY = mock.ANY


class _TestingNode(BaseNode):
  """A node that produces a simple message."""

  model_config = ConfigDict(arbitrary_types_allowed=True)

  name: str = Field(default='')
  message: str = Field(default='')
  delay: float = Field(default=0)

  @override
  def get_name(self) -> str:
    return self.name

  @override
  async def _run_impl(
      self,
      *,
      ctx: Context,
      node_input: Any,
  ) -> AsyncGenerator[Any, None]:
    if self.delay > 0:
      await asyncio.sleep(self.delay)
    yield Event(output=self.message)


def long_running_tool_func():
  """A test tool that simulates a long-running operation."""
  return None


def request_approval_tool() -> dict[str, str]:
  """A test tool that asks a human to approve and answers only later."""
  return {'status': 'awaiting_approval'}


@pytest.mark.parametrize('resumable', [False, True])
@pytest.mark.asyncio
async def test_workflow_pause_and_resume(
    request: pytest.FixtureRequest,
    resumable: bool,
):
  """Tests that a workflow can pause and resume.

  This test uses LlmAgent with LongRunningFunctionTool.
  """
  node_a = _TestingNode(name='NodeA', message='Executing A')

  node_b = LlmAgent(
      name='NodeB_agent',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name='long_running_tool_func',
                  args={},
              ),
              types.Part.from_text(text='LLM response after tool'),
          ]
      ),
      tools=[LongRunningFunctionTool(func=long_running_tool_func)],
  )
  node_c = _TestingNode(name='NodeC', message='Executing C')
  agent = Workflow(
      name='test_workflow_agent_hitl',
      edges=[
          (START, node_a),
          (node_a, node_b),
          (node_b, node_c),
      ],
  )
  app = App(
      name=request.function.__name__,
      root_agent=agent,
      resumability_config=(
          ResumabilityConfig(is_resumable=True) if resumable else None
      ),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  # First run: should pause on the long-running function call.
  user_event = testing_utils.get_user_content('start workflow')
  events1 = await runner.run_async(user_event)

  invocation_id = events1[0].invocation_id
  fc_event = workflow_testing_utils.find_function_call_event(
      events1, 'long_running_tool_func'
  )
  function_call_id = fc_event.content.parts[0].function_call.id

  simplified_events1 = (
      workflow_testing_utils.simplify_events_with_node_and_agent_state(
          copy.deepcopy(events1),
      )
  )

  # Filter to outer workflow state checkpoint events only (LlmAgent as Mesh
  # emits internal state events that are implementation details).
  outer_state_events1 = [
      e
      for e in simplified_events1
      if e[0] == 'test_workflow_agent_hitl'
      and isinstance(e[1], dict)
      and 'nodes' in e[1]
  ]

  # Verify the outer workflow saw: NodeB_agent (interrupted).
  if resumable:
    assert outer_state_events1[-1] == (
        'test_workflow_agent_hitl',
        {
            'nodes': {
                'NodeA': {'status': NodeStatus.COMPLETED.value},
                'NodeB_agent': {
                    'status': NodeStatus.WAITING.value,
                    'interrupts': [function_call_id],
                },
            },
        },
    )

  tool_response = testing_utils.UserContent(
      types.Part(
          function_response=types.FunctionResponse(
              id=function_call_id,
              name='long_running_tool_func',
              response={'result': 'Final tool output'},
          )
      )
  )

  # Resume with tool output.
  # In resumable mode, reuse the invocation_id so agent state is loaded.
  # In non-resumable mode, use a new invocation so state is reconstructed
  # from session events.
  events2 = await runner.run_async(
      new_message=tool_response,
      invocation_id=invocation_id,
  )

  simplified_events2 = (
      workflow_testing_utils.simplify_events_with_node_and_agent_state(
          copy.deepcopy(events2),
      )
  )

  # Filter to outer workflow state checkpoint events only.
  outer_state_events2 = [
      e
      for e in simplified_events2
      if e[0] == 'test_workflow_agent_hitl'
      and isinstance(e[1], dict)
      and 'nodes' in e[1]
  ]

  # Verify NodeB_agent resumed, completed, and NodeC ran.
  if resumable:
    assert outer_state_events2[-1] == (
        'test_workflow_agent_hitl',
        {
            'nodes': {
                'NodeA': {'status': NodeStatus.COMPLETED.value},
                'NodeB_agent': {'status': NodeStatus.COMPLETED.value},
                'NodeC': {'status': NodeStatus.COMPLETED.value},
            }
        },
    )
    # Verify end_of_agent was emitted. Checkpoints and the end-of-agent
    # marker are only produced in resumable mode.
    end_events = [
        e
        for e in simplified_events2
        if e[0] == 'test_workflow_agent_hitl'
        and e[1] == testing_utils.END_OF_AGENT
    ]
    assert len(end_events) == 1


@pytest.mark.asyncio
async def test_agent_node_that_spoke_before_pausing_reruns_on_resume(
    request: pytest.FixtureRequest,
):
  """An agent node that says something before it pauses still reruns.

  The message is recorded as the node's output, so replaying it as a finished
  node skips the node on resume: the answer never reaches the model and
  approving or refusing reads the same.
  """
  mock_model = testing_utils.MockModel.create(
      responses=[
          types.Part.from_function_call(name='request_approval_tool', args={}),
          types.Part.from_text(text='Waiting for you to approve.'),
          types.Part.from_text(text='Approved, so I sent it.'),
      ]
  )
  sender = LlmAgent(
      name='sender',
      model=mock_model,
      tools=[LongRunningFunctionTool(func=request_approval_tool)],
  )
  app = App(
      name=request.function.__name__,
      root_agent=Workflow(name='approval_workflow', edges=[(START, sender)]),
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  events1 = await runner.run_async(testing_utils.get_user_content('send it'))
  fc_event = workflow_testing_utils.find_function_call_event(
      events1, 'request_approval_tool'
  )
  interrupt_id = fc_event.content.parts[0].function_call.id
  requests_before_resume = len(mock_model.requests)

  events2 = await runner.run_async(
      new_message=testing_utils.UserContent(
          types.Part(
              function_response=types.FunctionResponse(
                  id=interrupt_id,
                  name='request_approval_tool',
                  response={'result': 'approved'},
              )
          )
      ),
      invocation_id=events1[0].invocation_id,
  )

  # A replayed node hands back its old message without ever reaching the
  # model, so a fresh request is what proves the node ran again.
  assert len(mock_model.requests) == requests_before_resume + 1
  resumed_texts = [
      part.text
      for event in events2
      if event.content and event.content.parts
      for part in event.content.parts
      if part.text
  ]
  assert resumed_texts == ['Approved, so I sent it.']
  assert 'Waiting for you to approve.' not in [e.output for e in events2]


@pytest.mark.parametrize('resumable', [False, True])
@pytest.mark.parametrize(
    'stored_as_message', [False, True], ids=['output_stored', 'message_only']
)
@pytest.mark.parametrize(
    'reply',
    [
        '{"title": "Weekly", "bullets": ["one"]}',
        '```json\n{"title": "Weekly", "bullets": ["one"]}\n```',
    ],
    ids=['unfenced', 'fenced'],
)
@pytest.mark.asyncio
async def test_resume_replays_schema_agent_output_as_parsed_live(
    request: pytest.FixtureRequest,
    resumable: bool,
    stored_as_message: bool,
    reply: str,
):
  """A finished schema agent replays on resume the output it parsed live.

  The live path strips a Markdown fence before validating against
  output_schema. Sessions saved by ADK 2.10 and earlier hold only the reply
  text, so a resume rebuilds the output from that message.
  """

  class Digest(BaseModel):
    title: str
    bullets: list[str]

  mock_model = testing_utils.MockModel.create(responses=[reply])
  summarise = LlmAgent(name='summarise', model=mock_model, output_schema=Digest)

  @node(rerun_on_resume=True)
  def approve(ctx: Context, node_input: Any):
    if 'approve' not in ctx.resume_inputs:
      yield RequestInput(interrupt_id='approve', message='Publish?')
      return
    yield Event(output={'digest': node_input, **ctx.resume_inputs['approve']})

  publish = InputCapturingNode(name='publish')
  app = App(
      name=request.function.__name__,
      root_agent=Workflow(
          name='digest', edges=[(START, summarise, approve, publish)]
      ),
      resumability_config=(
          ResumabilityConfig(is_resumable=True) if resumable else None
      ),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  events1 = await runner.run_async(testing_utils.get_user_content('go'))
  assert workflow_testing_utils.get_request_input_events(events1)
  if stored_as_message:
    # How ADK 2.10 and earlier stored a schema agent's reply.
    stored = runner.runner.session_service.sessions[runner.app_name][
        'test_user'
    ][runner.session_id].events
    [agent_event] = [
        e for e in stored if e.author == 'summarise' and e.output is not None
    ]
    agent_event.output = None
    agent_event.node_info.message_as_output = True

  await runner.run_async(
      new_message=testing_utils.UserContent(
          create_request_input_response('approve', {'approved': True})
      ),
      invocation_id=events1[0].invocation_id,
  )

  # One model call: the resume replayed the agent instead of rerunning it.
  assert len(mock_model.requests) == 1
  assert publish.received_inputs == [
      {'digest': {'title': 'Weekly', 'bullets': ['one']}, 'approved': True}
  ]


@pytest.mark.asyncio
async def test_workflow_interrupt_allows_parallel_execution(
    request: pytest.FixtureRequest,
):
  """Tests that if one node is interrupted, parallel nodes can execute.

  This test uses LlmAgent with LongRunningFunctionTool, which requires
  resumability to preserve the LLM's conversation state across interrupts.
  """
  node_a = LlmAgent(
      name='NodeA',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(
                  name='long_running_tool_func',
                  args={},
              ),
          ]
      ),
      tools=[LongRunningFunctionTool(func=long_running_tool_func)],
  )
  node_b = _TestingNode(name='NodeB', message='Executing B', delay=0.5)
  agent = Workflow(
      name='test_workflow_agent_parallel_interrupt',
      edges=[
          (START, node_a),
          (START, node_b),
      ],
  )
  app = App(
      name=request.function.__name__,
      root_agent=agent,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  user_event = testing_utils.get_user_content('start workflow')
  events = await runner.run_async(user_event)
  fc_event = workflow_testing_utils.find_function_call_event(
      events, 'long_running_tool_func'
  )
  function_call_id = fc_event.content.parts[0].function_call.id

  simplified = workflow_testing_utils.simplify_events_with_node_and_agent_state(
      copy.deepcopy(events)
  )
  # Filter to outer workflow state checkpoint events only (LlmAgent as Mesh
  # emits internal state events that are implementation details).
  outer_state = [
      e
      for e in simplified
      if e[0] == 'test_workflow_agent_parallel_interrupt'
      and isinstance(e[1], dict)
      and 'nodes' in e[1]
  ]

  # Verify final state: NodeA interrupted, NodeB completed.
  assert outer_state[-1] == (
      'test_workflow_agent_parallel_interrupt',
      {
          'nodes': {
              'NodeA': {
                  'status': NodeStatus.WAITING.value,
                  'interrupts': [function_call_id],
              },
              'NodeB': {'status': NodeStatus.COMPLETED.value},
          },
      },
  )


@pytest.mark.parametrize('resumable', [False, True])
@pytest.mark.asyncio
async def test_workflow_request_input_resume(
    request: pytest.FixtureRequest, resumable: bool
):
  """Tests resume with RequestInputEvent."""

  class UserDetails(BaseModel):
    name: str
    age: int

  node_a = RequestInputNode(
      name='NodeA_input',
      message='Please provide user details.',
      response_schema=UserDetails.model_json_schema(),
  )
  node_b = _TestingNode(name='NodeB', message='Received user details')
  agent = Workflow(
      name='test_workflow_agent_input_schema',
      edges=[
          Edge(from_node=START, to_node=node_a),
          Edge(from_node=node_a, to_node=node_b),
      ],
  )
  app = App(
      name=request.function.__name__,
      root_agent=agent,
      resumability_config=(
          ResumabilityConfig(is_resumable=True) if resumable else None
      ),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  # Run and expect RequestInputEvent
  user_event = testing_utils.get_user_content('start workflow')
  events1 = await runner.run_async(user_event)

  request_input_event = workflow_testing_utils.find_function_call_event(
      events1, REQUEST_INPUT_FUNCTION_CALL_NAME
  )
  assert request_input_event is not None
  args = request_input_event.content.parts[0].function_call.args
  assert args['message'] == 'Please provide user details.'
  assert args['response_schema'] == {
      'properties': {
          'name': {'title': 'Name', 'type': 'string'},
          'age': {'title': 'Age', 'type': 'integer'},
      },
      'required': ['name', 'age'],
      'title': 'UserDetails',
      'type': 'object',
  }
  [interrupt_id] = extract_event_interrupt_ids(request_input_event)
  invocation_id = request_input_event.invocation_id

  simplified_events1 = (
      workflow_testing_utils.simplify_events_with_node_and_agent_state(
          copy.deepcopy(events1)
      )
  )
  expected_events1 = [
      (
          'test_workflow_agent_input_schema',
          {
              'nodes': {
                  'NodeA_input': {'status': NodeStatus.RUNNING.value},
              }
          },
      ),
      (
          'test_workflow_agent_input_schema@1/NodeA_input@1',
          types.Part(
              function_call=types.FunctionCall(
                  name=REQUEST_INPUT_FUNCTION_CALL_NAME,
                  args={
                      'interruptId': interrupt_id,
                      'message': 'Please provide user details.',
                      'payload': None,
                      'response_schema': {
                          'properties': {
                              'name': {'title': 'Name', 'type': 'string'},
                              'age': {'title': 'Age', 'type': 'integer'},
                          },
                          'required': ['name', 'age'],
                          'title': 'UserDetails',
                          'type': 'object',
                      },
                  },
              )
          ),
      ),
      (
          'test_workflow_agent_input_schema',
          {
              'nodes': {
                  'NodeA_input': {
                      'status': NodeStatus.WAITING.value,
                      'interrupts': [interrupt_id],
                  },
              },
          },
      ),
  ]
  if resumable:
    assert simplified_events1 == expected_events1
  else:
    assert simplified_events1 == (
        workflow_testing_utils.strip_checkpoint_events(expected_events1)
    )

  # Resume with user input
  user_input = create_request_input_response(
      interrupt_id, {'name': 'John', 'age': 30}
  )
  events2 = await runner.run_async(
      new_message=testing_utils.UserContent(user_input),
      invocation_id=invocation_id,
  )
  simplified_events2 = (
      workflow_testing_utils.simplify_events_with_node_and_agent_state(
          copy.deepcopy(events2)
      )
  )
  expected_events2 = [
      (
          'test_workflow_agent_input_schema@1/NodeA_input@1',
          {'output': {'age': 30, 'name': 'John'}},
      ),
      (
          'test_workflow_agent_input_schema',
          {
              'nodes': {
                  'NodeA_input': {'status': NodeStatus.COMPLETED.value},
                  'NodeB': {
                      'status': NodeStatus.RUNNING.value,
                  },
              }
          },
      ),
      (
          'test_workflow_agent_input_schema@1/NodeB@1',
          {
              'output': 'Received user details',
          },
      ),
      (
          'test_workflow_agent_input_schema',
          {
              'nodes': {
                  'NodeA_input': {'status': NodeStatus.COMPLETED.value},
                  'NodeB': {'status': NodeStatus.COMPLETED.value},
              }
          },
      ),
      ('test_workflow_agent_input_schema', testing_utils.END_OF_AGENT),
  ]
  if resumable:
    assert simplified_events2 == expected_events2
  else:
    # In V2 non-resumable mode, NodeA_input is skipped and does not yield output again.
    # So we filter out its output event.
    expected_non_resumable = [
        e
        for e in expected_events2
        if not (e[0].split('/')[-1].split('@')[0] == 'NodeA_input')
    ]
    expected_non_resumable = workflow_testing_utils.strip_checkpoint_events(
        expected_non_resumable
    )
    assert simplified_events2 == expected_non_resumable


@pytest.mark.asyncio
async def test_workflow_allows_mixing_output_and_request_input(
    request: pytest.FixtureRequest,
):
  """Tests that yielding both output and RequestInput is allowed in V2."""

  class _YieldOutputAndRequestInputNode(BaseNode):
    """A node that yields output and requests input."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    name: str = Field(default='')

    def __init__(self, *, name: str):
      super().__init__()
      object.__setattr__(self, 'name', name)

    @override
    def get_name(self) -> str:
      return self.name

    @override
    async def _run_impl(
        self,
        *,
        ctx: Context,
        node_input: Any,
    ) -> AsyncGenerator[Any, None]:
      yield Event(output='output 1')
      yield RequestInput(interrupt_id='req1')

  node_a = _YieldOutputAndRequestInputNode(name='NodeA')
  node_b = InputCapturingNode(name='NodeB')
  agent = Workflow(
      name='test_agent',
      edges=[
          (START, node_a),
          (node_a, node_b),
      ],
  )
  app = App(
      name=request.function.__name__,
      root_agent=agent,
  )
  runner = testing_utils.InMemoryRunner(app=app)

  events = await runner.run_async(testing_utils.get_user_content('start'))
  simplified = workflow_testing_utils.simplify_events_with_node_and_agent_state(
      events
  )

  # In V2, mixing output and interrupts is ALLOWED.
  # The node yields the output event and then the RequestInput event.
  assert len(simplified) == 2
  assert simplified[0] == (
      'test_agent@1/NodeA@1',
      {'output': 'output 1'},
  )
  assert simplified[1][0] == 'test_agent@1/NodeA@1'
  assert simplified[1][1].function_call.name == 'adk_request_input'
  assert simplified[1][1].function_call.args['interruptId'] == 'req1'


@pytest.mark.parametrize('resumable', [False, True])
@pytest.mark.asyncio
async def test_workflow_rerun_on_resume(
    request: pytest.FixtureRequest, resumable: bool
):
  """Tests node requests input and reruns itself upon resume."""

  class _RerunNode(BaseNode):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    rerun_on_resume: bool = Field(default=True)
    name: str = Field(default='')

    def __init__(self, *, name: str):
      super().__init__()
      object.__setattr__(self, 'name', name)

    @override
    def get_name(self) -> str:
      return self.name

    @override
    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      if 'count' not in ctx.session.state:
        ctx.session.state['count'] = 0

      approval = None
      if ctx.session.state['count'] == 0:
        if resume_input := ctx.resume_inputs.get('ask_approval'):
          ctx.session.state['count'] = 1
          approval = resume_input['approved']
        else:
          yield RequestInput(
              message='Needs approval', interrupt_id='ask_approval'
          )
          return
      yield Event(output={'approval': approval})

  node_a = _RerunNode(name='NodeA')
  agent = Workflow(
      name='test_agent',
      edges=[Edge(from_node=START, to_node=node_a)],
  )
  app = App(
      name=request.function.__name__,
      root_agent=agent,
      resumability_config=(
          ResumabilityConfig(is_resumable=True) if resumable else None
      ),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  # Run 1: node requests input
  events1 = await runner.run_async(testing_utils.get_user_content('start'))
  simplified_events1 = (
      workflow_testing_utils.simplify_events_with_node_and_agent_state(
          copy.deepcopy(events1),
      )
  )
  req_events = workflow_testing_utils.get_request_input_events(events1)
  assert len(req_events) == 1
  [interrupt_id1] = extract_event_interrupt_ids(req_events[0])
  invocation_id = events1[0].invocation_id

  if resumable:
    assert simplified_events1[-1] == (
        'test_agent',
        {
            'nodes': {
                'NodeA': {
                    'status': NodeStatus.WAITING.value,
                    'interrupts': [interrupt_id1],
                },
            },
        },
    )

  # Run 2: provide input, node reruns and completes
  events2 = await runner.run_async(
      new_message=testing_utils.UserContent(
          create_request_input_response(interrupt_id1, {'approved': True})
      ),
      invocation_id=invocation_id,
  )
  simplified_events2 = (
      workflow_testing_utils.simplify_events_with_node_and_agent_state(
          copy.deepcopy(events2),
      )
  )

  expected_events2 = [
      (
          'test_agent',
          {
              'nodes': {
                  'NodeA': {
                      'status': NodeStatus.RUNNING.value,
                  },
              }
          },
      ),
      (
          'test_agent@1/NodeA@1',
          {
              'output': {'approval': True},
          },
      ),
      (
          'test_agent',
          {
              'nodes': {
                  'NodeA': {'status': NodeStatus.COMPLETED.value},
              }
          },
      ),
      ('test_agent', testing_utils.END_OF_AGENT),
  ]
  if resumable:
    assert simplified_events2 == expected_events2
  else:
    assert simplified_events2 == (
        workflow_testing_utils.strip_checkpoint_events(expected_events2)
    )


@pytest.mark.parametrize('resumable', [False, True])
@pytest.mark.asyncio
async def test_workflow_rerun_with_multiple_inputs(
    request: pytest.FixtureRequest,
    resumable: bool,
):
  """Tests node with rerun_on_resume=True requests multiple inputs and resumed one by one."""

  class _RerunNodeWithTwoInputs(BaseNode):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    rerun_on_resume: bool = Field(default=True)
    name: str = Field(default='')

    def __init__(self, *, name: str):
      super().__init__()
      object.__setattr__(self, 'name', name)

    @override
    def get_name(self) -> str:
      return self.name

    @override
    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      if resume_input := ctx.resume_inputs.get('req1'):
        yield Event(state={'input1': resume_input['text']})
      if resume_input := ctx.resume_inputs.get('req2'):
        yield Event(state={'input2': resume_input['text']})

      if 'input1' not in ctx.state and 'req1' not in ctx.resume_inputs:
        yield RequestInput(message='input 1', interrupt_id='req1')
        return

      if 'input2' not in ctx.state and 'req2' not in ctx.resume_inputs:
        yield RequestInput(message='input 2', interrupt_id='req2')
        return

      input1 = ctx.resume_inputs['req1']['text']
      input2 = ctx.resume_inputs['req2']['text']
      yield Event(
          output={
              'input1': input1,
              'input2': input2,
          },
      )

  node_a = _RerunNodeWithTwoInputs(name='NodeA')
  agent = Workflow(
      name='test_agent',
      edges=[Edge(from_node=START, to_node=node_a)],
  )
  app = App(
      name=request.function.__name__,
      root_agent=agent,
      resumability_config=(
          ResumabilityConfig(is_resumable=True) if resumable else None
      ),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  # Run 1: node requests 1st input
  events1 = await runner.run_async(testing_utils.get_user_content('start'))
  simplified_events1 = (
      workflow_testing_utils.simplify_events_with_node_and_agent_state(
          copy.deepcopy(events1),
      )
  )
  req_events1 = workflow_testing_utils.get_request_input_events(events1)
  assert len(req_events1) == 1
  [interrupt_id1] = extract_event_interrupt_ids(req_events1[0])
  assert interrupt_id1 == 'req1'
  invocation_id = events1[0].invocation_id
  if resumable:
    assert simplified_events1[-1] == (
        'test_agent',
        {
            'nodes': {
                'NodeA': {
                    'status': NodeStatus.WAITING.value,
                    'interrupts': [interrupt_id1],
                },
            },
        },
    )

  # Run 2: provide 1st input, node reruns and requests 2nd input
  events2 = await runner.run_async(
      new_message=testing_utils.UserContent(
          create_request_input_response(interrupt_id1, {'text': 'response 1'})
      ),
      invocation_id=invocation_id,
  )
  assert all(
      e.invocation_id == invocation_id for e in events2 if e.invocation_id
  )
  simplified_events2 = (
      workflow_testing_utils.simplify_events_with_node_and_agent_state(
          copy.deepcopy(events2),
      )
  )
  req_events2 = workflow_testing_utils.get_request_input_events(events2)
  assert len(req_events2) == 1
  [interrupt_id2] = extract_event_interrupt_ids(req_events2[0])
  assert interrupt_id2 == 'req2'

  expected_events2 = [
      (
          'test_agent',
          {
              'nodes': {
                  'NodeA': {
                      'status': NodeStatus.RUNNING.value,
                  },
              }
          },
      ),
      (
          'test_agent@1/NodeA@1',
          types.Part(
              function_call=types.FunctionCall(
                  name=REQUEST_INPUT_FUNCTION_CALL_NAME,
                  args={
                      'interruptId': 'req2',
                      'message': 'input 2',
                      'payload': None,
                      'response_schema': None,
                  },
              )
          ),
      ),
      (
          'test_agent',
          {
              'nodes': {
                  'NodeA': {
                      'status': NodeStatus.WAITING.value,
                      'interrupts': [interrupt_id2],
                  },
              },
          },
      ),
  ]
  if resumable:
    assert simplified_events2 == expected_events2
  else:
    assert simplified_events2 == (
        workflow_testing_utils.strip_checkpoint_events(expected_events2)
    )

  # Run 3: provide 2nd input, node reruns and completes
  events3 = await runner.run_async(
      new_message=testing_utils.UserContent(
          create_request_input_response(interrupt_id2, {'text': 'response 2'})
      ),
      invocation_id=invocation_id,
  )
  assert all(
      e.invocation_id == invocation_id for e in events3 if e.invocation_id
  )
  simplified_events3 = (
      workflow_testing_utils.simplify_events_with_node_and_agent_state(
          copy.deepcopy(events3),
      )
  )

  expected_events3 = [
      (
          'test_agent',
          {
              'nodes': {
                  'NodeA': {
                      'status': NodeStatus.RUNNING.value,
                  },
              }
          },
      ),
      (
          'test_agent@1/NodeA@1',
          {
              'output': {'input1': 'response 1', 'input2': 'response 2'},
          },
      ),
      (
          'test_agent',
          {
              'nodes': {
                  'NodeA': {'status': NodeStatus.COMPLETED.value},
              }
          },
      ),
      ('test_agent', testing_utils.END_OF_AGENT),
  ]
  if resumable:
    assert simplified_events3 == expected_events3
  else:
    assert simplified_events3 == (
        workflow_testing_utils.strip_checkpoint_events(expected_events3)
    )


class _MultiHitlRerunNode(BaseNode):
  model_config = ConfigDict(arbitrary_types_allowed=True)

  rerun_on_resume: bool = Field(default=True)
  name: str = Field(default='')

  def __init__(self, *, name: str):
    super().__init__()
    object.__setattr__(self, 'name', name)

  @override
  def get_name(self) -> str:
    return self.name

  @override
  async def _run_impl(
      self, *, ctx: Context, node_input: Any
  ) -> AsyncGenerator[Any, None]:
    if not ctx.resume_inputs.get('req1'):
      yield RequestInput(interrupt_id='req1', message='request 1')
      return
    if not ctx.resume_inputs.get('req2'):
      yield RequestInput(interrupt_id='req2', message='request 2')
      return
    yield Event(output='final_output')


@pytest.mark.parametrize('resumable', [False, True])
@pytest.mark.asyncio
async def test_rerun_with_multiple_hitl_and_outputs(
    request: pytest.FixtureRequest,
    resumable: bool,
):
  """Tests that a re-runnable node with multiple HITL accumulates outputs."""
  node_a = _MultiHitlRerunNode(name='NodeA')
  node_b = InputCapturingNode(name='NodeB')
  agent = Workflow(
      name='test_agent_multi_hitl',
      edges=[
          (START, node_a),
          (node_a, node_b),
      ],
  )
  app = App(
      name=request.function.__name__,
      root_agent=agent,
      resumability_config=(
          ResumabilityConfig(is_resumable=True) if resumable else None
      ),
  )
  session_service = InMemorySessionService()
  artifact_service = InMemoryArtifactService()
  memory_service = InMemoryMemoryService()
  runner1 = Runner(
      app=app,
      session_service=session_service,
      artifact_service=artifact_service,
      memory_service=memory_service,
  )
  runner2 = Runner(
      app=app,
      session_service=session_service,
      artifact_service=artifact_service,
      memory_service=memory_service,
  )
  runner3 = Runner(
      app=app,
      session_service=session_service,
      artifact_service=artifact_service,
      memory_service=memory_service,
  )
  session = await session_service.create_session(
      app_name=app.name, user_id='test_user'
  )

  async def collect_events(agen):
    events = []
    async for e in agen:
      events.append(e)
    return events

  # Run 1: node requests input1
  events1 = await collect_events(
      runner1.run_async(
          user_id=session.user_id,
          session_id=session.id,
          new_message=testing_utils.get_user_content('start'),
      )
  )
  req_events1 = workflow_testing_utils.get_request_input_events(events1)
  assert len(req_events1) == 1
  assert extract_event_interrupt_ids(req_events1[0]) == {'req1'}
  invocation_id = events1[0].invocation_id

  # Run 2: provide input1, node requests input2.
  events2 = await collect_events(
      runner2.run_async(
          user_id=session.user_id,
          session_id=session.id,
          new_message=testing_utils.UserContent(
              create_request_input_response('req1', {'text': 'response 1'})
          ),
          invocation_id=invocation_id if resumable else None,
      )
  )
  req_events2 = workflow_testing_utils.get_request_input_events(events2)
  assert len(req_events2) == 1
  assert extract_event_interrupt_ids(req_events2[0]) == {'req2'}

  # Run 3: provide input2, node yields final output and completes.
  await collect_events(
      runner3.run_async(
          user_id=session.user_id,
          session_id=session.id,
          new_message=testing_utils.UserContent(
              create_request_input_response('req2', {'text': 'response 2'})
          ),
          invocation_id=invocation_id if resumable else None,
      )
  )

  assert node_b.received_inputs == ['final_output']


@pytest.mark.parametrize('resumable', [False, True])
@pytest.mark.asyncio
async def test_rerun_on_resume_reruns_when_any_interrupt_resolves(
    request: pytest.FixtureRequest,
    resumable: bool,
):
  """A rerun_on_resume node reruns when any of its interrupts is answered."""

  class _SimultaneousInputsNode(BaseNode):
    """A node that requests multiple inputs simultaneously."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    rerun_on_resume: bool = Field(default=True)
    name: str = Field(default='')

    def __init__(self, *, name: str):
      super().__init__()
      object.__setattr__(self, 'name', name)

    @override
    def get_name(self) -> str:
      return self.name

    @override
    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      if resume_input := ctx.resume_inputs.get('req1'):
        yield Event(state={'input1': resume_input['text']})
      if resume_input := ctx.resume_inputs.get('req2'):
        yield Event(state={'input2': resume_input['text']})

      have_req1 = 'input1' in ctx.state or 'req1' in ctx.resume_inputs
      have_req2 = 'input2' in ctx.state or 'req2' in ctx.resume_inputs

      if not have_req1 or not have_req2:
        if not have_req1:
          yield RequestInput(interrupt_id='req1', message='input 1')
        if not have_req2:
          yield RequestInput(interrupt_id='req2', message='input 2')
        return

      val1 = ctx.state.get('input1') or ctx.resume_inputs['req1']['text']
      val2 = ctx.state.get('input2') or ctx.resume_inputs['req2']['text']

      yield Event(
          output={
              'input1': val1,
              'input2': val2,
          },
      )

  node_a = _SimultaneousInputsNode(name='NodeA')
  agent = Workflow(
      name='test_agent',
      edges=[Edge(from_node=START, to_node=node_a)],
  )
  app = App(
      name=request.function.__name__,
      root_agent=agent,
      resumability_config=(
          ResumabilityConfig(is_resumable=True) if resumable else None
      ),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  # Run 1: node requests both inputs simultaneously.
  events1 = await runner.run_async(testing_utils.get_user_content('start'))
  simplified1 = (
      workflow_testing_utils.simplify_events_with_node_and_agent_state(
          copy.deepcopy(events1),
      )
  )
  req_events1 = workflow_testing_utils.get_request_input_events(events1)
  assert len(req_events1) == 2
  interrupt_ids = []
  for e in req_events1:
    interrupt_ids.extend(extract_event_interrupt_ids(e))
  assert set(interrupt_ids) == {'req1', 'req2'}
  invocation_id = events1[0].invocation_id

  # Final checkpoint should show WAITING with both interrupt_ids.
  if resumable:
    final_state1 = simplified1[-1][1]
    assert final_state1['nodes']['NodeA']['status'] == (
        NodeStatus.WAITING.value
    )
    assert set(final_state1['nodes']['NodeA']['interrupts']) == {
        'req1',
        'req2',
    }

  # Run 2: provide only req1 — the node reruns and asks for req2 again.
  events2 = await runner.run_async(
      new_message=testing_utils.UserContent(
          create_request_input_response('req1', {'text': 'response 1'})
      ),
      invocation_id=invocation_id,
  )
  simplified2 = (
      workflow_testing_utils.simplify_events_with_node_and_agent_state(
          copy.deepcopy(events2),
      )
  )

  if resumable:
    final_state2 = simplified2[-1][1]
    assert final_state2['nodes']['NodeA']['status'] == (
        NodeStatus.WAITING.value
    )
    assert final_state2['nodes']['NodeA']['interrupts'] == ['req2']

  req_events2 = workflow_testing_utils.get_request_input_events(events2)
  assert len(req_events2) == 1
  assert extract_event_interrupt_ids(req_events2[0]) == {'req2'}

  # Run 3: provide req2 — now all interrupts resolved, node should rerun.
  events3 = await runner.run_async(
      new_message=testing_utils.UserContent(
          create_request_input_response('req2', {'text': 'response 2'})
      ),
      invocation_id=invocation_id,
  )
  simplified3 = (
      workflow_testing_utils.simplify_events_with_node_and_agent_state(
          copy.deepcopy(events3),
      )
  )

  # Node should have rerun and completed with both responses.
  # Last event is END_OF_AGENT, second-to-last is the final agent state.
  if resumable:
    final_state3 = simplified3[-2][1]
    assert final_state3['nodes']['NodeA']['status'] == (
        NodeStatus.COMPLETED.value
    )

  # Check the node produced the expected output (exclude workflow output).
  data_events = [
      e
      for e in events3
      if hasattr(e, 'node_info')
      and e.output is not None
      and isinstance(e.output, dict)
      and e.node_info.path.startswith(agent.name)
  ]
  assert len(data_events) == 1
  assert data_events[0].output == {
      'input1': 'response 1',
      'input2': 'response 2',
  }


@pytest.mark.parametrize(
    ('rerun', 'early_route', 'expected'),
    [
        (False, True, ['asked', 'left']),
        (True, False, ['asked', 'resumed', 'right']),
        (True, True, ['asked', 'resumed', 'right']),
    ],
)
@pytest.mark.asyncio
async def test_route_selection_on_resume(
    rerun: bool, early_route: bool, expected: list[str]
) -> None:
  """Only a node that reruns can replace its route with the user's choice."""
  visits = []

  @node(rerun_on_resume=rerun)
  def choose(ctx: Context) -> Iterator[RequestInput]:
    if 'exit' in ctx.resume_inputs:
      visits.append('resumed')
      ctx.route = ctx.resume_inputs['exit']
      return
    visits.append('asked')
    if early_route:
      ctx.route = 'left'
    yield RequestInput(interrupt_id='exit', message='Which exit?')

  def left() -> None:
    visits.append('left')

  def right() -> None:
    visits.append('right')

  workflow = Workflow(
      name='route_on_resume',
      edges=[(START, choose), (choose, {'left': left, 'right': right})],
  )
  runner = testing_utils.InMemoryRunner(node=workflow)
  events = await runner.run_async('go')
  assert workflow_testing_utils.get_request_input_events(events)
  assert visits == ['asked']

  await runner.run_async(
      testing_utils.UserContent(
          create_request_input_response('exit', {'result': 'right'})
      )
  )
  assert visits == expected


@pytest.mark.asyncio
async def test_sibling_answer_cannot_commit_a_route_while_waiting() -> None:
  """A route flushed with a second request must wait for its own answer.

  Setup: The chooser and its sibling both request input.
  Act: Start the chooser, answer the sibling, then choose right.
  Assert: The chooser asks once and only the right branch runs.
  """
  visits = []

  @node(rerun_on_resume=True)
  def choose(ctx: Context) -> Iterator[RequestInput]:
    if 'start' not in ctx.resume_inputs:
      yield RequestInput(interrupt_id='start', message='Start?')
    elif 'choice' not in ctx.resume_inputs:
      visits.append('asked')
      ctx.route = 'left'
      yield RequestInput(interrupt_id='choice', message='Which exit?')
    else:
      ctx.route = ctx.resume_inputs['choice']

  def sibling() -> Iterator[RequestInput]:
    yield RequestInput(interrupt_id='other', message='Confirm?')

  def left() -> None:
    visits.append('left')

  def right() -> None:
    visits.append('right')

  workflow = Workflow(
      name='pending_route',
      edges=[
          (START, (choose, sibling)),
          (choose, {'left': left, 'right': right}),
      ],
  )
  runner = testing_utils.InMemoryRunner(node=workflow)
  await runner.run_async('go')
  for answer in ('start', 'other', 'choice'):
    await runner.run_async(
        testing_utils.UserContent(
            create_request_input_response(answer, {'result': 'right'})
        )
    )
  assert visits == ['asked', 'right']


@pytest.mark.asyncio
async def test_late_answer_keeps_route_from_completed_rerun() -> None:
  """An answer to an unused alternative cannot reopen a finished choice.

  Setup: Either answer selects a branch. The right branch asks for confirmation.
  Act: Choose right, send a late left answer, then confirm.
  Assert: The chooser runs only once after the pause and confirmation succeeds.
  """
  choices = []

  @node(rerun_on_resume=True)
  def choose(ctx: Context) -> Iterator[RequestInput]:
    if ctx.resume_inputs:
      ctx.route = 'left' if 'left' in ctx.resume_inputs else 'right'
      choices.append(ctx.route)
      return
    yield RequestInput(interrupt_id='left', message='Go left?')
    yield RequestInput(interrupt_id='right', message='Go right?')

  @node(rerun_on_resume=True)
  def confirm(ctx: Context) -> Iterator[RequestInput | Event]:
    if 'confirm' in ctx.resume_inputs:
      yield Event(output='confirmed')
      return
    yield RequestInput(interrupt_id='confirm', message='Confirm?')

  workflow = Workflow(
      name='first_route',
      edges=[(START, choose), (choose, {'right': confirm})],
  )
  runner = testing_utils.InMemoryRunner(node=workflow)
  await runner.run_async('go')
  for answer in ('right', 'left', 'confirm'):
    events = await runner.run_async(
        testing_utils.UserContent(
            create_request_input_response(answer, {'ok': True})
        )
    )
    assert choices == ['right']
  assert any(event.output == 'confirmed' for event in events)


@pytest.mark.parametrize('alternative', [False, True])
@pytest.mark.asyncio
async def test_later_resume_replays_only_the_route_chosen_on_rerun(
    alternative: bool,
) -> None:
  """A sibling's answer cannot restore the route from before the pause.

  Setup: The chooser sets a route and asks one or two questions.
  Act: Answer one, let the rerun emit only an output, then answer the sibling.
  Assert: The old branch never runs, even with an unanswered alternative.
  """
  visits = []

  @node(rerun_on_resume=True)
  def choose(ctx: Context) -> Iterator[RequestInput | Event]:
    if 'choice' in ctx.resume_inputs:
      visits.append('resumed')
      yield Event(output='done')
      return
    ctx.route = 'left'
    yield RequestInput(interrupt_id='choice', message='Continue?')
    if alternative:
      yield RequestInput(interrupt_id='backup', message='Override?')

  def left() -> None:
    visits.append('left')

  @node(rerun_on_resume=True)
  def sibling(ctx: Context) -> Iterator[RequestInput]:
    if 'other' in ctx.resume_inputs:
      visits.append('confirmed')
      return
    yield RequestInput(interrupt_id='other', message='Confirm?')

  workflow = Workflow(
      name='replay_route',
      edges=[(START, (choose, sibling)), (choose, {'left': left})],
  )
  runner = testing_utils.InMemoryRunner(node=workflow)
  await runner.run_async('go')
  await runner.run_async(
      testing_utils.UserContent(
          create_request_input_response('choice', {'ok': True})
      )
  )
  assert visits == ['resumed']

  await runner.run_async(
      testing_utils.UserContent(
          create_request_input_response('other', {'ok': True})
      )
  )
  assert visits == ['resumed', 'confirmed']


@pytest.mark.asyncio
async def test_late_answer_after_early_route_keeps_route_from_rerun() -> None:
  """A late alternative answer cannot restore the route from before the pause.

  Setup: The chooser sets a provisional left route, then asks two alternatives.
  Act: Answer right, then send the late left answer.
  Assert: The chooser reruns once and only the right branch runs.
  """
  visits = []

  @node(rerun_on_resume=True)
  def choose(ctx: Context) -> Iterator[RequestInput]:
    if ctx.resume_inputs:
      visits.append('resumed')
      ctx.route = 'left' if 'left' in ctx.resume_inputs else 'right'
      return
    ctx.route = 'left'
    yield RequestInput(interrupt_id='left', message='Go left?')
    yield RequestInput(interrupt_id='right', message='Go right?')

  def left() -> None:
    visits.append('left')

  def right() -> str:
    visits.append('right')
    # A branch that finishes without an output runs again on a later resume
    # (https://github.com/google/adk-python/issues/7666).
    return 'done'

  workflow = Workflow(
      name='late_answer_early_route',
      edges=[(START, choose), (choose, {'left': left, 'right': right})],
  )
  runner = testing_utils.InMemoryRunner(node=workflow)
  await runner.run_async('go')
  for answer in ('right', 'left'):
    await runner.run_async(
        testing_utils.UserContent(
            create_request_input_response(answer, {'ok': True})
        )
    )
    assert visits == ['resumed', 'right']


@pytest.mark.asyncio
async def test_late_answer_does_not_rerun_node_that_finished_with_output() -> (
    None
):
  """A late alternative answer leaves a node that finished with an output alone.

  Setup: The node asks two alternatives and never sets a route.
  Act: Answer one, so the rerun finishes with an output, then answer the other.
  Assert: The node and its successor each run once.
  """
  visits = []

  @node(rerun_on_resume=True)
  def decide(ctx: Context) -> Iterator[RequestInput | Event]:
    if ctx.resume_inputs:
      visits.append(f'resumed with {sorted(ctx.resume_inputs)}')
      yield Event(output='decided')
      return
    yield RequestInput(interrupt_id='manager', message='Manager?')
    yield RequestInput(interrupt_id='finance', message='Finance?')

  def record() -> str:
    visits.append('record')
    # A node that finishes without an output runs again on a later resume
    # (https://github.com/google/adk-python/issues/7666).
    return 'recorded'

  workflow = Workflow(
      name='late_answer_output_only',
      edges=[(START, decide), (decide, record)],
  )
  runner = testing_utils.InMemoryRunner(node=workflow)
  await runner.run_async('go')
  for answer in ('finance', 'manager'):
    await runner.run_async(
        testing_utils.UserContent(
            create_request_input_response(answer, {'ok': True})
        )
    )
    assert visits == ["resumed with ['finance']", 'record']


@pytest.mark.asyncio
async def test_same_turn_sibling_answer_does_not_restore_early_route() -> None:
  """Answers for a chooser and its sibling can arrive in one message.

  Setup: The chooser sets a provisional left route, and its sibling also asks.
  Act: Answer both requests in a single message, choosing right.
  Assert: Both nodes rerun once and the left branch never runs.
  """
  visits = []

  @node(rerun_on_resume=True)
  def choose(ctx: Context) -> Iterator[RequestInput]:
    if 'choice' in ctx.resume_inputs:
      visits.append('resumed')
      ctx.route = ctx.resume_inputs['choice']
      return
    ctx.route = 'left'
    yield RequestInput(interrupt_id='choice', message='Which exit?')

  @node(rerun_on_resume=True)
  def sibling(ctx: Context) -> Iterator[RequestInput]:
    if 'other' in ctx.resume_inputs:
      visits.append('confirmed')
      return
    yield RequestInput(interrupt_id='other', message='Confirm?')

  def left() -> None:
    visits.append('left')

  def right() -> None:
    visits.append('right')

  workflow = Workflow(
      name='same_turn_answers',
      edges=[
          (START, (choose, sibling)),
          (choose, {'left': left, 'right': right}),
      ],
  )
  runner = testing_utils.InMemoryRunner(node=workflow)
  await runner.run_async('go')
  await runner.run_async(
      types.Content(
          parts=[
              create_request_input_response('choice', {'result': 'right'}),
              create_request_input_response('other', {'ok': True}),
          ],
          role='user',
      )
  )
  assert sorted(visits) == ['confirmed', 'resumed', 'right']


@pytest.mark.parametrize('resumable', [False, True])
@pytest.mark.asyncio
async def test_rerun_on_resume_node_continues_with_first_answer(
    request: pytest.FixtureRequest,
    resumable: bool,
):
  """A node waiting on alternative inputs continues with the first answer."""

  @node(rerun_on_resume=True)
  def wait_for_either(ctx: Context):
    for interrupt_id in ('approval', 'takeover'):
      if interrupt_id in ctx.resume_inputs:
        yield Event(output=ctx.resume_inputs[interrupt_id])
        return
    yield RequestInput(interrupt_id='approval', message='Approve?')
    yield RequestInput(interrupt_id='takeover', message='Take over?')

  capture = InputCapturingNode(name='capture')
  agent = Workflow(
      name='test_first_answer',
      edges=[(START, wait_for_either, capture)],
  )
  app = App(
      name=request.function.__name__,
      root_agent=agent,
      resumability_config=(
          ResumabilityConfig(is_resumable=True) if resumable else None
      ),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  events1 = await runner.run_async(testing_utils.get_user_content('go'))
  assert len(workflow_testing_utils.get_request_input_events(events1)) == 2
  inv_id = events1[0].invocation_id

  # The approval interrupt is never answered.
  events2 = await runner.run_async(
      new_message=testing_utils.UserContent(
          create_request_input_response('takeover', {'result': 'manual'})
      ),
      invocation_id=inv_id,
  )
  assert not workflow_testing_utils.get_request_input_events(events2)
  assert capture.received_inputs == ['manual']


@pytest.mark.parametrize('resumable', [False, True])
@pytest.mark.asyncio
async def test_first_answer_node_not_rerun_by_later_resume(
    request: pytest.FixtureRequest,
    resumable: bool,
):
  """A node that continued with the first answer stays done on later resumes."""
  side_effects = []

  @node(rerun_on_resume=True)
  def wait_for_either(ctx: Context):
    for interrupt_id in ('approval', 'takeover'):
      if interrupt_id in ctx.resume_inputs:
        side_effects.append(interrupt_id)
        yield Event(output=ctx.resume_inputs[interrupt_id])
        return
    yield RequestInput(interrupt_id='approval', message='Approve?')
    yield RequestInput(interrupt_id='takeover', message='Take over?')

  @node(rerun_on_resume=True)
  def confirm(node_input: str, ctx: Context):
    if 'confirm' in ctx.resume_inputs:
      yield Event(output={'confirmed': node_input})
      return
    yield RequestInput(interrupt_id='confirm', message='Confirm?')

  agent = Workflow(
      name='test_first_answer_later_resume',
      edges=[(START, wait_for_either, confirm)],
  )
  app = App(
      name=request.function.__name__,
      root_agent=agent,
      resumability_config=(
          ResumabilityConfig(is_resumable=True) if resumable else None
      ),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  events1 = await runner.run_async(testing_utils.get_user_content('go'))
  inv_id = events1[0].invocation_id

  # The approval interrupt is never answered.
  await runner.run_async(
      new_message=testing_utils.UserContent(
          create_request_input_response('takeover', {'result': 'manual'})
      ),
      invocation_id=inv_id,
  )
  assert side_effects == ['takeover']

  events3 = await runner.run_async(
      new_message=testing_utils.UserContent(
          create_request_input_response('confirm', {'ok': True})
      ),
      invocation_id=inv_id,
  )

  assert side_effects == ['takeover']
  outputs = [e.output for e in events3 if e.output is not None]
  assert outputs[-1] == {'confirmed': 'manual'}


# ---------------------------------------------------------------------------
# unwrap_response tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('resumable', [False, True])
@pytest.mark.asyncio
async def test_wrapped_response_unwrapped_for_node(
    request: pytest.FixtureRequest, resumable: bool
):
  """Wrapped {"result": value} is unwrapped so the node receives the value."""
  from google.adk.workflow import FunctionNode

  def my_node():
    return RequestInput(interrupt_id='ask1', message='Give me data')

  node_a = FunctionNode(func=my_node)
  node_b = InputCapturingNode(name='NodeB')
  app = App(
      name=request.function.__name__,
      root_agent=Workflow(
          name='test_agent',
          edges=[(START, node_a), (node_a, node_b)],
      ),
      resumability_config=(
          ResumabilityConfig(is_resumable=True) if resumable else None
      ),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  events1 = await runner.run_async(testing_utils.get_user_content('go'))
  req_events = workflow_testing_utils.get_request_input_events(events1)
  assert len(req_events) == 1
  [interrupt_id] = extract_event_interrupt_ids(req_events[0])
  invocation_id = events1[0].invocation_id

  # Resume with a wrapped response (simulates adk web after rewrapping).
  await runner.run_async(
      new_message=testing_utils.UserContent(
          create_request_input_response(
              interrupt_id,
              _wrap_response('hello world'),
          )
      ),
      invocation_id=invocation_id,
  )

  # NodeB should receive the plain string, not {"result": "hello world"}.
  assert node_b.received_inputs == ['hello world']


@pytest.mark.parametrize('resumable', [False, True])
@pytest.mark.parametrize(
    'response_schema, answer, expected',
    [
        (str, '94103', '94103'),
        (str, 'true', 'true'),
        (str, 'null', 'null'),
        (str, 'abc', 'abc'),
        (str | None, '94103', '94103'),
        (str | None, 'null', 'null'),
        (str | None, 'abc', 'abc'),
        (str | int, '42', 42),
        ({'oneOf': [{'type': 'string'}, {'type': 'null'}]}, '94103', '94103'),
        (int, '42', 42),
        (None, '42', 42),
    ],
)
@pytest.mark.asyncio
async def test_wrapped_text_answer_kept_as_text_for_string_schema(
    request: pytest.FixtureRequest,
    resumable: bool,
    response_schema: Any,
    answer: str,
    expected: Any,
):
  """A typed answer is parsed according to the response schema.

  It is kept as text for a string-only schema and still JSON-parsed otherwise.
  """
  from google.adk.workflow import FunctionNode

  def ask():
    return RequestInput(
        interrupt_id='ask1',
        message='Zip code?',
        response_schema=response_schema,
    )

  node_a = FunctionNode(func=ask)
  node_b = InputCapturingNode(name='NodeB')
  app = App(
      name=request.function.__name__,
      root_agent=Workflow(
          name='test_agent',
          edges=[(START, node_a), (node_a, node_b)],
      ),
      resumability_config=(
          ResumabilityConfig(is_resumable=True) if resumable else None
      ),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  events1 = await runner.run_async(testing_utils.get_user_content('go'))
  [interrupt_id] = extract_event_interrupt_ids(
      workflow_testing_utils.get_request_input_events(events1)[0]
  )

  # adk run and adk web send typed text wrapped as {"result": text}.
  await runner.run_async(
      new_message=testing_utils.UserContent(
          create_request_input_response(interrupt_id, _wrap_response(answer))
      ),
      invocation_id=events1[0].invocation_id,
  )

  assert node_b.received_inputs == [expected]


@pytest.mark.parametrize('resumable', [False, True])
@pytest.mark.asyncio
async def test_dict_response_not_unwrapped(
    request: pytest.FixtureRequest, resumable: bool
):
  """A dict response without single "result" key passes through unchanged."""
  from google.adk.workflow import FunctionNode

  def my_node():
    return RequestInput(interrupt_id='ask1', message='Give me data')

  node_a = FunctionNode(func=my_node)
  node_b = InputCapturingNode(name='NodeB')
  app = App(
      name=request.function.__name__,
      root_agent=Workflow(
          name='test_agent',
          edges=[(START, node_a), (node_a, node_b)],
      ),
      resumability_config=(
          ResumabilityConfig(is_resumable=True) if resumable else None
      ),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  events1 = await runner.run_async(testing_utils.get_user_content('go'))
  req_events = workflow_testing_utils.get_request_input_events(events1)
  assert len(req_events) == 1
  [interrupt_id] = extract_event_interrupt_ids(req_events[0])
  invocation_id = events1[0].invocation_id

  # Resume with a raw dict (programmatic API or adk web with JSON dict input).
  raw_dict = {'name': 'John', 'age': 30}
  await runner.run_async(
      new_message=testing_utils.UserContent(
          create_request_input_response(interrupt_id, raw_dict)
      ),
      invocation_id=invocation_id,
  )

  # NodeB should receive the dict as-is.
  assert node_b.received_inputs == [{'name': 'John', 'age': 30}]


@pytest.mark.parametrize('resumable', [False, True])
@pytest.mark.asyncio
async def test_request_input_rerun_with_same_interrupt_id(
    request: pytest.FixtureRequest, resumable: bool
):
  """Reusing the same interrupt_id across loop iterations works.

  Regression test: state reconstruction matched FCs and FRs by set
  membership, so a previous FR with the same ID made the current
  interrupt appear "already resolved", causing the workflow to
  restart from scratch instead of resuming.
  """

  @node(rerun_on_resume=True)
  def review(ctx: Context):
    resume = ctx.resume_inputs.get('review')
    if not resume:
      yield RequestInput(
          interrupt_id='review',
          message='Approve or revise?',
      )
      return
    if resume == 'approve':
      yield Event(output='approved', route='approved')
    else:
      yield Event(route='revise')

  def process():
    return 'draft'

  capture = InputCapturingNode(name='capture')
  agent = Workflow(
      name='test_rerun_same_id',
      edges=[
          (START, process, review),
          (review, {'revise': process, 'approved': capture}),
      ],
  )
  app = App(
      name=request.function.__name__,
      root_agent=agent,
      resumability_config=(
          ResumabilityConfig(is_resumable=True) if resumable else None
      ),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  # Turn 1: start → process → review → interrupt
  events1 = await runner.run_async(testing_utils.get_user_content('go'))
  req1 = workflow_testing_utils.get_request_input_events(events1)
  assert len(req1) == 1
  assert 'review@1' in req1[0].node_info.path
  inv_id = events1[0].invocation_id

  # Turn 2: revise → process reruns → review reruns → interrupt again
  events2 = await runner.run_async(
      new_message=testing_utils.UserContent(
          create_request_input_response('review', {'result': 'revise'})
      ),
      invocation_id=inv_id,
  )
  req2 = workflow_testing_utils.get_request_input_events(events2)
  assert len(req2) == 1, 'Expected second interrupt after revise'
  assert 'review@2' in req2[0].node_info.path
  inv_id = events2[0].invocation_id

  # Turn 3: approve → should complete, not loop
  events3 = await runner.run_async(
      new_message=testing_utils.UserContent(
          create_request_input_response('review', {'result': 'approve'})
      ),
      invocation_id=inv_id,
  )
  req3 = workflow_testing_utils.get_request_input_events(events3)
  assert len(req3) == 0, 'Should not interrupt again after approve'
  assert capture.received_inputs == ['approved']


# ---------------------------------------------------------------------------
# auth_config tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('resumable', [False, True])
@pytest.mark.asyncio
async def test_function_node_auth_config(
    request: pytest.FixtureRequest, resumable: bool
):
  """FunctionNode with auth_config pauses for auth, then runs after creds."""
  from fastapi.openapi.models import APIKey
  from fastapi.openapi.models import APIKeyIn
  from google.adk.auth.auth_credential import AuthCredential
  from google.adk.auth.auth_credential import AuthCredentialTypes
  from google.adk.auth.auth_tool import AuthConfig
  from google.adk.workflow import FunctionNode

  auth_config = AuthConfig(
      auth_scheme=APIKey(**{'in': APIKeyIn.header, 'name': 'X-Api-Key'}),
      raw_auth_credential=AuthCredential(
          auth_type=AuthCredentialTypes.API_KEY,
          api_key='placeholder',
      ),
      credential_key='test_api_key',
  )

  call_count = 0
  received_cred = None

  def do_work(ctx: Context):
    nonlocal call_count, received_cred
    call_count += 1
    received_cred = ctx.get_auth_response(auth_config)
    return {'result': 'authed'}

  node_a = FunctionNode(
      func=do_work, auth_config=auth_config, rerun_on_resume=True
  )
  node_b = InputCapturingNode(name='NodeB')
  app = App(
      name=request.function.__name__,
      root_agent=Workflow(
          name='test_agent',
          edges=[(START, node_a), (node_a, node_b)],
      ),
      resumability_config=(
          ResumabilityConfig(is_resumable=True) if resumable else None
      ),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  # Run 1: should pause for auth.
  events1 = await runner.run_async(testing_utils.get_user_content('go'))

  auth_fc_events = workflow_testing_utils.get_auth_request_events(events1)
  assert len(auth_fc_events) == 1
  fc = auth_fc_events[0].content.parts[0].function_call
  auth_fc_id = fc.id
  invocation_id = events1[0].invocation_id
  assert call_count == 0

  # Run 2: provide auth credential — node should execute.
  auth_response = AuthConfig(
      auth_scheme=auth_config.auth_scheme,
      raw_auth_credential=auth_config.raw_auth_credential,
      exchanged_auth_credential=AuthCredential(
          auth_type=AuthCredentialTypes.API_KEY,
          api_key='real_api_key_123',
      ),
      credential_key='test_api_key',
  )

  resume_part = types.Part(
      function_response=types.FunctionResponse(
          id=auth_fc_id,
          name=REQUEST_EUC_FUNCTION_CALL_NAME,
          response=auth_response.model_dump(exclude_none=True, by_alias=True),
      )
  )
  await runner.run_async(
      new_message=testing_utils.UserContent(resume_part),
      invocation_id=invocation_id,
  )

  assert call_count == 1
  assert received_cred is not None
  assert received_cred.api_key == 'real_api_key_123'
  assert node_b.received_inputs == [{'result': 'authed'}]


@pytest.mark.asyncio
async def test_auth_credential_is_not_copied_into_checkpoint(
    request: pytest.FixtureRequest,
):
  """The resume checkpoint must not carry the credential the user supplied."""
  from fastapi.openapi.models import APIKey
  from fastapi.openapi.models import APIKeyIn
  from google.adk.auth.auth_credential import AuthCredential
  from google.adk.auth.auth_credential import AuthCredentialTypes
  from google.adk.auth.auth_tool import AuthConfig
  from google.adk.workflow import FunctionNode

  auth_config = AuthConfig(
      auth_scheme=APIKey(**{'in': APIKeyIn.header, 'name': 'X-Api-Key'}),
      raw_auth_credential=AuthCredential(
          auth_type=AuthCredentialTypes.API_KEY,
          api_key='placeholder',
      ),
      credential_key='test_api_key',
  )

  def do_work():
    return {'result': 'authed'}

  node_a = FunctionNode(
      func=do_work, auth_config=auth_config, rerun_on_resume=True
  )
  app = App(
      name=request.function.__name__,
      root_agent=Workflow(name='test_agent', edges=[(START, node_a)]),
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  events1 = await runner.run_async(testing_utils.get_user_content('go'))
  auth_fc_events = workflow_testing_utils.get_auth_request_events(events1)
  auth_fc_id = auth_fc_events[0].content.parts[0].function_call.id
  invocation_id = events1[0].invocation_id

  auth_response = AuthConfig(
      auth_scheme=auth_config.auth_scheme,
      raw_auth_credential=auth_config.raw_auth_credential,
      exchanged_auth_credential=AuthCredential(
          auth_type=AuthCredentialTypes.API_KEY,
          api_key='real_api_key_123',
      ),
      credential_key='test_api_key',
  )
  resume_part = types.Part(
      function_response=types.FunctionResponse(
          id=auth_fc_id,
          name=REQUEST_EUC_FUNCTION_CALL_NAME,
          response=auth_response.model_dump(exclude_none=True, by_alias=True),
      )
  )
  await runner.run_async(
      new_message=testing_utils.UserContent(resume_part),
      invocation_id=invocation_id,
  )

  checkpoints = [
      e.actions.agent_state
      for e in runner.session.events
      if e.actions.agent_state
  ]
  assert checkpoints, 'expected the resumable run to persist a checkpoint'
  assert 'real_api_key_123' not in json.dumps(checkpoints)


@pytest.mark.parametrize('resumable', [False, True])
@pytest.mark.asyncio
async def test_second_auth_node_skips_auth_when_credential_exists(
    request: pytest.FixtureRequest, resumable: bool
):
  """Second FunctionNode with same credential_key skips auth if cred already stored."""
  from fastapi.openapi.models import APIKey
  from fastapi.openapi.models import APIKeyIn
  from google.adk.auth.auth_credential import AuthCredential
  from google.adk.auth.auth_credential import AuthCredentialTypes
  from google.adk.auth.auth_tool import AuthConfig

  auth_config = AuthConfig(
      auth_scheme=APIKey(**{'in': APIKeyIn.header, 'name': 'X-Api-Key'}),
      raw_auth_credential=AuthCredential(
          auth_type=AuthCredentialTypes.API_KEY,
          api_key='placeholder',
      ),
      credential_key='shared_key',
  )

  call_log = []

  @node(auth_config=auth_config, rerun_on_resume=True)
  def first_task():
    call_log.append('first')
    return {'status': 'done'}

  @node(auth_config=auth_config, rerun_on_resume=True)
  def second_task():
    call_log.append('second')
    return {'status': 'done'}

  node_a = first_task
  node_b = second_task
  sink = InputCapturingNode(name='sink')

  app = App(
      name=request.function.__name__,
      root_agent=Workflow(
          name='test_agent',
          edges=[(START, node_a), (node_a, node_b), (node_b, sink)],
      ),
      resumability_config=(
          ResumabilityConfig(is_resumable=True) if resumable else None
      ),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  # Run 1: node_a pauses for auth.
  events1 = await runner.run_async(testing_utils.get_user_content('go'))
  auth_fc_events = workflow_testing_utils.get_auth_request_events(events1)
  assert len(auth_fc_events) == 1
  fc = auth_fc_events[0].content.parts[0].function_call
  auth_fc_id = fc.id
  invocation_id = events1[0].invocation_id
  assert not call_log

  # Run 2: provide credential — node_a runs, node_b should skip auth and run too.
  auth_response = AuthConfig(
      auth_scheme=auth_config.auth_scheme,
      raw_auth_credential=auth_config.raw_auth_credential,
      exchanged_auth_credential=AuthCredential(
          auth_type=AuthCredentialTypes.API_KEY,
          api_key='the_real_key',
      ),
      credential_key='shared_key',
  )
  resume_part = types.Part(
      function_response=types.FunctionResponse(
          id=auth_fc_id,
          name=REQUEST_EUC_FUNCTION_CALL_NAME,
          response=auth_response.model_dump(exclude_none=True, by_alias=True),
      )
  )
  await runner.run_async(
      new_message=testing_utils.UserContent(resume_part),
      invocation_id=invocation_id,
  )

  # Both nodes ran — node_b did NOT pause for a second auth request.
  assert call_log == ['first', 'second']
  assert sink.received_inputs == [{'status': 'done'}]


# --- Tests for input/triggered_by restoration on resume ---


class _InputCapturingRerunNode(BaseNode):
  """A rerun_on_resume node that captures node_input and triggered_by."""

  model_config = ConfigDict(arbitrary_types_allowed=True)

  rerun_on_resume: bool = Field(default=True)
  captured_inputs: list[Any] = Field(default_factory=list)

  @override
  async def _run_impl(
      self, *, ctx: Context, node_input: Any
  ) -> AsyncGenerator[Any, None]:
    self.captured_inputs.append(node_input)

    if resume_input := ctx.resume_inputs.get('approval'):
      yield Event(output={'approved': resume_input})
    else:
      yield RequestInput(message='Need approval', interrupt_id='approval')


@pytest.mark.parametrize('resumable', [False, True])
@pytest.mark.asyncio
async def test_resume_preserves_node_input(
    request: pytest.FixtureRequest, resumable: bool
):
  """After resume, a rerun node receives the predecessor's output as input."""
  node_a = _TestingNode(name='NodeA', message='output_from_a')
  node_b = _InputCapturingRerunNode(name='NodeB')
  node_c = InputCapturingNode(name='NodeC')

  agent = Workflow(
      name='test_agent',
      edges=[
          Edge(from_node=START, to_node=node_a),
          Edge(from_node=node_a, to_node=node_b),
          Edge(from_node=node_b, to_node=node_c),
      ],
  )
  app = App(
      name=request.function.__name__,
      root_agent=agent,
      resumability_config=(
          ResumabilityConfig(is_resumable=True) if resumable else None
      ),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  # Run 1: NodeA completes, NodeB interrupts.
  events1 = await runner.run_async(testing_utils.get_user_content('go'))
  invocation_id = events1[0].invocation_id
  req_events = workflow_testing_utils.get_request_input_events(events1)
  assert len(req_events) == 1
  [interrupt_id] = extract_event_interrupt_ids(req_events[0])

  # First run should have received NodeA's output.
  assert len(node_b.captured_inputs) == 1
  assert node_b.captured_inputs[0] == 'output_from_a'

  # Run 2: resume with approval.
  events2 = await runner.run_async(
      new_message=testing_utils.UserContent(
          create_request_input_response(interrupt_id, {'yes': True})
      ),
      invocation_id=invocation_id,
  )

  # Second run (rerun on resume) should also receive NodeA's output.
  assert len(node_b.captured_inputs) == 2
  assert node_b.captured_inputs[1] == 'output_from_a'

  # NodeC should have received NodeB's output.
  assert len(node_c.received_inputs) == 1
  assert node_c.received_inputs[0] == {'approved': {'yes': True}}


@pytest.mark.parametrize('resumable', [False, True])
@pytest.mark.asyncio
async def test_resume_preserves_input_from_start(
    request: pytest.FixtureRequest, resumable: bool
):
  """After resume, a node directly after START receives workflow input."""
  node_a = _InputCapturingRerunNode(name='NodeA')

  agent = Workflow(
      name='test_agent',
      edges=[Edge(from_node=START, to_node=node_a)],
  )
  app = App(
      name=request.function.__name__,
      root_agent=agent,
      resumability_config=(
          ResumabilityConfig(is_resumable=True) if resumable else None
      ),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  # Run 1: NodeA interrupts.
  events1 = await runner.run_async(testing_utils.get_user_content('hello'))
  invocation_id = events1[0].invocation_id
  req_events = workflow_testing_utils.get_request_input_events(events1)
  assert len(req_events) == 1
  [interrupt_id] = extract_event_interrupt_ids(req_events[0])

  # First run: triggered_by should be START.
  assert len(node_a.captured_inputs) == 1

  # Run 2: resume.
  await runner.run_async(
      new_message=testing_utils.UserContent(
          create_request_input_response(interrupt_id, {'ok': True})
      ),
      invocation_id=invocation_id,
  )

  # Second run: triggered_by should still be START.
  assert len(node_a.captured_inputs) == 2


@pytest.mark.parametrize('resumable', [False, True])
@pytest.mark.asyncio
async def test_resume_fan_in_both_predecessors_completed(
    request: pytest.FixtureRequest, resumable: bool
):
  """Fan-in: node C has two predecessors (A, B) that both completed.

  After resume, _find_predecessor_input should pick one of the available
  predecessor outputs for C.
  """
  node_a = _TestingNode(name='NodeA', message='output_from_a')
  node_b = _TestingNode(name='NodeB', message='output_from_b')
  node_c = _InputCapturingRerunNode(name='NodeC')

  agent = Workflow(
      name='test_agent',
      edges=[
          Edge(from_node=START, to_node=node_a),
          Edge(from_node=START, to_node=node_b),
          Edge(from_node=node_a, to_node=node_c),
          Edge(from_node=node_b, to_node=node_c),
      ],
  )
  app = App(
      name=request.function.__name__,
      root_agent=agent,
      resumability_config=(
          ResumabilityConfig(is_resumable=True) if resumable else None
      ),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  # Run 1: A and B complete, C interrupts.
  events1 = await runner.run_async(testing_utils.get_user_content('go'))
  invocation_id = events1[0].invocation_id

  # C should have been triggered twice (once per predecessor).
  req_events = workflow_testing_utils.get_request_input_events(events1)
  assert len(req_events) >= 1
  [interrupt_id] = extract_event_interrupt_ids(req_events[0])

  # First run: C's input should come from one of its predecessors.
  assert len(node_c.captured_inputs) >= 1
  assert node_c.captured_inputs[0] in ('output_from_a', 'output_from_b')

  # Run 2: resume with approval.
  events2 = await runner.run_async(
      new_message=testing_utils.UserContent(
          create_request_input_response(interrupt_id, {'yes': True})
      ),
      invocation_id=invocation_id,
  )

  # After resume, C should again receive a valid predecessor output.
  assert len(node_c.captured_inputs) >= 2
  assert node_c.captured_inputs[-1] in ('output_from_a', 'output_from_b')


@pytest.mark.parametrize('resumable', [False, True])
@pytest.mark.asyncio
async def test_resume_loop_receives_latest_input(
    request: pytest.FixtureRequest, resumable: bool
):
  """Loop: START -> A -> B --(loop)--> A.

  On the first iteration A receives START input and interrupts.
  After resume, A completes and triggers B. B routes back to A.
  On the loop-back iteration, A should receive B's output (not START
  input) and run_id should increment.

  Captures:
    [0] = first run (START input, interrupts)
    [1] = rerun on resume (START input, completes with approval)
    [2] = loop-back from B (B's output, interrupts again)
  """
  from google.adk.workflow._graph import Edge as GraphEdge

  class _RoutingNode(BaseNode):
    """A node that produces output with a route."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    route: str = Field(default='')
    message: str = Field(default='')

    @override
    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      yield Event(output=self.message, route=self.route)

  node_a = _InputCapturingRerunNode(name='NodeA')
  node_b = _RoutingNode(name='NodeB', message='output_from_b', route='loop')

  agent = Workflow(
      name='test_agent',
      edges=[
          Edge(from_node=START, to_node=node_a),
          Edge(from_node=node_a, to_node=node_b),
          GraphEdge(from_node=node_b, to_node=node_a, route='loop'),
      ],
  )
  app = App(
      name=request.function.__name__,
      root_agent=agent,
      resumability_config=(
          ResumabilityConfig(is_resumable=True) if resumable else None
      ),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  # Run 1: A interrupts on first iteration.
  events1 = await runner.run_async(testing_utils.get_user_content('hello'))
  invocation_id = events1[0].invocation_id
  req_events = workflow_testing_utils.get_request_input_events(events1)
  assert len(req_events) == 1
  [interrupt_id] = extract_event_interrupt_ids(req_events[0])

  # First iteration: triggered by START.
  assert len(node_a.captured_inputs) == 1

  # Run 2: resume A -> A completes -> B fires -> B routes 'loop' -> A runs again.
  events2 = await runner.run_async(
      new_message=testing_utils.UserContent(
          create_request_input_response(interrupt_id, {'ok': True})
      ),
      invocation_id=invocation_id,
  )

  # Three captures: first run, rerun on resume, loop-back from B.
  assert len(node_a.captured_inputs) == 3

  # Capture[1] = rerun on resume, still triggered by START.

  # Capture[2] = loop-back from B with B's output.
  assert node_a.captured_inputs[2] == 'output_from_b'

  # run_id should have incremented (visible in event paths).
  node_a_paths = [
      e.node_info.path
      for e in events1 + events2
      if e.node_info and e.node_info.path and 'NodeA@' in e.node_info.path
  ]
  run_ids = sorted({p.split('NodeA@')[1].split('/')[0] for p in node_a_paths})
  assert len(run_ids) >= 2, f'Expected multiple run_ids, got {run_ids}'


@pytest.mark.asyncio
async def test_multiple_invocations_isolation(request: pytest.FixtureRequest):
  """Verify that a new invocation ignores events from a previous invocation."""

  run_counts = []

  class CounterNode(BaseNode):
    name: str = Field(default='counter_node')

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      run_counts.append(1)
      yield f'Run {len(run_counts)}'

  node_a = CounterNode()
  wf = Workflow(name='wf', edges=[(START, node_a)])

  ss = InMemorySessionService()
  runner = Runner(app_name='test', node=wf, session_service=ss)
  session = await ss.create_session(app_name='test', user_id='u')

  # Invocation 1
  msg1 = types.Content(parts=[types.Part(text='go 1')], role='user')
  events1 = []
  async for event in runner.run_async(
      user_id='u', session_id=session.id, new_message=msg1
  ):
    events1.append(event)

  assert len(run_counts) == 1

  # Invocation 2 (New invocation in SAME session)
  msg2 = types.Content(parts=[types.Part(text='go 2')], role='user')
  events2 = []
  async for event in runner.run_async(
      user_id='u', session_id=session.id, new_message=msg2
  ):
    events2.append(event)

  # If isolation works, CounterNode should run AGAIN!
  assert len(run_counts) == 2


@pytest.mark.asyncio
async def test_multiple_pending_interrupts_isolation(
    request: pytest.FixtureRequest,
):
  """Verify that responding to one interrupt resumes its specific invocation and ignores others."""

  class InterruptNode(BaseNode):
    name: str = Field(default='interrupt_node')
    rerun_on_resume: bool = Field(default=True)

    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      text = node_input.parts[0].text if node_input else ''
      if ctx.resume_inputs and 'req1' in ctx.resume_inputs:
        yield Event(output=f"Resumed 1: {ctx.resume_inputs['req1']['ans']}")
        return
      if ctx.resume_inputs and 'req2' in ctx.resume_inputs:
        yield Event(output=f"Resumed 2: {ctx.resume_inputs['req2']['ans']}")
        return

      fc_id = 'req1' if '1' in text else 'req2'
      yield Event(
          content=types.Content(
              parts=[
                  types.Part(
                      function_call=types.FunctionCall(
                          name=REQUEST_INPUT_FUNCTION_CALL_NAME,
                          args={
                              'interruptId': fc_id,
                              'message': f'input {fc_id}',
                          },
                          id=fc_id,
                      )
                  )
              ]
          ),
          long_running_tool_ids={fc_id},
      )
      return

  node = InterruptNode()
  wf = Workflow(name='wf', edges=[(START, node)])

  runner = testing_utils.InMemoryRunner(node=wf)

  # Invocation 1: yields req1
  events1 = await runner.run_async('go 1')

  # Find the function call ID generated for req1
  fc_event = workflow_testing_utils.find_function_call_event(
      events1, REQUEST_INPUT_FUNCTION_CALL_NAME
  )
  function_call_id = fc_event.content.parts[0].function_call.id

  # Invocation 2: yields req2 (New run, same session)
  events2 = await runner.run_async('go 2')

  # Invocation 3: respond to req1
  msg3 = types.Content(
      parts=[
          types.Part(
              function_response=types.FunctionResponse(
                  name=REQUEST_INPUT_FUNCTION_CALL_NAME,
                  id=function_call_id,
                  response={'ans': 'val1'},
              )
          )
      ],
      role='user',
  )
  events3 = await runner.run_async(msg3)

  # Verify that Invocation 1 resumed and produced output
  outputs3 = [e.output for e in events3 if e.output is not None]
  assert 'Resumed 1: val1' in outputs3


@pytest.mark.parametrize('resumable', [False, True])
@pytest.mark.asyncio
async def test_parallel_nodes_trigger_same_hitl_node(
    request: pytest.FixtureRequest, resumable: bool
):
  """Tests that two nodes running in parallel can trigger the same node with HITL."""

  @node(rerun_on_resume=True)
  def node_c(ctx: Context, node_input: Any):
    interrupt_id = f'req_c_{node_input}'
    if interrupt_id not in ctx.resume_inputs:
      yield RequestInput(interrupt_id=interrupt_id, message='input for c')
      return
    yield Event(
        output=f"c_{node_input}_{ctx.resume_inputs[interrupt_id]['text']}"
    )

  def node_a():
    return 'from_a'

  def node_b():
    return 'from_b'

  agent = Workflow(
      name='test_parallel_hitl',
      edges=[
          (START, (node_a, node_b), node_c),
      ],
  )
  app = App(
      name=request.function.__name__,
      root_agent=agent,
      resumability_config=(
          ResumabilityConfig(is_resumable=True) if resumable else None
      ),
  )

  runner = testing_utils.InMemoryRunner(app=app)

  # Run 1: should pause on first branch that triggers NodeC
  events1 = await runner.run_async(testing_utils.get_user_content('start'))
  req_events1 = workflow_testing_utils.get_request_input_events(events1)
  assert len(req_events1) == 1

  [interrupt_id_1] = extract_event_interrupt_ids(req_events1[0])
  # The first trigger for node_c would be from node_a
  assert interrupt_id_1 == 'req_c_from_a'

  invocation_id = events1[0].invocation_id

  # Run 2: resume first interrupt. This should complete node_c for 'from_a',
  # and then allow the buffered trigger from 'node_b' to be processed,
  # yielding the second interrupt.
  events2 = await runner.run_async(
      new_message=testing_utils.UserContent(
          create_request_input_response(interrupt_id_1, {'text': 'response a'})
      ),
      invocation_id=invocation_id,
  )

  req_events2 = workflow_testing_utils.get_request_input_events(events2)
  assert len(req_events2) == 1
  [interrupt_id_2] = extract_event_interrupt_ids(req_events2[0])
  assert interrupt_id_2 == 'req_c_from_b'

  outputs2 = workflow_testing_utils.get_outputs(events2)
  assert 'c_from_a_response a' in outputs2

  # Run 3: resume second interrupt. This should complete node_c for 'from_b'.
  events3 = await runner.run_async(
      new_message=testing_utils.UserContent(
          create_request_input_response(interrupt_id_2, {'text': 'response b'})
      ),
      invocation_id=invocation_id,
  )
  outputs3 = workflow_testing_utils.get_outputs(events3)
  assert 'c_from_b_response b' in outputs3


@pytest.mark.asyncio
async def test_trigger_buffer_insertion_order_deterministic(
    request: pytest.FixtureRequest,
):
  """Tests that trigger buffer processes triggers in arrival order."""
  from google.genai import types

  @node(rerun_on_resume=True)
  def node_d(ctx: Context, node_input: Any):
    interrupt_id = f'req_d_{node_input}'
    if interrupt_id not in ctx.resume_inputs:
      yield RequestInput(interrupt_id=interrupt_id, message='input for d')
      return
    yield Event(output=f'd_done_{node_input}')

  @node(rerun_on_resume=True)
  def node_e(ctx: Context, node_input: Any):
    interrupt_id = f'req_e_{node_input}'
    if interrupt_id not in ctx.resume_inputs:
      yield RequestInput(interrupt_id=interrupt_id, message='input for e')
      return
    yield Event(output=f'e_done_{node_input}')

  def source_a():
    return 'from_a'

  def source_b():
    return 'from_b'

  agent = Workflow(
      name='test_trigger_order',
      max_concurrency=1,
      edges=[
          # Start node_d and node_e to make them busy (WAITING)
          (START, node_d),
          (START, node_e),
          # Then source_a and source_b run and trigger them again
          (START, source_a, node_d),
          (START, source_b, node_e),
      ],
  )

  app_instance = App(
      name=request.function.__name__,
      root_agent=agent,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )

  runner = testing_utils.InMemoryRunner(app=app_instance)

  # Run 1: all start, node_d and node_e become WAITING.
  # source_a and source_b complete and buffer triggers.
  events1 = await runner.run_async(testing_utils.get_user_content('start'))
  req_events1 = workflow_testing_utils.get_request_input_events(events1)

  # There should be 2 interrupts (from the initial START edges)
  assert len(req_events1) == 2

  interrupt_ids = []
  for e in req_events1:
    interrupt_ids.extend(extract_event_interrupt_ids(e))

  id_d = next(id for id in interrupt_ids if 'req_d' in id)
  id_e = next(id for id in interrupt_ids if 'req_e' in id)

  invocation_id = events1[0].invocation_id

  # Run 2: We resolve BOTH initial interrupts.
  # This frees up node_d and node_e.
  # _schedule_ready_nodes will process the buffered triggers.
  # Since trigger for node_d was buffered first, and max_concurrency=1,
  # only node_d will be picked up!
  msg = types.Content(
      parts=[
          create_request_input_response(id_d, {'text': 'resolved d'}),
          create_request_input_response(id_e, {'text': 'resolved e'}),
      ],
      role='user',
  )

  events2 = await runner.run_async(
      new_message=msg,
      invocation_id=invocation_id,
  )

  req_events2 = workflow_testing_utils.get_request_input_events(events2)
  # Both interrupts are returned sequentially because yielding an interrupt frees the concurrency slot.
  assert len(req_events2) == 2
  [interrupt_id_2_first] = extract_event_interrupt_ids(req_events2[0])
  [interrupt_id_2_second] = extract_event_interrupt_ids(req_events2[1])
  # We assert that the FIRST trigger (for from_a) was processed FIRST!
  assert interrupt_id_2_first == 'req_d_from_a'
  assert interrupt_id_2_second == 'req_e_from_b'


class _BranchRouterNode(BaseNode):
  """Routes the first invocation and later invocations down different branches.

  Stands in for the LlmAgent classification in the original report: the model
  is incidental, what matters is that two invocations in one session take
  different branches, so the first invocation ends on a node the second never
  runs.
  """

  model_config = ConfigDict(arbitrary_types_allowed=True)
  seen_invocations: list[str] = Field(default_factory=list)

  @override
  async def _run_impl(
      self, *, ctx: Context, node_input: Any
  ) -> AsyncGenerator[Any, None]:
    self.seen_invocations.append(ctx.invocation_id)
    distinct = list(dict.fromkeys(self.seen_invocations))
    route = 'DONE' if len(distinct) == 1 else 'NEEDS_INPUT'
    yield Event(output=node_input, route=route)


class _ClarifyNode(BaseNode):
  """Pauses for input on first execution, emits the answer once resumed."""

  model_config = ConfigDict(arbitrary_types_allowed=True)
  rerun_on_resume: bool = Field(default=True)

  @override
  async def _run_impl(
      self, *, ctx: Context, node_input: Any
  ) -> AsyncGenerator[Any, None]:
    interrupt_id = f'clarify:{ctx.run_id}'
    response = ctx.resume_inputs.get(interrupt_id)
    if response is None:
      yield RequestInput(interrupt_id=interrupt_id, message='Which city?')
      return
    yield Event(output=f'resumed:{response}')


@pytest.mark.asyncio
async def test_request_input_resume_after_earlier_invocation_completed(
    request: pytest.FixtureRequest,
):
  """A completed earlier invocation must not block a later HITL resume.

  Regression test. The first invocation finishes on the `finish`
  branch. The second invocation takes the `clarify` branch and pauses for
  input. When the replay sequence was built from every event in the session,
  the terminal `finish` event of the first invocation entered the sequence
  and, being chronologically first, was the only key the sequence barrier
  unblocked. `finish` never runs during the resume, so the pending node waited
  out the barrier timeout and raised "Replay divergence detected".
  """
  prepare = _TestingNode(name='prepare_intent_text', message='prepped')
  router = _BranchRouterNode(name='route')
  finish = _TestingNode(name='finish', message='done')
  clarify = _ClarifyNode(name='clarify')

  agent = Workflow(
      name='test_workflow_replay_across_invocations',
      edges=[
          Edge(from_node=START, to_node=prepare),
          Edge(from_node=prepare, to_node=router),
          Edge(from_node=router, to_node=finish, route='DONE'),
          Edge(from_node=router, to_node=clarify, route='NEEDS_INPUT'),
      ],
  )
  app = App(
      name=request.function.__name__,
      root_agent=agent,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  # Invocation 1: runs to completion down the `finish` branch.
  events1 = await runner.run_async(
      testing_utils.get_user_content('who are you')
  )
  outputs1 = [e.output for e in events1 if e.output is not None]
  assert 'done' in outputs1

  # Invocation 2, same session: takes the `clarify` branch and pauses.
  events2 = await runner.run_async(
      testing_utils.get_user_content('weather please')
  )
  request_input_event = workflow_testing_utils.find_function_call_event(
      events2, REQUEST_INPUT_FUNCTION_CALL_NAME
  )
  assert request_input_event is not None
  [interrupt_id] = extract_event_interrupt_ids(request_input_event)
  invocation_id = request_input_event.invocation_id

  # Resuming must reach the pending node instead of timing out on `finish`.
  events3 = await runner.run_async(
      new_message=testing_utils.UserContent(
          create_request_input_response(interrupt_id, {'result': 'Berlin'})
      ),
      invocation_id=invocation_id,
  )

  outputs3 = [e.output for e in events3 if e.output is not None]
  assert any(
      isinstance(output, str) and output.startswith('resumed:')
      for output in outputs3
  ), outputs3


@pytest.mark.parametrize('resumable', [False, True])
@pytest.mark.asyncio
async def test_parallel_request_input_answered_in_single_message_does_not_deadlock(
    request: pytest.FixtureRequest,
    resumable: bool,
):
  """Answering parallel RequestInput pauses in one message completes without barrier timeout."""
  from google.adk.workflow import FunctionNode
  from google.adk.workflow import JoinNode

  def make_passthrough(name: str) -> FunctionNode:
    def _run(node_input: Any) -> Any:
      return node_input

    return FunctionNode(func=_run, name=name)

  def make_pause(name: str) -> FunctionNode:
    async def _ask(ctx: Context, node_input: Any):
      if name in ctx.resume_inputs:
        yield Event(output=node_input)
        return
      yield RequestInput(interrupt_id=name, message=f'{name}?')

    return FunctionNode(func=_ask, name=name, rerun_on_resume=True)

  fork = make_passthrough('fork')
  prepare = make_passthrough('prepare')
  join = JoinNode(name='join')
  approve = make_pause('approve')
  confirm = make_pause('confirm')
  step0 = make_passthrough('step0')
  step1 = make_passthrough('step1')
  step2 = make_passthrough('step2')

  agent = Workflow(
      name='parallel_hitl_wf',
      edges=[
          (START, fork),
          (fork, [step0, prepare, confirm]),
          (step0, step1),
          (step1, step2),
          (step2, join),
          (prepare, approve),
          (approve, join),
          (confirm, join),
      ],
  )
  app = App(
      name=request.function.__name__,
      root_agent=agent,
      resumability_config=(
          ResumabilityConfig(is_resumable=True) if resumable else None
      ),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  events1 = await runner.run_async(testing_utils.get_user_content('{"x": 0}'))
  req_events = workflow_testing_utils.get_request_input_events(events1)
  assert len(req_events) == 2
  invocation_id = events1[0].invocation_id

  # Respond to both parallel interrupts in a single user message.
  events2 = await runner.run_async(
      new_message=types.UserContent(
          parts=[
              create_request_input_response('confirm', {'ok': True}),
              create_request_input_response('approve', {'ok': True}),
          ]
      ),
      invocation_id=invocation_id,
  )

  assert workflow_testing_utils.get_request_input_events(events2) == []
  outputs2 = [e.output for e in events2 if e.output is not None]
  assert outputs2


@pytest.mark.parametrize('resumable', [False, True])
@pytest.mark.asyncio
async def test_parallel_nested_workflows_with_hitl_resume_does_not_deadlock(
    request: pytest.FixtureRequest,
    resumable: bool,
):
  """Resuming parallel sub-workflows where one paused and the other has a downstream node completes."""
  from google.adk.workflow import FunctionNode
  from google.adk.workflow import JoinNode

  def make_passthrough(name: str) -> FunctionNode:
    def _run(node_input: Any) -> Any:
      return node_input

    return FunctionNode(func=_run, name=name)

  async def _ask_gate(ctx: Context, node_input: Any):
    if 'gate' in ctx.resume_inputs:
      yield Event(output=node_input)
      return
    yield RequestInput(interrupt_id='gate', message='gate?')

  lint = make_passthrough('lint')
  test_node = make_passthrough('test')
  checks = Workflow(name='checks', edges=[(START, lint), (lint, test_node)])
  gate = FunctionNode(func=_ask_gate, name='gate', rerun_on_resume=True)
  record = make_passthrough('record')
  review = Workflow(name='review', edges=[(START, gate), (gate, record)])
  fork = make_passthrough('fork')
  report = make_passthrough('report')
  join = JoinNode(name='join')

  agent = Workflow(
      name='parent_wf',
      edges=[
          (START, fork),
          (fork, [checks, review]),
          (checks, report),
          (report, join),
          (review, join),
      ],
  )
  app = App(
      name=request.function.__name__,
      root_agent=agent,
      resumability_config=(
          ResumabilityConfig(is_resumable=True) if resumable else None
      ),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  events1 = await runner.run_async(testing_utils.get_user_content('{"x": 0}'))
  req_events = workflow_testing_utils.get_request_input_events(events1)
  assert len(req_events) == 1
  invocation_id = events1[0].invocation_id

  events2 = await runner.run_async(
      new_message=testing_utils.UserContent(
          create_request_input_response('gate', {'ok': True})
      ),
      invocation_id=invocation_id,
  )

  assert workflow_testing_utils.get_request_input_events(events2) == []
  outputs2 = [e.output for e in events2 if e.output is not None]
  assert outputs2


@pytest.mark.asyncio
async def test_confirmation_after_parallel_agent_node_survives_resume(
    request: pytest.FixtureRequest,
):
  """A HITL resume keeps a node after a ParallelAgent node on its branch.

  On resume the ParallelAgent node is replayed from its stored events, which
  include its sub-agents' relayed events. Its successor must resume on the
  branch it paused on, not on whichever sub-branch spoke last, or it no
  longer finds the confirmation it asked for and never runs the tool.
  """
  confirmation_name = (
      _function_call_names.REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
  )
  booked = []

  def book() -> dict[str, str]:
    """Books the trip."""
    booked.append('trip')
    return {'result': 'booked'}

  research = ParallelAgent(
      name='research',
      sub_agents=[
          LlmAgent(
              name='researcher_a',
              model=testing_utils.MockModel.create(responses=['from a']),
          ),
          LlmAgent(
              name='researcher_b',
              model=testing_utils.MockModel.create(responses=['from b']),
          ),
      ],
  )
  booker = LlmAgent(
      name='booker',
      model=testing_utils.MockModel.create(
          responses=[
              types.Part.from_function_call(name='book', args={}),
              'Booked.',
          ]
      ),
      tools=[FunctionTool(func=book, require_confirmation=True)],
  )
  app = App(
      name=request.function.__name__,
      root_agent=Workflow(name='wf', edges=[(START, research, booker)]),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  events1 = await runner.run_async(testing_utils.get_user_content('start'))
  confirmation_call = next(
      part.function_call
      for event in events1
      for part in (event.content.parts if event.content else None) or []
      if part.function_call and part.function_call.name == confirmation_name
  )
  events2 = await runner.run_async(
      new_message=testing_utils.UserContent(
          types.Part(
              function_response=types.FunctionResponse(
                  id=confirmation_call.id,
                  name=confirmation_name,
                  response={'confirmed': True},
              )
          )
      ),
      invocation_id=events1[0].invocation_id,
  )

  assert booked == ['trip']
  assert {e.branch for e in events1 + events2 if e.author == 'booker'} == {None}


class _GatherNode(BaseNode):
  """Collects inputs in state and emits every `batch` inputs.

  This is the accumulate-then-emit pattern `wait_for_output` is meant for.
  """

  batch: int = 2
  calls: list[Any] = Field(default_factory=list)

  @override
  async def _run_impl(
      self, *, ctx: Context, node_input: Any
  ) -> AsyncGenerator[Any, None]:
    self.calls.append(node_input)
    seen = list(ctx.state.get('seen') or []) + [node_input]
    ctx.state['seen'] = seen
    if len(seen) % self.batch == 0:
      yield Event(output=seen[-self.batch :])


def _gather_app(
    request: pytest.FixtureRequest, agent: Workflow, resumable: bool
) -> App:
  return App(
      name=request.function.__name__,
      root_agent=agent,
      resumability_config=(
          ResumabilityConfig(is_resumable=True) if resumable else None
      ),
  )


@pytest.mark.parametrize('resumable', [False, True])
@pytest.mark.asyncio
async def test_resume_does_not_rerun_superseded_waiting_run(
    request: pytest.FixtureRequest, resumable: bool
):
  """START -> A -> Gather, START -> B -> Gather, Gather -> Ask -> Done.

  Gather waits after A's output (Gather@1) and emits after B's (Gather@2).
  Answering Ask must not run Gather@1 again: Gather@2 already superseded it.
  """
  gather = _GatherNode(name='Gather', wait_for_output=True)
  ask = RequestInputNode(name='Ask')
  done = InputCapturingNode(name='Done')
  agent = Workflow(
      name='test_agent',
      edges=[
          (START, _TestingNode(name='A', message='a'), gather),
          (START, _TestingNode(name='B', message='b'), gather),
          (gather, ask, done),
      ],
  )
  runner = testing_utils.InMemoryRunner(
      app=_gather_app(request, agent, resumable)
  )

  events1 = await runner.run_async(testing_utils.get_user_content('go'))
  [interrupt_id] = extract_event_interrupt_ids(
      workflow_testing_utils.get_request_input_events(events1)[0]
  )
  assert sorted(gather.calls) == ['a', 'b']

  await runner.run_async(
      new_message=testing_utils.UserContent(
          create_request_input_response(interrupt_id, {'yes': True})
      ),
      invocation_id=events1[0].invocation_id,
  )

  assert sorted(gather.calls) == ['a', 'b']
  assert done.received_inputs == [{'yes': True}]
  assert sorted(runner.session.state['seen']) == ['a', 'b']


@pytest.mark.parametrize('resumable', [False, True])
@pytest.mark.asyncio
async def test_resume_does_not_rerun_waiting_run_before_its_next_trigger(
    request: pytest.FixtureRequest, resumable: bool
):
  """START -> A -> Gather, START -> Ask -> B -> Gather, Gather -> Done.

  Gather waits after A's output while Ask pauses for the user. Answering Ask
  must not run Gather again with A's output: it should stay waiting until B's
  output arrives, then emit both.
  """
  gather = _GatherNode(name='Gather', wait_for_output=True)
  ask = RequestInputNode(name='Ask')
  done = InputCapturingNode(name='Done')
  agent = Workflow(
      name='test_agent',
      edges=[
          (START, _TestingNode(name='A', message='a'), gather),
          (START, ask, _TestingNode(name='B', message='b'), gather),
          (gather, done),
      ],
  )
  runner = testing_utils.InMemoryRunner(
      app=_gather_app(request, agent, resumable)
  )

  events1 = await runner.run_async(testing_utils.get_user_content('go'))
  [interrupt_id] = extract_event_interrupt_ids(
      workflow_testing_utils.get_request_input_events(events1)[0]
  )
  assert gather.calls == ['a']

  await runner.run_async(
      new_message=testing_utils.UserContent(
          create_request_input_response(interrupt_id, {'yes': True})
      ),
      invocation_id=events1[0].invocation_id,
  )

  assert gather.calls == ['a', 'b']
  assert done.received_inputs == [['a', 'b']]
  assert runner.session.state['seen'] == ['a', 'b']


class _LapRouterNode(BaseNode):
  """Routes 'loop' until it has run `laps` times, then 'stop'."""

  laps: int = 3

  @override
  async def _run_impl(
      self, *, ctx: Context, node_input: Any
  ) -> AsyncGenerator[Any, None]:
    lap = (ctx.state.get('lap') or 0) + 1
    ctx.state['lap'] = lap
    yield Event(output=lap, route='loop' if lap < self.laps else 'stop')


@pytest.mark.parametrize('resumable', [False, True])
@pytest.mark.asyncio
async def test_resume_does_not_rerun_waiting_runs_from_earlier_loop_laps(
    request: pytest.FixtureRequest, resumable: bool
):
  """START -> A -> Gather, A -> B -> Gather, Gather -> Router.

  Router loops back to A twice, then routes to Ask -> Done. Each lap leaves
  one waiting run of Gather. Answering Ask must not rerun them, which would
  feed Gather extra inputs, run the loop again and ask a second time.
  """
  gather = _GatherNode(name='Gather', wait_for_output=True)
  node_a = _TestingNode(name='A', message='a')
  node_b = _TestingNode(name='B', message='b')
  router = _LapRouterNode(name='Router')
  ask = RequestInputNode(name='Ask')
  done = InputCapturingNode(name='Done')
  agent = Workflow(
      name='test_agent',
      edges=[
          (START, node_a, gather),
          (node_a, node_b, gather),
          (gather, router),
          (router, {'loop': node_a, 'stop': ask}),
          (ask, done),
      ],
  )
  runner = testing_utils.InMemoryRunner(
      app=_gather_app(request, agent, resumable)
  )

  events1 = await runner.run_async(testing_utils.get_user_content('go'))
  [interrupt_id] = extract_event_interrupt_ids(
      workflow_testing_utils.get_request_input_events(events1)[0]
  )
  assert gather.calls == ['a', 'b'] * 3

  events2 = await asyncio.wait_for(
      runner.run_async(
          new_message=testing_utils.UserContent(
              create_request_input_response(interrupt_id, {'yes': True})
          ),
          invocation_id=events1[0].invocation_id,
      ),
      timeout=10,
  )

  assert gather.calls == ['a', 'b'] * 3
  assert done.received_inputs == [{'yes': True}]
  assert not workflow_testing_utils.get_request_input_events(events2)
  assert runner.session.state['lap'] == 3


@pytest.mark.asyncio
async def test_aborted_request_input_reruns_node_on_same_invocation_resume():
  """Resuming an aborted invocation reruns the paused node, not done ones.

  Setup: START -> [node_a (rerun_on_resume=True), node_b, gate] -> join ->
    collect.
  Act:
    - Run 1: abort after node_a requests input and node_b outputs while gate
      waits.
    - Run 2: release gate and resume the same invocation with no new message.
    - Run 3: answer the fresh interrupt on the same invocation.
  Assert:
    - Run 1: emits INVOCATION_ABORTED after node_a and node_b run once.
    - Run 2: node_a reruns and re-emits RequestInput; node_b does not rerun.
    - Run 3: collect outputs 'approved:True|from_b' with node_b still at 1 run.
  """
  a_runs = 0
  b_runs = 0
  gate_release = asyncio.Event()
  abort_signal = asyncio.Event()

  @node(rerun_on_resume=True)
  async def node_a(ctx: Context):
    nonlocal a_runs
    a_runs += 1
    if 'ask' in ctx.resume_inputs:
      yield Event(output=f"approved:{ctx.resume_inputs['ask']['ok']}")
      return
    yield Event(output='partial')
    yield RequestInput(interrupt_id='ask', message='approve?')

  @node
  def node_b() -> str:
    nonlocal b_runs
    b_runs += 1
    return 'from_b'

  @node
  async def gate() -> str:
    await gate_release.wait()
    return 'gate_done'

  @node
  def collect(node_input: dict[str, Any]) -> str:
    return f"{node_input['node_a']}|{node_input['node_b']}"

  join = JoinNode(name='join')
  wf = Workflow(
      name='wf',
      edges=[
          (START, [node_a, node_b, gate]),
          ([node_a, node_b, gate], join),
          (join, collect),
      ],
  )
  ss = InMemorySessionService()
  runner = workflow_testing_utils.create_runner(
      app_name='test', node=wf, session_service=ss
  )
  session = await ss.create_session(app_name='test', user_id='u')

  # Run 1: abort once node_a emitted its RequestInput and node_b completed.
  events1: list[Event] = []
  saw_ask = False
  saw_b = False
  msg1 = types.Content(role='user', parts=[types.Part(text='start')])
  async for event in runner.run_async(
      user_id='u',
      session_id=session.id,
      new_message=msg1,
      abort_signal=abort_signal,
  ):
    events1.append(event)
    if extract_event_interrupt_ids(event):
      saw_ask = True
    if event.output == 'from_b':
      saw_b = True
    if saw_ask and saw_b and not abort_signal.is_set():
      abort_signal.set()

  assert a_runs == 1
  assert b_runs == 1
  assert any(e.error_code == 'INVOCATION_ABORTED' for e in events1)
  invocation_id = events1[0].invocation_id

  # Run 2: resume the aborted invocation; node_b fast-forwards, node_a reruns.
  gate_release.set()
  events2: list[Event] = []
  async for event in runner.run_async(
      user_id='u',
      session_id=session.id,
      invocation_id=invocation_id,
      new_message=None,
  ):
    events2.append(event)

  req_events2 = workflow_testing_utils.get_request_input_events(events2)
  assert len(req_events2) == 1
  assert a_runs == 2
  assert b_runs == 1
  [fresh_interrupt_id] = extract_event_interrupt_ids(req_events2[0])

  # Run 3: answer the fresh interrupt to complete the workflow.
  events3: list[Event] = []
  msg3 = types.Content(
      role='user',
      parts=[create_request_input_response(fresh_interrupt_id, {'ok': True})],
  )
  async for event in runner.run_async(
      user_id='u',
      session_id=session.id,
      invocation_id=invocation_id,
      new_message=msg3,
  ):
    events3.append(event)

  assert a_runs == 3
  assert b_runs == 1
  outputs3 = [e.output for e in events3 if e.output is not None]
  assert outputs3[-1] == 'approved:True|from_b'


@pytest.mark.asyncio
async def test_resume_keeps_branch_retried_while_sibling_waited_for_input(
    request: pytest.FixtureRequest,
) -> None:
  """Resuming keeps a branch retried in place while a sibling asked for input.

  Setup: a resumable workflow with a retry_config runs prep, then flaky and
    asker in parallel, both feeding a join. flaky fails on its first run;
    asker asks for input.
  Act:
    - Run 1: flaky is retried in place and succeeds; asker interrupts.
    - Run 2: answer asker's question.
  Assert:
    - Run 1 pauses on asker's question after prep ran once and flaky twice.
    - Run 2 runs only asker again: prep and flaky are replayed, not rerun.
    - The join receives flaky's output from its retry and asker's answer.
  """
  runs = {'prep': 0, 'flaky': 0, 'asker': 0}
  flaky_attempts: list[int] = []

  def prep() -> str:
    runs['prep'] += 1
    return 'prepped'

  def flaky(ctx: Context, node_input: str) -> str:
    del node_input
    runs['flaky'] += 1
    flaky_attempts.append(ctx.attempt_count)
    if runs['flaky'] == 1:
      raise ValueError('flaky failed')
    return 'flaky_ok'

  @node(rerun_on_resume=True)
  def asker(ctx: Context, node_input: str) -> Iterator[RequestInput | str]:
    del node_input
    runs['asker'] += 1
    if 'proceed' not in ctx.resume_inputs:
      yield RequestInput(interrupt_id='proceed', message='Proceed?')
      return
    yield f"answered_{ctx.resume_inputs['proceed']['text']}"

  agent = Workflow(
      name='retry_then_resume_wf',
      edges=[(START, prep, (flaky, asker), JoinNode(name='join'))],
      retry_config=RetryConfig(max_attempts=2, initial_delay=0.0, jitter=0.0),
  )
  app = App(
      name=request.function.__name__,
      root_agent=agent,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  events1 = await runner.run_async(testing_utils.get_user_content('start'))
  request_input_event = workflow_testing_utils.find_function_call_event(
      events1, REQUEST_INPUT_FUNCTION_CALL_NAME
  )
  assert extract_event_interrupt_ids(request_input_event) == {'proceed'}
  assert runs == {'prep': 1, 'flaky': 2, 'asker': 1}
  assert flaky_attempts == [1, 2]

  events2 = await runner.run_async(
      new_message=testing_utils.UserContent(
          create_request_input_response('proceed', {'text': 'yes'})
      ),
      invocation_id=request_input_event.invocation_id,
  )

  assert runs == {'prep': 1, 'flaky': 2, 'asker': 2}
  assert flaky_attempts == [1, 2]
  assert {
      'flaky': 'flaky_ok',
      'asker': 'answered_yes',
  } in workflow_testing_utils.get_outputs(events2)


async def _run_replay_workflow(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    edges: list[Any],
    *,
    resumable: bool = True,
    timeout_sec: float = 0.25,
    max_turns: int = 2,
    skip_id: str | None = None,
) -> tuple[int, list[Any]]:
  monkeypatch.setattr(
      _replay_manager,
      'ReplaySequenceBarrier',
      functools.partial(
          _replay_sequence_barrier.ReplaySequenceBarrier,
          timeout_sec=timeout_sec,
      ),
  )
  app = App(
      name=name,
      root_agent=Workflow(name=name, edges=edges),
      resumability_config=(
          ResumabilityConfig(is_resumable=True) if resumable else None
      ),
  )
  runner = testing_utils.InMemoryRunner(app=app)
  message = testing_utils.get_user_content('start')
  questions = 0
  outputs: list[Any] = []
  ids: list[str] = []
  for _ in range(max_turns):
    events = await asyncio.wait_for(runner.run_async(message), timeout=5.0)
    assert not [e.error_message for e in events if e.error_code]
    outputs = workflow_testing_utils.get_outputs(events)
    ids = [
        iid
        for e in events
        for iid in sorted(extract_event_interrupt_ids(e))
        if iid != skip_id
    ]
    if not ids:
      break
    questions += 1
    message = types.Content(
        role='user',
        parts=[create_request_input_response(ids[0], {'ok': True})],
    )
  assert not ids
  return questions, outputs


def _make_asker_node(*, gate: asyncio.Event | None = None) -> BaseNode:
  @node(rerun_on_resume=True)
  def ask(ctx: Context) -> Iterator[RequestInput | str]:
    if ctx.resume_inputs:
      yield 'answered'
      return
    yield RequestInput(message='ok?')

  @node(rerun_on_resume=True)
  async def asker(ctx: Context, node_input: Any) -> AsyncGenerator[str, None]:
    if gate is not None:
      await gate.wait()
    yield f'asker:{await ctx.run_node(ask, node_input=node_input)}'

  return asker


@pytest.mark.asyncio
async def test_resume_consumes_finished_replay_before_new_loop_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Resuming a loop with a join holds reruns until earlier joins replay."""

  async def _yield_a_few_times(label: str) -> str:
    for _ in range(3):
      await asyncio.sleep(0)
    return label

  @node()
  async def a() -> str:
    return await _yield_a_few_times('a')

  @node()
  async def b() -> str:
    return await _yield_a_few_times('b')

  @node()
  def loop(ctx: Context) -> Iterator[Event]:
    visits = (ctx.state.get('visits') or 0) + 1
    ctx.state['visits'] = visits
    yield Event(output=visits, route='back' if visits < 3 else 'done')

  first = _TestingNode(name='first', message='first')
  c = _TestingNode(name='c', message='c')
  end = _TestingNode(name='end', message='end')
  asker = _make_asker_node()
  join = JoinNode(name='join')
  questions, _ = await _run_replay_workflow(
      monkeypatch,
      'loop_join_resume_wf',
      [
          (START, first),
          (first, (a, b)),
          (a, (b, join, asker)),
          (b, (join, c)),
          (c, loop),
          (loop, {'back': first}),
          ((join, asker), end),
      ],
      timeout_sec=0.5,
      max_turns=6,
  )
  assert questions == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('mode', 'resumable'),
    [
        ('non_resumable', False),
        ('nested_workflow', False),
        ('indirect_predecessor', True),
        ('unresolved_rerun_before_join', False),
    ],
)
async def test_resume_holds_barrier_blocked_rerun(
    monkeypatch: pytest.MonkeyPatch, mode: str, resumable: bool
) -> None:
  """Barrier-blocked reruns wait until earlier joins and done tasks finish."""
  h0_done, h1_done, b1_emitted = (
      asyncio.Event(),
      asyncio.Event(),
      asyncio.Event(),
  )
  a_done, join_done, b2_done = asyncio.Event(), asyncio.Event(), asyncio.Event()
  b_runs = 0
  unresolved_b2 = mode == 'unresolved_rerun_before_join'
  use_h1 = mode in ('non_resumable', 'unresolved_rerun_before_join')

  @node()
  async def h1() -> AsyncGenerator[str, None]:
    await h0_done.wait()
    yield 'h1'
    h1_done.set()

  @node()
  async def b() -> AsyncGenerator[Any, None]:
    nonlocal b_runs
    b_runs += 1
    if b_runs == 1:
      await (h1_done if use_h1 else h0_done).wait()
      yield 'b1'
      b1_emitted.set()
      await a_done.wait()
      return
    if unresolved_b2:
      yield RequestInput(interrupt_id='b2_int', message='b2?')
    else:
      await join_done.wait()
      yield 'b2'
    b2_done.set()

  @node()
  async def a_leaf() -> str:
    await b1_emitted.wait()
    return 'a'

  @node()
  def end(node_input: Any) -> str | None:
    if node_input == 'h0':
      h0_done.set()
    elif node_input in ('a', 'a2'):
      a_done.set()
    elif isinstance(node_input, dict):
      join_done.set()
    return None if unresolved_b2 else 'end'

  h0 = _TestingNode(name='h0', message='h0')
  a2 = _TestingNode(name='a2', message='a2')
  if mode == 'nested_workflow':
    a_node: BaseNode = Workflow(name='a', edges=[(START, a_leaf), (a_leaf, a2)])
    extra_edges: list[Any] = [(START, a_node)]
  elif mode == 'indirect_predecessor':
    a_node, extra_edges = a2, [(START, a_leaf), (a_leaf, a2)]
  else:
    a_node = a_leaf.model_copy(update={'name': 'a'})
    extra_edges = [(h1, end)]

  class _GatedJoin(JoinNode):

    @override
    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      if unresolved_b2:
        await b2_done.wait()
      yield Event(output=node_input, branch=ctx._invocation_context.branch)

  join = _GatedJoin(name='join')
  asker = _make_asker_node(gate=None if unresolved_b2 else b2_done)
  if unresolved_b2:
    start_nodes: tuple[BaseNode, ...] = (a_node, b, h1, h0)
    extra_edges.append((join, asker))
  elif mode == 'non_resumable':
    start_nodes = (a_node, b, h1, h0, asker)
  else:
    start_nodes = (h0, b, asker)
  questions, outputs = await _run_replay_workflow(
      monkeypatch,
      f'held_rerun_{mode}',
      [
          (START, start_nodes),
          *extra_edges,
          (h0, b),
          ((b, a_node), join),
          ((h0, a_node, join, asker), end),
      ],
      resumable=resumable,
      skip_id='b2_int' if unresolved_b2 else None,
  )
  assert questions == 1
  assert 'asker:answered' in outputs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('recorded_join', 'expected_b'), [(True, 'b1'), (False, 'b2')]
)
async def test_resume_rerun_waits_only_for_recorded_join(
    monkeypatch: pytest.MonkeyPatch, recorded_join: bool, expected_b: str
) -> None:
  """A rerun waits for a recorded join to consume its prior run, not others."""
  b1_done, w_done, join_done = asyncio.Event(), asyncio.Event(), asyncio.Event()
  b2_done = asyncio.Event()
  join_inputs: list[Any] = []
  b_runs = 0

  @node()
  async def b() -> AsyncGenerator[Any, None]:
    nonlocal b_runs
    b_runs += 1
    if b_runs == 1:
      yield 'b1'
      b1_done.set()
      return
    if recorded_join:
      yield RequestInput(interrupt_id='b2_int', message='b2?')
      return
    await w_done.wait()
    yield 'b2'
    b2_done.set()

  @node()
  async def h() -> str:
    await b1_done.wait()
    return 'h'

  @node()
  def w_leaf() -> str:
    w_done.set()
    return 'w'

  @node()
  def end(node_input: Any) -> str | None:
    if not isinstance(node_input, dict):
      return None
    join_inputs.append(node_input)
    join_done.set()
    return 'end'

  w = Workflow(name='w', edges=[(START, w_leaf)])
  join = JoinNode(name='join')
  asker = _make_asker_node(gate=join_done if recorded_join else b2_done)
  if recorded_join:
    edges = [(START, (b, w, asker)), (asker, b), ((w, b), join), (join, end)]
  else:
    edges = [
        (START, (b, h)),
        (h, (w, b, asker)),
        ((asker, b), join),
        ((w, join), end),
    ]
  questions, outputs = await _run_replay_workflow(
      monkeypatch, 'rerun_join_wf', edges, skip_id='b2_int'
  )
  assert questions == 1
  assert 'end' in outputs
  assert join_inputs[-1]['b'] == expected_b


@pytest.mark.asyncio
async def test_resume_does_not_hold_rerun_a_later_join_consumed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  """A rerun recorded before the join that consumed it is not held for it."""
  b1_done, x_done = asyncio.Event(), asyncio.Event()
  join_inputs: list[Any] = []
  b_runs = 0

  @node()
  async def b() -> str:
    nonlocal b_runs
    b_runs += 1
    if b_runs == 1:
      b1_done.set()
      return 'b1'
    await x_done.wait()
    return 'b2'

  @node()
  async def h() -> str:
    await b1_done.wait()
    return 'h'

  @node()
  def x() -> str:
    x_done.set()
    return 'x'

  class _AskingJoin(JoinNode):

    @override
    async def _run_impl(
        self, *, ctx: Context, node_input: Any
    ) -> AsyncGenerator[Any, None]:
      if not ctx.resume_inputs:
        yield RequestInput(message='join?')
        return
      join_inputs.append(node_input)
      yield Event(output='joined')

  join = _AskingJoin(name='join', rerun_on_resume=True)
  questions, outputs = await _run_replay_workflow(
      monkeypatch,
      'later_join_wf',
      [(START, (b, h)), (h, (x, b)), ((x, b), join)],
  )
  assert questions == 1
  assert 'joined' in outputs
  assert join_inputs == [{'x': 'x', 'b': 'b2'}]
