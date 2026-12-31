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

"""Tests for _LlmAgentWrapper.

Verifies that _LlmAgentWrapper correctly adapts V1 LlmAgent for use as a
workflow graph node, covering mode validation, input conversion,
content isolation, output extraction, and both old/new workflow paths.
"""

from __future__ import annotations

import asyncio as _asyncio
import datetime
from decimal import Decimal
import json
from typing import Any
from typing import Literal
from unittest import mock
from unittest.mock import MagicMock
from unittest.mock import patch
import uuid

from google.adk.agents import run_config as _run_config
from google.adk.agents.context import Context
from google.adk.agents.llm.task._task_models import TaskResult
from google.adk.agents.llm_agent import LlmAgent
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.apps.app import App
from google.adk.apps.app import ResumabilityConfig
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions
from google.adk.examples.example import Example
from google.adk.features import FeatureName
from google.adk.features import override_feature_enabled
from google.adk.flows.llm_flows.context._contents import _SINGLE_TURN_NUDGE
from google.adk.flows.llm_flows.functions import REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
from google.adk.models.registry import LLMRegistry
from google.adk.sessions.session import Session
from google.adk.tools.agent_tool import _TaskAgentTool
from google.adk.tools.example_tool import ExampleTool
from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.long_running_tool import LongRunningFunctionTool
from google.adk.tools.preload_memory_tool import PreloadMemoryTool
from google.adk.utils._agent_mode import AgentMode
from google.adk.workflow import _llm_agent_wrapper as agent_wrapper
from google.adk.workflow import node
from google.adk.workflow import START
from google.adk.workflow._llm_agent_wrapper import process_llm_agent_output
from google.adk.workflow._workflow import Workflow
from google.adk.workflow.utils._workflow_graph_utils import build_node
from google.genai import types
from pydantic import BaseModel
from pydantic import ValidationError
import pytest

from . import testing_utils as _testing_utils
from .workflow_testing_utils import create_parent_invocation_context
from .workflow_testing_utils import InputCapturingNode
from .workflow_testing_utils import TestingNode

# --- Fixtures ---


class StoryOutput(BaseModel):
  title: str
  content: str


class StoryInput(BaseModel):
  topic: str
  style: str = 'narrative'


def _make_agent(
    name: str = 'test_agent',
    mode: str = 'task',
    **kwargs,
) -> LlmAgent:
  return LlmAgent(
      name=name,
      model='gemini-2.5-flash',
      instruction='Test agent.',
      mode=mode,
      **kwargs,
  )


def _mock_agent_run(agent, finish_output=None, content_text=None):
  """Mocks agent.run_async to yield events. Returns a context manager."""

  async def fake_run_async(*args, **kwargs):
    if content_text:
      yield Event(
          invocation_id='inv',
          author=agent.name,
          content=types.Content(parts=[types.Part(text=content_text)]),
      )
    if finish_output is not None:
      # Task Delegation API: emit a finish_task FC followed by its FR.
      # The wrapper waits for the FR (so validation errors can drive a
      # retry) before extracting the FC's args as event.output.
      yield Event(
          invocation_id='inv',
          author=agent.name,
          content=types.Content(
              role='model',
              parts=[
                  types.Part(
                      function_call=types.FunctionCall(
                          name='finish_task',
                          id='ft-1',
                          args=(
                              finish_output
                              if isinstance(finish_output, dict)
                              else {'result': finish_output}
                          ),
                      )
                  )
              ],
          ),
      )
      yield Event(
          invocation_id='inv',
          author=agent.name,
          content=types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='finish_task',
                          id='ft-1',
                          response={'result': 'Task completed.'},
                      )
                  )
              ],
          ),
      )

  original = agent.run_async
  object.__setattr__(agent, 'run_async', fake_run_async)

  class _Ctx:

    def __enter__(self):
      return self

    def __exit__(self, *args):
      object.__setattr__(agent, 'run_async', original)

  return _Ctx()


def _mock_leaf_run(agent, content_text=None):
  """Mocks the agent.run_async. Returns a context manager."""
  target = agent

  async def fake_run_async(*args, **kwargs):
    if content_text:
      yield Event(output=content_text)

  original = target.run_async
  object.__setattr__(target, 'run_async', fake_run_async)

  class _Ctx:

    def __enter__(self):
      return self

    def __exit__(self, *args):
      object.__setattr__(target, 'run_async', original)

  return _Ctx()


def _new_workflow_runner(wf, test_name, *, check_invariants: bool = True):
  """Creates an InMemoryRunner for the new Workflow (root_agent path)."""
  from . import testing_utils

  app = App(name=test_name, root_agent=wf)
  return testing_utils.InMemoryRunner(
      app=app, check_invariants=check_invariants
  )


async def _make_context(test_name: str, agent: LlmAgent) -> Context:
  invocation_context = await create_parent_invocation_context(test_name, agent)
  return Context(invocation_context, node=agent)


# --- Validation ---


class TestValidation:

  def test_task_mode_accepted(self):
    """Wrapping a task-mode agent succeeds."""
    wrapper = build_node(_make_agent(mode='task'))
    assert wrapper.name == 'test_agent'

  def test_single_turn_mode_accepted(self):
    """Wrapping a single_turn-mode agent succeeds."""
    wrapper = build_node(_make_agent(mode='single_turn'))
    assert wrapper.name == 'test_agent'

  def test_chat_mode_accepted(self):
    """Wrapping a chat-mode agent succeeds."""
    wrapper = build_node(_make_agent(mode='chat'))
    assert wrapper.name == 'test_agent'

  def test_name_defaults_to_agent_name(self):
    """Wrapper name defaults to the inner agent's name."""
    wrapper = build_node(_make_agent(name='my_agent'))
    assert wrapper.name == 'my_agent'

  def test_name_can_be_overridden(self):
    """Explicit name overrides the agent's name."""
    wrapper = build_node(_make_agent(name='my_agent'), name='custom')
    assert wrapper.name == 'custom'

  def test_task_mode_waits_for_output(self):
    """Task mode sets wait_for_output=True."""
    wrapper = build_node(_make_agent(mode='task'))
    assert wrapper.wait_for_output is True

  def test_single_turn_does_not_wait_for_output(self):
    """Single_turn mode does not set wait_for_output."""
    wrapper = build_node(_make_agent(mode='single_turn'))
    assert wrapper.wait_for_output is False

  def test_rerun_on_resume_defaults_true(self):
    """Wrapper defaults to rerun_on_resume=True."""
    wrapper = build_node(_make_agent())
    assert wrapper.rerun_on_resume is True


@pytest.mark.parametrize('parallel_worker', [None, False])
def test_agent_worker_limit_requires_parallel_worker(parallel_worker):
  """An agent rejects a worker limit unless parallel worker mode is enabled."""
  with pytest.raises(
      ValidationError,
      match='max_parallel_workers can only be set when parallel_worker is True',
  ):
    LlmAgent(
        name='worker',
        parallel_worker=parallel_worker,
        max_parallel_workers=2,
    )


@pytest.mark.parametrize('max_parallel_workers', [0, -1])
def test_agent_worker_limit_must_be_positive(max_parallel_workers):
  """An agent rejects worker limits below one."""
  with pytest.raises(ValidationError, match='greater than or equal to 1'):
    LlmAgent(
        name='worker',
        parallel_worker=True,
        max_parallel_workers=max_parallel_workers,
    )


def test_agent_worker_limit_check_skips_mocked_agent_field():
  """An autospec LlmAgent mock is accepted as a field value of another model."""

  class _Holder(BaseModel):
    agent: LlmAgent

  mocked = mock.create_autospec(LlmAgent, instance=True)

  assert _Holder(agent=mocked).agent is mocked


@pytest.mark.parametrize('max_parallel_workers', [None, 1, 4])
def test_agent_worker_limit_survives_clone_and_serialization(
    max_parallel_workers,
):
  """Cloned and restored agents retain their parallel worker configuration."""
  agent = LlmAgent(
      name='worker',
      parallel_worker=True,
      max_parallel_workers=max_parallel_workers,
  )

  cloned = agent.clone()
  restored = LlmAgent.model_validate_json(agent.model_dump_json())
  built = build_node(agent)

  for worker in (cloned, restored, agent):
    assert worker.parallel_worker is True
    assert worker.max_parallel_workers == max_parallel_workers
  assert built.max_parallel_workers == max_parallel_workers


@pytest.mark.asyncio
async def test_single_turn_input_event_inherits_branch_and_scope(
    request: pytest.FixtureRequest,
):
  """Private single-turn node input is scoped to the node branch."""
  from google.adk.workflow._llm_agent_wrapper import prepare_llm_agent_input

  agent = _make_agent(mode='single_turn')
  ic = await create_parent_invocation_context(request.function.__name__, agent)
  ic.branch = 'parent.worker@1'
  ctx = Context(invocation_context=ic)
  ctx.isolation_scope = 'scope-1'

  prepare_llm_agent_input(agent, ctx, 'hello')

  event = ic.session.events[-1]
  assert event.author == 'user'
  assert event.content and event.content.role == 'user'
  assert event.branch == 'parent.worker@1'
  assert event.isolation_scope == 'scope-1'


@pytest.mark.asyncio
async def test_single_turn_input_skipped_when_resuming(
    request: pytest.FixtureRequest,
):
  """Resuming a single-turn agent node skips duplicate user input and retains initial input."""
  from google.adk.workflow._llm_agent_wrapper import prepare_llm_agent_input

  agent = _make_agent(mode='single_turn')
  ic = await create_parent_invocation_context(request.function.__name__, agent)
  ic.branch = 'parent.worker@1'
  # Pre-populate session with turn 1's initial user input
  original_event = Event(
      author='user',
      branch='parent.worker@1',
      content=types.Content(
          role='user', parts=[types.Part(text='turn 1 initial input')]
      ),
  )
  ic.session.events.append(original_event)

  ctx = Context(
      invocation_context=ic, resume_inputs={'worker@1': {'confirmed': True}}
  )

  initial_len = len(ic.session.events)
  prepare_llm_agent_input(agent, ctx, 'hello')

  # Verify no duplicate user input was appended on resume
  assert len(ic.session.events) == initial_len
  # Verify the resumed node still sees the initial user input from turn 1
  assert ic.session.events[-1].content.parts[0].text == 'turn 1 initial input'


@pytest.mark.asyncio
async def test_single_turn_input_removal_skips_comparing_history(
    request: pytest.FixtureRequest,
):
  """Removing the node's input event compares ids, not every whole event."""
  wrapper = build_node(_make_agent(mode='single_turn'))

  async def fake_run_async(_):
    yield Event(
        invocation_id='inv',
        author=wrapper.name,
        content=types.Content(parts=[types.Part(text='ok')]),
    )

  object.__setattr__(wrapper, 'run_async', fake_run_async)
  ic = await create_parent_invocation_context(
      request.function.__name__, wrapper
  )
  history = [
      Event(author='user', content=types.UserContent(f'message {i}'))
      for i in range(20)
  ]
  ic.session.events.extend(history)

  with mock.patch.object(
      Event, '__eq__', autospec=True, side_effect=Event.__eq__
  ) as event_eq:
    async for _ in wrapper._run_impl(
        ctx=Context(invocation_context=ic), node_input='hi'
    ):
      pass
    event_eq.assert_not_called()

  assert ic.session.events == history


# --- Single-turn output extraction ---


@pytest.mark.asyncio
async def test_process_llm_agent_output_marks_plain_text_as_message_output():
  agent = _make_agent(mode='single_turn')
  ctx = await _make_context(
      'test_process_llm_agent_output_marks_plain_text_as_message_output',
      agent,
  )
  event = Event(
      author=agent.name,
      content=types.Content(
          role='model',
          parts=[types.Part(text='plain output')],
      ),
  )

  process_llm_agent_output(agent, ctx, event)

  assert event.output == 'plain output'
  assert event.node_info.message_as_output is True


@pytest.mark.asyncio
async def test_process_llm_agent_output_keeps_structured_output_separate():
  agent = _make_agent(mode='single_turn', output_schema=StoryOutput)
  ctx = await _make_context(
      'test_process_llm_agent_output_keeps_structured_output_separate',
      agent,
  )
  event = Event(
      author=agent.name,
      content=types.Content(
          role='model',
          parts=[
              types.Part(
                  text='{"title": "My Story", "content": "Once upon a time"}'
              )
          ],
      ),
  )

  process_llm_agent_output(agent, ctx, event)

  assert event.output == {
      'title': 'My Story',
      'content': 'Once upon a time',
  }
  assert event.node_info.message_as_output is None


# --- build_node auto-wrapping ---


class TestBuildNode:

  def test_task_mode_wrapped(self):
    """build_node returns a cloned task-mode LlmAgent."""
    agent = _make_agent(mode='task')
    node = build_node(agent)
    assert isinstance(node, LlmAgent)
    assert node is not agent
    assert node.name == agent.name

  def test_single_turn_mode_wrapped(self):
    """build_node returns a cloned single_turn-mode LlmAgent."""
    node = build_node(_make_agent(mode='single_turn'))
    assert isinstance(node, LlmAgent)

  def test_default_mode_auto_set_to_single_turn(self):
    """LlmAgent with explicit mode=None is auto-converted to single_turn."""
    agent = LlmAgent(
        name='agent', model='gemini-2.5-flash', instruction='Test.', mode=None
    )

    node = build_node(agent)

    assert node.mode == 'single_turn'

  @pytest.mark.parametrize(
      ('agent_kwargs', 'expected_include_contents'),
      [
          ({}, 'none'),
          ({'mode': 'single_turn'}, 'none'),
          (
              {'mode': 'single_turn', 'include_contents': 'default'},
              'default',
          ),
          ({'mode': 'single_turn', 'include_contents': 'none'}, 'none'),
      ],
  )
  @pytest.mark.asyncio
  async def test_single_turn_defaults_include_contents_only_when_unset(
      self,
      monkeypatch: pytest.MonkeyPatch,
      agent_kwargs: dict[str, Any],
      expected_include_contents: str,
  ):
    """Single-turn nodes get the right effective include_contents on build,

    without permanently mutating the original agent object: the node built
    from the agent is configured once with include_contents='none' when unset,
    preserving the input agent's configuration while reusing the node and its
    resolved model across every future invocation.
    """
    agent = LlmAgent(
        name='test_agent',
        model='gemini-2.5-flash',
        instruction='Test.',
        **agent_kwargs,
    )
    wrapper = build_node(agent)
    assert wrapper.include_contents == expected_include_contents
    seen_include_contents = []
    seen_self = []

    async def mock_run_async(self, *args, **kwargs):
      seen_self.append(self)
      seen_include_contents.append(self.include_contents)
      yield Event(
          invocation_id='inv',
          author=self.name,
          content=types.Content(parts=[types.Part(text='ok')]),
      )

    monkeypatch.setattr(LlmAgent, 'run_async', mock_run_async)
    monkeypatch.setattr(
        agent_wrapper,
        'prepare_llm_agent_context',
        lambda agent, ctx: ctx,
    )
    monkeypatch.setattr(
        agent_wrapper,
        'prepare_llm_agent_input',
        lambda agent, ctx, node_input: None,
    )
    ctx = MagicMock(spec=Context)
    ic = MagicMock()
    ctx.get_invocation_context.return_value = ic
    ic.model_copy.return_value = ic

    events = [
        event async for event in wrapper._run_impl(ctx=ctx, node_input='hi')
    ]

    # The effective value used for this run is correct...
    assert seen_include_contents == [expected_include_contents]
    # ...and execution runs directly on wrapper, not a throwaway clone.
    assert seen_self == [wrapper]
    # The original input agent is never mutated.
    if 'include_contents' not in agent_kwargs:
      assert agent.include_contents == 'default'
      assert 'include_contents' not in agent.model_fields_set
    assert events[0].content.parts[0].text == 'ok'

  @pytest.mark.asyncio
  async def test_single_turn_node_reuses_model_across_runs(
      self,
      monkeypatch: pytest.MonkeyPatch,
  ):
    """Single-turn nodes reuse one resolved model across invocations."""
    agent = LlmAgent(
        name='test_agent',
        model='gemini-2.5-flash',
        instruction='Test.',
    )
    wrapper = build_node(agent)

    ctx = MagicMock(spec=Context)
    ic = MagicMock()
    ctx.get_invocation_context.return_value = ic
    ic.model_copy.return_value = ic

    models = []

    async def mock_run_async(self, *args, **kwargs):
      models.append(self.canonical_model)
      yield Event(
          invocation_id='inv',
          author=self.name,
          content=types.Content(parts=[types.Part(text='ok')]),
      )

    monkeypatch.setattr(LlmAgent, 'run_async', mock_run_async)
    monkeypatch.setattr(
        agent_wrapper,
        'prepare_llm_agent_context',
        lambda agent, ctx: ctx,
    )
    monkeypatch.setattr(
        agent_wrapper,
        'prepare_llm_agent_input',
        lambda agent, ctx, node_input: None,
    )

    _ = [event async for event in wrapper._run_impl(ctx=ctx, node_input='1')]
    _ = [event async for event in wrapper._run_impl(ctx=ctx, node_input='2')]

    assert len(models) == 2
    assert models[0] is models[1]

  @pytest.mark.asyncio
  @pytest.mark.parametrize(
      'path',
      ['root', 'default', 'transfer', 'workflow', 'run_node', 'parallel'],
  )
  async def test_string_model_is_resolved_once_across_turns(
      self,
      path: str,
      request: pytest.FixtureRequest,
      monkeypatch: pytest.MonkeyPatch,
  ):
    """Each run copies the agent, and the copies reuse one resolved model."""

    def agent(name: str, **kwargs: Any) -> LlmAgent:
      return LlmAgent(
          name=name, model=f'mock-{name}', instruction='Test.', **kwargs
      )

    def new_llm(model: str) -> _testing_utils.MockModel:
      if model == 'mock-root' and path == 'transfer':
        transfer = types.Part.from_function_call(
            name='transfer_to_agent', args={'agent_name': 'sub'}
        )
        return _testing_utils.MockModel.create([transfer] * 4)
      return _testing_utils.MockModel.create(['ok'] * 20)

    if path == 'root':
      root = agent('root')
    elif path == 'default':
      monkeypatch.setattr(LlmAgent, '_default_model', 'mock-root')
      root = LlmAgent(name='root', instruction='Test.')
    elif path == 'transfer':
      sub = agent('sub', disallow_transfer_to_parent=True)
      root = agent('root', sub_agents=[sub])
    elif path == 'workflow':
      root = Workflow(name='wf', edges=[(START, agent('a'), agent('b'))])
    elif path == 'run_node':
      inner = agent('inner')

      @node(rerun_on_resume=True)
      async def call_agent(*, ctx, node_input):
        yield await ctx.run_node(inner, node_input='go')

      root = Workflow(name='wf', edges=[(START, call_agent)])
    else:

      def two_items(node_input: Any) -> list[str]:
        return ['a', 'b']

      worker = node(agent('worker'), parallel_worker=True)
      root = Workflow(name='wf', edges=[(START, two_items, worker)])
    runner = _new_workflow_runner(root, request.function.__name__)
    calls_after_each_turn = []
    with patch.object(LLMRegistry, 'new_llm', side_effect=new_llm) as patched:
      for turn in range(4):
        await runner.run_async(_testing_utils.get_user_content(f'turn {turn}'))
        calls_after_each_turn.append(patched.call_count)

    assert calls_after_each_turn[0] > 0
    assert calls_after_each_turn == [calls_after_each_turn[0]] * 4

  def test_name_override(self):
    """build_node respects explicit name override."""
    node = build_node(_make_agent(mode='task'), name='override')
    assert node.name == 'override'


# --- Old workflow path ---


@pytest.mark.asyncio
async def test_task_finish_output_reaches_downstream(
    request: pytest.FixtureRequest,
):
  """Task mode extracts finish_task output for downstream nodes."""
  agent = _make_agent(mode='task')
  from . import testing_utils

  wrapper = build_node(agent)
  capture = InputCapturingNode(name='capture')
  wf = Workflow(
      name='wf',
      edges=[('START', wrapper), (wrapper, capture)],
  )
  runner = _new_workflow_runner(wf, request.function.__name__)

  agent_clone = next(n for n in wf.graph.nodes if n.name == wrapper.name)
  with _mock_agent_run(
      agent_clone,
      finish_output={'title': 'Story', 'content': 'Once upon a time'},
      content_text='Writing...',
  ):
    await runner.run_async(testing_utils.get_user_content('start'))

  assert capture.received_inputs == [
      {'title': 'Story', 'content': 'Once upon a time'}
  ]


@pytest.mark.asyncio
async def test_single_turn_output_reaches_downstream(
    request: pytest.FixtureRequest,
):
  """Single_turn output flows to downstream nodes."""
  from . import testing_utils

  agent = _make_agent(mode='single_turn')
  wrapper = build_node(agent)
  capture = InputCapturingNode(name='capture')
  wf = Workflow(
      name='wf',
      edges=[('START', wrapper), (wrapper, capture)],
  )
  runner = _new_workflow_runner(wf, request.function.__name__)

  agent_clone = next(n for n in wf.graph.nodes if n.name == wrapper.name)
  with _mock_leaf_run(agent_clone, content_text='Done.'):
    await runner.run_async(testing_utils.get_user_content('start'))

  assert capture.received_inputs == ['Done.']


@pytest.mark.asyncio
@pytest.mark.parametrize('is_resumable', [False, True])
async def test_single_turn_transfer_output_reaches_downstream(
    request: pytest.FixtureRequest, is_resumable: bool
):
  """A transfer target's reply is the node output and the target runs once."""
  from . import testing_utils

  def transfer_to(agent_name: str) -> types.Part:
    return types.Part.from_function_call(
        name='transfer_to_agent', args={'agent_name': agent_name}
    )

  translate_model = testing_utils.MockModel.create(['Hello!', 'unused'])
  summarize_model = testing_utils.MockModel.create(['Short.', 'unused'])
  lead = LlmAgent(
      name='lead',
      model=testing_utils.MockModel.create(
          [transfer_to('translate'), transfer_to('summarize')]
      ),
      instruction='Route.',
      sub_agents=[
          LlmAgent(
              name='translate', model=translate_model, instruction='Translate.'
          ),
          LlmAgent(
              name='summarize', model=summarize_model, instruction='Summarize.'
          ),
      ],
  )
  capture = InputCapturingNode(name='capture')
  wf = Workflow(name='wf', edges=[('START', lead, capture)])
  app = App(
      name=request.function.__name__,
      root_agent=wf,
      resumability_config=ResumabilityConfig(is_resumable=is_resumable),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  await runner.run_async(testing_utils.get_user_content('Hola'))
  await runner.run_async(testing_utils.get_user_content('Too long'))

  assert capture.received_inputs == ['Hello!', 'Short.']
  assert len(translate_model.requests) == 1
  assert len(summarize_model.requests) == 1


@pytest.mark.asyncio
@pytest.mark.xfail(
    reason=(
        'The replayed single_turn node still carries transfer_to_agent from'
        ' its persisted function response, so the target runs again.'
    ),
    raises=AssertionError,
    strict=True,
)
async def test_single_turn_transfer_target_not_rerun_on_resume(
    request: pytest.FixtureRequest,
):
  """Resuming a later node does not run the transfer target again."""
  from . import testing_utils

  def approve(request: str) -> None:
    """Approve a request (long-running)."""
    return None

  translate_model = testing_utils.MockModel.create(['Hello!', 'unused'])
  lead = LlmAgent(
      name='lead',
      model=testing_utils.MockModel.create([
          types.Part.from_function_call(
              name='transfer_to_agent', args={'agent_name': 'translate'}
          )
      ]),
      instruction='Route.',
      sub_agents=[
          LlmAgent(
              name='translate', model=translate_model, instruction='Translate.'
          )
      ],
  )
  approver = LlmAgent(
      name='approver',
      model=testing_utils.MockModel.create([
          types.Part.from_function_call(
              name='approve', args={'request': 'deploy'}
          ),
          'Approved.',
      ]),
      instruction='Get approval.',
      tools=[LongRunningFunctionTool(approve)],
  )
  wf = Workflow(name='wf', edges=[('START', lead, approver)])
  app = App(
      name=request.function.__name__,
      root_agent=wf,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  events1 = await runner.run_async(testing_utils.get_user_content('Hola'))
  interrupt_event = next(e for e in events1 if e.long_running_tool_ids)
  fc_id = list(interrupt_event.long_running_tool_ids)[0]
  assert len(translate_model.requests) == 1

  await runner.run_async(
      new_message=types.Content(
          role='user',
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(
                      name='approve', id=fc_id, response={'result': 'yes'}
                  )
              )
          ],
      ),
      invocation_id=events1[0].invocation_id,
  )

  assert len(translate_model.requests) == 1


@pytest.mark.asyncio
async def test_valid_input_schema_accepted(
    request: pytest.FixtureRequest,
):
  """Valid dict matching input_schema passes through without error."""
  from . import testing_utils

  agent = _make_agent(mode='task', input_schema=StoryInput)
  wrapper = build_node(agent)
  capture = InputCapturingNode(name='capture')
  wf = Workflow(
      name='wf',
      edges=[('START', wrapper), (wrapper, capture)],
  )
  runner = _new_workflow_runner(wf, request.function.__name__)

  agent_clone = next(n for n in wf.graph.nodes if n.name == wrapper.name)
  with _mock_agent_run(agent_clone, finish_output={'result': 'ok'}):
    await runner.run_async('{"topic": "Gemini"}')

  assert capture.received_inputs == [{'result': 'ok'}]


# Skipping this test as _LlmAgentWrapper does not seem to validate input schema
# @pytest.mark.asyncio
# async def test_invalid_input_schema_raises(
#     request: pytest.FixtureRequest,
# ):
#   """Invalid input not matching input_schema raises ValidationError."""
#   agent = _make_agent(mode='task', input_schema=StoryInput)
#   wrapper = build_node(agent)
#   wf = Workflow(name='wf', edges=[(START, wrapper)])
#   ctx = await create_parent_invocation_context(request.function.__name__, wf)
#   ic = ctx.model_copy(update={'branch': None})
#   agent_ctx = Context(invocation_context=ic, node_path='wf', run_id='exec')
#
#   with _mock_agent_run(agent, finish_output={'result': 'ok'}):
#     with pytest.raises(ValidationError):
#       async for _ in wrapper.run(ctx=agent_ctx, node_input={'style': 'comedy'}):
#         pass


@pytest.mark.asyncio
async def test_auto_wrap_in_workflow_edges(request: pytest.FixtureRequest):
  """LlmAgent placed directly in edges is auto-wrapped and works."""
  from . import testing_utils

  agent = _make_agent(mode='task')
  capture = InputCapturingNode(name='capture')
  wf = Workflow(
      name='wf',
      edges=[('START', agent), (agent, capture)],
  )
  runner = _new_workflow_runner(wf, request.function.__name__)

  agent_clone = next(n for n in wf.graph.nodes if n.name == agent.name)
  with _mock_agent_run(agent_clone, finish_output={'result': 'auto'}):
    await runner.run_async(testing_utils.get_user_content('start'))

  assert capture.received_inputs == [{'result': 'auto'}]


@pytest.mark.asyncio
async def test_single_turn_isolates_content_via_branch(
    request: pytest.FixtureRequest,
):
  """Single_turn wrapper sets a branch for content isolation."""
  agent = _make_agent(mode='single_turn')
  wrapper = build_node(agent)
  captured_branches = []

  async def fake_run(invocation_context):
    captured_branches.append(invocation_context.branch)
    yield Event(output='response')

  from . import testing_utils

  wf = Workflow(name='wf', edges=[('START', wrapper)])
  runner = _new_workflow_runner(wf, request.function.__name__)

  agent_clone = next(n for n in wf.graph.nodes if n.name == wrapper.name)
  original = agent_clone.run_async
  object.__setattr__(agent_clone, 'run_async', fake_run)
  try:
    await runner.run_async(testing_utils.get_user_content('start'))
  finally:
    object.__setattr__(agent_clone, 'run_async', original)

  assert len(captured_branches) == 1
  assert captured_branches[0] is None


@pytest.mark.asyncio
async def test_single_turn_propagates_isolation_scope(
    request: pytest.FixtureRequest,
):
  """Single-turn workflow node propagates isolation_scope to the agent."""
  agent = _make_agent(mode='single_turn')
  wrapper = build_node(agent)
  captured_isolation_scopes = []

  async def fake_run_async(invocation_context):
    captured_isolation_scopes.append(invocation_context.isolation_scope)
    yield Event(
        invocation_id='inv',
        author=wrapper.name,
        content=types.Content(parts=[types.Part(text='ok')]),
    )

  object.__setattr__(wrapper, 'run_async', fake_run_async)

  # Use the helper to create a real InvocationContext
  ic = await create_parent_invocation_context(
      request.function.__name__, wrapper
  )

  # Create the parent context with isolation_scope
  ctx = Context(invocation_context=ic)
  ctx.isolation_scope = 'test-scope-123'

  # Run the node
  events = [
      event async for event in wrapper._run_impl(ctx=ctx, node_input='hi')
  ]

  assert len(events) == 1
  assert events[0].content.parts[0].text == 'ok'
  assert captured_isolation_scopes == ['test-scope-123']


@pytest.mark.asyncio
async def test_chat_mode_preserves_isolation_scope(
    request: pytest.FixtureRequest,
):
  """Scoped chat-mode workflow node preserves ctx.isolation_scope in InvocationContext."""
  agent = _make_agent(mode='chat')
  wrapper = build_node(agent)
  captured_isolation_scopes = []

  async def fake_run_async(invocation_context):
    captured_isolation_scopes.append(invocation_context.isolation_scope)
    yield Event(
        invocation_id='inv',
        author=wrapper.name,
        content=types.Content(parts=[types.Part(text='ok')]),
    )

  object.__setattr__(wrapper, 'run_async', fake_run_async)

  ic = await create_parent_invocation_context(
      request.function.__name__, wrapper
  )
  ctx = Context(invocation_context=ic)
  ctx.isolation_scope = 'scoped-chat-123'

  events = [
      event async for event in wrapper._run_impl(ctx=ctx, node_input='hi')
  ]

  assert len(events) == 1
  assert events[0].content.parts[0].text == 'ok'
  assert captured_isolation_scopes == ['scoped-chat-123']


@pytest.mark.asyncio
async def test_single_turn_writes_session_bookkeeping_back_to_the_caller(
    request: pytest.FixtureRequest,
):
  """A single-turn node updates the same Session the caller holds.

  A session service records the storage revision it just wrote on the Session
  object it appended through. If the node runs against a separate object, the
  caller keeps a stale revision and its next append is rejected as stale.
  """
  agent = _make_agent(mode='single_turn')
  wrapper = build_node(agent)

  async def fake_run_async(invocation_context):
    invocation_context.session.last_update_time = 1234.5
    yield Event(
        invocation_id='inv',
        author=wrapper.name,
        content=types.Content(parts=[types.Part(text='ok')]),
    )

  object.__setattr__(wrapper, 'run_async', fake_run_async)

  ic = await create_parent_invocation_context(
      request.function.__name__, wrapper
  )
  ctx = Context(invocation_context=ic)

  async for _ in wrapper._run_impl(ctx=ctx, node_input='hi'):
    pass

  assert ic.session.last_update_time == 1234.5


@pytest.mark.asyncio
async def test_task_mode_does_not_set_branch(
    request: pytest.FixtureRequest,
):
  """Task mode preserves None branch for HITL visibility."""
  agent = _make_agent(mode='task')
  wrapper = build_node(agent)
  captured_branches = []

  async def fake_run(invocation_context):
    captured_branches.append(invocation_context.branch)
    yield Event(
        invocation_id='inv',
        author=agent.name,
        content=types.Content(
            role='model',
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        name='finish_task',
                        id='ft-2',
                        args={'output': {'result': 'done'}},
                    )
                )
            ],
        ),
    )

  from . import testing_utils

  wf = Workflow(name='wf', edges=[('START', wrapper)])
  # invariants: off because fake_run emits a bare finish_task FunctionCall
  # without executing FinishTaskTool.
  runner = _new_workflow_runner(
      wf, request.function.__name__, check_invariants=False
  )

  agent_clone = next(n for n in wf.graph.nodes if n.name == wrapper.name)
  original = agent_clone.run_async
  object.__setattr__(agent_clone, 'run_async', fake_run)
  try:
    await runner.run_async(testing_utils.get_user_content('start'))
  finally:
    object.__setattr__(agent_clone, 'run_async', original)

  assert captured_branches == [None]


@pytest.mark.asyncio
async def test_single_turn_converts_input_to_content(
    request: pytest.FixtureRequest,
):
  """Single_turn wrapper converts string node_input to types.Content."""
  agent = _make_agent(mode='single_turn')
  wrapper = build_node(agent)
  captured_inputs = []

  async def fake_run(*args, **kwargs):
    ctx = args[0]
    captured_inputs.append(ctx.session.events[-1].message)
    yield Event(output='response')

  from . import testing_utils

  predecessor = TestingNode(name='pred', output='hello world')
  wf = Workflow(
      name='wf',
      edges=[('START', predecessor), (predecessor, wrapper)],
  )
  runner = _new_workflow_runner(wf, request.function.__name__)

  agent_clone = next(n for n in wf.graph.nodes if n.name == wrapper.name)
  original = agent_clone.run_async
  object.__setattr__(agent_clone, 'run_async', fake_run)
  try:
    await runner.run_async(testing_utils.get_user_content('start'))
  finally:
    object.__setattr__(agent_clone, 'run_async', original)

  assert len(captured_inputs) == 1
  assert isinstance(captured_inputs[0], types.Content)
  assert captured_inputs[0].parts[0].text == 'hello world'


# --- New workflow path ---


def _get_user_content():
  from . import testing_utils

  return testing_utils.get_user_content


@pytest.mark.asyncio
async def test_react_path_user_content_visible_to_llm(
    request: pytest.FixtureRequest,
):
  """First-node LLM agent sees the user message in the new Workflow."""
  from google.adk.workflow._workflow import Workflow as NewWorkflow

  from . import testing_utils

  mock_model = testing_utils.MockModel.create(responses=['extracted output'])
  agent = LlmAgent(
      name='process_request',
      model=mock_model,
      instruction='Extract info from the user message.',
  )
  wf = NewWorkflow(name='wf', edges=[('START', agent)])

  runner = _new_workflow_runner(wf, request.function.__name__)
  await runner.run_async(
      testing_utils.get_user_content('I want 3 days off for vacation')
  )

  assert len(mock_model.requests) == 1
  user_texts = [
      p.text
      for c in mock_model.requests[0].contents
      if c.role == 'user'
      for p in c.parts or []
      if p.text
  ]
  assert any('3 days' in t for t in user_texts)


@pytest.mark.asyncio
async def test_react_path_output_reaches_downstream(
    request: pytest.FixtureRequest,
):
  """LLM output flows to the next node in the new Workflow."""
  from google.adk.workflow._workflow import Workflow as NewWorkflow

  from . import testing_utils

  mock_model = testing_utils.MockModel.create(responses=['hello world'])
  agent = LlmAgent(
      name='greeter',
      model=mock_model,
      instruction='Greet.',
  )
  captured = []

  def capture(node_input: str):
    captured.append(node_input)

  wf = NewWorkflow(name='wf', edges=[('START', agent, capture)])

  runner = _new_workflow_runner(wf, request.function.__name__)
  await runner.run_async(testing_utils.get_user_content('hi'))

  assert captured == ['hello world']


@pytest.mark.asyncio
async def test_react_path_output_key_stored_in_state(
    request: pytest.FixtureRequest,
):
  """output_key stores LLM output in state in the new Workflow."""
  from google.adk.workflow._workflow import Workflow as NewWorkflow

  from . import testing_utils

  mock_model = testing_utils.MockModel.create(responses=['summary text'])
  agent = LlmAgent(
      name='summarizer',
      model=mock_model,
      instruction='Summarize.',
      output_key='summary',
  )
  captured_state = []

  def check_state(ctx: Context):
    captured_state.append(ctx.state.get('summary'))

  wf = NewWorkflow(name='wf', edges=[('START', agent, check_state)])

  runner = _new_workflow_runner(wf, request.function.__name__)
  await runner.run_async(testing_utils.get_user_content('some text'))

  assert captured_state == ['summary text']


@pytest.mark.asyncio
async def test_react_path_output_schema_validated(
    request: pytest.FixtureRequest,
):
  """output_schema is validated and parsed in the new Workflow."""
  from google.adk.workflow._workflow import Workflow as NewWorkflow

  from . import testing_utils

  mock_model = testing_utils.MockModel.create(
      responses=['{"title": "My Story", "content": "Once upon a time"}']
  )
  agent = LlmAgent(
      name='writer',
      model=mock_model,
      instruction='Write a story.',
      output_schema=StoryOutput,
      output_key='story',
  )
  captured = []

  def check_output(node_input: dict):
    captured.append(node_input)

  wf = NewWorkflow(name='wf', edges=[('START', agent, check_output)])

  runner = _new_workflow_runner(wf, request.function.__name__)
  await runner.run_async(testing_utils.get_user_content('write'))

  assert len(captured) == 1
  assert captured[0]['title'] == 'My Story'
  assert captured[0]['content'] == 'Once upon a time'


@pytest.mark.asyncio
async def test_react_path_predecessor_input_visible_to_llm(
    request: pytest.FixtureRequest,
):
  """Predecessor output is injected as user content for the LLM."""
  from google.adk.workflow._workflow import Workflow as NewWorkflow

  from . import testing_utils

  mock_model = testing_utils.MockModel.create(responses=['processed'])
  agent = LlmAgent(
      name='processor',
      model=mock_model,
      instruction='Process.',
  )

  def step_one(node_input: str) -> str:
    return 'transformed data'

  wf = NewWorkflow(name='wf', edges=[('START', step_one, agent)])

  runner = _new_workflow_runner(wf, request.function.__name__)
  await runner.run_async(testing_utils.get_user_content('raw input'))

  assert len(mock_model.requests) == 1
  user_texts = [
      p.text
      for c in mock_model.requests[0].contents
      if c.role == 'user'
      for p in c.parts or []
      if p.text
  ]
  assert any('transformed data' in t for t in user_texts)


# --- React path: interrupt and resume ---


@pytest.mark.asyncio
async def test_long_running_tool_interrupts_workflow(
    request: pytest.FixtureRequest,
):
  """Long-running tool stops the workflow after one LLM call."""
  from google.adk.workflow._workflow import Workflow as NewWorkflow

  from . import testing_utils

  def approve(request: str) -> None:
    """Approve a request (long-running)."""
    return None

  fc = types.Part.from_function_call(name='approve', args={'request': 'deploy'})
  mock_model = testing_utils.MockModel.create(responses=[fc])
  agent = LlmAgent(
      name='approver',
      model=mock_model,
      instruction='Get approval.',
      tools=[LongRunningFunctionTool(approve)],
  )
  wf = NewWorkflow(name='wf', edges=[('START', agent)])

  runner = _new_workflow_runner(wf, request.function.__name__)
  events = await runner.run_async(testing_utils.get_user_content('deploy'))

  assert len(mock_model.requests) == 1
  assert any(e.long_running_tool_ids for e in events)


@pytest.mark.asyncio
async def test_resume_after_interrupt_completes_workflow(
    request: pytest.FixtureRequest,
):
  """Resuming after interrupt calls the LLM once more to complete."""
  from google.adk.workflow._workflow import Workflow as NewWorkflow

  from . import testing_utils

  def approve(request: str) -> None:
    """Approve a request (long-running)."""
    return None

  fc = types.Part.from_function_call(name='approve', args={'request': 'deploy'})
  mock_model = testing_utils.MockModel.create(
      responses=[fc, 'Approved and deployed.']
  )
  agent = LlmAgent(
      name='approver',
      model=mock_model,
      instruction='Get approval.',
      tools=[LongRunningFunctionTool(approve)],
  )
  wf = NewWorkflow(name='wf', edges=[('START', agent)])

  app = App(
      name=request.function.__name__,
      root_agent=wf,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  # Run 1: LLM → FC → interrupt
  events1 = await runner.run_async(
      testing_utils.get_user_content('deploy please')
  )
  invocation_id = events1[0].invocation_id
  assert any(e.long_running_tool_ids for e in events1)

  # Find the interrupt FC id
  interrupt_event = next(e for e in events1 if e.long_running_tool_ids)
  fc_id = list(interrupt_event.long_running_tool_ids)[0]

  # Run 2: Resume with FR
  resume_msg = types.Content(
      role='user',
      parts=[
          types.Part(
              function_response=types.FunctionResponse(
                  name='approve',
                  id=fc_id,
                  response={'result': 'yes'},
              )
          )
      ],
  )
  events2 = await runner.run_async(
      new_message=resume_msg,
      invocation_id=invocation_id,
  )

  # Total LLM calls: 1 (first run) + 1 (resume) = 2.
  assert len(mock_model.requests) == 2
  # Verify resumed output reached completion.
  content_texts = [
      p.text
      for e in events2
      if e.content and e.content.parts
      for p in e.content.parts
      if p.text
  ]
  assert any('Approved and deployed.' in t for t in content_texts)


@pytest.mark.asyncio
async def test_multiple_sequential_interrupts_in_workflow(
    request: pytest.FixtureRequest,
):
  """Two interrupts in sequence each resume and complete in a workflow."""
  from google.adk.workflow._workflow import Workflow as NewWorkflow

  from . import testing_utils

  def step_one() -> None:
    """First long-running step."""
    return None

  def step_two() -> None:
    """Second long-running step."""
    return None

  fc1 = types.Part.from_function_call(name='step_one', args={})
  fc2 = types.Part.from_function_call(name='step_two', args={})
  mock_model = testing_utils.MockModel.create(responses=[fc1, fc2, 'All done.'])
  agent = LlmAgent(
      name='worker',
      model=mock_model,
      instruction='Do two steps.',
      tools=[
          LongRunningFunctionTool(step_one),
          LongRunningFunctionTool(step_two),
      ],
  )
  wf = NewWorkflow(name='wf', edges=[('START', agent)])

  app = App(
      name=request.function.__name__,
      root_agent=wf,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  # Run 1: LLM → FC1 → interrupt
  events1 = await runner.run_async(testing_utils.get_user_content('Start'))
  assert any(e.long_running_tool_ids for e in events1)
  invocation_id = events1[0].invocation_id
  interrupt1 = next(e for e in events1 if e.long_running_tool_ids)
  fc1_id = list(interrupt1.long_running_tool_ids)[0]

  # Run 2: Resume FC1 → LLM → FC2 → interrupt again
  events2 = await runner.run_async(
      new_message=types.Content(
          role='user',
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(
                      name='step_one',
                      id=fc1_id,
                      response={'result': 'step1 done'},
                  )
              )
          ],
      ),
      invocation_id=invocation_id,
  )
  assert any(e.long_running_tool_ids for e in events2)
  assert len(mock_model.requests) == 2
  interrupt2 = next(e for e in events2 if e.long_running_tool_ids)
  fc2_id = list(interrupt2.long_running_tool_ids)[0]

  # Run 3: Resume FC2 → LLM → text → done
  invocation_id2 = events2[0].invocation_id
  events3 = await runner.run_async(
      new_message=types.Content(
          role='user',
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(
                      name='step_two',
                      id=fc2_id,
                      response={'result': 'step2 done'},
                  )
              )
          ],
      ),
      invocation_id=invocation_id2,
  )

  # Total: 3 LLM calls (one per run).
  assert len(mock_model.requests) == 3
  content_texts = [
      p.text
      for e in events3
      if e.content and e.content.parts
      for p in e.content.parts
      if p.text
  ]
  assert any('All done.' in t for t in content_texts)


# --- Original tests from test_v1_llm_agent_wrapper.py ---


def _make_v1_agent(mode='task'):
  return LlmAgent(
      name='test_v1_agent',
      model='gemini-2.5-flash',
      instruction='Test instruction',
      mode=mode,
  )


def test_task_mode_sets_wait_for_output():
  agent = _make_v1_agent(mode='task')
  wrapper = build_node(agent)
  assert wrapper.wait_for_output is True


def test_single_turn_does_not_set_wait_for_output():
  agent = _make_v1_agent(mode='single_turn')
  wrapper = build_node(agent)
  assert wrapper.wait_for_output is False


def test_chat_mode_sets_wait_for_output():
  agent = _make_v1_agent(mode='chat')
  wrapper = build_node(agent)
  assert wrapper.wait_for_output is True


@pytest.mark.asyncio
async def test_task_mode_proceeds_on_finish_task():
  agent = _make_v1_agent(mode='task')
  wrapper = build_node(agent)

  async def mock_run_async(*args, **kwargs):
    yield Event(
        invocation_id='inv',
        author='test_v1_agent',
        content=types.Content(
            role='model',
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        name='finish_task',
                        id='ft-3',
                        args={'output': 'done_output'},
                    )
                )
            ],
        ),
    )
    yield Event(
        invocation_id='inv',
        author='test_v1_agent',
        content=types.Content(
            role='user',
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        name='finish_task',
                        id='ft-3',
                        response={'result': 'Task completed.'},
                    )
                )
            ],
        ),
    )

  object.__setattr__(wrapper, 'run_async', mock_run_async)

  from unittest.mock import AsyncMock
  from unittest.mock import MagicMock

  ctx = MagicMock(spec=Context)
  ic = MagicMock()
  ctx.get_invocation_context.return_value = ic
  ic.model_copy.return_value = ic
  ic.plugin_manager.run_before_agent_callback = AsyncMock(return_value=None)
  ic.plugin_manager.run_after_agent_callback = AsyncMock(return_value=None)
  ctx.node_path = 'wf'

  events = []
  async for e in wrapper._run_impl(ctx=ctx, node_input='hello'):
    events.append(e)

  # Wrapper yields both the FC and the success FR; output is set on the FR.
  assert len(events) == 2
  assert events[1].output == {'output': 'done_output'}


@pytest.mark.asyncio
async def test_task_mode_does_not_proceed_without_finish_task():
  agent = _make_v1_agent(mode='task')
  wrapper = build_node(agent)

  async def mock_run_async(*args, **kwargs):
    yield Event(
        invocation_id='inv',
        author='test_v1_agent',
        content=types.Content(parts=[types.Part(text='Working...')]),
    )

  object.__setattr__(wrapper, 'run_async', mock_run_async)

  from unittest.mock import AsyncMock
  from unittest.mock import MagicMock

  ctx = MagicMock(spec=Context)
  ic = MagicMock()
  ctx.get_invocation_context.return_value = ic
  ic.model_copy.return_value = ic
  ic.plugin_manager.run_before_agent_callback = AsyncMock(return_value=None)
  ic.plugin_manager.run_after_agent_callback = AsyncMock(return_value=None)
  ctx.node_path = 'wf'

  events = []
  async for e in wrapper._run_impl(ctx=ctx, node_input='hello'):
    events.append(e)

  assert len(events) == 1
  assert events[0].output is None


@pytest.mark.asyncio
async def test_chat_mode_yields_events_directly():
  agent = _make_v1_agent(mode='chat')
  wrapper = build_node(agent)

  async def mock_run_async(*args, **kwargs):
    yield Event(
        invocation_id='inv',
        author='test_v1_agent',
        content=types.Content(parts=[types.Part(text='Hello from chat')]),
    )

  object.__setattr__(wrapper, 'run_async', mock_run_async)

  from unittest.mock import AsyncMock
  from unittest.mock import MagicMock

  ctx = MagicMock(spec=Context)
  ic = MagicMock()
  ctx.get_invocation_context.return_value = ic
  ic.model_copy.return_value = ic
  ic.plugin_manager.run_before_agent_callback = AsyncMock(return_value=None)
  ic.plugin_manager.run_after_agent_callback = AsyncMock(return_value=None)
  ctx.node_path = 'wf'

  events = []
  async for e in wrapper._run_impl(ctx=ctx, node_input='hello'):
    events.append(e)

  assert len(events) == 1
  assert events[0].content.parts[0].text == 'Hello from chat'
  assert events[0].output is None


@pytest.mark.asyncio
async def test_chat_mode_delegates_from_completed_event_not_fragment():
  """A task FC on a fragment is dispatched only once the full args arrive."""
  specialist = LlmAgent(
      name='specialist', model='gemini-2.5-flash', mode='task'
  )
  coordinator = LlmAgent(
      name='coordinator',
      model='gemini-2.5-flash',
      mode='chat',
      sub_agents=[specialist],
      tools=[_TaskAgentTool(specialist)],
  )

  def _delegation_event(request: str, *, partial: bool) -> Event:
    return Event(
        invocation_id='inv',
        author='coordinator',
        partial=partial,
        content=types.Content(
            role='model',
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        name='specialist',
                        id='task-1',
                        args={'request': request},
                    )
                )
            ],
        ),
    )

  rounds = 0

  async def mock_run_async(*args, **kwargs):
    nonlocal rounds
    rounds += 1
    if rounds == 1:
      yield _delegation_event('write a p', partial=True)
      yield _delegation_event('write a poem', partial=False)

  object.__setattr__(coordinator, 'run_async', mock_run_async)

  from unittest.mock import AsyncMock
  from unittest.mock import MagicMock

  dispatched_inputs = []

  async def fake_run_node(node, *, node_input, **kwargs):
    dispatched_inputs.append(node_input)
    return {'poem': 'roses are red'}

  ctx = MagicMock(spec=Context)
  ic = MagicMock()
  ctx.get_invocation_context.return_value = ic
  ic.model_copy.return_value = ic
  ic.plugin_manager.run_before_agent_callback = AsyncMock(return_value=None)
  ic.plugin_manager.run_after_agent_callback = AsyncMock(return_value=None)
  ctx.node_path = 'wf'
  ctx.session = Session(id='s', appName='app', userId='u')
  ctx.run_node = fake_run_node

  events = []
  async for e in coordinator._run_impl(ctx=ctx, node_input='hello'):
    events.append(e)

  assert dispatched_inputs == [{'request': 'write a poem'}]
  # The fragment, the completed event, then the synthesized function response.
  assert len(events) == 3
  assert events[0].partial is True
  assert events[1].partial is False
  assert events[2].get_function_responses()[0].response == {
      'poem': 'roses are red'
  }


@pytest.mark.asyncio
async def test_task_mode_does_not_promote_fragment_args_as_output():
  """finish_task args seen only on a fragment are not the task output."""
  agent = _make_v1_agent(mode='task')
  wrapper = build_node(agent)

  async def mock_run_async(*args, **kwargs):
    yield Event(
        invocation_id='inv',
        author='test_v1_agent',
        partial=True,
        content=types.Content(
            role='model',
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        name='finish_task',
                        id='ft-4',
                        args={'output': 'done_ou'},
                    )
                )
            ],
        ),
    )
    yield Event(
        invocation_id='inv',
        author='test_v1_agent',
        content=types.Content(
            role='user',
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        name='finish_task',
                        id='ft-4',
                        response={'result': 'Task completed.'},
                    )
                )
            ],
        ),
    )

  object.__setattr__(wrapper, 'run_async', mock_run_async)

  from unittest.mock import AsyncMock
  from unittest.mock import MagicMock

  ctx = MagicMock(spec=Context)
  ic = MagicMock()
  ctx.get_invocation_context.return_value = ic
  ic.model_copy.return_value = ic
  ic.plugin_manager.run_before_agent_callback = AsyncMock(return_value=None)
  ic.plugin_manager.run_after_agent_callback = AsyncMock(return_value=None)
  ctx.node_path = 'wf'

  events = []
  async for e in wrapper._run_impl(ctx=ctx, node_input='hello'):
    events.append(e)

  assert len(events) == 2
  assert events[1].output is None


def test_chat_mode_agent_following_non_start_raises_validation_error():
  """Wiring a chat-mode agent following a non-START node raises ValueError."""
  agent = _make_v1_agent(mode='chat')
  predecessor = TestingNode(name='pred', output='some output')

  with pytest.raises(ValueError) as exc_info:
    Workflow(
        name='wf',
        edges=[('START', predecessor), (predecessor, agent)],
    )

  assert (
      "The agent 'test_v1_agent' has been added to the workflow with"
      " mode='chat' following node 'pred'."
      in str(exc_info.value)
  )


def test_chat_mode_agent_from_start_allowed():
  """Wiring a chat-mode agent directly from START is allowed and validated without error."""
  agent = _make_v1_agent(mode='chat')

  wf = Workflow(
      name='wf',
      edges=[('START', agent)],
  )
  assert wf.graph is not None


@pytest.mark.asyncio
async def test_three_layer_llm_agent_transfer_round_trip(
    request: pytest.FixtureRequest,
):
  """Verify 3-layer LlmAgent transfers end-to-end (Root -> Child -> Grandchild -> Child -> Root)."""
  from . import testing_utils

  # Prepare the transfer function call parts
  fc_transfer_to_child = types.Part.from_function_call(
      name='transfer_to_agent',
      args={'agent_name': 'child_agent'},
  )
  fc_transfer_to_grandchild = types.Part.from_function_call(
      name='transfer_to_agent',
      args={'agent_name': 'grandchild_agent'},
  )
  fc_transfer_to_child_parent = types.Part.from_function_call(
      name='transfer_to_agent',
      args={'agent_name': 'child_agent'},
  )
  fc_transfer_to_root = types.Part.from_function_call(
      name='transfer_to_agent',
      args={'agent_name': 'root_agent'},
  )

  # Mock models for 3 layers
  root_model = testing_utils.MockModel.create(
      responses=[fc_transfer_to_child, 'Welcome back to root!']
  )
  child_model = testing_utils.MockModel.create(
      responses=[
          fc_transfer_to_grandchild,
          'Welcome back to child!',
          fc_transfer_to_root,
      ]
  )
  grandchild_model = testing_utils.MockModel.create(
      responses=['Hello, I am grandchild!', fc_transfer_to_child_parent]
  )

  # Instantiate agents
  grandchild_agent = LlmAgent(
      name='grandchild_agent',
      model=grandchild_model,
      instruction='Grandchild agent.',
  )
  child_agent = LlmAgent(
      name='child_agent',
      model=child_model,
      instruction='Child agent.',
      sub_agents=[grandchild_agent],
  )
  root_agent = LlmAgent(
      name='root_agent',
      model=root_model,
      instruction='Root agent.',
      sub_agents=[child_agent],
  )

  app = App(
      name=request.function.__name__,
      root_agent=root_agent,
      resumability_config=ResumabilityConfig(is_resumable=True),
  )
  runner = testing_utils.InMemoryRunner(app=app)

  # Turn 1: Start (Root -> Child -> Grandchild -> Grandchild speaks)
  events1 = await runner.run_async(testing_utils.get_user_content('Start'))
  invocation_id = events1[0].invocation_id

  # Verify Turn 1 completed at Grandchild
  content_texts1 = [
      p.text
      for e in events1
      if e.content and e.content.parts
      for p in e.content.parts
      if p.text
  ]
  assert any('Hello, I am grandchild!' in t for t in content_texts1)

  # Turn 2: Go back to parent (Grandchild -> Child -> Child speaks)
  events2 = await runner.run_async(
      new_message=testing_utils.get_user_content('Go back to parent'),
      invocation_id=invocation_id,
  )

  # Verify Turn 2 completed at Child
  content_texts2 = [
      p.text
      for e in events2
      if e.content and e.content.parts
      for p in e.content.parts
      if p.text
  ]
  assert any('Welcome back to child!' in t for t in content_texts2)
  # The grandchild is resumed under its static path, so child_agent's run is
  # numbered after the reserved child_agent@1 instead of reusing its path.
  assert [
      (e.author, e.node_info.path)
      for e in events2
      if e.content and e.content.parts and e.content.parts[0].text
  ] == [('child_agent', 'root_agent@1/child_agent@2')]

  # Turn 3: Go back to root (Child -> Root -> Root speaks)
  events3 = await runner.run_async(
      new_message=testing_utils.get_user_content('Go back to root'),
      invocation_id=invocation_id,
  )

  # Verify Turn 3 completed at Root
  content_texts3 = [
      p.text
      for e in events3
      if e.content and e.content.parts
      for p in e.content.parts
      if p.text
  ]
  assert any('Welcome back to root!' in t for t in content_texts3)
  assert [
      (e.author, e.node_info.path)
      for e in events3
      if e.content and e.content.parts and e.content.parts[0].text
  ] == [('root_agent', 'root_agent@2')]


@pytest.mark.asyncio
async def test_workflow_node_with_valid_input_schema_completes_successfully(
    request: pytest.FixtureRequest,
):
  """A valid node_input payload successfully passes schema validation."""

  # Arrange
  class InputSchema(BaseModel):
    required_field: str

  agent = LlmAgent(
      name='schema_agent',
      model='test_model',
      input_schema=InputSchema,
      instruction='Just say hi',
      mode='single_turn',
  )
  wrapper = build_node(agent)
  wf = Workflow(
      name='test_workflow',
      edges=[('START', wrapper)],
  )
  runner = _new_workflow_runner(wf, request.function.__name__)
  agent_clone = next(n for n in wf.graph.nodes if n.name == wrapper.name)

  # Act
  with _mock_agent_run(agent_clone, content_text='hi'):
    events = await runner.run_async('{"required_field": "hello"}')

  # Assert
  assert len(events) > 0


@pytest.mark.asyncio
async def test_workflow_node_with_invalid_input_schema_raises_validation_error(
    request: pytest.FixtureRequest,
):
  """An invalid node_input payload raises a pydantic ValidationError."""

  # Arrange
  class InputSchema(BaseModel):
    required_field: str

  agent = LlmAgent(
      name='schema_agent',
      model='test_model',
      input_schema=InputSchema,
      instruction='Just say hi',
      mode='single_turn',
  )
  wrapper = build_node(agent)
  wf = Workflow(
      name='test_workflow',
      edges=[('START', wrapper)],
  )
  runner = _new_workflow_runner(wf, request.function.__name__)
  agent_clone = next(n for n in wf.graph.nodes if n.name == wrapper.name)

  # Act / Assert
  with _mock_agent_run(agent_clone, content_text='hi'):
    with pytest.raises(ValidationError):
      await runner.run_async('{"wrong_field": "hello"}')


# --- Tests for chat-wrapper mixed-turn FR draining helpers ---


def _model_event(*parts: types.Part) -> Event:
  return Event(
      author='coordinator',
      content=types.Content(role='model', parts=list(parts)),
  )


def test_event_has_eager_tool_calls_true_for_regular_plus_task():
  """A mixed turn with a FunctionTool and task tool reports eager calls."""

  def _echo(value: str) -> dict[str, str]:
    return {'value': value}

  def _fc(name: str, call_id: str) -> types.Part:
    return types.Part(
        function_call=types.FunctionCall(name=name, args={}, id=call_id)
    )

  task_agent = LlmAgent(name='specialist', mode='task', model='unused')
  tools_dict = {
      'echo': FunctionTool(_echo),
      'specialist': _TaskAgentTool(task_agent),
  }
  event = _model_event(_fc('echo', '1'), _fc('specialist', '2'))

  assert agent_wrapper._event_has_eager_tool_calls(event, tools_dict)  # pylint: disable=protected-access


def test_event_has_eager_tool_calls_false_for_task_only():
  """Task-only turns should not drain (no FR is produced by the flow)."""

  def _fc(name: str, call_id: str) -> types.Part:
    return types.Part(
        function_call=types.FunctionCall(name=name, args={}, id=call_id)
    )

  task_agent = LlmAgent(name='specialist', mode='task', model='unused')
  tools_dict = {'specialist': _TaskAgentTool(task_agent)}
  event = _model_event(_fc('specialist', '1'))

  assert not agent_wrapper._event_has_eager_tool_calls(event, tools_dict)  # pylint: disable=protected-access


@pytest.mark.asyncio
async def test_drain_pending_tool_response_events_yields_fr_then_stops():
  """Drain yields the FR event and stops before a following model event."""

  def _fr(name: str, call_id: str) -> types.Part:
    return types.Part(
        function_response=types.FunctionResponse(
            name=name, response={'ok': True}, id=call_id
        )
    )

  async def _gen():
    yield Event(
        author='coordinator',
        content=types.Content(role='user', parts=[_fr('echo', '1')]),
    )
    yield _model_event(types.Part.from_text(text='should not be drained'))

  drained = [
      event
      async for event in agent_wrapper._drain_pending_tool_response_events(  # pylint: disable=protected-access
          _gen()
      )
  ]

  assert len(drained) == 1
  assert drained[0].get_function_responses()[0].name == 'echo'


@pytest.mark.asyncio
async def test_drain_pending_tool_response_events_stops_on_model_role():
  """Drain stops immediately when the next event is already a model turn."""

  def _fr(name: str, call_id: str) -> types.Part:
    return types.Part(
        function_response=types.FunctionResponse(
            name=name, response={'ok': True}, id=call_id
        )
    )

  async def _gen():
    yield _model_event(types.Part.from_text(text='next round'))
    yield Event(
        author='coordinator',
        content=types.Content(role='user', parts=[_fr('echo', '1')]),
    )

  drained = [
      event
      async for event in agent_wrapper._drain_pending_tool_response_events(  # pylint: disable=protected-access
          _gen()
      )
  ]

  assert not drained


def test_event_has_eager_tool_calls_true_for_long_running_tool():
  """A mixed turn with a LongRunningFunctionTool and task tool reports eager calls."""

  def _long_run(value: str) -> None:
    del value

  def _fc(name: str, call_id: str) -> types.Part:
    return types.Part(
        function_call=types.FunctionCall(name=name, args={}, id=call_id)
    )

  task_agent = LlmAgent(name='specialist', mode='task', model='unused')
  tools_dict = {
      'long_run': LongRunningFunctionTool(_long_run),
      'specialist': _TaskAgentTool(task_agent),
  }
  event = _model_event(_fc('long_run', '1'), _fc('specialist', '2'))

  assert agent_wrapper._event_has_eager_tool_calls(event, tools_dict)  # pylint: disable=protected-access


@pytest.mark.asyncio
async def test_drain_pending_tool_response_events_yields_confirmation_then_fr():
  """Drain yields confirmation event (role model) AND following FR, then stops."""

  def _fr(name: str, call_id: str) -> types.Part:
    return types.Part(
        function_response=types.FunctionResponse(
            name=name, response={'ok': True}, id=call_id
        )
    )

  def _confirmation_fc(call_id: str) -> types.Part:
    return types.Part(
        function_call=types.FunctionCall(
            name=REQUEST_CONFIRMATION_FUNCTION_CALL_NAME, args={}, id=call_id
        )
    )

  async def _gen():
    yield Event(
        author='coordinator',
        content=types.Content(role='model', parts=[_confirmation_fc('conf-1')]),
    )
    yield Event(
        author='coordinator',
        content=types.Content(role='user', parts=[_fr('echo', '1')]),
    )
    yield _model_event(types.Part.from_text(text='should not be drained'))

  drained = [
      event
      async for event in agent_wrapper._drain_pending_tool_response_events(  # pylint: disable=protected-access
          _gen()
      )
  ]

  assert len(drained) == 2
  assert (
      drained[0].get_function_calls()[0].name
      == REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
  )
  assert drained[1].get_function_responses()[0].name == 'echo'


# --- process_llm_agent_output ---


def _output_model_event(*parts: types.Part, **kwargs: Any) -> Event:
  return Event(
      invocation_id='inv',
      author='test_agent',
      content=types.Content(role='model', parts=list(parts)),
      **kwargs,
  )


def _bare_ctx() -> Context:
  """A Context that only needs to carry actions for output processing."""
  from unittest.mock import MagicMock

  ctx = MagicMock(spec=Context)
  ctx.actions = EventActions()
  ctx.interrupt_ids = set()
  return ctx


def test_process_llm_agent_output_drops_thought_parts_from_the_output():
  """Thought parts are model reasoning, not part of the node's answer."""
  from google.adk.workflow._llm_agent_wrapper import process_llm_agent_output

  agent = _make_agent(output_key='answer')
  ctx = _bare_ctx()
  event = _output_model_event(
      types.Part(text='thinking out loud', thought=True),
      types.Part(text='the '),
      types.Part(text='answer'),
  )

  process_llm_agent_output(agent, ctx, event)

  assert event.output == 'the answer'
  assert event.node_info.message_as_output is True
  assert ctx.actions.state_delta == {'answer': 'the answer'}


def test_process_llm_agent_output_skips_events_carrying_function_calls():
  """A tool call is mid-turn work, not the agent's output."""
  from google.adk.workflow._llm_agent_wrapper import process_llm_agent_output

  agent = _make_agent(output_key='answer')
  ctx = _bare_ctx()
  event = _output_model_event(
      types.Part(
          function_call=types.FunctionCall(name='some_tool', args={}, id='fc-1')
      )
  )

  process_llm_agent_output(agent, ctx, event)

  assert event.output is None
  assert not event.node_info.message_as_output
  assert ctx.actions.state_delta == {}


def test_process_llm_agent_output_skips_partial_events():
  """Streaming chunks must not each be treated as the finished output."""
  from google.adk.workflow._llm_agent_wrapper import process_llm_agent_output

  agent = _make_agent(output_key='answer')
  ctx = _bare_ctx()
  event = _output_model_event(types.Part(text='half of an ans'), partial=True)

  process_llm_agent_output(agent, ctx, event)

  assert event.output is None
  assert not event.node_info.message_as_output
  assert ctx.actions.state_delta == {}


def test_process_llm_agent_output_parses_text_against_the_output_schema():
  """With an output_schema the text is parsed, not stored as a raw string."""
  from google.adk.workflow._llm_agent_wrapper import process_llm_agent_output

  agent = _make_agent(output_schema=StoryOutput, output_key='story')
  ctx = _bare_ctx()
  event = _output_model_event(
      types.Part(text='{"title": "T", "content": "C"}'),
  )

  process_llm_agent_output(agent, ctx, event)

  assert event.output == {'title': 'T', 'content': 'C'}
  assert ctx.actions.state_delta == {'story': {'title': 'T', 'content': 'C'}}


def test_process_llm_agent_output_blank_schema_response_writes_no_state():
  """An empty response cannot satisfy the schema, so nothing is stored."""
  from google.adk.workflow._llm_agent_wrapper import process_llm_agent_output

  agent = _make_agent(output_schema=StoryOutput, output_key='story')
  ctx = _bare_ctx()
  event = _output_model_event(types.Part(text='   '))

  process_llm_agent_output(agent, ctx, event)

  assert event.output is None
  assert ctx.actions.state_delta == {}


def test_process_llm_agent_output_skips_when_interrupt_pending():
  """Interim model text after an interrupt is not promoted to node output."""
  from google.adk.workflow._llm_agent_wrapper import process_llm_agent_output

  agent = _make_agent(output_key='answer')
  ctx = _bare_ctx()
  ctx.interrupt_ids = {'fc-lro'}
  event = _output_model_event(types.Part(text='Waiting for approval.'))

  process_llm_agent_output(agent, ctx, event)

  assert event.output is None
  assert not event.node_info.message_as_output
  assert ctx.actions.state_delta == {}


@pytest.mark.asyncio
async def test_single_turn_node_input_does_not_leak_across_sequential_tools(
    request: pytest.FixtureRequest,
):
  """Single-turn node_input must not leak into root agent across tool turns."""
  from . import testing_utils

  fake_pdf = b'%PDF-1.4-FAKE-BYTES'
  worker_model = testing_utils.MockModel.create(
      responses=['worker-summary-a', 'worker-summary-b']
  )
  worker = LlmAgent(
      name='worker',
      model=worker_model,
      instruction='Summarize the attached document.',
      mode='single_turn',
  )

  @node(name='run_worker', rerun_on_resume=True)
  async def run_worker(ctx: Context, node_input: str) -> Any:
    return await ctx.run_node(
        worker,
        node_input=types.Content(
            role='user',
            parts=[
                types.Part.from_text(text=f'INTERNAL-{node_input}'),
                types.Part.from_bytes(
                    data=fake_pdf, mime_type='application/pdf'
                ),
            ],
        ),
    )

  wf = Workflow(
      name='doc_wf',
      edges=[(START, run_worker)],
  )

  async def the_tool(label: str, tool_context: Context) -> dict[str, Any]:
    out = await tool_context.run_node(
        wf, node_input=label, run_id=f'run-{label}'
    )
    assert not any(
        ev.author == 'user'
        and ev.content
        and any(
            p.text and 'INTERNAL-' in p.text for p in ev.content.parts or []
        )
        for ev in tool_context.session.events
    )
    return {'summary': f'done:{label}:{out}'}

  fc_a = types.Part.from_function_call(name='the_tool', args={'label': 'a'})
  fc_b = types.Part.from_function_call(name='the_tool', args={'label': 'b'})
  root_model = testing_utils.MockModel.create(
      responses=[fc_a, fc_b, 'All tools completed.']
  )
  root_agent = LlmAgent(
      name='root_agent',
      model=root_model,
      instruction='Call the_tool twice sequentially.',
      tools=[the_tool],
  )

  runner = _new_workflow_runner(root_agent, request.function.__name__)
  await runner.run_async(testing_utils.get_user_content('run both tools'))

  # Worker received both inputs (text + inline PDF bytes).
  assert len(worker_model.requests) == 2
  for expected_label, req in zip(['a', 'b'], worker_model.requests):
    worker_texts = [
        p.text
        for c in req.contents
        for p in c.parts or []
        if p.text is not None
    ]
    worker_blobs = [
        p.inline_data.data
        for c in req.contents
        for p in c.parts or []
        if p.inline_data is not None
    ]
    assert any(f'INTERNAL-{expected_label}' in t for t in worker_texts)
    assert fake_pdf in worker_blobs

  # Root agent made 3 LLM calls (initial -> after tool a -> after tool b).
  # None of its requests should contain the worker's text or inline PDF.
  assert len(root_model.requests) == 3
  for req in root_model.requests:
    root_texts = [
        p.text
        for c in req.contents
        for p in c.parts or []
        if p.text is not None
    ]
    root_blobs = [
        p.inline_data
        for c in req.contents
        for p in c.parts or []
        if p.inline_data is not None
    ]
    assert not any('INTERNAL-' in t for t in root_texts)
    assert not root_blobs


@pytest.mark.asyncio
async def test_parallel_single_turn_nodes_only_see_own_node_input(
    request: pytest.FixtureRequest,
):
  """Concurrent single_turn nodes sharing session.events see only own input."""
  import asyncio

  from . import testing_utils

  b_entered = asyncio.Event()

  async def wait_for_b(callback_context: Context) -> None:
    del callback_context
    await b_entered.wait()

  async def signal_b(callback_context: Context) -> None:
    del callback_context
    b_entered.set()
    await asyncio.sleep(0)

  model_a = testing_utils.MockModel.create(responses=['out-a'])
  model_b = testing_utils.MockModel.create(responses=['out-b'])
  worker_a = LlmAgent(
      name='worker_a',
      model=model_a,
      instruction='Worker A.',
      mode='single_turn',
      before_agent_callback=wait_for_b,
  )
  worker_b = LlmAgent(
      name='worker_b',
      model=model_b,
      instruction='Worker B.',
      mode='single_turn',
      before_agent_callback=signal_b,
  )

  @node(rerun_on_resume=True)
  async def fanout(ctx: Context) -> dict[str, Any]:
    res_a, res_b = await asyncio.gather(
        ctx.run_node(worker_a, node_input='SECRET_FOR_A'),
        ctx.run_node(worker_b, node_input='SECRET_FOR_B'),
    )
    return {'a': res_a, 'b': res_b}

  wf = Workflow(name='parallel_wf', edges=[(START, fanout)])
  runner = _new_workflow_runner(wf, request.function.__name__)
  await runner.run_async(testing_utils.get_user_content('start'))

  assert len(model_a.requests) == 1
  texts_a = [
      p.text
      for c in model_a.requests[0].contents
      for p in c.parts or []
      if p.text
  ]
  assert any('SECRET_FOR_A' in t for t in texts_a)
  assert not any('SECRET_FOR_B' in t for t in texts_a)

  assert len(model_b.requests) == 1
  texts_b = [
      p.text
      for c in model_b.requests[0].contents
      for p in c.parts or []
      if p.text
  ]
  assert any('SECRET_FOR_B' in t for t in texts_b)
  assert not any('SECRET_FOR_A' in t for t in texts_b)


def _request_parts(request_obj: Any) -> list[types.Part]:
  parts: list[types.Part] = []
  for content in request_obj.contents:
    parts.extend(content.parts or [])
  return parts


@pytest.mark.parametrize('include_contents', ['none', 'default'])
async def test_parallel_single_turn_nodes_with_sub_branch_see_own_node_input(
    request: pytest.FixtureRequest,
    include_contents: str,
):
  """use_sub_branch=True keeps each parallel single_turn node's own node_input.

  Setup: Two parallel single_turn nodes run via ctx.run_node with
    use_sub_branch=True; worker_b waits until worker_a has finished so
    worker_a's reply is already in session.events.
  Act: Run the workflow under include_contents 'none' and 'default'.
  Assert: Each node's LLM request contains only its own node_input and
    never the sibling's input or reply.
  """
  a_finished = _asyncio.Event()

  async def wait_for_a(callback_context: Context) -> None:
    del callback_context
    await _asyncio.wait_for(a_finished.wait(), timeout=5.0)

  async def mark_a_finished(callback_context: Context) -> None:
    del callback_context
    a_finished.set()

  model_a = _testing_utils.MockModel.create(responses=['out-a'])
  model_b = _testing_utils.MockModel.create(responses=['out-b'])
  worker_a = LlmAgent(
      name='worker_a',
      model=model_a,
      instruction='Worker A.',
      mode=AgentMode.SINGLE_TURN,
      include_contents=include_contents,
      after_agent_callback=mark_a_finished,
  )
  worker_b = LlmAgent(
      name='worker_b',
      model=model_b,
      instruction='Worker B.',
      mode=AgentMode.SINGLE_TURN,
      include_contents=include_contents,
      before_agent_callback=wait_for_a,
  )

  @node(rerun_on_resume=True)
  async def fanout(ctx: Context) -> dict[str, Any]:
    res_a, res_b = await _asyncio.gather(
        ctx.run_node(
            worker_a, node_input='INPUT_A', run_id='a', use_sub_branch=True
        ),
        ctx.run_node(
            worker_b, node_input='INPUT_B', run_id='b', use_sub_branch=True
        ),
    )
    return {'a': res_a, 'b': res_b}

  wf = Workflow(name='parallel_sub_branch_wf', edges=[(START, fanout)])
  runner = _new_workflow_runner(wf, request.function.__name__)
  await runner.run_async(_testing_utils.get_user_content('start'))

  assert len(model_a.requests) == 1
  texts_a = [p.text for p in _request_parts(model_a.requests[0]) if p.text]
  assert any('INPUT_A' in t for t in texts_a)
  assert not any('INPUT_B' in t for t in texts_a)
  assert not any('out-b' in t for t in texts_a)

  assert len(model_b.requests) == 1
  texts_b = [p.text for p in _request_parts(model_b.requests[0]) if p.text]
  assert any('INPUT_B' in t for t in texts_b)
  assert not any('INPUT_A' in t for t in texts_b)
  assert not any('out-a' in t for t in texts_b)


@pytest.mark.parametrize('include_contents', ['none', 'default'])
@pytest.mark.parametrize(
    ('name_a', 'name_b'),
    [('worker', 'worker'), ('worker_a', 'worker_b')],
)
async def test_parallel_single_turn_nodes_isolate_tool_calls_and_responses(
    request: pytest.FixtureRequest,
    include_contents: str,
    name_a: str,
    name_b: str,
):
  """Concurrent single_turn nodes do not leak tool calls or responses across runs.

  Setup: Two parallel single_turn nodes execute concurrently via ctx.run_node
    and synchronize inside echo_tool so both tool calls and responses overlap
    in session.events.
  Act: Run the workflow across include_contents modes and same/different agent
    names.
  Assert: Each node executes only its own tool call and sees only its own
    function_call and function_response in its follow-up LLM request.
  """
  both_called = _asyncio.Event()
  call_count = 0

  async def echo_tool(token: str) -> dict[str, str]:
    nonlocal call_count
    call_count += 1
    if call_count >= 2:
      both_called.set()
    await _asyncio.wait_for(both_called.wait(), timeout=5.0)
    if token == 'TOKEN_B':
      await _asyncio.sleep(0)
    return {'result': f'ack:{token}'}

  fc_a = types.Part.from_function_call(
      name='echo_tool', args={'token': 'TOKEN_A'}
  )
  fc_b = types.Part.from_function_call(
      name='echo_tool', args={'token': 'TOKEN_B'}
  )
  model_a = _testing_utils.MockModel.create(responses=[fc_a, 'done-a'])
  model_b = _testing_utils.MockModel.create(responses=[fc_b, 'done-b'])
  worker_a = LlmAgent(
      name=name_a,
      model=model_a,
      instruction='Worker A.',
      mode=AgentMode.SINGLE_TURN,
      include_contents=include_contents,
      tools=[echo_tool],
  )
  worker_b = LlmAgent(
      name=name_b,
      model=model_b,
      instruction='Worker B.',
      mode=AgentMode.SINGLE_TURN,
      include_contents=include_contents,
      tools=[echo_tool],
  )

  @node(rerun_on_resume=True)
  async def fanout(ctx: Context) -> dict[str, Any]:
    res_a, res_b = await _asyncio.gather(
        ctx.run_node(worker_a, node_input='INPUT_A', run_id='a'),
        ctx.run_node(worker_b, node_input='INPUT_B', run_id='b'),
    )
    return {'a': res_a, 'b': res_b}

  wf = Workflow(name='parallel_wf', edges=[(START, fanout)])
  runner = _new_workflow_runner(wf, request.function.__name__)

  await runner.run_async(_testing_utils.get_user_content('start'))

  assert len(model_a.requests) == 2
  parts_a = _request_parts(model_a.requests[1])
  assert [p.function_call.args for p in parts_a if p.function_call] == [
      {'token': 'TOKEN_A'}
  ]
  assert [
      p.function_response.response for p in parts_a if p.function_response
  ] == [{'result': 'ack:TOKEN_A'}]

  assert len(model_b.requests) == 2
  parts_b = _request_parts(model_b.requests[1])
  assert [p.function_call.args for p in parts_b if p.function_call] == [
      {'token': 'TOKEN_B'}
  ]
  assert [
      p.function_response.response for p in parts_b if p.function_response
  ] == [{'result': 'ack:TOKEN_B'}]


@pytest.mark.parametrize('include_contents', ['none', 'default'])
@pytest.mark.parametrize(
    'branch_mode', ['shared_parent_branch', 'mixed_sub_branch']
)
@pytest.mark.asyncio
async def test_parallel_single_turn_nodes_in_branches_do_not_anchor_on_sibling_reply(
    request: pytest.FixtureRequest,
    include_contents: str,
    branch_mode: str,
):
  """Parallel single_turn nodes on shared or sub-branches do not anchor on a sibling's model reply."""
  a_finished = _asyncio.Event()

  async def after_a(callback_context):
    del callback_context
    a_finished.set()

  async def wait_for_a_finish(callback_context):
    del callback_context
    await _asyncio.wait_for(a_finished.wait(), timeout=5.0)
    await _asyncio.sleep(0)

  model_a = _testing_utils.MockModel.create(responses=['REPLY_FROM_A'])
  model_b = _testing_utils.MockModel.create(responses=['REPLY_FROM_B'])
  worker_a = LlmAgent(
      name='worker_a',
      model=model_a,
      instruction='Worker A.',
      mode=AgentMode.SINGLE_TURN,
      include_contents=include_contents,
      after_agent_callback=after_a,
  )
  worker_b = LlmAgent(
      name='worker_b',
      model=model_b,
      instruction='Worker B.',
      mode=AgentMode.SINGLE_TURN,
      include_contents=include_contents,
      before_agent_callback=wait_for_a_finish,
  )

  @node(rerun_on_resume=True)
  async def fanout(ctx: Context) -> dict[str, Any]:
    if branch_mode == 'shared_parent_branch':
      res_a, res_b = await _asyncio.gather(
          ctx.run_node(
              worker_a,
              node_input='SECRET_FOR_A',
              run_id='a',
              override_branch='parent@1',
          ),
          ctx.run_node(
              worker_b,
              node_input='SECRET_FOR_B',
              run_id='b',
              override_branch='parent@1',
          ),
      )
    else:
      res_a, res_b = await _asyncio.gather(
          ctx.run_node(
              worker_a,
              node_input='SECRET_FOR_A',
              run_id='a',
              use_sub_branch=False,
          ),
          ctx.run_node(
              worker_b,
              node_input='SECRET_FOR_B',
              run_id='b',
              use_sub_branch=True,
          ),
      )
    return {'a': res_a, 'b': res_b}

  wf = Workflow(name='parallel_branch_wf', edges=[(START, fanout)])
  runner = _new_workflow_runner(wf, request.function.__name__)

  await runner.run_async(_testing_utils.get_user_content('root prompt'))

  assert len(model_b.requests) == 1
  texts_b = [p.text for p in _request_parts(model_b.requests[0]) if p.text]
  assert any('SECRET_FOR_B' in t for t in texts_b)
  assert not any('SECRET_FOR_A' in t for t in texts_b)
  assert not any('REPLY_FROM_A' in t for t in texts_b)


@pytest.mark.asyncio
async def test_single_turn_sub_agent_with_default_contents_sees_parent_history(
    request: pytest.FixtureRequest,
):
  """A single_turn sub-agent with include_contents='default' sees parent chat history."""
  verifier_model = _testing_utils.MockModel.create(responses=['verified'])
  verifier = LlmAgent(
      name='verifier',
      description='Verifies drafts.',
      model=verifier_model,
      instruction='Verify draft.',
      mode=AgentMode.SINGLE_TURN,
      include_contents='default',
  )
  call_verifier = types.Part.from_function_call(
      name='verifier', args={'request': 'check draft'}
  )
  editor_model = _testing_utils.MockModel.create(
      responses=['PARENT_DRAFT_V1', call_verifier, 'done']
  )
  editor = LlmAgent(
      name='editor',
      model=editor_model,
      instruction='Edit draft.',
      sub_agents=[verifier],
  )
  runner = _new_workflow_runner(editor, request.function.__name__)

  await runner.run_async(_testing_utils.get_user_content('write draft'))
  await runner.run_async(_testing_utils.get_user_content('now verify it'))

  assert len(verifier_model.requests) == 1
  texts = [p.text for p in _request_parts(verifier_model.requests[0]) if p.text]
  assert any('PARENT_DRAFT_V1' in t for t in texts)
  assert any('check draft' in t for t in texts)


@pytest.mark.asyncio
async def test_sequential_single_turn_nodes_receive_predecessor_only_via_node_input(
    request: pytest.FixtureRequest,
):
  """Sequential single_turn nodes with include_contents='default' do not see predecessor node history."""
  model_a = _testing_utils.MockModel.create(
      responses=['STEP_A_HISTORY_ONLY_REPLY']
  )
  model_b = _testing_utils.MockModel.create(responses=['done-b'])
  step_a = LlmAgent(
      name='step_a',
      model=model_a,
      instruction='Step A.',
      mode=AgentMode.SINGLE_TURN,
      include_contents='default',
  )
  step_b = LlmAgent(
      name='step_b',
      model=model_b,
      instruction='Step B.',
      mode=AgentMode.SINGLE_TURN,
      include_contents='default',
  )

  @node
  def bridge(node_input: str) -> str:
    assert node_input == 'STEP_A_HISTORY_ONLY_REPLY'
    return 'EXPLICIT_NODE_INPUT_FOR_B'

  wf = Workflow(
      name='seq_single_turn_wf',
      edges=[(START, step_a), (step_a, bridge), (bridge, step_b)],
  )
  runner = _new_workflow_runner(wf, request.function.__name__)

  await runner.run_async(_testing_utils.get_user_content('root prompt'))

  assert len(model_b.requests) == 1
  texts_b = [p.text for p in _request_parts(model_b.requests[0]) if p.text]
  assert any('EXPLICIT_NODE_INPUT_FOR_B' in t for t in texts_b)
  assert not any('STEP_A_HISTORY_ONLY_REPLY' in t for t in texts_b)


@pytest.mark.parametrize('use_sub_branch', [True, False])
@pytest.mark.asyncio
async def test_single_turn_child_node_sees_ancestor_history_with_or_without_sub_branch(
    request: pytest.FixtureRequest,
    use_sub_branch: bool,
):
  """A single_turn child node with include_contents='default' sees ancestor node history whether branched or unbranched, while excluding sibling node events."""
  sibling_finished = _asyncio.Event()

  model_sibling = _testing_utils.MockModel.create(
      responses=['SIBLING_ONLY_REPLY']
  )
  model_target = _testing_utils.MockModel.create(responses=['TARGET_REPLY'])

  async def after_sibling(callback_context):
    del callback_context
    sibling_finished.set()

  async def wait_for_sibling(callback_context):
    del callback_context
    await _asyncio.wait_for(sibling_finished.wait(), timeout=5.0)
    await _asyncio.sleep(0)

  sibling_agent = LlmAgent(
      name='sibling_agent',
      model=model_sibling,
      instruction='Sibling.',
      mode=AgentMode.SINGLE_TURN,
      include_contents='default',
      after_agent_callback=after_sibling,
  )
  target_agent = LlmAgent(
      name='target_agent',
      model=model_target,
      instruction='Target.',
      mode=AgentMode.SINGLE_TURN,
      include_contents='default',
      before_agent_callback=wait_for_sibling,
  )

  @node(rerun_on_resume=True)
  async def parent_node(ctx: Context):
    yield Event(
        author='parent_node',
        content=types.Content(
            role='model',
            parts=[types.Part.from_text(text='ANCESTOR_CONTEXT_FACT')],
        ),
    )
    res_a, res_b = await _asyncio.gather(
        ctx.run_node(
            sibling_agent,
            node_input='SIBLING_INPUT',
            run_id='a',
            use_sub_branch=use_sub_branch,
        ),
        ctx.run_node(
            target_agent,
            node_input='TARGET_INPUT',
            run_id='b',
            use_sub_branch=use_sub_branch,
        ),
    )
    yield {'a': res_a, 'b': res_b}

  wf = Workflow(name='ancestor_consistency_wf', edges=[(START, parent_node)])
  runner = _new_workflow_runner(wf, request.function.__name__)

  await runner.run_async(_testing_utils.get_user_content('root prompt'))

  assert len(model_target.requests) == 1
  texts_target = [
      p.text for p in _request_parts(model_target.requests[0]) if p.text
  ]
  assert any('ANCESTOR_CONTEXT_FACT' in t for t in texts_target)
  assert any('TARGET_INPUT' in t for t in texts_target)
  assert not any('SIBLING_INPUT' in t for t in texts_target)
  assert not any('SIBLING_ONLY_REPLY' in t for t in texts_target)


@pytest.mark.asyncio
async def test_synthesized_task_fr_preserved_across_node_paths(
    request: pytest.FixtureRequest,
):
  """Synthesized task FunctionResponse (author='user') survives node_path changes."""
  from . import testing_utils

  task_fc = types.Part.from_function_call(
      name='specialist',
      args={'request': 'compute'},
  )
  finish_fc = types.Part.from_function_call(
      name='finish_task',
      args={'result': '42'},
  )
  specialist_model = testing_utils.MockModel.create(responses=[finish_fc])
  specialist = LlmAgent(
      name='specialist',
      model=specialist_model,
      instruction='Specialist.',
      mode='task',
  )
  coord_model = testing_utils.MockModel.create(
      responses=[task_fc, 'First pass done.', 'Second pass done.']
  )
  coordinator = LlmAgent(
      name='coordinator',
      model=coord_model,
      instruction='Coordinator.',
      mode='chat',
      sub_agents=[specialist],
  )

  @node(rerun_on_resume=True)
  async def step_one(ctx: Context) -> Any:
    return await ctx.run_node(coordinator)

  @node(rerun_on_resume=True)
  async def step_two(ctx: Context) -> Any:
    return await ctx.run_node(coordinator)

  wf = Workflow(
      name='loop_wf',
      edges=[(START, step_one), (step_one, step_two)],
  )
  runner = _new_workflow_runner(wf, request.function.__name__)
  await runner.run_async(testing_utils.get_user_content('go'))

  assert len(coord_model.requests) == 3
  last_req = coord_model.requests[-1]
  frs = [
      p.function_response
      for c in last_req.contents
      for p in c.parts or []
      if p.function_response is not None
  ]
  assert len(frs) == 1
  assert frs[0].name == 'specialist'
  assert frs[0].response == {'result': '42'}


@pytest.mark.asyncio
async def test_shared_llm_agent_mode_not_mutated_in_place(
    request: pytest.FixtureRequest,
):
  """Running an LlmAgent(mode=None) via Runner or Workflow does not mutate mode in place."""
  from . import testing_utils

  model = testing_utils.MockModel.create(
      responses=['root reply', 'node reply', 'direct reply']
  )
  shared_agent = LlmAgent(
      name='shared_agent',
      model=model,
      instruction='Helper.',
  )
  assert shared_agent.mode is None

  root_runner = testing_utils.InMemoryRunner(shared_agent)
  root_events = await root_runner.run_async('hello root')
  assert any(e.content for e in root_events)
  assert shared_agent.mode is None

  captured: list[str] = []

  def capture(node_input: str) -> str:
    captured.append(node_input)
    return node_input

  wf = Workflow(
      name='shared_wf',
      edges=[(START, shared_agent, capture)],
  )
  wf_runner = _new_workflow_runner(wf, request.function.__name__)
  await wf_runner.run_async(testing_utils.get_user_content('hello node'))
  assert captured == ['node reply']
  assert shared_agent.mode is None

  from google.adk.agents.run_config import RunConfig

  ctx = await _make_context(request.function.__name__, shared_agent)
  ctx._invocation_context.run_config = RunConfig()
  direct_events = [
      ev
      async for ev in agent_wrapper.run_llm_agent_as_node(
          shared_agent, ctx=ctx, node_input='hello direct'
      )
  ]
  assert any(ev.output == 'direct reply' for ev in direct_events)
  assert shared_agent.mode is None


def _user_text(text: str) -> types.Content:
  return types.Content(role='user', parts=[types.Part.from_text(text=text)])


def _extract_function_responses(
    contents: list[types.Content],
) -> list[types.FunctionResponse]:
  responses: list[types.FunctionResponse] = []
  for content in contents:
    responses.extend(
        part.function_response
        for part in content.parts or []
        if part.function_response is not None
    )
  return responses


def _extract_session_texts(events: list[Event]) -> list[str]:
  texts: list[str] = []
  for event in events:
    parts = event.content.parts if event.content and event.content.parts else []
    texts.extend(part.text for part in parts if part.text)
  return texts


def _find_function_call_id(events: list[Event], name: str) -> str:
  for event in events:
    matches = [
        fc.id for fc in event.get_function_calls() if fc.name == name and fc.id
    ]
    if matches:
      return matches[0]
  raise AssertionError(f'FunctionCall {name!r} not found in session events.')


def _make_dispatched_runner(
    worker: LlmAgent,
    test_name: str,
    *,
    node_input: Any = 'worker input',
    isolation_scope: str | None = 'worker-scope',
    run_id: str | None = None,
    raise_on_wait: bool = False,
) -> Any:
  """Builds a workflow runner that dispatches `worker` via `ctx.run_node`."""

  @node(rerun_on_resume=True)
  async def dispatch(ctx: Context) -> Any:
    return await ctx.run_node(
        worker,
        node_input=node_input,
        run_id=run_id,
        override_isolation_scope=isolation_scope,
        raise_on_wait=raise_on_wait,
    )

  wf = Workflow(name=f'{test_name}_wf', edges=[(START, dispatch)])
  return _new_workflow_runner(wf, test_name)


def _build_task_coordinator_with_sub() -> (
    tuple[LlmAgent, _testing_utils.MockModel, _testing_utils.MockModel]
):
  """Builds a `task` coordinator with a `single_turn` sub-agent."""
  sub_model = _testing_utils.MockModel.create(responses=['ok'])
  sub = LlmAgent(
      name='sub',
      description='Handles requests.',
      model=sub_model,
      instruction='Sub.',
      mode=AgentMode.SINGLE_TURN,
  )
  coord_model = _testing_utils.MockModel.create(
      responses=[
          types.Part.from_function_call(name='sub', args={'request': 'R'}),
          types.Part.from_function_call(
              name='finish_task', args={'result': 'finished'}
          ),
      ]
  )
  coord = LlmAgent(
      name='coord',
      description='Coordinates a task.',
      model=coord_model,
      instruction='Coord.',
      mode=AgentMode.TASK,
      sub_agents=[sub],
  )
  return coord, coord_model, sub_model


async def _seed_memory_event(runner: Any, text: str) -> None:
  assert runner.runner.memory_service is not None
  event = Event(author='user', content=_user_text(text))
  await runner.runner.memory_service.add_events_to_memory(
      app_name=runner.app_name,
      user_id=runner.session.user_id,
      events=[event],
  )


def _make_observing_instruction(observed: list[types.Content | None]) -> Any:
  def _provide(ctx: ReadonlyContext) -> str:
    observed.append(ctx.user_content)
    return 'Worker.'

  return _provide


def _build_observing_worker(
    observed: list[types.Content | None],
) -> tuple[LlmAgent, _testing_utils.MockModel]:
  """Builds a single_turn worker recording `ReadonlyContext.user_content`."""
  reply = _testing_utils.ModelContent([types.Part.from_text(text='sample a')])
  example = Example(input=_user_text('sample q'), output=[reply])
  worker_model = _testing_utils.MockModel.create(responses=['worker done'])
  worker = LlmAgent(
      name='worker',
      model=worker_model,
      instruction=_make_observing_instruction(observed),
      mode=AgentMode.SINGLE_TURN,
      tools=[PreloadMemoryTool(), ExampleTool([example])],
      before_agent_callback=lambda ctx: observed.append(ctx.user_content),
  )
  return worker, worker_model


def _lookup_item(item: str) -> dict[str, str]:
  return {'status': f'found:{item}'}


def _approval_gate() -> None:
  return None


def _make_resume_fr_message(fc_id: str, name: str) -> types.Content:
  fr = types.FunctionResponse(id=fc_id, name=name, response={'ok': True})
  return types.Content(role='user', parts=[types.Part(function_response=fr)])


_INPUT_AND_SCOPE_CASES: list[
    tuple[
        str | None, str | None, Literal['default', 'none'], list[types.Content]
    ]
] = [
    ('worker input', 'worker-scope', 'none', [_user_text('worker input')]),
    ('worker input', 'worker-scope', 'default', [_user_text('worker input')]),
    ('worker input', None, 'none', [_user_text('worker input')]),
    (
        'worker input',
        None,
        'default',
        [_user_text('root msg'), _user_text('worker input')],
    ),
    (None, 'worker-scope', 'none', []),
    (None, 'worker-scope', 'default', []),
    (None, None, 'none', [_user_text('root msg')]),
    (None, None, 'default', [_user_text('root msg')]),
]


@pytest.mark.parametrize(
    ('node_input', 'isolation_scope', 'include_contents', 'expected'),
    _INPUT_AND_SCOPE_CASES,
)
@pytest.mark.asyncio
async def test_single_turn_node_input_and_scope_isolation(
    request: pytest.FixtureRequest,
    node_input: str | None,
    isolation_scope: str | None,
    include_contents: Literal['default', 'none'],
    expected: list[types.Content],
) -> None:
  """Scoped and unscoped single_turn nodes isolate or pass through input."""
  worker_model = _testing_utils.MockModel.create(responses=['worker done'])
  worker = LlmAgent(
      name='worker',
      model=worker_model,
      instruction='Worker.',
      mode=AgentMode.SINGLE_TURN,
      include_contents=include_contents,
  )
  runner = _make_dispatched_runner(
      worker,
      request.function.__name__,
      node_input=node_input,
      isolation_scope=isolation_scope,
  )
  events = await runner.run_async(_user_text('root msg'))

  assert any(e.output == 'worker done' for e in events)
  assert len(worker_model.requests) == 1
  assert worker_model.requests[0].contents == expected


@pytest.mark.parametrize('include_contents', ['none', 'default'])
@pytest.mark.asyncio
async def test_scoped_single_turn_node_with_tool_call_isolates_turn_contents(
    request: pytest.FixtureRequest,
    include_contents: Literal['default', 'none'],
) -> None:
  """Scoped single_turn nodes keep exact turn contents across tool rounds."""
  fc_part = types.Part.from_function_call(
      name='_lookup_item', args={'item': 'x'}
  )
  worker_model = _testing_utils.MockModel.create(
      responses=[fc_part, types.Part.from_text(text='worker done')]
  )
  worker = LlmAgent(
      name='worker',
      model=worker_model,
      instruction='Worker.',
      mode=AgentMode.SINGLE_TURN,
      include_contents=include_contents,
      tools=[FunctionTool(_lookup_item)],
  )
  runner = _make_dispatched_runner(worker, request.function.__name__)
  events = await runner.run_async(_user_text('root msg'))

  assert any(e.output == 'worker done' for e in events)
  expected_fr = types.Part.from_function_response(
      name='_lookup_item', response={'status': 'found:x'}
  )
  assert len(worker_model.requests) == 2
  assert worker_model.requests[0].contents == [_user_text('worker input')]
  simplified = _testing_utils.simplify_contents(
      worker_model.requests[1].contents
  )
  assert simplified == [
      ('user', 'worker input'),
      ('model', fc_part),
      ('user', expected_fr),
  ]


@pytest.mark.asyncio
async def test_scoped_task_node_receives_node_input_without_single_turn_nudge(
    request: pytest.FixtureRequest,
) -> None:
  """Scoped task workflow nodes receive node_input via user_content fallback."""
  finish_fc = types.Part.from_function_call(
      name='finish_task', args={'result': 'task done'}
  )
  task_model = _testing_utils.MockModel.create(responses=[finish_fc])
  task_worker = LlmAgent(
      name='task_worker',
      model=task_model,
      instruction='Task worker.',
      mode=AgentMode.TASK,
  )
  runner = _make_dispatched_runner(
      task_worker,
      request.function.__name__,
      node_input='task input',
      isolation_scope='task-scope',
  )
  events = await runner.run_async(_user_text('root msg'))

  assert any(e.output == {'result': 'task done'} for e in events)
  assert len(task_model.requests) == 1
  assert task_model.requests[0].contents == [_user_text('task input')]


@pytest.mark.parametrize('delegated_from_chat', [True, False])
@pytest.mark.asyncio
async def test_task_coordinator_single_turn_sub_agent_isolates_tool_request(
    request: pytest.FixtureRequest,
    delegated_from_chat: bool,
) -> None:
  """Single-turn sub-agent under task coordinator receives only tool request."""
  coord, coord_model, sub_model = _build_task_coordinator_with_sub()
  if delegated_from_chat:
    root_model = _testing_utils.MockModel.create(
        responses=[
            types.Part.from_function_call(
                name='coord', args={'request': 'T-ARGS'}
            ),
            types.Part.from_text(text='done'),
        ]
    )
    entry: Any = LlmAgent(
        name='root',
        model=root_model,
        instruction='Root.',
        mode=AgentMode.CHAT,
        sub_agents=[coord],
    )
  else:
    entry = Workflow(name='task_coord_wf', edges=[(START, coord)])

  runner = _new_workflow_runner(entry, request.function.__name__)
  await runner.run_async(_user_text('root prompt'))

  assert len(sub_model.requests) == 1
  assert sub_model.requests[0].contents == [_user_text('R')]
  coord_frs = _extract_function_responses(coord_model.requests[1].contents)
  assert len(coord_frs) == 1 and coord_frs[0].response == {'result': 'ok'}
  assert 'R' not in _extract_session_texts(runner.session.events)


def _extract_contents_text(contents: list[types.Content]) -> str:
  texts: list[str] = []
  for content in contents:
    texts.extend(part.text for part in content.parts or [] if part.text)
  return '\n'.join(texts)


@pytest.mark.parametrize('isolation_scope', ['worker-scope', None])
@pytest.mark.asyncio
async def test_single_turn_node_user_content_consumers(
    request: pytest.FixtureRequest,
    isolation_scope: str | None,
) -> None:
  """Scoped and unscoped single_turn nodes expose node_input to consumers."""
  observed: list[types.Content | None] = []
  worker, worker_model = _build_observing_worker(observed)
  runner = _make_dispatched_runner(
      worker, request.function.__name__, isolation_scope=isolation_scope
  )
  await _seed_memory_event(runner, 'workflow message recalls secret zebra')
  await _seed_memory_event(runner, 'worker input recalls helpful otter')
  events = await runner.run_async(_user_text('workflow message'))

  expected_uc = _user_text('worker input')
  assert any(e.output == 'worker done' for e in events)
  assert observed == [expected_uc, expected_uc]
  sys_inst = str(worker_model.requests[0].config.system_instruction)
  assert 'sample a' in sys_inst
  req_contents = worker_model.requests[0].contents
  contents_text = _extract_contents_text(req_contents)
  assert req_contents[-1] == expected_uc
  assert _SINGLE_TURN_NUDGE not in contents_text
  assert 'helpful otter' in contents_text
  assert 'secret zebra' not in contents_text


@pytest.mark.asyncio
async def test_scoped_single_turn_node_none_input_clears_user_content(
    request: pytest.FixtureRequest,
) -> None:
  """Scoped single_turn nodes with node_input=None clear user_content."""
  observed: list[types.Content | None] = []
  worker, worker_model = _build_observing_worker(observed)
  runner = _make_dispatched_runner(
      worker,
      request.function.__name__,
      node_input=None,
      isolation_scope='worker-scope',
  )
  await _seed_memory_event(runner, 'workflow message recalls secret zebra')
  events = await runner.run_async(_user_text('workflow message'))

  assert any(e.output == 'worker done' for e in events)
  assert observed == [None, None]
  sys_inst = str(worker_model.requests[0].config.system_instruction)
  assert 'sample a' not in sys_inst
  assert not worker_model.requests[0].contents


@pytest.mark.parametrize('isolation_scope', ['worker-scope', None])
@pytest.mark.asyncio
async def test_single_turn_node_places_model_input_context_before_input(
    request: pytest.FixtureRequest,
    isolation_scope: str | None,
) -> None:
  """Transient model_input_context precedes node_input without root prompt."""
  worker_model = _testing_utils.MockModel.create(responses=['worker done'])
  worker = LlmAgent(
      name='worker',
      model=worker_model,
      instruction='Worker.',
      mode=AgentMode.SINGLE_TURN,
  )
  runner = _make_dispatched_runner(
      worker, request.function.__name__, isolation_scope=isolation_scope
  )
  transient = _user_text('transient context')
  events = [
      ev
      async for ev in runner.runner.run_async(
          user_id=runner.session.user_id,
          session_id=runner.session.id,
          new_message=_user_text('workflow message'),
          run_config=_run_config.RunConfig(model_input_context=[transient]),
      )
  ]

  assert any(e.output == 'worker done' for e in events)
  assert worker_model.requests[0].contents == [
      transient,
      _user_text('worker input'),
  ]


@pytest.mark.asyncio
async def test_scoped_single_turn_node_pause_and_resume_excludes_root_prompt(
    request: pytest.FixtureRequest,
) -> None:
  """Resumed scoped single_turn nodes exclude the parent workflow prompt."""
  gate_fc = types.Part.from_function_call(name='_approval_gate', args={})
  responses = [gate_fc, types.Part.from_text(text='resumed done')]
  worker_model = _testing_utils.MockModel.create(responses=responses)
  worker = LlmAgent(
      name='worker',
      model=worker_model,
      instruction='Worker.',
      mode=AgentMode.SINGLE_TURN,
      include_contents='default',
      tools=[LongRunningFunctionTool(func=_approval_gate)],
  )
  runner = _make_dispatched_runner(
      worker, request.function.__name__, run_id='worker', raise_on_wait=True
  )
  turn1 = await runner.run_async(_user_text('root msg'))
  resume_msg = _make_resume_fr_message(
      _find_function_call_id(turn1, '_approval_gate'), '_approval_gate'
  )
  turn2 = await runner.run_async(
      new_message=resume_msg, invocation_id=turn1[0].invocation_id
  )

  assert any(e.output == 'resumed done' for e in turn2)
  assert worker_model.requests[0].contents == [_user_text('worker input')]
  expected_fr = types.Part.from_function_response(
      name='_approval_gate', response={'ok': True}
  )
  actual = _testing_utils.simplify_contents(worker_model.requests[1].contents)
  assert actual == [
      ('user', 'worker input'),
      ('model', gate_fc),
      ('user', expected_fr),
  ]


def _make_confirmation_response(
    events: list[Event], *, confirmed: bool
) -> types.Content:
  """Builds a user confirmation response for every pending call in `events`."""
  parts: list[types.Part] = []
  for event in events:
    pending_ids = event.long_running_tool_ids or ()
    for fc in event.get_function_calls():
      if fc.id and fc.id in pending_ids:
        parts.append(
            types.Part(
                function_response=types.FunctionResponse(
                    id=fc.id,
                    name=fc.name,
                    response={'confirmed': confirmed},
                )
            )
        )
  assert parts, 'Expected at least one pending confirmation request.'
  return types.Content(role='user', parts=parts)


def _add_numbers(a: int, b: int) -> int:
  return a + b


@pytest.mark.parametrize('confirmed', [True, False])
@pytest.mark.asyncio
async def test_single_turn_node_restores_input_after_tool_confirmation(
    request: pytest.FixtureRequest,
    confirmed: bool,
) -> None:
  """Resuming after confirmation approval or rejection keeps the node input."""
  call_add = types.Part.from_function_call(
      name='_add_numbers', args={'a': 2, 'b': 3}
  )
  model = _testing_utils.MockModel.create(responses=[call_add, 'done'])
  agent = LlmAgent(
      name='agent',
      model=model,
      tools=[FunctionTool(_add_numbers, require_confirmation=True)],
  )

  def prepare(node_input: Any) -> str:
    del node_input
    return 'node input: add 2 and 3'

  wf = Workflow(name='root', edges=[(START, prepare), (prepare, agent)])
  runner = _new_workflow_runner(wf, request.function.__name__)

  turn1 = await runner.run_async(_user_text('workflow message'))
  turn2 = await runner.run_async(
      new_message=_make_confirmation_response(turn1, confirmed=confirmed),
      invocation_id=turn1[0].invocation_id,
  )

  assert 'done' in _extract_session_texts(turn2)
  assert len(model.requests) == 2
  assert model.requests[0].contents == [_user_text('node input: add 2 and 3')]
  assert model.requests[1].contents[0] == _user_text('node input: add 2 and 3')
  assert 'workflow message' not in _extract_contents_text(
      model.requests[1].contents
  )
  assert 'node input: add 2 and 3' not in _extract_session_texts(
      runner.session.events
  )


@pytest.mark.asyncio
async def test_single_turn_node_restores_input_across_repeated_confirmations(
    request: pytest.FixtureRequest,
) -> None:
  """Repeated confirmation resumes keep one leading node input and full history."""
  call_first = types.Part.from_function_call(
      name='_add_numbers', args={'a': 1, 'b': 2}
  )
  call_second = types.Part.from_function_call(
      name='_add_numbers', args={'a': 3, 'b': 4}
  )
  model = _testing_utils.MockModel.create(
      responses=[call_first, call_second, 'all done']
  )
  agent = LlmAgent(
      name='agent',
      model=model,
      tools=[FunctionTool(_add_numbers, require_confirmation=True)],
  )

  def prepare(node_input: Any) -> str:
    del node_input
    return 'node input: two sums'

  wf = Workflow(name='root', edges=[(START, prepare), (prepare, agent)])
  runner = _new_workflow_runner(wf, request.function.__name__)

  turn1 = await runner.run_async(_user_text('workflow message'))
  turn2 = await runner.run_async(
      new_message=_make_confirmation_response(turn1, confirmed=True),
      invocation_id=turn1[0].invocation_id,
  )
  turn3 = await runner.run_async(
      new_message=_make_confirmation_response(turn2, confirmed=True),
      invocation_id=turn1[0].invocation_id,
  )

  assert 'all done' in _extract_session_texts(turn3)
  assert len(model.requests) == 3
  for req in model.requests:
    assert req.contents[0] == _user_text('node input: two sums')
    assert (
        sum(1 for c in req.contents if c == _user_text('node input: two sums'))
        == 1
    )
    assert 'workflow message' not in _extract_contents_text(req.contents)
  assert [
      fr.response
      for fr in _extract_function_responses(model.requests[2].contents)
  ] == [{'result': 3}, {'result': 7}]
  assert 'node input: two sums' not in _extract_session_texts(
      runner.session.events
  )


@pytest.mark.parametrize('use_sub_branch', [False, True])
@pytest.mark.asyncio
async def test_parallel_single_turn_nodes_restore_own_input_after_confirmation(
    request: pytest.FixtureRequest,
    use_sub_branch: bool,
) -> None:
  """Parallel single_turn nodes resuming after confirmation do not mix inputs."""
  call_a = types.Part.from_function_call(
      name='_add_numbers', args={'a': 1, 'b': 1}
  )
  call_b = types.Part.from_function_call(
      name='_add_numbers', args={'a': 2, 'b': 2}
  )
  model_a = _testing_utils.MockModel.create(responses=[call_a, 'done-a'])
  model_b = _testing_utils.MockModel.create(responses=[call_b, 'done-b'])
  worker_a = LlmAgent(
      name='worker_a',
      model=model_a,
      mode=AgentMode.SINGLE_TURN,
      tools=[FunctionTool(_add_numbers, require_confirmation=True)],
  )
  worker_b = LlmAgent(
      name='worker_b',
      model=model_b,
      mode=AgentMode.SINGLE_TURN,
      tools=[FunctionTool(_add_numbers, require_confirmation=True)],
  )

  @node(rerun_on_resume=True)
  async def fanout(ctx: Context) -> dict[str, Any]:
    res_a, res_b = await _asyncio.gather(
        ctx.run_node(
            worker_a,
            node_input='INPUT_A',
            run_id='a',
            use_sub_branch=use_sub_branch,
            raise_on_wait=True,
        ),
        ctx.run_node(
            worker_b,
            node_input='INPUT_B',
            run_id='b',
            use_sub_branch=use_sub_branch,
            raise_on_wait=True,
        ),
    )
    return {'a': res_a, 'b': res_b}

  wf = Workflow(name='parallel_confirm_wf', edges=[(START, fanout)])
  runner = _new_workflow_runner(wf, request.function.__name__)

  turn1 = await runner.run_async(_user_text('workflow message'))
  turn2 = await runner.run_async(
      new_message=_make_confirmation_response(turn1, confirmed=True),
      invocation_id=turn1[0].invocation_id,
  )

  assert any(e.output == {'a': 'done-a', 'b': 'done-b'} for e in turn2)
  assert len(model_a.requests) == 2
  assert len(model_b.requests) == 2
  assert model_a.requests[1].contents[0] == _user_text('INPUT_A')
  assert 'INPUT_B' not in _extract_contents_text(model_a.requests[1].contents)
  assert 'workflow message' not in _extract_contents_text(
      model_a.requests[1].contents
  )
  assert model_b.requests[1].contents[0] == _user_text('INPUT_B')
  assert 'INPUT_A' not in _extract_contents_text(model_b.requests[1].contents)
  assert 'workflow message' not in _extract_contents_text(
      model_b.requests[1].contents
  )
  session_texts = _extract_session_texts(runner.session.events)
  assert 'INPUT_A' not in session_texts
  assert 'INPUT_B' not in session_texts


@pytest.mark.asyncio
async def test_single_turn_node_resume_scopes_input_to_current_invocation(
    request: pytest.FixtureRequest,
) -> None:
  """Resuming in a second invocation inserts before that invocation's events."""
  call_add = types.Part.from_function_call(
      name='_add_numbers', args={'a': 4, 'b': 5}
  )
  model = _testing_utils.MockModel.create(
      responses=['first reply', call_add, 'second reply']
  )
  agent = LlmAgent(
      name='agent',
      model=model,
      tools=[FunctionTool(_add_numbers, require_confirmation=True)],
  )
  inputs = iter(['first node input', 'second node input'])

  def prepare(node_input: Any) -> str:
    del node_input
    return next(inputs)

  wf = Workflow(name='root', edges=[(START, prepare), (prepare, agent)])
  runner = _new_workflow_runner(wf, request.function.__name__)

  await runner.run_async(_user_text('first workflow message'))
  turn2 = await runner.run_async(_user_text('second workflow message'))
  turn3 = await runner.run_async(
      new_message=_make_confirmation_response(turn2, confirmed=True),
      invocation_id=turn2[0].invocation_id,
  )

  assert 'second reply' in _extract_session_texts(turn3)
  assert len(model.requests) == 3
  resumed_contents = model.requests[2].contents
  assert resumed_contents[0] == _user_text('second node input')
  resumed_text = _extract_contents_text(resumed_contents)
  assert 'first reply' not in resumed_text
  assert 'first node input' not in resumed_text
  assert 'second workflow message' not in resumed_text


@pytest.mark.asyncio
async def test_scoped_single_turn_node_include_contents_none_restores_input(
    request: pytest.FixtureRequest,
) -> None:
  """Scoped single_turn nodes with include_contents='none' restore input on resume."""
  gate_fc = types.Part.from_function_call(name='_approval_gate', args={})
  worker_model = _testing_utils.MockModel.create(
      responses=[gate_fc, types.Part.from_text(text='resumed done')]
  )
  worker = LlmAgent(
      name='worker',
      model=worker_model,
      instruction='Worker.',
      mode=AgentMode.SINGLE_TURN,
      include_contents='none',
      tools=[LongRunningFunctionTool(func=_approval_gate)],
  )
  runner = _make_dispatched_runner(
      worker, request.function.__name__, run_id='worker', raise_on_wait=True
  )
  turn1 = await runner.run_async(_user_text('root msg'))
  resume_msg = _make_resume_fr_message(
      _find_function_call_id(turn1, '_approval_gate'), '_approval_gate'
  )
  turn2 = await runner.run_async(
      new_message=resume_msg, invocation_id=turn1[0].invocation_id
  )

  assert any(e.output == 'resumed done' for e in turn2)
  expected_fr = types.Part.from_function_response(
      name='_approval_gate', response={'ok': True}
  )
  assert _testing_utils.simplify_contents(
      worker_model.requests[1].contents
  ) == [
      ('user', 'worker input'),
      ('model', gate_fc),
      ('user', expected_fr),
  ]


@pytest.mark.asyncio
async def test_prepare_llm_agent_input_resume_skips_duplicate_and_rewound(
    request: pytest.FixtureRequest,
) -> None:
  """Resume insertion skips duplicates, ignores rewound events, and aligns timestamp."""
  agent = _make_agent(mode='single_turn')
  ic = await create_parent_invocation_context(request.function.__name__, agent)
  ic.invocation_id = 'inv-2'
  rewound_ev = Event(
      invocation_id='inv-2',
      author='test_agent',
      timestamp=10.0,
      content=types.Content(role='model', parts=[types.Part(text='old')]),
  )
  rewound_ev.node_info.path = 'root@1/test_agent@1'
  rewind_marker = Event(
      invocation_id='inv-rewind',
      author='user',
      timestamp=15.0,
      actions=EventActions(rewind_before_invocation_id='inv-2'),
  )
  active_ev = Event(
      invocation_id='inv-2',
      author='test_agent',
      timestamp=25.0,
      content=types.Content(role='model', parts=[types.Part(text='active')]),
  )
  active_ev.node_info.path = 'root@1/test_agent@1'
  fr_ev = Event(
      invocation_id='inv-2',
      author='user',
      timestamp=30.0,
      content=_make_resume_fr_message('fc-1', '_approval_gate'),
  )
  ic.session.events.extend([rewound_ev, rewind_marker, active_ev, fr_ev])
  ctx = Context(
      invocation_context=ic,
      node_path='root@1/test_agent@1',
      resume_inputs={'fc-1': {'ok': True}},
  )

  inserted = agent_wrapper.prepare_llm_agent_input(agent, ctx, 'restored')

  assert inserted is not None
  assert ic.session.events.index(inserted) == 2
  assert ic.session.events[3] is active_ev
  assert ic.session.events[-1] is fr_ev
  assert inserted.timestamp == 25.0
  assert (
      agent_wrapper.prepare_llm_agent_input(agent, ctx, 'restored again')
      is None
  )


class _RichSchemaInput(BaseModel):
  start: datetime.date
  at: datetime.datetime
  amount: Decimal
  ref: uuid.UUID
  by_day: dict[datetime.date, str]


_RICH_SCHEMA_PAYLOAD: dict[str, Any] = {
    'start': '2026-10-17',
    'at': '2026-10-17T12:34:56',
    'amount': '12.50',
    'ref': '12345678-1234-5678-1234-567812345678',
    'by_day': {'2026-10-17': 'launch'},
}


def _first_user_text(contents: list[types.Content]) -> str:
  for content in contents:
    if content.role != 'user':
      continue
    for part in content.parts or []:
      if part.text:
        return part.text
  raise AssertionError('No user text part found')


@pytest.mark.asyncio
async def test_task_sub_agent_with_rich_input_schema_completes() -> None:
  """Task delegation succeeds when input_schema validates to rich Python types."""
  sub_model = _testing_utils.MockModel.create(
      responses=[
          types.Part.from_function_call(
              name='finish_task', args={'result': 'ok'}
          )
      ]
  )
  root_model = _testing_utils.MockModel.create(
      responses=[
          types.Part.from_function_call(name='sub', args=_RICH_SCHEMA_PAYLOAD),
          'done',
      ]
  )
  sub = LlmAgent(
      name='sub',
      model=sub_model,
      mode=AgentMode.TASK,
      instruction='Sub.',
      description='A helper.',
      input_schema=_RichSchemaInput,
  )
  root = LlmAgent(
      name='root',
      model=root_model,
      instruction='Root.',
      sub_agents=[sub],
  )
  runner = _testing_utils.InMemoryRunner(root)

  events = await runner.run_async('go')

  assert any(
      e.content and any(p.text == 'done' for p in e.content.parts or [])
      for e in events
  )
  assert (
      json.loads(_first_user_text(sub_model.requests[0].contents))
      == _RICH_SCHEMA_PAYLOAD
  )


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', [AgentMode.TASK, AgentMode.SINGLE_TURN])
async def test_workflow_llm_node_with_rich_input_schema_receives_json(
    request: pytest.FixtureRequest,
    mode: AgentMode,
) -> None:
  """Workflow LlmAgent nodes serialize validated rich input types as JSON."""
  response = (
      types.Part.from_function_call(name='finish_task', args={'result': 'ok'})
      if mode == AgentMode.TASK
      else 'done'
  )
  worker_model = _testing_utils.MockModel.create(responses=[response])
  worker = LlmAgent(
      name='worker',
      model=worker_model,
      mode=mode,
      instruction='Worker.',
      input_schema=_RichSchemaInput,
  )
  wf = Workflow(name='wf', edges=[(START, worker)])
  runner = _new_workflow_runner(wf, request.function.__name__)

  await runner.run_async(json.dumps(_RICH_SCHEMA_PAYLOAD))

  assert (
      json.loads(_first_user_text(worker_model.requests[0].contents))
      == _RICH_SCHEMA_PAYLOAD
  )


@pytest.mark.asyncio
async def test_process_llm_agent_output_ignores_thought_only_event():
  agent = _make_agent(mode='single_turn')
  ctx = await _make_context(
      'test_process_llm_agent_output_ignores_thought_only_event', agent
  )
  thought_event = Event(
      author=agent.name,
      content=types.Content(
          role='model',
          parts=[types.Part(text='Planning the answer', thought=True)],
      ),
  )
  answer_event = Event(
      author=agent.name,
      content=types.Content(role='model', parts=[types.Part(text='42')]),
  )

  process_llm_agent_output(agent, ctx, thought_event)
  process_llm_agent_output(agent, ctx, answer_event)

  assert thought_event.output is None
  assert thought_event.node_info.message_as_output is None
  assert answer_event.output == '42'
  assert answer_event.node_info.message_as_output is True


@pytest.mark.asyncio
async def test_process_llm_agent_output_keeps_non_thought_non_text_event():
  agent = _make_agent(mode='single_turn')
  ctx = await _make_context(
      'test_process_llm_agent_output_keeps_non_thought_non_text_event', agent
  )
  blob_event = Event(
      author=agent.name,
      content=types.Content(
          role='model',
          parts=[
              types.Part(
                  inline_data=types.Blob(mime_type='image/png', data=b'png')
              )
          ],
      ),
  )

  process_llm_agent_output(agent, ctx, blob_event)

  assert blob_event.output == ''
  assert blob_event.node_info.message_as_output is True


@pytest.mark.asyncio
async def test_process_llm_agent_output_ignores_empty_and_code_exec_only_events():
  agent = _make_agent(mode='single_turn')
  ctx = await _make_context(
      'test_process_llm_agent_output_ignores_empty_and_code_exec_only_events',
      agent,
  )
  empty_event = Event(
      author=agent.name,
      content=types.Content(role='model', parts=[]),
  )
  code_event = Event(
      author=agent.name,
      content=types.Content(
          role='model',
          parts=[
              types.Part(
                  executable_code=types.ExecutableCode(
                      code='print(1)', language=types.Language.PYTHON
                  )
              )
          ],
      ),
  )
  code_result_event = Event(
      author=agent.name,
      content=types.Content(
          role='model',
          parts=[
              types.Part(
                  code_execution_result=types.CodeExecutionResult(
                      outcome=types.Outcome.OUTCOME_OK, output='1\n'
                  )
              )
          ],
      ),
  )
  answer_event = Event(
      author=agent.name,
      content=types.Content(role='model', parts=[types.Part(text='done')]),
  )

  for ev in (empty_event, code_event, code_result_event, answer_event):
    process_llm_agent_output(agent, ctx, ev)

  for ev in (empty_event, code_event, code_result_event):
    assert ev.output is None
    assert ev.node_info.message_as_output is None
  assert answer_event.output == 'done'
  assert answer_event.node_info.message_as_output is True


@pytest.mark.asyncio
async def test_single_turn_terminal_thought_only_leaves_output_none_and_preserves_error(
    request: pytest.FixtureRequest,
):
  """A terminal thought-only/error turn leaves output None without masking error_code."""
  from google.adk.workflow.utils._rehydration_utils import _reconstruct_node_states

  worker = _make_agent(
      name='worker', mode='single_turn', output_key='worker_answer'
  )

  async def fake_run_async(self, ic):
    yield Event(
        invocation_id=ic.invocation_id,
        author=self.name,
        error_code='MAX_TOKENS',
        content=types.Content(
            role='model',
            parts=[
                types.Part(text='Hit MAX_TOKENS while thinking', thought=True)
            ],
        ),
    )

  captured: list[Any] = []

  @node(name='parent', rerun_on_resume=True)
  async def call_worker(*, ctx: Context, node_input: Any):
    result = await ctx.run_node(worker, node_input=node_input)
    captured.append(result)
    return result

  root = Workflow(name='wf', edges=[(START, call_worker)])
  runner = _new_workflow_runner(root, request.function.__name__)
  with patch.object(LlmAgent, 'run_async', fake_run_async):
    events = await runner.run_async(_testing_utils.get_user_content('go'))

  assert captured == [None]
  assert 'worker_answer' not in runner.session.state
  worker_events = [e for e in events if e.author == 'worker']
  assert len(worker_events) == 1
  assert worker_events[0].output is None
  assert worker_events[0].error_code == 'MAX_TOKENS'
  worker_path = worker_events[0].node_info.path
  reconstructed = _reconstruct_node_states(
      runner.session.events,
      base_path=worker_path,
      invocation_id=worker_events[0].invocation_id,
  )
  assert worker_path in reconstructed
  assert reconstructed[worker_path].error_code == 'MAX_TOKENS'
  assert reconstructed[worker_path].output is None


@pytest.mark.asyncio
async def test_process_llm_agent_output_does_not_mutate_shared_node_info():
  agent = _make_agent(name='worker', mode='single_turn')
  ctx = await _make_context(
      'test_process_llm_agent_output_does_not_mutate_shared_node_info', agent
  )
  base = Event(invocation_id='inv-1', author='worker')
  first = base.model_copy(
      update={
          'partial': False,
          'content': types.Content(
              role='model', parts=[types.Part(text='chunk1')]
          ),
      }
  )
  later_partial = base.model_copy(
      update={
          'partial': True,
          'content': types.Content(
              role='model', parts=[types.Part(text='chunk2')]
          ),
      }
  )
  agent_wrapper.process_llm_agent_output(agent, ctx, first)
  assert first.node_info.message_as_output is True
  assert later_partial.node_info.message_as_output is None


@pytest.mark.asyncio
async def test_process_llm_agent_output_ignores_thought_marked_media():
  agent = _make_agent(name='worker', mode='single_turn', output_key='ans')
  ctx = await _make_context(
      'test_process_llm_agent_output_ignores_thought_marked_media', agent
  )
  thought_img = Event(
      invocation_id='inv-1',
      author='worker',
      content=types.Content(
          role='model',
          parts=[
              types.Part(
                  inline_data=types.Blob(data=b'png', mime_type='image/png'),
                  thought=True,
              )
          ],
      ),
  )
  agent_wrapper.process_llm_agent_output(agent, ctx, thought_img)
  assert thought_img.output is None
  assert 'ans' not in ctx.actions.state_delta


@pytest.mark.asyncio
async def test_single_turn_thought_only_then_final_text_e2e_workflow(
    request: pytest.FixtureRequest,
):
  """Real Workflow/NodeRunner run delivers final text after a thought event."""
  worker = _make_agent(
      name='worker', mode='single_turn', output_key='worker_answer'
  )
  captured: list[Any] = []

  @node(name='parent', rerun_on_resume=True)
  async def call_worker(*, ctx: Context, node_input: Any):
    result = await ctx.run_node(worker, node_input=node_input)
    captured.append(result)
    return result

  async def fake_run_async(self, ic):
    yield Event(
        invocation_id=ic.invocation_id,
        author=self.name,
        content=types.Content(
            role='model',
            parts=[types.Part(text='planning...', thought=True)],
        ),
    )
    yield Event(
        invocation_id=ic.invocation_id,
        author=self.name,
        content=types.Content(
            role='model',
            parts=[types.Part(text='Final answer.')],
        ),
    )

  root = Workflow(name='wf', edges=[(START, call_worker)])
  runner = _new_workflow_runner(root, request.function.__name__)
  with patch.object(LlmAgent, 'run_async', fake_run_async):
    await runner.run_async(_testing_utils.get_user_content('go'))

  assert captured == ['Final answer.']
  assert runner.session.state['worker_answer'] == 'Final answer.'


@pytest.mark.asyncio
async def test_single_turn_thought_before_skip_summarization_preserves_output_key(
    request: pytest.FixtureRequest,
):
  """A pre-tool thought must not overwrite output_key set by skip_summarization."""
  worker = _make_agent(
      name='worker', mode='single_turn', output_key='worker_answer'
  )

  async def fake_run_async(self, ic):
    yield Event(
        invocation_id=ic.invocation_id,
        author=self.name,
        content=types.Content(
            role='model', parts=[types.Part(text='thinking', thought=True)]
        ),
    )
    yield Event(
        invocation_id=ic.invocation_id,
        author=self.name,
        content=types.Content(
            role='model',
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        id='fc-1', name='lookup', args={}
                    )
                )
            ],
        ),
    )
    yield Event(
        invocation_id=ic.invocation_id,
        author=self.name,
        content=types.Content(
            role='user',
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id='fc-1', name='lookup', response={'v': 'from_tool'}
                    )
                )
            ],
        ),
        actions=EventActions(
            skip_summarization=True,
            state_delta={'worker_answer': 'from_tool'},
        ),
    )

  captured: list[Any] = []

  @node(name='parent', rerun_on_resume=True)
  async def call_worker(*, ctx: Context, node_input: Any):
    result = await ctx.run_node(worker, node_input=node_input)
    captured.append(result)
    return result

  root = Workflow(name='wf', edges=[(START, call_worker)])
  runner = _new_workflow_runner(root, request.function.__name__)
  with patch.object(LlmAgent, 'run_async', fake_run_async):
    await runner.run_async(_testing_utils.get_user_content('go'))

  assert captured == [None]
  assert runner.session.state['worker_answer'] == 'from_tool'
