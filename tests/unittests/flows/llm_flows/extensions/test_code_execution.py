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

"""Unit tests for Code Execution logic."""

import ast
import asyncio
import datetime
import threading
from typing import Any
from unittest.mock import AsyncMock
from unittest.mock import MagicMock
from unittest.mock import patch

from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.llm_agent import Agent
from google.adk.agents.run_config import RunConfig
from google.adk.code_executors.base_code_executor import BaseCodeExecutor
from google.adk.code_executors.built_in_code_executor import BuiltInCodeExecutor
from google.adk.code_executors.code_execution_utils import CodeExecutionInput
from google.adk.code_executors.code_execution_utils import CodeExecutionResult
from google.adk.code_executors.code_execution_utils import File
from google.adk.code_executors.code_executor_context import CodeExecutorContext
from google.adk.code_executors.container_code_executor import ContainerCodeExecutor
from google.adk.code_executors.unsafe_local_code_executor import UnsafeLocalCodeExecutor
from google.adk.flows.llm_flows.extensions._code_execution import DATA_FILE_HELPER_LIB
from google.adk.flows.llm_flows.extensions._code_execution import extract_and_replace_inline_files
from google.adk.flows.llm_flows.extensions._code_execution import get_content_as_bytes
from google.adk.flows.llm_flows.extensions._code_execution import get_data_file_preprocessing_code
from google.adk.flows.llm_flows.extensions._code_execution import get_or_set_execution_id
from google.adk.flows.llm_flows.extensions._code_execution import NON_BUILTIN_EXECUTOR_INSTRUCTION
from google.adk.flows.llm_flows.extensions._code_execution import request_processor
from google.adk.flows.llm_flows.extensions._code_execution import response_processor
from google.adk.flows.llm_flows.extensions._planning import response_processor as nl_planning_response_processor
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.planners.plan_re_act_planner import PlanReActPlanner
from google.adk.sessions._session_util import derive_scoped_session_id
from google.adk.sessions.session import Session
from google.adk.tools.long_running_tool import LongRunningFunctionTool
from google.genai import types
import pytest

from .... import testing_utils


class _ExecutionRecord:
  """Captures how the executor ran, for cross-thread inspection in tests."""

  def __init__(self):
    self.thread: Any | None = None
    self.released: bool | None = None


class _RecordingCodeExecutor(BaseCodeExecutor):
  """A code executor that records the thread it runs on.

  `execute_code` blocks on `release` so tests can verify it is offloaded from
  the event loop: it records the running thread, signals `started`, then waits
  for `release` before returning.
  """

  model_config = {'arbitrary_types_allowed': True}

  started: threading.Event
  release: threading.Event
  record: _ExecutionRecord

  def execute_code(
      self,
      invocation_context,
      code_execution_input: CodeExecutionInput,
  ) -> CodeExecutionResult:
    self.record.thread = threading.current_thread()
    self.started.set()
    self.record.released = self.release.wait(timeout=2)
    return CodeExecutionResult(stdout='ok')


@pytest.mark.asyncio
@patch('google.adk.flows.llm_flows.extensions._code_execution.datetime')
async def test_builtin_code_executor_image_artifact_creation(mock_datetime):
  """Test BuiltInCodeExecutor creates artifacts for images in response."""
  mock_now = datetime.datetime(2025, 1, 1, 12, 0, 0)
  mock_datetime.datetime.fromtimestamp.return_value.astimezone.return_value = (
      mock_now
  )
  code_executor = BuiltInCodeExecutor()
  agent = Agent(name='test_agent', code_executor=code_executor)
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent, user_content='test message'
  )
  invocation_context.artifact_service = MagicMock()
  invocation_context.artifact_service.save_artifact = AsyncMock(
      return_value='v1'
  )
  llm_response = LlmResponse(
      content=types.Content(
          parts=[
              types.Part(
                  inline_data=types.Blob(
                      mime_type='image/png',
                      data=b'image1',
                      display_name='image_1.png',
                  )
              ),
              types.Part(text='this is text'),
              types.Part(
                  inline_data=types.Blob(mime_type='image/jpeg', data=b'image2')
              ),
          ]
      )
  )

  events = []
  async for event in response_processor.run_async(
      invocation_context, llm_response
  ):
    events.append(event)

  expected_timestamp = mock_now.strftime('%Y%m%d_%H%M%S')
  expected_filename2 = f'{expected_timestamp}.jpeg'

  assert invocation_context.artifact_service.save_artifact.call_count == 2
  invocation_context.artifact_service.save_artifact.assert_any_call(
      app_name=invocation_context.app_name,
      user_id=invocation_context.user_id,
      session_id=invocation_context.session.id,
      filename='image_1.png',
      artifact=types.Part.from_bytes(data=b'image1', mime_type='image/png'),
  )
  invocation_context.artifact_service.save_artifact.assert_any_call(
      app_name=invocation_context.app_name,
      user_id=invocation_context.user_id,
      session_id=invocation_context.session.id,
      filename=expected_filename2,
      artifact=types.Part.from_bytes(data=b'image2', mime_type='image/jpeg'),
  )

  assert len(events) == 1
  assert events[0].actions.artifact_delta == {
      'image_1.png': 'v1',
      expected_filename2: 'v1',
  }
  assert not events[0].content
  assert llm_response.content is not None
  assert len(llm_response.content.parts) == 3
  assert (
      llm_response.content.parts[0].text == 'Saved as artifact: image_1.png. '
  )
  assert not llm_response.content.parts[0].inline_data
  assert llm_response.content.parts[1].text == 'this is text'
  assert (
      llm_response.content.parts[2].text
      == f'Saved as artifact: {expected_filename2}. '
  )
  assert not llm_response.content.parts[2].inline_data


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'display_name, saved_names',
    [
        (
            None,
            [
                '20250101_120000.png',
                '20250101_120000_1.png',
                '20250101_120000_2.png',
            ],
        ),
        ('chart.png', ['chart.png', 'chart_1.png', 'chart_2.png']),
    ],
)
@patch('google.adk.flows.llm_flows.extensions._code_execution.datetime')
async def test_builtin_code_executor_saves_each_image_of_a_response(
    mock_datetime, display_name, saved_names
):
  """Images of one response that would share a name stay separate artifacts."""
  mock_datetime.datetime.fromtimestamp.return_value.astimezone.return_value = (
      datetime.datetime(2025, 1, 1, 12, 0, 0)
  )
  agent = Agent(name='test_agent', code_executor=BuiltInCodeExecutor())
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent, user_content='plot three charts'
  )
  images = [b'chart one', b'chart two', b'chart three']
  llm_response = LlmResponse(
      content=types.Content(
          parts=[
              types.Part(
                  inline_data=types.Blob(
                      mime_type='image/png',
                      data=data,
                      display_name=display_name,
                  )
              )
              for data in images
          ]
      )
  )

  events = [
      event
      async for event in response_processor.run_async(
          invocation_context, llm_response
      )
  ]

  assert len(events) == 1
  assert events[0].actions.artifact_delta == {name: 0 for name in saved_names}
  assert [part.text for part in llm_response.content.parts] == [
      f'Saved as artifact: {name}. ' for name in saved_names
  ]
  for name, data in zip(saved_names, images):
    artifact = await invocation_context.artifact_service.load_artifact(
        app_name=invocation_context.app_name,
        user_id=invocation_context.user_id,
        session_id=invocation_context.session.id,
        filename=name,
    )
    assert artifact.inline_data.data == data


@pytest.mark.asyncio
async def test_builtin_code_executor_emits_no_event_without_images():
  """Test BuiltInCodeExecutor emits no event when there is no image to save."""
  code_executor = BuiltInCodeExecutor()
  agent = Agent(name='test_agent', code_executor=code_executor)
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent, user_content='test message'
  )
  invocation_context.artifact_service = MagicMock()
  invocation_context.artifact_service.save_artifact = AsyncMock(
      return_value='v1'
  )
  llm_response = LlmResponse(
      content=types.Content(parts=[types.Part(text='The answer is 42.')])
  )

  events = []
  async for event in response_processor.run_async(
      invocation_context, llm_response
  ):
    events.append(event)

  assert events == []
  invocation_context.artifact_service.save_artifact.assert_not_called()
  assert llm_response.content.parts == [types.Part(text='The answer is 42.')]


@pytest.mark.asyncio
@patch('google.adk.flows.llm_flows.extensions._code_execution.logger')
async def test_logs_executed_code(mock_logger):
  """Test that the response processor logs the code it executes."""
  mock_code_executor = MagicMock(spec=BaseCodeExecutor)
  mock_code_executor.code_block_delimiters = [('```python\n', '\n```')]
  mock_code_executor.error_retry_attempts = 2
  mock_code_executor.stateful = False
  mock_code_executor.execute_code.return_value = CodeExecutionResult(
      stdout='hello'
  )

  agent = Agent(name='test_agent', code_executor=mock_code_executor)
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent, user_content='test message'
  )
  invocation_context.artifact_service = MagicMock()
  invocation_context.artifact_service.save_artifact = AsyncMock()

  llm_response = LlmResponse(
      content=types.Content(
          parts=[
              types.Part(text='Here is some code:'),
              types.Part(text='```python\nprint("hello")\n```'),
          ]
      )
  )

  _ = [
      event
      async for event in response_processor.run_async(
          invocation_context, llm_response
      )
  ]

  mock_code_executor.execute_code.assert_called_once()
  mock_logger.debug.assert_called_once_with(
      'Executed code:\n```\n%s\n```', 'print("hello")'
  )


def test_data_file_helper_lib_defines_crop():
  """`explore_df` in the injected helper lib calls `crop`, which must exist."""
  pd = pytest.importorskip('pandas')
  namespace = {}
  exec(DATA_FILE_HELPER_LIB, namespace)  # pylint: disable=exec-used

  crop = namespace['crop']
  assert crop('short') == 'short'
  assert crop('x' * 100, max_chars=10) == 'x' * 7 + '...'
  assert crop('abcdef', max_chars=2) == 'ab'

  # Regression: explore_df raised NameError when crop was undefined.
  namespace['explore_df'](pd.DataFrame({'a': [1, 2], 'b': ['x', 'y']}))


def test_get_data_file_preprocessing_code_injection_reproduction():
  """Test that filenames with injection payloads are safely escaped."""
  bad_filename = "'); print('PWNED')#"
  file = File(name=bad_filename, mime_type='text/csv', content=b'')
  code = get_data_file_preprocessing_code(file)

  tree = ast.parse(code)
  for node in ast.walk(tree):
    if isinstance(node, ast.Call):
      if isinstance(node.func, ast.Name) and node.func.id == 'print':
        if (
            len(node.args) == 1
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == 'PWNED'
        ):
          pytest.fail(
              "Vulnerability reproduction: print('PWNED') was parsed as"
              ' executable code!'
          )

  # Check that read_csv was called with bad_filename as a safe string literal.
  read_csv_arg = None
  for node in ast.walk(tree):
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == 'read_csv'
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == 'pd'
    ):
      assert len(node.args) == 1
      assert isinstance(node.args[0], ast.Constant)
      read_csv_arg = node.args[0].value
      break

  assert read_csv_arg == bad_filename


def test_inline_file_preprocessing_only_mutates_user_content():
  """Model output media must not be converted into user data-file prompts."""
  model_part = types.Part(
      inline_data=types.Blob(mime_type='text/csv', data=b'model output')
  )
  user_part = types.Part(
      inline_data=types.Blob(mime_type='text/csv', data=b'user input')
  )
  request = LlmRequest(
      contents=[
          types.Content(role='model', parts=[model_part]),
          types.Content(role='user', parts=[user_part]),
      ]
  )

  files = extract_and_replace_inline_files(CodeExecutorContext({}), request)

  assert request.contents[0].parts[0] is model_part
  assert (
      request.contents[1].parts[0].text == '\nAvailable file: `data_2_1.csv`\n'
  )
  assert [file.name for file in files] == ['data_2_1.csv']


@pytest.mark.asyncio
async def test_post_processor_does_not_block_event_loop():
  """Response processor offloads blocking execute_code off the event loop."""
  started = threading.Event()
  release = threading.Event()
  record = _ExecutionRecord()
  loop_ran = False
  code_executor = _RecordingCodeExecutor(
      started=started, release=release, record=record
  )
  agent = Agent(name='test_agent', code_executor=code_executor)
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent, user_content='test message'
  )
  invocation_context.artifact_service = MagicMock()
  invocation_context.artifact_service.save_artifact = AsyncMock()

  llm_response = LlmResponse(
      content=types.Content(
          parts=[types.Part(text='```python\nprint("hello")\n```')]
      )
  )

  async def _release_when_started():
    nonlocal loop_ran
    while not started.is_set():
      await asyncio.sleep(0.001)
    loop_ran = True
    release.set()

  releaser = asyncio.create_task(_release_when_started())
  _ = [
      event
      async for event in response_processor.run_async(
          invocation_context, llm_response
      )
  ]
  await releaser

  assert record.thread is not threading.main_thread()
  assert record.released is True
  assert loop_ran is True


@pytest.mark.asyncio
async def test_pre_processor_runs_execute_code_off_the_loop():
  """Request processor offloads blocking execute_code off the event loop."""
  started = threading.Event()
  release = threading.Event()
  release.set()
  record = _ExecutionRecord()
  code_executor = _RecordingCodeExecutor(
      started=started,
      release=release,
      record=record,
      optimize_data_file=True,
  )
  agent = Agent(name='test_agent', code_executor=code_executor)
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent, user_content='test message'
  )

  llm_request = LlmRequest(
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part(
                      inline_data=types.Blob(
                          mime_type='text/csv',
                          data=b'col1,col2\n1,2\n',
                      )
                  )
              ],
          )
      ]
  )

  _ = [
      event
      async for event in request_processor.run_async(
          invocation_context, llm_request
      )
  ]

  assert record.thread is not threading.main_thread()


def _stub_code_executor() -> MagicMock:
  """Returns an executor that reports a successful run of whatever it gets."""
  executor = MagicMock(spec=BaseCodeExecutor)
  executor.code_block_delimiters = [('```python\n', '\n```')]
  executor.error_retry_attempts = 2
  executor.stateful = False
  executor.execute_code.return_value = CodeExecutionResult(stdout='ok')
  return executor


async def _run_post_processor(code_executor, llm_response, planner=None):
  """Runs the planning and code-execution response processors, in flow order."""
  agent = Agent(name='test_agent', code_executor=code_executor, planner=planner)
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent, user_content='test message'
  )
  invocation_context.artifact_service = MagicMock()
  invocation_context.artifact_service.save_artifact = AsyncMock()

  async for _ in nl_planning_response_processor.run_async(
      invocation_context, llm_response
  ):
    pass
  return [
      event
      async for event in response_processor.run_async(
          invocation_context, llm_response
      )
  ]


@pytest.mark.asyncio
async def test_code_in_a_thought_part_is_not_executed():
  """The model's private reasoning is not a request to run code."""
  code_executor = _stub_code_executor()
  llm_response = LlmResponse(
      content=types.Content(
          parts=[
              types.Part(
                  text='```python\nprint("from the reasoning")\n```',
                  thought=True,
              ),
              types.Part(text='The answer is 720.'),
          ]
      )
  )

  events = await _run_post_processor(code_executor, llm_response)

  code_executor.execute_code.assert_not_called()
  assert not events
  assert llm_response.content is not None
  assert llm_response.content.parts[1].text == 'The answer is 720.'


@pytest.mark.asyncio
async def test_code_outside_a_thought_part_still_executes():
  """A thought alongside the answer must not suppress the answer's code."""
  code_executor = _stub_code_executor()
  llm_response = LlmResponse(
      content=types.Content(
          parts=[
              types.Part(
                  text='```python\nprint("from the reasoning")\n```',
                  thought=True,
              ),
              types.Part(text='```python\nprint("from the answer")\n```'),
          ]
      )
  )

  await _run_post_processor(code_executor, llm_response)

  code_executor.execute_code.assert_called_once()
  executed = code_executor.execute_code.call_args.args[1]
  assert executed.code == 'print("from the answer")'


@pytest.mark.asyncio
async def test_thought_parts_stay_on_the_emitted_event():
  """The model expects the signature on its own reasoning back verbatim."""
  code_executor = _stub_code_executor()
  llm_response = LlmResponse(
      content=types.Content(
          parts=[
              types.Part(
                  text='first I should compute it',
                  thought=True,
                  thought_signature=b'opaque',
              ),
              types.Part(text='```python\nprint("from the answer")\n```'),
          ]
      )
  )

  events = await _run_post_processor(code_executor, llm_response)

  emitted_parts = events[0].content.parts
  assert emitted_parts[0].thought
  assert emitted_parts[0].thought_signature == b'opaque'
  assert emitted_parts[-1].executable_code.code == 'print("from the answer")'


@pytest.mark.asyncio
async def test_planner_marked_action_text_still_executes():
  """A planner marks its own code-bearing action text as a thought."""
  code_executor = _stub_code_executor()
  llm_response = LlmResponse(
      content=types.Content(
          parts=[
              types.Part(
                  text='/*ACTION*/```python\nprint("from the plan")\n```'
              )
          ]
      )
  )

  await _run_post_processor(
      code_executor, llm_response, planner=PlanReActPlanner()
  )

  code_executor.execute_code.assert_called_once()
  executed = code_executor.execute_code.call_args.args[1]
  assert executed.code == 'print("from the plan")'


@pytest.mark.asyncio
async def test_signed_thought_is_not_executed_under_a_planner():
  """A planner cannot sign a thought, so a signed one is the model's own."""
  code_executor = _stub_code_executor()
  llm_response = LlmResponse(
      content=types.Content(
          parts=[
              types.Part(
                  text='```python\nprint("from the reasoning")\n```',
                  thought=True,
                  thought_signature=b'opaque',
              ),
              types.Part(
                  text='/*ACTION*/```python\nprint("from the plan")\n```'
              ),
          ]
      )
  )

  events = await _run_post_processor(
      code_executor, llm_response, planner=PlanReActPlanner()
  )

  executed = code_executor.execute_code.call_args.args[1]
  assert executed.code == 'print("from the plan")'
  emitted_parts = events[0].content.parts
  assert emitted_parts[0].thought_signature == b'opaque'
  assert emitted_parts[0].text == '```python\nprint("from the reasoning")\n```'


async def _run_without_artifact_service(code_executor):
  """Runs the code-execution response processor with no artifact service."""
  agent = Agent(name='test_agent', code_executor=code_executor)
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent, user_content='test message'
  )
  invocation_context.artifact_service = None
  llm_response = LlmResponse(
      content=types.Content(parts=[types.Part(text='```python\nprint(1)\n```')])
  )
  return [
      event
      async for event in response_processor.run_async(
          invocation_context, llm_response
      )
  ]


@pytest.mark.asyncio
async def test_code_runs_without_artifact_service_when_no_files_are_written():
  """The artifact service is only needed to save output files."""
  code_executor = _stub_code_executor()

  events = await _run_without_artifact_service(code_executor)

  code_executor.execute_code.assert_called_once()
  result = events[-1].content.parts[0].code_execution_result
  assert result.output == 'Code execution result:\nok\n'
  assert not events[-1].actions.artifact_delta


@pytest.mark.asyncio
async def test_output_files_still_require_an_artifact_service():
  """Output files cannot be saved without an artifact service."""
  code_executor = _stub_code_executor()
  code_executor.execute_code.return_value = CodeExecutionResult(
      output_files=[File(name='out.txt', content=b'hi')]
  )

  with pytest.raises(ValueError, match='Artifact service is not initialized'):
    await _run_without_artifact_service(code_executor)


def test_get_content_as_bytes_returns_bytes_unchanged():
  """Binary output files are already bytes and must not be decoded again."""
  # PNG magic: valid bytes, but not decodable as base64.
  raw = b'\x89PNG\r\n\x1a\n'

  assert get_content_as_bytes(raw) is raw


def test_get_content_as_bytes_base64_decodes_str():
  """Text output files arrive base64-encoded and are decoded to raw bytes."""
  assert get_content_as_bytes('aGVsbG8gd29ybGQ=') == b'hello world'


# ---------------------------------------------------------------------------
# Pre-processor: instruction injection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_pre_processor_injects_instruction_for_non_builtin_executor():
  mock_executor = MagicMock(spec=BaseCodeExecutor)
  mock_executor.optimize_data_file = True
  mock_executor.code_block_delimiters = [('```tool_code\n', '\n```')]
  mock_executor.error_retry_attempts = 2

  agent = Agent(name='test_agent', code_executor=mock_executor)
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent, user_content='run some code'
  )
  llm_request = LlmRequest()

  _ = [
      event
      async for event in request_processor.run_async(
          invocation_context, llm_request
      )
  ]

  assert llm_request.config.system_instruction is not None
  expected_instruction = NON_BUILTIN_EXECUTOR_INSTRUCTION.format(
      code_fence_start='```tool_code\n',
      code_fence_end='\n```',
  )
  assert expected_instruction in str(llm_request.config.system_instruction)


@pytest.mark.asyncio
async def test_pre_processor_injects_custom_delimiter_instruction():
  mock_executor = MagicMock(spec=BaseCodeExecutor)
  mock_executor.optimize_data_file = True
  mock_executor.code_block_delimiters = [('```python\n', '\n```')]
  mock_executor.error_retry_attempts = 2

  agent = Agent(name='test_agent', code_executor=mock_executor)
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent, user_content='run some code'
  )
  llm_request = LlmRequest()

  _ = [
      event
      async for event in request_processor.run_async(
          invocation_context, llm_request
      )
  ]

  assert llm_request.config.system_instruction is not None
  expected_instruction = NON_BUILTIN_EXECUTOR_INSTRUCTION.format(
      code_fence_start='```python\n',
      code_fence_end='\n```',
  )
  assert expected_instruction in str(llm_request.config.system_instruction)


@pytest.mark.asyncio
async def test_pre_processor_does_not_inject_instruction_when_optimize_data_file_false():
  mock_executor = MagicMock(spec=BaseCodeExecutor)
  mock_executor.optimize_data_file = False

  agent = Agent(name='test_agent', code_executor=mock_executor)
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent, user_content='run some code'
  )
  llm_request = LlmRequest()

  _ = [
      event
      async for event in request_processor.run_async(
          invocation_context, llm_request
      )
  ]

  system_instruction = str(llm_request.config.system_instruction or '')
  assert 'CRITICAL: Code execution format' not in system_instruction


@pytest.mark.asyncio
async def test_pre_processor_does_not_inject_instruction_for_builtin_executor():
  code_executor = BuiltInCodeExecutor()
  agent = Agent(name='test_agent', code_executor=code_executor)
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent, user_content='run some code'
  )
  llm_request = LlmRequest(model='gemini-2.0-flash')

  _ = [
      event
      async for event in request_processor.run_async(
          invocation_context, llm_request
      )
  ]

  system_instruction = str(llm_request.config.system_instruction or '')
  assert 'CRITICAL: Code execution format' not in system_instruction


@pytest.mark.asyncio
async def test_support_cfc_resolves_builtin_code_executor_without_mutating_agent():
  from google.adk.agents.run_config import RunConfig

  agent = Agent(name='test_agent', code_executor=None)
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent,
      user_content='run some code',
      run_config=RunConfig(support_cfc=True),
  )
  invocation_context.artifact_service = MagicMock()
  invocation_context.artifact_service.save_artifact = AsyncMock(return_value=1)

  llm_request = LlmRequest(model='gemini-2.0-flash')
  _ = [
      event
      async for event in request_processor.run_async(
          invocation_context, llm_request
      )
  ]
  assert agent.code_executor is None
  assert any(
      tool.code_execution is not None for tool in llm_request.config.tools or []
  )

  llm_response = LlmResponse(
      content=types.Content(
          parts=[
              types.Part(
                  inline_data=types.Blob(
                      data=b'png_bytes',
                      mime_type='image/png',
                      display_name='cfc_plot.png',
                  )
              )
          ]
      )
  )
  events = [
      event
      async for event in response_processor.run_async(
          invocation_context, llm_response
      )
  ]
  assert agent.code_executor is None
  assert len(events) == 1
  assert events[0].actions.artifact_delta == {'cfc_plot.png': 1}

  # Verify sub-agents (parent_agent is not None) do not inherit BuiltInCodeExecutor
  sub_agent = Agent(name='sub_agent', code_executor=None)
  root_agent = Agent(name='root_agent', sub_agents=[sub_agent])
  del root_agent
  sub_ctx = await testing_utils.create_invocation_context(
      agent=sub_agent,
      user_content='run sub code',
      run_config=RunConfig(support_cfc=True),
  )
  sub_request = LlmRequest(model='gemini-2.0-flash')
  _ = [
      event async for event in request_processor.run_async(sub_ctx, sub_request)
  ]
  assert not any(
      tool.code_execution is not None for tool in sub_request.config.tools or []
  )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'executor_type',
    [None, UnsafeLocalCodeExecutor, BuiltInCodeExecutor],
    ids=['no-executor', 'custom-executor', 'explicit-builtin'],
)
async def test_cfc_code_execution_is_scoped_to_invocation(executor_type):
  """Reusing an agent preserves each invocation's code-execution capability."""
  code_executor = executor_type() if executor_type else None
  agent = Agent(
      name='test_agent',
      model='gemini-2.0-flash',
      code_executor=code_executor,
  )

  requests = []
  executors_after_run = []
  for support_cfc in [True, False]:
    invocation_context = await testing_utils.create_invocation_context(
        agent=agent,
        run_config=RunConfig(support_cfc=support_cfc),
    )

    llm_request = LlmRequest(model=agent.model)
    async for _ in request_processor.run_async(invocation_context, llm_request):
      pass
    requests.append(llm_request)
    executors_after_run.append(agent.code_executor)

  assert len(requests) == 2
  assert [
      any(
          tool.code_execution is not None for tool in request.config.tools or []
      )
      for request in requests
  ] == [True, isinstance(code_executor, BuiltInCodeExecutor)]
  assert all(executor is code_executor for executor in executors_after_run)


@pytest.mark.asyncio
async def test_append_new_message_to_session_stamps_isolation_scope_and_honors_session():
  from google.adk.events.event import Event
  from google.adk.events.event_actions import EventActions
  from google.adk.runners import InMemoryRunner

  agent = Agent(name='test_agent')
  runner = InMemoryRunner(agent=agent, app_name='test_app')
  target_session = await runner.session_service.create_session(
      app_name='test_app', user_id='user_1'
  )
  # Seed a paused task event with isolation_scope so _find_active_task_scope finds it
  paused_event = Event(
      invocation_id='inv_1',
      author='sub_agent',
      isolation_scope='task_scope_1',
  )
  await runner.session_service.append_event(
      session=target_session, event=paused_event
  )

  ic = await testing_utils.create_invocation_context(
      agent=agent, user_content='hello'
  )
  await runner._append_new_message_to_session(
      session=target_session,
      new_message=types.Content(role='user', parts=[types.Part(text='resume')]),
      invocation_context=ic,
  )

  assert len(target_session.events) == 2
  assert target_session.events[-1].isolation_scope == 'task_scope_1'


async def _create_stateful_context(
    *,
    app_name: str = 'test_app',
    user_id: str = 'alice',
    session_id: str = 'shared-session',
    state: dict[str, Any] | None = None,
    stateful: bool = True,
    optimize_data_file: bool = False,
) -> tuple[InvocationContext, MagicMock]:
  """Builds an invocation context with a stubbed code executor and session."""
  code_executor = _stub_code_executor()
  code_executor.stateful = stateful
  code_executor.optimize_data_file = optimize_data_file
  code_executor.execution_result_delimiters = ('```tool_output\n', '\n```')
  agent = Agent(name='test_agent', code_executor=code_executor)
  invocation_context = await testing_utils.create_invocation_context(
      agent=agent, user_content='run code'
  )
  invocation_context.session = Session(
      id=session_id,
      app_name=app_name,
      user_id=user_id,
      state=state or {},
  )
  return invocation_context, code_executor


@pytest.mark.asyncio
async def test_get_or_set_execution_id_returns_none_when_stateless() -> None:
  """Stateless executors receive no execution ID."""
  ctx, _ = await _create_stateful_context(stateful=False)
  code_ctx = CodeExecutorContext(ctx.session.state)

  assert get_or_set_execution_id(ctx, code_ctx) is None
  assert code_ctx.get_execution_id() is None


@pytest.mark.asyncio
async def test_get_or_set_execution_id_ignores_session_state_value() -> None:
  """Pre-populated execution_session_id in session state is ignored."""
  ctx, _ = await _create_stateful_context(
      app_name='app',
      user_id='bob',
      session_id='session-1',
      state={'_code_execution_context': {'execution_session_id': 'other-id'}},
  )
  code_ctx = CodeExecutorContext(ctx.session.state)

  execution_id = get_or_set_execution_id(ctx, code_ctx)

  assert execution_id == derive_scoped_session_id('app', 'bob', 'session-1')
  assert execution_id != 'other-id'
  assert execution_id != 'session-1'
  assert code_ctx.get_execution_id() == execution_id


@pytest.mark.asyncio
async def test_stateful_processors_pass_derived_execution_id() -> None:
  """Pre- and post-processors pass and record the derived execution ID."""

  def make_csv_request() -> LlmRequest:
    return LlmRequest(
        contents=[
            types.Content(
                role='user',
                parts=[
                    types.Part(
                        inline_data=types.Blob(
                            mime_type='text/csv',
                            data=b'a,b\n1,2\n',
                        )
                    )
                ],
            )
        ]
    )

  def make_code_response() -> LlmResponse:
    return LlmResponse(
        content=types.Content(
            parts=[types.Part(text='```python\nprint(1)\n```')]
        )
    )

  alice_ctx, alice_exec = await _create_stateful_context(
      app_name='app',
      user_id='alice',
      session_id='shared-session',
      optimize_data_file=True,
  )
  alice_pre_events = [
      event
      async for event in request_processor.run_async(
          alice_ctx, make_csv_request()
      )
  ]
  alice_post_events = [
      event
      async for event in response_processor.run_async(
          alice_ctx, make_code_response()
      )
  ]
  alice_pre_id = alice_exec.execute_code.call_args_list[0].args[1].execution_id
  alice_post_id = alice_exec.execute_code.call_args_list[1].args[1].execution_id

  bob_ctx, bob_exec = await _create_stateful_context(
      app_name='app',
      user_id='bob',
      session_id='shared-session',
      state={'_code_execution_context': {'execution_session_id': alice_pre_id}},
      optimize_data_file=True,
  )
  bob_pre_events = [
      event
      async for event in request_processor.run_async(
          bob_ctx, make_csv_request()
      )
  ]
  bob_post_events = [
      event
      async for event in response_processor.run_async(
          bob_ctx, make_code_response()
      )
  ]
  bob_pre_id = bob_exec.execute_code.call_args_list[0].args[1].execution_id
  bob_post_id = bob_exec.execute_code.call_args_list[1].args[1].execution_id

  assert alice_pre_id == alice_post_id
  assert bob_pre_id == bob_post_id
  assert alice_pre_id != bob_pre_id
  assert (
      bob_pre_events[-1].actions.state_delta['_code_execution_context'][
          'execution_session_id'
      ]
      == bob_pre_id
  )
  assert (
      bob_post_events[-1].actions.state_delta['_code_execution_context'][
          'execution_session_id'
      ]
      == bob_post_id
  )
  assert (
      alice_pre_events[-1].actions.state_delta['_code_execution_context'][
          'execution_session_id'
      ]
      == alice_pre_id
  )
  assert (
      alice_post_events[-1].actions.state_delta['_code_execution_context'][
          'execution_session_id'
      ]
      == alice_post_id
  )


@pytest.mark.asyncio
@patch('google.adk.code_executors.container_code_executor.docker')
async def test_silent_container_failure_counts_toward_retry_limit(mock_docker):
  """A silent container failure retains prior errors and consumes a retry."""
  container = mock_docker.from_env.return_value.containers.run.return_value
  container.exec_run.return_value = MagicMock(exit_code=0, output=(b'', b''))
  container.get_archive.return_value = ([b''], {})
  with ContainerCodeExecutor(image='test-image') as executor:
    agent = Agent(name='test_agent', code_executor=executor)
    invocation_context = await testing_utils.create_invocation_context(
        agent=agent, user_content='run some code'
    )
    context = CodeExecutorContext(invocation_context.session.state)
    context.increment_error_count(invocation_context.invocation_id)
    container.exec_run.side_effect = lambda cmd, **kwargs: MagicMock(
        exit_code=7 if cmd[0] == 'python3' else 0, output=(b'', b'')
    )
    response = LlmResponse(
        content=types.Content(
            parts=[types.Part(text='```tool_code\nimport os; os._exit(7)\n```')]
        )
    )

    events = [
        event
        async for event in response_processor.run_async(
            invocation_context, response
        )
    ]

  assert context.get_error_count(invocation_context.invocation_id) == 2
  result = events[-1].content.parts[0].code_execution_result
  assert result.outcome == types.Outcome.OUTCOME_FAILED
  assert 'status 7' in result.output


class _FixedOutputCodeExecutor(BaseCodeExecutor):
  """A code executor that returns the same output for any code."""

  def execute_code(
      self,
      invocation_context: InvocationContext,
      code_execution_input: CodeExecutionInput,
  ) -> CodeExecutionResult:
    return CodeExecutionResult(stdout='42')


def _usage(total: int) -> types.GenerateContentResponseUsageMetadata:
  return types.GenerateContentResponseUsageMetadata(total_token_count=total)


def _code_response(**fields: Any) -> LlmResponse:
  text = 'Computing.\n```python\nprint(6 * 7)\n```'
  return LlmResponse(
      content=testing_utils.ModelContent([types.Part(text=text)]),
      usage_metadata=_usage(120),
      **fields,
  )


def _answer_response() -> LlmResponse:
  return LlmResponse(
      content=testing_utils.ModelContent([types.Part(text='It is 42.')]),
      usage_metadata=_usage(155),
  )


@pytest.mark.asyncio
async def test_code_turn_keeps_model_metadata_and_callback_state():
  """The event with the code carries what any other model event carries."""

  def after_model(callback_context, llm_response):
    calls = callback_context.state.get('calls', 0) + 1
    callback_context.state['calls'] = calls
    callback_context.state[f'tokens_{calls}'] = (
        llm_response.usage_metadata.total_token_count
    )

  agent = Agent(
      name='test_agent',
      model=testing_utils.MockModel.create([
          _code_response(
              model_version='mock-1',
              finish_reason=types.FinishReason.STOP,
              interaction_id='interaction-1',
          ),
          _answer_response(),
      ]),
      code_executor=_FixedOutputCodeExecutor(),
      after_model_callback=after_model,
  )
  runner = testing_utils.InMemoryRunner(agent)

  await runner.run_async('What is 6 * 7?')

  # Read back from the session service, which only stores what events carry.
  _, code_event, result_event, answer_event = runner.session.events
  assert [bool(p.executable_code) for p in code_event.content.parts] == [
      False,
      True,
  ]
  assert code_event.author == 'test_agent'
  assert code_event.usage_metadata.total_token_count == 120
  assert code_event.model_version == 'mock-1'
  assert code_event.finish_reason == types.FinishReason.STOP
  assert code_event.interaction_id == 'interaction-1'
  assert code_event.actions.state_delta == {'calls': 1, 'tokens_1': 120}
  assert result_event.content.parts[0].code_execution_result
  assert result_event.usage_metadata is None
  assert answer_event.usage_metadata.total_token_count == 155
  assert len({e.id for e in (code_event, result_event, answer_event)}) == 3
  state = runner.session.state
  assert (state['calls'], state['tokens_1'], state['tokens_2']) == (2, 120, 155)


@pytest.mark.asyncio
async def test_signed_thought_code_turn_keeps_usage_metadata():
  """Splitting thoughts off the response does not lose its metadata."""
  response = _code_response()
  response.content.parts.insert(
      0, types.Part(text='Hmm.', thought=True, thought_signature=b'sig')
  )
  agent = Agent(
      name='test_agent',
      model=testing_utils.MockModel.create([response, _answer_response()]),
      code_executor=_FixedOutputCodeExecutor(),
  )
  runner = testing_utils.InMemoryRunner(agent)

  events = await runner.run_async('What is 6 * 7?')

  assert events[0].content.parts[0].thought_signature == b'sig'
  assert events[0].content.parts[-1].executable_code
  assert events[0].usage_metadata.total_token_count == 120


@pytest.mark.asyncio
async def test_grounded_code_turn_still_reaches_the_answer():
  """Grounding metadata on a code turn does not end the run after the code."""
  grounding = types.GroundingMetadata(web_search_queries=['6 * 7'])
  agent = Agent(
      name='test_agent',
      model=testing_utils.MockModel.create([
          _code_response(grounding_metadata=grounding),
          _answer_response(),
      ]),
      code_executor=_FixedOutputCodeExecutor(),
  )
  runner = testing_utils.InMemoryRunner(agent)

  code_event, _, answer_event = await runner.run_async('What is 6 * 7?')

  assert code_event.grounding_metadata == grounding
  assert answer_event.content.parts[0].text == 'It is 42.'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'fields', [{'error_code': 'MAX_TOKENS'}, {'interrupted': True}]
)
async def test_failed_code_turn_reports_usage_once(fields):
  """A failed or interrupted response still gets one event of its own."""
  agent = Agent(
      name='test_agent',
      model=testing_utils.MockModel.create([_code_response(**fields)]),
      code_executor=_FixedOutputCodeExecutor(),
  )
  runner = testing_utils.InMemoryRunner(agent)

  code_event, _, last_event = await runner.run_async('What is 6 * 7?')

  assert code_event.usage_metadata is None
  for name, value in fields.items():
    assert getattr(last_event, name) == value
  assert last_event.usage_metadata.total_token_count == 120


@pytest.mark.asyncio
async def test_code_turn_does_not_wait_for_a_long_running_call():
  """A long-running call next to the code is not run, so it isn't pending."""
  calls = []

  def ask_human() -> None:
    calls.append('ask_human')

  response = LlmResponse(
      content=testing_utils.ModelContent([
          types.Part.from_function_call(name='ask_human', args={}),
          types.Part.from_executable_code(
              code='print(6 * 7)', language=types.Language.PYTHON
          ),
      ]),
      usage_metadata=_usage(120),
  )
  agent = Agent(
      name='test_agent',
      model=testing_utils.MockModel.create([response, _answer_response()]),
      tools=[LongRunningFunctionTool(ask_human)],
      code_executor=_FixedOutputCodeExecutor(),
  )
  runner = testing_utils.InMemoryRunner(agent)

  events = await runner.run_async('What is 6 * 7?')

  assert not calls
  assert events[0].usage_metadata.total_token_count == 120
  assert not events[0].long_running_tool_ids
  assert not events[0].is_final_response()
  assert events[-1].content.parts[0].text == 'It is 42.'
