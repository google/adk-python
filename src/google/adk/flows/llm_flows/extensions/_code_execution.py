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

"""Handles Code Execution related logic."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Container
import copy
import dataclasses
import datetime
import logging
import os
import re
from typing import AsyncGenerator
from typing import cast
from typing import TYPE_CHECKING

from google.adk.platform import time as platform_time
from google.genai import types
from typing_extensions import override

from ....agents.invocation_context import InvocationContext
from ....code_executors.base_code_executor import BaseCodeExecutor
from ....code_executors.built_in_code_executor import BuiltInCodeExecutor
from ....code_executors.code_execution_utils import CodeExecutionInput
from ....code_executors.code_execution_utils import CodeExecutionResult
from ....code_executors.code_execution_utils import CodeExecutionUtils
from ....code_executors.code_execution_utils import File
from ....code_executors.code_executor_context import CodeExecutorContext
from ....events.event import Event
from ....events.event_actions import EventActions
from ....models.llm_response import LlmResponse
from ....sessions._session_util import derive_scoped_session_id
from ....utils.context_utils import Aclosing
from .._base_llm_processor import BaseLlmRequestProcessor
from .._base_llm_processor import BaseLlmResponseProcessor
from ..core._utils import as_llm_agent
from ._planning import response_rewriting_planner

if TYPE_CHECKING:
  from ....models.llm_request import LlmRequest

logger = logging.getLogger('google_adk.' + __name__)


@dataclasses.dataclass
class DataFileUtil:
  """A structure that contains a data file name and its content."""

  extension: str
  """The file extension (e.g., ".csv")."""

  loader_code_template: str
  """The code template to load the data file."""


DATA_FILE_UTIL_MAP = {
    'text/csv': DataFileUtil(
        extension='.csv',
        # Note: The template does not quote {filename} because repr() in
        # get_data_file_preprocessing_code supplies quotes and escaping.
        loader_code_template='pd.read_csv({filename})',
    ),
}

NON_BUILTIN_EXECUTOR_INSTRUCTION = """\
# CRITICAL: Code execution format

You have access to an external Python sandbox managed by the host
application. To run Python code, output it inside a fenced markdown
block exactly like this:

{code_fence_start}print("hello")
{code_fence_end}

DO NOT emit native executable_code parts.
DO NOT attempt to call a code_execution tool — no such tool is
registered for this request and the API will reject the response with
UNEXPECTED_TOOL_CALL or MALFORMED_FUNCTION_CALL.

Always wrap Python code in the markdown fence shown above.
"""


DATA_FILE_HELPER_LIB = '''
import pandas as pd

def crop(s: str, max_chars: int = 64) -> str:
  """Crops a string to max_chars characters."""
  if len(s) <= max_chars:
    return s
  if max_chars >= 3:
    return s[:max_chars - 3] + '...'
  return s[:max_chars]

def explore_df(df: pd.DataFrame) -> None:
  """Prints some information about a pandas DataFrame."""

  with pd.option_context(
      'display.max_columns', None, 'display.expand_frame_repr', False
  ):
    # Print the column names to never encounter KeyError when selecting one.
    df_dtypes = df.dtypes

    # Obtain information about data types and missing values.
    df_nulls = (len(df) - df.isnull().sum()).apply(
        lambda x: f'{x} / {df.shape[0]} non-null'
    )

    # Explore unique total values in columns using `.unique()`.
    df_unique_count = df.apply(lambda x: len(x.unique()))

    # Explore unique values in columns using `.unique()`.
    df_unique = df.apply(lambda x: crop(str(list(x.unique()))))

    df_info = pd.concat(
        (
            df_dtypes.rename('Dtype'),
            df_nulls.rename('Non-Null Count'),
            df_unique_count.rename('Unique Values Count'),
            df_unique.rename('Unique Values'),
        ),
        axis=1,
    )
    df_info.index.name = 'Columns'
    print(f"""Total rows: {df.shape[0]}
Total columns: {df.shape[1]}

{df_info}""")
'''


def _resolve_code_executor(
    invocation_context: InvocationContext, agent: object
) -> BaseCodeExecutor | None:
  """Resolves the active code executor for an invocation without mutating the agent."""
  if not hasattr(agent, 'code_executor'):
    return None
  code_executor = getattr(agent, 'code_executor', None)
  if (
      invocation_context.run_config
      and invocation_context.run_config.support_cfc
      and getattr(agent, 'parent_agent', None) is None
      and not isinstance(code_executor, BuiltInCodeExecutor)
  ):
    return BuiltInCodeExecutor()
  return code_executor


class _CodeExecutionRequestProcessor(BaseLlmRequestProcessor):  # type: ignore[misc]
  """Processes code execution requests."""

  name = 'code_execution'

  @override
  async def run_async(
      self, invocation_context: InvocationContext, llm_request: LlmRequest
  ) -> AsyncGenerator[Event, None]:
    agent = as_llm_agent(invocation_context)
    code_executor = _resolve_code_executor(invocation_context, agent)
    if not code_executor:
      return

    async with Aclosing(
        run_pre_processor(invocation_context, llm_request)
    ) as agen:
      async for event in agen:
        yield event

    # Convert the code execution parts to text parts.
    if not isinstance(code_executor, BaseCodeExecutor):
      return
    for content in llm_request.contents:
      CodeExecutionUtils.convert_code_execution_parts(
          content,
          code_executor.code_block_delimiters[0]
          if code_executor.code_block_delimiters
          else ('', ''),
          code_executor.execution_result_delimiters,
      )


request_processor = _CodeExecutionRequestProcessor()


class _CodeExecutionResponseProcessor(BaseLlmResponseProcessor):  # type: ignore[misc]
  """Processes code execution responses."""

  name = 'code_execution'

  @override
  async def run_async(
      self, invocation_context: InvocationContext, llm_response: LlmResponse
  ) -> AsyncGenerator[Event, None]:
    # Skip if the response is partial (streaming).
    if llm_response.partial:
      return

    async with Aclosing(
        run_post_processor(invocation_context, llm_response)
    ) as agen:
      async for event in agen:
        yield event


response_processor = _CodeExecutionResponseProcessor()


async def run_pre_processor(
    invocation_context: InvocationContext,
    llm_request: LlmRequest,
) -> AsyncGenerator[Event, None]:
  """Pre-process the user message by adding the user message to the Colab notebook."""
  agent = as_llm_agent(invocation_context)
  code_executor = _resolve_code_executor(invocation_context, agent)

  if not code_executor or not isinstance(code_executor, BaseCodeExecutor):
    return

  if isinstance(code_executor, BuiltInCodeExecutor):
    code_executor.process_llm_request(llm_request)
    return

  if not code_executor.optimize_data_file:
    return

  code_block_delimiter = (
      code_executor.code_block_delimiters[0]
      if code_executor.code_block_delimiters
      else ('```tool_code\n', '\n```')
  )
  # Steer Gemini 2.x (and other modern models) away from emitting a
  # native `executable_code` / code_execution tool call. When the
  # configured executor is *not* the built-in one, no `code_execution`
  # tool is declared on the request, and a native emission would be
  # rejected by the API as UNEXPECTED_TOOL_CALL / MALFORMED_FUNCTION_CALL.
  llm_request.append_instructions([
      NON_BUILTIN_EXECUTOR_INSTRUCTION.format(
          code_fence_start=code_block_delimiter[0],
          code_fence_end=code_block_delimiter[1],
      )
  ])

  code_executor_context = CodeExecutorContext(invocation_context.session.state)

  # Skip if the error count exceeds the max retry attempts.
  if (
      code_executor_context.get_error_count(invocation_context.invocation_id)
      >= code_executor.error_retry_attempts
  ):
    return

  # [Step 1] Extract data files from the session_history and store them in
  # memory. Meanwhile, mutate the inline data file to text part in session
  # history from all turns.
  all_input_files = extract_and_replace_inline_files(
      code_executor_context, llm_request
  )

  # [Step 2] Run Explore_Df code on the data files from the current turn. We
  # only need to explore the new data files because the previous data files
  # should already be explored and cached in the code execution runtime.
  processed_file_names = set(code_executor_context.get_processed_file_names())
  files_to_process = [
      f for f in all_input_files if f.name not in processed_file_names
  ]
  for file in files_to_process:
    code_str = get_data_file_preprocessing_code(file)
    # Skip for unsupported file or executor types.
    if not code_str:
      return

    # Emit the code to execute, and add it to the LLM request.
    code_content = types.Content(
        role='model',
        parts=[
            types.Part(text=f'Processing input file: `{file.name}`'),
            CodeExecutionUtils.build_executable_code_part(code_str),
        ],
    )
    llm_request.contents.append(copy.deepcopy(code_content))
    yield Event(
        invocation_id=invocation_context.invocation_id,
        author=agent.name,
        branch=invocation_context.branch,
        content=code_content,
    )

    code_execution_result = await asyncio.to_thread(
        code_executor.execute_code,
        invocation_context,
        CodeExecutionInput(
            code=code_str,
            input_files=[file],
            execution_id=get_or_set_execution_id(
                invocation_context, code_executor_context
            ),
        ),
    )
    logger.debug('Executed code:\n```\n%s\n```', code_str)
    # Update the processing results to code executor context.
    code_executor_context.update_code_execution_result(
        invocation_context.invocation_id,
        code_str,
        code_execution_result.stdout,
        code_execution_result.stderr,
    )
    code_executor_context.add_processed_file_names([file.name])

    # Emit the execution result, and add it to the LLM request.
    execution_result_event = await post_process_code_execution_result(
        invocation_context, code_executor_context, code_execution_result
    )
    yield execution_result_event
    execution_result_content = execution_result_event.content
    if execution_result_content is None:
      raise RuntimeError('Code-execution result event must contain content.')
    llm_request.contents.append(copy.deepcopy(execution_result_content))


async def run_post_processor(
    invocation_context: InvocationContext,
    llm_response: LlmResponse,
) -> AsyncGenerator[Event, None]:
  """Post-process the model response by extracting and executing the first code block."""
  agent = as_llm_agent(invocation_context)
  code_executor = _resolve_code_executor(invocation_context, agent)

  if not code_executor or not isinstance(code_executor, BaseCodeExecutor):
    return
  if not llm_response or not llm_response.content:
    return

  if isinstance(code_executor, BuiltInCodeExecutor):
    event_actions = EventActions()

    # If an image is generated, save it to the artifact service and add it to
    # the event actions.
    for part in llm_response.content.parts or []:
      inline_data = part.inline_data
      if inline_data and (inline_data.mime_type or '').startswith('image/'):
        if invocation_context.artifact_service is None:
          raise ValueError('Artifact service is not initialized.')

        if inline_data.display_name:
          file_name = inline_data.display_name
        else:
          now = datetime.datetime.fromtimestamp(
              platform_time.get_time()
          ).astimezone()
          timestamp = now.strftime('%Y%m%d_%H%M%S')
          file_extension = (inline_data.mime_type or 'image').split('/')[-1]
          file_name = f'{timestamp}.{file_extension}'
        # Two images of one response can share a name; saving both under it
        # would make the second a new version of the first.
        file_name = _unique_file_name(file_name, event_actions.artifact_delta)

        data = inline_data.data
        if not isinstance(data, bytes):
          raise TypeError('Generated image artifact data must be bytes.')

        version = await invocation_context.artifact_service.save_artifact(
            app_name=invocation_context.app_name,
            user_id=invocation_context.user_id,
            session_id=invocation_context.session.id,
            filename=file_name,
            artifact=types.Part.from_bytes(
                data=data,
                mime_type=inline_data.mime_type or 'application/octet-stream',
            ),
        )
        event_actions.artifact_delta[file_name] = version
        part.inline_data = None
        part.text = f'Saved as artifact: {file_name}. '

    if event_actions.artifact_delta:
      yield Event(
          invocation_id=invocation_context.invocation_id,
          author=agent.name,
          branch=invocation_context.branch,
          actions=event_actions,
      )
    return

  code_executor_context = CodeExecutorContext(invocation_context.session.state)
  # Skip if the error count exceeds the max retry attempts.
  if (
      code_executor_context.get_error_count(invocation_context.invocation_id)
      >= code_executor.error_retry_attempts
  ):
    return

  # [Step 1] Extract code from the model predict response and truncate the
  # content to the part with the first code block.
  response_content = llm_response.content
  # A rewriting planner marks its own code-bearing action text as a thought, so
  # under one only a thought the model itself signed counts as reasoning.
  response_content, thought_parts = _split_thoughts(
      response_content,
      signed_only=response_rewriting_planner(invocation_context) is not None,
  )
  code_str = CodeExecutionUtils.extract_code_and_truncate_content(
      response_content, code_executor.code_block_delimiters
  )
  # Terminal state: no code to execute.
  if not code_str:
    return

  # Not code to run, but the model expects its own signatures back.
  if thought_parts:
    response_content.parts = thought_parts + (response_content.parts or [])

  # The flow recognizes the event below by this content; see
  # `is_model_code_event`.
  llm_response.content = response_content

  # [Step 2] Executes the code and emit 2 Events for code and execution result.
  yield Event(
      invocation_id=invocation_context.invocation_id,
      author=agent.name,
      branch=invocation_context.branch,
      content=response_content,
      actions=EventActions(),
  )

  code_execution_result = await asyncio.to_thread(
      code_executor.execute_code,
      invocation_context,
      CodeExecutionInput(
          code=code_str,
          input_files=code_executor_context.get_input_files(),
          execution_id=get_or_set_execution_id(
              invocation_context, code_executor_context
          ),
      ),
  )
  logger.debug('Executed code:\n```\n%s\n```', code_str)
  code_executor_context.update_code_execution_result(
      invocation_context.invocation_id,
      code_str,
      code_execution_result.stdout,
      code_execution_result.stderr,
  )
  yield await post_process_code_execution_result(
      invocation_context, code_executor_context, code_execution_result
  )

  # [Step 3] Skip processing the original model response
  # to continue code generation loop.
  llm_response.content = None


def is_model_code_event(event: Event, llm_response: LlmResponse) -> bool:
  """Returns whether an event is the model's response, cut at the code to run.

  Args:
    event: An event yielded by a response processor.
    llm_response: The response being processed.
  """
  content = event.content
  if content is None or content is not llm_response.content:
    return False
  parts = content.parts
  return bool(parts and parts[-1].executable_code)


def _split_thoughts(
    content: types.Content,
    *,
    signed_only: bool = False,
) -> tuple[types.Content, list[types.Part]]:
  """Returns the content without the model's private reasoning, and those parts.

  Args:
    content: The model response content.
    signed_only: Only count a thought the model signed. A planner marks its own
      parts as a thought but cannot produce a thought signature.
  """
  kept: list[types.Part] = []
  thoughts: list[types.Part] = []
  for part in content.parts or []:
    if part.thought and (part.thought_signature or not signed_only):
      thoughts.append(part)
    else:
      kept.append(part)
  if not thoughts:
    return content, []
  return content.model_copy(update={'parts': kept}), thoughts


def _unique_file_name(file_name: str, taken: Container[str]) -> str:
  """Returns ``file_name``, or ``<stem>_<n><ext>`` if it is in ``taken``."""
  if file_name not in taken:
    return file_name
  stem, extension = os.path.splitext(file_name)
  number = 1
  while f'{stem}_{number}{extension}' in taken:
    number += 1
  return f'{stem}_{number}{extension}'


def extract_and_replace_inline_files(
    code_executor_context: CodeExecutorContext,
    llm_request: LlmRequest,
) -> list[File]:
  """Extracts and replaces inline files with file names in the LLM request."""
  all_input_files: list[File] = code_executor_context.get_input_files()
  saved_file_names = set(f.name for f in all_input_files)

  # [Step 1] Process input files from LlmRequest and cache them in CodeExecutor.
  for i in range(len(llm_request.contents)):
    content = llm_request.contents[i]
    # Only process the user message.
    if content.role != 'user' or not content.parts:
      continue

    parts = content.parts
    for j, part in enumerate(parts):
      # Skip if the inline data is not supported.
      inline_data = part.inline_data
      if inline_data is None or inline_data.mime_type not in DATA_FILE_UTIL_MAP:
        continue

      data = inline_data.data
      if not isinstance(data, bytes):
        logger.warning('Skipping inline data file without byte content.')
        continue

      # Replace the inline data file with a file name placeholder.
      mime_type = inline_data.mime_type
      file_name = f'data_{i+1}_{j+1}' + DATA_FILE_UTIL_MAP[mime_type].extension
      parts[j] = types.Part(text='\nAvailable file: `%s`\n' % file_name)

      # Add the inline data as input file to the code executor context.
      file = File(
          name=file_name,
          content=CodeExecutionUtils.get_encoded_file_content(data).decode(),
          mime_type=mime_type,
      )
      if file_name not in saved_file_names:
        code_executor_context.add_input_files([file])
        all_input_files.append(file)

  return all_input_files


def get_or_set_execution_id(
    invocation_context: InvocationContext,
    code_executor_context: CodeExecutorContext,
) -> str | None:
  """Returns the ID for stateful code execution or None if not stateful."""
  code_executor = cast(
      BaseCodeExecutor, as_llm_agent(invocation_context).code_executor
  )
  if not code_executor.stateful:
    return None

  # Do not read the ID back from session state: state is caller-writable, so a
  # stored value could point this session at another session's runtime. The
  # derived ID is written back only to keep `get_execution_id()` accurate.
  session = invocation_context.session
  execution_id = derive_scoped_session_id(
      session.app_name, session.user_id, session.id
  )
  code_executor_context.set_execution_id(execution_id)
  return execution_id


async def post_process_code_execution_result(
    invocation_context: InvocationContext,
    code_executor_context: CodeExecutorContext,
    code_execution_result: CodeExecutionResult,
) -> Event:
  """Post-process the code execution result and emit an Event."""
  result_content = types.Content(
      role='model',
      parts=[
          CodeExecutionUtils.build_code_execution_result_part(
              code_execution_result
          ),
      ],
  )
  event_actions = EventActions(
      state_delta=code_executor_context.get_state_delta()
  )

  # Handle code execution error retry.
  if code_execution_result.stderr:
    code_executor_context.increment_error_count(
        invocation_context.invocation_id
    )
  else:
    code_executor_context.reset_error_count(invocation_context.invocation_id)

  # Handle output files.
  for output_file in code_execution_result.output_files:
    if invocation_context.artifact_service is None:
      raise ValueError('Artifact service is not initialized.')
    version = await invocation_context.artifact_service.save_artifact(
        app_name=invocation_context.app_name,
        user_id=invocation_context.user_id,
        session_id=invocation_context.session.id,
        filename=output_file.name,
        artifact=types.Part.from_bytes(
            data=get_content_as_bytes(output_file.content),
            mime_type=output_file.mime_type,
        ),
    )
    event_actions.artifact_delta[output_file.name] = version

  return Event(
      invocation_id=invocation_context.invocation_id,
      author=as_llm_agent(invocation_context).name,
      branch=invocation_context.branch,
      content=result_content,
      actions=event_actions,
  )


def get_content_as_bytes(output_content: str | bytes) -> bytes:
  """Converts output_content to bytes.

  - If output_content is already bytes, it's returned as is.
  - If output_content is a string: convert base64-decoded to bytes.

  Args:
    output_content: The content, which can be a str or bytes.

  Returns:
    The content as a bytes object.
  """
  if isinstance(output_content, bytes):
    # Already bytes, no conversion needed.
    return output_content

  return base64.b64decode(output_content)


def get_data_file_preprocessing_code(file: File) -> str | None:
  """Returns the code to explore the data file."""

  def _get_normalized_file_name(file_name: str) -> str:
    var_name, _ = os.path.splitext(file_name)
    # Replace non-alphanumeric characters with underscores
    var_name = re.sub(r'[^a-zA-Z0-9_]', '_', var_name)

    # If the filename starts with a digit, prepend an underscore
    if not var_name:
      return '_data'
    if var_name[0].isdigit():
      var_name = '_' + var_name
    return var_name

  if file.mime_type not in DATA_FILE_UTIL_MAP:
    return None

  var_name = _get_normalized_file_name(file.name)
  loader_code = DATA_FILE_UTIL_MAP[file.mime_type].loader_code_template.format(
      filename=repr(file.name)
  )
  return f"""
{DATA_FILE_HELPER_LIB}

# Load the dataframe.
{var_name} = {loader_code}

# Use `explore_df` to guide my analysis.
explore_df({var_name})
"""


# Temporary backward-compatibility aliases; remove once callers migrate.
_DATA_FILE_HELPER_LIB = DATA_FILE_HELPER_LIB
_DATA_FILE_UTIL_MAP = DATA_FILE_UTIL_MAP
_NON_BUILTIN_EXECUTOR_INSTRUCTION = NON_BUILTIN_EXECUTOR_INSTRUCTION
_extract_and_replace_inline_files = extract_and_replace_inline_files
_get_data_file_preprocessing_code = get_data_file_preprocessing_code
_get_or_set_execution_id = get_or_set_execution_id
_post_process_code_execution_result = post_process_code_execution_result
_run_post_processor = run_post_processor
_run_pre_processor = run_pre_processor


__all__ = [
    'DATA_FILE_HELPER_LIB',
    'DATA_FILE_UTIL_MAP',
    'DataFileUtil',
    'NON_BUILTIN_EXECUTOR_INSTRUCTION',
    '_CodeExecutionRequestProcessor',
    '_CodeExecutionResponseProcessor',
    '_DATA_FILE_HELPER_LIB',
    '_DATA_FILE_UTIL_MAP',
    '_NON_BUILTIN_EXECUTOR_INSTRUCTION',
    '_extract_and_replace_inline_files',
    '_get_data_file_preprocessing_code',
    '_get_or_set_execution_id',
    '_post_process_code_execution_result',
    '_run_post_processor',
    '_run_pre_processor',
    'extract_and_replace_inline_files',
    'get_content_as_bytes',
    'get_data_file_preprocessing_code',
    'get_or_set_execution_id',
    'is_model_code_event',
    'logger',
    'post_process_code_execution_result',
    'request_processor',
    'response_processor',
    'run_post_processor',
    'run_pre_processor',
]
