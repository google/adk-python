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

"""Utility functions for code execution."""

from __future__ import annotations

import base64
import binascii
import copy
import dataclasses
from typing import TYPE_CHECKING

if TYPE_CHECKING:
  from google.genai import types


@dataclasses.dataclass(frozen=True)
class File:
  """A structure that contains a file name and its content."""

  name: str
  """
  The name of the file with file extension (e.g., "file.csv").
  """

  content: str | bytes
  """
  The base64-encoded bytes of the file content or the original bytes of the file content.
  """

  mime_type: str = 'text/plain'
  """
  The mime type of the file (e.g., "image/png").
  """


@dataclasses.dataclass
class CodeExecutionInput:
  """A structure that contains the input of code execution."""

  code: str
  """
  The code to execute.
  """

  input_files: list[File] = dataclasses.field(default_factory=list)
  """
  The input files available to the code.
  """

  execution_id: str | None = None
  """
  The execution ID for the stateful code execution.
  """


@dataclasses.dataclass
class CodeExecutionResult:
  """A structure that contains the result of code execution."""

  stdout: str = ''
  """
  The standard output of the code execution.
  """

  stderr: str = ''
  """
  The standard error of the code execution.
  """

  output_files: list[File] = dataclasses.field(default_factory=list)
  """
  The output files from the code execution.
  """

  exit_code: int | None = None
  """
  The status the executed process exited with, or None when the executor could
  not report one.
  """


class CodeExecutionUtils:
  """Utility functions for code execution."""

  @staticmethod
  def get_encoded_file_content(data: bytes) -> bytes:
    """Gets the file content as a base64-encoded bytes.

    Args:
      data: The file content bytes.

    Returns:
      The file content as a base64-encoded bytes.
    """

    def _is_base64_encoded(data: bytes) -> bool:
      try:
        return base64.b64encode(base64.b64decode(data)) == data
      except binascii.Error:
        return False

    return data if _is_base64_encoded(data) else base64.b64encode(data)

  @staticmethod
  def extract_code_and_truncate_content(
      content: types.Content,
      code_block_delimiters: list[tuple[str, str]],
  ) -> str | None:
    """Extracts the first code block from the content and truncate everything after it.

    Args:
      content: The mutable content to extract the code from.
      code_block_delimiters: The list of the enclosing delimiters to identify
        the code blocks.

    Returns:
      The first code block if found; otherwise, None.
    """
    if not content or not content.parts:
      return None

    # Extract the code from the executable code parts if there are no associated
    # code execution result parts.
    for idx, part in enumerate(content.parts):
      if part.executable_code and (
          idx == len(content.parts) - 1
          or not content.parts[idx + 1].code_execution_result
      ):
        content.parts = content.parts[: idx + 1]
        return part.executable_code.code

    # Extract the code from the text parts.
    text_parts = [p for p in content.parts if p.text]
    if not text_parts:
      return None

    first_text_part = copy.deepcopy(text_parts[0])
    response_text = '\n'.join(p.text or '' for p in text_parts)

    # Find the first code block using simple string search
    best_start = -1
    best_end = -1
    best_lead_len = 0

    for lead, trail in code_block_delimiters:
      start_idx = response_text.find(lead)
      if start_idx == -1:
        continue
      code_start = start_idx + len(lead)
      end_idx = response_text.find(trail, code_start)
      if end_idx == -1:
        continue
      # Pick the earliest occurring code block.
      if best_start == -1 or start_idx < best_start:
        best_start = start_idx
        best_end = end_idx
        best_lead_len = len(lead)

    if best_start == -1:
      return None

    code_str = response_text[best_start + best_lead_len : best_end]
    if not code_str:
      return None

    content.parts = []
    prefix_text = response_text[:best_start]
    if prefix_text:
      first_text_part.text = prefix_text
      content.parts.append(first_text_part)
    content.parts.append(
        CodeExecutionUtils.build_executable_code_part(code_str)
    )
    return code_str

  @staticmethod
  def build_executable_code_part(code: str) -> types.Part:
    """Builds an executable code part with code string.

    Args:
      code: The code string.

    Returns:
      The constructed executable code part.
    """
    from google.genai import types

    return types.Part.from_executable_code(
        code=code,
        language=types.Language.PYTHON,
    )

  @staticmethod
  def build_code_execution_result_part(
      code_execution_result: CodeExecutionResult,
  ) -> types.Part:
    """Builds the code execution result part from the code execution result.

    The exit code decides whether the run failed, since a program can write
    warnings to stderr and still succeed. Without an exit code, any stderr
    output counts as a failure.

    Args:
      code_execution_result: The code execution result.

    Returns:
      The constructed code execution result part.
    """
    from google.genai import types

    exit_code = code_execution_result.exit_code
    failed = (
        bool(code_execution_result.stderr)
        if exit_code is None
        else exit_code != 0
    )
    if failed:
      return types.Part.from_code_execution_result(
          outcome=types.Outcome.OUTCOME_FAILED,
          output=code_execution_result.stderr
          or f'Code execution exited with status {exit_code}.',
      )
    final_result = []
    if code_execution_result.stdout or not code_execution_result.output_files:
      final_result.append(
          'Code execution result:\n' + '%s\n' % code_execution_result.stdout
      )
    if code_execution_result.output_files:
      final_result.append(
          'Saved artifacts:\n'
          + ','.join(
              ['`%s`' % f.name for f in code_execution_result.output_files]
          )
      )
    return types.Part.from_code_execution_result(
        outcome=types.Outcome.OUTCOME_OK,
        output='\n\n'.join(final_result),
    )

  @staticmethod
  def convert_code_execution_parts(
      content: types.Content,
      code_block_delimiter: tuple[str, str],
      execution_result_delimiters: tuple[str, str],
  ) -> None:
    """Converts the code execution parts to text parts in a Content.

    Args:
      content: The mutable content to convert the code execution parts to text
        parts.
      code_block_delimiter: The delimiter to format the code block.
      execution_result_delimiters: The delimiter to format the code execution
        result.
    """
    if not content.parts:
      return

    from google.genai import types

    # Handle the conversion of trailing executable code parts.
    if content.parts[-1].executable_code:
      content.parts[-1] = types.Part(
          text=(
              code_block_delimiter[0]
              + (content.parts[-1].executable_code.code or '')
              + code_block_delimiter[1]
          )
      )
    # Handle the conversion of trailing code execution result parts.
    # Skip if the Content has multiple parts, which means the Content is
    # likely generated by the model.
    elif len(content.parts) == 1 and content.parts[-1].code_execution_result:
      output = content.parts[-1].code_execution_result.output
      if output is not None:
        content.parts[-1] = types.Part(
            text=execution_result_delimiters[0]
            + output
            + execution_result_delimiters[1]
        )
      else:
        content.parts[-1] = types.Part(text='')
      content.role = 'user'
