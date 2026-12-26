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

"""EditFileTool for performing surgical text replacements in existing files."""

from __future__ import annotations

import logging
import re
from typing import Any
from typing import TYPE_CHECKING

from google.genai import types
from typing_extensions import override

from ...environment._base_environment import BaseEnvironment
from ..base_tool import BaseTool
from ._utils import ensure_initialized

if TYPE_CHECKING:
  from ..tool_context import ToolContext


logger = logging.getLogger('google_adk.' + __name__)


def _detect_line_ending(text: str) -> str | None:
  """Returns the dominant line ending in `text`, or None if it has none."""
  crlf = text.count('\r\n')
  lf = text.count('\n') - crlf
  if crlf == 0 and lf == 0:
    return None
  return '\r\n' if crlf > lf else '\n'


_LINE_ENDING_RE = re.compile(r'\r\n|\n')


def _match_line_endings(new_string: str, matched: str, content: str) -> str:
  """Adapts `new_string` line endings to the file, changing them only if needed.

  A replacement whose line endings already match the matched text, in the same
  order, is returned unchanged. This keeps no-op edits byte-identical and
  preserves mixed line endings. Otherwise the line endings are converted to the
  dominant style of the matched text, falling back to the whole file.
  """
  if _LINE_ENDING_RE.findall(new_string) == _LINE_ENDING_RE.findall(matched):
    return new_string
  line_ending = _detect_line_ending(matched) or _detect_line_ending(content)
  if line_ending is None:
    return new_string
  return _LINE_ENDING_RE.sub(line_ending, new_string)


class EditFileTool(BaseTool):
  """Perform a surgical text replacement in an existing file."""

  def __init__(self, environment: BaseEnvironment):
    super().__init__(
        name='EditFile',
        description=(
            'Replace an exact substring in an existing file '
            'with new text. The old_string must appear exactly '
            'once in the file. To create new files, use the WriteFile tool.'
        ),
    )
    self._environment = environment

  @override
  def _get_declaration(self) -> types.FunctionDeclaration | None:
    return types.FunctionDeclaration(
        name=self.name,
        description=self.description,
        parameters_json_schema={
            'type': 'object',
            'properties': {
                'path': {
                    'type': 'string',
                    'description': (
                        'Path of the file to edit within the environment.'
                    ),
                },
                'old_string': {
                    'type': 'string',
                    'description': (
                        'The exact text to find and replace. Must not be empty.'
                    ),
                },
                'new_string': {
                    'type': 'string',
                    'description': 'The replacement text.',
                },
            },
            'required': ['path', 'old_string', 'new_string'],
        },
    )

  @override
  async def run_async(
      self, *, args: dict[str, Any], tool_context: ToolContext
  ) -> Any:
    path = args.get('path', '')
    old_string = args.get('old_string', '')
    new_string = args.get('new_string', '')
    if not path:
      return {'status': 'error', 'error': '`path` is required.'}

    if not old_string:
      return {
          'status': 'error',
          'error': (
              '`old_string` cannot be empty. To create a new '
              'file, use the WriteFile tool.'
          ),
      }

    await ensure_initialized(self._environment, tool_context)
    try:
      data_bytes = await self._environment.read_file(path, ctx=tool_context)
      content = data_bytes.decode('utf-8', errors='surrogateescape')
    except FileNotFoundError:
      return {'status': 'error', 'error': f'File not found: {path}'}
    except ValueError as e:
      return {'status': 'error', 'error': str(e)}

    # Normalize line breaks in old_string to \n and use regex for flexible matching
    normalized_old = old_string.replace('\r\n', '\n')
    pattern = re.escape(normalized_old).replace('\n', '\r?\n')

    matches = re.findall(pattern, content)
    count = len(matches)

    if count == 0:
      if '\ufffd' in old_string and re.search(
          pattern, data_bytes.decode('utf-8', errors='replace')
      ):
        return {
            'status': 'error',
            'error': (
                'The file has bytes that are not valid UTF-8 near this text. '
                'Choose an `old_string` that does not include them.'
            ),
        }
      return {
          'status': 'error',
          'error': (
              '`old_string` not found in file. Read the file first '
              'to verify contents.'
          ),
      }
    if count > 1:
      return {
          'status': 'error',
          'error': (
              f'`old_string` appears {count} times. Provide more '
              'surrounding context to make it unique.'
          ),
      }

    try:
      # Encode before writing: rejects all lone surrogates without truncating.
      new_string.encode('utf-8')
    except UnicodeEncodeError:
      return {
          'status': 'error',
          'error': (
              '`new_string` contains characters that cannot be encoded. '
              'The file was not modified.'
          ),
      }

    match = re.search(pattern, content)
    new_string = _match_line_endings(new_string, match.group(0), content)
    new_content = content[: match.start()] + new_string + content[match.end() :]
    data = new_content.encode('utf-8', errors='surrogateescape')
    try:
      await self._environment.write_file(path, data, ctx=tool_context)
    except ValueError as e:
      return {'status': 'error', 'error': str(e)}
    return {'status': 'ok', 'message': f'Edited {path}'}

  def _detect_error_in_response(self, response: Any) -> str | None:
    """Telemetry hook: returns an error type if the response indicates an error."""
    if isinstance(response, dict) and response.get('status') == 'error':
      return 'TOOL_ERROR'
    return None
