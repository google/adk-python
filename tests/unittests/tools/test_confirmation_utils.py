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

"""Tests for the shared tool confirmation helpers.

Verifies that the gate holds back a call that needs confirmation, records the
confirmation request, and lets approved or unguarded calls through.
"""

from typing import Any
from unittest.mock import MagicMock

from google.adk.agents.invocation_context import InvocationContext
from google.adk.sessions.session import Session
from google.adk.tools._confirmation_utils import apply_confirmation_gate
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.tool_confirmation import ToolConfirmation
from google.adk.tools.tool_context import ToolContext
import pytest

_FUNCTION_CALL_ID = 'call-1'


def _make_tool_context(
    tool_confirmation: ToolConfirmation | None = None,
) -> ToolContext:
  invocation_context = MagicMock(spec=InvocationContext)
  invocation_context._state_schema = None
  invocation_context.session = MagicMock(spec=Session)
  invocation_context.session.state = {}
  return ToolContext(
      invocation_context=invocation_context,
      function_call_id=_FUNCTION_CALL_ID,
      tool_confirmation=tool_confirmation,
  )


def _delete_file(path: str) -> dict[str, str]:
  return {'deleted': path}


async def test_tool_without_confirmation_proceeds():
  """A tool that does not require confirmation is let through untouched."""
  tool = FunctionTool(func=_delete_file)
  tool_context = _make_tool_context()

  response = await apply_confirmation_gate(tool, {'path': 'a'}, tool_context)

  assert response is None
  assert not tool_context.actions.requested_tool_confirmations
  assert not tool_context.actions.skip_summarization


async def test_unanswered_call_requests_confirmation():
  """A call that needs confirmation is held back and records the request."""
  tool = FunctionTool(func=_delete_file, require_confirmation=True)
  tool_context = _make_tool_context()

  response = await apply_confirmation_gate(tool, {'path': 'a'}, tool_context)

  assert response == {
      'error': 'This tool call requires confirmation, please approve or reject.'
  }
  requested = tool_context.actions.requested_tool_confirmations
  assert list(requested) == [_FUNCTION_CALL_ID]
  assert requested[_FUNCTION_CALL_ID].hint == (
      'Please approve or reject the tool call _delete_file() by responding'
      ' with a FunctionResponse with an expected ToolConfirmation payload.'
  )
  assert not tool_context.actions.skip_summarization


async def test_confirmed_call_proceeds():
  """An approved call is let through without a new request."""
  tool = FunctionTool(func=_delete_file, require_confirmation=True)
  tool_context = _make_tool_context(ToolConfirmation(confirmed=True))

  response = await apply_confirmation_gate(tool, {'path': 'a'}, tool_context)

  assert response is None
  assert not tool_context.actions.requested_tool_confirmations


async def test_rejected_call_is_answered_with_rejection():
  """A rejected call is answered with the rejection error."""
  tool = FunctionTool(func=_delete_file, require_confirmation=True)
  tool_context = _make_tool_context(ToolConfirmation(confirmed=False))

  response = await apply_confirmation_gate(tool, {'path': 'a'}, tool_context)

  assert response == {'error': 'This tool call is rejected.'}
  assert not tool_context.actions.requested_tool_confirmations


async def test_confirmation_predicate_sees_call_args():
  """The tool's confirmation predicate decides per call from its arguments."""
  tool = FunctionTool(
      func=_delete_file,
      require_confirmation=lambda path: path.startswith('/prod'),
  )

  dev_response = await apply_confirmation_gate(
      tool, {'path': '/dev/a'}, _make_tool_context()
  )
  prod_response = await apply_confirmation_gate(
      tool, {'path': '/prod/a'}, _make_tool_context()
  )

  assert dev_response is None
  assert prod_response == {
      'error': 'This tool call requires confirmation, please approve or reject.'
  }


async def test_non_bool_confirmation_answer_proceeds():
  """Only a True answer from check_require_confirmation holds the call."""

  class _TruthyTool(BaseTool):

    async def check_require_confirmation(
        self, args: dict[str, Any], tool_context: ToolContext
    ) -> Any:
      return 'yes'

  tool = _TruthyTool(name='truthy', description='Answers with a string.')
  tool_context = _make_tool_context()

  response = await apply_confirmation_gate(tool, {}, tool_context)

  assert response is None
  assert not tool_context.actions.requested_tool_confirmations


class _CustomHintTool(BaseTool):
  """A gated tool that supplies a call-specific confirmation hint."""

  def __init__(self, *, requires_confirmation: bool = True):
    super().__init__(name='custom_hint', description='Supplies a custom hint.')
    self._requires_confirmation = requires_confirmation
    self.hint_calls: list[tuple[dict[str, Any], ToolContext]] = []

  async def check_require_confirmation(
      self, args: dict[str, Any], tool_context: ToolContext
  ) -> bool:
    return self._requires_confirmation

  def _get_confirmation_hint(
      self, args: dict[str, Any], tool_context: ToolContext
  ) -> str:
    self.hint_calls.append((args, tool_context))
    return f'Delete {args["path"]}?'


async def test_tool_supplied_confirmation_hint_is_requested():
  """The gate asks with the hint returned by `_get_confirmation_hint`."""
  tool = _CustomHintTool()
  tool_context = _make_tool_context()
  args = {'path': '/prod/a'}

  response = await apply_confirmation_gate(tool, args, tool_context)

  assert response == {
      'error': 'This tool call requires confirmation, please approve or reject.'
  }
  assert tool.hint_calls == [(args, tool_context)]
  requested = tool_context.actions.requested_tool_confirmations[
      _FUNCTION_CALL_ID
  ]
  assert requested.hint == 'Delete /prod/a?'


@pytest.mark.parametrize(
    ('requires_confirmation', 'confirmation', 'expected_response'),
    [
        (False, None, None),
        (True, ToolConfirmation(confirmed=True), None),
        (
            True,
            ToolConfirmation(confirmed=False),
            {'error': 'This tool call is rejected.'},
        ),
    ],
    ids=['ungated', 'approved', 'rejected'],
)
async def test_confirmation_hint_hook_not_called_unless_call_is_held(
    requires_confirmation: bool,
    confirmation: ToolConfirmation | None,
    expected_response: dict[str, str] | None,
):
  """Ungated and answered calls do not invoke `_get_confirmation_hint`."""
  tool = _CustomHintTool(requires_confirmation=requires_confirmation)
  tool_context = _make_tool_context(confirmation)

  response = await apply_confirmation_gate(tool, {'path': 'a'}, tool_context)

  assert response == expected_response
  assert not tool.hint_calls
  assert not tool_context.actions.requested_tool_confirmations
