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

from unittest.mock import Mock

from a2a.server.agent_execution import RequestContext
from a2a.types import Message
from a2a.types import Part
from google.adk.a2a import _compat
from google.adk.a2a.converters.long_running_functions import keep_open_calls
from google.adk.a2a.converters.long_running_functions import long_running_calls
from google.adk.a2a.converters.long_running_functions import LongRunningFunctions
from google.adk.a2a.converters.part_converter import A2A_DATA_PART_METADATA_IS_LONG_RUNNING_KEY
from google.adk.a2a.converters.part_converter import convert_genai_part_to_a2a_part
from google.adk.a2a.converters.utils import _get_adk_metadata_key
from google.adk.events.event import Event
from google.adk.flows.llm_flows.functions import REQUEST_EUC_FUNCTION_CALL_NAME
from google.genai import types
from google.genai import types as genai_types
import pytest


def test_default_converter_returns_a2a_long_running_function_call():
  """The default converter must translate GenAI parts into A2A parts."""
  function_call = types.Part(
      function_call=types.FunctionCall(
          id="call-1", name="request_approval", args={}
      )
  )
  event = Event(
      invocation_id="invocation-1",
      author="agent",
      content=types.Content(role="model", parts=[function_call]),
      long_running_tool_ids={"call-1"},
  )
  long_running_functions = LongRunningFunctions()

  processed_event = long_running_functions.process_event(event)
  result = long_running_functions.create_long_running_function_call_event(
      "task-1", "context-1"
  )

  assert processed_event.content is not None
  assert processed_event.content.parts == []
  assert result is not None
  assert result.status.state == _compat.TS_INPUT_REQUIRED
  assert result.status.message is not None
  result_part = result.status.message.parts[0]
  assert _compat.is_data_part(result_part)
  assert (
      _compat.part_metadata(result_part)[
          _get_adk_metadata_key(A2A_DATA_PART_METADATA_IS_LONG_RUNNING_KEY)
      ]
      is True
  )


def _long_running_call_part(function_name: str):
  """Builds the A2A DataPart produced for a long-running function call."""
  genai_part = genai_types.Part(
      function_call=genai_types.FunctionCall(
          id="call-1", name=function_name, args={}
      )
  )
  return convert_genai_part_to_a2a_part(genai_part)


class TestMarkLongRunningFunctionCall:
  """Test cases for LongRunningFunctions._mark_long_running_function_call."""

  def test_euc_request_maps_to_auth_required(self):
    """An EUC (credential) request must produce the auth_required state.

    The function name lives in the DataPart's ``data`` (the FunctionCall
    dump), not in ``metadata`` -- reading it from ``metadata`` always
    yielded ``None`` and mislabeled the task as input_required.
    """
    lrf = LongRunningFunctions()

    lrf._mark_long_running_function_call(
        _long_running_call_part(REQUEST_EUC_FUNCTION_CALL_NAME)
    )

    assert lrf._task_state == _compat.TS_AUTH_REQUIRED

  def test_regular_function_maps_to_input_required(self):
    """A non-EUC long-running function stays in the input_required state."""
    lrf = LongRunningFunctions()

    lrf._mark_long_running_function_call(_long_running_call_part("do_thing"))

    assert lrf._task_state == _compat.TS_INPUT_REQUIRED


def _call(call_id: str, name: str = "ask_human", **args):
  """Builds the data part of a long-running call."""
  return _compat.make_data_part(
      data={"id": call_id, "name": name, "args": args},
      metadata={"adk_type": "function_call", "adk_is_long_running": True},
  )


def _confirm(call_id: str, payee: str):
  """Builds the data part that asks to confirm a transfer."""
  return _call(
      call_id,
      "adk_request_confirmation",
      originalFunctionCall={
          "id": f"transfer-{call_id}",
          "name": "transfer",
          "args": {"to": payee},
      },
  )


def _user_message(*answered: str) -> Message:
  """Builds a message that answers calls, or one with text if there are none."""
  return Message(
      message_id="user",
      role=_compat.ROLE_USER,
      parts=[
          _compat.make_data_part(
              data={"id": call_id, "name": "any", "response": {}},
              metadata={"adk_type": "function_response"},
          )
          for call_id in answered
      ]
      or [_compat.make_text_part("10 Main St")],
  )


def _agent_message(*parts) -> Message:
  return Message(message_id="agent", role=_compat.ROLE_AGENT, parts=parts)


def _context(*history: Message) -> RequestContext:
  """Builds the request that sends the last message of a paused task."""
  context = Mock(spec=RequestContext)
  context.message = history[-1]
  context.current_task = _compat.make_task(
      id="task-1",
      context_id="ctx-1",
      status=_compat.make_task_status(_compat.TS_INPUT_REQUIRED),
      history=history,
  )
  return context


def _final_event(state, message: Message | None = None):
  return _compat.make_task_status_update_event(
      task_id="task-1",
      context_id="ctx-1",
      status=_compat.make_task_status(state, message=message),
  )


@pytest.mark.parametrize(
    ("history", "message", "run_calls", "expected"),
    [
        pytest.param(
            [_agent_message(_call("a"), _call("b"))],
            _user_message("a"),
            [],
            ["b"],
            id="one_of_two_answered",
        ),
        pytest.param(
            [_agent_message(_call("a"), _call("b"))],
            _user_message("a", "b"),
            [],
            [],
            id="both_answered",
        ),
        pytest.param(
            [_agent_message(_call("a"), _call("b")), _user_message("a")],
            _user_message("b"),
            [],
            [],
            id="answers_sent_at_once_and_served_in_turn",
        ),
        pytest.param(
            [_agent_message(_call("streamed")), _agent_message(_call("a"))],
            _user_message("a"),
            [],
            [],
            id="last_pause_lists_every_open_call",
        ),
        pytest.param(
            [_agent_message(_call("a"), _call("b"))],
            _user_message("a"),
            [_call("c")],
            ["c", "b"],
            id="run_asks_something_else",
        ),
        pytest.param(
            [_agent_message(_confirm("a", "Ann"), _confirm("b", "Bob"))],
            _user_message("a"),
            [_confirm("c", "Bob")],
            ["c"],
            id="run_asks_for_the_same_confirmation_again",
        ),
        pytest.param(
            [_agent_message(_call("a"))],
            _user_message(),
            [],
            [],
            id="text_answers_a_question",
        ),
        pytest.param(
            [_agent_message(_confirm("a", "Ann"))],
            _user_message(),
            [],
            ["a"],
            id="text_does_not_confirm",
        ),
        pytest.param(
            [_agent_message(_confirm("a", "Ann"))],
            _user_message(),
            [_confirm("b", "Ann Smith")],
            ["b"],
            id="text_corrects_a_request",
        ),
        pytest.param(
            [_user_message(), _agent_message(), _user_message()],
            _user_message(),
            [],
            [],
            id="nothing_asked",
        ),
    ],
)
def test_keep_open_calls(
    history: list[Message],
    message: Message,
    run_calls: list[Part],
    expected: list[str],
) -> None:
  """A task stays paused for the calls that its caller has not answered."""
  run_message = _agent_message(*run_calls)

  status = keep_open_calls(
      _final_event(
          _compat.TS_INPUT_REQUIRED if run_calls else _compat.TS_COMPLETED,
          run_message if run_calls else None,
      ),
      _context(*history, message),
      long_running_calls(run_message),
  ).status

  assert list(long_running_calls(status.message)) == expected
  assert status.state == (
      _compat.TS_INPUT_REQUIRED if expected else _compat.TS_COMPLETED
  )


def test_keep_open_calls_leaves_a_failed_task_failed() -> None:
  """An unanswered call does not hide that the run failed."""
  context = _context(_agent_message(_call("a"), _call("b")), _user_message("a"))
  final_event = _final_event(_compat.TS_FAILED)

  assert keep_open_calls(final_event, context, {}) is final_event


def test_keep_open_calls_reports_an_open_credential_request() -> None:
  """A task that still waits for a sign-in reports that it needs one."""
  sign_in = _call("b", REQUEST_EUC_FUNCTION_CALL_NAME)
  context = _context(_agent_message(_call("a"), sign_in), _user_message("a"))

  status = keep_open_calls(
      _final_event(_compat.TS_COMPLETED), context, {}
  ).status

  assert status.state == _compat.TS_AUTH_REQUIRED
