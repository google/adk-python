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

from typing import Any
from unittest.mock import Mock

from a2a.types import Message
from google.adk.a2a import _compat
from google.adk.a2a.converters.utils import _get_adk_metadata_key
from google.adk.a2a.executor.task_result_aggregator import TaskResultAggregator
from google.adk.events._abort_events import _INVOCATION_ABORTED
import pytest


def create_test_message(text: str):
  """Helper function to create a test Message object."""
  return Message(
      message_id="test-msg",
      role=_compat.ROLE_AGENT,
      parts=[_compat.make_text_part(text)],
  )


class TestTaskResultAggregator:
  """Test suite for TaskResultAggregator class."""

  def setup_method(self):
    """Set up test fixtures."""
    self.aggregator = TaskResultAggregator()

  def test_initial_state(self):
    """Test the initial state of the aggregator."""
    assert self.aggregator.task_state == _compat.TS_WORKING
    assert self.aggregator.task_status_message is None

  def test_process_failed_event(self):
    """Test processing a failed event."""
    status_message = create_test_message("Failed to process")
    event = _compat.make_task_status_update_event(
        task_id="test-task",
        context_id="test-context",
        status=_compat.make_task_status(
            _compat.TS_FAILED, message=status_message
        ),
        final=True,
    )

    self.aggregator.process_event(event)
    assert self.aggregator.task_state == _compat.TS_FAILED
    assert self.aggregator.task_status_message == status_message
    # Verify the event state was modified to working
    assert event.status.state == _compat.TS_WORKING

  def test_process_auth_required_event(self):
    """Test processing an auth_required event."""
    status_message = create_test_message("Authentication needed")
    event = _compat.make_task_status_update_event(
        task_id="test-task",
        context_id="test-context",
        status=_compat.make_task_status(
            _compat.TS_AUTH_REQUIRED, message=status_message
        ),
        final=False,
    )

    self.aggregator.process_event(event)
    assert self.aggregator.task_state == _compat.TS_AUTH_REQUIRED
    assert self.aggregator.task_status_message == status_message
    # Verify the event state was modified to working
    assert event.status.state == _compat.TS_WORKING

  def test_process_input_required_event(self):
    """Test processing an input_required event."""
    status_message = create_test_message("Input required")
    event = _compat.make_task_status_update_event(
        task_id="test-task",
        context_id="test-context",
        status=_compat.make_task_status(
            _compat.TS_INPUT_REQUIRED, message=status_message
        ),
        final=False,
    )

    self.aggregator.process_event(event)
    assert self.aggregator.task_state == _compat.TS_INPUT_REQUIRED
    assert self.aggregator.task_status_message == status_message
    # Verify the event state was modified to working
    assert event.status.state == _compat.TS_WORKING

  def test_status_message_with_none_message(self):
    """Test that status message handles None message properly."""
    event = _compat.make_task_status_update_event(
        task_id="test-task",
        context_id="test-context",
        status=_compat.make_task_status(_compat.TS_FAILED, message=None),
        final=True,
    )

    self.aggregator.process_event(event)
    assert self.aggregator.task_state == _compat.TS_FAILED
    assert self.aggregator.task_status_message is None

  def test_priority_order_failed_over_auth(self):
    """Test that failed state takes priority over auth_required."""
    # First set auth_required
    auth_message = create_test_message("Auth required")
    auth_event = _compat.make_task_status_update_event(
        task_id="test-task",
        context_id="test-context",
        status=_compat.make_task_status(
            _compat.TS_AUTH_REQUIRED, message=auth_message
        ),
        final=False,
    )
    self.aggregator.process_event(auth_event)
    assert self.aggregator.task_state == _compat.TS_AUTH_REQUIRED
    assert self.aggregator.task_status_message == auth_message

    # Then process failed - should override
    failed_message = create_test_message("Failed")
    failed_event = _compat.make_task_status_update_event(
        task_id="test-task",
        context_id="test-context",
        status=_compat.make_task_status(
            _compat.TS_FAILED, message=failed_message
        ),
        final=True,
    )
    self.aggregator.process_event(failed_event)
    assert self.aggregator.task_state == _compat.TS_FAILED
    assert self.aggregator.task_status_message == failed_message

  def test_priority_order_auth_over_input(self):
    """Test that auth_required state takes priority over input_required."""
    # First set input_required
    input_message = create_test_message("Input needed")
    input_event = _compat.make_task_status_update_event(
        task_id="test-task",
        context_id="test-context",
        status=_compat.make_task_status(
            _compat.TS_INPUT_REQUIRED, message=input_message
        ),
        final=False,
    )
    self.aggregator.process_event(input_event)
    assert self.aggregator.task_state == _compat.TS_INPUT_REQUIRED
    assert self.aggregator.task_status_message == input_message

    # Then process auth_required - should override
    auth_message = create_test_message("Auth needed")
    auth_event = _compat.make_task_status_update_event(
        task_id="test-task",
        context_id="test-context",
        status=_compat.make_task_status(
            _compat.TS_AUTH_REQUIRED, message=auth_message
        ),
        final=False,
    )
    self.aggregator.process_event(auth_event)
    assert self.aggregator.task_state == _compat.TS_AUTH_REQUIRED
    assert self.aggregator.task_status_message == auth_message

  def test_ignore_non_status_update_events(self):
    """Test that non-TaskStatusUpdateEvent events are ignored."""
    mock_event = Mock()

    initial_state = self.aggregator.task_state
    initial_message = self.aggregator.task_status_message
    self.aggregator.process_event(mock_event)

    # State should remain unchanged
    assert self.aggregator.task_state == initial_state
    assert self.aggregator.task_status_message == initial_message

  def test_working_state_does_not_override_higher_priority(self):
    """Test that working state doesn't override higher priority states."""
    # First set failed state
    failed_message = create_test_message("Failure message")
    failed_event = _compat.make_task_status_update_event(
        task_id="test-task",
        context_id="test-context",
        status=_compat.make_task_status(
            _compat.TS_FAILED, message=failed_message
        ),
        final=True,
    )
    self.aggregator.process_event(failed_event)
    assert self.aggregator.task_state == _compat.TS_FAILED
    assert self.aggregator.task_status_message == failed_message

    # Then process working - should not override state and should not update message
    # because the current task state is not working
    working_event = _compat.make_task_status_update_event(
        task_id="test-task",
        context_id="test-context",
        status=_compat.make_task_status(_compat.TS_WORKING),
        final=False,
    )
    self.aggregator.process_event(working_event)
    assert self.aggregator.task_state == _compat.TS_FAILED
    # Working events don't update the status message when task state is not working
    assert self.aggregator.task_status_message == failed_message

  def test_status_message_priority_ordering(self):
    """Test that status messages follow the same priority ordering as states."""
    # Start with input_required
    input_message = create_test_message("Input message")
    input_event = _compat.make_task_status_update_event(
        task_id="test-task",
        context_id="test-context",
        status=_compat.make_task_status(
            _compat.TS_INPUT_REQUIRED, message=input_message
        ),
        final=False,
    )
    self.aggregator.process_event(input_event)
    assert self.aggregator.task_status_message == input_message

    # Override with auth_required
    auth_message = create_test_message("Auth message")
    auth_event = _compat.make_task_status_update_event(
        task_id="test-task",
        context_id="test-context",
        status=_compat.make_task_status(
            _compat.TS_AUTH_REQUIRED, message=auth_message
        ),
        final=False,
    )
    self.aggregator.process_event(auth_event)
    assert self.aggregator.task_status_message == auth_message

    # Override with failed
    failed_message = create_test_message("Failed message")
    failed_event = _compat.make_task_status_update_event(
        task_id="test-task",
        context_id="test-context",
        status=_compat.make_task_status(
            _compat.TS_FAILED, message=failed_message
        ),
        final=True,
    )
    self.aggregator.process_event(failed_event)
    assert self.aggregator.task_status_message == failed_message

    # Working should not override failed message because current task state is failed
    working_message = create_test_message("Working message")
    working_event = _compat.make_task_status_update_event(
        task_id="test-task",
        context_id="test-context",
        status=_compat.make_task_status(
            _compat.TS_WORKING, message=working_message
        ),
        final=False,
    )
    self.aggregator.process_event(working_event)
    # State should still be failed, and message should remain the failed message
    # because working events only update message when task state is working
    assert self.aggregator.task_state == _compat.TS_FAILED
    assert self.aggregator.task_status_message == failed_message

  def test_process_working_event_updates_message(self):
    """Test that working state events update the status message."""
    working_message = create_test_message("Working on task")
    event = _compat.make_task_status_update_event(
        task_id="test-task",
        context_id="test-context",
        status=_compat.make_task_status(
            _compat.TS_WORKING, message=working_message
        ),
        final=False,
    )

    self.aggregator.process_event(event)
    assert self.aggregator.task_state == _compat.TS_WORKING
    assert self.aggregator.task_status_message == working_message
    # Verify the event state was modified to working (should remain working)
    assert event.status.state == _compat.TS_WORKING

  def test_working_event_with_none_message(self):
    """Test that working state events handle None message properly."""
    event = _compat.make_task_status_update_event(
        task_id="test-task",
        context_id="test-context",
        status=_compat.make_task_status(_compat.TS_WORKING, message=None),
        final=False,
    )

    self.aggregator.process_event(event)
    assert self.aggregator.task_state == _compat.TS_WORKING
    assert self.aggregator.task_status_message is None

  def test_working_event_without_message_keeps_previous_message(self):
    """A working update with no message does not replace the last result."""
    result_message = create_test_message("Here is the answer")
    self.aggregator.process_event(
        _compat.make_task_status_update_event(
            task_id="test-task",
            context_id="test-context",
            status=_compat.make_task_status(
                _compat.TS_WORKING, message=result_message
            ),
            final=False,
        )
    )
    self.aggregator.process_event(
        _compat.make_task_status_update_event(
            task_id="test-task",
            context_id="test-context",
            status=_compat.make_task_status(_compat.TS_WORKING),
            final=False,
        )
    )

    assert self.aggregator.task_state == _compat.TS_WORKING
    assert self.aggregator.task_status_message == result_message

  def test_working_event_updates_message_regardless_of_state(self):
    """Test that working events update message only when current task state is working."""
    # First set auth_required state
    auth_message = create_test_message("Auth required")
    auth_event = _compat.make_task_status_update_event(
        task_id="test-task",
        context_id="test-context",
        status=_compat.make_task_status(
            _compat.TS_AUTH_REQUIRED, message=auth_message
        ),
        final=False,
    )
    self.aggregator.process_event(auth_event)
    assert self.aggregator.task_state == _compat.TS_AUTH_REQUIRED
    assert self.aggregator.task_status_message == auth_message

    # Then process working - should not update message because task state is not working
    working_message = create_test_message("Working on auth")
    working_event = _compat.make_task_status_update_event(
        task_id="test-task",
        context_id="test-context",
        status=_compat.make_task_status(
            _compat.TS_WORKING, message=working_message
        ),
        final=False,
    )
    self.aggregator.process_event(working_event)
    assert (
        self.aggregator.task_state == _compat.TS_AUTH_REQUIRED
    )  # State unchanged
    assert (
        self.aggregator.task_status_message == auth_message
    )  # Message unchanged because task state is not working

  def test_process_final_non_working_event_mutates_final_and_state(self):
    """Test that a final=True non-working event is mutated to final=False and state=TS_WORKING."""
    status_message = create_test_message("Failed")
    event = _compat.make_task_status_update_event(
        task_id="test-task",
        context_id="test-context",
        status=_compat.make_task_status(
            _compat.TS_FAILED, message=status_message
        ),
        final=True,
    )

    self.aggregator.process_event(event)

    # Aggregator should record the true state
    assert self.aggregator.task_state == _compat.TS_FAILED

    # Event itself must be mutated for the wire protocol
    assert event.status.state == _compat.TS_WORKING
    if hasattr(event, "final"):
      assert event.final is False


@pytest.mark.parametrize(
    "states",
    [
        [_compat.TS_CANCELED],
        [_compat.TS_FAILED, _compat.TS_CANCELED],
        [_compat.TS_CANCELED, _compat.TS_FAILED],
        [
            _compat.TS_FAILED,
            _compat.TS_CANCELED,
            _compat.TS_AUTH_REQUIRED,
            _compat.TS_INPUT_REQUIRED,
            _compat.TS_WORKING,
        ],
    ],
)
@pytest.mark.parametrize("canceled_via_failure", [False, True])
@pytest.mark.parametrize("has_message", [False, True])
@pytest.mark.parametrize("reconcile", [None, False, True])
def test_cancellation_overrides_failure_and_reconciliation(
    states: list[Any],
    has_message: bool,
    reconcile: bool | None,
    canceled_via_failure: bool,
) -> None:
  """Cancellation and its message survive later signals and failure reconciliation."""
  aggregator = TaskResultAggregator()
  cancel_message = create_test_message("Canceled") if has_message else None
  for state in states:
    message = (
        cancel_message
        if state == _compat.TS_CANCELED
        else create_test_message("Other status")
    )
    event = _compat.make_task_status_update_event(
        task_id="task",
        context_id="context",
        status=_compat.make_task_status(state, message=message),
        final=True,
    )
    if state == _compat.TS_CANCELED and canceled_via_failure:
      event.status.state = _compat.TS_FAILED
      _compat.set_event_metadata(
          event, {_get_adk_metadata_key("error_code"): _INVOCATION_ABORTED}
      )
    aggregator.process_event(event)
    assert event.status.state == _compat.TS_WORKING
    if hasattr(event, "final"):
      assert event.final is False
  if reconcile is not None:
    aggregator._keep_failures(
        [create_test_message("Unresolved")] if reconcile else []
    )

  assert aggregator.task_state == _compat.TS_CANCELED
  assert aggregator.task_status_message == cancel_message


@pytest.mark.parametrize(
    "state",
    [_compat.TS_WORKING, _compat.TS_INPUT_REQUIRED, _compat.TS_AUTH_REQUIRED],
)
def test_failure_reconciliation_preserves_non_canceled_state(
    state: Any,
) -> None:
  """Dropping recovered failures still restores the non-failure state and message."""
  aggregator = TaskResultAggregator()
  message = create_test_message("Pending")
  for signal, status_message in [
      (state, message),
      (_compat.TS_FAILED, create_test_message("Failed")),
  ]:
    aggregator.process_event(
        _compat.make_task_status_update_event(
            task_id="task",
            context_id="context",
            status=_compat.make_task_status(signal, message=status_message),
        )
    )
  aggregator._keep_failures([])

  assert aggregator.task_state == state
  assert aggregator.task_status_message == message
