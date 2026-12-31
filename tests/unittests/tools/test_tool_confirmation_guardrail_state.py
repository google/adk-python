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

"""Unit tests for typed guardrail_exit_state on ToolConfirmation (#8126)."""

from __future__ import annotations

import json

from google.adk.tools.tool_confirmation import GuardrailExitState
from google.adk.tools.tool_confirmation import ToolConfirmation
from pydantic import ValidationError
import pytest


def test_pass_exit_state():
  tc = ToolConfirmation(
      hint="Confirm SNAP intake lookup",
      confirmed=True,
      guardrail_exit_state=GuardrailExitState.PASS,
  )
  assert tc.guardrail_exit_state is GuardrailExitState.PASS
  assert tc.model_dump(by_alias=True)["guardrailExitState"] == "PASS"


def test_degrade_exit_state():
  tc = ToolConfirmation(
      hint="Downgraded to read-only eligibility estimate",
      confirmed=True,
      payload={"mode": "read_only"},
      guardrail_exit_state=GuardrailExitState.DEGRADE,
  )
  assert tc.guardrail_exit_state is GuardrailExitState.DEGRADE
  assert tc.confirmed is True


def test_veto_exit_state():
  tc = ToolConfirmation(
      hint="Blocked: missing applicant consent for SSI disclosure",
      confirmed=False,
      guardrail_exit_state=GuardrailExitState.VETO,
  )
  assert tc.guardrail_exit_state is GuardrailExitState.VETO
  assert tc.confirmed is False


def test_overridden_exit_state_preserves_audit_trail():
  tc = ToolConfirmation(
      hint="Caseworker override applied for GA emergency disbursement",
      confirmed=True,
      guardrail_exit_state=GuardrailExitState.OVERRIDDEN,
  )
  assert tc.guardrail_exit_state is GuardrailExitState.OVERRIDDEN
  assert tc.guardrail_exit_state is not None


def test_legacy_record_without_guardrail_exit_state():
  tc = ToolConfirmation.model_validate(
      {"hint": "Legacy approval", "confirmed": True}
  )
  assert tc.guardrail_exit_state is None


def test_from_response_dict_accepts_camel_and_snake_case():
  wrapped = {
      "response": json.dumps({
          "confirmed": True,
          "guardrailExitState": "DEGRADE",
      })
  }
  tc_camel = ToolConfirmation.from_response_dict(wrapped)
  assert tc_camel.guardrail_exit_state is GuardrailExitState.DEGRADE

  tc_snake = ToolConfirmation.from_response_dict(
      {"confirmed": False, "guardrail_exit_state": "VETO"}
  )
  assert tc_snake.guardrail_exit_state is GuardrailExitState.VETO


def test_invalid_guardrail_exit_state_rejected():
  with pytest.raises(ValidationError):
    ToolConfirmation(
        confirmed=True,
        guardrail_exit_state="UNKNOWN_VERDICT",  # type: ignore[arg-type]
    )
