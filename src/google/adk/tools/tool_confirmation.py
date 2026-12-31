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
from __future__ import annotations

from enum import Enum
import json
from typing import Any
from typing import Optional

from pydantic import alias_generators
from pydantic import BaseModel
from pydantic import ConfigDict


class GuardrailExitState(str, Enum):
  """Deterministic pre-execution guardrail verdict for a tool call.

  Records what the verifier concluded independently of any human approval:
    * ``PASS``: The pre-execution check approved the call.
    * ``DEGRADE``: Approved with constraints (e.g. narrowed parameters or
      downgraded to a read-only variant).
    * ``VETO``: The check blocked execution pre-call.
    * ``OVERRIDDEN``: A per-tool override bypassed the check (preserved in the
      audit trail rather than left empty).
  """

  PASS = "PASS"
  DEGRADE = "DEGRADE"
  VETO = "VETO"
  OVERRIDDEN = "OVERRIDDEN"


class ToolConfirmation(BaseModel):
  """Represents a tool confirmation configuration."""

  model_config = ConfigDict(
      extra="forbid",
      alias_generator=alias_generators.to_camel,
      populate_by_name=True,
  )
  """The pydantic model config."""

  hint: str = ""
  """The hint text for why the input is needed."""
  confirmed: bool = False
  """Whether the tool execution is confirmed."""
  payload: Optional[Any] = None
  """The custom data payload needed from the user to continue the flow.
  It should be JSON serializable."""
  guardrail_exit_state: Optional[GuardrailExitState] = None
  """Optional deterministic pre-execution guardrail verdict for this call."""

  @classmethod
  def from_response_dict(cls, response: dict[str, Any]) -> ToolConfirmation:
    """Parse ToolConfirmation from a function response dict.

    Handles both the direct dict format and the ``{'response': ...}``
    wrapper format, accepting a JSON string, bytes, or a parsed dict.
    None fields inside the wrapper fall back to the model defaults.
    """
    if response and len(response) == 1 and "response" in response:
      raw = response["response"]
      if isinstance(raw, (str, bytes, bytearray)):
        data = json.loads(raw)
      else:
        data = raw
      if isinstance(data, dict):
        data = {k: v for k, v in data.items() if v is not None}
      return cls.model_validate(data)
    return cls.model_validate(response)
