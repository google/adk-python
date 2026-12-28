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

"""Shared constants for the function call names ADK itself puts on the wire.

Covers the synthetic client and HITL calls, the framework tools' own names, and
the reserved set a user tool is not allowed to take over.
"""

from __future__ import annotations

AF_FUNCTION_CALL_ID_PREFIX = 'adk-'
OAUTH_CREDENTIAL_STATE_PREFIX = 'adk_oauth_credential:'
WORKFLOW_AUTH_INTERRUPT_PREFIX = 'wf_auth:'
REQUEST_EUC_FUNCTION_CALL_NAME = 'adk_request_credential'
REQUEST_CONFIRMATION_FUNCTION_CALL_NAME = 'adk_request_confirmation'
REQUEST_INPUT_FUNCTION_CALL_NAME = 'adk_request_input'
TRANSFER_TO_AGENT_FUNCTION_CALL_NAME = 'transfer_to_agent'
SET_MODEL_RESPONSE_FUNCTION_CALL_NAME = 'set_model_response'

CLIENT_FUNCTION_CALL_NAMES: frozenset[str] = frozenset({
    REQUEST_EUC_FUNCTION_CALL_NAME,
    REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
    REQUEST_INPUT_FUNCTION_CALL_NAME,
})

# Tool names the framework itself puts on the wire. A tool holding one of these
# is dispatched in place of the framework's own.
RESERVED_TOOL_NAMES: frozenset[str] = frozenset(
    CLIENT_FUNCTION_CALL_NAMES
    | {
        TRANSFER_TO_AGENT_FUNCTION_CALL_NAME,
        SET_MODEL_RESPONSE_FUNCTION_CALL_NAME,
    }
)
