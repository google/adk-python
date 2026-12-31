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

from unittest import IsolatedAsyncioTestCase
from unittest.mock import Mock

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.llm_agent import LlmAgent
from google.adk.agents.run_config import RunConfig
from google.adk.agents.run_config import StreamingMode
from google.adk.apps.app import App
from google.adk.apps.app import ResumabilityConfig
from google.adk.features import FeatureName
from google.adk.features._feature_registry import temporary_feature_override
from google.adk.models.google_llm import Gemini
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins import ReflectAndRetryToolPlugin
from google.adk.plugins._reflect_retry_model_plugin import REFLECT_AND_RETRY_RESPONSE_TYPE
from google.adk.plugins._reflect_retry_model_plugin import ReflectAndRetryModelPlugin
from google.adk.plugins._reflect_retry_model_plugin import RESERVED_TOOL_CALL_ERROR_TYPE
from google.adk.plugins._reflect_retry_model_plugin import TrackingScope
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.long_running_tool import LongRunningFunctionTool
from google.adk.tools.tool_context import ToolContext
from google.genai import Client
from google.genai import types
import pytest

from .. import testing_utils


class TestReflectAndRetryModelPlugin(IsolatedAsyncioTestCase):
  """Tests for model error handling in the ReflectAndRetryModelPlugin."""

  async def test_plugin_initialization_default(self):
    """Test plugin initialization with default parameters for model errors."""
    plugin = ReflectAndRetryModelPlugin()

    self.assertEqual(plugin.name, "reflect_retry_model_plugin")
    self.assertEqual(plugin.max_retries, 3)
    self.assertIs(plugin.throw_exception_if_retry_exceeded, True)
    self.assertEqual(plugin.scope, TrackingScope.INVOCATION)
    self.assertEqual(
        plugin.on_model_errors,
        [types.FinishReason.MALFORMED_FUNCTION_CALL],
    )

  async def test_validate_model_errors_ensures_finish_reason_types(self):
    """Checks that input model errors must all be of type FinishReason."""
    valid_reasons = [
        types.FinishReason.MALFORMED_FUNCTION_CALL,
        types.FinishReason.SAFETY,
    ]
    plugin = ReflectAndRetryModelPlugin(on_model_errors=valid_reasons)
    self.assertEqual(plugin.on_model_errors, valid_reasons)

    with self.assertRaises(ValueError):
      ReflectAndRetryModelPlugin(
          on_model_errors=[
              types.FinishReason.MALFORMED_FUNCTION_CALL,
              "NOT_A_FINISH_REASON",
          ]
      )

  async def test_adk_handle_model_error_format(self):
    """Checks the function call / response format of the tool."""
    plugin = ReflectAndRetryModelPlugin()
    result = plugin.adk_handle_model_error(
        response_type=REFLECT_AND_RETRY_RESPONSE_TYPE,
        error_type="TEST_ERROR_TYPE",
        error_details="TEST_ERROR_DETAILS",
        finish_reason=types.FinishReason.MALFORMED_FUNCTION_CALL,
        retry_count=1,
    )
    self.assertIsInstance(result, dict)
    self.assertIn("reflection_guidance", result)

  async def test_check_for_model_error_uses_input_model_errors(self):
    """Checks that _check_for_model_error correctly identifies errors in the configured on_model_errors list."""
    plugin = ReflectAndRetryModelPlugin(
        on_model_errors=[
            types.FinishReason.MALFORMED_FUNCTION_CALL,
            types.FinishReason.SAFETY,
        ]
    )

    response_safety = LlmResponse(
        error_code=types.FinishReason.SAFETY,
        finish_reason=types.FinishReason.SAFETY,
    )
    response_malformed = LlmResponse(
        error_code=types.FinishReason.MALFORMED_FUNCTION_CALL,
        finish_reason=types.FinishReason.MALFORMED_FUNCTION_CALL,
    )

    self.assertTrue(plugin._check_for_model_error(llm_response=response_safety))
    self.assertTrue(
        plugin._check_for_model_error(llm_response=response_malformed)
    )

    response_recitation = LlmResponse(
        error_code=types.FinishReason.RECITATION,
        finish_reason=types.FinishReason.RECITATION,
    )

    self.assertFalse(
        plugin._check_for_model_error(llm_response=response_recitation)
    )

  async def test_check_for_model_error_requires_error_code(self):
    """Checks that _check_for_model_error returns False if the response has no error code, even if the finish reason matches."""
    plugin = ReflectAndRetryModelPlugin()
    response = LlmResponse(
        finish_reason=types.FinishReason.MALFORMED_FUNCTION_CALL,
    )
    self.assertFalse(plugin._check_for_model_error(llm_response=response))

  async def test_get_model_name_from_context_success(self):
    """Checks that _get_model_name_from_context successfully retrieves the model name from a valid callback context with an LlmAgent."""
    mock_agent = Mock(spec=LlmAgent)
    mock_agent.canonical_model = Mock()
    mock_agent.canonical_model.model = "TEST_MODEL_NAME"

    mock_invocation_context = Mock()
    mock_invocation_context.agent = mock_agent

    mock_callback_context = Mock(spec=CallbackContext)
    mock_callback_context.get_invocation_context.return_value = (
        mock_invocation_context
    )

    plugin = ReflectAndRetryModelPlugin()
    model_name = plugin._get_model_name_from_context(
        callback_context=mock_callback_context
    )
    self.assertEqual(model_name, "TEST_MODEL_NAME")

  async def test_get_model_name_from_context_requires_llm_agent(self):
    """Checks that _get_model_name_from_context raises ValueError if the agent in context is not an LlmAgent."""
    mock_agent = Mock(spec=BaseAgent)

    mock_invocation_context = Mock(spec=InvocationContext)
    mock_invocation_context.agent = mock_agent

    mock_callback_context = Mock(spec=CallbackContext)
    mock_callback_context.get_invocation_context.return_value = (
        mock_invocation_context
    )

    plugin = ReflectAndRetryModelPlugin()
    with self.assertRaises(ValueError):
      plugin._get_model_name_from_context(
          callback_context=mock_callback_context
      )

  async def test_before_model_callback_adds_reflect_tool_to_llm_request(self):
    """Checks that before_model_callback adds adk_handle_model_error to llm_request.tools_dict."""
    mock_callback_context = Mock(spec=CallbackContext)
    llm_request = LlmRequest()

    plugin = ReflectAndRetryModelPlugin()
    response = await plugin.before_model_callback(
        callback_context=mock_callback_context,
        llm_request=llm_request,
    )

    self.assertIsNone(response)
    self.assertIn(
        ReflectAndRetryModelPlugin.adk_handle_model_error.__name__,
        llm_request.tools_dict,
    )
    tool = llm_request.tools_dict[
        ReflectAndRetryModelPlugin.adk_handle_model_error.__name__
    ]
    self.assertIsInstance(tool, FunctionTool)

  async def test_after_model_callback_retries_on_malformed_call(self):
    """Test that a retry tool call is returned on a malformed function call"""
    mock_agent = Mock(spec=LlmAgent)
    mock_agent.canonical_model = Mock()
    mock_agent.canonical_model.model = "TEST_MODEL_NAME"

    mock_invocation_context = Mock()
    mock_invocation_context.agent = mock_agent
    mock_invocation_context.invocation_id = "TEST_INVOCATION_ID"

    mock_callback_context = Mock(spec=CallbackContext)
    mock_callback_context.get_invocation_context.return_value = (
        mock_invocation_context
    )

    plugin = ReflectAndRetryModelPlugin(
        on_model_errors=[types.FinishReason.MALFORMED_FUNCTION_CALL]
    )

    llm_response = LlmResponse(
        error_code=types.FinishReason.MALFORMED_FUNCTION_CALL,
        error_message="TEST_ERROR_MESSAGE",
        finish_reason=types.FinishReason.MALFORMED_FUNCTION_CALL,
    )

    response = await plugin.after_model_callback(
        callback_context=mock_callback_context,
        llm_response=llm_response,
    )

    self.assertIsNotNone(response)
    self.assertIsNone(response.error_code)
    self.assertIsNotNone(response.content)
    self.assertEqual(len(response.content.parts), 1)
    part = response.content.parts[0]
    self.assertIsNotNone(part.function_call)
    self.assertEqual(
        part.function_call.name,
        ReflectAndRetryModelPlugin.adk_handle_model_error.__name__,
    )
    self.assertEqual(
        part.function_call.args["finish_reason"],
        types.FinishReason.MALFORMED_FUNCTION_CALL.value,
    )

  async def test_after_model_callback_can_perform_multiple_retries(self):
    """Checks that after_model_callback increments the retry count for consecutive model errors."""
    mock_agent = Mock(spec=LlmAgent)
    mock_agent.canonical_model = Mock()
    mock_agent.canonical_model.model = "TEST_MODEL_NAME"

    mock_invocation_context = Mock()
    mock_invocation_context.agent = mock_agent
    mock_invocation_context.invocation_id = "TEST_INVOCATION_ID"

    mock_callback_context = Mock(spec=CallbackContext)
    mock_callback_context.get_invocation_context.return_value = (
        mock_invocation_context
    )

    plugin = ReflectAndRetryModelPlugin(max_retries=3)

    llm_response = LlmResponse(
        error_code=types.FinishReason.MALFORMED_FUNCTION_CALL,
        error_message="TEST_ERROR_MESSAGE",
        finish_reason=types.FinishReason.MALFORMED_FUNCTION_CALL,
    )

    response1 = await plugin.after_model_callback(
        callback_context=mock_callback_context,
        llm_response=llm_response,
    )
    self.assertEqual(
        response1.content.parts[0].function_call.args["retry_count"], 1
    )

    response2 = await plugin.after_model_callback(
        callback_context=mock_callback_context,
        llm_response=llm_response,
    )
    self.assertEqual(
        response2.content.parts[0].function_call.args["retry_count"], 2
    )

    response3 = await plugin.after_model_callback(
        callback_context=mock_callback_context,
        llm_response=llm_response,
    )
    self.assertEqual(
        response3.content.parts[0].function_call.args["retry_count"], 3
    )

  async def test_after_model_callback_returns_none_when_retry_limit_reached(
      self,
  ):
    """Checks that after_model_callback returns None when retry limit is reached and throw_exception_if_retry_exceeded is False so later callbacks still run."""
    mock_agent = Mock(spec=LlmAgent)
    mock_agent.canonical_model = Mock()
    mock_agent.canonical_model.model = "TEST_MODEL_NAME"

    mock_invocation_context = Mock()
    mock_invocation_context.agent = mock_agent
    mock_invocation_context.invocation_id = "TEST_INVOCATION_ID"

    mock_callback_context = Mock(spec=CallbackContext)
    mock_callback_context.get_invocation_context.return_value = (
        mock_invocation_context
    )

    plugin = ReflectAndRetryModelPlugin(
        max_retries=1, throw_exception_if_retry_exceeded=False
    )

    llm_response = LlmResponse(
        error_code=types.FinishReason.MALFORMED_FUNCTION_CALL,
        error_message="TEST_ERROR_MESSAGE",
        finish_reason=types.FinishReason.MALFORMED_FUNCTION_CALL,
    )

    response1 = await plugin.after_model_callback(
        callback_context=mock_callback_context,
        llm_response=llm_response,
    )
    self.assertIsNotNone(response1)

    response2 = await plugin.after_model_callback(
        callback_context=mock_callback_context,
        llm_response=llm_response,
    )
    self.assertIsNone(response2)
    self.assertEqual(
        llm_response.error_code, types.FinishReason.MALFORMED_FUNCTION_CALL
    )
    self.assertEqual(llm_response.error_message, "TEST_ERROR_MESSAGE")
    self.assertEqual(
        llm_response.finish_reason, types.FinishReason.MALFORMED_FUNCTION_CALL
    )

  async def test_after_model_callback_throws_when_retry_limit_reached(self):
    """Checks that after_model_callback raises an Exception when retry limit is reached and throw_exception_if_retry_exceeded is True."""
    mock_agent = Mock(spec=LlmAgent)
    mock_agent.canonical_model = Mock()
    mock_agent.canonical_model.model = "TEST_MODEL_NAME"

    mock_invocation_context = Mock()
    mock_invocation_context.agent = mock_agent
    mock_invocation_context.invocation_id = "TEST_INVOCATION_ID"

    mock_callback_context = Mock(spec=CallbackContext)
    mock_callback_context.get_invocation_context.return_value = (
        mock_invocation_context
    )

    plugin = ReflectAndRetryModelPlugin(
        max_retries=1, throw_exception_if_retry_exceeded=True
    )

    llm_response = LlmResponse(
        error_code=types.FinishReason.MALFORMED_FUNCTION_CALL,
        error_message="TEST_ERROR_MESSAGE",
        finish_reason=types.FinishReason.MALFORMED_FUNCTION_CALL,
    )

    response1 = await plugin.after_model_callback(
        callback_context=mock_callback_context,
        llm_response=llm_response,
    )
    self.assertIsNotNone(response1)

    with self.assertRaises(RuntimeError):
      await plugin.after_model_callback(
          callback_context=mock_callback_context,
          llm_response=llm_response,
      )

  async def test_after_model_callback_resets_retry_limit_upon_success(self):
    """Checks that a successful model response resets the failure counter for the model."""
    mock_agent = Mock(spec=LlmAgent)
    mock_agent.canonical_model = Mock()
    mock_agent.canonical_model.model = "TEST_MODEL_NAME"

    mock_invocation_context = Mock()
    mock_invocation_context.agent = mock_agent
    mock_invocation_context.invocation_id = "TEST_INVOCATION_ID"

    mock_callback_context = Mock(spec=CallbackContext)
    mock_callback_context.get_invocation_context.return_value = (
        mock_invocation_context
    )

    plugin = ReflectAndRetryModelPlugin(max_retries=3)

    llm_response_error = LlmResponse(
        error_code=types.FinishReason.MALFORMED_FUNCTION_CALL,
        error_message="TEST_ERROR_MESSAGE",
        finish_reason=types.FinishReason.MALFORMED_FUNCTION_CALL,
    )
    llm_response_success = LlmResponse()

    response1 = await plugin.after_model_callback(
        callback_context=mock_callback_context,
        llm_response=llm_response_error,
    )
    self.assertEqual(
        response1.content.parts[0].function_call.args["retry_count"], 1
    )

    response2 = await plugin.after_model_callback(
        callback_context=mock_callback_context,
        llm_response=llm_response_error,
    )
    self.assertEqual(
        response2.content.parts[0].function_call.args["retry_count"], 2
    )

    response_success = await plugin.after_model_callback(
        callback_context=mock_callback_context,
        llm_response=llm_response_success,
    )
    self.assertIsNone(response_success)

    response2 = await plugin.after_model_callback(
        callback_context=mock_callback_context,
        llm_response=llm_response_error,
    )
    self.assertEqual(
        response2.content.parts[0].function_call.args["retry_count"], 1
    )

  async def test_after_model_callback_intercepts_reserved_tool_call(self):
    """Checks that after_model_callback intercepts direct calls to reserved tool."""
    mock_agent = Mock(spec=LlmAgent)
    mock_agent.canonical_model = Mock()
    mock_agent.canonical_model.model = "TEST_MODEL_NAME"

    mock_invocation_context = Mock()
    mock_invocation_context.agent = mock_agent
    mock_invocation_context.invocation_id = "TEST_INVOCATION_ID"

    mock_callback_context = Mock(spec=CallbackContext)
    mock_callback_context.get_invocation_context.return_value = (
        mock_invocation_context
    )

    plugin = ReflectAndRetryModelPlugin(max_retries=3)

    # Simulate model response containing a call to adk_handle_model_error
    llm_response = LlmResponse(
        content=types.Content(
            role="model",
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        name=ReflectAndRetryModelPlugin.adk_handle_model_error.__name__,
                        args={
                            "response_type": REFLECT_AND_RETRY_RESPONSE_TYPE,
                            "error_type": "TEST_ERROR_TYPE",
                            "error_details": "TEST_ERROR_MESSAGE",
                            "finish_reason": (
                                types.FinishReason.MALFORMED_FUNCTION_CALL
                            ),
                            "retry_count": 1,
                        },
                    )
                )
            ],
        ),
    )

    response = await plugin.after_model_callback(
        callback_context=mock_callback_context,
        llm_response=llm_response,
    )

    self.assertIsNotNone(response)
    self.assertEqual(
        response.content.parts[0].function_call.name,
        ReflectAndRetryModelPlugin.adk_handle_model_error.__name__,
    )
    # Check that the arguments were overwritten by the plugin
    self.assertEqual(
        response.content.parts[0].function_call.args["error_type"],
        RESERVED_TOOL_CALL_ERROR_TYPE,
    )
    self.assertEqual(
        response.content.parts[0].function_call.args["retry_count"], 1
    )

  async def test_after_model_callback_mutates_response_when_reserved_tool_call_limit_reached(
      self,
  ):
    """Checks that after_model_callback converts the response in place and returns None when reserved tool call limit is reached and throw_exception_if_retry_exceeded is False."""
    mock_agent = Mock(spec=LlmAgent)
    mock_agent.canonical_model = Mock()
    mock_agent.canonical_model.model = "TEST_MODEL_NAME"

    mock_invocation_context = Mock()
    mock_invocation_context.agent = mock_agent
    mock_invocation_context.invocation_id = "TEST_INVOCATION_ID"

    mock_callback_context = Mock(spec=CallbackContext)
    mock_callback_context.get_invocation_context.return_value = (
        mock_invocation_context
    )

    plugin = ReflectAndRetryModelPlugin(
        max_retries=1, throw_exception_if_retry_exceeded=False
    )

    # Simulate model response containing a call to adk_handle_model_error
    llm_response = LlmResponse(
        content=types.Content(
            role="model",
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        name=ReflectAndRetryModelPlugin.adk_handle_model_error.__name__,
                        args={
                            "response_type": REFLECT_AND_RETRY_RESPONSE_TYPE,
                            "error_type": "TEST_ERROR_TYPE",
                            "error_details": "TEST_ERROR_MESSAGE",
                            "finish_reason": (
                                types.FinishReason.MALFORMED_FUNCTION_CALL
                            ),
                            "retry_count": 1,
                        },
                    )
                )
            ],
        ),
        finish_reason=types.FinishReason.STOP,
        partial=False,
    )

    # First call (1st failure) -> should retry (returns tool call)
    response1 = await plugin.after_model_callback(
        callback_context=mock_callback_context,
        llm_response=llm_response,
    )
    self.assertIsNotNone(response1)
    self.assertEqual(
        response1.content.parts[0].function_call.name,
        ReflectAndRetryModelPlugin.adk_handle_model_error.__name__,
    )

    # Second call (2nd failure) -> limit exceeded -> mutates in place and returns None
    response2 = await plugin.after_model_callback(
        callback_context=mock_callback_context,
        llm_response=llm_response,
    )
    self.assertIsNone(response2)
    self.assertEqual(llm_response.error_code, RESERVED_TOOL_CALL_ERROR_TYPE)
    self.assertEqual(
        llm_response.error_message,
        "Model attempted to call reserved tool and retry limit was exceeded.",
    )
    self.assertIsNone(llm_response.content)
    self.assertIsNone(llm_response.finish_reason)
    self.assertIs(llm_response.partial, False)
    self.assertEqual(llm_response.get_function_calls(), [])

  async def test_different_models_have_separate_retry_counters(self):
    """Checks that different models maintain separate retry counters within the same invocation."""
    mock_agent_gemini = Mock(spec=LlmAgent)
    mock_agent_gemini.canonical_model = Mock()
    mock_agent_gemini.canonical_model.model = "gemini-2.5-pro"

    mock_agent_claude = Mock(spec=LlmAgent)
    mock_agent_claude.canonical_model = Mock()
    mock_agent_claude.canonical_model.model = "claude-3-5-sonnet"

    mock_ctx_gemini = Mock(spec=CallbackContext)
    mock_inv_gemini = Mock()
    mock_inv_gemini.agent = mock_agent_gemini
    mock_inv_gemini.invocation_id = "INVOCATION_SAME"
    mock_ctx_gemini.get_invocation_context.return_value = mock_inv_gemini

    mock_ctx_claude = Mock(spec=CallbackContext)
    mock_inv_claude = Mock()
    mock_inv_claude.agent = mock_agent_claude
    mock_inv_claude.invocation_id = "INVOCATION_SAME"
    mock_ctx_claude.get_invocation_context.return_value = mock_inv_claude

    plugin = ReflectAndRetryModelPlugin(max_retries=5)
    llm_response = LlmResponse(
        error_code=types.FinishReason.MALFORMED_FUNCTION_CALL,
        error_message="TEST_ERROR",
        finish_reason=types.FinishReason.MALFORMED_FUNCTION_CALL,
    )

    # First failure on Gemini -> count is 1
    resp_gemini_1 = await plugin.after_model_callback(
        callback_context=mock_ctx_gemini, llm_response=llm_response
    )
    self.assertEqual(
        resp_gemini_1.content.parts[0].function_call.args["retry_count"], 1
    )

    # First failure on Claude -> count should start fresh at 1 (separate model counter!)
    resp_claude_1 = await plugin.after_model_callback(
        callback_context=mock_ctx_claude, llm_response=llm_response
    )
    self.assertEqual(
        resp_claude_1.content.parts[0].function_call.args["retry_count"], 1
    )

    # Second failure on Gemini -> count increments to 2 for Gemini
    resp_gemini_2 = await plugin.after_model_callback(
        callback_context=mock_ctx_gemini, llm_response=llm_response
    )
    self.assertEqual(
        resp_gemini_2.content.parts[0].function_call.args["retry_count"], 2
    )

  async def test_invocation_tracking_scope_for_models(self):
    """Checks that TrackingScope.INVOCATION isolates failure counts between different invocations for models."""
    mock_agent = Mock(spec=LlmAgent)
    mock_agent.canonical_model = Mock()
    mock_agent.canonical_model.model = "TEST_MODEL_NAME"

    mock_inv_1 = Mock()
    mock_inv_1.agent = mock_agent
    mock_inv_1.invocation_id = "INVOCATION_1"

    mock_inv_2 = Mock()
    mock_inv_2.agent = mock_agent
    mock_inv_2.invocation_id = "INVOCATION_2"

    mock_ctx_1 = Mock(spec=CallbackContext)
    mock_ctx_1.get_invocation_context.return_value = mock_inv_1

    mock_ctx_2 = Mock(spec=CallbackContext)
    mock_ctx_2.get_invocation_context.return_value = mock_inv_2

    plugin = ReflectAndRetryModelPlugin(
        max_retries=5, tracking_scope=TrackingScope.INVOCATION
    )

    llm_response = LlmResponse(
        error_code=types.FinishReason.MALFORMED_FUNCTION_CALL,
        error_message="TEST_ERROR",
        finish_reason=types.FinishReason.MALFORMED_FUNCTION_CALL,
    )

    # First failure on invocation 1 -> count is 1
    resp1 = await plugin.after_model_callback(
        callback_context=mock_ctx_1, llm_response=llm_response
    )
    self.assertEqual(
        resp1.content.parts[0].function_call.args["retry_count"], 1
    )

    # First failure on invocation 2 -> count is ALSO 1 (isolated scope)
    resp2 = await plugin.after_model_callback(
        callback_context=mock_ctx_2, llm_response=llm_response
    )
    self.assertEqual(
        resp2.content.parts[0].function_call.args["retry_count"], 1
    )

    # Second failure on invocation 1 -> increments invocation 1's counter to 2
    resp3 = await plugin.after_model_callback(
        callback_context=mock_ctx_1, llm_response=llm_response
    )
    self.assertEqual(
        resp3.content.parts[0].function_call.args["retry_count"], 2
    )

  async def test_global_tracking_scope_for_models(self):
    """Checks that TrackingScope.GLOBAL shares failure counts across different invocations for models."""
    mock_agent = Mock(spec=LlmAgent)
    mock_agent.canonical_model = Mock()
    mock_agent.canonical_model.model = "TEST_MODEL_NAME"

    mock_inv_1 = Mock()
    mock_inv_1.agent = mock_agent
    mock_inv_1.invocation_id = "INVOCATION_1"

    mock_inv_2 = Mock()
    mock_inv_2.agent = mock_agent
    mock_inv_2.invocation_id = "INVOCATION_2"

    mock_ctx_1 = Mock(spec=CallbackContext)
    mock_ctx_1.get_invocation_context.return_value = mock_inv_1

    mock_ctx_2 = Mock(spec=CallbackContext)
    mock_ctx_2.get_invocation_context.return_value = mock_inv_2

    plugin = ReflectAndRetryModelPlugin(
        max_retries=5, tracking_scope=TrackingScope.GLOBAL
    )

    llm_response = LlmResponse(
        error_code=types.FinishReason.MALFORMED_FUNCTION_CALL,
        error_message="TEST_ERROR",
        finish_reason=types.FinishReason.MALFORMED_FUNCTION_CALL,
    )

    # First failure on invocation 1
    resp1 = await plugin.after_model_callback(
        callback_context=mock_ctx_1, llm_response=llm_response
    )
    self.assertEqual(
        resp1.content.parts[0].function_call.args["retry_count"], 1
    )

    # Second failure on invocation 2 should increment to 2 (shared global scope)
    resp2 = await plugin.after_model_callback(
        callback_context=mock_ctx_2, llm_response=llm_response
    )
    self.assertEqual(
        resp2.content.parts[0].function_call.args["retry_count"], 2
    )

  async def test_invocation_scope_counts_are_dropped_after_each_run(
      self,
  ) -> None:
    """Invocation-scoped model failure counts do not outlive the run."""
    plugin = ReflectAndRetryModelPlugin(max_retries=2)
    malformed = LlmResponse(
        error_code=types.FinishReason.MALFORMED_FUNCTION_CALL,
        error_message="TEST_ERROR",
        finish_reason=types.FinishReason.MALFORMED_FUNCTION_CALL,
    )
    done = LlmResponse(
        content=types.Content(role="model", parts=[types.Part(text="done")])
    )
    mock_model = testing_utils.MockModel.create(
        responses=[malformed, done, malformed, done]
    )
    agent = LlmAgent(name="root_agent", model=mock_model)
    runner = testing_utils.TestInMemoryRunner(agent=agent, plugins=[plugin])

    for _ in range(2):
      await runner.run_async_with_new_session("go")

    self.assertEqual(plugin._tracker._scoped_failure_counters, {})

  async def test_invocation_scope_counts_are_dropped_when_the_run_fails(
      self,
  ) -> None:
    """Model failure counts are dropped when a later tool error ends the run."""
    plugin = ReflectAndRetryModelPlugin(max_retries=2)
    malformed = LlmResponse(
        error_code=types.FinishReason.MALFORMED_FUNCTION_CALL,
        error_message="TEST_ERROR",
        finish_reason=types.FinishReason.MALFORMED_FUNCTION_CALL,
    )

    def failing_tool() -> dict[str, str]:
      """A tool that always fails."""
      raise ValueError("tool failed")

    call_failing_tool = LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part.from_function_call(name="failing_tool", args={})],
        )
    )
    mock_model = testing_utils.MockModel.create(
        responses=[malformed, call_failing_tool]
    )
    agent = LlmAgent(name="root_agent", model=mock_model, tools=[failing_tool])
    runner = testing_utils.TestInMemoryRunner(agent=agent, plugins=[plugin])

    with self.assertRaises(ValueError):
      await runner.run_async_with_new_session("go")

    self.assertEqual(plugin._tracker._scoped_failure_counters, {})

  async def test_invocation_scope_is_kept_while_paused(self) -> None:
    """A paused invocation keeps its scope until the resumed run ends."""
    plugin = ReflectAndRetryModelPlugin(max_retries=1)
    malformed = LlmResponse(
        error_code=types.FinishReason.MALFORMED_FUNCTION_CALL,
        error_message="TEST_ERROR",
        finish_reason=types.FinishReason.MALFORMED_FUNCTION_CALL,
    )

    def wait_for_approval() -> None:
      """A long-running tool that leaves its call pending."""
      return None

    call_wait_for_approval = LlmResponse(
        content=types.Content(
            role="model",
            parts=[
                types.Part.from_function_call(name="wait_for_approval", args={})
            ],
        )
    )
    done = LlmResponse(
        content=types.Content(role="model", parts=[types.Part(text="done")])
    )
    mock_model = testing_utils.MockModel.create(
        responses=[malformed, call_wait_for_approval, done]
    )
    agent = LlmAgent(
        name="root_agent",
        model=mock_model,
        tools=[LongRunningFunctionTool(func=wait_for_approval)],
    )
    runner = testing_utils.InMemoryRunner(
        app=App(
            name="test_app",
            root_agent=agent,
            plugins=[plugin],
            resumability_config=ResumabilityConfig(is_resumable=True),
        )
    )

    paused_events = await runner.run_async("go")
    invocation_id = paused_events[0].invocation_id
    self.assertIn(invocation_id, plugin._tracker._scoped_failure_counters)

    approval_call = next(
        fc
        for event in paused_events
        for fc in event.get_function_calls()
        if fc.name == "wait_for_approval"
    )
    await runner.run_async(
        invocation_id=invocation_id,
        new_message=types.UserContent(
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id=approval_call.id,
                        name="wait_for_approval",
                        response={"approved": True},
                    )
                )
            ]
        ),
    )
    self.assertEqual(plugin._tracker._scoped_failure_counters, {})

  async def test_pending_long_running_tool_keeps_scope(self) -> None:
    """A run paused on a pending long-running call keeps its scope."""
    malformed = LlmResponse(
        error_code=types.FinishReason.MALFORMED_FUNCTION_CALL,
        error_message="TEST_ERROR",
        finish_reason=types.FinishReason.MALFORMED_FUNCTION_CALL,
    )
    done = LlmResponse(
        content=types.Content(role="model", parts=[types.Part(text="done")])
    )

    def pending_lro() -> dict[str, str]:
      """A long-running tool that reports a pending status."""
      return {"status": "pending"}

    call_pending_lro = LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part.from_function_call(name="pending_lro", args={})],
        )
    )
    plugin = ReflectAndRetryModelPlugin(max_retries=2)
    runner = testing_utils.InMemoryRunner(
        app=App(
            name="test_app",
            root_agent=LlmAgent(
                name="root_agent",
                model=testing_utils.MockModel.create(
                    responses=[malformed, call_pending_lro, done]
                ),
                tools=[LongRunningFunctionTool(func=pending_lro)],
            ),
            plugins=[plugin],
            resumability_config=ResumabilityConfig(is_resumable=True),
        )
    )
    events = await runner.run_async("go")
    self.assertIn(
        events[0].invocation_id, plugin._tracker._scoped_failure_counters
    )

  async def test_pause_in_non_resumable_app_keeps_scope(self) -> None:
    """A paused invocation in a non-resumable app keeps its scope."""
    malformed = LlmResponse(
        error_code=types.FinishReason.MALFORMED_FUNCTION_CALL,
        error_message="TEST_ERROR",
        finish_reason=types.FinishReason.MALFORMED_FUNCTION_CALL,
    )

    def wait_for_approval() -> None:
      """A long-running tool that leaves its call pending."""
      return None

    call_wait_for_approval = LlmResponse(
        content=types.Content(
            role="model",
            parts=[
                types.Part.from_function_call(name="wait_for_approval", args={})
            ],
        )
    )
    plugin = ReflectAndRetryModelPlugin(max_retries=2)
    runner = testing_utils.TestInMemoryRunner(
        agent=LlmAgent(
            name="root_agent",
            model=testing_utils.MockModel.create(
                responses=[malformed, call_wait_for_approval]
            ),
            tools=[LongRunningFunctionTool(func=wait_for_approval)],
        ),
        plugins=[plugin],
    )
    events = await runner.run_async_with_new_session("go")
    self.assertIn(
        events[0].invocation_id, plugin._tracker._scoped_failure_counters
    )

  async def test_long_running_tool_does_not_leak_scope(self) -> None:
    """Drops counts when a long-running tool fails or aborts."""
    malformed = LlmResponse(
        error_code=types.FinishReason.MALFORMED_FUNCTION_CALL,
        error_message="TEST_ERROR",
        finish_reason=types.FinishReason.MALFORMED_FUNCTION_CALL,
    )
    done = LlmResponse(
        content=types.Content(role="model", parts=[types.Part(text="done")])
    )

    def failing_lro() -> dict[str, str]:
      """A long-running tool that fails."""
      raise ValueError("lro failed")

    call_failing_lro = LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part.from_function_call(name="failing_lro", args={})],
        )
    )
    plugin_failed = ReflectAndRetryModelPlugin(max_retries=2)
    runner_failed = testing_utils.TestInMemoryRunner(
        agent=LlmAgent(
            name="root_agent",
            model=testing_utils.MockModel.create(
                responses=[malformed, call_failing_lro, done]
            ),
            tools=[LongRunningFunctionTool(func=failing_lro)],
        ),
        plugins=[plugin_failed, ReflectAndRetryToolPlugin(max_retries=2)],
    )
    await runner_failed.run_async_with_new_session("go")
    self.assertEqual(plugin_failed._tracker._scoped_failure_counters, {})

    def aborting_lro(tool_context: ToolContext) -> None:
      """A long-running tool that aborts the invocation while pending."""
      tool_context._invocation_context.abort()
      return None

    call_aborting_lro = LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part.from_function_call(name="aborting_lro", args={})],
        )
    )
    plugin_aborted = ReflectAndRetryModelPlugin(max_retries=2)
    runner_aborted = testing_utils.InMemoryRunner(
        app=App(
            name="test_app",
            root_agent=LlmAgent(
                name="root_agent",
                model=testing_utils.MockModel.create(
                    responses=[malformed, call_aborting_lro, done]
                ),
                tools=[LongRunningFunctionTool(func=aborting_lro)],
            ),
            plugins=[plugin_aborted],
            resumability_config=ResumabilityConfig(is_resumable=True),
        )
    )
    await runner_aborted.run_async("go")
    self.assertEqual(plugin_aborted._tracker._scoped_failure_counters, {})


_HANDLE_ERROR_TOOL = ReflectAndRetryModelPlugin.adk_handle_model_error.__name__
_MALFORMED = types.FinishReason.MALFORMED_FUNCTION_CALL
_RESERVED_PART = types.Part.from_function_call(name=_HANDLE_ERROR_TOOL, args={})


def _make_callback_context() -> Mock:
  ctx = Mock(spec=CallbackContext)
  ctx.get_invocation_context.return_value = Mock(
      agent=Mock(spec=LlmAgent, canonical_model=Mock(model="TEST_MODEL")),
      invocation_id="TEST_INVOCATION_ID",
  )
  return ctx


def _malformed_response(*, partial: bool) -> LlmResponse:
  return LlmResponse(
      error_code=_MALFORMED, finish_reason=_MALFORMED, partial=partial
  )


async def _yield_once(cand: types.Candidate):
  yield types.GenerateContentResponse(candidates=[cand])


@pytest.mark.parametrize(
    ("partial_response", "expected_error_type"),
    [
        pytest.param(
            _malformed_response(partial=True), _MALFORMED, id="model_error"
        ),
        pytest.param(
            LlmResponse(
                content=types.Content(role="model", parts=[_RESERVED_PART]),
                partial=True,
            ),
            RESERVED_TOOL_CALL_ERROR_TYPE,
            id="reserved_tool_call",
        ),
    ],
)
async def test_after_model_callback_counts_streamed_failure_once(
    partial_response: LlmResponse, expected_error_type: str
) -> None:
  """Partial failure chunks are ignored; only the completed response counts."""
  ctx = _make_callback_context()
  cb = ReflectAndRetryModelPlugin(max_retries=1).after_model_callback
  final_response = partial_response.model_copy(update={"partial": False})

  assert await cb(callback_context=ctx, llm_response=partial_response) is None
  result = await cb(callback_context=ctx, llm_response=final_response)

  fc = result.content.parts[0].function_call
  assert fc.args["error_type"] == expected_error_type
  assert fc.args["retry_count"] == 1


async def test_after_model_callback_partial_chunk_does_not_reset_retry_count():
  """Intermediate partial chunks do not reset the consecutive failure count."""
  ctx = _make_callback_context()
  cb = ReflectAndRetryModelPlugin(max_retries=3).after_model_callback
  error = _malformed_response(partial=False)
  partial_text = LlmResponse(
      content=types.Content(role="model", parts=[types.Part(text="partial")]),
      partial=True,
  )

  first = await cb(callback_context=ctx, llm_response=error)
  partial = await cb(callback_context=ctx, llm_response=partial_text)
  second = await cb(callback_context=ctx, llm_response=error)

  assert first.content.parts[0].function_call.args["retry_count"] == 1
  assert partial is None
  assert second.content.parts[0].function_call.args["retry_count"] == 2


@pytest.mark.parametrize(
    ("failing_turns", "throw_if_exceeded", "expected_outcome"),
    [
        pytest.param(1, True, "done", id="recovers_within_budget"),
        pytest.param(2, True, "raises", id="raises_when_budget_exhausted"),
        pytest.param(
            2, False, "error_event", id="returns_error_when_throw_disabled"
        ),
    ],
)
async def test_sse_streaming_malformed_function_call_retry_budget(
    failing_turns: int, throw_if_exceeded: bool, expected_outcome: str
) -> None:
  """Progressive SSE enforces exact max_retries=1 across recovery/exhaustion."""
  calls = {"n": 0}
  err_cand = types.Candidate(finish_reason=_MALFORMED, finish_message="bad")
  ok_cand = types.Candidate(
      content=types.Content(role="model", parts=[types.Part(text="done")]),
      finish_reason=types.FinishReason.STOP,
  )

  async def fake_stream(**_):
    calls["n"] += 1
    return _yield_once(err_cand if calls["n"] <= failing_turns else ok_cand)

  client = Client(api_key="fake-key")
  client.aio.models.generate_content_stream = fake_stream
  agent = LlmAgent(
      name="root_agent", model=Gemini(model="gemini-2.5-flash", client=client)
  )
  plugin = ReflectAndRetryModelPlugin(
      max_retries=1, throw_exception_if_retry_exceeded=throw_if_exceeded
  )
  runner = testing_utils.TestInMemoryRunner(
      app=App(name="InMemoryRunner", root_agent=agent, plugins=[plugin])
  )
  run_cfg = RunConfig(streaming_mode=StreamingMode.SSE)

  with temporary_feature_override(FeatureName.PROGRESSIVE_SSE_STREAMING, True):
    if expected_outcome == "raises":
      with pytest.raises(RuntimeError, match="retry limit has been exceeded"):
        await runner.run_async_with_new_session("hi", run_config=run_cfg)
      assert calls["n"] == 2
      return
    events = await runner.run_async_with_new_session("hi", run_config=run_cfg)

  reflections = []
  for e in events:
    reflections.extend(
        (e.partial, fc.args["retry_count"])
        for fc in e.get_function_calls()
        if fc.name == _HANDLE_ERROR_TOOL
    )
  assert calls["n"] == 2
  assert reflections == [(False, 1)]
  final_events = [e for e in events if not e.partial]
  if expected_outcome == "done":
    assert [
        e.content.parts[0].text
        for e in final_events
        if e.content and e.content.parts and e.content.parts[0].text
    ] == ["done"]
  else:
    assert [e.error_code for e in final_events if e.error_code] == [_MALFORMED]


class _MetadataStampPlugin(BasePlugin):
  """Stamps custom_metadata in after_model_callback like eval's intercepter."""

  def __init__(self) -> None:
    super().__init__(name="metadata_stamp_plugin")
    self.seen_error_codes: list[str | None] = []

  async def after_model_callback(
      self,
      *,
      callback_context: CallbackContext,
      llm_response: LlmResponse,
  ) -> LlmResponse | None:
    del callback_context
    self.seen_error_codes.append(llm_response.error_code)
    if llm_response.custom_metadata is None:
      llm_response.custom_metadata = {}
    llm_response.custom_metadata["stamped"] = True
    return None


@pytest.mark.parametrize(
    ("failure_responses", "expected_error_code"),
    [
        pytest.param(
            [
                _malformed_response(partial=False),
                _malformed_response(partial=False),
            ],
            _MALFORMED,
            id="model_error",
        ),
        pytest.param(
            [
                LlmResponse(
                    content=types.Content(role="model", parts=[_RESERVED_PART]),
                    finish_reason=types.FinishReason.STOP,
                ),
                LlmResponse(
                    content=types.Content(role="model", parts=[_RESERVED_PART]),
                    finish_reason=types.FinishReason.STOP,
                ),
            ],
            RESERVED_TOOL_CALL_ERROR_TYPE,
            id="reserved_tool_call",
        ),
    ],
)
async def test_exhausted_retry_allows_downstream_after_model_callbacks(
    failure_responses: list[LlmResponse],
    expected_error_code: str,
) -> None:
  """Exhaustion with throw=False does not short-circuit later plugins."""
  retry_plugin = ReflectAndRetryModelPlugin(
      max_retries=1, throw_exception_if_retry_exceeded=False
  )
  stamp_plugin = _MetadataStampPlugin()
  agent = LlmAgent(
      name="root_agent",
      model=testing_utils.MockModel.create(responses=failure_responses),
  )
  runner = testing_utils.TestInMemoryRunner(
      app=App(
          name="InMemoryRunner",
          root_agent=agent,
          plugins=[retry_plugin, stamp_plugin],
      )
  )

  events = await runner.run_async_with_new_session("go")

  last_event = events[-1]
  assert last_event.error_code == expected_error_code
  assert last_event.content is None
  assert last_event.get_function_calls() == []
  assert last_event.custom_metadata == {"stamped": True}
  assert stamp_plugin.seen_error_codes == [expected_error_code]
