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

from google.adk.agents.callback_context import CallbackContext
from google.adk.evaluation import _retry_options_utils
from google.adk.models.llm_request import LlmRequest
from google.auth import exceptions as auth_exceptions
from google.genai import types
import pytest
import tenacity


def test_add_retry_options_with_default_request():
  request = LlmRequest()
  _retry_options_utils.add_default_retry_options_if_not_present(request)
  assert request.config.http_options is not None
  assert (
      request.config.http_options.retry_options
      == _retry_options_utils._DEFAULT_HTTP_RETRY_OPTIONS
  )


def test_add_retry_options_when_retry_options_is_none():
  request = LlmRequest()
  request.config.http_options = types.HttpOptions(retry_options=None)
  _retry_options_utils.add_default_retry_options_if_not_present(request)
  assert (
      request.config.http_options.retry_options
      == _retry_options_utils._DEFAULT_HTTP_RETRY_OPTIONS
  )


def test_add_retry_options_does_not_override_existing_options():
  my_retry_options = types.HttpRetryOptions(attempts=1)
  request = LlmRequest()
  request.config.http_options = types.HttpOptions(
      retry_options=my_retry_options
  )
  _retry_options_utils.add_default_retry_options_if_not_present(request)
  assert request.config.http_options.retry_options == my_retry_options


def test_add_retry_options_when_config_is_none():
  request = LlmRequest()
  request.config = None
  _retry_options_utils.add_default_retry_options_if_not_present(request)
  assert request.config is not None
  assert request.config.http_options is not None
  assert (
      request.config.http_options.retry_options
      == _retry_options_utils._DEFAULT_HTTP_RETRY_OPTIONS
  )


@pytest.mark.asyncio
async def test_ensure_retry_options_plugin(mocker):
  request = LlmRequest()
  plugin = _retry_options_utils.EnsureRetryOptionsPlugin(name="test_plugin")
  mock_invocation_context = mocker.MagicMock()
  mock_invocation_context.session.state = {}
  callback_context = CallbackContext(mock_invocation_context)
  await plugin.before_model_callback(
      callback_context=callback_context, llm_request=request
  )
  assert request.config.http_options is not None
  assert (
      request.config.http_options.retry_options
      == _retry_options_utils._DEFAULT_HTTP_RETRY_OPTIONS
  )


def test_timeout_retry_kwargs_without_retry_options_stops_after_one_attempt():
  """Stops after a single attempt when retry options are absent."""
  request = LlmRequest()
  kwargs = _retry_options_utils.timeout_retry_kwargs(request)
  assert kwargs["stop"].max_attempt_number == 1
  assert "retry" not in kwargs


def test_timeout_retry_kwargs_uses_configured_attempt_count():
  """Uses the configured attempt count from HttpRetryOptions."""
  request = LlmRequest(
      config=types.GenerateContentConfig(
          http_options=types.HttpOptions(
              retry_options=types.HttpRetryOptions(
                  attempts=3, initial_delay=0.0, max_delay=0.0, jitter=0.0
              )
          )
      )
  )
  kwargs = _retry_options_utils.timeout_retry_kwargs(request)
  assert kwargs["stop"].max_attempt_number == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "timeout_exc",
    [
        TimeoutError("Request timed out after 120.0 seconds."),
        auth_exceptions.TimeoutError("Request timed out after 120.0 seconds."),
    ],
)
async def test_timeout_retry_kwargs_retries_timeout_exceptions(timeout_exc):
  """Retries builtin and google-auth timeout exceptions until recovery."""
  request = LlmRequest(
      config=types.GenerateContentConfig(
          http_options=types.HttpOptions(
              retry_options=types.HttpRetryOptions(
                  attempts=3, initial_delay=0.0, max_delay=0.0, jitter=0.0
              )
          )
      )
  )
  kwargs = _retry_options_utils.timeout_retry_kwargs(request)
  calls = 0
  async for attempt in tenacity.AsyncRetrying(**kwargs):
    with attempt:
      calls += 1
      if calls == 1:
        raise timeout_exc
  assert calls == 2


@pytest.mark.asyncio
async def test_timeout_retry_kwargs_does_not_retry_non_timeout_exceptions():
  """Does not retry non-timeout exceptions."""
  request = LlmRequest(
      config=types.GenerateContentConfig(
          http_options=types.HttpOptions(
              retry_options=types.HttpRetryOptions(
                  attempts=3, initial_delay=0.0, max_delay=0.0, jitter=0.0
              )
          )
      )
  )
  kwargs = _retry_options_utils.timeout_retry_kwargs(request)
  calls = 0
  with pytest.raises(RuntimeError, match="non-timeout error"):
    async for attempt in tenacity.AsyncRetrying(**kwargs):
      with attempt:
        calls += 1
        raise RuntimeError("non-timeout error")
  assert calls == 1


def test_timeout_retry_kwargs_partial_options_uses_genai_defaults():
  """Falls back to google-genai defaults for unset HttpRetryOptions fields."""
  request = LlmRequest(
      config=types.GenerateContentConfig(
          http_options=types.HttpOptions(retry_options=types.HttpRetryOptions())
      )
  )
  kwargs = _retry_options_utils.timeout_retry_kwargs(request)
  assert kwargs["stop"].max_attempt_number == 5
  assert kwargs["wait"].initial == 1.0
  assert kwargs["wait"].max == 60.0
  assert kwargs["wait"].exp_base == 2.0
  assert kwargs["wait"].jitter == 1.0
