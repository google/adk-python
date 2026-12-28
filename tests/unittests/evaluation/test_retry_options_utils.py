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

import asyncio
import logging

from google.adk.agents.callback_context import CallbackContext
from google.adk.evaluation import _retry_options_utils
from google.adk.models.base_llm import BaseLlm
from google.adk.models.google_llm import Gemini
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.auth import exceptions as auth_exceptions
from google.genai import _api_client
from google.genai import types
import pytest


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


def test_default_retry_options_status_codes():
  request = LlmRequest()
  _retry_options_utils.add_default_retry_options_if_not_present(request)
  assert request.config.http_options is not None
  assert request.config.http_options.retry_options is not None
  status_codes = request.config.http_options.retry_options.http_status_codes
  assert status_codes is not None
  assert set(status_codes) == {408, 429, 500, 502, 503, 504, 529}


class _FakeLlm(BaseLlm):
  outcomes: list[BaseException | LlmResponse]
  calls: int = 0

  async def generate_content_async(
      self, llm_request: LlmRequest, stream: bool = False
  ):
    del llm_request, stream
    outcome = self.outcomes[self.calls]
    self.calls += 1
    if isinstance(outcome, BaseException):
      raise outcome
    yield outcome


class _FakeGemini(Gemini):
  outcomes: list[BaseException | LlmResponse]
  calls: int = 0

  async def generate_content_async(
      self, llm_request: LlmRequest, stream: bool = False
  ):
    del llm_request, stream
    outcome = self.outcomes[self.calls]
    self.calls += 1
    if isinstance(outcome, BaseException):
      raise outcome
    yield outcome


def _request_with_retry(
    *,
    attempts: int | None = 3,
    initial_delay: float | None = 0.0,
    max_delay: float | None = 0.0,
    jitter: float | None = 0.0,
) -> LlmRequest:
  return LlmRequest(
      config=types.GenerateContentConfig(
          http_options=types.HttpOptions(
              retry_options=types.HttpRetryOptions(
                  attempts=attempts,
                  initial_delay=initial_delay,
                  max_delay=max_delay,
                  jitter=jitter,
              )
          )
      )
  )


def _ok_response() -> LlmResponse:
  return LlmResponse(
      content=types.Content(parts=[types.Part(text="ok")], role="model")
  )


async def test_timeout_retry_does_not_retry_without_retry_options():
  """Without retry options configured, a timeout fails on the first attempt."""
  model = _FakeLlm(
      model="custom-judge",
      outcomes=[TimeoutError("Request timed out."), _ok_response()],
  )

  with pytest.raises(TimeoutError):
    await _retry_options_utils.generate_content_with_timeout_retry(
        model=model, llm_request=LlmRequest()
    )

  assert model.calls == 1


@pytest.mark.parametrize("attempts", [0, 1])
async def test_timeout_retry_does_not_retry_when_attempts_disabled(attempts):
  """Retry options with attempts <= 1 do not retry a timeout."""
  model = _FakeLlm(
      model="custom-judge",
      outcomes=[TimeoutError("Request timed out."), _ok_response()],
  )
  request = _request_with_retry(attempts=attempts)

  with pytest.raises(TimeoutError):
    await _retry_options_utils.generate_content_with_timeout_retry(
        model=model, llm_request=request
    )

  assert model.calls == 1


@pytest.mark.parametrize(
    "timeout_exc",
    [
        TimeoutError("Request timed out after 120.0 seconds."),
        auth_exceptions.TimeoutError("Request timed out after 120.0 seconds."),
    ],
)
async def test_timeout_retry_recovers_gemini_when_genai_omits_timeout(
    monkeypatch, timeout_exc
):
  """Gemini retries client timeouts when google-genai does not cover them."""
  monkeypatch.setattr(_api_client, "_AIOHTTP_TRANSIENT_EXC", (), raising=False)
  expected = _ok_response()
  model = _FakeGemini(
      model="gemini-2.5-flash",
      outcomes=[timeout_exc, expected],
  )
  request = _request_with_retry(attempts=3)

  response = await _retry_options_utils.generate_content_with_timeout_retry(
      model=model, llm_request=request
  )

  assert response == expected
  assert model.calls == 2


async def test_timeout_retry_stops_after_configured_attempts():
  """Persistent timeouts stop after the configured number of attempts."""
  model = _FakeLlm(
      model="custom-judge",
      outcomes=[
          TimeoutError("timeout 1"),
          TimeoutError("timeout 2"),
          TimeoutError("timeout 3"),
      ],
  )
  request = _request_with_retry(attempts=3)

  with pytest.raises(TimeoutError, match="timeout 3"):
    await _retry_options_utils.generate_content_with_timeout_retry(
        model=model, llm_request=request
    )

  assert model.calls == 3


async def test_timeout_retry_uses_genai_default_attempts_when_unset():
  """Partial HttpRetryOptions without attempts falls back to google-genai's 5."""
  model = _FakeLlm(
      model="custom-judge",
      outcomes=[TimeoutError(f"timeout {i}") for i in range(1, 6)],
  )
  request = _request_with_retry(attempts=None)

  with pytest.raises(TimeoutError, match="timeout 5"):
    await _retry_options_utils.generate_content_with_timeout_retry(
        model=model, llm_request=request
    )

  assert model.calls == 5


async def test_timeout_retry_does_not_retry_non_timeout_error():
  """Non-timeout errors propagate immediately without retrying."""
  model = _FakeLlm(
      model="custom-judge",
      outcomes=[RuntimeError("non-timeout error"), _ok_response()],
  )
  request = _request_with_retry(attempts=3)

  with pytest.raises(RuntimeError, match="non-timeout error"):
    await _retry_options_utils.generate_content_with_timeout_retry(
        model=model, llm_request=request
    )

  assert model.calls == 1


@pytest.mark.parametrize(
    "timeout_exc",
    [
        TimeoutError("Already retried by google-genai"),
        auth_exceptions.TimeoutError("Already retried by google-genai"),
    ],
)
async def test_timeout_retry_skips_gemini_when_genai_retries_aiohttp_timeouts(
    monkeypatch, timeout_exc
):
  """Gemini skips evaluator-level retries when google-genai already retries them."""
  monkeypatch.setattr(_api_client, "has_aiohttp", True)
  monkeypatch.setattr(
      _api_client,
      "_AIOHTTP_TRANSIENT_EXC",
      (TimeoutError, auth_exceptions.TimeoutError),
      raising=False,
  )
  model = _FakeGemini(
      model="gemini-2.5-flash",
      outcomes=[timeout_exc, _ok_response()],
  )
  request = _request_with_retry(attempts=3)

  with pytest.raises(type(timeout_exc)):
    await _retry_options_utils.generate_content_with_timeout_retry(
        model=model, llm_request=request
    )

  assert model.calls == 1


async def test_timeout_retry_still_retries_custom_model_when_genai_retries_aiohttp(
    monkeypatch,
):
  """Non-Gemini models still retry timeouts even when google-genai handles aiohttp."""
  monkeypatch.setattr(_api_client, "has_aiohttp", True)
  monkeypatch.setattr(
      _api_client,
      "_AIOHTTP_TRANSIENT_EXC",
      (TimeoutError, auth_exceptions.TimeoutError),
      raising=False,
  )
  expected = _ok_response()
  model = _FakeLlm(
      model="custom-judge",
      outcomes=[TimeoutError("Request timed out."), expected],
  )
  request = _request_with_retry(attempts=3)

  response = await _retry_options_utils.generate_content_with_timeout_retry(
      model=model, llm_request=request
  )

  assert response == expected
  assert model.calls == 2


async def test_timeout_retry_honors_zero_delay_options(monkeypatch):
  """Explicit 0.0 delay options are honored instead of falling back to defaults."""
  sleep_delays: list[float] = []

  async def fake_sleep(delay: float) -> None:
    sleep_delays.append(delay)

  monkeypatch.setattr(asyncio, "sleep", fake_sleep)
  model = _FakeLlm(
      model="custom-judge",
      outcomes=[TimeoutError("Request timed out."), _ok_response()],
  )
  request = _request_with_retry(
      attempts=2, initial_delay=0.0, max_delay=0.0, jitter=0.0
  )

  await _retry_options_utils.generate_content_with_timeout_retry(
      model=model, llm_request=request
  )

  assert sleep_delays == [0.0]


async def test_timeout_retry_logs_warning_before_retry(caplog):
  """Retrying a timeout logs a WARNING with the model name and error."""
  model = _FakeLlm(
      model="custom-judge",
      outcomes=[TimeoutError("Request timed out."), _ok_response()],
  )
  request = _request_with_retry(attempts=2)

  with caplog.at_level(
      logging.WARNING, logger="google_adk." + _retry_options_utils.__name__
  ):
    await _retry_options_utils.generate_content_with_timeout_retry(
        model=model, llm_request=request
    )

  warnings = [
      record.getMessage()
      for record in caplog.records
      if record.levelno == logging.WARNING
  ]
  assert len(warnings) == 1
  assert "<unknown>" not in warnings[0]
  assert "custom-judge" in warnings[0]
  assert "TimeoutError" in warnings[0]
