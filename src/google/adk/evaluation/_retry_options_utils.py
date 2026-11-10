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

import logging
from typing import Any

from google.auth import exceptions as auth_exceptions
from google.genai import types
import tenacity
from typing_extensions import override

from ..agents.callback_context import CallbackContext
from ..models.llm_request import LlmRequest
from ..models.llm_response import LlmResponse
from ..plugins.base_plugin import BasePlugin

logger = logging.getLogger("google_adk." + __name__)

_RETRY_HTTP_STATUS_CODES = (
    408,  # Request timeout.
    429,  # Too many requests.
    500,  # Internal server error.
    502,  # Bad gateway.
    503,  # Service unavailable.
    504,  # Gateway timeout
)
_DEFAULT_HTTP_RETRY_OPTIONS = types.HttpRetryOptions(
    attempts=7,
    initial_delay=5.0,
    max_delay=120,
    exp_base=2.0,
    http_status_codes=_RETRY_HTTP_STATUS_CODES,
)
# Defaults matching google-genai's retry_args so partial HttpRetryOptions apply
# the same budget to HTTP errors and client-side timeouts.
_GENAI_DEFAULT_RETRY_ATTEMPTS = 5
_GENAI_DEFAULT_INITIAL_DELAY = 1.0
_GENAI_DEFAULT_MAX_DELAY = 60.0
_GENAI_DEFAULT_EXP_BASE = 2.0
_GENAI_DEFAULT_JITTER = 1.0
_TIMEOUT_EXCEPTIONS: tuple[type[BaseException], ...] = (
    TimeoutError,
    auth_exceptions.TimeoutError,
)


def _delay_or_default(value: float | None, default: float) -> float:
  """Returns `default` only when `value` is None, so 0.0 is honored."""
  return default if value is None else value


def timeout_retry_kwargs(llm_request: LlmRequest) -> dict[str, Any]:
  """Returns tenacity retry kwargs for client-side timeouts on `llm_request`.

  NOTE: This implementation is intended for eval systems internal usage. Do not
  take direct dependency on it.
  """
  retry_options = (
      llm_request.config.http_options.retry_options
      if llm_request.config and llm_request.config.http_options
      else None
  )
  if retry_options is None:
    return {"stop": tenacity.stop_after_attempt(1), "reraise": True}
  attempts = (
      _GENAI_DEFAULT_RETRY_ATTEMPTS
      if retry_options.attempts is None
      else retry_options.attempts
  )
  if attempts <= 1:
    return {"stop": tenacity.stop_after_attempt(1), "reraise": True}
  return {
      "stop": tenacity.stop_after_attempt(attempts),
      "retry": tenacity.retry_if_exception_type(_TIMEOUT_EXCEPTIONS),
      "reraise": True,
      "wait": tenacity.wait_exponential_jitter(
          initial=_delay_or_default(
              retry_options.initial_delay, _GENAI_DEFAULT_INITIAL_DELAY
          ),
          max=_delay_or_default(
              retry_options.max_delay, _GENAI_DEFAULT_MAX_DELAY
          ),
          exp_base=_delay_or_default(
              retry_options.exp_base, _GENAI_DEFAULT_EXP_BASE
          ),
          jitter=_delay_or_default(retry_options.jitter, _GENAI_DEFAULT_JITTER),
      ),
      "before_sleep": tenacity.before_sleep_log(logger, logging.INFO),
  }


def add_default_retry_options_if_not_present(llm_request: LlmRequest) -> None:
  """Adds default HTTP Retry Options, if they are not present on the llm_request.

  NOTE: This implementation is intended for eval systems internal usage. Do not
  take direct dependency on it.
  """
  llm_request.config = llm_request.config or types.GenerateContentConfig()

  llm_request.config.http_options = (
      llm_request.config.http_options or types.HttpOptions()
  )
  llm_request.config.http_options.retry_options = (
      llm_request.config.http_options.retry_options
      or _DEFAULT_HTTP_RETRY_OPTIONS
  )


class EnsureRetryOptionsPlugin(BasePlugin):
  """This plugin adds retry options to llm_request, if they are not present.

  This is done to ensure that temporary outages with the model provider don't
  affect eval runs.

  NOTE: This implementation is intended for eval systems internal usage. Do not
  take direct dependency on it.
  """

  @override
  async def before_model_callback(
      self, *, callback_context: CallbackContext, llm_request: LlmRequest
  ) -> LlmResponse | None:
    add_default_retry_options_if_not_present(llm_request)
    return None
