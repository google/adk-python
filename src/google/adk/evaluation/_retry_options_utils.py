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
from typing import TYPE_CHECKING

from google.auth import exceptions as auth_exceptions
from google.genai import types
import tenacity
from typing_extensions import override

from ..agents.callback_context import CallbackContext
from ..models.llm_request import LlmRequest
from ..models.llm_response import LlmResponse
from ..plugins.base_plugin import BasePlugin
from ..utils.context_utils import Aclosing

if TYPE_CHECKING:
  from ..models.base_llm import BaseLlm

logger = logging.getLogger("google_adk." + __name__)

_RETRY_HTTP_STATUS_CODES = (
    408,  # Request timeout.
    429,  # Too many requests.
    500,  # Internal server error.
    502,  # Bad gateway.
    503,  # Service unavailable.
    504,  # Gateway timeout.
    529,  # Overloaded.
)
_DEFAULT_HTTP_RETRY_OPTIONS = types.HttpRetryOptions(
    attempts=7,
    initial_delay=5.0,
    max_delay=120,
    exp_base=2.0,
    http_status_codes=_RETRY_HTTP_STATUS_CODES,
)
# Fallback defaults for unset fields in a caller-supplied partial
# HttpRetryOptions, matching google.genai._api_client so HTTP errors and
# client-side timeouts share the same budget. Requests without retry_options
# still receive the full _DEFAULT_HTTP_RETRY_OPTIONS above.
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


def _is_unretried_timeout_error(
    exc: BaseException,
    model: BaseLlm | None = None,
) -> bool:
  """Returns True when `exc` is a timeout not already retried by `model`."""
  if not isinstance(exc, _TIMEOUT_EXCEPTIONS):
    return False
  if model is not None:
    # Imported lazily so loading this module does not eagerly pull in
    # google.genai.Client or its private _api_client module.
    from ..models.google_llm import Gemini

    if isinstance(model, Gemini):
      from google.genai import _api_client

      # Older google-genai releases (< 3.7.0) omitted TimeoutError and
      # google.auth.exceptions.TimeoutError from _AIOHTTP_TRANSIENT_EXC. Skip
      # evaluator-level retries when the installed SDK already retries aiohttp
      # timeouts to avoid multiplying retry attempts; simplify once ADK raises
      # its google-genai floor to >= 3.7.0.
      aiohttp_transient = getattr(_api_client, "_AIOHTTP_TRANSIENT_EXC", ())
      if getattr(_api_client, "has_aiohttp", False) and isinstance(
          exc, aiohttp_transient
      ):
        return False
  return True


def _log_retry_before_sleep(
    retry_state: tenacity.RetryCallState,
    model_name: str,
) -> None:
  """Logs a warning before sleeping between timeout retry attempts."""
  exc = retry_state.outcome.exception() if retry_state.outcome else None
  sleep_seconds = (
      retry_state.next_action.sleep
      if retry_state.next_action is not None
      else retry_state.upcoming_sleep
  )
  logger.warning(
      "Retrying judge LLM call for %s in %.2f seconds (attempt %d) after"
      " %s: %s",
      model_name,
      sleep_seconds,
      retry_state.attempt_number,
      type(exc).__name__ if exc is not None else "unknown error",
      exc,
  )


def _timeout_retrying(
    *,
    llm_request: LlmRequest,
    model: BaseLlm | None = None,
) -> tenacity.AsyncRetrying:
  """Builds an AsyncRetrying policy for client-side timeouts on `llm_request`."""
  retry_options = (
      llm_request.config.http_options.retry_options
      if llm_request.config and llm_request.config.http_options
      else None
  )
  if retry_options is None:
    return tenacity.AsyncRetrying(
        stop=tenacity.stop_after_attempt(1),
        reraise=True,
    )
  attempts = (
      _GENAI_DEFAULT_RETRY_ATTEMPTS
      if retry_options.attempts is None
      else retry_options.attempts
  )
  if attempts <= 1:
    return tenacity.AsyncRetrying(
        stop=tenacity.stop_after_attempt(1),
        reraise=True,
    )
  model_name = llm_request.model or (
      model.model if model is not None else "judge model"
  )
  return tenacity.AsyncRetrying(
      stop=tenacity.stop_after_attempt(attempts),
      retry=tenacity.retry_if_exception(
          lambda e: _is_unretried_timeout_error(e, model)
      ),
      reraise=True,
      wait=tenacity.wait_exponential_jitter(
          initial=_delay_or_default(
              retry_options.initial_delay,
              _GENAI_DEFAULT_INITIAL_DELAY,
          ),
          max=_delay_or_default(
              retry_options.max_delay,
              _GENAI_DEFAULT_MAX_DELAY,
          ),
          exp_base=_delay_or_default(
              retry_options.exp_base,
              _GENAI_DEFAULT_EXP_BASE,
          ),
          jitter=_delay_or_default(
              retry_options.jitter,
              _GENAI_DEFAULT_JITTER,
          ),
      ),
      before_sleep=lambda state: _log_retry_before_sleep(state, model_name),
  )


async def generate_content_with_timeout_retry(
    *,
    model: BaseLlm,
    llm_request: LlmRequest,
) -> LlmResponse | None:
  """Runs a non-streaming judge LLM call, retrying unretried client timeouts.

  NOTE: This implementation is intended for eval systems internal usage. Do not
  take direct dependency on it.

  Args:
    model: The judge LLM to invoke.
    llm_request: The request to send; timeout retry behavior is read from
      ``llm_request.config.http_options.retry_options``.

  Returns:
    The first ``LlmResponse`` yielded by ``model``, or ``None`` if the model
    yielded no responses.
  """
  async for attempt in _timeout_retrying(llm_request=llm_request, model=model):
    with attempt:
      async with Aclosing(model.generate_content_async(llm_request)) as agen:
        async for llm_response in agen:
          # Non-streaming call, so there is only one response content.
          return llm_response
  return None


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
