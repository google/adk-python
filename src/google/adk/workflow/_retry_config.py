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

"""Configuration for retrying a workflow node."""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

from pydantic import BaseModel
from pydantic import Field
from pydantic import field_validator

from ..platform import _random as platform_random
from ._errors import WorkflowConfigurationError
from ._errors import WorkflowInvariantError


class RetryConfig(BaseModel):
  """Configuration for retrying a node."""

  max_attempts: int | None = Field(
      default=None,
      description="""Maximum number of attempts, including the original request.
      If 0 or 1, it means no retries. If not specified, default to 5.""",
  )
  initial_delay: float | None = Field(
      default=None,
      description="""Initial delay before the first retry, in fractions of a second. If not specified, default to 1.0 second.""",
  )
  max_delay: float | None = Field(
      default=None,
      description="""Maximum delay between retries, in fractions of a second. If not specified, default to 60.0 seconds.""",
  )
  backoff_factor: float | None = Field(
      default=None,
      description="""Multiplier by which the delay increases after each attempt. If not specified, default to 2.0.""",
  )
  jitter: float | None = Field(
      default=None,
      description="""Randomness factor for the delay. If not specified, default to 1.0. Otherwise use 0.0 to remove randomness.""",
  )

  exceptions: list[str | type[BaseException]] | None = Field(
      default=None,
      description="""Exceptions to retry on. Accepts exception class names as
      strings (e.g. ``['ValueError']``) or exception classes directly (e.g.
      ``[ValueError]``). ``None`` means retry on all exceptions except
      ``WorkflowConfigurationError`` and ``WorkflowInvariantError``, which are
      never retried.""",
  )

  @field_validator('exceptions', mode='before')
  @classmethod
  def _normalize_exceptions(cls, v: Any) -> list[str] | None:
    """Converts exception classes to their class names for uniform handling."""
    if v is None:
      return None
    if isinstance(v, (str, bytes, bytearray)) or not isinstance(
        v, (Sequence, set, frozenset)
    ):
      raise WorkflowConfigurationError(
          'exceptions must be a sequence or set of exception class names (str)'
          f' or exception classes, got {type(v).__name__}: {v!r}'
      )
    normalized = []
    for item in v:
      if isinstance(item, str):
        normalized.append(item)
      elif isinstance(item, type) and issubclass(item, BaseException):
        normalized.append(item.__name__)
      else:
        raise WorkflowConfigurationError(
            'exceptions must contain exception class names (str) or'
            f' exception classes, got {type(item).__name__}: {item!r}'
        )
    return normalized

  def should_retry(self, exception: BaseException, attempt_count: int) -> bool:
    """Checks if a failed attempt should be retried under this policy.

    Non-``Exception`` ``BaseException`` instances (such as
    ``asyncio.CancelledError``), ``WorkflowConfigurationError``, and
    ``WorkflowInvariantError`` are never retried regardless of ``exceptions``.

    Args:
      exception: Exception raised by the attempt.
      attempt_count: 1-based index of the attempt that just failed.

    Returns:
      True if another attempt should be scheduled, False otherwise.
    """
    # Non-Exception BaseExceptions (e.g. CancelledError) and deterministic
    # errors are never retried.
    if not isinstance(exception, Exception) or isinstance(
        exception, (WorkflowConfigurationError, WorkflowInvariantError)
    ):
      return False

    attempt_count = max(1, attempt_count)
    max_attempts = self.max_attempts if self.max_attempts is not None else 5
    if attempt_count >= max_attempts:
      return False

    if self.exceptions is not None:
      # Match against every class the exception inherits from, so a configured
      # exception also covers its subclasses. object is excluded so that naming
      # it does not silently mean "retry everything".
      ex_names = {
          cls.__name__ for cls in type(exception).__mro__ if cls is not object
      }
      if ex_names.isdisjoint(self.exceptions):
        return False

    return True

  def get_retry_delay(self, attempt_count: int) -> float:
    """Calculates the delay in seconds before the next retry attempt.

    Args:
      attempt_count: 1-based index of the attempt that just failed.

    Returns:
      Non-negative delay in seconds, capped at ``max_delay``.
    """
    initial_delay = (
        self.initial_delay if self.initial_delay is not None else 1.0
    )
    max_delay = self.max_delay if self.max_delay is not None else 60.0
    backoff_factor = (
        self.backoff_factor if self.backoff_factor is not None else 2.0
    )
    jitter = self.jitter if self.jitter is not None else 1.0

    if initial_delay <= 0.0 or max_delay <= 0.0:
      return 0.0

    attempt_for_calc = max(1, attempt_count) - 1
    try:
      delay = initial_delay * (backoff_factor**attempt_for_calc)
    except OverflowError:
      delay = math.inf

    if jitter > 0.0:
      # Cap the delay before jittering, so that even the widest positive
      # offset lands on max_delay rather than bunching retries at the cap.
      delay = min(delay, max_delay / (1.0 + jitter))
      random_offset = platform_random.get_random().uniform(
          -jitter * delay, jitter * delay
      )
      delay = max(0.0, delay + random_offset)

    return max(0.0, min(delay, max_delay))
