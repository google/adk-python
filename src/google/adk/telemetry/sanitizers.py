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

"""Pluggable pre-export telemetry sanitization interfaces and helpers.

Defines the :class:`TelemetrySanitizer` protocol, the built-in
:class:`StandardTelemetrySanitizer`, and fail-closed chaining helpers so
deployments handling sensitive domains (e.g. healthcare, finance, or public
benefits intake such as SNAP/GA/SSI) can retain structural telemetry while
scrubbing secrets and domain-specific PII before export.
"""

from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Sequence
import logging
import re
from typing import Any
from typing import Protocol
from typing import runtime_checkable

logger = logging.getLogger('google_adk.' + __name__)

REDACTION_ERROR_MARKER = '[REDACTION_ERROR]'
REDACTED_VALUE = '[REDACTED]'
REDACTED_TOKEN = '[REDACTED_TOKEN]'
REDACTED_PRIVATE_KEY = '[REDACTED_PRIVATE_KEY]'

_SENSITIVE_DICT_KEYS = frozenset({
    'api_key',
    'apikey',
    'access_token',
    'refresh_token',
    'id_token',
    'client_secret',
    'password',
    'passwd',
    'secret',
    'private_key',
    'authorization',
    'proxy-authorization',
    'cookie',
    'set-cookie',
    'x-api-key',
    'x-goog-api-key',
})

_PEM_PRIVATE_KEY_RE = re.compile(
    r'-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----'
    r'.*?'
    r'-----END [A-Z0-9 ]*PRIVATE KEY-----',
    re.DOTALL,
)
_BEARER_OR_BASIC_RE = re.compile(
    r'\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{8,}',
    re.IGNORECASE,
)


class _SanitizedExceptionProxy(Exception):
  """Lightweight exception wrapper carrying already-scrubbed text for chaining."""


@runtime_checkable
class TelemetrySanitizer(Protocol):
  """Contract for pre-export telemetry content and exception sanitization."""

  def sanitize_content(self, value: Any) -> Any:
    """Sanitizes structured or text payloads prior to span/log serialization."""
    ...

  def sanitize_exception(self, error: BaseException) -> str:
    """Sanitizes exception messages prior to Status / exception-event export."""
    ...


def _is_sensitive_key(key: object) -> bool:
  if not isinstance(key, str):
    return False
  return key.strip().lower() in _SENSITIVE_DICT_KEYS


def _scrub_text(text: str) -> str:
  scrubbed = _PEM_PRIVATE_KEY_RE.sub(REDACTED_PRIVATE_KEY, text)
  scrubbed = _BEARER_OR_BASIC_RE.sub(
      lambda m: f'{m.group(1)} {REDACTED_TOKEN}', scrubbed
  )
  return scrubbed


def _sanitize_value(value: Any, active: set[int]) -> Any:
  if isinstance(value, str):
    return _scrub_text(value)
  if isinstance(value, (int, float, bool, type(None))):
    return value
  if id(value) in active:
    return '[CIRCULAR_REFERENCE]'
  if isinstance(value, Mapping):
    active.add(id(value))
    try:
      return {
          k: (REDACTED_VALUE if _is_sensitive_key(k) else _sanitize_value(v, active))
          for k, v in value.items()
      }
    finally:
      active.discard(id(value))
  if isinstance(value, list):
    active.add(id(value))
    try:
      return [_sanitize_value(item, active) for item in value]
    finally:
      active.discard(id(value))
  if isinstance(value, tuple):
    active.add(id(value))
    try:
      return tuple(_sanitize_value(item, active) for item in value)
    finally:
      active.discard(id(value))
  return value


class StandardTelemetrySanitizer:
  """Built-in baseline sanitizer for credentials, auth tokens, and private keys.

  Stateless and hashable so it can live directly on a frozen
  :class:`~google.adk.telemetry.context.TelemetryConfig`.
  """

  def sanitize_content(self, value: Any) -> Any:
    return _sanitize_value(value, set())

  def sanitize_exception(self, error: BaseException) -> str:
    return _scrub_text(str(error))

  def __eq__(self, other: object) -> bool:
    return type(self) is type(other)

  def __hash__(self) -> int:
    return hash(type(self))

  def __repr__(self) -> str:
    return f'{type(self).__name__}()'


def apply_content_sanitizers(
    value: Any,
    sanitizers: Sequence[TelemetrySanitizer],
) -> Any:
  """Runs ``sanitizers`` sequentially on ``value``, failing closed on error."""
  current = value
  for sanitizer in sanitizers:
    try:
      current = sanitizer.sanitize_content(current)
    except Exception:  # pylint: disable=broad-exception-caught
      logger.warning(
          'Telemetry sanitizer %s failed during sanitize_content; '
          'returning redaction error marker.',
          type(sanitizer).__name__,
      )
      return REDACTION_ERROR_MARKER
  return current


def apply_exception_sanitizers(
    error: BaseException,
    sanitizers: Sequence[TelemetrySanitizer],
) -> str:
  """Runs ``sanitizers`` sequentially on ``error``, failing closed on error."""
  if not sanitizers:
    return str(error)
  current_error: BaseException = error
  result = ''
  for sanitizer in sanitizers:
    try:
      result = sanitizer.sanitize_exception(current_error)
      current_error = _SanitizedExceptionProxy(result)
    except Exception:  # pylint: disable=broad-exception-caught
      logger.warning(
          'Telemetry sanitizer %s failed during sanitize_exception; '
          'returning redaction error marker.',
          type(sanitizer).__name__,
      )
      return REDACTION_ERROR_MARKER
  return result
