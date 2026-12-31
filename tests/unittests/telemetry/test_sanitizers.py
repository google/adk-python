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

"""Unit tests for pluggable telemetry sanitizers (#7845)."""

from __future__ import annotations

import re
from typing import Any

from google.adk.telemetry import StandardTelemetrySanitizer
from google.adk.telemetry import TelemetryConfig
from google.adk.telemetry import TelemetrySanitizer
from google.adk.telemetry.sanitizers import apply_content_sanitizers
from google.adk.telemetry.sanitizers import apply_exception_sanitizers
from google.adk.telemetry.sanitizers import REDACTED_PRIVATE_KEY
from google.adk.telemetry.sanitizers import REDACTED_TOKEN
from google.adk.telemetry.sanitizers import REDACTED_VALUE
from google.adk.telemetry.sanitizers import REDACTION_ERROR_MARKER
from pydantic import ValidationError
import pytest

_SSN_RE = re.compile(r'\b\d{3}-\d{2}-\d{4}\b')


class _BenefitsPiiSanitizer:
  """Example domain sanitizer for sensitive intake workflows (SNAP/GA/SSI)."""

  def sanitize_content(self, value: Any) -> Any:
    if isinstance(value, str):
      return _SSN_RE.sub('[REDACTED_SSN]', value)
    if isinstance(value, dict):
      return {
          k: ('[REDACTED_CASE_ID]' if k == 'ebt_case_id' else self.sanitize_content(v))
          for k, v in value.items()
      }
    if isinstance(value, list):
      return [self.sanitize_content(item) for item in value]
    return value

  def sanitize_exception(self, error: BaseException) -> str:
    return _SSN_RE.sub('[REDACTED_SSN]', str(error))


class _FailingSanitizer:
  def sanitize_content(self, value: Any) -> Any:
    del value
    raise RuntimeError('sanitizer boom')

  def sanitize_exception(self, error: BaseException) -> str:
    del error
    raise RuntimeError('exception sanitizer boom')


def test_standard_sanitizer_satisfies_protocol():
  sanitizer = StandardTelemetrySanitizer()
  assert isinstance(sanitizer, TelemetrySanitizer)
  assert isinstance(_BenefitsPiiSanitizer(), TelemetrySanitizer)


def test_standard_sanitizer_redacts_secrets_and_preserves_structure():
  sanitizer = StandardTelemetrySanitizer()
  pem = '-----BEGIN PRIVATE KEY-----\nabc123\n-----END PRIVATE KEY-----'
  payload = {
      'program': 'SNAP',
      'authorization': 'Bearer ya29.super-secret-token',
      'api_key': 'AIzaSyFakeKeyValue',
      'nested': {
          'note': f'header Basic dXNlcjpwYXNz and {pem}',
          'household_size': 3,
      },
      'items': ['ok', {'password': 'hunter2', 'step': 'income'}],
  }

  sanitized = sanitizer.sanitize_content(payload)

  assert sanitized['program'] == 'SNAP'
  assert sanitized['authorization'] == REDACTED_VALUE
  assert sanitized['api_key'] == REDACTED_VALUE
  assert sanitized['nested']['household_size'] == 3
  assert f'Basic {REDACTED_TOKEN}' in sanitized['nested']['note']
  assert REDACTED_PRIVATE_KEY in sanitized['nested']['note']
  assert 'dXNlcjpwYXNz' not in sanitized['nested']['note']
  assert 'abc123' not in sanitized['nested']['note']
  assert sanitized['items'][1] == {'password': REDACTED_VALUE, 'step': 'income'}


def test_standard_sanitizer_handles_circular_reference():
  sanitizer = StandardTelemetrySanitizer()
  node: dict[str, Any] = {'ok': 'value'}
  node['self'] = node

  sanitized = sanitizer.sanitize_content(node)

  assert sanitized['ok'] == 'value'
  assert sanitized['self'] == '[CIRCULAR_REFERENCE]'


def test_composable_chain_redacts_credentials_and_benefits_pii():
  chain = (StandardTelemetrySanitizer(), _BenefitsPiiSanitizer())
  payload = {
      'program': 'SSI',
      'ebt_case_id': 'CASE-998877',
      'authorization': 'Bearer abcdef123456',
      'summary': 'Applicant SSN 123-45-6789 submitted verification.',
  }

  sanitized = apply_content_sanitizers(payload, chain)

  assert sanitized == {
      'program': 'SSI',
      'ebt_case_id': '[REDACTED_CASE_ID]',
      'authorization': REDACTED_VALUE,
      'summary': 'Applicant SSN [REDACTED_SSN] submitted verification.',
  }


def test_exception_sanitizers_chain_without_mutating_original():
  err = ValueError(
      'Invalid payload for SSN 123-45-6789 with Bearer secret-token-9999'
  )
  chain = (StandardTelemetrySanitizer(), _BenefitsPiiSanitizer())

  scrubbed = apply_exception_sanitizers(err, chain)

  assert scrubbed == (
      f'Invalid payload for SSN [REDACTED_SSN] with Bearer {REDACTED_TOKEN}'
  )
  assert '123-45-6789' in str(err)


def test_apply_sanitizers_fail_closed_on_error():
  assert (
      apply_content_sanitizers('secret-value', (_FailingSanitizer(),))
      == REDACTION_ERROR_MARKER
  )
  assert (
      apply_exception_sanitizers(
          ValueError('secret-value'), (_FailingSanitizer(),)
      )
      == REDACTION_ERROR_MARKER
  )


def test_telemetry_config_sanitizer_default_extend_replace_and_hash():
  default_cfg = TelemetryConfig()
  assert default_cfg.sanitizers == (StandardTelemetrySanitizer(),)
  assert hash(default_cfg) == hash(TelemetryConfig())

  extended_cfg = TelemetryConfig(
      sanitizers=(StandardTelemetrySanitizer(), _BenefitsPiiSanitizer())
  )
  assert len(extended_cfg.sanitizers) == 2

  replaced_cfg = TelemetryConfig(sanitizers=(_BenefitsPiiSanitizer(),))
  assert len(replaced_cfg.sanitizers) == 1
  assert isinstance(replaced_cfg.sanitizers[0], _BenefitsPiiSanitizer)

  with pytest.raises(ValidationError):
    default_cfg.sanitizers = ()  # type: ignore[misc]
