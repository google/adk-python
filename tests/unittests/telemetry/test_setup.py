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

import os
from unittest import mock

from google.adk.telemetry.setup import _get_otel_logs_exporter
from google.adk.telemetry.setup import _get_otel_metrics_exporter
from google.adk.telemetry.setup import _get_otel_span_exporter
from google.adk.telemetry.setup import maybe_set_otel_providers
from google.adk.telemetry.setup import OTelHooks
from opentelemetry import _logs
from opentelemetry.sdk._logs import LoggerProvider
import pytest


@pytest.fixture
def mock_os_environ():
  initial_env = os.environ.copy()
  with mock.patch.dict(os.environ, initial_env, clear=False) as m:
    yield m


@pytest.mark.parametrize(
    "env_vars, should_setup_trace, should_setup_metrics, should_setup_logs",
    [
        (
            {"OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "some-endpoint"},
            True,
            False,
            False,
        ),
        (
            {"OTEL_EXPORTER_OTLP_METRICS_ENDPOINT": "some-endpoint"},
            False,
            True,
            False,
        ),
        (
            {"OTEL_EXPORTER_OTLP_LOGS_ENDPOINT": "some-endpoint"},
            False,
            False,
            True,
        ),
        (
            {
                "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "some-endpoint",
                "OTEL_EXPORTER_OTLP_METRICS_ENDPOINT": "some-endpoint",
                "OTEL_EXPORTER_OTLP_LOGS_ENDPOINT": "some-endpoint",
            },
            True,
            True,
            True,
        ),
        (
            {"OTEL_EXPORTER_OTLP_ENDPOINT": "some-endpoint"},
            True,
            True,
            True,
        ),
    ],
)
def test_maybe_set_otel_providers(
    env_vars: dict[str, str],
    should_setup_trace: bool,
    should_setup_metrics: bool,
    should_setup_logs: bool,
    monkeypatch: pytest.MonkeyPatch,
    mock_os_environ,  # pylint: disable=unused-argument,redefined-outer-name
):
  """
  Test initializing correct providers in setup_otel
  when providing OTel env variables.
  """
  # Arrange.
  for k, v in env_vars.items():
    monkeypatch.setenv(k, v)
  trace_provider_mock = mock.MagicMock()
  monkeypatch.setattr(
      "opentelemetry.trace.set_tracer_provider",
      trace_provider_mock,
  )
  meter_provider_mock = mock.MagicMock()
  monkeypatch.setattr(
      "opentelemetry.metrics.set_meter_provider",
      meter_provider_mock,
  )
  logs_provider_mock = mock.MagicMock()
  monkeypatch.setattr(
      "opentelemetry._logs.set_logger_provider",
      logs_provider_mock,
  )
  monkeypatch.setattr(
      "google.adk.telemetry.setup._get_otel_span_exporter",
      lambda: mock.MagicMock(),
  )
  monkeypatch.setattr(
      "google.adk.telemetry.setup._get_otel_metrics_exporter",
      lambda: mock.MagicMock(),
  )
  monkeypatch.setattr(
      "google.adk.telemetry.setup._get_otel_logs_exporter",
      lambda: mock.MagicMock(),
  )

  # Act.
  maybe_set_otel_providers()

  # Assert.
  # If given telemetry type was enabled,
  # the corresponding provider should be set.
  assert trace_provider_mock.call_count == (1 if should_setup_trace else 0)
  assert meter_provider_mock.call_count == (1 if should_setup_metrics else 0)
  assert logs_provider_mock.call_count == (1 if should_setup_logs else 0)


@pytest.mark.parametrize(
    "env_vars",
    [
        {},
        {"OTEL_EXPORTER_OTLP_ENDPOINT": "some-endpoint"},
    ],
)
def test_maybe_set_otel_providers_preserves_application_owned_providers(
    env_vars: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    mock_os_environ,  # pylint: disable=unused-argument,redefined-outer-name
):
  """ADK hooks are added to application-owned SDK providers."""
  for key, value in env_vars.items():
    monkeypatch.setenv(key, value)

  tracer_provider = mock.MagicMock()
  logger_provider = mock.MagicMock(spec=LoggerProvider)
  monkeypatch.setattr(
      "opentelemetry.trace.get_tracer_provider", lambda: tracer_provider
  )
  monkeypatch.setattr(
      "opentelemetry._logs.get_logger_provider", lambda: logger_provider
  )
  set_tracer_provider = mock.MagicMock()
  set_logger_provider = mock.MagicMock()
  monkeypatch.setattr(
      "opentelemetry.trace.set_tracer_provider", set_tracer_provider
  )
  monkeypatch.setattr(
      "opentelemetry._logs.set_logger_provider", set_logger_provider
  )
  monkeypatch.setattr(
      "google.adk.telemetry.setup._get_otel_exporters", OTelHooks
  )
  span_processor = mock.MagicMock()
  log_record_processor = mock.MagicMock()

  maybe_set_otel_providers([
      OTelHooks(
          span_processors=[span_processor],
          log_record_processors=[log_record_processor],
      )
  ])

  tracer_provider.add_span_processor.assert_called_once_with(span_processor)
  logger_provider.add_log_record_processor.assert_called_once_with(
      log_record_processor
  )
  set_tracer_provider.assert_not_called()
  set_logger_provider.assert_not_called()


def test_maybe_set_otel_providers_does_not_duplicate_otlp_exports(
    monkeypatch: pytest.MonkeyPatch,
    mock_os_environ,  # pylint: disable=unused-argument,redefined-outer-name
):
  """Existing providers receive only ADK processors, not generic OTLP ones."""
  monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "some-endpoint")
  tracer_provider = mock.MagicMock()
  logger_provider = mock.MagicMock(spec=LoggerProvider)
  monkeypatch.setattr(
      "opentelemetry.trace.get_tracer_provider", lambda: tracer_provider
  )
  monkeypatch.setattr(
      "opentelemetry._logs.get_logger_provider", lambda: logger_provider
  )
  otlp_span_processor = mock.MagicMock()
  otlp_log_record_processor = mock.MagicMock()
  monkeypatch.setattr(
      "google.adk.telemetry.setup._get_otel_span_exporter",
      lambda: otlp_span_processor,
  )
  monkeypatch.setattr(
      "google.adk.telemetry.setup._get_otel_logs_exporter",
      lambda: otlp_log_record_processor,
  )
  monkeypatch.setattr(
      "google.adk.telemetry.setup._get_otel_metrics_exporter",
      lambda: None,
  )
  adk_span_processor = mock.MagicMock()
  adk_log_record_processor = mock.MagicMock()

  maybe_set_otel_providers([
      OTelHooks(
          span_processors=[adk_span_processor],
          log_record_processors=[adk_log_record_processor],
      )
  ])

  tracer_provider.add_span_processor.assert_called_once_with(adk_span_processor)
  logger_provider.add_log_record_processor.assert_called_once_with(
      adk_log_record_processor
  )
  assert (
      otlp_span_processor
      not in tracer_provider.add_span_processor.call_args.args
  )
  assert (
      otlp_log_record_processor
      not in logger_provider.add_log_record_processor.call_args.args
  )


def test_maybe_set_otel_providers_extends_custom_logger_provider(
    monkeypatch: pytest.MonkeyPatch,
):
  """A custom logger provider is extended when it exposes the add method."""
  logger_provider = mock.Mock()
  monkeypatch.setattr(
      "opentelemetry._logs.get_logger_provider", lambda: logger_provider
  )
  set_logger_provider = mock.MagicMock()
  monkeypatch.setattr(
      "opentelemetry._logs.set_logger_provider", set_logger_provider
  )
  log_record_processor = mock.MagicMock()

  maybe_set_otel_providers(
      [OTelHooks(log_record_processors=[log_record_processor])]
  )

  logger_provider.add_log_record_processor.assert_called_once_with(
      log_record_processor
  )
  set_logger_provider.assert_not_called()


def test_maybe_set_otel_providers_preserves_noop_logger_provider(
    monkeypatch: pytest.MonkeyPatch,
):
  """A NoOpLoggerProvider is not replaced by ADK telemetry setup."""
  logger_provider = _logs.NoOpLoggerProvider()
  monkeypatch.setattr(
      "opentelemetry._logs.get_logger_provider", lambda: logger_provider
  )
  set_logger_provider = mock.MagicMock()
  monkeypatch.setattr(
      "opentelemetry._logs.set_logger_provider", set_logger_provider
  )

  maybe_set_otel_providers(
      [OTelHooks(log_record_processors=[mock.MagicMock()])]
  )

  set_logger_provider.assert_not_called()


@pytest.mark.parametrize(
    "getter, missing_module",
    [
        (
            _get_otel_span_exporter,
            "opentelemetry.exporter.otlp.proto.http.trace_exporter",
        ),
        (
            _get_otel_metrics_exporter,
            "opentelemetry.exporter.otlp.proto.http.metric_exporter",
        ),
        (
            _get_otel_logs_exporter,
            "opentelemetry.exporter.otlp.proto.http._log_exporter",
        ),
    ],
)
def test_get_otel_exporter_none_when_package_unavailable(
    getter, missing_module
):
  """A missing opentelemetry-exporter-otlp-proto-http disables the exporter
  instead of raising ModuleNotFoundError."""
  # Setting the module to None in sys.modules makes the `from ... import ...`
  # statement raise ImportError, simulating the package not being installed.
  with mock.patch.dict("sys.modules", {missing_module: None}):
    assert getter() is None


@pytest.mark.parametrize(
    "missing_module",
    [
        "opentelemetry.exporter.otlp.proto.http.trace_exporter",
        "opentelemetry.exporter.otlp.proto.http.metric_exporter",
        "opentelemetry.exporter.otlp.proto.http._log_exporter",
    ],
)
def test_maybe_set_otel_providers_does_not_raise_when_exporter_unavailable(
    missing_module: str,
    monkeypatch: pytest.MonkeyPatch,
    mock_os_environ,  # pylint: disable=unused-argument,redefined-outer-name
):
  """maybe_set_otel_providers degrades gracefully when an OTLP exporter package
  is missing rather than crashing telemetry setup."""
  monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "some-endpoint")

  with mock.patch.dict("sys.modules", {missing_module: None}):
    # Should not raise.
    maybe_set_otel_providers()
