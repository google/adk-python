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

from google.adk.telemetry import _agent_engine
from google.adk.telemetry import _gcp_resource
from google.adk.telemetry import google_cloud
from google.adk.telemetry._agent_engine import telemetry_user_agent_headers
from google.adk.telemetry._agent_engine_metric_exporter import MIN_EXPORT_INTERVAL_MS
from google.adk.telemetry._gcp_resource import _Project
from google.adk.telemetry.google_cloud import _DEFAULT_MTLS_TELEMETRY_LOGS_ENDPOINT
from google.adk.telemetry.google_cloud import _DEFAULT_MTLS_TELEMETRY_METRICS_ENDPOINT
from google.adk.telemetry.google_cloud import _DEFAULT_MTLS_TELEMETRY_TRACES_ENDPOINT
from google.adk.telemetry.google_cloud import _DEFAULT_TELEMETRY_LOGS_ENDPOINT
from google.adk.telemetry.google_cloud import _DEFAULT_TELEMETRY_METRICS_ENDPOINT
from google.adk.telemetry.google_cloud import _DEFAULT_TELEMETRY_TRACES_ENDPOINT
from google.adk.telemetry.google_cloud import _get_api_endpoint
from google.adk.telemetry.google_cloud import _get_gcp_logs_exporter
from google.adk.telemetry.google_cloud import _get_gcp_metrics_exporter
from google.adk.telemetry.google_cloud import _get_gcp_otlp_metric_exporter
from google.adk.telemetry.google_cloud import _get_gcp_span_exporter
from google.adk.telemetry.google_cloud import _use_client_cert_effective
from google.adk.telemetry.google_cloud import get_gcp_exporters
from google.adk.telemetry.google_cloud import get_gcp_resource
import google.auth.credentials
from google.auth.transport import mtls
from google.auth.transport import requests
from opentelemetry.exporter.otlp.proto.http import trace_exporter
from opentelemetry.sdk._logs import ReadWriteLogRecord
from opentelemetry.sdk._logs._internal import LogRecord
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource
import pytest


@pytest.fixture(autouse=True)
def mock_fetch_project():
  """Keeps the Resource Manager lookup off the network in every test."""

  def fake_fetch_project(project: str | None, credentials=None) -> _Project:
    """Mirrors the real contract: what went in comes back, the rest is faked."""
    del credentials  # The real lookup keys its memo on the project alone.
    if not project:
      return _Project(id="", number="")
    if project.isdecimal():
      return _Project(id=f"{project}-id", number=project)
    return _Project(id=project, number=f"{project}-number")

  # Both modules hold their own reference to it.
  with (
      mock.patch.object(
          google_cloud,
          "_fetch_project",
          autospec=True,
          side_effect=fake_fetch_project,
      ),
      mock.patch.object(
          _gcp_resource,
          "_fetch_project",
          autospec=True,
          side_effect=fake_fetch_project,
      ),
  ):
    yield


@pytest.mark.parametrize("enable_cloud_tracing", [True, False])
@pytest.mark.parametrize("enable_cloud_metrics", [True, False])
@pytest.mark.parametrize("enable_cloud_logging", [True, False])
def test_get_gcp_exporters(
    enable_cloud_tracing: bool,
    enable_cloud_metrics: bool,
    enable_cloud_logging: bool,
    monkeypatch: pytest.MonkeyPatch,
):
  """
  Test initializing correct providers in setup_otel
  when enabling telemetry via Google O11y.
  """
  # Arrange.
  # Mocking google.auth.default to improve the test time.
  auth_mock = mock.MagicMock()
  auth_mock.return_value = ("", "project-id")
  monkeypatch.setattr(
      "google.auth.default",
      auth_mock,
  )
  monkeypatch.setattr(
      "google.adk.telemetry.google_cloud._get_gcp_span_exporter",
      lambda credentials: mock.MagicMock(),
  )
  monkeypatch.setattr(
      "google.adk.telemetry.google_cloud._get_gcp_metrics_exporter",
      lambda google_auth: mock.MagicMock(),
  )
  monkeypatch.setattr(
      "google.adk.telemetry.google_cloud._get_gcp_logs_exporter",
      lambda credentials, project_id: mock.MagicMock(),
  )

  # Act.
  otel_hooks = get_gcp_exporters(
      enable_cloud_tracing=enable_cloud_tracing,
      enable_cloud_metrics=enable_cloud_metrics,
      enable_cloud_logging=enable_cloud_logging,
  )

  # Assert.
  # If given telemetry type was enabled,
  # the corresponding provider should be set.
  assert len(otel_hooks.span_processors) == (1 if enable_cloud_tracing else 0)
  assert len(otel_hooks.metric_readers) == (1 if enable_cloud_metrics else 0)
  assert len(otel_hooks.log_record_processors) == (
      1 if enable_cloud_logging else 0
  )
  # A service-account key file has requires_scopes=True and no scopes; the
  # scope must be requested explicitly or its token refresh fails with
  # invalid_scope.
  auth_mock.assert_called_once_with(scopes=[google_cloud._CLOUD_PLATFORM_SCOPE])


def test_get_gcp_span_exporter_none_when_otlp_unavailable():
  """A missing OTLP exporter package disables cloud tracing instead of
  raising."""
  credentials = mock.create_autospec(
      google.auth.credentials.Credentials, instance=True
  )
  # Setting the module to None in sys.modules makes the `from ... import ...`
  # statement raise ImportError, simulating the package not being installed.
  with mock.patch.dict(
      "sys.modules",
      {"opentelemetry.exporter.otlp.proto.http.trace_exporter": None},
  ):
    assert _get_gcp_span_exporter(credentials) is None


def test_get_gcp_logs_exporter_none_when_otlp_unavailable():
  """A missing OTLP exporter package disables cloud logging instead of
  raising."""
  credentials = mock.create_autospec(
      google.auth.credentials.Credentials, instance=True
  )
  # Setting the module to None in sys.modules makes the `from ... import ...`
  # statement raise ImportError, simulating the package not being installed.
  with mock.patch.dict(
      "sys.modules",
      {"opentelemetry.exporter.otlp.proto.http._log_exporter": None},
  ):
    assert _get_gcp_logs_exporter(credentials, "project-id") is None


@pytest.mark.parametrize("project_id_in_arg", ["project_id_in_arg", None])
@pytest.mark.parametrize("project_id_on_env", ["project_id_on_env", None])
def test_get_gcp_resource(
    project_id_in_arg: str | None,
    project_id_on_env: str | None,
    monkeypatch: pytest.MonkeyPatch,
):
  # Arrange.
  if project_id_on_env is not None:
    monkeypatch.setenv(
        "OTEL_RESOURCE_ATTRIBUTES", f"gcp.project_id={project_id_on_env}"
    )

  # Act.
  otel_resource = get_gcp_resource(project_id_in_arg)

  # Assert.
  expected_project_id = (
      project_id_on_env
      if project_id_on_env is not None
      else project_id_in_arg
      if project_id_in_arg is not None
      else None
  )
  assert otel_resource is not None
  assert (
      otel_resource.attributes.get("gcp.project_id", None)
      == expected_project_id
  )


def test_get_gcp_resource_is_not_agent_engine_off_agent_engine(
    monkeypatch: pytest.MonkeyPatch,
):
  """Local, GCE, GKE and Cloud Run runs are not Agent Engine deployments."""
  monkeypatch.delenv("GOOGLE_CLOUD_AGENT_ENGINE_ID", raising=False)

  otel_resource = get_gcp_resource("my-project")

  # Whatever the platform is, the GCP detector decides it -- not us.
  assert otel_resource.attributes.get("cloud.platform") != "gcp.agent_engine"
  assert "cloud.resource_id" not in otel_resource.attributes
  assert otel_resource.attributes["gcp.project_id"] == "my-project"


def test_get_gcp_resource_describes_the_agent_engine_deployment(
    monkeypatch: pytest.MonkeyPatch,
):
  monkeypatch.setenv("GOOGLE_CLOUD_AGENT_ENGINE_ID", "1234567890")
  monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")

  otel_resource = get_gcp_resource("my-project")

  assert otel_resource.attributes["cloud.platform"] == "gcp.agent_engine"
  assert otel_resource.attributes["service.name"] == "1234567890"
  assert otel_resource.attributes["cloud.region"] == "us-central1"
  assert otel_resource.attributes["cloud.account.id"] == "my-project"
  # Contributed by `Resource.create`, as they were before OTLP export.
  assert otel_resource.attributes["telemetry.sdk.language"] == "python"
  assert otel_resource.attributes["telemetry.sdk.name"] == "opentelemetry"


def test_get_gcp_resource_sets_standard_cloud_resource_id(
    monkeypatch: pytest.MonkeyPatch,
):
  # Arrange.
  monkeypatch.setenv("GOOGLE_CLOUD_AGENT_ENGINE_ID", "1234567890")
  monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")

  # Act.
  otel_resource = get_gcp_resource("my-project")

  # Assert.
  # The Agent Engine dashboard filters on the OTel-standard key.
  assert otel_resource.attributes.get("cloud.resource_id") == (
      "//aiplatform.googleapis.com/projects/my-project"
      "/locations/us-central1/reasoningEngines/1234567890"
  )
  assert "cloud.resource.id" not in otel_resource.attributes


@mock.patch.object(mtls, "should_use_client_cert", autospec=True)
def test_use_client_cert_effective_from_mtls(mock_should_use):
  mock_should_use.return_value = True
  assert _use_client_cert_effective()

  mock_should_use.return_value = False
  assert not _use_client_cert_effective()


def test_use_client_cert_effective_from_env(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
  with mock.patch.object(
      mtls,
      "should_use_client_cert",
      autospec=True,
      side_effect=AttributeError,
  ):
    monkeypatch.setenv("GOOGLE_API_USE_CLIENT_CERTIFICATE", "true")
    assert _use_client_cert_effective()

    monkeypatch.setenv("GOOGLE_API_USE_CLIENT_CERTIFICATE", "false")
    assert not _use_client_cert_effective()

    # Test invalid value defaults to False
    monkeypatch.setenv("GOOGLE_API_USE_CLIENT_CERTIFICATE", "maybe")
    assert not _use_client_cert_effective()
    assert (
        "Environment variable `GOOGLE_API_USE_CLIENT_CERTIFICATE` must be"
        " either `true` or `false`"
        in caplog.text
    )


@pytest.mark.parametrize(
    "env_val, cert_source, expected",
    [
        ("auto", lambda: b"cert", _DEFAULT_MTLS_TELEMETRY_TRACES_ENDPOINT),
        ("auto", None, _DEFAULT_TELEMETRY_TRACES_ENDPOINT),
        ("always", None, _DEFAULT_MTLS_TELEMETRY_TRACES_ENDPOINT),
        ("never", lambda: b"cert", _DEFAULT_TELEMETRY_TRACES_ENDPOINT),
        ("invalid", None, _DEFAULT_TELEMETRY_TRACES_ENDPOINT),
    ],
)
def test_get_api_endpoint(
    env_val,
    cert_source,
    expected,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
  monkeypatch.setenv("GOOGLE_API_USE_MTLS_ENDPOINT", env_val)
  if env_val == "invalid":
    assert (
        _get_api_endpoint(
            cert_source,
            _DEFAULT_TELEMETRY_TRACES_ENDPOINT,
            _DEFAULT_MTLS_TELEMETRY_TRACES_ENDPOINT,
        )
        == expected
    )
    assert (
        "Environment variable `GOOGLE_API_USE_MTLS_ENDPOINT` must be one of"
        in caplog.text
    )
  else:
    assert (
        _get_api_endpoint(
            cert_source,
            _DEFAULT_TELEMETRY_TRACES_ENDPOINT,
            _DEFAULT_MTLS_TELEMETRY_TRACES_ENDPOINT,
        )
        == expected
    )


@pytest.mark.parametrize(
    "env_val, cert_source, expected",
    [
        ("auto", lambda: b"cert", _DEFAULT_MTLS_TELEMETRY_METRICS_ENDPOINT),
        ("auto", None, _DEFAULT_TELEMETRY_METRICS_ENDPOINT),
        ("always", None, _DEFAULT_MTLS_TELEMETRY_METRICS_ENDPOINT),
        ("never", lambda: b"cert", _DEFAULT_TELEMETRY_METRICS_ENDPOINT),
    ],
)
def test_get_api_endpoint_for_metrics(
    env_val,
    cert_source,
    expected,
    monkeypatch: pytest.MonkeyPatch,
):
  """The same mTLS matrix, with the endpoints overridden for metrics."""
  monkeypatch.setenv("GOOGLE_API_USE_MTLS_ENDPOINT", env_val)

  assert (
      _get_api_endpoint(
          cert_source,
          _DEFAULT_TELEMETRY_METRICS_ENDPOINT,
          _DEFAULT_MTLS_TELEMETRY_METRICS_ENDPOINT,
      )
      == expected
  )


@mock.patch.object(requests, "AuthorizedSession", autospec=True)
@mock.patch(
    "opentelemetry.exporter.otlp.proto.http.trace_exporter.OTLPSpanExporter",
    autospec=True,
)
@mock.patch(
    "google.adk.telemetry.google_cloud.BatchSpanProcessor", autospec=True
)
@mock.patch(
    "google.adk.telemetry.google_cloud._use_client_cert_effective",
    autospec=True,
)
@mock.patch(
    "google.auth.transport.mtls.has_default_client_cert_source", autospec=True
)
@mock.patch(
    "google.auth.transport.mtls.default_client_cert_source", autospec=True
)
def test_get_gcp_span_exporter_mtls(
    mock_default_cert: mock.MagicMock,
    mock_has_cert: mock.MagicMock,
    mock_use_cert: mock.MagicMock,
    mock_batch: mock.MagicMock,
    mock_exporter: mock.MagicMock,
    mock_session: mock.MagicMock,
):
  credentials = mock.create_autospec(
      google.auth.credentials.Credentials, instance=True
  )
  mock_use_cert.return_value = True
  mock_has_cert.return_value = True
  mock_default_cert.return_value = b"cert"

  _get_gcp_span_exporter(credentials)

  mock_session.assert_called_once_with(credentials=credentials)
  mock_session.return_value.configure_mtls_channel.assert_called_once()
  mock_exporter.assert_called_once_with(
      session=mock_session.return_value,
      endpoint=_DEFAULT_MTLS_TELEMETRY_TRACES_ENDPOINT,
      headers=None,
  )


@mock.patch.object(requests, "AuthorizedSession", autospec=True)
@mock.patch(
    "opentelemetry.exporter.otlp.proto.http.metric_exporter.OTLPMetricExporter",
    autospec=True,
)
@mock.patch(
    "google.adk.telemetry.google_cloud._use_client_cert_effective",
    autospec=True,
)
@mock.patch(
    "google.auth.transport.mtls.has_default_client_cert_source", autospec=True
)
@mock.patch(
    "google.auth.transport.mtls.default_client_cert_source", autospec=True
)
def test_get_gcp_otlp_metric_exporter_mtls(
    mock_default_cert: mock.MagicMock,
    mock_has_cert: mock.MagicMock,
    mock_use_cert: mock.MagicMock,
    mock_exporter: mock.MagicMock,
    mock_session: mock.MagicMock,
):
  """Metrics take the mTLS branch onto the *metrics* endpoint, not traces'."""
  credentials = mock.create_autospec(
      google.auth.credentials.Credentials, instance=True
  )
  mock_use_cert.return_value = True
  mock_has_cert.return_value = True
  mock_default_cert.return_value = b"cert"

  _get_gcp_otlp_metric_exporter(google_auth=(credentials, "project-id"))

  mock_session.assert_called_once_with(credentials=credentials)
  mock_session.return_value.configure_mtls_channel.assert_called_once()
  mock_exporter.assert_called_once_with(
      session=mock_session.return_value,
      endpoint=_DEFAULT_MTLS_TELEMETRY_METRICS_ENDPOINT,
      headers=None,
  )


@mock.patch.object(requests, "AuthorizedSession", autospec=True)
@mock.patch(
    "opentelemetry.exporter.otlp.proto.http.metric_exporter.OTLPMetricExporter",
    autospec=True,
)
@mock.patch(
    "google.adk.telemetry.google_cloud._use_client_cert_effective",
    autospec=True,
)
def test_get_gcp_otlp_metric_exporter_no_mtls(
    mock_use_cert: mock.MagicMock,
    mock_exporter: mock.MagicMock,
    mock_session: mock.MagicMock,
):
  """Without a client cert, export goes to the plain metrics endpoint."""
  credentials = mock.create_autospec(
      google.auth.credentials.Credentials, instance=True
  )
  mock_use_cert.return_value = False

  _get_gcp_otlp_metric_exporter(google_auth=(credentials, "project-id"))

  mock_session.return_value.configure_mtls_channel.assert_not_called()
  mock_exporter.assert_called_once_with(
      session=mock_session.return_value,
      endpoint=_DEFAULT_TELEMETRY_METRICS_ENDPOINT,
      headers=None,
  )


@mock.patch.object(requests, "AuthorizedSession", autospec=True)
@mock.patch(
    "opentelemetry.exporter.otlp.proto.http.metric_exporter.OTLPMetricExporter",
    autospec=True,
)
@mock.patch(
    "google.adk.telemetry.google_cloud._use_client_cert_effective",
    autospec=True,
)
def test_get_gcp_otlp_metric_exporter_sends_agent_engine_user_agent(
    mock_use_cert: mock.MagicMock,
    mock_exporter: mock.MagicMock,
    mock_session: mock.MagicMock,
    monkeypatch: pytest.MonkeyPatch,
):
  """Agent Engine attributes metric traffic via the User-Agent header."""
  credentials = mock.create_autospec(
      google.auth.credentials.Credentials, instance=True
  )
  mock_use_cert.return_value = False
  monkeypatch.setenv("GOOGLE_CLOUD_AGENT_ENGINE_ENABLE_TELEMETRY", "1")

  _get_gcp_otlp_metric_exporter(google_auth=(credentials, "project-id"))

  headers = mock_exporter.call_args.kwargs["headers"]
  assert headers == telemetry_user_agent_headers()
  assert headers["User-Agent"].startswith("Vertex-Agent-Engine/")


def test_get_gcp_otlp_metric_exporter_uses_default_credentials(
    monkeypatch: pytest.MonkeyPatch,
):
  """Omitting google_auth falls back to google.auth.default()."""
  credentials = mock.create_autospec(
      google.auth.credentials.Credentials, instance=True
  )
  auth_default = mock.MagicMock(return_value=(credentials, "project-id"))
  monkeypatch.setattr("google.auth.default", auth_default)
  session = mock.MagicMock(name="session")
  monkeypatch.setattr(
      "google.auth.transport.requests.AuthorizedSession",
      lambda credentials: session,
  )
  monkeypatch.setattr(
      "google.adk.telemetry.google_cloud._use_client_cert_effective",
      lambda: False,
  )
  exporter = mock.MagicMock(name="exporter")
  monkeypatch.setattr(
      "opentelemetry.exporter.otlp.proto.http.metric_exporter.OTLPMetricExporter",
      lambda **kwargs: exporter,
  )

  assert _get_gcp_otlp_metric_exporter() is exporter
  # A service-account key file has requires_scopes=True and no scopes; the
  # scope must be requested explicitly or its token refresh fails with
  # invalid_scope.
  auth_default.assert_called_once_with(
      scopes=[google_cloud._CLOUD_PLATFORM_SCOPE]
  )


def test_get_gcp_metrics_exporter_wraps_otlp_in_periodic_reader(
    monkeypatch: pytest.MonkeyPatch,
):
  """Off Agent Engine, metrics go through a 5s periodic reader over OTLP."""
  exporter = mock.MagicMock(name="exporter")
  monkeypatch.setattr(
      "google.adk.telemetry.google_cloud._get_gcp_otlp_metric_exporter",
      lambda google_auth: exporter,
  )
  captured = {}

  def _reader(exp, export_interval_millis):
    captured["exporter"] = exp
    captured["interval"] = export_interval_millis
    return mock.MagicMock(spec=PeriodicExportingMetricReader)

  monkeypatch.setattr(
      "google.adk.telemetry.google_cloud.PeriodicExportingMetricReader", _reader
  )

  reader = _get_gcp_metrics_exporter(("credentials", "project-id"))

  assert reader is not None
  assert captured == {"exporter": exporter, "interval": MIN_EXPORT_INTERVAL_MS}


def test_get_gcp_metrics_exporter_none_when_otlp_unavailable(
    monkeypatch: pytest.MonkeyPatch,
):
  """A missing OTLP exporter package disables metrics instead of raising."""
  monkeypatch.setattr(
      "google.adk.telemetry.google_cloud._get_gcp_otlp_metric_exporter",
      lambda google_auth: None,
  )

  assert _get_gcp_metrics_exporter(("credentials", "project-id")) is None


@pytest.fixture(autouse=True)
def _clear_agent_engine_metrics_cache():
  """The memoized agent-engine metrics builder must not leak across tests."""
  _agent_engine._get_agent_engine_metrics_setup.cache_clear()
  yield
  _agent_engine._get_agent_engine_metrics_setup.cache_clear()


def test_agent_engine_uses_only_request_driven_reader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  """On Agent Engine there must be exactly one metric reader: two exporters
  would double-report every point."""
  monkeypatch.delenv("GOOGLE_CLOUD_AGENT_ENGINE_ID", raising=False)
  monkeypatch.setattr(
      "google.auth.default", lambda **kwargs: ("", "project-id")
  )
  fake_state = mock.MagicMock(name="metrics_state")
  monkeypatch.setattr(
      "google.adk.telemetry.google_cloud._get_agent_engine_metrics_setup",
      lambda: fake_state,
  )
  monkeypatch.setattr(
      "google.adk.telemetry.google_cloud._get_gcp_otlp_metric_exporter",
      lambda google_auth=None: mock.MagicMock(name="otlp_exporter"),
  )

  otel_hooks = get_gcp_exporters(enable_cloud_metrics=True)

  assert otel_hooks.metric_readers == [fake_state.reader]
  assert otel_hooks.span_processors == [fake_state.span_processor]


@mock.patch.object(requests, "AuthorizedSession", autospec=True)
@mock.patch(
    "opentelemetry.exporter.otlp.proto.http._log_exporter.OTLPLogExporter",
    autospec=True,
)
@mock.patch(
    "google.adk.telemetry.google_cloud._use_client_cert_effective",
    autospec=True,
)
def test_get_gcp_logs_exporter_targets_telemetry_api(
    mock_use_cert: mock.MagicMock,
    mock_exporter: mock.MagicMock,
    mock_session: mock.MagicMock,
):
  """Logs go to telemetry.googleapis.com, not the Cloud Logging API."""
  credentials = mock.create_autospec(
      google.auth.credentials.Credentials, instance=True
  )
  mock_use_cert.return_value = False

  _get_gcp_logs_exporter(credentials, "my-project")

  mock_session.assert_called_once_with(credentials=credentials)
  mock_exporter.assert_called_once_with(
      session=mock_session.return_value,
      endpoint=_DEFAULT_TELEMETRY_LOGS_ENDPOINT,
      headers=telemetry_user_agent_headers(),
  )


@mock.patch.object(requests, "AuthorizedSession", autospec=True)
@mock.patch(
    "opentelemetry.exporter.otlp.proto.http._log_exporter.OTLPLogExporter",
    autospec=True,
)
@mock.patch(
    "google.adk.telemetry.google_cloud._use_client_cert_effective",
    autospec=True,
)
@mock.patch(
    "google.auth.transport.mtls.has_default_client_cert_source", autospec=True
)
@mock.patch(
    "google.auth.transport.mtls.default_client_cert_source", autospec=True
)
def test_get_gcp_logs_exporter_mtls(
    mock_default_cert: mock.MagicMock,
    mock_has_cert: mock.MagicMock,
    mock_use_cert: mock.MagicMock,
    mock_exporter: mock.MagicMock,
    mock_session: mock.MagicMock,
):
  """Logs take the mTLS branch onto the *logs* endpoint."""
  credentials = mock.create_autospec(
      google.auth.credentials.Credentials, instance=True
  )
  mock_use_cert.return_value = True
  mock_has_cert.return_value = True
  mock_default_cert.return_value = b"cert"

  _get_gcp_logs_exporter(credentials, "my-project")

  mock_session.return_value.configure_mtls_channel.assert_called_once()
  mock_exporter.assert_called_once_with(
      session=mock_session.return_value,
      endpoint=_DEFAULT_MTLS_TELEMETRY_LOGS_ENDPOINT,
      headers=telemetry_user_agent_headers(),
  )


def _emit(
    processor, resource: Resource | None = None, **log_record_kwargs
) -> ReadWriteLogRecord:
  """Runs a record through `processor` and returns it as the exporter sees it."""
  return _emit_record(
      processor,
      ReadWriteLogRecord(
          log_record=LogRecord(**log_record_kwargs),
          resource=resource if resource is not None else Resource.get_empty(),
      ),
  )


def _emit_record(processor, record: ReadWriteLogRecord) -> ReadWriteLogRecord:
  """Returns the record `processor` forwards to the batching base class."""
  forwarded = []
  with mock.patch.object(
      type(processor).__mro__[1],
      "on_emit",
      lambda self, emitted: forwarded.append(emitted),
  ):
    processor.on_emit(record)
  return forwarded[0]


@pytest.mark.parametrize(
    "agent_engine_id, log_name_env, expected_default",
    [
        (None, None, "adk-otel"),
        (None, "custom-log", "custom-log"),
        (
            "1234567890",
            None,
            "aiplatform.googleapis.com/reasoning_engine_stdout",
        ),
    ],
)
def test_logs_exporter_falls_back_to_default_log_name(
    agent_engine_id: str | None,
    log_name_env: str | None,
    expected_default: str,
    monkeypatch: pytest.MonkeyPatch,
):
  """Unnamed records keep the log name the Cloud Logging exporter gave them.

  telemetry.googleapis.com would otherwise file them under a generic `otlp`
  log, breaking existing log filters.
  """
  monkeypatch.delenv("GOOGLE_CLOUD_AGENT_ENGINE_ID", raising=False)
  monkeypatch.delenv("GCP_DEFAULT_LOG_NAME", raising=False)
  if agent_engine_id is not None:
    monkeypatch.setenv("GOOGLE_CLOUD_AGENT_ENGINE_ID", agent_engine_id)
  if log_name_env is not None:
    monkeypatch.setenv("GCP_DEFAULT_LOG_NAME", log_name_env)
  monkeypatch.setattr(requests, "AuthorizedSession", mock.MagicMock())
  credentials = mock.create_autospec(
      google.auth.credentials.Credentials, instance=True
  )

  processor = _get_gcp_logs_exporter(credentials, "my-project")

  assert (
      _emit(processor).log_record.attributes["gcp.log_name"] == expected_default
  )
  processor.shutdown()


def test_logs_exporter_preserves_event_name_as_label(
    monkeypatch: pytest.MonkeyPatch,
):
  """The Cloud Logging exporter published `event.name` as a log entry label."""
  monkeypatch.delenv("GOOGLE_CLOUD_AGENT_ENGINE_ID", raising=False)
  monkeypatch.setattr(requests, "AuthorizedSession", mock.MagicMock())
  credentials = mock.create_autospec(
      google.auth.credentials.Credentials, instance=True
  )

  processor = _get_gcp_logs_exporter(credentials, "my-project")

  record = _emit(
      processor, event_name="gen_ai.client.inference.operation.details"
  )

  assert dict(record.log_record.attributes) == {
      "event.name": "gen_ai.client.inference.operation.details",
      "gcp.log_name": "adk-otel",
  }
  # Cloud Logging names the log after `event_name` ahead of `gcp.log_name`, as
  # CloudLoggingExporter did. Dropping it renames the log, and with it every
  # sink named after the log id: a BigQuery sink stops filling
  # `gen_ai_client_inference_operation_details` and starts an `adk_otel` table
  # nothing reads. `gcp.log_name` stays as the fallback for unnamed records.
  assert (
      record.log_record.event_name
      == "gen_ai.client.inference.operation.details"
  )
  processor.shutdown()


def test_logs_exporter_keeps_explicit_log_name(
    monkeypatch: pytest.MonkeyPatch,
):
  """An explicit `gcp.log_name` wins over the default, as it did before."""
  monkeypatch.delenv("GOOGLE_CLOUD_AGENT_ENGINE_ID", raising=False)
  monkeypatch.setattr(requests, "AuthorizedSession", mock.MagicMock())
  credentials = mock.create_autospec(
      google.auth.credentials.Credentials, instance=True
  )

  processor = _get_gcp_logs_exporter(credentials, "my-project")

  record = _emit(processor, attributes={"gcp.log_name": "my-log"})
  assert record.log_record.attributes["gcp.log_name"] == "my-log"
  processor.shutdown()


def _agent_engine_logs_processor(monkeypatch: pytest.MonkeyPatch):
  """Returns the log processor as it is built on Agent Engine."""
  monkeypatch.setattr(requests, "AuthorizedSession", mock.MagicMock())
  credentials = mock.create_autospec(
      google.auth.credentials.Credentials, instance=True
  )
  return _get_gcp_logs_exporter(credentials, "my-project")


def test_logs_processor_pins_reasoning_engine_monitored_resource(
    monkeypatch: pytest.MonkeyPatch,
):
  """Logs must land on the same MonitoredResource the old exporter produced."""
  monkeypatch.setenv("GOOGLE_CLOUD_AGENT_ENGINE_ID", "1234567890")
  monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
  processor = _agent_engine_logs_processor(monkeypatch)

  attributes = _emit(processor).resource.attributes

  assert (
      attributes["gcp.resource_type"]
      == "aiplatform.googleapis.com/ReasoningEngine"
  )
  assert attributes["location"] == "us-central1"
  assert attributes["reasoning_engine_id"] == "1234567890"
  # Must be a full resource name. A bare project id makes Cloud Logging build
  # an invalid log name, and the export fails with HTTP 400.
  assert attributes["resource_container"] == "projects/my-project"
  # Traces and metrics must not see the type hint: the metrics pipeline reads
  # the same key and would move Agent Engine off `prometheus_target`.
  assert "gcp.resource_type" not in get_gcp_resource("my-project").attributes
  processor.shutdown()


def test_logs_processor_pins_without_a_location(
    monkeypatch: pytest.MonkeyPatch,
):
  """A missing location empties the label rather than dropping the pin.

  Every log line from one deployment must land on the same MonitoredResource,
  so the set of labels can't depend on which env vars happen to be set.
  """
  monkeypatch.setenv("GOOGLE_CLOUD_AGENT_ENGINE_ID", "1234567890")
  monkeypatch.delenv("GOOGLE_CLOUD_AGENT_ENGINE_LOCATION", raising=False)
  monkeypatch.delenv("GOOGLE_CLOUD_LOCATION", raising=False)
  processor = _agent_engine_logs_processor(monkeypatch)

  attributes = _emit(processor).resource.attributes

  assert (
      attributes["gcp.resource_type"]
      == "aiplatform.googleapis.com/ReasoningEngine"
  )
  assert attributes["location"] == ""
  processor.shutdown()


def test_logs_processor_republishes_service_version_as_a_label(
    monkeypatch: pytest.MonkeyPatch,
):
  """Resource attributes are dropped once ingested as a MonitoredResource."""
  monkeypatch.setenv("GOOGLE_CLOUD_AGENT_ENGINE_ID", "1234567890")
  processor = _agent_engine_logs_processor(monkeypatch)

  record = _emit(
      processor, resource=Resource(attributes={"service.version": "42"})
  )

  assert record.log_record.attributes["service.version"] == "42"
  processor.shutdown()


def test_logs_processor_drops_the_event_name_on_agent_engine(
    monkeypatch: pytest.MonkeyPatch,
):
  """On Agent Engine every record shares the one log the stdout pipeline had."""
  monkeypatch.setenv("GOOGLE_CLOUD_AGENT_ENGINE_ID", "1234567890")
  processor = _agent_engine_logs_processor(monkeypatch)

  record = _emit(
      processor, event_name="gen_ai.client.inference.operation.details"
  )

  assert not record.log_record.event_name
  assert (
      record.log_record.attributes["event.name"]
      == "gen_ai.client.inference.operation.details"
  )
  assert (
      record.log_record.attributes["gcp.log_name"]
      == "aiplatform.googleapis.com/reasoning_engine_stdout"
  )
  processor.shutdown()


def test_logs_processor_leaves_the_resource_alone_off_agent_engine(
    monkeypatch: pytest.MonkeyPatch,
):
  """Outside Agent Engine, normal GCP resource detection still applies."""
  monkeypatch.delenv("GOOGLE_CLOUD_AGENT_ENGINE_ID", raising=False)
  processor = _agent_engine_logs_processor(monkeypatch)

  record = _emit(processor)

  assert "gcp.resource_type" not in record.resource.attributes
  assert "service.version" not in record.log_record.attributes
  processor.shutdown()


def test_logs_processor_does_not_mutate_the_record_it_is_handed(
    monkeypatch: pytest.MonkeyPatch,
):
  """The provider hands the same record to every processor it has."""
  monkeypatch.setenv("GOOGLE_CLOUD_AGENT_ENGINE_ID", "1234567890")
  processor = _agent_engine_logs_processor(monkeypatch)
  incoming = ReadWriteLogRecord(
      log_record=LogRecord(event_name="gen_ai.choice", attributes={"a": "1"}),
      resource=Resource(attributes={"service.version": "42"}),
  )

  emitted = _emit_record(processor, incoming)

  assert emitted is not incoming
  assert incoming.log_record.event_name == "gen_ai.choice"
  assert dict(incoming.log_record.attributes) == {"a": "1"}
  assert "gcp.resource_type" not in incoming.resource.attributes
  assert emitted.log_record.attributes["event.name"] == "gen_ai.choice"
  processor.shutdown()
