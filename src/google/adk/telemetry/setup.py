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

from dataclasses import dataclass
from dataclasses import field
import logging
import os

from opentelemetry import _logs
from opentelemetry import metrics
from opentelemetry import trace
from opentelemetry._logs._internal import ProxyLoggerProvider
from opentelemetry.sdk._logs import LoggerProvider
from opentelemetry.sdk._logs import LogRecordProcessor
from opentelemetry.sdk._logs.export import BatchLogRecordProcessor
import opentelemetry.sdk.environment_variables as otel_env
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import MetricReader
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import OTELResourceDetector
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import SpanProcessor
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

logger = logging.getLogger("google_adk." + __name__)

# Emitted (with the signal name) when the OTLP-over-HTTP exporter package is
# missing. Formatted lazily by logging with the signal as the first argument.
_OTLP_HTTP_MISSING_MESSAGE = (
    "opentelemetry-exporter-otlp-proto-http is not installed; OTLP %s export"
    " configured via OTEL_EXPORTER_OTLP*_ENDPOINT is disabled. Install"
    " google-adk[otel] (or opentelemetry-exporter-otlp-proto-http directly) to"
    " enable it."
)


@dataclass
class OTelHooks:
  span_processors: list[SpanProcessor] = field(default_factory=list)
  metric_readers: list[MetricReader] = field(default_factory=list)
  log_record_processors: list[LogRecordProcessor] = field(default_factory=list)


def maybe_set_otel_providers(
    otel_hooks_to_setup: list[OTelHooks] | None = None,
    otel_resource: Resource | None = None,
) -> None:
  """Sets up OTel providers if hooks for a given telemetry type were passed.

  Additionally adds generic OTLP exporters based on following env variables:
  OTEL_EXPORTER_OTLP_ENDPOINT
  OTEL_EXPORTER_OTLP_TRACES_ENDPOINT
  OTEL_EXPORTER_OTLP_METRICS_ENDPOINT
  OTEL_EXPORTER_OTLP_LOGS_ENDPOINT
  See https://opentelemetry.io/docs/languages/sdk-configuration/otlp-exporter/
  for how they are used.

  If a tracer or logger provider was already globally set and supports adding
  processors, this function registers the hooks on that provider without
  replacing it. Otherwise, a new provider is created only when the global
  provider is still an OpenTelemetry proxy provider.

  Args:
    otel_hooks_to_setup: per-telemetry-type processors and readers to be added
      to OTel providers. If no hooks for a specific telemetry type are passed -
      provider will not be set.
    otel_resource: OTel resource to use in providers. If empty - default OTel
      resource detection will be used.
  """
  hooks_to_setup = list(otel_hooks_to_setup or ())
  otel_resource = otel_resource or _get_otel_resource()

  # Add generic OTel exporters based on OTel env variables.
  exporter_hooks = _get_otel_exporters()

  span_processors: list[SpanProcessor] = []
  internal_span_processors: list[SpanProcessor] = []
  metric_readers: list[MetricReader] = []
  log_record_processors: list[LogRecordProcessor] = []
  internal_log_record_processors: list[LogRecordProcessor] = []
  for otel_hooks in hooks_to_setup:
    span_processors.extend(otel_hooks.span_processors)
    internal_span_processors.extend(otel_hooks.span_processors)
    metric_readers.extend(otel_hooks.metric_readers)
    log_record_processors.extend(otel_hooks.log_record_processors)
    internal_log_record_processors.extend(otel_hooks.log_record_processors)
  span_processors.extend(exporter_hooks.span_processors)
  metric_readers.extend(exporter_hooks.metric_readers)
  log_record_processors.extend(exporter_hooks.log_record_processors)

  # Try to set up OTel tracing.
  if span_processors:
    tracer_provider = trace.get_tracer_provider()
    add_span_processor = getattr(tracer_provider, "add_span_processor", None)
    if callable(add_span_processor):
      for span_processor in internal_span_processors:
        add_span_processor(span_processor)
    elif isinstance(tracer_provider, trace.ProxyTracerProvider):
      new_tracer_provider = TracerProvider(resource=otel_resource)
      for span_processor in span_processors:
        new_tracer_provider.add_span_processor(span_processor)
      trace.set_tracer_provider(new_tracer_provider)

  # Try to set up OTel metrics.
  if metric_readers:
    metrics.set_meter_provider(
        MeterProvider(
            metric_readers=metric_readers,
            resource=otel_resource,
            # Not collecting on exit to avoid points being collected too close together.
            shutdown_on_exit=False,
        )
    )

  # Try to set up OTel logging.
  if log_record_processors:
    logger_provider = _logs.get_logger_provider()
    add_log_record_processor = getattr(
        logger_provider, "add_log_record_processor", None
    )
    if callable(add_log_record_processor):
      for log_record_processor in internal_log_record_processors:
        add_log_record_processor(log_record_processor)
    elif isinstance(logger_provider, ProxyLoggerProvider):
      new_logger_provider = LoggerProvider(resource=otel_resource)
      for log_record_processor in log_record_processors:
        new_logger_provider.add_log_record_processor(log_record_processor)
      _logs.set_logger_provider(new_logger_provider)


def _get_otel_resource() -> Resource:
  # The OTELResourceDetector populates resource labels from
  # environment variables like OTEL_SERVICE_NAME and OTEL_RESOURCE_ATTRIBUTES.
  return OTELResourceDetector().detect()


def _get_otel_exporters() -> OTelHooks:
  span_processors = []
  if os.getenv(otel_env.OTEL_EXPORTER_OTLP_ENDPOINT) or os.getenv(
      otel_env.OTEL_EXPORTER_OTLP_TRACES_ENDPOINT
  ):
    if (span_exporter := _get_otel_span_exporter()) is not None:
      span_processors.append(span_exporter)

  metric_readers = []
  if os.getenv(otel_env.OTEL_EXPORTER_OTLP_ENDPOINT) or os.getenv(
      otel_env.OTEL_EXPORTER_OTLP_METRICS_ENDPOINT
  ):
    if (metric_reader := _get_otel_metrics_exporter()) is not None:
      metric_readers.append(metric_reader)

  log_record_processors = []
  if os.getenv(otel_env.OTEL_EXPORTER_OTLP_ENDPOINT) or os.getenv(
      otel_env.OTEL_EXPORTER_OTLP_LOGS_ENDPOINT
  ):
    if (log_record_processor := _get_otel_logs_exporter()) is not None:
      log_record_processors.append(log_record_processor)

  return OTelHooks(
      span_processors=span_processors,
      metric_readers=metric_readers,
      log_record_processors=log_record_processors,
  )


def _get_otel_span_exporter() -> SpanProcessor | None:
  try:
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
  except (ImportError, AttributeError):
    logger.warning(_OTLP_HTTP_MISSING_MESSAGE, "trace")
    return None

  return BatchSpanProcessor(OTLPSpanExporter())


def _get_otel_metrics_exporter() -> MetricReader | None:
  try:
    from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
  except (ImportError, AttributeError):
    logger.warning(_OTLP_HTTP_MISSING_MESSAGE, "metric")
    return None

  return PeriodicExportingMetricReader(OTLPMetricExporter())


def _get_otel_logs_exporter() -> LogRecordProcessor | None:
  try:
    from opentelemetry.exporter.otlp.proto.http._log_exporter import OTLPLogExporter
  except (ImportError, AttributeError):
    logger.warning(_OTLP_HTTP_MISSING_MESSAGE, "log")
    return None

  return BatchLogRecordProcessor(OTLPLogExporter())
