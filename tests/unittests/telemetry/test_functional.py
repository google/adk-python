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

from contextlib import aclosing
from dataclasses import dataclass
from importlib import metadata
from typing import Any
from typing import AsyncGenerator

from google.adk.models.llm_response import LlmResponse
from google.adk.telemetry import _genai_instrumentor
from google.adk.telemetry import tracing
from opentelemetry.instrumentation.dependencies import get_dependency_conflicts
from opentelemetry.instrumentation.google_genai import GoogleGenAiSdkInstrumentor
from opentelemetry.sdk._logs.export import InMemoryLogRecordExporter
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
import pytest

from .functional._aclosing import aclosing_wrapping_assertions
from .functional._recording import check_case
from .functional._recording import FunctionalTestCase
from .functional.scenarios.agent import build_test_runner
from .functional.scenarios.agent import run_agent_scenario
from .functional.scenarios.conversation import TOOL_ERROR
from .functional.scenarios.inference import mock_test_model
from .functional.scenarios.mcp import build_mcp_test_runner
from .functional.scenarios.mcp import FakeMcpSession
from .functional.scenarios.telemetry_setup import _PATCHED_COUNTERS
from .functional.scenarios.telemetry_setup import _PATCHED_HISTOGRAMS
from .functional.scenarios.telemetry_setup import ADK_TELEMETRY_SCHEMA_VERSION_OPT_IN
from .functional.scenarios.telemetry_setup import CAPTURE_CONTENT
from .functional.scenarios.telemetry_setup import CounterSpec
from .functional.scenarios.telemetry_setup import EXPERIMENTAL_OPT_IN
from .functional.scenarios.telemetry_setup import HistogramSpec
from .functional.scenarios.telemetry_setup import install_telemetry
from .functional.scenarios.telemetry_setup import OTEL_OPT_IN
from .functional_test_cases import ALL_CASES
from .functional_test_cases import GROUNDING_CASE
from .functional_test_cases import MCP_CASE
from .functional_test_cases import MCP_HTTP_CASE

CASES = [*ALL_CASES, GROUNDING_CASE, MCP_CASE, MCP_HTTP_CASE]


@pytest.mark.parametrize(
    "spec",
    [*_PATCHED_HISTOGRAMS, *_PATCHED_COUNTERS],
    ids=lambda spec: spec.attr,
)
def test_patched_instrument_keeps_its_production_name(
    spec: HistogramSpec | CounterSpec,
) -> None:
  """The harness re-creates each instrument under the name ADK ships it as.

  ``install_telemetry`` swaps the instruments out by attribute and names the
  replacements itself, so a metric renamed in ``_metrics`` would otherwise go
  on being recorded -- and asserted -- under its old name, in the goldens and
  in every test that reads a point by name.
  """
  instrument = getattr(spec.module, spec.attr)
  # ADK builds its instruments before a meter provider is set, so they are
  # proxies, which keep the name privately rather than as a property.
  name = getattr(instrument, "name", None) or instrument._name

  assert name == spec.metric_name


@pytest.mark.parametrize(
    "case", CASES, ids=lambda c: f"{c.scenario}-{c.test_id}"
)
@pytest.mark.asyncio
async def test_telemetry_schema(case: FunctionalTestCase) -> None:
  """Tests creation of spans/logs/metrics in an E2E runner invocation.

  Asserts the entire telemetry schema (spans + attributes + per-span logs +
  recorded metric points) ADK's own instrumentation records matches the
  golden, under the case's semconv + content-capture configuration, and that
  the OTel instrumentor diverges from it only where it already did.
  """
  await check_case(case)


@pytest.mark.asyncio
async def test_async_generators_wrapped_in_aclosing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Asserts each async generator iterated by the scenario is wrapped in ``aclosing``.

  Necessary because instrumentation utilizes contextvars, which run into
  "ContextVar was created in a different Context" errors when a given
  coroutine gets indeterminately suspended.
  """
  install_telemetry(
      monkeypatch,
      InMemorySpanExporter(),
      InMemoryLogRecordExporter(),
      InMemoryMetricReader(),
  )

  with aclosing_wrapping_assertions():
    await run_agent_scenario(build_test_runner(mock_test_model()))


@pytest.mark.asyncio
async def test_aclosing_assertion_rejects_unwrapped_generator() -> None:
  """Iterating an async generator outside aclosing raises AssertionError."""

  async def _gen() -> AsyncGenerator[int, None]:
    yield 1

  gen = _gen()
  try:
    with aclosing_wrapping_assertions():
      with pytest.raises(AssertionError, match="not wrapped in aclosing"):
        await anext(gen)
  finally:
    await gen.aclose()


@pytest.mark.asyncio
async def test_aclosing_assertion_rejects_unentered_aclosing() -> None:
  """An aclosing created but never entered does not count as wrapping."""

  async def _gen() -> AsyncGenerator[int, None]:
    yield 1

  gen = _gen()
  _ = aclosing(gen)
  try:
    with aclosing_wrapping_assertions():
      with pytest.raises(AssertionError, match="not wrapped in aclosing"):
        await anext(gen)
  finally:
    await gen.aclose()


@pytest.mark.asyncio
async def test_aclosing_assertion_ignores_non_weakrefable_resource() -> None:
  """Non-weakrefable non-generator resources work inside aclosing."""

  class _SlottedCloser:
    __slots__ = ("closed",)

    def __init__(self) -> None:
      self.closed = False

    async def aclose(self) -> None:
      self.closed = True

  resource = _SlottedCloser()
  with aclosing_wrapping_assertions():
    async with aclosing(resource) as entered:
      assert entered is resource
  assert resource.closed


@pytest.mark.asyncio
async def test_aclosing_assertion_ignores_unhashable_resource() -> None:
  """Unhashable non-generator resources work inside aclosing."""

  @dataclass
  class _UnhashableCloser:
    closed: bool = False

    async def aclose(self) -> None:
      self.closed = True

  resource = _UnhashableCloser()
  with aclosing_wrapping_assertions():
    async with aclosing(resource) as entered:
      assert entered is resource
  assert resource.closed


@pytest.mark.asyncio
async def test_aclosing_assertion_restores_hooks_after_exit() -> None:
  """Exiting the assertion context restores the original aclosing methods."""
  orig_aenter = aclosing.__aenter__
  orig_aexit = aclosing.__aexit__
  with aclosing_wrapping_assertions():
    pass
  assert aclosing.__aenter__ is orig_aenter
  assert aclosing.__aexit__ is orig_aexit


@pytest.mark.asyncio
async def test_span_opened_by_the_model_does_not_parent_the_tool_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  """A span the model opens must not adopt the tool call that follows it.

  The goldens pin that ``execute_tool`` hangs off ``invoke_agent`` rather
  than off ADK's own model-call spans. This pins the same for a span a
  caller's model wrapper opens around its request: it is only current while
  the model is answering, so it cannot become an ancestor of work the flow
  starts once the answer is in.
  """
  span_exporter = InMemorySpanExporter()
  install_telemetry(
      monkeypatch,
      span_exporter,
      InMemoryLogRecordExporter(),
      InMemoryMetricReader(),
  )
  wrapper_provider = TracerProvider()
  wrapper_provider.add_span_processor(SimpleSpanProcessor(span_exporter))
  wrapper_tracer = wrapper_provider.get_tracer(__name__)

  runner = build_test_runner(mock_test_model())
  model_type = type(runner.agent.canonical_model)
  respond = model_type.generate_content_async

  async def _respond_within_a_span(
      self, *args: Any, **kwargs: Any
  ) -> AsyncGenerator[LlmResponse, None]:
    with wrapper_tracer.start_as_current_span("model_wrapper"):
      async for response in respond(self, *args, **kwargs):
        yield response

  monkeypatch.setattr(
      model_type, "generate_content_async", _respond_within_a_span
  )

  await run_agent_scenario(runner)

  spans = {
      span.context.span_id: span for span in span_exporter.get_finished_spans()
  }
  wrapper_span_ids = {
      span_id for span_id, span in spans.items() if span.name == "model_wrapper"
  }
  tool_spans = [
      span for span in spans.values() if span.name.startswith("execute_tool")
  ]

  assert wrapper_span_ids
  assert tool_spans
  for span in tool_spans:
    assert span.parent is not None
    assert span.parent.span_id not in wrapper_span_ids
    assert spans[span.parent.span_id].name.startswith("invoke_agent")


@pytest.mark.asyncio
async def test_exception_preserves_attributes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Test when an exception occurs during tool execution, span attributes are still present on spans where they are expected."""

  span_exporter = InMemorySpanExporter()
  install_telemetry(
      monkeypatch,
      span_exporter,
      InMemoryLogRecordExporter(),
      InMemoryMetricReader(),
  )

  with pytest.raises(ValueError, match="This tool always fails"):
    _ = await run_agent_scenario(
        build_test_runner(mock_test_model(), tool_exception=TOOL_ERROR)
    )

  spans = span_exporter.get_finished_spans()

  assert len(spans) > 1
  assert all(
      span.attributes is not None and len(span.attributes) > 0
      for span in spans
      if span.name != "invocation"  # not expected to have attributes
  )


@pytest.mark.parametrize(
    "semconv_opt_in,adk_records",
    [
        (EXPERIMENTAL_OPT_IN, False),
        (None, True),
    ],
    ids=["experimental_defers_to_instrumentor", "stable_is_recorded_by_adk"],
)
@pytest.mark.asyncio
async def test_who_records_the_inference_when_already_instrumented(
    monkeypatch: pytest.MonkeyPatch,
    semconv_opt_in: str | None,
    adk_records: bool,
) -> None:
  """Which of ADK and the instrumentor records the inference."""
  span_exporter = InMemorySpanExporter()
  install_telemetry(
      monkeypatch,
      span_exporter,
      InMemoryLogRecordExporter(),
      InMemoryMetricReader(),
  )
  if semconv_opt_in is None:
    monkeypatch.delenv(OTEL_OPT_IN, raising=False)
    monkeypatch.setenv(ADK_TELEMETRY_SCHEMA_VERSION_OPT_IN, "1")
  else:
    monkeypatch.setenv(OTEL_OPT_IN, semconv_opt_in)

  monkeypatch.setattr(
      "google.adk.telemetry._genai_instrumentor.is_instrumented", lambda: True
  )
  monkeypatch.setattr(
      tracing,
      "_is_gemini_agent",
      lambda _: True,
  )

  _ = await run_agent_scenario(build_test_runner(mock_test_model()))

  # `MockModel` never reaches the wrapped SDK, so these spans are ADK's.
  spans = span_exporter.get_finished_spans()
  recorded_natively = any(
      span.name.startswith("generate_content") for span in spans
  )
  assert recorded_natively == adk_records


def test_is_instrumented():
  instrumentor = GoogleGenAiSdkInstrumentor()
  if conflict := get_dependency_conflicts(
      instrumentor.instrumentation_dependencies()
  ):
    pytest.skip(str(conflict))

  assert not _genai_instrumentor.is_instrumented()
  try:
    instrumentor.instrument()
    assert _genai_instrumentor.is_instrumented()
  finally:
    instrumentor.uninstrument()
  assert not _genai_instrumentor.is_instrumented()


@pytest.mark.parametrize(
    ("installed_util_version", "expected"),
    [("0.3b0", True), ("1.2b0", True), ("1.3b0", True), ("1.4b0", False)],
)
def test_should_emit_inference_token_metrics_under_the_instrumentor(
    monkeypatch: pytest.MonkeyPatch, installed_util_version: str, expected: bool
):
  """ADK records them beside a util-genai verified not to record them."""
  real_version = metadata.version
  monkeypatch.setattr(
      metadata,
      "version",
      lambda name: installed_util_version
      if name == "opentelemetry-util-genai"
      else real_version(name),
  )
  instrumentor = GoogleGenAiSdkInstrumentor()
  if conflict := get_dependency_conflicts(
      instrumentor.instrumentation_dependencies()
  ):
    pytest.skip(str(conflict))

  assert _genai_instrumentor.should_emit_inference_token_metrics(
      "gemini-2.5-flash"
  )
  try:
    instrumentor.instrument()
    assert (
        _genai_instrumentor.should_emit_inference_token_metrics(
            "gemini-2.5-flash"
        )
        is expected
    )
    assert _genai_instrumentor.should_emit_inference_token_metrics(
        "claude-3-7-sonnet"
    )
  finally:
    instrumentor.uninstrument()


def test_instrumented_detection_normalizes_windows_path_separators(
    monkeypatch: pytest.MonkeyPatch,
):
  """Backslash-separated instrumentation paths are matched on Windows."""
  windows_path = r"C:\pkg\opentelemetry\instrumentation\google_genai\patch.py"

  class _FakeCode:
    co_filename = windows_path

  class _FakeInstrumentedFunction:
    __code__ = _FakeCode
    __wrapped__ = object()

  monkeypatch.setattr(
      _genai_instrumentor.Models, "generate_content", _FakeInstrumentedFunction
  )

  assert _genai_instrumentor.is_instrumented()


# ---------------------------------------------------------------------------
# MCP integration: telemetry adds zero ``list_tools()`` calls of its own.
#
# The standard ADK ↔ MCP integration path is:
#
#   Agent(tools=[McpToolset(...)])
#     → McpToolset.get_tools()  ─ calls list_tools() ONCE, caches MCPTool list
#     → BaseLlmFlow loop calls each MCPTool.process_llm_request, which
#       materializes the tool's FunctionDeclaration into
#       llm_request.config.tools.
#
# By the time the experimental semconv builder reads
# ``llm_request.config.tools``, MCP tools are ALREADY ``types.Tool``
# entries with ``function_declarations``. Because the builder is fully
# synchronous (it never calls ``list_tools()`` itself), the MCP server is
# queried EXACTLY ONCE per agent invocation regardless of which semconv
# (or capture mode) is active. This test pins that contract; the recorded
# ``mcp`` golden pins that the resolved tool definitions surface intact in
# the experimental telemetry.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mcp_list_tools_called_once_under_experimental_semconv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Experimental semconv: exactly one ``list_tools()`` call per invocation.

  By the time the experimental semconv builder inspects
  ``llm_request.config.tools``, ``McpToolset`` has already materialized
  each MCP tool into a ``FunctionDeclaration`` — so the synchronous
  builder never has to (and never does) talk to the MCP server. The
  MCP-resolved tool definition still surfaces in the experimental
  telemetry intact, sourced from the ``FunctionDeclaration`` rather than
  from a fresh ``list_tools()`` call.
  """
  monkeypatch.setenv(OTEL_OPT_IN, EXPERIMENTAL_OPT_IN)
  monkeypatch.setenv(CAPTURE_CONTENT, "span_and_event")
  monkeypatch.setenv("ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS", "false")

  install_telemetry(
      monkeypatch,
      InMemorySpanExporter(),
      InMemoryLogRecordExporter(),
      InMemoryMetricReader(),
  )

  fake_session = FakeMcpSession()

  await run_agent_scenario(
      build_mcp_test_runner(mock_test_model(), monkeypatch, fake_session)
  )

  assert fake_session.list_tools_call_count == 1
