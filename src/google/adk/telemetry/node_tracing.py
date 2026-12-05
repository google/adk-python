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

from collections.abc import AsyncIterator
from collections.abc import Callable
from collections.abc import Iterator
import contextlib
from contextlib import asynccontextmanager
from contextlib import contextmanager
from dataclasses import dataclass
from dataclasses import field
import sys
import time
from typing import TYPE_CHECKING

from opentelemetry import context as context_api
from opentelemetry import trace
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import GEN_AI_CONVERSATION_ID
from opentelemetry.semconv._incubating.attributes.gen_ai_attributes import GEN_AI_OPERATION_NAME
from opentelemetry.semconv.attributes.error_attributes import ERROR_TYPE
from opentelemetry.trace import set_span_in_context
from opentelemetry.trace import Span
from opentelemetry.trace import Status
from opentelemetry.trace import StatusCode

from . import _metrics
from ..agents.context import Context
from ..workflow._base_node import BaseNode
from .context import TelemetryConfig
from .tracing import _start_as_current_span
from .tracing import _telemetry_config_from_invocation_context
from .tracing import resolve_error_type
from .tracing import tracer

if TYPE_CHECKING:
  from opentelemetry.util.types import AttributeValue

  from ..agents.base_agent import BaseAgent
  from ..events.event import Event
  from ..workflow._workflow import Workflow
  from ._instrumentation import _WorkflowScope  # pylint: disable=g-import-not-at-top

# Span/metric attribute flagging that an `invoke_workflow` span is nested
# within another workflow. Only emitted for nested workflows; the root
# (entrypoint) workflow omits it entirely.
GEN_AI_WORKFLOW_NESTED = "gen_ai.workflow.nested"


@dataclass(frozen=True)
class TelemetryContext:
  """Telemetry specific context tied to the lifetime of the span."""

  otel_context: context_api.Context
  """OTel context holding the current trace span."""

  _associated_event_ids: list[str] = field(default_factory=list)
  """Event IDs added to the event queue within a given node."""

  _entrypoint_scope: _WorkflowScope | None = None
  """The scope of the span the runner opened for the workflow started under
  this context, which runs in it rather than opening a span of its own. Set
  only on the runner's root context, when it was entered at that workflow (see
  `_instrumentation.record_invocation`)."""

  def add_event(self, event: Event) -> None:
    """Adds an event ID to the associated events list."""
    self._associated_event_ids.append(event.id)


@asynccontextmanager
async def start_as_current_node_span(
    context: Context, node: BaseNode, node_context: Context | None = None
) -> AsyncIterator[TelemetryContext]:
  """Creates a scope-based OpenTelemetry span, representing a node invocation.

  Implements emitting of the following spans:
  - `invoke_agent {agent.name}`
  - `invoke_workflow {workflow.name}`
  - `invoke_node {node.name}`

  invoke_agent spans align with OpenTelemetry Semantic Conventions (semconv)
  version 1.36 spans for backwards compatibility.
  https://github.com/open-telemetry/semantic-conventions/blob/v1.36.0/docs/gen-ai/README.md

  invoke_workflow spans align with semconv version 1.41, because these were not
  included in any prior releases.
  https://github.com/open-telemetry/semantic-conventions/blob/main/docs/gen-ai/README.md

  invoke_node spans are not present in any semconv release.
  We will create a proposal to standardize them.

  Callers must only ``await`` inside the ``async with``. Every branch below
  keeps its span attached for the whole block, so the enter and the exit have
  to run in one task. Yielding events out of the block hands control to a
  consumer that may close the stream from another task, and `context_api.detach`
  logs that failure instead of raising, so the span would stay attached to the
  consumer and everything traced there afterwards would be parented to a span
  that has already ended (b/485899016). To stream events out of a scope, drive
  them through `_instrumentation.stream_in_scope` instead.

  Args:
    context: Context in which the span is created.
    node: The node to be invoked inside the created span.
    node_context: The node's own context, when the caller has one. A workflow
      stores a failed child's exception here instead of letting it unwind, so it
      is the only place the span can learn the turn went wrong.

  Yields:
    Context with the started span.
  """

  from ..agents.base_agent import BaseAgent
  from ..workflow._workflow import Workflow

  if isinstance(node, BaseAgent):
    with _invoke_agent_span(context, node) as tel_ctx:
      yield tel_ctx
  elif isinstance(node, Workflow):
    with _invoke_workflow_span(context, node, node_context) as tel_ctx:
      yield tel_ctx
  else:
    with _invoke_node_span(context, node) as tel_ctx:
      yield tel_ctx


@contextmanager
def _invoke_agent_span(
    context: Context, agent: BaseAgent
) -> Iterator[TelemetryContext]:
  """Passes through an agent node; agents emit their own `invoke_agent` span.

  Holds the caller's context attached across the yield, so the caller must only
  await inside the block. See `start_as_current_node_span`.
  """
  del agent
  token = context_api.attach(context.telemetry_context.otel_context)
  try:
    yield TelemetryContext(otel_context=context.telemetry_context.otel_context)
  finally:
    context_api.detach(token)


@contextmanager
def _invoke_workflow_span(
    context: Context, workflow: Workflow, node_context: Context | None = None
) -> Iterator[TelemetryContext]:
  """Opens an `invoke_workflow` span plus its duration metric for ``node``.

  The workflow the runner was entered at runs inside the span the runner
  already opened for it instead.
  """
  from . import _instrumentation  # pylint: disable=g-import-not-at-top

  entrypoint_scope = context.telemetry_context._entrypoint_scope  # pylint: disable=protected-access
  with contextlib.ExitStack() as stack:
    if entrypoint_scope is not None:
      scope_context = entrypoint_scope.otel_context
    else:
      _, scope_context = stack.enter_context(
          _use_invoke_workflow_span(
              workflow.name,
              context.session.id,
              invocation_id=context.invocation_id,
              otel_context=context.telemetry_context.otel_context,
              telemetry_config=_telemetry_config_from_invocation_context(
                  context.get_invocation_context()
              ),
              get_recorded_error=(
                  None if node_context is None else lambda: node_context.error
              ),
          )
      )
    # `start_as_current_node_span` wraps an await rather than a yield that
    # escapes to a consumer, so attach and detach stay in one task here and
    # nested spans can keep reading the span off the ambient context.
    with _instrumentation._using(scope_context):
      tel_ctx = TelemetryContext(otel_context=scope_context)
      yield tel_ctx
      _maybe_set_associated_events(
          trace.get_current_span(scope_context), tel_ctx
      )


@contextmanager
def _invoke_node_span(
    context: Context, node: BaseNode
) -> Iterator[TelemetryContext]:
  """Opens an `invoke_node` span for a plain node.

  Holds the span attached across the yield, so the caller must only await
  inside the block. See `start_as_current_node_span`.
  """
  attributes: dict[str, AttributeValue] = {
      GEN_AI_OPERATION_NAME: "invoke_node",
      GEN_AI_CONVERSATION_ID: context.session.id,
  }
  if context.invocation_id:
    attributes["gcp.vertex.agent.invocation_id"] = context.invocation_id
  with _start_as_current_span(
      f"invoke_node {node.name}",
      attributes=attributes,
      context=context.telemetry_context.otel_context,
  ) as span:
    tel_ctx = TelemetryContext(otel_context=context_api.get_current())
    yield tel_ctx
    _maybe_set_associated_events(span, tel_ctx)


def _maybe_set_associated_events(
    span: Span, telemetry_context: TelemetryContext
) -> None:
  """Stamps the node's associated event IDs onto its span, if any."""
  if span.is_recording() and len(telemetry_context._associated_event_ids) > 0:
    span.set_attribute(
        "gcp.vertex.agent.associated_event_ids",
        telemetry_context._associated_event_ids,
    )


@contextmanager
def _use_invoke_workflow_span(
    workflow_name: str,
    conversation_id: str,
    *,
    invocation_id: str | None = None,
    otel_context: context_api.Context | None = None,
    telemetry_config: TelemetryConfig | None = None,
    get_recorded_error: Callable[[], BaseException | None] | None = None,
) -> Iterator[tuple[Span, context_api.Context]]:
  """Opens an `invoke_workflow {workflow_name}` span and its token scope.

  The span owns the scope the tokens spent under it accumulate into. A nested
  workflow accumulates into its own scope and into every scope enclosing it, so
  outer totals stay inclusive.

  Args:
    workflow_name: The workflow being invoked.
    conversation_id: Session/conversation id, stamped on the span.
    invocation_id: Optional ADK invocation id, stamped on the span when known at
      span start.
    otel_context: Context to open the span under; defaults to the one in force.
    telemetry_config: The run's config, carrying the experimental opt-in. Read
      only for a root scope; a nested one inherits the decision already made.
    get_recorded_error: Consulted when no exception is unwinding, for the
      failure a node stored as data instead of raising. A workflow catches a
      node's exception so the graph can act on it, so the span would otherwise
      close clean on a turn that failed.

  Yields:
    The `invoke_workflow` span, and the context to run the workflow under. The
    context is handed back by value rather than attached, so a caller that
    streams events out of the block can drive them with
    `_instrumentation.stream_in_scope` instead of holding an attach token
    across a yield (b/485899016). A caller that only awaits inside the block
    attaches it itself with `_instrumentation._using`.
  """
  from . import _instrumentation  # pylint: disable=g-import-not-at-top

  if otel_context is None:
    otel_context = context_api.get_current()
  # The enclosing scope is itself the nesting signal: it rides along the
  # otel_context propagated to child nodes, so a workflow already running has
  # one and the first workflow in the invocation does not.
  enclosing = _instrumentation._workflow_scope(otel_context)
  nested = enclosing is not None
  attributes: dict[str, AttributeValue] = {
      GEN_AI_OPERATION_NAME: "invoke_workflow",
      GEN_AI_CONVERSATION_ID: conversation_id,
  }
  # Root workflow omits the attribute entirely; only nested ones emit it.
  if nested:
    attributes[GEN_AI_WORKFLOW_NESTED] = True
  if workflow_name:
    attributes["gen_ai.workflow.name"] = workflow_name
  if invocation_id:
    attributes["gcp.vertex.agent.invocation_id"] = invocation_id

  span_name = (
      f"invoke_workflow {workflow_name}" if workflow_name else "invoke_workflow"
  )

  scope = _instrumentation._WorkflowScope(
      root_agent_name=(
          enclosing.root_agent_name if enclosing else workflow_name
      ),
      telemetry_config=(
          enclosing.telemetry_config
          if enclosing
          else telemetry_config or TelemetryConfig()
      ),
      workflow_name=workflow_name,
      parent=enclosing,
  )

  start_s = time.monotonic()
  workflow_span: Span | None = None
  recorded_error: BaseException | None = None
  try:
    span = tracer.start_span(
        name=span_name,
        attributes=attributes,
        context=otel_context,
    )
    workflow_span = span
    # In the otel context rather than a ContextVar: a caller that abandons
    # the turn mid-iteration keeps its own pre-span context, so the scope
    # cannot outlive the span that owns it and no later turn can adopt it.
    scope.otel_context = context_api.set_value(
        _instrumentation._WORKFLOW_SCOPE_KEY,
        scope,
        set_span_in_context(span, otel_context),
    )
    with _instrumentation._recording_span(span):
      try:
        yield span, scope.otel_context
      finally:
        _instrumentation._flush_workflow_metrics(scope)
        # A node hands its failure back as data rather than letting it unwind,
        # so nothing is in flight here and the span would otherwise be recorded
        # as a success. Mark it inside the span, where it still exists.
        if sys.exc_info()[1] is None and get_recorded_error is not None:
          recorded_error = get_recorded_error()
          if recorded_error is not None:
            span.record_exception(recorded_error)
            span.set_attribute(ERROR_TYPE, resolve_error_type(recorded_error))
            span.set_status(Status(StatusCode.ERROR, str(recorded_error)))
  finally:
    _metrics.record_workflow_invocation_duration(
        workflow_name=workflow_name,
        elapsed_s=_metrics.get_elapsed_s(workflow_span, start_s),
        nested=nested,
        error=sys.exc_info()[1] or recorded_error,
    )
