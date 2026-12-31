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

import collections
import logging
import time
from typing import TYPE_CHECKING

from google.adk import version
from google.adk.telemetry import _adk_attributes
from google.adk.telemetry import _hallucination
from google.adk.telemetry import _schema_version
from google.adk.telemetry import tracing
from google.adk.telemetry._decorators import experimental_telemetry
from google.adk.telemetry._token_usage import CACHE_READ_INPUT_TOKENS_MEANING
from google.adk.telemetry._token_usage import INPUT_TOKENS_MEANING
from google.adk.telemetry._token_usage import OUTPUT_TOKENS_MEANING
from google.adk.telemetry._token_usage import REASONING_OUTPUT_TOKENS_MEANING
from google.adk.telemetry._token_usage import TokenUsage
from google.adk.telemetry._token_usage import TOOL_INPUT_TOKENS_MEANING
from google.adk.telemetry._token_usage import TOTAL_TOKENS_MEANING
from google.genai import types
from opentelemetry import metrics
from opentelemetry.semconv._incubating.attributes import gen_ai_attributes
from opentelemetry.semconv._incubating.metrics import gen_ai_metrics
from opentelemetry.semconv.attributes import error_attributes

if TYPE_CHECKING:
  from google.adk.models.llm_request import LlmRequest
  from google.adk.models.llm_response import LlmResponse
  from opentelemetry.trace import Span
  from opentelemetry.util.types import AttributeValue

  from .tracing import GenerateContentSpan

logger = logging.getLogger("google_adk." + __name__)

GEN_AI_AGENT_VERSION = "gen_ai.agent.version"
GEN_AI_TOOL_VERSION = "gen_ai.tool.version"

# What one datapoint covers, spelled into the description so a reader of the
# metric catalog can tell the two families apart.
_PER_INVOCATION = "one agent invocation"
_PER_WORKFLOW = "one workflow invocation, across every agent that ran in it"

# What the turn was entered at, keying the per-workflow metrics. Named for the
# common case, but a workflow-rooted runner puts the workflow's name here, not
# an agent's. Experimental prefix because upstream has three competing unmerged
# drafts for the same concept.
ADK_ROOT_AGENT_NAME = "adk.experimental.root_agent.name"

meter = metrics.get_meter(
    name="gcp.vertex.agent",
    version=version.__version__,
)


# The semconv bounds for gen_ai.invoke_agent.duration.
_AGENT_DURATION_BUCKET_BOUNDS = [
    0.1,
    0.2,
    0.4,
    0.8,
    1.6,
    3.2,
    6.4,
    12.8,
    25.6,
    51.2,
    102.4,
    204.8,
    409.6,
]
# The semconv bounds for gen_ai.invoke_workflow.duration.
_WORKFLOW_DURATION_BUCKET_BOUNDS = [
    1,
    5,
    10,
    30,
    60,
    120,
    300,
    600,
    1800,
    3600,
    7200,
]

_agent_invocation_duration = meter.create_histogram(
    "gen_ai.invoke_agent.duration",
    unit="s",
    description="Duration of agent invocations.",
    explicit_bucket_boundaries_advisory=_AGENT_DURATION_BUCKET_BOUNDS,
)
_workflow_invocation_duration = meter.create_histogram(
    "gen_ai.invoke_workflow.duration",
    unit="s",
    description="Duration of workflow invocations.",
    explicit_bucket_boundaries_advisory=_WORKFLOW_DURATION_BUCKET_BOUNDS,
)
# The semconv bounds for gen_ai.client.operation.duration and
# gen_ai.client.inference.duration, also used for tool executions.
_OPERATION_DURATION_BUCKET_BOUNDS = [
    0.01,
    0.02,
    0.04,
    0.08,
    0.16,
    0.32,
    0.64,
    1.28,
    2.56,
    5.12,
    10.24,
    20.48,
    40.96,
    81.92,
]
# The semconv bounds for gen_ai.client.token.usage.
_TOKEN_USAGE_BUCKET_BOUNDS = [
    1,
    4,
    16,
    64,
    256,
    1024,
    4096,
    16384,
    65536,
    262144,
    1048576,
    4194304,
    16777216,
    67108864,
]

_tool_execution_duration = meter.create_histogram(
    "gen_ai.execute_tool.duration",
    unit="s",
    description="Duration of tool executions.",
    explicit_bucket_boundaries_advisory=_OPERATION_DURATION_BUCKET_BOUNDS,
)
# Not made with the semconv `create_gen_ai_client_*` helpers, which set no
# bucket bounds.
# TODO: Use the semconv helpers and bucket bounds once semconv publishes them.
_client_operation_duration = meter.create_histogram(
    gen_ai_metrics.GEN_AI_CLIENT_OPERATION_DURATION,
    unit="s",
    description="GenAI operation duration.",
    explicit_bucket_boundaries_advisory=_OPERATION_DURATION_BUCKET_BOUNDS,
)
_client_token_usage = meter.create_histogram(
    gen_ai_metrics.GEN_AI_CLIENT_TOKEN_USAGE,
    unit="{token}",
    description="Number of input and output tokens used.",
    explicit_bucket_boundaries_advisory=_TOKEN_USAGE_BUCKET_BOUNDS,
)

# ---- Inference token metrics ----
_inference_usage_input_tokens = meter.create_counter(
    "gen_ai.client.inference.usage.input_tokens",
    unit="{token}",
    description=(
        "The number of input (prompt) tokens used, including cached tokens."
    ),
)
_inference_usage_output_tokens = meter.create_counter(
    "gen_ai.client.inference.usage.output_tokens",
    unit="{token}",
    description=(
        "The number of output (completion) tokens used, including reasoning"
        " tokens."
    ),
)
_inference_usage_cache_read_input_tokens = meter.create_counter(
    "gen_ai.client.inference.usage.cache_read.input_tokens",
    unit="{token}",
    description=(
        "The number of input tokens served from a provider-managed cache."
    ),
)
_inference_usage_cache_write_input_tokens = meter.create_counter(
    "gen_ai.client.inference.usage.cache_write.input_tokens",
    unit="{token}",
    description=(
        "The number of input tokens written to a provider-managed cache."
    ),
)
_inference_usage_reasoning_output_tokens = meter.create_counter(
    "gen_ai.client.inference.usage.reasoning.output_tokens",
    unit="{token}",
    description=(
        "The number of output tokens used for reasoning (e.g. chain-of-thought,"
        " extended thinking)."
    ),
)
# The boundaries semconv-genai advises for both histograms below.
_INFERENCE_OPERATION_TOKEN_BUCKET_BOUNDS = [
    1,
    4,
    16,
    64,
    256,
    1024,
    4096,
    16384,
    65536,
    262144,
    1048576,
    4194304,
    16777216,
    67108864,
]
_inference_operation_input_tokens = meter.create_histogram(
    "gen_ai.client.inference.operation.input_tokens",
    unit="{token}",
    description=(
        "The number of input (prompt) tokens used per inference operation."
    ),
    explicit_bucket_boundaries_advisory=_INFERENCE_OPERATION_TOKEN_BUCKET_BOUNDS,
)
_inference_operation_output_tokens = meter.create_histogram(
    "gen_ai.client.inference.operation.output_tokens",
    unit="{token}",
    description=(
        "The number of output (completion) tokens used per inference operation."
    ),
    explicit_bucket_boundaries_advisory=_INFERENCE_OPERATION_TOKEN_BUCKET_BOUNDS,
)

# Declared here rather than through `gen_ai_metrics`, which only has these under
# the `gen_ai.client.operation.*` names semantic-conventions-genai#521 replaced.
_INFERENCE_CHUNK_BUCKET_BOUNDS = [
    0.01,
    0.02,
    0.04,
    0.08,
    0.16,
    0.32,
    0.64,
    1.28,
    2.56,
    5.12,
    10.24,
    20.48,
    40.96,
    81.92,
]
_client_inference_time_to_first_chunk = meter.create_histogram(
    "gen_ai.client.inference.time_to_first_chunk",
    unit="s",
    description=(
        "Time to receive the first chunk, measured from when the client issues"
        " the generation request to when the first chunk is received in the"
        " response stream."
    ),
    explicit_bucket_boundaries_advisory=_INFERENCE_CHUNK_BUCKET_BOUNDS,
)
_client_inference_time_per_output_chunk = meter.create_histogram(
    "gen_ai.client.inference.time_per_output_chunk",
    unit="s",
    description=(
        "Time per output chunk, recorded for each chunk received after the"
        " first one, measured as the time elapsed from the end of the previous"
        " chunk to the end of the current chunk."
    ),
    explicit_bucket_boundaries_advisory=_INFERENCE_CHUNK_BUCKET_BOUNDS,
)
_client_inference_duration = meter.create_histogram(
    "gen_ai.client.inference.duration",
    unit="s",
    description="GenAI client inference operation duration.",
    explicit_bucket_boundaries_advisory=_OPERATION_DURATION_BUCKET_BOUNDS,
)

# Bounds are upper inclusive, so the leading 0 buckets exact zeros on their own.
# The tail is sized for a workflow rather than a single agent: a coding agent
# routinely spends hundreds of model and tool calls finishing one task, and a
# workflow sums every agent that ran in it.
_CALL_COUNT_BUCKET_BOUNDS = [
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    8,
    12,
    16,
    24,
    32,
    64,
    128,
    256,
    512,
]

_invoke_agent_inference_calls = meter.create_histogram(
    "gen_ai.invoke_agent.inference_calls",
    unit="{inference_call}",
    description="Number of inference (model) calls per agent invocation.",
    explicit_bucket_boundaries_advisory=_CALL_COUNT_BUCKET_BOUNDS,
)
_invoke_agent_tool_calls = meter.create_histogram(
    "gen_ai.invoke_agent.tool_calls",
    unit="{tool_call}",
    description="Number of tool calls per agent invocation.",
    explicit_bucket_boundaries_advisory=_CALL_COUNT_BUCKET_BOUNDS,
)
_invoke_agent_skill_loads = meter.create_histogram(
    "adk.experimental.invoke_agent.skill.loads",
    unit="1",
    description=f"Number of skill loads over {_PER_INVOCATION}.",
    explicit_bucket_boundaries_advisory=_CALL_COUNT_BUCKET_BOUNDS,
)

# Bounds are upper inclusive, so the leading 0 buckets exact zeros on their own.
_INPUT_TOKEN_BUCKET_BOUNDS = [
    0,
    128,
    256,
    512,
    1024,
    2048,
    4096,
    8192,
    16384,
    32768,
    65536,
    131072,
    262144,
    524288,
    1048576,
]
_OUTPUT_TOKEN_BUCKET_BOUNDS = [
    0,
    32,
    64,
    128,
    256,
    512,
    1024,
    2048,
    4096,
    8192,
    16384,
    32768,
    65536,
    131072,
]


def _create_token_histogram(
    name: str,
    description: str,
    bounds: list[int],
) -> metrics.Histogram:
  """Creates a token histogram, which is any histogram counted in tokens.

  Args:
    name: The metric name.
    description: What the metric measures. Built from the `_token_usage`
      definitions, which own the meaning both the descriptions and the
      arithmetic follow.
    bounds: The advisory bucket boundaries.

  Returns:
    The histogram.
  """
  return meter.create_histogram(
      name,
      unit="{token}",
      description=description,
      explicit_bucket_boundaries_advisory=bounds,
  )


_invoke_agent_input_tokens = _create_token_histogram(
    "adk.experimental.invoke_agent.input_tokens",
    f"{INPUT_TOKENS_MEANING} Summed over {_PER_INVOCATION}.",
    _INPUT_TOKEN_BUCKET_BOUNDS,
)
_invoke_agent_output_tokens = _create_token_histogram(
    "adk.experimental.invoke_agent.output_tokens",
    f"{OUTPUT_TOKENS_MEANING} Summed over {_PER_INVOCATION}.",
    _OUTPUT_TOKEN_BUCKET_BOUNDS,
)
_invoke_agent_total_tokens = _create_token_histogram(
    "adk.experimental.invoke_agent.total_tokens",
    f"{TOTAL_TOKENS_MEANING} Summed over {_PER_INVOCATION}.",
    _INPUT_TOKEN_BUCKET_BOUNDS,
)
_invoke_agent_cache_read_input_tokens = _create_token_histogram(
    "adk.experimental.invoke_agent.cache_read.input_tokens",
    f"{CACHE_READ_INPUT_TOKENS_MEANING} Summed over {_PER_INVOCATION}.",
    _INPUT_TOKEN_BUCKET_BOUNDS,
)
_invoke_agent_reasoning_output_tokens = _create_token_histogram(
    "adk.experimental.invoke_agent.reasoning.output_tokens",
    f"{REASONING_OUTPUT_TOKENS_MEANING} Summed over {_PER_INVOCATION}.",
    _OUTPUT_TOKEN_BUCKET_BOUNDS,
)
_invoke_agent_tool_input_tokens = _create_token_histogram(
    "adk.experimental.invoke_agent.tool.input_tokens",
    f"{TOOL_INPUT_TOKENS_MEANING} Summed over {_PER_INVOCATION}.",
    _INPUT_TOKEN_BUCKET_BOUNDS,
)

# ---- Workflow-grain metrics: one datapoint per `invoke_workflow` ----
_invoke_workflow_input_tokens = _create_token_histogram(
    "adk.experimental.invoke_workflow.input_tokens",
    f"{INPUT_TOKENS_MEANING} Summed over {_PER_WORKFLOW}.",
    _INPUT_TOKEN_BUCKET_BOUNDS,
)
_invoke_workflow_output_tokens = _create_token_histogram(
    "adk.experimental.invoke_workflow.output_tokens",
    f"{OUTPUT_TOKENS_MEANING} Summed over {_PER_WORKFLOW}.",
    _OUTPUT_TOKEN_BUCKET_BOUNDS,
)
_invoke_workflow_total_tokens = _create_token_histogram(
    "adk.experimental.invoke_workflow.total_tokens",
    f"{TOTAL_TOKENS_MEANING} Summed over {_PER_WORKFLOW}.",
    _INPUT_TOKEN_BUCKET_BOUNDS,
)
_invoke_workflow_cache_read_input_tokens = _create_token_histogram(
    "adk.experimental.invoke_workflow.cache_read.input_tokens",
    f"{CACHE_READ_INPUT_TOKENS_MEANING} Summed over {_PER_WORKFLOW}.",
    _INPUT_TOKEN_BUCKET_BOUNDS,
)
_invoke_workflow_reasoning_output_tokens = _create_token_histogram(
    "adk.experimental.invoke_workflow.reasoning.output_tokens",
    f"{REASONING_OUTPUT_TOKENS_MEANING} Summed over {_PER_WORKFLOW}.",
    _OUTPUT_TOKEN_BUCKET_BOUNDS,
)
_invoke_workflow_tool_input_tokens = _create_token_histogram(
    "adk.experimental.invoke_workflow.tool.input_tokens",
    f"{TOOL_INPUT_TOKENS_MEANING} Summed over {_PER_WORKFLOW}.",
    _INPUT_TOKEN_BUCKET_BOUNDS,
)
_invoke_workflow_inference_calls = meter.create_histogram(
    "adk.experimental.invoke_workflow.inference_calls",
    unit="1",
    description=f"Number of inference (model) calls over {_PER_WORKFLOW}.",
    explicit_bucket_boundaries_advisory=_CALL_COUNT_BUCKET_BOUNDS,
)
_invoke_workflow_tool_calls = meter.create_histogram(
    "adk.experimental.invoke_workflow.tool_calls",
    unit="1",
    description=(
        f"Number of tool calls over {_PER_WORKFLOW}. Includes the"
        " `transfer_to_agent` calls that route between them."
    ),
    explicit_bucket_boundaries_advisory=_CALL_COUNT_BUCKET_BOUNDS,
)
_invoke_workflow_skill_loads = meter.create_histogram(
    "adk.experimental.invoke_workflow.skill.loads",
    unit="1",
    description=f"Number of skill loads over {_PER_WORKFLOW}.",
    explicit_bucket_boundaries_advisory=_CALL_COUNT_BUCKET_BOUNDS,
)
_invoke_workflow_compactions = meter.create_histogram(
    "adk.experimental.invoke_workflow.compactions",
    unit="1",
    description=(
        f"Number of conversation compactions over {_PER_WORKFLOW}. Counts"
        " every summary produced, including one the runner then discards"
        " because a newer turn changed the session meanwhile. Recorded whether"
        " or not the workflow compacted, so the share of turns that do is"
        " readable off the unnested datapoints."
    ),
    explicit_bucket_boundaries_advisory=_CALL_COUNT_BUCKET_BOUNDS,
)
_skill_script_executions = meter.create_counter(
    "adk.experimental.skill.script.executions",
    unit="1",
    description="Number of skill script executions.",
)
_skill_loads = meter.create_counter(
    "adk.experimental.skill.loads",
    unit="1",
    description=(
        "Number of times a skill was loaded. Counts the attempt,"
        " so a load that resolved no skill is counted too, under its"
        " `error.type`."
    ),
)


def record_agent_invocation_duration(
    agent_name: str,
    elapsed_s: float,
    error: Exception | None = None,
) -> None:
  """Records the duration of the agent invocation."""
  attrs = {
      gen_ai_attributes.GEN_AI_OPERATION_NAME: "invoke_agent",
      gen_ai_attributes.GEN_AI_AGENT_NAME: agent_name,
  }
  if error is not None:
    attrs[error_attributes.ERROR_TYPE] = tracing.resolve_error_type(error)
  _agent_invocation_duration.record(elapsed_s, attributes=attrs)


def record_workflow_invocation_duration(
    *,
    workflow_name: str,
    elapsed_s: float,
    nested: bool,
    error: BaseException | None = None,
) -> None:
  """Records the duration of a workflow invocation."""
  attrs: dict[str, AttributeValue] = {
      gen_ai_attributes.GEN_AI_OPERATION_NAME: "invoke_workflow",
  }
  # Root workflow omits the attribute entirely; only nested ones emit it.
  if nested:
    attrs["gen_ai.workflow.nested"] = True
  if error is not None:
    attrs[error_attributes.ERROR_TYPE] = tracing.resolve_error_type(error)
  if workflow_name:
    attrs["gen_ai.workflow.name"] = workflow_name
  _workflow_invocation_duration.record(elapsed_s, attributes=attrs)


def record_invoke_agent_inference_calls(agent_name: str, count: int) -> None:
  """Records the number of inference (model) calls in an agent invocation."""
  attrs = {
      gen_ai_attributes.GEN_AI_OPERATION_NAME: "invoke_agent",
      gen_ai_attributes.GEN_AI_AGENT_NAME: agent_name,
  }
  _invoke_agent_inference_calls.record(count, attributes=attrs)


def record_invoke_agent_tool_calls(agent_name: str, count: int) -> None:
  """Records the number of tool calls in an agent invocation."""
  attrs = {
      gen_ai_attributes.GEN_AI_OPERATION_NAME: "invoke_agent",
      gen_ai_attributes.GEN_AI_AGENT_NAME: agent_name,
  }
  _invoke_agent_tool_calls.record(count, attributes=attrs)


@experimental_telemetry(gate="token_usage")
def record_invoke_agent_token_usage(
    agent_name: str,
    totals: TokenUsage,
) -> None:
  """Records the token spend accumulated over one agent invocation.

  Args:
    agent_name: The agent whose invocation these totals belong to.
    totals: Token counts summed over the invocation's model calls.
  """
  attrs = {gen_ai_attributes.GEN_AI_AGENT_NAME: agent_name}
  _invoke_agent_input_tokens.record(totals.input_tokens or 0, attributes=attrs)
  _invoke_agent_output_tokens.record(
      totals.output_tokens or 0, attributes=attrs
  )
  _invoke_agent_total_tokens.record(totals.total_tokens, attributes=attrs)
  _invoke_agent_cache_read_input_tokens.record(
      totals.cache_read_input_tokens or 0, attributes=attrs
  )
  _invoke_agent_reasoning_output_tokens.record(
      totals.reasoning_output_tokens or 0, attributes=attrs
  )
  _invoke_agent_tool_input_tokens.record(
      totals.tool_input_tokens or 0, attributes=attrs
  )


def _invoke_workflow_attrs(
    root_agent_name: str,
    workflow_name: str | None,
    nested: bool = False,
) -> dict[str, AttributeValue]:
  """Builds the attributes shared by every per-workflow metric.

  Both names, because they disagree when a turn enters at a sub-agent:
  `gen_ai.workflow.name` joins to `gen_ai.invoke_workflow.duration`, while the
  root agent name is the per-app total.

  Args:
    root_agent_name: The runner's agent, i.e. which app.
    workflow_name: The workflow this datapoint covers. Dropped when unset.
    nested: Whether another workflow enclosed this one. Omitted from the result
      when false.

  Returns:
    The attributes to record each per-workflow metric under.
  """
  attrs: dict[str, AttributeValue] = {ADK_ROOT_AGENT_NAME: root_agent_name}
  if workflow_name:
    attrs["gen_ai.workflow.name"] = workflow_name
  if nested:
    attrs["gen_ai.workflow.nested"] = True
  return attrs


@experimental_telemetry(gate=["workflow", "token_usage"])
def record_invoke_workflow_token_usage(
    *,
    root_agent_name: str,
    workflow_name: str | None,
    totals: TokenUsage,
    nested: bool,
) -> None:
  """Records the token spend of one workflow, across every agent in it.

  Carries no agent dimension: that is meaningless on a value spanning a whole
  workflow.

  Args:
    root_agent_name: The runner's agent.
    workflow_name: The workflow this datapoint covers.
    totals: Token counts summed over every model call made inside it.
    nested: Whether another workflow enclosed this one.
  """
  attrs = _invoke_workflow_attrs(root_agent_name, workflow_name, nested)
  _invoke_workflow_input_tokens.record(
      totals.input_tokens or 0, attributes=attrs
  )
  _invoke_workflow_output_tokens.record(
      totals.output_tokens or 0, attributes=attrs
  )
  _invoke_workflow_total_tokens.record(totals.total_tokens, attributes=attrs)
  _invoke_workflow_cache_read_input_tokens.record(
      totals.cache_read_input_tokens or 0, attributes=attrs
  )
  _invoke_workflow_reasoning_output_tokens.record(
      totals.reasoning_output_tokens or 0, attributes=attrs
  )
  _invoke_workflow_tool_input_tokens.record(
      totals.tool_input_tokens or 0, attributes=attrs
  )


@experimental_telemetry(gate="workflow")
def record_invoke_workflow_inference_calls(
    *,
    root_agent_name: str,
    workflow_name: str | None,
    count: int,
    nested: bool,
) -> None:
  """Records the inference (model) calls made across one workflow.

  Args:
    root_agent_name: The runner's agent.
    workflow_name: The workflow this datapoint covers.
    count: Model calls made by every agent that ran inside it.
    nested: Whether another workflow enclosed this one.
  """
  attrs = _invoke_workflow_attrs(root_agent_name, workflow_name, nested)
  _invoke_workflow_inference_calls.record(count, attributes=attrs)


@experimental_telemetry(gate="workflow")
def record_invoke_workflow_tool_calls(
    *,
    root_agent_name: str,
    workflow_name: str | None,
    count: int,
    nested: bool,
) -> None:
  """Records the tool calls made across one workflow.

  Args:
    root_agent_name: The runner's agent.
    workflow_name: The workflow this datapoint covers.
    count: Tool calls made by every agent that ran inside it, including the
      `transfer_to_agent` calls that route between them.
    nested: Whether another workflow enclosed this one.
  """
  attrs = _invoke_workflow_attrs(root_agent_name, workflow_name, nested)
  _invoke_workflow_tool_calls.record(count, attributes=attrs)


def record_tool_execution_duration(
    tool_name: str,
    tool_type: str,
    agent_name: str,
    elapsed_s: float,
    error: Exception | None = None,
    error_type: str | None = None,
) -> None:
  """Records the duration of the tool execution.

  Args:
    tool_name: Name of the tool that ran.
    tool_type: Class name of the tool that ran.
    agent_name: Name of the agent that ran the tool.
    elapsed_s: Duration of the tool execution, in seconds.
    error: The exception raised by the tool, if any.
    error_type: An error type detected from a tool response that reported a
      failure without raising. Ignored when `error` is also set.
  """
  attrs = {
      gen_ai_attributes.GEN_AI_AGENT_NAME: agent_name,
      gen_ai_attributes.GEN_AI_TOOL_NAME: tool_name,
      gen_ai_attributes.GEN_AI_TOOL_TYPE: tool_type,
  }
  if error is not None:
    attrs[error_attributes.ERROR_TYPE] = tracing.resolve_error_type(error)
  elif error_type is not None:
    attrs[error_attributes.ERROR_TYPE] = error_type
  _tool_execution_duration.record(elapsed_s, attributes=attrs)


def record_client_operation_duration(
    agent_name: str,
    elapsed_s: float,
    llm_request: LlmRequest,
    responses: list[LlmResponse],
    error: Exception | None = None,
) -> None:
  """Encapsulates the business logic for tracking gen_ai client operation duration."""

  attrs = {
      gen_ai_attributes.GEN_AI_AGENT_NAME: agent_name,
      gen_ai_attributes.GEN_AI_OPERATION_NAME: "generate_content",
      gen_ai_attributes.GEN_AI_PROVIDER_NAME: _get_provider_name(
          llm_request.model
      ),
  }
  if llm_request.model:
    attrs[gen_ai_attributes.GEN_AI_REQUEST_MODEL] = llm_request.model

  if responses:
    response_model = responses[-1].model_version or llm_request.model
    if response_model:
      attrs[gen_ai_attributes.GEN_AI_RESPONSE_MODEL] = response_model

  if error is not None:
    attrs[error_attributes.ERROR_TYPE] = tracing.resolve_error_type(error)

  _client_operation_duration.record(elapsed_s, attributes=attrs)


def record_client_inference_duration(
    elapsed_s: float,
    llm_request: LlmRequest,
    responses: list[LlmResponse],
    error: Exception | None = None,
) -> None:
  """Records `gen_ai.client.inference.duration`.

  Args:
    elapsed_s: How long the model call took.
    llm_request: The request sent to the model.
    responses: The response chunks received, if any.
    error: The exception the call failed with, if any.
  """
  last_response = None
  if responses:
    last_response = responses[-1]
  attrs = _inference_attributes(llm_request, last_response)
  if error is not None:
    attrs[error_attributes.ERROR_TYPE] = tracing.resolve_error_type(error)
  _client_inference_duration.record(elapsed_s, attributes=attrs)


def record_client_inference_chunk(
    llm_request: LlmRequest,
    response: LlmResponse,
    elapsed_s: float,
    first_chunk: bool,
) -> None:
  """Records how long one chunk of a streamed response took to arrive.

  Args:
    llm_request: The request being streamed.
    response: The chunk that arrived.
    elapsed_s: Seconds since the request was issued for the first chunk, and
      since the previous chunk for every later one.
    first_chunk: Whether this is the first chunk of the response.
  """
  attrs = {
      gen_ai_attributes.GEN_AI_OPERATION_NAME: "generate_content",
      gen_ai_attributes.GEN_AI_PROVIDER_NAME: _get_provider_name(
          llm_request.model
      ),
  }
  if llm_request.model:
    attrs[gen_ai_attributes.GEN_AI_REQUEST_MODEL] = llm_request.model
  if response.model_version:
    attrs[gen_ai_attributes.GEN_AI_RESPONSE_MODEL] = response.model_version

  histogram = (
      _client_inference_time_to_first_chunk
      if first_chunk
      else _client_inference_time_per_output_chunk
  )
  histogram.record(elapsed_s, attributes=attrs)


def record_client_token_usage(
    agent_name: str,
    llm_request: LlmRequest,
    responses: list[LlmResponse],
) -> None:
  """Encapsulates the business logic for tracking gen_ai client token usage."""
  if not responses:
    return

  # Usage in streaming responses is cumulative, so summing it would overcount.
  # The newest report is the whole figure. It is not always on the last
  # response: a stream cut off inside a tool call ends with one that has none.
  token_usage = TokenUsage.from_llm_responses(responses)
  if token_usage is None:
    logger.warning(
        "Skipping missing token usage metadata for agent %s and model %s",
        agent_name,
        llm_request.model,
    )
    return

  # OTel semconv for `gen_ai.client.token.usage` states that token counts should
  # be categorized under `gen_ai.token.type` as either "input" or "output".
  # We aggregate prompt and tool use tokens for "input", and candidates and
  # thoughts tokens for "output".
  # `cached_content_token_count` is omitted as it's already included in prompt tokens.
  # `total_token_count` is omitted as SemConv expects input/output breakdown.
  input_token_count = token_usage.input_tokens or 0
  output_token_count = token_usage.output_tokens or 0
  base_attrs = {gen_ai_attributes.GEN_AI_AGENT_NAME: agent_name} | (
      _inference_attributes(llm_request, responses[-1])
  )
  # gen_ai.client.token.usage keeps its schema v1 provider name.
  base_attrs[gen_ai_attributes.GEN_AI_PROVIDER_NAME] = _get_provider_name(
      llm_request.model
  )

  if input_token_count > 0:
    input_attrs = base_attrs.copy()
    input_attrs[gen_ai_attributes.GEN_AI_TOKEN_TYPE] = "input"
    _client_token_usage.record(input_token_count, attributes=input_attrs)

  if output_token_count > 0:
    output_attrs = base_attrs.copy()
    output_attrs[gen_ai_attributes.GEN_AI_TOKEN_TYPE] = "output"
    _client_token_usage.record(output_token_count, attributes=output_attrs)


def record_inference_token_usage(
    llm_request: LlmRequest,
    responses: list[LlmResponse],
    error: Exception | None = None,
) -> None:
  """Records the semconv-genai inference token metrics.

  Every model call records each of them once, failed calls included. A count
  the model did not report, or a call that got no usage back, records `0`.

  Args:
    llm_request: The request sent to the model.
    responses: The response chunks received, if any.
    error: The exception the call failed with, if any.
  """
  last_response = responses[-1] if responses else None
  token_usage = TokenUsage.from_llm_responses(responses)
  if token_usage is None:
    token_usage = TokenUsage()
  inference_attrs = _inference_attributes(llm_request, last_response)

  histogram_attrs = inference_attrs.copy()
  if error is not None:
    histogram_attrs[error_attributes.ERROR_TYPE] = tracing.resolve_error_type(
        error
    )
  _inference_operation_input_tokens.record(
      token_usage.input_tokens or 0, attributes=histogram_attrs
  )
  _inference_operation_output_tokens.record(
      token_usage.output_tokens or 0, attributes=histogram_attrs
  )
  _add_by_modality(
      counter=_inference_usage_input_tokens,
      tokens=token_usage.input_tokens,
      details=token_usage.input_tokens_details,
      attrs=inference_attrs,
  )
  _add_by_modality(
      counter=_inference_usage_output_tokens,
      tokens=token_usage.output_tokens,
      details=token_usage.output_tokens_details,
      attrs=inference_attrs,
  )
  _add_by_modality(
      counter=_inference_usage_cache_read_input_tokens,
      tokens=token_usage.cache_read_input_tokens,
      details=token_usage.cache_read_input_tokens_details,
      attrs=inference_attrs,
  )
  # Cache writes and thoughts tokens come with no modality breakdown.
  _add_by_modality(
      counter=_inference_usage_cache_write_input_tokens,
      tokens=token_usage.cache_write_input_tokens,
      details=None,
      attrs=inference_attrs,
  )
  _add_by_modality(
      counter=_inference_usage_reasoning_output_tokens,
      tokens=token_usage.reasoning_output_tokens,
      details=None,
      attrs=inference_attrs,
  )


def _add_by_modality(
    *,
    counter: metrics.Counter,
    tokens: int | None,
    details: list[types.ModalityTokenCount] | None,
    attrs: dict[str, AttributeValue],
) -> None:
  by_modality = _split_by_modality(tokens or 0, details) or {"unknown": 0}
  for modality, count in by_modality.items():
    counter.add(count, attributes=attrs | {"gen_ai.token.modality": modality})


def _split_by_modality(
    total: int, details: list[types.ModalityTokenCount] | None
) -> dict[str, int]:
  """Splits `total` tokens across the modalities `details` reports.

  Whatever the details leave unaccounted for, such as thoughts tokens, goes to
  `unknown`, so the values sum to `total` unless the details exceed it.
  Modalities are lowercased, e.g. `TEXT` becomes `text`; zeros are dropped.

  Args:
    total: The token count to split.
    details: Gemini's per-modality breakdown of `total`, if it gave one.

  Returns:
    The token count per `gen_ai.token.modality` value.
  """
  by_modality: collections.Counter[str] = collections.Counter()
  for entry in details or []:
    if entry.modality:
      modality = entry.modality.name.lower()
      # The genai SDK treats MODALITY_UNSPECIFIED as TEXT.
      if modality == "modality_unspecified":
        modality = "text"
      by_modality[modality] += entry.token_count or 0
  unknown = total - sum(by_modality.values())
  if unknown > 0:
    by_modality["unknown"] = unknown
  return {modality: count for modality, count in by_modality.items() if count}


def _inference_attributes(
    llm_request: LlmRequest, last_response: LlmResponse | None
) -> dict[str, AttributeValue]:
  """The semconv attributes every inference metric carries, in every schema."""
  attrs: dict[str, AttributeValue] = {
      gen_ai_attributes.GEN_AI_OPERATION_NAME: "generate_content",
      gen_ai_attributes.GEN_AI_PROVIDER_NAME: (
          tracing._resolve_gen_ai_provider_name(llm_request.model)
      ),
  }
  if llm_request.model:
    attrs[gen_ai_attributes.GEN_AI_REQUEST_MODEL] = llm_request.model
  if last_response is not None:
    response_model = last_response.model_version or llm_request.model
    if response_model:
      attrs[gen_ai_attributes.GEN_AI_RESPONSE_MODEL] = response_model
  return attrs


def _get_provider_name(model: str | None) -> str:
  # Schema v1 keeps the `gen_ai.system` value (`gemini`) consumers pinned on.
  if _schema_version.resolve_schema_version() < (
      _schema_version.SCHEMA_VERSION_SEMCONV_ALIGNED
  ):
    return tracing._resolve_gen_ai_system_name(model)
  return tracing._resolve_gen_ai_provider_name(model)


def get_elapsed_s(
    span: Span | GenerateContentSpan | None,
    fallback_start: float,
    fallback_end: float | None = None,
) -> float:
  """Guarantees consistent time source for duration calculation.

  Note: This must be called with an ended span.

  Args:
    span (trace.Span | tracing.GenerateContentSpan | None): The ended span to
      extract duration from.
    fallback_start (float): Fallback start time in seconds (monotonic).
    fallback_end (float | None): Fallback end time in seconds (monotonic).
      Defaults to now.

  Returns:
    float: Elapsed duration in seconds.
  """
  if fallback_end is None:
    fallback_end = time.monotonic()
  if span is None:
    return fallback_end - fallback_start

  span = span.span if hasattr(span, "span") else span
  start_ns = getattr(span, "start_time", None)
  end_ns = getattr(span, "end_time", None)

  if isinstance(start_ns, int) and isinstance(end_ns, int):
    return (end_ns - start_ns) / 1e9  # Convert ns to s

  # Fallback if span times are missing
  return fallback_end - fallback_start


@experimental_telemetry(gate="skills")
def record_skill_script_execution(
    agent_name: str,
    skill_name: _hallucination.MaybeHallucinated[str],
    script_path: _hallucination.MaybeHallucinated[str],
    script_exit_code: int | None,
) -> None:
  """Records the result of skill's script executions."""
  attrs: dict[str, AttributeValue] = {
      gen_ai_attributes.GEN_AI_AGENT_NAME: agent_name,
      tracing.GEN_AI_SKILL_NAME: skill_name.bounded(),
      tracing.GEN_AI_SKILL_RESOURCE_NAME: script_path.bounded(),
  }
  if script_exit_code is not None:
    # As exit codes can be up to 255, to reduce cardinality we only record
    # whether the script failed or not.
    attrs[_adk_attributes.ADK_EXPERIMENTAL_SKILL_SCRIPT_ENDED_WITH_ERROR] = (
        script_exit_code != 0
    )

  _skill_script_executions.add(1, attributes=attrs)


@experimental_telemetry(gate="skills")
def record_skill_load(
    agent_name: str,
    skill_name: _hallucination.MaybeHallucinated[str],
    error_type: str | None = None,
) -> None:
  """Records one skill load, whether or not it resolved a skill."""
  attrs: dict[str, AttributeValue] = {
      gen_ai_attributes.GEN_AI_AGENT_NAME: agent_name,
      tracing.GEN_AI_SKILL_NAME: skill_name.bounded(),
  }
  if error_type is not None:
    attrs[error_attributes.ERROR_TYPE] = error_type

  _skill_loads.add(1, attributes=attrs)


@experimental_telemetry(gate="skills")
def record_invoke_agent_skill_loads(
    agent_name: str,
    count: int,
) -> None:
  """Records the number of skill loads in an agent invocation.

  Args:
    agent_name: The agent the invocation ran.
    count: Loads made anywhere inside it, whether or not they resolved a skill.
      An invocation that loaded nothing is recorded as the zero it measured.
  """
  attrs = {gen_ai_attributes.GEN_AI_AGENT_NAME: agent_name}
  _invoke_agent_skill_loads.record(count, attributes=attrs)


@experimental_telemetry(gate=["skills", "workflow"])
def record_invoke_workflow_skill_loads(
    *,
    root_agent_name: str,
    workflow_name: str | None,
    count: int,
    nested: bool,
) -> None:
  """Records the skill loads made across one workflow.

  Args:
    root_agent_name: The runner's agent.
    workflow_name: The workflow this datapoint covers.
    count: Loads made by every agent that ran inside it.
    nested: Whether another workflow enclosed this one.
  """
  attrs = _invoke_workflow_attrs(root_agent_name, workflow_name, nested)
  _invoke_workflow_skill_loads.record(count, attributes=attrs)


@experimental_telemetry(gate=["compaction", "workflow"])
def record_invoke_workflow_compactions(
    *,
    root_agent_name: str,
    workflow_name: str | None,
    count: int,
    nested: bool,
) -> None:
  """Records the conversation compactions made across one workflow.

  Args:
    root_agent_name: The runner's agent.
    workflow_name: The workflow this datapoint covers.
    count: Compactions produced anywhere inside it, by an agent mid-turn or by
      the runner afterwards.
    nested: Whether another workflow enclosed this one.
  """
  attrs = _invoke_workflow_attrs(root_agent_name, workflow_name, nested)
  _invoke_workflow_compactions.record(count, attributes=attrs)
