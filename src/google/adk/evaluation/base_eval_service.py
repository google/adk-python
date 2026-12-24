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

from abc import ABC
from abc import abstractmethod
from enum import Enum
from typing import AsyncGenerator

from pydantic import alias_generators
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import model_validator
from pydantic import StrictBool

from .constants import DEFAULT_LIVE_TIMEOUT_SECONDS
from .eval_case import Invocation
from .eval_config import MultiRunConfig
from .eval_metrics import EvalMetric
from .eval_result import EvalCaseResult


class EvaluateConfig(BaseModel):
  """Contains configurations needed to run evaluations."""

  model_config = ConfigDict(
      alias_generator=alias_generators.to_camel,
      populate_by_name=True,
  )

  eval_metrics: list[EvalMetric] = Field(
      description="""The list of metrics to be used in Eval.""",
  )

  multi_run_config: MultiRunConfig | None = Field(
      default=None,
      description="""Optional configuration for aggregating results across
multiple runs of each eval case.""",
  )

  parallelism: int = Field(
      default=4,
      description="""Number of parallel evaluations to run during an Eval. Few
factors to consider while changing this value:

1) Your available quota with the model, especially for those metrics that use
a model as a judge. Models tend to enforce per-minute or per-second SLAs. Using
a larger value could result in the eval quickly consuming the quota.
""",
  )


class InferenceConfig(BaseModel):
  """Contains configurations need to run inferences."""

  model_config = ConfigDict(
      alias_generator=alias_generators.to_camel,
      populate_by_name=True,
  )

  labels: dict[str, str] | None = Field(
      default=None,
      description="""Labels with user-defined metadata to break down billed
charges.""",
  )

  num_runs: int = Field(
      default=1,
      ge=1,
      description="""Number of times each eval case should be run. Values greater
than 1 reduce nondeterminism: the eval case is inferenced `num_runs` times
(through the same parallelism pool) and every run is returned as its own
InferenceResult, labeled with `repetition_index`.

When greater than 1, a `session_input.session_id` pinned by the eval case is
ignored, with a warning, so that each run starts from a fresh session.""",
  )

  parallelism: int = Field(
      default=4,
      description="""Number of parallel inferences to run during an Eval. Few
factors to consider while changing this value:

1) Your available quota with the model. Models tend to enforce per-minute or
per-second SLAs. Using a larger value could result in the eval quickly consuming
the quota.

2) The tools used by the Agent could also have their SLA. Using a larger value
could also overwhelm those tools.""",
  )

  use_live: bool = Field(
      default=False,
      description="""Whether to use live (bidirectional streaming) mode for
inference. This is required for Live API models (e.g., gemini-*-live-*).""",
  )

  live_timeout_seconds: int = Field(
      default=DEFAULT_LIVE_TIMEOUT_SECONDS,
      description="""Timeout in seconds for waiting for model turn completion in
live mode.""",
  )

  enable_sse_streaming: StrictBool = Field(
      default=False,
      description="""Whether to enable Server-Sent Events (SSE) streaming on
non-live inference to measure turn time-to-first-response-token (TTFT). Defaults to
False. Cannot be combined with `use_live=True`.""",
  )

  @model_validator(mode="after")
  def _validate_sse_and_live_exclusive(self) -> InferenceConfig:
    if self.use_live and self.enable_sse_streaming:
      raise ValueError(
          "InferenceConfig cannot combine use_live=True with"
          " enable_sse_streaming=True."
      )
    return self


class InferenceRequest(BaseModel):
  """Represent a request to perform inferences for the eval cases in an eval set."""

  model_config = ConfigDict(
      alias_generator=alias_generators.to_camel,
      populate_by_name=True,
  )

  app_name: str = Field(
      description="""The name of the app to which the eval case belongs to."""
  )

  eval_set_id: str = Field(description="""ID of the eval set.""")

  eval_case_ids: list[str] | None = Field(
      default=None,
      description="""ID of the eval cases for which inferences need to be
generated.

All the eval case ids should belong to the EvalSet.

If the list of eval case ids are empty or not specified, then all the eval cases
in an eval set are evaluated.
      """,
  )

  inference_config: InferenceConfig = Field(
      description="""The config to use for inferencing.""",
  )


class InferenceStatus(Enum):
  """Status of the inference."""

  UNKNOWN = 0
  SUCCESS = 1
  FAILURE = 2


class InferenceResult(BaseModel):
  """Contains inference results for a single eval case."""

  model_config = ConfigDict(
      alias_generator=alias_generators.to_camel,
      populate_by_name=True,
  )

  app_name: str = Field(
      description="""The name of the app to which the eval case belongs to."""
  )

  eval_set_id: str = Field(description="""ID of the eval set.""")

  eval_case_id: str = Field(
      description="""ID of the eval case for which inferences were generated.""",
  )

  inferences: list[Invocation] | None = Field(
      default=None,
      description="""Inferences obtained from the Agent for the eval case.""",
  )

  session_id: str | None = Field(description="""ID of the inference session.""")

  status: InferenceStatus = Field(
      default=InferenceStatus.UNKNOWN,
      description="""Status of the inference.""",
  )

  error_message: str | None = Field(
      default=None,
      description="""Error message if the inference failed.""",
  )

  repetition_index: int | None = Field(
      default=None,
      description="""0-based index of the run that produced this result, among
the `InferenceConfig.num_runs` runs of the same eval case. None if the producer
did not record it.""",
  )


class EvaluateRequest(BaseModel):
  model_config = ConfigDict(
      alias_generator=alias_generators.to_camel,
      populate_by_name=True,
  )

  inference_results: list[InferenceResult] = Field(
      description="""A list of inferences that need to be evaluated.""",
  )

  evaluate_config: EvaluateConfig = Field(
      description="""The config to use for evaluations.""",
  )


class BaseEvalService(ABC):
  """A service to run Evals for an ADK agent."""

  @abstractmethod
  def perform_inference(
      self,
      inference_request: InferenceRequest,
  ) -> AsyncGenerator[InferenceResult, None]:
    """Returns InferenceResult obtained from the Agent as and when they are available.

    Args:
      inference_request: The request for generating inferences.
    """

  @abstractmethod
  def evaluate(
      self,
      evaluate_request: EvaluateRequest,
  ) -> AsyncGenerator[EvalCaseResult, None]:
    """Returns EvalCaseResult for each item as and when they are available.

    Args:
      evaluate_request: The request to perform metric evaluations on the
        inferences.
    """
