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

import asyncio
from collections.abc import Coroutine
from collections.abc import Iterable
import enum
import statistics
from typing import Any
from typing import TypeVar

from google.genai import types as genai_types
from pydantic import ValidationError

from ..models.base_llm import BaseLlm
from ..models.registry import LLMRegistry
from ..utils.content_utils import extract_text_from_content
from .app_details import AppDetails
from .common import EvalBaseModel
from .eval_case import get_all_tool_calls_with_responses
from .eval_case import IntermediateData
from .eval_case import IntermediateDataType
from .eval_case import Invocation
from .eval_case import InvocationEvents
from .eval_metrics import BaseCriterion
from .eval_metrics import RubricScore
from .evaluator import EvalStatus

_T = TypeVar("_T")
_CriterionT = TypeVar("_CriterionT", bound=BaseCriterion)


@enum.unique
class Label(enum.Enum):
  """Labels for auto rater response."""

  TRUE = "true"
  INVALID = "invalid"
  VALID = "valid"
  PARTIALLY_VALID = "partially_valid", "partially valid", "partially"
  ALMOST = "almost"
  FALSE = "false"
  NOT_FOUND = "label field not found"


def get_text_from_content(
    content: genai_types.Content | Invocation | None,
    *,
    include_intermediate_responses_in_final: bool = False,
) -> str | None:
  """Extracts text from a `Content` or an `Invocation`.

  When `content` is a `Content`, returns the concatenated text of its parts.
  Thought parts (`Part.thought`) are skipped: they hold the model's internal
  reasoning, which is not part of the response the user sees.

  When `content` is an `Invocation`, returns the text of the invocation's final
  response. If `include_intermediate_responses_in_final` is True, text from
  intermediate invocation events (e.g. natural language emitted before tool
  calls) is concatenated with the final response text.
  """
  if isinstance(content, Invocation):
    if not include_intermediate_responses_in_final:
      # Flag off: revert to basic plain-Content behavior.
      return get_text_from_content(content.final_response)

    parts: list[str] = []
    if isinstance(content.intermediate_data, InvocationEvents):
      # Walk intermediate events in order; collect text parts.
      for event in content.intermediate_data.invocation_events:
        text = get_text_from_content(event.content)
        if text:
          parts.append(text)
    elif isinstance(content.intermediate_data, IntermediateData):
      for _, response_parts in content.intermediate_data.intermediate_responses:
        text = get_text_from_content(genai_types.Content(parts=response_parts))
        if text:
          parts.append(text)

    # Then fetch the final response text and append it to the end.
    final_text = get_text_from_content(content.final_response)
    if final_text:
      parts.append(final_text)

    return "\n".join(parts) if parts else None

  if content and content.parts:
    return extract_text_from_content(content, splitter="\n")

  return None


def get_eval_status(score: float | None, threshold: float) -> EvalStatus:
  if score is None:
    return EvalStatus.NOT_EVALUATED
  return EvalStatus.PASSED if score >= threshold else EvalStatus.FAILED


def build_judge_request_config(
    user_config: genai_types.GenerateContentConfig | None,
) -> genai_types.GenerateContentConfig:
  """Returns a judge-request config with Automatic Function Calling forced off.

  Judge evaluators never pass tools, so google-genai's AFC branch is a no-op
  for them; the only observable effect of leaving it on is a per-request
  warning that floods eval runs. We override the flag regardless of what the
  caller passed so a user config that merely tweaks e.g. temperature does not
  silently re-enable AFC. The caller's object is not mutated.
  """
  config = (
      user_config.model_copy(deep=True)
      if user_config is not None
      else genai_types.GenerateContentConfig()
  )
  config.automatic_function_calling = (
      genai_types.AutomaticFunctionCallingConfig(disable=True)
  )
  return config


def resolve_judge_model(
    judge_model: str | BaseLlm,
    registry_cls: type[LLMRegistry] = LLMRegistry,
) -> BaseLlm:
  """Returns a BaseLlm instance for a judge_model option."""
  if isinstance(judge_model, BaseLlm):
    return judge_model
  llm_registry = registry_cls()
  llm_class = llm_registry.resolve(judge_model)
  return llm_class(model=judge_model)


def get_judge_model_name(judge_model: str | BaseLlm) -> str:
  """Returns the model name string for a judge_model option."""
  if isinstance(judge_model, BaseLlm):
    return judge_model.model
  return judge_model


def validate_judge_criterion(
    criterion: BaseCriterion | None,
    criterion_type: type[_CriterionT],
    metric_name: str,
) -> _CriterionT:
  """Validates a judge metric criterion while preserving BaseLlm instances."""
  expected_criterion_type_error = ValueError(
      f"`{metric_name}` metric expects a criterion of type `{criterion_type}`."
  )
  if criterion is None:
    raise expected_criterion_type_error

  if isinstance(criterion, criterion_type):
    return criterion

  try:
    dumped = criterion.model_dump()
    judge_options = getattr(criterion, "judge_model_options", None)
    original_judge_model = (
        judge_options.get("judge_model")
        if isinstance(judge_options, dict)
        else getattr(judge_options, "judge_model", None)
    )
    if isinstance(original_judge_model, BaseLlm) and isinstance(
        dumped.get("judge_model_options"), dict
    ):
      dumped["judge_model_options"]["judge_model"] = original_judge_model
    return criterion_type.model_validate(dumped)
  except ValidationError as e:
    raise expected_criterion_type_error from e


def get_average_rubric_score(
    rubric_scores: list[RubricScore],
) -> float | None:
  """Returns a single score value from the given list of rubric scores.

  It is possible that none of the rubric score actually contain a score value,
  if that happens then None is returned.

  If non-zero score values are present, then a mean value is returned as the
  aggregated value.
  """
  scores = [
      rubric_score.score
      for rubric_score in rubric_scores
      if rubric_score.score is not None
  ]

  return statistics.mean(scores) if scores else None


class _ToolDeclarations(EvalBaseModel):
  """Internal data model used for serializing Tool declarations."""

  tool_declarations: dict[str, list[Any]]


def get_tool_declarations_as_json_str(
    app_details: AppDetails,
) -> str:
  """Returns a JSON string representation of Tool declarations.

  The output of this method is usually intended to be sent to the LLM.
  """
  tool_declarations = _ToolDeclarations(
      tool_declarations=app_details.get_tools_by_agent_name()
  )
  return tool_declarations.model_dump_json(
      indent=2,
      exclude_unset=True,
      exclude_defaults=True,
      exclude_none=True,
  )


class _ToolCallAndResponse(EvalBaseModel):
  """Internal data model to capture one single tool call and response."""

  step: int
  tool_call: genai_types.FunctionCall
  tool_response: genai_types.FunctionResponse | str


class _ToolCallsAndResponses(EvalBaseModel):
  """Internal data model used for serializing Tool call and responses."""

  tool_calls_and_response: list[_ToolCallAndResponse]


class _GroundingMetadataEntry(EvalBaseModel):
  """Internal data model to capture grounding metadata from an invocation."""

  step: int
  author: str | None = None
  grounding_metadata: genai_types.GroundingMetadata


class _GroundingMetadataEntries(EvalBaseModel):
  """Internal data model used for serializing grounding metadata."""

  grounding_metadata: list[_GroundingMetadataEntry]


def get_tool_calls_and_responses_as_json_str(
    intermediate_data: IntermediateDataType | None,
) -> str:
  """Returns a JSON string representation of tool calls and corresponding responses.

  The output of this method is usually intended to be sent to the LLM.
  """
  raw_tool_calls_and_response = get_all_tool_calls_with_responses(
      intermediate_data
  )

  if not raw_tool_calls_and_response:
    return "No intermediate steps were taken."

  tool_calls_and_responses = []
  for idx, (tool_call, tool_response) in enumerate(raw_tool_calls_and_response):
    tool_calls_and_responses.append(
        _ToolCallAndResponse(
            step=idx,
            tool_call=tool_call,
            tool_response=tool_response if tool_response else "None",
        )
    )

  internal_tool_calls_and_responses = _ToolCallsAndResponses(
      tool_calls_and_response=tool_calls_and_responses
  )

  return internal_tool_calls_and_responses.model_dump_json(
      indent=2,
      exclude_unset=True,
      exclude_defaults=True,
      exclude_none=True,
  )


def get_grounding_metadata_as_json_str(
    intermediate_data: IntermediateDataType | None,
) -> str:
  """Returns a JSON string representation of grounding metadata."""
  if not isinstance(intermediate_data, InvocationEvents):
    return "No grounding metadata was provided."

  grounding_metadata = []
  for idx, invocation_event in enumerate(intermediate_data.invocation_events):
    if invocation_event.grounding_metadata:
      grounding_metadata.append(
          _GroundingMetadataEntry(
              step=idx,
              author=invocation_event.author,
              grounding_metadata=invocation_event.grounding_metadata,
          )
      )

  if not grounding_metadata:
    return "No grounding metadata was provided."

  return _GroundingMetadataEntries(
      grounding_metadata=grounding_metadata
  ).model_dump_json(
      indent=2,
      exclude_unset=True,
      exclude_defaults=True,
      exclude_none=True,
  )


async def gather_cancelling_on_error(
    coros: Iterable[Coroutine[object, object, _T]],
) -> list[_T]:
  """Runs coroutines concurrently, cancelling and draining siblings on error."""
  tasks = [asyncio.create_task(coro) for coro in coros]
  try:
    return list(await asyncio.gather(*tasks))
  except BaseException:
    for task in tasks:
      if not task.done():
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    raise
