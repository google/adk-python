# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import abc
from collections.abc import Mapping
import copy
from enum import Enum
from typing import Annotated
from typing import Any
from typing import Literal

from google.genai import types as genai_types
from pydantic import alias_generators
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import field_serializer
from pydantic import field_validator
from pydantic import GetCoreSchemaHandler
from pydantic import model_serializer
from pydantic import model_validator
from pydantic import PrivateAttr
from pydantic import SerializeAsAny
from pydantic import SerializerFunctionWrapHandler
from pydantic.json_schema import SkipJsonSchema
from pydantic_core import core_schema
from typing_extensions import override
from typing_extensions import Self
from typing_extensions import TypeAlias

from ..models.base_llm import BaseLlm
from ..telemetry._token_usage import CACHE_READ_INPUT_TOKENS_MEANING
from ..telemetry._token_usage import CANDIDATE_OUTPUT_TOKENS_MEANING
from ..telemetry._token_usage import INPUT_TOKENS_MEANING
from ..telemetry._token_usage import OUTPUT_TOKENS_MEANING
from ..telemetry._token_usage import PROMPT_INPUT_TOKENS_MEANING
from ..telemetry._token_usage import REASONING_OUTPUT_TOKENS_MEANING
from ..telemetry._token_usage import TOOL_INPUT_TOKENS_MEANING
from ..telemetry._token_usage import TOTAL_TOKENS_MEANING
from ..tools.tool_args_matcher._tool_args_matcher import ToolArgsMatcher
from .common import EvalBaseModel
from .eval_case import Invocation
from .eval_rubrics import Rubric as Rubric
from .eval_rubrics import RubricScore as RubricScore


class EvalStatus(Enum):
  PASSED = 1
  FAILED = 2
  NOT_EVALUATED = 3
  # Reported for reference-free, informational metrics (e.g. the efficiency
  # metrics): a value was computed and reported, but the metric does not pass
  # or fail an eval case. Distinct from NOT_EVALUATED, which means the metric
  # was not evaluated at all.
  INFORMATIONAL = 4


class PrebuiltMetrics(Enum):
  TOOL_TRAJECTORY_AVG_SCORE = "tool_trajectory_avg_score"

  TOOL_TRAJECTORY_F1 = "tool_trajectory_f1"

  TOOL_PARAMETER_MATCH = "tool_parameter_match"

  RESPONSE_EVALUATION_SCORE = "response_evaluation_score"

  RESPONSE_MATCH_SCORE = "response_match_score"

  SAFETY_V1 = "safety_v1"

  FINAL_RESPONSE_MATCH_V2 = "final_response_match_v2"

  RUBRIC_BASED_FINAL_RESPONSE_QUALITY_V1 = (
      "rubric_based_final_response_quality_v1"
  )

  HALLUCINATIONS_V1 = "hallucinations_v1"

  RUBRIC_BASED_TOOL_USE_QUALITY_V1 = "rubric_based_tool_use_quality_v1"

  PER_TURN_USER_SIMULATOR_QUALITY_V1 = "per_turn_user_simulator_quality_v1"

  MULTI_TURN_TASK_SUCCESS_V1 = "multi_turn_task_success_v1"

  MULTI_TURN_TRAJECTORY_QUALITY_V1 = "multi_turn_trajectory_quality_v1"

  MULTI_TURN_TOOL_USE_QUALITY_V1 = "multi_turn_tool_use_quality_v1"

  RUBRIC_BASED_MULTI_TURN_TRAJECTORY_QUALITY_V1 = (
      "rubric_based_multi_turn_trajectory_quality_v1"
  )

  # Efficiency metrics. These are reference-free, informational metrics: they
  # report a value (lower is better) for the user to track their agent's
  # efficiency, and do not pass or fail the eval case.
  TOOL_CALL_COUNT_V1 = "tool_call_count_v1"

  # "inference call" rather than "LLM call", matching the name ADK telemetry
  # publishes this count under. An eval invocation spans a whole turn -- every
  # sub-agent shares the turn's invocation id -- so the quantity lines up with
  # telemetry's per-turn `adk.experimental.invoke_workflow.inference_calls`
  # rather than its per-agent counterpart.
  INFERENCE_CALL_COUNT_V1 = "inference_call_count_v1"

  TOKEN_USAGE_V1 = "token_usage_v1"

  INVOCATION_DURATION_V1 = "invocation_duration_v1"

  TIME_TO_FIRST_RESPONSE_TOKEN_V1 = "time_to_first_response_token_v1"


MetricName: TypeAlias = str | PrebuiltMetrics
Threshold: TypeAlias = float


class _BaseLlmInstance:
  """Pydantic schema annotation that accepts only live `BaseLlm` instances.

  Unlike `pydantic.InstanceOf[BaseLlm]`, which emits a JSON fallback schema
  that attempts to instantiate `BaseLlm` during `model_validate_json()`, this
  rejects all non-`BaseLlm` inputs (including JSON objects) with a
  `ValidationError` in both Python and JSON validation modes.
  """

  @classmethod
  def __get_pydantic_core_schema__(
      cls, source_type: Any, handler: GetCoreSchemaHandler
  ) -> core_schema.CoreSchema:
    del source_type, handler
    return core_schema.is_instance_schema(BaseLlm)


class JudgeModelOptions(EvalBaseModel):
  """Options for an eval metric's judge model."""

  judge_model: str | SkipJsonSchema[Annotated[BaseLlm, _BaseLlmInstance]] = (
      Field(
          default="gemini-2.5-flash",
          description=(
              "The judge model to use for evaluation. It can be a model name or"
              " a pre-configured BaseLlm instance."
          ),
      )
  )

  @field_serializer("judge_model")
  def _serialize_judge_model(  # type: ignore[no-untyped-def]
      self, value: str | BaseLlm
  ):
    # Return annotation intentionally omitted so serialization JSON schema
    # falls through to `default_schema` and preserves `"default"`.
    if isinstance(value, BaseLlm):
      return value.model
    return value

  @override
  def __deepcopy__(self, memo: dict[int, Any] | None = None) -> Self:
    """Deep-copies options while keeping a live `BaseLlm` instance shared."""
    if isinstance(self.judge_model, BaseLlm):
      if memo is None:
        memo = {}
      memo.setdefault(id(self.judge_model), self.judge_model)
    return super().__deepcopy__(memo)

  @override
  def model_copy(
      self, *, update: Mapping[str, Any] | None = None, deep: bool = False
  ) -> Self:
    """Returns a copy of options, keeping a live `BaseLlm` instance shared."""
    # Pydantic >=2.12 skips __deepcopy__ when deep=True and update is
    # non-empty, deep-copying non-updated fields directly.
    preserve_unset_judge_model = False
    if (
        deep
        and update
        and "judge_model" not in update
        and isinstance(self.judge_model, BaseLlm)
    ):
      preserve_unset_judge_model = "judge_model" not in self.model_fields_set
      update = {**update, "judge_model": self.judge_model}
    copied = super().model_copy(update=update, deep=deep)
    if preserve_unset_judge_model:
      copied.model_fields_set.discard("judge_model")
    return copied

  judge_model_config: SkipJsonSchema[
      genai_types.GenerateContentConfig | None
  ] = Field(
      default=None,
      description="The configuration for the judge model.",
  )

  num_samples: int = Field(
      default=5,
      ge=1,
      description=(
          "The number of times to sample the model for each invocation"
          " evaluation. Given that models tend to have certain degree of"
          " unreliability to them, we repeatedly sample them with the same"
          " data. These repeated invocation are them aggregated using some"
          " strategy. From experimentation, we have found 5 to be a good"
          " default."
      ),
  )

  parallelism_limit: int = Field(
      default=1,
      ge=1,
      description=(
          "The maximum number of parallel LLM evaluation calls to execute."
      ),
  )


_JUDGE_MODEL_OPTIONS_KEYS = ("judge_model_options", "judgeModelOptions")
_JUDGE_MODEL_KEYS = ("judge_model", "judgeModel")


def _extract_raw_options_base_llms(value: object) -> list[BaseLlm]:
  """Returns live `BaseLlm` values from a raw `judge_model_options` mapping."""
  if not isinstance(value, Mapping):
    return []
  return [
      candidate
      for model_key in _JUDGE_MODEL_KEYS
      if isinstance(candidate := value.get(model_key), BaseLlm)
  ]


def _redact_raw_options_mapping(value: Mapping[Any, Any]) -> dict[Any, Any]:
  """Copies a raw `judge_model_options` mapping with `BaseLlm`s replaced."""
  return {
      k: v.model if k in _JUDGE_MODEL_KEYS and isinstance(v, BaseLlm) else v
      for k, v in value.items()
  }


class BaseCriterion(BaseModel):
  """Base criterion to use for an Eval Metric."""

  model_config = ConfigDict(
      alias_generator=alias_generators.to_camel,
      populate_by_name=True,
      extra="allow",
  )

  threshold: Threshold = Field(
      description="The threshold to be used by the metric.",
  )

  include_intermediate_responses_in_final: bool = Field(
      default=False,
      description=(
          "Whether to evaluate the full agent response including intermediate"
          " natural language text (e.g. text emitted before tool calls) in"
          " addition to the final response. By default, only the final"
          " response text is sent to the judge. When True, text from all"
          " intermediate invocation events is concatenated with the final"
          " response before evaluation. This is useful for agents that emit"
          " text both before and after tool calls within a single invocation."
      ),
  )

  @model_validator(mode="after")
  def _coerce_base_llm_judge_model_options(self) -> Self:
    """Upgrades raw `judge_model_options` dicts carrying a live `BaseLlm`.

    Plain string/JSON dicts stay untouched so existing callers that index
    `criterion.judge_model_options["judge_model"]` continue to work, while
    dicts holding a live `BaseLlm` instance are upgraded to `JudgeModelOptions`
    so serialization redacts custom client/auth state and deep copies keep the
    `BaseLlm` shared.
    """
    model_extra = self.model_extra
    if not model_extra:
      return self
    for key in _JUDGE_MODEL_OPTIONS_KEYS:
      raw = model_extra.get(key)
      if _extract_raw_options_base_llms(raw):
        model_extra[key] = JudgeModelOptions.model_validate(raw)
    return self

  @model_serializer(mode="wrap")
  def _serialize_model(  # type: ignore[no-untyped-def]
      self, handler: SerializerFunctionWrapHandler
  ):
    """Redacts any post-init `BaseLlm` added to raw options dict extras."""
    # Return annotation intentionally omitted so Pydantic preserves the
    # field-derived serialization JSON schema for BaseCriterion subclasses.
    model_extra = self.model_extra
    if not model_extra:
      return handler(self)
    redacted_extras: dict[str, Any] = {}
    for key in _JUDGE_MODEL_OPTIONS_KEYS:
      raw = model_extra.get(key)
      if isinstance(raw, Mapping) and _extract_raw_options_base_llms(raw):
        redacted_extras[key] = _redact_raw_options_mapping(raw)
    if not redacted_extras:
      return handler(self)
    copied = self.__copy__()
    copied_extra = dict(model_extra)
    copied_extra.update(redacted_extras)
    object.__setattr__(copied, "__pydantic_extra__", copied_extra)
    return handler(copied)

  @override
  def __deepcopy__(self, memo: dict[int, Any] | None = None) -> Self:
    """Deep-copies criterion while keeping live `BaseLlm` extras shared."""
    model_extra = self.model_extra
    if model_extra:
      for key in _JUDGE_MODEL_OPTIONS_KEYS:
        llms = _extract_raw_options_base_llms(model_extra.get(key))
        if llms:
          if memo is None:
            memo = {}
          for llm in llms:
            memo.setdefault(id(llm), llm)
    return super().__deepcopy__(memo)

  @override
  def model_copy(
      self, *, update: Mapping[str, Any] | None = None, deep: bool = False
  ) -> Self:
    """Returns a copy of criterion, keeping live `BaseLlm` extras shared."""
    model_extra = self.model_extra
    if not (deep and update and model_extra):
      return super().model_copy(update=update, deep=deep)
    raw_extra_copies: dict[str, Any] = {}
    memo: dict[int, Any] = {}
    model_fields = type(self).model_fields
    for key in _JUDGE_MODEL_OPTIONS_KEYS:
      if key not in model_extra:
        continue
      if key in update and key not in model_fields:
        continue
      raw = model_extra[key]
      llms = _extract_raw_options_base_llms(raw)
      if llms:
        for llm in llms:
          memo.setdefault(id(llm), llm)
        raw_extra_copies[key] = copy.deepcopy(raw, memo)
    if not raw_extra_copies:
      return super().model_copy(update=update, deep=deep)
    scratch = self.__copy__()
    scratch_extra = dict(model_extra)
    for key in raw_extra_copies:
      scratch_extra[key] = None
    object.__setattr__(scratch, "__pydantic_extra__", scratch_extra)
    copied = super(BaseCriterion, scratch).model_copy(update=update, deep=deep)
    copied_extra = copied.__pydantic_extra__
    if copied_extra is None:
      copied_extra = {}
      object.__setattr__(copied, "__pydantic_extra__", copied_extra)
    copied_extra.update(raw_extra_copies)
    return copied


class LlmAsAJudgeCriterion(BaseCriterion):
  """Criterion when using LLM-As-A-Judge metric."""

  judge_model_options: JudgeModelOptions = Field(
      default_factory=JudgeModelOptions,
      description="Options for the judge model.",
  )


class RubricsBasedCriterion(BaseCriterion):
  """Criterion when using a rubric based metric."""

  judge_model_options: JudgeModelOptions = Field(
      default_factory=JudgeModelOptions,
      description="Options for the judge model.",
  )

  rubrics: list[Rubric] = Field(
      default_factory=list,
      description=(
          "Rubrics to be used by Metric. Not all metrics rely on rubrics, but"
          " metrics like `rubric_based_final_response_quality_v1` do. Metrics"
          " that don't use Rubrics, will just ignore this field, if specified."
          " Metrics that do use rubrics will raise an exception, if they are"
          " not specified."
      ),
  )


class HallucinationsCriterion(BaseCriterion):
  """Criterion to use when evaluating agents response for hallucinations."""

  judge_model_options: JudgeModelOptions = Field(
      default_factory=JudgeModelOptions,
      description="Options for the judge model.",
  )

  evaluate_intermediate_nl_responses: bool = Field(
      default=False,
      description=(
          "Whether any intermediate NL responses should be evaluated"
          " for hallucinations or not. By default, the metric only evaluates"
          " final response from the Agent for hallucinations."
      ),
  )


class ToolTrajectoryCriterion(BaseCriterion):
  """Criterion to use when evaluating agent's tool trajectories with a reference one."""

  class MatchType(Enum):
    """The type of Match between actual and expected tool call trajectories."""

    EXACT = 0
    """Requires a perfect match between the actual and expected tool calls."""

    IN_ORDER = 1
    """Requires the actual tool calls to be in the same order as expected tools,
    with allowance for extra tool calls to have happened.

    This criteria is useful in assuring if certain key actions/tool calls
    occur and in certain order, leaving some scope for other tools calls to
    happen as well.

    Example 1: Set of actual vs expected tool calls that satisfies the criteria:

      Expected tools calls: [T1, T2, T3]
      Actual tool calls: [T1, T1.1, T2, T2.1, T2.2, T3, T3.1]

      This satisfies, as the tools T1, T2 and T3 happened in the "Actual" and in
      the same order.

    Example 2: Set of actual vs expected tool calls that don't satisfy the
    criteria:

      Expected tools calls: [T1, T2, T3, T4]
      Actual tool calls: [T1, T1.1, T2, T2.1, T2.2, T3, T3.1]

      While the tool calls T1, T2 and T3 happened in the "Actual" and in
      the same order as "Expected", but the tool calls T4 is missing.
    """

    ANY_ORDER = 2
    """Requires the actual tool calls to be in the any order as expected tools,
    with allowance for extra tool calls to have happened.

    This criteria is helpful for cases where multiple tool calls about the same
    concept occur, like your agent issues 5 search queries. You don't really
    care the order in which the search queries are issues, till they occur.

    Example 1: Set of actual vs expected tool calls that satisfies the criteria:

      Expected tools calls: [T1, T2, T3]
      Actual tool calls: [T2, T2.1, T1, T1.1, T1.2, T3, T3.1]

      This satisfies, as the tools T1, T2 and T3 happened in the "Actual" and
      are also present in expected. Note that the order is different.

    Example 2: Set of actual vs expected tool calls that don't satisfy the
    criteria:

      Expected tools calls: [T1, T2, T3, T4]
      Actual tool calls: [T1, T1.1, T2, T2.1, T2.2, T3, T3.1]

      While the tool calls T1, T2 and T3 happened in the "Actual" and in
      the same order as "Expected", but the tool calls T4 is missing.
    """

  match_type: MatchType = Field(
      default=MatchType.EXACT,
      description=(
          "The type of Match between actual and expected tool call"
          " trajectories."
      ),
  )

  ignore_args: bool = Field(
      default=False,
      description=(
          "If True, only tool names are compared; arguments are ignored."
      ),
  )

  @field_validator("match_type", mode="before")
  @classmethod
  def _coerce_match_type(cls, value: object) -> object:
    return _to_tool_trajectory_match_type(value)


def _to_tool_trajectory_match_type(value: object) -> object:
  """Accepts a `ToolTrajectoryCriterion.MatchType` name in any common spelling.

  Args:
    value: The raw config value, for example `"IN_ORDER"` or `"in-order"`.

  Returns:
    The matching `MatchType`, or `value` unchanged for Pydantic to validate.
  """
  match_type = ToolTrajectoryCriterion.MatchType
  if isinstance(value, match_type):
    return value
  if isinstance(value, str):
    normalized = value.strip().upper().replace("-", "_").replace(" ", "_")
    if normalized in match_type.__members__:
      return match_type[normalized]
  return value


class ToolTrajectoryF1Criterion(BaseCriterion):
  """Criterion for partial credit on a trajectory of tool calls."""

  match_mode: Literal[
      "name_only", "name_and_args", "name_and_required_args"
  ] = Field(
      default="name_only",
      description=(
          "Match tool names alone, names and exact arguments, or names and"
          " all arguments in the reference call, allowing extra arguments."
      ),
  )
  ordered: bool = Field(
      default=True,
      description="Whether matched calls must preserve their relative order.",
  )


class ToolParameterMatchCriterion(BaseCriterion):
  """Criterion for scoring the arguments of expected tool calls."""

  args_matcher: ToolArgsMatcher | None = Field(
      default=None,
      description=(
          "How each expected argument is compared with the actual one. When"
          " not set, arguments must be equal. Each tool call scores the mean"
          " argument score, so `allowExtraArgs` does not affect this metric."
          " A custom matcher must be registered with `register_arg_matcher`"
          " to be named in config."
      ),
  )

  match_type: ToolTrajectoryCriterion.MatchType = Field(
      default=ToolTrajectoryCriterion.MatchType.IN_ORDER,
      description=(
          "How expected tool calls are paired with actual calls, using the"
          " same names as `tool_trajectory_avg_score`. `EXACT` pairs the call"
          " at each position with the actual call at the same position."
          " `IN_ORDER` pairs each expected call with the next actual call of"
          " the same name after the previous pair, allowing other calls in"
          " between. It pairs by name alone, so unlike"
          " `tool_trajectory_avg_score` it does not skip a same-name call with"
          " wrong arguments: a retried call is scored on its first attempt."
          " `ANY_ORDER` pairs calls of the same name in any order so"
          " that the total score is as high as possible, scoring every"
          " same-name pair (`n * m` pairs for a tool expected `n` times and"
          " called `m` times). A pair whose names differ, or an expected call"
          " left unpaired, scores 0.0."
      ),
  )

  @field_validator("match_type", mode="before")
  @classmethod
  def _coerce_match_type(cls, value: object) -> object:
    return _to_tool_trajectory_match_type(value)


class LlmBackedUserSimulatorCriterion(LlmAsAJudgeCriterion):
  """Criterion for LLM-backed User Simulator Evaluators."""

  stop_signal: str = Field(
      default="</finished>",
      description=(
          "Stop signal to validate the successful completion of a conversation."
          " For optimal performance, this should match the one in the User"
          " Simulator."
      ),
  )


class TokenUsageDetails(EvalBaseModel):
  """Per-type token counts behind a `token_usage_v1` score.

  Reported for every eval, with no configuration. The counts nest rather than
  form a flat list of addends::

      total_tokens
        input_tokens
          prompt_tokens
            cached_tokens
          tool_use_tokens
        output_tokens
          candidates_tokens
          reasoning_tokens

  where each count contains the ones indented under it. `total_tokens` is
  derived from `input_tokens` and `output_tokens` rather than taken from the
  backend's reported total, so it always agrees with the two directions it sums.

  What each count means is defined once, by `google.adk.telemetry._token_usage`,
  and reused here, so an eval breakdown and the telemetry ADK publishes for the
  same run describe the same quantities.

  A field is None when no model call reported that count, meaning the value is
  unavailable (n/a) rather than zero.
  """

  total_tokens: float | None = Field(
      default=None,
      description=TOTAL_TOKENS_MEANING,
  )

  input_tokens: float | None = Field(
      default=None,
      description=INPUT_TOKENS_MEANING,
  )

  prompt_tokens: float | None = Field(
      default=None,
      description=PROMPT_INPUT_TOKENS_MEANING,
  )

  cached_tokens: float | None = Field(
      default=None,
      description=CACHE_READ_INPUT_TOKENS_MEANING,
  )

  tool_use_tokens: float | None = Field(
      default=None,
      description=TOOL_INPUT_TOKENS_MEANING,
  )

  output_tokens: float | None = Field(
      default=None,
      description=OUTPUT_TOKENS_MEANING,
  )

  candidates_tokens: float | None = Field(
      default=None,
      description=CANDIDATE_OUTPUT_TOKENS_MEANING,
  )

  reasoning_tokens: float | None = Field(
      default=None,
      description=REASONING_OUTPUT_TOKENS_MEANING,
  )


class DurationDetails(EvalBaseModel):
  """Where the seconds behind an `invocation_duration_v1` score went.

  Reported for every eval, with no configuration. The parts partition the turn
  rather than nest, so they add back up to the total::

      total_seconds
        model_seconds
        tool_seconds
        framework_seconds

  `framework_seconds` is what is left once the turn's model and tool time are
  taken out -- ADK's own orchestration, plus anything else the turn waited on.
  It is derived from the other three rather than measured, so the parts always
  agree with the total.

  The split is measured from the intervals each model call and each tool
  execution actually occupied, and overlapping intervals count once: tools run
  concurrently, sub-agents run concurrently within one turn, and an `AgentTool`
  nests model calls inside a tool. `tool_seconds` therefore excludes time a
  tool spent awaiting a model, which is reported as model time instead.

  A field is None when the invocation carries no timing -- it was read back
  from a stored session rather than run by this eval -- meaning the value is
  unavailable (n/a) rather than zero.
  """

  total_seconds: float | None = Field(
      default=None,
      description="Wall-clock seconds the whole invocation took.",
  )

  model_seconds: float | None = Field(
      default=None,
      description=(
          "Seconds with at least one model call in flight. Concurrent calls"
          " count once, so this is time awaited rather than time summed."
      ),
  )

  tool_seconds: float | None = Field(
      default=None,
      description=(
          "Seconds inside a tool that were not already spent awaiting a model."
          " This is the tool's own work -- the function body and whatever it"
          " calls out to -- not ADK's."
      ),
  )

  framework_seconds: float | None = Field(
      default=None,
      description=(
          "Seconds the turn spent neither in a model call nor in a tool, i.e."
          " ADK's own orchestration. Derived from the other three."
      ),
  )


class EvalMetric(EvalBaseModel):
  """A metric used to evaluate a particular aspect of an eval case."""

  metric_name: str = Field(
      description="The name of the metric.",
  )

  threshold: float | None = Field(
      default=None,
      description=(
          "This field will be deprecated soon. Please use `criterion` instead."
          " A threshold value. Each metric decides how to interpret this"
          " threshold."
      ),
  )

  criterion: SerializeAsAny[BaseCriterion] | None = Field(
      default=None, description="""Evaluation criterion used by the metric."""
  )

  custom_function_path: str | None = Field(
      default=None,
      description="""Path to custom function, if this is a custom metric.""",
  )

  # The path declared for this metric in the eval config it was built from.
  # Private, so that a metric parsed from an inbound payload cannot carry one:
  # the public field above is settable by whoever built that payload.
  _config_custom_function_path: str | None = PrivateAttr(default=None)


def _get_metric_threshold(eval_metric: EvalMetric) -> float:
  """Returns the configured threshold or rejects an incomplete metric."""
  if eval_metric.criterion is not None:
    return eval_metric.criterion.threshold
  if eval_metric.threshold is not None:
    return eval_metric.threshold
  raise ValueError(
      f"Evaluation metric {eval_metric.metric_name!r} requires a threshold."
  )


class EvalMetricResultDetails(EvalBaseModel):
  # Persisted inside `EvalSetResult` JSON without `exclude_none`, so older
  # readers must ignore additive fields added in newer ADK versions.
  model_config = ConfigDict(extra="ignore")

  rationale: str | None = Field(
      default=None,
      description="The judge's reasoning behind the score for this invocation.",
  )

  rubric_scores: list[RubricScore] | None = Field(
      default=None,
      description=(
          "The scores obtained after applying the rubrics to the Agent's"
          " response."
      ),
  )

  token_usage_details: TokenUsageDetails | None = Field(
      default=None,
      description=(
          "The per-type token counts behind a token usage score. Populated"
          " only by the token usage metric."
      ),
  )

  duration_details: DurationDetails | None = Field(
      default=None,
      description=(
          "Where the seconds behind an invocation duration score went."
          " Populated only by the invocation duration metric."
      ),
  )

  metadata: dict[str, Any] | None = Field(
      default=None,
      description=(
          "Optional metric-specific structured breakdown (JSON-serializable),"
          " e.g. per-sentence verdicts under `sentences` for"
          " `hallucinations_v1`."
      ),
  )


class EvalMetricResult(EvalMetric):
  """The actual computed score/value of a particular EvalMetric."""

  score: float | None = Field(
      default=None,
      description=(
          "Score obtained after evaluating the metric. Optional, as evaluation"
          " might not have happened."
      ),
  )

  eval_status: EvalStatus = Field(description="The status of this evaluation.")

  details: EvalMetricResultDetails = Field(
      default_factory=EvalMetricResultDetails, description=""""""
  )


class EvalMetricResultPerInvocation(EvalBaseModel):
  """Eval metric results per invocation."""

  actual_invocation: Invocation = Field(
      description=(
          "The actual invocation, usually obtained by inferencing the agent."
      )
  )

  expected_invocation: Invocation | None = Field(
      default=None,
      description=(
          "The expected invocation, usually the reference or golden invocation."
      ),
  )

  eval_metric_results: list[EvalMetricResult] = Field(
      default=[],
      description="Eval results for each applicable metric.",
  )


class Interval(EvalBaseModel):
  """Represents a range of numeric values, e.g. [0 ,1] or (2,3) or [-1, 6)."""

  min_value: float = Field(description="The smaller end of the interval.")

  open_at_min: bool = Field(
      default=False,
      description=(
          "The interval is Open on the min end. The default value is False,"
          " which means that we assume that the interval is Closed."
      ),
  )

  max_value: float = Field(description="The larger end of the interval.")

  open_at_max: bool = Field(
      default=False,
      description=(
          "The interval is Open on the max end. The default value is False,"
          " which means that we assume that the interval is Closed."
      ),
  )


class MetricValueInfo(EvalBaseModel):
  """Information about the type of metric value."""

  interval: Interval | None = Field(
      default=None,
      description="The values represented by the metric are of type interval.",
  )


class MetricInfo(EvalBaseModel):
  """Information about the metric that are used for Evals."""

  metric_name: str = Field(description="The name of the metric.")

  description: str | None = Field(
      default=None, description="A 2 to 3 line description of the metric."
  )

  metric_value_info: MetricValueInfo = Field(
      description="Information on the nature of values supported by the metric."
  )

  requires_threshold: bool = Field(
      default=True,
      description=(
          "Whether a threshold must be supplied for this metric to produce a"
          " verdict. A metric that does not require one reports a value, and"
          " an `INFORMATIONAL` status rather than a pass or fail, when no"
          " threshold is configured. Surfaces that ask the user to pick"
          " metrics and set thresholds should skip these."
      ),
  )


class MetricInfoProvider(abc.ABC):
  """Interface for providing MetricInfo."""

  @abc.abstractmethod
  def get_metric_info(self) -> MetricInfo:
    """Returns MetricInfo for a given metric."""
    raise NotImplementedError
