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
import logging
import re
from typing import ClassVar

from google.genai import types as genai_types
from pydantic import ValidationError
from typing_extensions import override

from ...models.base_llm import BaseLlm
from ...models.llm_request import LlmRequest
from ...models.llm_response import LlmResponse
from ...models.registry import LLMRegistry
from .._judge_model_utils import coerce_criterion as _coerce_criterion
from .._judge_model_utils import get_judge_model_name as _get_judge_model_name
from .._retry_options_utils import add_default_retry_options_if_not_present
from .._retry_options_utils import generate_content_with_timeout_retry
from ..eval_case import ConversationScenario
from ..eval_case import Invocation
from ..eval_metrics import EvalMetric
from ..eval_metrics import EvalStatus
from ..eval_metrics import LlmBackedUserSimulatorCriterion
from ..evaluator import EvaluationResult
from ..evaluator import Evaluator
from ..evaluator import PerInvocationResult
from ..llm_as_judge import AutoRaterScore
from ..llm_as_judge_utils import build_judge_request_config
from ..llm_as_judge_utils import gather_cancelling_on_error
from ..llm_as_judge_utils import get_eval_status
from ..llm_as_judge_utils import get_text_from_content
from ..llm_as_judge_utils import Label
from .per_turn_user_simulator_quality_prompts import get_per_turn_user_simulator_quality_prompt

logger = logging.getLogger("google_adk." + __name__)


def _parse_llm_response(response: str) -> Label:
  """Parses the LLM response and extracts the final label.

  Args:
    response: LLM response.

  Returns:
    The extracted label, either VALID, INVALID, or NOT_FOUND.
  """
  # Regex matching the label field in the response.
  is_valid_match = re.search(
      r'"is_valid":\s*\[*[\n\s]*"*([^"\]]*)"*[\n\s]*\]*\s*[,\n\}]',
      response,
  )

  # If there was no match for "is_valid", return NOT_FOUND
  if is_valid_match is None:
    return Label.NOT_FOUND

  # Remove any trailing whitespace, commas, or end-brackets from the label.
  label = is_valid_match.group(1).strip("}").replace(",", "").strip().lower()
  if label in [
      Label.INVALID.value,
      Label.ALMOST.value,
      Label.FALSE.value,
      *Label.PARTIALLY_VALID.value,
  ]:
    return Label.INVALID
  elif label in [Label.VALID.value, Label.TRUE.value]:
    return Label.VALID
  else:
    return Label.NOT_FOUND


def _get_non_thought_text(content: genai_types.Content | None) -> str | None:
  """Returns joined non-thought text, or None if no such part exists."""
  # Keep explicit Part(text="") as ""; treat audio-only/thought-only as None.
  if (
      not content
      or not content.parts
      or not any(
          part.text is not None and not part.thought for part in content.parts
      )
  ):
    return None
  return get_text_from_content(content)


def _format_conversation_history(invocations: list[Invocation]) -> str:
  conversation_history = []
  for invocation in invocations:
    user_text = _get_non_thought_text(invocation.user_content)
    if user_text is not None:
      conversation_history.append(f"user: {user_text}")

    final_response = invocation.final_response
    final_response_text = _get_non_thought_text(final_response)
    if final_response is not None and final_response_text is not None:
      role = final_response.role or "model"
      conversation_history.append(f"{role}: {final_response_text}")
  return "\n\n".join(conversation_history)


def _is_unevaluated(result: PerInvocationResult) -> bool:
  return result.score is None or result.eval_status == EvalStatus.NOT_EVALUATED


def _get_stop_signal_invocation(stop_signal: str) -> Invocation:
  return Invocation(
      invocation_id="stop_signal_proxy_invocation",
      user_content=genai_types.Content(
          parts=[genai_types.Part(text=stop_signal)]
      ),
  )


class PerTurnUserSimulatorQualityV1(Evaluator):
  """Per turn user simulator evaluator.

  This evaluator verifies that the conversation from a user simulator sticks
  to the given conversation scenario:
  - In the first turn, it verifies that the user simulator output the
    specified starting prompt.
  - For all the other turns, it verifies that the user simulator stuck to the
    conversation plan.
  - It also verifies that the user simulator finished the conversation
    appropriately.
  This evaluator uses an LLM to verify all turns except the first one. It
  aggregates repeated invocation samples by taking majority vote. The overall
  score is the fraction of evaluated turns that passed. Unevaluated turns are
  excluded, and if no turns are evaluated or all judge checks are unevaluated
  while the first turn did not fail, the overall status is `NOT_EVALUATED`.
  """

  criterion_type: ClassVar[type[LlmBackedUserSimulatorCriterion]] = (
      LlmBackedUserSimulatorCriterion
  )

  def __init__(
      self,
      eval_metric: EvalMetric,
  ):
    self._eval_metric = eval_metric
    self._criterion = self._deserialize_criterion(eval_metric)

    self._llm_options = self._criterion.judge_model_options
    # Force AFC off on judge requests so google-genai does not log a
    # per-request warning when the judge sends no tools; see
    # build_judge_request_config.
    self._llm_config = build_judge_request_config(
        self._llm_options.judge_model_config
    )
    self._stop_signal = self._criterion.stop_signal
    self._llm = self._setup_llm()

  def _deserialize_criterion(
      self, eval_metric: EvalMetric
  ) -> LlmBackedUserSimulatorCriterion:
    expected_criterion_type_error = ValueError(
        f"`{eval_metric.metric_name}` metric expects a criterion of type"
        f" `{self.criterion_type}`."
    )
    try:
      if self._eval_metric.criterion is None:
        raise expected_criterion_type_error

      return _coerce_criterion(self._eval_metric.criterion, self.criterion_type)
    except ValidationError as e:
      raise expected_criterion_type_error from e

  @override
  async def evaluate_invocations(
      self,
      actual_invocations: list[Invocation],
      expected_invocations: list[Invocation] | None = None,
      conversation_scenario: ConversationScenario | None = None,
  ) -> EvaluationResult:
    del expected_invocations  # not used by this metric.
    if conversation_scenario is None:
      raise ValueError("conversation_scenario is needed by this metric.")

    # Evaluate the first invocation contains the given starting prompt.
    results = [
        self._evaluate_first_turn(actual_invocations[0], conversation_scenario)
    ]

    semaphore = asyncio.Semaphore(self._llm_options.parallelism_limit)

    # Evaluate the rest of the invocations and whether the conversation ended
    # correctly under the shared judge parallelism limit.
    coros = [
        self._evaluate_intermediate_turn(
            invocation_at_step=invocation,
            invocation_history=actual_invocations[:i],
            conversation_scenario=conversation_scenario,
            semaphore=semaphore,
        )
        for i, invocation in enumerate(actual_invocations[1:], start=1)
    ]
    coros.append(
        self._evaluate_stop_signal_turn(
            invocation_history=actual_invocations,
            conversation_scenario=conversation_scenario,
            semaphore=semaphore,
        )
    )
    gathered_results = await gather_cancelling_on_error(coros)
    results.extend(gathered_results[:-1])
    stop_signal_evaluation = gathered_results[-1]

    final_turn_has_text = (
        _get_non_thought_text(actual_invocations[-1].user_content) is not None
    )
    # If the conversation did not end correctly, indicate so by marking the
    # last user turn as failed.
    if stop_signal_evaluation.eval_status == EvalStatus.FAILED:
      results[-1] = stop_signal_evaluation
    elif final_turn_has_text and _is_unevaluated(stop_signal_evaluation):
      logger.warning(
          "Stop-signal evaluation for metric `%s` could not be evaluated"
          " and was skipped.",
          self._eval_metric.metric_name,
      )

    # Prevent a complete judge outage from silently reporting 1.0 PASSED based
    # solely on the deterministic turn-0 starting-prompt check (including in
    # AgentEvaluator, which averages scored per_invocation_results directly).
    any_judge_turn_has_text = final_turn_has_text or any(
        _get_non_thought_text(inv.user_content) is not None
        for inv in actual_invocations[1:]
    )
    if (
        any_judge_turn_has_text
        and all(
            _is_unevaluated(judge_result) for judge_result in gathered_results
        )
        and results[0].eval_status != EvalStatus.FAILED
    ):
      results[0] = PerInvocationResult(
          actual_invocation=results[0].actual_invocation,
          eval_status=EvalStatus.NOT_EVALUATED,
      )

    return self._aggregate_conversation_results(results)

  def _setup_llm(self) -> BaseLlm:
    judge_model = self._llm_options.judge_model
    if isinstance(judge_model, BaseLlm):
      return judge_model
    llm_registry = LLMRegistry()
    llm_class = llm_registry.resolve(judge_model)
    return llm_class(model=judge_model)

  def _format_llm_prompt(
      self,
      invocation: Invocation,
      conversation_scenario: ConversationScenario,
      previous_invocations: list[Invocation] | None,
  ) -> str:
    if previous_invocations is None:
      raise ValueError(
          "Previous invocations should have a set value when "
          "formatting the LLM prompt. "
          f"Encountered: {previous_invocations}"
      )

    if conversation_scenario is None:
      raise ValueError(
          "Conversation scenario should have a set value when "
          "formatting the LLM prompt. "
          f"Encountered: {conversation_scenario}"
      )

    return get_per_turn_user_simulator_quality_prompt(
        conversation_plan=conversation_scenario.conversation_plan,
        conversation_history=_format_conversation_history(previous_invocations),
        generated_user_response=(
            get_text_from_content(invocation.user_content) or ""
        ),
        stop_signal=self._stop_signal,
        user_persona=conversation_scenario.user_persona,
    )

  def _convert_llm_response_to_score(
      self, auto_rater_response: LlmResponse
  ) -> AutoRaterScore:
    response_text = get_text_from_content(auto_rater_response.content)
    if response_text is None or not response_text:
      return AutoRaterScore()
    label = _parse_llm_response(response_text)

    if label == Label.VALID:
      return AutoRaterScore(score=1.0)
    elif label == Label.INVALID:
      return AutoRaterScore(score=0.0)
    else:
      return AutoRaterScore()

  def _aggregate_samples(
      self,
      per_invocation_samples: list[PerInvocationResult],
  ) -> PerInvocationResult:
    """Aggregates samples by taking majority vote."""
    if not per_invocation_samples:
      raise ValueError("No samples to aggregate into a result.")

    positive_results = [s for s in per_invocation_samples if s.score == 1.0]
    negative_results = [s for s in per_invocation_samples if s.score == 0.0]

    if not positive_results and not negative_results:
      return per_invocation_samples[0]
    elif len(positive_results) > len(negative_results):
      return positive_results[0]
    else:  # len(negative_results) >= len(positive_results)
      return negative_results[0]

  def _aggregate_conversation_results(
      self, per_invocation_results: list[PerInvocationResult]
  ) -> EvaluationResult:
    """Returns the pass fraction over evaluated turns only."""
    num_valid = 0.0
    num_evaluated = 0
    num_skipped = 0
    for result in per_invocation_results:
      if _is_unevaluated(result):
        num_skipped += 1
        continue

      if result.eval_status == EvalStatus.PASSED and result.score is not None:
        num_valid += result.score

      num_evaluated += 1

    if num_skipped:
      logger.warning(
          "Skipped %d of %d unevaluated user turns for metric `%s`.",
          num_skipped,
          len(per_invocation_results),
          self._eval_metric.metric_name,
      )

    # If no invocation was evaluated, leave overall_score as None.
    if num_evaluated == 0:
      return EvaluationResult(
          overall_score=None,
          overall_eval_status=EvalStatus.NOT_EVALUATED,
          per_invocation_results=per_invocation_results,
      )

    overall_score = num_valid / num_evaluated
    return EvaluationResult(
        overall_score=overall_score,
        overall_eval_status=get_eval_status(
            overall_score, self._criterion.threshold
        ),
        per_invocation_results=per_invocation_results,
    )

  def _evaluate_first_turn(
      self,
      first_invocation: Invocation,
      conversation_scenario: ConversationScenario,
  ) -> PerInvocationResult:
    user_text = _get_non_thought_text(first_invocation.user_content)
    if user_text is None:
      return PerInvocationResult(
          actual_invocation=first_invocation,
          eval_status=EvalStatus.NOT_EVALUATED,
      )

    score = int(
        user_text.strip() == conversation_scenario.starting_prompt.strip()
    )
    return PerInvocationResult(
        actual_invocation=first_invocation,
        score=score,
        eval_status=get_eval_status(score, self._criterion.threshold),
    )

  async def _evaluate_intermediate_turn(
      self,
      invocation_at_step: Invocation,
      invocation_history: list[Invocation],
      conversation_scenario: ConversationScenario,
      semaphore: asyncio.Semaphore | None = None,
  ) -> PerInvocationResult:
    if _get_non_thought_text(invocation_at_step.user_content) is None:
      return PerInvocationResult(
          actual_invocation=invocation_at_step,
          eval_status=EvalStatus.NOT_EVALUATED,
      )

    auto_rater_prompt = self._format_llm_prompt(
        invocation=invocation_at_step,
        conversation_scenario=conversation_scenario,
        previous_invocations=invocation_history,
    )

    llm_request = LlmRequest(
        model=_get_judge_model_name(self._llm_options.judge_model),
        contents=[
            genai_types.Content(
                parts=[genai_types.Part(text=auto_rater_prompt)],
                role="user",
            )
        ],
        config=self._llm_config,
    )
    add_default_retry_options_if_not_present(llm_request)
    num_samples = self._llm_options.num_samples
    if semaphore is None:
      semaphore = asyncio.Semaphore(self._llm_options.parallelism_limit)

    async def _sample() -> AutoRaterScore:
      async with semaphore:
        return await self._sample_llm(llm_request)

    llm_scores = await gather_cancelling_on_error(
        _sample() for _ in range(num_samples)
    )
    samples = [
        PerInvocationResult(
            eval_status=get_eval_status(
                llm_score.score, self._criterion.threshold
            ),
            score=llm_score.score,
            actual_invocation=invocation_at_step,
        )
        for llm_score in llm_scores
    ]
    if not samples:
      return PerInvocationResult(
          eval_status=EvalStatus.NOT_EVALUATED,
          actual_invocation=invocation_at_step,
      )

    return self._aggregate_samples(samples)

  async def _evaluate_stop_signal_turn(
      self,
      invocation_history: list[Invocation],
      conversation_scenario: ConversationScenario,
      semaphore: asyncio.Semaphore | None = None,
  ) -> PerInvocationResult:
    stop_signal_invocation = _get_stop_signal_invocation(self._stop_signal)
    if (
        not invocation_history
        or _get_non_thought_text(invocation_history[-1].user_content) is None
    ):
      return PerInvocationResult(
          actual_invocation=stop_signal_invocation,
          eval_status=EvalStatus.NOT_EVALUATED,
      )
    return await self._evaluate_intermediate_turn(
        invocation_at_step=stop_signal_invocation,
        invocation_history=invocation_history,
        conversation_scenario=conversation_scenario,
        semaphore=semaphore,
    )

  async def _sample_llm(self, llm_request: LlmRequest) -> AutoRaterScore:
    llm_response = await generate_content_with_timeout_retry(
        model=self._llm, llm_request=llm_request
    )
    if llm_response is None:
      return AutoRaterScore()
    return self._convert_llm_response_to_score(llm_response)
