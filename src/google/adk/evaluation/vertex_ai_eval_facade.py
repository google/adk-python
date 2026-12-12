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

import abc
from collections.abc import Sequence
import logging
import math
import os
from typing import Any
from typing import TYPE_CHECKING

from google.genai import types as genai_types
from typing_extensions import override

from ..utils.content_utils import extract_text_from_content
from .app_details import AgentDetails
from .constants import MISSING_EVAL_DEPENDENCIES_MESSAGE
from .eval_case import ConversationScenario
from .eval_case import Invocation
from .eval_case import InvocationEvent
from .eval_case import InvocationEvents
from .eval_rubrics import RubricScore
from .evaluator import _validate_invocation_lengths
from .evaluator import EvalStatus
from .evaluator import EvaluationResult
from .evaluator import Evaluator
from .evaluator import PerInvocationResult

if TYPE_CHECKING:
  from ..dependencies.vertexai import vertexai  # pylint: disable=g-import-not-at-top

logger = logging.getLogger("google_adk." + __name__)

# `rubric_id` of the RubricScore that carries the judge's overall explanation
# of a metric, as opposed to its verdict on one specific rubric.
_EXPLANATION_RUBRIC_ID = "explanation"

# `rubric_id` of the RubricScore that carries the error Vertex reported when it
# could not score a metric.
_ERROR_RUBRIC_ID = "error"

_ERROR_MESSAGE_SUFFIX = """
You should specify both project id and location. This metric uses Vertex Gen AI
Eval SDK, and it requires google cloud credentials.

If using an .env file add the values there, or explicitly set in the code using
the template below:

os.environ['GOOGLE_CLOUD_LOCATION'] = <LOCATION>
os.environ['GOOGLE_CLOUD_PROJECT'] = <PROJECT ID>
"""


def _load_vertexai() -> Any:
  """Imports the Vertex AI SDK on first use.

  This module must import on a core install without the [eval] extra, so the
  SDK is loaded by the methods that need it instead of at module scope.
  """
  try:
    from ..dependencies.vertexai import vertexai
  except ModuleNotFoundError as e:
    raise ModuleNotFoundError(MISSING_EVAL_DEPENDENCIES_MESSAGE) from e
  return vertexai


class _VertexAiEvalFacade(Evaluator):
  """Simple facade for Vertex Gen AI Eval SDK.

  Vertex Gen AI Eval SDK exposes quite a few metrics that are valuable for
  agentic evals. This class helps us to access those metrics.

  Using this class requires a GCP project. Please set GOOGLE_CLOUD_PROJECT and
  GOOGLE_CLOUD_LOCATION in your .env file.
  """

  def __init__(
      self,
      threshold: float,
      metric_name: vertexai.types.PrebuiltMetric | vertexai.types.RubricMetric,
      expected_invocations_required: bool = False,
  ):
    self._threshold = threshold
    self._metric_name = metric_name
    self._expected_invocations_required = expected_invocations_required

    project_id = os.environ.get("GOOGLE_CLOUD_PROJECT", None)
    location = os.environ.get("GOOGLE_CLOUD_LOCATION", None)
    api_key = os.environ.get("GOOGLE_API_KEY", None)

    # The client comes from agentplatform: 2.x deprecates vertexai.Client
    # with a FutureWarning, and agentplatform's evals methods take every
    # argument the vertexai ones do and return the same types.
    try:
      from ..dependencies._agentplatform import agentplatform  # pylint: disable=g-import-not-at-top
    except ModuleNotFoundError as e:
      raise ModuleNotFoundError(MISSING_EVAL_DEPENDENCIES_MESSAGE) from e
    if api_key:
      self._client = agentplatform.Client(api_key=api_key)
    elif project_id or location:
      if not project_id:
        raise ValueError("Missing project id." + _ERROR_MESSAGE_SUFFIX)
      if not location:
        raise ValueError("Missing location." + _ERROR_MESSAGE_SUFFIX)
      self._client = agentplatform.Client(project=project_id, location=location)
    else:
      raise ValueError(
          "Either API Key or Google cloud Project id and location should be"
          " specified."
      )

  @abc.abstractmethod
  def evaluate_invocations(
      self,
      actual_invocations: list[Invocation],
      expected_invocations: list[Invocation] | None = None,
      conversation_scenario: ConversationScenario | None = None,
  ) -> EvaluationResult:
    """Returns EvaluationResult after performing evaluations using actual and expected invocations.

    Args:
      actual_invocations: These are the invocations that are obtained from the
        agent under test.
      expected_invocations: An optional list of invocations, if specified,
        usually act as a benchmark/golden response. If these are specified
        usually the expectation is that the length of this list and actual
        invocation is the same.
      conversation_scenario: An optional conversation scenario for multi-turn
        conversations.
    """

  def _get_text(self, content: genai_types.Content | None) -> str:
    # The single-turn metrics receive plain text, which cannot carry the
    # `thought` flag, so thought parts are dropped here.
    return extract_text_from_content(content, splitter="\n")

  def _get_score(self, eval_result: object) -> float | None:
    summary_metrics: object = getattr(eval_result, "summary_metrics", None)
    if not isinstance(summary_metrics, Sequence) or not summary_metrics:
      return None
    mean_score: object = getattr(summary_metrics[0], "mean_score", None)
    if (
        isinstance(mean_score, (int, float))
        and not isinstance(mean_score, bool)
        and not math.isnan(mean_score)
    ):
      return float(mean_score)

    return None

  def _get_rubric_scores(self, eval_result: object) -> list[RubricScore] | None:
    """Returns the judge's rubric verdicts and explanation as RubricScores.

    Every call to `_perform_eval` evaluates exactly one metric, so all the
    metric results found in `eval_result` belong to `self._metric_name`.

    Each rubric verdict (returned by adaptive-rubric metrics such as
    `multi_turn_task_success_v1`) becomes one RubricScore. The metric's
    explanation, and its error message when Vertex could not score it, are
    appended as extra RubricScores that only carry a rationale.

    Returns None when Vertex returned none of these details.
    """
    rubric_scores: list[RubricScore] = []
    for metric_result in _VertexAiEvalFacade._get_metric_results(eval_result):
      rubric_verdicts = getattr(metric_result, "rubric_verdicts", None) or []
      for index, rubric_verdict in enumerate(rubric_verdicts):
        rubric_scores.append(
            _VertexAiEvalFacade._map_rubric_verdict_to_rubric_score(
                index, rubric_verdict
            )
        )

      explanation = getattr(metric_result, "explanation", None)
      if explanation:
        rubric_scores.append(
            RubricScore(
                rubric_id=_EXPLANATION_RUBRIC_ID, rationale=str(explanation)
            )
        )

      error_message = getattr(metric_result, "error_message", None)
      if error_message:
        rubric_scores.append(
            RubricScore(
                rubric_id=_ERROR_RUBRIC_ID, rationale=str(error_message)
            )
        )

    return rubric_scores or None

  @staticmethod
  def _get_metric_results(eval_result: object) -> list[object]:
    """Returns all the per-metric results contained in a Vertex eval result."""
    metric_results: list[object] = []
    eval_case_results = getattr(eval_result, "eval_case_results", None) or []
    for eval_case_result in eval_case_results:
      candidate_results = (
          getattr(eval_case_result, "response_candidate_results", None) or []
      )
      for candidate_result in candidate_results:
        results_by_metric = getattr(candidate_result, "metric_results", None)
        if isinstance(results_by_metric, dict):
          metric_results.extend(results_by_metric.values())

    return metric_results

  @staticmethod
  def _map_rubric_verdict_to_rubric_score(
      index: int, rubric_verdict: object
  ) -> RubricScore:
    rubric = getattr(rubric_verdict, "evaluated_rubric", None)
    rubric_content = getattr(rubric, "content", None)
    rubric_property = getattr(rubric_content, "property", None)
    description = getattr(rubric_property, "description", None)
    rubric_id = (
        description or getattr(rubric, "rubric_id", None) or f"rubric_{index}"
    )
    reasoning = getattr(rubric_verdict, "reasoning", None)

    return RubricScore(
        rubric_id=str(rubric_id),
        rationale=str(reasoning) if reasoning else None,
        # Vertex omits `verdict` when a rubric is not met.
        score=1.0 if getattr(rubric_verdict, "verdict", None) else 0.0,
    )

  def _get_eval_status(self, score: float | None) -> EvalStatus:
    if score is not None:
      return (
          EvalStatus.PASSED if score >= self._threshold else EvalStatus.FAILED
      )

    return EvalStatus.NOT_EVALUATED

  def _perform_eval(self, dataset: object, metrics: Sequence[object]) -> object:
    """This method hides away the call to external service.

    Primarily helps with unit testing.
    """
    result: object = self._client.evals.evaluate(
        dataset=dataset,
        metrics=metrics,
    )
    return result


class _SingleTurnVertexAiEvalFacade(_VertexAiEvalFacade):
  """A facade for single turn metrics exposed in Vertex Gen AI Eval SDK."""

  @override
  def evaluate_invocations(
      self,
      actual_invocations: list[Invocation],
      expected_invocations: list[Invocation] | None = None,
      conversation_scenario: ConversationScenario | None = None,
  ) -> EvaluationResult:
    if self._expected_invocations_required and expected_invocations is None:
      raise ValueError("expected_invocations is needed by this metric.")
    _validate_invocation_lengths(actual_invocations, expected_invocations)
    del conversation_scenario  # not supported for per-invocation evaluation.

    # If expected_invocation are not required by the metric and if they are not
    # supplied, we provide a list of None.
    resolved_expected: Sequence[Invocation | None] = (
        [None] * len(actual_invocations)
        if expected_invocations is None
        else expected_invocations
    )

    total_score = 0.0
    num_invocations = 0
    per_invocation_results = []
    for actual, expected in zip(
        actual_invocations, resolved_expected, strict=True
    ):
      prompt = self._get_text(actual.user_content)
      reference = self._get_text(expected.final_response) if expected else None
      response = self._get_text(actual.final_response)
      eval_case = {
          "prompt": prompt,
          "reference": reference,
          "response": response,
      }

      try:
        import pandas as pd  # pylint: disable=g-import-not-at-top
      except ModuleNotFoundError as e:
        raise ModuleNotFoundError(MISSING_EVAL_DEPENDENCIES_MESSAGE) from e
      vertexai = _load_vertexai()
      dataset = vertexai.types.EvaluationDataset(
          eval_dataset_df=pd.DataFrame([eval_case])
      )
      eval_case_result = self._perform_eval(
          dataset=dataset, metrics=[self._metric_name]
      )
      score = self._get_score(eval_case_result)
      # Each invocation is judged separately, so its explanation and verdicts
      # stay on that invocation and are not aggregated into
      # `overall_rubric_scores`.
      per_invocation_results.append(
          PerInvocationResult(
              actual_invocation=actual,
              expected_invocation=expected,
              score=score,
              eval_status=self._get_eval_status(score),
              rubric_scores=self._get_rubric_scores(eval_case_result),
          )
      )

      if score is not None:
        total_score += score
        num_invocations += 1

    if per_invocation_results:
      overall_score = (
          total_score / num_invocations if num_invocations > 0 else None
      )
      return EvaluationResult(
          overall_score=overall_score,
          overall_eval_status=self._get_eval_status(overall_score),
          per_invocation_results=per_invocation_results,
      )

    return EvaluationResult()


class _MultiTurnVertexiAiEvalFacade(_VertexAiEvalFacade):
  """A facade for multi turn metrics exposed in Vertex Gen AI Eval SDK."""

  @override
  def evaluate_invocations(
      self,
      actual_invocations: list[Invocation],
      expected_invocations: list[Invocation] | None = None,
      conversation_scenario: ConversationScenario | None = None,
  ) -> EvaluationResult:
    del conversation_scenario
    _validate_invocation_lengths(actual_invocations, expected_invocations)
    if not actual_invocations:
      return EvaluationResult()

    per_invocation_results = []
    # If expected_invocation are not required by the metric and if they are not
    # supplied, we provide a list of None.
    resolved_expected: Sequence[Invocation | None] = (
        [None] * len(actual_invocations)
        if expected_invocations is None
        else expected_invocations
    )

    # We mark all the n-1 turns as NOT-EVALUATED for these metrics.
    for actual, expected in zip(
        actual_invocations[:-1], resolved_expected[:-1], strict=True
    ):
      per_invocation_results.append(
          PerInvocationResult(
              actual_invocation=actual,
              expected_invocation=expected,
              score=None,
              eval_status=self._get_eval_status(None),
          )
      )

    # Only evaluate the last turn and take into account all the previous turns.
    vertexai = _load_vertexai()
    eval_case = vertexai.types.EvalCase(
        agent_data=_MultiTurnVertexiAiEvalFacade._get_agent_data(
            actual_invocations
        )
    )
    dataset = vertexai.types.EvaluationDataset(eval_cases=[eval_case])

    eval_case_result = self._perform_eval(
        dataset=dataset, metrics=[self._metric_name]
    )

    score = self._get_score(eval_case_result)
    rubric_scores = self._get_rubric_scores(eval_case_result)
    per_invocation_results.append(
        PerInvocationResult(
            actual_invocation=actual_invocations[-1],
            expected_invocation=resolved_expected[-1],
            score=score,
            eval_status=self._get_eval_status(score),
            rubric_scores=rubric_scores,
        )
    )

    if score is None and rubric_scores is None:
      return EvaluationResult()

    # The whole conversation is judged once, so the verdicts attached to the
    # last turn are also the overall verdicts. They are kept even without a
    # score, since they then carry the reason Vertex could not score it.
    return EvaluationResult(
        overall_score=score,
        overall_eval_status=self._get_eval_status(score),
        per_invocation_results=per_invocation_results,
        overall_rubric_scores=rubric_scores,
    )

  @staticmethod
  def _get_agent_data(
      actual_invocations: list[Invocation],
  ) -> vertexai.types.evals.AgentData:
    vertexai = _load_vertexai()
    return vertexai.types.evals.AgentData(
        agents=_MultiTurnVertexiAiEvalFacade._get_agent_details(
            actual_invocations
        ),
        turns=_MultiTurnVertexiAiEvalFacade._get_turns(actual_invocations),
    )

  @staticmethod
  def _get_turns(
      actual_invocations: list[Invocation],
  ) -> list[vertexai.types.evals.ConversationTurn]:
    return [
        _MultiTurnVertexiAiEvalFacade._map_invocation_turn(index, invocation)
        for index, invocation in enumerate(actual_invocations)
    ]

  @staticmethod
  def _map_invocation_turn(
      turn_index: int,
      invocation: Invocation,
  ) -> vertexai.types.evals.ConversationTurn:
    # Thought parts stay: unlike the plain text in `_get_text`, they reach
    # Vertex with their `thought` flag, so the Vertex metric decides whether
    # its judge sees the model's reasoning.
    vertexai = _load_vertexai()
    agent_events = []
    agent_events.append(
        vertexai.types.evals.AgentEvent(
            author="user", content=invocation.user_content
        )
    )

    if isinstance(invocation.intermediate_data, InvocationEvents):
      for invocation_event in invocation.intermediate_data.invocation_events:
        if invocation_event.content is None:
          continue
        agent_events.append(
            _MultiTurnVertexiAiEvalFacade._map_inovcation_event_to_agent_event(
                invocation_event
            )
        )

    agent_events.append(
        vertexai.types.evals.AgentEvent(
            author="agent", content=invocation.final_response
        )
    )

    return vertexai.types.evals.ConversationTurn(
        turn_index=turn_index,
        events=agent_events,
        turn_id=invocation.invocation_id,
    )

  @staticmethod
  def _map_inovcation_event_to_agent_event(
      invocation_event: InvocationEvent,
  ) -> vertexai.types.evals.AgentEvent:
    vertexai = _load_vertexai()
    return vertexai.types.evals.AgentEvent(
        author=invocation_event.author, content=invocation_event.content
    )

  @staticmethod
  def _get_agent_details(
      actual_invocations: list[Invocation],
  ) -> dict[str, vertexai.types.evals.AgentConfig]:
    agent_configs = {}
    for invocation in actual_invocations:
      if invocation.app_details and invocation.app_details.agent_details:
        for (
            agent_name,
            agent_details,
        ) in invocation.app_details.agent_details.items():
          if agent_name not in agent_configs:
            agent_configs[agent_name] = (
                _MultiTurnVertexiAiEvalFacade._map_agent_details_to_agent_config(
                    agent_details
                )
            )

    return agent_configs

  @staticmethod
  def _map_agent_details_to_agent_config(
      agent_details: AgentDetails,
  ) -> vertexai.types.evals.AgentConfig:
    vertexai = _load_vertexai()
    return vertexai.types.evals.AgentConfig(
        agent_id=agent_details.name,
        instruction=agent_details.instructions,
        tools=agent_details.tool_declarations,
    )
