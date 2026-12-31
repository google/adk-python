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
from collections.abc import Awaitable
from collections.abc import Iterable
from collections.abc import Sequence
import inspect
import logging
from typing import AsyncGenerator
from typing import Callable
from typing import TYPE_CHECKING
import uuid

from typing_extensions import override

from ..apps.app import App
from ..artifacts import artifact_util
from ..artifacts.base_artifact_service import BaseArtifactService
from ..artifacts.in_memory_artifact_service import InMemoryArtifactService
from ..errors.input_validation_error import InputValidationError
from ..errors.not_found_error import NotFoundError
from ..memory.base_memory_service import BaseMemoryService
from ..sessions.base_session_service import BaseSessionService
from ..sessions.in_memory_session_service import InMemorySessionService
from ..utils._client_labels_utils import client_label_context
from ..utils._client_labels_utils import EVAL_CLIENT_LABEL
from ..utils._sync_runner import is_async_callable as _is_async_callable
from ..workflow._base_node import BaseNode
from ._eval_case_result_multi_run_aggregator import summarize_eval_case_results
from ._sse_streaming_utils import sse_streaming_kwargs
from ._sse_streaming_utils import validate_enable_sse_streaming
from .base_eval_service import BaseEvalService
from .base_eval_service import EvaluateConfig
from .base_eval_service import EvaluateRequest
from .base_eval_service import InferenceRequest
from .base_eval_service import InferenceResult
from .base_eval_service import InferenceStatus
from .eval_case import ConversationScenario
from .eval_case import Invocation
from .eval_metrics import EvalMetric
from .eval_metrics import EvalMetricResult
from .eval_metrics import EvalMetricResultDetails
from .eval_metrics import EvalMetricResultPerInvocation
from .eval_metrics import Rubric
from .eval_result import EvalCaseResult
from .eval_set import EvalCase
from .eval_set_results_manager import EvalSetResultsManager
from .eval_sets_manager import EvalSetsManager
from .evaluation_generator import _get_eval_session_app_name_and_user_id
from .evaluation_generator import EvaluationGenerator
from .evaluator import EvalStatus
from .evaluator import EvaluationResult
from .evaluator import PerInvocationResult
from .metric_evaluator_registry import DEFAULT_METRIC_EVALUATOR_REGISTRY
from .metric_evaluator_registry import MetricEvaluatorRegistry
from .simulation.user_simulator_provider import UserSimulatorProvider

if TYPE_CHECKING:
  from ..events.event import Event
  from .eval_case import SessionInput

logger = logging.getLogger("google_adk." + __name__)

# Note: must only contain lowercase letters, digits and hyphens, and start
# and end with an alphanumeric character once the UUID is appended. Custom
# session IDs are passed to the configured SessionService (e.g. Vertex
# AiSessionService), which forwards them to remote backends such as Agent
# Engine that enforce this constraint.
EVAL_SESSION_ID_PREFIX = "adk-eval-session-"


def _get_session_id() -> str:
  return f"{EVAL_SESSION_ID_PREFIX}{str(uuid.uuid4())}"


def _validate_sse_streaming(
    *, use_live: bool, enable_sse_streaming: bool
) -> None:
  """Validates SSE streaming config before scheduling inference tasks."""
  validate_enable_sse_streaming(enable_sse_streaming)
  if use_live and enable_sse_streaming:
    raise ValueError(
        "Cannot combine use_live=True with enable_sse_streaming=True."
    )


def _parallelism_semaphore(parallelism: int) -> asyncio.Semaphore:
  """Returns a semaphore bounding concurrency to `parallelism`.

  `asyncio.Semaphore(0)` never admits an `acquire()`, so a parallelism of 0
  would leave the run waiting forever with no output and no error. Negative
  values do raise, but the message names the semaphore rather than the config
  field the caller set. Reject both here with an actionable message.
  """
  if parallelism < 1:
    raise ValueError(f"`parallelism` must be at least 1, got {parallelism}.")
  return asyncio.Semaphore(value=parallelism)


def _without_pinned_session_id(
    eval_case: EvalCase, *, num_runs: int
) -> EvalCase:
  """Returns `eval_case` with any pinned `session_input.session_id` cleared.

  The eval case asked for that session, so clearing it logs a warning.

  Args:
    eval_case: An eval case that is run more than once.
    num_runs: How many times the eval case is run, for the warning.
  """
  if eval_case.session_input is None or not eval_case.session_input.session_id:
    return eval_case
  logger.warning(
      "Eval case %s pins session %s, but num_runs is %d, so each run starts a"
      " fresh session with a copy of the pinned session's artifacts.",
      eval_case.eval_id,
      eval_case.session_input.session_id,
      num_runs,
  )
  return eval_case.model_copy(
      update={
          "session_input": eval_case.session_input.model_copy(
              update={"session_id": None}
          )
      }
  )


async def _copy_session_artifacts(
    artifact_service: BaseArtifactService,
    *,
    app_name: str,
    user_id: str,
    from_session_id: str,
    to_session_id: str,
) -> None:
  """Copies the session-scoped artifacts of one session into another.

  An eval case that pins a session may rely on files saved under that session
  before the eval. When each run gets a fresh session instead, copying them
  keeps them loadable. Every version is copied, oldest first, so version
  numbers match, along with its custom metadata. `user:` artifacts are shared
  by the user's sessions and are not copied. A `user:` artifact that is an
  `artifact://` reference into the pinned session cannot be loaded from a
  run's fresh session, because a session-scoped reference must stay within its
  own session.

  Args:
    artifact_service: The artifact service the eval runs use.
    app_name: The app name of both sessions.
    user_id: The user id of both sessions.
    from_session_id: The pinned session to copy from.
    to_session_id: The fresh session of one run.
  """
  try:
    filenames = await artifact_service.list_artifact_keys(
        app_name=app_name, user_id=user_id, session_id=from_session_id
    )
  except InputValidationError:
    # A scope the artifact service rejects cannot hold artifacts to copy.
    return
  for filename in filenames:
    if filename.startswith("user:"):
      continue
    artifact_versions = await artifact_service.list_artifact_versions(
        app_name=app_name,
        user_id=user_id,
        filename=filename,
        session_id=from_session_id,
    )
    for artifact_version in sorted(
        artifact_versions, key=lambda artifact_version: artifact_version.version
    ):
      artifact = await artifact_service.load_artifact(
          app_name=app_name,
          user_id=user_id,
          filename=filename,
          session_id=from_session_id,
          version=artifact_version.version,
      )
      await artifact_service.save_artifact(
          app_name=app_name,
          user_id=user_id,
          filename=filename,
          # A version that loads as absent, such as a rewind tombstone, stays
          # absent, so a removed artifact does not load as an older version.
          artifact=(
              artifact
              if artifact is not None
              else artifact_util._new_rewind_tombstone()
          ),
          session_id=to_session_id,
          custom_metadata=artifact_version.custom_metadata,
      )


def _accepts_multi_run_case_summaries(
    eval_set_results_manager: EvalSetResultsManager,
) -> bool:
  """Returns whether `save_eval_set_result` takes `multi_run_case_summaries`."""
  try:
    params = inspect.signature(
        eval_set_results_manager.save_eval_set_result
    ).parameters.values()
  except (TypeError, ValueError):
    return True
  return any(
      p.kind is inspect.Parameter.VAR_KEYWORD
      or (
          p.name == "multi_run_case_summaries"
          and p.kind
          in (
              inspect.Parameter.POSITIONAL_OR_KEYWORD,
              inspect.Parameter.KEYWORD_ONLY,
          )
      )
      for p in params
  )


def _prepare_actual_invocations_with_rubrics(
    eval_case: EvalCase,
    *,
    expected_invocations: Sequence[Invocation] | None,
    actual_invocations: Sequence[Invocation],
) -> list[Invocation]:
  """Returns shallow-copied actual invocations with eval rubrics merged."""
  case_rubrics = (
      eval_case.rubrics
      if hasattr(eval_case, "rubrics") and eval_case.rubrics
      else ()
  )
  case_rubric_ids: set[str] = set()
  for rubric in case_rubrics:
    if rubric.rubric_id in case_rubric_ids:
      raise ValueError(
          f"Rubric with rubric_id '{rubric.rubric_id}' already exists."
      )
    case_rubric_ids.add(rubric.rubric_id)

  invocation_pairs: Iterable[tuple[Invocation, Invocation | None]] = (
      zip(actual_invocations, expected_invocations, strict=True)
      if expected_invocations
      else ((actual, None) for actual in actual_invocations)
  )

  prepared: list[Invocation] = []
  for actual, expected in invocation_pairs:
    turn_rubrics = expected.rubrics if expected and expected.rubrics else ()
    eval_rubrics: list[Rubric] = list(case_rubrics)
    seen_eval_ids = set(case_rubric_ids)
    for rubric in turn_rubrics:
      if rubric.rubric_id in seen_eval_ids:
        raise ValueError(
            f"Rubric with rubric_id '{rubric.rubric_id}' already exists."
        )
      seen_eval_ids.add(rubric.rubric_id)
      eval_rubrics.append(rubric)

    # Check `is None` (not `not actual.rubrics`): `None` takes `model_copy()`
    # to preserve Pydantic `model_fields_set`, whereas an explicit `[]` must
    # still build a fresh list so it never aliases the caller's list.
    if actual.rubrics is None and not eval_rubrics:
      prepared.append(actual.model_copy())
      continue

    existing_by_id: dict[str, Rubric] = {}
    merged_rubrics: list[Rubric] = []
    for rubric in actual.rubrics or ():
      if rubric.rubric_id in existing_by_id:
        raise ValueError(
            f"Rubric with rubric_id '{rubric.rubric_id}' already exists."
        )
      existing_by_id[rubric.rubric_id] = rubric
      merged_rubrics.append(rubric.model_copy(deep=True))

    # Skip exact-match rubrics already on `actual.rubrics` so legacy saved or
    # rebuilt inferences can be rescored idempotently; duplicate IDs within
    # `case_rubrics`, `turn_rubrics`, or `actual.rubrics` still raise above.
    for rubric in eval_rubrics:
      existing = existing_by_id.get(rubric.rubric_id)
      if existing is None:
        merged_rubrics.append(rubric.model_copy(deep=True))
      elif existing != rubric:
        raise ValueError(
            f"Rubric with rubric_id '{rubric.rubric_id}' already exists."
        )

    prepared.append(actual.model_copy(update={"rubrics": merged_rubrics}))

  return prepared


class LocalEvalService(BaseEvalService):
  """An implementation of BaseEvalService, that runs the evals locally."""

  def __init__(
      self,
      root_agent: BaseNode,
      eval_sets_manager: EvalSetsManager,
      metric_evaluator_registry: MetricEvaluatorRegistry | None = None,
      session_service: BaseSessionService | None = None,
      artifact_service: BaseArtifactService | None = None,
      eval_set_results_manager: EvalSetResultsManager | None = None,
      session_id_supplier: Callable[[], str] = _get_session_id,
      user_simulator_provider: UserSimulatorProvider | None = None,
      memory_service: BaseMemoryService | None = None,
      *,
      app: App | None = None,
  ):
    """Initializes a LocalEvalService.

    Args:
      app: Optional `App` that wraps `root_agent`. When provided, eval runs are
        executed through a Runner built from the App, so `app.plugins`,
        `app.context_cache_config`, and `app.resumability_config` are honored
        during inference. When None, the legacy bare-agent path is used.
    """
    self._root_agent = root_agent
    self._app = app
    self._eval_sets_manager = eval_sets_manager
    metric_evaluator_registry = (
        metric_evaluator_registry or DEFAULT_METRIC_EVALUATOR_REGISTRY
    )
    session_service = session_service or InMemorySessionService()
    artifact_service = artifact_service or InMemoryArtifactService()
    self._metric_evaluator_registry = metric_evaluator_registry
    self._session_service = session_service
    self._artifact_service = artifact_service
    self._eval_set_results_manager = eval_set_results_manager
    self._session_id_supplier = session_id_supplier
    self._user_simulator_provider = (
        user_simulator_provider or UserSimulatorProvider()
    )
    self._memory_service = memory_service

  @override
  async def perform_inference(
      self,
      inference_request: InferenceRequest,
  ) -> AsyncGenerator[InferenceResult, None]:
    """Returns InferenceResult obtained from the Agent as and when they are available.

    Args:
      inference_request: The request for generating inferences.
    """
    # Get the eval set from the storage.
    eval_set = self._eval_sets_manager.get_eval_set(
        app_name=inference_request.app_name,
        eval_set_id=inference_request.eval_set_id,
    )

    if not eval_set:
      raise NotFoundError(
          f"Eval set with id {inference_request.eval_set_id} not found for app"
          f" {inference_request.app_name}"
      )

    # Select eval cases for which we need to run inferencing. If the inference
    # request specified eval cases, then we use only those.
    eval_cases = eval_set.eval_cases
    if inference_request.eval_case_ids:
      eval_cases = [
          eval_case
          for eval_case in eval_cases
          if eval_case.eval_id in inference_request.eval_case_ids
      ]

    semaphore = _parallelism_semaphore(
        inference_request.inference_config.parallelism
    )
    enable_sse_streaming = (
        inference_request.inference_config.enable_sse_streaming
    )
    _validate_sse_streaming(
        use_live=inference_request.inference_config.use_live,
        enable_sse_streaming=enable_sse_streaming,
    )

    async def run_inference(
        eval_case: EvalCase,
        repetition_index: int,
        artifact_source_session_id: str | None,
    ) -> InferenceResult:
      async with semaphore:
        return await self._perform_inference_single_eval_item(
            app_name=inference_request.app_name,
            eval_set_id=inference_request.eval_set_id,
            eval_case=eval_case,
            root_agent=self._root_agent,
            use_live=inference_request.inference_config.use_live,
            live_timeout_seconds=inference_request.inference_config.live_timeout_seconds,
            repetition_index=repetition_index,
            artifact_source_session_id=artifact_source_session_id,
            **sse_streaming_kwargs(enable_sse_streaming),
        )

    # Each eval case is inferenced `num_runs` times. Running the repeats here
    # (rather than in the caller) lets the parallelism semaphore above cover the
    # repeated runs as well.
    num_runs = inference_request.inference_config.num_runs
    # Each eval case with the session its runs copy artifacts from, if any.
    cases_to_run: list[tuple[EvalCase, str | None]] = [
        (eval_case, None) for eval_case in eval_cases
    ]
    if num_runs > 1:
      # A pinned session id would make every repeat after the first reuse the
      # session left behind by an earlier run, skipping `initial_session.state`.
      # Drop the pin so each repeat starts from a fresh session, and copy the
      # pinned session's artifacts into it. Each eval case is handled once
      # here, so a dropped pin is reported once, not per run.
      cases_to_run = [
          (
              _without_pinned_session_id(eval_case, num_runs=num_runs),
              eval_case.session_input.session_id
              if eval_case.session_input
              else None,
          )
          for eval_case in eval_cases
      ]
    inference_results = [
        run_inference(eval_case, repetition_index, artifact_source_session_id)
        for eval_case, artifact_source_session_id in cases_to_run
        for repetition_index in range(num_runs)
    ]
    # Results are yielded in completion order, so the runs of one eval case can
    # arrive interleaved with other cases; `repetition_index` tells them apart.
    for inference_result in asyncio.as_completed(inference_results):
      yield await inference_result

  @override
  async def evaluate(
      self,
      evaluate_request: EvaluateRequest,
  ) -> AsyncGenerator[EvalCaseResult, None]:
    """Returns EvalCaseResult for each item as and when they are available.

    Args:
      evaluate_request: The request to perform metric evaluations on the
        inferences.
    """
    semaphore = _parallelism_semaphore(
        evaluate_request.evaluate_config.parallelism
    )

    async def run_evaluation(
        inference_result: InferenceResult,
    ) -> tuple[InferenceResult, EvalCaseResult]:
      async with semaphore:
        return await self._evaluate_single_inference_result(
            inference_result=inference_result,
            evaluate_config=evaluate_request.evaluate_config,
        )

    evaluation_tasks = [
        run_evaluation(inference_result)
        for inference_result in evaluate_request.inference_results
    ]

    results_by_set: dict[str, list[tuple[str, EvalCaseResult]]] = {}

    for evaluation_task in asyncio.as_completed(evaluation_tasks):
      inference_result, eval_case_result = await evaluation_task
      results_by_set.setdefault(inference_result.eval_set_id, []).append(
          (inference_result.app_name, eval_case_result)
      )
      yield eval_case_result

    if self._eval_set_results_manager:
      multi_run_config = evaluate_request.evaluate_config.multi_run_config
      for eval_set_id, results in results_by_set.items():
        app_name = results[0][0]
        cases = [r[1] for r in results]
        has_multiple_runs = len(cases) > len({c.eval_id for c in cases})
        if (
            multi_run_config is not None or has_multiple_runs
        ) and _accepts_multi_run_case_summaries(self._eval_set_results_manager):
          multi_run_case_summaries = summarize_eval_case_results(
              cases, multi_run_config=multi_run_config
          )
          self._eval_set_results_manager.save_eval_set_result(
              app_name=app_name,
              eval_set_id=eval_set_id,
              eval_case_results=cases,
              multi_run_case_summaries=multi_run_case_summaries,
          )
        else:
          self._eval_set_results_manager.save_eval_set_result(
              app_name=app_name,
              eval_set_id=eval_set_id,
              eval_case_results=cases,
          )

  async def _evaluate_single_inference_result(
      self, inference_result: InferenceResult, evaluate_config: EvaluateConfig
  ) -> tuple[InferenceResult, EvalCaseResult]:
    """Returns the inference result and its corresponding EvalCaseResult.

    A single inference result can have multiple invocations. For each
    invocation, this method evaluates the metrics present in evaluate config.

    The EvalCaseResult contains scores for each metric per invocation and the
    overall score.
    """
    eval_case = self._eval_sets_manager.get_eval_case(
        app_name=inference_result.app_name,
        eval_set_id=inference_result.eval_set_id,
        eval_case_id=inference_result.eval_case_id,
    )

    if eval_case is None:
      raise NotFoundError(
          f"Eval case with id {inference_result.eval_case_id} not found for"
          f" app {inference_result.app_name} and eval set"
          f" {inference_result.eval_set_id}."
      )

    # Metric results for each invocation
    eval_metric_result_per_invocation = []

    # We also keep track of the overall score for a metric, derived from all
    # invocation. For example, if we were keeping track the metric that compares
    # how well is the final response as compared to a golden answer, then each
    # invocation will have the value of this metric. We will also have an
    # overall score using aggregation strategy across all invocations. This
    # would be the score for the eval case.
    overall_eval_metric_results: list[EvalMetricResult] = []

    # Inference created the session under the eval case's own app name and
    # user id, which can differ from the app name of the request.
    session_app_name, user_id = _get_eval_session_app_name_and_user_id(
        eval_case.session_input
    )

    actual_invocations = inference_result.inferences
    if (
        actual_invocations is None
        or inference_result.status == InferenceStatus.FAILURE
    ):
      session_details = None
      if inference_result.session_id is not None:
        session_details = await self._session_service.get_session(
            app_name=session_app_name,
            user_id=user_id,
            session_id=inference_result.session_id,
        )
      return (
          inference_result,
          EvalCaseResult(
              eval_set_file=inference_result.eval_set_id,
              eval_set_id=inference_result.eval_set_id,
              eval_id=inference_result.eval_case_id,
              final_eval_status=EvalStatus.FAILED,
              overall_eval_metric_results=[],
              eval_metric_result_per_invocation=[],
              session_id=inference_result.session_id or "",
              session_details=session_details,
              user_id=user_id,
              repetition_index=inference_result.repetition_index,
          ),
      )

    expected_invocations = eval_case.conversation
    if eval_case.conversation_scenario is None:
      if expected_invocations is None:
        raise ValueError(
            "A static eval case must provide an expected conversation."
        )
      if len(actual_invocations) != len(expected_invocations):
        raise ValueError(
            "Inferences should match conversations in eval case. Found"
            f" {len(actual_invocations)} inferences and"
            f" {len(expected_invocations)} conversations in eval case."
        )

    scoring_invocations = _prepare_actual_invocations_with_rubrics(
        eval_case,
        expected_invocations=expected_invocations,
        actual_invocations=actual_invocations,
    )

    # Pre-creating the EvalMetricResults entries for each invocation.
    for idx, actual in enumerate(scoring_invocations):
      eval_metric_result_per_invocation.append(
          EvalMetricResultPerInvocation(
              actual_invocation=actual,
              expected_invocation=expected_invocations[idx]
              if expected_invocations
              else None,
              # We will fill this as we evaluate each metric per invocation.
              eval_metric_results=[],
          )
      )

    scoring_inference_result = inference_result.model_copy(
        update={"inferences": scoring_invocations}
    )
    for eval_metric in evaluate_config.eval_metrics:
      # Perform evaluation of the metric.
      await self._evaluate_metric_for_eval_case(
          eval_metric,
          eval_case,
          scoring_inference_result,
          eval_metric_result_per_invocation,
          overall_eval_metric_results,
      )

    final_eval_status = self._generate_final_eval_status(
        overall_eval_metric_results
    )

    session_id = inference_result.session_id
    session_details = None
    if session_id is not None:
      session_details = await self._session_service.get_session(
          app_name=session_app_name,
          user_id=user_id,
          session_id=session_id,
      )

    eval_case_result = EvalCaseResult(
        eval_set_file=inference_result.eval_set_id,
        eval_set_id=inference_result.eval_set_id,
        eval_id=inference_result.eval_case_id,
        final_eval_status=final_eval_status,
        overall_eval_metric_results=overall_eval_metric_results,
        eval_metric_result_per_invocation=eval_metric_result_per_invocation,
        session_id=session_id or "",
        session_details=session_details,
        user_id=user_id,
        repetition_index=inference_result.repetition_index,
    )

    return (inference_result, eval_case_result)

  async def _evaluate_metric_for_eval_case(
      self,
      eval_metric: EvalMetric,
      eval_case: EvalCase,
      inference_result: InferenceResult,
      eval_metric_result_per_invocation: list[EvalMetricResultPerInvocation],
      overall_eval_metric_results: list[EvalMetricResult],
  ) -> None:
    """Performs evaluation of a metric for a given eval case and inference result."""
    actual_invocations = inference_result.inferences
    if actual_invocations is None:
      raise ValueError("Cannot evaluate a metric without inferences.")
    try:
      with client_label_context(EVAL_CLIENT_LABEL):
        evaluation_result = await self._evaluate_metric(
            eval_metric=eval_metric,
            actual_invocations=actual_invocations,
            expected_invocations=eval_case.conversation,
            conversation_scenario=eval_case.conversation_scenario,
        )
    except Exception as e:
      # We intentionally catch the Exception as we don't want failures to
      # affect other metric evaluation.
      logger.error(
          "Metric evaluation failed for metric `%s` for eval case id '%s'"
          " with following error `%s`",
          eval_metric.metric_name,
          eval_case.eval_id,
          e,
          exc_info=True,
      )
      # We use an empty result.
      evaluation_result = EvaluationResult(
          overall_eval_status=EvalStatus.NOT_EVALUATED
      )

    # Track overall score across all invocations.
    eval_metric_result_details = EvalMetricResultDetails(
        rubric_scores=evaluation_result.overall_rubric_scores,
        token_usage_details=evaluation_result.overall_token_usage_details,
        duration_details=evaluation_result.overall_duration_details,
    )
    overall_eval_metric_results.append(
        EvalMetricResult(
            score=evaluation_result.overall_score,
            eval_status=evaluation_result.overall_eval_status,
            details=eval_metric_result_details,
            **eval_metric.model_dump(),
        )
    )

    # A mismatch here means the metric's results cannot be attributed to
    # invocations, which would corrupt its verdict, so it is a hard error.
    # NOT_EVALUATED is exempt because that metric legitimately produced
    # nothing. INFORMATIONAL is exempt because those metrics never gate: a
    # mismatch costs reporting detail, not a wrong verdict, and aborting the
    # whole eval run over it would be disproportionate. It is warned about
    # below instead.
    if evaluation_result.overall_eval_status not in (
        EvalStatus.NOT_EVALUATED,
        EvalStatus.INFORMATIONAL,
    ) and len(evaluation_result.per_invocation_results) != len(
        eval_metric_result_per_invocation
    ):
      raise ValueError(
          "Eval metric should return results for each invocation. Found "
          f"{len(evaluation_result.per_invocation_results)} results for "
          f"{len(eval_metric_result_per_invocation)} invocations."
      )

    # Use the evaluator's per-invocation results only when it produced exactly
    # one per invocation: they are matched to invocations by position, so a
    # mismatch leaves us unable to tell which invocation each result belongs
    # to. Fall back to empty placeholders for all of them rather than risk
    # attributing a value to the wrong invocation.
    has_per_invocation_results = len(
        evaluation_result.per_invocation_results
    ) == len(eval_metric_result_per_invocation)

    if (
        not has_per_invocation_results
        and evaluation_result.overall_eval_status == EvalStatus.INFORMATIONAL
    ):
      # Exempted from the hard error above, so surface it here rather than
      # dropping the values silently. A metric that could not run at all is
      # already logged where the exception is caught.
      logger.warning(
          "Metric `%s` returned %d per-invocation results for %d invocations;"
          " they cannot be aligned, so it will report no per-invocation value"
          " (the entries are kept with a null score).",
          eval_metric.metric_name,
          len(evaluation_result.per_invocation_results),
          len(eval_metric_result_per_invocation),
      )

    # Track score across individual invocations.
    for idx, invocation in enumerate(eval_metric_result_per_invocation):
      invocation_result = (
          evaluation_result.per_invocation_results[idx]
          if has_per_invocation_results
          else PerInvocationResult(
              actual_invocation=invocation.actual_invocation
          )
      )
      eval_metric_result_details = EvalMetricResultDetails(
          rationale=invocation_result.rationale,
          rubric_scores=invocation_result.rubric_scores,
          token_usage_details=invocation_result.token_usage_details,
          duration_details=invocation_result.duration_details,
          metadata=invocation_result.metadata,
      )
      invocation.eval_metric_results.append(
          EvalMetricResult(
              score=invocation_result.score,
              eval_status=invocation_result.eval_status,
              details=eval_metric_result_details,
              **eval_metric.model_dump(),
          )
      )

  async def _evaluate_metric(
      self,
      eval_metric: EvalMetric,
      actual_invocations: list[Invocation],
      expected_invocations: list[Invocation] | None,
      conversation_scenario: ConversationScenario | None,
  ) -> EvaluationResult:
    """Returns EvaluationResult obtained from evaluating a metric using an Evaluator."""

    # Get the metric evaluator from the registry.
    metric_evaluator = self._metric_evaluator_registry.get_evaluator(
        eval_metric=eval_metric
    )

    result: EvaluationResult | Awaitable[EvaluationResult]
    if _is_async_callable(metric_evaluator.evaluate_invocations):
      result = metric_evaluator.evaluate_invocations(
          actual_invocations=actual_invocations,
          expected_invocations=expected_invocations,
          conversation_scenario=conversation_scenario,
      )
    else:
      # Offload synchronous evaluators (such as the Vertex Gen AI Evaluation SDK
      # facade) to a worker thread so blocking I/O does not stall the event
      # loop.
      result = await asyncio.to_thread(
          metric_evaluator.evaluate_invocations,
          actual_invocations=actual_invocations,
          expected_invocations=expected_invocations,
          conversation_scenario=conversation_scenario,
      )
    if inspect.isawaitable(result):
      return await result
    return result

  def _generate_final_eval_status(
      self, overall_eval_metric_results: list[EvalMetricResult]
  ) -> EvalStatus:
    final_eval_status = EvalStatus.NOT_EVALUATED
    # Go over all the eval statuses and mark the final eval status as
    # passed if all of them pass; otherwise, mark the final eval status to
    # failed.
    for overall_eval_metric_result in overall_eval_metric_results:
      overall_eval_status = overall_eval_metric_result.eval_status
      if overall_eval_status == EvalStatus.PASSED:
        final_eval_status = EvalStatus.PASSED
      elif overall_eval_status in (
          EvalStatus.NOT_EVALUATED,
          EvalStatus.INFORMATIONAL,
      ):
        # Informational metrics (e.g. the efficiency metrics) report a value
        # but never pass or fail, so they do not affect the case's status.
        continue
      elif overall_eval_status == EvalStatus.FAILED:
        final_eval_status = EvalStatus.FAILED
        break
      else:
        raise ValueError(f"Unknown eval status: {overall_eval_status}.")

    return final_eval_status

  async def _perform_inference_single_eval_item(
      self,
      app_name: str,
      eval_set_id: str,
      eval_case: EvalCase,
      root_agent: BaseNode,
      use_live: bool,
      live_timeout_seconds: int,
      *,
      repetition_index: int = 0,
      artifact_source_session_id: str | None = None,
      enable_sse_streaming: bool = False,
  ) -> InferenceResult:
    _validate_sse_streaming(
        use_live=use_live, enable_sse_streaming=enable_sse_streaming
    )
    initial_session = eval_case.session_input
    pinned_session_id = initial_session.session_id if initial_session else None
    # Only a fallback: the generator reads a pinned id from `initial_session`.
    generated_session_id = (
        None if pinned_session_id else self._session_id_supplier()
    )
    session_id = pinned_session_id or generated_session_id
    inference_result = InferenceResult(
        app_name=app_name,
        eval_set_id=eval_set_id,
        eval_case_id=eval_case.eval_id,
        session_id=session_id,
        repetition_index=repetition_index,
    )

    try:
      if artifact_source_session_id and generated_session_id:
        app_name_for_session, user_id = _get_eval_session_app_name_and_user_id(
            initial_session
        )
        await _copy_session_artifacts(
            self._artifact_service,
            app_name=app_name_for_session,
            user_id=user_id,
            from_session_id=artifact_source_session_id,
            to_session_id=generated_session_id,
        )
      with client_label_context(EVAL_CLIENT_LABEL):
        if use_live:
          inferences = await EvaluationGenerator._generate_inferences_from_root_agent_live(
              root_agent=root_agent,
              user_simulator=self._user_simulator_provider.provide(eval_case),
              initial_session=initial_session,
              session_id=generated_session_id,
              session_service=self._session_service,
              artifact_service=self._artifact_service,
              memory_service=self._memory_service,
              live_timeout_seconds=live_timeout_seconds,
              app=self._app,
          )
        else:
          streaming_kwargs = sse_streaming_kwargs(enable_sse_streaming)
          inferences = (
              await EvaluationGenerator._generate_inferences_from_root_agent(
                  root_agent=root_agent,
                  user_simulator=self._user_simulator_provider.provide(
                      eval_case
                  ),
                  initial_session=initial_session,
                  session_id=generated_session_id,
                  session_service=self._session_service,
                  artifact_service=self._artifact_service,
                  memory_service=self._memory_service,
                  app=self._app,
                  **streaming_kwargs,
              )
          )

      inference_result.inferences = inferences
      unanswered_error = await self._find_unanswered_error_turn(
          inferences=inferences,
          initial_session=initial_session,
          session_id=session_id,
      )
      if unanswered_error is not None:
        logger.error(
            "Inference failed for eval case `%s`: %s",
            eval_case.eval_id,
            unanswered_error,
        )
        inference_result.status = InferenceStatus.FAILURE
        inference_result.error_message = unanswered_error
      else:
        inference_result.status = InferenceStatus.SUCCESS

      return inference_result
    except Exception as e:
      # We intentionally catch the Exception as we don't failures to affect
      # other inferences.
      logger.error(
          "Inference failed for eval case `%s` with error %s.",
          eval_case.eval_id,
          e,
          exc_info=True,
      )
      inference_result.status = InferenceStatus.FAILURE
      inference_result.error_message = str(e)
      return inference_result

  async def _find_unanswered_error_turn(
      self,
      *,
      inferences: Sequence[Invocation],
      initial_session: SessionInput | None,
      session_id: str | None,
  ) -> str | None:
    """Returns an error message if any unanswered invocation hit a model error.

    When a turn finishes without a `final_response` after a non-user session
    event recorded a non-empty `error_code` (for example, when
    `ReflectAndRetryModelPlugin` exhausts its retry budget with
    `throw_exception_if_retry_exceeded=False`), leaving the inference marked
    `SUCCESS` allows tool-only metrics to pass an unanswered turn. Reporting
    `InferenceStatus.FAILURE` aligns `throw_exception_if_retry_exceeded=False`
    exhaustion with the `throw_exception_if_retry_exceeded=True` failure path.

    Recovered errors (where the agent eventually produced a `final_response`)
    and errors belonging to other invocations (such as restored initial-session
    events) are ignored. If the session cannot be fetched, this returns `None`
    rather than failing the inference on session-lookup failure alone.
    """
    unanswered_invocation_ids = {
        invocation.invocation_id
        for invocation in inferences
        if invocation.final_response is None and invocation.invocation_id
    }
    if not unanswered_invocation_ids or not session_id:
      return None

    session_app_name, user_id = _get_eval_session_app_name_and_user_id(
        initial_session
    )
    try:
      session = await self._session_service.get_session(
          app_name=session_app_name,
          user_id=user_id,
          session_id=session_id,
      )
    except Exception:  # pylint: disable=broad-except
      logger.debug(
          "Could not fetch session `%s` while checking for unanswered error"
          " turns.",
          session_id,
          exc_info=True,
      )
      return None

    if session is None or not session.events:
      return None

    last_error_by_invocation: dict[str, Event] = {}
    for event in session.events:
      if (
          event.invocation_id in unanswered_invocation_ids
          and (event.author or "").lower() != "user"
          and event.error_code
          and event.error_code.strip()
      ):
        last_error_by_invocation[event.invocation_id] = event

    for invocation in inferences:
      error_event = last_error_by_invocation.get(invocation.invocation_id)
      if error_event is not None:
        if error_event.error_message:
          return (
              f"Invocation `{invocation.invocation_id}` ended without a final"
              f" response after error `{error_event.error_code}`:"
              f" {error_event.error_message}"
          )
        return (
            f"Invocation `{invocation.invocation_id}` ended without a final"
            f" response after error `{error_event.error_code}`."
        )
    return None
