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
from collections.abc import AsyncGenerator
import contextlib
import logging
import re
import statistics
import sys
import textwrap
import threading

from google.adk import runners
from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.llm_agent import LlmAgent
from google.adk.agents.parallel_agent import ParallelAgent
from google.adk.apps.app import App
from google.adk.artifacts import artifact_util
from google.adk.errors.input_validation_error import InputValidationError
from google.adk.errors.not_found_error import NotFoundError
from google.adk.evaluation import local_eval_service
from google.adk.evaluation import metric_evaluator_registry
from google.adk.evaluation.base_eval_service import EvaluateConfig
from google.adk.evaluation.base_eval_service import EvaluateRequest
from google.adk.evaluation.base_eval_service import InferenceConfig
from google.adk.evaluation.base_eval_service import InferenceRequest
from google.adk.evaluation.base_eval_service import InferenceResult
from google.adk.evaluation.base_eval_service import InferenceStatus
from google.adk.evaluation.conversation_scenarios import ConversationScenario
from google.adk.evaluation.eval_case import IntermediateData
from google.adk.evaluation.eval_case import Invocation
from google.adk.evaluation.eval_case import SessionInput
from google.adk.evaluation.eval_config import EvalConfig
from google.adk.evaluation.eval_config import get_eval_metrics_from_config
from google.adk.evaluation.eval_config import MultiRunConfig
from google.adk.evaluation.eval_metrics import BaseCriterion
from google.adk.evaluation.eval_metrics import EvalMetric
from google.adk.evaluation.eval_metrics import EvalMetricResult
from google.adk.evaluation.eval_metrics import Interval
from google.adk.evaluation.eval_metrics import JudgeModelOptions
from google.adk.evaluation.eval_metrics import MetricInfo
from google.adk.evaluation.eval_metrics import MetricValueInfo
from google.adk.evaluation.eval_metrics import PrebuiltMetrics
from google.adk.evaluation.eval_metrics import RubricsBasedCriterion
from google.adk.evaluation.eval_metrics import ToolTrajectoryCriterion
from google.adk.evaluation.eval_result import EvalCaseResult
from google.adk.evaluation.eval_rubrics import Rubric
from google.adk.evaluation.eval_rubrics import RubricContent
from google.adk.evaluation.eval_set import EvalCase
from google.adk.evaluation.eval_set import EvalSet
from google.adk.evaluation.eval_set_results_manager import EvalSetResultsManager
from google.adk.evaluation.eval_sets_manager import EvalSetsManager
from google.adk.evaluation.evaluation_generator import EvaluationGenerator
from google.adk.evaluation.evaluator import EvalStatus
from google.adk.evaluation.evaluator import EvaluationResult
from google.adk.evaluation.evaluator import Evaluator
from google.adk.evaluation.evaluator import PerInvocationResult
from google.adk.evaluation.in_memory_eval_sets_manager import InMemoryEvalSetsManager
from google.adk.evaluation.local_eval_service import _get_session_id
from google.adk.evaluation.local_eval_service import LocalEvalService
from google.adk.evaluation.metric_evaluator_registry import DEFAULT_METRIC_EVALUATOR_REGISTRY
from google.adk.evaluation.metric_evaluator_registry import MetricEvaluatorRegistry
from google.adk.evaluation.simulation.user_simulator import NextUserMessage
from google.adk.evaluation.simulation.user_simulator import Status as UserSimulatorStatus
from google.adk.events.event import Event
from google.adk.features import FeatureName
from google.adk.features._feature_registry import temporary_feature_override
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.models.registry import LLMRegistry
from google.adk.plugins import ReflectAndRetryModelPlugin
from google.adk.tools.mcp_tool import mcp_toolset
from google.adk.tools.mcp_tool.mcp_session_manager import StdioConnectionParams
from google.adk.tools.mcp_tool.mcp_toolset import McpToolset
from google.adk.tools.tool_context import ToolContext
from google.adk.utils._client_labels_utils import EVAL_CLIENT_LABEL
from google.adk.utils._client_labels_utils import get_client_labels
from google.adk.workflow import FunctionNode
from google.adk.workflow import RetryConfig
from google.adk.workflow import START
from google.adk.workflow import Workflow
from google.genai import types as genai_types
from mcp import StdioServerParameters
from pydantic import Field
from pydantic import ValidationError
import pytest
import pytest_asyncio
from typing_extensions import override

from tests.unittests.testing_utils import MockModel


@pytest.fixture
def mock_eval_sets_manager(mocker):
  return mocker.create_autospec(EvalSetsManager)


@pytest.fixture
def dummy_agent():
  llm = LLMRegistry.new_llm("gemini-pro")
  return LlmAgent(name="test_agent", model=llm)


@pytest.fixture
def mock_eval_set_results_manager(mocker):
  return mocker.create_autospec(EvalSetResultsManager)


@pytest.fixture
def eval_service(
    dummy_agent, mock_eval_sets_manager, mock_eval_set_results_manager
):
  DEFAULT_METRIC_EVALUATOR_REGISTRY.register_evaluator(
      metric_info=FakeEvaluator.get_metric_info(), evaluator=FakeEvaluator
  )
  DEFAULT_METRIC_EVALUATOR_REGISTRY.register_evaluator(
      metric_info=FakeSingleSidedEvaluator.get_metric_info(),
      evaluator=FakeSingleSidedEvaluator,
  )
  DEFAULT_METRIC_EVALUATOR_REGISTRY.register_evaluator(
      metric_info=FakeInformationalEvaluator.get_metric_info(),
      evaluator=FakeInformationalEvaluator,
  )
  return LocalEvalService(
      root_agent=dummy_agent,
      eval_sets_manager=mock_eval_sets_manager,
      eval_set_results_manager=mock_eval_set_results_manager,
  )


class FakeEvaluator(Evaluator):

  def __init__(self, eval_metric: EvalMetric):
    self._eval_metric = eval_metric

  @staticmethod
  def get_metric_info() -> MetricInfo:
    return MetricInfo(
        metric_name="fake_metric",
        description="Fake metric description",
        metric_value_info=MetricValueInfo(
            interval=Interval(min_value=0.0, max_value=1.0)
        ),
    )

  @override
  def evaluate_invocations(
      self,
      actual_invocations: list[Invocation],
      expected_invocations: list[Invocation] | None = None,
      conversation_scenario: ConversationScenario | None = None,
  ) -> EvaluationResult:
    if expected_invocations is None:
      raise ValueError("expected_invocations is required for this metric.")
    per_invocation_results = []
    for actual, expected in zip(actual_invocations, expected_invocations):
      per_invocation_results.append(
          PerInvocationResult(
              actual_invocation=actual,
              expected_invocation=expected,
              score=0.9,
              eval_status=EvalStatus.PASSED,
          )
      )
    return EvaluationResult(
        overall_score=0.9,
        overall_eval_status=EvalStatus.PASSED,
        per_invocation_results=per_invocation_results,
    )


class FakeSingleSidedEvaluator(Evaluator):

  def __init__(self, eval_metric: EvalMetric):
    self._eval_metric = eval_metric

  @staticmethod
  def get_metric_info() -> MetricInfo:
    return MetricInfo(
        metric_name="fake_single_sided_metric",
        description="Fake single sided metric description",
        metric_value_info=MetricValueInfo(
            interval=Interval(min_value=0.0, max_value=1.0)
        ),
    )

  @override
  def evaluate_invocations(
      self,
      actual_invocations: list[Invocation],
      expected_invocations: list[Invocation] | None = None,
      conversation_scenario: ConversationScenario | None = None,
  ) -> EvaluationResult:
    per_invocation_results = []
    for actual in actual_invocations:
      per_invocation_results.append(
          PerInvocationResult(
              actual_invocation=actual,
              score=0.995,
              eval_status=EvalStatus.PASSED,
          )
      )
    return EvaluationResult(
        overall_score=0.95,
        overall_eval_status=EvalStatus.PASSED,
        per_invocation_results=per_invocation_results,
    )


class FakeInformationalEvaluator(Evaluator):
  """Mimics an informational metric: reports values with INFORMATIONAL status."""

  def __init__(self, eval_metric: EvalMetric):
    self._eval_metric = eval_metric

  @staticmethod
  def get_metric_info() -> MetricInfo:
    return MetricInfo(
        metric_name="fake_informational_metric",
        description="Fake informational metric description",
        metric_value_info=MetricValueInfo(),
    )

  @override
  def evaluate_invocations(
      self,
      actual_invocations: list[Invocation],
      expected_invocations: list[Invocation] | None = None,
      conversation_scenario: ConversationScenario | None = None,
  ) -> EvaluationResult:
    per_invocation_results = []
    for i, actual in enumerate(actual_invocations):
      per_invocation_results.append(
          PerInvocationResult(
              actual_invocation=actual,
              score=float(i + 1),
              eval_status=EvalStatus.INFORMATIONAL,
          )
      )
    return EvaluationResult(
        overall_score=2.0,
        overall_eval_status=EvalStatus.INFORMATIONAL,
        per_invocation_results=per_invocation_results,
    )


@pytest.mark.asyncio
async def test_perform_inference_success(
    eval_service,
    dummy_agent,
    mock_eval_sets_manager,
    mocker,
):
  eval_set = EvalSet(
      eval_set_id="test_eval_set",
      eval_cases=[
          EvalCase(eval_id="case1", conversation=[], session_input=None),
          EvalCase(eval_id="case2", conversation=[], session_input=None),
      ],
  )
  mock_eval_sets_manager.get_eval_set.return_value = eval_set

  mock_inference_result = mocker.MagicMock()
  eval_service._perform_inference_single_eval_item = mocker.AsyncMock(
      return_value=mock_inference_result
  )

  inference_request = InferenceRequest(
      app_name="test_app",
      eval_set_id="test_eval_set",
      inference_config=InferenceConfig(parallelism=2),
  )

  results = []
  async for result in eval_service.perform_inference(inference_request):
    results.append(result)

  assert len(results) == 2
  assert results[0] == mock_inference_result
  assert results[1] == mock_inference_result
  mock_eval_sets_manager.get_eval_set.assert_called_once_with(
      app_name="test_app", eval_set_id="test_eval_set"
  )
  assert eval_service._perform_inference_single_eval_item.call_count == 2


@pytest.mark.asyncio
async def test_perform_inference_repeats_each_case_num_runs_times(
    eval_service,
    dummy_agent,
    mock_eval_sets_manager,
    mocker,
):
  eval_set = EvalSet(
      eval_set_id="test_eval_set",
      eval_cases=[
          EvalCase(eval_id="case1", conversation=[], session_input=None),
          EvalCase(eval_id="case2", conversation=[], session_input=None),
      ],
  )
  mock_eval_sets_manager.get_eval_set.return_value = eval_set

  mock_inference_result = mocker.MagicMock()
  eval_service._perform_inference_single_eval_item = mocker.AsyncMock(
      return_value=mock_inference_result
  )

  inference_request = InferenceRequest(
      app_name="test_app",
      eval_set_id="test_eval_set",
      inference_config=InferenceConfig(parallelism=2, num_runs=3),
  )

  results = []
  async for result in eval_service.perform_inference(inference_request):
    results.append(result)

  # 2 eval cases, each inferenced 3 times.
  assert len(results) == 6


@pytest.mark.asyncio
# An empty user id is one the artifact service rejects.
@pytest.mark.parametrize("user_id", ["test_user", ""])
async def test_perform_inference_num_runs_runs_pinned_case_in_fresh_sessions(
    eval_service,
    dummy_agent,
    mock_eval_sets_manager,
    user_id,
):
  eval_set = EvalSet(
      eval_set_id="test_eval_set",
      eval_cases=[
          EvalCase(
              eval_id="case1",
              conversation=[],
              session_input=SessionInput(
                  app_name="test_app",
                  user_id=user_id,
                  session_id="pinned_session",
                  state={"counter": 0},
              ),
          ),
      ],
  )
  mock_eval_sets_manager.get_eval_set.return_value = eval_set

  inference_request = InferenceRequest(
      app_name="test_app",
      eval_set_id="test_eval_set",
      inference_config=InferenceConfig(parallelism=1, num_runs=3),
  )

  results = []
  async for result in eval_service.perform_inference(inference_request):
    results.append(result)

  # Each repeat runs in its own session instead of reusing the pinned one.
  session_ids = {result.session_id for result in results}
  assert len(results) == 3
  assert all(r.status == InferenceStatus.SUCCESS for r in results)
  assert len(session_ids) == 3
  assert "pinned_session" not in session_ids
  # The eval set itself is left untouched.
  assert eval_set.eval_cases[0].session_input.session_id == "pinned_session"


@pytest.mark.asyncio
async def test_perform_inference_warns_once_when_runs_drop_a_pinned_session(
    eval_service,
    mock_eval_sets_manager,
    mocker,
    caplog,
):
  """A case that pins a session and runs twice logs one warning, not two."""
  mock_eval_sets_manager.get_eval_set.return_value = EvalSet(
      eval_set_id="test_eval_set",
      eval_cases=[
          EvalCase(
              eval_id="case1",
              conversation=[],
              session_input=SessionInput(
                  app_name="test_app",
                  user_id="test_user",
                  session_id="pinned_session",
              ),
          )
      ],
  )
  eval_service._perform_inference_single_eval_item = mocker.AsyncMock(
      return_value=mocker.MagicMock()
  )
  inference_request = InferenceRequest(
      app_name="test_app",
      eval_set_id="test_eval_set",
      inference_config=InferenceConfig(num_runs=2),
  )

  with caplog.at_level(logging.WARNING, logger=local_eval_service.logger.name):
    async for _ in eval_service.perform_inference(inference_request):
      pass

  assert [
      record.getMessage()
      for record in caplog.records
      if record.name == local_eval_service.logger.name
  ] == [
      "Eval case case1 pins session pinned_session, but num_runs is 2, so"
      " each run starts a fresh session with a copy of the pinned session's"
      " artifacts."
  ]


@pytest.mark.parametrize(
    ("num_runs", "session_id"),
    [(1, "pinned_session"), (2, None)],
    ids=["one_run_with_a_pin", "runs_without_a_pin"],
)
@pytest.mark.asyncio
async def test_perform_inference_warns_only_when_a_pinned_session_is_dropped(
    eval_service,
    mock_eval_sets_manager,
    mocker,
    caplog,
    num_runs,
    session_id,
):
  """A case run once keeps its pin, and a case with no pin has none to drop."""
  mock_eval_sets_manager.get_eval_set.return_value = EvalSet(
      eval_set_id="test_eval_set",
      eval_cases=[
          EvalCase(
              eval_id="case1",
              conversation=[],
              session_input=SessionInput(
                  app_name="test_app",
                  user_id="test_user",
                  session_id=session_id,
              ),
          )
      ],
  )
  eval_service._perform_inference_single_eval_item = mocker.AsyncMock(
      return_value=mocker.MagicMock()
  )
  inference_request = InferenceRequest(
      app_name="test_app",
      eval_set_id="test_eval_set",
      inference_config=InferenceConfig(num_runs=num_runs),
  )

  with caplog.at_level(logging.WARNING, logger=local_eval_service.logger.name):
    async for _ in eval_service.perform_inference(inference_request):
      pass

  assert not [
      record
      for record in caplog.records
      if record.name == local_eval_service.logger.name
  ]


@pytest.mark.asyncio
async def test_perform_inference_labels_each_run_with_its_index(
    eval_service,
    dummy_agent,
    mock_eval_sets_manager,
):
  """Each run of an eval case carries its 0-based run index."""
  eval_set = EvalSet(
      eval_set_id="test_eval_set",
      eval_cases=[
          EvalCase(eval_id="case1", conversation=[], session_input=None),
          EvalCase(eval_id="case2", conversation=[], session_input=None),
      ],
  )
  mock_eval_sets_manager.get_eval_set.return_value = eval_set
  inference_request = InferenceRequest(
      app_name="test_app",
      eval_set_id="test_eval_set",
      inference_config=InferenceConfig(parallelism=2, num_runs=3),
  )

  results = []
  async for result in eval_service.perform_inference(inference_request):
    results.append(result)

  run_indices_by_case: dict[str, list[int]] = {}
  for result in results:
    run_indices_by_case.setdefault(result.eval_case_id, []).append(
        result.repetition_index
    )
  assert {
      case_id: sorted(run_indices)
      for case_id, run_indices in run_indices_by_case.items()
  } == {"case1": [0, 1, 2], "case2": [0, 1, 2]}


@pytest.mark.asyncio
async def test_perform_inference_labels_a_single_run_as_run_zero(
    eval_service,
    dummy_agent,
    mock_eval_sets_manager,
):
  """With the default single run, each result is labeled as run 0."""
  eval_set = EvalSet(
      eval_set_id="test_eval_set",
      eval_cases=[
          EvalCase(eval_id="case1", conversation=[], session_input=None),
      ],
  )
  mock_eval_sets_manager.get_eval_set.return_value = eval_set
  inference_request = InferenceRequest(
      app_name="test_app",
      eval_set_id="test_eval_set",
      inference_config=InferenceConfig(parallelism=1),
  )

  results = []
  async for result in eval_service.perform_inference(inference_request):
    results.append(result)

  assert [result.repetition_index for result in results] == [0]


@pytest.mark.asyncio
async def test_evaluate_labels_each_result_with_its_run_index(
    eval_service, mock_eval_sets_manager, mocker
):
  """An EvalCaseResult carries the run index of the inference it scored.

  Setup: two runs of one case; run 0 succeeded, run 1 failed to inference.
  Assert: both results, including the failed run's, keep their run index.
  """
  invocation = Invocation(
      user_content=genai_types.Content(
          parts=[genai_types.Part(text="test user content.")]
      ),
      final_response=genai_types.Content(
          parts=[genai_types.Part(text="test final response.")]
      ),
  )
  inference_results = [
      InferenceResult(
          app_name="test_app",
          eval_set_id="test_eval_set",
          eval_case_id="case1",
          inferences=[invocation.model_copy(deep=True)],
          session_id="session0",
          status=InferenceStatus.SUCCESS,
          repetition_index=0,
      ),
      InferenceResult(
          app_name="test_app",
          eval_set_id="test_eval_set",
          eval_case_id="case1",
          inferences=None,
          session_id="session1",
          status=InferenceStatus.FAILURE,
          error_message="model unavailable",
          repetition_index=1,
      ),
  ]
  evaluate_request = EvaluateRequest(
      inference_results=inference_results,
      evaluate_config=EvaluateConfig(
          eval_metrics=[EvalMetric(metric_name="fake_metric", threshold=0.5)],
          parallelism=1,
      ),
  )
  mock_eval_case = mocker.MagicMock(spec=EvalCase)
  mock_eval_case.conversation = [invocation.model_copy(deep=True)]
  mock_eval_case.conversation_scenario = None
  mock_eval_case.session_input = None
  mock_eval_sets_manager.get_eval_case.return_value = mock_eval_case

  results = []
  async for result in eval_service.evaluate(evaluate_request):
    results.append(result)

  run_index_by_session = {
      result.session_id: result.repetition_index for result in results
  }
  assert run_index_by_session == {"session0": 0, "session1": 1}


@pytest.mark.asyncio
async def test_perform_inference_with_case_ids(
    eval_service,
    dummy_agent,
    mock_eval_sets_manager,
    mocker,
):
  eval_set = EvalSet(
      eval_set_id="test_eval_set",
      eval_cases=[
          EvalCase(eval_id="case1", conversation=[], session_input=None),
          EvalCase(eval_id="case2", conversation=[], session_input=None),
          EvalCase(eval_id="case3", conversation=[], session_input=None),
      ],
  )
  mock_eval_sets_manager.get_eval_set.return_value = eval_set

  mock_inference_result = mocker.MagicMock()
  eval_service._perform_inference_single_eval_item = mocker.AsyncMock(
      return_value=mock_inference_result
  )

  inference_request = InferenceRequest(
      app_name="test_app",
      eval_set_id="test_eval_set",
      eval_case_ids=["case1", "case3"],
      inference_config=InferenceConfig(parallelism=1),
  )

  results = []
  async for result in eval_service.perform_inference(inference_request):
    results.append(result)

  assert len(results) == 2
  eval_service._perform_inference_single_eval_item.assert_any_call(
      app_name="test_app",
      eval_set_id="test_eval_set",
      eval_case=eval_set.eval_cases[0],
      root_agent=dummy_agent,
      use_live=False,
      live_timeout_seconds=300,
      repetition_index=0,
      artifact_source_session_id=None,
  )
  eval_service._perform_inference_single_eval_item.assert_any_call(
      app_name="test_app",
      eval_set_id="test_eval_set",
      eval_case=eval_set.eval_cases[2],
      root_agent=dummy_agent,
      use_live=False,
      live_timeout_seconds=300,
      repetition_index=0,
      artifact_source_session_id=None,
  )


@pytest.mark.asyncio
async def test_perform_inference_with_use_live(
    eval_service,
    dummy_agent,
    mock_eval_sets_manager,
    mocker,
):
  eval_set = EvalSet(
      eval_set_id="test_eval_set",
      eval_cases=[
          EvalCase(eval_id="case1", conversation=[], session_input=None),
      ],
  )
  mock_eval_sets_manager.get_eval_set.return_value = eval_set

  mock_inference_result = mocker.MagicMock()
  eval_service._perform_inference_single_eval_item = mocker.AsyncMock(
      return_value=mock_inference_result
  )

  inference_request = InferenceRequest(
      app_name="test_app",
      eval_set_id="test_eval_set",
      inference_config=InferenceConfig(
          parallelism=1, use_live=True, live_timeout_seconds=600
      ),
  )

  results = []
  async for result in eval_service.perform_inference(inference_request):
    results.append(result)

  assert len(results) == 1
  eval_service._perform_inference_single_eval_item.assert_called_once_with(
      app_name="test_app",
      eval_set_id="test_eval_set",
      eval_case=eval_set.eval_cases[0],
      root_agent=dummy_agent,
      use_live=True,
      live_timeout_seconds=600,
      repetition_index=0,
      artifact_source_session_id=None,
  )


@pytest.mark.asyncio
async def test_perform_inference_eval_set_not_found(
    eval_service,
    mock_eval_sets_manager,
):
  mock_eval_sets_manager.get_eval_set.return_value = None

  inference_request = InferenceRequest(
      app_name="test_app",
      eval_set_id="not_found_set",
      inference_config=InferenceConfig(parallelism=1),
  )

  with pytest.raises(NotFoundError):
    async for _ in eval_service.perform_inference(inference_request):
      pass


@pytest.mark.asyncio
async def test_evaluate_success(
    eval_service, mock_eval_sets_manager, mock_eval_set_results_manager, mocker
):
  invocation = Invocation(
      user_content=genai_types.Content(
          parts=[genai_types.Part(text="test user content.")]
      ),
      final_response=genai_types.Content(
          parts=[genai_types.Part(text="test final response.")]
      ),
  )
  inference_results = [
      InferenceResult(
          app_name="test_app",
          eval_set_id="test_eval_set",
          eval_case_id="case1",
          inferences=[invocation.model_copy(deep=True)],
          session_id="session1",
      ),
      InferenceResult(
          app_name="test_app",
          eval_set_id="test_eval_set",
          eval_case_id="case2",
          inferences=[invocation.model_copy(deep=True)],
          session_id="session2",
      ),
  ]
  eval_metric = EvalMetric(metric_name="fake_metric", threshold=0.5)
  evaluate_request = EvaluateRequest(
      inference_results=inference_results,
      evaluate_config=EvaluateConfig(eval_metrics=[eval_metric], parallelism=2),
  )

  mock_eval_case = mocker.MagicMock(spec=EvalCase)
  mock_eval_case.conversation = [invocation.model_copy(deep=True)]
  mock_eval_case.conversation_scenario = None
  mock_eval_case.session_input = None
  mock_eval_sets_manager.get_eval_case.return_value = mock_eval_case

  results = []
  async for result in eval_service.evaluate(evaluate_request):
    results.append(result)

  assert len(results) == 2
  assert isinstance(results[0], EvalCaseResult)
  assert isinstance(results[1], EvalCaseResult)
  assert mock_eval_sets_manager.get_eval_case.call_count == 2
  assert mock_eval_set_results_manager.save_eval_set_result.call_count == 1


async def test_evaluate_runs_sync_evaluators_off_event_loop(
    dummy_agent, mock_eval_sets_manager
):
  """Blocking sync evaluators run in worker threads, off the event loop.

  Setup: Two inference results evaluated with parallelism=2 using a synchronous
    Evaluator that synchronizes across a 2-party threading.Barrier and waits
    for an asyncio heartbeat task to release it.
  Act: Consume LocalEvalService.evaluate concurrently with an event-loop
    heartbeat task.
  Assert: Both EvalCaseResults pass, which needs both evaluations to run at
    the same time while the heartbeat keeps running on the event loop.
  """
  both_workers_entered = threading.Event()
  release_workers = threading.Event()
  barrier = threading.Barrier(2, action=both_workers_entered.set, timeout=2.0)

  class _BlockingSyncEvaluator(Evaluator):

    def __init__(self, eval_metric: EvalMetric):
      self._eval_metric = eval_metric

    @override
    def evaluate_invocations(
        self,
        actual_invocations: list[Invocation],
        expected_invocations: list[Invocation] | None = None,
        conversation_scenario: ConversationScenario | None = None,
    ) -> EvaluationResult:
      barrier.wait()
      if not release_workers.wait(timeout=2.0):
        raise TimeoutError(
            "Event loop heartbeat did not run while workers blocked."
        )
      return EvaluationResult(
          overall_score=1.0,
          overall_eval_status=EvalStatus.PASSED,
          per_invocation_results=[
              PerInvocationResult(
                  actual_invocation=actual,
                  expected_invocation=expected,
                  score=1.0,
                  eval_status=EvalStatus.PASSED,
              )
              for actual, expected in zip(
                  actual_invocations, expected_invocations or []
              )
          ],
      )

  registry = metric_evaluator_registry.MetricEvaluatorRegistry()
  registry.register_evaluator(
      metric_info=MetricInfo(
          metric_name="blocking_sync_metric",
          description="Blocking synchronous test metric.",
          metric_value_info=MetricValueInfo(
              interval=Interval(min_value=0.0, max_value=1.0)
          ),
      ),
      evaluator=_BlockingSyncEvaluator,
  )
  service = LocalEvalService(
      root_agent=dummy_agent,
      eval_sets_manager=mock_eval_sets_manager,
      metric_evaluator_registry=registry,
  )
  invocation = Invocation(
      user_content=genai_types.Content(parts=[genai_types.Part(text="hello")]),
      final_response=genai_types.Content(
          parts=[genai_types.Part(text="world")]
      ),
  )
  mock_eval_sets_manager.get_eval_case.side_effect = lambda **kwargs: EvalCase(
      eval_id=kwargs["eval_case_id"],
      conversation=[invocation.model_copy(deep=True)],
  )
  evaluate_request = EvaluateRequest(
      inference_results=[
          InferenceResult(
              app_name="test_app",
              eval_set_id="test_eval_set",
              eval_case_id=f"case_{idx}",
              inferences=[invocation.model_copy(deep=True)],
              session_id=f"session_{idx}",
          )
          for idx in range(2)
      ],
      evaluate_config=EvaluateConfig(
          eval_metrics=[
              EvalMetric(metric_name="blocking_sync_metric", threshold=0.5)
          ],
          parallelism=2,
      ),
  )

  async def _heartbeat() -> None:
    while not both_workers_entered.is_set():
      await asyncio.sleep(0.001)
    release_workers.set()

  heartbeat_task = asyncio.create_task(_heartbeat())
  try:
    results = [result async for result in service.evaluate(evaluate_request)]
  finally:
    both_workers_entered.set()
    release_workers.set()
    heartbeat_task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
      await heartbeat_task

  assert len(results) == 2
  assert all(
      result.final_eval_status == EvalStatus.PASSED for result in results
  )


async def test_evaluate_sync_evaluator_sees_eval_client_label(
    dummy_agent, mock_eval_sets_manager
):
  """A sync evaluator on a worker thread sees the eval client label."""
  labels_seen: list[bool] = []

  class _LabelRecordingEvaluator(FakeEvaluator):

    @override
    def evaluate_invocations(
        self,
        actual_invocations: list[Invocation],
        expected_invocations: list[Invocation] | None = None,
        conversation_scenario: ConversationScenario | None = None,
    ) -> EvaluationResult:
      labels_seen.append(EVAL_CLIENT_LABEL in get_client_labels())
      return super().evaluate_invocations(
          actual_invocations, expected_invocations, conversation_scenario
      )

  registry = metric_evaluator_registry.MetricEvaluatorRegistry()
  registry.register_evaluator(
      metric_info=FakeEvaluator.get_metric_info(),
      evaluator=_LabelRecordingEvaluator,
  )
  service = LocalEvalService(
      root_agent=dummy_agent,
      eval_sets_manager=mock_eval_sets_manager,
      metric_evaluator_registry=registry,
  )
  invocation = Invocation(
      user_content=genai_types.Content(parts=[genai_types.Part(text="hello")]),
  )
  mock_eval_sets_manager.get_eval_case.return_value = EvalCase(
      eval_id="case_0", conversation=[invocation.model_copy(deep=True)]
  )
  evaluate_request = EvaluateRequest(
      inference_results=[
          InferenceResult(
              app_name="test_app",
              eval_set_id="test_eval_set",
              eval_case_id="case_0",
              inferences=[invocation.model_copy(deep=True)],
              session_id="session_0",
          )
      ],
      evaluate_config=EvaluateConfig(
          eval_metrics=[EvalMetric(metric_name="fake_metric", threshold=0.5)]
      ),
  )

  results = [result async for result in service.evaluate(evaluate_request)]

  assert len(results) == 1
  assert labels_seen == [True]


@pytest.mark.asyncio
async def test_evaluate_eval_case_not_found(
    eval_service,
    mock_eval_sets_manager,
):
  inference_results = [
      InferenceResult(
          app_name="test_app",
          eval_set_id="test_eval_set",
          eval_case_id="case1",
          inferences=[],
          session_id="session1",
      ),
  ]
  eval_metric = EvalMetric(metric_name="fake_metric", threshold=0.5)
  evaluate_request = EvaluateRequest(
      inference_results=inference_results,
      evaluate_config=EvaluateConfig(eval_metrics=[eval_metric], parallelism=1),
  )

  mock_eval_sets_manager.get_eval_case.return_value = None

  with pytest.raises(NotFoundError):
    async for _ in eval_service.evaluate(evaluate_request):
      pass

  mock_eval_sets_manager.get_eval_case.assert_called_once()


@pytest.mark.asyncio
async def test_evaluate_single_inference_result(
    eval_service, mock_eval_sets_manager, mock_eval_set_results_manager, mocker
):
  invocation = Invocation(
      user_content=genai_types.Content(
          parts=[genai_types.Part(text="test user content.")]
      ),
      final_response=genai_types.Content(
          parts=[genai_types.Part(text="test final response.")]
      ),
  )
  inference_result = InferenceResult(
      app_name="test_app",
      eval_set_id="test_eval_set",
      eval_case_id="case1",
      inferences=[
          invocation.model_copy(deep=True),
          invocation.model_copy(deep=True),
          invocation.model_copy(deep=True),
      ],
      session_id="session1",
  )
  eval_metric = EvalMetric(metric_name="fake_metric", threshold=0.5)
  evaluate_config = EvaluateConfig(eval_metrics=[eval_metric], parallelism=1)

  mock_eval_case = mocker.MagicMock(spec=EvalCase)
  mock_eval_case.conversation = [
      invocation.model_copy(deep=True),
      invocation.model_copy(deep=True),
      invocation.model_copy(deep=True),
  ]
  mock_eval_case.conversation_scenario = None
  mock_eval_case.session_input = None
  mock_eval_sets_manager.get_eval_case.return_value = mock_eval_case

  _, result = await eval_service._evaluate_single_inference_result(
      inference_result=inference_result, evaluate_config=evaluate_config
  )

  assert isinstance(result, EvalCaseResult)
  assert result.eval_id == "case1"
  assert result.session_id == "session1"
  assert len(result.overall_eval_metric_results) == 1
  assert result.overall_eval_metric_results[0].metric_name == "fake_metric"
  assert result.overall_eval_metric_results[0].score == 0.9
  mock_eval_sets_manager.get_eval_case.assert_called_once_with(
      app_name="test_app", eval_set_id="test_eval_set", eval_case_id="case1"
  )

  assert len(result.eval_metric_result_per_invocation) == 3
  for i in range(3):
    invocation_result = result.eval_metric_result_per_invocation[i]
    assert invocation_result.actual_invocation == inference_result.inferences[i]
    assert (
        invocation_result.expected_invocation == mock_eval_case.conversation[i]
    )
    assert len(invocation_result.eval_metric_results) == 1
    metric_result = invocation_result.eval_metric_results[0]
    assert metric_result.metric_name == "fake_metric"
    assert metric_result.score == 0.9
    assert metric_result.eval_status == EvalStatus.PASSED


@pytest.mark.asyncio
async def test_evaluate_informational_metric_preserves_per_invocation_scores(
    eval_service, mock_eval_sets_manager, mocker
):
  """Informational metrics report per-invocation values despite INFORMATIONAL.

  An informational metric returns an overall status of INFORMATIONAL while
  still producing per-invocation scores. Those per-invocation scores must be
  surfaced rather than replaced with empty placeholders.
  """
  invocation = Invocation(
      user_content=genai_types.Content(
          parts=[genai_types.Part(text="test user content.")]
      ),
      final_response=genai_types.Content(
          parts=[genai_types.Part(text="test final response.")]
      ),
  )
  inference_result = InferenceResult(
      app_name="test_app",
      eval_set_id="test_eval_set",
      eval_case_id="case1",
      inferences=[
          invocation.model_copy(deep=True),
          invocation.model_copy(deep=True),
      ],
      session_id="session1",
  )
  eval_metric = EvalMetric(metric_name="fake_informational_metric")
  evaluate_config = EvaluateConfig(eval_metrics=[eval_metric], parallelism=1)

  mock_eval_case = mocker.MagicMock(spec=EvalCase)
  mock_eval_case.conversation = [
      invocation.model_copy(deep=True),
      invocation.model_copy(deep=True),
  ]
  mock_eval_case.conversation_scenario = None
  mock_eval_case.session_input = None
  mock_eval_sets_manager.get_eval_case.return_value = mock_eval_case

  _, result = await eval_service._evaluate_single_inference_result(
      inference_result=inference_result, evaluate_config=evaluate_config
  )

  # The overall value is reported, with an INFORMATIONAL status.
  assert len(result.overall_eval_metric_results) == 1
  assert result.overall_eval_metric_results[0].score == 2.0
  assert (
      result.overall_eval_metric_results[0].eval_status
      == EvalStatus.INFORMATIONAL
  )

  # The per-invocation values are preserved (not wiped to None).
  assert len(result.eval_metric_result_per_invocation) == 2
  for i in range(2):
    metric_result = result.eval_metric_result_per_invocation[
        i
    ].eval_metric_results[0]
    assert metric_result.score == float(i + 1)
    assert metric_result.eval_status == EvalStatus.INFORMATIONAL


@pytest.mark.asyncio
async def test_evaluate_single_inference_result_failed_without_inferences(
    eval_service, mock_eval_sets_manager, mocker
):
  inference_result = InferenceResult(
      app_name="test_app",
      eval_set_id="test_eval_set",
      eval_case_id="case1",
      inferences=None,
      session_id="session1",
      status=InferenceStatus.FAILURE,
      error_message="auth failed",
  )
  eval_metric = EvalMetric(metric_name="fake_metric", threshold=0.5)
  evaluate_config = EvaluateConfig(eval_metrics=[eval_metric], parallelism=1)

  mock_eval_case = mocker.MagicMock(spec=EvalCase)
  mock_eval_case.conversation = []
  mock_eval_case.conversation_scenario = None
  mock_eval_case.session_input = None
  mock_eval_sets_manager.get_eval_case.return_value = mock_eval_case

  _, result = await eval_service._evaluate_single_inference_result(
      inference_result=inference_result, evaluate_config=evaluate_config
  )

  assert result.eval_id == "case1"
  assert result.session_id == "session1"
  assert result.final_eval_status == EvalStatus.FAILED
  assert result.overall_eval_metric_results == []
  assert result.eval_metric_result_per_invocation == []


@pytest.mark.asyncio
async def test_evaluate_single_inference_result_for_conversation_scenario(
    eval_service, mock_eval_sets_manager, mocker
):
  """To be removed once evaluation is implemented for conversation scenarios."""
  invocation = Invocation(
      user_content=genai_types.Content(
          parts=[genai_types.Part(text="test user content.")]
      ),
      final_response=genai_types.Content(
          parts=[genai_types.Part(text="test final response.")]
      ),
  )
  inference_result = InferenceResult(
      app_name="test_app",
      eval_set_id="test_eval_set",
      eval_case_id="case1",
      inferences=[
          invocation.model_copy(deep=True),
          invocation.model_copy(deep=True),
          invocation.model_copy(deep=True),
      ],
      session_id="session1",
  )
  eval_metric = EvalMetric(
      metric_name="fake_single_sided_metric", threshold=0.5
  )
  evaluate_config = EvaluateConfig(eval_metrics=[eval_metric], parallelism=1)

  mock_eval_case = mocker.MagicMock(spec=EvalCase)
  mock_eval_case.conversation = None
  mock_eval_case.conversation_scenario = mocker.MagicMock()
  mock_eval_case.session_input = None
  mock_eval_sets_manager.get_eval_case.return_value = mock_eval_case

  _, result = await eval_service._evaluate_single_inference_result(
      inference_result=inference_result, evaluate_config=evaluate_config
  )
  assert isinstance(result, EvalCaseResult)
  assert result.eval_id == "case1"
  assert result.final_eval_status == EvalStatus.PASSED
  assert len(result.overall_eval_metric_results) == 1
  assert (
      result.overall_eval_metric_results[0].metric_name
      == "fake_single_sided_metric"
  )
  assert result.overall_eval_metric_results[0].score == 0.95
  mock_eval_sets_manager.get_eval_case.assert_called_once_with(
      app_name="test_app", eval_set_id="test_eval_set", eval_case_id="case1"
  )

  assert len(result.eval_metric_result_per_invocation) == 3
  for i in range(3):
    invocation_result = result.eval_metric_result_per_invocation[i]
    assert invocation_result.actual_invocation == inference_result.inferences[i]
    assert invocation_result.expected_invocation is None
    assert len(invocation_result.eval_metric_results) == 1
    metric_result = invocation_result.eval_metric_results[0]
    assert metric_result.metric_name == "fake_single_sided_metric"
    assert metric_result.score == 0.995
    assert metric_result.eval_status == EvalStatus.PASSED


@pytest.mark.asyncio
async def test_evaluate_single_inference_result_for_conversation_scenario_with_unsupported_metric(
    eval_service, mock_eval_sets_manager, mocker
):
  """To be removed once evaluation is implemented for conversation scenarios."""
  invocation = Invocation(
      user_content=genai_types.Content(
          parts=[genai_types.Part(text="test user content.")]
      ),
      final_response=genai_types.Content(
          parts=[genai_types.Part(text="test final response.")]
      ),
  )
  inference_result = InferenceResult(
      app_name="test_app",
      eval_set_id="test_eval_set",
      eval_case_id="case1",
      inferences=[
          invocation.model_copy(deep=True),
          invocation.model_copy(deep=True),
          invocation.model_copy(deep=True),
      ],
      session_id="session1",
  )
  eval_metric = EvalMetric(metric_name="fake_metric", threshold=0.5)
  evaluate_config = EvaluateConfig(eval_metrics=[eval_metric], parallelism=1)

  mock_eval_case = mocker.MagicMock(spec=EvalCase)
  mock_eval_case.eval_id = "case1"
  mock_eval_case.conversation = None
  mock_eval_case.conversation_scenario = mocker.MagicMock()
  mock_eval_case.session_input = None
  mock_eval_sets_manager.get_eval_case.return_value = mock_eval_case

  _, result = await eval_service._evaluate_single_inference_result(
      inference_result=inference_result, evaluate_config=evaluate_config
  )
  assert isinstance(result, EvalCaseResult)
  assert result.eval_id == "case1"
  assert result.final_eval_status == EvalStatus.NOT_EVALUATED
  assert len(result.overall_eval_metric_results) == 1
  assert result.overall_eval_metric_results[0].metric_name == "fake_metric"
  assert result.overall_eval_metric_results[0].score is None
  mock_eval_sets_manager.get_eval_case.assert_called_once_with(
      app_name="test_app", eval_set_id="test_eval_set", eval_case_id="case1"
  )

  assert len(result.eval_metric_result_per_invocation) == 3


def test_generate_final_eval_status_doesn_t_throw_on(eval_service):
  # How to fix if this test case fails?
  # This test case has failed mainly because a new EvalStatus got added. You
  # mostly need to update _generate_final_eval_status method to handle the new
  # eval case.

  # We go over all the possible values of EvalStatus one by one and expect
  # the _generate_final_eval_status to handle it without throwing an exception.
  for status in EvalStatus:
    eval_metric_result = EvalMetricResult(
        metric_name="metric1", threshold=0.5, eval_status=status
    )
    eval_service._generate_final_eval_status([eval_metric_result])


def _rubric(
    rubric_id: str,
    text: str | None = None,
    *,
    description: str | None = None,
    rubric_type: str | None = None,
) -> Rubric:
  return Rubric(
      rubric_id=rubric_id,
      rubric_content=RubricContent(text_property=text or rubric_id),
      description=description,
      type=rubric_type,
  )


def _inv(
    text: str,
    *,
    response_text: str | None = None,
    rubrics: list[Rubric] | None = None,
) -> Invocation:
  kwargs: dict[str, object] = {
      "user_content": genai_types.Content(
          role="user", parts=[genai_types.Part(text=text)]
      )
  }
  if response_text is not None:
    kwargs["final_response"] = genai_types.Content(
        role="model", parts=[genai_types.Part(text=response_text)]
    )
  # Omit `rubrics` when None so `"rubrics"` stays absent from `model_fields_set`.
  if rubrics is not None:
    kwargs["rubrics"] = rubrics
  return Invocation(**kwargs)


def _inf(inferences: list[Invocation]) -> InferenceResult:
  return InferenceResult(
      app_name="test_app",
      eval_set_id="test_eval_set",
      eval_case_id="case1",
      inferences=inferences,
      session_id="session1",
      status=InferenceStatus.SUCCESS,
  )


def _make_rubric_test_service(
    dummy_agent: LlmAgent,
    eval_case: EvalCase,
    *,
    recorded_rubrics: list[list[list[Rubric] | None]] | None = None,
) -> LocalEvalService:
  """Builds an isolated LocalEvalService with a local registry and eval set."""
  eval_sets_manager = InMemoryEvalSetsManager()
  eval_sets_manager.create_eval_set("test_app", "test_eval_set")
  eval_sets_manager.add_eval_case("test_app", "test_eval_set", eval_case)
  registry = MetricEvaluatorRegistry()

  class _RecordingEvaluator(FakeSingleSidedEvaluator):

    @override
    def evaluate_invocations(
        self,
        actual_invocations,
        expected_invocations=None,
        conversation_scenario=None,
    ):
      if recorded_rubrics is not None:
        recorded_rubrics.append([
            [r.model_copy(deep=True) for r in inv.rubrics]
            if inv.rubrics is not None
            else None
            for inv in actual_invocations
        ])
      return super().evaluate_invocations(
          actual_invocations, expected_invocations, conversation_scenario
      )

  registry.register_evaluator(
      FakeSingleSidedEvaluator.get_metric_info(), _RecordingEvaluator
  )
  return LocalEvalService(
      root_agent=dummy_agent,
      eval_sets_manager=eval_sets_manager,
      metric_evaluator_registry=registry,
  )


async def _run_evaluate(
    service: LocalEvalService,
    inference_results: list[InferenceResult],
    *,
    eval_metrics: list[EvalMetric] | None = None,
    threshold: float = 0.5,
    parallelism: int | None = None,
) -> list[EvalCaseResult]:
  metrics = (
      [EvalMetric(metric_name="fake_single_sided_metric", threshold=threshold)]
      if eval_metrics is None
      else eval_metrics
  )
  config = EvaluateConfig(
      eval_metrics=metrics,
      **({"parallelism": parallelism} if parallelism is not None else {}),
  )
  req = EvaluateRequest(
      inference_results=inference_results, evaluate_config=config
  )
  return [res async for res in service.evaluate(req)]


async def test_evaluate_scores_same_inferences_twice_without_mutating_inputs(
    dummy_agent,
):
  """Scoring the same InferenceResults twice succeeds and leaves caller inputs untouched."""
  c, t1, t2 = _rubric("c"), _rubric("t1"), _rubric("t2")
  eval_case = EvalCase(
      eval_id="case1",
      conversation=[_inv("e1", rubrics=[t1]), _inv("e2", rubrics=[t2])],
      rubrics=[c],
  )
  recorded: list[list[list[Rubric] | None]] = []
  service = _make_rubric_test_service(
      dummy_agent, eval_case, recorded_rubrics=recorded
  )
  infs = [_inf([_inv("a1"), _inv("a2")])]

  first = await _run_evaluate(service, infs, threshold=0.5)
  second = await _run_evaluate(service, infs, threshold=0.9)

  expected = [[c, t1], [c, t2]]
  assert [inv.rubrics for inv in infs[0].inferences or []] == [None, None]
  assert recorded == [expected, expected]
  for run in (first, second):
    assert len(run) == 1 and run[0].final_eval_status == EvalStatus.PASSED
    assert [
        e.actual_invocation.rubrics
        for e in run[0].eval_metric_result_per_invocation
    ] == expected


async def test_evaluate_isolates_returned_rubrics_from_eval_case_and_caller(
    dummy_agent,
):
  """Mutating rubrics in EvalCaseResult does not mutate EvalCase or caller inputs."""
  c = _rubric("c", description="c desc")
  t = _rubric("t", description="t desc")
  u = _rubric("u", description="u desc")
  eval_case = EvalCase(
      eval_id="case1", conversation=[_inv("e", rubrics=[t])], rubrics=[c]
  )
  service = _make_rubric_test_service(dummy_agent, eval_case)

  results = await _run_evaluate(service, [_inf([_inv("a", rubrics=[u])])])
  returned = (
      results[0].eval_metric_result_per_invocation[0].actual_invocation.rubrics
  )
  assert returned is not None
  for rubric in returned:
    rubric.rubric_content.text_property = "MUTATED"
    rubric.description = "MUTATED"

  assert [
      (r.rubric_content.text_property, r.description) for r in (c, t, u)
  ] == [("c", "c desc"), ("t", "t desc"), ("u", "u desc")]


@pytest.mark.parametrize("mode", ["concurrent", "duplicate_in_request"])
async def test_evaluate_shared_inference_does_not_race(dummy_agent, mode):
  """Concurrent calls and duplicate InferenceResult references evaluate without racing."""
  c, t = _rubric("c"), _rubric("t")
  eval_case = EvalCase(
      eval_id="case1", conversation=[_inv("e", rubrics=[t])], rubrics=[c]
  )
  service = _make_rubric_test_service(dummy_agent, eval_case)
  shared = _inf([_inv("a")])

  if mode == "concurrent":
    res_a, res_b = await asyncio.gather(
        _run_evaluate(service, [shared], parallelism=2),
        _run_evaluate(service, [shared], parallelism=2),
    )
    results = [*res_a, *res_b]
  else:
    results = await _run_evaluate(service, [shared, shared], parallelism=2)

  assert shared.inferences and shared.inferences[0].rubrics is None
  assert len(results) == 2
  assert all(
      r.final_eval_status == EvalStatus.PASSED
      and r.eval_metric_result_per_invocation[0].actual_invocation.rubrics
      == [c, t]
      for r in results
  )


async def test_evaluate_shared_invocation_across_turns_isolates_turn_rubrics(
    dummy_agent,
):
  """A shared Invocation instance across turns receives distinct per-turn rubrics."""
  t1, t2 = _rubric("t1"), _rubric("t2")
  eval_case = EvalCase(
      eval_id="case1",
      conversation=[_inv("e1", rubrics=[t1]), _inv("e2", rubrics=[t2])],
  )
  recorded: list[list[list[Rubric] | None]] = []
  service = _make_rubric_test_service(
      dummy_agent, eval_case, recorded_rubrics=recorded
  )
  shared_inv = _inv("shared")

  results = await _run_evaluate(service, [_inf([shared_inv, shared_inv])])

  assert shared_inv.rubrics is None
  assert recorded == [[[t1], [t2]]]
  assert [
      e.actual_invocation.rubrics
      for e in results[0].eval_metric_result_per_invocation
  ] == [[t1], [t2]]


@pytest.mark.parametrize(
    "case_r, exp_turns, in_turns, use_scenario, expected",
    [
        (
            [_rubric("c")],
            [[_rubric("t1")], [_rubric("t2")]],
            [[_rubric("c"), _rubric("t1")], [_rubric("c"), _rubric("t2")]],
            False,
            [[_rubric("c"), _rubric("t1")], [_rubric("c"), _rubric("t2")]],
        ),
        (
            [_rubric("c")],
            None,
            [[_rubric("c")], [_rubric("c")]],
            True,
            [[_rubric("c")], [_rubric("c")]],
        ),
        (
            [_rubric("r1"), _rubric("r2"), _rubric("new")],
            [None],
            [[_rubric("r2"), _rubric("r1"), _rubric("old")]],
            False,
            [[_rubric("r2"), _rubric("r1"), _rubric("old"), _rubric("new")]],
        ),
        (
            [_rubric("c")],
            [[_rubric("t1")], [_rubric("t2")]],
            [[_rubric("u")], [_rubric("t1")]],
            False,
            [
                [_rubric("u"), _rubric("c"), _rubric("t1")],
                [_rubric("t1"), _rubric("c"), _rubric("t2")],
            ],
        ),
        ([_rubric("c")], [], [], False, []),
    ],
    ids=[
        "case_and_multi_turn",
        "conversation_scenario",
        "incremental_order_and_retained",
        "caller_custom_and_cross_turn",
        "empty_actuals",
    ],
)
async def test_evaluate_rescores_preexisting_and_serialized_rubrics(
    dummy_agent, case_r, exp_turns, in_turns, use_scenario, expected
):
  """Rescoring inferences with preexisting or serialized rubrics merges idempotently."""
  eval_case = EvalCase(
      eval_id="case1",
      conversation=(
          None
          if use_scenario
          else [_inv(f"e{i}", rubrics=r) for i, r in enumerate(exp_turns)]
      ),
      conversation_scenario=(
          ConversationScenario(starting_prompt="hi", conversation_plan="plan")
          if use_scenario
          else None
      ),
      rubrics=case_r,
  )
  recorded: list[list[list[Rubric] | None]] = []
  service = _make_rubric_test_service(
      dummy_agent, eval_case, recorded_rubrics=recorded
  )
  raw = _inf([_inv(f"a{i}", rubrics=r) for i, r in enumerate(in_turns)])
  deserialized = InferenceResult.model_validate_json(raw.model_dump_json())
  snapshot = [
      list(i.rubrics) if i.rubrics is not None else None
      for i in deserialized.inferences or []
  ]

  results = await _run_evaluate(service, [deserialized])

  assert [i.rubrics for i in deserialized.inferences or []] == snapshot
  assert recorded == [expected]
  assert [
      e.actual_invocation.rubrics
      for e in results[0].eval_metric_result_per_invocation
  ] == expected


@pytest.mark.parametrize(
    "case_r, exp_turns, in_turns, colliding_id",
    [
        ([_rubric("r1", "New")], [None], [[_rubric("r1", "Old")]], "r1"),
        (
            [_rubric("r1", description="New")],
            [None],
            [[_rubric("r1", description="Old")]],
            "r1",
        ),
        (
            [_rubric("c")],
            [None, [_rubric("r2", "New")]],
            [None, [_rubric("r2", "Old")]],
            "r2",
        ),
        ([_rubric("dup", "A"), _rubric("dup", "B")], [], [], "dup"),
        (None, [[_rubric("dup"), _rubric("dup")]], [None], "dup"),
        ([_rubric("s")], [[_rubric("s")]], [None], "s"),
        (None, [None], [[_rubric("dup"), _rubric("dup")]], "dup"),
    ],
    ids=[
        "text_mismatch",
        "metadata_mismatch",
        "turn_conflict_no_partial_mutation",
        "duplicate_case_empty_actuals",
        "duplicate_within_turn",
        "case_and_turn_clash",
        "duplicate_on_input",
    ],
)
async def test_evaluate_rejects_rubric_conflicts(
    dummy_agent, case_r, exp_turns, in_turns, colliding_id
):
  """Conflicting or duplicate rubric IDs raise ValueError without mutating inputs."""
  eval_case = EvalCase(
      eval_id="case1",
      conversation=[_inv(f"e{i}", rubrics=r) for i, r in enumerate(exp_turns)],
      rubrics=case_r,
  )
  service = _make_rubric_test_service(dummy_agent, eval_case)
  infs = [
      _inf([
          _inv(f"a{i}", rubrics=list(r) if r is not None else None)
          for i, r in enumerate(in_turns)
      ])
  ]
  snapshot = [
      list(i.rubrics) if i.rubrics is not None else None
      for i in infs[0].inferences or []
  ]

  with pytest.raises(
      ValueError, match=f"Rubric with rubric_id '{colliding_id}' already exists"
  ):
    await _run_evaluate(service, infs)

  assert [i.rubrics for i in infs[0].inferences or []] == snapshot


@pytest.mark.parametrize(
    "case_r, turn_r", [(None, None), ([], [])], ids=["none", "empty"]
)
async def test_evaluate_preserves_unset_rubrics_field_when_no_rubrics(
    dummy_agent, case_r, turn_r
):
  """When no rubrics exist anywhere, actual_invocation keeps rubrics unset."""
  eval_case = EvalCase(
      eval_id="case1", conversation=[_inv("e", rubrics=turn_r)], rubrics=case_r
  )
  actual = _inv("a")

  results = await _run_evaluate(
      _make_rubric_test_service(dummy_agent, eval_case), [_inf([actual])]
  )

  returned = results[0].eval_metric_result_per_invocation[0].actual_invocation
  assert returned.rubrics is None
  assert "rubrics" not in returned.model_fields_set
  assert "rubrics" not in returned.model_dump(exclude_unset=True)
  assert "rubrics" not in actual.model_fields_set


@pytest.mark.parametrize(
    "case_r, expected",
    [([_rubric("r1")], [_rubric("r1")]), (None, [])],
    ids=["with_case", "without_case"],
)
async def test_evaluate_keeps_empty_caller_rubrics_list_unmutated_and_distinct(
    dummy_agent, case_r, expected
):
  """An empty caller rubrics list is never mutated and never aliased to results."""
  eval_case = EvalCase(
      eval_id="case1", conversation=[_inv("e")], rubrics=case_r
  )
  caller_empty: list[Rubric] = []

  results = await _run_evaluate(
      _make_rubric_test_service(dummy_agent, eval_case),
      [_inf([_inv("a", rubrics=caller_empty)])],
  )

  returned = (
      results[0].eval_metric_result_per_invocation[0].actual_invocation.rubrics
  )
  assert caller_empty == [] and returned == expected
  assert returned is not caller_empty


async def test_evaluate_rescores_real_rubric_evaluator_without_mutating_inputs(
    dummy_agent, mocker
):
  """Real RubricBasedFinalResponseQualityV1Evaluator scores the same inferences twice."""
  eval_case = EvalCase(
      eval_id="case1",
      conversation=[_inv("Turn off lamp", response_text="Done.")],
      rubrics=[
          _rubric(
              "names_device",
              "Names device.",
              rubric_type="FINAL_RESPONSE_QUALITY",
          ),
          _rubric("calls_tool", "Calls tool.", rubric_type="TOOL_USE_QUALITY"),
      ],
  )
  service = _make_rubric_test_service(dummy_agent, eval_case)
  judge_reply = (
      "ID: names_device\nProperty: Names device.\n"
      "Evidence: Names lamp.\nRationale: Names lamp.\nVerdict: yes\n"
  )
  mocker.patch.object(
      LLMRegistry,
      "resolve",
      return_value=lambda model: MockModel.create(responses=[judge_reply]),
  )
  infs = [_inf([_inv("Turn off lamp", response_text="Turned off lamp.")])]
  metric = EvalMetric(
      metric_name=PrebuiltMetrics.RUBRIC_BASED_FINAL_RESPONSE_QUALITY_V1.value,
      threshold=0.5,
      criterion=RubricsBasedCriterion(
          threshold=0.5, judge_model_options=JudgeModelOptions(num_samples=1)
      ),
  )

  first = await _run_evaluate(service, infs, eval_metrics=[metric])
  second = await _run_evaluate(service, infs, eval_metrics=[metric])

  assert infs[0].inferences and infs[0].inferences[0].rubrics is None
  for run in (first, second):
    assert len(run) == 1 and run[0].final_eval_status == EvalStatus.PASSED
    assert run[0].overall_eval_metric_results[0].score == 1.0


@pytest.mark.asyncio
async def test_perform_inference_single_eval_item_live(
    eval_service, dummy_agent, mocker
):
  eval_case = EvalCase(eval_id="case1", conversation=[], session_input=None)
  mock_generate_live = mocker.patch(
      "google.adk.evaluation.evaluation_generator.EvaluationGenerator._generate_inferences_from_root_agent_live"
  )
  mock_generate_live.return_value = []

  eval_service._session_id_supplier = mocker.MagicMock(
      return_value="test_session_id"
  )
  mock_user_sim = mocker.MagicMock()
  eval_service._user_simulator_provider.provide = mocker.MagicMock(
      return_value=mock_user_sim
  )

  await eval_service._perform_inference_single_eval_item(
      app_name="test_app",
      eval_set_id="test_eval_set",
      eval_case=eval_case,
      root_agent=dummy_agent,
      use_live=True,
      live_timeout_seconds=600,
  )

  mock_generate_live.assert_called_once_with(
      root_agent=dummy_agent,
      user_simulator=mock_user_sim,
      initial_session=None,
      session_id="test_session_id",
      session_service=eval_service._session_service,
      artifact_service=eval_service._artifact_service,
      memory_service=eval_service._memory_service,
      live_timeout_seconds=600,
      app=None,
  )


@pytest.mark.asyncio
async def test_perform_inference_single_eval_item_non_live(
    eval_service, dummy_agent, mocker
):
  eval_case = EvalCase(eval_id="case1", conversation=[], session_input=None)
  mock_generate = mocker.patch(
      "google.adk.evaluation.evaluation_generator.EvaluationGenerator._generate_inferences_from_root_agent"
  )
  mock_generate.return_value = []

  eval_service._session_id_supplier = mocker.MagicMock(
      return_value="test_session_id"
  )
  mock_user_sim = mocker.MagicMock()
  eval_service._user_simulator_provider.provide = mocker.MagicMock(
      return_value=mock_user_sim
  )

  await eval_service._perform_inference_single_eval_item(
      app_name="test_app",
      eval_set_id="test_eval_set",
      eval_case=eval_case,
      root_agent=dummy_agent,
      use_live=False,
      live_timeout_seconds=300,
  )

  # The non-live branch forwards `app=self._app` to the underlying
  # `_generate_inferences_from_root_agent` (see fix in
  # `local_eval_service.py`). The `eval_service` fixture builds the service
  # without an `app`, so we expect `app=None`.
  mock_generate.assert_called_once_with(
      root_agent=dummy_agent,
      user_simulator=mock_user_sim,
      initial_session=None,
      session_id="test_session_id",
      session_service=eval_service._session_service,
      artifact_service=eval_service._artifact_service,
      memory_service=eval_service._memory_service,
      app=None,
  )


@pytest.mark.asyncio
async def test_perform_inference_single_eval_item_uses_session_input_id(
    eval_service, dummy_agent, mocker
):
  eval_case = EvalCase(
      eval_id="case1",
      conversation=[],
      session_input=SessionInput(
          app_name="test_app", user_id="u", session_id="fixed"
      ),
  )
  mock_generate = mocker.patch(
      "google.adk.evaluation.evaluation_generator.EvaluationGenerator._generate_inferences_from_root_agent"
  )
  mock_generate.return_value = []

  eval_service._session_id_supplier = mocker.MagicMock(
      return_value="test_session_id"
  )
  mock_user_sim = mocker.MagicMock()
  eval_service._user_simulator_provider.provide = mocker.MagicMock(
      return_value=mock_user_sim
  )

  inference_result = await eval_service._perform_inference_single_eval_item(
      app_name="test_app",
      eval_set_id="test_eval_set",
      eval_case=eval_case,
      root_agent=dummy_agent,
      use_live=False,
      live_timeout_seconds=300,
  )

  eval_service._session_id_supplier.assert_not_called()
  assert inference_result.session_id == "fixed"
  # The pinned id travels only inside `initial_session`.
  mock_generate.assert_called_once_with(
      root_agent=dummy_agent,
      user_simulator=mock_user_sim,
      initial_session=eval_case.session_input,
      session_id=None,
      session_service=eval_service._session_service,
      artifact_service=eval_service._artifact_service,
      memory_service=eval_service._memory_service,
      app=None,
  )


@pytest.mark.asyncio
async def test_perform_inference_pinned_session_id_across_runs(
    eval_service, mocker
):
  """A pinned session_id survives repeated runs and keeps artifacts reachable.

  Reusing one eval service across runs (as `AgentEvaluator` does when its
  `num_runs` is above 1) must not collide on the pinned session_id, and an
  artifact pre-loaded under it stays loadable.
  """
  eval_case = EvalCase(
      eval_id="case1",
      conversation=[],
      session_input=SessionInput(
          app_name="test_app", user_id="u", session_id="fixed"
      ),
  )
  eval_service._eval_sets_manager.get_eval_set.return_value = EvalSet(
      eval_set_id="es1", eval_cases=[eval_case]
  )

  await eval_service._artifact_service.save_artifact(
      app_name="test_app",
      user_id="u",
      session_id="fixed",
      filename="doc.txt",
      artifact=genai_types.Part(text="hello"),
  )

  # Stop the user simulator immediately and mock the Runner so no model runs;
  # this leaves the real session_service create/delete path under test.
  mock_user_sim = mocker.MagicMock()
  mock_user_sim.get_next_user_message = mocker.AsyncMock(
      return_value=NextUserMessage(
          status=UserSimulatorStatus.STOP_SIGNAL_DETECTED
      )
  )
  eval_service._user_simulator_provider.provide = mocker.MagicMock(
      return_value=mock_user_sim
  )
  mock_runner = mocker.patch(
      "google.adk.evaluation.evaluation_generator.Runner"
  ).return_value
  mock_runner.__aenter__ = mocker.AsyncMock(return_value=mock_runner)
  mock_runner.__aexit__ = mocker.AsyncMock(return_value=None)

  results = []
  for _ in range(2):  # Mirrors AgentEvaluator's default num_runs=2.
    async for inference_result in eval_service.perform_inference(
        inference_request=InferenceRequest(
            app_name="test_app",
            eval_set_id="es1",
            inference_config=InferenceConfig(parallelism=1),
        )
    ):
      results.append(inference_result)

  assert len(results) == 2
  assert all(r.status == InferenceStatus.SUCCESS for r in results)
  assert all(r.session_id == "fixed" for r in results)

  loaded = await eval_service._artifact_service.load_artifact(
      app_name="test_app", user_id="u", session_id="fixed", filename="doc.txt"
  )
  assert loaded is not None
  assert loaded.text == "hello"


@pytest.mark.asyncio
async def test_perform_inference_num_runs_copies_pinned_session_artifacts(
    eval_service, mocker
):
  """Each run's fresh session gets the artifacts pre-loaded under the pin.

  With `num_runs` above 1 every run starts a fresh session, so files saved
  under the pinned session before the eval are copied into each one, with
  all their versions and their custom metadata. `user:` artifacts are shared
  and stay where they are.
  """
  eval_case = EvalCase(
      eval_id="case1",
      conversation=[],
      session_input=SessionInput(
          app_name="test_app", user_id="u", session_id="fixed"
      ),
  )
  eval_service._eval_sets_manager.get_eval_set.return_value = EvalSet(
      eval_set_id="es1", eval_cases=[eval_case]
  )
  artifact_service = eval_service._artifact_service
  for text in ["v0", "v1"]:
    await artifact_service.save_artifact(
        app_name="test_app",
        user_id="u",
        session_id="fixed",
        filename="doc.txt",
        artifact=genai_types.Part(text=text),
        custom_metadata={"origin": f"preloaded-{text}"},
    )
  for artifact in [
      genai_types.Part(text="removed"),
      artifact_util._new_rewind_tombstone(),
  ]:
    await artifact_service.save_artifact(
        app_name="test_app",
        user_id="u",
        session_id="fixed",
        filename="rewound.txt",
        artifact=artifact,
    )
  await artifact_service.save_artifact(
      app_name="test_app",
      user_id="u",
      session_id="fixed",
      filename="user:profile.txt",
      artifact=genai_types.Part(text="shared"),
  )

  mock_user_sim = mocker.MagicMock()
  mock_user_sim.get_next_user_message = mocker.AsyncMock(
      return_value=NextUserMessage(
          status=UserSimulatorStatus.STOP_SIGNAL_DETECTED
      )
  )
  eval_service._user_simulator_provider.provide = mocker.MagicMock(
      return_value=mock_user_sim
  )
  mock_runner = mocker.patch(
      "google.adk.evaluation.evaluation_generator.Runner"
  ).return_value
  mock_runner.__aenter__ = mocker.AsyncMock(return_value=mock_runner)
  mock_runner.__aexit__ = mocker.AsyncMock(return_value=None)

  results = [
      result
      async for result in eval_service.perform_inference(
          inference_request=InferenceRequest(
              app_name="test_app",
              eval_set_id="es1",
              inference_config=InferenceConfig(parallelism=1, num_runs=2),
          )
      )
  ]

  assert all(r.status == InferenceStatus.SUCCESS for r in results)
  run_session_ids = {r.session_id for r in results}
  assert len(run_session_ids) == 2
  assert "fixed" not in run_session_ids
  for session_id in run_session_ids:
    assert await artifact_service.list_versions(
        app_name="test_app",
        user_id="u",
        session_id=session_id,
        filename="doc.txt",
    ) == [0, 1]
    for version, text in [(0, "v0"), (1, "v1")]:
      loaded = await artifact_service.load_artifact(
          app_name="test_app",
          user_id="u",
          session_id=session_id,
          filename="doc.txt",
          version=version,
      )
      assert loaded is not None
      assert loaded.text == text
      artifact_version = await artifact_service.get_artifact_version(
          app_name="test_app",
          user_id="u",
          session_id=session_id,
          filename="doc.txt",
          version=version,
      )
      assert artifact_version is not None
      assert artifact_version.custom_metadata == {"origin": f"preloaded-{text}"}
    assert await artifact_service.list_versions(
        app_name="test_app",
        user_id="u",
        session_id=session_id,
        filename="rewound.txt",
    ) == [0, 1]
    assert (
        await artifact_service.load_artifact(
            app_name="test_app",
            user_id="u",
            session_id=session_id,
            filename="rewound.txt",
        )
        is None
    )
    shared = await artifact_service.load_artifact(
        app_name="test_app",
        user_id="u",
        session_id=session_id,
        filename="user:profile.txt",
    )
    assert shared is not None
    assert shared.text == "shared"
  assert await artifact_service.list_versions(
      app_name="test_app", user_id="u", filename="user:profile.txt"
  ) == [0]


@pytest.mark.asyncio
async def test_perform_inference_num_runs_user_reference_into_pinned_session(
    eval_service, mocker
):
  """A `user:` reference into the pinned session is not resolved in a fresh run.

  Session-scoped references must stay within their session, so a shared
  `user:` artifact pointing into the pinned session cannot be loaded from
  each run's fresh session. The file it points to is copied and stays
  loadable by name.
  """
  eval_case = EvalCase(
      eval_id="case1",
      conversation=[],
      session_input=SessionInput(
          app_name="test_app", user_id="u", session_id="fixed"
      ),
  )
  eval_service._eval_sets_manager.get_eval_set.return_value = EvalSet(
      eval_set_id="es1", eval_cases=[eval_case]
  )
  artifact_service = eval_service._artifact_service
  await artifact_service.save_artifact(
      app_name="test_app",
      user_id="u",
      session_id="fixed",
      filename="doc.txt",
      artifact=genai_types.Part(text="hello"),
  )
  await artifact_service.save_artifact(
      app_name="test_app",
      user_id="u",
      session_id="fixed",
      filename="user:doc_alias",
      artifact=genai_types.Part(
          file_data=genai_types.FileData(
              file_uri=artifact_util.get_artifact_uri(
                  app_name="test_app",
                  user_id="u",
                  filename="doc.txt",
                  version=0,
                  session_id="fixed",
              )
          )
      ),
  )

  mock_user_sim = mocker.MagicMock()
  mock_user_sim.get_next_user_message = mocker.AsyncMock(
      return_value=NextUserMessage(
          status=UserSimulatorStatus.STOP_SIGNAL_DETECTED
      )
  )
  eval_service._user_simulator_provider.provide = mocker.MagicMock(
      return_value=mock_user_sim
  )
  mock_runner = mocker.patch(
      "google.adk.evaluation.evaluation_generator.Runner"
  ).return_value
  mock_runner.__aenter__ = mocker.AsyncMock(return_value=mock_runner)
  mock_runner.__aexit__ = mocker.AsyncMock(return_value=None)

  results = [
      result
      async for result in eval_service.perform_inference(
          inference_request=InferenceRequest(
              app_name="test_app",
              eval_set_id="es1",
              inference_config=InferenceConfig(parallelism=1, num_runs=2),
          )
      )
  ]

  assert len(results) == 2
  assert all(r.status == InferenceStatus.SUCCESS for r in results)
  run_session_ids = {r.session_id for r in results}
  assert len(run_session_ids) == 2
  assert "fixed" not in run_session_ids
  for session_id in run_session_ids:
    copied = await artifact_service.load_artifact(
        app_name="test_app",
        user_id="u",
        session_id=session_id,
        filename="doc.txt",
    )
    assert copied is not None
    assert copied.text == "hello"
    with pytest.raises(InputValidationError):
      await artifact_service.load_artifact(
          app_name="test_app",
          user_id="u",
          session_id=session_id,
          filename="user:doc_alias",
      )


@pytest.mark.asyncio
async def test_perform_inference_forwards_app_to_evaluation_generator(
    dummy_agent, mock_eval_sets_manager, mocker
):
  """LocalEvalService passes its `app` through to _generate_inferences_from_root_agent."""
  app = App(name="test_app", root_agent=dummy_agent)

  eval_case = EvalCase(eval_id="case-1", conversation=[])
  mock_eval_sets_manager.get_eval_set.return_value = EvalSet(
      eval_set_id="set-1",
      eval_cases=[eval_case],
  )

  mock_generate = mocker.patch(
      "google.adk.evaluation.local_eval_service.EvaluationGenerator._generate_inferences_from_root_agent",
      new=mocker.AsyncMock(return_value=[]),
  )

  service = LocalEvalService(
      root_agent=dummy_agent,
      eval_sets_manager=mock_eval_sets_manager,
      app=app,
  )

  request = InferenceRequest(
      app_name="test_app",
      eval_set_id="set-1",
      eval_case_ids=["case-1"],
      inference_config=InferenceConfig(),
  )
  async for _ in service.perform_inference(inference_request=request):
    pass

  mock_generate.assert_awaited_once()
  assert mock_generate.await_args.kwargs["app"] is app


@pytest.mark.asyncio
async def test_perform_inference_passes_none_when_no_app(
    dummy_agent, mock_eval_sets_manager, mocker
):
  """When LocalEvalService has no `app`, it forwards None (legacy behavior)."""
  eval_case = EvalCase(eval_id="case-1", conversation=[])
  mock_eval_sets_manager.get_eval_set.return_value = EvalSet(
      eval_set_id="set-1",
      eval_cases=[eval_case],
  )

  mock_generate = mocker.patch(
      "google.adk.evaluation.local_eval_service.EvaluationGenerator._generate_inferences_from_root_agent",
      new=mocker.AsyncMock(return_value=[]),
  )

  service = LocalEvalService(
      root_agent=dummy_agent,
      eval_sets_manager=mock_eval_sets_manager,
  )

  request = InferenceRequest(
      app_name="test_app",
      eval_set_id="set-1",
      eval_case_ids=["case-1"],
      inference_config=InferenceConfig(),
  )
  async for _ in service.perform_inference(inference_request=request):
    pass

  mock_generate.assert_awaited_once()
  assert mock_generate.await_args.kwargs["app"] is None


@pytest.mark.asyncio
async def test_perform_inference_live_forwards_app(
    dummy_agent, mock_eval_sets_manager, mocker
):
  """The live branch forwards `app` the same way the non-live branch does."""
  app = App(name="test_app", root_agent=dummy_agent)

  eval_case = EvalCase(eval_id="case-1", conversation=[])
  mock_eval_sets_manager.get_eval_set.return_value = EvalSet(
      eval_set_id="set-1",
      eval_cases=[eval_case],
  )

  mock_generate_live = mocker.patch(
      "google.adk.evaluation.local_eval_service.EvaluationGenerator._generate_inferences_from_root_agent_live",
      new=mocker.AsyncMock(return_value=[]),
  )

  service = LocalEvalService(
      root_agent=dummy_agent,
      eval_sets_manager=mock_eval_sets_manager,
      app=app,
  )

  request = InferenceRequest(
      app_name="test_app",
      eval_set_id="set-1",
      eval_case_ids=["case-1"],
      inference_config=InferenceConfig(use_live=True),
  )
  async for _ in service.perform_inference(inference_request=request):
    pass

  mock_generate_live.assert_awaited_once()
  assert mock_generate_live.await_args.kwargs["app"] is app


@pytest.mark.asyncio
async def test_evaluate_single_inference_result_failed_inference_with_conversation(
    eval_service, mock_eval_sets_manager
):
  eval_case = EvalCase(
      eval_id="case1",
      conversation=[
          Invocation(
              user_content=genai_types.Content(
                  parts=[genai_types.Part(text="hello")]
              ),
              final_response=genai_types.Content(
                  parts=[genai_types.Part(text="world")]
              ),
          )
      ],
      session_input=None,
  )
  mock_eval_sets_manager.get_eval_case.return_value = eval_case

  inference_result = InferenceResult(
      app_name="test_app",
      eval_set_id="test_eval_set",
      eval_case_id="case1",
      inferences=[],
      session_id="session1",
      status=InferenceStatus.FAILURE,
      error_message="model crashed",
  )
  eval_metric = EvalMetric(metric_name="fake_metric", threshold=0.5)
  evaluate_config = EvaluateConfig(eval_metrics=[eval_metric], parallelism=1)

  _, result = await eval_service._evaluate_single_inference_result(
      inference_result=inference_result, evaluate_config=evaluate_config
  )

  assert result.eval_id == "case1"
  assert result.final_eval_status == EvalStatus.FAILED


@pytest.mark.asyncio
async def test_perform_inference_single_eval_item_failure(
    eval_service, dummy_agent, mocker
):
  eval_case = EvalCase(eval_id="case1", conversation=[], session_input=None)
  mocker.patch(
      "google.adk.evaluation.evaluation_generator.EvaluationGenerator._generate_inferences_from_root_agent",
      side_effect=RuntimeError("model crashed"),
  )

  result = await eval_service._perform_inference_single_eval_item(
      app_name="test_app",
      eval_set_id="test_eval_set",
      eval_case=eval_case,
      root_agent=dummy_agent,
      use_live=False,
      live_timeout_seconds=300,
  )

  assert result.status == InferenceStatus.FAILURE
  assert result.error_message == "model crashed"
  assert result.inferences is None


@pytest.mark.asyncio
async def test_eval_injects_session_input_state_into_instruction(
    mock_eval_sets_manager, mock_eval_set_results_manager
):
  """EvalCase.session_input.state must populate `{placeholders}` in instructions.

  Tools already see this state; instruction templates must too (google/adk-python#5037).
  """
  from tests.unittests.testing_utils import MockModel

  mock_model = MockModel.create(responses=["ok"])
  agent = LlmAgent(
      model=mock_model,
      name="stateful_agent",
      instruction="You will receive {some_key}.",
  )
  eval_case = EvalCase(
      eval_id="state_case",
      conversation=[
          Invocation(
              user_content=genai_types.Content(
                  parts=[genai_types.Part(text="hello")]
              )
          )
      ],
      session_input=SessionInput(
          app_name="test_app",
          user_id="test_user",
          state={"some_key": "secret-value"},
      ),
  )
  mock_eval_sets_manager.get_eval_set.return_value = EvalSet(
      eval_set_id="set-1",
      eval_cases=[eval_case],
  )
  service = LocalEvalService(
      root_agent=agent,
      eval_sets_manager=mock_eval_sets_manager,
      eval_set_results_manager=mock_eval_set_results_manager,
  )
  request = InferenceRequest(
      app_name="test_app",
      eval_set_id="set-1",
      eval_case_ids=["state_case"],
      inference_config=InferenceConfig(),
  )

  results = []
  async for result in service.perform_inference(inference_request=request):
    results.append(result)

  assert results
  assert results[0].status == InferenceStatus.SUCCESS, results[0].error_message
  assert results[0].inferences
  app_details = results[0].inferences[0].app_details
  assert app_details
  instruction_text = app_details.get_developer_instructions("stateful_agent")
  assert "secret-value" in instruction_text
  assert "{some_key}" not in instruction_text


class _SilentAckAgent(BaseAgent):
  """Agent that handles 'ack only' silently without yielding events."""

  async def _run_async_impl(
      self, ctx: InvocationContext
  ) -> AsyncGenerator[Event, None]:
    text = (
        ctx.user_content.parts[0].text
        if ctx.user_content and ctx.user_content.parts
        else ""
    )
    if text == "ack only":
      return
    yield Event(
        author=self.name,
        invocation_id=ctx.invocation_id,
        content=genai_types.Content(
            role="model", parts=[genai_types.Part(text="hello")]
        ),
    )


def _user_content(text: str) -> genai_types.Content:
  return genai_types.Content(role="user", parts=[genai_types.Part(text=text)])


def _model_content(text: str) -> genai_types.Content:
  return genai_types.Content(role="model", parts=[genai_types.Part(text=text)])


def _arrange_silent_turn_eval_set(
    eval_service, mock_eval_sets_manager, mocker
) -> set[str]:
  """Points the service at a two-case set whose second case goes silent."""
  eval_cases = [
      EvalCase(
          eval_id="passing_case",
          conversation=[
              Invocation(
                  user_content=_user_content("hi"),
                  final_response=_model_content("hello"),
              )
          ],
      ),
      EvalCase(
          eval_id="silent_turn_case",
          conversation=[
              Invocation(
                  user_content=_user_content("ack only"),
                  final_response=_model_content("acknowledged"),
              ),
              Invocation(
                  user_content=_user_content("hi"),
                  final_response=_model_content("hello"),
              ),
          ],
      ),
  ]
  cases_by_id = {case.eval_id: case for case in eval_cases}
  mock_eval_sets_manager.get_eval_set.return_value = EvalSet(
      eval_set_id="set1", eval_cases=eval_cases
  )
  mock_eval_sets_manager.get_eval_case.side_effect = (
      lambda app_name, eval_set_id, eval_case_id: cases_by_id[eval_case_id]
  )
  mocker.patch.object(
      eval_service, "_root_agent", _SilentAckAgent(name="silent_ack_agent")
  )
  return set(cases_by_id)


async def _perform_silent_turn_inference(eval_service) -> list[InferenceResult]:
  return [
      result
      async for result in eval_service.perform_inference(
          InferenceRequest(
              app_name="test_app",
              eval_set_id="set1",
              inference_config=InferenceConfig(parallelism=2),
          )
      )
  ]


@pytest.mark.asyncio
async def test_zero_event_turn_records_an_empty_invocation(
    eval_service,
    mock_eval_sets_manager,
    mocker,
):
  """A zero-event turn records an invocation with no final response."""
  _arrange_silent_turn_eval_set(eval_service, mock_eval_sets_manager, mocker)

  inference_results = await _perform_silent_turn_inference(eval_service)

  inferences_by_case = {r.eval_case_id: r for r in inference_results}
  silent_inference = inferences_by_case["silent_turn_case"]
  assert silent_inference.status == InferenceStatus.SUCCESS
  assert silent_inference.inferences is not None
  assert len(silent_inference.inferences) == 2
  first_turn, second_turn = silent_inference.inferences
  assert first_turn.user_content == _user_content("ack only")
  assert first_turn.final_response is None
  assert not first_turn.intermediate_data.invocation_events
  assert first_turn.duration is not None
  assert second_turn.user_content == _user_content("hi")
  assert second_turn.final_response == _model_content("hello")


@pytest.mark.asyncio
async def test_batch_with_a_zero_event_turn_scores_every_eval_case(
    eval_service,
    mock_eval_sets_manager,
    mock_eval_set_results_manager,
    mocker,
):
  """A zero-event turn in one case does not abort scoring of the batch."""
  case_ids = _arrange_silent_turn_eval_set(
      eval_service, mock_eval_sets_manager, mocker
  )
  inference_results = await _perform_silent_turn_inference(eval_service)

  eval_results = [
      result
      async for result in eval_service.evaluate(
          EvaluateRequest(
              inference_results=inference_results,
              evaluate_config=EvaluateConfig(
                  eval_metrics=[
                      EvalMetric(
                          metric_name="response_match_score",
                          criterion=BaseCriterion(threshold=0.8),
                      )
                  ],
                  parallelism=2,
              ),
          )
      )
  ]

  eval_results_by_case = {r.eval_id: r for r in eval_results}
  assert set(eval_results_by_case) == case_ids
  assert (
      eval_results_by_case["passing_case"].final_eval_status
      == EvalStatus.PASSED
  )
  silent_eval_result = eval_results_by_case["silent_turn_case"]
  assert silent_eval_result.final_eval_status == EvalStatus.FAILED
  assert (
      silent_eval_result.eval_metric_result_per_invocation[0]
      .eval_metric_results[0]
      .eval_status
      == EvalStatus.FAILED
  )
  assert (
      silent_eval_result.eval_metric_result_per_invocation[1]
      .eval_metric_results[0]
      .eval_status
      == EvalStatus.PASSED
  )
  mock_eval_set_results_manager.save_eval_set_result.assert_called_once()


async def _run_eval_case(
    eval_sets_manager,
    root_agent: BaseAgent,
    eval_case: EvalCase,
    eval_metrics: list[EvalMetric] | None = None,
    app: App | None = None,
) -> EvalCaseResult:
  """Runs inference and then evaluation of `eval_case` for app `test_app`."""
  eval_sets_manager.get_eval_set.return_value = EvalSet(
      eval_set_id="test_eval_set", eval_cases=[eval_case]
  )
  eval_sets_manager.get_eval_case.return_value = eval_case
  service = LocalEvalService(
      root_agent=root_agent, eval_sets_manager=eval_sets_manager, app=app
  )
  inference_results = [
      result
      async for result in service.perform_inference(
          InferenceRequest(
              app_name="test_app",
              eval_set_id="test_eval_set",
              inference_config=InferenceConfig(),
          )
      )
  ]
  [eval_case_result] = [
      result
      async for result in service.evaluate(
          EvaluateRequest(
              inference_results=inference_results,
              evaluate_config=EvaluateConfig(eval_metrics=eval_metrics or []),
          )
      )
  ]
  return eval_case_result


@pytest.mark.parametrize(
    "session_input",
    [
        None,
        SessionInput(app_name="other_app", user_id="test_user"),
        SessionInput(app_name="test_app", user_id=""),
    ],
    ids=[
        "no_session_input",
        "session_input_for_another_app",
        "session_input_with_empty_user_id",
    ],
)
async def test_evaluate_reports_the_session_the_case_ran_in(
    mock_eval_sets_manager, session_input
):
  """The result carries the details of the session the eval case ran in.

  The session is found under the app name and user id it was created with,
  which can differ from `test_app`, the app name of the eval request.
  """
  agent = LlmAgent(
      name="test_agent", model=MockModel.create(responses=["hello"])
  )
  eval_case = EvalCase(
      eval_id="case1",
      conversation=[Invocation(user_content=_user_content("hi"))],
      session_input=session_input,
  )

  result = await _run_eval_case(mock_eval_sets_manager, agent, eval_case)

  assert result.session_details is not None
  assert result.session_details.id == result.session_id


async def test_evaluate_reports_the_session_of_a_failed_inference(
    mock_eval_sets_manager,
):
  """A case whose inference failed carries the session it partly ran in."""
  agent = LlmAgent(
      name="test_agent",
      model=MockModel.create(
          responses=[], error=RuntimeError("model unavailable")
      ),
  )
  eval_case = EvalCase(
      eval_id="case1",
      conversation=[Invocation(user_content=_user_content("hi"))],
  )

  result = await _run_eval_case(mock_eval_sets_manager, agent, eval_case)

  assert result.final_eval_status == EvalStatus.FAILED
  assert result.session_details is not None
  assert result.session_details.events[0].content == _user_content("hi")


_LOOKUP_CALL = genai_types.FunctionCall(name="lookup", args={"q": "refund"})


def lookup(q: str) -> str:
  """Looks up a policy."""
  return "Refunds within 30 days."


def _reply(
    *parts: genai_types.Part,
    finish_reason: genai_types.FinishReason = genai_types.FinishReason.STOP,
) -> LlmResponse:
  """Returns a model reply, read the way a Gemini response is."""
  return LlmResponse.create(
      genai_types.GenerateContentResponse(
          candidates=[
              genai_types.Candidate(
                  content=genai_types.ModelContent(list(parts))
                  if parts
                  else None,
                  finish_reason=finish_reason,
              )
          ]
      )
  )


def _agent(name: str, *replies: LlmResponse, **kwargs) -> LlmAgent:
  return LlmAgent(
      name=name,
      instruction="Answer.",
      model=MockModel.create(responses=list(replies)),
      **kwargs,
  )


def _calls_sub_agent(sub_reply: LlmResponse, root_reply: LlmResponse):
  """An agent that delegates to a sub-agent, then replies itself."""
  delegate = genai_types.Part.from_function_call(
      name="sub", args={"request": "refund"}
  )
  sub_agent = _agent("sub", sub_reply, mode="single_turn")
  return _agent("root", _reply(delegate), root_reply, sub_agents=[sub_agent])


def _transfers_next_to_a_blocked_sub_agent() -> LlmAgent:
  """An agent that calls a blocked sub-agent and hands over in one reply.

  Two parallel agents take over, and both answer.
  """
  calls = [
      genai_types.Part.from_function_call(name="sub", args={"request": "hi"}),
      genai_types.Part.from_function_call(
          name="transfer_to_agent", args={"agent_name": "team"}
      ),
  ]
  workers = [_agent(name, _ANSWER) for name in ("left", "right")]
  return _agent(
      "root",
      _reply(*calls),
      sub_agents=[
          _agent("sub", _BLOCKED, mode="single_turn"),
          ParallelAgent(name="team", sub_agents=workers),
      ],
  )


def _ends_on_a_tool_response_next_to_a_blocked_sub_agent() -> LlmAgent:
  """An agent that calls a blocked sub-agent and a tool that ends the run."""

  def show(tool_context: ToolContext) -> str:
    tool_context.actions.skip_summarization = True
    return "Refunds within 30 days."

  calls = [
      genai_types.Part.from_function_call(name="sub", args={"request": "hi"}),
      genai_types.Part.from_function_call(name="show", args={}),
  ]
  return _agent(
      "root",
      _reply(*calls),
      tools=[show],
      sub_agents=[_agent("sub", _BLOCKED, mode="single_turn")],
  )


def _answers_then_retries_a_node() -> Workflow:
  """A workflow whose last node fails once, then succeeds with no output."""
  attempts = []

  def save() -> None:
    attempts.append(1)
    if len(attempts) == 1:
      raise ConnectionError("database is down")

  agent = _agent("agent", _reply(genai_types.Part(text="Done.")))
  node = FunctionNode(
      func=save,
      name="save",
      retry_config=RetryConfig(max_attempts=2, initial_delay=0, jitter=0),
  )
  return Workflow(name="workflow", edges=[(START, agent), (agent, node)])


def _reruns_a_blocked_agent() -> Workflow:
  """A workflow that runs two agents in parallel, twice.

  The first agent is blocked, then answers. Each run of it has its own branch.
  """
  routes = iter(["again", "done"])

  def begin(ctx) -> None:
    ctx.route = "go"

  def check(ctx) -> None:
    ctx.route = next(routes)

  begin_node = FunctionNode(func=begin, name="begin")
  check_node = FunctionNode(func=check, name="check")
  first = _agent("first", _BLOCKED, _ANSWER)
  second = _agent("second", _ANSWER, _ANSWER)
  return Workflow(
      name="workflow",
      edges=[
          (START, begin_node),
          (begin_node, {"go": (first, second)}),
          (first, check_node),
          (check_node, {"again": begin_node}),
      ],
  )


def _blocks_the_prompt() -> LlmAgent:
  """An agent whose prompt is blocked, so there is no finish reason."""
  feedback = genai_types.GenerateContentResponsePromptFeedback(
      block_reason=genai_types.BlockedReason.SAFETY
  )
  response = genai_types.GenerateContentResponse(prompt_feedback=feedback)
  return _agent("root", LlmResponse.create(response))


def _runs_one_agent_in_two_parallel_branches() -> Workflow:
  """A workflow whose branches share an agent that is blocked, then answers."""
  shared = _agent("shared", _BLOCKED, _ANSWER, mode="single_turn")
  first_done = asyncio.Event()

  async def first(ctx) -> None:
    await ctx.run_node(shared, node_input="one", use_sub_branch=True)
    first_done.set()

  async def second(ctx) -> None:
    await first_done.wait()
    await ctx.run_node(shared, node_input="two", use_sub_branch=True)

  nodes = [
      FunctionNode(func=func, name=func.__name__, rerun_on_resume=True)
      for func in (first, second)
  ]
  return Workflow(name="workflow", edges=[(START, node) for node in nodes])


_ANSWER_PART = genai_types.Part(text="Refunds within 30 days.")
_IMAGE_PART = genai_types.Part.from_bytes(data=b"image", mime_type="image/png")
_ANSWER = _reply(_ANSWER_PART)
_BLOCKED = _reply(finish_reason=genai_types.FinishReason.SAFETY)
_MALFORMED = _reply(
    finish_reason=genai_types.FinishReason.MALFORMED_FUNCTION_CALL
)
_SIGNATURE_ONLY = _reply(genai_types.Part(thought_signature=b"signature"))


@pytest.mark.parametrize(
    ("replies", "plugins", "error_code"),
    [
        ([_BLOCKED], [], "SAFETY"),
        ([_MALFORMED], [], "MALFORMED_FUNCTION_CALL"),
        ([_SIGNATURE_ONLY], [], "MODEL_RETURNED_NO_CONTENT"),
        (
            [_MALFORMED, _ANSWER],
            [ReflectAndRetryModelPlugin(max_retries=1)],
            None,
        ),
    ],
    ids=[
        "blocked",
        "malformed_call",
        "signature_only",
        "plugin_retries_a_malformed_call",
    ],
)
async def test_ending_in_an_error_fails_the_tool_metrics(
    mock_eval_sets_manager, replies, plugins, error_code
):
  """The right tool call passes a turn only if no error ended the turn."""
  agent = _agent(
      "agent",
      _reply(genai_types.Part(function_call=_LOOKUP_CALL)),
      *replies,
      tools=[lookup],
  )
  eval_case = EvalCase(
      eval_id="case1",
      conversation=[
          Invocation(
              user_content=_user_content("hi"),
              intermediate_data=IntermediateData(tool_uses=[_LOOKUP_CALL]),
          )
      ],
  )
  # The plugin retries through a tool call of its own, which an exact match would
  # count as an extra call.
  trajectory_criterion = ToolTrajectoryCriterion(
      threshold=1.0, match_type="IN_ORDER"
  )

  result = await _run_eval_case(
      mock_eval_sets_manager,
      agent,
      eval_case,
      [
          EvalMetric(
              metric_name="tool_trajectory_avg_score",
              criterion=trajectory_criterion,
          ),
          EvalMetric(metric_name="tool_parameter_match", threshold=1.0),
      ],
      app=App(name="test_app", root_agent=agent, plugins=plugins),
  )

  score = 0.0 if error_code else 1.0
  status = EvalStatus.FAILED if error_code else EvalStatus.PASSED
  assert result.final_eval_status == status
  assert [m.score for m in result.overall_eval_metric_results] == [score] * 2
  [per_invocation] = result.eval_metric_result_per_invocation
  assert per_invocation.actual_invocation.error_code == error_code
  rationale = (
      f"The invocation ended in an error: {error_code}" if error_code else None
  )
  assert [m.details.rationale for m in per_invocation.eval_metric_results] == [
      rationale
  ] * 2
  # The same turn read back from its session, as when it is saved as a new eval
  # case, does not carry the error.
  [stored] = EvaluationGenerator.convert_events_to_eval_invocations(
      result.session_details.events
  )
  assert stored.error_code is None


def _cut_off(part: genai_types.Part) -> LlmResponse:
  """A reply that hit the token limit, as streaming reports it."""
  return LlmResponse(
      content=genai_types.ModelContent(part),
      error_code="MAX_TOKENS",
      finish_reason=genai_types.FinishReason.MAX_TOKENS,
  )


@pytest.mark.parametrize(
    ("make_agent", "error_code"),
    [
        (lambda: _calls_sub_agent(_BLOCKED, _ANSWER), None),
        (lambda: _calls_sub_agent(_ANSWER, _BLOCKED), "SAFETY"),
        (
            lambda: _calls_sub_agent(
                _BLOCKED,
                LlmResponse(
                    content=genai_types.ModelContent(
                        genai_types.Part(text="Hmm.", thought=True)
                    )
                ),
            ),
            "SAFETY",
        ),
        (_transfers_next_to_a_blocked_sub_agent, None),
        (_ends_on_a_tool_response_next_to_a_blocked_sub_agent, None),
        (_answers_then_retries_a_node, None),
        (_reruns_a_blocked_agent, None),
        (_runs_one_agent_in_two_parallel_branches, "SAFETY"),
        (_blocks_the_prompt, "SAFETY"),
        (
            lambda: _agent(
                "root",
                _BLOCKED,
                after_agent_callback=lambda callback_context: (
                    genai_types.ModelContent(
                        genai_types.Part(text="Hmm.", thought=True)
                    )
                ),
            ),
            "SAFETY",
        ),
        (lambda: _agent("root", _cut_off(_ANSWER_PART)), None),
        (lambda: _agent("root", _cut_off(_IMAGE_PART)), None),
    ],
    ids=[
        "parent_answers_after_sub_agent_is_blocked",
        "parent_is_blocked_after_sub_agent_answers",
        "parent_only_thinks_after_sub_agent_is_blocked",
        "parent_transfers_next_to_a_blocked_sub_agent",
        "run_ends_on_a_tool_response",
        "node_succeeds_on_retry",
        "workflow_reruns_the_blocked_agent",
        "parallel_branch_answers",
        "prompt_is_blocked",
        "callback_adds_only_a_thought",
        "cut_off_text",
        "cut_off_image",
    ],
)
async def test_only_an_unrecovered_error_fails_the_tool_trajectory_metric(
    mock_eval_sets_manager, make_agent, error_code
):
  """A run that recovered from an error is scored on its tool calls."""
  eval_case = EvalCase(
      eval_id="case1",
      conversation=[Invocation(user_content=_user_content("hi"))],
  )
  # No tool call is expected and extra ones are allowed, so only an error can
  # lower the score.
  metric = EvalMetric(
      metric_name="tool_trajectory_avg_score",
      criterion=ToolTrajectoryCriterion(threshold=1.0, match_type="ANY_ORDER"),
  )

  result = await _run_eval_case(
      mock_eval_sets_manager, make_agent(), eval_case, [metric]
  )

  [per_invocation] = result.eval_metric_result_per_invocation
  assert per_invocation.actual_invocation.error_code == error_code
  assert result.overall_eval_metric_results[0].score == (
      0.0 if error_code else 1.0
  )


def test_default_user_simulator_provider_is_not_shared_between_services(
    dummy_agent, mock_eval_sets_manager
):
  service = LocalEvalService(
      root_agent=dummy_agent,
      eval_sets_manager=mock_eval_sets_manager,
  )
  other_service = LocalEvalService(
      root_agent=dummy_agent,
      eval_sets_manager=mock_eval_sets_manager,
  )

  assert (
      service._user_simulator_provider
      is not other_service._user_simulator_provider
  )


@pytest.mark.asyncio
@pytest.mark.parametrize("parallelism", [0, -1])
async def test_perform_inference_rejects_non_positive_parallelism(
    eval_service, mock_eval_sets_manager, parallelism
):
  """A parallelism of 0 would hang the run, so reject it before it can.

  `asyncio.Semaphore(0)` never admits an `acquire()`, so every inference task
  would wait forever, with no output and no error to point at the cause.
  """
  mock_eval_sets_manager.get_eval_set.return_value = EvalSet(
      eval_set_id="test_eval_set",
      eval_cases=[
          EvalCase(eval_id="case1", conversation=[], session_input=None)
      ],
  )
  inference_request = InferenceRequest(
      app_name="test_app",
      eval_set_id="test_eval_set",
      inference_config=InferenceConfig(parallelism=parallelism),
  )

  with pytest.raises(ValueError, match="`parallelism` must be at least 1"):
    async for _ in eval_service.perform_inference(inference_request):
      pass


@pytest.mark.asyncio
@pytest.mark.parametrize("parallelism", [0, -1])
async def test_evaluate_rejects_non_positive_parallelism(
    eval_service, parallelism
):
  """`evaluate` builds the same semaphore and would hang the same way."""
  evaluate_request = EvaluateRequest(
      inference_results=[],
      evaluate_config=EvaluateConfig(eval_metrics=[], parallelism=parallelism),
  )

  with pytest.raises(ValueError, match="`parallelism` must be at least 1"):
    async for _ in eval_service.evaluate(evaluate_request):
      pass


# Vertex AI Agent Engine Sessions only accept custom session IDs that match
# `[a-z0-9-]`, with a letter or digit as the first and last character.
_AGENT_ENGINE_SESSION_ID_PATTERN = re.compile(r"[a-z0-9][a-z0-9-]*[a-z0-9]")


def test_eval_session_id_matches_agent_engine_constraints():
  """Generated eval session IDs match Vertex AI Agent Engine constraints."""
  session_id = _get_session_id()
  assert _AGENT_ENGINE_SESSION_ID_PATTERN.fullmatch(session_id), (
      f"Generated eval session id {session_id!r} must match"
      f" {_AGENT_ENGINE_SESSION_ID_PATTERN.pattern}."
  )
  assert len(session_id) <= 63
  assert session_id.startswith("adk-eval-session-")


@pytest_asyncio.fixture
async def native_stdio_toolset(tmp_path):
  calls = tmp_path / "calls.txt"
  ready = tmp_path / "ready.txt"
  exited = tmp_path / "exited.txt"
  server = tmp_path / "server.py"
  # A finite wire peer avoids a test-only dependency on one SDK's server API.
  server.write_text(
      textwrap.dedent("""\
      import json
      from pathlib import Path
      import sys

      tool_error = False
      Path(@@READY@@).write_text('ready\\n')
      for line in sys.stdin:
          request = json.loads(line)
          assert request['jsonrpc'] == '2.0'
          if 'id' not in request:
              continue
          request_id = request['id']
          method = request['method']
          params = request.get('params', {})
          if method == 'initialize':
              result = {
                  'protocolVersion': params['protocolVersion'],
                  'capabilities': {'tools': {'listChanged': False}},
                  'serverInfo': {
                      'name': 'finite-evaluation-test',
                      'version': '1',
                  },
              }
          elif method == 'ping':
              result = {}
          elif method == 'tools/list':
              result = {'tools': [{
                  'name': 'probe',
                  'description': 'Return one recorded finite probe.',
                  'inputSchema': {
                      'type': 'object',
                      'properties': {'value': {'type': 'string'}},
                      'required': ['value'],
                  },
              }]}
          elif method == 'tools/call':
              assert params['name'] == 'probe'
              value = params['arguments']['value']
              assert isinstance(value, str)
              with Path(@@CALLS@@).open('a') as output:
                  output.write(value + '\\n')
              result = {
                  'content': [
                      {'type': 'text', 'text': 'native-result:' + value}
                  ],
                  'isError': tool_error,
              }
          else:
              print(
                  json.dumps({
                      'jsonrpc': '2.0',
                      'id': request_id,
                      'error': {
                          'code': -32601,
                          'message': 'Method not found: ' + method,
                      },
                  }),
                  flush=True,
              )
              continue
          print(json.dumps({
              'jsonrpc': '2.0', 'id': request_id, 'result': result,
          }), flush=True)
      Path(@@EXITED@@).write_text('exited\\n')
      """)
      .replace("@@READY@@", repr(str(ready)))
      .replace("@@CALLS@@", repr(str(calls)))
      .replace("@@EXITED@@", repr(str(exited)))
  )
  toolset = McpToolset(
      connection_params=StdioConnectionParams(
          server_params=StdioServerParameters(
              command=sys.executable, args=[str(server)]
          ),
          timeout=5,
      ),
      tool_filter=["probe"],
  )
  real_close = toolset.close
  try:
    yield toolset, calls, ready, exited, server
  finally:
    # Test failures must not leave the fixture's real subprocess running.
    await real_close()


async def _run_native_eval(mocker, model, toolset):
  agent = LlmAgent(name="native_mcp_agent", model=model, tools=[toolset])
  case = EvalCase(
      eval_id="native_mcp_case",
      conversation=[
          Invocation(
              user_content=genai_types.Content(
                  parts=[genai_types.Part(text="Run the probe.")]
              )
          )
      ],
  )
  manager = mocker.create_autospec(EvalSetsManager)
  manager.get_eval_case.return_value = case
  manager.get_eval_set.return_value = EvalSet(
      eval_set_id="native_mcp_set", eval_cases=[case]
  )
  service = LocalEvalService(root_agent=agent, eval_sets_manager=manager)
  request = InferenceRequest(
      app_name="native_mcp_app",
      eval_set_id="native_mcp_set",
      inference_config=InferenceConfig(parallelism=1),
  )
  return [result async for result in service.perform_inference(request)]


@pytest.mark.asyncio
async def test_native_stdio_eval_calls_tool_and_closes(
    mocker, native_stdio_toolset, caplog
):
  """Evaluation runs an MCP stdio tool and closes the server cleanly."""
  toolset, calls, ready, exited, _ = native_stdio_toolset
  close = mocker.spy(toolset, "close")
  model = MockModel.create(
      responses=[
          genai_types.Part.from_function_call(
              name="probe", args={"value": "checked"}
          ),
          genai_types.Part(text="Probe complete."),
      ]
  )

  results = await _run_native_eval(mocker, model, toolset)

  assert len(results) == 1
  result = results[0]
  assert (
      result.status == InferenceStatus.SUCCESS
  ), f"MCP inference failed: {result.error_message}"
  assert result.error_message is None
  assert result.inferences is not None and len(result.inferences) == 1
  assert ready.is_file()
  assert ready.read_text() == "ready\n"
  assert calls.is_file()
  assert calls.read_text().splitlines() == ["checked"]
  assert exited.is_file()
  assert exited.read_text() == "exited\n"
  invocation = result.inferences[0]
  assert invocation.final_response is not None
  assert invocation.final_response.parts is not None
  assert invocation.final_response.parts[0].text == "Probe complete."
  responses = [
      part.function_response
      for content in model.requests[-1].contents
      if content.parts is not None
      for part in content.parts
      if part.function_response is not None
  ]
  assert len(responses) == 1 and responses[0].name == "probe"
  assert responses[0].response is not None
  assert responses[0].response["isError"] is False
  assert responses[0].response["content"][0]["text"] == "native-result:checked"
  close.assert_awaited_once_with()
  assert not [
      record.getMessage()
      for record in caplog.records
      if (
          record.name.startswith(mcp_toolset.logger.name.rsplit(".", 1)[0])
          or record.name == runners.logger.name
          or record.name.startswith("mcp.client.stdio")
      )
      and record.levelno >= logging.WARNING
  ]


@pytest.mark.asyncio
async def test_toolset_load_failure_logs_error_and_inference_succeeds(
    mocker, native_stdio_toolset, caplog
):
  """A failing MCP toolset logs an error and inference still succeeds."""
  toolset, calls, ready, exited, server = native_stdio_toolset
  server.write_text("raise RuntimeError('unexpected setup failure')\n")
  close = mocker.spy(toolset, "close")
  model = MockModel.create(responses=["A response without the MCP tool."])

  results = await _run_native_eval(mocker, model, toolset)

  assert len(results) == 1
  assert results[0].status == InferenceStatus.SUCCESS
  assert results[0].error_message is None
  assert model.requests
  assert not ready.exists() and not calls.exists() and not exited.exists()
  assert any(
      "will run without the tools from toolset McpToolset"
      in record.getMessage()
      and record.levelno == logging.ERROR
      for record in caplog.records
  )
  close.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_mcp_tool_error_reaches_model_with_is_error(
    mocker, native_stdio_toolset
):
  """An MCP tool response with isError=True is forwarded to the model."""
  toolset, calls, ready, exited, server = native_stdio_toolset
  server.write_text(
      server.read_text().replace("tool_error = False", "tool_error = True")
  )
  close = mocker.spy(toolset, "close")
  model = MockModel.create(
      responses=[
          genai_types.Part.from_function_call(
              name="probe", args={"value": "checked"}
          ),
          genai_types.Part(text="Probe complete."),
      ]
  )

  results = await _run_native_eval(mocker, model, toolset)

  assert len(results) == 1
  assert results[0].status == InferenceStatus.SUCCESS
  assert ready.read_text() == "ready\n"
  assert calls.read_text().splitlines() == ["checked"]
  assert exited.read_text() == "exited\n"
  responses = [
      part.function_response
      for content in model.requests[-1].contents
      if content.parts is not None
      for part in content.parts
      if part.function_response is not None
  ]
  assert len(responses) == 1 and responses[0].name == "probe"
  response = responses[0]
  assert response.response is not None
  assert response.response["isError"] is True
  assert response.response["content"][0]["text"] == "native-result:checked"
  close.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_model_error_returns_failure_status(mocker, native_stdio_toolset):
  """A model error returns FAILURE status and closes the MCP toolset."""
  toolset, _, ready, exited, _ = native_stdio_toolset
  close = mocker.spy(toolset, "close")
  model = MockModel.create(
      responses=[], error=RuntimeError("unexpected model failure")
  )

  results = await _run_native_eval(mocker, model, toolset)

  assert ready.read_text() == "ready\n"
  assert exited.read_text() == "exited\n"
  assert len(results) == 1
  assert results[0].status == InferenceStatus.FAILURE
  assert results[0].inferences is None
  assert results[0].error_message == "unexpected model failure"
  close.assert_awaited_once_with()


@pytest.mark.asyncio
async def test_toolset_close_error_is_logged(
    mocker, native_stdio_toolset, caplog
):
  """A toolset close error during evaluation is logged as an error."""
  toolset, calls, _, _, _ = native_stdio_toolset
  model = MockModel.create(
      responses=[
          genai_types.Part.from_function_call(
              name="probe", args={"value": "checked"}
          ),
          genai_types.Part(text="Probe complete."),
      ]
  )
  close = mocker.patch.object(
      toolset,
      "close",
      side_effect=RuntimeError("unexpected cleanup failure"),
  )

  results = await _run_native_eval(mocker, model, toolset)

  assert len(results) == 1
  assert results[0].status == InferenceStatus.SUCCESS
  assert calls.read_text().splitlines() == ["checked"]
  close.assert_awaited_once_with()
  assert any(
      record.name == runners.logger.name
      and record.levelno == logging.ERROR
      and "unexpected cleanup failure" in record.getMessage()
      for record in caplog.records
  )


@pytest.mark.asyncio
async def test_evaluate_persists_multi_run_case_summaries_when_case_has_multiple_runs(
    eval_service, mock_eval_set_results_manager, mocker
):
  """`evaluate` saves aggregated `MultiRunCaseSummary` entries for repeated runs.

  Setup: two inference results for the same eval case (`repetition_index` 0 and
    1), one passing at 1.0 and one failing at 0.6 against a 0.8 threshold.
  Assert: `save_eval_set_result` receives `multi_run_case_summaries` with a
    single summary whose `num_runs=2`, `passed_runs=1`, `failed_runs=1`, and
    `pass_rate=0.5`.
  """
  eval_metric = EvalMetric(metric_name="response_match_score", threshold=0.8)
  inf_0 = InferenceResult(
      app_name="test_app",
      eval_set_id="set1",
      eval_case_id="case1",
      session_id="s0",
      status=InferenceStatus.SUCCESS,
      repetition_index=0,
  )
  inf_1 = InferenceResult(
      app_name="test_app",
      eval_set_id="set1",
      eval_case_id="case1",
      session_id="s1",
      status=InferenceStatus.SUCCESS,
      repetition_index=1,
  )

  def _make_case_result(inf: InferenceResult, score: float) -> EvalCaseResult:
    status = EvalStatus.PASSED if score >= 0.8 else EvalStatus.FAILED
    metric_res = EvalMetricResult(
        metric_name="response_match_score",
        threshold=0.8,
        score=score,
        eval_status=status,
    )
    return EvalCaseResult(
        eval_set_id="set1",
        eval_id="case1",
        final_eval_status=status,
        overall_eval_metric_results=[metric_res],
        eval_metric_result_per_invocation=[],
        session_id=inf.session_id or "",
        repetition_index=inf.repetition_index,
    )

  mocker.patch.object(
      eval_service,
      "_evaluate_single_inference_result",
      side_effect=[
          (inf_0, _make_case_result(inf_0, 1.0)),
          (inf_1, _make_case_result(inf_1, 0.6)),
      ],
  )

  request = EvaluateRequest(
      inference_results=[inf_0, inf_1],
      evaluate_config=EvaluateConfig(
          eval_metrics=[eval_metric],
          multi_run_config=MultiRunConfig(num_runs=2),
      ),
  )
  _ = [res async for res in eval_service.evaluate(request)]

  mock_eval_set_results_manager.save_eval_set_result.assert_called_once()
  call_kwargs = (
      mock_eval_set_results_manager.save_eval_set_result.call_args.kwargs
  )
  summaries = call_kwargs["multi_run_case_summaries"]
  assert len(summaries) == 1
  assert (
      summaries[0].eval_id,
      summaries[0].num_runs,
      summaries[0].passed_runs,
      summaries[0].failed_runs,
      summaries[0].pass_rate,
      summaries[0].final_eval_status,
  ) == ("case1", 2, 1, 1, 0.5, EvalStatus.PASSED)


class _RecordingResultsManager(EvalSetResultsManager):

  def __init__(self):
    self.saved = []

  def get_eval_set_result(self, app_name, eval_set_result_id):
    raise NotImplementedError()

  def list_eval_set_results(self, app_name):
    return []


class _ThreeArgumentResultsManager(_RecordingResultsManager):

  def save_eval_set_result(self, app_name, eval_set_id, eval_case_results):
    self.saved.append((app_name, eval_set_id, eval_case_results, None))


class _KwargsResultsManager(_RecordingResultsManager):

  def save_eval_set_result(
      self, app_name, eval_set_id, eval_case_results, **kwargs
  ):
    self.saved.append((
        app_name,
        eval_set_id,
        eval_case_results,
        kwargs.get("multi_run_case_summaries"),
    ))


class _VarPositionalResultsManager(_RecordingResultsManager):

  def save_eval_set_result(
      self, app_name, eval_set_id, eval_case_results, *multi_run_case_summaries
  ):
    self.saved.append((app_name, eval_set_id, eval_case_results, None))


@pytest.mark.parametrize(
    "multi_run_config",
    [None, MultiRunConfig(num_runs=2)],
    ids=["no_config", "config"],
)
@pytest.mark.parametrize(
    "results_manager_class, receives_summaries",
    [
        (_ThreeArgumentResultsManager, False),
        (_KwargsResultsManager, True),
        (_VarPositionalResultsManager, False),
    ],
    ids=["three_arguments", "kwargs", "var_positional"],
)
@pytest.mark.asyncio
async def test_evaluate_passes_multi_run_case_summaries_only_if_accepted(
    dummy_agent,
    mock_eval_sets_manager,
    mocker,
    multi_run_config,
    results_manager_class,
    receives_summaries,
):
  results_manager = results_manager_class()
  eval_service = LocalEvalService(
      root_agent=dummy_agent,
      eval_sets_manager=mock_eval_sets_manager,
      eval_set_results_manager=results_manager,
  )
  inference_results = [
      InferenceResult(
          app_name="test_app",
          eval_set_id="set1",
          eval_case_id="case1",
          session_id=f"s{run}",
          status=InferenceStatus.SUCCESS,
          repetition_index=run,
      )
      for run in range(2)
  ]
  case_results = [
      EvalCaseResult(
          eval_set_id="set1",
          eval_id="case1",
          final_eval_status=EvalStatus.PASSED,
          overall_eval_metric_results=[],
          eval_metric_result_per_invocation=[],
          session_id=inference_result.session_id,
          repetition_index=inference_result.repetition_index,
      )
      for inference_result in inference_results
  ]
  mocker.patch.object(
      eval_service,
      "_evaluate_single_inference_result",
      side_effect=list(zip(inference_results, case_results)),
  )

  request = EvaluateRequest(
      inference_results=inference_results,
      evaluate_config=EvaluateConfig(
          eval_metrics=[], multi_run_config=multi_run_config
      ),
  )
  _ = [res async for res in eval_service.evaluate(request)]

  assert len(results_manager.saved) == 1
  app_name, eval_set_id, saved_cases, summaries = results_manager.saved[0]
  assert (app_name, eval_set_id) == ("test_app", "set1")
  assert sorted(c.repetition_index for c in saved_cases) == [0, 1]
  if receives_summaries:
    assert [(s.eval_id, s.num_runs) for s in summaries] == [("case1", 2)]
  else:
    assert summaries is None


def test_accepts_multi_run_case_summaries_if_signature_is_unreadable(mocker):
  mocker.patch.object(
      local_eval_service.inspect, "signature", side_effect=ValueError
  )

  assert local_eval_service._accepts_multi_run_case_summaries(
      _ThreeArgumentResultsManager()
  )


async def test_evaluate_forwards_rationale_and_metadata(
    dummy_agent, mock_eval_sets_manager
):
  """LocalEvalService copies per-invocation rationale and metadata."""
  metadata = {
      "sentences": [{
          "sentence": "Lyon is the capital.",
          "label": "contradictory",
          "rationale": "Paris is the capital.",
          "score": 0.0,
      }]
  }

  class _DetailedEvaluator(FakeEvaluator):

    @override
    def evaluate_invocations(
        self,
        actual_invocations: list[Invocation],
        expected_invocations: list[Invocation] | None = None,
        conversation_scenario: ConversationScenario | None = None,
    ) -> EvaluationResult:
      return EvaluationResult(
          overall_score=0.0,
          overall_eval_status=EvalStatus.FAILED,
          per_invocation_results=[
              PerInvocationResult(
                  actual_invocation=actual_invocations[0],
                  expected_invocation=(
                      expected_invocations[0] if expected_invocations else None
                  ),
                  score=0.0,
                  eval_status=EvalStatus.FAILED,
                  rationale="Wrong city.",
                  metadata=metadata,
              )
          ],
      )

  registry = metric_evaluator_registry.MetricEvaluatorRegistry()
  registry.register_evaluator(
      metric_info=FakeEvaluator.get_metric_info(),
      evaluator=_DetailedEvaluator,
  )
  service = LocalEvalService(
      root_agent=dummy_agent,
      eval_sets_manager=mock_eval_sets_manager,
      metric_evaluator_registry=registry,
  )
  invocation = Invocation(
      user_content=genai_types.Content(parts=[genai_types.Part(text="hello")]),
  )
  mock_eval_sets_manager.get_eval_case.return_value = EvalCase(
      eval_id="case_0", conversation=[invocation.model_copy(deep=True)]
  )
  evaluate_request = EvaluateRequest(
      inference_results=[
          InferenceResult(
              app_name="test_app",
              eval_set_id="test_eval_set",
              eval_case_id="case_0",
              inferences=[invocation.model_copy(deep=True)],
              session_id="session_0",
          )
      ],
      evaluate_config=EvaluateConfig(
          eval_metrics=[EvalMetric(metric_name="fake_metric", threshold=0.5)]
      ),
  )

  results = [result async for result in service.evaluate(evaluate_request)]

  details = (
      results[0]
      .eval_metric_result_per_invocation[0]
      .eval_metric_results[0]
      .details
  )
  assert details.rationale == "Wrong city."
  assert details.metadata == metadata


class _TimedStreamingLlm(BaseLlm):
  model: str = "fake-streaming-model"
  schedules: list = Field(default_factory=lambda: [(0.04, 0.06)])
  seen_stream_flags: list[bool] = Field(default_factory=list)
  call_index: int = 0

  @classmethod
  def supported_models(cls) -> list[str]:
    return ["fake-streaming-model"]

  async def generate_content_async(self, llm_request, stream: bool = False):
    del llm_request
    idx = min(self.call_index, len(self.schedules) - 1)
    delay1, delay2 = self.schedules[idx]
    self.call_index += 1
    self.seen_stream_flags.append(stream)
    if not stream:
      await asyncio.sleep(delay1)
      yield LlmResponse(
          content=_model_content("Hello world."), model_version=self.model
      )
      return
    for delay, text in ((delay1, "Hello "), (delay2, "world.")):
      await asyncio.sleep(delay)
      yield LlmResponse(
          content=_model_content(text), partial=True, model_version=self.model
      )
    yield LlmResponse(
        content=_model_content("Hello world."),
        partial=False,
        finish_reason=genai_types.FinishReason.STOP,
        model_version=self.model,
    )


def _metric_names(items):
  return [item.metric_name for item in items]


def _metrics_by_name(items):
  return {item.metric_name: item for item in items}


def _make_ttft_svc(model: BaseLlm, results_mgr=None):
  agent = LlmAgent(name="ttft_agent", model=model)
  case = EvalCase(
      eval_id="case1", conversation=[_inv("Hi", response_text="Hello world.")]
  )
  sets_mgr = InMemoryEvalSetsManager()
  sets_mgr.create_eval_set("test_app", "test_eval_set")
  sets_mgr.add_eval_case("test_app", "test_eval_set", case)
  svc = LocalEvalService(
      root_agent=agent,
      eval_sets_manager=sets_mgr,
      eval_set_results_manager=results_mgr,
  )
  return svc, agent, case


async def _run_inf(svc: LocalEvalService, cfg: InferenceConfig, case_ids=None):
  req = InferenceRequest(
      app_name="test_app",
      eval_set_id="test_eval_set",
      eval_case_ids=case_ids,
      inference_config=cfg,
  )
  return [res async for res in svc.perform_inference(req)]


async def test_sse_concurrent_alternating_and_legacy_subclass_compat():
  """Forwards SSE kwarg concurrently/repeatedly and preserves 8-arg subclasses."""
  llm = _TimedStreamingLlm(schedules=[(0.02, 0.02)])
  svc, agent, _ = _make_ttft_svc(llm)
  (sse_res,), (plain_res,) = await asyncio.gather(
      _run_inf(svc, InferenceConfig(enable_sse_streaming=True)),
      _run_inf(svc, InferenceConfig(enable_sse_streaming=False)),
  )
  sse_ttft = sse_res.inferences[0].time_to_first_response_token
  assert sorted(llm.seen_stream_flags) == [False, True]
  assert sse_res.status == plain_res.status == InferenceStatus.SUCCESS
  assert sse_ttft is not None and sse_ttft > 0.0
  assert plain_res.inferences[0].time_to_first_response_token is None

  llm.seen_stream_flags.clear()
  for flag in (True, False, True):
    (res,) = await _run_inf(svc, InferenceConfig(enable_sse_streaming=flag))
    ttft = res.inferences[0].time_to_first_response_token
    assert res.status == InferenceStatus.SUCCESS
    assert (ttft is not None and ttft > 0.0) if flag else ttft is None
  assert llm.seen_stream_flags == [True, False, True]

  called = []

  class _LegacySub(LocalEvalService):

    async def _perform_inference_single_eval_item(
        self,
        app_name,
        eval_set_id,
        eval_case,
        root_agent,
        use_live,
        live_timeout_seconds,
        *,
        repetition_index=0,
        artifact_source_session_id=None,
    ):
      called.append(eval_case.eval_id)
      return await super()._perform_inference_single_eval_item(
          app_name,
          eval_set_id,
          eval_case,
          root_agent,
          use_live,
          live_timeout_seconds,
          repetition_index=repetition_index,
          artifact_source_session_id=artifact_source_session_id,
      )

  sub = _LegacySub(root_agent=agent, eval_sets_manager=svc._eval_sets_manager)
  llm.seen_stream_flags.clear()
  (sub_plain,) = await _run_inf(
      sub, InferenceConfig(enable_sse_streaming=False)
  )
  assert called == ["case1"]
  assert sub_plain.status == InferenceStatus.SUCCESS
  assert sub_plain.inferences[0].time_to_first_response_token is None
  assert llm.seen_stream_flags == [False]
  with pytest.raises(TypeError, match="enable_sse_streaming"):
    await _run_inf(sub, InferenceConfig(enable_sse_streaming=True))


async def test_sse_e2e_ttft_and_multi_run_aggregation():
  """Runs SSE inference end-to-end, aggregates TTFT, and avoids duplicates."""
  info = EvalStatus.INFORMATIONAL
  llm = _TimedStreamingLlm(schedules=[(0.04, 0.06), (0.08, 0.06)])
  mgr = _KwargsResultsManager()
  svc, _, _ = _make_ttft_svc(llm, mgr)
  eval_cfg = EvalConfig(
      criteria={"response_match_score": 0.8},
      enable_sse_streaming=True,
      multi_run_config=MultiRunConfig(num_runs=2),
  )
  inf_cfg = InferenceConfig(
      enable_sse_streaming=True, num_runs=2, parallelism=1
  )
  infs = await _run_inf(svc, inf_cfg)
  ev_cfg = EvaluateConfig(
      eval_metrics=get_eval_metrics_from_config(eval_cfg),
      multi_run_config=eval_cfg.multi_run_config,
      parallelism=1,
  )
  req = EvaluateRequest(inference_results=infs, evaluate_config=ev_cfg)
  cases = [res async for res in svc.evaluate(req)]
  assert llm.seen_stream_flags == [True, True]
  assert {res.repetition_index for res in infs} == {0, 1}
  assert all(res.status == InferenceStatus.SUCCESS for res in infs)

  ttft_key = PrebuiltMetrics.TIME_TO_FIRST_RESPONSE_TOKEN_V1.value
  dur_key = PrebuiltMetrics.INVOCATION_DURATION_V1.value
  ttfts, durs = [], []
  for case_res in cases:
    assert case_res.final_eval_status == EvalStatus.PASSED
    all_overall = case_res.overall_eval_metric_results
    assert _metric_names(all_overall).count(ttft_key) == 1
    overall = _metrics_by_name(all_overall)
    ttft_res, dur_res = overall[ttft_key], overall[dur_key]
    assert (ttft_res.eval_status, ttft_res.threshold) == (info, None)
    assert 0.0 < ttft_res.score < dur_res.score
    (per_inv,) = case_res.eval_metric_result_per_invocation
    assert _metric_names(per_inv.eval_metric_results).count(ttft_key) == 1
    inv_ttft = _metrics_by_name(per_inv.eval_metric_results)[ttft_key]
    assert inv_ttft.eval_status == info
    assert inv_ttft.score == ttft_res.score
    assert (
        ttft_res.score == per_inv.actual_invocation.time_to_first_response_token
    )
    ttfts.append(ttft_res.score)
    durs.append(dur_res.score)

  _, _, _, (summary,) = mgr.saved[0]
  assert (summary.eval_id, summary.num_runs) == ("case1", 2)
  assert (summary.passed_runs, summary.failed_runs) == (2, 0)
  assert summary.final_eval_status == EvalStatus.PASSED
  agg = _metrics_by_name(summary.overall_eval_metric_results)[ttft_key]
  mean_ttft = statistics.mean(ttfts)
  assert (agg.eval_status, agg.threshold) == (info, None)
  assert agg.score == pytest.approx(mean_ttft)
  assert 0.0 < agg.score < statistics.mean(durs)
  method = summary.metric_methods[ttft_key]
  assert (method.status, method.threshold) == (info, None)
  assert method.value == pytest.approx(mean_ttft)


async def test_default_and_explicit_metrics_omit_ttft():
  """Omits TTFT on default runs and when omitted from explicit metrics."""
  llm = _TimedStreamingLlm(schedules=[(0.02, 0.0)])
  svc, _, _ = _make_ttft_svc(llm)
  infs = await _run_inf(svc, InferenceConfig())
  metrics = get_eval_metrics_from_config(
      EvalConfig(criteria={"response_match_score": 0.8})
  )
  expected_names = [m.metric_name for m in metrics]
  (case_res,) = await _run_evaluate(svc, infs, eval_metrics=metrics)
  ttft_key = PrebuiltMetrics.TIME_TO_FIRST_RESPONSE_TOKEN_V1.value
  assert llm.seen_stream_flags == [False]
  assert infs[0].inferences[0].time_to_first_response_token is None
  assert case_res.final_eval_status == EvalStatus.PASSED
  assert ttft_key not in _metric_names(case_res.overall_eval_metric_results)
  first_inv = case_res.eval_metric_result_per_invocation[0]
  assert ttft_key not in _metric_names(first_inv.eval_metric_results)

  base_inv = infs[0].inferences[0]
  inv_ttft = base_inv.model_copy(update={"time_to_first_response_token": 0.123})
  inf_ttft = infs[0].model_copy(update={"inferences": [inv_ttft]})
  (scored,) = await _run_evaluate(svc, [inf_ttft], eval_metrics=metrics)
  assert [m.metric_name for m in metrics] == expected_names
  assert _metric_names(scored.overall_eval_metric_results) == expected_names
  scored_inv = scored.eval_metric_result_per_invocation[0]
  assert ttft_key not in _metric_names(scored_inv.eval_metric_results)


async def test_sse_validation_and_eager_rejection():
  """Rejects non-bool, live-combined, and non-progressive SSE configs early."""
  assert InferenceConfig().enable_sse_streaming is False
  assert InferenceConfig(enable_sse_streaming=True).enable_sse_streaming is True
  assert InferenceConfig(use_live=True).enable_sse_streaming is False
  with pytest.raises(ValidationError, match="use_live=True"):
    InferenceConfig(use_live=True, enable_sse_streaming=True)
  for bad_val in (1, 0, "true", "yes", None):
    with pytest.raises(ValidationError):
      InferenceConfig.model_validate({"enable_sse_streaming": bad_val})

  model = MockModel.create(responses=["unused"])
  svc, agent, case = _make_ttft_svc(model)
  cases = (
      (True, True, False, "use_live=True"),
      (False, "sse", False, "Unsupported enable_sse_streaming"),
      (False, 1, False, "Unsupported enable_sse_streaming"),
      (False, 0, False, "Unsupported enable_sse_streaming"),
      (False, None, False, "Unsupported enable_sse_streaming"),
      (False, True, True, "PROGRESSIVE_SSE_STREAMING"),
  )
  for live, sse, no_prog, match in cases:
    flag_ctx = (
        temporary_feature_override(FeatureName.PROGRESSIVE_SSE_STREAMING, False)
        if no_prog
        else contextlib.nullcontext()
    )
    with flag_ctx, pytest.raises(ValueError, match=match):
      args = ("test_app", "test_eval_set", case, agent, live, 300)
      await svc._perform_inference_single_eval_item(
          *args, enable_sse_streaming=sse  # type: ignore[arg-type]
      )
    assert model.requests == []

  mutated = InferenceConfig(use_live=True)
  mutated.enable_sse_streaming = True
  with pytest.raises(ValueError, match="use_live=True"):
    await _run_inf(svc, mutated)
  sse_cfg = InferenceConfig(enable_sse_streaming=True, num_runs=2)
  with temporary_feature_override(FeatureName.PROGRESSIVE_SSE_STREAMING, False):
    for case_ids in (None, ["nonexistent"]):
      with pytest.raises(ValueError, match="PROGRESSIVE_SSE_STREAMING"):
        await _run_inf(svc, sse_cfg, case_ids)
  assert model.requests == []
