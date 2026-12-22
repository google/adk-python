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

"""Tests for AgentEvaluator."""

from __future__ import annotations

import builtins
import json
import os
from pathlib import Path
import sys
import textwrap
from types import ModuleType
from types import SimpleNamespace
from unittest.mock import AsyncMock

from google.adk.agents.base_agent import BaseAgent
from google.adk.apps.app import App
from google.adk.artifacts.in_memory_artifact_service import InMemoryArtifactService
from google.adk.evaluation import agent_evaluator as agent_evaluator_module
from google.adk.evaluation.agent_evaluator import _EvalMetricResultWithInvocation
from google.adk.evaluation.agent_evaluator import AgentEvaluator
from google.adk.evaluation.agent_evaluator import load_json
from google.adk.evaluation.base_eval_service import InferenceResult
from google.adk.evaluation.eval_case import EvalCase
from google.adk.evaluation.eval_case import Invocation
from google.adk.evaluation.eval_case import SessionInput
from google.adk.evaluation.eval_config import EvalConfig
from google.adk.evaluation.eval_config import LiveModelConfig
from google.adk.evaluation.eval_metrics import EvalMetric
from google.adk.evaluation.eval_metrics import EvalMetricResult
from google.adk.evaluation.eval_metrics import EvalMetricResultPerInvocation
from google.adk.evaluation.eval_metrics import MetricInfo
from google.adk.evaluation.eval_metrics import MetricValueInfo
from google.adk.evaluation.eval_result import EvalCaseResult
from google.adk.evaluation.eval_set import EvalSet
from google.adk.evaluation.eval_set_results_manager import EvalSetResultsManager
from google.adk.evaluation.evaluator import EvalStatus
from google.adk.evaluation.metric_evaluator_registry import DEFAULT_METRIC_EVALUATOR_REGISTRY
from google.adk.evaluation.simulation.user_simulator_provider import UserSimulatorProvider
from google.adk.evaluation.trajectory_evaluator import TrajectoryEvaluator
from google.adk.events.event import Event
from google.adk.workflow import Workflow
from google.genai import types as genai_types
import pandas as pd
import pytest
import tabulate

_NON_ASCII_TEXT = "😀 你好 café"
_real_open = builtins.open


def _make_eval_set() -> EvalSet:
  return EvalSet(
      eval_set_id="test_eval_set",
      eval_cases=[EvalCase(eval_id="case1", conversation=[])],
  )


async def _empty_async_gen(*args, **kwargs):
  """An async generator that yields nothing (mocks perform_inference/evaluate)."""
  return
  yield  # pragma: no cover - makes this a generator.


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "live_model_config, expected_use_live",
    [
        (LiveModelConfig(timeout_seconds=600), True),
        (None, False),
    ],
)
async def test_get_eval_results_by_eval_id_threads_live_model_config(
    live_model_config, expected_use_live, mocker
):
  """`live_model_config` is forwarded to the InferenceRequest's InferenceConfig."""
  mock_service = mocker.MagicMock()
  mock_service.perform_inference = mocker.MagicMock(
      side_effect=_empty_async_gen
  )
  mock_service.evaluate = mocker.MagicMock(side_effect=_empty_async_gen)
  mocker.patch(
      "google.adk.evaluation.local_eval_service.LocalEvalService",
      return_value=mock_service,
  )

  await AgentEvaluator._get_eval_results_by_eval_id(
      agent_for_eval=mocker.MagicMock(),
      eval_set=_make_eval_set(),
      eval_metrics=[],
      num_runs=1,
      user_simulator_provider=UserSimulatorProvider(),
      app_name="test_app",
      live_model_config=live_model_config,
  )

  # A single inference request should be issued carrying the live flag.
  mock_service.perform_inference.assert_called_once()
  inference_request = mock_service.perform_inference.call_args.kwargs[
      "inference_request"
  ]
  assert inference_request.inference_config.use_live is expected_use_live
  if live_model_config:
    assert inference_request.inference_config.live_timeout_seconds == 600


@pytest.mark.asyncio
async def test_get_eval_results_by_eval_id_labels_each_run_with_its_index(
    mocker,
):
  """The results of each repeated run carry that run's 0-based index."""

  async def _perform_inference(inference_request):
    # The service runs each eval case `num_runs` times and labels every run.
    for repetition_index in range(inference_request.inference_config.num_runs):
      yield InferenceResult(
          app_name=inference_request.app_name,
          eval_set_id=inference_request.eval_set_id,
          eval_case_id="case1",
          session_id=None,
          repetition_index=repetition_index,
      )

  async def _evaluate(evaluate_request):
    for inference_result in evaluate_request.inference_results:
      yield EvalCaseResult(
          eval_set_id=inference_result.eval_set_id,
          eval_id=inference_result.eval_case_id,
          final_eval_status=EvalStatus.PASSED,
          overall_eval_metric_results=[],
          eval_metric_result_per_invocation=[],
          session_id="",
          repetition_index=inference_result.repetition_index,
      )

  mock_service = mocker.MagicMock()
  mock_service.perform_inference = mocker.MagicMock(
      side_effect=_perform_inference
  )
  mock_service.evaluate = mocker.MagicMock(side_effect=_evaluate)
  mocker.patch(
      "google.adk.evaluation.local_eval_service.LocalEvalService",
      return_value=mock_service,
  )

  eval_results_by_eval_id = await AgentEvaluator._get_eval_results_by_eval_id(
      agent_for_eval=mocker.MagicMock(),
      eval_set=_make_eval_set(),
      eval_metrics=[],
      num_runs=3,
      user_simulator_provider=UserSimulatorProvider(),
      app_name="test_app",
  )

  assert [
      eval_result.repetition_index
      for eval_result in eval_results_by_eval_id["case1"]
  ] == [0, 1, 2]


class _UserMessageCountingAgent(BaseAgent):
  """Replies with how many user messages its session holds."""

  async def _run_async_impl(self, ctx):
    count = sum(1 for event in ctx.session.events if event.author == "user")
    yield Event(
        author=self.name,
        invocation_id=ctx.invocation_id,
        content=genai_types.Content(
            role="model",
            parts=[genai_types.Part(text=f"user messages seen {count}")],
        ),
    )


@pytest.mark.asyncio
async def test_evaluate_eval_set_runs_each_repeat_in_a_fresh_pinned_session():
  """With num_runs > 1, a later run must not reuse an earlier run's session.

  The eval case pins a session id. Reusing it would show the second run the
  first run's conversation, so the agent would see two user messages.
  """
  eval_set = EvalSet(
      eval_set_id="test_eval_set",
      eval_cases=[
          EvalCase(
              eval_id="case1",
              conversation=[
                  Invocation(
                      user_content=genai_types.Content(
                          role="user", parts=[genai_types.Part(text="hi")]
                      ),
                      final_response=genai_types.Content(
                          role="model",
                          parts=[genai_types.Part(text="user messages seen 1")],
                      ),
                  )
              ],
              session_input=SessionInput(
                  app_name="test_app", user_id="user", session_id="pinned"
              ),
          )
      ],
  )

  await AgentEvaluator.evaluate_eval_set(
      agent_module=_UserMessageCountingAgent(name="counter"),
      eval_set=eval_set,
      eval_config=EvalConfig(criteria={"response_match_score": 1.0}),
      num_runs=2,
      print_detailed_results=False,
  )


@pytest.mark.asyncio
async def test_evaluate_eval_set_threads_artifact_service(mocker):
  """The artifact_service passed to evaluate_eval_set reaches LocalEvalService."""
  my_service = InMemoryArtifactService()

  mocker.patch.object(
      AgentEvaluator,
      "_get_agent_for_eval",
      new=mocker.AsyncMock(return_value=(mocker.MagicMock(), None)),
  )

  # LocalEvalService is imported lazily inside _get_eval_results_by_eval_id, so
  # the patch target is its defining module.
  mock_local_eval_service_cls = mocker.patch(
      "google.adk.evaluation.local_eval_service.LocalEvalService"
  )

  async def _empty(*args, **kwargs):
    return
    yield  # Makes this an (empty) async generator.

  instance = mock_local_eval_service_cls.return_value
  instance.perform_inference = _empty
  instance.evaluate = _empty

  await AgentEvaluator.evaluate_eval_set(
      agent_module="my.agent.module",
      eval_set=_make_eval_set(),
      eval_config=EvalConfig(),
      num_runs=1,
      artifact_service=my_service,
  )

  assert (
      mock_local_eval_service_cls.call_args.kwargs["artifact_service"]
      is my_service
  )


async def _mock_evaluate_eval_set(mocker, eval_case_result: EvalCaseResult):
  """Runs evaluate_eval_set against an eval service yielding the given result."""
  mocker.patch.object(
      AgentEvaluator,
      "_get_agent_for_eval",
      new=mocker.AsyncMock(return_value=(mocker.MagicMock(), None)),
  )
  mock_local_eval_service_cls = mocker.patch(
      "google.adk.evaluation.local_eval_service.LocalEvalService"
  )

  async def _one_result(*args, **kwargs):
    yield eval_case_result

  instance = mock_local_eval_service_cls.return_value
  instance.perform_inference = _empty_async_gen
  instance.evaluate = _one_result

  await AgentEvaluator.evaluate_eval_set(
      agent_module="my.agent.module",
      eval_set=_make_eval_set(),
      eval_config=EvalConfig(),
      num_runs=1,
      print_detailed_results=False,
  )


@pytest.mark.asyncio
async def test_evaluate_eval_set_fails_when_inference_crashed(mocker):
  """A FAILED eval case with no metric results is still reported as a failure.

  This is the shape recorded when inferencing raised: the verdict lives only in
  `final_eval_status`, with no per-invocation metric results to re-derive it
  from.
  """
  crashed_result = EvalCaseResult(
      eval_set_id="test_eval_set",
      eval_id="case1",
      final_eval_status=EvalStatus.FAILED,
      overall_eval_metric_results=[],
      eval_metric_result_per_invocation=[],
      session_id="",
  )

  with pytest.raises(AssertionError, match="case1 for my.agent.module Failed"):
    await _mock_evaluate_eval_set(mocker, crashed_result)


@pytest.mark.asyncio
async def test_evaluate_eval_set_keeps_metric_detail_for_failed_metric(mocker):
  """A metric that scored below threshold still reports the metric detail."""
  failed_metric_result = EvalCaseResult(
      eval_set_id="test_eval_set",
      eval_id="case1",
      final_eval_status=EvalStatus.FAILED,
      overall_eval_metric_results=[],
      eval_metric_result_per_invocation=[
          EvalMetricResultPerInvocation(
              actual_invocation=Invocation(
                  user_content=_content("What is 2 + 2?"),
                  final_response=_content("5"),
              ),
              expected_invocation=Invocation(
                  user_content=_content("What is 2 + 2?"),
                  final_response=_content("4"),
              ),
              eval_metric_results=[
                  EvalMetricResult(
                      metric_name="response_match_score",
                      threshold=0.8,
                      score=0.1,
                      eval_status=EvalStatus.FAILED,
                  )
              ],
          )
      ],
      session_id="",
  )

  with pytest.raises(AssertionError) as exc_info:
    await _mock_evaluate_eval_set(mocker, failed_metric_result)

  message = str(exc_info.value)
  assert "response_match_score for my.agent.module Failed" in message
  assert "Expected 0.8, but got 0.1" in message
  # The metric detail accounts for the failure; nothing extra is reported.
  assert "no metric results" not in message


@pytest.mark.asyncio
async def test_evaluate_eval_set_reports_not_evaluated_metric_separately(
    mocker,
):
  """A metric that never ran is not reported as a score regression.

  This is the shape recorded when a judge model is unreachable: the metric
  produces no score, so there is nothing to compare against the threshold.
  """
  not_evaluated_result = EvalCaseResult(
      eval_set_id="test_eval_set",
      eval_id="case1",
      final_eval_status=EvalStatus.NOT_EVALUATED,
      overall_eval_metric_results=[],
      eval_metric_result_per_invocation=[
          EvalMetricResultPerInvocation(
              actual_invocation=Invocation(
                  user_content=_content("What is 2 + 2?"),
                  final_response=_content("4"),
              ),
              expected_invocation=Invocation(
                  user_content=_content("What is 2 + 2?"),
                  final_response=_content("4"),
              ),
              eval_metric_results=[
                  EvalMetricResult(
                      metric_name="final_response_match_v2",
                      threshold=0.8,
                      score=None,
                      eval_status=EvalStatus.NOT_EVALUATED,
                  )
              ],
          )
      ],
      session_id="",
  )

  with pytest.raises(AssertionError) as exc_info:
    await _mock_evaluate_eval_set(mocker, not_evaluated_result)

  message = str(exc_info.value)
  assert "final_response_match_v2 for my.agent.module was not evaluated" in (
      message
  )
  # The wording used for a metric that scored below its threshold.
  assert "Failed. Expected" not in message
  assert "but got None" not in message


@pytest.mark.asyncio
async def test_evaluate_eval_set_passes_when_metrics_pass(mocker):
  """A passing eval case is not turned into a failure."""
  passing_result = EvalCaseResult(
      eval_set_id="test_eval_set",
      eval_id="case1",
      final_eval_status=EvalStatus.PASSED,
      overall_eval_metric_results=[],
      eval_metric_result_per_invocation=[
          EvalMetricResultPerInvocation(
              actual_invocation=Invocation(
                  user_content=_content("What is 2 + 2?"),
                  final_response=_content("4"),
              ),
              expected_invocation=Invocation(
                  user_content=_content("What is 2 + 2?"),
                  final_response=_content("4"),
              ),
              eval_metric_results=[
                  EvalMetricResult(
                      metric_name="response_match_score",
                      threshold=0.8,
                      score=1.0,
                      eval_status=EvalStatus.PASSED,
                  )
              ],
          )
      ],
      session_id="",
  )

  await _mock_evaluate_eval_set(mocker, passing_result)


@pytest.mark.asyncio
async def test_evaluate_eval_set_raises_when_no_eval_cases_were_evaluated(
    mocker,
):
  """An empty `eval_set` must fail early before evaluating."""
  mock_get_agent = mocker.patch.object(AgentEvaluator, "_get_agent_for_eval")
  mock_get_results = mocker.patch.object(
      AgentEvaluator, "_get_eval_results_by_eval_id"
  )

  with pytest.raises(ValueError, match="No eval cases were evaluated"):
    await AgentEvaluator.evaluate_eval_set(
        agent_module="my.agent.module",
        eval_set=EvalSet(eval_set_id="es1", eval_cases=[]),
        eval_config=EvalConfig(),
        num_runs=1,
    )

  mock_get_agent.assert_not_called()
  mock_get_results.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "root_node",
    [BaseAgent(name="root_agent"), Workflow(name="my_workflow")],
)
async def test_evaluate_eval_set_evaluates_node_passed_in(mocker, root_node):
  """A BaseNode passed in reaches LocalEvalService unchanged."""
  mock_local_eval_service_cls = mocker.patch(
      "google.adk.evaluation.local_eval_service.LocalEvalService"
  )
  instance = mock_local_eval_service_cls.return_value
  instance.perform_inference = _empty_async_gen
  instance.evaluate = _empty_async_gen

  await AgentEvaluator.evaluate_eval_set(
      agent_module=root_node,
      eval_set=_make_eval_set(),
      eval_config=EvalConfig(),
      num_runs=1,
  )

  service_kwargs = mock_local_eval_service_cls.call_args.kwargs
  assert service_kwargs["root_agent"] is root_node
  assert service_kwargs["app"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "root_node",
    [BaseAgent(name="root_agent"), Workflow(name="my_workflow")],
)
async def test_evaluate_eval_set_evaluates_app_passed_in(mocker, root_node):
  """An App passed to evaluate_eval_set reaches LocalEvalService unchanged."""
  app = App(name="my_app", root_agent=root_node)
  mock_local_eval_service_cls = mocker.patch(
      "google.adk.evaluation.local_eval_service.LocalEvalService"
  )
  instance = mock_local_eval_service_cls.return_value
  instance.perform_inference = _empty_async_gen
  instance.evaluate = _empty_async_gen

  await AgentEvaluator.evaluate_eval_set(
      agent_module=app,
      eval_set=_make_eval_set(),
      eval_config=EvalConfig(),
      num_runs=1,
  )

  service_kwargs = mock_local_eval_service_cls.call_args.kwargs
  assert service_kwargs["root_agent"] is root_node
  assert service_kwargs["app"] is app


@pytest.mark.asyncio
async def test_evaluate_eval_set_selects_sub_agent_of_app_passed_in(mocker):
  """`agent_name` selects a sub-agent of a passed App, keeping the App."""
  sub_agent = BaseAgent(name="sub_agent")
  root_agent = BaseAgent(name="root_agent", sub_agents=[sub_agent])
  app = App(name="my_app", root_agent=root_agent)
  mock_local_eval_service_cls = mocker.patch(
      "google.adk.evaluation.local_eval_service.LocalEvalService"
  )
  instance = mock_local_eval_service_cls.return_value
  instance.perform_inference = _empty_async_gen
  instance.evaluate = _empty_async_gen

  await AgentEvaluator.evaluate_eval_set(
      agent_module=app,
      agent_name="sub_agent",
      eval_set=_make_eval_set(),
      eval_config=EvalConfig(),
      num_runs=1,
  )

  service_kwargs = mock_local_eval_service_cls.call_args.kwargs
  assert service_kwargs["root_agent"] is sub_agent
  assert service_kwargs["app"] is app


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "agent_module",
    [
        Workflow(name="my_workflow"),
        App(name="my_app", root_agent=Workflow(name="my_workflow")),
    ],
)
async def test_evaluate_eval_set_rejects_sub_agent_on_non_agent_root(
    agent_module,
):
  """`agent_name` with a non-BaseAgent root raises TypeError."""
  with pytest.raises(TypeError, match="requires a BaseAgent root"):
    await AgentEvaluator.evaluate_eval_set(
        agent_module=agent_module,
        agent_name="sub_agent",
        eval_set=_make_eval_set(),
        eval_config=EvalConfig(),
        num_runs=1,
    )


@pytest.mark.asyncio
async def test_evaluate_eval_set_rejects_app_without_root_agent():
  """An App whose root_agent is None raises TypeError."""
  app = App(name="my_app", root_agent=BaseAgent(name="root_agent"))
  app.root_agent = None

  with pytest.raises(TypeError, match="does not have a root_agent"):
    await AgentEvaluator.evaluate_eval_set(
        agent_module=app,
        eval_set=_make_eval_set(),
        eval_config=EvalConfig(),
        num_runs=1,
    )


@pytest.mark.asyncio
async def test_evaluate_eval_set_rejects_unsupported_agent_module_type():
  """An unsupported agent_module type raises TypeError."""
  with pytest.raises(TypeError, match="Unsupported agent_module type: int"):
    await AgentEvaluator.evaluate_eval_set(
        agent_module=123,
        eval_set=_make_eval_set(),
        eval_config=EvalConfig(),
        num_runs=1,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("wrap_in_app", [False, True])
async def test_evaluate_evaluates_agent_or_app_passed_in(
    mocker, tmp_path, wrap_in_app
):
  """evaluate forwards a passed-in agent or App to LocalEvalService."""
  test_file = tmp_path / "simple.test.json"
  test_file.write_text(_make_eval_set().model_dump_json(), encoding="utf-8")
  root_agent = BaseAgent(name="root_agent")
  app = App(name="my_app", root_agent=root_agent) if wrap_in_app else None
  mock_local_eval_service_cls = mocker.patch(
      "google.adk.evaluation.local_eval_service.LocalEvalService"
  )
  instance = mock_local_eval_service_cls.return_value
  instance.perform_inference = _empty_async_gen
  instance.evaluate = _empty_async_gen

  await AgentEvaluator.evaluate(
      agent_module=app or root_agent,
      eval_dataset_file_path_or_dir=str(test_file),
      num_runs=1,
  )

  service_kwargs = mock_local_eval_service_cls.call_args.kwargs
  assert service_kwargs["root_agent"] is root_agent
  assert service_kwargs["app"] is app


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "agent_module, expected_name",
    [
        (BaseAgent(name="my_agent"), "my_agent"),
        (Workflow(name="my_workflow"), "my_workflow"),
        (App(name="my_app", root_agent=BaseAgent(name="root_agent")), "my_app"),
    ],
)
async def test_evaluate_eval_set_names_agent_passed_in_on_failure(
    mocker, agent_module, expected_name
):
  """Failures for a node or App passed in name it, not a module path."""
  mock_local_eval_service_cls = mocker.patch(
      "google.adk.evaluation.local_eval_service.LocalEvalService"
  )

  async def _one_result(*args, **kwargs):
    yield EvalCaseResult(
        eval_set_id="test_eval_set",
        eval_id="case1",
        final_eval_status=EvalStatus.FAILED,
        overall_eval_metric_results=[],
        eval_metric_result_per_invocation=[],
        session_id="",
    )

  instance = mock_local_eval_service_cls.return_value
  instance.perform_inference = _empty_async_gen
  instance.evaluate = _one_result

  with pytest.raises(AssertionError, match=f"case1 for {expected_name} Failed"):
    await AgentEvaluator.evaluate_eval_set(
        agent_module=agent_module,
        eval_set=_make_eval_set(),
        eval_config=EvalConfig(),
        num_runs=1,
        print_detailed_results=False,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("num_runs", [0, -1])
async def test_evaluate_eval_set_raises_when_num_runs_less_than_one(num_runs):
  with pytest.raises(
      ValueError, match=f"`num_runs` must be at least 1, got {num_runs}."
  ):
    await AgentEvaluator.evaluate_eval_set(
        agent_module="my.agent.module",
        eval_set=_make_eval_set(),
        eval_config=EvalConfig(),
        num_runs=num_runs,
    )


@pytest.mark.asyncio
async def test_evaluate_eval_set_passes_reset_data_of_module_path(
    mocker, monkeypatch
):
  """For a module path, the module's `reset_data` reaches LocalEvalService."""

  def reset_data():
    pass

  agent_module = ModuleType("my.agent.module")
  agent_module.reset_data = reset_data
  monkeypatch.setitem(sys.modules, "my.agent.module", agent_module)
  mocker.patch.object(
      AgentEvaluator,
      "_get_agent_for_eval",
      new=mocker.AsyncMock(return_value=(mocker.MagicMock(), None)),
  )
  mock_local_eval_service_cls = mocker.patch(
      "google.adk.evaluation.local_eval_service.LocalEvalService"
  )
  instance = mock_local_eval_service_cls.return_value
  instance.perform_inference = _empty_async_gen
  instance.evaluate = _empty_async_gen

  await AgentEvaluator.evaluate_eval_set(
      agent_module="my.agent.module",
      eval_set=_make_eval_set(),
      eval_config=EvalConfig(),
      num_runs=1,
  )

  assert (
      mock_local_eval_service_cls.call_args.kwargs["reset_func"] is reset_data
  )


class TestGetAgentForEval:
  """Resolution of the wrapping App alongside the agent to evaluate."""

  @pytest.mark.asyncio
  async def test_resolves_app_when_module_exposes_one(self, mocker):
    """When the module's `agent` exposes an `app`, it is returned too."""
    root_agent = BaseAgent(name="root_agent")
    app = App(name="my_app", root_agent=root_agent)
    fake_module = SimpleNamespace(
        agent=SimpleNamespace(root_agent=root_agent, app=app)
    )
    mocker.patch("importlib.import_module", return_value=fake_module)

    resolved_agent, resolved_app = await AgentEvaluator._get_agent_for_eval(
        module_name="some.module"
    )

    assert resolved_agent is root_agent
    assert resolved_app is app

  @pytest.mark.asyncio
  async def test_returns_none_app_when_module_has_no_app(self, mocker):
    """When only `root_agent` is exposed, app is None."""
    root_agent = BaseAgent(name="root_agent")
    fake_module = SimpleNamespace(agent=SimpleNamespace(root_agent=root_agent))
    mocker.patch("importlib.import_module", return_value=fake_module)

    resolved_agent, resolved_app = await AgentEvaluator._get_agent_for_eval(
        module_name="some.module"
    )

    assert resolved_agent is root_agent
    assert resolved_app is None

  @pytest.mark.asyncio
  async def test_ignores_app_attribute_that_is_not_an_app(self, mocker):
    """A non-App `app` attribute is ignored and app resolves to None."""
    root_agent = BaseAgent(name="root_agent")
    fake_module = SimpleNamespace(
        agent=SimpleNamespace(root_agent=root_agent, app="not-an-app")
    )
    mocker.patch("importlib.import_module", return_value=fake_module)

    resolved_agent, resolved_app = await AgentEvaluator._get_agent_for_eval(
        module_name="some.module"
    )

    assert resolved_agent is root_agent
    assert resolved_app is None

  @pytest.mark.asyncio
  async def test_surfaces_app_even_when_selecting_sub_agent(self, mocker):
    """A sub-agent is returned for eval, but the wrapping App is still surfaced."""
    sub_agent = BaseAgent(name="sub_agent")
    root_agent = BaseAgent(name="root_agent", sub_agents=[sub_agent])
    app = App(name="my_app", root_agent=root_agent)
    fake_module = SimpleNamespace(
        agent=SimpleNamespace(root_agent=root_agent, app=app)
    )
    mocker.patch("importlib.import_module", return_value=fake_module)

    resolved_agent, resolved_app = await AgentEvaluator._get_agent_for_eval(
        module_name="some.module", agent_name="sub_agent"
    )

    assert resolved_agent is sub_agent
    assert resolved_app is app


class TestGetResetFunc:
  """The `reset_data` hook is read from the module the agent was loaded from."""

  def test_returns_reset_data_of_the_agent_module(self, monkeypatch):
    """The hook is read next to `root_agent`, in the package's `agent`."""

    def reset_data():
      pass

    package = ModuleType("my_agent_package")
    package.agent = ModuleType("my_agent_package.agent")
    package.agent.reset_data = reset_data
    monkeypatch.setitem(sys.modules, "my_agent_package", package)

    assert AgentEvaluator._get_reset_func("my_agent_package") is reset_data

  def test_reads_a_module_with_no_agent_member_itself(self, monkeypatch):
    """For a path ending in `.agent`, the hook is read from that module."""

    def reset_data():
      pass

    agent_module = ModuleType("my_agent_package.agent")
    agent_module.reset_data = reset_data
    monkeypatch.setitem(sys.modules, "my_agent_package.agent", agent_module)

    assert (
        AgentEvaluator._get_reset_func("my_agent_package.agent") is reset_data
    )

  def test_returns_none_without_reset_data(self, monkeypatch):
    package = ModuleType("my_agent_package")
    package.agent = ModuleType("my_agent_package.agent")
    monkeypatch.setitem(sys.modules, "my_agent_package", package)

    assert AgentEvaluator._get_reset_func("my_agent_package") is None

  @pytest.mark.parametrize(
      "agent_module",
      [
          BaseAgent(name="root_agent"),
          App(name="my_app", root_agent=BaseAgent(name="root_agent")),
      ],
  )
  def test_returns_none_for_an_agent_or_app_passed_in(self, agent_module):
    """An agent or App passed in has no module to read a hook from."""
    assert AgentEvaluator._get_reset_func(agent_module) is None

  def test_returns_none_for_a_module_that_is_not_loaded(self, monkeypatch):
    """A module is not imported here; `_load_agent_from_module` does that."""
    monkeypatch.delitem(sys.modules, "my_agent_package", raising=False)

    assert AgentEvaluator._get_reset_func("my_agent_package") is None

  def test_rejects_reset_data_that_is_not_callable(self, monkeypatch):
    package = ModuleType("my_agent_package")
    package.agent = ModuleType("my_agent_package.agent")
    package.agent.reset_data = "not callable"
    monkeypatch.setitem(sys.modules, "my_agent_package", package)

    with pytest.raises(
        TypeError, match="agent.reset_data must be callable when provided."
    ):
      AgentEvaluator._get_reset_func("my_agent_package")


class TestGetEvalResultsByEvalId:
  """The pytest-gate path forwards the App into LocalEvalService."""

  @staticmethod
  def _empty_async_gen_factory():
    async def _agen(*args, **kwargs):
      return
      yield  # pragma: no cover - marks this as an async generator

    return _agen

  @pytest.mark.asyncio
  async def test_app_is_forwarded_to_local_eval_service(self, mocker):
    """`_get_eval_results_by_eval_id` passes `app=` into LocalEvalService."""
    root_agent = BaseAgent(name="root_agent")
    app = App(name="my_app", root_agent=root_agent)

    mock_service_cls = mocker.patch(
        "google.adk.evaluation.local_eval_service.LocalEvalService"
    )
    mock_service = mock_service_cls.return_value
    mock_service.perform_inference = mocker.MagicMock(
        side_effect=self._empty_async_gen_factory()
    )
    mock_service.evaluate = mocker.MagicMock(
        side_effect=self._empty_async_gen_factory()
    )

    await AgentEvaluator._get_eval_results_by_eval_id(
        agent_for_eval=root_agent,
        eval_set=EvalSet(eval_set_id="set-1", eval_cases=[]),
        eval_metrics=[],
        num_runs=1,
        user_simulator_provider=UserSimulatorProvider(),
        app_name="test_app",
        app=app,
    )

    assert mock_service_cls.call_args.kwargs["app"] is app

  @pytest.mark.asyncio
  async def test_none_app_is_forwarded_by_default(self, mocker):
    """When no App is provided, LocalEvalService receives app=None."""
    root_agent = BaseAgent(name="root_agent")

    mock_service_cls = mocker.patch(
        "google.adk.evaluation.local_eval_service.LocalEvalService"
    )
    mock_service = mock_service_cls.return_value
    mock_service.perform_inference = mocker.MagicMock(
        side_effect=self._empty_async_gen_factory()
    )
    mock_service.evaluate = mocker.MagicMock(
        side_effect=self._empty_async_gen_factory()
    )

    await AgentEvaluator._get_eval_results_by_eval_id(
        agent_for_eval=root_agent,
        eval_set=EvalSet(eval_set_id="set-1", eval_cases=[]),
        eval_metrics=[],
        num_runs=1,
        user_simulator_provider=UserSimulatorProvider(),
        app_name="test_app",
    )

    assert mock_service_cls.call_args.kwargs["app"] is None

  @pytest.mark.asyncio
  async def test_reset_func_is_forwarded_to_local_eval_service(self, mocker):
    """The reset function given to it reaches LocalEvalService."""

    def reset_data():
      pass

    mock_service_cls = mocker.patch(
        "google.adk.evaluation.local_eval_service.LocalEvalService"
    )
    mock_service = mock_service_cls.return_value
    mock_service.perform_inference = mocker.MagicMock(
        side_effect=self._empty_async_gen_factory()
    )
    mock_service.evaluate = mocker.MagicMock(
        side_effect=self._empty_async_gen_factory()
    )

    await AgentEvaluator._get_eval_results_by_eval_id(
        agent_for_eval=BaseAgent(name="root_agent"),
        eval_set=EvalSet(eval_set_id="set-1", eval_cases=[]),
        eval_metrics=[],
        num_runs=1,
        user_simulator_provider=UserSimulatorProvider(),
        app_name="test_app",
        reset_func=reset_data,
    )

    assert mock_service_cls.call_args.kwargs["reset_func"] is reset_data

  @pytest.mark.asyncio
  async def test_none_reset_func_is_forwarded_by_default(self, mocker):
    """When no reset function is provided, LocalEvalService receives None."""
    mock_service_cls = mocker.patch(
        "google.adk.evaluation.local_eval_service.LocalEvalService"
    )
    mock_service = mock_service_cls.return_value
    mock_service.perform_inference = mocker.MagicMock(
        side_effect=self._empty_async_gen_factory()
    )
    mock_service.evaluate = mocker.MagicMock(
        side_effect=self._empty_async_gen_factory()
    )

    await AgentEvaluator._get_eval_results_by_eval_id(
        agent_for_eval=BaseAgent(name="root_agent"),
        eval_set=EvalSet(eval_set_id="set-1", eval_cases=[]),
        eval_metrics=[],
        num_runs=1,
        user_simulator_provider=UserSimulatorProvider(),
        app_name="test_app",
    )

    assert mock_service_cls.call_args.kwargs["reset_func"] is None


_LIGHT_AGENT_SOURCE = textwrap.dedent("""\
    from google.adk.agents.base_agent import BaseAgent
    from google.adk.events.event import Event
    from google.genai import types

    _LIGHT = "ON"


    def reset_data():
      global _LIGHT
      _LIGHT = "ON"


    class LightAgent(BaseAgent):

      async def _run_async_impl(self, ctx):
        global _LIGHT
        reply = f"The light is {_LIGHT}."
        _LIGHT = "OFF"
        yield Event(
            author=self.name,
            invocation_id=ctx.invocation_id,
            content=types.Content(
                role="model", parts=[types.Part(text=reply)]
            ),
        )


    root_agent = LightAgent(name="light_agent")
    """)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "agent_module",
    ["light_agent_package", "light_agent_package.agent"],
    ids=["package", "agent_module"],
)
async def test_evaluate_eval_set_resets_agent_state_before_each_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, agent_module: str
):
  """A module's `reset_data()` runs before each run of each eval case.

  The agent answers from module-level state and then changes it, so two
  identical eval cases, run twice each, all pass only if that state is reset
  before every run.
  """
  package_path = tmp_path / "light_agent_package"
  package_path.mkdir()
  (package_path / "__init__.py").write_text(
      "from . import agent\n", encoding="utf-8"
  )
  (package_path / "agent.py").write_text(_LIGHT_AGENT_SOURCE, encoding="utf-8")
  monkeypatch.syspath_prepend(str(tmp_path))
  eval_cases = [
      EvalCase(
          eval_id=eval_id,
          conversation=[
              Invocation(
                  user_content=genai_types.Content(
                      role="user",
                      parts=[genai_types.Part(text="Is the light on?")],
                  ),
                  final_response=genai_types.Content(
                      role="model",
                      parts=[genai_types.Part(text="The light is ON.")],
                  ),
              )
          ],
      )
      for eval_id in ("case_1", "case_2")
  ]

  module_names = ("light_agent_package", "light_agent_package.agent")
  for module_name in module_names:
    sys.modules.pop(module_name, None)
  try:
    await AgentEvaluator.evaluate_eval_set(
        agent_module=agent_module,
        eval_set=EvalSet(eval_set_id="light", eval_cases=eval_cases),
        eval_config=EvalConfig(criteria={"response_match_score": 1.0}),
        num_runs=2,
        print_detailed_results=False,
    )
  finally:
    for module_name in module_names:
      sys.modules.pop(module_name, None)


def _content(text: str) -> genai_types.Content:
  return genai_types.Content(parts=[genai_types.Part(text=text)])


def _make_result_with_invocation(
    metric_name: str,
    score: float,
    threshold: float,
    eval_status: EvalStatus,
    prompt: str,
    expected_response: str,
    actual_response: str,
) -> _EvalMetricResultWithInvocation:
  return _EvalMetricResultWithInvocation(
      actual_invocation=Invocation(
          user_content=_content(prompt),
          final_response=_content(actual_response),
      ),
      expected_invocation=Invocation(
          user_content=_content(prompt),
          final_response=_content(expected_response),
      ),
      eval_metric_result=EvalMetricResult(
          metric_name=metric_name,
          threshold=threshold,
          score=score,
          eval_status=eval_status,
      ),
  )


def test_get_results_as_rows_flattens_metrics_and_invocations():
  eval_metric_results = {
      "response_match_score": [
          _make_result_with_invocation(
              metric_name="response_match_score",
              score=1.0,
              threshold=0.8,
              eval_status=EvalStatus.PASSED,
              prompt="What is 2 + 2?",
              expected_response="4",
              actual_response="4",
          ),
          _make_result_with_invocation(
              metric_name="response_match_score",
              score=0.0,
              threshold=0.8,
              eval_status=EvalStatus.FAILED,
              prompt="Capital of France?",
              expected_response="Paris",
              actual_response="London",
          ),
      ],
  }

  rows = AgentEvaluator._get_results_as_rows(
      eval_set_id="my_eval_set",
      eval_id="my_eval_case",
      eval_metric_results=eval_metric_results,
  )

  assert len(rows) == 2
  first = rows[0]
  assert first["eval_set_id"] == "my_eval_set"
  assert first["eval_id"] == "my_eval_case"
  assert first["metric_name"] == "response_match_score"
  assert first["threshold"] == 0.8
  assert first["score"] == 1.0
  assert first["eval_status"] == "PASSED"
  assert first["prompt"] == "What is 2 + 2?"
  assert first["expected_response"] == "4"
  assert first["actual_response"] == "4"

  # Failing invocation should still be captured.
  assert rows[1]["eval_status"] == "FAILED"
  assert rows[1]["actual_response"] == "London"


def test_get_results_as_rows_handles_missing_expected_invocation():
  result = _EvalMetricResultWithInvocation(
      actual_invocation=Invocation(
          user_content=_content("hi"),
          final_response=_content("hello"),
      ),
      expected_invocation=None,
      eval_metric_result=EvalMetricResult(
          metric_name="safety_v1",
          threshold=0.5,
          score=1.0,
          eval_status=EvalStatus.PASSED,
      ),
  )

  rows = AgentEvaluator._get_results_as_rows(
      eval_set_id="s",
      eval_id="c",
      eval_metric_results={"safety_v1": [result]},
  )

  assert len(rows) == 1
  assert rows[0]["prompt"] == "hi"
  assert rows[0]["expected_response"] == ""
  assert rows[0]["actual_response"] == "hello"


def test_get_results_as_rows_skips_thought_parts():
  """Rows show the response the metrics scored, without the model's thoughts."""
  thought = genai_types.Part(text="1. Recall the capital.", thought=True)
  answer = genai_types.Part(text="Paris")
  result = _EvalMetricResultWithInvocation(
      actual_invocation=Invocation(
          user_content=_content("Capital of France?"),
          final_response=genai_types.Content(parts=[thought, answer]),
      ),
      expected_invocation=Invocation(
          user_content=_content("Capital of France?"),
          final_response=genai_types.Content(parts=[thought, answer]),
      ),
      eval_metric_result=EvalMetricResult(
          metric_name="response_match_score",
          threshold=0.8,
          score=1.0,
          eval_status=EvalStatus.PASSED,
      ),
  )

  rows = AgentEvaluator._get_results_as_rows(
      eval_set_id="s",
      eval_id="c",
      eval_metric_results={"response_match_score": [result]},
  )

  assert rows[0]["actual_response"] == "Paris"
  assert rows[0]["expected_response"] == "Paris"


def test_process_metrics_informational_metric_is_never_a_failure():
  """An informational metric (INFORMATIONAL status) never fails or raises.

  The efficiency metrics are auto-appended to every eval, report an
  INFORMATIONAL status, and carry no threshold, so the failure aggregation must
  skip them rather than trying to resolve a (non-existent) threshold for them.
  """
  result = _EvalMetricResultWithInvocation(
      actual_invocation=Invocation(
          user_content=_content("hi"),
          final_response=_content("hello"),
      ),
      expected_invocation=None,
      eval_metric_result=EvalMetricResult(
          metric_name="tool_call_count_v1",
          score=3.0,
          eval_status=EvalStatus.INFORMATIONAL,
      ),
  )

  failures = AgentEvaluator._process_metrics_and_get_failures(
      eval_metric_results={"tool_call_count_v1": [result]},
      print_detailed_results=False,
      agent_module="my_agent",
  )

  assert failures == []


def test_process_metrics_prints_details_for_a_metric_without_a_threshold(
    capsys,
    monkeypatch,
):
  """An informational metric prints its detail table instead of raising.

  The efficiency metrics are appended to every eval and carry no threshold, so
  the threshold column of the printed table holds no value at all. tabulate
  older than 0.10 raises on such a cell once `maxcolwidths` is set, and the
  version CI installs does not, so tabulate is patched to reject one here.
  """
  real_tabulate = tabulate.tabulate

  def tabulate_rejecting_none_cells(data, *args, **kwargs):
    assert (
        None not in data.to_numpy().ravel().tolist()
    ), "tabulate<0.10 raises TypeError on a None cell"
    return real_tabulate(data, *args, **kwargs)

  monkeypatch.setattr(tabulate, "tabulate", tabulate_rejecting_none_cells)
  result = _EvalMetricResultWithInvocation(
      actual_invocation=Invocation(
          user_content=_content("hi"),
          final_response=_content("hello"),
      ),
      expected_invocation=None,
      eval_metric_result=EvalMetricResult(
          metric_name="tool_call_count_v1",
          score=3.0,
          eval_status=EvalStatus.INFORMATIONAL,
      ),
  )

  AgentEvaluator._process_metrics_and_get_failures(
      eval_metric_results={"tool_call_count_v1": [result]},
      print_detailed_results=True,
      agent_module="my_agent",
  )

  # A column header: the table prints it, the summary line before it does not.
  assert "actual_response" in capsys.readouterr().out


def test_process_metrics_prints_details_for_a_metric_with_no_score(
    capsys,
    monkeypatch,
):
  """An unscored metric prints its detail table instead of raising.

  A judge model that could not run leaves every invocation unscored, so the
  score column of the printed table holds no value at all. tabulate older than
  0.10 raises on such a cell once `maxcolwidths` is set, and the version CI
  installs does not, so tabulate is patched to reject one here.
  """
  real_tabulate = tabulate.tabulate

  def tabulate_rejecting_none_cells(data, *args, **kwargs):
    assert (
        None not in data.to_numpy().ravel().tolist()
    ), "tabulate<0.10 raises TypeError on a None cell"
    return real_tabulate(data, *args, **kwargs)

  monkeypatch.setattr(tabulate, "tabulate", tabulate_rejecting_none_cells)
  result = _EvalMetricResultWithInvocation(
      actual_invocation=Invocation(
          user_content=_content("hi"),
          final_response=_content("hello"),
      ),
      expected_invocation=None,
      eval_metric_result=EvalMetricResult(
          metric_name="safety_v1",
          threshold=0.8,
          score=None,
          eval_status=EvalStatus.NOT_EVALUATED,
      ),
  )

  AgentEvaluator._process_metrics_and_get_failures(
      eval_metric_results={"safety_v1": [result]},
      print_detailed_results=True,
      agent_module="my_agent",
  )

  # A column header: the table prints it, the summary line before it does not.
  assert "actual_response" in capsys.readouterr().out


def test_process_metrics_thresholded_metric_below_threshold_still_fails():
  """A thresholded metric below its threshold is still reported as a failure."""
  result = _EvalMetricResultWithInvocation(
      actual_invocation=Invocation(
          user_content=_content("hi"),
          final_response=_content("hello"),
      ),
      expected_invocation=None,
      eval_metric_result=EvalMetricResult(
          metric_name="response_match_score",
          threshold=0.8,
          score=0.0,
          eval_status=EvalStatus.FAILED,
      ),
  )

  failures = AgentEvaluator._process_metrics_and_get_failures(
      eval_metric_results={"response_match_score": [result]},
      print_detailed_results=False,
      agent_module="my_agent",
  )

  assert len(failures) == 1
  assert "response_match_score" in failures[0]


class TestProcessMetricsAndGetFailures:
  """_process_metrics_and_get_failures aggregates over the MEAN of an eval
  metric's per-invocation scores compared to its threshold -- unchanged
  from before this fix -- but must apply the CORRECT comparison direction
  for that metric's polarity, inferred from each invocation's own
  eval_status (set by the registered Evaluator). The original bug hardcoded
  a higher-is-better `overall_score >= threshold` comparison for every
  metric uniformly, which is backwards for any metric an Evaluator defines
  as lower-is-better (a cost, latency, or error-rate metric -- PASSED when
  `score <= threshold`). This fix corrects ONLY the comparison direction;
  it does not change mean-vs-threshold aggregation into an
  any-invocation-fails rule (see the mixed-invocation tests below, which
  exist specifically to prove the mean-based contract survives)."""

  def test_lower_is_better_metric_genuinely_passing_is_not_reported_as_failure(
      self,
  ):
    """The directionality bug's core repro: a lower-is-better metric whose
    own eval_status is PASSED (score below threshold, by that metric's own
    correct accounting) used to be recomputed via `10.0 >= 100.0` (False)
    and reported as a failure. It no longer is."""
    eval_metric_results = {
        "latency_ms": [
            _make_result_with_invocation(
                metric_name="latency_ms",
                score=10.0,
                threshold=100.0,
                eval_status=EvalStatus.PASSED,
                prompt="hi",
                expected_response="",
                actual_response="ok",
            ),
        ],
    }

    failures = AgentEvaluator._process_metrics_and_get_failures(
        eval_metric_results=eval_metric_results,
        print_detailed_results=False,
        agent_module="my_agent",
    )

    assert failures == []

  def test_lower_is_better_metric_genuinely_failing_is_still_reported(self):
    """The same lower-is-better metric, but genuinely over threshold (its own
    eval_status is FAILED) -- must still be reported. This is the case a
    permissive "just always trust the metric" non-fix would have broken."""
    eval_metric_results = {
        "latency_ms": [
            _make_result_with_invocation(
                metric_name="latency_ms",
                score=500.0,
                threshold=100.0,
                eval_status=EvalStatus.FAILED,
                prompt="hi",
                expected_response="",
                actual_response="ok",
            ),
        ],
    }

    failures = AgentEvaluator._process_metrics_and_get_failures(
        eval_metric_results=eval_metric_results,
        print_detailed_results=False,
        agent_module="my_agent",
    )

    assert len(failures) == 1
    assert "latency_ms for my_agent Failed" in failures[0]

  def test_higher_is_better_metric_still_works_as_before(self):
    """Regression safety net: an ordinary higher-is-better metric (the
    existing, common case -- PASSED when score >= threshold) must keep
    working exactly as it did before this fix, since it was never the
    metric shape this bug affected."""
    eval_metric_results = {
        "response_match_score": [
            _make_result_with_invocation(
                metric_name="response_match_score",
                score=1.0,
                threshold=0.8,
                eval_status=EvalStatus.PASSED,
                prompt="What is 2 + 2?",
                expected_response="4",
                actual_response="4",
            ),
        ],
    }

    failures = AgentEvaluator._process_metrics_and_get_failures(
        eval_metric_results=eval_metric_results,
        print_detailed_results=False,
        agent_module="my_agent",
    )

    assert failures == []

  def test_higher_is_better_metric_failure_still_reported(self):
    eval_metric_results = {
        "response_match_score": [
            _make_result_with_invocation(
                metric_name="response_match_score",
                score=0.0,
                threshold=0.8,
                eval_status=EvalStatus.FAILED,
                prompt="Capital of France?",
                expected_response="Paris",
                actual_response="London",
            ),
        ],
    }

    failures = AgentEvaluator._process_metrics_and_get_failures(
        eval_metric_results=eval_metric_results,
        print_detailed_results=False,
        agent_module="my_agent",
    )

    assert len(failures) == 1
    assert "response_match_score for my_agent Failed" in failures[0]

  def test_mixed_invocations_where_the_mean_still_clears_the_threshold(self):
    """Aggregation is over the MEAN of scores compared to the threshold --
    NOT "any individual invocation failed" -- exactly the pre-existing
    contract this fix must preserve, and exactly the gap a prior version of
    this test suite failed to cover (it asserted "any-invocation-fails"
    behavior instead of proving mean-aggregation survives). Two invocations
    of a higher-is-better metric at threshold=0.5: scores 0.0 (individually
    FAILED) and 1.0 (individually PASSED). The MEAN (0.5) clears the
    threshold, so the metric as a whole must PASS -- an any-invocation-
    fails rule would incorrectly report this as a failure since one
    invocation individually failed."""
    eval_metric_results = {
        "response_match_score": [
            _make_result_with_invocation(
                metric_name="response_match_score",
                score=0.0,
                threshold=0.5,
                eval_status=EvalStatus.FAILED,
                prompt="q1",
                expected_response="",
                actual_response="wrong",
            ),
            _make_result_with_invocation(
                metric_name="response_match_score",
                score=1.0,
                threshold=0.5,
                eval_status=EvalStatus.PASSED,
                prompt="q2",
                expected_response="",
                actual_response="right",
            ),
        ],
    }

    failures = AgentEvaluator._process_metrics_and_get_failures(
        eval_metric_results=eval_metric_results,
        print_detailed_results=False,
        agent_module="my_agent",
    )

    assert failures == []

  def test_mixed_invocations_where_the_mean_genuinely_fails_the_threshold(
      self,
  ):
    """The counterpart to the above: when the mean genuinely does NOT clear
    the threshold, the metric must still be reported as a failure -- a
    permissive "just always pass on any individual success" non-fix would
    have broken this. Higher-is-better metric, threshold=0.5: scores 0.0
    and 0.4 -- mean is 0.2, below threshold, so this must fail even though
    neither score individually triggers a different rule."""
    eval_metric_results = {
        "response_match_score": [
            _make_result_with_invocation(
                metric_name="response_match_score",
                score=0.0,
                threshold=0.5,
                eval_status=EvalStatus.FAILED,
                prompt="q1",
                expected_response="",
                actual_response="wrong",
            ),
            _make_result_with_invocation(
                metric_name="response_match_score",
                score=0.4,
                threshold=0.5,
                eval_status=EvalStatus.FAILED,
                prompt="q2",
                expected_response="",
                actual_response="close",
            ),
        ],
    }

    failures = AgentEvaluator._process_metrics_and_get_failures(
        eval_metric_results=eval_metric_results,
        print_detailed_results=False,
        agent_module="my_agent",
    )

    assert len(failures) == 1

  def test_mixed_invocations_lower_is_better_mean_still_clears_threshold(
      self,
  ):
    """Same mean-vs-threshold contract, for a lower-is-better metric
    (the actual shape this whole fix exists for): threshold=100.0, one
    invocation well under budget (score=10, individually PASSED) and one
    modestly over (score=150, individually FAILED). Mean is 80.0, which
    clears (is under) the threshold, so the metric as a whole must PASS."""
    eval_metric_results = {
        "latency_ms": [
            _make_result_with_invocation(
                metric_name="latency_ms",
                score=10.0,
                threshold=100.0,
                eval_status=EvalStatus.PASSED,
                prompt="q1",
                expected_response="",
                actual_response="ok",
            ),
            _make_result_with_invocation(
                metric_name="latency_ms",
                score=150.0,
                threshold=100.0,
                eval_status=EvalStatus.FAILED,
                prompt="q2",
                expected_response="",
                actual_response="ok",
            ),
        ],
    }

    failures = AgentEvaluator._process_metrics_and_get_failures(
        eval_metric_results=eval_metric_results,
        print_detailed_results=False,
        agent_module="my_agent",
    )

    assert failures == []

  def test_mixed_invocations_lower_is_better_mean_genuinely_fails(self):
    """Counterpart for a lower-is-better metric: one invocation cheap
    (score=10, PASSED) and one wildly over budget (score=500, FAILED).
    Mean is 255.0, well over the threshold=100.0, so this must still be
    reported as a failure."""
    eval_metric_results = {
        "latency_ms": [
            _make_result_with_invocation(
                metric_name="latency_ms",
                score=10.0,
                threshold=100.0,
                eval_status=EvalStatus.PASSED,
                prompt="q1",
                expected_response="",
                actual_response="ok",
            ),
            _make_result_with_invocation(
                metric_name="latency_ms",
                score=500.0,
                threshold=100.0,
                eval_status=EvalStatus.FAILED,
                prompt="q2",
                expected_response="",
                actual_response="ok",
            ),
        ],
    }

    failures = AgentEvaluator._process_metrics_and_get_failures(
        eval_metric_results=eval_metric_results,
        print_detailed_results=False,
        agent_module="my_agent",
    )

    assert len(failures) == 1

  def test_not_evaluated_with_no_scores_is_still_reported_as_failure(self):
    """Unchanged from before this fix -- a metric that never produced a
    real score (NOT_EVALUATED, no scores at all) is still treated as a
    failure by this function, exactly as it was pre-fix. This function does
    not change that; only the PASSED-vs-FAILED polarity for a metric that
    genuinely did produce a score."""
    eval_metric_results = {
        "latency_ms": [
            _make_result_with_invocation(
                metric_name="latency_ms",
                score=None,
                threshold=100.0,
                eval_status=EvalStatus.NOT_EVALUATED,
                prompt="hi",
                expected_response="",
                actual_response="ok",
            ),
        ],
    }

    failures = AgentEvaluator._process_metrics_and_get_failures(
        eval_metric_results=eval_metric_results,
        print_detailed_results=False,
        agent_module="my_agent",
    )

    assert len(failures) == 1

  def test_disagreeing_invocation_directions_fall_back_to_higher_is_better(
      self,
  ) -> None:
    """When scored invocations disagree on direction (e.g. a custom gate metric
    whose per-invocation status is not purely score-vs-threshold), fall back to
    `>=` rather than letting the first invocation invert the metric."""
    failing_gate_results = {
        "custom_gate": [
            _make_result_with_invocation(
                metric_name="custom_gate",
                score=0.8,
                threshold=0.6,
                eval_status=EvalStatus.FAILED,
                prompt="q1",
                expected_response="",
                actual_response="ok",
            ),
            _make_result_with_invocation(
                metric_name="custom_gate",
                score=0.2,
                threshold=0.6,
                eval_status=EvalStatus.FAILED,
                prompt="q2",
                expected_response="",
                actual_response="ok",
            ),
        ],
    }

    failures = AgentEvaluator._process_metrics_and_get_failures(
        eval_metric_results=failing_gate_results,
        print_detailed_results=False,
        agent_module="my_agent",
    )

    assert len(failures) == 1
    assert "Expected 0.6, but got 0.5." in failures[0]

    passing_gate_results = {
        "custom_gate": [
            _make_result_with_invocation(
                metric_name="custom_gate",
                score=0.2,
                threshold=0.4,
                eval_status=EvalStatus.PASSED,
                prompt="q1",
                expected_response="",
                actual_response="ok",
            ),
            _make_result_with_invocation(
                metric_name="custom_gate",
                score=0.8,
                threshold=0.4,
                eval_status=EvalStatus.PASSED,
                prompt="q2",
                expected_response="",
                actual_response="ok",
            ),
        ],
    }

    failures = AgentEvaluator._process_metrics_and_get_failures(
        eval_metric_results=passing_gate_results,
        print_detailed_results=False,
        agent_module="my_agent",
    )

    assert failures == []


def test_write_results_to_csv_writes_expected_file(tmp_path):
  rows = [
      {
          "eval_set_id": "s",
          "eval_id": "c",
          "metric_name": "response_match_score",
          "threshold": 0.8,
          "score": 1.0,
          "eval_status": "PASSED",
          "prompt": "What is 2 + 2?",
          "expected_response": "4",
          "actual_response": "4",
          "expected_tool_calls": "",
          "actual_tool_calls": "",
      },
  ]
  output_file = os.path.join(str(tmp_path), "nested", "eval_results.csv")

  AgentEvaluator._write_results_to_csv(rows=rows, output_file=output_file)

  # The nested directory should have been created.
  assert os.path.isfile(output_file)

  df = pd.read_csv(output_file)
  assert list(df.columns) == list(rows[0].keys())
  assert len(df) == 1
  assert df.iloc[0]["metric_name"] == "response_match_score"
  assert df.iloc[0]["eval_status"] == "PASSED"
  assert df.iloc[0]["score"] == 1.0


def test_write_results_to_csv_appends_without_duplicate_header(tmp_path):
  output_file = os.path.join(str(tmp_path), "eval_results.csv")

  def _row(eval_id: str, score: float, status: str) -> dict:
    return {
        "eval_set_id": "s",
        "eval_id": eval_id,
        "metric_name": "response_match_score",
        "threshold": 0.8,
        "score": score,
        "eval_status": status,
        "prompt": "p",
        "expected_response": "e",
        "actual_response": "a",
        "expected_tool_calls": "",
        "actual_tool_calls": "",
    }

  AgentEvaluator._write_results_to_csv(
      rows=[_row("case_1", 1.0, "PASSED")], output_file=output_file
  )
  AgentEvaluator._write_results_to_csv(
      rows=[_row("case_2", 0.0, "FAILED")], output_file=output_file
  )

  df = pd.read_csv(output_file)
  # Two appends should accumulate two rows, with the header written only once.
  assert len(df) == 2
  assert sorted(df["eval_id"].tolist()) == ["case_1", "case_2"]
  assert "eval_id" not in df["eval_id"].tolist()


# -----------------------------------------------------------------------------
# `find_config_for_test_file` -- resolves `test_config.json` from the *folder of
# the test file*, falling back to the built-in default criteria.
# -----------------------------------------------------------------------------


def test_find_config_for_test_file_reads_config_from_test_file_folder(tmp_path):
  """The config is read from `<dir of test file>/test_config.json`."""
  agent_dir = tmp_path / "agent"
  agent_dir.mkdir()
  (agent_dir / "test_config.json").write_text(
      json.dumps({"criteria": {"response_match_score": 0.25}})
  )
  # A decoy in the parent folder must be ignored -- resolution is scoped to the
  # test file's own folder.
  (tmp_path / "test_config.json").write_text(
      json.dumps({"criteria": {"response_match_score": 0.99}})
  )

  eval_config = AgentEvaluator.find_config_for_test_file(
      str(agent_dir / "simple.test.json")
  )

  assert eval_config.criteria == {"response_match_score": 0.25}


def test_find_config_for_test_file_without_config_returns_defaults(tmp_path):
  """With no `test_config.json` alongside, the documented defaults apply."""
  eval_config = AgentEvaluator.find_config_for_test_file(
      str(tmp_path / "simple.test.json")
  )

  assert eval_config.criteria == {
      "tool_trajectory_avg_score": 1.0,
      "response_match_score": 0.8,
  }


# -----------------------------------------------------------------------------
# `migrate_eval_data_to_new_schema` -- converts a pre-EvalSet test file into an
# `EvalSet` json file.
# -----------------------------------------------------------------------------


_OLD_FORMAT_DATA = [{
    "query": "Roll a 6 sided dice",
    "expected_tool_use": [
        {"tool_name": "roll_die", "tool_input": {"sides": 6}}
    ],
    "reference": "I rolled a 4.",
}]


def _write_old_format_file(folder, name="simple.test.json"):
  old_file = folder / name
  old_file.write_text(json.dumps(_OLD_FORMAT_DATA))
  return old_file


@pytest.mark.parametrize(
    "old_file, new_file",
    [("", "new.evalset.json"), ("old.test.json", "")],
)
def test_migrate_eval_data_to_new_schema_empty_path_raises(old_file, new_file):
  """Both file paths are required; an empty one is rejected up front."""
  with pytest.raises(
      ValueError, match="One of old_eval_data_file or new_eval_data_file"
  ):
    AgentEvaluator.migrate_eval_data_to_new_schema(old_file, new_file)


def test_migrate_eval_data_to_new_schema_converts_old_format(tmp_path):
  """Old-format rows become `Invocation`s on a readable `EvalSet` file."""
  old_file = _write_old_format_file(tmp_path)
  new_file = tmp_path / "migrated.evalset.json"

  AgentEvaluator.migrate_eval_data_to_new_schema(str(old_file), str(new_file))

  eval_set = EvalSet.model_validate_json(new_file.read_text())
  assert len(eval_set.eval_cases) == 1
  eval_case = eval_set.eval_cases[0]
  # The old file path is carried through as the eval case id.
  assert eval_case.eval_id == str(old_file)
  assert len(eval_case.conversation) == 1

  invocation = eval_case.conversation[0]
  assert invocation.user_content.parts[0].text == "Roll a 6 sided dice"
  assert invocation.final_response.parts[0].text == "I rolled a 4."
  tool_uses = invocation.intermediate_data.tool_uses
  assert [(t.name, t.args) for t in tool_uses] == [("roll_die", {"sides": 6})]
  # No initial session file was supplied, so no session is pinned.
  assert eval_case.session_input is None


def test_migrate_eval_data_to_new_schema_carries_initial_session(tmp_path):
  """`initial_session_file` becomes the eval case's `session_input`."""
  old_file = _write_old_format_file(tmp_path)
  session_file = tmp_path / "initial.session.json"
  session_file.write_text(
      json.dumps({
          "app_name": "dice_app",
          "user_id": "user_1",
          "state": {"rolls": 2},
      })
  )
  new_file = tmp_path / "migrated.evalset.json"

  AgentEvaluator.migrate_eval_data_to_new_schema(
      str(old_file), str(new_file), str(session_file)
  )

  session_input = (
      EvalSet.model_validate_json(new_file.read_text())
      .eval_cases[0]
      .session_input
  )
  assert session_input.app_name == "dice_app"
  assert session_input.user_id == "user_1"
  assert session_input.state == {"rolls": 2}


def test_migrate_eval_data_to_new_schema_validates_against_old_folder_config(
    tmp_path,
):
  """Criteria are validated using the config next to the *old* data file."""
  old_dir = tmp_path / "old"
  old_dir.mkdir()
  old_file = _write_old_format_file(old_dir)
  # `not_a_metric` is not an allowed criterion, so validation must reject it.
  # This only happens if the config is resolved from `old_dir`.
  (old_dir / "test_config.json").write_text(
      json.dumps({"criteria": {"not_a_metric": 1.0}})
  )

  with pytest.raises(ValueError, match="Invalid criteria key: not_a_metric"):
    AgentEvaluator.migrate_eval_data_to_new_schema(
        str(old_file), str(tmp_path / "migrated.evalset.json")
    )


def test_migrate_eval_data_to_new_schema_missing_reference_rejected(tmp_path):
  """Default criteria require a `reference` column on every row."""
  old_file = tmp_path / "simple.test.json"
  old_file.write_text(
      json.dumps([{"query": "hi", "expected_tool_use": []}]),
  )

  with pytest.raises(ValueError, match="response_match_score"):
    AgentEvaluator.migrate_eval_data_to_new_schema(
        str(old_file), str(tmp_path / "migrated.evalset.json")
    )


@pytest.mark.asyncio
async def test_evaluate_eval_set_registers_custom_metrics(mocker):
  """Custom metrics in the eval config are available during evaluation."""
  eval_set = SimpleNamespace(
      eval_set_id="eval_set_1",
      eval_cases=[SimpleNamespace(eval_id="case_a")],
  )
  eval_config = EvalConfig(
      custom_metrics={
          "my_custom_metric": {
              "code_config": {"name": "math.sqrt"},
          }
      }
  )
  mocker.patch.object(
      AgentEvaluator,
      "_get_agent_for_eval",
      new=AsyncMock(return_value=(mocker.Mock(), None)),
  )
  mocker.patch(
      "google.adk.evaluation.agent_evaluator.get_eval_metrics_from_config",
      return_value=[],
  )
  get_results_mock = mocker.patch.object(
      AgentEvaluator,
      "_get_eval_results_by_eval_id",
      new=AsyncMock(return_value={}),
  )

  await AgentEvaluator.evaluate_eval_set(
      agent_module="my.pkg.search_agent",
      eval_set=eval_set,
      eval_config=eval_config,
      print_detailed_results=False,
  )

  metric_evaluator_registry = get_results_mock.await_args.kwargs[
      "metric_evaluator_registry"
  ]
  assert "my_custom_metric" in {
      metric_info.metric_name
      for metric_info in metric_evaluator_registry.get_registered_metrics()
  }


@pytest.mark.asyncio
async def test_evaluate_eval_set_keeps_evaluators_from_the_default_registry(
    mocker,
):
  """Evaluators the caller registered on the default registry stay usable.

  Registering an `Evaluator` subclass on `DEFAULT_METRIC_EVALUATOR_REGISTRY` is
  the only way to plug one in, since an eval config can only name a scoring
  function. Evaluation must therefore start from that registry's contents.
  """
  eval_set = SimpleNamespace(
      eval_set_id="eval_set_1",
      eval_cases=[SimpleNamespace(eval_id="case_a")],
  )
  metric_name = "globally_registered_metric_for_agent_evaluator_test"
  DEFAULT_METRIC_EVALUATOR_REGISTRY.register_evaluator(
      MetricInfo(
          metric_name=metric_name,
          description="Registered by the caller, not by an eval config.",
          metric_value_info=MetricValueInfo(),
      ),
      TrajectoryEvaluator,
  )
  mocker.patch.object(
      AgentEvaluator,
      "_get_agent_for_eval",
      new=AsyncMock(return_value=(mocker.Mock(), None)),
  )
  mocker.patch(
      "google.adk.evaluation.agent_evaluator.get_eval_metrics_from_config",
      return_value=[],
  )
  get_results_mock = mocker.patch.object(
      AgentEvaluator,
      "_get_eval_results_by_eval_id",
      new=AsyncMock(return_value={}),
  )

  try:
    await AgentEvaluator.evaluate_eval_set(
        agent_module="my.pkg.search_agent",
        eval_set=eval_set,
        eval_config=EvalConfig(),
        print_detailed_results=False,
    )

    metric_evaluator_registry = get_results_mock.await_args.kwargs[
        "metric_evaluator_registry"
    ]
    assert isinstance(
        metric_evaluator_registry.get_evaluator(
            EvalMetric(metric_name=metric_name, threshold=0.5)
        ),
        TrajectoryEvaluator,
    )
  finally:
    # The default registry is process-wide state; remove what we added.
    DEFAULT_METRIC_EVALUATOR_REGISTRY._registry.pop(  # pylint: disable=protected-access
        metric_name, None
    )


@pytest.mark.asyncio
async def test_evaluate_eval_set_forwards_results_manager_and_app_name(mocker):
  """Results manager and resolved app_name are handed to the eval service
  (LocalEvalService), which owns persistence."""
  eval_set = SimpleNamespace(
      eval_set_id="eval_set_1",
      eval_cases=[SimpleNamespace(eval_id="case_a")],
  )

  mocker.patch.object(
      AgentEvaluator,
      "_get_agent_for_eval",
      new=AsyncMock(return_value=(mocker.Mock(), None)),
  )
  mocker.patch(
      "google.adk.evaluation.agent_evaluator.get_eval_metrics_from_config",
      return_value=[],
  )
  get_results_mock = mocker.patch.object(
      AgentEvaluator,
      "_get_eval_results_by_eval_id",
      new=AsyncMock(return_value={}),
  )

  manager = mocker.create_autospec(EvalSetResultsManager, instance=True)

  await AgentEvaluator.evaluate_eval_set(
      agent_module="my.pkg.search_agent",
      eval_set=eval_set,
      eval_config=EvalConfig(criteria={}),
      app_name="custom_app",
      eval_set_results_manager=manager,
      print_detailed_results=False,
  )

  get_results_mock.assert_awaited_once()
  kwargs = get_results_mock.await_args.kwargs
  assert kwargs["app_name"] == "custom_app"
  assert kwargs["eval_set_results_manager"] is manager


@pytest.mark.asyncio
async def test_evaluate_eval_set_persists_before_assert_failure(mocker):
  """Persistence runs inside _get_eval_results_by_eval_id, before the failure
  assertion, so failed eval runs still leave artifacts."""
  eval_set = SimpleNamespace(
      eval_set_id="eval_set_1",
      eval_cases=[SimpleNamespace(eval_id="case_a")],
  )
  eval_result = mocker.Mock(name="eval_result")

  mocker.patch.object(
      AgentEvaluator,
      "_get_agent_for_eval",
      new=AsyncMock(return_value=(mocker.Mock(), None)),
  )
  mocker.patch(
      "google.adk.evaluation.agent_evaluator.get_eval_metrics_from_config",
      return_value=[],
  )
  get_results_mock = mocker.patch.object(
      AgentEvaluator,
      "_get_eval_results_by_eval_id",
      new=AsyncMock(return_value={"case_a": [eval_result]}),
  )
  mocker.patch.object(
      AgentEvaluator,
      "_get_eval_metric_results_with_invocation",
      return_value={},
  )
  mocker.patch.object(
      AgentEvaluator,
      "_process_metrics_and_get_failures",
      return_value=["failed"],
  )

  manager = mocker.create_autospec(EvalSetResultsManager, instance=True)

  with pytest.raises(AssertionError):
    await AgentEvaluator.evaluate_eval_set(
        agent_module="pkg.search_agent",
        eval_set=eval_set,
        eval_config=EvalConfig(criteria={}),
        app_name="search_agent",
        eval_set_results_manager=manager,
        print_detailed_results=False,
    )

  get_results_mock.assert_awaited_once()
  assert (
      get_results_mock.await_args.kwargs["eval_set_results_manager"] is manager
  )


@pytest.mark.asyncio
async def test_evaluate_eval_set_requires_app_name_when_manager_given(mocker):
  manager = mocker.create_autospec(EvalSetResultsManager, instance=True)
  with pytest.raises(ValueError, match="app_name is required"):
    await AgentEvaluator.evaluate_eval_set(
        agent_module="pkg.search_agent",
        eval_set=SimpleNamespace(
            eval_set_id="eval_set_1",
            eval_cases=[SimpleNamespace(eval_id="case_a")],
        ),
        eval_config=EvalConfig(criteria={}),
        eval_set_results_manager=manager,
        print_detailed_results=False,
    )


@pytest.mark.asyncio
async def test_evaluate_requires_app_name_when_manager_given(mocker):
  manager = mocker.create_autospec(EvalSetResultsManager, instance=True)
  with pytest.raises(ValueError, match="app_name is required"):
    await AgentEvaluator.evaluate(
        agent_module="pkg.search_agent",
        eval_dataset_file_path_or_dir="some.test.json",
        eval_set_results_manager=manager,
    )


@pytest.mark.asyncio
async def test_evaluate_raises_when_no_test_files_found(tmp_path):
  empty_dir = tmp_path / "empty_evals"
  empty_dir.mkdir()
  with pytest.raises(
      ValueError,
      match=r"No `\*\.test\.json` eval files found in",
  ):
    await AgentEvaluator.evaluate(
        agent_module="pkg.search_agent",
        eval_dataset_file_path_or_dir=str(empty_dir),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("num_runs", [0, -1])
async def test_evaluate_raises_when_num_runs_less_than_one(num_runs):
  with pytest.raises(
      ValueError, match=f"`num_runs` must be at least 1, got {num_runs}."
  ):
    await AgentEvaluator.evaluate(
        agent_module="pkg.search_agent",
        eval_dataset_file_path_or_dir="some.test.json",
        num_runs=num_runs,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("parallelism", [0, -1])
async def test_evaluate_raises_when_parallelism_less_than_one(parallelism):
  """`evaluate` rejects `parallelism` values below 1 up front."""
  with pytest.raises(
      ValueError, match=f"`parallelism` must be at least 1, got {parallelism}."
  ):
    await AgentEvaluator.evaluate(
        agent_module="pkg.search_agent",
        eval_dataset_file_path_or_dir="some.test.json",
        parallelism=parallelism,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("parallelism", [0, -1])
async def test_evaluate_eval_set_raises_when_parallelism_less_than_one(
    parallelism,
):
  """`evaluate_eval_set` rejects `parallelism` values below 1 up front."""
  with pytest.raises(
      ValueError, match=f"`parallelism` must be at least 1, got {parallelism}."
  ):
    await AgentEvaluator.evaluate_eval_set(
        agent_module="pkg.search_agent",
        eval_set=_make_eval_set(),
        eval_config=EvalConfig(),
        parallelism=parallelism,
    )


def _mock_eval_service_for_parallelism(mocker):
  """Patches agent resolution and LocalEvalService to record eval configs."""
  mocker.patch.object(
      AgentEvaluator,
      "_get_agent_for_eval",
      new=mocker.AsyncMock(return_value=(mocker.MagicMock(), None)),
  )
  mock_service = mocker.MagicMock()
  mock_service.perform_inference = mocker.MagicMock(
      side_effect=_empty_async_gen
  )
  mock_service.evaluate = mocker.MagicMock(side_effect=_empty_async_gen)
  mocker.patch(
      "google.adk.evaluation.local_eval_service.LocalEvalService",
      return_value=mock_service,
  )
  return mock_service


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "live_model_config",
    [None, LiveModelConfig(timeout_seconds=600)],
    ids=["standard", "live"],
)
async def test_evaluate_eval_set_reads_parallelism_from_eval_config(
    live_model_config, mocker
):
  """`eval_config.parallelism` reaches both inference and evaluation."""
  mock_service = _mock_eval_service_for_parallelism(mocker)

  await AgentEvaluator.evaluate_eval_set(
      agent_module="pkg.search_agent",
      eval_set=_make_eval_set(),
      eval_config=EvalConfig(
          criteria={},
          parallelism=8,
          live_model_config=live_model_config,
      ),
      num_runs=1,
      print_detailed_results=False,
  )

  inference_request = mock_service.perform_inference.call_args.kwargs[
      "inference_request"
  ]
  evaluate_request = mock_service.evaluate.call_args.kwargs["evaluate_request"]
  assert inference_request.inference_config.parallelism == 8
  assert evaluate_request.evaluate_config.parallelism == 8


@pytest.mark.asyncio
async def test_evaluate_eval_set_parallelism_arg_overrides_eval_config(mocker):
  """An explicit `parallelism` argument overrides `eval_config.parallelism`."""
  mock_service = _mock_eval_service_for_parallelism(mocker)

  await AgentEvaluator.evaluate_eval_set(
      agent_module="pkg.search_agent",
      eval_set=_make_eval_set(),
      eval_config=EvalConfig(criteria={}, parallelism=8),
      num_runs=1,
      print_detailed_results=False,
      parallelism=2,
  )

  inference_request = mock_service.perform_inference.call_args.kwargs[
      "inference_request"
  ]
  evaluate_request = mock_service.evaluate.call_args.kwargs["evaluate_request"]
  assert inference_request.inference_config.parallelism == 2
  assert evaluate_request.evaluate_config.parallelism == 2


@pytest.mark.asyncio
async def test_evaluate_threads_parallelism_to_eval_service(mocker, tmp_path):
  """`evaluate` forwards `parallelism` to override `test_config.json`."""
  mock_service = _mock_eval_service_for_parallelism(mocker)
  (tmp_path / "test_config.json").write_text(
      json.dumps({"criteria": {}, "parallelism": 3}),
      encoding="utf-8",
  )
  eval_file = tmp_path / "sample.test.json"
  eval_file.write_text(
      _make_eval_set().model_dump_json(),
      encoding="utf-8",
  )

  await AgentEvaluator.evaluate(
      agent_module="pkg.search_agent",
      eval_dataset_file_path_or_dir=str(eval_file),
      num_runs=1,
      print_detailed_results=False,
      parallelism=6,
  )

  inference_request = mock_service.perform_inference.call_args.kwargs[
      "inference_request"
  ]
  evaluate_request = mock_service.evaluate.call_args.kwargs["evaluate_request"]
  assert inference_request.inference_config.parallelism == 6
  assert evaluate_request.evaluate_config.parallelism == 6


@pytest.mark.asyncio
async def test_evaluate_passes_results_manager_and_app_name(mocker, tmp_path):
  test_dir = tmp_path / "evals"
  nested_dir = test_dir / "nested"
  nested_dir.mkdir(parents=True)

  test_file_1 = test_dir / "a.test.json"
  test_file_2 = nested_dir / "b.test.json"
  test_file_1.write_text("[]", encoding="utf-8")
  test_file_2.write_text("[]", encoding="utf-8")

  eval_config = EvalConfig(criteria={})
  eval_set = SimpleNamespace(eval_set_id="eval_set_1")

  mocker.patch.object(
      AgentEvaluator, "find_config_for_test_file", return_value=eval_config
  )
  mocker.patch.object(
      AgentEvaluator,
      "_load_eval_set_from_file",
      return_value=eval_set,
  )
  evaluate_eval_set_mock = mocker.patch.object(
      AgentEvaluator,
      "evaluate_eval_set",
      new=AsyncMock(),
  )

  manager = mocker.create_autospec(EvalSetResultsManager, instance=True)

  await AgentEvaluator.evaluate(
      agent_module="pkg.search_agent",
      eval_dataset_file_path_or_dir=str(test_dir),
      app_name="custom_app",
      eval_set_results_manager=manager,
      print_detailed_results=False,
  )

  assert evaluate_eval_set_mock.await_count == 2
  for await_call in evaluate_eval_set_mock.await_args_list:
    assert await_call.kwargs["app_name"] == "custom_app"
    assert await_call.kwargs["eval_set_results_manager"] is manager

  called_paths = {
      Path(call.args[0])
      for call in AgentEvaluator.find_config_for_test_file.call_args_list
  }
  assert called_paths == {test_file_1, test_file_2}


@pytest.mark.asyncio
async def test_evaluate_eval_set_keeps_positional_print_detailed_results(
    mocker,
):
  eval_set = SimpleNamespace(
      eval_set_id="eval_set_1",
      eval_cases=[SimpleNamespace(eval_id="case_a")],
  )
  eval_result = mocker.Mock(name="eval_result")

  mocker.patch.object(
      AgentEvaluator,
      "_get_agent_for_eval",
      new=AsyncMock(return_value=(mocker.Mock(), None)),
  )
  mocker.patch(
      "google.adk.evaluation.agent_evaluator.get_eval_metrics_from_config",
      return_value=[],
  )
  mocker.patch.object(
      AgentEvaluator,
      "_get_eval_results_by_eval_id",
      new=AsyncMock(return_value={"case_a": [eval_result]}),
  )
  mocker.patch.object(
      AgentEvaluator,
      "_get_eval_metric_results_with_invocation",
      return_value={},
  )
  process_mock = mocker.patch.object(
      AgentEvaluator,
      "_process_metrics_and_get_failures",
      return_value=[],
  )

  await AgentEvaluator.evaluate_eval_set(
      "pkg.search_agent",
      eval_set,
      None,
      EvalConfig(criteria={}),
      1,
      None,
      False,
  )

  assert process_mock.call_args.kwargs["print_detailed_results"] is False


@pytest.mark.asyncio
async def test_evaluate_keeps_positional_initial_session_file_and_print_flag(
    mocker,
):
  initial_session_mock = mocker.patch.object(
      AgentEvaluator,
      "_get_initial_session",
      return_value={},
  )
  mocker.patch.object(
      AgentEvaluator,
      "find_config_for_test_file",
      return_value=EvalConfig(criteria={}),
  )
  mocker.patch.object(
      AgentEvaluator,
      "_load_eval_set_from_file",
      return_value=SimpleNamespace(eval_set_id="eval_set_1"),
  )
  evaluate_eval_set_mock = mocker.patch.object(
      AgentEvaluator,
      "evaluate_eval_set",
      new=AsyncMock(),
  )

  await AgentEvaluator.evaluate(
      "pkg.search_agent",
      "some.test.json",
      1,
      None,
      "initial.session.json",
      False,
  )

  initial_session_mock.assert_called_once_with("initial.session.json")
  evaluate_eval_set_mock.assert_awaited_once()
  assert (
      evaluate_eval_set_mock.await_args.kwargs["print_detailed_results"]
      is False
  )


@pytest.mark.parametrize(
    "print_detailed_results, score, threshold, expect_print, expected_status",
    [
        # Case 1: print_detailed_results is False. No printing should happen.
        (False, 0.9, 0.8, False, EvalStatus.PASSED),
        (False, 0.7, 0.8, False, EvalStatus.FAILED),
        # Case 2: print_detailed_results is True. Printing should happen.
        (True, 0.9, 0.8, True, EvalStatus.PASSED),
        (True, 0.7, 0.8, True, EvalStatus.FAILED),
    ],
)
def test_process_metrics_and_get_failures_printing(
    print_detailed_results,
    score,
    threshold,
    expect_print,
    expected_status,
    mocker,
):
  mock_metric_result = mocker.MagicMock()
  mock_metric_result.eval_metric_result.criterion = None
  mock_metric_result.eval_metric_result.threshold = threshold
  mock_metric_result.eval_metric_result.score = score

  eval_metric_results = {"dummy_metric": [mock_metric_result]}

  mock_print_details = mocker.patch.object(AgentEvaluator, "_print_details")

  AgentEvaluator._process_metrics_and_get_failures(
      eval_metric_results=eval_metric_results,
      print_detailed_results=print_detailed_results,
      agent_module="dummy_agent",
  )

  if expect_print:
    mock_print_details.assert_called_once_with(
        eval_metric_result_with_invocations=[mock_metric_result],
        overall_eval_status=expected_status,
        overall_score=score,
        metric_name="dummy_metric",
        threshold=threshold,
    )
  else:
    mock_print_details.assert_not_called()


def _non_utf8_default_open(file, mode="r", *args, **kwargs):
  """Emulates a platform whose default text encoding is not UTF-8.

  On such platforms (for example Windows, where the default is cp1252),
  `open()` calls that omit `encoding=` inherit that non-UTF-8 default. This
  wrapper reproduces that behaviour on any platform by falling back to ASCII
  when a text-mode open does not specify an encoding, so a missing
  `encoding="utf-8"` argument raises instead of silently depending on the
  host locale.
  """
  if "b" not in mode and "encoding" not in kwargs:
    kwargs["encoding"] = "ascii"
  return _real_open(file, mode, *args, **kwargs)


def test_load_json_reads_non_ascii_with_non_utf8_default(tmp_path, mocker):
  """`load_json` must decode eval data as UTF-8 regardless of platform locale."""
  file_path = tmp_path / "eval.json"
  file_path.write_text(
      json.dumps([{"query": _NON_ASCII_TEXT}], ensure_ascii=False),
      encoding="utf-8",
  )

  mocker.patch.object(
      agent_evaluator_module, "open", _non_utf8_default_open, create=True
  )

  assert load_json(str(file_path)) == [{"query": _NON_ASCII_TEXT}]


def test_get_initial_session_reads_non_ascii_with_non_utf8_default(
    tmp_path, mocker
):
  """`_get_initial_session` must decode the session file as UTF-8."""
  session_file = tmp_path / "initial_session.json"
  session_file.write_text(
      json.dumps({"state": {"city": _NON_ASCII_TEXT}}, ensure_ascii=False),
      encoding="utf-8",
  )

  mocker.patch.object(
      agent_evaluator_module, "open", _non_utf8_default_open, create=True
  )

  initial_session = AgentEvaluator._get_initial_session(str(session_file))

  assert initial_session == {"state": {"city": _NON_ASCII_TEXT}}


def test_migrate_eval_data_round_trips_non_ascii_with_non_utf8_default(
    tmp_path, mocker
):
  """Migration must read the old file and write the new file as UTF-8.

  This exercises both the read (`load_json`) and the write
  (`model_dump_json`) of eval data, which must stay UTF-8 consistent so that
  datasets containing non-ASCII characters survive migration on any platform.
  """
  old_eval_data_file = tmp_path / "old_format.test.json"
  old_eval_data_file.write_text(
      json.dumps(
          [{
              "query": _NON_ASCII_TEXT,
              "reference": _NON_ASCII_TEXT,
              "expected_tool_use": [],
          }],
          ensure_ascii=False,
      ),
      encoding="utf-8",
  )
  new_eval_data_file = tmp_path / "new_format.json"

  mocker.patch.object(
      agent_evaluator_module, "open", _non_utf8_default_open, create=True
  )

  AgentEvaluator.migrate_eval_data_to_new_schema(
      str(old_eval_data_file), str(new_eval_data_file)
  )

  migrated = json.loads(new_eval_data_file.read_text(encoding="utf-8"))
  assert _NON_ASCII_TEXT in json.dumps(migrated, ensure_ascii=False)


if __name__ == "__main__":
  raise SystemExit(pytest.main([__file__, "-v"]))
