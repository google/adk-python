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

from collections.abc import AsyncGenerator
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time
from typing import Any

from google.adk.agents.llm_agent import LlmAgent
from google.adk.errors.not_found_error import NotFoundError
from google.adk.evaluation._eval_set_results_manager_utils import _sanitize_eval_set_result_name
from google.adk.evaluation.base_eval_service import EvaluateConfig
from google.adk.evaluation.base_eval_service import EvaluateRequest
from google.adk.evaluation.base_eval_service import InferenceResult
from google.adk.evaluation.base_eval_service import InferenceStatus
from google.adk.evaluation.eval_case import Invocation
from google.adk.evaluation.eval_config import EvalConfig
from google.adk.evaluation.eval_config import get_eval_metrics_from_config
from google.adk.evaluation.eval_metrics import JudgeModelOptions
from google.adk.evaluation.eval_metrics import LlmAsAJudgeCriterion
from google.adk.evaluation.eval_result import EvalCaseResult
from google.adk.evaluation.eval_result import EvalSetResult
from google.adk.evaluation.eval_result import MethodResult
from google.adk.evaluation.eval_result import MultiRunCaseSummary
from google.adk.evaluation.eval_set import EvalCase
from google.adk.evaluation.evaluator import EvalStatus
from google.adk.evaluation.in_memory_eval_sets_manager import InMemoryEvalSetsManager
from google.adk.evaluation.local_eval_service import LocalEvalService
from google.adk.evaluation.local_eval_set_results_manager import _ADK_EVAL_HISTORY_DIR
from google.adk.evaluation.local_eval_set_results_manager import _EVAL_SET_RESULT_FILE_EXTENSION
from google.adk.evaluation.local_eval_set_results_manager import LocalEvalSetResultsManager
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types as genai_types
from pydantic import Field
from pydantic import PrivateAttr
import pytest


class TestLocalEvalSetResultsManager:

  @pytest.fixture(autouse=True)
  def setup(self):
    self.temp_dir = tempfile.mkdtemp()
    self.agents_dir = os.path.join(self.temp_dir, "agents")
    os.makedirs(self.agents_dir)
    self.manager = LocalEvalSetResultsManager(self.agents_dir)
    self.app_name = "test_app"
    self.eval_set_id = "test_eval_set"
    self.eval_case_results = [
        EvalCaseResult(
            eval_set_file="test_file",
            eval_set_id=self.eval_set_id,
            eval_id="case1",
            final_eval_status=EvalStatus.PASSED,
            eval_metric_results=[],
            overall_eval_metric_results=[],
            eval_metric_result_per_invocation=[],
            session_id="session1",
        )
    ]
    self.timestamp = time.time()  # Store the timestamp
    self.eval_set_result_id = (
        self.app_name + "_" + self.eval_set_id + "_" + str(self.timestamp)
    )
    self.eval_set_result_name = _sanitize_eval_set_result_name(
        self.eval_set_result_id
    )
    self.eval_set_result = EvalSetResult(
        eval_set_result_id=self.eval_set_result_id,
        eval_set_result_name=self.eval_set_result_name,
        eval_set_id=self.eval_set_id,
        eval_case_results=self.eval_case_results,
        creation_timestamp=self.timestamp,
    )
    yield
    shutil.rmtree(self.temp_dir)

  def test_save_eval_set_result(self, mocker):
    mock_time = mocker.patch("time.time")
    mock_time.return_value = self.timestamp
    self.manager.save_eval_set_result(
        self.app_name, self.eval_set_id, self.eval_case_results
    )
    eval_history_dir = os.path.join(
        self.agents_dir, self.app_name, _ADK_EVAL_HISTORY_DIR
    )
    expected_file_path = os.path.join(
        eval_history_dir,
        self.eval_set_result_name + _EVAL_SET_RESULT_FILE_EXTENSION,
    )
    assert os.path.exists(expected_file_path)
    with open(expected_file_path, "r") as f:
      actual_eval_set_result_data = json.load(f)

    # Verify the file contains a proper JSON object (not double-encoded)
    # Use mode='json' to serialize enums to their values for comparison
    expected_eval_set_result_data = self.eval_set_result.model_dump(mode="json")
    assert expected_eval_set_result_data == actual_eval_set_result_data

  @pytest.mark.parametrize("app_name", ["", ".", "..", "foo/bar", "foo\\bar"])
  def test_save_eval_set_result_rejects_invalid_app_name(self, app_name):
    with pytest.raises(ValueError):
      self.manager.save_eval_set_result(
          app_name, self.eval_set_id, self.eval_case_results
      )

  @pytest.mark.parametrize(
      "eval_set_id", ["", ".", "..", "foo/bar", "foo\\bar"]
  )
  def test_save_eval_set_result_rejects_invalid_eval_set_id(self, eval_set_id):
    with pytest.raises(ValueError):
      self.manager.save_eval_set_result(
          self.app_name, eval_set_id, self.eval_case_results
      )

  def test_get_eval_set_result(self, mocker):
    mock_time = mocker.patch("time.time")
    mock_time.return_value = self.timestamp
    self.manager.save_eval_set_result(
        self.app_name, self.eval_set_id, self.eval_case_results
    )
    retrieved_result = self.manager.get_eval_set_result(
        self.app_name, self.eval_set_result_name
    )
    assert retrieved_result == self.eval_set_result

  @pytest.mark.parametrize("app_name", ["", ".", "..", "foo/bar", "foo\\bar"])
  def test_get_eval_set_result_rejects_invalid_app_name(self, app_name):
    with pytest.raises(ValueError):
      self.manager.get_eval_set_result(app_name, self.eval_set_result_name)

  @pytest.mark.parametrize(
      "eval_set_result_id", ["", ".", "..", "foo/bar", "foo\\bar"]
  )
  def test_get_eval_set_result_rejects_invalid_eval_set_result_id(
      self, eval_set_result_id
  ):
    with pytest.raises(ValueError):
      self.manager.get_eval_set_result(self.app_name, eval_set_result_id)

  def test_get_eval_set_result_double_encoded_legacy(self):
    eval_history_dir = os.path.join(
        self.agents_dir, self.app_name, _ADK_EVAL_HISTORY_DIR
    )
    os.makedirs(eval_history_dir, exist_ok=True)
    eval_set_result_file_path = os.path.join(
        eval_history_dir,
        self.eval_set_result_name + _EVAL_SET_RESULT_FILE_EXTENSION,
    )
    double_encoded_json = json.dumps(self.eval_set_result.model_dump_json())
    with open(eval_set_result_file_path, "w", encoding="utf-8") as f:
      f.write(double_encoded_json)

    retrieved_result = self.manager.get_eval_set_result(
        self.app_name, self.eval_set_result_name
    )
    assert retrieved_result == self.eval_set_result

  def test_get_eval_set_result_not_found(self, mocker):
    mock_time = mocker.patch("time.time")
    mock_time.return_value = self.timestamp

    with pytest.raises(NotFoundError) as e:
      self.manager.get_eval_set_result(self.app_name, "non_existent_id")

  def test_list_eval_set_results(self, mocker):
    mock_time = mocker.patch("time.time")
    mock_time.return_value = self.timestamp
    # Save two eval set results for the same app
    self.manager.save_eval_set_result(
        self.app_name, self.eval_set_id, self.eval_case_results
    )
    timestamp2 = time.time() + 1
    mock_time.return_value = timestamp2
    eval_set_result_id2 = (
        self.app_name + "_" + self.eval_set_id + "_" + str(timestamp2)
    )
    eval_set_result_name2 = _sanitize_eval_set_result_name(eval_set_result_id2)
    eval_case_results2 = [
        EvalCaseResult(
            eval_set_file="test_file",
            eval_set_id=self.eval_set_id,
            eval_id="case2",
            final_eval_status=EvalStatus.FAILED,
            eval_metric_results=[],
            overall_eval_metric_results=[],
            eval_metric_result_per_invocation=[],
            session_id="session2",
        )
    ]
    self.manager.save_eval_set_result(
        self.app_name, self.eval_set_id, eval_case_results2
    )

    # Save one eval set result for a different app
    app_name2 = "another_app"
    timestamp3 = time.time() + 2
    mock_time.return_value = timestamp3

    self.manager.save_eval_set_result(
        app_name2, self.eval_set_id, self.eval_case_results
    )

    results = self.manager.list_eval_set_results(self.app_name)
    expected_result = [self.eval_set_result_name, eval_set_result_name2]
    assert set(results) == set(expected_result)

  def test_list_eval_set_results_empty(self):
    # No eval set results saved for the app
    results = self.manager.list_eval_set_results(self.app_name)
    assert results == []

  def test_save_and_get_eval_set_result_with_multi_run_case_summaries(
      self, mocker
  ):
    """Multi-run case summaries round-trip through local eval history JSON."""
    mock_time = mocker.patch("time.time")
    mock_time.return_value = self.timestamp
    summaries = [
        MultiRunCaseSummary(
            eval_set_id=self.eval_set_id,
            eval_id="case1",
            final_eval_status=EvalStatus.PASSED,
            num_runs=2,
            passed_runs=1,
            failed_runs=1,
            pass_rate=0.5,
            metric_methods={
                "response_match_score": MethodResult(
                    name="mean_over_invocations",
                    value=0.8,
                    threshold=0.8,
                    status=EvalStatus.PASSED,
                )
            },
        )
    ]

    self.manager.save_eval_set_result(
        self.app_name,
        self.eval_set_id,
        self.eval_case_results,
        multi_run_case_summaries=summaries,
    )
    retrieved = self.manager.get_eval_set_result(
        self.app_name, self.eval_set_result_name
    )

    assert retrieved.multi_run_case_summaries == summaries

  def test_listing_only_direct_result_suffixes(self, tmp_path: Path) -> None:
    history = tmp_path / "app" / ".adk" / "eval_history"
    history.mkdir(parents=True)
    for name in [
        "real.evalset_result.json",
        "README.txt",
        "almost.evalset_result.json.bak",
    ]:
      (history / name).write_text("{}")
    nested = history / "nested"
    nested.mkdir()
    (nested / "ghost.evalset_result.json").write_text("{}")
    backup = history.with_name("eval_history_backup")
    backup.mkdir()
    (backup / "ghost.evalset_result.json").write_text("{}")

    results = LocalEvalSetResultsManager(str(tmp_path)).list_eval_set_results(
        "app"
    )

    assert results == ["real"]


class _CustomJudgeGatewayLlm(BaseLlm):
  """Unregistered BaseLlm carrying secrets and unpicklable state."""

  api_key: str = "do-not-serialize-me"
  client: Any = Field(default_factory=object)
  _lock: Any = PrivateAttr(default_factory=threading.Lock)

  async def generate_content_async(
      self, llm_request: LlmRequest, stream: bool = False
  ) -> AsyncGenerator[LlmResponse, None]:
    del llm_request, stream
    yield LlmResponse(
        content=genai_types.Content(
            parts=[
                genai_types.Part(
                    text=(
                        '{"reasoning": "ok",'
                        ' "is_the_agent_response_valid": "valid"}'
                    )
                )
            ]
        )
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("use_raw_dict", [False, True])
async def test_local_eval_service_persists_and_reloads_base_llm_judge(
    tmp_path, mocker, use_raw_dict
):
  """LocalEvalService grades with a BaseLlm, persists cleanly, and reloads."""
  mocker.patch(
      "google.adk.evaluation.llm_as_judge.LLMRegistry",
      side_effect=AssertionError("LLMRegistry should not be called"),
  )
  custom_llm = _CustomJudgeGatewayLlm(
      model="unregistered-gateway/e2e-judge-v1",
      api_key="do-not-serialize-me",
  )
  if use_raw_dict:
    criterion = {
        "threshold": 0.5,
        "judge_model_options": {
            "judge_model": custom_llm,
            "num_samples": 1,
        },
    }
  else:
    criterion = LlmAsAJudgeCriterion(
        threshold=0.5,
        judge_model_options=JudgeModelOptions(
            judge_model=custom_llm,
            num_samples=1,
        ),
    )
  eval_config = EvalConfig(criteria={"final_response_match_v2": criterion})
  eval_metrics = [
      m
      for m in get_eval_metrics_from_config(eval_config)
      if m.metric_name == "final_response_match_v2"
  ]

  app_name = "test_app"
  eval_set_id = "eval_set_1"
  eval_case_id = "case_1"
  invocation = Invocation(
      invocation_id="inv-1",
      user_content=genai_types.Content(parts=[genai_types.Part(text="hi")]),
      final_response=genai_types.Content(
          parts=[genai_types.Part(text="hello")]
      ),
  )
  eval_sets_manager = InMemoryEvalSetsManager()
  eval_sets_manager.create_eval_set(app_name=app_name, eval_set_id=eval_set_id)
  eval_sets_manager.add_eval_case(
      app_name=app_name,
      eval_set_id=eval_set_id,
      eval_case=EvalCase(eval_id=eval_case_id, conversation=[invocation]),
  )
  results_manager = LocalEvalSetResultsManager(agents_dir=str(tmp_path))
  service = LocalEvalService(
      root_agent=LlmAgent(name="test_agent", model=custom_llm),
      eval_sets_manager=eval_sets_manager,
      eval_set_results_manager=results_manager,
  )
  request = EvaluateRequest(
      inference_results=[
          InferenceResult(
              app_name=app_name,
              eval_set_id=eval_set_id,
              eval_case_id=eval_case_id,
              session_id="session-1",
              inferences=[invocation],
              status=InferenceStatus.SUCCESS,
          )
      ],
      evaluate_config=EvaluateConfig(eval_metrics=eval_metrics),
  )

  case_results = [res async for res in service.evaluate(request)]

  assert len(case_results) == 1
  assert case_results[0].final_eval_status == EvalStatus.PASSED

  result_ids = results_manager.list_eval_set_results(app_name=app_name)
  assert len(result_ids) == 1
  saved_files = list(tmp_path.rglob("*.evalset_result.json"))
  assert len(saved_files) == 1
  raw_json = saved_files[0].read_text(encoding="utf-8")
  assert "unregistered-gateway/e2e-judge-v1" in raw_json
  assert "do-not-serialize-me" not in raw_json

  reloaded_set_result = results_manager.get_eval_set_result(
      app_name=app_name,
      eval_set_result_id=result_ids[0],
  )
  reloaded_case = reloaded_set_result.eval_case_results[0]
  overall_criterion = LlmAsAJudgeCriterion.model_validate(
      reloaded_case.overall_eval_metric_results[0].criterion.model_dump()
  )
  per_inv_criterion = LlmAsAJudgeCriterion.model_validate(
      reloaded_case.eval_metric_result_per_invocation[0]
      .eval_metric_results[0]
      .criterion.model_dump()
  )
  assert (
      overall_criterion.judge_model_options.judge_model
      == "unregistered-gateway/e2e-judge-v1"
  )
  assert (
      per_inv_criterion.judge_model_options.judge_model
      == "unregistered-gateway/e2e-judge-v1"
  )
