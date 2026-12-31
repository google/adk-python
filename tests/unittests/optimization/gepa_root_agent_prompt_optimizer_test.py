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
import sys
import types
import warnings

from google.adk.agents.llm_agent import Agent
from google.adk.features import _feature_registry
from google.adk.features import FeatureName
from google.adk.features import override_feature_enabled
from google.adk.models.llm_response import LlmResponse
from google.adk.models.registry import LLMRegistry
from google.adk.optimization.data_types import UnstructuredSamplingResult
from google.adk.optimization.gepa_root_agent_prompt_optimizer import _create_agent_gepa_adapter_class
from google.adk.optimization.gepa_root_agent_prompt_optimizer import GEPARootAgentPromptOptimizer
from google.adk.optimization.gepa_root_agent_prompt_optimizer import GEPARootAgentPromptOptimizerConfig
from google.adk.optimization.sampler import Sampler
from google.genai import types as genai_types
import pytest


class MockEvaluationBatch:

  def __init__(self, outputs, scores, trajectories):
    self.outputs = outputs
    self.scores = scores
    self.trajectories = trajectories


class MockGEPAAdapter:
  """Mock that supports generic type hints."""

  def __class_getitem__(cls, item):
    return cls


@pytest.fixture(name="mock_gepa")
def fixture_mock_gepa(mocker):
  # mock gepa before it gets imported by the optimizer module
  mock_gepa_module = mocker.MagicMock()
  mock_gepa_adapter = mocker.MagicMock()

  mock_gepa_adapter.EvaluationBatch = MockEvaluationBatch
  mock_gepa_adapter.GEPAAdapter = MockGEPAAdapter
  mock_gepa_api = types.ModuleType("gepa.api")
  mock_gepa_api.optimize = mock_gepa_module.optimize

  mock_gepa_module.core = mocker.MagicMock()
  mock_gepa_module.core.adapter = mock_gepa_adapter

  mocker.patch.dict(
      sys.modules,
      {
          "gepa": mock_gepa_module,
          "gepa.api": mock_gepa_api,
          "gepa.core": mock_gepa_module.core,
          "gepa.core.adapter": mock_gepa_adapter,
      },
  )
  return mock_gepa_module


@pytest.fixture
def mock_sampler(mocker):
  sampler = mocker.MagicMock(spec=Sampler)
  sampler.get_train_example_ids.return_value = ["train1", "train2"]
  sampler.get_validation_example_ids.return_value = ["val1", "val2"]
  return sampler


@pytest.fixture
def mock_agent(mocker):
  agent = mocker.MagicMock(spec=Agent)
  agent.max_parallel_workers = None
  agent.instruction = "Initial instruction"
  agent.sub_agents = {}
  agent.mode = None
  agent.clone.return_value = agent
  return agent


def test_adapter_init(mock_gepa, mock_sampler, mock_agent):
  del mock_gepa  # only needed to mock gepa in background
  loop = asyncio.new_event_loop()
  _AdapterClass = _create_agent_gepa_adapter_class()
  adapter = _AdapterClass(mock_agent, mock_sampler, loop)
  assert adapter._initial_agent == mock_agent
  assert adapter._sampler == mock_sampler
  assert adapter._main_loop == loop
  assert adapter._train_example_ids == {"train1", "train2"}
  assert adapter._validation_example_ids == {"val1", "val2"}
  loop.close()


def test_adapter_evaluate_train(mocker, mock_gepa, mock_sampler, mock_agent):
  del mock_gepa  # only needed to mock gepa in background
  loop = mocker.MagicMock(spec=asyncio.AbstractEventLoop)
  _AdapterClass = _create_agent_gepa_adapter_class()
  adapter = _AdapterClass(mock_agent, mock_sampler, loop)

  candidate = {"agent_prompt": "New prompt"}
  batch = ["train1"]

  # mock the future returned by run_coroutine_threadsafe
  mock_future = mocker.MagicMock()
  expected_result = UnstructuredSamplingResult(
      scores={"train1": 0.8},
      data={"train1": {"output": "result"}},
  )
  mock_future.result.return_value = expected_result

  mock_rct = mocker.patch(
      "asyncio.run_coroutine_threadsafe", return_value=mock_future
  )
  eval_batch = adapter.evaluate(batch, candidate, capture_traces=True)

  mock_rct.assert_called_once()
  mock_sampler.sample_and_score.assert_called_once_with(
      mocker.ANY,
      example_set="train",
      batch=batch,
      capture_full_eval_data=True,
  )

  mock_agent.clone.assert_called_once_with(update={"instruction": "New prompt"})

  assert isinstance(eval_batch, MockEvaluationBatch)
  assert eval_batch.scores == [0.8]
  assert eval_batch.outputs == [{"output": "result"}]
  assert eval_batch.trajectories == [{"output": "result"}]


def test_adapter_evaluate_validation(
    mocker, mock_gepa, mock_sampler, mock_agent
):
  del mock_gepa  # only needed to mock gepa in background
  loop = mocker.MagicMock(spec=asyncio.AbstractEventLoop)
  _AdapterClass = _create_agent_gepa_adapter_class()
  adapter = _AdapterClass(mock_agent, mock_sampler, loop)

  candidate = {"agent_prompt": "New prompt"}
  batch = ["val1"]

  mock_future = mocker.MagicMock()
  expected_result = UnstructuredSamplingResult(scores={"val1": 0.5}, data={})
  mock_future.result.return_value = expected_result

  mocker.patch("asyncio.run_coroutine_threadsafe", return_value=mock_future)
  adapter.evaluate(batch, candidate)

  mock_sampler.sample_and_score.assert_called_once_with(
      mocker.ANY,
      example_set="validation",
      batch=batch,
      capture_full_eval_data=False,
  )


def test_adapter_evaluate_missing_example_id_in_scores(
    mocker, mock_gepa, mock_sampler, mock_agent, caplog
):
  del mock_gepa  # only needed to mock gepa in background
  loop = mocker.MagicMock(spec=asyncio.AbstractEventLoop)
  _AdapterClass = _create_agent_gepa_adapter_class()
  adapter = _AdapterClass(mock_agent, mock_sampler, loop)

  candidate = {"agent_prompt": "New prompt"}
  batch = ["train1", "train2"]

  mock_future = mocker.MagicMock()
  expected_result = UnstructuredSamplingResult(
      scores={"train1": 0.8},
      data={"train1": {"output": "result"}},
  )
  mock_future.result.return_value = expected_result

  mocker.patch("asyncio.run_coroutine_threadsafe", return_value=mock_future)
  with caplog.at_level("WARNING"):
    eval_batch = adapter.evaluate(batch, candidate, capture_traces=True)

  assert isinstance(eval_batch, MockEvaluationBatch)
  assert eval_batch.scores == [0.8, 0.0]
  assert eval_batch.outputs == [{"output": "result"}, {}]
  assert eval_batch.trajectories == [{"output": "result"}, {}]
  assert (
      "Example train2 missing from sampling result; scoring it 0.0."
      in caplog.text
  )


def test_adapter_make_reflective_dataset(
    mocker, mock_gepa, mock_sampler, mock_agent
):
  del mock_gepa  # only needed to mock gepa in background
  loop = mocker.MagicMock(spec=asyncio.AbstractEventLoop)
  _AdapterClass = _create_agent_gepa_adapter_class()
  adapter = _AdapterClass(mock_agent, mock_sampler, loop)

  candidate = {"agent_prompt": "Prompt"}
  eval_batch = MockEvaluationBatch(
      outputs=[{"o": 1}, {"o": 2}],
      scores=[0.9, 0.1],
      trajectories=[{"t": 1}, {"t": 2}],
  )
  components = ["component1"]

  dataset = adapter.make_reflective_dataset(candidate, eval_batch, components)

  assert "component1" in dataset
  assert len(dataset["component1"]) == 2
  assert dataset["component1"][0] == {
      "agent_prompt": "Prompt",
      "score": 0.9,
      "eval_data": {"t": 1},
  }
  assert dataset["component1"][1] == {
      "agent_prompt": "Prompt",
      "score": 0.1,
      "eval_data": {"t": 2},
  }


def test_adapter_rejects_missing_trajectories(
    mocker, mock_gepa, mock_sampler, mock_agent
):
  del mock_gepa
  adapter_class = _create_agent_gepa_adapter_class()
  adapter = adapter_class(
      mock_agent,
      mock_sampler,
      mocker.MagicMock(spec=asyncio.AbstractEventLoop),
  )
  eval_batch = MockEvaluationBatch(outputs=[], scores=[], trajectories=None)

  with pytest.raises(ValueError, match="without captured trajectories"):
    adapter.make_reflective_dataset({}, eval_batch, [])


@pytest.mark.asyncio
async def test_optimize(mocker, mock_gepa, mock_sampler, mock_agent):
  config = GEPARootAgentPromptOptimizerConfig()
  optimizer = GEPARootAgentPromptOptimizer(config)

  # mock LLM
  mock_llm_class = mocker.MagicMock()
  mock_llm = mocker.MagicMock()
  mock_llm_class.return_value = mock_llm
  optimizer._llm_class = mock_llm_class

  # mock gepa.optimize return value
  mock_gepa_result = mocker.MagicMock()
  mock_gepa_result.candidates = [{"agent_prompt": "Optimized instruction"}]
  mock_gepa_result.val_aggregate_scores = [0.95]
  mock_gepa_result.to_dict.return_value = {"full": "result"}
  mock_gepa.optimize.return_value = mock_gepa_result

  result = await optimizer.optimize(mock_agent, mock_sampler)

  mock_gepa.optimize.assert_called_once()
  call_kwargs = mock_gepa.optimize.call_args[1]

  assert call_kwargs["seed_candidate"] == {
      "agent_prompt": "Initial instruction"
  }
  assert call_kwargs["trainset"] == ["train1", "train2"]
  assert call_kwargs["valset"] == ["val1", "val2"]

  assert len(result.optimized_agents) == 1
  assert result.optimized_agents[0].overall_score == 0.95
  mock_agent.clone.assert_called_with(
      update={"instruction": "Optimized instruction"}
  )
  assert result.gepa_result == {"full": "result"}


@pytest.mark.asyncio
async def test_optimize_logs_warning_on_overlapping_ids(
    mocker, mock_gepa, mock_sampler, mock_agent
):
  # Setup overlapping IDs
  mock_sampler.get_train_example_ids.return_value = ["id1", "id2"]
  mock_sampler.get_validation_example_ids.return_value = ["id2", "id3"]

  config = GEPARootAgentPromptOptimizerConfig()
  optimizer = GEPARootAgentPromptOptimizer(config)

  # Mock LLM class
  mock_llm_class = mocker.MagicMock()
  optimizer._llm_class = mock_llm_class

  # Mock gepa.optimize return value
  mock_gepa_result = mocker.MagicMock()
  mock_gepa_result.candidates = []
  mock_gepa_result.val_aggregate_scores = []
  mock_gepa_result.to_dict.return_value = {}
  mock_gepa.optimize.return_value = mock_gepa_result

  mock_logger = mocker.patch(
      "google.adk.optimization.gepa_root_agent_prompt_optimizer._logger"
  )

  # Run optimization
  await optimizer.optimize(mock_agent, mock_sampler)

  # Verify warning
  mock_logger.warning.assert_called_with(
      "The training and validation example UIDs overlap. This WILL cause"
      " aliasing issues unless each common UID refers to the same example"
      " in both sets."
  )


@pytest.mark.parametrize(
    ("optimizer_model", "expected_thinking_config"),
    [
        (
            Agent.DEFAULT_MODEL,
            genai_types.ThinkingConfig(
                include_thoughts=True,
                thinking_level=genai_types.ThinkingLevel.HIGH,
            ),
        ),
        (
            "gemini-4-hydrogen",
            genai_types.ThinkingConfig(
                include_thoughts=True,
                thinking_level=genai_types.ThinkingLevel.HIGH,
            ),
        ),
        (
            "gemini-2.5-pro",
            genai_types.ThinkingConfig(
                include_thoughts=True, thinking_budget=10240
            ),
        ),
        (
            "claude-sonnet-4-5",
            genai_types.ThinkingConfig(
                include_thoughts=True, thinking_budget=10240
            ),
        ),
    ],
)
async def test_default_thinking_config_follows_optimizer_model(
    mocker,
    mock_gepa,
    mock_sampler,
    mock_agent,
    optimizer_model,
    expected_thinking_config,
):
  """Reflection sends the default budget as level HIGH only to Gemini 3+."""
  llm = mocker.MagicMock()

  async def generate_content_async(llm_request):
    del llm_request
    yield LlmResponse(
        content=genai_types.Content(parts=[genai_types.Part(text="New prompt")])
    )

  llm.generate_content_async.side_effect = generate_content_async
  mocker.patch.object(
      LLMRegistry, "resolve", return_value=mocker.MagicMock(return_value=llm)
  )
  gepa_result = mocker.MagicMock()
  gepa_result.candidates = []
  gepa_result.val_aggregate_scores = []
  gepa_result.to_dict.return_value = {}

  def run_gepa(**kwargs):
    kwargs["reflection_lm"]("Improve the prompt.")
    return gepa_result

  mock_gepa.optimize.side_effect = run_gepa
  optimizer = GEPARootAgentPromptOptimizer(
      GEPARootAgentPromptOptimizerConfig(optimizer_model=optimizer_model)
  )

  await optimizer.optimize(mock_agent, mock_sampler)

  request = llm.generate_content_async.call_args.args[0]
  assert request.config.thinking_config == expected_thinking_config


def test_gepa_root_agent_prompt_optimizer_warns_when_enabled(monkeypatch):
  """Constructing the optimizer warns under FeatureName.GEPA_OPTIMIZER."""
  monkeypatch.delenv(
      "ADK_SUPPRESS_EXPERIMENTAL_FEATURE_WARNINGS", raising=False
  )
  monkeypatch.delenv("ADK_ENABLE_GEPA_OPTIMIZER", raising=False)
  monkeypatch.delenv("ADK_DISABLE_GEPA_OPTIMIZER", raising=False)
  monkeypatch.setattr(_feature_registry, "_WARNED_FEATURES", set())
  monkeypatch.setattr(_feature_registry, "_FEATURE_OVERRIDES", {})

  with warnings.catch_warnings(record=True) as recorded:
    warnings.simplefilter("always")
    GEPARootAgentPromptOptimizer(GEPARootAgentPromptOptimizerConfig())

  messages = [str(w.message) for w in recorded]
  assert "[EXPERIMENTAL] feature GEPA_OPTIMIZER is enabled." in messages


def test_gepa_root_agent_prompt_optimizer_raises_when_disabled(monkeypatch):
  """Setting ADK_DISABLE_GEPA_OPTIMIZER blocks construction."""
  monkeypatch.delenv("ADK_ENABLE_GEPA_OPTIMIZER", raising=False)
  monkeypatch.setenv("ADK_DISABLE_GEPA_OPTIMIZER", "1")
  monkeypatch.setattr(_feature_registry, "_FEATURE_OVERRIDES", {})

  with pytest.raises(RuntimeError, match="GEPA_OPTIMIZER"):
    GEPARootAgentPromptOptimizer(GEPARootAgentPromptOptimizerConfig())


def test_gepa_root_agent_prompt_optimizer_raises_when_overridden_disabled(
    monkeypatch,
):
  """Disabling GEPA_OPTIMIZER programmatically blocks construction."""
  monkeypatch.setenv("ADK_ENABLE_GEPA_OPTIMIZER", "1")
  monkeypatch.setattr(_feature_registry, "_FEATURE_OVERRIDES", {})
  override_feature_enabled(FeatureName.GEPA_OPTIMIZER, False)

  with pytest.raises(RuntimeError, match="GEPA_OPTIMIZER"):
    GEPARootAgentPromptOptimizer(GEPARootAgentPromptOptimizerConfig())
