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

"""Tests for simple_prompt_optimizer."""

from unittest import mock

from google.adk.agents.llm_agent import Agent
from google.adk.models.google_llm import LlmResponse
from google.adk.optimization.data_types import UnstructuredSamplingResult
from google.adk.optimization.sampler import Sampler
from google.adk.optimization.simple_prompt_optimizer import SimplePromptOptimizer
from google.adk.optimization.simple_prompt_optimizer import SimplePromptOptimizerConfig
from google.genai import types as genai_types
import pytest


@pytest.fixture
def mock_sampler() -> mock.MagicMock:
  sampler = mock.MagicMock(spec=Sampler)
  sampler.get_train_example_ids.return_value = ["1", "2", "3", "4", "5"]
  sampler.get_validation_example_ids.return_value = ["v1", "v2"]

  async def mock_sample_and_score(
      agent: Agent,
      example_set: str,
      batch: list[str] | None = None,
      capture_full_eval_data: bool = False,
  ) -> UnstructuredSamplingResult:
    # Determine the actual batch to use
    if batch is None:
      if example_set == "train":
        current_batch = sampler.get_train_example_ids()
      else:  # "validation"
        current_batch = sampler.get_validation_example_ids()
    else:
      current_batch = batch

    # Simulate better score for "improved" prompt
    if "IMPROVED" in agent.instruction:
      scores = {uid: 0.9 for uid in current_batch}
    else:
      scores = {uid: 0.5 for uid in current_batch}
    return UnstructuredSamplingResult(scores=scores)

  sampler.sample_and_score.side_effect = mock_sample_and_score
  return sampler


@pytest.fixture
def mock_llm_class() -> mock.MagicMock:
  mock_llm = mock.MagicMock()

  async def mock_generate_content_async(*args, **kwargs):
    yield LlmResponse(
        content=genai_types.Content(
            parts=[genai_types.Part(text="IMPROVED PROMPT")]
        )
    )

  mock_llm.generate_content_async.side_effect = mock_generate_content_async
  mock_class = mock.MagicMock(return_value=mock_llm)
  return mock_class


@mock.patch(
    "google.adk.optimization.simple_prompt_optimizer.LLMRegistry.resolve"
)
@pytest.mark.asyncio
async def test_simple_prompt_optimizer(
    mock_llm_resolve: mock.MagicMock,
    mock_llm_class: mock.MagicMock,
    mock_sampler: mock.MagicMock,
):
  """Test the SimplePromptOptimizer."""
  mock_llm_resolve.return_value = mock_llm_class
  config = SimplePromptOptimizerConfig(num_iterations=2, batch_size=2)
  optimizer = SimplePromptOptimizer(config)

  initial_agent = Agent(name="test_agent", instruction="Initial Prompt")
  result = await optimizer.optimize(initial_agent, mock_sampler)

  # Assertions
  assert len(result.optimized_agents) == 1
  optimized_agent = result.optimized_agents[0].optimized_agent
  assert optimized_agent.instruction == "IMPROVED PROMPT"
  assert result.optimized_agents[0].overall_score == 0.9

  # Check mock calls
  assert mock_sampler.get_train_example_ids.call_count == 1
  # 1 initial, 2 iterations, 1 final validation
  assert mock_sampler.sample_and_score.call_count == 4
  assert mock_llm_class.return_value.generate_content_async.call_count == 2


@pytest.mark.parametrize(
    ("optimizer_model", "expected_thinking_config"),
    [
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
@mock.patch(
    "google.adk.optimization.simple_prompt_optimizer.LLMRegistry.resolve"
)
async def test_default_thinking_config_follows_optimizer_model(
    mock_llm_resolve: mock.MagicMock,
    mock_llm_class: mock.MagicMock,
    mock_sampler: mock.MagicMock,
    optimizer_model: str,
    expected_thinking_config: genai_types.ThinkingConfig,
):
  """The default thinking budget is sent as level HIGH only to Gemini 4+."""
  mock_llm_resolve.return_value = mock_llm_class
  config = SimplePromptOptimizerConfig(
      optimizer_model=optimizer_model, num_iterations=1, batch_size=2
  )

  await SimplePromptOptimizer(config).optimize(
      Agent(name="test_agent", instruction="Initial Prompt"), mock_sampler
  )

  generate = mock_llm_class.return_value.generate_content_async
  request = generate.call_args.args[0]
  assert request.config.thinking_config == expected_thinking_config


@mock.patch(
    "google.adk.optimization.simple_prompt_optimizer.LLMRegistry.resolve"
)
async def test_caller_thinking_config_is_sent_as_given_on_gemini_4(
    mock_llm_resolve: mock.MagicMock,
    mock_llm_class: mock.MagicMock,
    mock_sampler: mock.MagicMock,
):
  """A caller-set thinking config reaches a Gemini 4 model unchanged."""
  mock_llm_resolve.return_value = mock_llm_class
  thinking_config = genai_types.ThinkingConfig(thinking_budget=2048)
  config = SimplePromptOptimizerConfig(
      optimizer_model="gemini-4-hydrogen",
      model_configuration=genai_types.GenerateContentConfig(
          thinking_config=thinking_config
      ),
      num_iterations=1,
      batch_size=2,
  )

  await SimplePromptOptimizer(config).optimize(
      Agent(name="test_agent", instruction="Initial Prompt"), mock_sampler
  )

  generate = mock_llm_class.return_value.generate_content_async
  request = generate.call_args.args[0]
  assert request.config.thinking_config == thinking_config


def _response(
    *texts: str,
    thought: bool = False,
    finish_reason: genai_types.FinishReason = genai_types.FinishReason.STOP,
) -> LlmResponse:
  """Builds the LlmResponse that ADK creates from a Gemini response."""
  content = None
  if texts:
    content = genai_types.Content(
        role="model",
        parts=[genai_types.Part(text=t, thought=thought) for t in texts],
    )
  return LlmResponse.create(
      genai_types.GenerateContentResponse(
          candidates=[
              genai_types.Candidate(
                  content=content, finish_reason=finish_reason
              )
          ]
      )
  )


def _sampler_with_scores(train_scores: list[float]) -> mock.MagicMock:
  """Returns a sampler whose train batches score as listed, in order."""
  sampler = mock.MagicMock(spec=Sampler)
  sampler.get_train_example_ids.return_value = ["1", "2"]
  remaining = iter(train_scores)

  async def sample_and_score(
      agent, example_set, batch=None, capture_full_eval_data=False
  ):
    score = next(remaining) if example_set == "train" else 0.5
    return UnstructuredSamplingResult(scores={"1": score})

  sampler.sample_and_score.side_effect = sample_and_score
  return sampler


@pytest.mark.parametrize(
    "empty_response",
    [
        pytest.param(
            _response(finish_reason=genai_types.FinishReason.MAX_TOKENS),
            id="token_limit",
        ),
        pytest.param(
            _response(finish_reason=genai_types.FinishReason.SAFETY),
            id="blocked",
        ),
        pytest.param(
            _response("Let me think.", thought=True), id="only_thoughts"
        ),
        pytest.param(_response("\n"), id="only_whitespace"),
    ],
)
@mock.patch(
    "google.adk.optimization.simple_prompt_optimizer.LLMRegistry.resolve"
)
async def test_response_without_prompt_text_is_not_a_candidate(
    mock_llm_resolve: mock.MagicMock,
    empty_response: LlmResponse,
):
  """An empty rewrite is skipped, and later iterations still run."""
  responses = iter([empty_response, _response("BETTER PROMPT")])

  async def generate_content_async(*args, **kwargs):
    yield next(responses)

  mock_llm_resolve.return_value.return_value.generate_content_async = (
      generate_content_async
  )
  # An empty candidate would be scored 0.9 and beat the later real one.
  sampler = _sampler_with_scores([0.1, 0.9, 0.2])

  result = await SimplePromptOptimizer(
      SimplePromptOptimizerConfig(num_iterations=2, batch_size=1)
  ).optimize(Agent(name="test_agent", instruction="Initial Prompt"), sampler)

  scored = [
      call.args[0].instruction
      for call in sampler.sample_and_score.call_args_list
  ]
  # The baseline, the one real candidate, and the final validation.
  assert scored == ["Initial Prompt", "BETTER PROMPT", "BETTER PROMPT"]
  optimized_agent = result.optimized_agents[0].optimized_agent
  assert optimized_agent.instruction == "BETTER PROMPT"


@mock.patch(
    "google.adk.optimization.simple_prompt_optimizer.LLMRegistry.resolve"
)
async def test_initial_agent_is_kept_when_no_prompt_text_is_ever_returned(
    mock_llm_resolve: mock.MagicMock,
):
  """The initial instruction survives an optimizer model that always fails."""

  async def generate_content_async(*args, **kwargs):
    yield _response(finish_reason=genai_types.FinishReason.MAX_TOKENS)

  mock_llm_resolve.return_value.return_value.generate_content_async = (
      generate_content_async
  )

  result = await SimplePromptOptimizer(
      SimplePromptOptimizerConfig(num_iterations=3, batch_size=1)
  ).optimize(
      Agent(name="test_agent", instruction="Initial Prompt"),
      _sampler_with_scores([0.1, 0.9, 0.9, 0.9]),
  )

  optimized_agent = result.optimized_agents[0].optimized_agent
  assert optimized_agent.instruction == "Initial Prompt"
