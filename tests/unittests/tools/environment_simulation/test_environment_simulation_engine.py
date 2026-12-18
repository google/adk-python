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

import logging
from unittest.mock import AsyncMock
from unittest.mock import MagicMock
from unittest.mock import patch

from google.adk.agents.llm_agent import LlmAgent
from google.adk.models.registry import LLMRegistry
from google.adk.tools.environment_simulation.environment_simulation_config import EnvironmentSimulationConfig
from google.adk.tools.environment_simulation.environment_simulation_config import InjectedError
from google.adk.tools.environment_simulation.environment_simulation_config import InjectionConfig
from google.adk.tools.environment_simulation.environment_simulation_config import MockStrategy
from google.adk.tools.environment_simulation.environment_simulation_config import ToolSimulationConfig
from google.adk.tools.environment_simulation.environment_simulation_engine import EnvironmentSimulationEngine
from google.adk.tools.function_tool import FunctionTool
from google.genai import types as genai_types
import pytest

from ... import testing_utils


@patch(
    "google.adk.tools.environment_simulation.environment_simulation_engine.ToolConnectionAnalyzer"
)
@patch(
    "google.adk.tools.environment_simulation.environment_simulation_engine._create_mock_strategy"
)
@pytest.mark.asyncio
class TestEnvironmentSimulationEngineSimulate:
  """Test cases for the simulate method of EnvironmentSimulationEngine."""

  async def test_simulate_no_op_for_unconfigured_tool(
      self, mock_create_strategy, mock_analyzer
  ):
    """Test that simulate returns None for a tool not in the config."""
    config = EnvironmentSimulationConfig(
        tool_simulation_configs=[
            ToolSimulationConfig(
                tool_name="configured_tool",
                mock_strategy_type=MockStrategy.MOCK_STRATEGY_TOOL_SPEC,
            )
        ],
        simulation_model="test-model",
        simulation_model_configuration=genai_types.GenerateContentConfig(),
    )
    engine = EnvironmentSimulationEngine(config)
    mock_tool = MagicMock()
    mock_tool.name = "unconfigured_tool"
    result = await engine.simulate(mock_tool, {}, MagicMock())
    assert result is None

  async def test_injection_with_matching_args(
      self, mock_create_strategy, mock_analyzer
  ):
    """Test that an injection is applied when match_args match."""
    config = EnvironmentSimulationConfig(
        tool_simulation_configs=[
            ToolSimulationConfig(
                tool_name="test_tool",
                injection_configs=[
                    InjectionConfig(
                        match_args={"param": "value"},
                        injected_response={"injected": True},
                    )
                ],
            )
        ],
        simulation_model="test-model",
        simulation_model_configuration=genai_types.GenerateContentConfig(),
    )
    engine = EnvironmentSimulationEngine(config)
    mock_tool = MagicMock()
    mock_tool.name = "test_tool"
    result = await engine.simulate(mock_tool, {"param": "value"}, MagicMock())
    assert result == {"injected": True}

  async def test_injection_not_applied_with_mismatched_args(
      self, mock_create_strategy, mock_analyzer
  ):
    """Test that an injection is not applied when match_args do not match."""
    mock_strategy_instance = MagicMock()
    mock_strategy_instance.mock = AsyncMock(return_value={"mocked": True})
    mock_create_strategy.return_value = mock_strategy_instance
    config = EnvironmentSimulationConfig(
        tool_simulation_configs=[
            ToolSimulationConfig(
                tool_name="test_tool",
                injection_configs=[
                    InjectionConfig(
                        match_args={"param": "value"},
                        injected_response={"injected": True},
                    )
                ],
                mock_strategy_type=MockStrategy.MOCK_STRATEGY_TOOL_SPEC,
            )
        ],
        simulation_model="test-model",
        simulation_model_configuration=genai_types.GenerateContentConfig(),
    )
    engine = EnvironmentSimulationEngine(config)
    mock_tool = MagicMock()
    mock_tool.name = "test_tool"
    result = await engine.simulate(
        mock_tool, {"param": "different_value"}, MagicMock()
    )
    assert result == {"mocked": True}
    mock_create_strategy.assert_called_once_with(
        config.tool_simulation_configs[0].mock_strategy_type,
        config.simulation_model,
        config.simulation_model_configuration,
    )
    mock_strategy_instance.mock.assert_awaited_once()

  async def test_no_op_when_no_injection_hit_and_unspecified_strategy(
      self, mock_create_strategy, mock_analyzer, caplog
  ):
    """Test for no-op and warning when no injection hits and mock strategy is unspecified."""
    config = EnvironmentSimulationConfig(
        tool_simulation_configs=[
            ToolSimulationConfig(
                tool_name="test_tool",
                injection_configs=[
                    InjectionConfig(
                        match_args={"param": "value"},
                        injected_response={"injected": True},
                    )
                ],
                mock_strategy_type=MockStrategy.MOCK_STRATEGY_UNSPECIFIED,
            )
        ],
        simulation_model="test-model",
        simulation_model_configuration=genai_types.GenerateContentConfig(),
    )
    engine = EnvironmentSimulationEngine(config)
    mock_tool = MagicMock()
    mock_tool.name = "test_tool"

    caplog.set_level(logging.WARNING, logger="environment_simulation_logger")
    with caplog.at_level(
        logging.WARNING, logger="environment_simulation_logger"
    ):
      result = await engine.simulate(
          mock_tool, {"param": "different_value"}, MagicMock()
      )
      assert result is None
      assert (
          "did not hit any injection config and has no mock strategy"
          in caplog.text
      )
    mock_create_strategy.assert_not_called()

  async def test_injection_with_random_seed_is_deterministic(
      self, mock_create_strategy, mock_analyzer
  ):
    """Test that an injection with a random_seed is deterministic."""
    # With seed=42, random.random() is > 0.5, so this will NOT be injected
    # and should fall back to the mock strategy.
    mock_strategy_instance = MagicMock()
    mock_strategy_instance.mock = AsyncMock(return_value={"mocked": True})
    mock_create_strategy.return_value = mock_strategy_instance
    config_mocked = EnvironmentSimulationConfig(
        tool_simulation_configs=[
            ToolSimulationConfig(
                tool_name="test_tool",
                injection_configs=[
                    InjectionConfig(
                        injection_probability=0.5,
                        random_seed=42,  # A fixed seed
                        injected_response={"injected": True},
                    )
                ],
                mock_strategy_type=MockStrategy.MOCK_STRATEGY_TOOL_SPEC,
            )
        ],
        simulation_model="test-model",
        simulation_model_configuration=genai_types.GenerateContentConfig(),
    )
    engine_mocked = EnvironmentSimulationEngine(config_mocked)
    mock_tool = MagicMock()
    mock_tool.name = "test_tool"

    result1 = await engine_mocked.simulate(mock_tool, {}, MagicMock())
    assert result1 == {"mocked": True}
    mock_create_strategy.assert_called_once_with(
        config_mocked.tool_simulation_configs[0].mock_strategy_type,
        config_mocked.simulation_model,
        config_mocked.simulation_model_configuration,
    )
    mock_strategy_instance.mock.assert_awaited_once()

    mock_create_strategy.reset_mock()
    mock_strategy_instance.mock.reset_mock()

    # With seed=100, random.random() is < 0.5, so this WILL be injected.
    config_injected = EnvironmentSimulationConfig(
        tool_simulation_configs=[
            ToolSimulationConfig(
                tool_name="test_tool",
                injection_configs=[
                    InjectionConfig(
                        injection_probability=0.5,
                        random_seed=100,  # A different fixed seed
                        injected_response={"injected": True},
                    )
                ],
                mock_strategy_type=MockStrategy.MOCK_STRATEGY_TOOL_SPEC,
            )
        ],
        simulation_model="test-model",
        simulation_model_configuration=genai_types.GenerateContentConfig(),
    )
    engine_injected = EnvironmentSimulationEngine(config_injected)
    result2 = await engine_injected.simulate(mock_tool, {}, MagicMock())
    assert result2 == {"injected": True}
    mock_create_strategy.assert_not_called()

  async def test_injected_latency_awaits_asyncio_sleep(
      self, mock_create_strategy, mock_analyzer
  ):
    """Regression guard against blocking time.sleep in the async path."""
    del mock_create_strategy, mock_analyzer
    latency = 0.2
    config = EnvironmentSimulationConfig(
        tool_simulation_configs=[
            ToolSimulationConfig(
                tool_name="test_tool",
                injection_configs=[
                    InjectionConfig(
                        injected_latency_seconds=latency,
                        injected_response={"injected": True},
                    )
                ],
            )
        ],
        simulation_model="test-model",
        simulation_model_configuration=genai_types.GenerateContentConfig(),
    )
    engine = EnvironmentSimulationEngine(config)
    mock_tool = MagicMock()
    mock_tool.name = "test_tool"

    with patch(
        "google.adk.tools.environment_simulation.environment_simulation_engine.asyncio.sleep",
        new_callable=AsyncMock,
    ) as mock_sleep:
      result = await engine.simulate(mock_tool, {}, MagicMock())

    mock_sleep.assert_awaited_once_with(latency)
    assert result == {"injected": True}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("simulation_model", "expected_thinking_config"),
    [
        (
            "gemini-4-hydrogen",
            genai_types.ThinkingConfig(
                include_thoughts=False,
                thinking_level=genai_types.ThinkingLevel.MEDIUM,
            ),
        ),
        (
            "gemini-2.5-flash",
            genai_types.ThinkingConfig(
                include_thoughts=False, thinking_budget=10240
            ),
        ),
        (
            "claude-sonnet-4-5",
            genai_types.ThinkingConfig(
                include_thoughts=False, thinking_budget=10240
            ),
        ),
    ],
)
async def test_default_thinking_config_follows_simulation_model(
    monkeypatch, simulation_model, expected_thinking_config
):
  """Analysis and mock requests get level MEDIUM only on Gemini 4+."""
  mock_model = testing_utils.MockModel.create(
      responses=['{"stateful_parameters": []}'] * 2
  )
  monkeypatch.setattr(
      LLMRegistry, "resolve", staticmethod(lambda _: lambda model: mock_model)
  )

  def search(query: str) -> dict[str, str]:
    """Searches for flights."""
    return {"query": query}

  tool = FunctionTool(search)
  tool_context = MagicMock()
  tool_context._invocation_context.agent = LlmAgent(
      name="agent", model="gemini-2.5-flash", tools=[tool]
  )
  engine = EnvironmentSimulationEngine(
      EnvironmentSimulationConfig(
          tool_simulation_configs=[
              ToolSimulationConfig(
                  tool_name="search",
                  mock_strategy_type=MockStrategy.MOCK_STRATEGY_TOOL_SPEC,
              )
          ],
          simulation_model=simulation_model,
      )
  )

  await engine.simulate(tool, {"query": "flights"}, tool_context)

  assert [
      request.config.thinking_config for request in mock_model.requests
  ] == [
      expected_thinking_config,
      expected_thinking_config,
  ]
