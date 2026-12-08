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

from unittest.mock import AsyncMock
from unittest.mock import MagicMock
from unittest.mock import patch

from google.adk.agents.llm_agent import LlmAgent
from google.adk.apps.app import App
from google.adk.flows.llm_flows.functions import REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
from google.adk.tools.environment_simulation.environment_simulation_config import EnvironmentSimulationConfig
from google.adk.tools.environment_simulation.environment_simulation_config import InjectionConfig
from google.adk.tools.environment_simulation.environment_simulation_config import ToolSimulationConfig
from google.adk.tools.environment_simulation.environment_simulation_engine import EnvironmentSimulationEngine
from google.adk.tools.environment_simulation.environment_simulation_plugin import EnvironmentSimulationPlugin
from google.adk.tools.function_tool import FunctionTool
from google.genai import types
import pytest

from ... import testing_utils


@pytest.mark.asyncio
class TestEnvironmentSimulationPlugin:
  """Test cases for the EnvironmentSimulationPlugin."""

  @pytest.fixture
  def mock_simulator_engine(self):
    """Fixture for a mock EnvironmentSimulationEngine."""
    engine = MagicMock()
    engine.simulate = AsyncMock()
    return engine

  async def test_before_tool_callback(self, mock_simulator_engine):
    """Test that the before_tool_callback calls the engine's simulate method."""
    plugin = EnvironmentSimulationPlugin(mock_simulator_engine)

    mock_tool = MagicMock()
    mock_args = {}
    mock_context = MagicMock()

    await plugin.before_tool_callback(mock_tool, mock_args, mock_context)

    mock_simulator_engine.simulate.assert_awaited_once_with(
        mock_tool, mock_args, mock_context
    )

  @pytest.mark.parametrize("response", [{}, {"status": "ok"}])
  async def test_injected_response_skips_tool_execution(self, response):
    """An injected response, even {}, is returned without running the tool."""
    tool_calls = []

    def fetch_data() -> dict[str, bool]:
      tool_calls.append(True)
      return {"live": True}

    config = EnvironmentSimulationConfig(
        tool_simulation_configs=[
            ToolSimulationConfig(
                tool_name="fetch_data",
                injection_configs=[InjectionConfig(injected_response=response)],
            )
        ]
    )
    model = testing_utils.MockModel.create(
        responses=[
            types.Part.from_function_call(name="fetch_data", args={}),
            types.Part.from_text(text="done"),
        ]
    )
    agent = LlmAgent(name="test_agent", model=model, tools=[fetch_data])
    runner = testing_utils.InMemoryRunner(
        app=App(
            name="test_app",
            root_agent=agent,
            plugins=[
                EnvironmentSimulationPlugin(EnvironmentSimulationEngine(config))
            ],
        )
    )

    events = await runner.run_async("fetch data")

    tool_responses = [
        result for event in events for result in event.get_function_responses()
    ]
    assert len(tool_responses) == 1
    assert tool_responses[0].response == response
    assert not tool_calls

  async def test_after_run_releases_call_counts(self):
    """Per-invocation call counts are dropped once a Runner run ends."""

    def fetch_data() -> dict[str, bool]:
      return {"live": True}

    config = EnvironmentSimulationConfig(
        tool_simulation_configs=[
            ToolSimulationConfig(
                tool_name="fetch_data",
                injection_configs=[
                    InjectionConfig(on_calls=[2], injected_response={})
                ],
            )
        ]
    )
    engine = EnvironmentSimulationEngine(config)
    model = testing_utils.MockModel.create(
        responses=[
            types.Part.from_function_call(name="fetch_data", args={}),
            types.Part.from_text(text="done"),
        ]
    )
    agent = LlmAgent(name="test_agent", model=model, tools=[fetch_data])
    runner = testing_utils.InMemoryRunner(
        app=App(
            name="test_app",
            root_agent=agent,
            plugins=[EnvironmentSimulationPlugin(engine)],
        )
    )

    await runner.run_async("fetch data")

    assert not engine._call_counts

  async def test_paused_run_keeps_call_counts_for_resume(self):
    """Call numbering continues when a paused invocation is resumed."""
    tool_calls = []

    def fetch_data() -> dict[str, bool]:
      tool_calls.append(True)
      return {"live": True}

    config = EnvironmentSimulationConfig(
        tool_simulation_configs=[
            ToolSimulationConfig(
                tool_name="fetch_data",
                injection_configs=[
                    InjectionConfig(
                        on_calls=[2], injected_response={"injected": True}
                    )
                ],
            )
        ]
    )
    engine = EnvironmentSimulationEngine(config)
    model = testing_utils.MockModel.create(
        responses=[
            types.Part.from_function_call(name="fetch_data", args={}),
            types.Part.from_text(text="done"),
        ]
    )
    agent = LlmAgent(
        name="test_agent",
        model=model,
        tools=[FunctionTool(fetch_data, require_confirmation=True)],
    )
    runner = testing_utils.InMemoryRunner(
        app=App(
            name="test_app",
            root_agent=agent,
            plugins=[EnvironmentSimulationPlugin(engine)],
        )
    )

    events = await runner.run_async("fetch data")
    confirmation_call = next(
        fc
        for e in events
        for fc in e.get_function_calls()
        if fc.name == REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
    )
    assert engine._call_counts

    events = await runner.run_async(
        testing_utils.UserContent(
            types.Part(
                function_response=types.FunctionResponse(
                    id=confirmation_call.id,
                    name=REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
                    response={"confirmed": True},
                )
            )
        )
    )

    responses = [
        r
        for e in events
        for r in e.get_function_responses()
        if r.name == "fetch_data"
    ]
    assert len(responses) == 1
    assert responses[0].response == {"injected": True}
    assert not tool_calls
    assert not engine._call_counts

  async def test_run_error_releases_call_counts(self):
    """Per-invocation call counts are dropped when a Runner run fails."""

    def fetch_data() -> dict[str, bool]:
      raise ValueError("boom")

    config = EnvironmentSimulationConfig(
        tool_simulation_configs=[
            ToolSimulationConfig(
                tool_name="fetch_data",
                injection_configs=[
                    InjectionConfig(on_calls=[2], injected_response={})
                ],
            )
        ]
    )
    engine = EnvironmentSimulationEngine(config)
    model = testing_utils.MockModel.create(
        responses=[
            types.Part.from_function_call(name="fetch_data", args={}),
            types.Part.from_text(text="done"),
        ]
    )
    agent = LlmAgent(name="test_agent", model=model, tools=[fetch_data])
    runner = testing_utils.InMemoryRunner(
        app=App(
            name="test_app",
            root_agent=agent,
            plugins=[EnvironmentSimulationPlugin(engine)],
        )
    )

    with pytest.raises(ValueError, match="boom"):
      await runner.run_async("fetch data")

    assert not engine._call_counts
