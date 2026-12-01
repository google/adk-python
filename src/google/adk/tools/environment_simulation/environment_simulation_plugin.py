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

from typing import Any
from typing import Dict
from typing import Optional

from google.adk.agents.invocation_context import InvocationContext
from google.adk.plugins import BasePlugin
from google.adk.plugins._reflect_retry_utils import is_paused_invocation
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.environment_simulation.environment_simulation_engine import EnvironmentSimulationEngine
from google.adk.tools.tool_context import ToolContext


class EnvironmentSimulationPlugin(BasePlugin):
  """ADK Plugin for EnvironmentSimulation."""

  name: str = "EnvironmentSimulation"

  def __init__(self, simulator_engine: EnvironmentSimulationEngine):
    self._simulator_engine = simulator_engine

  async def before_tool_callback(
      self, tool: BaseTool, tool_args: dict[str, Any], tool_context: ToolContext
  ) -> Optional[Dict[str, Any]]:
    """Invokes the EnvironmentSimulationEngine before a tool call."""
    return await self._simulator_engine.simulate(tool, tool_args, tool_context)

  async def after_run_callback(
      self, *, invocation_context: InvocationContext
  ) -> None:
    """Releases the engine's per-invocation state once a run ends.

    A run that ends paused on an unanswered interrupt, such as a tool
    confirmation or credential request, keeps its call counts: the answer
    continues the invocation under the same invocation id, so call numbering
    carries over to that run.
    """
    self._simulator_engine.release_invocation(
        invocation_context,
        keep_call_counts=is_paused_invocation(invocation_context),
    )

  async def on_run_error_callback(
      self,
      *,
      invocation_context: InvocationContext,
      error: Exception,
  ) -> None:
    """Releases the engine's per-invocation state when a run fails."""
    del error  # The state is released whatever ended the run.
    self._simulator_engine.release_invocation(invocation_context)
