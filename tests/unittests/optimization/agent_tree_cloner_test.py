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

"""Tests for _agent_tree_cloner."""

from __future__ import annotations

from collections.abc import AsyncGenerator
import itertools
import ssl
from typing import Any
from typing import Literal

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.llm_agent import LlmAgent
from google.adk.agents.loop_agent import LoopAgent
from google.adk.agents.parallel_agent import ParallelAgent
from google.adk.agents.sequential_agent import SequentialAgent
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.optimization._agent_tree_cloner import clone_agent_with_params
from google.adk.planners.built_in_planner import BuiltInPlanner
from google.adk.tools.agent_tool import AgentTool
from google.genai import types
from pydantic import BaseModel
from pydantic import model_validator
from pydantic import PrivateAttr
from pydantic import ValidationError
import pytest


@pytest.fixture(autouse=True)
def _suppress_experimental_warning(monkeypatch: pytest.MonkeyPatch) -> None:
  """Suppresses experimental feature warnings during unit tests."""
  monkeypatch.setenv("ADK_SUPPRESS_EXPERIMENTAL_FEATURE_WARNINGS", "true")


class _StubBaseLlm(BaseLlm):
  """Minimal BaseLlm subclass carrying mutable _additional_args like LiteLlm."""

  model: str = "openai/gpt-4o"
  _additional_args: dict[str, Any] = PrivateAttr(default_factory=dict)

  def __init__(
      self, model: str = "openai/gpt-4o", **additional_args: Any
  ) -> None:
    super().__init__(model=model)
    self._additional_args = dict(additional_args)

  async def generate_content_async(
      self, llm_request: LlmRequest, stream: bool = False
  ) -> AsyncGenerator[LlmResponse, None]:
    del llm_request, stream
    if False:  # pragma: no cover
      yield LlmResponse()


def _noop_tool(query: str) -> str:
  """Plain function tool used to verify non-AgentTool preservation."""
  return query


def test_empty_params_clones_tree_and_isolates_mutable_state() -> None:
  """Cloning with empty params copies agents, configs, sub-agents, and tools."""
  sub = LlmAgent(
      name="Sub",
      model="gemini-2.5-flash",
      generate_content_config=types.GenerateContentConfig(temperature=0.2),
  )
  helper = LlmAgent(name="Helper", model="gemini-2.5-flash-lite")
  root = LlmAgent(
      name="Root",
      model="gemini-2.5-pro",
      instruction="Original instruction",
      generate_content_config=types.GenerateContentConfig(temperature=0.5),
      sub_agents=[sub],
      tools=[_noop_tool, AgentTool(agent=helper)],
  )

  cloned = clone_agent_with_params(root, {})

  assert isinstance(cloned, LlmAgent)
  assert cloned is not root
  assert cloned.name == "Root"
  assert cloned.model == "gemini-2.5-pro"
  assert cloned.instruction == "Original instruction"
  assert cloned.parent_agent is None
  assert cloned.generate_content_config is not root.generate_content_config
  assert cloned.generate_content_config is not None
  assert cloned.generate_content_config.temperature == pytest.approx(0.5)

  # Mutating the cloned config must not affect the original agent.
  cloned.generate_content_config.temperature = 0.9
  assert root.generate_content_config is not None
  assert root.generate_content_config.temperature == pytest.approx(0.5)

  # Sub-agent is cloned and re-parented to cloned, leaving original intact.
  assert len(cloned.sub_agents) == 1
  cloned_sub = cloned.sub_agents[0]
  assert isinstance(cloned_sub, LlmAgent)
  assert cloned_sub is not sub
  assert cloned_sub.parent_agent is cloned
  assert sub.parent_agent is root
  assert cloned_sub.generate_content_config is not sub.generate_content_config

  # Plain function tool is preserved; AgentTool and its child are cloned.
  assert cloned.tools[0] is _noop_tool
  cloned_tool = cloned.tools[1]
  assert isinstance(cloned_tool, AgentTool)
  assert cloned_tool is not root.tools[1]
  assert cloned_tool.agent is not helper
  assert cloned_tool.agent.parent_agent is None


def test_updates_direct_llm_agent_fields_without_mutating_original() -> None:
  """Direct LlmAgent fields are updated on the clone only."""
  root = LlmAgent(
      name="Root",
      model="gemini-2.5-flash",
      instruction="Initial",
      description="Initial description",
      output_key="initial_out",
  )

  cloned = clone_agent_with_params(
      root,
      {
          "model": "gemini-2.5-pro",
          "instruction": "Updated",
          "description": "Updated description",
          "output_key": "updated_out",
          "disallow_transfer_to_parent": True,
          "disallow_transfer_to_peers": True,
      },
  )

  assert isinstance(cloned, LlmAgent)
  assert cloned.model == "gemini-2.5-pro"
  assert cloned.instruction == "Updated"
  assert cloned.description == "Updated description"
  assert cloned.output_key == "updated_out"
  assert cloned.disallow_transfer_to_parent is True
  assert cloned.disallow_transfer_to_peers is True

  assert root.model == "gemini-2.5-flash"
  assert root.instruction == "Initial"
  assert root.description == "Initial description"
  assert root.output_key == "initial_out"
  assert root.disallow_transfer_to_parent is False
  assert root.disallow_transfer_to_peers is False


def test_clones_base_llm_model_when_swept_or_inherited() -> None:
  """BaseLlm instances and their _additional_args are isolated across clones."""
  baseline_llm = _StubBaseLlm("openai/gpt-4o-mini", api_base="https://a.test")
  swept_llm = _StubBaseLlm("openai/gpt-4o", api_base="https://b.test")
  root = LlmAgent(name="Root", model=baseline_llm)

  # Case 1: BaseLlm inherited from baseline agent when sweeping another field.
  clone_inherited = clone_agent_with_params(root, {"instruction": "Changed"})
  assert isinstance(clone_inherited, LlmAgent)
  assert isinstance(clone_inherited.model, _StubBaseLlm)
  assert clone_inherited.model is not baseline_llm
  assert (
      clone_inherited.model._additional_args
      is not baseline_llm._additional_args
  )
  clone_inherited.model._additional_args["api_base"] = "https://mutated.test"
  assert baseline_llm._additional_args["api_base"] == "https://a.test"

  # Case 2: BaseLlm passed as a swept parameter value across two clones.
  clone_a = clone_agent_with_params(root, {"model": swept_llm})
  clone_b = clone_agent_with_params(root, {"model": swept_llm})
  assert isinstance(clone_a, LlmAgent) and isinstance(clone_b, LlmAgent)
  assert isinstance(clone_a.model, _StubBaseLlm)
  assert isinstance(clone_b.model, _StubBaseLlm)
  assert clone_a.model is not swept_llm
  assert clone_a.model is not clone_b.model
  clone_a.model._additional_args["timeout"] = 30
  assert "timeout" not in swept_llm._additional_args
  assert "timeout" not in clone_b.model._additional_args


def test_dotted_generate_content_config_scalars_and_nested_thinking() -> None:
  """Dotted generate_content_config paths merge cleanly with baseline fields."""
  root = LlmAgent(
      name="Root",
      model="gemini-2.5-flash",
      generate_content_config=types.GenerateContentConfig(
          temperature=0.1,
          top_p=0.95,
          thinking_config=types.ThinkingConfig(
              include_thoughts=True,
              thinking_budget=128,
          ),
      ),
  )

  cloned = clone_agent_with_params(
      root,
      {
          "generate_content_config.temperature": 0.7,
          "generate_content_config.top_k": 40,
          "generate_content_config.max_output_tokens": 1024,
          "generate_content_config.seed": 42,
          "generate_content_config.thinking_config.thinking_budget": 2048,
      },
  )

  assert isinstance(cloned, LlmAgent)
  cfg = cloned.generate_content_config
  assert cfg is not None
  assert cfg.temperature == pytest.approx(0.7)
  assert cfg.top_p == pytest.approx(0.95)
  assert cfg.top_k == pytest.approx(40.0)
  assert cfg.max_output_tokens == 1024
  assert cfg.seed == 42
  assert cfg.thinking_config is not None
  assert cfg.thinking_config.include_thoughts is True
  assert cfg.thinking_config.thinking_budget == 2048

  # Baseline remains untouched.
  assert root.generate_content_config is not None
  assert root.generate_content_config.temperature == pytest.approx(0.1)
  assert root.generate_content_config.top_k is None
  assert root.generate_content_config.thinking_config is not None
  assert root.generate_content_config.thinking_config.thinking_budget == 128


def test_dotted_generate_content_config_when_baseline_config_is_none() -> None:
  """Dotted generate_content_config paths create a config when base is None."""
  root = LlmAgent(name="Root", model="gemini-2.5-flash")
  root.generate_content_config = None

  cloned = clone_agent_with_params(
      root,
      {
          "generate_content_config.temperature": 0.3,
          "generate_content_config.thinking_config.thinking_budget": 512,
      },
  )

  assert isinstance(cloned, LlmAgent)
  assert root.generate_content_config is None
  assert cloned.generate_content_config is not None
  assert cloned.generate_content_config.temperature == pytest.approx(0.3)
  assert cloned.generate_content_config.thinking_config is not None
  assert cloned.generate_content_config.thinking_config.thinking_budget == 512


def test_whole_generate_content_config_object_mapping_and_none() -> None:
  """Whole generate_content_config accepts a model, a dict, or None."""
  root = LlmAgent(
      name="Root",
      model="gemini-2.5-flash",
      generate_content_config=types.GenerateContentConfig(temperature=0.2),
  )

  # 1. Whole GenerateContentConfig instance is deep-copied.
  provided_cfg = types.GenerateContentConfig(temperature=0.8, top_p=0.9)
  clone_obj = clone_agent_with_params(
      root, {"generate_content_config": provided_cfg}
  )
  assert isinstance(clone_obj, LlmAgent)
  assert clone_obj.generate_content_config is not None
  assert clone_obj.generate_content_config is not provided_cfg
  assert clone_obj.generate_content_config.temperature == pytest.approx(0.8)
  provided_cfg.temperature = 0.0
  assert clone_obj.generate_content_config.temperature == pytest.approx(0.8)

  # 2. Whole dict is validated into a GenerateContentConfig.
  raw_dict: dict[str, Any] = {
      "temperature": 0.4,
      "thinking_config": {"thinking_budget": 256},
  }
  clone_dict = clone_agent_with_params(
      root, {"generate_content_config": raw_dict}
  )
  assert isinstance(clone_dict, LlmAgent)
  assert clone_dict.generate_content_config is not None
  assert clone_dict.generate_content_config.temperature == pytest.approx(0.4)
  assert clone_dict.generate_content_config.thinking_config is not None
  assert (
      clone_dict.generate_content_config.thinking_config.thinking_budget == 256
  )

  # 3. None clears generate_content_config on the clone only.
  clone_none = clone_agent_with_params(root, {"generate_content_config": None})
  assert isinstance(clone_none, LlmAgent)
  assert clone_none.generate_content_config is None
  assert root.generate_content_config is not None
  assert root.generate_content_config.temperature == pytest.approx(0.2)


def test_builtin_planner_stays_synced_with_thinking_config() -> None:
  """BuiltInPlanner.thinking_config tracks swept thinking_config updates."""
  root = LlmAgent(
      name="Root",
      model="gemini-2.5-flash",
      planner=BuiltInPlanner(
          thinking_config=types.ThinkingConfig(
              include_thoughts=True,
              thinking_budget=128,
          )
      ),
  )

  # Baseline and non-thinking updates copy BuiltInPlanner so it is never shared.
  untouched = clone_agent_with_params(
      root, {"generate_content_config.temperature": 0.6}
  )
  assert isinstance(untouched, LlmAgent)
  assert isinstance(untouched.planner, BuiltInPlanner)
  assert isinstance(root.planner, BuiltInPlanner)
  assert untouched.planner is not root.planner
  assert untouched.planner.thinking_config is not root.planner.thinking_config
  assert untouched.planner.thinking_config.thinking_budget == 128

  # Dotted update merges with planner's thinking_config and updates both.
  cloned = clone_agent_with_params(
      root,
      {"generate_content_config.thinking_config.thinking_budget": 1024},
  )
  assert isinstance(cloned, LlmAgent)
  assert isinstance(cloned.planner, BuiltInPlanner)
  assert cloned.planner is not root.planner
  assert cloned.planner.thinking_config.thinking_budget == 1024
  assert cloned.planner.thinking_config.include_thoughts is True
  assert cloned.generate_content_config is not None
  assert cloned.generate_content_config.thinking_config is not None
  assert cloned.generate_content_config.thinking_config.thinking_budget == 1024
  assert cloned.generate_content_config.thinking_config.include_thoughts is True
  assert isinstance(root.planner, BuiltInPlanner)
  assert root.planner.thinking_config.thinking_budget == 128

  # Clearing generate_content_config to None also clears BuiltInPlanner.
  cleared = clone_agent_with_params(root, {"generate_content_config": None})
  assert isinstance(cleared, LlmAgent)
  assert cleared.planner is None

  # Whole config without thinking_config also clears BuiltInPlanner.
  no_thinking = clone_agent_with_params(
      root,
      {
          "generate_content_config": types.GenerateContentConfig(
              temperature=0.5, thinking_config=None
          )
      },
  )
  assert isinstance(no_thinking, LlmAgent)
  assert no_thinking.planner is None

  # Explicit planner override in flat_params is respected and not overwritten.
  explicit_planner = BuiltInPlanner(
      thinking_config=types.ThinkingConfig(thinking_budget=4096)
  )
  with_explicit = clone_agent_with_params(
      root,
      {
          "planner": explicit_planner,
          "generate_content_config.thinking_config.thinking_budget": 512,
      },
  )
  assert isinstance(with_explicit, LlmAgent)
  assert isinstance(with_explicit.planner, BuiltInPlanner)
  assert with_explicit.planner.thinking_config.thinking_budget == 4096


def test_http_options_preserves_live_ssl_context_and_isolates_dicts() -> None:
  """Live non-deepcopyable objects on http_options survive cloning cleanly."""
  ssl_ctx = ssl.create_default_context()
  http_options = types.HttpOptions(
      timeout=1000,
      headers={"x-env": "prod"},
      extra_body={"custom": "val"},
      client_args={"verify": ssl_ctx},
      async_client_args={"verify": ssl_ctx},
      retry_options=types.HttpRetryOptions(attempts=3),
  )
  root = LlmAgent(
      name="Root",
      model="gemini-2.5-flash",
      generate_content_config=types.GenerateContentConfig(
          temperature=0.2,
          http_options=http_options,
      ),
  )

  # 1. Cloning while updating another config field keeps ssl_ctx reference
  # and copies the surrounding dicts.
  cloned = clone_agent_with_params(
      root, {"generate_content_config.temperature": 0.6}
  )
  assert isinstance(cloned, LlmAgent)
  assert cloned.generate_content_config is not None
  cloned_http = cloned.generate_content_config.http_options
  assert cloned_http is not None
  assert cloned_http is not http_options
  assert cloned_http.client_args is not None
  assert cloned_http.client_args["verify"] is ssl_ctx
  assert cloned_http.async_client_args is not None
  assert cloned_http.async_client_args["verify"] is ssl_ctx
  assert cloned_http.headers is not http_options.headers
  assert cloned_http.retry_options is not http_options.retry_options
  cloned_http.headers["x-env"] = "staging"
  assert http_options.headers["x-env"] == "prod"

  # 2. Merging a dotted http_options mapping updates specified fields and keeps
  # existing headers + ssl_ctx.
  merged = clone_agent_with_params(
      root, {"generate_content_config.http_options.timeout": 5000}
  )
  assert isinstance(merged, LlmAgent)
  assert merged.generate_content_config is not None
  merged_http = merged.generate_content_config.http_options
  assert merged_http is not None
  assert merged_http.timeout == 5000
  assert merged_http.headers == {"x-env": "prod"}
  assert merged_http.client_args is not None
  assert merged_http.client_args["verify"] is ssl_ctx

  # 3. Setting http_options when base had None works with a dict.
  bare = LlmAgent(name="Bare", model="gemini-2.5-flash")
  with_http = clone_agent_with_params(
      bare, {"generate_content_config.http_options": {"timeout": 2500}}
  )
  assert isinstance(with_http, LlmAgent)
  assert with_http.generate_content_config is not None
  assert with_http.generate_content_config.http_options is not None
  assert with_http.generate_content_config.http_options.timeout == 2500


def test_clones_four_level_composite_workflow_tree_and_reparents() -> None:
  """Clones Root -> Sequential -> Parallel -> Loop -> Leaf LlmAgent cleanly."""
  leaf_a = LlmAgent(
      name="DraftWriter",
      model="gemini-2.5-flash",
      instruction="Draft v1",
  )
  leaf_b = LlmAgent(
      name="FactChecker",
      model="gemini-2.5-flash",
      instruction="Check facts",
  )
  loop = LoopAgent(
      name="RefinementLoop",
      max_iterations=2,
      sub_agents=[leaf_a],
  )
  parallel = ParallelAgent(
      name="FanOut",
      sub_agents=[loop, leaf_b],
  )
  pipeline = SequentialAgent(
      name="Pipeline",
      description="Original pipeline",
      sub_agents=[parallel],
  )
  root = LlmAgent(
      name="Orchestrator",
      model="gemini-2.5-flash",
      sub_agents=[pipeline],
  )

  cloned = clone_agent_with_params(
      root,
      {
          "model": "gemini-2.5-pro",
          "sub_agents.Pipeline.description": "Optimized pipeline",
          (
              "sub_agents.Pipeline.sub_agents.FanOut.sub_agents."
              "RefinementLoop.max_iterations"
          ): 5,
          (
              "sub_agents.Pipeline.sub_agents.FanOut.sub_agents."
              "RefinementLoop.sub_agents.DraftWriter.model"
          ): "gemini-2.5-pro",
          (
              "sub_agents.Pipeline.sub_agents.FanOut.sub_agents."
              "RefinementLoop.sub_agents.DraftWriter."
              "generate_content_config.temperature"
          ): 0.3,
          (
              "sub_agents.Pipeline.sub_agents.FanOut.sub_agents."
              "FactChecker.model"
          ): "gemini-2.5-flash-lite",
      },
  )

  assert isinstance(cloned, LlmAgent)
  assert cloned.model == "gemini-2.5-pro"
  c_pipeline = cloned.sub_agents[0]
  assert isinstance(c_pipeline, SequentialAgent)
  assert c_pipeline.description == "Optimized pipeline"
  assert c_pipeline.parent_agent is cloned

  c_parallel = c_pipeline.sub_agents[0]
  assert isinstance(c_parallel, ParallelAgent)
  assert c_parallel.parent_agent is c_pipeline

  c_loop = c_parallel.sub_agents[0]
  c_checker = c_parallel.sub_agents[1]
  assert isinstance(c_loop, LoopAgent)
  assert isinstance(c_checker, LlmAgent)
  assert c_loop.max_iterations == 5
  assert c_loop.parent_agent is c_parallel
  assert c_checker.model == "gemini-2.5-flash-lite"
  assert c_checker.parent_agent is c_parallel

  c_writer = c_loop.sub_agents[0]
  assert isinstance(c_writer, LlmAgent)
  assert c_writer.model == "gemini-2.5-pro"
  assert c_writer.generate_content_config is not None
  assert c_writer.generate_content_config.temperature == pytest.approx(0.3)
  assert c_writer.parent_agent is c_loop

  # Verify original hierarchy and parent pointers were never modified.
  assert root.model == "gemini-2.5-flash"
  assert pipeline.description == "Original pipeline"
  assert pipeline.parent_agent is root
  assert parallel.parent_agent is pipeline
  assert loop.max_iterations == 2
  assert loop.parent_agent is parallel
  assert leaf_a.model == "gemini-2.5-flash"
  assert leaf_a.generate_content_config is None
  assert leaf_a.parent_agent is loop
  assert leaf_b.model == "gemini-2.5-flash"
  assert leaf_b.parent_agent is parallel


def test_sweeping_sub_agents_list_clones_supplied_children() -> None:
  """Sweeping sub_agents directly clones the supplied agents to avoid sharing."""
  original_child = LlmAgent(name="OriginalChild", model="gemini-2.5-flash")
  root = LlmAgent(
      name="Root", model="gemini-2.5-flash", sub_agents=[original_child]
  )
  replacement_child = LlmAgent(name="Replacement", model="gemini-2.5-flash")

  clone_a = clone_agent_with_params(
      root,
      {
          "sub_agents": [replacement_child],
          "sub_agents.Replacement.model": "gemini-2.5-pro",
      },
  )
  clone_b = clone_agent_with_params(
      root,
      {
          "sub_agents": [replacement_child],
          "sub_agents.Replacement.model": "gemini-2.5-flash-lite",
      },
  )

  assert replacement_child.parent_agent is None
  assert replacement_child.model == "gemini-2.5-flash"
  assert clone_a.sub_agents[0] is not replacement_child
  assert clone_b.sub_agents[0] is not replacement_child
  assert clone_a.sub_agents[0] is not clone_b.sub_agents[0]
  assert clone_a.sub_agents[0].parent_agent is clone_a
  assert clone_b.sub_agents[0].parent_agent is clone_b
  assert isinstance(clone_a.sub_agents[0], LlmAgent)
  assert isinstance(clone_b.sub_agents[0], LlmAgent)
  assert clone_a.sub_agents[0].model == "gemini-2.5-pro"
  assert clone_b.sub_agents[0].model == "gemini-2.5-flash-lite"


def test_clones_nested_agent_tools_and_sub_agents_inside_agent_tools() -> None:
  """Supports sub_agents.<A>.tools.<B> and tools.<A>.sub_agents.<B> paths."""
  inner_tool_agent = LlmAgent(name="SqlTool", model="gemini-2.5-flash")
  sub_with_tool = LlmAgent(
      name="Analyst",
      model="gemini-2.5-flash",
      tools=[_noop_tool, AgentTool(agent=inner_tool_agent)],
  )

  leaf_in_tool = LlmAgent(name="Fetcher", model="gemini-2.5-flash")
  tool_with_sub = LlmAgent(
      name="RouterTool",
      model="gemini-2.5-flash",
      sub_agents=[leaf_in_tool],
  )
  root = LlmAgent(
      name="Coordinator",
      model="gemini-2.5-flash",
      sub_agents=[sub_with_tool],
      tools=[AgentTool(agent=tool_with_sub)],
  )

  cloned = clone_agent_with_params(
      root,
      {
          "sub_agents.Analyst.tools.SqlTool.model": "gemini-2.5-pro",
          "tools.RouterTool.model": "gemini-2.5-flash-lite",
          "tools.RouterTool.sub_agents.Fetcher.model": "gemini-2.5-pro",
      },
  )

  assert isinstance(cloned, LlmAgent)
  c_analyst = cloned.sub_agents[0]
  assert isinstance(c_analyst, LlmAgent)
  assert c_analyst.tools[0] is _noop_tool
  c_sql_tool = c_analyst.tools[1]
  assert isinstance(c_sql_tool, AgentTool)
  assert isinstance(c_sql_tool.agent, LlmAgent)
  assert c_sql_tool.agent.model == "gemini-2.5-pro"
  assert c_sql_tool.agent.parent_agent is None
  assert inner_tool_agent.model == "gemini-2.5-flash"

  c_router_tool = cloned.tools[0]
  assert isinstance(c_router_tool, AgentTool)
  assert isinstance(c_router_tool.agent, LlmAgent)
  assert c_router_tool.agent.model == "gemini-2.5-flash-lite"
  assert c_router_tool.agent.parent_agent is None
  c_fetcher = c_router_tool.agent.sub_agents[0]
  assert isinstance(c_fetcher, LlmAgent)
  assert c_fetcher.model == "gemini-2.5-pro"
  assert c_fetcher.parent_agent is c_router_tool.agent
  assert leaf_in_tool.model == "gemini-2.5-flash"


def test_single_turn_and_dual_bound_sub_agents_rebind_and_reject_tools_path() -> (
    None
):
  """Sub-agents also wrapped in AgentTools use sub_agents.* and rebind cleanly."""
  specialist = LlmAgent(
      name="Specialist",
      model="gemini-2.5-flash",
      mode="single_turn",
  )
  root = LlmAgent(
      name="Coordinator",
      model="gemini-2.5-flash",
      sub_agents=[specialist],
  )

  # 1. Addressing via sub_agents.Specialist.model updates the sub-agent and
  # keeps the single-turn AgentTool wrapper synchronized across chained clones.
  first = clone_agent_with_params(
      root, {"sub_agents.Specialist.model": "gemini-2.5-pro"}
  )
  second = clone_agent_with_params(
      first, {"sub_agents.Specialist.model": "gemini-2.5-flash-lite"}
  )
  assert isinstance(second, LlmAgent)
  agent_tools = [t for t in second.tools if isinstance(t, AgentTool)]
  assert len(agent_tools) == 1
  assert agent_tools[0].agent is second.sub_agents[0]
  assert isinstance(second.sub_agents[0], LlmAgent)
  assert second.sub_agents[0].model == "gemini-2.5-flash-lite"

  # 2. Addressing a sub-agent via tools.<Name>.* fails fast with a clear hint
  # instead of silently dropping the parameter.
  with pytest.raises(
      ValueError,
      match=(
          r"has no AgentTool agent named 'Specialist'.*"
          r"use 'sub_agents\.Specialist\.model'"
      ),
  ):
    clone_agent_with_params(root, {"tools.Specialist.model": "gemini-2.5-pro"})

  # 3. A manually dual-bound sub-agent (present in both sub_agents and a user
  # AgentTool without mode="single_turn") also rebinds via sub_agents.* and
  # rejects tools.*.
  manual_sub = LlmAgent(name="Helper", model="gemini-2.5-flash")
  manual_root = LlmAgent(name="Coordinator", model="gemini-2.5-flash")
  manual_root.sub_agents = [manual_sub]
  manual_root.tools = [AgentTool(agent=manual_sub)]

  rebound = clone_agent_with_params(
      manual_root, {"sub_agents.Helper.model": "gemini-2.5-pro"}
  )
  assert isinstance(rebound, LlmAgent)
  assert isinstance(rebound.tools[0], AgentTool)
  assert rebound.tools[0].agent is rebound.sub_agents[0]
  assert isinstance(rebound.sub_agents[0], LlmAgent)
  assert rebound.sub_agents[0].model == "gemini-2.5-pro"

  with pytest.raises(
      ValueError,
      match=(
          r"has no AgentTool agent named 'Helper'.*"
          r"use 'sub_agents\.Helper\.model'"
      ),
  ):
    clone_agent_with_params(
        manual_root, {"tools.Helper.model": "gemini-2.5-pro"}
    )


def test_canonical_prefixes_disambiguate_collisions_and_preserve_caller_dicts() -> (
    None
):
  """Explicit prefixes separate colliding names and do not mutate input dicts."""
  planner_sub = LlmAgent(name="planner", model="gemini-2.5-flash")
  sub_helper = LlmAgent(name="Helper", model="gemini-2.5-flash")
  tool_helper = LlmAgent(name="Helper", model="gemini-2.5-flash")
  root = LlmAgent(
      name="Coordinator",
      model="gemini-2.5-flash",
      generate_content_config=types.GenerateContentConfig(
          temperature=0.1,
          thinking_config=types.ThinkingConfig(thinking_budget=256),
      ),
      sub_agents=[planner_sub, sub_helper],
      tools=[AgentTool(agent=tool_helper)],
  )
  shared_thinking = {"include_thoughts": True}

  clone_a = clone_agent_with_params(
      root,
      {
          "generate_content_config.thinking_config": shared_thinking,
          "generate_content_config.top_p": 0.5,
          "sub_agents.planner.model": "gemini-2.5-pro",
          "sub_agents.Helper.model": "gemini-2.5-flash-lite",
          "tools.Helper.model": "gemini-2.5-pro",
      },
  )
  clone_b = clone_agent_with_params(
      root,
      {
          "generate_content_config.thinking_config": shared_thinking,
          "generate_content_config.top_p": 0.9,
      },
  )

  # Caller's mapping was never mutated in place during merge.
  assert shared_thinking == {"include_thoughts": True}
  assert isinstance(clone_a, LlmAgent) and isinstance(clone_b, LlmAgent)
  assert isinstance(clone_a.sub_agents[0], LlmAgent)
  assert isinstance(clone_a.sub_agents[1], LlmAgent)
  assert clone_a.sub_agents[0].model == "gemini-2.5-pro"
  assert clone_a.sub_agents[1].model == "gemini-2.5-flash-lite"
  assert isinstance(clone_a.tools[0], AgentTool)
  assert isinstance(clone_a.tools[0].agent, LlmAgent)
  assert clone_a.tools[0].agent.model == "gemini-2.5-pro"
  for cloned, expected_top_p in ((clone_a, 0.5), (clone_b, 0.9)):
    assert cloned.generate_content_config is not None
    assert cloned.generate_content_config.top_p == pytest.approx(expected_top_p)
    assert cloned.generate_content_config.thinking_config == (
        types.ThinkingConfig(include_thoughts=True, thinking_budget=256)
    )


@pytest.mark.parametrize(
    ("bad_params", "expected_pattern"),
    [
        (
            {"sub_agents.Ghost.model": "gemini-2.5-pro"},
            r"has no sub-agent named 'Ghost'\. Sub-agents: \['Pipeline',"
            r" 'Worker'\]",
        ),
        (
            {"sub_agents.Worker": "gemini-2.5-pro"},
            r"names sub-agent 'Worker' but no field",
        ),
        (
            {"sub_agents.Worker.": "gemini-2.5-pro"},
            r"names sub-agent 'Worker' but no field",
        ),
        (
            {"tools.Ghost.model": "gemini-2.5-pro"},
            r"has no AgentTool agent named 'Ghost'\. AgentTools: \['Helper'\]",
        ),
        (
            {"tools.Helper": "gemini-2.5-pro"},
            r"names AgentTool 'Helper' but no field",
        ),
        (
            {"tools.Helper.": "gemini-2.5-pro"},
            r"names AgentTool 'Helper' but no field",
        ),
        (
            {"generate_content_config.": 0.5},
            r"names no config field",
        ),
        (
            {"sub_agents.Pipeline.generate_content_config.temperature": 0.5},
            r"SequentialAgent \('Pipeline'\) has no generate_content_config",
        ),
        (
            {
                "generate_content_config": types.GenerateContentConfig(
                    temperature=0.2
                ),
                "generate_content_config.temperature": 0.7,
            },
            r"Cannot set both 'generate_content_config' as a whole and",
        ),
        (
            {
                "generate_content_config.thinking_config": {
                    "thinking_budget": 128
                },
                "generate_content_config.thinking_config.thinking_budget": 512,
            },
            r"sets a field inside 'generate_content_config\.thinking_config'",
        ),
        (
            {
                "generate_content_config.thinking_config.thinking_budget": 512,
                "generate_content_config.thinking_config": {
                    "thinking_budget": 128
                },
            },
            r"sets a field inside 'generate_content_config\.thinking_config'",
        ),
        (
            {"planner.thinking_config": None},
            r"sets a field inside 'planner'; only 'generate_content_config\.",
        ),
        (
            {"Worker.model": "gemini-2.5-pro"},
            r"is not valid on 'Root'\. Prefix child agents with 'sub_agents\.'",
        ),
        (
            {"temperature": 0.5},
            r"is not a field of LlmAgent \('Root'\); use"
            r" 'generate_content_config\.temperature'",
        ),
    ],
)
def test_invalid_parameter_paths_fail_fast(
    bad_params: dict[str, Any],
    expected_pattern: str,
) -> None:
  """Invalid parameter paths raise descriptive ValueErrors before execution."""
  worker = LlmAgent(name="Worker", model="gemini-2.5-flash")
  pipeline = SequentialAgent(name="Pipeline", sub_agents=[])
  helper = LlmAgent(name="Helper", model="gemini-2.5-flash")
  root = LlmAgent(
      name="Root",
      model="gemini-2.5-flash",
      sub_agents=[worker, pipeline],
      tools=[AgentTool(agent=helper)],
  )

  with pytest.raises(ValueError, match=expected_pattern):
    clone_agent_with_params(root, bad_params)


def test_unknown_generate_content_config_subfield_raises_validation_error() -> (
    None
):
  """Unknown GenerateContentConfig subfields are rejected by Pydantic."""
  root = LlmAgent(name="Root", model="gemini-2.5-flash")

  with pytest.raises(ValidationError):
    clone_agent_with_params(
        root, {"generate_content_config.not_a_real_field": 123}
    )


class _EffortGenerateContentConfig(types.GenerateContentConfig):
  """Provider-style GenerateContentConfig subclass like Anthropic/OpenAI."""

  effort: Literal["low", "medium", "high"] | None = None

  @model_validator(mode="after")
  def _reject_thinking_level(self) -> _EffortGenerateContentConfig:
    if self.thinking_config and self.thinking_config.thinking_level is not None:
      raise ValueError("thinking_level is not supported alongside effort.")
    return self


def test_config_updates_are_deep_copied_across_clones() -> None:
  """Mutable sub-models supplied via dotted overrides never alias."""
  shared_thinking = types.ThinkingConfig(thinking_budget=512)
  root = LlmAgent(
      name="Root",
      model="gemini-2.5-flash",
      generate_content_config=types.GenerateContentConfig(temperature=0.2),
  )

  clone_a = clone_agent_with_params(
      root, {"generate_content_config.thinking_config": shared_thinking}
  )
  clone_b = clone_agent_with_params(
      root, {"generate_content_config.thinking_config": shared_thinking}
  )

  assert isinstance(clone_a, LlmAgent)
  assert isinstance(clone_b, LlmAgent)
  assert clone_a.generate_content_config is not None
  assert clone_b.generate_content_config is not None
  tc_a = clone_a.generate_content_config.thinking_config
  tc_b = clone_b.generate_content_config.thinking_config
  assert tc_a is not None and tc_b is not None
  assert tc_a is not shared_thinking
  assert tc_a is not tc_b
  tc_a.thinking_budget = 2048
  assert shared_thinking.thinking_budget == 512
  assert tc_b.thinking_budget == 512


def test_recursive_merge_preserves_nested_model_dict_and_http_siblings() -> (
    None
):
  """Depth-3 models, dict fields, and http_options keep sibling fields."""
  ssl_ctx = ssl.create_default_context()
  base_cfg = types.GenerateContentConfig(
      labels={"env": "prod", "team": "adk"},
      tool_config=types.ToolConfig(
          function_calling_config=types.FunctionCallingConfig(
              mode=types.FunctionCallingConfigMode.AUTO,
              allowed_function_names=["search"],
          )
      ),
      http_options=types.HttpOptions(
          headers={"x-env": "prod", "x-team": "adk"},
          retry_options=types.HttpRetryOptions(attempts=3, initial_delay=1.5),
          client_args={"verify": ssl_ctx, "timeout": 10},
      ),
  )
  root = LlmAgent(
      name="Root",
      model="gemini-2.5-flash",
      generate_content_config=base_cfg,
  )

  cloned = clone_agent_with_params(
      root,
      {
          "generate_content_config.labels.env": "staging",
          "generate_content_config.tool_config.function_calling_config.mode": (
              types.FunctionCallingConfigMode.ANY
          ),
          "generate_content_config.http_options.headers.x-env": "staging",
          "generate_content_config.http_options.retry_options.attempts": 5,
          "generate_content_config.http_options.client_args.timeout": 30,
      },
  )

  assert isinstance(cloned, LlmAgent)
  cfg = cloned.generate_content_config
  assert cfg is not None
  assert cfg.labels == {"env": "staging", "team": "adk"}
  assert base_cfg.labels == {"env": "prod", "team": "adk"}
  assert cfg.tool_config is not None
  fc = cfg.tool_config.function_calling_config
  assert fc is not None
  assert fc.mode == types.FunctionCallingConfigMode.ANY
  assert fc.allowed_function_names == ["search"]
  assert base_cfg.tool_config is not None
  assert base_cfg.tool_config.function_calling_config is not None
  assert (
      base_cfg.tool_config.function_calling_config.mode
      == types.FunctionCallingConfigMode.AUTO
  )
  assert cfg.http_options is not None
  assert cfg.http_options.headers == {"x-env": "staging", "x-team": "adk"}
  assert cfg.http_options.retry_options == types.HttpRetryOptions(
      attempts=5, initial_delay=1.5
  )
  assert cfg.http_options.client_args == {"verify": ssl_ctx, "timeout": 30}
  assert cfg.http_options.client_args["verify"] is ssl_ctx
  assert base_cfg.http_options is not None
  assert base_cfg.http_options.headers == {"x-env": "prod", "x-team": "adk"}
  assert base_cfg.http_options.retry_options == types.HttpRetryOptions(
      attempts=3, initial_delay=1.5
  )
  assert base_cfg.http_options.client_args == {"verify": ssl_ctx, "timeout": 10}


def test_generate_content_config_subclass_is_preserved_and_validated() -> None:
  """Provider GenerateContentConfig subclasses keep extra fields and rules."""
  root = LlmAgent(
      name="Root",
      model="gemini-2.5-flash",
      generate_content_config=_EffortGenerateContentConfig(
          effort="low", temperature=0.2
      ),
  )

  dotted_clone = clone_agent_with_params(
      root, {"generate_content_config.effort": "high"}
  )
  whole_clone = clone_agent_with_params(
      root, {"generate_content_config": {"effort": "medium"}}
  )

  assert isinstance(dotted_clone, LlmAgent)
  assert isinstance(
      dotted_clone.generate_content_config, _EffortGenerateContentConfig
  )
  assert dotted_clone.generate_content_config.effort == "high"
  assert dotted_clone.generate_content_config.temperature == pytest.approx(0.2)
  assert isinstance(whole_clone, LlmAgent)
  assert isinstance(
      whole_clone.generate_content_config, _EffortGenerateContentConfig
  )
  assert whole_clone.generate_content_config.effort == "medium"

  with pytest.raises(ValidationError, match="thinking_level is not supported"):
    clone_agent_with_params(
        root,
        {
            "generate_content_config.thinking_config.thinking_level": (
                types.ThinkingLevel.HIGH
            )
        },
    )


def test_camel_case_config_aliases_apply_and_sync_planner() -> None:
  """camelCase aliases work for config, http_options, and BuiltInPlanner."""
  root = LlmAgent(
      name="Root",
      model="gemini-2.5-flash",
      planner=BuiltInPlanner(
          thinking_config=types.ThinkingConfig(
              include_thoughts=True, thinking_budget=1024
          )
      ),
      generate_content_config=types.GenerateContentConfig(
          temperature=0.3,
          http_options=types.HttpOptions(headers={"x-a": "1"}),
      ),
  )

  cloned = clone_agent_with_params(
      root,
      {
          "generate_content_config.maxOutputTokens": 512,
          "generate_content_config.httpOptions.apiVersion": "v1",
          "generate_content_config.thinkingConfig.thinkingBudget": 256,
      },
  )

  assert isinstance(cloned, LlmAgent)
  cfg = cloned.generate_content_config
  assert cfg is not None
  assert cfg.max_output_tokens == 512
  assert cfg.temperature == pytest.approx(0.3)
  assert cfg.http_options is not None
  assert cfg.http_options.api_version == "v1"
  assert cfg.http_options.headers == {"x-a": "1"}
  expected_tc = types.ThinkingConfig(include_thoughts=True, thinking_budget=256)
  assert cfg.thinking_config == expected_tc
  assert isinstance(cloned.planner, BuiltInPlanner)
  assert cloned.planner.thinking_config == expected_tc

  with pytest.raises(ValueError, match="Duplicate override"):
    clone_agent_with_params(
        root,
        {
            "generate_content_config.max_output_tokens": 128,
            "generate_content_config.maxOutputTokens": 256,
        },
    )


def test_swept_builtin_planner_is_isolated_across_clones() -> None:
  """A swept BuiltInPlanner instance is copied per clone, not shared."""
  shared_planner = BuiltInPlanner(
      thinking_config=types.ThinkingConfig(thinking_budget=1024)
  )
  root = LlmAgent(name="Root", model="gemini-2.5-flash")

  clone_a = clone_agent_with_params(root, {"planner": shared_planner})
  clone_b = clone_agent_with_params(root, {"planner": shared_planner})

  assert isinstance(clone_a, LlmAgent)
  assert isinstance(clone_b, LlmAgent)
  assert isinstance(clone_a.planner, BuiltInPlanner)
  assert isinstance(clone_b.planner, BuiltInPlanner)
  assert clone_a.planner is not shared_planner
  assert clone_a.planner is not clone_b.planner
  assert clone_a.planner.thinking_config is not shared_planner.thinking_config
  assert clone_a.planner.thinking_config is not clone_b.planner.thinking_config
  clone_a.planner.thinking_config.thinking_budget = 256
  assert shared_planner.thinking_config.thinking_budget == 1024
  assert clone_b.planner.thinking_config.thinking_budget == 1024


@pytest.mark.parametrize(
    ("bad_params", "expected_pattern"),
    [
        (
            {"generate_content_config.system_instruction": "Be brief."},
            r"LlmAgent\.instruction",
        ),
        (
            {"generate_content_config": {"system_instruction": "Be brief."}},
            r"LlmAgent\.instruction",
        ),
        (
            {
                "generate_content_config.tools": [
                    types.Tool(
                        function_declarations=[
                            types.FunctionDeclaration(name="ping")
                        ]
                    )
                ]
            },
            r"LlmAgent\.tools",
        ),
        (
            {
                "generate_content_config.response_schema": types.Schema(
                    type=types.Type.STRING
                )
            },
            r"LlmAgent\.output_schema",
        ),
        (
            {
                "generate_content_config.http_options.base_url": (
                    "https://example.test"
                )
            },
            r"Base URL",
        ),
    ],
)
def test_forbidden_llm_agent_config_fields_fail_fast(
    bad_params: dict[str, Any],
    expected_pattern: str,
) -> None:
  """LlmAgent.validate_generate_content_config runs on swept configs."""
  root = LlmAgent(name="Root", model="gemini-2.5-flash")

  with pytest.raises(ValueError, match=expected_pattern):
    clone_agent_with_params(root, bad_params)


def test_agent_tool_metadata_syncs_with_cloned_agent() -> None:
  """AgentTool name/description track overridden child fields unless custom."""
  helper = LlmAgent(
      name="Helper", model="gemini-2.5-flash", description="Old helper"
  )
  aliased = LlmAgent(
      name="Aliased", model="gemini-2.5-flash", description="Old aliased"
  )
  aliased_tool = AgentTool(agent=aliased)
  aliased_tool.name = "custom_tool_alias"
  root = LlmAgent(
      name="Root",
      model="gemini-2.5-flash",
      tools=[AgentTool(agent=helper), aliased_tool],
  )

  cloned = clone_agent_with_params(
      root,
      {
          "tools.Helper.name": "HelperV2",
          "tools.Helper.description": "New helper",
          "tools.Aliased.name": "AliasedV2",
          "tools.Aliased.description": "New aliased",
      },
  )

  assert isinstance(cloned, LlmAgent)
  tool_0, tool_1 = cloned.tools
  assert isinstance(tool_0, AgentTool)
  assert isinstance(tool_1, AgentTool)
  assert tool_0.name == "HelperV2"
  assert tool_0.description == "New helper"
  assert tool_1.name == "custom_tool_alias"
  assert tool_1.description == "New aliased"
  assert root.tools[0].name == "Helper"
  assert root.tools[0].description == "Old helper"


@pytest.mark.parametrize("reverse_order", [False, True])
def test_shared_agent_across_levels_preserves_identity_and_applies_override(
    reverse_order: bool,
) -> None:
  """Sub-agent also wrapped as an AgentTool on a sibling shares one clone."""
  shared = LlmAgent(name="A", model="gemini-2.5-flash")
  sibling = LlmAgent(
      name="B", model="gemini-2.5-flash", tools=[AgentTool(agent=shared)]
  )
  subs = [sibling, shared] if reverse_order else [shared, sibling]
  root = LlmAgent(name="root", model="gemini-2.5-flash", sub_agents=subs)

  cloned = clone_agent_with_params(
      root, {"sub_agents.A.model": "gemini-2.5-pro"}
  )

  assert isinstance(cloned, LlmAgent)
  cloned_shared = cloned.sub_agents[1 if reverse_order else 0]
  cloned_sibling = cloned.sub_agents[0 if reverse_order else 1]
  assert isinstance(cloned_shared, LlmAgent)
  assert isinstance(cloned_sibling, LlmAgent)
  cloned_tool = cloned_sibling.tools[0]
  assert isinstance(cloned_tool, AgentTool)
  assert cloned_shared is cloned_tool.agent
  assert cloned_shared.model == "gemini-2.5-pro"
  assert cloned_shared.parent_agent is cloned
  assert shared.model == "gemini-2.5-flash"
  assert shared.parent_agent is root


@pytest.mark.parametrize("reverse_order", [False, True])
def test_shared_agent_targeted_via_agent_tool_updates_sub_agent_clone(
    reverse_order: bool,
) -> None:
  """Targeting a shared agent through a sibling AgentTool updates both refs."""
  shared = LlmAgent(name="A", model="gemini-2.5-flash")
  sibling = LlmAgent(
      name="B", model="gemini-2.5-flash", tools=[AgentTool(agent=shared)]
  )
  subs = [sibling, shared] if reverse_order else [shared, sibling]
  root = LlmAgent(name="root", model="gemini-2.5-flash", sub_agents=subs)

  cloned = clone_agent_with_params(
      root, {"sub_agents.B.tools.A.model": "gemini-2.5-pro"}
  )

  assert isinstance(cloned, LlmAgent)
  cloned_shared = cloned.sub_agents[1 if reverse_order else 0]
  cloned_sibling = cloned.sub_agents[0 if reverse_order else 1]
  assert isinstance(cloned_shared, LlmAgent)
  assert isinstance(cloned_sibling, LlmAgent)
  cloned_tool = cloned_sibling.tools[0]
  assert isinstance(cloned_tool, AgentTool)
  assert cloned_shared is cloned_tool.agent
  assert cloned_shared.model == "gemini-2.5-pro"
  assert cloned_shared.parent_agent is cloned
  assert shared.model == "gemini-2.5-flash"
  assert shared.parent_agent is root


@pytest.mark.parametrize("reverse_order", [False, True])
def test_shared_agent_across_depths_preserves_parent_agent(
    reverse_order: bool,
) -> None:
  """Reusing a nested sub-agent via another branch's AgentTool keeps parent."""
  shared = LlmAgent(name="A", model="gemini-2.5-flash")
  branch_sub = LlmAgent(
      name="B1", model="gemini-2.5-flash", sub_agents=[shared]
  )
  branch_tool = LlmAgent(
      name="B2", model="gemini-2.5-flash", tools=[AgentTool(agent=shared)]
  )
  subs = (
      [branch_tool, branch_sub] if reverse_order else [branch_sub, branch_tool]
  )
  root = LlmAgent(name="root", model="gemini-2.5-flash", sub_agents=subs)

  cloned = clone_agent_with_params(
      root, {"sub_agents.B1.sub_agents.A.model": "gemini-2.5-pro"}
  )

  assert isinstance(cloned, LlmAgent)
  c_branch_sub = cloned.sub_agents[1 if reverse_order else 0]
  c_branch_tool = cloned.sub_agents[0 if reverse_order else 1]
  assert isinstance(c_branch_sub, LlmAgent)
  assert isinstance(c_branch_tool, LlmAgent)
  c_shared = c_branch_sub.sub_agents[0]
  c_tool = c_branch_tool.tools[0]
  assert isinstance(c_shared, LlmAgent)
  assert isinstance(c_tool, AgentTool)
  assert c_shared is c_tool.agent
  assert c_shared.model == "gemini-2.5-pro"
  assert c_shared.parent_agent is c_branch_sub
  assert shared.model == "gemini-2.5-flash"
  assert shared.parent_agent is branch_sub


@pytest.mark.parametrize("reverse_order", [False, True])
def test_single_turn_sub_agent_shared_with_sibling_agent_tool_stays_unified(
    reverse_order: bool,
) -> None:
  """A mode='single_turn' sub-agent also wrapped on a sibling clones once."""
  specialist = LlmAgent(
      name="Specialist", model="gemini-2.5-flash", mode="single_turn"
  )
  sibling = LlmAgent(
      name="Helper",
      model="gemini-2.5-flash",
      tools=[AgentTool(agent=specialist)],
  )
  root = LlmAgent(
      name="root",
      model="gemini-2.5-flash",
      sub_agents=[sibling, specialist]
      if reverse_order
      else [specialist, sibling],
  )

  cloned = clone_agent_with_params(
      root, {"sub_agents.Specialist.model": "gemini-2.5-pro"}
  )

  assert isinstance(cloned, LlmAgent)
  c_spec = next(a for a in cloned.sub_agents if a.name == "Specialist")
  c_helper = next(a for a in cloned.sub_agents if a.name == "Helper")
  assert isinstance(c_spec, LlmAgent) and isinstance(c_helper, LlmAgent)
  root_mode_tools = [t for t in cloned.tools if isinstance(t, AgentTool)]
  sibling_tool = c_helper.tools[0]
  assert len(root_mode_tools) == 1
  assert isinstance(sibling_tool, AgentTool)
  assert c_spec is root_mode_tools[0].agent
  assert c_spec is sibling_tool.agent
  assert c_spec.parent_agent is cloned
  assert c_spec.model == "gemini-2.5-pro"
  assert specialist.model == "gemini-2.5-flash"


def test_cross_level_shared_agent_syncs_agent_tool_metadata_across_siblings() -> (
    None
):
  """Updating name/description on a shared agent updates sibling tool metadata."""
  shared = LlmAgent(
      name="A", model="gemini-2.5-flash", description="Original desc"
  )
  default_tool = AgentTool(agent=shared)
  aliased_tool = AgentTool(agent=shared)
  aliased_tool.name = "custom_alias"
  b1 = LlmAgent(name="B1", model="gemini-2.5-flash", tools=[default_tool])
  b2 = LlmAgent(name="B2", model="gemini-2.5-flash", tools=[aliased_tool])
  root = LlmAgent(
      name="root", model="gemini-2.5-flash", sub_agents=[shared, b1, b2]
  )

  cloned = clone_agent_with_params(
      root,
      {
          "sub_agents.A.name": "A_v2",
          "sub_agents.A.description": "Updated desc",
      },
  )

  assert isinstance(cloned, LlmAgent)
  c_shared, c_b1, c_b2 = cloned.sub_agents
  assert isinstance(c_b1, LlmAgent) and isinstance(c_b2, LlmAgent)
  t1, t2 = c_b1.tools[0], c_b2.tools[0]
  assert isinstance(t1, AgentTool) and isinstance(t2, AgentTool)
  assert t1.agent is c_shared and t2.agent is c_shared
  assert t1.name == "A_v2"
  assert t1.description == "Updated desc"
  assert t2.name == "custom_alias"
  assert t2.description == "Updated desc"
  assert default_tool.name == "A"
  assert default_tool.description == "Original desc"


def test_shared_agent_tool_across_siblings_preserves_identity_and_none_parent() -> (
    None
):
  """A standalone AgentTool target shared by two siblings clones once."""
  helper = LlmAgent(name="Helper", model="gemini-2.5-flash")
  b1 = LlmAgent(
      name="B1", model="gemini-2.5-flash", tools=[AgentTool(agent=helper)]
  )
  b2 = LlmAgent(
      name="B2", model="gemini-2.5-flash", tools=[AgentTool(agent=helper)]
  )
  root = LlmAgent(name="root", model="gemini-2.5-flash", sub_agents=[b1, b2])

  cloned = clone_agent_with_params(
      root, {"sub_agents.B1.tools.Helper.model": "gemini-2.5-pro"}
  )

  assert isinstance(cloned, LlmAgent)
  c_b1, c_b2 = cloned.sub_agents
  assert isinstance(c_b1, LlmAgent) and isinstance(c_b2, LlmAgent)
  t1, t2 = c_b1.tools[0], c_b2.tools[0]
  assert isinstance(t1, AgentTool) and isinstance(t2, AgentTool)
  assert t1.agent is t2.agent
  assert isinstance(t1.agent, LlmAgent)
  assert t1.agent.model == "gemini-2.5-pro"
  assert t1.agent.parent_agent is None
  assert helper.model == "gemini-2.5-flash"
  assert helper.parent_agent is None


def test_shared_agent_merges_distinct_overrides_from_multiple_paths() -> None:
  """Non-conflicting overrides from two paths merge onto one shared clone."""
  shared = LlmAgent(
      name="A", model="gemini-2.5-flash", instruction="Original prompt"
  )
  sibling = LlmAgent(
      name="B", model="gemini-2.5-flash", tools=[AgentTool(agent=shared)]
  )
  root = LlmAgent(
      name="root", model="gemini-2.5-flash", sub_agents=[shared, sibling]
  )

  cloned = clone_agent_with_params(
      root,
      {
          "sub_agents.A.model": "gemini-2.5-pro",
          "sub_agents.A.generate_content_config.temperature": 0.2,
          "sub_agents.B.tools.A.instruction": "Updated prompt",
          "sub_agents.B.tools.A.generate_content_config.top_p": 0.9,
      },
  )

  assert isinstance(cloned, LlmAgent)
  c_shared, c_sibling = cloned.sub_agents
  assert isinstance(c_shared, LlmAgent) and isinstance(c_sibling, LlmAgent)
  c_tool = c_sibling.tools[0]
  assert isinstance(c_tool, AgentTool)
  assert c_shared is c_tool.agent
  assert c_shared.model == "gemini-2.5-pro"
  assert c_shared.instruction == "Updated prompt"
  assert c_shared.generate_content_config is not None
  assert c_shared.generate_content_config.temperature == pytest.approx(0.2)
  assert c_shared.generate_content_config.top_p == pytest.approx(0.9)
  assert shared.model == "gemini-2.5-flash"
  assert shared.instruction == "Original prompt"
  assert shared.generate_content_config is None


@pytest.mark.parametrize(
    ("bad_params", "expected_pattern"),
    [
        (
            {
                "sub_agents.A.model": "gemini-2.5-pro",
                "sub_agents.B1.tools.A.model": "gemini-2.5-flash-lite",
            },
            r"Conflicting overrides for 'model' on shared agent 'A'",
        ),
        (
            {
                "sub_agents.B1.tools.A.model": "gemini-2.5-pro",
                "sub_agents.B2.tools.A.model": "gemini-2.5-flash-lite",
            },
            r"Conflicting overrides for 'model' on shared agent 'A'",
        ),
        (
            {
                "sub_agents.A.generate_content_config.max_output_tokens": 128,
                "sub_agents.B1.tools.A.generate_content_config.maxOutputTokens": (
                    256
                ),
            },
            (
                r"Duplicate override for"
                r" 'generate_content_config\.max_output_tokens'"
            ),
        ),
        (
            {
                "sub_agents.A.generate_content_config": (
                    types.GenerateContentConfig(temperature=0.2)
                ),
                "sub_agents.B1.tools.A.generate_content_config.temperature": (
                    0.7
                ),
            },
            r"Cannot set both 'generate_content_config' as a whole and",
        ),
    ],
)
def test_shared_agent_conflicting_overrides_raise_value_error(
    bad_params: dict[str, Any],
    expected_pattern: str,
) -> None:
  """Conflicting overrides targeting the same shared agent fail fast."""
  shared = LlmAgent(name="A", model="gemini-2.5-flash")
  b1 = LlmAgent(
      name="B1", model="gemini-2.5-flash", tools=[AgentTool(agent=shared)]
  )
  b2 = LlmAgent(
      name="B2", model="gemini-2.5-flash", tools=[AgentTool(agent=shared)]
  )
  root = LlmAgent(
      name="root", model="gemini-2.5-flash", sub_agents=[shared, b1, b2]
  )

  with pytest.raises(ValueError, match=expected_pattern):
    clone_agent_with_params(root, bad_params)


@pytest.mark.parametrize(
    ("sub_agents_path", "child_override_path"),
    [
        (
            "sub_agents.A.sub_agents",
            "sub_agents.B.tools.A.sub_agents.NewLeaf.model",
        ),
        (
            "sub_agents.B.tools.A.sub_agents",
            "sub_agents.A.sub_agents.NewLeaf.model",
        ),
    ],
)
def test_structural_override_on_shared_agent_resolves_regardless_of_depth(
    sub_agents_path: str,
    child_override_path: str,
) -> None:
  """Sweeping sub_agents on a shared agent works regardless of alias depth."""
  old_leaf = LlmAgent(name="OldLeaf", model="gemini-2.5-flash")
  new_leaf = LlmAgent(name="NewLeaf", model="gemini-2.5-flash")
  shared = LlmAgent(name="A", model="gemini-2.5-flash", sub_agents=[old_leaf])
  sibling = LlmAgent(
      name="B", model="gemini-2.5-flash", tools=[AgentTool(agent=shared)]
  )
  root = LlmAgent(
      name="root", model="gemini-2.5-flash", sub_agents=[shared, sibling]
  )

  cloned = clone_agent_with_params(
      root,
      {
          sub_agents_path: [new_leaf],
          child_override_path: "gemini-2.5-pro",
      },
  )

  assert isinstance(cloned, LlmAgent)
  c_shared, c_sibling = cloned.sub_agents
  assert isinstance(c_shared, LlmAgent) and isinstance(c_sibling, LlmAgent)
  c_tool = c_sibling.tools[0]
  assert isinstance(c_tool, AgentTool)
  assert c_shared is c_tool.agent
  assert len(c_shared.sub_agents) == 1
  c_leaf = c_shared.sub_agents[0]
  assert isinstance(c_leaf, LlmAgent)
  assert c_leaf.name == "NewLeaf"
  assert c_leaf.model == "gemini-2.5-pro"
  assert c_leaf.parent_agent is c_shared
  assert new_leaf.model == "gemini-2.5-flash"
  assert new_leaf.parent_agent is None


def test_replaced_same_named_child_targets_new_child_not_old_shared_ref() -> (
    None
):
  """Replacing a child named Leaf routes Leaf overrides to the replacement."""
  old_leaf = LlmAgent(name="Leaf", model="gemini-2.5-flash")
  new_leaf = LlmAgent(name="Leaf", model="gemini-2.5-flash-lite")
  shared = LlmAgent(name="A", model="gemini-2.5-flash", sub_agents=[old_leaf])
  b1 = LlmAgent(
      name="B1", model="gemini-2.5-flash", tools=[AgentTool(agent=shared)]
  )
  b2 = LlmAgent(
      name="B2", model="gemini-2.5-flash", tools=[AgentTool(agent=old_leaf)]
  )
  root = LlmAgent(
      name="root", model="gemini-2.5-flash", sub_agents=[shared, b1, b2]
  )

  cloned = clone_agent_with_params(
      root,
      {
          "sub_agents.A.sub_agents.Leaf.model": "gemini-2.5-pro",
          "sub_agents.B1.tools.A.sub_agents": [new_leaf],
      },
  )

  assert isinstance(cloned, LlmAgent)
  c_shared, _, c_b2 = cloned.sub_agents
  assert isinstance(c_shared, LlmAgent) and isinstance(c_b2, LlmAgent)
  c_new_leaf = c_shared.sub_agents[0]
  c_b2_tool = c_b2.tools[0]
  assert isinstance(c_new_leaf, LlmAgent) and isinstance(c_b2_tool, AgentTool)
  assert isinstance(c_b2_tool.agent, LlmAgent)
  assert c_new_leaf.model == "gemini-2.5-pro"
  assert c_b2_tool.agent.model == "gemini-2.5-flash"
  assert c_new_leaf is not c_b2_tool.agent


def test_override_on_removed_child_fails_even_when_still_reachable_elsewhere() -> (
    None
):
  """Clearing sub_agents via deeper alias rejects overrides on removed child."""
  old_leaf = LlmAgent(name="Leaf", model="gemini-2.5-flash")
  shared = LlmAgent(name="A", model="gemini-2.5-flash", sub_agents=[old_leaf])
  sibling = LlmAgent(
      name="B", model="gemini-2.5-flash", tools=[AgentTool(agent=shared)]
  )
  root = LlmAgent(
      name="root",
      model="gemini-2.5-flash",
      sub_agents=[shared, sibling],
      tools=[AgentTool(agent=old_leaf)],
  )

  with pytest.raises(
      ValueError,
      match=(
          r"Parameter 'sub_agents\.A\.sub_agents\.Leaf\.model': agent 'A' has"
          r" no sub-agent named 'Leaf'"
      ),
  ):
    clone_agent_with_params(
        root,
        {
            "sub_agents.A.sub_agents.Leaf.model": "gemini-2.5-pro",
            "sub_agents.B.tools.A.sub_agents": [],
        },
    )


def test_deeper_alias_introducing_duplicate_sub_agents_is_rejected() -> None:
  """Duplicate sub-agents added via a deeper alias still trigger ValueError."""
  d1 = LlmAgent(name="dup", model="gemini-2.5-flash")
  d2 = LlmAgent(name="dup", model="gemini-2.5-flash-lite")
  shared = LlmAgent(name="A", model="gemini-2.5-flash", sub_agents=[d1])
  sibling = LlmAgent(
      name="B", model="gemini-2.5-flash", tools=[AgentTool(agent=shared)]
  )
  root = LlmAgent(
      name="root", model="gemini-2.5-flash", sub_agents=[shared, sibling]
  )

  with pytest.raises(
      ValueError,
      match=(
          r"Parameter 'sub_agents\.A\.sub_agents\.dup\.model': agent 'A' has"
          r" multiple sub-agents named 'dup'"
      ),
  ):
    clone_agent_with_params(
        root,
        {
            "sub_agents.A.sub_agents.dup.model": "gemini-2.5-pro",
            "sub_agents.B.tools.A.sub_agents": [d1, d2],
        },
    )


@pytest.mark.parametrize(
    ("bad_params", "expected_pattern"),
    [
        (
            {
                "sub_agents.B1.sub_agents": ["USE_SHARED"],
                "sub_agents.B2.sub_agents": ["USE_SHARED"],
            },
            r"appears in sub_agents of both 'B1' and 'B2'",
        ),
        (
            {"sub_agents.B1.sub_agents": ["USE_SHARED", "USE_SHARED"]},
            r"appears multiple times in sub_agents of 'B1'",
        ),
    ],
)
def test_reusing_same_agent_in_multiple_sub_agents_slots_raises(
    bad_params: dict[str, Any],
    expected_pattern: str,
) -> None:
  """An agent cannot be attached to multiple sub_agents slots."""
  worker = LlmAgent(name="Worker", model="gemini-2.5-flash")
  b1 = LlmAgent(name="B1", model="gemini-2.5-flash")
  b2 = LlmAgent(name="B2", model="gemini-2.5-flash")
  root = LlmAgent(name="root", model="gemini-2.5-flash", sub_agents=[b1, b2])
  resolved_params = {
      k: [worker if item == "USE_SHARED" else item for item in v]
      for k, v in bad_params.items()
  }

  with pytest.raises(ValueError, match=expected_pattern):
    clone_agent_with_params(root, resolved_params)


def test_circular_agent_tool_reference_raises_value_error() -> None:
  """Circular sub_agents/AgentTool graphs fail fast instead of recursing."""
  root = LlmAgent(name="A", model="gemini-2.5-flash")
  child = LlmAgent(
      name="B", model="gemini-2.5-flash", tools=[AgentTool(agent=root)]
  )
  root.sub_agents = [child]

  with pytest.raises(ValueError, match=r"Cycle detected while cloning"):
    clone_agent_with_params(root, {})


@pytest.mark.parametrize(
    "override",
    [
        {"generate_content_config.thinking_config.thinking_budget": 1024},
        {"generate_content_config.thinkingConfig.thinkingBudget": 1024},
        {"generate_content_config.thinking_config": {"thinking_budget": 1024}},
    ],
)
def test_dotted_thinking_override_prefers_builtin_planner_over_config(
    override: dict[str, Any],
) -> None:
  """Dotted thinking overrides merge from BuiltInPlanner when both are set."""
  root = LlmAgent(
      name="root",
      model="gemini-2.5-flash",
      generate_content_config=types.GenerateContentConfig(
          temperature=0.2,
          thinking_config=types.ThinkingConfig(
              include_thoughts=False, thinking_budget=64
          ),
      ),
      planner=BuiltInPlanner(
          thinking_config=types.ThinkingConfig(
              include_thoughts=True, thinking_budget=128
          )
      ),
  )

  cloned = clone_agent_with_params(root, override)

  assert isinstance(cloned, LlmAgent)
  assert isinstance(cloned.planner, BuiltInPlanner)
  assert cloned.planner.thinking_config.include_thoughts is True
  assert cloned.planner.thinking_config.thinking_budget == 1024
  assert cloned.generate_content_config is not None
  assert cloned.generate_content_config.temperature == pytest.approx(0.2)
  assert cloned.generate_content_config.thinking_config is not None
  assert cloned.generate_content_config.thinking_config.include_thoughts is True
  assert cloned.generate_content_config.thinking_config.thinking_budget == 1024
  assert isinstance(root.planner, BuiltInPlanner)
  assert root.planner.thinking_config.thinking_budget == 128
  assert root.generate_content_config is not None
  assert root.generate_content_config.thinking_config is not None
  assert root.generate_content_config.thinking_config.thinking_budget == 64


@pytest.mark.parametrize("has_base_thinking", [False, True])
def test_explicit_planner_override_does_not_leak_old_planner_thinking_fields(
    has_base_thinking: bool,
) -> None:
  """Replacing planner does not copy old planner fields into dotted thinking."""
  base_cfg = (
      types.GenerateContentConfig(
          thinking_config=types.ThinkingConfig(
              include_thoughts=False, thinking_budget=64
          )
      )
      if has_base_thinking
      else None
  )
  root = LlmAgent(
      name="root",
      model="gemini-2.5-flash",
      generate_content_config=base_cfg,
      planner=BuiltInPlanner(
          thinking_config=types.ThinkingConfig(
              include_thoughts=True, thinking_budget=128
          )
      ),
  )

  cloned = clone_agent_with_params(
      root,
      {
          "planner": None,
          "generate_content_config.thinking_config.thinking_budget": 512,
      },
  )

  assert isinstance(cloned, LlmAgent)
  assert cloned.planner is None
  assert cloned.generate_content_config is not None
  assert cloned.generate_content_config.thinking_config is not None
  assert cloned.generate_content_config.thinking_config.thinking_budget == 512
  expected_thoughts = False if has_base_thinking else None
  assert (
      cloned.generate_content_config.thinking_config.include_thoughts
      is expected_thoughts
  )


def test_builtin_planner_with_none_thinking_config_clones_without_crashing() -> (
    None
):
  """A BuiltInPlanner carrying None thinking_config still clones safely."""
  planner = BuiltInPlanner(thinking_config=types.ThinkingConfig())
  planner.thinking_config = None  # type: ignore[assignment]
  root = LlmAgent(name="root", model="gemini-2.5-flash", planner=planner)

  cloned = clone_agent_with_params(root, {})

  assert isinstance(cloned, LlmAgent)
  assert isinstance(cloned.planner, BuiltInPlanner)
  assert cloned.planner is not planner
  assert cloned.planner.thinking_config is None


@pytest.mark.parametrize("swept", [False, True])
def test_duplicate_sub_agent_name_raises_when_targeted(swept: bool) -> None:
  """Targeting a duplicate sub-agent name fails fast with ValueError."""
  duplicates = [
      LlmAgent(name="helper", model="gemini-2.5-flash"),
      LlmAgent(name="helper", model="gemini-2.5-flash-lite"),
  ]
  root = LlmAgent(
      name="root",
      model="gemini-2.5-flash",
      sub_agents=[] if swept else duplicates,
  )
  params: dict[str, Any] = {"sub_agents.helper.model": "gemini-2.5-pro"}
  if swept:
    params["sub_agents"] = duplicates

  with pytest.raises(ValueError, match=r"multiple sub-agents named 'helper'"):
    clone_agent_with_params(root, params)


@pytest.mark.parametrize("swept", [False, True])
def test_duplicate_agent_tool_name_raises_when_targeted(swept: bool) -> None:
  """Targeting a duplicate AgentTool agent name fails fast with ValueError."""
  duplicates = [
      AgentTool(agent=LlmAgent(name="helper", model="gemini-2.5-flash")),
      AgentTool(agent=LlmAgent(name="helper", model="gemini-2.5-flash-lite")),
  ]
  root = LlmAgent(
      name="root", model="gemini-2.5-flash", tools=[] if swept else duplicates
  )
  params: dict[str, Any] = {"tools.helper.model": "gemini-2.5-pro"}
  if swept:
    params["tools"] = duplicates

  with pytest.raises(
      ValueError, match=r"multiple AgentTool agents named 'helper'"
  ):
    clone_agent_with_params(root, params)


def test_untargeted_duplicate_sub_agent_names_clone_cleanly() -> None:
  """Duplicate sibling names do not fail when another unique sibling is targeted."""
  h1 = LlmAgent(name="helper", model="gemini-2.5-flash")
  h2 = LlmAgent(name="helper", model="gemini-2.5-flash-lite")
  unique = LlmAgent(name="unique", model="gemini-2.5-flash")
  dup_root = LlmAgent(
      name="root", model="gemini-2.5-flash", sub_agents=[h1, h2, unique]
  )

  cloned = clone_agent_with_params(
      dup_root, {"sub_agents.unique.model": "gemini-2.5-pro"}
  )

  cloned_subs = cloned.sub_agents
  assert all(isinstance(s, LlmAgent) for s in cloned_subs)
  models = [s.model for s in cloned_subs if isinstance(s, LlmAgent)]
  assert models == [
      "gemini-2.5-flash",
      "gemini-2.5-flash-lite",
      "gemini-2.5-pro",
  ]
  assert unique.model == "gemini-2.5-flash"


def test_repeated_same_agent_in_multiple_agent_tools_is_unambiguous() -> None:
  """Two AgentTools wrapping the same agent instance target one shared clone."""
  shared = LlmAgent(name="Helper", model="gemini-2.5-flash")
  tool_root = LlmAgent(
      name="root",
      model="gemini-2.5-flash",
      tools=[AgentTool(agent=shared), AgentTool(agent=shared)],
  )

  cloned_tools = clone_agent_with_params(
      tool_root, {"tools.Helper.model": "gemini-2.5-pro"}
  )

  assert isinstance(cloned_tools, LlmAgent)
  t0, t1 = cloned_tools.tools
  assert isinstance(t0, AgentTool) and isinstance(t1, AgentTool)
  assert t0.agent is t1.agent
  assert isinstance(t0.agent, LlmAgent)
  assert t0.agent.model == "gemini-2.5-pro"
  assert shared.model == "gemini-2.5-flash"


@pytest.mark.parametrize(
    ("bad_params", "expected_pattern"),
    [
        (
            {"sub_agents.Parent.sub_agents.Ghost.model": "gemini-2.5-pro"},
            r"Parameter 'sub_agents\.Parent\.sub_agents\.Ghost\.model': agent"
            r" 'Parent' has no sub-agent named 'Ghost'",
        ),
        (
            {"sub_agents.Parent.tools.Sub.model": "gemini-2.5-pro"},
            r"Parameter 'sub_agents\.Parent\.tools\.Sub\.model':.*"
            r"use 'sub_agents\.Parent\.sub_agents\.Sub\.model'",
        ),
        (
            {"sub_agents.Parent.temperature": 0.5},
            r"Parameter 'sub_agents\.Parent\.temperature' is not a field.*"
            r"use 'sub_agents\.Parent\.generate_content_config\.temperature'",
        ),
    ],
)
def test_nested_invalid_parameter_errors_report_full_paths_and_hints(
    bad_params: dict[str, Any],
    expected_pattern: str,
) -> None:
  """Errors at depth >= 1 preserve the full parameter path and prefixed hints."""
  sub = LlmAgent(name="Sub", model="gemini-2.5-flash", mode="single_turn")
  parent = LlmAgent(name="Parent", model="gemini-2.5-flash", sub_agents=[sub])
  root = LlmAgent(name="Root", model="gemini-2.5-flash", sub_agents=[parent])

  with pytest.raises(ValueError, match=expected_pattern):
    clone_agent_with_params(root, bad_params)


@pytest.mark.parametrize("reverse_order", [False, True])
def test_dependent_nested_structural_override_via_deeper_shared_alias(
    reverse_order: bool,
) -> None:
  """Dependent structural overrides on a shared agent converge regardless of depth."""
  old_leaf = LlmAgent(name="OldLeaf", model="gemini-2.5-flash")
  new_leaf = LlmAgent(name="NewLeaf", model="gemini-2.5-flash")
  grandchild = LlmAgent(name="Grandchild", model="gemini-2.5-flash")
  shared_a = LlmAgent(name="A", model="gemini-2.5-flash", sub_agents=[old_leaf])
  branch_b = LlmAgent(
      name="B", model="gemini-2.5-flash", tools=[AgentTool(agent=shared_a)]
  )
  root = LlmAgent(
      name="Root", model="gemini-2.5-flash", sub_agents=[shared_a, branch_b]
  )
  entries: list[tuple[str, Any]] = [
      ("sub_agents.B.tools.A.sub_agents", [new_leaf]),
      ("sub_agents.A.sub_agents.NewLeaf.tools", [_noop_tool]),
      ("sub_agents.A.sub_agents.NewLeaf.sub_agents", [grandchild]),
      (
          "sub_agents.A.sub_agents.NewLeaf.sub_agents.Grandchild.model",
          "gemini-2.5-pro",
      ),
  ]
  if reverse_order:
    entries.reverse()

  cloned = clone_agent_with_params(root, dict(entries))

  cloned_a, cloned_b = cloned.sub_agents
  assert isinstance(cloned_a, LlmAgent)
  assert isinstance(cloned_b, LlmAgent)
  b_tool = cloned_b.tools[0]
  assert isinstance(b_tool, AgentTool)
  assert b_tool.agent is cloned_a
  assert len(cloned_a.sub_agents) == 1
  cloned_leaf = cloned_a.sub_agents[0]
  assert isinstance(cloned_leaf, LlmAgent)
  assert cloned_leaf.name == "NewLeaf"
  assert cloned_leaf.tools == [_noop_tool]
  assert len(cloned_leaf.sub_agents) == 1
  cloned_grand = cloned_leaf.sub_agents[0]
  assert isinstance(cloned_grand, LlmAgent)
  assert cloned_grand.model == "gemini-2.5-pro"
  assert cloned_grand.parent_agent is cloned_leaf
  assert grandchild.model == "gemini-2.5-flash"
  assert new_leaf.sub_agents == []


def test_same_named_replacement_on_shared_parent_avoids_false_conflict() -> (
    None
):
  """Replacing a same-named shared leaf via a deeper alias does not conflict."""
  old_leaf = LlmAgent(name="Leaf", model="gemini-2.5-flash")
  new_leaf = LlmAgent(name="Leaf", model="gemini-2.5-flash")
  shared_a = LlmAgent(name="A", model="gemini-2.5-flash", sub_agents=[old_leaf])
  b1 = LlmAgent(
      name="B1", model="gemini-2.5-flash", tools=[AgentTool(agent=shared_a)]
  )
  b2 = LlmAgent(
      name="B2", model="gemini-2.5-flash", tools=[AgentTool(agent=old_leaf)]
  )
  root = LlmAgent(
      name="Root", model="gemini-2.5-flash", sub_agents=[shared_a, b1, b2]
  )

  cloned = clone_agent_with_params(
      root,
      {
          "sub_agents.B1.tools.A.sub_agents": [new_leaf],
          "sub_agents.A.sub_agents.Leaf.tools": [_noop_tool],
          "sub_agents.B2.tools.Leaf.tools": [],
      },
  )

  cloned_a, _, cloned_b2 = cloned.sub_agents
  assert isinstance(cloned_a, LlmAgent)
  assert isinstance(cloned_b2, LlmAgent)
  cloned_new = cloned_a.sub_agents[0]
  b2_tool = cloned_b2.tools[0]
  assert isinstance(cloned_new, LlmAgent)
  assert isinstance(b2_tool, AgentTool)
  assert isinstance(b2_tool.agent, LlmAgent)
  assert cloned_new is not b2_tool.agent
  assert cloned_new.tools == [_noop_tool]
  assert b2_tool.agent.tools == []


def test_deduplicating_duplicate_sub_agents_via_deeper_alias_succeeds() -> None:
  """Replacing duplicate siblings via a deeper alias unblocks targeting by name."""
  d1 = LlmAgent(name="dup", model="gemini-2.5-flash")
  d2 = LlmAgent(name="dup", model="gemini-2.5-flash")
  unique_dup = LlmAgent(name="dup", model="gemini-2.5-flash")
  leaf = LlmAgent(name="Leaf", model="gemini-2.5-flash")
  shared_a = LlmAgent(name="A", model="gemini-2.5-flash", sub_agents=[d1, d2])
  branch_b = LlmAgent(
      name="B", model="gemini-2.5-flash", tools=[AgentTool(agent=shared_a)]
  )
  root = LlmAgent(
      name="Root", model="gemini-2.5-flash", sub_agents=[shared_a, branch_b]
  )

  cloned = clone_agent_with_params(
      root,
      {
          "sub_agents.B.tools.A.sub_agents": [unique_dup],
          "sub_agents.A.sub_agents.dup.sub_agents": [leaf],
      },
  )

  cloned_a = cloned.sub_agents[0]
  assert len(cloned_a.sub_agents) == 1
  assert [c.name for c in cloned_a.sub_agents[0].sub_agents] == ["Leaf"]


def test_phantom_clearing_chain_converges_without_dropping_other_branch() -> (
    None
):
  """Stale pass-0 structural overrides are cleared before final convergence."""
  s3 = LlmAgent(name="S3", model="gemini-2.5-flash")
  old_s2 = LlmAgent(name="S2", model="gemini-2.5-flash", sub_agents=[s3])
  new_s2 = LlmAgent(name="S2", model="gemini-2.5-flash")
  leaf = LlmAgent(name="Leaf", model="gemini-2.5-flash")
  s1 = LlmAgent(name="S1", model="gemini-2.5-flash", sub_agents=[old_s2])
  p1 = LlmAgent(
      name="P1", model="gemini-2.5-flash", tools=[AgentTool(agent=s1)]
  )
  p2 = LlmAgent(
      name="P2", model="gemini-2.5-flash", tools=[AgentTool(agent=old_s2)]
  )
  root = LlmAgent(
      name="Root", model="gemini-2.5-flash", sub_agents=[s1, p1, p2]
  )

  cloned = clone_agent_with_params(
      root,
      {
          "sub_agents.P1.tools.S1.sub_agents": [new_s2],
          "sub_agents.S1.sub_agents.S2.sub_agents": [],
          "sub_agents.P2.tools.S2.sub_agents.S3.sub_agents": [leaf],
      },
  )

  cloned_s1, _, cloned_p2 = cloned.sub_agents
  assert isinstance(cloned_p2, LlmAgent)
  assert len(cloned_s1.sub_agents) == 1
  assert cloned_s1.sub_agents[0].sub_agents == []
  p2_tool = cloned_p2.tools[0]
  assert isinstance(p2_tool, AgentTool)
  cloned_old_s2 = p2_tool.agent
  assert len(cloned_old_s2.sub_agents) == 1
  assert [c.name for c in cloned_old_s2.sub_agents[0].sub_agents] == ["Leaf"]


def test_circular_structural_override_dependency_raises() -> None:
  """Self-removing structural overrides fail fast as circular dependencies."""
  agent_a = LlmAgent(name="A", model="gemini-2.5-flash")
  agent_x = LlmAgent(
      name="X", model="gemini-2.5-flash", tools=[AgentTool(agent=agent_a)]
  )
  agent_a.sub_agents = [agent_x]
  root = LlmAgent(name="Root", model="gemini-2.5-flash", sub_agents=[agent_a])

  with pytest.raises(
      ValueError, match=r"Circular sub_agents/tools override dependency"
  ):
    clone_agent_with_params(
        root,
        {"sub_agents.A.sub_agents.X.tools.A.sub_agents": []},
    )


def test_config_key_ending_in_tools_is_not_treated_as_structural() -> None:
  """Dotted config paths ending in `.tools` are not treated as structural."""
  old_leaf = LlmAgent(name="OldLeaf", model="gemini-2.5-flash")
  new_leaf = LlmAgent(name="NewLeaf", model="gemini-2.5-flash")
  shared_a = LlmAgent(name="A", model="gemini-2.5-flash", sub_agents=[old_leaf])
  branch_b = LlmAgent(
      name="B", model="gemini-2.5-flash", tools=[AgentTool(agent=shared_a)]
  )
  root = LlmAgent(
      name="Root", model="gemini-2.5-flash", sub_agents=[shared_a, branch_b]
  )

  cloned = clone_agent_with_params(
      root,
      {
          "sub_agents.B.tools.A.sub_agents": [new_leaf],
          "sub_agents.A.sub_agents.NewLeaf.generate_content_config.labels.tools": (
              "v1"
          ),
      },
  )

  cloned_leaf = cloned.sub_agents[0].sub_agents[0]
  assert isinstance(cloned_leaf, LlmAgent)
  assert cloned_leaf.generate_content_config is not None
  assert cloned_leaf.generate_content_config.labels == {"tools": "v1"}


@pytest.mark.parametrize(
    ("bad_params", "expected_pattern"),
    [
        ({"sub_agents": 123}, r"'sub_agents' override must be an iterable"),
        ({"sub_agents": "bad"}, r"'sub_agents' override must be an iterable"),
        ({"sub_agents": b"bad"}, r"'sub_agents' override must be an iterable"),
        (
            {"sub_agents": memoryview(b"abc")},
            r"'sub_agents' override must be an iterable",
        ),
        ({"sub_agents": None}, r"'sub_agents' override must be an iterable"),
        (
            {"sub_agents": {"a": LlmAgent(name="a", model="gemini-2.5-flash")}},
            r"'sub_agents' override must be an iterable",
        ),
        (
            {"sub_agents": LlmAgent(name="a", model="gemini-2.5-flash")},
            r"'sub_agents' override must be an iterable, got LlmAgent",
        ),
        (
            {"sub_agents": [123]},
            r"all elements of 'sub_agents' must be BaseAgent instances",
        ),
        (
            {"sub_agents": [None]},
            r"all elements of 'sub_agents' must be BaseAgent instances",
        ),
        ({"tools": 123}, r"'tools' override must be an iterable"),
        ({"tools": "bad"}, r"'tools' override must be an iterable"),
        ({"tools": b"bad"}, r"'tools' override must be an iterable"),
        (
            {"tools": memoryview(b"abc")},
            r"'tools' override must be an iterable",
        ),
        ({"tools": None}, r"'tools' override must be an iterable"),
        (
            {"tools": types.Tool(google_search=types.GoogleSearch())},
            r"'tools' override must be an iterable, got Tool",
        ),
        (
            {"tools": LlmAgent(name="a", model="gemini-2.5-flash")},
            r"'tools' override must be an iterable, got LlmAgent",
        ),
    ],
)
def test_malformed_structural_collection_override_raises_value_error(
    bad_params: dict[str, Any],
    expected_pattern: str,
) -> None:
  """Invalid sub_agents/tools values raise ValueError instead of TypeError."""
  root = LlmAgent(name="Root", model="gemini-2.5-flash")

  with pytest.raises(ValueError, match=expected_pattern):
    clone_agent_with_params(root, bad_params)


def test_single_use_generators_for_sub_agents_and_tools_are_not_exhausted() -> (
    None
):
  """Generator overrides for sub_agents and tools materialize without loss."""
  child = LlmAgent(name="Child", model="gemini-2.5-flash")
  helper = LlmAgent(name="Helper", model="gemini-2.5-flash")
  root = LlmAgent(name="Root", model="gemini-2.5-flash")

  cloned = clone_agent_with_params(
      root,
      {
          "sub_agents": (c for c in [child]),
          "tools": (t for t in [AgentTool(agent=helper)]),
          "sub_agents.Child.model": "gemini-2.5-pro",
          "tools.Helper.model": "gemini-2.5-flash-lite",
      },
  )

  assert isinstance(cloned, LlmAgent)
  assert len(cloned.sub_agents) == 1
  cloned_child = cloned.sub_agents[0]
  assert isinstance(cloned_child, LlmAgent)
  assert cloned_child.model == "gemini-2.5-pro"
  assert len(cloned.tools) == 1
  cloned_tool = cloned.tools[0]
  assert isinstance(cloned_tool, AgentTool)
  assert isinstance(cloned_tool.agent, LlmAgent)
  assert cloned_tool.agent.model == "gemini-2.5-flash-lite"


def test_swept_empty_sub_agents_and_tools_do_not_alias_caller_lists() -> None:
  """Swept empty or non-AgentTool lists are copied per clone."""
  child = LlmAgent(name="Child", model="gemini-2.5-flash")
  root = LlmAgent(name="Root", model="gemini-2.5-flash", sub_agents=[child])
  empty_subs: list[LlmAgent] = []
  swept_tools = [_noop_tool]

  c1 = clone_agent_with_params(
      root, {"sub_agents": empty_subs, "tools": swept_tools}
  )
  c2 = clone_agent_with_params(
      root, {"sub_agents": empty_subs, "tools": swept_tools}
  )

  assert isinstance(c1, LlmAgent)
  assert isinstance(c2, LlmAgent)
  assert c1.sub_agents == []
  assert c1.sub_agents is not empty_subs
  assert c1.sub_agents is not c2.sub_agents
  assert c1.tools == [_noop_tool]
  assert c1.tools is not swept_tools
  assert c1.tools is not c2.tools


def test_builtin_planner_subclass_preserved_on_clone_and_thinking_sync() -> (
    None
):
  """BuiltInPlanner subclasses retain their class and custom attributes."""

  class _CustomPlanner(BuiltInPlanner):

    def __init__(self, thinking_config: types.ThinkingConfig, tag: str) -> None:
      super().__init__(thinking_config=thinking_config)
      self.tag = tag

  planner = _CustomPlanner(
      thinking_config=types.ThinkingConfig(
          include_thoughts=True, thinking_budget=128
      ),
      tag="custom",
  )
  root = LlmAgent(name="Root", model="gemini-2.5-flash", planner=planner)

  plain = clone_agent_with_params(root, {})
  synced = clone_agent_with_params(
      root, {"generate_content_config.thinking_config.thinking_budget": 512}
  )

  assert isinstance(plain, LlmAgent)
  assert isinstance(plain.planner, _CustomPlanner)
  assert plain.planner is not planner
  assert plain.planner.tag == "custom"
  assert plain.planner.thinking_config is not planner.thinking_config
  assert isinstance(synced, LlmAgent)
  assert isinstance(synced.planner, _CustomPlanner)
  assert synced.planner.tag == "custom"
  assert synced.planner.thinking_config.include_thoughts is True
  assert synced.planner.thinking_config.thinking_budget == 512


def test_child_agents_named_tools_or_sub_agents_route_cleanly() -> None:
  """Child agents literally named `tools` or `sub_agents` route accurately."""
  sub_named_tools = LlmAgent(name="tools", model="gemini-2.5-flash")
  tool_named_subs = LlmAgent(name="sub_agents", model="gemini-2.5-flash")
  root = LlmAgent(
      name="Root",
      model="gemini-2.5-flash",
      sub_agents=[sub_named_tools],
      tools=[AgentTool(agent=tool_named_subs)],
  )

  cloned = clone_agent_with_params(
      root,
      {
          "sub_agents.tools.model": "gemini-2.5-pro",
          "sub_agents.tools.tools": [_noop_tool],
          "tools.sub_agents.model": "gemini-2.5-flash-lite",
      },
  )

  assert isinstance(cloned, LlmAgent)
  cloned_sub = cloned.sub_agents[0]
  assert isinstance(cloned_sub, LlmAgent)
  assert cloned_sub.model == "gemini-2.5-pro"
  assert cloned_sub.tools == [_noop_tool]
  cloned_tool = cloned.tools[0]
  assert isinstance(cloned_tool, AgentTool)
  assert isinstance(cloned_tool.agent, LlmAgent)
  assert cloned_tool.agent.model == "gemini-2.5-flash-lite"


def test_same_agent_swept_into_sub_agents_across_different_depths_raises() -> (
    None
):
  """An agent cannot be a sub_agent of both a parent and its ancestor."""
  shared = LlmAgent(name="Shared", model="gemini-2.5-flash")
  branch = LlmAgent(
      name="Branch", model="gemini-2.5-flash", sub_agents=[shared]
  )
  root = LlmAgent(name="Root", model="gemini-2.5-flash", sub_agents=[branch])

  with pytest.raises(ValueError, match=r"single parent"):
    clone_agent_with_params(root, {"sub_agents": [branch, shared]})


def test_empty_pydantic_basemodel_rejected_for_sub_agents_and_tools() -> None:
  """Zero-field BaseModel instances are rejected rather than unpacked empty."""

  class _EmptyModel(BaseModel):
    pass

  child = LlmAgent(name="Child", model="gemini-2.5-flash")
  root = LlmAgent(name="Root", model="gemini-2.5-flash", sub_agents=[child])

  with pytest.raises(
      ValueError, match=r"'sub_agents' override must be an iterable"
  ):
    clone_agent_with_params(root, {"sub_agents": _EmptyModel()})
  with pytest.raises(ValueError, match=r"'tools' override must be an iterable"):
    clone_agent_with_params(root, {"tools": _EmptyModel()})


def test_acyclic_dag_edge_reversal_converges_for_all_key_orders() -> None:
  """Edge reversal with same-named replacement converges in every key order."""
  b = LlmAgent(name="B", model="gemini-2.5-flash")
  a = LlmAgent(name="A", model="gemini-2.5-flash", sub_agents=[b])
  c = LlmAgent(name="C", model="gemini-2.5-flash", tools=[AgentTool(agent=b)])
  root = LlmAgent(name="Root", model="gemini-2.5-flash", sub_agents=[a, c])
  b_new = LlmAgent(name="B", model="gemini-2.5-flash")
  z = LlmAgent(name="Z", model="gemini-2.5-flash")
  items: list[tuple[str, Any]] = [
      ("sub_agents.A.sub_agents.B.tools", [AgentTool(agent=z)]),
      ("sub_agents.C.tools.B.tools.A.sub_agents", [b_new]),
      ("sub_agents.C.tools.B.tools", [AgentTool(agent=a)]),
  ]

  for perm in itertools.permutations(items):
    cloned = clone_agent_with_params(root, dict(perm))
    cloned_a, cloned_c = cloned.sub_agents
    assert isinstance(cloned_a, LlmAgent)
    assert isinstance(cloned_c, LlmAgent)
    cloned_b_new = cloned_a.sub_agents[0]
    assert isinstance(cloned_b_new, LlmAgent)
    assert len(cloned_b_new.tools) == 1
    z_tool = cloned_b_new.tools[0]
    assert isinstance(z_tool, AgentTool)
    assert z_tool.agent.name == "Z"
    c_tool = cloned_c.tools[0]
    assert isinstance(c_tool, AgentTool)
    cloned_b = c_tool.agent
    assert isinstance(cloned_b, LlmAgent)
    assert cloned_b is not cloned_b_new
    b_tool = cloned_b.tools[0]
    assert isinstance(b_tool, AgentTool)
    assert b_tool.agent is cloned_a


def test_different_depth_edge_reversal_converges_for_all_key_orders() -> None:
  """Multi-depth edge reversal avoids phantom shadowing across key orders."""
  b = LlmAgent(name="B", model="gemini-2.5-flash")
  a = LlmAgent(name="A", model="gemini-2.5-flash", tools=[AgentTool(agent=b)])
  c2 = LlmAgent(name="C2", model="gemini-2.5-flash", tools=[AgentTool(agent=b)])
  c = LlmAgent(name="C", model="gemini-2.5-flash", sub_agents=[c2])
  d = LlmAgent(name="D", model="gemini-2.5-flash", tools=[AgentTool(agent=b)])
  root = LlmAgent(name="Root", model="gemini-2.5-flash", sub_agents=[a, c, d])
  b_new = LlmAgent(name="B", model="gemini-2.5-flash")
  z = LlmAgent(name="Z", model="gemini-2.5-flash")
  items: list[tuple[str, Any]] = [
      ("sub_agents.C.sub_agents.C2.tools.B.tools", [AgentTool(agent=a)]),
      ("sub_agents.D.tools.B.tools.A.tools", [AgentTool(agent=b_new)]),
      ("sub_agents.A.tools.B.tools", [AgentTool(agent=z)]),
  ]

  for perm in itertools.permutations(items):
    cloned = clone_agent_with_params(root, dict(perm))
    cloned_a, cloned_c, cloned_d = cloned.sub_agents
    assert isinstance(cloned_a, LlmAgent)
    assert isinstance(cloned_c, LlmAgent)
    assert isinstance(cloned_d, LlmAgent)
    a_tool = cloned_a.tools[0]
    assert isinstance(a_tool, AgentTool)
    cloned_b_new = a_tool.agent
    assert isinstance(cloned_b_new, LlmAgent)
    z_tool = cloned_b_new.tools[0]
    assert isinstance(z_tool, AgentTool)
    assert z_tool.agent.name == "Z"
    d_tool = cloned_d.tools[0]
    assert isinstance(d_tool, AgentTool)
    cloned_b = d_tool.agent
    assert isinstance(cloned_b, LlmAgent)
    assert cloned_b is not cloned_b_new
    b_tool = cloned_b.tools[0]
    assert isinstance(b_tool, AgentTool)
    assert b_tool.agent is cloned_a


def test_custom_base_agent_with_non_field_tools_property_clones_cleanly() -> (
    None
):
  """A custom BaseAgent exposing `@property def tools` does not crash clone."""
  helper = LlmAgent(name="Helper", model="gemini-2.5-flash")

  class _PropToolsAgent(BaseAgent):

    @property
    def tools(self) -> list[Any]:
      return [AgentTool(agent=helper)]

    async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Any, None]:
      del ctx
      if False:  # pragma: no cover
        yield

  root = _PropToolsAgent(name="Root")
  cloned = clone_agent_with_params(root, {})

  assert isinstance(cloned, _PropToolsAgent)
  assert cloned is not root
  with pytest.raises(ValueError, match=r"has no AgentTool agent named"):
    clone_agent_with_params(root, {"tools.Helper.model": "gemini-2.5-pro"})


def test_monotone_commit_prevents_period2_phantom_clearing_oscillation() -> (
    None
):
  """Acyclic multi-alias overrides avoid period-2 phantom clearing cycles."""
  b_old = LlmAgent(name="B", model="gemini-2.5-flash")
  a = LlmAgent(name="A", model="gemini-2.5-flash", sub_agents=[b_old])
  d = LlmAgent(name="D", model="gemini-2.5-flash", tools=[AgentTool(agent=a)])
  c = LlmAgent(name="C", model="gemini-2.5-flash", sub_agents=[d])
  p = LlmAgent(
      name="P", model="gemini-2.5-flash", tools=[AgentTool(agent=b_old)]
  )
  root = LlmAgent(name="Root", model="gemini-2.5-flash", sub_agents=[a, c, p])
  c_new = LlmAgent(name="C", model="gemini-2.5-flash")
  b_new = LlmAgent(
      name="B", model="gemini-2.5-flash", tools=[AgentTool(agent=c_new)]
  )
  items: list[tuple[str, Any]] = [
      ("sub_agents.P.tools.B.tools", [AgentTool(agent=c)]),
      ("sub_agents.A.sub_agents.B.tools.C.sub_agents", []),
      ("sub_agents.C.sub_agents.D.tools.A.sub_agents", [b_new]),
  ]

  for perm in itertools.permutations(items):
    cloned = clone_agent_with_params(root, dict(perm))
    cloned_a, cloned_c, cloned_p = cloned.sub_agents
    assert isinstance(cloned_a, LlmAgent)
    assert isinstance(cloned_c, LlmAgent)
    assert isinstance(cloned_p, LlmAgent)
    assert len(cloned_c.sub_agents) == 1
    assert cloned_c.sub_agents[0].name == "D"
    cloned_b_new = cloned_a.sub_agents[0]
    assert isinstance(cloned_b_new, LlmAgent)
    b_new_tool = cloned_b_new.tools[0]
    assert isinstance(b_new_tool, AgentTool)
    assert b_new_tool.agent.sub_agents == []
    p_tool = cloned_p.tools[0]
    assert isinstance(p_tool, AgentTool)
    cloned_b_old = p_tool.agent
    assert isinstance(cloned_b_old, LlmAgent)
    b_old_tool = cloned_b_old.tools[0]
    assert isinstance(b_old_tool, AgentTool)
    assert b_old_tool.agent is cloned_c


def test_monotone_commit_prevents_premature_phantom_eviction() -> None:
  """Delayed upstream unblock is not lost to premature pass-0 phantom clear."""
  b_old = LlmAgent(name="B", model="gemini-2.5-flash")
  a = LlmAgent(
      name="A", model="gemini-2.5-flash", tools=[AgentTool(agent=b_old)]
  )
  e = LlmAgent(name="E", model="gemini-2.5-flash")
  c = LlmAgent(name="C", model="gemini-2.5-flash", tools=[AgentTool(agent=e)])
  p = LlmAgent(
      name="P", model="gemini-2.5-flash", tools=[AgentTool(agent=b_old)]
  )
  q2 = LlmAgent(name="Q2", model="gemini-2.5-flash", tools=[AgentTool(agent=e)])
  q = LlmAgent(name="Q", model="gemini-2.5-flash", sub_agents=[q2])
  root = LlmAgent(
      name="Root", model="gemini-2.5-flash", sub_agents=[a, c, p, q]
  )
  d = LlmAgent(name="D", model="gemini-2.5-flash", tools=[AgentTool(agent=a)])
  c_new = LlmAgent(name="C", model="gemini-2.5-flash")
  b_new = LlmAgent(
      name="B", model="gemini-2.5-flash", tools=[AgentTool(agent=c_new)]
  )
  items: list[tuple[str, Any]] = [
      ("sub_agents.P.tools.B.tools", [AgentTool(agent=c)]),
      ("sub_agents.A.tools.B.tools.C.tools", []),
      ("sub_agents.C.tools.E.tools.D.tools.A.tools", [AgentTool(agent=b_new)]),
      ("sub_agents.Q.sub_agents.Q2.tools.E.tools", [AgentTool(agent=d)]),
  ]

  for perm in itertools.permutations(items):
    cloned = clone_agent_with_params(root, dict(perm))
    cloned_a, cloned_c, _, cloned_q = cloned.sub_agents
    assert isinstance(cloned_a, LlmAgent)
    assert isinstance(cloned_c, LlmAgent)
    assert isinstance(cloned_q, LlmAgent)
    a_tool = cloned_a.tools[0]
    assert isinstance(a_tool, AgentTool)
    cloned_b_new = a_tool.agent
    assert isinstance(cloned_b_new, LlmAgent)
    b_new_tool = cloned_b_new.tools[0]
    assert isinstance(b_new_tool, AgentTool)
    assert isinstance(b_new_tool.agent, LlmAgent)
    assert b_new_tool.agent.tools == []
    c_tool = cloned_c.tools[0]
    assert isinstance(c_tool, AgentTool)
    assert c_tool.agent.name == "E"


def test_conflicting_same_named_sub_agents_reports_conflict_not_duplicate() -> (
    None
):
  """Cross-depth conflicting same-named sub_agents reports a conflict error."""
  leaf1 = LlmAgent(name="Leaf", model="gemini-2.5-flash")
  leaf2 = LlmAgent(name="Leaf", model="gemini-2.5-flash")
  a = LlmAgent(name="A", model="gemini-2.5-flash")
  b = LlmAgent(name="B", model="gemini-2.5-flash", tools=[AgentTool(agent=a)])
  root = LlmAgent(name="Root", model="gemini-2.5-flash", sub_agents=[a, b])

  with pytest.raises(
      ValueError, match=r"Conflicting overrides for 'sub_agents' on shared"
  ):
    clone_agent_with_params(
        root,
        {
            "sub_agents.A.sub_agents": [leaf1],
            "sub_agents.B.tools.A.sub_agents": [leaf2],
            "sub_agents.B.tools.A.sub_agents.Leaf.model": "gemini-2.5-pro",
        },
    )


@pytest.mark.parametrize("multi_depth", [False, True])
def test_default_outgoing_edge_reversal_converges_for_all_key_orders(
    multi_depth: bool,
) -> None:
  """Un-overridden default edges on B stay intact during 2-hop reversals."""
  k = LlmAgent(name="K", model="gemini-2.5-flash")
  b = LlmAgent(name="B", model="gemini-2.5-flash", tools=[AgentTool(agent=k)])
  if multi_depth:
    target_parent = LlmAgent(
        name="A2", model="gemini-2.5-flash", sub_agents=[b]
    )
    a = LlmAgent(name="A", model="gemini-2.5-flash", sub_agents=[target_parent])
    parent_name = "A2"
    b_path = "sub_agents.A.sub_agents.A2.sub_agents.B.tools"
  else:
    a = LlmAgent(name="A", model="gemini-2.5-flash", sub_agents=[b])
    target_parent = a
    parent_name = "A"
    b_path = "sub_agents.A.sub_agents.B.tools"
  c = LlmAgent(name="C", model="gemini-2.5-flash", tools=[AgentTool(agent=b)])
  d = LlmAgent(name="D", model="gemini-2.5-flash", tools=[AgentTool(agent=k)])
  root = LlmAgent(name="Root", model="gemini-2.5-flash", sub_agents=[a, c, d])
  b_new = LlmAgent(name="B", model="gemini-2.5-flash")
  z = LlmAgent(name="Z", model="gemini-2.5-flash")
  items: list[tuple[str, Any]] = [
      ("sub_agents.D.tools.K.tools", [AgentTool(agent=target_parent)]),
      (f"sub_agents.C.tools.B.tools.K.tools.{parent_name}.sub_agents", [b_new]),
      (b_path, [AgentTool(agent=z)]),
  ]

  for perm in itertools.permutations(items):
    cloned = clone_agent_with_params(root, dict(perm))
    cloned_a, cloned_c, _ = cloned.sub_agents
    cloned_parent = cloned_a.sub_agents[0] if multi_depth else cloned_a
    assert isinstance(cloned_parent, LlmAgent)
    cloned_b_new = cloned_parent.sub_agents[0]
    assert isinstance(cloned_b_new, LlmAgent)
    z_tool = cloned_b_new.tools[0]
    assert isinstance(z_tool, AgentTool)
    assert z_tool.agent.name == "Z"
    assert isinstance(cloned_c, LlmAgent)
    c_tool = cloned_c.tools[0]
    assert isinstance(c_tool, AgentTool)
    cloned_b = c_tool.agent
    assert isinstance(cloned_b, LlmAgent)
    assert cloned_b is not cloned_b_new
    k_tool = cloned_b.tools[0]
    assert isinstance(k_tool, AgentTool)
    assert k_tool.agent.name == "K"


def test_custom_base_agent_with_non_field_planner_and_model_properties() -> (
    None
):
  """Custom BaseAgent subclasses with @property planner/model clone cleanly."""

  class _PropAgent(BaseAgent):

    @property
    def planner(self) -> BuiltInPlanner:
      return BuiltInPlanner(
          thinking_config=types.ThinkingConfig(thinking_budget=64)
      )

    @property
    def model(self) -> BaseLlm:
      return _StubBaseLlm()

    @property
    def generate_content_config(self) -> types.GenerateContentConfig:
      return types.GenerateContentConfig(temperature=0.2)

    async def _run_async_impl(self, ctx: Any) -> AsyncGenerator[Any, None]:
      del ctx
      if False:  # pragma: no cover
        yield

  root = _PropAgent(name="Root")
  cloned = clone_agent_with_params(root, {})

  assert isinstance(cloned, _PropAgent)
  assert cloned is not root


def test_strict_fixed_point_post_check_rejects_swallowed_structural_conflicts() -> (
    None
):
  """Conflicting multi-depth structural overrides cannot be silently dropped."""
  a = LlmAgent(name="A", model="gemini-2.5-flash")
  q = LlmAgent(name="X", model="gemini-2.5-flash")
  p2 = LlmAgent(name="P2", model="gemini-2.5-flash", tools=[AgentTool(agent=a)])
  p1 = LlmAgent(name="P1", model="gemini-2.5-flash", sub_agents=[p2])
  r4 = LlmAgent(name="R4", model="gemini-2.5-flash", tools=[AgentTool(agent=q)])
  r3 = LlmAgent(name="R3", model="gemini-2.5-flash", sub_agents=[r4])
  r2 = LlmAgent(name="R2", model="gemini-2.5-flash", sub_agents=[r3])
  r1 = LlmAgent(name="R1", model="gemini-2.5-flash", sub_agents=[r2])
  root = LlmAgent(
      name="Root", model="gemini-2.5-flash", sub_agents=[a, q, p1, r1]
  )
  m1_r = LlmAgent(
      name="M1", model="gemini-2.5-flash", tools=[AgentTool(agent=q)]
  )
  m2_r = LlmAgent(
      name="M2", model="gemini-2.5-flash", tools=[AgentTool(agent=q)]
  )
  leaf_right = LlmAgent(
      name="Leaf", model="gemini-2.5-flash", sub_agents=[m1_r, m2_r]
  )
  dummy1 = LlmAgent(name="X", model="gemini-2.5-flash")
  dummy2 = LlmAgent(name="X", model="gemini-2.5-flash")
  m1_w = LlmAgent(
      name="M1", model="gemini-2.5-flash", tools=[AgentTool(agent=dummy1)]
  )
  m2_w = LlmAgent(
      name="M2", model="gemini-2.5-flash", tools=[AgentTool(agent=dummy2)]
  )
  leaf_wrong = LlmAgent(
      name="Leaf", model="gemini-2.5-flash", sub_agents=[m1_w, m2_w]
  )
  other = LlmAgent(name="A", model="gemini-2.5-flash")
  params = {
      "sub_agents.A.sub_agents.Leaf.sub_agents.M1.tools.X.tools": [
          AgentTool(agent=other)
      ],
      "sub_agents.A.sub_agents.Leaf.sub_agents.M2.tools.X.tools": [
          AgentTool(agent=a)
      ],
      "sub_agents.R1.sub_agents.R2.sub_agents.R3.sub_agents.R4.tools.X.tools": (
          []
      ),
      "sub_agents.X.tools.A.sub_agents": [leaf_wrong],
      "sub_agents.P1.sub_agents.P2.tools.A.sub_agents": [leaf_right],
      "sub_agents.A.sub_agents.Leaf.model": "gemini-2.5-pro",
  }

  with pytest.raises(ValueError, match=r"Conflicting overrides|no AgentTool"):
    clone_agent_with_params(root, params)


def test_mutual_phantom_deadlock_resolves_unique_acyclic_fixed_point() -> None:
  """Bounded search resolves mutual-phantom stalls in every key order."""
  b_old = LlmAgent(name="B", model="gemini-2.5-flash")
  a = LlmAgent(name="A", model="gemini-2.5-flash", sub_agents=[b_old])
  d_old = LlmAgent(
      name="D", model="gemini-2.5-flash", tools=[AgentTool(agent=a)]
  )
  e = LlmAgent(name="E", model="gemini-2.5-flash", sub_agents=[d_old])
  p = LlmAgent(
      name="P", model="gemini-2.5-flash", tools=[AgentTool(agent=b_old)]
  )
  root = LlmAgent(name="Root", model="gemini-2.5-flash", sub_agents=[a, e, p])
  e_new = LlmAgent(name="E", model="gemini-2.5-flash")
  b_new = LlmAgent(
      name="B", model="gemini-2.5-flash", tools=[AgentTool(agent=e_new)]
  )
  a_other = LlmAgent(name="A", model="gemini-2.5-flash")
  d_new = LlmAgent(
      name="D", model="gemini-2.5-flash", tools=[AgentTool(agent=a_other)]
  )
  items: list[tuple[str, Any]] = [
      ("sub_agents.P.tools.B.tools", [AgentTool(agent=e)]),
      ("sub_agents.E.sub_agents.D.tools.A.sub_agents", [b_new]),
      ("sub_agents.A.sub_agents.B.tools.E.sub_agents", [d_new]),
      ("sub_agents.A.sub_agents.B.tools.E.sub_agents.D.tools", []),
  ]

  for perm in itertools.permutations(items):
    cloned = clone_agent_with_params(root, dict(perm))
    cloned_a, cloned_e, cloned_p = cloned.sub_agents
    assert isinstance(cloned_a, LlmAgent)
    assert isinstance(cloned_e, LlmAgent)
    assert isinstance(cloned_p, LlmAgent)
    cloned_b_new = cloned_a.sub_agents[0]
    assert isinstance(cloned_b_new, LlmAgent)
    b_new_tool = cloned_b_new.tools[0]
    assert isinstance(b_new_tool, AgentTool)
    cloned_e_new = b_new_tool.agent
    assert cloned_e_new is not cloned_e
    cloned_d_new = cloned_e_new.sub_agents[0]
    assert isinstance(cloned_d_new, LlmAgent)
    assert cloned_d_new.tools == []
    assert cloned_e.sub_agents[0].name == "D"
    p_tool = cloned_p.tools[0]
    assert isinstance(p_tool, AgentTool)
    cloned_b_old = p_tool.agent
    assert isinstance(cloned_b_old, LlmAgent)
    b_old_tool = cloned_b_old.tools[0]
    assert isinstance(b_old_tool, AgentTool)
    assert b_old_tool.agent is cloned_e


def _build_ambiguous_two_solution_gadget(
    prefix: str,
) -> tuple[list[LlmAgent], dict[str, Any]]:
  """Builds a symmetric 4-key gadget with two valid acyclic fixed points."""
  x_old = LlmAgent(name=f"{prefix}X", model="gemini-2.5-flash")
  y_old = LlmAgent(name=f"{prefix}Y", model="gemini-2.5-flash")
  a = LlmAgent(
      name=f"{prefix}A",
      model="gemini-2.5-flash",
      tools=[AgentTool(agent=x_old)],
  )
  b = LlmAgent(
      name=f"{prefix}B",
      model="gemini-2.5-flash",
      tools=[AgentTool(agent=y_old)],
  )
  p1 = LlmAgent(
      name=f"{prefix}P1",
      model="gemini-2.5-flash",
      tools=[AgentTool(agent=x_old)],
  )
  p2 = LlmAgent(
      name=f"{prefix}P2",
      model="gemini-2.5-flash",
      tools=[AgentTool(agent=y_old)],
  )
  x_new = LlmAgent(
      name=f"{prefix}X",
      model="gemini-2.5-flash",
      tools=[
          AgentTool(agent=LlmAgent(name=f"{prefix}B", model="gemini-2.5-flash"))
      ],
  )
  y_new = LlmAgent(
      name=f"{prefix}Y",
      model="gemini-2.5-flash",
      tools=[
          AgentTool(agent=LlmAgent(name=f"{prefix}A", model="gemini-2.5-flash"))
      ],
  )
  return [a, b, p1, p2], {
      f"sub_agents.{prefix}P1.tools.{prefix}X.tools": [AgentTool(agent=b)],
      f"sub_agents.{prefix}P2.tools.{prefix}Y.tools": [AgentTool(agent=a)],
      f"sub_agents.{prefix}A.tools.{prefix}X.tools.{prefix}B.tools": [
          AgentTool(agent=y_new)
      ],
      f"sub_agents.{prefix}B.tools.{prefix}Y.tools.{prefix}A.tools": [
          AgentTool(agent=x_new)
      ],
  }


def _build_unique_deadlock_gadget(
    prefix: str,
) -> tuple[list[LlmAgent], dict[str, Any]]:
  """Builds a 4-key mutual-phantom gadget with one unique fixed point."""
  b_old = LlmAgent(name=f"{prefix}B", model="gemini-2.5-flash")
  a = LlmAgent(name=f"{prefix}A", model="gemini-2.5-flash", sub_agents=[b_old])
  d_old = LlmAgent(
      name=f"{prefix}D", model="gemini-2.5-flash", tools=[AgentTool(agent=a)]
  )
  e = LlmAgent(name=f"{prefix}E", model="gemini-2.5-flash", sub_agents=[d_old])
  p = LlmAgent(
      name=f"{prefix}P",
      model="gemini-2.5-flash",
      tools=[AgentTool(agent=b_old)],
  )
  e_new = LlmAgent(name=f"{prefix}E", model="gemini-2.5-flash")
  b_new = LlmAgent(
      name=f"{prefix}B",
      model="gemini-2.5-flash",
      tools=[AgentTool(agent=e_new)],
  )
  a_other = LlmAgent(name=f"{prefix}A", model="gemini-2.5-flash")
  d_new = LlmAgent(
      name=f"{prefix}D",
      model="gemini-2.5-flash",
      tools=[AgentTool(agent=a_other)],
  )
  return [a, e, p], {
      f"sub_agents.{prefix}P.tools.{prefix}B.tools": [AgentTool(agent=e)],
      f"sub_agents.{prefix}E.sub_agents.{prefix}D.tools.{prefix}A.sub_agents": [
          b_new
      ],
      f"sub_agents.{prefix}A.sub_agents.{prefix}B.tools.{prefix}E.sub_agents": [
          d_new
      ],
      f"sub_agents.{prefix}A.sub_agents.{prefix}B.tools.{prefix}E.sub_agents.{prefix}D.tools": [],
  }


def test_ambiguous_two_solution_structural_dependency_raises() -> None:
  """Symmetric two-solution structural overrides fail fast as ambiguous."""
  subs, params = _build_ambiguous_two_solution_gadget("G0_")
  root = LlmAgent(name="Root", model="gemini-2.5-flash", sub_agents=subs)
  items = list(params.items())

  for perm in (items, list(reversed(items))):
    with pytest.raises(
        ValueError, match=r"Ambiguous circular sub_agents/tools"
    ):
      clone_agent_with_params(root, dict(perm))


def test_stalled_search_budget_exhaustion_fails_closed_even_with_one_solution() -> (
    None
):
  """Exhausting search budget never silently accepts an unverified solution."""
  subs, params = _build_ambiguous_two_solution_gadget("G0_")
  for i in range(1, 4):
    extra_subs, extra_params = _build_unique_deadlock_gadget(f"G{i}_")
    subs.extend(extra_subs)
    params.update(extra_params)
  root = LlmAgent(name="Root", model="gemini-2.5-flash", sub_agents=subs)
  items = list(params.items())

  for perm in (items, list(reversed(items))):
    with pytest.raises(
        ValueError,
        match=r"(exceeded search budget|Ambiguous circular)",
    ):
      clone_agent_with_params(root, dict(perm))


def test_wide_duplicate_stalled_search_respects_budget_and_fails_fast() -> None:
  """Wide duplicate branching terminates within search budget and raises."""
  dups = [LlmAgent(name="Dup", model="gemini-2.5-flash") for _ in range(80)]
  root = LlmAgent(name="Root", model="gemini-2.5-flash", sub_agents=dups)

  with pytest.raises(
      ValueError,
      match=r"(exceeded search budget|multiple sub-agents named 'Dup')",
  ):
    clone_agent_with_params(
        root,
        {
            "sub_agents.Dup.sub_agents": [],
            "sub_agents.Dup.tools": [],
        },
    )
