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

"""Resolves the agent's tools into ``llm_request.tools_dict``."""

from __future__ import annotations

import asyncio
from typing import AsyncGenerator
from typing import cast
from typing import TYPE_CHECKING

from google.genai import types
from typing_extensions import override

from ....agents.invocation_context import InvocationContext
from ....agents.readonly_context import ReadonlyContext
from ....events.event import Event
from ....models.llm_request import LlmRequest
from ....tools.base_toolset import BaseToolset
from ....tools.tool_context import ToolContext
from .._base_llm_processor import BaseLlmRequestProcessor
from ._live_caller import _is_streaming_tool

if TYPE_CHECKING:
  from ....agents.llm_agent import LlmAgent


async def process_agent_tools(
    invocation_context: InvocationContext,
    llm_request: LlmRequest,
) -> None:
  """Process the agent's tools and populate ``llm_request.tools_dict``.

  Iterates over the agent's ``tools`` list, converts each tool union
  (callable, BaseTool, or BaseToolset) into resolved ``BaseTool``
  instances, and calls ``process_llm_request`` on each to register
  tool declarations in the request.

  Tool-union resolution is dispatched concurrently via ``asyncio.gather``
  to overlap I/O-bound listings (e.g. MCP ``list_tools`` over the
  network). The subsequent ``process_llm_request`` calls are kept
  serial in the original ``agent.tools`` order: some tools read/write
  ``llm_request`` state (e.g. ``GoogleSearchTool`` writes
  ``llm_request.model``; ``ComputerUseToolset`` performs an idempotency
  check on ``llm_request.config.tools``) and rely on observing the
  post-state of earlier tools.

  After this function returns, ``llm_request.tools_dict`` maps tool
  names to ``BaseTool`` instances ready for function call dispatch.

  Args:
    invocation_context: The invocation context (``agent`` is read from
      ``invocation_context.agent``).
    llm_request: The LLM request to populate with tool declarations.
  """
  raw_agent = invocation_context.agent
  if (
      raw_agent is None
      or not hasattr(raw_agent, 'tools')
      or not raw_agent.tools
  ):
    invocation_context.canonical_tools_cache = []
    return
  agent = cast('LlmAgent', raw_agent)

  from ..extensions._agent_transfer import _get_transfer_targets

  multiple_tools = len(agent.tools) > 1 or bool(_get_transfer_targets(agent))
  model = agent.canonical_model

  from ....agents.llm_agent import _convert_tool_union_to_tools

  # Resolve tool_unions in parallel. ``asyncio.gather`` preserves
  # input order in the returned list, so the serial commit phase below
  # still observes ``agent.tools`` order. If any resolution raises,
  # gather cancels the siblings and propagates -- same observable
  # behavior as the previous serial loop, which would propagate the
  # first exception and abandon the rest.
  resolved_tools_per_union = await asyncio.gather(*(
      _convert_tool_union_to_tools(
          tool_union,
          ReadonlyContext(invocation_context),
          model,
          multiple_tools,
      )
      for tool_union in agent.tools
  ))

  # Serial commit phase, in original ``agent.tools`` order. Mutations
  # to ``llm_request`` and reads of its state (model, config.tools,
  # tools_dict) preserve today's ordering semantics exactly.
  for tool_union, tools in zip(agent.tools, resolved_tools_per_union):
    tool_context = ToolContext(invocation_context)

    # If it's a toolset, process it first
    if isinstance(tool_union, BaseToolset):
      await tool_union.process_llm_request(
          tool_context=tool_context, llm_request=llm_request
      )

    # Then process all tools from this tool union
    for tool in tools:
      await tool.process_llm_request(
          tool_context=tool_context, llm_request=llm_request
      )

  if invocation_context.live_request_queue is not None:
    _mark_live_function_declaration_behavior(llm_request)
  else:
    _check_builtin_search_with_function_calling(agent, llm_request)

  # Reuse this exact, current-step resolution in after-model processing. Tool
  # sets can change between model steps, so the cache is refreshed each time.
  invocation_context.canonical_tools_cache = [
      tool for tools in resolved_tools_per_union for tool in tools
  ]


# Built-in search fields on ``types.Tool`` that Gemini models before 3.0
# reject when combined with function declarations, mapped to a readable label.
_BUILTIN_SEARCH_LABELS = {
    'google_search': 'GoogleSearchTool',
    'google_search_retrieval': 'GoogleSearchTool',
    'enterprise_web_search': 'EnterpriseWebSearchTool',
}


def _get_builtin_search_labels(tool: types.Tool) -> list[str]:
  """Returns labels for the built-in search tools configured on ``tool``."""
  labels = [
      label
      for field, label in _BUILTIN_SEARCH_LABELS.items()
      if getattr(tool, field, None) is not None
  ]
  if tool.retrieval is not None and tool.retrieval.vertex_ai_search:
    labels.append('VertexAiSearchTool')
  return labels


_MAX_REPORTED_FUNCTION_NAMES = 5


def _is_gemini_before_3(model_string: str | None) -> bool:
  """Returns whether ``model_string`` names a Gemini model older than 3.0."""
  from packaging.version import InvalidVersion
  from packaging.version import Version

  from ....utils.model_name_utils import extract_model_name
  from ....utils.model_name_utils import is_gemini_model

  if not model_string or not is_gemini_model(model_string):
    return False
  model_name = extract_model_name(model_string)
  version_string = model_name[len('gemini-') :].split('-', 1)[0]
  try:
    return Version(version_string).major < 3
  except InvalidVersion:
    return False


def _check_builtin_search_with_function_calling(
    agent: LlmAgent, llm_request: LlmRequest
) -> None:
  """Raises if built-in search and function tools are mixed on Gemini < 3.0.

  Gemini models before 3.0 reject a request that contains both a built-in
  search tool and function declarations with a backend ``400
  INVALID_ARGUMENT`` that does not explain how to fix the agent. This check
  surfaces the same incompatibility locally, with actionable guidance.

  Args:
    agent: The agent whose tools were resolved into ``llm_request``.
    llm_request: The request after all agent tools have been processed.

  Raises:
    ValueError: If the request mixes built-in search tools with function
      declarations and targets a Gemini model older than 3.0.
  """
  model = llm_request.model
  if not _is_gemini_before_3(model):
    return
  config_tools = llm_request.config.tools if llm_request.config else None
  if not config_tools:
    return

  builtin_labels: list[str] = []
  function_names: list[str] = []
  for tool in config_tools:
    if not isinstance(tool, types.Tool):
      continue
    for label in _get_builtin_search_labels(tool):
      if label not in builtin_labels:
        builtin_labels.append(label)
    function_names.extend(
        declaration.name
        for declaration in tool.function_declarations or []
        if declaration.name
    )
  if not builtin_labels or not function_names:
    return

  if len(function_names) > _MAX_REPORTED_FUNCTION_NAMES:
    shown = ', '.join(function_names[:_MAX_REPORTED_FUNCTION_NAMES])
    remaining = len(function_names) - _MAX_REPORTED_FUNCTION_NAMES
    formatted_functions = f'{shown}, ... (+{remaining} more)'
  else:
    formatted_functions = ', '.join(function_names)

  remedies = ['use a Gemini 3+ model']
  bypassable = [
      label
      for label in builtin_labels
      if label in ('GoogleSearchTool', 'VertexAiSearchTool')
  ]
  if bypassable:
    remedies.append(
        f'set bypass_multi_tools_limit=True on {" and ".join(bypassable)}'
    )
  remedies.append(
      'move the built-in search tool into a dedicated sub-agent or AgentTool'
  )
  if len(remedies) == 2:
    remedies_text = f'{remedies[0]} or {remedies[1]}'
  else:
    remedies_text = f'{", ".join(remedies[:-1])}, or {remedies[-1]}'
  raise ValueError(
      f"Agent '{agent.name}' is configured with {', '.join(builtin_labels)}"
      f' together with function tools ({formatted_functions}) on'
      f" model '{model}'. Gemini models before 3.0 do not allow built-in"
      ' search tools to be combined with function calling in the same'
      f' request. To use them together, {remedies_text}.'
  )


def _mark_live_function_declaration_behavior(llm_request: LlmRequest) -> None:
  """Sets behavior for live tools in the LLM request."""
  if not llm_request.config.tools:
    return
  for gemini_tool in llm_request.config.tools:
    if not isinstance(gemini_tool, types.Tool):
      continue
    for declaration in gemini_tool.function_declarations or []:
      declaration_name = declaration.name
      if declaration_name is None:
        continue
      tool = llm_request.tools_dict.get(declaration_name)
      if tool is None:
        continue
      if _is_streaming_tool(tool):
        declaration.behavior = types.Behavior.NON_BLOCKING
      elif tool.behavior is not None:
        declaration.behavior = tool.behavior
      elif tool.response_scheduling is not None:
        declaration.behavior = types.Behavior.NON_BLOCKING


class _AgentToolsLlmRequestProcessor(BaseLlmRequestProcessor):
  """Populates ``llm_request.tools_dict`` from the agent's tools.

  Every processor placed after this one sees a fully resolved
  ``tools_dict``; every processor before it sees an empty one.
  """

  name = 'agent_tools'

  @override
  async def run_async(
      self, invocation_context: InvocationContext, llm_request: LlmRequest
  ) -> AsyncGenerator[Event, None]:
    await process_agent_tools(invocation_context, llm_request)

    # Maintain async generator behavior
    if False:  # Ensures it behaves as a generator
      yield  # This is a no-op but maintains generator structure


request_processor = _AgentToolsLlmRequestProcessor()
