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
import copy
import logging
import re
from typing import Any
from typing import Sequence
from typing import TYPE_CHECKING

from google.genai import types
from pydantic import BaseModel
from pydantic import Field
from pydantic import ValidationError
from typing_extensions import override

from . import _automatic_function_calling_util
from ..agents._streaming_mode import StreamingMode
from ..agents.readonly_context import ReadonlyContext
from ..memory.in_memory_memory_service import InMemoryMemoryService
from ..utils.context_utils import Aclosing
from ._forwarding_artifact_service import ForwardingArtifactService
from .base_tool import BaseTool
from .base_toolset import BaseToolset
from .base_toolset import ToolPredicate
from .tool_context import ToolContext

if TYPE_CHECKING:
  from ..agents.invocation_context import InvocationContext
  from ..agents.llm_agent import ToolUnion
  from ..apps._configs import EventsCompactionConfig
  from ..models.base_llm import BaseLlm
  from ..plugins.base_plugin import BasePlugin
  from ..sessions.session import Session

logger = logging.getLogger('google_adk.' + __name__)

_DEPTH_STATE_KEY = 'temp:_adk_subagent_depth'
_DEFAULT_TOOL_NAME = 'run_subagents'
_MAX_CHILD_AGENT_CACHE_TTL_S = 300


class SubagentTaskSpec(BaseModel):
  """Specification for a single ad-hoc subagent task."""

  name: str = Field(
      description=(
          'Short identifier for this worker slice (for example, '
          '"market_research" or "slides_1_4").'
      )
  )
  instruction: str = Field(
      description='System instruction defining the worker role and constraints.'
  )
  prompt: str = Field(
      description='Concrete task prompt for this worker to execute.'
  )
  profile: str | None = Field(
      default=None,
      description='Optional named tool profile to attach to this worker.',
  )


class _RunSubagentsInput(BaseModel):
  """Input schema for the run_subagents tool."""

  tasks: list[SubagentTaskSpec] = Field(
      description='List of independent subagent tasks to execute in parallel.'
  )


def _sanitize_agent_name(raw_name: str, index: int) -> str:
  """Converts an arbitrary task name into a valid ADK agent identifier."""
  cleaned = re.sub(r'[^a-zA-Z0-9_]', '_', raw_name.strip())
  if not cleaned or cleaned[0].isdigit() or cleaned == 'user':
    cleaned = f'worker_{index}_{cleaned}' if cleaned else f'worker_{index}'
  return cleaned[:64]


def _nested_compaction_config(
    invocation_context: InvocationContext | None,
) -> EventsCompactionConfig | None:
  """Returns the caller's token-threshold compaction settings for a worker."""
  config = (
      invocation_context.events_compaction_config
      if invocation_context
      else None
  )
  if (
      config is None
      or config.token_threshold is None
      or config.event_retention_size is None
  ):
    return None
  return config.model_copy(
      update={'compaction_interval': None, 'overlap_size': None}
  )


def _part_to_text(part: types.Part) -> str:
  """Returns user-visible text from a Part, including code execution output."""
  if part.text:
    return part.text
  if part.code_execution_result and part.code_execution_result.output:
    return part.code_execution_result.output.rstrip('\n')
  if part.executable_code and part.executable_code.code:
    return part.executable_code.code
  return ''


def _current_depth(readonly_context: ReadonlyContext | None) -> int:
  """Returns the current subagent nesting depth from session state."""
  if readonly_context is None:
    return 0
  try:
    return int(readonly_context.state.get(_DEPTH_STATE_KEY, 0))
  except (TypeError, ValueError):
    return 0


class _RunSubagentsTool(BaseTool):
  """Tool that fans out ad-hoc subagent tasks concurrently."""

  def __init__(self, toolset: SubagentToolset) -> None:
    super().__init__(
        name=toolset.tool_name,
        description=toolset.tool_description,
    )
    self._toolset = toolset

  @override
  def _get_declaration(self) -> types.FunctionDeclaration | None:
    from ..features import FeatureName
    from ..features import is_feature_enabled
    from ..utils.variant_utils import GoogleLLMVariant

    declaration = _automatic_function_calling_util.build_function_declaration(
        func=_RunSubagentsInput,
        variant=self._api_variant,
    )
    declaration.name = self.name
    declaration.description = self.description
    if self._api_variant != GoogleLLMVariant.GEMINI_API:
      if is_feature_enabled(FeatureName.JSON_SCHEMA_FOR_FUNC_DECL):
        declaration.response_json_schema = {'type': 'object'}
      else:
        declaration.response = types.Schema(type=types.Type.OBJECT)
    return declaration

  @override
  async def run_async(
      self,
      *,
      args: dict[str, Any],
      tool_context: ToolContext,
  ) -> Any:
    return await self._toolset._execute_tasks(
        args=args,
        tool_context=tool_context,
    )


class SubagentToolset(BaseToolset):
  """Toolset that lets a coordinator agent fan out ad-hoc subagents.

  Unlike static ``sub_agents`` or single-target ``AgentTool`` wrappers,
  ``SubagentToolset`` exposes a ``run_subagents`` tool so an LLM coordinator
  can dynamically partition work into parallel worker slices with isolated
  context windows, bounded concurrency, per-worker timeouts, and recursion
  guards.
  """

  def __init__(
      self,
      *,
      default_model: str | BaseLlm | None = None,
      tools: Sequence[ToolUnion] | None = None,
      tool_profiles: dict[str, Sequence[ToolUnion]] | None = None,
      max_workers: int = 4,
      max_tasks_per_call: int = 8,
      max_llm_calls_per_worker: int | None = 25,
      worker_timeout_s: float | None = 120.0,
      max_depth: int = 1,
      include_plugins: bool = False,
      plugins: Sequence[BasePlugin] | None = None,
      tool_name: str = _DEFAULT_TOOL_NAME,
      tool_description: str | None = None,
      tool_filter: ToolPredicate | list[str] | None = None,
      tool_name_prefix: str | None = None,
  ) -> None:
    """Initializes SubagentToolset.

    Args:
      default_model: Model used by spawned workers. When ``None``, falls back
        to the calling agent's model (if available).
      tools: Default tools given to each spawned worker when no ``profile`` is
        selected. Any ``SubagentToolset`` instances are stripped unless
        ``max_depth > 1`` allows nested fan-out.
      tool_profiles: Optional mapping of profile name to tool list, allowing
        the coordinator to request a curated tool set per task.
      max_workers: Maximum number of workers running concurrently.
      max_tasks_per_call: Maximum number of tasks accepted in one tool call.
      max_llm_calls_per_worker: Maximum LLM calls per worker invocation.
      worker_timeout_s: Per-worker timeout in seconds, or ``None`` for none.
      max_depth: Maximum subagent nesting depth. Default ``1`` prevents spawned
        workers from spawning further subagents.
      include_plugins: Whether to inherit the parent runner's plugins. Defaults
        to ``False`` so interactive UI plugins do not block headless workers.
      plugins: Optional explicit plugins to attach to worker runners.
      tool_name: Name of the exposed fan-out tool.
      tool_description: Custom description for the exposed fan-out tool.
      tool_filter: Optional tool filter passed to ``BaseToolset``.
      tool_name_prefix: Optional prefix passed to ``BaseToolset``.
    """
    if max_workers < 1:
      raise ValueError('max_workers must be at least 1.')
    if max_tasks_per_call < 1:
      raise ValueError('max_tasks_per_call must be at least 1.')
    if max_depth < 1:
      raise ValueError('max_depth must be at least 1.')
    if max_llm_calls_per_worker is not None and max_llm_calls_per_worker < 1:
      raise ValueError('max_llm_calls_per_worker must be at least 1.')
    if worker_timeout_s is not None and worker_timeout_s <= 0:
      raise ValueError('worker_timeout_s must be positive.')

    super().__init__(
        tool_filter=tool_filter,
        tool_name_prefix=tool_name_prefix,
        disable_invocation_cache=True,
    )
    self._default_model = default_model
    self._tools = list(tools) if tools else []
    self._tool_profiles = (
        {k: list(v) for k, v in tool_profiles.items()} if tool_profiles else {}
    )
    self._max_workers = max_workers
    self._max_tasks_per_call = max_tasks_per_call
    self._max_llm_calls_per_worker = max_llm_calls_per_worker
    self._worker_timeout_s = worker_timeout_s
    self._max_depth = max_depth
    self._include_plugins = include_plugins
    self._plugins = list(plugins) if plugins else None
    self.tool_name = tool_name
    self.tool_description = tool_description or self._build_description()

  def _build_description(self) -> str:
    """Builds a concise tool description including configured profiles."""
    base = (
        'Run multiple independent subagent tasks in parallel, each with an '
        'isolated context window, and return their consolidated outputs. '
        f'Up to {self._max_tasks_per_call} tasks per call '
        f'(max {self._max_workers} concurrent).'
    )
    if self._tool_profiles:
      profiles = ', '.join(sorted(self._tool_profiles))
      return f'{base} Available tool profiles: {profiles}.'
    return base

  @override
  async def get_tools(
      self,
      readonly_context: ReadonlyContext | None = None,
  ) -> list[BaseTool]:
    if _current_depth(readonly_context) >= self._max_depth:
      return []
    tool = _RunSubagentsTool(self)
    if not self._is_tool_selected(tool, readonly_context):
      return []
    return [tool]

  @override
  async def close(self) -> None:
    """Closes owned child toolsets and explicit plugins."""
    seen_toolsets: set[int] = {id(self)}
    toolsets_to_close: list[BaseToolset] = []
    for candidate in self._tools:
      if (
          isinstance(candidate, BaseToolset)
          and id(candidate) not in seen_toolsets
      ):
        seen_toolsets.add(id(candidate))
        toolsets_to_close.append(candidate)
    for profile_tools in self._tool_profiles.values():
      for candidate in profile_tools:
        if (
            isinstance(candidate, BaseToolset)
            and id(candidate) not in seen_toolsets
        ):
          seen_toolsets.add(id(candidate))
          toolsets_to_close.append(candidate)

    for toolset in toolsets_to_close:
      try:
        await toolset.close()
      except Exception:  # pylint: disable=broad-exception-caught
        logger.warning(
            'Failed to close child toolset %r during SubagentToolset.close().',
            type(toolset).__name__,
            exc_info=True,
        )

    if self._plugins:
      for plugin in self._plugins:
        try:
          await plugin.close()
        except Exception:  # pylint: disable=broad-exception-caught
          logger.warning(
              'Failed to close plugin %r during SubagentToolset.close().',
              getattr(plugin, 'name', type(plugin).__name__),
              exc_info=True,
          )

  def _resolve_worker_tools(
      self, profile: str | None, next_depth: int
  ) -> list[ToolUnion]:
    """Resolves the tool list for a worker and enforces recursion guards."""
    if profile is not None:
      if profile not in self._tool_profiles:
        available = ', '.join(sorted(self._tool_profiles)) or 'none'
        raise ValueError(
            f'Unknown tool profile {profile!r}. Available: {available}.'
        )
      raw_tools = self._tool_profiles[profile]
    else:
      raw_tools = self._tools

    if next_depth >= self._max_depth:
      return [t for t in raw_tools if not isinstance(t, SubagentToolset)]
    return list(raw_tools)

  def _resolve_worker_model(
      self, invocation_context: InvocationContext | None
  ) -> str | BaseLlm:
    """Selects the model for spawned workers."""
    if self._default_model is not None:
      return self._default_model
    if invocation_context is not None:
      from ..models.base_llm import BaseLlm

      agent_model = getattr(invocation_context.agent, 'model', None)
      if isinstance(agent_model, BaseLlm) or (
          isinstance(agent_model, str) and agent_model
      ):
        return agent_model
    raise ValueError(
        'SubagentToolset requires default_model when the parent agent does '
        'not expose a model.'
    )

  async def _execute_tasks(
      self,
      *,
      args: dict[str, Any],
      tool_context: ToolContext,
  ) -> dict[str, Any]:
    """Validates and executes a batch of subagent tasks concurrently."""
    depth = _current_depth(tool_context)
    if depth >= self._max_depth:
      return {
          'results': [],
          'completed_count': 0,
          'error_count': 1,
          'error': (
              f'Subagent recursion limit reached (depth={depth}, '
              f'max_depth={self._max_depth}).'
          ),
      }

    try:
      parsed = _RunSubagentsInput.model_validate(args)
    except ValidationError as e:
      return {
          'results': [],
          'completed_count': 0,
          'error_count': 1,
          'error': f'Invalid arguments for {self.tool_name}: {e}',
      }

    if not parsed.tasks:
      return {
          'results': [],
          'completed_count': 0,
          'error_count': 1,
          'error': 'At least one task must be provided.',
      }

    if len(parsed.tasks) > self._max_tasks_per_call:
      return {
          'results': [],
          'completed_count': 0,
          'error_count': 1,
          'error': (
              f'Too many tasks ({len(parsed.tasks)}); maximum per call is '
              f'{self._max_tasks_per_call}.'
          ),
      }

    semaphore = asyncio.Semaphore(self._max_workers)
    next_depth = depth + 1

    async def _run_bounded(idx: int, task: SubagentTaskSpec) -> dict[str, Any]:
      async with semaphore:
        coro = self._run_single_worker(
            index=idx,
            task=task,
            next_depth=next_depth,
            tool_context=tool_context,
        )
        if self._worker_timeout_s is not None:
          return await asyncio.wait_for(coro, timeout=self._worker_timeout_s)
        return await coro

    raw_results = await asyncio.gather(
        *(_run_bounded(i, task) for i, task in enumerate(parsed.tasks)),
        return_exceptions=True,
    )

    results: list[dict[str, Any]] = []
    completed_count = 0
    error_count = 0
    for task, raw in zip(parsed.tasks, raw_results):
      if isinstance(raw, asyncio.TimeoutError):
        error_count += 1
        logger.warning(
            'Subagent worker %r timed out after %ss.',
            task.name,
            self._worker_timeout_s,
        )
        results.append({
            'name': task.name,
            'status': 'timeout',
            'error': (
                f'Worker {task.name!r} timed out after '
                f'{self._worker_timeout_s}s.'
            ),
        })
      elif isinstance(raw, Exception):
        error_count += 1
        logger.warning(
            'Subagent worker %r failed with %s: %s',
            task.name,
            type(raw).__name__,
            raw,
        )
        results.append({
            'name': task.name,
            'status': 'error',
            'error': str(raw) or type(raw).__name__,
        })
      elif isinstance(raw, BaseException):
        raise raw
      else:
        if raw.get('status') == 'completed':
          completed_count += 1
        else:
          error_count += 1
        results.append(raw)

    return {
        'results': results,
        'completed_count': completed_count,
        'error_count': error_count,
    }

  async def _run_single_worker(
      self,
      *,
      index: int,
      task: SubagentTaskSpec,
      next_depth: int,
      tool_context: ToolContext,
  ) -> dict[str, Any]:
    """Runs one ad-hoc LlmAgent worker in an isolated nested Runner."""
    from ..agents.llm_agent import LlmAgent
    from ..agents.run_config import RunConfig
    from ..runners import Runner
    from ..sessions.in_memory_session_service import InMemorySessionService
    from ..sessions.state import State

    invocation_context = tool_context._invocation_context
    worker_tools = self._resolve_worker_tools(task.profile, next_depth)
    worker_model = self._resolve_worker_model(invocation_context)
    worker_agent = LlmAgent(
        name=_sanitize_agent_name(task.name, index),
        model=worker_model,
        instruction=task.instruction,
        tools=worker_tools,
    )

    parent_app_name = (
        invocation_context.app_name if invocation_context else None
    )
    child_app_name = parent_app_name or worker_agent.name

    if self._plugins is not None:
      plugins = self._plugins
    elif self._include_plugins and invocation_context is not None:
      plugins = invocation_context.plugin_manager.plugins
    else:
      plugins = None

    nested_compaction_config = _nested_compaction_config(invocation_context)
    parent_invocation_id = (
        invocation_context.invocation_id
        if self._include_plugins and invocation_context is not None
        else None
    )

    class _WorkerRunner(Runner):
      """Isolated nested runner that preserves shared toolsets and plugins."""

      @override
      def _new_invocation_context(
          self,
          session: Session,
          **kwargs: Any,
      ) -> InvocationContext:
        ctx = super()._new_invocation_context(session, **kwargs)
        ctx.events_compaction_config = nested_compaction_config
        ctx._parent_invocation_id = (  # pylint: disable=protected-access
            parent_invocation_id
        )
        return ctx

      @override
      async def _run_post_invocation_compaction(
          self,
          *,
          invocation_context: InvocationContext,
      ) -> None:
        return

      @override
      async def close(self) -> None:
        """Flushes the ephemeral session without closing shared resources."""
        if self.session_service:
          await self.session_service.flush()

    memory_service = (
        invocation_context.memory_service
        if invocation_context and invocation_context.memory_service
        else InMemoryMemoryService()
    )
    credential_service = (
        invocation_context.credential_service if invocation_context else None
    )
    runner = _WorkerRunner(
        app_name=child_app_name,
        agent=worker_agent,
        artifact_service=ForwardingArtifactService(tool_context),
        session_service=InMemorySessionService(),
        memory_service=memory_service,
        credential_service=credential_service,
        plugins=plugins,
    )
    if plugins:
      runner.plugin_manager.set_skip_closing_plugins(True)

    parent_cache_config = (
        invocation_context.context_cache_config
        if invocation_context is not None
        else None
    )
    if parent_cache_config is not None:
      runner.context_cache_config = parent_cache_config.model_copy(
          update={
              'ttl_seconds': min(
                  parent_cache_config.ttl_seconds,
                  _MAX_CHILD_AGENT_CACHE_TTL_S,
              )
          }
      )

    state_dict = {
        k: v
        for k, v in tool_context.state.to_dict().items()
        if not k.startswith(('_adk', f'{State.TEMP_PREFIX}_adk'))
    }
    temp_state: dict[str, Any] = {_DEPTH_STATE_KEY: next_depth}
    for k in list(state_dict):
      if k.startswith(State.TEMP_PREFIX):
        v = state_dict.pop(k)
        temp_state[k] = copy.copy(v) if isinstance(v, (dict, list, set)) else v

    user_id = invocation_context.user_id if invocation_context else 'user'
    session = await runner.session_service.create_session(
        app_name=child_app_name,
        user_id=user_id,
        state=state_dict,
    )

    base_run_config = (
        invocation_context.run_config if invocation_context else None
    )
    run_config_updates: dict[str, Any] = {
        'streaming_mode': StreamingMode.NONE,
        'support_cfc': False,
    }
    if self._max_llm_calls_per_worker is not None:
      run_config_updates['max_llm_calls'] = self._max_llm_calls_per_worker
    nested_run_config = (
        base_run_config.model_copy(update=run_config_updates)
        if base_run_config is not None
        else RunConfig(**run_config_updates)
    )

    abort_signal = _resolve_abort_signal(invocation_context)
    content = types.Content(
        role='user',
        parts=[types.Part.from_text(text=task.prompt)],
    )

    last_content: types.Content | None = None
    last_error_message: str | None = None
    pending_tool_ids: set[str] = set()

    try:
      async with Aclosing(
          runner.run_async(
              user_id=session.user_id,
              session_id=session.id,
              new_message=content,
              state_delta=temp_state,
              run_config=nested_run_config,
              abort_signal=abort_signal,
          )
      ) as agen:
        async for event in agen:
          if event.error_message:
            last_error_message = event.error_message
          if event.long_running_tool_ids:
            pending_tool_ids |= event.long_running_tool_ids
          if event.content:
            last_content = event.content
            pending_tool_ids -= {
                fr.id for fr in event.get_function_responses() if fr.id
            }
    finally:
      await runner.close()

    if pending_tool_ids:
      sorted_ids = sorted(pending_tool_ids)
      logger.warning(
          'Subagent worker %r paused on unresolved long-running tool'
          ' call(s) %s.',
          task.name,
          sorted_ids,
      )
      return {
          'name': task.name,
          'status': 'error',
          'error': (
              f'Worker {task.name!r} paused on unresolved long-running tool '
              f'call(s): {sorted_ids}.'
          ),
      }

    if last_content is None or last_content.parts is None:
      if last_error_message:
        return {
            'name': task.name,
            'status': 'error',
            'error': last_error_message,
        }
      return {'name': task.name, 'status': 'completed', 'output': ''}

    parts_text = (_part_to_text(p) for p in last_content.parts if not p.thought)
    merged_text = '\n'.join(t for t in parts_text if t)
    if not merged_text and last_error_message:
      return {
          'name': task.name,
          'status': 'error',
          'error': last_error_message,
      }
    return {
        'name': task.name,
        'status': 'completed',
        'output': merged_text,
    }


def _resolve_abort_signal(
    invocation_context: InvocationContext | None,
) -> asyncio.Event | None:
  """Returns the caller's abort signal if usable on the current event loop."""
  if invocation_context is None:
    return None
  caller_loop = getattr(
      getattr(invocation_context, '_abort_state', None), 'loop', None
  )
  abort_signal = getattr(invocation_context, '_abort_signal', None)
  if not isinstance(abort_signal, asyncio.Event):
    return None
  if (
      isinstance(caller_loop, asyncio.AbstractEventLoop)
      and caller_loop is not asyncio.get_running_loop()
  ):
    return None
  return abort_signal
