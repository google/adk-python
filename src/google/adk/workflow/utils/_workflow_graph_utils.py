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

"""Utility functions for building workflow graphs."""

from __future__ import annotations

from collections.abc import Callable
import importlib.util
import sys
from typing import Any
from typing import cast
from typing import Literal
from typing import TYPE_CHECKING

from ...tools.base_tool import BaseTool
from ...utils._agent_mode import AgentMode
from ...utils._agent_mode import DefaultLlmNodeMode
from .._base_node import BaseNode
from .._base_node import START
from .._errors import WorkflowConfigurationError
from .._graph import NodeLike
from .._retry_config import RetryConfig

if TYPE_CHECKING:
  from .._function_node import FunctionNode

# Resolved relative to __package__ so _is_remote_a2a_agent can look up
# RemoteA2aAgent in sys.modules without importing the optional a2a extra.
_REMOTE_A2A_AGENT_MODULE_NAMES: tuple[str, ...] = tuple(
    importlib.util.resolve_name(module_name, __package__)
    for module_name in (
        '...a2a.agent._remote_a2a_agent',
        '...agents.remote_a2a_agent',
    )
)


def _is_remote_a2a_agent(node: BaseNode) -> bool:
  """Returns whether ``node`` is a ``RemoteA2aAgent`` without importing a2a.

  A node can only be an instance of a class whose module is already imported,
  so looking ``RemoteA2aAgent`` up in ``sys.modules`` avoids importing the
  optional ``a2a`` extra (and repeatedly recompiling it when absent).

  Args:
    node: The workflow node to inspect.

  Returns:
    True if ``node`` is an instance of ``RemoteA2aAgent``.
  """
  for module_name in _REMOTE_A2A_AGENT_MODULE_NAMES:
    agent_type = getattr(sys.modules.get(module_name), 'RemoteA2aAgent', None)
    if isinstance(agent_type, type) and isinstance(node, agent_type):
      return True
  return False


def _is_loaded_instance(node: Any, module_name: str, class_name: str) -> bool:
  """Returns whether ``node`` is a ``class_name`` without importing it.

  Like ``_is_remote_a2a_agent``: a node can only be an instance of a class
  whose module is already imported, so a plain agent turn does not load
  ``FunctionNode``/``_ToolNode`` and the auth and FastAPI modules they import.
  """
  cls = getattr(sys.modules.get(module_name), class_name, None)
  return isinstance(cls, type) and isinstance(node, cls)


_FUNCTION_NODE_MODULE = importlib.util.resolve_name(
    '.._function_node', __package__
)
_TOOL_NODE_MODULE = importlib.util.resolve_name('.._tool_node', __package__)


def is_node_like(item: Any) -> bool:
  """Checks if an object is NodeLike."""
  return (
      isinstance(item, (BaseNode, BaseTool))
      or callable(item)
      or item == 'START'
  )


def build_node(
    node_like: NodeLike,
    *,
    name: str | None = None,
    rerun_on_resume: bool | None = None,
    retry_config: RetryConfig | None = None,
    timeout: float | None = None,
    auth_config: Any = None,
    require_confirmation: bool | Callable[..., bool] | None = None,
    parameter_binding: Literal['state', 'node_input'] = 'state',
    default_llm_mode: DefaultLlmNodeMode = AgentMode.SINGLE_TURN,
) -> BaseNode:
  """Converts a NodeLike to a BaseNode, wrapping async funcs in FunctionNode.

  Args:
    node_like: The item to convert to a BaseNode.
    name: If provided, overrides the name of the wrapped node.
    rerun_on_resume: If provided, overrides the rerun_on_resume property of the
      wrapped node.
    retry_config: If provided, overrides the retry_config property of the
      wrapped node.
    timeout: If provided, overrides the timeout property of the wrapped node.
    auth_config: If provided, passed to FunctionNode for authentication.
    require_confirmation: If provided, passed to FunctionNode for user
      confirmation before running.
    parameter_binding: How function parameters are bound. ``'state'`` (default)
      binds parameters from ``ctx.state``. ``'node_input'`` binds parameters
      from ``node_input`` dict and infers ``input_schema`` / ``output_schema``
      from the function signature (used when the node acts as an agent's tool).
    default_llm_mode: Default mode applied to the cloned LlmAgent when its
      ``mode`` is ``None`` and ``parent_agent`` is ``None``.

  Returns:
    A BaseNode instance.

  Raises:
    WorkflowConfigurationError: If node_like is not a valid type (BaseNode,
      BaseAgent, BaseTool, callable, or 'START'), if it is a task-mode
      RemoteA2aAgent with no parent agent, if auth_config or
      require_confirmation is provided for a non-FunctionNode target or without
      rerun_on_resume=True, or if rerun_on_resume is False for a tool node.
  """

  if node_like == 'START':
    if require_confirmation:
      raise WorkflowConfigurationError(
          "require_confirmation is only supported on FunctionNode, got 'START'."
      )
    if auth_config is not None:
      raise WorkflowConfigurationError(
          "auth_config is only supported on FunctionNode, got 'START'."
      )
    return START

  # Lazy import to avoid circular dependency:
  # workflow_graph_utils -> agents.llm_agent -> ... -> workflow_graph_utils
  from ...agents.base_agent import BaseAgent
  from ...agents.llm_agent import LlmAgent

  if isinstance(node_like, BaseNode):
    kwargs: dict[str, Any] = {}
    if name is not None:
      kwargs['name'] = name
    if rerun_on_resume is not None:
      kwargs['rerun_on_resume'] = rerun_on_resume
    if retry_config is not None:
      kwargs['retry_config'] = retry_config
    if timeout is not None:
      kwargs['timeout'] = timeout
    if _is_loaded_instance(node_like, _FUNCTION_NODE_MODULE, 'FunctionNode'):
      # mypy cannot narrow through the sys.modules check above.
      function_node = cast('FunctionNode', node_like)
      effective_confirmation = (
          require_confirmation
          if require_confirmation is not None
          else function_node.require_confirmation
      )
      if require_confirmation is not None:
        kwargs['require_confirmation'] = require_confirmation
        if require_confirmation and rerun_on_resume is None:
          kwargs['rerun_on_resume'] = True
      effective_rerun = bool(
          kwargs.get('rerun_on_resume', node_like.rerun_on_resume)
      )
      if effective_confirmation and not effective_rerun:
        raise WorkflowConfigurationError(
            'FunctionNode with require_confirmation requires'
            ' rerun_on_resume=True. The node must rerun after confirmation is'
            ' provided.'
        )
      effective_auth = (
          auth_config if auth_config is not None else function_node.auth_config
      )
      if effective_auth is not None and not effective_rerun:
        raise WorkflowConfigurationError(
            'FunctionNode with auth_config requires rerun_on_resume=True.'
            ' The node must rerun after credentials are provided.'
        )
      if auth_config is not None:
        kwargs['auth_config'] = auth_config
    else:
      if require_confirmation:
        raise WorkflowConfigurationError(
            'require_confirmation is only supported on FunctionNode, got'
            f' {type(node_like).__name__}.'
        )
      if auth_config is not None:
        raise WorkflowConfigurationError(
            'auth_config is only supported on FunctionNode, got'
            f' {type(node_like).__name__}.'
        )
      if _is_loaded_instance(node_like, _TOOL_NODE_MODULE, '_ToolNode'):
        effective_rerun = bool(
            kwargs.get('rerun_on_resume', node_like.rerun_on_resume)
        )
        if not effective_rerun:
          raise WorkflowConfigurationError(
              'Tool nodes require rerun_on_resume=True. The node must rerun'
              ' after confirmation or credentials are provided.'
          )

    is_remote_a2a_task = (
        _is_remote_a2a_agent(node_like)
        and getattr(node_like, 'mode', None) == AgentMode.TASK
    )
    if is_remote_a2a_task and getattr(node_like, 'parent_agent', None) is None:
      raise WorkflowConfigurationError(
          'RemoteA2aAgent in task mode is not supported as a standalone '
          'workflow node. It is only supported in tool-delegation mode.'
      )

    if isinstance(node_like, LlmAgent) or is_remote_a2a_task:
      if rerun_on_resume is None:
        kwargs['rerun_on_resume'] = True
      agent_node = cast(Any, node_like)
      agent = agent_node.clone(update=kwargs)
      # Preserve parent agent reference that was lost during clone
      agent.parent_agent = agent_node.parent_agent

      if isinstance(agent, LlmAgent) and agent.mode is None:
        # Sub-agents dynamically attached to a parent agent default to 'chat'
        # mode to enable agent transfer.
        # Standalone agents in a workflow graph default to `default_llm_mode`.
        if agent.parent_agent is not None or default_llm_mode == AgentMode.CHAT:
          agent.mode = AgentMode.CHAT.value
        else:
          agent.mode = AgentMode.SINGLE_TURN.value

      if (
          isinstance(agent, LlmAgent)
          and agent.mode == AgentMode.SINGLE_TURN
          and 'include_contents' not in node_like.model_fields_set
      ):
        agent.include_contents = 'none'

      if agent.mode in (AgentMode.TASK, AgentMode.CHAT):
        agent.wait_for_output = True

      if isinstance(agent, LlmAgent) and agent.parallel_worker:
        from .._parallel_worker import _ParallelWorker

        # The limit lives on the _ParallelWorker; clearing it (and
        # parallel_worker below) keeps the per-item clone valid under its own
        # after-validator if it is ever re-validated or serialized.
        max_parallel_workers = agent.max_parallel_workers
        agent.max_parallel_workers = None
        agent.parallel_worker = False
        return _ParallelWorker(
            node=agent, max_parallel_workers=max_parallel_workers
        )
      return cast(BaseNode, agent)
    else:
      # The remote agent owns an interrupt it raised, so a transfer target has
      # to rerun to send the answer back over A2A.
      if (
          isinstance(node_like, BaseAgent)
          and _is_remote_a2a_agent(node_like)
          and node_like.parent_agent is not None
          and 'rerun_on_resume' not in node_like.model_fields_set
      ):
        kwargs.setdefault('rerun_on_resume', True)
        remote_agent = node_like.clone(update=kwargs)
        remote_agent.parent_agent = node_like.parent_agent
        return remote_agent
      if kwargs:
        copied = node_like.model_copy(update=kwargs)
        parent_agent = getattr(node_like, 'parent_agent', None)
        if parent_agent is not None and hasattr(copied, 'parent_agent'):
          cast(Any, copied).parent_agent = parent_agent
        return copied
      return node_like
  elif isinstance(node_like, BaseTool):
    # Lazy imports to avoid circular dependency
    from ...tools._node_tool import NodeTool

    # 1. Unpack NodeTool: directly return the underlying native node, applying any overrides
    if isinstance(node_like, NodeTool):
      target_name = name or node_like.name
      return build_node(
          node_like.node,
          name=(
              target_name
              if target_name != getattr(node_like.node, 'name', None)
              else None
          ),
          rerun_on_resume=rerun_on_resume,
          retry_config=retry_config,
          timeout=timeout,
          auth_config=auth_config,
          require_confirmation=require_confirmation,
      )

    # 2. Other generic BaseTools (including FunctionTool) are wrapped in _ToolNode
    if require_confirmation:
      raise WorkflowConfigurationError(
          'require_confirmation is only supported for FunctionNode or callable'
          f' functions, got {type(node_like).__name__}.'
      )
    if auth_config is not None:
      raise WorkflowConfigurationError(
          'auth_config is only supported for FunctionNode or callable'
          f' functions, got {type(node_like).__name__}.'
      )
    if rerun_on_resume is not None and not rerun_on_resume:
      raise WorkflowConfigurationError(
          'Tool nodes require rerun_on_resume=True. The node must rerun after'
          ' confirmation or credentials are provided.'
      )
    from .._tool_node import _ToolNode

    return _ToolNode(
        tool=node_like,
        name=name,
        retry_config=retry_config,
        timeout=timeout,
    )
  elif callable(node_like):
    from .._function_node import FunctionNode

    return FunctionNode(
        func=node_like,
        name=name,
        rerun_on_resume=(
            True
            if (require_confirmation and rerun_on_resume is None)
            else (rerun_on_resume or False)
        ),
        retry_config=retry_config,
        timeout=timeout,
        auth_config=auth_config,
        require_confirmation=(
            require_confirmation if require_confirmation is not None else False
        ),
        parameter_binding=parameter_binding,
    )
  else:
    raise WorkflowConfigurationError(
        f'Invalid node type: {type(node_like)}. Node must be a BaseNode, a'
        ' BaseAgent, a BaseTool, or a callable.'
    )
