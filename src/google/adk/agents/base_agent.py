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

import abc
import asyncio
from collections.abc import Iterator
import inspect
import logging
from typing import Any
from typing import AsyncGenerator
from typing import Awaitable
from typing import Callable
from typing import ClassVar
from typing import final
from typing import Mapping
from typing import TYPE_CHECKING
from typing import TypeVar

from google.genai import types
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import field_validator
from typing_extensions import deprecated
from typing_extensions import override
from typing_extensions import TypeAlias

from ..events._node_path_builder import NodePathBuilder
from ..events.event import Event
from ..events.event_actions import EventActions
from ..utils._callback_pipeline import _normalize_callbacks
from ..utils._callback_pipeline import _run_callbacks
from ..utils._callback_pipeline import _stop_on_truthy
from ..utils.context_utils import Aclosing
from ..workflow import BaseNode
from ._callback_metadata import CallbackType
from .base_agent_config import BaseAgentConfig as BaseAgentConfig
from .callback_context import CallbackContext
from .context import Context

__all__ = ['BaseAgentConfig']

if TYPE_CHECKING:
  from ..workflow import Workflow
  from .invocation_context import InvocationContext

logger = logging.getLogger('google_adk.' + __name__)

_SingleAgentCallback: TypeAlias = Callable[
    [CallbackContext],
    Awaitable[types.Content | None] | types.Content | None,
]

BeforeAgentCallback: TypeAlias = (
    _SingleAgentCallback | list[_SingleAgentCallback]
)

AfterAgentCallback: TypeAlias = (
    _SingleAgentCallback | list[_SingleAgentCallback]
)

SelfAgent = TypeVar('SelfAgent', bound='BaseAgent')


class BaseAgentState(BaseModel):
  """Base class for all agent states."""

  model_config = ConfigDict(
      extra='forbid',
  )


AgentState = TypeVar('AgentState', bound=BaseAgentState)


def _agent_state_key(ctx: Any, agent_name: str) -> str:
  """Returns the key used to store agent state for `agent_name`."""
  node_path = getattr(ctx, 'node_path', None)
  if (
      isinstance(node_path, str)
      and node_path
      and NodePathBuilder.from_string(node_path).node_name == agent_name
  ):
    return node_path
  return agent_name


def _subtree_names(agent: Any, visited: set[int]) -> set[str]:
  if agent is None or id(agent) in visited:
    return set()
  visited.add(id(agent))
  children = getattr(agent, 'sub_agents', None)
  sub = children if isinstance(children, (list, tuple)) else ()
  name = getattr(agent, 'name', None)
  return ({name} if isinstance(name, str) else set()) | {
      n for c in sub for n in _subtree_names(c, visited)
  }


def _warn_duplicate_agent_names(duplicates: set[str]) -> None:
  if not duplicates:
    return
  duplicate_names_str = ', '.join(f'`{name}`' for name in sorted(duplicates))
  logger.warning(
      'Found duplicate agent names: %s. '
      'All agents in the tree must have unique names. '
      'find_agent() returns the first match in a depth-first walk.',
      duplicate_names_str,
  )


# TODO: drop the explicit abc.ABC base once BaseNode surfaces ABCMeta to
# static type checkers.
class BaseAgent(BaseNode, abc.ABC):
  """Base class for all agents in Agent Development Kit."""

  model_config = ConfigDict(
      arbitrary_types_allowed=True,
      extra='forbid',
  )
  """The pydantic model config."""

  config_type: ClassVar[type[BaseAgentConfig]] = BaseAgentConfig
  """The config type for this agent.

  DEPRECATED: This attribute is deprecated and will be removed in a future
  version, along with the AgentConfig YAML loader.

  Sub-classes should override this to specify their own config type.

  Example:

  ```
  class MyAgentConfig(BaseAgentConfig):
    my_field: str = ''

  class MyAgent(BaseAgent):
    config_type: ClassVar[type[BaseAgentConfig]] = MyAgentConfig
  ```
  """

  name: str
  """The agent's name.

  Agent name must be a Python identifier and unique within the agent tree.
  Agent name cannot be "user", since it's reserved for end-user's input.
  """

  description: str = ''
  """Description about the agent's capability.

  The model uses this to determine whether to delegate control to the agent.
  One-line description is enough and preferred.
  """

  # Not in repr: following it would print every ancestor's whole agent tree.
  parent_agent: BaseAgent | None = Field(
      default=None, init=False, exclude=True, repr=False
  )
  """The parent agent of this agent.

  Note that an agent can ONLY be added as sub-agent once.

  If you want to add one agent twice as sub-agent, consider to create two agent
  instances with identical config, but with different name and add them to the
  agent tree.
  """
  if TYPE_CHECKING:
    sub_agents: list[BaseAgent | Workflow] = Field(default_factory=list)
  else:
    sub_agents: list[BaseNode] = Field(default_factory=list)
  """The sub-agents of this agent."""

  before_agent_callback: BeforeAgentCallback | None = None
  """Callback or list of callbacks to be invoked before the agent run.

  When a list of callbacks is provided, the callbacks will be called in the
  order they are listed until a callback returns a truthy value.

  Arguments are passed by keyword first. If keyword binding fails, ADK tries
  positional binding in the argument order below. Keyword-only parameters must
  use the documented names; positional parameters may use different names.

  Args:
    callback_context: The context of the agent invocation.

  Returns:
    Optional[types.Content]: The content to return to the user.
      When the content is truthy, the agent run will be skipped and the
      provided content will be returned to user. Setting event actions such
      as escalate without returning content does not skip the agent run.
  """
  after_agent_callback: AfterAgentCallback | None = None
  """Callback or list of callbacks to be invoked after the agent run.

  When a list of callbacks is provided, the callbacks will be called in the
  order they are listed until a callback returns a truthy value.

  Arguments are passed by keyword first. If keyword binding fails, ADK tries
  positional binding in the argument order below. Keyword-only parameters must
  use the documented names; positional parameters may use different names.

  Args:
    callback_context: The context of the agent invocation.

  Returns:
    Optional[types.Content]: The content to return to the user.
      When the content is truthy, an additional event with the provided
      content will be appended to event history as an additional agent
      response.
  """

  def _load_agent_state(
      self,
      ctx: InvocationContext,
      state_type: type[AgentState],
  ) -> AgentState | None:
    """Loads the agent state from the invocation context.

    Args:
      ctx: The invocation context.
      state_type: The type of the agent state.

    Returns:
        The current state if exists; otherwise, None.
    """
    if ctx.agent_states is None:
      return None
    key = _agent_state_key(ctx, self.name)
    raw_state = ctx.agent_states.get(key) if key in ctx.agent_states else None
    if (
        raw_state is None
        and key != self.name
        and key not in ctx.end_of_agents
        and self.name in ctx.agent_states
    ):
      raw_state = ctx.agent_states.get(self.name)
    if raw_state is None:
      return None
    return state_type.model_validate(raw_state)

  def _create_agent_state_event(
      self,
      ctx: InvocationContext,
  ) -> Event:
    """Returns an event with current agent state set in the invocation context.

    Args:
      ctx: The invocation context.

    Returns:
      An event with the current agent state set in the invocation context.
    """
    event_actions = EventActions()
    key = _agent_state_key(ctx, self.name)
    agent_state = ctx.agent_states.get(key)
    if (
        agent_state is None
        and key != self.name
        and key not in ctx.end_of_agents
    ):
      agent_state = ctx.agent_states.get(self.name)
    if agent_state is not None:
      event_actions.agent_state = agent_state
    end_of_agent = ctx.end_of_agents.get(key)
    if end_of_agent is None and key != self.name:
      end_of_agent = ctx.end_of_agents.get(self.name)
    if end_of_agent:
      event_actions.end_of_agent = True
    return Event(
        invocation_id=ctx.invocation_id,
        author=self.name,
        branch=ctx.branch,
        actions=event_actions,
    )

  def clone(
      self: SelfAgent, update: Mapping[str, Any] | None = None
  ) -> SelfAgent:
    """Creates a copy of this agent instance.

    A callback that is a method of this agent is rebound to the copy, so it
    acts on the copy rather than on this agent.

    Args:
      update: Optional mapping of new values for the fields of the cloned agent.
        The keys of the mapping are the names of the fields to be updated, and
        the values are the new values for those fields.
        For example: {"name": "cloned_agent"}

    Returns:
      A new agent instance with identical configuration as the original
      agent except for the fields specified in the update.
    """
    if update is not None and 'parent_agent' in update:
      raise ValueError(
          'Cannot update `parent_agent` field in clone. Parent agent is set'
          ' only when the parent agent is instantiated with the sub-agents.'
      )

    # Only allow updating fields that are defined in the agent class.
    allowed_fields = set(self.__class__.model_fields)
    if update is not None:
      invalid_fields = set(update) - allowed_fields
      if invalid_fields:
        raise ValueError(
            f'Cannot update nonexistent fields in {self.__class__.__name__}:'
            f' {invalid_fields}'
        )

    cloned_agent = self.model_copy(update=update)

    # A callback registered as one of this agent's own methods (e.g.
    # before_agent_callback=self._handler) keeps mutating this agent while the
    # clone runs, so whatever it sets never reaches the clone. Methods bound to
    # any other object are left alone.
    def _rebind(value: object) -> object:
      if inspect.ismethod(value) and value.__self__ is self:
        return value.__func__.__get__(cloned_agent)
      return value

    # If any field is stored as list and not provided in the update, need to
    # shallow copy it for the cloned agent to avoid sharing the same list object
    # with the original agent.
    for field_name in cloned_agent.__class__.model_fields:
      if field_name == 'sub_agents':
        continue
      if update is not None and field_name in update:
        continue
      field = getattr(cloned_agent, field_name)
      if isinstance(field, list):
        setattr(cloned_agent, field_name, [_rebind(item) for item in field])
      elif inspect.ismethod(field):
        setattr(cloned_agent, field_name, _rebind(field))

    if update is None or 'sub_agents' not in update:
      # If `sub_agents` is not provided in the update, need to recursively clone
      # the sub-agents to avoid sharing the sub-agents with the original agent.
      cloned_agent.sub_agents = []
      for sub_agent in self.sub_agents:
        cloned_sub_agent = sub_agent.clone()
        cloned_sub_agent.parent_agent = cloned_agent
        cloned_agent.sub_agents.append(cloned_sub_agent)
    else:
      for sub_agent in cloned_agent.sub_agents:
        sub_agent.parent_agent = cloned_agent

    # Remove the parent agent from the cloned agent to avoid sharing the parent
    # agent with the cloned agent.
    cloned_agent.parent_agent = None
    return cloned_agent

  async def run_async(
      self,
      parent_context: InvocationContext,
  ) -> AsyncGenerator[Event, None]:
    """Entry method to run an agent via text-based conversation.

    Args:
      parent_context: InvocationContext, the invocation context of the parent
        agent.

    Yields:
      Event: the events generated by the agent.
    """
    async with Aclosing(
        self._run_with_lifecycle(parent_context, self._run_async_impl)
    ) as agen:
      async for event in agen:
        yield event

  @override
  async def _run_impl(
      self,
      *,
      ctx: Context,
      node_input: Any,
  ) -> AsyncGenerator[Any, None]:
    """Runs the agent as a node."""
    async with Aclosing(
        self.run_async(parent_context=ctx.get_invocation_context())
    ) as agen:
      async for event in agen:
        # Preserve author by setting it in context for NodeRunner
        if event.author:
          ctx.event_author = event.author

        if not event.node_info.path and event.author == self.name:
          event.node_info.path = ctx.node_path
        yield event

  @final
  async def run_live(
      self,
      parent_context: InvocationContext,
  ) -> AsyncGenerator[Event, None]:
    """Entry method to run an agent via video/audio-based conversation.

    Args:
      parent_context: InvocationContext, the invocation context of the parent
        agent.

    Yields:
      Event: the events generated by the agent.
    """
    async with Aclosing(
        self._run_with_lifecycle(parent_context, self._run_live_impl)
    ) as agen:
      async for event in agen:
        yield event

  async def _run_with_lifecycle(
      self,
      parent_context: InvocationContext,
      impl_fn: Callable[[InvocationContext], AsyncGenerator[Event, None]],
  ) -> AsyncGenerator[Event, None]:
    """Runs an agent implementation generator with full callback and trace lifecycle."""
    from ..telemetry import _instrumentation

    ctx = self._create_invocation_context(parent_context)

    async def _run() -> AsyncGenerator[Event, None]:
      before_callback_completed = False
      after_callback_called = False
      try:
        event = await self._handle_before_agent_callback(ctx)
        before_callback_completed = True
        if event:
          yield event
        if ctx.end_invocation:
          return

        async with Aclosing(impl_fn(ctx)) as agen:
          async for event in agen:
            yield event

        if ctx.end_invocation:
          return

        after_callback_called = True
        if event := await self._handle_after_agent_callback(ctx):
          yield event
      except asyncio.CancelledError:
        if (
            before_callback_completed
            and not after_callback_called
            and not ctx.end_invocation
        ):
          try:
            await self._handle_after_agent_callback(ctx)
          except asyncio.CancelledError:
            raise
          except Exception:  # pylint: disable=broad-except
            logger.exception(
                'after_agent_callback raised on cancellation;'
                ' suppressing so original cancellation propagates.'
            )
        raise
      except Exception as e:
        await self._handle_agent_error_callback(ctx, e)
        raise

    # The scope is entered out here rather than inside `_run`, so that its
    # span is not opened and closed by whoever happens to drive the generator,
    # and `stream_in_scope` attaches it only while `_run` is actually running.
    async with _instrumentation.record_agent_invocation(ctx, self) as scope:
      async with Aclosing(
          _instrumentation.stream_in_scope(scope.otel_context, _run())
      ) as agen:
        async for event in agen:
          yield event

  async def _run_async_impl(
      self, ctx: InvocationContext
  ) -> AsyncGenerator[Event, None]:
    """Core logic to run this agent via text-based conversation.

    Args:
      ctx: InvocationContext, the invocation context for this agent.

    Yields:
      Event: the events generated by the agent.
    """
    raise NotImplementedError(
        f'_run_async_impl for {type(self)} is not implemented.'
    )
    yield  # AsyncGenerator requires having at least one yield statement

  async def _run_live_impl(
      self, ctx: InvocationContext
  ) -> AsyncGenerator[Event, None]:
    """Core logic to run this agent via video/audio-based conversation.

    Args:
      ctx: InvocationContext, the invocation context for this agent.

    Yields:
      Event: the events generated by the agent.
    """
    raise NotImplementedError(
        f'_run_live_impl for {type(self)} is not implemented.'
    )
    yield  # AsyncGenerator requires having at least one yield statement

  @property
  def root_agent(self) -> BaseAgent:
    """Gets the root agent of this agent."""
    root_agent = self
    while root_agent.parent_agent is not None:
      root_agent = root_agent.parent_agent
    return root_agent

  def find_agent(self, name: str) -> BaseAgent | Workflow | None:
    """Finds the agent with the given name in this agent and its descendants.

    Args:
      name: The name of the agent to find.

    Returns:
      The agent with the matching name, or None if no such agent is found.
    """
    if self.name == name:
      return self
    return self.find_sub_agent(name)

  def find_sub_agent(self, name: str) -> BaseAgent | Workflow | None:
    """Finds the agent with the given name in this agent's descendants.

    Args:
      name: The name of the agent to find.

    Returns:
      The agent with the matching name, or None if no such agent is found.
    """
    for sub_agent in self.sub_agents:
      if result := sub_agent.find_agent(name):
        return result
    return None

  @override
  def _iter_static_children(self) -> Iterator[BaseNode]:
    """Yields direct static children (sub-agents) of this agent."""
    yield from self.sub_agents

  def _create_invocation_context(
      self, parent_context: InvocationContext
  ) -> InvocationContext:
    """Creates a new invocation context for this agent."""
    invocation_context = parent_context.model_copy(update={'agent': self})
    return invocation_context

  @property
  def canonical_before_agent_callbacks(self) -> list[_SingleAgentCallback]:
    """The resolved self.before_agent_callback field as a list of _SingleAgentCallback.

    This method is only for use by Agent Development Kit.
    """
    return _normalize_callbacks(self.before_agent_callback)

  @property
  def canonical_after_agent_callbacks(self) -> list[_SingleAgentCallback]:
    """The resolved self.after_agent_callback field as a list of _SingleAgentCallback.

    This method is only for use by Agent Development Kit.
    """
    return _normalize_callbacks(self.after_agent_callback)

  async def _handle_agent_callbacks(
      self,
      ctx: InvocationContext,
      *,
      callback_type: CallbackType,
      plugin_hook: Callable[..., Awaitable[types.Content | None]],
      callbacks: list[_SingleAgentCallback],
      end_invocation_on_content: bool,
  ) -> Event | None:
    """Runs the plugin hook and then the canonical agent callbacks.

    Args:
      ctx: InvocationContext, the invocation context for this agent.
      callback_type: The lifecycle callback type associated with these
        callbacks.
      plugin_hook: The plugin manager hook consulted before the canonical
        callbacks. A non-empty result from it suppresses them.
      callbacks: The canonical callbacks to run when the plugins provide no
        override.
      end_invocation_on_content: Whether returned content ends the invocation.

    Returns:
      Optional[Event]: an event if a callback provides content or changes
        event actions.
    """
    callback_context = CallbackContext(ctx)

    # Run callbacks from the plugins.
    callback_content = await plugin_hook(
        agent=self, callback_context=callback_context
    )

    # If no overrides are provided from the plugins, further run the canonical
    # callbacks.
    if not callback_content and callbacks:
      # _run_callbacks passes callback_context positionally when needed.
      adaptable_callbacks: list[
          Callable[..., Awaitable[types.Content | None] | types.Content | None]
      ] = callbacks
      callback_content = await _run_callbacks(
          adaptable_callbacks,
          _stop_on_truthy,
          callback_context=callback_context,
          callback_type=callback_type,
      )

    # Process the override content if exists, and further process the state
    # change if exists.
    if callback_content:
      ret_event = Event(
          invocation_id=ctx.invocation_id,
          author=self.name,
          branch=ctx.branch,
          content=callback_content,
          actions=callback_context.actions,
      )
      if end_invocation_on_content:
        ctx.end_invocation = True
      return ret_event

    # Accessing actions also flushes nested state writes into the state delta.
    # Action fields default to None, so setting one even to False emits.
    actions = callback_context.actions
    if actions != EventActions():
      return Event(
          invocation_id=ctx.invocation_id,
          author=self.name,
          branch=ctx.branch,
          actions=actions,
      )

    return None

  async def _handle_before_agent_callback(
      self, ctx: InvocationContext
  ) -> Event | None:
    """Runs the before_agent_callback if it exists.

    Args:
      ctx: InvocationContext, the invocation context for this agent.

    Returns:
      Optional[Event]: an event if a callback provides content or changes
        event actions.
    """
    return await self._handle_agent_callbacks(
        ctx,
        callback_type=CallbackType.BEFORE_AGENT,
        plugin_hook=ctx.plugin_manager.run_before_agent_callback,
        callbacks=self.canonical_before_agent_callbacks,
        end_invocation_on_content=True,
    )

  async def _handle_after_agent_callback(
      self, invocation_context: InvocationContext
  ) -> Event | None:
    """Runs the after_agent_callback if it exists.

    Args:
      invocation_context: InvocationContext, the invocation context for this
        agent.

    Returns:
      Optional[Event]: an event if a callback provides content or changes
        event actions.
    """
    return await self._handle_agent_callbacks(
        invocation_context,
        callback_type=CallbackType.AFTER_AGENT,
        plugin_hook=invocation_context.plugin_manager.run_after_agent_callback,
        callbacks=self.canonical_after_agent_callbacks,
        end_invocation_on_content=False,
    )

  async def _handle_agent_error_callback(
      self,
      invocation_context: InvocationContext,
      error: Exception,
  ) -> None:
    """Runs the on_agent_error_callback for all plugins.

    This is notification-only and best-effort: the triggering exception is
    always re-raised by the caller, and any exception from the callback itself
    (or from a test double that does not implement it) is logged and suppressed
    so it can never mask the original error.

    Args:
      invocation_context: The invocation context for this agent.
      error: The exception that escaped agent execution.
    """
    callback_context = CallbackContext(invocation_context)
    try:
      await invocation_context.plugin_manager.run_on_agent_error_callback(
          agent=self,
          callback_context=callback_context,
          error=error,
      )
    except Exception:  # pylint: disable=broad-except
      logger.exception(
          'on_agent_error_callback raised; suppressing so the original agent'
          ' error propagates.'
      )

  @override
  def model_post_init(self, __context: Any) -> None:
    super().model_post_init(__context)
    # >= 2 branches already warned in validate_sub_agents_unique_names.
    if (
        isinstance(self.sub_agents, (list, tuple))
        and sum(self.name in _subtree_names(c, set()) for c in self.sub_agents)
        == 1
    ):
      _warn_duplicate_agent_names({self.name})
    self.__set_parent_agent_for_sub_agents()

  @field_validator('name', mode='after')
  @classmethod
  def validate_name(cls, value: str) -> str:
    if not value.isidentifier():
      raise ValueError(
          f'Found invalid agent name: `{value}`.'
          ' Agent name must be a valid identifier. It should start with a'
          ' letter (a-z, A-Z) or an underscore (_), and can only contain'
          ' letters, digits (0-9), and underscores.'
      )
    if value == 'user':
      raise ValueError(
          "Agent name cannot be `user`. `user` is reserved for end-user's"
          ' input.'
      )
    return value

  @field_validator('sub_agents', mode='after')
  @classmethod
  def validate_sub_agents_unique_names(
      cls, value: list[BaseAgent | Workflow]
  ) -> list[BaseAgent | Workflow]:
    """Validates that all sub-agents are BaseAgent or Workflow with unique names.

    Args:
      value: The list of sub-agents to validate.

    Returns:
      The validated list of sub-agents.

    """
    from ..workflow import Workflow

    seen_names: set[str] = set()
    duplicates: set[str] = set()
    for sub_agent in value:
      if not isinstance(sub_agent, (BaseAgent, Workflow)):
        raise ValueError(
            'sub_agents entries must be instances of BaseAgent or Workflow,'
            f' got {type(sub_agent).__name__}.'
        )
      branch_names = _subtree_names(sub_agent, set())
      duplicates |= seen_names & branch_names
      seen_names |= branch_names
    _warn_duplicate_agent_names(duplicates)
    return value

  def __set_parent_agent_for_sub_agents(self) -> BaseAgent:
    for sub_agent in self.sub_agents:
      if sub_agent.parent_agent is not None:
        raise ValueError(
            f'Agent `{sub_agent.name}` already has a parent agent, current'
            f' parent: `{sub_agent.parent_agent.name}`, trying to add:'
            f' `{self.name}`'
        )
      sub_agent.parent_agent = self
    return self

  @classmethod
  @deprecated(
      'BaseAgent.from_config is deprecated and will be removed in future'
      ' versions. Use `google.adk.agents.config_agent_utils.from_config`'
      ' instead.'
  )
  def from_config(
      cls: type[SelfAgent],
      config: BaseModel | dict[str, Any],
      config_abs_path: str,
  ) -> SelfAgent:
    """Creates an agent from a config.

    Args:
      config: The agent's config, either as its config model or as the raw
        mapping parsed from YAML.
      config_abs_path: Absolute path of the config file, used to resolve
        references it makes to sibling files.
    """
    from .config_agent_utils import _AgentConfigMapper
    from .config_agent_utils import _enforce_yaml_key_denylist  # pylint: disable=g-import-not-at-top
    from .config_agent_utils import _underlying

    if isinstance(config, BaseModel):
      data = config.model_dump(exclude_unset=True)
      if hasattr(config, 'model_extra') and config.model_extra:
        data.update(config.model_extra)
    elif isinstance(config, dict):
      data = config
    else:
      raise ValueError(
          'Invalid config type: expected Pydantic model or dict, got'
          f' {type(config)}'
      )

    _enforce_yaml_key_denylist(data, config_abs_path)

    mapper = _AgentConfigMapper(config_abs_path)
    kwargs = mapper.map(data, cls)

    # Invoke _parse_config only where it is actually overridden. Comparing the
    # bound classmethods would compare their __self__ too, which differs for
    # every subclass, so the underlying functions are compared instead.
    if getattr(cls, '_parse_config', None) is not None and _underlying(
        cls._parse_config
    ) is not _underlying(BaseAgent._parse_config):
      kwargs = cls._parse_config(config, config_abs_path, kwargs)
    return cls(**kwargs)

  @classmethod
  @deprecated(
      'BaseAgent._parse_config is deprecated and will be removed in future'
      ' versions. Please define fields directly on the class or use the dynamic'
      ' YAML loader.'
  )
  def _parse_config(
      cls: type[SelfAgent],
      config: Any,
      config_abs_path: str,
      kwargs: dict[str, Any],
  ) -> dict[str, Any]:
    """Parses the config and returns updated kwargs to construct the agent."""
    return kwargs
