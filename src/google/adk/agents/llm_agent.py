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
from collections.abc import Mapping
import inspect
import logging
import sys
from typing import Any
from typing import AsyncGenerator
from typing import Awaitable
from typing import Callable
from typing import ClassVar
from typing import Literal
from typing import TYPE_CHECKING
import warnings

from google.genai import types
from pydantic import BaseModel
from pydantic import Field
from pydantic import field_validator
from pydantic import model_validator
from pydantic import PrivateAttr
from pydantic import ValidationInfo
from typing_extensions import override
from typing_extensions import Self
from typing_extensions import TypeAlias

from ..code_executors.base_code_executor import BaseCodeExecutor
from ..events.event import Event
from ..models.base_llm import BaseLlm
from ..models.llm_request import LlmRequest
from ..models.llm_response import LlmResponse
from ..models.registry import LLMRegistry
from ..planners.base_planner import BasePlanner
from ..tools.base_tool import BaseTool
from ..tools.base_toolset import BaseToolset
from ..tools.function_tool import FunctionTool
from ..tools.tool_context import ToolContext
from ..utils import _lazy
from ..utils._agent_mode import AgentMode as _AgentMode
from ..utils._agent_mode import LlmAgentMode as _LlmAgentMode
from ..utils._callback_pipeline import _normalize_callbacks
from ..utils._event_loop_cache import per_loop_value
from ..utils._schema_utils import SchemaType
from ..utils._schema_utils import top_level_input_keys
from ..utils._schema_utils import validate_schema
from ..utils.context_utils import Aclosing
from ..utils.instructions_utils import InstructionProvider as InstructionProvider
from ..workflow._base_node import BaseNode
from .base_agent import BaseAgent
from .base_agent import BaseAgentState
from .base_agent_config import BaseAgentConfig as BaseAgentConfig
from .callback_context import CallbackContext
from .context import Context
from .invocation_context import InvocationContext

if TYPE_CHECKING:
  from ..flows.llm_flows.auto_flow import AutoFlow as AutoFlow
  from ..flows.llm_flows.base_llm_flow import BaseLlmFlow as BaseLlmFlow
  from ..flows.llm_flows.single_flow import SingleFlow as SingleFlow


with warnings.catch_warnings():
  # LlmAgentConfig subclasses the deprecated BaseAgentConfig purely as an
  # internal implementation detail, so this import alone should not warn
  # applications that never touch the deprecated Agent Config APIs.
  warnings.filterwarnings(
      'ignore',
      message=r'.*BaseAgentConfig is deprecated.*',
      category=DeprecationWarning,
  )
  from .llm_agent_config import LlmAgentConfig as LlmAgentConfig

from .readonly_context import ReadonlyContext

logger = logging.getLogger('google_adk.' + __name__)

_SingleBeforeModelCallback: TypeAlias = Callable[
    [CallbackContext, LlmRequest],
    Awaitable[LlmResponse | None] | LlmResponse | None,
]

BeforeModelCallback: TypeAlias = (
    _SingleBeforeModelCallback | list[_SingleBeforeModelCallback]
)

_SingleAfterModelCallback: TypeAlias = Callable[
    [CallbackContext, LlmResponse],
    Awaitable[LlmResponse | None] | LlmResponse | None,
]

AfterModelCallback: TypeAlias = (
    _SingleAfterModelCallback | list[_SingleAfterModelCallback]
)

_SingleOnModelErrorCallback: TypeAlias = Callable[
    [CallbackContext, LlmRequest, Exception],
    Awaitable[LlmResponse | None] | LlmResponse | None,
]

OnModelErrorCallback: TypeAlias = (
    _SingleOnModelErrorCallback | list[_SingleOnModelErrorCallback]
)

_SingleBeforeToolCallback: TypeAlias = Callable[
    [BaseTool, dict[str, Any], ToolContext],
    Awaitable[dict[str, Any] | None] | dict[str, Any] | None,
]

BeforeToolCallback: TypeAlias = (
    _SingleBeforeToolCallback | list[_SingleBeforeToolCallback]
)

_SingleAfterToolCallback: TypeAlias = Callable[
    [BaseTool, dict[str, Any], ToolContext, dict[str, Any]],
    Awaitable[dict[str, Any] | None] | dict[str, Any] | None,
]

AfterToolCallback: TypeAlias = (
    _SingleAfterToolCallback | list[_SingleAfterToolCallback]
)

_SingleOnToolErrorCallback: TypeAlias = Callable[
    [BaseTool, dict[str, Any], ToolContext, Exception],
    Awaitable[dict[str, Any] | None] | dict[str, Any] | None,
]

OnToolErrorCallback: TypeAlias = (
    _SingleOnToolErrorCallback | list[_SingleOnToolErrorCallback]
)

ToolUnion: TypeAlias = Callable | BaseTool | BaseToolset  # type: ignore[type-arg]


def _wrap_base_node_as_tool(node: BaseNode) -> BaseTool:
  """Wraps a BaseNode into a NodeTool while rejecting direct BaseAgent usage."""
  from ..tools._node_tool import NodeTool

  if isinstance(node, BaseAgent):
    raise ValueError(
        f"Agent '{node.name}' cannot be used directly as a tool. Agents"
        ' should be invoked as sub-agents.'
    )
  return NodeTool(
      node=node,
      description=node.description,
  )


async def _convert_tool_union_to_tools(
    tool_union: ToolUnion,
    ctx: ReadonlyContext | None,
    model: str | BaseLlm,
    multiple_tools: bool = False,
) -> list[BaseTool]:
  from ..tools.google_search_tool import GoogleSearchTool
  from ..tools.vertex_ai_search_tool import VertexAiSearchTool

  # Wrap google_search tool with AgentTool if there are multiple tools because
  # the built-in tools cannot be used together with other tools.
  # TODO: Remove once the workaround is no longer needed.
  if multiple_tools and isinstance(tool_union, GoogleSearchTool):
    from ..tools.google_search_agent_tool import create_google_search_agent
    from ..tools.google_search_agent_tool import GoogleSearchAgentTool

    search_tool = tool_union
    if search_tool.bypass_multi_tools_limit:
      return [GoogleSearchAgentTool(create_google_search_agent(model))]

  # Replace VertexAiSearchTool with DiscoveryEngineSearchTool if there are
  # multiple tools because the built-in tools cannot be used together with
  # other tools.
  # TODO: Remove once the workaround is no longer needed.
  if multiple_tools and isinstance(tool_union, VertexAiSearchTool):
    vais_tool = tool_union
    if vais_tool.bypass_multi_tools_limit:
      return [vais_tool._to_discovery_engine_search_tool()]

  if isinstance(tool_union, BaseNode):
    return [_wrap_base_node_as_tool(tool_union)]

  if isinstance(tool_union, BaseTool):
    return [tool_union]
  if callable(tool_union):
    return [FunctionTool(func=tool_union)]

  # At this point, tool_union must be a BaseToolset
  try:
    return await tool_union.get_tools_with_prefix(ctx)
  except Exception as e:
    # The agent still runs, just without this toolset's tools, and the model
    # will answer as though it never had them. That is a lost capability
    # rather than a degraded one, so report it at error level, name which
    # toolset was lost, and keep the traceback: str(e) is empty for several
    # of the exceptions raised by transport clients.
    logger.error(
        'Agent %s will run without the tools from toolset %s%s, which failed'
        ' to load: %s',
        ctx.agent_name if ctx else '<unknown>',
        type(tool_union).__name__,
        (
            f' (prefix {tool_union.tool_name_prefix!r})'
            if tool_union.tool_name_prefix
            else ''
        ),
        e,
        exc_info=True,
    )
    return []


# GenerateContentConfig fields that already have a dedicated LlmAgent argument.
# Passing them as LlmAgent kwargs should point at that argument.
_GENERATE_CONTENT_FIELDS_OWNED_BY_AGENT: dict[str, str] = {
    'system_instruction': 'instruction',
    'response_schema': 'output_schema',
    'base_url': 'model',
}

# Snake-case field names and camelCase aliases used by GenerateContentConfig.
_GENERATE_CONTENT_FIELD_NAMES: dict[str, str] = {
    name: name for name in types.GenerateContentConfig.model_fields
} | {
    field.alias: name
    for name, field in types.GenerateContentConfig.model_fields.items()
    if field.alias is not None
}


def _http_options_has_base_url(value: Any) -> bool:
  if isinstance(value, dict):
    return bool(value.get('base_url') or value.get('baseUrl'))
  return bool(getattr(value, 'base_url', None))


class _ModelCache:
  """Models built from model names, one per name and running event loop."""

  def get(self, key: str, build: Callable[[], BaseLlm]) -> BaseLlm:
    return per_loop_value(self, key, build)

  def __eq__(self, other: object) -> bool:
    # Pydantic compares private attrs; a cache must not make agents unequal.
    return isinstance(other, _ModelCache)


# Type alias for per-step model selectors: a callable that receives a
# ReadonlyContext and returns a model name, BaseLlm instance, or None to fall
# back to the agent's configured model (sync or async).
ModelSelector: TypeAlias = Callable[
    [ReadonlyContext],
    str | BaseLlm | None | Awaitable[str | BaseLlm | None],
]


# TODO: drop the explicit abc.ABC base once BaseNode surfaces ABCMeta to
# static type checkers.
class LlmAgent(BaseAgent, abc.ABC):
  """LLM-based Agent.

  Generation settings such as ``temperature``, ``top_p``, and
  ``max_output_tokens`` belong on ``generate_content_config``:

    ```python
    from google.adk.agents import LlmAgent
    from google.genai import types

    agent = LlmAgent(
        name='grader',
        model='gemini-3.5-flash',
        instruction='Grade the exam.',
        generate_content_config=types.GenerateContentConfig(temperature=0.1),
    )
    ```
  """

  DEFAULT_MODEL: ClassVar[str] = 'gemini-3.5-flash'
  """System default model used when no model is set on an agent."""

  DEFAULT_LIVE_MODEL: ClassVar[str] = 'gemini-live-2.5-flash-native-audio'
  """System default model used for live mode when no model is set on an agent."""

  _default_model: ClassVar[str | BaseLlm] = DEFAULT_MODEL
  """Current default model used when an agent has no model set."""

  _default_live_model: ClassVar[str | BaseLlm] = DEFAULT_LIVE_MODEL
  """Current default model used for live mode when an agent has no model set."""

  model: str | BaseLlm = ''
  """The model to use for the agent.

  When not set, the agent will inherit the model from its ancestor. If no
  ancestor provides a model, the agent uses the default model configured via
  LlmAgent.set_default_model. The built-in default is gemini-3.5-flash.
  """

  model_selector: ModelSelector | None = None
  """Optional per-step model selector (sync or async).

  When set, invoked once per model-call step with a ``ReadonlyContext`` to
  choose the model dynamically. Returning a model name string resolves and
  caches a ``BaseLlm`` via ``LLMRegistry`` per event loop; returning a
  ``BaseLlm`` uses that instance directly; returning ``None`` falls back to
  :attr:`canonical_model`.
  """

  _model_cache: _ModelCache = PrivateAttr(default_factory=_ModelCache)
  """Models built from model names, shared with copies of this agent."""

  _constructed_mode_tools: list[BaseTool] = PrivateAttr(default_factory=list)
  """The mode tools construction added to `tools`, for clone() to replace."""

  config_type: ClassVar[type[BaseAgentConfig]] = LlmAgentConfig
  """The config type for this agent.

  DEPRECATED: This attribute is deprecated and will be removed in a future
  version, along with the AgentConfig YAML loader.
  """

  instruction: str | InstructionProvider = ''
  """Dynamic instructions for the LLM model, guiding the agent's behavior.

  These instructions can contain placeholders like {variable_name} that will be
  resolved at runtime using session state and context.

  **Behavior depends on static_instruction:**
  - If static_instruction is None: instruction goes to system_instruction
  - If static_instruction is set: instruction goes to user content in the request

  This allows for context caching optimization where static content (static_instruction)
  comes first in the prompt, followed by dynamic content (instruction).
  """

  global_instruction: str | InstructionProvider = ''
  """Instructions for all the agents in the entire agent tree.

  DEPRECATED: This field is deprecated and will be removed in a future version.
  Use GlobalInstructionPlugin instead, which provides the same functionality
  at the App level. See migration guide for details.

  ONLY the global_instruction in root agent will take effect.

  For example: use global_instruction to make all agents have a stable identity
  or personality.
  """

  static_instruction: types.ContentUnion | None = None
  """Static instruction content sent literally as system instruction at the beginning.

  This field is for content that never changes and doesn't contain placeholders.
  It's sent directly to the model without any processing or variable substitution.

  This field is primarily for context caching optimization. Static instructions
  are sent as system instruction at the beginning of the request, allowing
  for improved performance when the static portion remains unchanged. Live API
  has its own cache mechanism, thus this field doesn't work with Live API.

  **Impact on instruction field:**
  - When static_instruction is None: instruction → system_instruction
  - When static_instruction is set: instruction → user content (after static content)

  **Context Caching:**
  - **Implicit Cache**: Automatic caching by model providers (no config needed)
  - **Explicit Cache**: Cache explicitly created by user for instructions, tools and contents

  See below for more information of Implicit Cache and Explicit Cache
  Gemini API: https://ai.google.dev/gemini-api/docs/caching?lang=python
  Vertex API: https://cloud.google.com/vertex-ai/generative-ai/docs/context-cache/context-cache-overview

  Setting static_instruction alone does NOT enable caching automatically.
  For explicit caching control, configure context_cache_config at App level.

  **Content Support:**
  Accepts types.ContentUnion which includes:
  - str: Simple text instruction
  - types.Content: Rich content object
  - types.Part: Single part (text, inline_data, file_data, etc.)
  - PIL.Image.Image: Image object
  - types.File: File reference
  - list[PartUnion]: List of parts

  **Examples:**
  ```python
  # Simple string instruction
  static_instruction = "You are a helpful assistant."

  # Rich content with files
  static_instruction = types.Content(
      role='user',
      parts=[
          types.Part(text='You are a helpful assistant.'),
          types.Part(file_data=types.FileData(...))
      ]
  )
  ```
  """

  tools: list[ToolUnion] = Field(default_factory=list)
  """Tools available to this agent."""

  generate_content_config: types.GenerateContentConfig | None = None
  """The additional content generation configurations.

  NOTE: not all fields are usable, e.g. tools must be configured via `tools`,
  thinking_config can be configured here or via the `planner`. If both are set, the planner's configuration takes precedence.

  When the app configures ``context_cache_config``, ADK uses
  ``cached_content`` as the first-turn cache seed (stripping
  ``system_instruction``, ``tools``, and ``tool_config`` from requests that
  attach it, so the pre-created cache must already hold them) and rolls over to
  its own session cache after ``cache_intervals``, ``ttl_seconds``, or a
  fingerprint change.

  For example: use this config to adjust model temperature, configure safety
  settings, etc.
  """

  mode: _LlmAgentMode | None = None
  """The delegation mode for this agent.

  Options:
    chat: Standard chat agent reachable via transfer_to_agent.
    task: Task agent that chats with the user to accomplish a task.
    single_turn: Agents that complete a task without chatting with the user.

  Default value is chat as a sub-agent, single_turn as a node in a workflow.
  """

  parallel_worker: bool | None = None
  """Whether to run the agent in parallel worker mode."""

  max_parallel_workers: int | None = Field(default=None, ge=1)
  """Maximum number of input items to run concurrently in parallel worker mode.

  Requires parallel_worker=True. None means no limit on concurrency.
  """

  # LLM-based agent transfer configs - Start
  disallow_transfer_to_parent: bool = False
  """Disallows LLM-controlled transferring to the parent agent.

  NOTE: Setting this as True also prevents this agent from continuing to reply
  to the end-user, and will transfer control back to the parent agent in the
  next turn. This behavior prevents one-way transfer, in which end-user may be
  stuck with one agent that cannot transfer to other agents in the agent tree.
  """
  disallow_transfer_to_peers: bool = False
  """Disallows LLM-controlled transferring to the peer agents."""
  # LLM-based agent transfer configs - End

  include_contents: Literal['default', 'none'] = 'default'
  """Controls content inclusion in model requests.

  Options:
    default: Model receives relevant conversation history
    none: Model receives no prior history, operates solely on current
    instruction and input
  """

  # Controlled input/output configurations - Start
  input_schema: type[BaseModel] | None = None
  """The input schema when agent is used as a tool."""
  output_schema: SchemaType | None = None
  """The output schema when agent replies.

  Supports all schema types that the underlying Google GenAI API supports:
    - type[BaseModel]: e.g., MySchema
    - list[type[BaseModel]]: e.g., list[MySchema]
    - list[primitive]: e.g., list[str], list[int]
    - dict: Raw dict schemas
    - Schema: Google's Schema type

  Task mode needs a Python type; a dict or ``Schema`` raises a ``TypeError``.

  NOTE:
    The ADK supports using `output_schema` and `tools` together. It works by
    exposing tools during the thought loop and enforcing structure only on the
    final output.
  """
  output_key: str | None = None
  """The key in session state to store the output of the agent.

  Typically use cases:
  - Extracts agent reply for later use, such as in tools, callbacks, etc.
  - Connects agents to coordinate with each other.
  """
  # Controlled input/output configurations - End

  # Advance features - Start
  planner: BasePlanner | None = None
  """Instructs the agent to make a plan and execute it step by step.

  NOTE:
    To use model's built-in thinking features, set the `thinking_config`
    field in `google.adk.planners.built_in_planner`.
  """

  code_executor: BaseCodeExecutor | None = None
  """Allow agent to execute code blocks from model responses using the provided
  CodeExecutor.

  Check out available code executions in `google.adk.code_executor` package.

  NOTE:
    To use model's built-in code executor, use the `BuiltInCodeExecutor`.
  """
  # Advance features - End

  # Callbacks - Start
  before_model_callback: BeforeModelCallback | None = None
  """Callback or list of callbacks to be called before calling the LLM.

  When a list of callbacks is provided, the callbacks will be called in the
  order they are listed until a callback returns a truthy value.

  Args:
    callback_context: CallbackContext,
    llm_request: LlmRequest, The raw model request. Callback can mutate the
    request.

  Returns:
    Optional[LlmResponse]: A response to use instead of calling the model.
      A truthy response skips the model call. Return None to continue.
  """
  after_model_callback: AfterModelCallback | None = None
  """Callback or list of callbacks to be called after calling the LLM.

  When a list of callbacks is provided, the callbacks will be called in the
  order they are listed until a callback returns a truthy value.

  Args:
    callback_context: CallbackContext,
    llm_response: LlmResponse, the actual model response.

  Returns:
    Optional[LlmResponse]: A response to use instead of the actual model
      response. A truthy response replaces the model response. Return None
      to keep the original response.
  """
  on_model_error_callback: OnModelErrorCallback | None = None
  """Callback or list of callbacks to be called when a model call encounters an error.

  When a list of callbacks is provided, the callbacks will be called in the
  order they are listed until a callback does not return None.

  The callbacks are also called with an `asyncio.CancelledError` when an
  in-flight model call is cancelled or its response stream is closed before a
  completed response arrives, so that resources acquired in a before-model
  callback can be released. A cancelled call is never recovered: all callbacks
  in the list are called, any returned responses are ignored, the cancellation
  propagates, and an exception raised by a callback is logged instead of
  replacing the cancellation.

  Args:
    callback_context: CallbackContext,
    llm_request: LlmRequest, The raw model request.
    error: The error from the model call, or the `asyncio.CancelledError` if
      the model call was cancelled.

  Returns:
    Optional[LlmResponse]: A recovery response to use instead of propagating
      the model error. Any non-None response stops the callback chain. Return
      None to allow subsequent callbacks to handle the error.
  """
  before_tool_callback: BeforeToolCallback | None = None
  """Callback or list of callbacks to be called before calling the tool.

  When a list of callbacks is provided, the callbacks will be called in the
  order they are listed until a callback does not return None.

  Args:
    tool: The tool to be called.
    args: The arguments to the tool.
    tool_context: ToolContext,

  Returns:
    Optional[dict[str, Any]]: A response to use instead of calling the tool.
      Any non-None response, including an empty dict, stops the callback chain
      and skips the tool call. Return None to continue.
  """
  after_tool_callback: AfterToolCallback | None = None
  """Callback or list of callbacks to be called after calling the tool.

  When a list of callbacks is provided, the callbacks will be called in the
  order they are listed until a callback does not return None.

  Args:
    tool: The tool to be called.
    args: The arguments to the tool.
    tool_context: ToolContext,
    tool_response: The response from the tool.

  Returns:
    Optional[dict[str, Any]]: A response to use instead of the tool result.
      Any non-None response, including an empty dict, stops the callback chain
      and replaces the tool result. Return None to keep the current result
      and allow subsequent callbacks to run.
  """
  on_tool_error_callback: OnToolErrorCallback | None = None
  """Callback or list of callbacks to be called when a tool call encounters an error.

  When a list of callbacks is provided, the callbacks will be called in the
  order they are listed until a callback does not return None.

  The callbacks are also called with an `asyncio.CancelledError` when the tool
  call is cancelled, for example because a parallel tool call failed or the
  invocation was cancelled, so that resources acquired in a before-tool
  callback can be released. A cancelled call is never recovered: all callbacks
  in the list are called, any returned responses are ignored, the cancellation
  propagates, and an exception raised by a callback is logged instead of
  replacing the cancellation.

  Args:
    tool: The tool to be called.
    args: The arguments to the tool.
    tool_context: ToolContext,
    error: The error from the tool call, or the `asyncio.CancelledError` if the
      tool call was cancelled.

  Returns:
    Optional[dict[str, Any]]: A recovery response to use instead of propagating
      the tool error. Any non-None response, including an empty dict, stops the
      callback chain. Return None to allow subsequent callbacks to handle the
      error.
  """
  # Callbacks - End

  @override
  async def _handle_before_agent_callback(
      self, ctx: InvocationContext
  ) -> Event | None:
    event = await super()._handle_before_agent_callback(ctx)
    if event is not None:
      self.__maybe_save_output_to_state(event)
    return event

  @override
  async def _run_async_impl(
      self, ctx: InvocationContext
  ) -> AsyncGenerator[Event, None]:
    agent_state = self._load_agent_state(ctx, BaseAgentState)

    # If there is a sub-agent to resume, run it and then end the current
    # agent.
    if agent_state is not None and (
        agent_to_transfer := self._get_subagent_to_resume(ctx)
    ):
      should_pause = False
      async with Aclosing(agent_to_transfer.run_async(ctx)) as agen:
        async for event in agen:
          yield event
          if ctx.should_pause_invocation(event):
            should_pause = True
      if should_pause:
        return

      ctx.set_agent_state(self.name, end_of_agent=True)
      yield self._create_agent_state_event(ctx)
      return

    should_pause = False
    output_accumulator = ''
    async with Aclosing(self._llm_flow.run_async(ctx)) as agen:
      async for event in agen:
        self.__maybe_save_output_to_state(event)
        output_accumulator = self.__maybe_accumulate_streaming_output(
            event, output_accumulator
        )
        yield event
        if ctx.should_pause_invocation(event):
          # Do not pause immediately, wait until the long-running tool call is
          # executed.
          should_pause = True
    if should_pause:
      return

    if ctx.is_resumable:
      events = ctx._get_events(current_invocation=True, current_branch=True)
      if events and any(ctx.should_pause_invocation(e) for e in events[-2:]):
        return
      # Only yield an end state if the last event is no longer a long-running
      # tool call.
      ctx.set_agent_state(self.name, end_of_agent=True)
      yield self._create_agent_state_event(ctx)

  @override
  async def _run_live_impl(
      self, ctx: InvocationContext
  ) -> AsyncGenerator[Event, None]:
    output_accumulator = ''
    async with Aclosing(self._llm_flow.run_live(ctx)) as agen:
      async for event in agen:
        self.__maybe_save_output_to_state(event)
        output_accumulator = self.__maybe_accumulate_streaming_output(
            event, output_accumulator
        )
        yield event
      if ctx.end_invocation:
        return

  @override
  async def _run_impl(
      self,
      *,
      ctx: Context,
      node_input: Any,
  ) -> AsyncGenerator[Any, None]:
    """Runs the agent as a node in a workflow graph."""
    from ..utils.context_utils import Aclosing
    from ..workflow._llm_agent_wrapper import run_llm_agent_as_node

    async with Aclosing(
        run_llm_agent_as_node(self, ctx=ctx, node_input=node_input)
    ) as agen:
      async for event in agen:
        # Keep the agent's true event author so the outer NodeRunner does
        # not overwrite it with the parent workflow's event_author.
        if event.author:
          ctx.event_author = event.author
        yield event

  @property
  def canonical_model(self) -> BaseLlm:
    """The resolved self.model field as BaseLlm.

    This method is only for use by Agent Development Kit.
    """
    if isinstance(self.model, BaseLlm):
      return self.model
    elif self.model:  # model is non-empty str
      name = self.model
      return self._model_cache.get(
          f'model:{name}', lambda: LLMRegistry.new_llm(name)
      )
    else:  # find model from ancestors.
      ancestor_agent = self.parent_agent
      while ancestor_agent is not None:
        if isinstance(ancestor_agent, LlmAgent):
          return ancestor_agent.canonical_model
        ancestor_agent = ancestor_agent.parent_agent
      default_model = self._default_model
      if isinstance(default_model, BaseLlm):
        return default_model
      return self._model_cache.get(
          f'model:{default_model}', lambda: LLMRegistry.new_llm(default_model)
      )

  @property
  def canonical_live_model(self) -> BaseLlm:
    """The resolved self.model field as BaseLlm for live mode.

    This method is only for use by Agent Development Kit.
    """
    if isinstance(self.model, BaseLlm):
      return self.model
    elif self.model:  # model is non-empty str
      name = self.model
      return self._model_cache.get(
          f'live:{name}', lambda: LLMRegistry.new_llm(name)
      )
    else:  # find model from ancestors.
      ancestor_agent = self.parent_agent
      while ancestor_agent is not None:
        if isinstance(ancestor_agent, LlmAgent):
          return ancestor_agent.canonical_live_model
        ancestor_agent = ancestor_agent.parent_agent
      default_live_model = self._default_live_model
      if isinstance(default_live_model, BaseLlm):
        return default_live_model
      return self._model_cache.get(
          f'live:{default_live_model}',
          lambda: LLMRegistry.new_llm(default_live_model),
      )

  async def canonical_model_async(self, ctx: ReadonlyContext) -> BaseLlm:
    """The resolved self.model field as BaseLlm, for one invocation.

    The async counterpart of :attr:`canonical_model`, and what the flow calls
    to pick the model for a turn. When :attr:`model_selector` is set, it is
    invoked with ``ctx``; returning ``None`` falls back to
    :attr:`canonical_model`.

    This method is only for use by Agent Development Kit.

    Args:
      ctx: The invocation the model is being resolved for.

    Returns:
      The model to call.

    Raises:
      ValueError: If ``model_selector`` returns an empty string.
      TypeError: If ``model_selector`` returns a value that is not a ``str``,
        ``BaseLlm``, or ``None``.
    """
    if self.model_selector is None:
      return self.canonical_model

    selected = self.model_selector(ctx)
    if inspect.isawaitable(selected):
      selected = await selected

    if selected is None:
      return self.canonical_model
    if isinstance(selected, BaseLlm):
      return selected
    if isinstance(selected, str):
      if not selected:
        raise ValueError('model_selector must not return an empty model name.')
      return self._model_cache.get(
          f'model:{selected}', lambda: LLMRegistry.new_llm(selected)
      )
    raise TypeError(
        'model_selector must return a model name (str), BaseLlm instance, or'
        f' None, got {type(selected).__name__}.'
    )

  async def canonical_live_model_async(self, ctx: ReadonlyContext) -> BaseLlm:
    """The resolved self.model field as BaseLlm for live mode.

    The async counterpart of :attr:`canonical_live_model`; see
    :meth:`canonical_model_async`.

    This method is only for use by Agent Development Kit.

    Args:
      ctx: The invocation the model is being resolved for.

    Returns:
      The model to open a live connection with.
    """
    del ctx  # No resolution yet depends on the invocation.
    return self.canonical_live_model

  @classmethod
  def set_default_model(cls, model: str | BaseLlm) -> None:
    """Overrides the default model used when an agent has no model set."""
    if not isinstance(model, (str, BaseLlm)):
      raise TypeError(
          'Default model must be a model name (str) or BaseLlm instance,'
          f' got {type(model).__name__}.'
      )
    if isinstance(model, str) and not model:
      raise ValueError('Default model must be a non-empty string.')
    cls._default_model = model

  @classmethod
  def _resolve_default_model(cls) -> BaseLlm:
    """Resolves the current default model to a BaseLlm instance.

    Unused by ADK itself; kept because callers outside ADK use it.
    """
    default_model = cls._default_model
    if isinstance(default_model, BaseLlm):
      return default_model
    return LLMRegistry.new_llm(default_model)

  @classmethod
  def set_default_live_model(cls, model: str | BaseLlm) -> None:
    """Overrides the default model used for live mode when an agent has no model set."""
    if not isinstance(model, (str, BaseLlm)):
      raise TypeError(
          'Default live model must be a model name (str) or BaseLlm'
          f' instance, got {type(model).__name__}.'
      )
    if isinstance(model, str) and not model:
      raise ValueError('Default live model must be a non-empty string.')
    cls._default_live_model = model

  async def canonical_instruction(
      self, ctx: ReadonlyContext
  ) -> tuple[str, bool]:
    """The resolved self.instruction field to construct instruction for this agent.

    This method is only for use by Agent Development Kit.

    Args:
      ctx: The context to retrieve the session state.

    Returns:
      A tuple of (instruction, bypass_state_injection).
      instruction: The resolved self.instruction field.
      bypass_state_injection: Whether the instruction is based on
      InstructionProvider.
    """
    if isinstance(self.instruction, str):
      return self.instruction, False
    else:
      instruction = self.instruction(ctx)
      if inspect.isawaitable(instruction):
        instruction = await instruction
      return instruction, True

  async def canonical_global_instruction(
      self, ctx: ReadonlyContext
  ) -> tuple[str, bool]:
    """The resolved self.instruction field to construct global instruction.

    This method is only for use by Agent Development Kit.

    Args:
      ctx: The context to retrieve the session state.

    Returns:
      A tuple of (instruction, bypass_state_injection).
      instruction: The resolved self.global_instruction field.
      bypass_state_injection: Whether the instruction is based on
      InstructionProvider.
    """
    # Issue deprecation warning if global_instruction is being used
    if self.global_instruction:
      warnings.warn(
          'global_instruction field is deprecated and will be removed in a'
          ' future version. Use GlobalInstructionPlugin instead for the same'
          ' functionality at the App level. See migration guide for details.',
          DeprecationWarning,
          stacklevel=2,
      )

    if isinstance(self.global_instruction, str):
      return self.global_instruction, False
    else:
      global_instruction = self.global_instruction(ctx)
      if inspect.isawaitable(global_instruction):
        global_instruction = await global_instruction
      return global_instruction, True

  async def canonical_tools(
      self, ctx: ReadonlyContext | None = None
  ) -> list[BaseTool]:
    """The resolved self.tools field as a list of BaseTool based on the context.

    This method is only for use by Agent Development Kit.
    """
    # We may need to wrap some built-in tools if there are other tools
    # because the built-in tools cannot be used together with other tools.
    # TODO: Remove once the workaround is no longer needed.
    from ..flows.llm_flows.extensions._agent_transfer import get_transfer_targets

    multiple_tools = len(self.tools) > 1 or bool(get_transfer_targets(self))
    model = self.canonical_model

    results = await asyncio.gather(*(
        _convert_tool_union_to_tools(tool_union, ctx, model, multiple_tools)
        for tool_union in self.tools
    ))

    resolved_tools = []
    for tools in results:
      resolved_tools.extend(tools)

    return resolved_tools

  @override
  def _iter_static_children(self) -> Iterator[BaseNode]:
    """Yields direct static children (sub-agents and node tools)."""
    from ..tools._node_tool import NodeTool

    yield from super()._iter_static_children()
    for tool in self.tools:
      if isinstance(tool, NodeTool):
        yield tool.node
      elif isinstance(tool, BaseNode):
        yield tool

  @property
  def canonical_before_model_callbacks(
      self,
  ) -> list[_SingleBeforeModelCallback]:
    """The resolved self.before_model_callback field as a list of _SingleBeforeModelCallback.

    This method is only for use by Agent Development Kit.
    """
    return _normalize_callbacks(self.before_model_callback)

  @property
  def canonical_after_model_callbacks(self) -> list[_SingleAfterModelCallback]:
    """The resolved self.after_model_callback field as a list of _SingleAfterModelCallback.

    This method is only for use by Agent Development Kit.
    """
    return _normalize_callbacks(self.after_model_callback)

  @property
  def canonical_on_model_error_callbacks(
      self,
  ) -> list[_SingleOnModelErrorCallback]:
    """The resolved self.on_model_error_callback field as a list of _SingleOnModelErrorCallback.

    This method is only for use by Agent Development Kit.
    """
    return _normalize_callbacks(self.on_model_error_callback)

  @property
  def canonical_before_tool_callbacks(
      self,
  ) -> list[_SingleBeforeToolCallback]:
    """The resolved self.before_tool_callback field as a list of BeforeToolCallback.

    This method is only for use by Agent Development Kit.
    """
    return _normalize_callbacks(self.before_tool_callback)

  @property
  def canonical_after_tool_callbacks(
      self,
  ) -> list[_SingleAfterToolCallback]:
    """The resolved self.after_tool_callback field as a list of AfterToolCallback.

    This method is only for use by Agent Development Kit.
    """
    return _normalize_callbacks(self.after_tool_callback)

  @property
  def canonical_on_tool_error_callbacks(
      self,
  ) -> list[_SingleOnToolErrorCallback]:
    """The resolved self.on_tool_error_callback field as a list of OnToolErrorCallback.

    This method is only for use by Agent Development Kit.
    """
    return _normalize_callbacks(self.on_tool_error_callback)

  @property
  def _llm_flow(self) -> BaseLlmFlow:
    if (
        self.disallow_transfer_to_parent
        and self.disallow_transfer_to_peers
        and not self.sub_agents
    ):
      return _flow_class('SingleFlow')()
    else:
      return _flow_class('AutoFlow')()

  def _get_subagent_to_resume(self, ctx: InvocationContext) -> BaseAgent | None:
    """Returns the sub-agent in the llm tree to resume if it exists.

    There are 2 cases where we need to transfer to and resume a sub-agent:
    1. The last event is a transfer to agent response from the current agent.
       In this case, we need to return the agent specified in the response.

    2. The last event's author isn't the current agent, or the user is
       responding to another agent's tool call.
       In this case, we need to return the LAST agent being transferred to
       from the current agent.
    """
    events = ctx._get_events(current_invocation=True, current_branch=True)
    if not events:
      return None

    last_event = events[-1]
    if last_event.author == self.name:
      # Last event is from current agent. Return transfer_to_agent in the event
      # if it exists, or None.
      return self.__get_transfer_to_agent_or_none(last_event, self.name)

    # Last event is from user or another agent.
    if last_event.author == 'user':
      from ..flows.llm_flows.tools._functions import find_matching_function_call

      function_call_event = find_matching_function_call(
          ctx._get_events(current_invocation=True), last_event
      )
      if not function_call_event:
        raise ValueError(
            'No agent to transfer to for resuming agent from function response'
            f' {self.name}'
        )
      if function_call_event.author == self.name:
        # User is responding to a tool call from the current agent.
        # Current agent should continue, so no sub-agent to resume.
        return None

    # Last event is from another agent, or from user for another agent's tool
    # call. We need to find the last agent we transferred to.
    for event in reversed(events):
      if agent := self.__get_transfer_to_agent_or_none(event, self.name):
        return agent

    return None

  def __get_agent_to_run(self, agent_name: str) -> BaseAgent:
    """Find the agent this agent transferred to, by name."""
    from ..flows.llm_flows.extensions._agent_transfer import get_transfer_targets

    for target in get_transfer_targets(self):
      if target.name == agent_name:
        return target

    if not self.root_agent.find_agent(agent_name):
      available = self._get_available_agent_names()
      error_msg = (
          f"Agent '{agent_name}' not found.\n"
          f"Available agents: {', '.join(available)}\n\n"
          'Possible causes:\n'
          '  1. Agent not registered before being referenced\n'
          '  2. Agent name mismatch (typo or case sensitivity)\n'
          '  3. Timing issue (agent referenced before creation)\n\n'
          'Suggested fixes:\n'
          '  - Verify agent is registered with root agent\n'
          '  - Check agent name spelling and case\n'
          '  - Ensure agents are created before being referenced'
      )
      raise ValueError(error_msg)

    raise ValueError(
        f'Agent {self.name} is not allowed to transfer to agent {agent_name}.'
    )

  def _get_available_agent_names(self) -> list[str]:
    """Helper to get all agent names in the tree for error reporting.

    This is a private helper method used only for error message formatting.
    Traverses the agent tree starting from root_agent and collects all
    agent names for display in error messages.

    Returns:
      List of all agent names in the agent tree.
    """
    agents = []

    def collect_agents(agent: BaseAgent) -> None:
      agents.append(agent.name)
      if hasattr(agent, 'sub_agents') and agent.sub_agents:
        for sub_agent in agent.sub_agents:
          collect_agents(sub_agent)

    collect_agents(self.root_agent)
    return agents

  def __get_transfer_to_agent_or_none(
      self, event: Event, from_agent: str
  ) -> BaseAgent | None:
    """Returns the agent to run if the event is a transfer to agent response."""
    function_responses = event.get_function_responses()
    if not function_responses:
      return None
    for function_response in function_responses:
      target_agent = event.actions.transfer_to_agent
      if (
          function_response.name == 'transfer_to_agent'
          and event.author == from_agent
          and target_agent is not None
          and target_agent != from_agent
      ):
        return self.__get_agent_to_run(target_agent)
    return None

  def __maybe_save_output_to_state(self, event: Event) -> None:
    """Saves the model output to state if needed."""
    # skip if the event was authored by some other agent (e.g. current agent
    # transferred to another agent)
    if event.author != self.name:
      logger.debug(
          'Skipping output save for agent %s: event authored by %s',
          self.name,
          event.author,
      )
      return

    if not self.output_key:
      return

    # Task mode agents deliver their final output via finish_task, not intermediate
    # conversational text turns. Skip output_key processing on text responses for task mode.
    if getattr(self, 'mode', None) == _AgentMode.TASK:
      return

    # Handle text responses
    if event.is_final_response() and event.content and event.content.parts:

      # Skip if no text parts at all to avoid overwriting state_delta values
      # already set (e.g. after_tool_callback with skip_summarization
      # on function_response-only events).
      has_text_part = any(
          part.text is not None and not part.thought
          for part in event.content.parts
      )

      if not has_text_part:
        return

      result = ''.join(
          part.text
          for part in event.content.parts
          if part.text and not part.thought
      )
      if self.output_schema:
        # If the result from the final chunk is just whitespace or empty,
        # it means this is an empty final chunk of a stream.
        # Do not attempt to parse it as JSON.
        if not result.strip():
          return
        result = validate_schema(self.output_schema, result)
      event.actions.state_delta[self.output_key] = result

  def __maybe_accumulate_streaming_output(
      self, event: Event, accumulator: str
  ) -> str:
    """Accumulates output_key text across a streaming model turn.

    Streaming with tool calls produces non-partial events that carry text
    alongside a function_call. is_final_response() rejects those, so
    __maybe_save_output_to_state skips them and the text on those events
    is dropped from output_key. Accumulate every non-partial text-bearing
    event from this agent across the model turn so the segments survive
    in session state.

    No-op when accumulation doesn't apply (different author, no
    output_key, output_schema set, partial event, no content, no text).
    For applicable events, appends the event's text to ``accumulator``
    and writes the running value to state_delta[output_key], overwriting
    any value __maybe_save_output_to_state set on the same event.
    Returns the new accumulator value.
    """
    if (
        not self.output_key
        or getattr(self, 'mode', None) == _AgentMode.TASK
        or self.output_schema
        or event.author != self.name
        or event.partial
        or not event.content
        or not event.content.parts
    ):
      return accumulator

    text = ''.join(
        part.text
        for part in event.content.parts
        if part.text and not part.thought
    )
    if not text:
      return accumulator

    accumulator += text
    event.actions.state_delta[self.output_key] = accumulator
    return accumulator

  # A field validator, unlike a model 'after' validator, does not run on an
  # LlmAgent instance passed as a field value, such as an autospec mock.
  @field_validator('max_parallel_workers', mode='after')
  @classmethod
  def _validate_parallel_worker_config(
      cls, max_parallel_workers: int | None, info: ValidationInfo
  ) -> int | None:
    if max_parallel_workers is not None and not info.data.get(
        'parallel_worker'
    ):
      raise ValueError(
          'max_parallel_workers can only be set when parallel_worker is True.'
      )
    return max_parallel_workers

  @model_validator(mode='before')
  @classmethod
  def _reject_misplaced_generate_content_kwargs(cls, data: Any) -> Any:
    """Redirect GenerateContentConfig fields passed as LlmAgent kwargs.

    Unknown keys that match a GenerateContentConfig field get an error
    that names ``generate_content_config``. Reserved fields that already
    have an LlmAgent argument (system_instruction, response_schema) point
    at that argument. Other unknown keys are left for extra_forbidden
    unless they arrive together with a config-field error, in which case
    they are included in the same ValueError.
    """
    if not isinstance(data, dict):
      return data

    agent_names = top_level_input_keys(cls.model_fields)
    redirected: list[tuple[str, str]] = []
    misplaced: dict[str, None] = {}
    extras: list[str] = []
    transport_errors: list[str] = []
    for key, value in data.items():
      # Known LlmAgent fields, including tools (which is also a
      # GenerateContentConfig name), must not be hijacked.
      if key in agent_names:
        continue
      if key in ('http_options', 'httpOptions') and _http_options_has_base_url(
          value
      ):
        transport_errors.append(
            'Base URL is a transport setting and must be set via'
            f' LlmAgent.model, not via LlmAgent({key}=...).'
        )
        continue
      agent_field = _GENERATE_CONTENT_FIELDS_OWNED_BY_AGENT.get(key)
      if agent_field is not None:
        redirected.append((key, agent_field))
        continue
      gcc_field = _GENERATE_CONTENT_FIELD_NAMES.get(key)
      if gcc_field is None:
        extras.append(key)
        continue
      agent_field = _GENERATE_CONTENT_FIELDS_OWNED_BY_AGENT.get(gcc_field)
      if agent_field is not None:
        redirected.append((key, agent_field))
        continue
      misplaced[gcc_field] = None

    parts: list[str] = []
    if 'name' not in data or not data.get('name'):
      parts.append("Field 'name' is required.")
    if transport_errors:
      parts.extend(transport_errors)
    if redirected:
      parts.append(
          '. '.join(
              f'`{src}` must be set via LlmAgent.{dest}, not via'
              f' LlmAgent({src}=...)'
              for src, dest in redirected
          )
          + '.'
      )
    if misplaced:
      fields = list(misplaced)
      verb = 'is a' if len(fields) == 1 else 'are'
      suffix = '' if len(fields) == 1 else 's'
      example = ', '.join(f'{name}=...' for name in fields)
      parts.append(
          f"{', '.join(fields)} {verb} GenerateContentConfig field{suffix}."
          ' Pass'
          f' generate_content_config=types.GenerateContentConfig({example})'
          ' instead.'
      )
    if parts:
      if (
          not redirected
          and not misplaced
          and not extras
          and not transport_errors
      ):
        return data
      if extras:
        parts.append(
            'Extra inputs are not permitted: ' + ', '.join(extras) + '.'
        )
      raise ValueError(' '.join(parts))
    return data

  @model_validator(mode='before')
  @classmethod
  def _pre_validate_tools(cls, data: Any) -> Any:
    if isinstance(data, dict) and 'tools' in data and data['tools']:
      data['tools'] = [
          _wrap_base_node_as_tool(t) if isinstance(t, BaseNode) else t
          for t in data['tools']
      ]
    return data

  @field_validator('generate_content_config', mode='after')
  @classmethod
  def validate_generate_content_config(
      cls, generate_content_config: types.GenerateContentConfig | None
  ) -> types.GenerateContentConfig:
    if not generate_content_config:
      return types.GenerateContentConfig()
    if generate_content_config.tools:
      raise ValueError(
          'All tools must be set via LlmAgent.tools, not via'
          ' generate_content_config.tools. Move your tools to the'
          ' LlmAgent(tools=[...]) parameter.'
      )
    if generate_content_config.system_instruction:
      raise ValueError(
          'System instruction must be set via LlmAgent.instruction, not'
          ' via generate_content_config.system_instruction. Move your'
          ' instruction to LlmAgent(instruction="...").'
      )
    if generate_content_config.response_schema:
      raise ValueError(
          'Response schema must be set via LlmAgent.output_schema, not'
          ' via generate_content_config.response_schema. Move your'
          ' schema to LlmAgent(output_schema=...).'
      )
    if (
        generate_content_config.http_options
        and generate_content_config.http_options.base_url
    ):
      raise ValueError(
          'Base URL is a transport setting and must be set on the model'
          ' or its client, not via'
          ' LlmAgent.generate_content_config.http_options.base_url.'
      )
    return generate_content_config

  @override
  def model_post_init(self, __context: Any) -> None:
    """Provides a warning if multiple thinking configurations are found."""
    super().model_post_init(__context)

    from ..planners.built_in_planner import BuiltInPlanner

    if (
        self.generate_content_config is not None
        and self.generate_content_config.thinking_config is not None
        and isinstance(self.planner, BuiltInPlanner)
        and (
            self.planner.thinking_config is not None
            or self.planner.thinking_config_provider is not None
        )
    ):
      warnings.warn(
          'Both `thinking_config` in `generate_content_config` and a '
          'planner with `thinking_config` are provided. The '
          "planner's configuration will take precedence.",
          UserWarning,
          stacklevel=3,
      )

    self._constructed_mode_tools = self._build_mode_tools()
    self.tools.extend(self._constructed_mode_tools)

  @override
  def clone(self, update: Mapping[str, Any] | None = None) -> Self:
    """Creates a copy of this agent, rebuilding its mode tools for the copy.

    The finish_task tool and the tools for single_turn and task sub-agents that
    construction added are replaced with tools built from the copy's own
    `mode`, `output_schema` and `sub_agents`. Changes made to `tools` after
    construction carry over: a tool added or swapped in is kept and no mode
    tool is added under its name, and a mode tool that was removed is not
    added back. A custom tool for a sub-agent therefore still wraps the
    original sub-agent.

    Args:
      update: Optional mapping of new values for the fields of the cloned agent.

    Returns:
      A new agent instance with the fields in `update` applied.

    Raises:
      ValueError: If `update` sets `parent_agent` or names a field the agent
        does not have.
    """
    cloned_agent = super().clone(update)
    # model_copy does not run model_post_init again, so the copied mode tools
    # still wrap this agent and its sub-agents. Tools are matched by identity
    # against what construction added, because subclasses and model_post_init
    # patches remove or swap in tools afterwards, and a stock tool next to a
    # custom one gives the model two tools with the same name.
    constructed_ids = {id(tool) for tool in self._constructed_mode_tools}
    current_ids = {id(tool) for tool in self.tools}
    kept_tools = [
        tool for tool in cloned_agent.tools if id(tool) not in constructed_ids
    ]
    taken_names = {
        tool.name for tool in kept_tools if isinstance(tool, BaseTool)
    }
    taken_names.update(
        tool.name
        for tool in self._constructed_mode_tools
        if id(tool) not in current_ids
    )
    rebuilt_tools = [
        tool
        for tool in cloned_agent._build_mode_tools()
        if tool.name not in taken_names
    ]
    kept_tools.extend(rebuilt_tools)
    cloned_agent.tools = kept_tools
    cloned_agent._constructed_mode_tools = rebuilt_tools
    return cloned_agent

  def _build_mode_tools(self) -> list[BaseTool]:
    """Builds the tools implied by this agent's mode and its sub-agents' modes."""
    tools: list[BaseTool] = []
    if self.mode == _AgentMode.TASK:
      from .llm.task._finish_task_tool import FinishTaskTool

      tools.append(FinishTaskTool(self))

    # Add sub-agents as tools based on their mode
    from ..tools.agent_tool import _SingleTurnAgentTool
    from ..tools.agent_tool import _TaskAgentTool

    if self.sub_agents:
      for sub_agent in self.sub_agents:
        # `mode` is defined by whichever agent classes declare the field; any
        # agent that defines `mode` participates here. A sub-agent that does not
        # declare `mode` returns None and is never wrapped (it stays an
        # LLM-transfer target).
        mode = getattr(sub_agent, 'mode', None)
        # LlmAgent sub-agents default to chat mode (unchanged behavior).
        if isinstance(sub_agent, LlmAgent) and mode is None:
          sub_agent.mode = _AgentMode.CHAT.value
          mode = _AgentMode.CHAT.value
        if mode == _AgentMode.SINGLE_TURN:
          tools.append(_SingleTurnAgentTool(sub_agent))
        elif mode == _AgentMode.TASK:
          tools.append(_TaskAgentTool(sub_agent))
    return tools


Agent: TypeAlias = LlmAgent

if not TYPE_CHECKING:
  __getattr__, __dir__ = _lazy.accessors(
      globals(),
      {
          'AutoFlow': 'google.adk.flows.llm_flows.auto_flow',
          'BaseLlmFlow': 'google.adk.flows.llm_flows.base_llm_flow',
          'SingleFlow': 'google.adk.flows.llm_flows.single_flow',
      },
  )


def _flow_class(name: str) -> type[BaseLlmFlow]:
  """Returns this module's `name` attribute, so a patched flow class is used."""
  flow: type[BaseLlmFlow] = getattr(sys.modules[__name__], name)
  return flow
