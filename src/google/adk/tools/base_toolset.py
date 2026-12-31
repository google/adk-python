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

from abc import ABC
from abc import abstractmethod
import copy
import logging
from typing import Callable
from typing import final
from typing import Protocol
from typing import runtime_checkable
from typing import TYPE_CHECKING
from typing import TypeVar

from google.genai import types

from ..agents.readonly_context import ReadonlyContext
from ..utils._function_call_names import RESERVED_TOOL_NAMES as _RESERVED_TOOL_NAMES
from .base_tool import BaseTool

if TYPE_CHECKING:
  from ..auth.auth_tool import AuthConfig
  from ..models.llm_request import LlmRequest
  from .tool_configs import ToolArgsConfig
  from .tool_context import ToolContext

logger = logging.getLogger("google_adk." + __name__)


@runtime_checkable
class ToolPredicate(Protocol):
  """Base class for a predicate that defines the interface to decide whether a

  tool should be exposed to LLM. Toolset implementer could consider whether to
  accept such instance in the toolset's constructor and apply the predicate in
  get_tools method.
  """

  def __call__(
      self, tool: BaseTool, readonly_context: ReadonlyContext | None = None
  ) -> bool:
    """Decide whether the passed-in tool should be exposed to LLM based on the

    current context. True if the tool is usable by the LLM.

    It's used to filter tools in the toolset.
    """


SelfToolset = TypeVar("SelfToolset", bound="BaseToolset")


class BaseToolset(ABC):
  """Base class for toolset.

  A toolset is a collection of tools that can be used by an agent.
  """

  def __init__(
      self,
      *,
      tool_filter: ToolPredicate | list[str] | None = None,
      tool_name_prefix: str | None = None,
      disable_invocation_cache: bool = False,
  ):
    """Initialize the toolset.

    Args:
      tool_filter: Filter to apply to tools.
      tool_name_prefix: The prefix to prepend to the names of the tools returned by the toolset.
      disable_invocation_cache: Whether to list the tools again before each
        request instead of reusing them for the rest of the invocation. Set it
        to True if the tools can change within one.
    """
    self.tool_filter = tool_filter
    self.tool_name_prefix = tool_name_prefix
    self._use_invocation_cache = not disable_invocation_cache
    self._cached_invocation_id: str | None = None
    self._cached_prefixed_tools: list[BaseTool] | None = None

  @property
  def use_invocation_cache(self) -> bool:
    """Whether the tools are listed once per invocation and reused.

    Set by the `disable_invocation_cache` constructor argument.
    """
    return self._use_invocation_cache

  @abstractmethod
  async def get_tools(
      self,
      readonly_context: ReadonlyContext | None = None,
  ) -> list[BaseTool]:
    """Return all tools in the toolset based on the provided context.

    A toolset that must stay usable when listing fails handles that here. The
    framework isolates a raised exception by dropping the whole toolset from the
    agent, so override this method to catch it and contribute placeholder tools
    instead. Replacement tools returned directly from the error branch bypass
    tool_filter. The exception type is toolset-specific, so catch whatever the
    base toolset actually raises. For example, to prompt the user to authorize an
    MCP server that answered HTTP 401:

        class OAuthPromptingMcpToolset(McpToolset):

          async def get_tools(self, readonly_context=None):
            try:
              return await super().get_tools(readonly_context)
            except ConnectionError as e:
              return [ConnectMcpServerTool(e)]

    Args:
      readonly_context (ReadonlyContext, optional): Context used to filter tools
        available to the agent. If None, all tools in the toolset are returned.

    Returns:
      list[BaseTool]: A list of tools available under the specified context.
    """

  @final
  async def get_tools_with_prefix(
      self,
      readonly_context: ReadonlyContext | None = None,
  ) -> list[BaseTool]:
    """Return all tools with optional prefix applied to tool names.

    This method calls get_tools() and applies prefixing if tool_name_prefix is provided.
    A tool whose prefixed name would collide with a reserved ADK framework tool
    name is left out, with a warning.

    Args:
      readonly_context (ReadonlyContext, optional): Context used to filter tools
        available to the agent. If None, all tools in the toolset are returned.

    Returns:
      list[BaseTool]: A list of tools with prefixed names if tool_name_prefix is provided.
    """
    invocation_id = readonly_context.invocation_id if readonly_context else None

    if (
        self._use_invocation_cache
        and self._cached_prefixed_tools is not None
        and self._cached_invocation_id == invocation_id
    ):
      return self._cached_prefixed_tools

    tools = await self.get_tools(readonly_context)

    if not self.tool_name_prefix:
      self._cached_invocation_id = invocation_id
      self._cached_prefixed_tools = tools
      return tools

    prefix = self.tool_name_prefix

    # Create copies of tools to avoid modifying original instances
    prefixed_tools = []
    for tool in tools:
      prefixed_name = f"{prefix}_{tool.name}"

      if prefixed_name in _RESERVED_TOOL_NAMES:
        logger.warning(
            "Skipping tool '%s': prefix '%s' makes its name '%s' collide with a"
            " reserved ADK framework tool name.",
            tool.name,
            prefix,
            prefixed_name,
        )
        continue

      # Create a shallow copy of the tool
      tool_copy = copy.copy(tool)
      tool_copy.name = prefixed_name

      # Also update the function declaration name if the tool has one
      # Use default parameters to capture the current values in the closure
      def _create_prefixed_declaration(
          original_get_declaration: Callable[
              [], types.FunctionDeclaration | None
          ] = tool._get_declaration,
          prefixed_name: str = prefixed_name,
      ) -> Callable[[], types.FunctionDeclaration | None]:
        def _get_prefixed_declaration() -> types.FunctionDeclaration | None:
          declaration = original_get_declaration()
          if declaration is not None:
            declaration.name = prefixed_name
            return declaration
          return None

        return _get_prefixed_declaration

      tool_copy._get_declaration = (  # type: ignore[method-assign]
          _create_prefixed_declaration()
      )
      prefixed_tools.append(tool_copy)

    self._cached_invocation_id = invocation_id
    self._cached_prefixed_tools = prefixed_tools
    return prefixed_tools

  async def close(self) -> None:
    """Performs cleanup and releases resources held by the toolset.

    NOTE:
      This method is invoked, for example, at the end of an agent server's
      lifecycle or when the toolset is no longer needed. Implementations
      should ensure that any open connections, files, or other managed
      resources are properly released to prevent leaks.
    """

  @classmethod
  def from_config(
      cls: type[SelfToolset], config: ToolArgsConfig, config_abs_path: str
  ) -> SelfToolset:
    """Creates a toolset instance from a config.

    Args:
      config: The config for the tool.
      config_abs_path: The absolute path to the config file that contains the
        tool config.

    Returns:
      The toolset instance.
    """
    raise ValueError(f"from_config() not implemented for toolset: {cls}")

  def _is_tool_selected(
      self, tool: BaseTool, readonly_context: ReadonlyContext | None
  ) -> bool:
    if self.tool_filter is None:
      return True

    if isinstance(self.tool_filter, ToolPredicate):
      return self.tool_filter(tool, readonly_context)

    if isinstance(self.tool_filter, list):
      return tool.name in self.tool_filter

    return False

  async def process_llm_request(
      self, *, tool_context: ToolContext, llm_request: LlmRequest
  ) -> None:
    """Processes the outgoing LLM request for this toolset. This method will be
    called before each tool processes the llm request.

    Use cases:
    - Instead of let each tool process the llm request, we can let the toolset
      process the llm request. e.g. ComputerUseToolset can add computer use
      tool to the llm request.

    Args:
      tool_context: The context of the tool.
      llm_request: The outgoing LLM request, mutable this method.
    """
    pass

  def get_auth_config(self) -> AuthConfig | None:
    """Returns the auth config for this toolset. ADK will make sure the
    'exchanged_auth_credential' field in the config is populated with
    ready-to-use credential (e.g. oauth token for OAuth flow) before calling
    get_tools method or execute any tools returned by this toolset. Thus toolset
    can use this credential either for tool listing or tool calling. If tool
    calling needs a different credential from ADK client, call
    tool_context.request_credential in the tool.

    Toolsets that support authentication should override this method to return
    an AuthConfig constructed from their auth_scheme, auth_credential, and
    optional credential_key parameters.

    Returns:
      AuthConfig if the toolset has authentication configured, None otherwise.
    """
    return None
