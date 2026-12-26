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

from collections.abc import Awaitable
from collections.abc import Callable
import inspect
import logging

from google.genai import types
from typing_extensions import override
from typing_extensions import TypeAlias

from ..agents.callback_context import CallbackContext
from ..agents.readonly_context import ReadonlyContext
from ..models.llm_request import LlmRequest
from .base_planner import BasePlanner

logger = logging.getLogger('google_adk.' + __name__)

# Type alias for per-step thinking config providers: a callable receiving
# (ReadonlyContext, LlmRequest) and returning a ThinkingConfig or None (sync or
# async).
ThinkingConfigProvider: TypeAlias = Callable[
    [ReadonlyContext, LlmRequest],
    types.ThinkingConfig | None | Awaitable[types.ThinkingConfig | None],
]


class BuiltInPlanner(BasePlanner):
  """The built-in planner that uses model's built-in thinking features.

  Attributes:
      thinking_config: Config for model built-in thinking features. An error
        will be returned if this field is set for models that don't support
        thinking.
      thinking_config_provider: Optional per-step provider (sync or async) that
        computes a ``ThinkingConfig`` given ``(readonly_context, llm_request)``.
  """

  thinking_config: types.ThinkingConfig | None = None
  """
  Config for model built-in thinking features. An error will be returned if this
  field is set for models that don't support thinking.
  """

  thinking_config_provider: ThinkingConfigProvider | None = None
  """Optional per-step provider that resolves a ``ThinkingConfig``."""

  def __init__(
      self,
      *,
      thinking_config: types.ThinkingConfig | None = None,
      thinking_config_provider: ThinkingConfigProvider | None = None,
  ):
    """Initializes the built-in planner.

    Args:
      thinking_config: Config for model built-in thinking features. An error
        will be returned if this field is set for models that don't support
        thinking.
      thinking_config_provider: Optional callable (sync or async) that selects
        a ``ThinkingConfig`` per step given ``(readonly_context, llm_request)``.
        Returning ``None`` falls back to ``thinking_config`` if set.

    Raises:
      ValueError: If both ``thinking_config`` and ``thinking_config_provider``
        are ``None``.
    """
    if thinking_config is None and thinking_config_provider is None:
      raise ValueError(
          'Either thinking_config or thinking_config_provider must be provided.'
      )
    self.thinking_config = thinking_config
    self.thinking_config_provider = thinking_config_provider

  def _set_thinking_config(
      self,
      llm_request: LlmRequest,
      thinking_config: types.ThinkingConfig,
  ) -> None:
    llm_request.config = llm_request.config or types.GenerateContentConfig()
    if llm_request.config.thinking_config:
      logger.debug(
          'Overwriting `thinking_config` from `generate_content_config` with '
          'the one provided by the `BuiltInPlanner`.'
      )
    llm_request.config.thinking_config = thinking_config

  def apply_thinking_config(self, llm_request: LlmRequest) -> None:
    """Applies the thinking config to the LLM request.

    Args:
      llm_request: The LLM request to apply the thinking config to.
    """
    if self.thinking_config is not None:
      self._set_thinking_config(llm_request, self.thinking_config)

  async def apply_thinking_config_async(
      self,
      readonly_context: ReadonlyContext,
      llm_request: LlmRequest,
  ) -> None:
    """Applies a static or dynamically provided thinking config to the request.

    When ``thinking_config_provider`` is ``None``, delegates to
    :meth:`apply_thinking_config` so subclasses or mocks overriding it still
    run.

    Args:
      readonly_context: Read-only context for the current invocation.
      llm_request: The LLM request to apply the thinking config to.

    Raises:
      TypeError: If ``thinking_config_provider`` returns a value that is not a
        ``types.ThinkingConfig`` or ``None``.
    """
    if self.thinking_config_provider is None:
      self.apply_thinking_config(llm_request)
      return

    resolved = self.thinking_config_provider(readonly_context, llm_request)
    if inspect.isawaitable(resolved):
      resolved = await resolved

    if resolved is None:
      resolved = self.thinking_config
      if resolved is None:
        return
    elif not isinstance(resolved, types.ThinkingConfig):
      raise TypeError(
          'thinking_config_provider must return a ThinkingConfig or None, got'
          f' {type(resolved).__name__}.'
      )

    self._set_thinking_config(llm_request, resolved)

  @override
  def build_planning_instruction(
      self,
      readonly_context: ReadonlyContext,
      llm_request: LlmRequest,
  ) -> str | None:
    return None

  @override
  def process_planning_response(
      self,
      callback_context: CallbackContext,
      response_parts: list[types.Part],
  ) -> list[types.Part] | None:
    return None
