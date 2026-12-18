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

"""Keeps oversized tool results out of the model's context window."""

from __future__ import annotations

import json
import logging
import math
import re
from typing import Any
from typing import TYPE_CHECKING

from google.genai import types
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import field_validator
from pydantic import model_validator

from ..events.event import Event
from ..utils._function_call_names import CLIENT_FUNCTION_CALL_NAMES
from .base_plugin import BasePlugin

if TYPE_CHECKING:
  from ..agents.invocation_context import InvocationContext

logger = logging.getLogger('google_adk.' + __name__)

# Matches the heuristic token-threshold events compaction uses, so a result
# this plugin leaves inline is sized the same way by compaction.
_CHARS_PER_TOKEN = 4

# `status` of a stub whose full result was saved as an artifact, and of one
# cut down to its preview because there was nowhere to save it.
_OFFLOADED_STATUS = 'offloaded'
_TRUNCATED_STATUS = 'truncated'

_ARTIFACT_PREFIX = 'tool_result_'
_UNSAFE_FILENAME_CHARS = re.compile(r'[^A-Za-z0-9_.-]')
_PREVIEW_ELISION = '\n...\n'


class OffloadPolicy(BaseModel):
  """When and how oversized tool results are moved out of the context.

  A tool result whose estimated size exceeds the limit that applies to its tool
  is saved in full through the configured artifact service. The function
  response the model sees is replaced by a short stub that carries a preview of
  the result, its original size, and the name of the artifact holding it.

  Sizes are estimated at four characters per token, the same heuristic that
  token-threshold events compaction uses, so both features agree on how large a
  result is.
  """

  model_config = ConfigDict(extra='forbid')

  max_result_tokens: int = Field(default=4_000, gt=0)
  """Results estimated above this many tokens are offloaded.

  Applies to every tool that `per_tool_max_result_tokens` does not name.
  """

  preview_tokens: int = Field(default=500, ge=0)
  """How much of an offloaded result stays inline as a preview.

  The preview is split between the beginning and the end of the serialized
  result, so both the shape of the data and its last entries stay visible. Set
  to 0 to leave no preview.
  """

  per_tool_max_result_tokens: dict[str, int] = Field(default_factory=dict)
  """Limits for individual tools, keyed by tool name.

  Overrides `max_result_tokens` for the tools it names.
  """

  exclude_tools: frozenset[str] = frozenset()
  """Names of tools whose results are never offloaded."""

  offload_errors: bool = False
  """Whether results that report an error are offloaded too.

  A result reports an error when its response holds an `error` key. These are
  kept inline by default, because the model usually needs the whole message to
  recover from the failure.
  """

  @field_validator('per_tool_max_result_tokens')
  @classmethod
  def _validate_per_tool_limits(cls, value: dict[str, int]) -> dict[str, int]:
    for tool_name, limit in value.items():
      if limit <= 0:
        raise ValueError(
            'per_tool_max_result_tokens values must be greater than 0, got'
            f' {limit} for tool {tool_name!r}.'
        )
    return value

  @model_validator(mode='after')
  def _validate_preview_fits(self) -> OffloadPolicy:
    smallest_limit = min(
        [self.max_result_tokens, *self.per_tool_max_result_tokens.values()]
    )
    if self.preview_tokens >= smallest_limit:
      raise ValueError(
          f'preview_tokens ({self.preview_tokens}) must be smaller than every'
          f' result limit, but the smallest limit is {smallest_limit}.'
      )
    return self

  def limit_for(self, tool_name: str) -> int:
    """Returns the token limit that applies to results of `tool_name`.

    Args:
      tool_name: The name of the tool that produced the result.

    Returns:
      The per-tool limit when one is set, otherwise `max_result_tokens`.
    """
    return self.per_tool_max_result_tokens.get(
        tool_name, self.max_result_tokens
    )


class ToolResultContextConfig(BaseModel):
  """Configuration for `ToolResultContextPlugin`.

  Example:
    ```python
    from google.adk.plugins import OffloadPolicy
    from google.adk.plugins import ToolResultContextConfig
    from google.adk.plugins import ToolResultContextPlugin

    plugin = ToolResultContextPlugin(
        config=ToolResultContextConfig(
            offload=OffloadPolicy(
                max_result_tokens=4_000,
                per_tool_max_result_tokens={'run_sql': 8_000},
            )
        )
    )
    ```
  """

  model_config = ConfigDict(extra='forbid')

  offload: OffloadPolicy | None = Field(default_factory=OffloadPolicy)
  """Moves oversized tool results into artifacts. `None` turns it off."""


class ToolResultContextPlugin(BasePlugin):
  """Keeps oversized tool results from flooding the context window.

  A single tool call, such as a web fetch, a database query, or an MCP call,
  can return tens of thousands of tokens. ADK stores that result in the
  session and sends it again on every later model call. This plugin moves
  any result larger than the configured limit into the artifact service and
  replaces it with a stub such as:

  ```python
  {
      'status': 'offloaded',
      'result_id': 'tool_result_search_adk-1234.json',
      'original_tokens': 31204,
      'preview': '{"rows": [...]\\n...\\n...]}',
      'message': 'The full result was too large to include ...',
  }
  ```

  An offloaded result stays retrievable in full from the artifact named by
  `result_id`. When no artifact service is configured, the result is
  truncated to its preview instead and the stub's status is `truncated`.
  When saving the artifact fails, the result is kept inline unchanged.

  The plugin rewrites function response events in `on_event_callback`, after
  the tool and every tool callback have run, so agent and plugin
  `after_tool_callback`s still see the complete result. Because ADK stops
  calling `on_event_callback` on later plugins once one returns an event,
  register this plugin after any plugin whose `on_event_callback` must see
  every event. In live (bidirectional streaming) runs, ADK sends a tool
  result to the model as soon as the tool finishes, so the model there still
  receives the full result.

  Example:
    ```python
    from google.adk.apps import App
    from google.adk.plugins import ToolResultContextPlugin

    app = App(
        name='research_app',
        root_agent=root_agent,
        plugins=[ToolResultContextPlugin()],
    )
    ```
  """

  def __init__(
      self,
      name: str = 'tool_result_context_plugin',
      *,
      config: ToolResultContextConfig | None = None,
  ):
    """Initializes the plugin.

    Args:
      name: The name of the plugin instance.
      config: What to do with tool results. Defaults to offloading results
        above `OffloadPolicy.max_result_tokens`.
    """
    super().__init__(name)
    self._config = config or ToolResultContextConfig()
    self._warned_missing_artifact_service = False

  @property
  def config(self) -> ToolResultContextConfig:
    """The configuration this plugin applies."""
    return self._config

  async def on_event_callback(
      self, *, invocation_context: InvocationContext, event: Event
  ) -> Event | None:
    """Offloads oversized tool results carried by `event`.

    Args:
      invocation_context: The context of the invocation producing the event.
      event: The event about to be persisted and yielded.

    Returns:
      A copy of `event` with oversized function responses replaced by stubs,
      or `None` when nothing in the event needed offloading.
    """
    policy = self._config.offload
    if policy is None or not _may_carry_tool_results(event):
      return None
    if event.content is None or event.content.parts is None:
      return None

    new_parts: list[types.Part] = []
    artifact_delta: dict[str, int] = {}
    changed = False
    for part in event.content.parts:
      function_response = part.function_response
      if function_response is None or not _is_offloadable(
          function_response, policy=policy
      ):
        new_parts.append(part)
        continue

      serialized = _serialize(function_response.response)
      original_tokens = _estimate_tokens(serialized)
      if original_tokens <= policy.limit_for(function_response.name or ''):
        new_parts.append(part)
        continue

      stub = await self._offload(
          invocation_context=invocation_context,
          event=event,
          function_response=function_response,
          serialized=serialized,
          original_tokens=original_tokens,
          policy=policy,
          artifact_delta=artifact_delta,
      )
      if stub is None:
        new_parts.append(part)
        continue

      changed = True
      new_parts.append(
          part.model_copy(
              update={
                  'function_response': function_response.model_copy(
                      update={'response': stub}
                  )
              }
          )
      )

    if not changed:
      return None

    actions = event.actions.model_copy(deep=True)
    actions.artifact_delta.update(artifact_delta)
    return event.model_copy(
        update={
            'content': event.content.model_copy(update={'parts': new_parts}),
            'actions': actions,
        }
    )

  async def _offload(
      self,
      *,
      invocation_context: InvocationContext,
      event: Event,
      function_response: types.FunctionResponse,
      serialized: str,
      original_tokens: int,
      policy: OffloadPolicy,
      artifact_delta: dict[str, int],
  ) -> dict[str, Any] | None:
    """Saves one result and returns the stub that replaces it.

    Returns `None` when the result has to stay inline, which is when saving
    it failed: keeping an oversized result is better than losing it.
    """
    tool_name = function_response.name or ''
    preview = _build_preview(serialized, preview_tokens=policy.preview_tokens)

    artifact_service = invocation_context.artifact_service
    if artifact_service is None:
      if not self._warned_missing_artifact_service:
        self._warned_missing_artifact_service = True
        logger.warning(
            'No artifact service is configured, so oversized tool results'
            ' are truncated to their preview instead of being offloaded.'
        )
      return {
          'status': _TRUNCATED_STATUS,
          'original_tokens': original_tokens,
          'preview': preview,
          'message': (
              f'The result of {tool_name} was about {original_tokens} tokens,'
              ' too large to include. Only a preview is shown and the rest'
              ' could not be kept.'
          ),
      }

    filename = _artifact_filename(
        function_call_id=function_response.id,
        tool_name=tool_name,
        event_id=event.id,
    )
    try:
      version = await artifact_service.save_artifact(
          app_name=invocation_context.app_name,
          user_id=invocation_context.user_id,
          session_id=invocation_context.session.id,
          filename=filename,
          artifact=types.Part.from_text(text=serialized),
          custom_metadata={
              'tool_name': tool_name,
              'function_call_id': function_response.id,
              'original_tokens': original_tokens,
          },
      )
    except Exception:  # pylint: disable=broad-exception-caught
      # A storage outage must not fail the tool call that succeeded.
      logger.warning(
          'Could not offload the result of tool %s; keeping it inline.',
          tool_name,
          exc_info=True,
      )
      return None

    artifact_delta[filename] = version
    logger.debug(
        'Offloaded the result of tool %s (%d tokens) to artifact %s.',
        tool_name,
        original_tokens,
        filename,
    )
    return {
        'status': _OFFLOADED_STATUS,
        'result_id': filename,
        'original_tokens': original_tokens,
        'preview': preview,
        'message': (
            f'The result of {tool_name} was about {original_tokens} tokens,'
            ' too large to include, so only a preview is shown. The full'
            f' result was saved as the artifact {filename!r}.'
        ),
    }


def _estimate_tokens(text: str) -> int:
  """Estimates how many tokens `text` takes, at four characters per token.

  Args:
    text: The text to measure.

  Returns:
    The estimated token count, rounded up.
  """
  return math.ceil(len(text) / _CHARS_PER_TOKEN)


def _build_preview(serialized: str, *, preview_tokens: int) -> str:
  """Returns the beginning and end of `serialized`, within `preview_tokens`.

  Args:
    serialized: The serialized tool result.
    preview_tokens: The size budget of the preview.

  Returns:
    `serialized` itself when it fits, otherwise its head and tail joined by an
    elision marker, or an empty string when `preview_tokens` is 0.
  """
  budget = preview_tokens * _CHARS_PER_TOKEN
  if len(serialized) <= budget:
    return serialized
  if budget <= len(_PREVIEW_ELISION):
    return ''
  kept = budget - len(_PREVIEW_ELISION)
  head = kept - kept // 2
  tail = kept // 2
  tail_text = serialized[-tail:] if tail else ''
  return serialized[:head] + _PREVIEW_ELISION + tail_text


def _artifact_filename(
    *, function_call_id: str | None, tool_name: str, event_id: str
) -> str:
  """Returns the artifact filename for one offloaded tool result.

  The function call id makes the name unique per call, so parallel calls and
  later calls of the same tool never overwrite each other. A model that sends
  no call id falls back to the id of the event carrying the response.

  Args:
    function_call_id: The id of the function call being answered.
    tool_name: The name of the tool that produced the result.
    event_id: The id of the event carrying the function response.

  Returns:
    A filename made only of letters, digits, `_`, `.` and `-`.
  """
  call_key = function_call_id or event_id
  stem = f'{_ARTIFACT_PREFIX}{tool_name}_{call_key}'
  return _UNSAFE_FILENAME_CHARS.sub('_', stem) + '.json'


def _may_carry_tool_results(event: Event) -> bool:
  """Whether `event` is a finished event that can hold tool results.

  Partial events are streamed fragments that are never persisted. Function
  responses authored by the user are results the caller posted back for a
  long-running tool; they are the caller's message and are left as sent.
  """
  return (
      not event.partial
      and event.author != 'user'
      and bool(event.get_function_responses())
  )


def _is_offloadable(
    function_response: types.FunctionResponse, *, policy: OffloadPolicy
) -> bool:
  """Whether `function_response` may be replaced by a stub at all."""
  name = function_response.name or ''
  # Client function calls carry credentials, confirmations and user input
  # that ADK itself reads back from the response.
  if name in CLIENT_FUNCTION_CALL_NAMES or name in policy.exclude_tools:
    return False
  # More chunks of this response are still to come, so it is not a finished
  # result yet.
  if function_response.will_continue:
    return False
  response = function_response.response
  if not response:
    return False
  if not policy.offload_errors and 'error' in response:
    return False
  return True


def _serialize(response: dict[str, Any] | None) -> str:
  """Serializes a function response payload the way its size is measured."""
  try:
    return json.dumps(response, ensure_ascii=False, default=str)
  except (TypeError, ValueError):
    # A payload json cannot encode, such as one with a circular reference,
    # is still measured and saved through its repr.
    return str(response)
