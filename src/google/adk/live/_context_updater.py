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

"""Keeps an open live connection's instruction and tools up to date."""

from __future__ import annotations

import copy
import logging
from typing import Any
from typing import cast
from typing import Optional
from typing import TYPE_CHECKING

from ..models.base_llm_connection import BaseLlmConnection
from ..models.llm_request import LlmRequest
from ..utils.context_utils import Aclosing

if TYPE_CHECKING:
  from ..agents.invocation_context import InvocationContext
  from ..flows.llm_flows.base_llm_flow import BaseLlmFlow

logger = logging.getLogger('google_adk.' + __name__)

_CONTEXT_PROCESSORS = frozenset({
    'instructions',
    'identity',
    'nl_planning',
    'agent_transfer',
    'agent_tools',
    'dynamic_instructions',
})
_SKIPPED_PROCESSORS = frozenset({
    'basic',
    'auth',
    'code_execution',
    'request_confirmation',
    'compaction',
    'interactions',
    'contents',
    'context_cache',
    'output_schema',
    'toolset_auth',
})


class ContextUpdater:
  """Updates the instruction and tools of one live connection."""

  def __init__(
      self,
      *,
      flow: BaseLlmFlow,
      llm_connection: BaseLlmConnection,
      invocation_context: InvocationContext,
      llm_request: LlmRequest,
  ):
    self._flow = flow
    self._llm_connection = llm_connection
    self._invocation_context = invocation_context
    self._llm_request = llm_request
    # The first call always rebuilds, so state saved while reconnecting applies.
    self._turn_ended = True
    self._events_seen = 0
    self._state_seen: Optional[dict[str, Any]] = None
    run_config = invocation_context.run_config
    self._updates_enabled = not run_config or (
        run_config.enable_live_context_updates and not run_config.support_cfc
    )
    if self._updates_enabled and (unknown := _unknown_processors(flow)):
      logger.info(
          'Live context updates are off: a rebuild cannot rerun request'
          ' processors %s.',
          unknown,
      )
      self._updates_enabled = False
    if self._updates_enabled and (
        getattr(type(llm_connection), 'send_context_update', None)
        is BaseLlmConnection.send_context_update
    ):
      logger.info(
          '%s cannot update the instruction or tools in place: it does not'
          ' implement send_context_update.',
          type(llm_connection).__name__,
      )
      self._updates_enabled = False

  def mark_turn_ended(self) -> None:
    """Makes the next `update_context` call rebuild.

    The receive loop calls this as soon as the model ends a turn, before the
    turn's end is saved to the session. A request sent in between still gets
    the new instruction and tools.
    """
    self._turn_ended = True

  async def update_context(self) -> None:
    """Sends the instruction and tools if they changed.

    Rebuilds only if a turn ended or an event changed state since the last call.
    A turn end covers changes outside state, such as an instruction provider's.
    """
    if not self._updates_enabled:
      return
    session = self._invocation_context.session
    events_appended = len(session.events) != self._events_seen
    if not self._turn_ended and not events_appended:
      return
    self._events_seen = len(session.events)
    if not self._turn_ended:
      try:
        state_unchanged = session.state == self._state_seen
      except Exception:  # pylint: disable=broad-exception-caught
        state_unchanged = False
      if state_unchanged:
        return
    # Cleared before the rebuild awaits, so a turn end during it is kept.
    self._turn_ended = False
    try:
      self._state_seen = copy.deepcopy(session.state)
    except Exception:  # pylint: disable=broad-exception-caught
      self._state_seen = None

    try:
      scratch = await _build_live_context(
          self._flow, self._invocation_context, self._llm_request
      )
    except Exception:  # pylint: disable=broad-exception-caught
      logger.exception('Failed to rebuild the live instruction and tools.')
      return

    instruction = scratch.config.system_instruction
    tools = scratch.config.tools or []
    config = self._llm_request.config
    instruction_changed = instruction != config.system_instruction
    tools_changed = tools != (config.tools or [])
    if not instruction_changed and not tools_changed:
      return

    new_instruction = (
        cast(str, instruction or '') if instruction_changed else None
    )
    new_tools = tools if tools_changed else None
    try:
      await self._llm_connection.send_context_update(
          system_instruction=new_instruction, tools=new_tools
      )
    except RuntimeError as e:
      logger.warning(
          '%s cannot update the instruction or tools in place; changes apply'
          ' from the next live run: %s',
          type(self._llm_connection).__name__,
          e,
      )
      self._updates_enabled = False
      return
    except Exception:  # pylint: disable=broad-exception-caught
      logger.exception('Failed to send the live instruction and tools.')
      return

    # Reconnects build their setup from llm_request.
    config.system_instruction = instruction
    config.tools = scratch.config.tools
    self._llm_request.tools_dict = scratch.tools_dict


def _unknown_processors(flow: BaseLlmFlow) -> list[str]:
  """Returns the request processors a rebuild can neither rerun nor skip."""
  known = _CONTEXT_PROCESSORS | _SKIPPED_PROCESSORS
  return [
      processor.name or type(processor).__name__
      for processor in flow._iter_request_processors()  # pylint: disable=protected-access
      if processor.name not in known
  ]


async def _build_live_context(
    flow: BaseLlmFlow,
    invocation_context: InvocationContext,
    llm_request: LlmRequest,
) -> LlmRequest:
  """Builds the instruction and tools for `llm_request` from agent and state."""
  scratch = LlmRequest(
      model=llm_request.model,
      config=llm_request.config.model_copy(
          update={'system_instruction': None, 'tools': None}
      ),
      live_connect_config=llm_request.live_connect_config,
  )
  for processor in flow._iter_request_processors():  # pylint: disable=protected-access
    if processor.name not in _CONTEXT_PROCESSORS:
      continue
    async with Aclosing(
        processor.run_async(invocation_context, scratch)
    ) as agen:
      async for _ in agen:
        pass
  return scratch
