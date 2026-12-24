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

"""Write-ahead intents for non-replayable LlmAgent tool calls."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from google.genai import types

from ....events._internal_metadata import TOOL_DISPATCH_KEY
from ....events.event import Event
from ....tools.base_tool import BaseTool
from ..core._utils import require_agent_name

if TYPE_CHECKING:
  from ....agents.invocation_context import InvocationContext


def attempted_ids(
    trigger: Event, events: Iterable[Event], author: str, branch: str | None
) -> set[str]:
  """Returns opted-out call IDs recorded for this specific dispatch."""
  attempted: set[str] = set()
  for event in events:
    if event.id == trigger.id:
      break
    if (
        event.invocation_id != trigger.invocation_id
        or event.author != author
        or event.branch != branch
    ):
      continue
    intent = (event.custom_metadata or {}).get(TOOL_DISPATCH_KEY)
    if isinstance(intent, dict) and intent.get('trigger') == trigger.id:
      attempted.update(intent.get('ids', ()))
  return attempted


def prepare_dispatch(
    ctx: InvocationContext,
    trigger: Event,
    calls: Iterable[types.FunctionCall],
    tools: dict[str, BaseTool],
) -> tuple[Event | None, set[str]]:
  """Returns a checkpoint to yield before dispatch and IDs to answer locally.

  The trigger is the model call or the user event supplying approval or
  credentials. These are distinct attempts even if the call ID is unchanged.
  A call with no checkpoint can still run for the first time. A checkpoint
  without a result is ambiguous, even if the process died before tool entry.
  """
  if ctx.is_resumable is not True:
    return None, set()

  # Only inspect events after this trigger. On the initial dispatch the
  # trigger is normally the last event. Honor an earlier opt-out even if
  # the tool was reconfigured or removed before recovery.
  author = require_agent_name(ctx)
  attempted = attempted_ids(
      trigger, reversed(ctx.session.events), author, ctx.branch
  )
  pending = [
      call.id
      for call in calls
      if call.id
      and call.id not in attempted
      and call.name
      and (tool := tools.get(call.name)) is not None
      and tool.replay_on_resume is False
      and not tool.is_long_running
      and not tool._defers_response
  ]
  if not pending:
    return None, attempted
  return (
      Event(
          invocation_id=ctx.invocation_id,
          author=author,
          branch=ctx.branch,
          custom_metadata={
              TOOL_DISPATCH_KEY: {'trigger': trigger.id, 'ids': pending},
          },
      ),
      attempted,
  )
