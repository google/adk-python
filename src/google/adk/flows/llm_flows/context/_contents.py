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

import copy
import functools
import importlib.util
import logging
import sys
from typing import AsyncGenerator

from google.genai import types
from typing_extensions import override

from ....agents.invocation_context import InvocationContext
from ....events._branch_path import _BranchPath
from ....events._isolation_scope import find_finished_scope_runs
from ....events._node_path_builder import NodePathBuilder
from ....events._rewind_events import get_active_events
from ....events.event import Event
from ....models.base_llm import BaseLlm
from ....models.llm_request import LlmRequest
from ....utils._agent_mode import AgentMode
from ....utils._function_call_names import AF_FUNCTION_CALL_ID_PREFIX
from ....utils._function_call_names import REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
from ....utils._function_call_names import REQUEST_EUC_FUNCTION_CALL_NAME
from .._base_llm_processor import BaseLlmRequestProcessor
from ..core._utils import as_llm_agent
from ..core._utils import resolve_model_async
from ..core._utils import supplies_model
from ..tools._functions import collect_function_call_ids
from ..tools._rearranger import drop_orphaned_function_calls
from ..tools._rearranger import drop_orphaned_function_responses
from ..tools._rearranger import rearrange_events_for_async_function_responses_in_history
from ..tools._rearranger import rearrange_events_for_latest_function_response
from ._compaction import _process_compaction_events
from ._compaction import recover_compacted_function_calls
from ._fencing import _present_other_agent_message
from ._fencing import has_relayable_other_agent_parts
from ._fencing import is_other_agent_reply
from ._fencing import OTHER_AGENT_CONTEXT_PREAMBLE

logger = logging.getLogger('google_adk.' + __name__)


@functools.cache
def _id_pairing_model_types() -> tuple[type[BaseLlm], ...]:
  """Returns the installed model types that pair tool calls with results by id.

  Deprecated. Nothing in ADK calls this: `_is_id_pairing_model` answers the
  same question without importing a provider. Kept because it is exported, and
  removing it would break a caller outside ADK.

  Each provider is optional, so an absent one is simply left out. The result is
  memoized because Python does not cache a failed import: without this, an
  install that has none of these packages re-runs three doomed imports on every
  LLM request. Installing a provider into a running interpreter therefore has no
  effect until restart, which is already true of a successful import.
  """
  model_types: list[type[BaseLlm]] = []
  try:
    from ....models.anthropic_llm import AnthropicLlm

    model_types.append(AnthropicLlm)
  except (ImportError, OSError):
    pass
  try:
    from ....models.lite_llm import LiteLlm

    model_types.append(LiteLlm)
  except (ImportError, OSError):
    pass
  try:
    from ....integrations.openai._openai_responses_llm import OpenAIResponsesLlm

    model_types.append(OpenAIResponsesLlm)
  except (ImportError, OSError):
    pass
  return tuple(model_types)


# The types `_id_pairing_model_types` imports, by module and name, for
# `_is_id_pairing_model` to look up without importing them.
_ID_PAIRING_MODEL_TYPE_NAMES: tuple[tuple[str, str], ...] = tuple(
    (importlib.util.resolve_name(module_name, __package__), type_name)
    for module_name, type_name in (
        ('....models.anthropic_llm', 'AnthropicLlm'),
        ('....models.lite_llm', 'LiteLlm'),
        ('....integrations.openai._openai_responses_llm', 'OpenAIResponsesLlm'),
    )
)


def _is_id_pairing_model(model: BaseLlm) -> bool:
  """Returns whether `model` pairs tool calls with their results by id.

  Answers `isinstance(model, _id_pairing_model_types())` without importing the
  providers, two of which import their SDK at module scope. A model can only
  be an instance of a type whose module is already imported, so each type is
  looked up in `sys.modules` instead.
  """
  for module_name, type_name in _ID_PAIRING_MODEL_TYPE_NAMES:
    model_type = getattr(sys.modules.get(module_name), type_name, None)
    if model_type is not None and isinstance(model, model_type):
      return True
  return False


class _ContentLlmRequestProcessor(BaseLlmRequestProcessor):
  """Builds the contents for the LLM request."""

  name = 'contents'

  @override
  async def run_async(
      self, invocation_context: InvocationContext, llm_request: LlmRequest
  ) -> AsyncGenerator[Event, None]:
    from ....models.google_llm import Gemini

    agent = as_llm_agent(invocation_context)
    preserve_function_call_ids = False
    if supplies_model(agent):
      canonical_model = await resolve_model_async(
          agent, invocation_context, llm_request=llm_request
      )
      if (
          isinstance(canonical_model, Gemini)
          and canonical_model.use_interactions_api
      ):
        preserve_function_call_ids = True
      else:
        # Anthropic and LiteLLM-backed providers (e.g. OpenAI) pair tool
        # calls with their results by id, so `adk-*` fallback ids must
        # survive replay.
        if _is_id_pairing_model(canonical_model):
          preserve_function_call_ids = True

    # Preserve all contents that were added by instruction processor
    # (since llm_request.contents will be completely reassigned below)
    instruction_related_contents = llm_request.contents
    run_config = invocation_context.run_config
    include_thoughts_from_other_agents = (
        run_config.include_thoughts_from_other_agents
        if run_config is not None
        else False
    )

    is_single_turn = getattr(agent, 'mode', None) == AgentMode.SINGLE_TURN
    if (
        agent.include_contents == 'default'
        and not llm_request.previous_interaction_id
    ):
      # Include full conversation history
      llm_request.contents = _get_contents(
          invocation_context.branch,
          invocation_context.session.events,
          agent.name,
          preserve_function_call_ids=preserve_function_call_ids,
          isolation_scope=invocation_context.isolation_scope,
          node_path=invocation_context.node_path,
          is_single_turn=is_single_turn,
          user_content=invocation_context.user_content,
          include_thoughts_from_other_agents=include_thoughts_from_other_agents,
      )
    else:
      # Include current turn context only (no conversation history). Stateful
      # Interactions requests already retain earlier turns server-side.
      llm_request.contents = _get_current_turn_contents(
          invocation_context.branch,
          invocation_context.session.events,
          agent.name,
          preserve_function_call_ids=preserve_function_call_ids,
          isolation_scope=invocation_context.isolation_scope,
          node_path=invocation_context.node_path,
          is_single_turn=is_single_turn,
          user_content=invocation_context.user_content,
          include_thoughts_from_other_agents=False,
          invocation_id=invocation_context.invocation_id,
      )

    if run_config is not None and run_config.model_input_context:
      _add_model_input_context_to_user_content(
          invocation_context,
          llm_request,
          copy.deepcopy(run_config.model_input_context),
      )

    # Add instruction-related contents to proper position in conversation
    await add_instructions_to_user_content(
        invocation_context, llm_request, instruction_related_contents
    )

    # Maintain async generator behavior
    if False:  # Ensures it behaves as a generator
      yield  # This is a no-op but maintains generator structure


request_processor = _ContentLlmRequestProcessor()


def _is_part_invisible(
    p: types.Part, *, include_thoughts: bool = False
) -> bool:
  """Returns whether a part is invisible for LLM context.

  A part is invisible if:
  - It has no meaningful content (text, inline_data, file_data, function_call,
    function_response, tool_call, tool_response, executable_code, or
    code_execution_result), OR
  - It is marked as a thought AND does not contain function_call,
    function_response, tool_call, tool_response or thought_signature

  Function calls and responses are never invisible, even if marked as thought,
  because they represent actions that need to be executed or results that need
  to be processed.

  A part carrying a thought signature is never invisible either. The signature
  is opaque state the model expects back verbatim, and it commonly arrives on
  a part that holds nothing else, which would otherwise read as empty.

  Server-side tool calls and their responses are never invisible either. The
  model runs those tools itself and the caller is required to echo the parts
  back on the next request; dropping them makes the model redo the work it
  already did, or fail because a call has no matching response.

  Args:
    p: The part to check.
  """
  # Function calls and responses are never invisible, even if marked as thought
  if p.function_call or p.function_response:
    return False

  # A thought signature is opaque state the model hands back for us to return
  # verbatim on the next request. It routinely arrives on a part with no other
  # content at all, so it has to be checked before the emptiness test below.
  if p.thought_signature:
    return False

  # Server-side tool calls/responses must be echoed back to the model.
  if p.tool_call or p.tool_response:
    return False

  return (p.thought and not include_thoughts) or not (
      p.text
      or p.inline_data
      or p.file_data
      or p.executable_code
      or p.code_execution_result
  )


def _contains_empty_content(
    event: Event, *, include_thoughts: bool = False
) -> bool:
  """Check if an event should be skipped due to missing or empty content.

  This can happen to the events that only changed session state.
  When both content and transcriptions are empty, the event will be considered
  as empty. The content is considered empty if none of its parts contain text,
  inline data, file data, function call, function response, server-side tool
  call, server-side tool response, executable code, or code execution result.
  Parts with only thoughts are also considered empty.

  Args:
    event: The event to check.

  Returns:
    True if the event should be skipped, False otherwise.
  """
  if event.actions and event.actions.compaction:
    return False

  return (
      not event.content
      or not event.content.role
      or not event.content.parts
      or all(
          _is_part_invisible(p, include_thoughts=include_thoughts)
          for p in event.content.parts
      )
  ) and (not event.output_transcription and not event.input_transcription)


_SINGLE_TURN_NUDGE = (
    'Important: You will not receive any user replies or clarifications.'
    ' Complete the task using only the information provided above.'
)


def _build_task_input_user_content(
    all_events: list[Event],
    isolation_scope: str,
    is_single_turn: bool = False,
    user_content: types.Content | None = None,
) -> types.Content | None:
  """Find the originating task-delegation FC and convert its args to user content.

  A task agent runs under ``isolation_scope=<fc_id>``, where ``fc_id``
  matches the function_call.id that delegated to it.  The FC itself
  lives on a parent event (typically the chat coordinator's), so it
  is filtered out of the task agent's content by the isolation_scope
  filter.  This helper rebuilds it as a user-role text content so the
  task agent's LLM sees its task as the first turn.

  When no matching FC is found (workflow-node task case — task agent
  dispatched directly by a Workflow, not via FC delegation), falls
  back to ``user_content`` (set on the InvocationContext by the
  wrapper to ``to_user_content(node_input)``).

  When ``is_single_turn`` is True, appends a second text part nudging
  the LLM that no further user replies will arrive — single-turn
  agents must complete the task from the input alone.

  Returns None if neither source yields content.
  """
  for event in all_events:
    if not event.content or not event.content.parts:
      continue
    for part in event.content.parts:
      fc = part.function_call
      if fc and fc.id == isolation_scope and fc.args:
        # Render args as JSON string — same shape an LLM would emit.
        try:
          import json as _json

          text = _json.dumps(dict(fc.args), ensure_ascii=False)
        except (TypeError, ValueError):
          text = str(fc.args)
        parts = [types.Part(text=text)]
        if is_single_turn:
          parts.append(types.Part(text=_SINGLE_TURN_NUDGE))
        return types.Content(role='user', parts=parts)

  # Fallback: workflow-node task with no originating FC.  Use the
  # node_input that the wrapper stamped onto ``ic.user_content``. A tool
  # result that resumed the task is not its input, and would sit ahead of
  # the call it answers.
  if (
      not is_single_turn
      and user_content
      and user_content.parts
      and not any(part.function_response for part in user_content.parts)
  ):
    return types.Content(role='user', parts=list(user_content.parts))
  return None


def _should_include_event_in_context(
    current_branch: str | None,
    event: Event,
    isolation_scope: str | None = None,
    *,
    node_path: str | None = None,
    include_thoughts: bool = False,
) -> bool:
  """Determines if an event should be included in the LLM context.

  This filters out events that are considered empty (e.g., no text, function
  calls, or transcriptions), do not belong to the current agent's branch, or
  are internal events like authentication or confirmation requests.

  Events are scoped via ``isolation_scope``: an event is visible to an
  agent only when their ``isolation_scope`` values match exactly. A chat
  coordinator (unscoped, ``isolation_scope=None``) sees only unscoped
  events; a task or single_turn agent (scoped under the originating
  function-call id) sees only its own scoped events.

  Args:
    current_branch: The current branch of the agent.
    event: The event to filter.
    isolation_scope: The agent's isolation_scope. None means unscoped.
    node_path: The current workflow node path, if executing as a node.

  Returns:
    True if the event should be included in the context, False otherwise.
  """
  ev_iso = getattr(event, 'isolation_scope', None)
  if ev_iso != isolation_scope:
    return False
  ev_node_info = getattr(event, 'node_info', None)
  ev_node_path = getattr(ev_node_info, 'path', None) if ev_node_info else None
  if (
      event.author == 'user'
      and not event.get_function_responses()
      and ev_node_path
      and ev_node_path != (node_path or '')
  ):
    return False
  return not (
      _contains_empty_content(event, include_thoughts=include_thoughts)
      or not _is_event_belongs_to_branch(current_branch, event)
      or _is_adk_framework_event(event)
      or is_auth_event(event)
      or _is_request_confirmation_event(event)
  )


def _copy_content_for_request(
    content: types.Content,
    *,
    strip_client_function_call_ids: bool,
) -> types.Content:
  """Returns a session-isolated copy of ``content`` for an LLM request.

  ``Content`` and every ``Part`` are shallow-copied so downstream request
  processors (nl_planning, code_execution) can mutate them without corrupting
  session events; payloads are shared by reference to avoid the deep recursion
  that the previous ``deepcopy`` paid on every request.

  Because the copy is shallow, nested fields (e.g. ``function_call.args``,
  ``inline_data.data``) are shared with the session events. Downstream
  processors must therefore only replace ``Part`` objects or set top-level
  ``Part`` fields; mutating a nested field in place would corrupt session
  history.

  Args:
    content: The (session-owned) content to copy. Not mutated.
    strip_client_function_call_ids: Whether to remove ``adk-`` prefixed function
      call/response ids (mirrors ``remove_client_function_call_id``).

  Returns:
    An isolated ``Content`` safe to attach to an ``LlmRequest``.
  """
  new_content = content.model_copy()
  parts = content.parts
  if not parts:
    return new_content

  new_parts = []
  for part in parts:
    new_part = part.model_copy()
    if strip_client_function_call_ids:
      fc = new_part.function_call
      if fc and fc.id and fc.id.startswith(AF_FUNCTION_CALL_ID_PREFIX):
        new_part.function_call = fc.model_copy(update={'id': None})
      fr = new_part.function_response
      if fr and fr.id and fr.id.startswith(AF_FUNCTION_CALL_ID_PREFIX):
        new_part.function_response = fr.model_copy(update={'id': None})
    new_parts.append(new_part)
  new_content.parts = new_parts
  return new_content


def _filter_single_turn_node_events(
    current_branch: str | None,
    events: list[Event],
    *,
    is_single_turn: bool,
    node_path: str | None,
    allow_ancestor_node_paths: bool = False,
) -> list[Event]:
  """Retains only visible branch and node-hierarchy events for a single-turn node."""
  if not is_single_turn:
    return events
  filtered = [
      e for e in events if _is_event_belongs_to_branch(current_branch, e)
  ]
  if not node_path:
    return filtered
  self_path = NodePathBuilder.from_string(node_path)
  if allow_ancestor_node_paths:
    return [
        e
        for e in filtered
        if self_path.includes_node_path(e.node_info.path)
        or self_path.is_descendant_of(
            NodePathBuilder.from_string(e.node_info.path)
        )
    ]
  return [e for e in filtered if self_path.includes_node_path(e.node_info.path)]


def _get_contents(
    current_branch: str | None,
    events: list[Event],
    agent_name: str = '',
    *,
    preserve_function_call_ids: bool = False,
    isolation_scope: str | None = None,
    node_path: str | None = None,
    is_single_turn: bool = False,
    user_content: types.Content | None = None,
    include_thoughts_from_other_agents: bool = False,
    task_input_events: list[Event] | None = None,
) -> list[types.Content]:
  """Get the contents for the LLM request.

  Applies filtering, rearrangement, and content processing to events.

  Args:
    current_branch: The current branch of the agent.
    events: Events to process.
    agent_name: The name of the agent.
    preserve_function_call_ids: Whether to preserve function call ids.
    isolation_scope: scope tag — when set, restricts events
      to those with matching ``event.isolation_scope`` (or unscoped).
    node_path: The current workflow node path, if executing as a node.
    user_content: Fallback first user turn for task agents whose
      originating delegation FC is not in session (workflow-node
      task case).
    include_thoughts_from_other_agents: Whether to include thought parts from
      other agents when presenting their messages as user context.
    task_input_events: Events searched for the originating task-delegation
      call; defaults to the live (non-rewound) ``events``. Pass the full
      session history when ``events`` is a slice of it.

  Returns:
    A list of processed contents.
  """
  accumulated_input_transcription = ''
  accumulated_output_transcription = ''

  # Filter out events that are annulled by a rewind, so the rewound history is
  # never sent to the LLM. This is the same rewind logic the context compactor
  # applies, keeping the two consistent (see google.adk.events._rewind_events).
  active_events = get_active_events(events)
  rewind_filtered_events = _filter_single_turn_node_events(
      current_branch,
      active_events,
      is_single_turn=is_single_turn,
      node_path=node_path,
      allow_ancestor_node_paths=True,
  )
  tool_call_ids = collect_function_call_ids(rewind_filtered_events)

  # Parse the events, leaving the contents and the function calls and
  # responses from the current agent.
  raw_filtered_events = [
      e
      for e in rewind_filtered_events
      if _should_include_event_in_context(
          current_branch,
          e,
          isolation_scope=isolation_scope,
          node_path=node_path,
          include_thoughts=(
              include_thoughts_from_other_agents
              and is_other_agent_reply(agent_name, e)
          ),
      )
      and not is_tool_sub_branch_event(
          current_branch, e, agent_name, tool_call_ids
      )
  ]

  has_compaction_events = any(
      e.actions and e.actions.compaction for e in raw_filtered_events
  )

  if has_compaction_events:
    events_to_process = _process_compaction_events(
        raw_filtered_events, agent_name
    )
    # Compaction may have removed a function_call whose response survives
    # (e.g. a long-running call resumed after it was compacted); restore it so
    # the call/response pairing is intact.
    events_to_process = recover_compacted_function_calls(
        events_to_process, raw_filtered_events
    )
  else:
    events_to_process = raw_filtered_events

  # Build mapping of function call IDs to their authors
  fc_author_by_id: dict[str, str] = {}
  for e in events_to_process:
    if e.content and e.content.parts:
      for part in e.content.parts:
        if part.function_call:
          function_call_id = part.function_call.id
          if function_call_id:
            fc_author_by_id[function_call_id] = e.author

  filtered_events = []
  # Presented messages are built for this request and need no second copy.
  presented_events: dict[int, Event] = {}
  # aggregate transcription events
  for i in range(len(events_to_process)):
    event = events_to_process[i]
    if not event.content:
      # Convert transcription into normal event
      if event.input_transcription and event.input_transcription.text:
        accumulated_input_transcription += event.input_transcription.text
        next_input_transcription = (
            events_to_process[i + 1].input_transcription
            if i != len(events_to_process) - 1
            else None
        )
        if next_input_transcription and next_input_transcription.text:
          continue
        event = event.model_copy(deep=True)
        event.input_transcription = None
        event.content = types.Content(
            role='user',
            parts=[types.Part(text=accumulated_input_transcription)],
        )
        accumulated_input_transcription = ''
      elif event.output_transcription and event.output_transcription.text:
        accumulated_output_transcription += event.output_transcription.text
        next_output_transcription = (
            events_to_process[i + 1].output_transcription
            if i != len(events_to_process) - 1
            else None
        )
        if next_output_transcription and next_output_transcription.text:
          continue
        event = event.model_copy(deep=True)
        event.output_transcription = None
        event.content = types.Content(
            role='model',
            parts=[types.Part(text=accumulated_output_transcription)],
        )
        accumulated_output_transcription = ''

    is_other_reply = is_other_agent_reply(agent_name, event)

    # Check if it's a FunctionResponse for another agent
    if not is_other_reply and event.content:
      for part in event.content.parts or []:
        if part.function_response:
          resp_id = part.function_response.id
          call_author = fc_author_by_id.get(resp_id) if resp_id else None
          if (
              call_author
              and call_author != agent_name
              and call_author != 'user'
          ):
            is_other_reply = True
            break

    if is_other_reply:
      if converted_event := _present_other_agent_message(
          event, include_thoughts=include_thoughts_from_other_agents
      ):
        filtered_events.append(converted_event)
        if converted_event is not event:
          presented_events[id(converted_event)] = converted_event
    else:
      filtered_events.append(event)

  # Rearrange events for proper function call/response pairing
  filtered_events = drop_orphaned_function_responses(filtered_events)
  result_events = rearrange_events_for_latest_function_response(filtered_events)
  result_events = rearrange_events_for_async_function_responses_in_history(
      result_events
  )
  result_events = drop_orphaned_function_calls(result_events)

  # Convert events to contents
  contents = []
  for event in result_events:
    if not event.content:
      continue
    if presented_events.get(id(event)) is event:
      contents.append(event.content)
    else:
      contents.append(
          _copy_content_for_request(
              event.content,
              strip_client_function_call_ids=not preserve_function_call_ids,
          )
      )

  # for scoped agents (task / single_turn), prepend a
  # synthetic user-role content built from the originating FC's args.
  # The FC lives in an UNSCOPED parent event (e.g., the coordinator's
  # task-delegation FC), which the strict isolation filter just
  # excluded — so we re-derive it directly from the full session
  # events here.  This becomes the agent's first turn: "your task is
  # X" instead of starting cold from system instruction only.
  if isolation_scope is not None:
    leading = _build_task_input_user_content(
        active_events if task_input_events is None else task_input_events,
        isolation_scope,
        is_single_turn=is_single_turn,
        user_content=user_content,
    )
    if leading is not None:
      contents.insert(0, leading)

  return contents


def _ends_with_quoted_other_agent_context(
    contents: list[types.Content],
) -> bool:
  """Whether the last content is quoted cross-agent context, not a user turn.

  `_present_other_agent_message` rewrites another agent's turn into user-role
  content that starts with `OTHER_AGENT_CONTEXT_PREAMBLE`, so a completed model
  reply can look like fresh user input to a live connection's `send_history`.
  """
  if not contents:
    return False
  last_content = contents[-1]
  if last_content.role != 'user' or not last_content.parts:
    return False
  return last_content.parts[0].text == OTHER_AGENT_CONTEXT_PREAMBLE


def passive_replay_turn_complete(
    contents: list[types.Content],
    events: list[Event],
    *,
    include_thoughts_from_other_agents: bool = False,
) -> bool | None:
  """Returns `False` when replayed history ends in a completed model turn.

  Cross-agent fencing rewrites that turn into user-role quoted context, so a
  live connection would otherwise ask the model to answer it again on reconnect
  or a chat-to-voice switch. The override applies only when the trailing
  content is exactly the quoted form of the newest active content-bearing
  event; trailing tool responses and transfer handoffs keep the connection's
  default inference, as do histories the helper cannot attribute to a single
  trailing event.
  """
  if not _ends_with_quoted_other_agent_context(contents):
    return None
  last_event = next(
      (
          event
          for event in reversed(get_active_events(events))
          if event.content is not None
      ),
      None,
  )
  if last_event is None:
    return None
  presented = _present_other_agent_message(
      last_event, include_thoughts=include_thoughts_from_other_agents
  )
  if presented is None or presented.content != contents[-1]:
    return None
  if last_event.content.role == 'model':
    return False
  return None


def _has_relayable_other_agent_content(
    event: Event, *, include_thoughts: bool = False
) -> bool:
  """Whether another agent's event contributes content after hydration and fencing."""
  if event.actions and event.actions.compaction:
    return True
  if not event.content or not event.content.parts:
    return bool(
        (
            event.output_transcription
            and event.output_transcription.text
            and event.output_transcription.text.strip()
        )
        or (
            event.input_transcription
            and event.input_transcription.text
            and event.input_transcription.text.strip()
        )
    )
  return has_relayable_other_agent_parts(
      event.content.parts, include_thoughts=include_thoughts
  )


def _get_current_turn_contents(
    current_branch: str | None,
    events: list[Event],
    agent_name: str = '',
    *,
    preserve_function_call_ids: bool = False,
    is_single_turn: bool = False,
    isolation_scope: str | None = None,
    node_path: str | None = None,
    user_content: types.Content | None = None,
    include_thoughts_from_other_agents: bool = False,
    invocation_id: str | None = None,
) -> list[types.Content]:
  """Get contents for the current turn only (no conversation history).

  When include_contents='none', we want to include:
  - The current user input
  - Tool calls and responses from the current turn
  But exclude conversation history from previous turns.

  In multi-agent scenarios, the "current turn" for an agent starts from an
  actual user or from another agent.

  Args:
    current_branch: The current branch of the agent.
    events: A list of all session events.
    agent_name: The name of the agent.
    preserve_function_call_ids: Whether to preserve function call ids.
    include_thoughts_from_other_agents: Whether to include thought parts from
      other agents when presenting their messages as user context.
    invocation_id: The current invocation id; its scoped run is never dropped
      as finished.

  Returns:
    A list of contents for the current turn only, preserving context needed
    for proper tool execution while excluding conversation history.
  """
  # Find the latest event that starts the current turn and process from there.
  # A posted-back tool result is not a turn start, and the slice must reach
  # back far enough to include the call it answers: the conversation can carry
  # on while a long-running tool is pending, so an ordinary user turn can sit
  # between the two, and anchoring there would leave the result orphaned.
  # Rewound events are dropped first, as in `_get_contents`, so a rewound user
  # message can never become the anchor or supply the task input.
  active_events = get_active_events(events)
  turn_events = active_events
  if isolation_scope is not None:
    # Earlier finished runs of a reused scope are not part of this turn. The
    # current invocation's run is kept even if it looks finished, so a retry
    # still sees its own tool calls.
    finished_runs = find_finished_scope_runs(active_events)
    turn_events = [
        event
        for event in active_events
        if event.isolation_scope != isolation_scope
        or event.invocation_id == invocation_id
        or (event.isolation_scope, event.invocation_id) not in finished_runs
    ]
  scoped_events = _filter_single_turn_node_events(
      current_branch,
      turn_events,
      is_single_turn=is_single_turn,
      node_path=node_path,
  )

  turn_start: int | None = None
  unmatched_response_ids: set[str] = set()
  tool_call_ids = collect_function_call_ids(scoped_events)
  for i in range(len(scoped_events) - 1, -1, -1):
    event = scoped_events[i]
    unmatched_response_ids -= {
        function_call.id
        for function_call in event.get_function_calls()
        if function_call.id
    }
    is_submitted_result = _is_submitted_tool_result(event)
    if is_submitted_result:
      unmatched_response_ids.update(
          function_response.id
          for function_response in event.get_function_responses()
          if function_response.id and function_response.id in tool_call_ids
      )
    is_other_reply = is_other_agent_reply(agent_name, event)
    if (
        not unmatched_response_ids
        and _should_include_event_in_context(
            current_branch,
            event,
            isolation_scope=isolation_scope,
            node_path=node_path,
            include_thoughts=(
                include_thoughts_from_other_agents and is_other_reply
            ),
        )
        and (event.author == 'user' or is_other_reply)
        and not _is_direct_transfer(event)
        and not is_submitted_result
        and not is_tool_sub_branch_event(
            current_branch, event, agent_name, tool_call_ids
        )
    ):
      if not is_other_reply or _has_relayable_other_agent_content(
          event, include_thoughts=include_thoughts_from_other_agents
      ):
        turn_start = i
        break

  # A single-turn agent shares its caller's scope and gets its input as an
  # in-scope event; the caller's delegating call is not its task.
  task_input_events = [] if is_single_turn else turn_events
  if turn_start is None:
    if isolation_scope is None:
      return []
    # A scoped task's input lives outside its scope (the delegating call or
    # `user_content`), so its first turn has no in-scope anchor. Everything in
    # this run's scope belongs to that turn; `_get_contents` prepends the task
    # input.
    turn_start = 0
  elif (
      user_content
      and scoped_events[turn_start].author == 'user'
      and (start_content := scoped_events[turn_start].content)
      and start_content.parts == user_content.parts
  ):
    # A reply that resumes a paused task is also the invocation's
    # `user_content`; falling back to it would send the reply twice.
    user_content = None
  return _get_contents(
      current_branch,
      scoped_events[turn_start:],
      agent_name,
      preserve_function_call_ids=preserve_function_call_ids,
      isolation_scope=isolation_scope,
      node_path=node_path,
      is_single_turn=is_single_turn,
      user_content=user_content,
      include_thoughts_from_other_agents=include_thoughts_from_other_agents,
      task_input_events=task_input_events,
  )


def _is_event_belongs_to_branch(
    invocation_branch: str | None, event: Event
) -> bool:
  """Check if an event belongs to the current branch.

  This is for event context segregation between agents. E.g. agent A shouldn't
  see output of agent B.
  """
  event_branch = event.branch
  if not invocation_branch or not event_branch:
    return True
  return _BranchPath.is_same_or_below(invocation_branch, event_branch)


def is_tool_sub_branch_event(
    current_branch: str | None,
    event: Event,
    agent_name: str,
    tool_call_ids: set[str],
) -> bool:
  """Whether ``event`` is a tool's message published below the agent's branch.

  A tool that runs a node through ``tool_context.run_node`` on its own branch
  (generator FunctionTool, NodeTool, single-turn AgentTool) publishes its
  intermediate events on the sub-branch ``<tool>@<function_call_id>``. Those
  are user-facing progress, not model context: the model only gets the tool's
  FunctionResponse.

  Only events strictly below ``current_branch`` qualify. An agent that itself
  runs on a tool branch (e.g. an LlmAgent inside a NodeTool-wrapped Workflow
  inherits ``<tool>@<function_call_id>``) must keep seeing its own history.

  Every segment below ``current_branch`` is checked, not only the leaf: a
  Workflow run by a NodeTool that fans out publishes on
  ``<tool>@<function_call_id>.<node>@<run_id>``.
  """
  return _BranchPath.has_tool_segment_below(
      event.branch, current_branch, agent_name, tool_call_ids
  )


# TODO: remove once callers of the old private name have moved to the new one.
_is_tool_sub_branch_event = is_tool_sub_branch_event


def _is_function_call_event(event: Event, function_name: str) -> bool:
  """Checks if an event is a function call/response for a given function name."""
  if not event.content or not event.content.parts:
    return False
  for part in event.content.parts:
    if part.function_call and part.function_call.name == function_name:
      return True
    if part.function_response and part.function_response.name == function_name:
      return True
  return False


def is_auth_event(event: Event) -> bool:
  """Checks if the event is an authentication event."""
  return _is_function_call_event(event, REQUEST_EUC_FUNCTION_CALL_NAME)


def _is_request_confirmation_event(event: Event) -> bool:
  """Checks if the event is a request confirmation event."""
  return _is_function_call_event(event, REQUEST_CONFIRMATION_FUNCTION_CALL_NAME)


def _is_adk_framework_event(event: Event) -> bool:
  """Checks if the event is an ADK framework event."""
  return _is_function_call_event(event, 'adk_framework')


def _is_submitted_tool_result(event: Event) -> bool:
  """Whether the event is a tool result the caller posted back.

  A long-running tool is finished by calling the runner again with the result
  as the new message, which is stored as a user-authored ``function_response``
  event. It answers a call the model made earlier, so it continues the turn
  rather than starting one. Anchoring on it would cut the history above the
  matching ``function_call``, and the response left with nothing to pair with
  is then pruned as an orphan, so the request would carry no contents at all.
  """
  return event.author == 'user' and bool(event.get_function_responses())


def _is_direct_transfer(event: Event) -> bool:
  """Whether the event is a direct ``transfer_to_agent`` event.

  When ``include_contents='none'`` and control is handed to a sub-agent via
  ``transfer_to_agent``, the trailing transfer events (the function call and
  its response) must not be treated as the start of the current turn.
  Otherwise the sub-agent's turn would anchor on the parent's transfer event
  and drop the latest user input. Skipping these events lets the turn anchor
  on the real user input (or a non-transfer model request) instead, while the
  transfer events are still included as context.
  """
  return bool(
      event.actions.transfer_to_agent
      or (
          event.content
          and event.content.parts
          and any(
              p.function_call and p.function_call.name == 'transfer_to_agent'
              for p in event.content.parts
          )
      )
  )


def _is_live_model_media_event_with_inline_data(event: Event) -> bool:
  """Check if the event is a live/bidi media event (audio, video, image) with inline data.

  There are two possible cases and we only care about the second case:
  content=Content(
    parts=[
      Part(
        file_data=FileData(
          file_uri='artifact://multi_agent/user/cccf0b8b-4a30-449a-890e-e8b8deb661a1/_adk_live/adk_live_audio_storage_input_audio_1756092402277.pcm#1',
          mime_type='audio/pcm'
        )
      ),
    ],
    role='user'
  )
  content=Content(
    parts=[
      Part(
        inline_data=Blob(
          data=b'\x01\x00\x00...',
          mime_type='audio/pcm;rate=24000'
        )
      ),
    ],
    role='model'
  ) grounding_metadata=None partial=None turn_complete=None finish_reason=None
  error_code=None error_message=None...
  """
  if not event.content or not event.content.parts:
    return False
  for part in event.content.parts:
    if part.inline_data and part.inline_data.mime_type:
      mime = part.inline_data.mime_type.lower()
      if (
          mime.startswith('audio/')
          or mime.startswith('video/')
          or mime.startswith('image/')
      ):
        return True
  return False


def _add_model_input_context_to_user_content(
    invocation_context: InvocationContext,
    llm_request: LlmRequest,
    model_input_context: list[types.Content],
) -> None:
  """Insert transient model input context before the invocation user content."""
  if not model_input_context:
    return

  insert_index = 0
  user_content = invocation_context.user_content
  if user_content:
    for i in range(len(llm_request.contents) - 1, -1, -1):
      if llm_request.contents[i] == user_content:
        insert_index = i
        break

  llm_request.contents[insert_index:insert_index] = model_input_context


async def add_instructions_to_user_content(
    invocation_context: InvocationContext,
    llm_request: LlmRequest,
    instruction_contents: list[types.Content],
) -> None:
  """Insert instruction-related contents at proper position in conversation.

  This function inserts instruction-related contents (passed as parameter) at
  the
  proper position in the conversation flow, specifically before the last
  continuous
  batch of user content to maintain conversation context.

  Args:
    invocation_context: The invocation context
    llm_request: The LLM request to modify
    instruction_contents: List of instruction-related contents to insert
  """
  if not instruction_contents:
    return
  llm_request._insert_transient_user_content(  # pylint: disable=protected-access
      instruction_contents
  )


# Temporary backward-compatibility aliases; remove once callers migrate.
_add_instructions_to_user_content = add_instructions_to_user_content
_is_auth_event = is_auth_event


__all__ = [
    '_ContentLlmRequestProcessor',
    '_SINGLE_TURN_NUDGE',
    '_add_instructions_to_user_content',
    '_add_model_input_context_to_user_content',
    '_build_task_input_user_content',
    '_contains_empty_content',
    '_copy_content_for_request',
    '_get_contents',
    '_get_current_turn_contents',
    '_id_pairing_model_types',
    '_is_adk_framework_event',
    '_is_auth_event',
    '_is_direct_transfer',
    '_is_event_belongs_to_branch',
    '_is_function_call_event',
    '_is_live_model_media_event_with_inline_data',
    '_is_part_invisible',
    '_is_request_confirmation_event',
    '_is_submitted_tool_result',
    '_should_include_event_in_context',
    'add_instructions_to_user_content',
    'is_auth_event',
    'request_processor',
]
