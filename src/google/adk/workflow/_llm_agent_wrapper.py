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

"""Utility functions for running LlmAgent as a workflow node."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from collections.abc import Mapping
from contextlib import aclosing
from typing import Any
from typing import cast
from typing import TYPE_CHECKING

from google.genai import types
from pydantic import ValidationError

from ..agents.context import Context
from ..agents.llm.task._finish_task_tool import FINISH_TASK_TOOL_NAME as _FINISH_TASK_FC_NAME
from ..agents.llm.task._finish_task_tool import is_finish_task_terminal_fr
from ..events._internal_metadata import add_unstored_event
from ..events._internal_metadata import remove_unstored_event
from ..events._interrupts import extract_event_interrupt_ids
from ..events._interrupts import index_open_interrupts
from ..events._node_path_builder import join_node_path
from ..events._node_path_builder import NodePathBuilder
from ..events._rewind_events import get_active_events
from ..events.event import Event
from ..utils._agent_mode import AgentMode
from ..utils._agent_mode import DELEGATED_TASK_MODES
from ..utils._function_call_names import REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
from ..utils._schema_utils import validate_schema
from ..utils.content_utils import to_user_content
from ._errors import DynamicNodeFailError
from ._errors import WorkflowConfigurationError
from ._errors import WorkflowInvariantError

if TYPE_CHECKING:
  from ..agents.llm_agent import LlmAgent
  from ..agents.llm_agent import ToolUnion
  from ..sessions.session import Session


def _extract_finish_task_fc(event: Event) -> types.FunctionCall | None:
  """Returns the finish_task FC in this event, or None.

  A partial event is skipped: its arguments may still be arriving, and
  promoting them would make a fragment decide the task's output.
  """
  if event.partial:
    return None
  for fc in event.get_function_calls():
    if fc.name == _FINISH_TASK_FC_NAME:
      return fc
  return None


def _extract_task_delegation_fcs(
    event: Event, tools_dict: Mapping[str, ToolUnion]
) -> list[types.FunctionCall]:
  """Return task-delegation FCs from this event.

  A task-delegation FC is one whose tool is a ``_TaskAgentTool`` instance.

  A partial event yields nothing, the way ``process_llm_agent_output``
  already treats one. Its arguments may still be arriving, and the Runner
  never appends a fragment to the session, so dispatching from one would run
  the specialist on truncated arguments and leave the delegation out of the
  history the coordinator replays.
  """
  if event.partial:
    return []

  from ..tools.agent_tool import _TaskAgentTool

  return [
      fc
      for fc in event.get_function_calls()
      if fc.id
      and fc.name is not None
      and isinstance(tools_dict.get(fc.name), _TaskAgentTool)
  ]


def _event_has_eager_tool_calls(
    event: Event, tools_dict: Mapping[str, ToolUnion]
) -> bool:
  """True if this event has FCs that produce FR events in the current step.

  Task-delegation tools (``_TaskAgentTool``) and other deferred / long-running
  tools do not emit an FR from ``handle_function_calls_async``; the chat
  wrapper synthesizes task FRs itself. Regular tools (including long-running or
  deferred tools that return a value) do emit FRs in the same LLM step, after
  the model FC event. The wrapper must drain those FR events before closing the
  generator, or they are lost and the session history becomes unbalanced for
  Gemini.

  Args:
    event: The event containing function calls.
    tools_dict: Map of tool names to Tool objects.

  Returns:
    True if the event has eager tool calls.
  """
  from ..tools.agent_tool import _TaskAgentTool  # pylint: disable=g-import-not-at-top

  for fc in event.get_function_calls():
    if not fc.name:
      continue
    tool = tools_dict.get(fc.name)
    if tool is None or isinstance(tool, _TaskAgentTool):
      continue
    return True
  return False


async def _drain_pending_tool_response_events(
    run_iter: AsyncGenerator[Event, None],
) -> AsyncGenerator[Event, None]:
  """Yield remaining non-model events from the current LLM step.

  After a mixed model turn (regular tools + task delegation), the LLM flow
  still has pending function-response events. Closing the generator before
  reading them drops regular-tool FRs.

  Stops after the first event that carries function responses, or before the
  next model-role event (which would start another LLM round without
  synthesized task FRs).

  Args:
    run_iter: The generator to drain events from.

  Yields:
    Events from the current LLM step.
  """
  async for pending_event in run_iter:
    if (
        pending_event.content is not None
        and pending_event.content.role == 'model'
    ):
      # Tool confirmation events have role 'model' but they are part of the
      # current step (asking for confirmation before executing the tool).
      # We must yield them and continue draining the actual FR.
      is_confirmation = any(
          fc.name == REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
          for fc in pending_event.get_function_calls()
      )
      if is_confirmation:
        yield pending_event
        continue

      # Next LLM round already started; abandon it by stopping iteration.
      # Closing the outer generator cancels further work.
      return
    yield pending_event
    if pending_event.get_function_responses():
      return


def _find_unresolved_task_delegations(
    session: Session,
    owner: str,
    tools_dict: Mapping[str, ToolUnion],
    isolation_scope: str | None = None,
) -> list[types.FunctionCall]:
  """Walk session events; find task FCs from ``owner`` without matching FRs.

  Sequential dispatch means at most one
  unresolved task delegation at a time, but we return a list so the
  caller can iterate uniformly.

  ``isolation_scope`` decides whether the ``owner`` name alone identifies
  the caller:

  * A chat coordinator is a singleton whose conversation persists across
    user turns, and each turn produces a fresh ``wf:<user_event_id>`` scope.
    Pass ``None`` so a FC from a prior turn is still found; author +
    tool-name filtering is sufficient.
  * A task-mode agent can be instantiated several times in one session
    (one per delegating FC, or per ``ParallelWorker`` item) under the same
    name. Its scope is the delegating ``fc.id``, stable across resumes, so
    pass it to keep one instance from adopting a sibling's unresolved FC.
    Only the FC side is scoped; a resolving FR counts wherever it lives.
  """
  from ..tools.agent_tool import _TaskAgentTool

  # Fast path: only calls to a _TaskAgentTool are collected below, so an agent
  # with no task tool cannot have an unresolved delegation; skip the history
  # walk.
  if not any(isinstance(tool, _TaskAgentTool) for tool in tools_dict.values()):
    return []

  fc_by_id: dict[str, types.FunctionCall] = {}
  fr_ids: set[str] = set()
  for event in get_active_events(session.events):
    if event.author != owner and event.author != 'user':
      continue
    if not event.content or not event.content.parts:
      continue
    fc_in_scope = (
        isolation_scope is None or event.isolation_scope == isolation_scope
    )
    for part in event.content.parts:
      fc = part.function_call
      tool_name = fc.name if fc is not None else None
      if (
          fc_in_scope
          and fc
          and fc.id
          and tool_name is not None
          and isinstance(tools_dict.get(tool_name), _TaskAgentTool)
      ):
        fc_by_id[fc.id] = fc
      fr = part.function_response
      if fr and fr.id:
        fr_ids.add(fr.id)
  return [fc for fc_id, fc in fc_by_id.items() if fc_id not in fr_ids]


def _agent_tools(agent: LlmAgent) -> list[ToolUnion]:
  """Returns ``agent.tools``, tolerating agents that do not define it."""
  tools: list[ToolUnion] = getattr(agent, 'tools', None) or []
  return tools


def _find_finish_task_tool(agent: LlmAgent) -> ToolUnion | None:
  """Return the FinishTaskTool instance attached to a task-mode agent."""
  for tool in _agent_tools(agent):
    if getattr(tool, 'name', None) == _FINISH_TASK_FC_NAME:
      return tool
  return None


def _safe_canonical_tools_dict(agent: LlmAgent) -> dict[str, ToolUnion]:
  """Build a name→tool map from ``agent.tools``.

  Used by the chat wrapper to identify task-delegation FCs by tool
  name without resolving the agent's full canonical-tools pipeline.
  """
  out: dict[str, ToolUnion] = {}
  for tool in _agent_tools(agent):
    name = getattr(tool, 'name', None)
    if isinstance(name, str) and name:
      out[name] = tool
  return out


async def _dispatch_task_fc(
    parent_agent: LlmAgent, fc: types.FunctionCall, ctx: Context
) -> Any:
  """Dispatch a task-delegation FC via ``ctx.run_node`` and return the output.

  ``run_id=fc.id`` makes the child run idempotent across resumes (same
  FC always maps to the same scheduler-tracked child run).  Each task
  runs in a stable sub-branch so resumable LLM flow logic sees only the
  task's own function calls.  ``isolation_scope`` remains keyed by the
  FC id to keep task history scoped independently of branch ancestry.
  """
  # Both call sites select FCs that already carry a name and an id, so an
  # unnamed or id-less FC arriving here means that filtering was bypassed.
  if fc.name is None or fc.id is None:
    raise WorkflowInvariantError(
        'Task delegation calls require both a name and an ID.'
    )
  target_agent = parent_agent.root_agent.find_agent(fc.name)
  if target_agent is None:
    raise WorkflowConfigurationError(
        f'Task target agent {fc.name!r} not found.'
    )
  from .utils._workflow_graph_utils import build_node

  wrapped_target = build_node(target_agent)
  cast(Any, wrapped_target).parent_agent = target_agent.parent_agent
  try:
    return await ctx.run_node(
        wrapped_target,
        node_input=fc.args,
        run_id=fc.id,
        use_sub_branch=True,
        override_isolation_scope=fc.id,
        raise_on_wait=True,
    )
  except (DynamicNodeFailError, ValidationError) as e:
    # With replay enabled, input_schema validation runs in the scheduler before
    # NodeRunner and raises ValidationError directly.
    err: Exception = e.error if isinstance(e, DynamicNodeFailError) else e
    # A miswired agent tree is not the task's answer; let it fail the run.
    if isinstance(err, (WorkflowConfigurationError, WorkflowInvariantError)):
      raise
    # The client closed a live session, so no input will ever resume the
    # parent's run_live; answering would leave it waiting forever.
    live_queue = ctx.get_invocation_context().live_request_queue
    if live_queue is not None and live_queue.closed:
      raise
    # The task left an interrupt open, which would pause the caller after the
    # answer; let the failure end the run instead.
    if await _has_open_task_interrupt(ctx, fc.id, target_agent.name):
      raise
  # Answer the call with the error, so the parent's model can react to it.
  # Raising would leave the call unanswered in the session, and every later
  # turn would dispatch it again before reaching the model.
  return {'error': f'{type(err).__name__}: {err}', 'is_error': True}


async def _has_open_task_interrupt(
    ctx: Context, fc_id: str, target_name: str
) -> bool:
  """Returns whether the task run for ``fc_id`` left an interrupt open.

  Reads the session rather than the failed context, which misses interrupts of
  nested tasks, of sibling tool calls and of earlier retry attempts.
  """
  ic = ctx.get_invocation_context()
  if ic._event_queue is not None:
    # Wait until the task's queued events have been appended to the session.
    processed = asyncio.Event()
    await ic._event_queue.put((None, processed))
    await processed.wait()
  events = get_active_events(ctx.session.events)
  open_ids = index_open_interrupts(events).keys()
  task_path = join_node_path(ctx.node_path, target_name, fc_id)
  for event in events:
    if event.invocation_id != ctx.invocation_id:
      continue
    path = event.node_info.path or ''
    if (
        event.isolation_scope == fc_id
        or path == task_path
        or path.startswith(f'{task_path}/')
    ) and extract_event_interrupt_ids(event) & open_ids:
      return True
  return False


def _synthesize_task_fr_event(fc: types.FunctionCall, output: Any) -> Event:
  """Build the synthesized FR event for a completed task delegation.

  No isolation_scope is set on the event itself — ``NodeRunner._enrich_event``
  stamps it from the parent's ``ctx.isolation_scope`` (which is the
  coordinator's scope or None for a root chat coordinator).  This keeps
  the FR visible to the parent and invisible to other task scopes.
  """
  if isinstance(output, dict):
    response = output
  else:
    response = {'output': output}
  fr_part = types.Part(
      function_response=types.FunctionResponse(
          id=fc.id,
          name=fc.name,
          response=response,
      )
  )
  return Event(
      author='user',
      content=types.Content(role='user', parts=[fr_part]),
  )


def _effective_llm_agent_mode(agent: LlmAgent) -> str:
  """Returns the effective mode for an LlmAgent run as a workflow node."""
  if agent.mode is not None:
    return agent.mode
  if agent.parent_agent is not None or bool(agent.sub_agents):
    return AgentMode.CHAT.value
  return AgentMode.SINGLE_TURN.value


def prepare_llm_agent_context(agent: LlmAgent, ctx: Context) -> Context:
  """Prepares the context for running LlmAgent as a node."""
  if _effective_llm_agent_mode(agent) != AgentMode.SINGLE_TURN:
    return ctx

  ic = ctx.get_invocation_context()
  ic._event_queue = ctx._invocation_context._event_queue
  agent_ctx = Context(
      invocation_context=ic,
      run_id=ctx.run_id,
      resume_inputs=ctx.resume_inputs,
  )

  # Share the parent's `session` object (don't copy it): a mid-invocation
  # write such as compaction must be visible to later nodes, or the DB
  # service rejects their write as stale.
  return agent_ctx


def _find_resume_input_insert_index(
    events: list[Event],
    *,
    node_path: str,
    invocation_id: str,
    isolation_scope: str | None,
    branch: str | None,
) -> int | None:
  """Returns where to restore a resumed single-turn node's input, or None."""
  self_path = NodePathBuilder.from_string(node_path)
  expected_scope = isolation_scope or None
  expected_branch = branch or None
  first_event: Event | None = None
  for event in get_active_events(events):
    ev_path_str = event.node_info.path if event.node_info is not None else None
    if not ev_path_str:
      continue
    ev_path = NodePathBuilder.from_string(ev_path_str)
    if ev_path != self_path and not ev_path.is_descendant_of(self_path):
      continue
    if (
        event.author == 'user'
        and ev_path == self_path
        and event.content is not None
        and event.content.role == 'user'
        and not event.get_function_responses()
        and (event.isolation_scope or None) == expected_scope
        and (event.branch or None) == expected_branch
        and (
            not invocation_id
            or not event.invocation_id
            or event.invocation_id == invocation_id
        )
    ):
      return None
    if invocation_id and event.invocation_id != invocation_id:
      continue
    if first_event is None:
      first_event = event
  if first_event is None:
    return None
  for idx, event in enumerate(events):
    if event is first_event:
      return idx
  return None


def prepare_llm_agent_input(
    agent: LlmAgent, ctx: Context, node_input: object
) -> Event | None:
  """Prepares the input for running LlmAgent as a node.

  For ``single_turn`` mode, append a user-role event with the input
  directly to session.events (legacy behavior). When resuming with
  ``resume_inputs``, insert it before this node run's first active event so it
  does not shadow trailing user function responses, and skip insertion if no
  prior node event exists or an input event for the node is already present.

  For ``task`` mode, the input is the parent's task-delegation FC
  args.  Those are NOT appended here — the content-builder
  transforms the originating FC event into a leading user-role
  content at LLM-request time, so it appears as the first turn in
  the task agent's view.  When no originating FC exists (task agent
  dispatched directly as a Workflow node), the wrapper instead
  overrides ``ic.user_content`` so the content-builder can fall back
  to that as the first user turn.

  For workflow nodes running in a sub-branch, stamp the input event with that
  branch. A private node input should not look like the shared root user turn.
  """
  if (
      node_input is None
      or _effective_llm_agent_mode(agent) != AgentMode.SINGLE_TURN
  ):
    return None
  node_path = ctx.node_path or None
  isolation_scope = ctx.isolation_scope or None
  branch = ctx._invocation_context.branch
  insert_index: int | None = None
  if ctx.resume_inputs:
    if node_path is None:
      return None
    insert_index = _find_resume_input_insert_index(
        ctx.session.events,
        node_path=node_path,
        invocation_id=ctx.invocation_id,
        isolation_scope=isolation_scope,
        branch=branch,
    )
    if insert_index is None:
      return None
  agent_input = to_user_content(node_input)
  user_event = Event(author='user', message=agent_input)
  if user_event.content is not None:
    user_event.content.role = 'user'
  if node_path is not None:
    user_event.node_info.path = node_path
  if isolation_scope is not None:
    user_event.isolation_scope = isolation_scope
  if branch:
    user_event.branch = branch
  if insert_index is not None:
    # Align with the node's first event so compaction sorting preserves order.
    user_event.timestamp = ctx.session.events[insert_index].timestamp
  # The input is only for this node's LLM request. It is never appended
  # through the session service, so it must not change the session's storage
  # version either.
  add_unstored_event(ctx.session, user_event, insert_index)
  return user_event


def process_llm_agent_output(
    agent: LlmAgent, ctx: Context, event: Event
) -> None:
  """Processes the output of LlmAgent run as a node."""
  # A node with a pending interrupt (for example, a long-running tool whose
  # initial response let the model speak before pausing) is not finished yet;
  # its interim message must not be promoted to the node's output.
  if (
      ctx.interrupt_ids
      or event.get_function_calls()
      or event.long_running_tool_ids
      or event.partial
      or not event.content
      or event.content.role != 'model'
  ):
    return

  output = None
  text = (
      ''.join(p.text for p in event.content.parts if p.text and not p.thought)
      if event.content.parts
      else ''
  )
  if not agent.output_schema and not text:
    # A model event with no non-thought text carries no final answer unless it
    # delivers a media payload (inline_data / file_data). Skipping empty-parts,
    # thought-only, and code-execution-only events avoids setting an empty
    # output first and failing the real answer or polluting output_key.
    if not any(
        not part.thought
        and (part.inline_data is not None or part.file_data is not None)
        for part in event.content.parts or ()
    ):
      return
  if agent.output_schema:
    if text.strip():
      output = validate_schema(agent.output_schema, text)
    else:
      output = None
  else:
    output = text

  if agent.output_key and output is not None:
    ctx.actions.state_delta[agent.output_key] = output

  event.output = output
  if not agent.output_schema:
    # Copy node_info rather than mutating in place: base_llm_flow reuses a
    # single model_response_event via shallow model_copy across streaming
    # chunks, so in-place mutation poisons later partial chunks with
    # message_as_output=True and event.output=None.
    event.node_info = event.node_info.model_copy(
        update={'message_as_output': True}
    )


async def run_llm_agent_as_node(
    agent: LlmAgent,
    *,
    ctx: Context,
    node_input: Any,
) -> AsyncGenerator[Any, None]:
  """Runs an LlmAgent as a workflow node."""
  # As a node in a workflow, agent is by default single_turn. Resolve the
  # effective mode without mutating the shared `agent` instance in place.
  mode = _effective_llm_agent_mode(agent)

  if mode not in (AgentMode.TASK, AgentMode.SINGLE_TURN, AgentMode.CHAT):
    raise WorkflowConfigurationError(
        f'LlmAgent as node only supports task, single_turn, and chat mode,'
        f" but agent '{agent.name}' has mode='{mode}'."
    )

  effective_agent = (
      agent.model_copy(update={'mode': mode}) if agent.mode is None else agent
  )

  agent_ctx = prepare_llm_agent_context(effective_agent, ctx)
  injected_input_event = prepare_llm_agent_input(
      effective_agent, agent_ctx, node_input
  )

  ic = agent_ctx.get_invocation_context()
  update: dict[str, object] = {'agent': effective_agent}
  # Populate ``user_content`` for ``task`` and ``single_turn`` nodes when
  # ``node_input`` is provided (``_contents`` only falls back to it for
  # ``task`` workflow nodes, since ``prepare_llm_agent_input`` seeds
  # ``single_turn`` events). Clear inherited ``user_content`` for scoped
  # ``single_turn`` nodes with ``node_input=None``.
  if mode in DELEGATED_TASK_MODES and node_input is not None:
    update['user_content'] = to_user_content(node_input)
  elif mode == AgentMode.SINGLE_TURN and ic.isolation_scope is not None:
    update['user_content'] = None
  ic = ic.model_copy(update=update)

  from ..live.live_request_queue import LiveRequestQueue

  # A single_turn LlmAgent in a live session runs in non-live mode
  # and only consumes the node_input (ignoring the live request queue).
  is_live = (
      isinstance(getattr(ic, 'live_request_queue', None), LiveRequestQueue)
      and mode != AgentMode.SINGLE_TURN
  )

  if mode == AgentMode.SINGLE_TURN:
    # is_live is always False here (single_turn forces non-live).
    try:
      async with aclosing(effective_agent.run_async(ic)) as run_iter:
        async for event in run_iter:
          process_llm_agent_output(effective_agent, ctx, event)
          yield event
      # A single_turn agent runs its transfer target inline, so the target's
      # reply is already this node's output. Clear the transfer so the
      # scheduler does not run the target again as a separate hop.
      ctx.actions.transfer_to_agent = None
    finally:
      if injected_input_event is not None:
        remove_unstored_event(agent_ctx.session, injected_input_event)
    return

  # Chat and Task modes share the outer task-delegation dispatch loop.
  #
  # One agent invocation may contain multiple LLM rounds chained by task
  # delegations:
  #   1. Pre-LLM scan: replay any unresolved task FCs from prior turns.
  #      Their dispatched sub-agents may complete or raise
  #      NodeInterruptedError (still WAITING).
  #   2. Run agent.run_async: if the LLM emits a fresh task FC, dispatch
  #      it and synthesize the FR event.
  #   3. Re-enter agent.run_async with the FR now in session so the LLM
  #      can emit another task FC, a regular tool call, finish_task (in
  #      task mode), or natural text.
  #
  # In task mode, we additionally sniff the finish_task FC and wait for
  # FinishTaskTool's terminal FR before promoting the FC's args as the
  # task output and exiting.
  is_task_mode = mode == AgentMode.TASK
  finish_tool = (
      _find_finish_task_tool(effective_agent) if is_task_mode else None
  )
  tools_dict = _safe_canonical_tools_dict(effective_agent)

  # Step 1 (only on the very first iteration of this invocation):
  # pre-LLM scan for unresolved task FCs from prior runs. A task instance
  # scans only its own scope: the same task agent may be live several times
  # under one name, and each must resume only its own delegations.
  pending = _find_unresolved_task_delegations(
      ctx.session,
      owner=effective_agent.name,
      tools_dict=tools_dict,
      isolation_scope=ctx.isolation_scope if is_task_mode else None,
  )
  for fc in pending:
    output = await _dispatch_task_fc(effective_agent, fc, ctx)
    yield _synthesize_task_fr_event(fc, output)

  # Step 2: run effective_agent.run_async; on every fresh task FC,
  # dispatch and re-enter with the synthesized FR in session.
  while True:
    had_task_fc = False
    transferred = False
    pending_fc_args: dict[str, Any] | None = None
    finished = False
    run_method = (
        effective_agent.run_live(ic)
        if is_live
        else effective_agent.run_async(ic)
    )
    async with aclosing(run_method) as run_iter:
      async for event in run_iter:
        if finished:
          # A sibling tool's pause request would strand the finished result.
          if event.get_function_calls():
            return
          # Closing the run early would skip the agent's after callbacks.
          yield event
          continue
        task_fcs = _extract_task_delegation_fcs(event, tools_dict)
        if is_task_mode:
          finish_fc = _extract_finish_task_fc(event)
          # A turn that also delegates is handled as a delegation below, with
          # finish_task's response drained as an error. Finishing here would
          # drop the delegation and leave its call unanswered.
          if finish_fc is not None and not task_fcs:
            # Remember the latest FC's args; wait for FinishTaskTool's FR
            # before terminating. If validation fails, the FR will NOT be
            # the success message — the LLM sees the error and retries.
            pending_fc_args = dict(finish_fc.args or {})
            yield event
            continue

          if pending_fc_args is not None and is_finish_task_terminal_fr(event):
            wrapper_key = getattr(finish_tool, '_wrapper_key', None)
            if wrapper_key and wrapper_key in pending_fc_args:
              event.output = pending_fc_args[wrapper_key]
            else:
              event.output = pending_fc_args
            output_key = getattr(effective_agent, 'output_key', None)
            if output_key and event.output is not None:
              ctx.actions.state_delta[output_key] = event.output
            yield event
            # A live session does not end on its own, and a transfer in the
            # same turn runs at the parent; close the run here for both.
            if is_live or event.actions.transfer_to_agent:
              return
            finished = True
            continue

        yield event
        if task_fcs:
          # Mixed turns (regular tool FC + task FC) still have pending
          # regular-tool FR events in this generator. Drain them before
          # breaking, otherwise aclosing drops them and the session is
          # left with unbalanced FC/FR history that Gemini rejects.
          if _event_has_eager_tool_calls(event, tools_dict):
            async with aclosing(
                _drain_pending_tool_response_events(run_iter)
            ) as drain_iter:
              async for pending_event in drain_iter:
                for fr in pending_event.get_function_responses():
                  if fr.name == _FINISH_TASK_FC_NAME:
                    fr.response = {
                        'error': (
                            'finish_task was ignored because a task'
                            ' delegation was sent in the same turn. Call'
                            ' finish_task by itself once the delegated'
                            ' result is available.'
                        )
                    }
                    # The rejected finish_task does not end the turn.
                    pending_event.actions.skip_summarization = None
                yield pending_event

          for fc in task_fcs:
            output = await _dispatch_task_fc(effective_agent, fc, ctx)
            yield _synthesize_task_fr_event(fc, output)
          had_task_fc = True
          break  # close this run_iter; outer loop re-enters
        if event.actions.transfer_to_agent:
          from ..agents.llm_agent import LlmAgent

          if (
              isinstance(effective_agent, LlmAgent)
              and ctx._invocation_context.is_resumable
          ):
            ctx._invocation_context.set_agent_state(
                effective_agent.name, end_of_agent=True
            )
            yield effective_agent._create_agent_state_event(
                ctx._invocation_context
            )
          transferred = True
          break
    if not had_task_fc or transferred:
      # LLM finished without delegating (or transferred away);
      # nothing more for this wrapper to do.
      return
    # Otherwise: loop back to re-enter agent.run_async so the LLM
    # sees the synthesized FR(s) and can emit follow-up actions.
