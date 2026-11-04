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

"""NodeRunner — per-node executor class.

Converts BaseNode.run() (async generator) into an awaitable that returns
the child Context with output, route, and interrupt_ids set. Used
internally by orchestrators (Workflow, SingleLlmAgentReactNode, etc.).

User-facing ctx.run_node() wraps this and returns just ctx.output.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any
from typing import TYPE_CHECKING

from ..events import _rewind_events
from ..events._branch_path import _BranchPath
from ..events._node_path_builder import NodePathBuilder
from ..telemetry import node_tracing
from ._errors import DynamicNodeFailError
from .utils._retry_utils import _delegates_item_retry

if TYPE_CHECKING:
  from ..agents.context import Context
  from ..events.event import Event
  from ._base_node import BaseNode


logger = logging.getLogger("google_adk." + __name__)


def _has_non_output_content(event: Event) -> bool:
  if event.content is not None or event.error_code or event.error_message:
    return True
  if event.actions:
    if (
        event.actions.state_delta
        or event.actions.artifact_delta
        or event.actions.route is not None
    ):
      return True
  return False


def _explicit_output_claimer(ctx: Context) -> Context | None:
  """Returns the outermost node that took ``ctx``'s output as its own.

  ``_output_for_ancestors`` is non-empty when the parent claimed this node's
  output, so the chain is walked while it is set. Only a claim made through
  ``ctx.run_node(..., use_as_output=True)`` counts as a publication target: a
  Workflow also schedules its terminal nodes with ``use_as_output`` so their
  result becomes the workflow's result, but that is graph data flow and must
  not move a fan-out lane's event off its sub-branch. Trunk static links are
  walked through (a claimed nested workflow still reaches its caller), whereas
  a fan-out link inside a Workflow stops the walk so the lane stays isolated.

  Returns None when no node in the chain claimed the output explicitly.
  """
  from ._workflow import Workflow

  claimer: Context | None = None
  while ctx._output_for_ancestors and ctx._parent_ctx is not None:
    parent = ctx._parent_ctx
    if isinstance(parent._node, Workflow):
      if (ctx._invocation_context.branch or None) != (
          parent._invocation_context.branch or None
      ):
        break
      ctx = parent
    else:
      ctx = parent
      claimer = ctx
  return claimer


class NodeRunner:
  """Per-node executor. Drives BaseNode.run(), enriches events.

  Creates child Context, iterates node.run(), enqueues events to
  ic.event_queue, writes output/route/interrupt_ids to ctx, and
  returns the child Context.
  """

  def __init__(
      self,
      *,
      node: BaseNode,
      parent_ctx: Context,
      run_id: str | None = None,
      # Output delegation (use_as_output)
      use_as_output: bool = False,
      # Resume state from a previous run
      prior_output: Any = None,
      prior_interrupt_ids: set[str] | None = None,
      use_sub_branch: bool = False,
      override_branch: str | None = None,
      override_isolation_scope: str | None = None,
  ) -> None:
    """Initialize a NodeRunner.

    Args:
      node: The BaseNode to execute.
      parent_ctx: The parent node's Context.
      run_id: Unique ID for this run. Should be a sequential counter string
        ("1", "2", …) unique per node path. Falls back to "1" if not provided.
      use_as_output: If True, this node's output also represents the parent
        node's output.
      prior_output: Output from a previous run, carried forward on resume when
        the node had both output and interrupts.
      prior_interrupt_ids: Unresolved interrupt IDs (set) from a previous run,
        carried forward on resume.
      use_sub_branch: Whether the node should use a sub-branch.
      override_branch: Optional branch to use instead of parent's branch.
    """
    # Core
    self._node = node
    self._parent_ctx = parent_ctx

    self._run_id = str(run_id) if run_id else "1"
    self._use_sub_branch = use_sub_branch
    self._override_branch = override_branch
    self._override_isolation_scope = override_isolation_scope

    # Output delegation
    self._use_as_output = use_as_output

    # Resume state
    self._prior_output = prior_output
    self._prior_interrupt_ids = prior_interrupt_ids

    # Whether the current attempt has put an event of its own in the session.
    self._emitted_in_attempt = False
    # Whether the current attempt stopped on a child that is still waiting.
    self._interrupted_in_attempt = False

  @property
  def run_id(self) -> str:
    """The run ID assigned to this node run."""
    return self._run_id

  async def run(
      self,
      node_input: Any = None,
      *,
      resume_inputs: dict[str, Any] | None = None,
  ) -> Context:
    """Drive node.run(), enqueue events, return child Context.

    The caller reads ctx.output, ctx.route, and ctx.interrupt_ids
    for the node's results.
    """
    attempt_count = 1
    while True:
      ctx = self._create_child_context(
          resume_inputs, attempt_count=attempt_count
      )
      self._emitted_in_attempt = False
      self._interrupted_in_attempt = False
      # A retry after a dynamic child failure rewinds to this point, so it
      # replays only the children this attempt completed.
      counters_at_start = self._snapshot_dynamic_children(ctx)
      logger.debug("node %s started.", ctx.node_path)
      try:
        # Start the span within try-except block to record exceptions on the span
        async with node_tracing.start_as_current_node_span(
            self._parent_ctx, self._node, ctx
        ) as telemetry_context:
          ctx._telemetry_context = telemetry_context
          await self._execute_node(ctx, node_input)
          # A Workflow reports a failing child by setting an error on its own
          # context rather than by raising. That error is not retried here:
          # static children retry in place under their own or the inherited
          # retry_config, so retrying the workflow on top would multiply their
          # attempts.
          await self._flush_output_and_deltas(ctx)
          await self._record_completion_without_result(ctx)
          logger.debug("node %s end.", ctx.node_path)
          return ctx
      except asyncio.CancelledError:
        logger.debug("node %s cancelled via signal.", ctx.node_path)
        raise
      except Exception as e:
        if isinstance(e, DynamicNodeFailError):
          if not await self._attempt_retry(e.error, attempt_count):
            ctx._error = e.error
            ctx._error_node_path = e.error_node_path
            logger.debug("node %s end.", ctx.node_path)
            return ctx
          self._reset_dynamic_children_for_retry(ctx, counters_at_start)
        else:
          from ..events.event import Event

          logger.exception("Node execution failed with exception")
          # Prefer the API's own canonical status (e.g. "PERMISSION_DENIED") over
          # the Python class name so structured error codes reach clients. The
          # isinstance guard matters: aiohttp's `.status`, for one, is an int
          # while Event.error_code is Optional[str].
          status = getattr(e, "status", None)
          error_event = Event(
              error_code=status
              if isinstance(status, str)
              else type(e).__name__,
              error_message=str(e),
          )
          await self._enqueue_event(error_event, ctx)

          if not await self._attempt_retry(e, attempt_count):
            ctx._error = e
            ctx._error_node_path = ctx.node_path
            logger.debug("node %s end.", ctx.node_path)
            return ctx
      logger.warning(
          "Node %s failed and is being retried locally. Note: retry count is"
          " not persisted across resuming.",
          self._node.name,
      )
      attempt_count += 1
      await self._wait_for_enqueued_events(ctx)

  async def _wait_for_enqueued_events(self, ctx: Context) -> None:
    """Waits until every event enqueued so far has been appended to the session.

    A retried node rebuilds its state from session events. Sibling tasks that
    finished around the failure may still have their final events sitting in
    the runner's event queue: the task blocks in ``_enqueue_event`` until the
    main loop appends the event, and a task cancelled there leaves its queued
    event to be appended later. A rescan that reads ``ic.session.events``
    before those appends complete misses the siblings' outputs and the retry
    re-executes work that already happened.

    A barrier item ``(None, processed)`` is acknowledged by
    ``_consume_event_queue`` without calling plugins or yielding an event,
    after everything queued ahead of it has been processed.
    """
    event_queue = ctx._invocation_context._event_queue
    if event_queue is None:
      return
    processed = asyncio.Event()
    await event_queue.put((None, processed))
    await processed.wait()

  def _snapshot_dynamic_children(
      self, ctx: Context
  ) -> dict[str, dict[str, int]] | None:
    """Copies dynamic child run counters under ctx as an attempt starts."""
    if self._node.retry_config is None or _delegates_item_retry(self._node):
      return None
    from ._dynamic_node_scheduler import DynamicNodeScheduler

    scheduler = ctx._workflow_scheduler
    if isinstance(scheduler, DynamicNodeScheduler):
      return scheduler._state.snapshot_counters(ctx.node_path)
    return None

  def _reset_dynamic_children_for_retry(
      self,
      ctx: Context,
      snapshot: dict[str, dict[str, int]] | None,
  ) -> None:
    """Rewinds dynamic child run counters under ctx before retrying the node."""
    from ._dynamic_node_scheduler import DynamicNodeScheduler

    scheduler = ctx._workflow_scheduler
    if isinstance(scheduler, DynamicNodeScheduler) and snapshot is not None:
      scheduler._state.reset_for_retry(ctx.node_path, snapshot)

  def _indexed_invocation_events(self, ctx: Context) -> list[Event] | None:
    """Returns the live events of ctx's invocation from the scheduler's index.

    Returns None when no replaying scheduler has indexed the session yet, so
    the caller scans the session itself and nothing new starts indexing it.
    """
    from ._dynamic_node_scheduler import DynamicNodeScheduler

    invocation_id = ctx._invocation_context.invocation_id
    scheduler = self._parent_ctx._workflow_scheduler
    if not invocation_id or not isinstance(scheduler, DynamicNodeScheduler):
      return None
    return scheduler._replay_manager.indexed_invocation_events(ctx)

  async def _attempt_retry(self, e: Exception, attempt_count: int) -> bool:
    """Checks if node should retry and sleeps if so."""
    # A parallel worker's item node applies retry_config per item; retrying the
    # outer worker would rerun completed items and reset failed items' budgets.
    if _delegates_item_retry(self._node):
      return False

    retry_config = self._node.retry_config
    if not retry_config or not retry_config.should_retry(e, attempt_count):
      return False

    delay = retry_config.get_retry_delay(attempt_count)
    await asyncio.sleep(delay)
    return True

  def _create_child_context(
      self,
      resume_inputs: dict[str, Any] | None,
      attempt_count: int = 1,
  ) -> Context:
    """Create a child Context for the node, inheriting from parent.

    If prior_output or prior_interrupt_ids were provided at
    construction (resume scenario), pre-populates ctx with state
    from the previous run.
    """
    from ..agents.context import Context

    ic = self._parent_ctx._invocation_context
    base_branch = (
        self._override_branch
        if self._override_branch is not None
        else ic.branch
    )

    if self._use_sub_branch:
      branch = _BranchPath.create_sub_branch(
          base_branch, name=self._node.name, run_id=self._run_id
      )
      ic = ic.model_copy(update={"branch": branch})
    elif self._override_branch is not None:
      ic = ic.model_copy(update={"branch": self._override_branch})
    else:
      ic = ic.model_copy()

    ctx = Context(
        ic,
        parent_ctx=self._parent_ctx,
        node=self._node,
        run_id=self._run_id,
        resume_inputs=resume_inputs,
        use_as_output=self._use_as_output,
        attempt_count=attempt_count,
    )

    if ic.session and ic.session.events:
      node_path = ctx.node_path
      node_path_builder = NodePathBuilder.from_string(node_path)

      def _has_node_event(events: list[Event]) -> bool:
        for ev in events:
          if ic.invocation_id and ev.invocation_id != ic.invocation_id:
            continue
          if ev.node_info is not None and ev.node_info.path:
            ev_path = NodePathBuilder.from_string(ev.node_info.path)
            if ev_path == node_path_builder or ev_path.is_descendant_of(
                node_path_builder
            ):
              return True
        return False

      live_events = self._indexed_invocation_events(ctx)
      if live_events is None:
        # Nothing has indexed the session, so scan it here. Rewinds only drop
        # events, so no raw match means no live match either.
        live_events = (
            _rewind_events.get_active_events(ic.session.events)
            if self._prior_interrupt_ids or _has_node_event(ic.session.events)
            else []
        )

      if self._prior_interrupt_ids or _has_node_event(live_events):
        from .utils._rehydration_utils import _reconstruct_node_states

        states = _reconstruct_node_states(
            events=live_events,
            base_path=node_path,
            invocation_id=ic.invocation_id,
        )
        if node_path in states:
          rehydrated = dict(states[node_path].resolved_responses)
          if ctx._resume_inputs:
            rehydrated.update(ctx._resume_inputs)
          ctx._resume_inputs = rehydrated
          logger.debug(
              "node %s rehydrated resume_inputs: %s",
              node_path,
              ctx._resume_inputs,
          )

    # override the inherited isolation_scope when explicitly set.
    if self._override_isolation_scope is not None:
      ctx.isolation_scope = self._override_isolation_scope

    # Carry forward state from a previous run (resume scenario).
    if self._prior_output is not None:
      ctx._output_value = self._prior_output
      ctx._output_emitted = True
    if self._prior_interrupt_ids:
      ctx._interrupt_ids.update(self._prior_interrupt_ids)

    return ctx

  async def _execute_node(
      self,
      ctx: Context,
      node_input: Any,
  ) -> None:
    """Iterate node.run(), enqueue events, write results to ctx."""
    from ._errors import NodeInterruptedError

    try:
      timeout = self._node.timeout
      if timeout is not None:
        await self._run_node_loop_with_timeout(ctx, node_input, timeout)
      else:
        await self._run_node_loop(ctx, node_input)
    except NodeInterruptedError as exc:
      # A dynamic child interrupted via ctx.run_node().
      # Tool calls have their own Context, so copy their interrupt IDs too.
      ctx._interrupt_ids.update(exc.interrupt_ids)
      self._interrupted_in_attempt = True
      return
    # A use_as_output child's output stands in when the node set none.
    if (
        ctx.output is None
        and ctx._delegated_output is not None
        and not ctx._interrupt_ids
    ):
      ctx.output = self._node._validate_output_data(ctx._delegated_output)

  async def _run_node_loop(self, ctx: Context, node_input: Any) -> None:
    """Iterate node.run(), track events in context, and enqueue them."""
    from ..utils.context_utils import Aclosing

    logger.debug("node %s execute loop start.", ctx.node_path)
    async with Aclosing(self._node.run(ctx=ctx, node_input=node_input)) as agen:
      async for event in agen:
        # Enqueue before checking abort: the event is work the node already
        # did (a function response whose tool ran, say), so dropping it would
        # lose a result the caller must still see.
        self._track_event_in_context(event, ctx)
        await self._enqueue_event(event, ctx)
        # Tests wrap Context around invocation-context stubs that lack
        # is_aborted or return a truthy Mock; neither means aborted.
        if getattr(ctx._invocation_context, "is_aborted", False) is True:
          break

    logger.debug("node %s execute loop end.", ctx.node_path)

  async def _run_node_loop_with_timeout(
      self, ctx: Context, node_input: Any, timeout: float
  ) -> None:
    try:
      await asyncio.wait_for(
          self._run_node_loop(ctx, node_input), timeout=timeout
      )
    except asyncio.TimeoutError as e:
      from ._errors import NodeTimeoutError

      raise NodeTimeoutError(node_name=self._node.name, timeout=timeout) from e

  def _track_event_in_context(self, event: Event, ctx: Context) -> None:
    """Write yielded event results to ctx (source of truth)."""
    if event.output is not None:
      ctx.output = event.output
    elif event.node_info and event.node_info.message_as_output:
      ctx.output = event.content
    if event.long_running_tool_ids is not None:
      ctx._interrupt_ids.update(event.long_running_tool_ids)
    if event.actions and self._is_native_event(event):
      if event.actions.route is not None:
        ctx.route = event.actions.route
        ctx._route_emitted = True
      if event.actions.transfer_to_agent is not None:
        ctx.actions.transfer_to_agent = event.actions.transfer_to_agent

    ctx.telemetry_context.add_event(event)

    # Validate state_delta if schema is present
    if (
        event.actions
        and event.actions.state_delta
        and ctx.state._schema is not None
    ):
      from ..sessions.state import _validate_state_entry

      for key, value in event.actions.state_delta.items():
        _validate_state_entry(ctx.state._schema, key, value)

  async def _enqueue_event(self, event: Event, ctx: Context) -> None:
    """Enrich and enqueue event to the session.

    Suppresses output if output is delegated via use_as_output (since the child
    already emitted it), but preserves other event details. Pending deltas stay
    in ctx for _flush_output_and_deltas.
    """
    if event.output is not None and ctx._output_delegated:
      if not _has_non_output_content(event):
        return
      # Rehydration reads an error code without an output as a failed node.
      if event.error_code is None:
        event = event.model_copy(update={"output": None})

    self._enrich_event(event, ctx)
    if not event.partial:
      self._flush_deltas(event, ctx)
    await ctx._invocation_context._enqueue_event(event)
    self._emitted_in_attempt = True

    if event.output is not None:
      ctx._output_emitted = True
    if event.node_info.message_as_output:
      ctx._output_delegated = True

  async def _flush_output_and_deltas(self, ctx: Context) -> None:
    """Emit deferred output and/or unflushed state/artifact deltas."""
    from ..events.event import Event

    state_delta = ctx.actions.state_delta
    artifact_delta = ctx.actions.artifact_delta
    has_deferred_output = (
        ctx._output_value is not None
        and not ctx._output_emitted
        and not ctx._output_delegated
    )
    has_unflushed_route = (
        ctx._route_value is not None and not ctx._route_emitted
    )
    has_deltas = bool(state_delta or artifact_delta)

    if not has_deferred_output and not has_deltas and not has_unflushed_route:
      return

    # Build the event — output + route + deltas, or a subset.
    event = Event(
        output=ctx._output_value if has_deferred_output else None,
        route=ctx._route_value if has_unflushed_route else None,
    )
    self._flush_deltas(event, ctx)

    self._enrich_event(event, ctx)
    await ctx._invocation_context._enqueue_event(event)
    self._emitted_in_attempt = True
    if has_deferred_output:
      ctx._output_emitted = True
    if has_unflushed_route:
      ctx._route_emitted = True

  async def _record_completion_without_result(self, ctx: Context) -> None:
    """Emit a completion marker for a run that finished leaving no trace.

    A run that emitted no event and has no output, route or transfer leaves
    nothing in the session that shows it ran, so resume would run it (and its
    side effects) again. The marker lets the scan replay it instead.
    """
    from ..agents.base_agent import BaseAgent
    from ..events.event import Event
    from ._workflow import Workflow

    if (
        self._emitted_in_attempt
        or self._interrupted_in_attempt
        # A nested workflow always reruns and replays its own children.
        or isinstance(self._node, Workflow)
        or ctx.error is not None
        or ctx.interrupt_ids
        or ctx.output is not None
        or ctx._output_delegated
        or ctx.route is not None
        or ctx.actions.transfer_to_agent is not None
        # A waiting agent (task or chat mode) or rerun_on_resume node reruns on
        # resume to take new input, so its run must not be recorded as ended.
        or (
            self._node.wait_for_output
            and (
                self._node.rerun_on_resume or isinstance(self._node, BaseAgent)
            )
        )
        # Tests wrap Context around invocation-context stubs that lack
        # is_aborted or return a truthy Mock; neither means aborted.
        or getattr(ctx._invocation_context, "is_aborted", False) is True
    ):
      return

    event = Event()
    event.node_info.completed = True
    self._enrich_event(event, ctx)
    await ctx._invocation_context._enqueue_event(event)

  def _flush_deltas(self, event: Event, ctx: Context) -> None:
    """Move pending state/artifact deltas from ctx onto the event."""
    from ..events.event_actions import EventActions

    state_delta = ctx.actions.state_delta
    artifact_delta = ctx.actions.artifact_delta
    if not state_delta and not artifact_delta:
      return

    if not event.actions:
      event.actions = EventActions()
    if state_delta:
      event.actions.state_delta.update(state_delta)
      state_delta.clear()
    if artifact_delta:
      event.actions.artifact_delta.update(artifact_delta)
      artifact_delta.clear()

  def _is_native_event(self, event: Event) -> bool:
    """Whether this node produced the event itself rather than relaying it.

    A structured agent run as a node (e.g. a SequentialAgent or ParallelAgent)
    re-yields its sub-agents' events, still authored by those sub-agents. The
    sub-agents already acted on what such an event carries, so its route,
    transfer and branch apply to them, not to this node. Read the author before
    ``_enrich_event`` overwrites it.
    """
    return not event.author or event.author == self._node.name

  def _enrich_event(self, event: Event, ctx: Context) -> None:
    """Set author, node_info, invocation_id on the event."""
    is_native_event = self._is_native_event(event)
    event.author = ctx.event_author or self._node.name
    event.invocation_id = ctx._invocation_context.invocation_id
    event.node_info.path = ctx.node_path
    if event.branch is None:
      event.branch = ctx._invocation_context.branch
    else:
      if event.branch == "":
        event.branch = None
      # An event the node emits on another branch moves the node there. A
      # relayed event stays on its sub-agent's branch: following it would put
      # the node's later events and its successors on whichever sub-branch
      # spoke last, hiding the other branches from them.
      if is_native_event:
        ctx._invocation_context.branch = event.branch
    if event.output is not None:
      event.node_info.output_for = [ctx.node_path] + ctx._output_for_ancestors
      # An explicitly claimed output is the claimer's output: publish it on
      # the claimer's branch so later work under the claimer sees the answer,
      # while the child's tool traffic stays on its sub-branch. Leave
      # function_response events (such as a task agent's terminal finish_task
      # response) on the child's branch paired with their call.
      if ctx._output_for_ancestors and not event.get_function_responses():
        claimer = _explicit_output_claimer(ctx)
        if claimer is not None:
          event.branch = claimer._invocation_context.branch
    # stamp the scope tag.
    if event.isolation_scope is None and ctx.isolation_scope is not None:
      event.isolation_scope = ctx.isolation_scope
