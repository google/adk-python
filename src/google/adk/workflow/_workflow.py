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

"""New Workflow implementation — BaseNode with graph orchestration.

Combines user-facing graph definition with the execution engine.
Workflow(BaseNode) with _run_impl() as the orchestration loop.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from collections.abc import Iterator
from collections.abc import Mapping
from dataclasses import dataclass
from dataclasses import field
import logging
from typing import Any
from typing import TYPE_CHECKING

from pydantic import Field
from pydantic import PrivateAttr
from typing_extensions import override

from ..events._branch_path import _BranchPath
from ..events._node_path_builder import join_node_path
from ._base_node import BaseNode
from ._base_node import START
from ._dynamic_node_scheduler import DynamicNodeRun
from ._dynamic_node_scheduler import DynamicNodeScheduler
from ._dynamic_node_scheduler import DynamicNodeState
from ._errors import WorkflowConfigurationError
from ._errors import WorkflowInvariantError
from ._graph import EdgeItem
from ._graph import Graph
from ._node_state import NodeState
from ._node_status import NodeStatus
from ._retry_config import RetryConfig
from ._trigger import Trigger
from .utils._rehydration_utils import ChildScanState
from .utils._replay_interceptor import check_interception
from .utils._retry_utils import _has_own_retry_config
from .utils._retry_utils import _with_retry_config

if TYPE_CHECKING:
  from ..agents.base_agent import BaseAgent
  from ..agents.context import Context
  from ..agents.invocation_context import InvocationContext
  from ..events.event import Event

logger = logging.getLogger("google_adk." + __name__)


def get_common_branch_prefix(branches: list[str]) -> str:
  """Find the common prefix of dot-separated branch strings."""
  if not branches:
    return ""
  paths = [_BranchPath.from_string(b) for b in branches]
  return str(_BranchPath.common_prefix(paths))


# ---------------------------------------------------------------------------
# Loop state (mutable, not persisted)
# ---------------------------------------------------------------------------


@dataclass(kw_only=True)
class _LoopState(DynamicNodeState):
  """Mutable, in-memory state for one Workflow execution.

  Extends ``DynamicNodeState`` (which provides runs, run_counters,
  interrupt_ids, and replay_manager) with graph-specific fields for
  static node indexing and trigger scheduling.

  Scoped to a single _run_impl invocation. Not persisted — node runs are
  reconstructed from session events on resume and discarded when _run_impl
  returns.
  """

  static_runs: dict[str, DynamicNodeRun] = field(default_factory=dict)
  """Latest run in ``runs`` for each scheduled static graph node name."""

  start_input: Any = None
  """Workflow entry input passed across ``START`` edges."""

  error_shut_down: bool = False
  """Flag indicating that the workflow is shutting down due to an error."""

  checkpoint_pending: bool = False
  """Whether static node statuses changed since the last checkpoint.

  Set when a node starts or completes for real (not a replayed fast-forward)
  or reaches WAITING or FAILED. `_run_loop` flushes it once per scheduler
  tick, after `_schedule_ready_nodes`, and after each error-drain pass.
  """

  checkpointed_running_replayed: frozenset[str] = field(
      default_factory=frozenset
  )
  """Replayed nodes recorded as RUNNING in the last emitted checkpoint."""

  join_arrivals: dict[str, set[str]] = field(default_factory=dict)
  """Predecessor arrivals that each wait-for-all node has not consumed yet.

  Keyed by the wait-for-all node's name. Cleared when that node fires, so in
  a loop it waits for every predecessor's next run instead of counting runs
  left over from an earlier iteration. The exception, for a node on a cycle,
  is a predecessor the node cannot reach by following edges, such as a setup
  step before the loop: the loop does not run it again, so its arrival stays
  recorded.
  """

  descendants: dict[str, frozenset[str]] = field(default_factory=dict)
  """Nodes reachable from each node, memoized by ``Workflow._descendants``."""

  pending_tasks: dict[str, asyncio.Task[Context]] = field(default_factory=dict)
  """Running static node tasks."""

  abort_task: asyncio.Task[Any] | None = None
  """Task awaiting ctx._invocation_context._abort_signal.wait() to wake the loop early."""

  replayed_nodes: set[str] = field(default_factory=set)
  """Names of nodes whose in-flight run is a replayed history fast-forward.

  A node is added when it is scheduled as a no-op replay and removed when
  that run completes, so completion handling can tell a genuine execution
  from a fast-forward when deciding whether to mark a checkpoint as pending.
  """

  trigger_buffer: dict[str, list[Trigger]] = field(default_factory=dict)
  """Queued triggers waiting to be dispatched, keyed by target node name.

  Producers:
  - _seed_start_triggers: initial triggers for START successors
  - _buffer_downstream_triggers: when a node completes, triggers
    its downstream successors
  - _process_resume: seeds triggers for PENDING nodes on resume

  Consumer:
  - _schedule_ready_nodes: pops triggers, creates NodeRunners,
    moves nodes to RUNNING
  """


# ---------------------------------------------------------------------------
# Workflow
# ---------------------------------------------------------------------------


def _collect_own_retry_node_names(graph: Graph) -> frozenset[str]:
  """Returns names of static nodes in ``graph`` with their own retry policy."""
  return frozenset(
      node.name
      for node in graph.nodes
      if node.name != START.name and _has_own_retry_config(node)
  )


class Workflow(BaseNode):
  """A graph-based workflow node.

  _run_impl() IS the graph orchestration loop:
  - SETUP: build graph, seed triggers
  - LOOP: schedule ready nodes via NodeRunner, handle completions
  - FINALIZE: collect terminal outputs
  """

  if TYPE_CHECKING:
    parent_agent: BaseAgent | None = Field(
        default=None, init=False, exclude=True, repr=False
    )
  else:
    parent_agent: Any = Field(
        default=None, init=False, exclude=True, repr=False
    )
  """The parent agent of this workflow when attached via ``sub_agents``."""

  rerun_on_resume: bool = Field(default=True)

  retry_config: RetryConfig | None = Field(default=None, frozen=True)
  """Frozen; use ``Workflow(...)`` or ``node(workflow, retry_config=...)``."""

  edges: list[EdgeItem] = Field(
      description="Edges to build the workflow graph.",
      default_factory=list,
  )

  max_concurrency: int | None = None
  """Maximum parallel graph-scheduled nodes. None or <= 0 means unlimited.

  Only applies to nodes triggered by graph edges. Dynamic nodes
  (via ctx.run_node()) are excluded — they are awaited inline by
  their parent and throttling them would cause deadlock.
  """

  graph: Graph | None = Field(
      description="The compiled workflow graph.",
      default=None,
  )
  """Compiled from ``edges`` in ``model_post_init``, or validated there when
  passed in directly.

  Optional only because a Workflow may be constructed with neither edges nor
  a graph, in which case ``_run_impl`` returns immediately. Helpers reached
  from the orchestration loop should call ``_require_graph()`` rather than
  read this field.

  With ``retry_config`` set, the graph holds copies of the static children
  that inherit it (agents are cloned), and the nodes passed in ``edges`` are
  left unchanged. Children take the policy when the workflow is built or
  copied (as with ``node(workflow, retry_config=...)``); ``retry_config`` is
  frozen on ``Workflow``, so assigning it after construction raises
  ``pydantic.ValidationError``. A graph passed in through ``graph=`` or
  ``model_copy(update={"graph": ...})`` is taken as declared: a
  ``retry_config`` already set on one of its children counts as that child's
  own, even one inherited from the workflow the graph came from. Build such a
  graph from ``edges`` rather than taking it from a workflow with
  ``retry_config``.
  """

  _own_retry_node_names: frozenset[str] = PrivateAttr(default_factory=frozenset)
  """Names of static graph children that declared their own ``retry_config``.

  Collected when the children first inherit a policy.
  """

  _graph_retry_config: RetryConfig | None = PrivateAttr(default=None)
  """The ``retry_config`` that the static graph children inherited, if any."""

  # --- Construction ---

  def model_post_init(self, context: Any) -> None:
    super().model_post_init(context)
    if self.graph is not None:
      # A graph passed in directly gets the same checks, and validating it is
      # also what computes the terminal nodes the output is read from.
      self.graph.validate_graph()
    elif self.edges:
      self.graph = self._build_graph()
    self._inherit_retry_config()
    self._validate_state_schema()

  @override
  def model_copy(
      self, *, update: Mapping[str, Any] | None = None, deep: bool = False
  ) -> Workflow:
    """Copies the workflow, propagating an updated ``retry_config`` or graph.

    When ``update`` sets ``retry_config``, static graph children without
    their own ``retry_config`` inherit the new policy, or lose the inherited
    one when it is ``None``. When ``update`` replaces ``graph``, it is
    validated as in ``model_post_init`` and its children inherit the copy's
    ``retry_config``; a ``retry_config`` already set on one of them counts as
    that child's own.

    Args:
      update: Values for fields of the copy, replacing the workflow's. If
        ``None``, no field values are replaced.
      deep: Whether to make a deep copy.

    Returns:
      The copy of the workflow.
    """
    copied = super().model_copy(update=update, deep=deep)
    if not update:
      return copied
    if "graph" in update:
      # model_copy skips model_post_init, so this mirrors its order: validate
      # the new graph, reset and inherit retry_config, then check state_schema.
      if copied.graph is not None:
        copied.graph.validate_graph()
      # A replaced graph holds only the policies its children declared.
      copied._graph_retry_config = None
    if "graph" in update or "retry_config" in update:
      copied._inherit_retry_config()
    if "graph" in update:
      copied._validate_state_schema()
    return copied

  def clone(self, update: Mapping[str, Any] | None = None) -> Workflow:
    """Creates a copy of this workflow, cloning its static child nodes."""
    if update is not None and "parent_agent" in update:
      raise ValueError(
          "Cannot update `parent_agent` field in clone. Parent agent is set"
          " only when the parent agent is instantiated with the sub-agents."
      )
    allowed_fields = set(self.__class__.model_fields)
    if update is not None:
      invalid_fields = set(update) - allowed_fields
      if invalid_fields:
        raise ValueError(
            f"Cannot update nonexistent fields in {self.__class__.__name__}:"
            f" {invalid_fields}"
        )

    cloned = self.model_copy(update=update)
    if self.graph is not None and (update is None or "graph" not in update):
      node_map: dict[int, BaseNode] = {}

      def _clone_node(node: BaseNode) -> BaseNode:
        node_id = id(node)
        resolved = node_map.get(node_id)
        if resolved is None:
          if node.name == START.name:
            resolved = node
          elif hasattr(node, "clone"):
            resolved = node.clone()  # type: ignore[attr-defined]
          else:
            resolved = node.model_copy()
          node_map[node_id] = resolved
        return resolved

      cloned_edges = [
          edge.model_copy(
              update={
                  "from_node": _clone_node(edge.from_node),
                  "to_node": _clone_node(edge.to_node),
              }
          )
          for edge in self.graph.edges
      ]
      cloned.graph = self.graph.model_copy(
          update={
              "edges": cloned_edges,
              "nodes": [_clone_node(node) for node in self.graph.nodes],
          }
      )
    cloned.parent_agent = None
    return cloned

  @property
  def root_agent(self) -> BaseAgent | Workflow:
    """Gets the root agent (or root workflow) of this workflow."""
    curr: BaseAgent | Workflow = self
    while curr.parent_agent is not None:
      curr = curr.parent_agent
    return curr

  def find_agent(self, name: str) -> BaseAgent | Workflow | None:
    """Finds the agent or workflow with ``name`` in this workflow subtree."""
    return self._find_agent_visited(name, set())

  def find_sub_agent(self, name: str) -> BaseAgent | Workflow | None:
    """Finds the agent or workflow with ``name`` in static graph children."""
    visited: set[int] = {id(self)}
    for child in self._iter_static_children():
      found = self._search_child_node(child, name, visited)
      if found is not None:
        return found
    return None

  def _find_agent_visited(
      self, name: str, visited: set[int]
  ) -> BaseAgent | Workflow | None:
    if id(self) in visited:
      return None
    visited.add(id(self))
    if self.name == name:
      return self
    for child in self._iter_static_children():
      found = self._search_child_node(child, name, visited)
      if found is not None:
        return found
    return None

  @staticmethod
  def _search_child_node(
      child: BaseNode, name: str, visited: set[int]
  ) -> BaseAgent | Workflow | None:
    if id(child) in visited:
      return None
    if isinstance(child, Workflow):
      return child._find_agent_visited(name, visited)
    find_fn = getattr(child, "find_agent", None)
    if callable(find_fn):
      visited.add(id(child))
      return find_fn(name)  # type: ignore[no-any-return]
    return None

  async def run_async(
      self,
      parent_context: InvocationContext,
  ) -> AsyncGenerator[Event, None]:
    """Runs this workflow under an ``InvocationContext`` (sub-agent bridge)."""
    from contextlib import aclosing

    from ..agents.context import Context
    from ._node_runner import NodeRunner

    local_queue: asyncio.Queue[tuple[object, asyncio.Event | None]] = (
        asyncio.Queue()
    )
    ic = parent_context.model_copy()
    ic._event_queue = local_queue  # pylint: disable=protected-access
    ctx = Context(ic)
    done_sentinel = object()
    runner_error: BaseException | None = None

    async def _drive() -> None:
      nonlocal runner_error
      try:
        node_runner = NodeRunner(node=self, parent_ctx=ctx)
        child_ctx = await node_runner.run(node_input=ic.user_content)
        if child_ctx.error is not None:
          runner_error = child_ctx.error
      except BaseException as exc:  # pylint: disable=broad-except
        runner_error = exc
      finally:
        await local_queue.put((done_sentinel, None))

    task = asyncio.create_task(_drive())
    try:
      while True:
        item, processed_signal = await local_queue.get()
        if item is done_sentinel:
          break
        if item is None and isinstance(processed_signal, asyncio.Event):
          processed_signal.set()
          continue
        if isinstance(processed_signal, asyncio.Event):
          processed_signal.set()
        yield item  # type: ignore[misc]
    finally:
      if not task.done():
        task.cancel()
      async with aclosing(self._await_cancelled(task)):
        pass
    if runner_error is not None:
      raise runner_error

  @staticmethod
  async def _await_cancelled(
      task: asyncio.Task[None],
  ) -> AsyncGenerator[None, None]:
    try:
      await task
    except asyncio.CancelledError:
      pass
    return
    yield

  def _inherit_retry_config(self) -> None:
    """Applies ``retry_config`` to static children without their own.

    Reads the children's policies only when they inherit a new one, so a
    workflow without ``retry_config`` never reads them.
    """
    if self.graph is None or self.retry_config == self._graph_retry_config:
      return
    if self._graph_retry_config is None:
      # Nothing is inherited yet, so every child policy is the child's own.
      self._own_retry_node_names = _collect_own_retry_node_names(self.graph)
    self.graph = self._graph_with_retry_config(self.graph, self.retry_config)
    self._graph_retry_config = self.retry_config

  def _graph_with_retry_config(
      self, graph: Graph, retry_config: RetryConfig | None
  ) -> Graph:
    """Returns a copy of ``graph`` with ``retry_config`` applied to children."""
    node_map: dict[int, BaseNode] = {}

    def _resolve_node(node: BaseNode) -> BaseNode:
      node_id = id(node)
      resolved = node_map.get(node_id)
      if resolved is None:
        if node.name == START.name or node.name in self._own_retry_node_names:
          resolved = node
        else:
          resolved = _with_retry_config(node, retry_config)
        node_map[node_id] = resolved
      return resolved

    new_edges = [
        edge.model_copy(
            update={
                "from_node": _resolve_node(edge.from_node),
                "to_node": _resolve_node(edge.to_node),
            }
        )
        for edge in graph.edges
    ]
    # model_copy keeps every other field and private attribute, such as the
    # terminal node names from validate_graph. It skips model_post_init, which
    # derives nodes from edges, so the copied nodes are passed explicitly.
    return graph.model_copy(
        update={
            "edges": new_edges,
            "nodes": [_resolve_node(node) for node in graph.nodes],
        }
    )

  def _build_graph(self) -> Graph:
    """Convert edge definitions to a validated Graph."""
    graph = Graph.from_edge_items(self.edges)
    graph.validate_graph()
    return graph

  def _validate_state_schema(self) -> None:
    """Raises when FunctionNode params don't match state_schema fields."""
    if not self.state_schema or not self.graph:
      return

    from ..sessions.state import StateSchemaError
    from ._function_node import FunctionNode

    schema_fields = set(self.state_schema.model_fields.keys())

    for graph_node in self.graph.nodes:
      if not isinstance(graph_node, FunctionNode):
        continue

      for param_name in graph_node._sig.parameters:
        if param_name in ("ctx", "node_input", "self"):
          continue

        if param_name not in schema_fields:
          raise StateSchemaError(
              f"FunctionNode {graph_node.name!r} parameter "
              f"{param_name!r} is not declared in state_schema "
              f"{self.state_schema.__name__!r}. Declared fields: "
              f"{sorted(schema_fields)}"
          )

  def _require_graph(self) -> Graph:
    """Returns the compiled graph the orchestration loop runs against."""
    if self.graph is None:
      raise WorkflowInvariantError(
          f"Workflow {self.name}: graph is not compiled. The orchestration"
          " loop must not be entered without a compiled graph."
      )
    return self.graph

  @override
  def _iter_static_children(self) -> Iterator[BaseNode]:
    """Yields direct static children (nodes in the compiled graph)."""
    if self.graph is None:
      return
    for node in self.graph.nodes:
      if node.name != START.name:
        yield node

  # --- _run_impl: the orchestration loop ---

  async def _run_impl(
      self,
      *,
      ctx: Context,
      node_input: Any,
  ) -> AsyncGenerator[Any, None]:
    """Orchestration loop: SETUP -> LOOP -> FINALIZE."""
    if self.graph is None:
      return

    # Set event_author so child events are attributed to this workflow.
    ctx.event_author = self.name

    # --- SETUP: resume from events or start fresh ---
    # TODO: resume from checkpoint event.
    loop_state = _LoopState(start_input=node_input)
    recovered_children, _ = loop_state.replay_manager.scan_workflow_events(ctx)
    for segment, recovered in recovered_children.items():
      node_path = f"{ctx.node_path}/{segment}" if ctx.node_path else segment
      loop_state.runs[node_path] = DynamicNodeRun(
          state=NodeState(run_id=recovered.run_id or ""),
          recovered_state=recovered,
      )

    if ctx.resume_inputs and not recovered_children:
      logger.warning(
          "Workflow %s: resume_inputs provided but no recovered executions"
          " found.",
          self.name,
      )

    self._seed_start_triggers(loop_state, ctx, node_input)
    ctx._workflow_scheduler = DynamicNodeScheduler(state=loop_state)

    # --- LOOP ---
    try:
      await self._run_loop(loop_state, ctx)
    finally:
      ctx._workflow_scheduler = None
      # `is True` rather than truthiness: tests run workflows with mocked
      # invocation contexts, whose is_aborted is a truthy Mock rather than False.
      aborted = ctx._invocation_context.is_aborted is True
      await self._cleanup_all_tasks(loop_state, aborted=aborted)

    # An aborted workflow did not finish, so it must not fall through to
    # _finalize and _emit_end_of_agent: that would let a resumable session
    # record the aborted run as completed.
    if loop_state.error_shut_down or ctx._invocation_context.is_aborted is True:
      return

    # Collect remaining interrupts from WAITING nodes
    self._collect_remaining_interrupts(loop_state)

    # --- FINALIZE ---
    # Terminal node output already has output_for including this
    # workflow's path. Mark output as delegated so the workflow's
    # NodeRunner skips creating a duplicate output event.
    if self._has_terminal_output(loop_state):
      ctx._output_delegated = True
    self._finalize(loop_state, ctx)

    # On a clean finish (no pending interrupts), record an end-of-agent marker
    # so a resumable session can tell the workflow ran to completion.
    if not loop_state.interrupt_ids:
      await self._emit_end_of_agent(ctx)
    return
    yield  # required to keep _run_impl as async generator

  # --- LOOP ---

  async def _run_loop(self, loop_state: _LoopState, ctx: Context) -> None:
    """Schedule and execute nodes until no more work."""
    logger.debug("node %s execute loop start.", ctx.node_path)

    barrier = loop_state.replay_manager.sequence_barrier
    recovered_sequence_indices = {
        node_path: i
        for i, node_path in enumerate(barrier.sequence if barrier else [])
    }

    while True:
      if ctx._invocation_context.is_aborted is True:
        logger.debug("node %s execute loop end.", ctx.node_path)
        return

      # Drain tasks that finished while _handle_completion yielded during replay
      # so their completions buffer downstream joins before a rerun they just
      # unblocked on the sequence barrier can overwrite static_runs.
      if not (
          recovered_sequence_indices
          and any(task.done() for task in loop_state.pending_tasks.values())
      ):
        await self._schedule_ready_nodes(loop_state, ctx)
        await self._flush_node_checkpoint(loop_state, ctx)

      if not loop_state.pending_tasks:
        if loop_state.checkpointed_running_replayed - loop_state.replayed_nodes:
          loop_state.checkpoint_pending = True
          await self._flush_node_checkpoint(loop_state, ctx)
        break

      wait_tasks: list[asyncio.Task[Any]] = list(
          loop_state.pending_tasks.values()
      )
      # A mocked invocation context has no real signal to wait on, and
      # asyncio.create_task rejects the Mock its wait() returns.
      abort_signal = ctx._invocation_context._abort_signal  # pylint: disable=protected-access
      if isinstance(abort_signal, asyncio.Event):
        if not loop_state.abort_task or loop_state.abort_task.done():
          loop_state.abort_task = asyncio.create_task(abort_signal.wait())
        wait_tasks.append(loop_state.abort_task)

      done, _ = await asyncio.wait(
          wait_tasks,
          return_when=asyncio.FIRST_COMPLETED,
      )

      if loop_state.abort_task and loop_state.abort_task in done:
        for t in loop_state.pending_tasks.values():
          t.cancel()
        for run in loop_state.runs.values():
          if run.task:
            run.task.cancel()
        logger.debug("node %s execute loop end.", ctx.node_path)
        return

      # To ensure deterministic processing order even for fresh executions,
      # first order the done tasks by their insertion order in pending_tasks.
      # Since pending_tasks is a dict, its values() preserve the exact order
      # in which the tasks were originally scheduled.
      ordered_done = [
          task for task in loop_state.pending_tasks.values() if task in done
      ]

      task_to_name = {
          task: name for name, task in loop_state.pending_tasks.items()
      }

      # Sort done tasks by their order in recovered_sequence to ensure
      # processing order matches history.
      # This is needed because python asyncio.wait returns a set of completed
      # tasks (done) when multiple tasks finish at the same time, which loses
      # the order in which the original pending tasks were enqueued.
      # Tasks not found in the sequence (e.g., new executions) will be placed
      # at the end, preserving their original insertion order due to Python's
      # stable sort.
      def get_recovered_sequence_index(t: asyncio.Task[Context]) -> int | float:
        name = task_to_name.get(t)
        run = loop_state.static_runs.get(name) if name else None
        if not run:
          return float("inf")
        return recovered_sequence_indices.get(
            f"{name}@{run.state.run_id}", float("inf")
        )

      sorted_done = sorted(ordered_done, key=get_recovered_sequence_index)

      for task in sorted_done:
        name = self._pop_completed_task(loop_state, task)
        await self._handle_completion(loop_state, name, task.result(), ctx)

      if ctx._error is not None:
        # Drain finished siblings so their outputs and state changes are
        # preserved before shutting down. In resumable apps each checkpoint
        # flush blocks until earlier queued events are consumed, releasing
        # siblings parked on them; non-resumable flushes don't block. Stop
        # once a pass neither drains a task nor flushes a checkpoint.
        while True:
          done_siblings = [
              t for t in loop_state.pending_tasks.values() if t.done()
          ]
          for task in done_siblings:
            name = self._pop_completed_task(loop_state, task)
            await self._handle_completion(loop_state, name, task.result(), ctx)
          if (
              not done_siblings
              and not loop_state.checkpoint_pending
              and (
                  loop_state.checkpointed_running_replayed
                  - loop_state.replayed_nodes
              )
          ):
            loop_state.checkpoint_pending = True
          flushed = await self._flush_node_checkpoint(loop_state, ctx)
          if not done_siblings and not flushed:
            break

        loop_state.error_shut_down = True
        logger.debug("node %s execute loop end.", ctx.node_path)
        return

    # Await dynamic nodes that were started without awaiting ctx.run_node()
    # (a detached "fire-and-forget" run). Their error or interrupt escapes
    # the normal completion path, so surface it instead of finishing clean.
    dynamic_tasks = loop_state.get_dynamic_tasks()
    if dynamic_tasks:
      await asyncio.wait(dynamic_tasks)
      self._surface_detached_dynamic_outcome(dynamic_tasks, loop_state, ctx)
    logger.debug("node %s execute loop end.", ctx.node_path)

  def _surface_detached_dynamic_outcome(
      self,
      dynamic_tasks: list[asyncio.Task[Context]],
      loop_state: _LoopState,
      ctx: Context,
  ) -> None:
    """Fail the workflow if a detached dynamic node errored or interrupted.

    A dynamic node started without awaiting ctx.run_node() bypasses the
    normal completion path, so its error or interrupt would otherwise be
    dropped and the workflow would report success. A detached node cannot
    be resumed, so an interrupt is surfaced as an error too. The first bad
    outcome wins, mirroring the static completion path.
    """
    for task in dynamic_tasks:
      if task.cancelled():
        continue
      error: Exception | None = None
      error_node_path = ctx.node_path
      raised = task.exception()
      if raised is not None:
        # A standalone run normally returns a context with .error set rather
        # than raising; a raised exception here is unexpected but must not be
        # swallowed.
        error = (
            raised
            if isinstance(raised, Exception)
            else RuntimeError(str(raised))
        )
      else:
        child_ctx = task.result()
        if child_ctx.error:
          error = child_ctx.error
          error_node_path = child_ctx.error_node_path
        elif child_ctx.interrupt_ids:
          error = RuntimeError(
              "A dynamic node started without awaiting ctx.run_node()"
              " requested human input, but a detached node cannot be"
              " resumed. Await ctx.run_node() directly."
          )
          error_node_path = child_ctx.node_path
      if error is not None:
        ctx._error = error
        ctx._error_node_path = error_node_path
        loop_state.error_shut_down = True
        return

  # --- Scheduling ---

  def _seed_start_triggers(
      self,
      loop_state: _LoopState,
      ctx: Context,
      node_input: Any,
  ) -> None:
    """Seed triggers for START's direct successors."""
    graph = self._require_graph()

    start_edges = [e for e in graph.edges if e.from_node.name == START.name]
    use_sub_branch = len(start_edges) > 1
    for edge in start_edges:
      if edge.to_node._requires_all_predecessors:
        # A wait-for-all node must still wait for its other predecessors, so
        # let the barrier decide when to fire.
        self._buffer_barrier_trigger(loop_state, edge.to_node.name, ctx)
        continue
      loop_state.trigger_buffer.setdefault(edge.to_node.name, []).append(
          Trigger(
              input=node_input,
              use_sub_branch=use_sub_branch,
          )
      )

  def _has_waiting_task_agent(self, loop_state: _LoopState) -> bool:
    """Check if there is any task-mode agent node currently WAITING in the workflow."""
    if not self.graph:
      return False
    for node in self.graph.nodes:
      if getattr(node, "mode", None) == "task":
        run = loop_state.static_runs.get(node.name)
        if run and run.state.status == NodeStatus.WAITING:
          return True
    return False

  async def _schedule_ready_nodes(
      self, loop_state: _LoopState, ctx: Context
  ) -> None:
    """Pop triggers from buffer and schedule ready nodes."""
    if self._has_waiting_task_agent(loop_state):
      return

    # loop_state.trigger_buffer is a dict, and Python 3.7+ dicts preserve insertion order.
    # Therefore, nodes are processed strictly in the order their triggers arrived,
    # ensuring deterministic scheduling order for parallel branches.
    held: list[str] = []
    for node_name in list(loop_state.trigger_buffer.keys()):
      if node_name in loop_state.pending_tasks:
        continue
      run = loop_state.static_runs.get(node_name)
      if run:
        # Serialize executions of the same node to prevent race conditions.
        # If a node is already RUNNING, or WAITING for user input (interrupts),
        # we skip dequeuing new triggers for it until it completes its current turn.
        if run.state.status == NodeStatus.RUNNING:
          continue
        # We only skip WAITING nodes if they have unresolved interrupts (waiting for user).
        # If they are WAITING because of wait_for_output=True but produced no output yet,
        # they should still process new triggers to accumulate state.
        if run.state.status == NodeStatus.WAITING and run.state.interrupts:
          continue

      if self._is_held_for_replay(loop_state, ctx, node_name):
        held.append(node_name)
        continue

      if self._at_concurrency_limit(loop_state):
        break

      await self._start_buffered_node(loop_state, ctx, node_name)

    # With nothing else in flight, nothing can release a held node, so start
    # one and let the replay barrier report the divergence.
    if held and not loop_state.pending_tasks:
      await self._start_buffered_node(loop_state, ctx, held[0])

  async def _start_buffered_node(
      self, loop_state: _LoopState, ctx: Context, node_name: str
  ) -> None:
    """Pop the next trigger for a node and start it."""
    trigger = self._pop_trigger(loop_state, node_name)
    if trigger is None:
      return

    started = self._start_node_task(loop_state, ctx, node_name, trigger)
    # Only a genuinely-executing node marks a new step; a replayed node
    # being fast-forwarded from history should not re-announce itself.
    if started:
      loop_state.checkpoint_pending = True

  def _at_concurrency_limit(self, loop_state: _LoopState) -> bool:
    """Check if max_concurrency has been reached.

    Replayed nodes are history fast-forwards that may block on the replay
    sequence barrier waiting for another node to be scheduled, so they must
    not hold a concurrency slot.
    """
    if self.max_concurrency is None or self.max_concurrency <= 0:
      return False
    active = sum(
        1
        for name in loop_state.pending_tasks
        if name not in loop_state.replayed_nodes
    )
    return active >= self.max_concurrency

  @staticmethod
  def _classify_static_replay(
      node: BaseNode, recovered: ChildScanState
  ) -> tuple[bool, bool]:
    """Classify a recovered static run as (is_noop_replay, is_resolved_transfer)."""
    result = check_interception(node=node, recovered=recovered)
    if result.should_run:
      return False, False
    is_resolved_transfer = (
        result.transfer_to_agent is not None
        and bool(recovered.interrupt_ids)
        and not recovered.interrupt_ids - recovered.resolved_ids
    )
    return not is_resolved_transfer, is_resolved_transfer

  def _is_held_for_replay(
      self, loop_state: _LoopState, ctx: Context, node_name: str
  ) -> bool:
    """Check if a node must wait before starting during replay.

    Holds a rerun while its prior run is a pending ``join_arrivals`` entry of
    a wait-for-all node recorded as consuming that run, until the node fires;
    and a resolved transfer under ``max_concurrency`` until the replay
    sequence barrier reaches it.
    """
    barrier = loop_state.replay_manager.sequence_barrier
    if barrier is None:
      return False
    counters = loop_state.run_counters.get(ctx.node_path or "", {})
    run_id = str(counters.get(node_name, 0) + 1)
    event = barrier.events.get(f"{node_name}@{run_id}")
    run = loop_state.runs.get(
        join_node_path(ctx.node_path or "", node_name, run_id)
    )
    recovered = run.recovered_state if run else None
    if node_name in loop_state.static_runs and loop_state.join_arrivals:
      # A join recorded before the rerun, or with the rerun unrecorded,
      # consumed the prior run; one recorded after it may have taken either.
      order = {key: i for i, key in enumerate(barrier.sequence)}
      rerun_index = order.get(f"{node_name}@{run_id}", len(order))
      if f"{node_name}@{run_id}" in barrier.pending and (
          recovered is None or recovered.interrupt_ids - recovered.resolved_ids
      ):
        rerun_index = len(order)
      if any(
          node_name in arrivals
          and order.get(
              f"{join_name}@"
              + str(
                  counters.get(join_name, 0)
                  + len(loop_state.trigger_buffer.get(join_name, []))
                  + 1
              ),
              len(order),
          )
          < rerun_index
          for join_name, arrivals in loop_state.join_arrivals.items()
      ):
        return True
    if (
        event is None
        or event.is_set()
        or self.max_concurrency is None
        or self.max_concurrency <= 0
        or recovered is None
    ):
      return False
    return self._classify_static_replay(
        self._get_static_node_by_name(node_name), recovered
    )[1]

  def _pop_trigger(
      self, loop_state: _LoopState, node_name: str
  ) -> Trigger | None:
    """Pop the next trigger for a node, or None if empty."""
    buffer = loop_state.trigger_buffer.get(node_name, [])
    if not buffer:
      return None
    trigger = buffer.pop(0)
    if not buffer:
      del loop_state.trigger_buffer[node_name]
    return trigger

  @staticmethod
  def _compute_isolation_scope_for_node(
      node: BaseNode,
      parent_ctx: Context | None,
      run_id: str,
      recovered_isolation_scope: str | None = None,
  ) -> str | None:
    """Decide the isolation_scope for a node about to run.

    Order of precedence:
      1. Explicit ``recovered_isolation_scope`` from replay history so a
         resumed run continues in its original recorded scope.
      2. Task-mode LlmAgent node — gets its full node_path
         (``<parent_path>/<name>@<run_id>``) as its scope so multi-turn
         conversations stay isolated from peer workflow nodes.
      3. Otherwise unscoped — workflow nodes share the workflow's
         conversation view by default.

    Note: FC-driven task delegations (chat coordinator -> task agent
    via ``ctx.run_node``) take a different path and set
    ``override_isolation_scope=fc.id`` directly on the NodeRunner.
    """
    if recovered_isolation_scope is not None:
      return recovered_isolation_scope
    if getattr(node, "mode", None) == "task":
      parent_path = parent_ctx.node_path if parent_ctx else ""
      segment = f"{node.name}@{run_id}"
      return f"{parent_path}/{segment}" if parent_path else segment
    return None

  def _start_node_task(
      self,
      loop_state: _LoopState,
      ctx: Context,
      node_name: str,
      trigger: Trigger,
  ) -> bool:
    """Start asyncio task for scheduling and executing a node.

    Returns True if the node was scheduled for real execution, or False if
    it was fast-forwarded from recovered history (a replayed no-op run).
    """
    graph = self._require_graph()
    node = self._get_static_node_by_name(node_name)
    is_terminal = node_name in graph._terminal_node_names

    run_id = loop_state.next_run_id(node_name, parent_path=ctx.node_path or "")
    node_path = join_node_path(ctx.node_path or "", node_name, run_id)
    run = loop_state.runs.get(node_path)
    if run is None:
      run = DynamicNodeRun(
          state=NodeState(
              status=NodeStatus.RUNNING,
              input=trigger.input,
              run_id=run_id,
          ),
          is_static=True,
      )
      loop_state.runs[node_path] = run
    else:
      run.is_static = True
      run.state.status = NodeStatus.RUNNING
      run.state.input = trigger.input
      run.state.run_id = run_id

    recovered = run.recovered_state
    recovered_scope = recovered.isolation_scope if recovered else None
    if (
        recovered is not None
        and self._classify_static_replay(node, recovered)[0]
    ):
      loop_state.replayed_nodes.add(node_name)

    loop_state.static_runs[node_name] = run
    loop_state.pending_tasks[node_name] = asyncio.create_task(
        ctx._run_node_internal(
            node,
            node_input=trigger.input,
            use_sub_branch=trigger.use_sub_branch,
            override_branch=trigger.branch,
            override_isolation_scope=self._compute_isolation_scope_for_node(
                node, ctx, run_id, recovered_isolation_scope=recovered_scope
            ),
            return_ctx=True,
            run_id=run_id,
            use_as_output=is_terminal,
            skip_run_id_validation=True,
        )
    )
    return node_name not in loop_state.replayed_nodes

  # --- Resumability checkpoints ---

  async def _flush_node_checkpoint(
      self, loop_state: _LoopState, ctx: Context
  ) -> bool:
    """Emit one checkpoint if node statuses changed since the last flush.

    Returns True if a checkpoint was pending (even when `is_resumable` is False
    and `_emit_node_checkpoint` is a no-op).
    """
    if not loop_state.checkpoint_pending:
      return False
    loop_state.checkpoint_pending = False
    await self._emit_node_checkpoint(loop_state, ctx)
    return True

  async def _emit_node_checkpoint(
      self, loop_state: _LoopState, ctx: Context
  ) -> None:
    """Record a snapshot of node statuses on the resumable event stream.

    A resumable session persists these so a later run can see how far the
    workflow progressed. Non-resumable sessions reconstruct the same state
    by replaying prior events, so the snapshot is skipped for them.

    The snapshot omits `resume_inputs`, because for a node guarded by an
    `auth_config` those hold the credential the user sent. A resume rebuilds
    them from the function responses already in the session.
    """
    ic = ctx._invocation_context
    if not ic.is_resumable:
      return
    from ..events.event import Event
    from ..events.event_actions import EventActions

    loop_state.checkpointed_running_replayed = frozenset(
        name
        for name, run in loop_state.static_runs.items()
        if name in loop_state.replayed_nodes
        and run.state.status == NodeStatus.RUNNING
    )
    nodes = {
        name: run.state.model_dump(
            mode="json", include={"status", "interrupts"}
        )
        for name, run in loop_state.static_runs.items()
    }
    await ic._enqueue_event(
        Event(
            invocation_id=ic.invocation_id,
            author=self.name,
            branch=ic.branch,
            actions=EventActions(agent_state={"nodes": nodes}),
        )
    )

  async def _maybe_reemit_replayed_output(
      self, child_ctx: Context, ctx: Context
  ) -> None:
    """Re-surface a fast-forwarded node's output on a resumable stream."""
    ic = ctx._invocation_context
    if not ic.is_resumable or child_ctx.output is None:
      return
    from ..events.event import Event
    from ..events.event import NodeInfo

    await ic._enqueue_event(
        Event(
            invocation_id=ic.invocation_id,
            author=self.name,
            branch=ic.branch,
            output=child_ctx.output,
            node_info=NodeInfo(path=child_ctx.node_path),
        )
    )

  async def _emit_end_of_agent(self, ctx: Context) -> None:
    """Record an end-of-agent marker for resumable sessions."""
    ic = ctx._invocation_context
    if not ic.is_resumable:
      return
    from ..events.event import Event
    from ..events.event_actions import EventActions

    await ic._enqueue_event(
        Event(
            invocation_id=ic.invocation_id,
            author=self.name,
            branch=ic.branch,
            actions=EventActions(end_of_agent=True),
        )
    )

  # --- Completion handling ---

  async def _handle_completion(
      self,
      loop_state: _LoopState,
      node_name: str,
      child_ctx: Context,
      ctx: Context,
  ) -> None:
    """Update state and trigger downstream after a static task finishes."""
    node = self._get_static_node_by_name(node_name)
    run = loop_state.static_runs[node_name]
    replayed = node_name in loop_state.replayed_nodes
    loop_state.replayed_nodes.discard(node_name)
    run.record_outcome(child_ctx, node, loop_state.interrupt_ids)

    if run.state.status == NodeStatus.FAILED:
      loop_state.checkpoint_pending = True
      if ctx._error is None:
        ctx._error = child_ctx.error
        ctx._error_node_path = child_ctx.error_node_path
      return

    if run.state.status == NodeStatus.WAITING:
      loop_state.checkpoint_pending = True
      return

    # A genuine execution marks a checkpoint pending on completion. A replayed
    # fast-forward instead re-surfaces its recovered output so a resumable
    # stream stays complete, without a redundant checkpoint.
    if not replayed:
      loop_state.checkpoint_pending = True
    else:
      await self._maybe_reemit_replayed_output(child_ctx, ctx)

    # Buffer downstream triggers.
    self._buffer_downstream_triggers(
        loop_state,
        node_name,
        ctx,
        child_ctx.output,
        child_ctx.route,
        child_ctx.branch,
    )

  def _buffer_barrier_trigger(
      self, loop_state: _LoopState, target_name: str, ctx: Context
  ) -> None:
    """Buffer a trigger for target_name once all predecessors have completed.

    No-op while any predecessor is still outstanding. Each firing consumes
    the runs it used, except that in a loop the run of a predecessor that
    target_name cannot reach is kept, because the loop does not run it again.
    """
    graph = self._require_graph()
    predecessors = {
        e.from_node.name for e in graph.edges if e.to_node.name == target_name
    }
    arrivals = loop_state.join_arrivals.get(target_name, set())
    # START never executes, so it is satisfied as soon as the workflow begins.
    if not all(
        p == START.name
        or (
            p in arrivals
            and (pred_run := loop_state.static_runs.get(p)) is not None
            and pred_run.state.status == NodeStatus.COMPLETED
        )
        for p in predecessors
    ):
      return
    reachable = self._descendants(loop_state, target_name)
    if target_name in reachable:
      # The join is on a cycle. A predecessor it cannot reach, such as a
      # setup step before the loop, is not run again by the loop, so clearing
      # its arrival would stop the join after the first iteration.
      arrivals.difference_update(predecessors & reachable)
    else:
      # Off a cycle, no predecessor is reachable, so the rule above would keep
      # every arrival and fire the join again whenever a predecessor reruns.
      loop_state.join_arrivals.pop(target_name, None)

    outputs = {
        p: (
            loop_state.start_input
            if p == START.name
            else loop_state.static_runs[p].output
        )
        for p in predecessors
    }
    branches = [
        (ctx.branch or "")
        if p == START.name
        else (loop_state.static_runs[p].branch or "")
        for p in predecessors
    ]
    loop_state.trigger_buffer.setdefault(target_name, []).append(
        Trigger(
            input=outputs,
            use_sub_branch=False,
            branch=get_common_branch_prefix(branches),
        )
    )

  def _buffer_downstream_triggers(
      self,
      loop_state: _LoopState,
      node_name: str,
      ctx: Context,
      output: Any,
      route: Any,
      branch: str | None = None,
  ) -> None:
    """Find downstream edges and add triggers to the buffer."""
    graph = self._require_graph()
    next_nodes = graph.get_next_pending_nodes(
        node_name=node_name,
        routes_to_match=route,
    )
    use_sub_branch = len(next_nodes) > 1
    for target_name in next_nodes:
      target_node = self._get_static_node_by_name(target_name)

      if target_node._requires_all_predecessors:
        loop_state.join_arrivals.setdefault(target_name, set()).add(node_name)
        self._buffer_barrier_trigger(loop_state, target_name, ctx)
      else:
        # Normal node logic
        loop_state.trigger_buffer.setdefault(target_name, []).append(
            Trigger(
                input=output,
                use_sub_branch=use_sub_branch,
                branch=branch,
            )
        )

  def _collect_remaining_interrupts(self, loop_state: _LoopState) -> None:
    """Gather interrupt_ids from nodes still WAITING after the loop."""
    for run in loop_state.static_runs.values():
      if run.state.status == NodeStatus.WAITING and run.state.interrupts:
        loop_state.interrupt_ids.update(run.state.interrupts)

  # --- FINALIZE ---

  def _finalize(self, loop_state: _LoopState, ctx: Context) -> None:
    """Set interrupt_ids or terminal output on ctx.

    If any child interrupted, propagate their interrupt IDs to ctx
    so the parent orchestrator sees them. Otherwise, set the terminal
    node's output on ctx so the parent can read it.
    """
    if loop_state.interrupt_ids:
      ctx._interrupt_ids = set(loop_state.interrupt_ids)
      return

    # Set terminal output on ctx so parent reads ctx.output.
    # Terminal nodes = no outgoing edges.
    graph = self._require_graph()
    terminal_outputs = [
        run.output
        for name in graph._terminal_node_names
        if (run := loop_state.static_runs.get(name)) is not None
        and run.state.status == NodeStatus.COMPLETED
        and run.output is not None
    ]
    if len(terminal_outputs) == 1:
      ctx.output = self._validate_output_data(terminal_outputs[0])
    elif terminal_outputs:
      raise WorkflowConfigurationError(
          f"Workflow {self.name}: multiple terminal nodes produced"
          f" output ({len(terminal_outputs)}). A workflow must have"
          " at most one terminal output."
      )

  # --- Utilities ---

  def _has_terminal_output(self, loop_state: _LoopState) -> bool:
    """Check if any terminal node produced output."""
    graph = self._require_graph()
    return any(
        (run := loop_state.static_runs.get(name)) is not None
        and run.state.status == NodeStatus.COMPLETED
        and run.output is not None
        for name in graph._terminal_node_names
    )

  def _get_static_node_by_name(self, name: str) -> BaseNode:
    """Find a node in the graph by name."""
    graph = self._require_graph()
    for node in graph.nodes:
      if node.name == name:
        return node
    raise WorkflowInvariantError(f"Node {name} not found in graph.")

  def _descendants(
      self, loop_state: _LoopState, node_name: str
  ) -> frozenset[str]:
    """Returns the nodes reachable from node_name through one or more edges.

    Every edge counts, including routes the run never takes. The graph does
    not change during a run, so each result is memoized in ``loop_state``.
    """
    if node_name not in loop_state.descendants:
      successors: dict[str, list[str]] = {}
      for edge in self._require_graph().edges:
        successors.setdefault(edge.from_node.name, []).append(edge.to_node.name)
      reached: set[str] = set()
      frontier = [node_name]
      while frontier:
        for name in successors.get(frontier.pop(), []):
          if name not in reached:
            reached.add(name)
            frontier.append(name)
      loop_state.descendants[node_name] = frozenset(reached)
    return loop_state.descendants[node_name]

  def _pop_completed_task(
      self, loop_state: _LoopState, task: asyncio.Task[Context]
  ) -> str:
    """Remove a completed task and return its node name."""
    for name, t in loop_state.pending_tasks.items():
      if t is task:
        del loop_state.pending_tasks[name]
        return name
    raise WorkflowInvariantError("Task not found in pending_tasks.")

  async def _cleanup_all_tasks(
      self, loop_state: _LoopState, *, aborted: bool = False
  ) -> None:
    """Cancel remaining tasks to prevent leaks."""
    dynamic_tasks = loop_state.get_dynamic_tasks()

    node_tasks = list(loop_state.pending_tasks.values()) + dynamic_tasks
    if node_tasks:
      logger.log(
          logging.INFO if aborted else logging.WARNING,
          "Workflow %s: cancelling %d leftover tasks.",
          self.name,
          len(node_tasks),
      )
    all_tasks: list[asyncio.Task[Any]] = list(node_tasks)
    if loop_state.abort_task:
      all_tasks.append(loop_state.abort_task)

    for task in all_tasks:
      if not task.done():
        task.cancel()
    if all_tasks:
      await asyncio.gather(*all_tasks, return_exceptions=True)
      for task in node_tasks:
        if task.cancelled():
          for name, t in loop_state.pending_tasks.items():
            if t is task:
              loop_state.static_runs[name].state.status = NodeStatus.CANCELLED
              break
          for run in loop_state.runs.values():
            if run.task is task:
              run.state.status = NodeStatus.CANCELLED
              break
    loop_state.abort_task = None
