# NodeRunner

`NodeRunner` is the per-node executor. It creates the child Context, drives
`BaseNode.run()`, opens the node's span, enriches and enqueues events, retries
on failure, and returns the child Context to the caller.

## Two communication channels

- **Context** — parent ↔ child. Output, route, state, resume inputs and
  interrupt IDs flow through `ctx`. The orchestrator reads `ctx` after the
  child finishes to decide what happens next.
- **Event** — persistence and streaming. Events are appended to the session and
  streamed to the caller. They carry message content, state deltas, function
  calls and interrupt markers.

A node writes to `ctx` to talk to its parent. It yields Events to persist data
and stream to the user.

## Execution flow

```text
Orchestrator
  │
  ├─ NodeRunner(node=child, parent_ctx=ctx)
  │    │
  │    ├─ _create_child_context()       → child Context (attempt_count)
  │    ├─ start_as_current_node_span()  → ctx._telemetry_context
  │    ├─ _execute_node()               → iterate node.run()
  │    │    ├─ _track_event_in_context()    → write results to ctx
  │    │    └─ _enqueue_event()             → enrich + persist
  │    ├─ _flush_output_and_deltas()    → emit deferred output/route/deltas
  │    └─ return child ctx
  │
  └─ reads ctx.output, ctx.route, ctx.interrupt_ids, ctx.error
```

1. **Create child Context.** Shares the InvocationContext, builds `node_path`
   from the parent, assigns `run_id`, records `attempt_count`. If the session
   already holds events for this node path, resolved responses are rehydrated
   into `ctx._resume_inputs` before the node runs.

2. **Open the span** via `node_tracing.start_as_current_node_span`, storing the
   resulting `TelemetryContext` on `ctx`. Opening it inside the `try` is
   deliberate — exceptions are recorded on the span.

3. **Iterate `node.run()`.** For each yielded Event:

   - **Track in context** — `_track_event_in_context` copies output, route and
     `long_running_tool_ids` onto `ctx`, which is the source of truth. Route
     and `transfer_to_agent` are only picked up from *native* events (no
     author, or authored by this node), so a composite parent does not
     re-bubble a decision its own sub-agent already handled. The event ID is
     also registered on the node's span.
   - **Enrich** — `_enrich_event` stamps `author` (`ctx.event_author` or the
     node name), `invocation_id`, `node_info.path`, `branch`, and
     `isolation_scope`. For an event carrying output it also sets
     `node_info.output_for` to this node path plus its output ancestors.
     `node_info.run_id` is **not** stamped separately — it is a property
     derived from the last segment of `node_info.path` (`wf@1/child@2`).
   - **Flush deltas** — for non-partial events, pending state and artifact
     deltas move from `ctx.actions` onto the event.
   - **Enqueue** — `ic._enqueue_event(event)` puts it on the shared queue for
     session persistence.

4. **Flush deferred output.** If `ctx.output` or `ctx.route` were set directly
   rather than yielded, `_flush_output_and_deltas` emits one final Event after
   `_run_impl` returns, bundling any remaining deltas onto it.

5. **Return the child ctx.** The orchestrator reads `output`, `route`,
   `interrupt_ids` and `error`.

## Timeouts, retries and errors

- `node.timeout` wraps the iteration in `asyncio.wait_for`; a timeout raises
  `NodeTimeoutError`.
- On any exception, NodeRunner enqueues an Event with `error_code` and
  `error_message`, then consults `node.retry_config`. A retry sleeps for the
  configured delay, increments `attempt_count` and rebuilds the child Context
  from scratch. Retry count is **not** persisted, so it does not survive a
  resume.
- A child started with `ctx.run_node()` that fails reaches the node as
  `DynamicNodeFailError`. The child's runner already emitted the error event,
  so NodeRunner only matches the retry policy against the child's error. A
  node with a `retry_config` copies the run-id counters under it at the start
  of every attempt (`_snapshot_dynamic_children`), and a retry for such a
  failure restores that copy (`_reset_dynamic_children_for_retry`). The retry
  then hands out the same run ids and replays the children the failed attempt
  completed, at any depth. A retry for the node's own exception keeps the
  counters, so its children run again.
- A parallel worker (`_ParallelWorker`, or a `Node` with
  `parallel_worker` enabled) delegates `retry_config` to its item node, skips
  `_snapshot_dynamic_children`, and is never retried as a whole
  (`_delegates_item_retry`), whether an item fails with `DynamicNodeFailError`
  or the worker itself fails.
- A `Workflow` reports a failing child by setting `ctx.error` rather than
  raising. NodeRunner does not retry that error: static children retry in
  place under their own `retry_config` or the one they inherit from the
  workflow, so retrying the workflow on top would multiply their attempts.
- When retries are exhausted, the error is recorded on `ctx.error` and
  `ctx.error_node_path` and the Context is returned normally — NodeRunner does
  not re-raise to the orchestrator.
- `NodeInterruptedError` from a dynamic child is swallowed here, and the
  interrupt IDs it carries are merged into `ctx`. `ctx.run_node()` writes them
  only onto the context it was called on, which is a separate `ToolContext`
  when the child runs from a tool, so `ctx` may not have them yet.
- When `abort_signal` is triggered (`ic.is_aborted` is `True`), active node
  tasks are cancelled without retrying. In `_node_runner_utils`, the outer
  workflow runner loop catches the cancellation, calls
  `runner._synthesize_abort_events_if_needed(ic)` to emit `INVOCATION_ABORTED`
  events (and seal any dangling `FunctionCall`s), and finishes the generator
  cleanly so `after_run` callbacks still run.

## Output delegation (`use_as_output`)

When a child is scheduled with `use_as_output=True`, its output Event also
counts as the parent's output. NodeRunner sets `ctx._output_delegated`, drops
the output field from the parent's own event (keeping the event if it still
carries content, an error code or message, deltas or a route, and keeping the
output beside an error code so rehydration does not read the node as failed),
stamps `node_info.output_for` with the ancestor paths, and publishes non-tool
output events on the outermost explicit claiming ancestor's branch (leaving
tool responses such as `finish_task` paired on the child's branch).
