# SubagentToolset and SubagentTaskSpec

`SubagentToolset` exposes a fan-out tool that lets an `LlmAgent` partition a request into independent worker tasks and execute them concurrently in isolated sessions. Each task follows the `SubagentTaskSpec` schema, with bounded concurrency, per-worker timeouts, curated tool profiles, and recursion guards.

## Introduction

Static `sub_agents` and `AgentTool` work well when the set of specialist agents is known ahead of time. Many coordinator prompts only discover how to split the work after inspecting the user input, such as analyzing an arbitrary number of documents, regions, or code modules in parallel.

`SubagentToolset` solves that problem by giving an `LlmAgent` a single `run_subagents` tool. The coordinator supplies a list of `SubagentTaskSpec` entries, and `SubagentToolset` runs each worker in its own isolated session so intermediate tool calls do not crowd the coordinator context window.

## Get started

This example attaches `SubagentToolset` to a coordinator `LlmAgent` so the coordinator can fan out research slices in parallel.

```python
from google.adk.agents import LlmAgent
from google.adk.tools import SubagentToolset


def lookup_metric(topic: str) -> str:
  """Returns a metric summary for the requested topic."""
  return f'Metric summary for {topic}.'


coordinator = LlmAgent(
    name='research_coordinator',
    instruction=(
        'Split multi-topic requests into independent slices and call '
        'run_subagents to investigate them in parallel, then synthesize '
        'the results.'
    ),
    tools=[
        SubagentToolset(
            tools=[lookup_metric],
            max_workers=4,
            max_tasks_per_call=8,
        )
    ],
)
```

## How it works

When the coordinator calls `run_subagents`, `SubagentToolset` validates the payload against a list of `SubagentTaskSpec` items and schedules the workers concurrently up to `max_workers`. Each worker runs as an ad-hoc `LlmAgent` inside an ephemeral session that copies non-internal session state from the parent invocation and forwards artifact operations to the parent context.

Worker failures and timeouts are isolated per task. When one worker raises an exception or exceeds `worker_timeout_s`, its entry in the returned `results` list records `status: "error"` or `status: "timeout"` alongside an `error` message, while sibling workers continue and return their outputs in the original input order.

To prevent unbounded recursive fan-out, `SubagentToolset` tracks nesting depth across calls. Once a worker reaches `max_depth`, `SubagentToolset` hides `run_subagents` from that worker and strips nested `SubagentToolset` instances from its tool list.

### SubagentTaskSpec fields

Each item in the `tasks` argument of `run_subagents` conforms to `SubagentTaskSpec`.

| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `name` | `str` | Required | Short identifier for the worker slice, returned alongside the worker result. |
| `instruction` | `str` | Required | System instruction defining the worker role and constraints. |
| `prompt` | `str` | Required | Concrete task prompt sent to the worker as its user message. |
| `profile` | `str \| None` | `None` | Optional key from `tool_profiles` selecting a curated tool set for the worker. |

You can import `SubagentTaskSpec` directly when validating or constructing task payloads in tests or custom wrappers.

```python
from google.adk.tools import SubagentTaskSpec

spec = SubagentTaskSpec(
    name='eu_market',
    instruction='Summarize regional revenue trends in three bullets.',
    prompt='Analyze Q4 results for Europe.',
    profile='analytics',
)
```

## Configuration options

The table below lists the options introduced by `SubagentToolset`. Inherited `BaseToolset` options such as `tool_filter` and `tool_name_prefix` are also accepted.

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `default_model` | `str \| BaseLlm \| None` | `None` | Model used by spawned workers. |
| `tools` | `Sequence[ToolUnion] \| None` | `None` | Default tools attached to workers when no profile is selected. |
| `tool_profiles` | `dict[str, Sequence[ToolUnion]] \| None` | `None` | Named tool sets that the coordinator can request per task via `profile`. |
| `max_workers` | `int` | `4` | Maximum number of workers running concurrently. |
| `max_tasks_per_call` | `int` | `8` | Maximum number of tasks accepted in a single `run_subagents` call. |
| `max_llm_calls_per_worker` | `int \| None` | `25` | Maximum LLM calls permitted per worker invocation, or `None` to inherit the parent run limit. |
| `worker_timeout_s` | `float \| None` | `120.0` | Per-worker wall-clock timeout in seconds, or `None` for no timeout. |
| `max_depth` | `int` | `1` | Maximum subagent nesting depth. |
| `include_plugins` | `bool` | `False` | Whether workers inherit the parent runner plugins. |
| `plugins` | `Sequence[BasePlugin] \| None` | `None` | Explicit plugins attached to worker runners, overriding `include_plugins`. |
| `tool_name` | `str` | `'run_subagents'` | Name of the exposed fan-out tool. |
| `tool_description` | `str \| None` | `None` | Custom description for the exposed fan-out tool. |

`default_model` falls back to the calling agent model when left as `None`. Setting it explicitly lets you pair a stronger coordinator model with a faster, lower-cost worker model.

`tools` provides the default capability set for every worker that omits `profile`. Any `SubagentToolset` entries are removed automatically once the worker reaches `max_depth`.

`tool_profiles` lets you separate read-only and privileged tools across worker roles. When `tool_profiles` is non-empty, `SubagentToolset` appends the sorted profile names to the default tool description so the coordinator knows which profiles exist.

`max_workers` bounds concurrent execution with a semaphore, while `max_tasks_per_call` bounds the total batch size so a single model turn cannot queue an unbounded number of workers.

`max_llm_calls_per_worker` and `worker_timeout_s` cap runaway tool loops inside individual workers without aborting healthy sibling tasks.

`max_depth` defaults to `1` so spawned workers cannot spawn further workers. Increase `max_depth` only when you explicitly include a `SubagentToolset` in `tools` or `tool_profiles` and want hierarchical fan-out.

`include_plugins` defaults to `False` so interactive UI or approval plugins on the parent runner do not block headless workers. Pass `plugins` when workers need dedicated observability or retry plugins; `SubagentToolset.close()` closes owned child toolsets and explicit `plugins` when the parent runner shuts down.

`tool_name` and `tool_description` let you customize how the tool appears to the coordinator, which is useful when an agent attaches more than one `SubagentToolset` with different models or tool profiles.

## Advanced applications

### Separating worker capabilities with tool profiles

When a coordinator delegates both research and formatting tasks, attaching every tool to every worker increases prompt size and risk. Defining `tool_profiles` gives each slice only the tools it needs.

```python
from google.adk.agents import LlmAgent
from google.adk.tools import SubagentToolset


def search_docs(query: str) -> str:
  """Searches internal documentation."""
  return f'Results for {query}'


def check_style(draft: str) -> str:
  """Checks a draft against style rules."""
  return f'Style check passed for {len(draft)} chars'


coordinator = LlmAgent(
    name='editorial_coordinator',
    instruction='Use run_subagents with the matching profile for each slice.',
    tools=[
        SubagentToolset(
            tool_profiles={
                'research': [search_docs],
                'review': [check_style],
            },
            max_workers=3,
        )
    ],
)
```

## Limitations

Workers run in ephemeral sessions that are discarded after each `run_subagents` call. Because the nested session cannot be resumed later, a worker that pauses on an unresolved long-running tool call returns an error entry rather than pausing the parent invocation. For workflows that require human-in-the-loop pause and resume, configure static `sub_agents` or build a `Workflow` graph instead.

State mutations made inside a worker are not merged back into the parent session state, which keeps concurrent workers from racing on shared keys. Workers that need to return structured data should include it in their final response text or save versioned artifacts through the forwarded artifact service.
