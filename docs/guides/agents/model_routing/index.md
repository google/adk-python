# Adaptive Model Routing and Thinking Config

`LlmAgent.model_selector` and `BuiltInPlanner.thinking_config_provider` let an
agent choose its model and thinking budget at each reasoning step instead of
fixing both at construction time.

## Introduction

A single agent often handles steps with different cost and reasoning needs. An
initial planning step or a complex tool-recovery step benefits from a larger
reasoning model and a high thinking budget, while a routine follow-up summary
after a tool call only needs a fast, lightweight model.

Before step-level routing, splitting those workloads required either
constructing separate sub-agents or calling `ModelConsultTool` from inside the
model's tool loop. Step-level hooks move that choice into Python code that runs
before each model call:

* `LlmAgent.model_selector` selects which model serves the current step from
  `ReadonlyContext`.
* `BuiltInPlanner.thinking_config_provider` computes the `ThinkingConfig` for
  the outgoing `LlmRequest` after the step's model has been selected.

## Get started

The example below routes initial requests to a fast model by default, escalates
to a stronger model when session state flags a complex task, and adjusts the
thinking budget to match the selected model.

```python
from google.adk.agents import LlmAgent
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.models.llm_request import LlmRequest
from google.adk.planners import BuiltInPlanner
from google.genai import types


def select_model(ctx: ReadonlyContext) -> str | None:
  if ctx.state.get("needs_deep_reasoning"):
    return "gemini-2.5-pro"
  return None


def select_thinking(
    ctx: ReadonlyContext, llm_request: LlmRequest
) -> types.ThinkingConfig | None:
  if llm_request.model == "gemini-2.5-pro":
    return types.ThinkingConfig(include_thoughts=True, thinking_budget=2048)
  return types.ThinkingConfig(thinking_budget=0)


agent = LlmAgent(
    name="adaptive_agent",
    model="gemini-2.5-flash",
    model_selector=select_model,
    instruction="Solve the user's request accurately and concisely.",
    planner=BuiltInPlanner(thinking_config_provider=select_thinking),
)
```

When `select_model` returns `None`, the agent falls back to its static `model`
configuration (`gemini-2.5-flash`). Because request assembly resolves the model
before running the planning processor, `llm_request.model` already holds the
selected model name when `select_thinking` runs.

## How it works

Each turn of an `LlmAgent` flow executes one or more model steps, for example an
initial call that emits a function call followed by a second call after the tool
returns. Both hooks re-evaluate on every step.

### Per-step resolution via `canonical_model_async`

During step preprocessing, the flow resolves the agent's model through
`LlmAgent.canonical_model_async(ctx)` and caches the resulting `BaseLlm` on the
step's `LlmRequest`. Every processor and model-invocation helper within that
single step reads the cached `BaseLlm`, so `model_selector` runs at most once
per step. The next step starts with a fresh `LlmRequest` and invokes
`model_selector` again.

Return values from `model_selector` are handled as follows:

* **`str`**: Must be non-empty. Resolved through `LLMRegistry.new_llm` and cached
  on the agent per model name and running event loop, so underlying HTTP and
  API clients are reused across steps and cloned agents instead of being
  rebuilt on every turn.
* **`BaseLlm`**: Returned directly as the model instance for that step.
* **`None`**: Falls back to `LlmAgent.canonical_model`, walking up `parent_agent`
  or falling back to `LlmAgent.set_default_model` when `model` is unset.
* **Any other type or empty string**: Raises `TypeError` or `ValueError`.

Both synchronous functions and `async def` coroutines are accepted for
`model_selector`.

### Adaptive `ThinkingConfig` via `BuiltInPlanner`

`BuiltInPlanner` accepts `thinking_config`, `thinking_config_provider`, or both.
At least one must be non-`None` when constructing the planner, otherwise
`BuiltInPlanner(...)` raises `ValueError`.

During request preprocessing, the NL planning processor invokes
`BuiltInPlanner.apply_thinking_config_async(readonly_context, llm_request)`:

* When `thinking_config_provider` is `None`, it delegates to
  `apply_thinking_config(llm_request)` so existing subclasses and overrides keep
  working.
* When `thinking_config_provider` is set, it calls the provider (awaiting if
  async) with `(readonly_context, llm_request)`.
* If the provider returns a `types.ThinkingConfig`, that value is written to
  `llm_request.config.thinking_config`, logging a debug message if it overwrites
  a config already set on `generate_content_config`.
* If the provider returns `None`, the planner falls back to
  `self.thinking_config` if set, or leaves `llm_request.config.thinking_config`
  untouched when both are `None`.
* Any non-`None` return value that is not a `types.ThinkingConfig` raises
  `TypeError`.

## Configuration options

### `LlmAgent.model_selector` and `ModelSelector`

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `model_selector` | `ModelSelector \| None` | `None` | Sync or async callable `(ReadonlyContext) -> str \| BaseLlm \| None` invoked once per step. |

### `BuiltInPlanner`

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `thinking_config` | `types.ThinkingConfig \| None` | `None` | Static thinking configuration, also used as fallback when `thinking_config_provider` returns `None`. |
| `thinking_config_provider` | `ThinkingConfigProvider \| None` | `None` | Sync or async callable `(ReadonlyContext, LlmRequest) -> types.ThinkingConfig \| None` invoked per step. |

## Advanced applications

### Routing on step history or iteration count

A `model_selector` can inspect `ctx.session.events` or session state updated by
callbacks and tools to escalate mid-loop, for example starting on a fast model
and switching to a pro model after tool failures or multiple reasoning steps.

```python
from google.adk.agents import LlmAgent
from google.adk.agents import ModelSelector
from google.adk.agents.readonly_context import ReadonlyContext


def escalate_on_retry(ctx: ReadonlyContext) -> str | None:
  if ctx.state.get("retry_count", 0) >= 2:
    return "gemini-2.5-pro"
  return "gemini-2.5-flash"


selector: ModelSelector = escalate_on_retry

agent = LlmAgent(
    name="escalating_agent",
    model="gemini-2.5-flash",
    model_selector=selector,
    instruction="Use tools to answer the question.",
)
```

### Cloning agents with `model_selector`

`LlmAgent.clone()` preserves `model_selector` and rebinds bound-method selectors
to the clone, while sharing the underlying per-loop model client cache with the
original agent. Passing `update={"model_selector": new_selector}` replaces the
selector on the clone without mutating the original agent.

## Caveats and limitations

* **Context caching**: Provider context caches, including explicit caches
  configured via `context_cache_config` and implicit prefix caches, are scoped
  to a specific model. Switching models mid-session causes cache misses or
  invalidates cached content names created for the previous model. Avoid
  combining per-step model switching with explicit `context_cache_config` unless
  the selector pins one model for the cached conversation.
* **Thought signatures across model switches**: Thinking models emit
  `thought_signature` tokens and thought parts inside conversation history. If
  one step uses a thinking model and a later step in the same conversation
  routes to a model or provider that does not accept those thought parts or
  signatures, the target model may reject the replayed history. Pair
  `model_selector` with `thinking_config_provider` to keep thinking settings
  aligned with compatible models, or strip/isolate incompatible turns when
  routing across model families.
* **Live bidirectional mode**: `model_selector` is evaluated by
  `canonical_model_async` for standard request-response and SSE steps. Live
  connections (`run_live`) continue to resolve through `canonical_live_model_async`.
* **Static tool and agent-card checks**: Operations that inspect the agent
  outside an invocation step, such as `LlmAgent.canonical_tools()` when wrapping
  multi-tool search agents, read `canonical_model`. Keep `LlmAgent.model` set
  to a sensible default when `model_selector` returns `None` or when tools depend
  on the baseline model.

## Related guides

* [LlmAgent](../llm_agent/index.md) - Core conversational agent configuration and execution loop.
* [BasePlanner](../../planners/planner/index.md) - Static `BuiltInPlanner` and `PlanReActPlanner` usage.
* [FallbackModel](../../models/fallback_model/index.md) - Automatic failover across models when requests return retriable errors.
