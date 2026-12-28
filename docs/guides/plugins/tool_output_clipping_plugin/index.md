# ToolOutputClippingPlugin

`ToolOutputClippingPlugin` is an optional plugin that clips oversized tool outputs in `after_tool_callback` before they are persisted to session events or sent to the next model turn.

## When to use it

Event compaction (`EventsCompactionConfig`) summarizes older turns across a long session, and `ContextFilterPlugin` drops whole older invocations. Neither shrinks a **single** oversized tool response (such as a large SQL dump, log file, or verbose MCP payload) before it hits the session store and the next LLM call.

`ToolOutputClippingPlugin` caps each individual tool result deterministically with zero extra LLM calls, and can optionally offload the full unclipped JSON to ADK's `ArtifactService` so the agent can inspect it later when needed.

## Get started

Register `ToolOutputClippingPlugin` on your `App`. If you enable `save_to_artifact=True`, include ADK's built-in `load_artifacts` tool so the agent can read back the full output on demand.

```python
from google.adk.agents import LlmAgent
from google.adk.apps import App
from google.adk.plugins import ToolOutputClippingPlugin
from google.adk.tools import load_artifacts


def fetch_logs(service: str) -> dict:
  """Fetches recent logs for a service."""
  ...


agent = LlmAgent(
    name="ops_agent",
    tools=[fetch_logs, load_artifacts],
)

app = App(
    name="ops_app",
    root_agent=agent,
    plugins=[
        ToolOutputClippingPlugin(
            max_chars=20_000,
            strategy="head_tail",
            save_to_artifact=True,
        )
    ],
)
```

## How it works

1. **Fast passthrough:** When the tool is excluded, is a `ComputerUseTool`, returns a media-only `types.Part`, or fits within `max_chars`, `after_tool_callback` returns `None` so the original result passes through untouched and downstream callbacks are not short-circuited.
2. **Metadata-preserving clipping:** When the result exceeds `max_chars`, keys are allocated budget smallest-first so small metadata fields (such as `status` or `error`) stay intact while oversized strings, text-only `types.Part` values, and lists are clipped using `strategy` (`head`, `tail`, or `head_tail`) with an explicit `... [clipped N chars; original M chars] ...` marker. Media `types.Part` payloads (`inline_data`/`file_data`) are preserved untouched outside the text budget.
3. **Many-keys fallback:** If a dict has so many keys that per-field clipping cannot fit under `max_chars`, the plugin falls back to a bounded preview dict (`clipped`, `original_chars`, preserved status/error keys, any top-level or depth-1 media `types.Part`s under `_preserved_media`, and a JSON-escaping-aware `output` preview).
4. **Optional artifact offload:** When `save_to_artifact=True` and the serialized payload is within `max_artifact_bytes` (default 20 MB), the full unclipped JSON (with metadata summaries for media `types.Part`s) is saved via `tool_context.save_artifact(...)` as `clipped_<tool_name>_<call_id>.json`, and `_clipped_artifact` and `_clipped_hint` are attached within the `max_chars` budget. If no `ArtifactService` is configured or the payload exceeds `max_artifact_bytes`, the plugin logs a warning and still returns the clipped output.

## Configuration options

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `max_chars` | `int` | `20_000` | Maximum serialized character budget for a tool result before clipping triggers (keyword-only). |
| `strategy` | `"head" \| "tail" \| "head_tail"` | `"head_tail"` | Which portion of oversized strings and lists to keep. |
| `head_ratio` | `float` | `0.5` | Fraction of kept characters allocated to the head when `strategy="head_tail"`. |
| `tool_names` | `Collection[str] \| None` | `None` | Optional allowlist of tool names to clip (`None` clips all non-excluded tools). |
| `excluded_tool_names` | `Collection[str] \| None` | `None` | Optional denylist of tool names to never clip. Automatically includes `"load_artifacts"` when `save_to_artifact=True`. |
| `save_to_artifact` | `bool` | `False` | Save the full unclipped JSON payload to `ArtifactService` and attach its filename to the clipped result. |
| `max_artifact_bytes` | `int \| None` | `20 * 1024 * 1024` | Max UTF-8 byte size for `save_artifact` (`None` disables the cap). |
| `name` | `str` | `"tool_output_clipping_plugin"` | Plugin instance name. |

## Plugin ordering and callbacks

Returning a non-`None` dict from `after_tool_callback` short-circuits **both** later plugins **and every agent-level `after_tool_callback`** regardless of plugin registration order. Register `ToolOutputClippingPlugin` **after** plugins that need unclipped tool outputs (such as `ReflectAndRetryToolPlugin` or `ModelArmorPlugin`), and note that agent-level redaction, logging, or state callbacks are skipped whenever a result is clipped.

When using `MultimodalToolResultsPlugin`, register `ToolOutputClippingPlugin` **before** it so oversized text-only `types.Part` or `list[Part]` results are clipped before `MultimodalToolResultsPlugin` stores them in state and re-attaches them unclipped in `before_model_callback` (bare media `Part`s and within-budget results still pass through untouched).

## Limitations

- **`load_artifacts` re-injection size:** When the model calls `load_artifacts`, `LoadArtifactsTool.run_async` returns a small status dict and injects the saved artifact **in full, unclipped** via `process_llm_request` (bypassing `after_tool_callback`), and its built-in instruction encourages reloading before related answers. To bound what gets re-injected, configure `LoadArtifactsTool(process_artifact=...)` (note that a custom `process_artifact` callback bypasses `as_safe_part_for_llm` safety conversion).
- **Non-dict tool returns in workflows / `skip_summarization`:** When a tool returns a bare `str`, `list`, `tuple`, or text-only `types.Part` and clipping triggers, this plugin normalizes the clipped result to `{"result": ...}` (with a `list` under `"result"` for bare tuples). For tools used directly as workflow nodes (which do not normalize tool outputs to dicts) this changes the returned Python type from `str`/`list`/`tuple`/text-only `types.Part` to `dict`, and on `AgentTool`/`NodeTool` with `skip_summarization=True` it turns plain display text into a JSON string. Additionally, oversized bare `list`/`tuple` results containing media nested one level down include a top-level `_preserved_media` key on the normal clipping path; `LlmAgent` strips it during multimodal extraction, while tools used directly as workflow nodes or `skip_summarization=True` display paths observe that key as-is.
- **Base64-returning tools:** `ComputerUseTool` is skipped automatically so base64 PNG screenshots are not corrupted. Other custom tools that return raw base64 blobs inside JSON strings should be added to `excluded_tool_names`.
