# ToolResultContextPlugin

`ToolResultContextPlugin` keeps oversized tool results from flooding the model's context window. It saves any tool result larger than a configured token limit through the artifact service and shows the model a short stub with a preview instead.

## Introduction

A single tool call can return far more data than the model needs to read. A web fetch, a database query, an OpenAPI call or an MCP tool can easily return tens of thousands of tokens. ADK stores that result in the session as the function response, and every later model call in the session sends it again. The cost and latency of each request grow with it, and a few large results can push a request past the model's input limit.

Events compaction does not help with a result that has just arrived. Token-threshold compaction summarizes older events and always keeps the most recent ones as they are, so the newest oversized result still reaches the model in full. When compaction does summarize a tool result, the summary keeps only the beginning of it and the rest cannot be recovered.

`ToolResultContextPlugin` handles the result when it is produced. A result above the limit is saved in full as an artifact of the session, and the function response the model sees becomes a stub that names that artifact. Nothing is summarized, no extra model call is made, and the complete result stays retrievable. The plugin works the same way for every tool, including MCP, OpenAPI and third-party tools that have no output limit of their own.

## Get started

Register the plugin on your `App`. In this example, any result of `search_orders` above 4,000 estimated tokens, the default limit, is offloaded. The runner needs an artifact service, which `InMemoryRunner` provides.

```python
from google.adk.agents import LlmAgent
from google.adk.apps import App
from google.adk.plugins import ToolResultContextPlugin


def search_orders(query: str) -> dict:
  """Searches the order database."""
  ...


agent = LlmAgent(
    name="orders_agent",
    instruction="Answer questions about customer orders.",
    tools=[search_orders],
)

app = App(
    name="orders_app",
    root_agent=agent,
    plugins=[ToolResultContextPlugin()],
)
```

When `search_orders` returns a large result, the model receives a function response like the following, and the session stores the same stub:

```python
{
    "status": "offloaded",
    "result_id": "tool_result_search_orders_adk-5f0c1d2e.json",
    "original_tokens": 31204,
    "preview": '{"orders": [{"id": 1, ...\n...\n... "total": 18.5}]}',
    "message": "The result of search_orders was about 31204 tokens, too large to include, so only a preview is shown. The full result was saved as the artifact 'tool_result_search_orders_adk-5f0c1d2e.json'.",
}
```

## How it works

The plugin acts in `on_event_callback`, after the tool and every tool callback have run and before the function response event is saved to the session. Agent and plugin `after_tool_callback`s therefore still receive the complete result, and the size the plugin measures is the size of the final function response.

For each function response in the event, the plugin serializes the response payload as JSON and estimates its size at four characters per token. Token-threshold events compaction uses the same heuristic, so both features agree on how large a result is. A result above the limit for its tool is saved through the invocation's artifact service as a text artifact of the current session, and its function response is replaced by a stub with these keys:

| Key | Meaning |
| :--- | :--- |
| `status` | `offloaded` when the result was saved, `truncated` when there was nowhere to save it. |
| `result_id` | The artifact holding the full JSON result. Present only when `status` is `offloaded`. |
| `original_tokens` | The estimated size of the full result. |
| `preview` | The beginning and the end of the serialized result, joined by `...`. |
| `message` | A sentence telling the model what happened and where the full result is. |

The stub keeps the function call's `id` and `name`, so every function call still has its matching response. Only the response payload changes. Media parts that a tool returned alongside its result stay attached to the response.

The artifact is named after the tool and the function call id, such as `tool_result_search_orders_adk-5f0c1d2e.json`. The call id is unique per call, so parallel calls and later calls of the same tool never overwrite each other. The event's `actions.artifact_delta` records the new artifact, the same way it records an artifact that a tool saves itself, so the artifact appears wherever your application lists the session's artifacts.

The plugin leaves the following function responses as they are:

* Responses of tools listed in `exclude_tools`.
* Responses that report an error through an `error` key, unless `offload_errors` is set.
* Responses of the client function calls ADK reads back itself: `adk_request_credential`, `adk_request_confirmation` and `adk_request_input`.
* Responses that more chunks will follow, marked with `will_continue`.
* Results that the caller posts back to the runner for a long-running tool, because those are the caller's own message.
* Partial events, which are streamed fragments that are never saved.

When the invocation has no artifact service, the plugin cannot keep the full result. It replaces the result with its preview, sets `status` to `truncated` and logs a warning once. When saving the artifact fails, the plugin logs a warning and keeps the full result in the function response, because an oversized result is better than a lost one.

## Configuration options

Pass a `ToolResultContextConfig` to the plugin to change its behavior. Its `offload` field holds an `OffloadPolicy`.

```python
from google.adk.plugins import OffloadPolicy
from google.adk.plugins import ToolResultContextConfig
from google.adk.plugins import ToolResultContextPlugin

plugin = ToolResultContextPlugin(
    config=ToolResultContextConfig(
        offload=OffloadPolicy(
            max_result_tokens=2_000,
            preview_tokens=300,
            per_tool_max_result_tokens={"run_sql": 8_000},
            exclude_tools=["get_user_profile"],
        )
    )
)
```

### ToolResultContextConfig

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `offload` | `OffloadPolicy \| None` | `OffloadPolicy()` | When and how oversized results are moved into artifacts. `None` turns offloading off. |

### OffloadPolicy

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `max_result_tokens` | `int` | `4000` | Results estimated above this many tokens are offloaded. |
| `preview_tokens` | `int` | `500` | How much of an offloaded result stays inline as a preview. |
| `per_tool_max_result_tokens` | `dict[str, int]` | `{}` | Limits for individual tools, keyed by tool name. |
| `exclude_tools` | `frozenset[str]` | `frozenset()` | Tools whose results are never offloaded. |
| `offload_errors` | `bool` | `False` | Whether results that report an error are offloaded too. |

`max_result_tokens` applies to every tool that `per_tool_max_result_tokens` does not name. A lower limit keeps more of the context free for the conversation, at the cost of the model seeing less of each result directly. Pick a limit above the size of the results your agent needs to read in full, such as a short record lookup.

`preview_tokens` sets the size of the preview. The preview is split between the beginning and the end of the serialized result, because the beginning usually shows the shape of the data and the end shows its last entries and any totals. Set it to `0` to leave no preview. The value has to be smaller than every limit, because a preview as large as the limit would make the stub as large as the result it replaces.

`per_tool_max_result_tokens` sets a different limit for the tools it names. Use it for a tool whose large results the model has to read in full, such as a SQL tool whose rows the model summarizes, or to offload a noisy tool earlier than the rest.

`exclude_tools` keeps every result of the named tools inline, whatever its size. Use it for a tool whose output the model must always see completely.

`offload_errors` decides what happens to a result that holds an `error` key. Such results stay inline by default, because the model usually needs the whole message to recover from the failure. Set it to `True` when a tool can return very long error output, such as a full stack trace.

## Limitations

* Sizes are estimated at four characters per token rather than counted with the model's tokenizer, so the actual token count of a result can differ from the limit by a noticeable margin, especially for text in scripts other than Latin.
* ADK stops calling `on_event_callback` on later plugins once one plugin returns an event. Register this plugin after any plugin whose `on_event_callback` must see every event, such as a logging plugin.
* In live, bidirectional streaming runs, ADK sends a tool result to the model as soon as the tool finishes, before the plugin sees the event, so the model there still receives the full result.
* Only the JSON payload of a function response is measured and offloaded. Media parts that a tool returns alongside its result are left in place.
* The stub replaces the result in the session too, so the full result is available only from its artifact. Code that reads tool results back from session events sees the stub.
