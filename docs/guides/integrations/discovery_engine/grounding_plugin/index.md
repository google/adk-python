# GroundingPlugin

`GroundingPlugin` verifies each final model response against facts you provide and attaches citations to the response. `CheckGroundingClient` performs the verification with the Discovery Engine [CheckGrounding API](https://cloud.google.com/generative-ai-app-builder/docs/check-grounding).

## Introduction

A model can state things that no source supports. Grounding verification checks a response against facts, such as the documents a tool retrieved to answer the question, reports which claims those facts support, and returns citations that point back to the supporting facts.

The integration has two parts. `GroundingPlugin` is a `BasePlugin` subclass that collects the facts for each conversation and runs a check in `after_model_callback`. `CheckGroundingClient` calls the CheckGrounding API and maps its answer onto ADK `GroundingMetadata`. The plugin depends only on the `GroundingClient` protocol, so you can supply another backend.

## Get started

Install the dependency:

```shell
pip install 'google-adk[gcp]'
```

Create the plugin, have the agent's tools register the facts they retrieve, and add the plugin to an `App`:

```python
from google.adk.agents import LlmAgent
from google.adk.apps import App
from google.adk.integrations.discovery_engine import Fact
from google.adk.integrations.discovery_engine import GroundingPlugin
from google.adk.tools.tool_context import ToolContext

plugin = GroundingPlugin()


def lookup_policy(topic: str, tool_context: ToolContext) -> str:
  """Looks up a company policy."""
  text = "Employees receive 16 weeks of paid parental leave."
  plugin.register_fact(
      Fact(
          text=text,
          title="Employee handbook",
          link="https://example.com/handbook#leave",
      ),
      context=tool_context,
  )
  return text


agent = LlmAgent(
    name="policy_assistant",
    instruction="Answer questions about company policy.",
    tools=[lookup_policy],
)

app = App(name="policy_app", root_agent=agent, plugins=[plugin])
```

Each final text response from the agent now carries `grounding_metadata` with the facts it cites and the claims they support. A fact a tool registers applies to the rest of that session, and only to that session. The plugin uses a `CheckGroundingClient` for the project in `GOOGLE_CLOUD_PROJECT`, with Application Default Credentials. Pass `client=` to set the project or other options.

## How it works

The plugin acts in `after_model_callback`. It skips streamed partial responses, because citation offsets computed against incomplete text would not match the final text, it skips responses that call a tool, because they are not the final answer, and it skips responses with no text. For any other response, it sends the response text, without thought parts, and the facts to the client.

When the check succeeds and cites at least one fact, the plugin adds the returned citations to the response's `grounding_metadata`. An answer that cites nothing gets no metadata. Metadata the model attached itself, such as results from its own Google Search, is kept, and the check's citations follow it. Each grounding support names a segment of the response, by the index of the part it falls in and byte offsets within that part, along with the indices of the facts that support it and a confidence score for each fact. A claim that spans two parts becomes one support per part. When the API scores the claim, the score is the claim's own score. Otherwise it is the answer-level support score, and it is left unset when the API returns neither.

A failed check leaves the response unchanged. `CheckGroundingClient` reports errors returned by the API through the result's status, including `REJECTED_TOO_LONG` for answers over the API's token limit. The plugin also catches any other error the client raises, such as missing credentials, logs it as a warning and reports it as `API_ERROR`, so a verification problem never fails the turn.

The plugin splits a `Fact` whose text is longer than the client's `limits.max_fact_chars` into chunks at paragraph, line, sentence or word boundaries. A fact with the same `id` as an earlier one replaces it. Without an `id`, the ID is a hash of the text, title, link and attributes, so the same fact registered twice is kept once. The API evaluates at most `limits.max_facts` chunks per check, so `register_fact` raises `ValueError` for a single fact that needs more, and so does construction when the facts passed to it need more in total.

### Fact scopes

`register_fact` keeps a fact for one session by default. Pass a `FactScope` to keep it for one invocation instead, and pass facts that every user shares to the constructor:

| Source | Checked against | Stored in |
| :--- | :--- | :--- |
| `facts=` at construction | Every response, in every session | Plugin memory |
| `FactScope.SESSION` | Responses in one session | The session's state, one entry per fact |
| `FactScope.TURN` | Responses in one invocation | The invocation's temporary session state, one entry per fact |

A check sends turn facts first, then session facts, then the constructor's facts, and stops at `limits.max_facts` chunks, so the facts most specific to the conversation are always included. A fact present in two places is sent once.

Use `FactScope.TURN` for data that goes stale, such as stock levels:

```python
from google.adk.integrations.discovery_engine import FactScope


def check_inventory(sku: str, tool_context: ToolContext) -> str:
  """Checks how many units of a product are in stock."""
  text = f"{sku} has 2 units in stock."
  plugin.register_fact(
      Fact(text=text), scope=FactScope.TURN, context=tool_context
  )
  return text
```

Facts that hold for every user, such as a public policy, can be passed once when the plugin is built:

```python
plugin = GroundingPlugin(
    facts=[Fact(text="The office is closed on public holidays.")]
)
```

When a scope holds more than `limits.max_facts` chunks, its oldest facts are dropped. `delete_fact(fact_id, context=...)` removes a fact from the session and turn facts, and `clear_facts(scope, context=...)` empties one scope. Facts passed to the constructor cannot be deleted.

Session facts live in session state, so every replica that serves the session sees them, and persistent session services keep them across restarts. Each fact has its own state entry, so tools and sub-agents that register facts at the same time do not overwrite each other, and an event stores only the fact it added. Session state cannot drop a key, so a deleted or evicted fact leaves an empty entry behind.

Turn facts live in `temp:` session state, which ADK keeps only for the current invocation and never saves, so they disappear when the run ends, even if it fails or is cancelled. Sub-agents with `mode='single_turn'` share their caller's turn facts. An `AgentTool` runs its agent in a separate session whose `temp:` state does not flow back, so turn facts registered inside it apply only to that agent's answers; register them with `FactScope.SESSION` to ground the caller's answer too.

## Configuration options

`GroundingPlugin` takes the following options:

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `client` | `GroundingClient` | `CheckGroundingClient()` | Backend that performs the check. |
| `facts` | `Sequence[Fact]` | `()` | Facts every response is checked against, in every session. |
| `on_result` | `OnResult` | `None` | Hook called with each check's result. |
| `agent_names` | `Set[str]` | `None` | Agents whose responses are checked. `None` checks every agent, including sub-agents. |
| `name` | `str` | `'grounding_plugin'` | Name of this plugin instance. |

### OnResult

`on_result` receives the callback context, the response with any citations already attached, and the `GroundingResult`. It runs for every final text response, including checks skipped because there are no facts and checks that failed, so it can apply a policy such as replacing an unsupported answer. Return `None` to keep the response, or an `LlmResponse` to replace it. A replacement skips later plugins and agent callbacks, as a response returned from `after_model_callback` does.

### CheckGroundingClient

`CheckGroundingClient` takes the following options:

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `project_id` | `str` | `GOOGLE_CLOUD_PROJECT` | Google Cloud project of the grounding config. |
| `location` | `str` | `'global'` | Location of the grounding config. |
| `grounding_config` | `str` | `'default_grounding_config'` | Name of the grounding config resource. |
| `citation_threshold` | `float` | `0.6` | Minimum confidence, from 0 to 1, for a fact to be cited. |
| `enable_claim_level_score` | `bool` | `True` | Whether the API scores each claim. |
| `limits` | `GroundingLimits` | API limits | Maximum facts per check and characters per fact. |
| `client` | `GroundedGenerationServiceAsyncClient` | `None` | Pre-built API client, for example with custom credentials. |

A higher `citation_threshold` cites fewer facts, each with stronger support. A regional `location` sends requests to that region's endpoint. Leave `limits` at its default unless your grounding config enforces different limits.

## Advanced applications

### Replace unsupported answers

Use `on_result` to return a fallback when the facts support too little of an answer. An answer with no checkable claims, such as a greeting, has no claims to hold to the threshold:

```python
from google.adk.integrations.discovery_engine import GroundingPlugin
from google.adk.models.llm_response import LlmResponse
from google.genai import types


def enforce_grounding(*, callback_context, llm_response, grounding_result):
  score = grounding_result.support_score
  if grounding_result.num_claims and score is not None and score < 0.5:
    return LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part(text="I could not verify that answer.")],
        )
    )
  return None


plugin = GroundingPlugin(on_result=enforce_grounding)
```

### Use a custom GroundingClient

Pass any object that implements `GroundingClient`: a `limits` property, an async `check_grounding_async(*, answer_candidate, facts)` that returns a `GroundingResult`, and an async `close()`. A client you pass in stays open when the runner closes, so you can share it; close it yourself. The plugin closes only the default client it creates.

## Limitations

- The plugin is experimental and its API may change between releases. The `CHECK_GROUNDING` feature is on by default, so the first construction logs a one-time experimental warning, and construction raises `RuntimeError` when the feature is disabled.
- Structured output (`output_schema`) is not prose, so it is not a good fit for claim-level grounding. With tools, ADK returns it through a `set_model_response` function call, which the plugin does not check.
- `AgentTool` passes the parent's plugins to the wrapped agent by default, so each sub-agent answer gets its own check, and its own API call, before the parent answers. To check only some agents, pass their names as `agent_names`, for example `GroundingPlugin(agent_names={'assistant'})`. This also works for sub-agents that run in the parent's session, which `AgentTool(include_plugins=False)` does not cover, and keeps your other plugins running in the sub-agent.
- When the agent has a tool with `propagate_grounding_metadata=True`, such as `GoogleSearchAgentTool`, ADK replaces the response's grounding metadata with that tool's after the plugin runs. The check's citations then reach your application only through `on_result`.
