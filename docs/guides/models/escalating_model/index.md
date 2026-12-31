# EscalatingModel

`EscalatingModel` tries an ordered cascade of models from cheapest to strongest
and promotes a request to the next tier when deterministic output checks or
transient errors indicate the current tier fell short. It subclasses `BaseLlm`,
so any agent accepts it wherever a single model goes.

## Introduction

Fast, inexpensive models handle most routine agent turns well, but occasionally
emit malformed function calls, invalid JSON against an output schema, provider
error codes, or answers that fail domain validation. Running every turn on a
flagship model eliminates those failures at higher cost and latency, while
retrying the same cheap model often reproduces the same mistake.

`EscalatingModel` lets you start on a cheaper tier and escalate to stronger
models only when needed. Because it is a `BaseLlm`, `LlmAgent` and the flow
invoke it through `generate_content_async` without special wiring, and the tier
that produced the accepted response is the one recorded on the request and
trace.

It focuses strictly on deterministic, single-turn escalation. Availability
failover across peer endpoints belongs in `FallbackModel`, and mid-turn advisor
calls belong in `ModelConsultTool`.

## Get started

Provide `models` ordered from the cheapest or fastest tier to the strongest
flagship tier.

```python
from google.adk.agents import LlmAgent
from google.adk.models import EscalatingModel

agent = LlmAgent(
    name='tiered_agent',
    model=EscalatingModel(
        models=['gemini-2.5-flash', 'gemini-2.5-pro'],
    ),
    instruction='Answer the user accurately and call tools when required.',
)
```

Entries can be model instances rather than names when a tier needs custom
settings such as retry options or a different provider:

```python
from google.adk.models import EscalatingModel
from google.adk.models.google_llm import Gemini
from google.genai import types

EscalatingModel(
    models=[
        Gemini(
            model='gemini-2.5-flash',
            retry_options=types.HttpRetryOptions(attempts=2),
        ),
        'gemini-2.5-pro',
    ],
)
```

## How it works

Each entry of `models` resolves lazily on first use, either keeping a `BaseLlm`
instance directly or building a string entry once through `LLMRegistry.new_llm`.
Because resolution happens on demand, declaring a stronger tier from another
provider does not import that provider SDK unless a turn escalates to it.

For every tier before the last, `EscalatingModel` captures a snapshot of the
mutable parts of `LlmRequest` before calling the delegate and buffers the
candidate turn until the completed responses arrive. Buffering prevents partial
streaming fragments from reaching the caller if the candidate fails validation
and the turn moves to the next tier. Once the completed response passes every
check, the caller receives all buffered responses for that turn in order and the
successful tier's request updates remain in place.

When a non-final tier fails validation or raises a pre-yield retriable HTTP
error, the request rolls back to the snapshot, `LlmRequest.model` switches to
the next tier, and the cascade continues. On the final tier, no higher tier
exists, so `EscalatingModel` streams chunks directly to the caller to preserve
time-to-first-token latency and logs a warning if validation still flags the
completed response.

## Configuration options

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `models` | `list[str \| BaseLlm]` | required | Ordered tiers from cheapest to strongest. |
| `escalate_on_finish_reasons` | `frozenset[types.FinishReason]` | `{FinishReason.MALFORMED_FUNCTION_CALL}` | Finish reasons that trigger escalation. |
| `escalate_on_error_codes` | `bool` | `True` | Escalate when `error_code` is set. |
| `validate_output_schema` | `bool` | `True` | Escalate on invalid JSON or schema output. |
| `retriable_status_codes` | `frozenset[int]` | `{429, 500, 502, 503, 504, 529}` | HTTP statuses that trigger escalation. |
| `validator` | `EscalationValidator \| None` | `None` | Custom sync or async response check. |

`models` requires at least one entry. The first entry supplies `capabilities`
and sets the derived `model` attribute; passing `model` directly to the
constructor raises a validation error because the cascade selects the active
model per tier.

`escalate_on_finish_reasons` inspects `finish_reason` on the completed candidate
response. By default it escalates on `FinishReason.MALFORMED_FUNCTION_CALL` so a
smaller model that struggles with tool-call syntax hands the turn to a stronger
model.

`escalate_on_error_codes` escalates whenever the completed `LlmResponse` has a
non-`None` `error_code`. Set it to `False` if you prefer the agent or error
callbacks to inspect provider error responses from the initial tier directly.

`validate_output_schema` checks text responses when `llm_request.config` defines
`response_schema` or `response_json_schema` and no completed response in the
turn contains function calls. When `response_schema` is a `pydantic.BaseModel`
subclass, the text is validated with `model_validate_json`; for parameterized
schema types such as `list[MyModel]`, it validates with `pydantic.TypeAdapter`;
and for raw dict or JSON schema configs, the text is parsed with `json.loads`.

`retriable_status_codes` escalates when a non-final tier raises an HTTP error
carrying one of the configured status codes before yielding any response. It
uses the same defaults and `408` exclusion as `FallbackModel`.

`validator` accepts a synchronous or asynchronous callable receiving
`(llm_request, llm_response)`. Returning `True` or `None` accepts the response,
while returning `False` or a non-empty reason string triggers escalation.

## Advanced applications

Use a custom validator when acceptance depends on application-specific rules
beyond JSON syntax or finish reasons, such as requiring tool calls or rejecting
empty answers.

```python
from google.adk.agents import LlmAgent
from google.adk.models import EscalatingModel
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse


def require_citations(
    llm_request: LlmRequest,
    llm_response: LlmResponse,
) -> bool | str:
  del llm_request
  text = ''.join(
      part.text
      for part in (llm_response.content.parts if llm_response.content else [])
      if part.text and not part.thought
  )
  if '[source]' not in text:
    return 'missing required citation marker'
  return True


agent = LlmAgent(
    name='cited_agent',
    model=EscalatingModel(
        models=['gemini-2.5-flash', 'gemini-2.5-pro'],
        validator=require_citations,
    ),
)
```

Asynchronous validators work identically, which allows checking against an
in-memory index or verifier before accepting a cheaper tier's response. You can
also place a `FallbackModel` inside `models` when a single tier spans multiple
equivalent endpoints for availability.

## Limitations

`EscalatingModel` is experimental. It is enabled by default and emits a one-time
warning at construction; setting `ADK_DISABLE_ESCALATING_MODEL` disables it and
causes construction to raise `RuntimeError`.

Non-final tiers must buffer their turn until the completed response is
available, so streaming time-to-first-token applies only once execution reaches
the final tier.

Live bidirectional connections via `connect` delegate directly to `models[0]`
because real-time audio and text streams cannot be buffered or replayed for
output-quality escalation.

`capabilities` always reports the first tier's capabilities because the agent
flow builds the request before any model call runs. Keep tiers compatible with
the tools and output schemas configured on the agent.

## Related samples

None yet. See the [FallbackModel guide](../fallback_model/index.md) for pure
availability failover across equivalent models.
