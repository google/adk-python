# FileUriPolicy

`FileUriPolicy` controls which file URIs received over A2A may reach the model.

## Why set a policy

A model backend fetches a `FileData` URI using the agent's own credentials rather than the caller's credentials. A URI chosen by an untrusted caller or a remote agent can otherwise read storage objects the agent can access. When no policy is set, file URIs pass through unchanged. A later release will deny them by default, so set a policy now.

## Get started

Allow a trusted bucket prefix on an A2A server by setting `file_uri_policy` on `A2aAgentExecutorConfig`.

```python
from google.adk.a2a.converters import FileUriPolicy
from google.adk.a2a.executor.a2a_agent_executor import A2aAgentExecutor
from google.adk.a2a.executor.config import A2aAgentExecutorConfig

executor = A2aAgentExecutor(
    runner=runner,
    config=A2aAgentExecutorConfig(
        file_uri_policy=FileUriPolicy.allow_prefixes('gs://shared-bucket/inbox/'),
    ),
)
```

Apply a policy to files returned by a remote agent by setting `file_uri_policy` on `A2aRemoteAgentConfig`.

```python
from google.adk.a2a.agent.config import A2aRemoteAgentConfig
from google.adk.a2a.converters import FileUriPolicy
from google.adk.agents.remote_a2a_agent import RemoteA2aAgent

remote = RemoteA2aAgent(
    name='partner_agent',
    agent_card=card,
    config=A2aRemoteAgentConfig(
        file_uri_policy=FileUriPolicy.allow_prefixes('gs://shared-bucket/outbox/'),
    ),
)
```

## Public API

| Symbol | Role |
| :--- | :--- |
| `FileUriPolicy` | Immutable policy evaluated on incoming A2A file URIs. |
| `FileUriContext` | Dataclass carrying `uri`, `mime_type`, and `name` for predicate checks. |
| `DisallowedAction` | Enum selecting `PLACEHOLDER`, `DROP`, or `REJECT` for disallowed URIs. |
| `DisallowedFileUriError` | Exception raised by a converter when `DisallowedAction.REJECT` triggers. |
| `make_a2a_part_converter` | Factory returning an A2A-to-GenAI part converter bound to a policy. |
| `is_file_uri_placeholder` | Tells whether a GenAI part is the text that replaced a blocked file URI. |

## Policy constructors and actions

`FileUriPolicy()` with no arguments admits no file URIs. Every prefix passed to `FileUriPolicy.allow_prefixes` requires a scheme, an authority, no query or fragment, and a trailing `/`. Never-safe URIs, including `file:`, `data:`, `javascript:`, `ftp:`, `jar:`, loopback or IP-literal hosts, the cloud metadata host, userinfo, and dot-segment traversals, are denied under every policy, including `FileUriPolicy.allow_all()`.

```python
from google.adk.a2a.converters import DisallowedAction
from google.adk.a2a.converters import FileUriContext
from google.adk.a2a.converters import FileUriPolicy
from google.adk.a2a.converters import make_a2a_part_converter

policy = FileUriPolicy(
    allowed_prefixes=('gs://shared-bucket/inbox/',),
    predicate=lambda ctx: ctx.mime_type == 'image/png' and ctx.uri.startswith('https://cdn.example.com/'),
    on_disallowed=DisallowedAction.REJECT,
)

converter = make_a2a_part_converter(policy)
```

- `DisallowedAction.PLACEHOLDER` replaces the file part with a text note naming the file and MIME type without echoing the URI. File URIs nested inside `FunctionResponse.parts` are stripped.
- `DisallowedAction.DROP` omits the file part and leaves the remaining parts intact. If every part in a caller message is dropped, `Runner` raises `ValueError` for the empty message.
- `DisallowedAction.REJECT` fails an inbound server request with an A2A invalid-params error before the agent runs (on `a2a-sdk` 1.x the SDK persists a failed task record, including flipping a paused `input-required` task to failed, before surfacing the error). On remote agent responses, rejected parts are skipped.

Setting both `file_uri_policy` and a custom `a2a_part_converter` on a config raises `ValueError`. A custom converter that wants policy enforcement calls `convert_a2a_part_to_genai_part(part, file_uri_policy=policy)` or delegates to `make_a2a_part_converter(policy)`. The policy applies on A2A ingress and does not rewrite `FileData` parts already persisted in earlier session history.

## Related guides

- [A2aAgentExecutor](../../executor/a2a_agent_executor/index.md)
- [A2aRemoteAgentConfig](../../agent/config/index.md)
