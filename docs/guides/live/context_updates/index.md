# Live context updates

ADK updates the system instruction and tools of a live session while the
connection is open. It rebuilds them when session state changes or a model turn
ends, and sends the fields that changed.

## Introduction

A non-live `LlmAgent` builds its system instruction and tools before each model
call. A live session sends them once, when the connection opens. Live context
updates send later changes to the open connection, so the following patterns
work in a live session:

- A tool sets state, and a toolset lists different tools for the new state.
- The application sets state that an instruction reads, such as the language of
  the conversation.
- An instruction provider returns a different instruction.

The model must support updates on an open connection. With Gemini, ADK sends
updates to Gemini 3.x Live models. [Limitations](#limitations) describes the
behavior with other models.

## Get started

This example defines a phone banking agent. The instruction reads the
`language` state key. The toolset lists `verify_identity` until the caller is
verified, and `get_balance` after:

```python
from google.adk.agents.llm_agent import LlmAgent
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.tools.base_toolset import BaseToolset
from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.tool_context import ToolContext


def verify_identity(code: str, tool_context: ToolContext) -> dict:
  """Verifies the caller with their one-time code."""
  verified = code == '0000'
  if verified:
    tool_context.state['verified'] = True
  return {'verified': verified}


def get_balance() -> dict:
  """Returns the caller's account balance."""
  return {'balance': 1250.0}


class AccountTools(BaseToolset):
  """Offers verify_identity before verification and get_balance after."""

  def __init__(self):
    super().__init__(disable_invocation_cache=True)
    self._verify_identity = FunctionTool(verify_identity)
    self._get_balance = FunctionTool(get_balance)

  async def get_tools(self, readonly_context: ReadonlyContext | None = None):
    if readonly_context and readonly_context.state.get('verified'):
      return [self._get_balance]
    return [self._verify_identity]


root_agent = LlmAgent(
    name='bank_agent',
    instruction='You are a bank phone assistant. Reply in {language?}.',
    tools=[AccountTools()],
)
```

The agent runs with `Runner.run_live` and needs no other setup. When
`verify_identity` sets `verified`, ADK sends the new tool list before the
tool's response.

A toolset whose tools change during a session should set
`disable_invocation_cache=True`. By default, a toolset lists its tools once per
invocation, and a live session is one invocation. Without the flag, the toolset
returns the tools from its first listing for the whole session.

## Configuration options

Live context updates are on by default. `RunConfig.enable_live_context_updates`
turns them off:

```python
from google.adk.agents.run_config import RunConfig

run_config = RunConfig(enable_live_context_updates=False)
```

When the option is off, the model keeps the system instruction and tools from
the start of the run.

## How it works

ADK rebuilds the system instruction and tools from the agent and the current
session, in the same way as when the connection opens. It compares the result
with what the model has, and sends the fields that changed. When nothing
changed, it sends nothing.

### When ADK rebuilds

ADK checks before it sends each request to the model, such as a user message,
an audio chunk, or a tool response. It rebuilds if either of the following
happened since the last check:

- Session state changed.
- A model turn ended, or the user interrupted the model.

A turn end covers changes that do not go through session state, such as an
instruction provider that reads an external service.

ADK does not rebuild on every request. A rebuild runs every instruction provider
and lists every toolset, and audio chunks arrive many times a second.

### Order of updates

Each update reaches the model before the request that depends on it:

| The change comes from | The model gets the update |
| :--- | :--- |
| A tool that sets state | Before the tool's response. |
| A `LiveRequest` with `state_delta` and content | Before the content. |
| A `LiveRequest` with only `state_delta` | When ADK processes the request. |
| The end of a model turn | Before the next request. |

### What a rebuild includes

A rebuild includes what ADK adds to the system instruction and tools when the
connection opens: the agent's `instruction`, tools and toolsets, instructions
from tools, agent transfer targets, loaded skills, and what planners add. When
a toolset fails to list its tools, the rebuild leaves them out, as it does when
the connection opens.

An update invalidates the Gemini prompt cache.

## Advanced applications

The following sections cover changes that do not come from a tool.

### Change the context from the application

The application sends a state change on the live request queue. The request
needs no other fields:

```python
from google.adk.live import LiveRequest

queue.send(LiveRequest(state_delta={'language': 'French'}))
```

A request that carries a state change and content applies the state change
first. ADK saves the state change, sends the update, and then sends the
content:

```python
queue.send(LiveRequest(content=content, state_delta={'language': 'French'}))
```

### Change the instruction from an instruction provider

An instruction provider can return a different instruction while session state
stays the same. ADK runs the provider at the end of each model turn and sends
the instruction if it changed:

```python
from datetime import datetime

from google.adk.agents.readonly_context import ReadonlyContext


def instruction(context: ReadonlyContext) -> str:
  if datetime.now().hour < 12:
    return 'Greet callers with good morning.'
  return 'Greet callers with good afternoon.'
```

A provider that returns a different string for the same inputs, such as one
that includes the current time to the second, causes an update after every turn.

### Support context updates in a custom connection

A connection for another model subclasses `BaseLlmConnection`. It supports
context updates by overriding `send_context_update`:

```python
from google.adk.models.base_llm_connection import BaseLlmConnection
from google.genai import types


class MyConnection(BaseLlmConnection):

  async def send_context_update(
      self,
      *,
      system_instruction: str | None = None,
      tools: types.ToolListUnion | None = None,
  ) -> None:
    # Replaces the instruction or tools on the open connection. A field set to
    # None keeps its current value.
    ...
```

ADK passes only the fields that changed. An override should raise
`RuntimeError` for models that do not support updates, which marks the
connection as unable to update the context in place.

## Limitations

Live context updates have the following limitations:

- **Unsupported models.** When the connection cannot update the context in
  place, ADK logs a warning and stops sending updates on that connection. The
  model keeps the system instruction and tools from the start of the run,
  including across reconnects. The next `run_live` call builds them from the
  current session. With Gemini, this applies to models other than 3.x Live.
  Until an update fails, ADK still rebuilds at each turn end and state change,
  which runs instruction providers and tools such as `load_artifacts`. Set
  `enable_live_context_updates=False` to turn off rebuilds on these models.
- **Custom request processors.** When the agent's flow has request processors
  that ADK does not provide, ADK sends no updates and logs this at info level.
  A rebuild cannot rerun them, so an update would drop what they add.
- **`static_instruction`.** When an agent sets `static_instruction`, ADK sends
  the agent's `instruction` as conversation content, not as part of the system
  instruction. The model receives that content once, when the connection opens.
  Later changes to `instruction` do not reach the model. An agent whose
  instruction changes during a live session should set `instruction` without
  `static_instruction`.
- **Code executors.** A rebuild leaves out what a code executor adds at
  connect, so the first update removes it on a model that takes updates.
- **CFC.** When `RunConfig.support_cfc` is `True`, ADK sends no updates.
- **`before_model_callback`.** In a live session, the callback receives a
  read-only copy of the request, as described in
  [Live model callbacks](../../flows/llm_flows/base_llm_flow/live_model_callbacks.md).
  Changes it makes to the system instruction or tools do not reach the model.
- **Changes outside session state.** A change that does not go through session
  state reaches the model at the end of the current model turn.
