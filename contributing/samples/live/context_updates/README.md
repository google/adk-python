# Live context updates

## Overview

A live agent whose instruction and tools change during the session. The model
gets the new instruction and tools without a reconnect.

| The change comes from               | Instruction                           | Tools                                                            |
| :---------------------------------- | :------------------------------------ | :--------------------------------------------------------------- |
| A tool that sets state              | `set_language` sets `language`.       | `verify_identity` sets `verified`, which swaps in `get_balance`. |
| The application, with `state_delta` | `language` becomes `French`.          | `verified` becomes `True`, which swaps in `get_balance`.         |
| Data outside session state          | `BANKERS_AVAILABLE` changes the text. | `BANKERS_AVAILABLE` adds `connect_to_banker`.                    |

## Sample Inputs

Run `adk web` and start a live session:

- `My code is 0000. What's my balance?`

  *`verify_identity` sets `verified`. The model gets `get_balance` in place of
  `verify_identity` and calls it.*

- `Please reply in Spanish.`

  *`set_language` sets `language`. The model gets the new instruction and
  replies in Spanish.*

To change the instruction and tools from the application, run `python main.py`
in this directory. Like `adk web`, it reads the `.env` file in this directory.

## Graph

```mermaid
graph TD
    Agent[bank_agent] -->|calls| SetLanguage(set_language)
    Agent -->|calls| Verify(verify_identity)
    Agent -->|calls| Balance(get_balance)
    Agent -->|calls| Banker(connect_to_banker)
```

## How To

The instruction provider and the toolset read session state and
`BANKERS_AVAILABLE`:

```python
def instruction(context: ReadonlyContext) -> str:
  language = context.state.get('language', 'English')
  bankers = 'available' if BANKERS_AVAILABLE else 'not available'
  ...


class AccountTools(BaseToolset):

  def __init__(self):
    super().__init__(disable_invocation_cache=True)
    ...

  async def get_tools(self, readonly_context=None):
    verified = readonly_context and readonly_context.state.get('verified')
    tools = [self._get_balance if verified else self._verify_identity]
    if BANKERS_AVAILABLE:
      tools.append(self._connect_to_banker)
    return tools
```

`disable_invocation_cache=True` makes the toolset list its tools at each
rebuild, not once per live session.

### Change them from a tool

A tool sets session state. The model gets the update before the tool's
response:

```python
tool_context.state['language'] = language
```

### Change them from the application

The application sends a state change on the live request queue. With content,
the model gets the update before the content:

```python
queue.send(
    LiveRequest(content=content, state_delta={'language': 'French'})
)
queue.send(LiveRequest(state_delta={'verified': True}))
```

### Change them outside session state

The application changes data that the instruction and tools read. The model
gets the update before the first request after the current turn ends:

```python
agent.BANKERS_AVAILABLE = True
```

## Related Guides

- [Live context updates](../../../../docs/guides/live/context_updates/index.md) -
  When ADK rebuilds the system instruction and tools, and which models accept
  the updates.
