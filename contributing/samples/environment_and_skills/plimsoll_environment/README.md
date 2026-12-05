# Plimsoll Environment Sample

## Overview

This sample uses `PlimsollEnvironment` with `EnvironmentToolset` so an ADK
agent can execute commands and edit files in a sandbox you run yourself.

It is a single-user demo. The agent holds one environment, and one environment
is one sandbox for the whole process: every session of every user works in the
same sandbox, on the same files. The sandbox opens on the first tool call. ADK
closes the environment whenever a Runner over the agent closes, and the sandbox
and its files go with it. The sample passes `reopen_after_close=True`, so the
next tool call then opens a new, empty sandbox, as ADK's E2B, Daytona and
OpenSandbox environments do after a close. Files do not survive that, and no
error says that the sandbox is a new one.

Plimsoll states the isolation tier each sandbox runs behind (`container`,
`kernel` or `vm`), and the environment refuses to open one below its
`minimum_isolation`. This sample asks for `kernel`, which Docker under gVisor
meets and plain Docker does not. Code in the sandbox has no network access:
the daemon's Docker provider starts every sandbox with `--network none`, and
the environment never asks for a capability grant, Plimsoll's one way to let
a call reach an API outside. See the
[Plimsoll repository](https://github.com/plimsollmark/plimsoll) for the
daemon and its providers.

## Prerequisites

1. Install the Plimsoll extra:

   ```bash
   pip install google-adk[plimsoll]
   ```

1. Start a Plimsoll daemon with sessions enabled. From a Plimsoll checkout at
   the release of your `plimsoll-client` (`pip show plimsoll-client` prints
   it), after `make docker-images`, with Docker's `runsc` runtime installed:

   ```bash
   export PLIMSOLL_TOKEN=$(openssl rand -hex 16)
   SANDBOX_PROVIDER=docker SANDBOX_DOCKER_RUNTIME=runsc \
     SANDBOX_DOCKER_PROJECT_IMAGE=plimsoll/sandbox-python \
     SANDBOX_MAX_SESSIONS=2 go run ./cmd/plimsolld
   ```

   The extra installs `plimsoll-client` 0.30.0 or later, which needs a daemon
   of release v0.30.0 or later: a daemon and a client that speak different
   protocol numbers refuse each other before anything runs, and releases
   before v0.30.0 speak an earlier number.

   `runsc` runs each sandbox under gVisor, the `kernel` tier this sample asks
   for, and the image is the one a sandbox starts from, here one with Python.
   `SANDBOX_MAX_SESSIONS=2` turns sessions on (the default, 0, is off): the
   sample holds one sandbox at a time, and the second place is for a second
   process, such as `adk eval` in another terminal while `adk web` runs. The
   token is 32 characters, the shortest the daemon accepts.

1. In the shell that runs the agent, point it at the daemon, which listens on
   `127.0.0.1:8746` unless `PLIMSOLL_ADDR` says otherwise:

   ```bash
   export PLIMSOLL_URL="http://127.0.0.1:8746"
   export PLIMSOLL_TOKEN="<the same token>"
   ```

1. Configure the model credentials required by your ADK setup.

## Sample Inputs

- `Write a Python script that prints the first 20 Fibonacci numbers, run it, and report the output.`
- `Create a binary file containing bytes 0 through 255, then verify its size and SHA-256 digest.`
- `Create a small CSV of five products and write a Python script that reports the most expensive one.`

## Graph

```mermaid
graph TD
    Agent[plimsoll_coding_agent] -->|calls| Toolset[EnvironmentToolset]
    Toolset --> Execute[Execute]
    Toolset --> ReadFile[ReadFile]
    Toolset --> WriteFile[WriteFile]
    Toolset --> EditFile[EditFile]
    Toolset -->|runs in| Environment[PlimsollEnvironment]
```

## How To

The agent is connected to a normal `EnvironmentToolset`:

```python
from google.adk.integrations.plimsoll import PlimsollEnvironment
from google.adk.tools.environment import EnvironmentToolset

toolset = EnvironmentToolset(
    environment=PlimsollEnvironment(
        minimum_isolation="kernel", reopen_after_close=True
    )
)
```

Relative paths resolve below the sandbox's working directory (`/work` on
Docker). Each command runs in a new `sh`, so files persist between commands and
a `cd` or an `export` does not. The `Execute` tool gives each command 30
seconds. For your own code on your own machine, plain Docker states the
`container` tier; pass `minimum_isolation="container"` to accept it.

Files last as long as the sandbox does. With one Runner, as in `adk run` or
the chat of `adk web`, that is until the Runner closes or the daemon ends the
sandbox, 30 minutes after it opened unless `SANDBOX_SESSION_LIFETIME` says
otherwise: the tool call that finds it ended returns an error, and the next
one opens an empty sandbox. `adk eval` gives each eval case a Runner of its
own, so at `--parallelism 1` each case starts in an empty sandbox and keeps its
files across its turns. The sample does not keep files in these cases:

- `adk eval` above `--parallelism 1` (its default is 4). The cases share the
  sandbox and overwrite each other's files, and the first case to end closes
  the sandbox under the others.
- The Eval tab of `adk web`. Its cases run at once in the sandbox a chat works
  in, and each one closes it when it ends.
- An `AgentTool` whose agent shares the environment. Its nested Runner closes
  the sandbox in the middle of the outer agent's turn.
- A host with more than one user. All of them work in one sandbox.

A sandbox for each ADK session is the job of ADK's `EnvironmentScope.SESSION`.
Support for it in `PlimsollEnvironment` is planned as a follow-up pull
request. The
[guide](../../../../docs/guides/integrations/plimsoll/plimsoll_environment/index.md)
covers the environment's options and what happens when a sandbox is lost.
