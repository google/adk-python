# PlimsollEnvironment

PlimsollEnvironment provides a persistent workspace in a sandbox you run
yourself with Plimsoll. Agents execute shell commands and read and write files
in it, and every call states the isolation tier it ran behind.

## Introduction

The PlimsollEnvironment class connects an agent to a self-hosted Plimsoll
daemon. Developers use this unit when the code an agent writes must run on
their own infrastructure (a laptop, a server, a Kubernetes cluster) and they
need to know how strongly that code is isolated from the host.

Plimsoll reports an isolation tier for every sandbox: `container` for plain
Docker, `kernel` for Docker under gVisor, and `vm` for a microVM. The
environment refuses to open a sandbox below the `minimum_isolation` you set, so
a misconfigured daemon fails before any code runs instead of running it behind
a weaker boundary. The tier is the provider's configuration and a startup check
by the daemon, not an attestation made at run time.

The environment is used as a backend for an `EnvironmentToolset` or a
`SkillToolset`. The toolset turns the agent's requests into commands and file
operations, and the environment sends each one to the same Plimsoll session.

## Get started

The following example gives an agent a Plimsoll sandbox through an
`EnvironmentToolset`. The daemon's address and token come from the
`PLIMSOLL_URL` and `PLIMSOLL_TOKEN` environment variables.

```python
from google.adk import Agent
from google.adk.integrations.plimsoll import PlimsollEnvironment
from google.adk.tools.environment import EnvironmentToolset

environment = PlimsollEnvironment(minimum_isolation="kernel")

root_agent = Agent(
    name="coder",
    description="An agent that writes and runs code in a Plimsoll sandbox.",
    instruction=(
        "You have a Linux sandbox with no network access. Write scripts there,"
        " run them, and report their output."
    ),
    tools=[EnvironmentToolset(environment=environment)],
)
```

## How it works

Constructing the environment contacts nothing. When `initialize` is called, the
unit asks the daemon whether it offers sessions, opens one at the requested
floor, checks the tier the session states, and learns the working directory
(`/work` on Docker). The `working_dir` property is `None` until then, because
the daemon's provider decides the path, and `None` again once the sandbox is
closed or lost.

Every `execute`, `read_file` and `write_file` is a call of that one session, so
files persist between calls. Each command runs in a new `sh` in the working
directory: a `cd` or an `export` does not carry over to the next command, and a
process left running in the background is stopped when its call ends. Relative
paths resolve against the working directory. A relative path, or an absolute
path under the working directory, that climbs out of it raises `ValueError`
before any call is made, as in ADK's other sandbox environments. Any other
absolute path is used as given.

`execute` takes a `timeout` in seconds, capped at the daemon's own limit.
`None` gives the daemon's limit, or the environment's `timeout` when the daemon
states none; `0` sends the shortest budget the daemon takes, one millisecond; a
negative or non-finite value raises `ValueError`. The toolset's `Execute` tool
gives every command 30 seconds. A command that runs out of time comes back as a
result with `timed_out` set, not as an error.

The client checks a run record on every answer: digests of the request and the
result that the daemon states. A call that came back without a usable answer
raises a `RuntimeError` that says the command may have run, and a refusal made
before anything ran is raised as the client's error with its not-dispatched
reason. `close` closes the session, and the sandbox and its files are gone. A
`close` that fails keeps the session, so calling `close` again retries it,
unless its error says that the session is gone for this client: the daemon
closed it or no longer has it, as after a restart, or another worker holds it.
That error is raised once, and the next `close` has nothing to do. For a
sandbox that was lost already, such an error is expected, and it is logged
instead of raised. After a `close` that closed a sandbox, or one that was lost,
`initialize` raises `RuntimeError` instead of opening a new, empty sandbox,
because ADK calls `initialize` before every tool call and the agent would take
an empty sandbox for the one holding its files. Pass `reopen_after_close=True`
to open a new one instead, after a `close` and after a loss (see Limitations).
A `close` of an environment that was never opened changes nothing.

The environment does one thing at a time: `initialize`, `close` and every call
wait for their turn. That costs little, because the Plimsoll client sends the
calls of one session one at a time anyway: an operation that has to wait tries
for its turn every 10 milliseconds, and those waiting get it in no fixed
order. `close` takes its turn like every other operation. A call that was
waiting when `close` was called runs first if it gets its turn first. One that
gets its turn after the `close` finds no sandbox, as any later call does: it
raises `RuntimeError`, and with `reopen_after_close=True` an `initialize`
opens a new, empty sandbox. A second `close` runs after the first, and closes
again what the first could not.

A cancelled operation waits for the client call it has in a worker thread
before it raises `CancelledError`, so it never leaves a thread behind that
still uses the session. A command or a file call is cut at once. An open or a
close runs to its end, and an `initialize` cancelled while it opens a sandbox
closes that sandbox. `asyncio.run` cancels what is still running when it ends
and waits for it the same way. A cancelled `close` raises `CancelledError`
whatever the session's close raised, and logs that error instead.

How long a `close` waits depends on three things. It waits for its turn, behind
the operation under way and any that get their turn before it. Each of those
sends requests with a deadline: a command ends within its time budget, which
the daemon caps at its own limit, and every request the client sends, the
close's own included, is given up after the client's `request_timeout` (360
seconds unless you pass a `client` built with another) and raises an error.
And every client call runs in a worker thread of the event loop's default
executor, so it first waits for a free one: while other jobs of your
application fill that executor, no timeout of the client's has started. When
the executor drops the call from its queue instead, as a
`shutdown(cancel_futures=True)` or a thread initializer that fails does, the
operation raises an error and gives up its turn: the call never ran, and a
session that was to be closed is kept for the next `close`.

ADK does not wait that long. A Runner that closes gives each toolset's close 10
seconds (`asyncio.wait_for(toolset.close(), timeout=10.0)` in `runners.py`),
then cancels it and logs that the cleanup timed out. A `close` that is still
waiting for its turn then, behind a command that runs longer, is cancelled
before it did anything: the session stays open until `close` is called again,
by your code or when another Runner that holds the environment closes. Failing
that, the sandbox stays until its lifetime on the daemon has passed (30 minutes
unless the daemon's configuration or `lifetime` says otherwise), so set a
`lifetime` that fits how long a sandbox may outlive its Runner. A `close` that
has its turn is not cut short: cancelled, it still waits for the session's
close to end.

## Configuration options

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `url` | `str \| None` | `None` | The daemon's address; `PLIMSOLL_URL`, then `http://127.0.0.1:8746`. |
| `token` | `str \| None` | `None` | The caller token; `PLIMSOLL_TOKEN`. |
| `client` | `Client \| None` | `None` | A `plimsoll_client.Client` to use instead of `url` and `token`. |
| `minimum_isolation` | `str` | `"kernel"` | The weakest tier accepted: `process`, `container`, `kernel` or `vm`. |
| `timeout` | `float` | `120.0` | Seconds a file call may take, capped at the daemon's limit; also a command's budget when it has none and the daemon states no limit. |
| `env_vars` | `dict[str, str] \| None` | `None` | Variables added to every command's environment. |
| `lifetime` | `float \| None` | `None` | Seconds the session may live, after which the sandbox ends; a positive number that only shortens the daemon's limit. |
| `idle_timeout` | `float \| None` | `None` | Seconds the session may sit unused before the daemon suspends its sandbox; a positive number that only shortens the daemon's limit. |
| `owner` | `str \| None` | `None` | The end user the session is for, a non-empty string, which a daemon can cap. |
| `reopen_after_close` | `bool` | `False` | Whether `initialize` opens a new, empty sandbox after a `close` that took one, and after the sandbox was lost, instead of raising `RuntimeError`. |

`env_vars` enter the sandbox, so never put a credential there. The `isolation`
property returns the tier the open session states.

## Limitations

The PlimsollEnvironment requires the `plimsoll-client` package, installed with
`pip install google-adk[plimsoll]`, and a Plimsoll daemon with sessions enabled.
The client and the daemon must speak the same protocol number, or each refuses
the other before anything runs. `plimsoll-client` 0.30, the oldest release the
extra accepts, speaks protocol 9, which Plimsoll daemons serve from release
v0.30.0 on: run the daemon at the release of the client you have installed
(`pip show plimsoll-client`).
The sandbox has no network access, so an agent cannot install packages from the
internet at run time; put them in the daemon's project image instead.

One environment holds one sandbox for every agent run that uses it. Give each
end user an environment of their own. The sandbox is lost when the daemon ends
the session (its lifetime passes, the daemon restarts, or the session's files
pass the daemon's disk limit, for example) and when a call ends without an
answer the client can check, as a call cancelled after it was sent does: ADK
cancels the other calls of a parallel batch when one of them fails. The call
that found it raises its own error, and the environment closes the session.
What comes next depends on `reopen_after_close`:

- Without it, every later `initialize` and call raises `RuntimeError` saying
  the sandbox was lost, and after a `close`, saying the environment was
  closed. The environment does not replace the sandbox, because an agent
  would take an empty sandbox for the one holding its files. To go on, give
  the agent a new environment.
- With `reopen_after_close=True`, the next `initialize` closes what is left
  of the lost session and opens a new, empty sandbox, so a host that keeps
  one environment and never closes it, such as `adk web`, goes on. The agent
  is told by the error of the call that found the loss; a call that gets its
  turn before the next `initialize` raises `RuntimeError` saying the sandbox
  was lost. ADK calls `initialize` before every tool call, so the agent's
  next tool call runs in the new sandbox, without the files of the old one.

An event loop that is stopped for good while an operation is under way
cannot end it. The operation keeps its turn, and every later operation on the
environment waits, until the stopped loop's task is discarded. A sandbox that
an `initialize` was opening stays open until a `close` after that, or until
its lifetime on the daemon has passed. The idle timeout does not end a
sandbox that was used: it only suspends it until the next call.

The daemon makes a session before its answer to the open reaches the client.
When that answer is lost (the connection drops, or the client's
`request_timeout` passes first), `initialize` raises and the environment has
nothing to close, because the client learns the session's ID from that answer
alone. The daemon closes a session that no request has named by its first
idle timeout (5 minutes by default; `idle_timeout` can shorten the daemon's),
so such a sandbox holds one of the daemon's places for that long at most. The
same rule closes a sandbox that `initialize` opened and no call used in that
time: the first call then finds the sandbox lost.

Don't share one environment between Runners that close on their own. ADK
closes an environment when a Runner that holds it closes, and an `AgentTool`
runs its agent in a nested `Runner` that closes when the agent finishes: an
environment shared by an agent and the agent it wraps is closed in the middle
of the wrapping agent's turn, and its next tool call raises `RuntimeError`.
Give the wrapped agent an environment of its own.

`adk eval` runs each eval case in a Runner of its own, four at once by
default, over one agent, so an agent that holds one environment has it closed
when the first case ends, and the next tool call of another case raises
`RuntimeError`. With `reopen_after_close=True` that tool call opens a new,
empty sandbox instead. Cases that run at once still share one sandbox and
its files, so run an eval with `--parallelism 1`: each case then starts in an
empty sandbox and keeps it across its turns. The sample below passes the
flag, as a single-user demo; [its README](../../../../../contributing/samples/environment_and_skills/plimsoll_environment/README.md)
lists what it does not support. This environment has the `SHARED` scope only:
it does not keep a sandbox for each user or session
(`EnvironmentScope.USER`, `EnvironmentScope.SESSION`).

## Related samples

- [plimsoll_environment](../../../../../contributing/samples/environment_and_skills/plimsoll_environment/agent.py) - A coding agent that runs its scripts in one Plimsoll sandbox, a single-user demo.
