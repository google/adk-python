# DaytonaEnvironment

DaytonaEnvironment provides a persistent remote workspace for code execution
and file management within a Daytona sandbox. It allows agents to run shell
commands and manipulate files in an isolated environment that is separate
from the host system.

## Introduction

The unit manages remote infrastructure through the Daytona API, providing a
consistent environment for agents that need to perform data analysis,
software development, or other tasks requiring a shell. It solves the
problem of local execution risks by moving all operations to a remote,
ephemeral container.

Developers typically use DaytonaEnvironment in conjunction with the
EnvironmentToolset. This combination allows an agent to treat the remote
sandbox as its own local file system and terminal. The environment handles
the complexities of sandbox provisioning, file uploads, and process
execution, while ensuring that resources are cleaned up when no longer
needed.

## Get started

To use a remote sandbox for code execution, define a DaytonaEnvironment and
provide it to an EnvironmentToolset.

```python
from google.adk import Agent
from google.adk.integrations.daytona import DaytonaEnvironment
from google.adk.tools.environment import EnvironmentToolset

# Configure the remote environment with a specific timeout.
environment = DaytonaEnvironment(timeout=600)

# The EnvironmentToolset provides the agent with file and shell access.
agent = Agent(
    name="data_assistant",
    instruction="Analyze data files by writing and running Python scripts.",
    tools=[EnvironmentToolset(environment=environment)],
)
```

## How it works

The unit manages the lifecycle of a remote Daytona sandbox. When you call
the initialize method, the environment contacts the Daytona API to
provision a new workspace. Subsequent calls to execute, read_file, and
write_file operate within that specific workspace. The close method
ensures the remote resources are deleted and the underlying HTTP sessions
are closed to prevent resource leaks.

A new sandbox has 60 seconds to start. If Daytona has no free capacity for it
in that time, or the start fails, initialize raises the error of the Daytona
SDK. The environment then deletes the sandbox, so that it does not start later
and run unused.

The environment resolves all relative file paths against /workspaces, which
serves as the persistent home directory inside the sandbox. A relative path (or
an absolute path prefixed with `/workspaces`) that climbs out of `/workspaces`
raises `ValueError` before any I/O happens. When writing files to nested paths,
the environment automatically creates missing parent directories. The execute
method runs shell commands in /workspaces and returns an ExecutionResult. When
a command exceeds its timeout, the result has `timed_out` set and contains the
output up to that point.

## Configuration options

The following options control how the Daytona sandbox is provisioned and
accessed.

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `image` | `str \| ImageBuilder \| Image \| None` | `None` | The image used to create the sandbox. |
| `timeout` | `int` | `300` | The sandbox time-to-live in seconds, reset on every operation, and the default execution timeout. |
| `api_key` | `str \| None` | `None` | The Daytona API key, which defaults to the environment variable if not provided. |
| `api_url` | `str \| None` | `None` | The Daytona API URL, which defaults to the Daytona Cloud API. Any other URL needs SDK 0.x. |
| `env_vars` | `dict[str, str] \| None` | `None` | Environment variables to set inside the sandbox. |

The image parameter determines the base environment for the sandbox. If it
is not provided, the environment defaults to the default image of Daytona,
which includes Python. The timeout value sets the interval without operations
after which the sandbox is deleted to save resources. The interval is at least
60 seconds, so that a short execution timeout does not end the sandbox between
two steps of the agent. A command that runs longer than the interval keeps the
sandbox until its own timeout.

Use api_key when you are not using the `DAYTONA_API_KEY` environment variable
for authentication. The env_vars dictionary allows you to inject configuration
or secrets directly into the sandbox shell.

## Advanced applications

### Start from a custom image

If you require specific system libraries or pre-installed tools, you can
provide a custom image. The custom image allows the sandbox to start with a
tailored environment instead of the default one. The image parameter accepts a
registry reference such as `python:3.12`, which Daytona imports on first use, or
the name or ID of an image that Daytona already has. To define the image in
code, pass an `ImageBuilder`. The following environment starts with pandas
installed:

```python
from daytona.v2 import ImageBuilder
from google.adk.integrations.daytona import DaytonaEnvironment

image = ImageBuilder.debian_slim("3.12").pip_install("pandas")
environment = DaytonaEnvironment(image=image)
```

### Connect to a self-hosted Daytona

The daytona extra installs SDK 2.x of Daytona, with which the environment runs
on Daytona v2. Daytona v2 is available only on Daytona Cloud, so initialize
raises `ValueError` if api_url or the `DAYTONA_API_URL` environment variable
contains any other URL. For a self-hosted Daytona instance, install SDK 0.x
instead of the extra:

```bash
pip install google-adk "daytona>=0.191,<1"
```

The environment then runs on Daytona v0, which behaves differently in these
respects:

- The image parameter accepts a registry reference or an `Image` of SDK 0.x.
- Commands start in the default directory of the image, not in /workspaces.
- Standard error is part of the `stdout` attribute of a result, and the
  `stderr` attribute is always empty.
- The result of a command that exceeds its timeout contains no output.
- The time-to-live is rounded down to whole minutes.

## Limitations

The DaytonaEnvironment requires the daytona
Python package, which you can install using the daytona extra. Since the
sandbox is remote, every operation incurs network latency, and the
environment requires valid credentials and an active internet connection.
Initialization can take several seconds as the remote infrastructure is
provisioned, and longer when Daytona has to import or build an image.

The API key needs the `write:sandboxes` and `delete:sandboxes` permissions, and
`write:images` to import or build an image.

The environment does not replace a sandbox that was deleted because it went
unused. Operations raise an error from then on, until you call close and
initialize again.

## Related samples

- [daytona_environment](../../../../../contributing/samples/environment_and_skills/daytona_environment/agent.py) - A data analysis agent that runs Python in a Daytona remote sandbox.
