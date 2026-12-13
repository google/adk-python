# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tool to execute bash commands."""

from __future__ import annotations

import asyncio
import dataclasses
import importlib
import logging
import os
import pathlib
import shlex
import signal
from typing import Any
from typing import Callable
from typing import cast
from typing import Protocol

from google.genai import types
from pydantic import field_validator
from typing_extensions import override

from .base_tool import BaseTool
from .tool_configs import BaseToolConfig
from .tool_configs import ToolArgsConfig
from .tool_context import ToolContext

logger = logging.getLogger("google_adk." + __name__)


class _ResourceModule(Protocol):
  RLIMIT_CORE: int
  RLIMIT_AS: int
  RLIMIT_FSIZE: int
  RLIMIT_NPROC: int

  def setrlimit(self, resource: int, limits: tuple[int, int]) -> None:
    ...


def _load_resource_module() -> _ResourceModule | None:
  try:
    module = importlib.import_module("resource")
  except ModuleNotFoundError:
    return None
  return cast(_ResourceModule, module)


_resource = _load_resource_module()


@dataclasses.dataclass(frozen=True)
class BashToolPolicy:
  """Configuration for allowed bash commands and resource limits.

  Set allowed_command_prefixes to ("*",) to allow all commands (default),
  or explicitly list allowed prefixes.

  Entries are matched on whole shell tokens, so ("ls",) permits `ls -la` but
  not `lsof`, `./ls` or `/bin/ls`. Use ("/bin/ls",) to permit exactly that
  path, and ("git status",) to permit only that subcommand. Commands run
  without a shell, so operators such as `|`, `;` and `$(` reach the program
  as literal arguments; list them in `blocked_operators` (empty by default)
  to reject them outright.

  Values for max_memory_bytes, max_file_size_bytes, and max_child_processes
  will be enforced upon the spawned subprocess. None leaves a limit unset,
  while 0 is enforced: for example, max_file_size_bytes=0 lets the command
  write no bytes to files.
  """

  allowed_command_prefixes: tuple[str, ...] = ("*",)
  blocked_operators: tuple[str, ...] = ()
  timeout_seconds: int | None = 30
  max_memory_bytes: int | None = None
  max_file_size_bytes: int | None = None
  max_child_processes: int | None = None

  def __post_init__(self) -> None:
    for prefix in self.allowed_command_prefixes:
      try:
        shlex.split(prefix)
      except ValueError as e:
        logger.warning(
            "Ignoring unparsable allowed_command_prefixes entry %r: %s",
            prefix,
            e,
        )


class _BashToolPolicyConfig(BaseToolConfig):
  """Config schema for deserializing BashToolPolicy."""

  allowed_command_prefixes: tuple[str, ...] = ("*",)
  blocked_operators: tuple[str, ...] = ()
  timeout_seconds: int | None = 30
  max_memory_bytes: int | None = None
  max_file_size_bytes: int | None = None
  max_child_processes: int | None = None

  @field_validator(
      "allowed_command_prefixes", "blocked_operators", mode="before"
  )
  @classmethod
  def _reject_string_sequence(cls, value: object) -> object:
    if isinstance(value, (str, bytes)):
      raise ValueError("Expected a sequence of strings, not a single string.")
    return value


class _ExecuteBashToolConfig(BaseToolConfig):
  """Config schema for deserializing ExecuteBashTool."""

  workspace: pathlib.Path | None = None
  policy: _BashToolPolicyConfig | None = None

  @field_validator("policy", mode="before")
  @classmethod
  def _coerce_policy_dataclass(cls, value: object) -> object:
    if isinstance(value, BashToolPolicy):
      return dataclasses.asdict(value)
    return value


def _validate_command(command: str, policy: BashToolPolicy) -> str | None:
  """Validates a bash command against the permitted prefixes."""
  stripped = command.strip()
  if not stripped:
    return "Command is required."

  for op in policy.blocked_operators:
    if op in command:
      return f"Command contains blocked operator: {op}"

  if "*" in policy.allowed_command_prefixes:
    return None

  # Prefix match (`ls` -> `lsof`) is bypassable, and matching only the
  # basename would accept a planted `./ls`. Parse both sides the same way and
  # compare whole tokens, which also keeps a path entry meaningful.
  try:
    argv = shlex.split(stripped)
  except ValueError:
    return "Unable to parse command."
  if not argv:
    return "Command is required."

  for prefix in policy.allowed_command_prefixes:
    try:
      prefix_argv = shlex.split(prefix)
    except ValueError:
      continue
    if prefix_argv and argv[: len(prefix_argv)] == prefix_argv:
      return None

  allowed = ", ".join(policy.allowed_command_prefixes) or "<none>"
  return f"Command blocked. Permitted prefixes are: {allowed}"


def _set_resource_limits(policy: BashToolPolicy) -> None:
  """Sets resource limits for the subprocess based on the provided policy."""
  if _resource is None:
    return
  try:
    _resource.setrlimit(_resource.RLIMIT_CORE, (0, 0))
    if policy.max_memory_bytes is not None:
      _resource.setrlimit(
          _resource.RLIMIT_AS,
          (policy.max_memory_bytes, policy.max_memory_bytes),
      )
    if policy.max_file_size_bytes is not None:
      _resource.setrlimit(
          _resource.RLIMIT_FSIZE,
          (policy.max_file_size_bytes, policy.max_file_size_bytes),
      )
    if policy.max_child_processes is not None:
      _resource.setrlimit(
          _resource.RLIMIT_NPROC,
          (policy.max_child_processes, policy.max_child_processes),
      )
  except (ValueError, OSError) as e:
    logger.warning("Failed to set resource limits: %s", e)


def _kill_process_group(process: asyncio.subprocess.Process) -> None:
  """Kills the subprocess group on POSIX and the process elsewhere."""
  if process.pid is None:
    return
  killpg_candidate: object = getattr(os, "killpg", None)
  sigkill: object = getattr(signal, "SIGKILL", None)
  if callable(killpg_candidate) and isinstance(sigkill, int):
    killpg = cast(Callable[[int, int], None], killpg_candidate)
    killpg(process.pid, sigkill)
  else:
    process.kill()


class ExecuteBashTool(BaseTool):
  """Tool to execute a validated bash command within a workspace directory."""

  def __init__(
      self,
      *,
      workspace: pathlib.Path | None = None,
      policy: BashToolPolicy | None = None,
  ):
    if workspace is None:
      workspace = pathlib.Path.cwd()
    policy = policy or BashToolPolicy()
    allowed_hint = (
        "any command"
        if "*" in policy.allowed_command_prefixes
        else (
            "commands matching prefixes:"
            f" {', '.join(policy.allowed_command_prefixes) or '<none>'}"
        )
    )
    super().__init__(
        name="execute_bash",
        description=(
            "Executes a bash command with the working directory set to the"
            f" workspace. Allowed: {allowed_hint}. All commands require user"
            " confirmation."
        ),
    )
    self._workspace = workspace
    self._policy = policy

  def _get_declaration(self) -> types.FunctionDeclaration | None:
    return types.FunctionDeclaration(
        name=self.name,
        description=self.description,
        parameters_json_schema={
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The bash command to execute.",
                },
            },
            "required": ["command"],
        },
    )

  async def run_async(
      self, *, args: dict[str, Any], tool_context: ToolContext
  ) -> Any:
    command = args.get("command")
    if not isinstance(command, str) or not command:
      return {"error": "Command is required."}

    # Static validation.
    error = _validate_command(command, self._policy)
    if error:
      return {"error": error}

    # Always request user confirmation.
    if not tool_context.tool_confirmation:
      tool_context.request_confirmation(
          hint=f"Please approve or reject the bash command: {command}",
      )
      tool_context.actions.skip_summarization = True
      return {
          "error": (
              "This tool call requires confirmation, please approve or reject."
          )
      }
    elif not tool_context.tool_confirmation.confirmed:
      return {"error": "This tool call is rejected."}

    if os.name != "posix":
      return {"error": "ExecuteBashTool is only supported on POSIX systems."}

    stdout = None
    stderr = None
    try:
      process = await asyncio.create_subprocess_exec(
          *shlex.split(command),
          cwd=str(self._workspace),
          stdout=asyncio.subprocess.PIPE,
          stderr=asyncio.subprocess.PIPE,
          start_new_session=True,
          preexec_fn=lambda: _set_resource_limits(self._policy),
      )

      try:
        stdout, stderr = await asyncio.wait_for(
            process.communicate(), timeout=self._policy.timeout_seconds
        )
      except asyncio.TimeoutError:
        try:
          if process.pid:
            _kill_process_group(process)
        except ProcessLookupError:
          pass
        stdout, stderr = await process.communicate()
        return {
            "error": (
                f"Command timed out after {self._policy.timeout_seconds}"
                " seconds."
            ),
            "stdout": (
                stdout.decode(errors="replace")
                if stdout
                else "<no stdout captured>"
            ),
            "stderr": (
                stderr.decode(errors="replace")
                if stderr
                else "<no stderr captured>"
            ),
            "returncode": process.returncode,
        }
      finally:
        try:
          if process.pid:
            _kill_process_group(process)
        except ProcessLookupError:
          pass
      return {
          "stdout": (
              stdout.decode(errors="replace")
              if stdout
              else "<no stdout captured>"
          ),
          "stderr": (
              stderr.decode(errors="replace")
              if stderr
              else "<no stderr captured>"
          ),
          "returncode": process.returncode,
      }
    except Exception as e:  # pylint: disable=broad-except
      logger.exception("ExecuteBashTool execution failed")

      stdout_res = (
          stdout.decode(errors="replace") if stdout else "<no stdout captured>"
      )
      stderr_res = (
          stderr.decode(errors="replace") if stderr else "<no stderr captured>"
      )

      return {
          "error": f"Execution failed: {str(e)}",
          "stdout": stdout_res,
          "stderr": stderr_res,
      }

  @override
  @classmethod
  def from_config(
      cls, config: ToolArgsConfig, config_abs_path: str
  ) -> ExecuteBashTool:
    tool_config = _ExecuteBashToolConfig.model_validate(config.model_dump())

    workspace = tool_config.workspace
    if (
        workspace is not None
        and not workspace.is_absolute()
        and config_abs_path
    ):
      workspace = pathlib.Path(config_abs_path).parent / workspace

    policy = (
        BashToolPolicy(**tool_config.policy.model_dump())
        if tool_config.policy is not None
        else None
    )
    return cls(workspace=workspace, policy=policy)

  def _detect_error_in_response(self, response: Any) -> str | None:
    """Telemetry hook: returns an error type if the response indicates an error."""
    if isinstance(response, dict) and response.get("error"):
      return "TOOL_ERROR"
    return None
