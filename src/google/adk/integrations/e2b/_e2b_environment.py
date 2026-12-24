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

"""E2B sandbox code execution environment."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from collections.abc import AsyncIterator
import contextlib
import logging
import os
from pathlib import Path
from typing import cast
from typing import Protocol
from typing import TYPE_CHECKING

from typing_extensions import override

from ...environment._base_environment import BaseEnvironment
from ...environment._base_environment import ExecutionResult
from ...environment._base_environment import resolve_sandbox_path
from ...version import __version__

if TYPE_CHECKING:
  from e2b import AsyncSandbox

  from ...agents.context import Context


class _ClosableBytesStream(Protocol):

  def __aiter__(self) -> AsyncIterator[bytes]:
    ...

  async def __anext__(self) -> bytes:
    ...

  async def aclose(self) -> object:
    ...


logger = logging.getLogger("google_adk." + __name__)

_DEFAULT_IMAGE = "base"
_DEFAULT_TIMEOUT = 300
_SANDBOX_HOME = "/home/user"


class E2BEnvironment(BaseEnvironment):
  """A persistent remote workspace backed by an E2B sandbox.

  Provides file CRUD, shell execution, and on-demand software installs
  (e.g. ``pip install``, ``apt install``) inside an isolated remote
  sandbox.

  One sandbox is created on ``initialize()`` and killed on ``close()``.
  The sandbox has a bounded time-to-live (``timeout``) to cap credit
  usage.  Every operation extends the TTL so an actively used workspace
  never expires mid-use; once it does expire after genuine idle, the next
  operation transparently recreates a fresh sandbox (workspace state such
  as installs and files is lost).

  Requires the ``e2b`` extra: ``pip install google-adk[e2b]``.
  """

  def __init__(
      self,
      *,
      image: str = _DEFAULT_IMAGE,
      timeout: int = _DEFAULT_TIMEOUT,
      api_key: str | None = None,
      env_vars: dict[str, str] | None = None,
  ):
    """Create an E2B environment.

    Args:
      image: E2B template name or ID used to create the sandbox.  Defaults
        to E2B's public ``base`` template, available to every user.
      timeout: Sandbox time-to-live in seconds.  The TTL is reset on every
        operation.  Defaults to 300 seconds.
      api_key: E2B API key.  If ``None``, the ``E2B_API_KEY`` environment
        variable is used.
      env_vars: Environment variables set inside the sandbox.
    """
    self._image = image
    self._timeout = timeout
    self._api_key = api_key
    self._env_vars = env_vars
    self._sandbox: AsyncSandbox | None = None

  @property
  @override
  def working_dir(self) -> Path:
    # A fixed path in every sandbox, known before `initialize` starts one.
    return Path(_SANDBOX_HOME)

  @override
  async def initialize(self, *, ctx: Context | None = None) -> None:
    if self._sandbox is not None:
      return
    self._sandbox = await self._create_sandbox()
    self._is_initialized = True

  @override
  async def close(self) -> None:
    if self._sandbox is not None:
      await self._sandbox.kill()
      self._sandbox = None
      self._is_initialized = False

  @override
  async def execute(
      self,
      command: str,
      *,
      timeout: float | None = None,
      ctx: Context | None = None,
  ) -> ExecutionResult:
    from e2b import CommandExitException
    from e2b import TimeoutException

    sandbox = await self._ensure_sandbox()
    try:
      result = await sandbox.commands.run(command, timeout=timeout)
    except CommandExitException as e:
      # A non-zero exit code is a normal result, not a failure.
      return ExecutionResult(
          exit_code=e.exit_code,
          stdout=e.stdout,
          stderr=e.stderr,
      )
    except TimeoutException:
      return ExecutionResult(exit_code=-1, timed_out=True)

    return ExecutionResult(
        exit_code=result.exit_code,
        stdout=result.stdout,
        stderr=result.stderr,
    )

  @override
  async def read_file(
      self,
      path: str | os.PathLike[str],
      *,
      ctx: Context | None = None,
  ) -> bytes:
    from e2b import FileNotFoundException

    resolved = self._resolve_path(path)
    sandbox = await self._ensure_sandbox()
    try:
      content = await sandbox.files.read(resolved, format="bytes")
    except FileNotFoundException as e:
      raise FileNotFoundError(resolved) from e
    return bytes(content)

  @override
  async def read_file_stream(
      self,
      path: str | os.PathLike[str],
      *,
      ctx: Context | None = None,
  ) -> AsyncGenerator[bytes, None]:
    from e2b import FileNotFoundException

    resolved = self._resolve_path(path)
    sandbox = await self._ensure_sandbox()
    try:
      # SDK stub types the stream as AsyncIterator, omitting aclose().
      chunks = cast(
          _ClosableBytesStream,
          await sandbox.files.read(resolved, format="stream"),
      )
      async with contextlib.aclosing(chunks):
        async for chunk in chunks:
          yield bytes(chunk)
    except FileNotFoundException as e:
      raise FileNotFoundError(resolved) from e

  @override
  async def write_file(
      self,
      path: str | os.PathLike[str],
      content: str | bytes,
      *,
      ctx: Context | None = None,
  ) -> None:
    resolved = self._resolve_path(path)
    sandbox = await self._ensure_sandbox()
    await sandbox.files.write(resolved, content)

  async def _create_sandbox(self) -> AsyncSandbox:
    try:
      from e2b import AsyncSandbox
      from e2b import ConnectionConfig
    except ImportError as e:
      raise ImportError(
          "The e2b package is required to use E2BEnvironment. Install it with"
          " `pip install google-adk[e2b]`."
      ) from e

    # Tag E2B API requests so E2B can attribute sandbox usage to ADK.
    # e2b < 2.32.0 has no set_integration; those requests stay untagged.
    set_integration = getattr(ConnectionConfig, "set_integration", None)
    if set_integration is not None:
      set_integration(f"google-adk/{__version__}")

    return await AsyncSandbox.create(
        template=self._image,
        timeout=self._timeout,
        envs=self._env_vars,
        api_key=self._api_key,
    )

  async def _ensure_sandbox(self) -> AsyncSandbox:
    if self._sandbox is None:
      raise RuntimeError("Sandbox is not started. Call initialize() first.")

    if await self._sandbox.is_running():
      # Keepalive: extend the TTL while the workspace is actively used.
      await self._sandbox.set_timeout(self._timeout)
    else:
      logger.warning(
          "E2B sandbox expired; recreating a fresh sandbox. Workspace state"
          " (installed packages and files) has been lost."
      )
      self._sandbox = await self._create_sandbox()
    return self._sandbox

  def _resolve_path(self, path: str | os.PathLike[str]) -> str:
    """Resolve a relative path against the sandbox working directory."""
    return resolve_sandbox_path(path, workspace_root=_SANDBOX_HOME)
