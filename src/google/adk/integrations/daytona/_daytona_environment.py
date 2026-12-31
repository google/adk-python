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

"""Daytona sandbox code execution environment."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from collections.abc import AsyncIterator
import contextlib
import logging
import os
from pathlib import Path
from pathlib import PurePosixPath
from typing import Any
from typing import cast
from typing import Protocol
from typing import TYPE_CHECKING

from typing_extensions import override

from ...environment._base_environment import BaseEnvironment
from ...environment._base_environment import ExecutionResult
from ...environment._base_environment import resolve_sandbox_path

if TYPE_CHECKING:
  # Types are checked against SDK 2.x, which keeps the 0.x classes in
  # daytona.v0.
  from daytona import AsyncDaytonaV0Client
  from daytona.v0 import AsyncSandbox
  from daytona.v0 import ExecuteResponse
  from daytona.v0 import Image
  from daytona.v2 import ImageBuilder

  from ...agents.context import Context
  from ._daytona_v2_sandbox import DaytonaV2Sandbox


class _ClosableBytesStream(Protocol):

  def __aiter__(self) -> AsyncIterator[bytes]:
    ...

  async def __anext__(self) -> bytes:
    ...

  async def aclose(self) -> object:
    ...


logger = logging.getLogger("google_adk." + __name__)

_DEFAULT_TIMEOUT = 300
_SANDBOX_HOME = "/workspaces"


def _has_sdk_v2() -> bool:
  """Returns whether SDK 2.x is installed. SDK 0.x has no ``daytona.v2``."""
  try:
    import daytona.v2  # noqa: F401
  except ImportError:
    return False
  return True


class DaytonaEnvironment(BaseEnvironment):
  """A persistent remote workspace backed by a Daytona sandbox.

  Provides file CRUD and shell execution inside an isolated remote sandbox.
  One sandbox is created on ``initialize()`` and killed on ``close()``.

  Requires the ``daytona`` extra: ``pip install google-adk[daytona]``. It
  installs SDK 2.x, with which the sandbox runs on Daytona v2.

  Daytona v2 runs only on Daytona Cloud. For a self-hosted Daytona or another
  custom ``api_url``, install ``daytona>=0.191,<1`` instead of the extra. The
  environment then uses SDK 0.x and Daytona v0.
  """

  def __init__(
      self,
      *,
      image: str | Image | ImageBuilder | None = None,
      timeout: int = _DEFAULT_TIMEOUT,
      api_key: str | None = None,
      api_url: str | None = None,
      env_vars: dict[str, str] | None = None,
  ):
    """Create a Daytona environment.

    Args:
      image: Image used to create the sandbox: a registry reference such as
        ``python:3.12``, an ``ImageBuilder`` of SDK 2.x or an ``Image`` of SDK
        0.x. With SDK 2.x, also the name or ID of an image in Daytona. If
        ``None``, Daytona's default image is used.
      timeout: Sandbox time-to-live in seconds, reset on every operation, and
        the timeout of a command that is executed without one. The sandbox
        lives at least 60 seconds.
      api_key: Daytona API key. If ``None``, the environment variable is used.
      api_url: Daytona API URL. If ``None``, defaults to Daytona Cloud API. Any
        other URL needs SDK 0.x; with SDK 2.x, ``initialize()`` raises
        ``ValueError`` for it.
      env_vars: Environment variables set inside the sandbox.
    """
    self._image = image
    self._timeout = timeout
    self._api_key = api_key
    self._api_url = api_url
    self._env_vars = env_vars
    self._v2_sandbox: DaytonaV2Sandbox | None = None  # Only with SDK 2.x.
    # Only with SDK 0.x.
    self._sandbox: AsyncSandbox | None = None
    self._client: AsyncDaytonaV0Client | None = None

  @property
  @override
  def working_dir(self) -> Path:
    # A fixed path in every sandbox, known before `initialize` starts one.
    return Path(_SANDBOX_HOME)

  @override
  async def initialize(self, *, ctx: Context | None = None) -> None:
    if self._v2_sandbox is not None or self._sandbox is not None:
      return
    if _has_sdk_v2():
      from ._daytona_v2_sandbox import DaytonaV2Sandbox

      # An empty string stands for the default, as with SDK 0.x.
      self._v2_sandbox = await DaytonaV2Sandbox.create(
          # SDK 2.x refuses an Image of SDK 0.x itself.
          image=cast("str | ImageBuilder | None", self._image or None),
          timeout=self._timeout,
          api_key=self._api_key or None,
          api_url=self._api_url,
          env_vars=self._env_vars,
          working_dir=_SANDBOX_HOME,
      )
    else:
      self._sandbox = await self._create_sandbox()
    self._is_initialized = True

  @override
  async def close(self) -> None:
    if self._v2_sandbox is not None:
      try:
        await self._v2_sandbox.close()
      finally:
        self._v2_sandbox = None
        self._is_initialized = False
      return

    if self._sandbox is not None:
      await self._sandbox.delete()
      self._sandbox = None
      if self._client is not None:
        # Close the AsyncDaytona client to release its underlying HTTP
        # sessions and avoid leaking sockets across create/close cycles.
        await self._client.close()
      self._client = None
      self._is_initialized = False

  @override
  async def execute(
      self,
      command: str,
      *,
      timeout: float | None = None,
      ctx: Context | None = None,
  ) -> ExecutionResult:
    if self._v2_sandbox is not None:
      return await self._v2_sandbox.execute(command, timeout=timeout)

    sandbox = await self._ensure_sandbox()

    # timeout needs to be int for daytona SDK
    timeout_int = int(timeout) if timeout is not None else self._timeout

    try:
      response: ExecuteResponse = await sandbox.process.exec(
          command=command,
          timeout=timeout_int,
      )
    except Exception as e:
      # If Daytona has specific Timeout exceptions, they should be handled,
      # but a generic fallback is catching and logging/translating.
      from daytona import DaytonaError

      if isinstance(e, DaytonaError) and "timeout" in str(e).lower():
        return ExecutionResult(exit_code=-1, timed_out=True)
      # Otherwise raise
      raise e

    return ExecutionResult(
        exit_code=response.exit_code or 0,
        stdout=response.artifacts.stdout if response.artifacts else "",
        # Daytona process.exec combines stdout and stderr into stdout.
        stderr="",
    )

  @override
  async def read_file(
      self,
      path: str | os.PathLike[str],
      *,
      ctx: Context | None = None,
  ) -> bytes:
    resolved = self._resolve_path(path)
    if self._v2_sandbox is not None:
      return await self._v2_sandbox.read_file(resolved)

    sandbox = await self._ensure_sandbox()
    try:
      content = await sandbox.fs.download_file(resolved)
      if content is None:
        raise FileNotFoundError(resolved)
      return bytes(content)
    except Exception as e:
      from daytona import DaytonaNotFoundError

      if isinstance(e, DaytonaNotFoundError):
        raise FileNotFoundError(resolved) from e
      raise e

  @override
  async def read_file_stream(
      self,
      path: str | os.PathLike[str],
      *,
      ctx: Context | None = None,
  ) -> AsyncGenerator[bytes, None]:
    resolved = self._resolve_path(path)
    if self._v2_sandbox is not None:
      stream = self._v2_sandbox.read_file_stream(resolved)
      async with contextlib.aclosing(stream):
        async for chunk in stream:
          yield chunk
      return

    from daytona import DaytonaError
    from daytona import DaytonaNotFoundError

    sandbox = await self._ensure_sandbox()
    received = False
    try:
      # SDK stub types the stream as AsyncIterator, omitting aclose().
      chunks = cast(
          _ClosableBytesStream,
          await sandbox.fs.download_file_stream(resolved),
      )
      async with contextlib.aclosing(chunks):
        async for chunk in chunks:
          received = True
          yield bytes(chunk)
      return
    except DaytonaNotFoundError as e:
      raise FileNotFoundError(resolved) from e
    except DaytonaError as e:
      # download_file_stream raises this for an empty file, where read_file
      # returns b''; only then fall back to read_file so both agree.
      if (
          received
          or e.status_code is not None
          or not str(e).endswith(f"No file data received for: {resolved}")
      ):
        raise
    content = await self.read_file(path)
    if content:
      yield content

  @override
  async def write_file(
      self,
      path: str | os.PathLike[str],
      content: str | bytes,
      *,
      ctx: Context | None = None,
  ) -> None:
    resolved = self._resolve_path(path)
    if self._v2_sandbox is not None:
      if isinstance(content, str):
        content = content.encode("utf-8")
      await self._v2_sandbox.write_file(resolved, content)
      return

    sandbox = await self._ensure_sandbox()

    # Create parent directory recursively to prevent upload failures
    resolved_path = PurePosixPath(resolved)
    parent = resolved_path.parent
    if parent and parent != PurePosixPath("/"):
      parts = parent.parts
      for i in range(2, len(parts) + 1):
        current = PurePosixPath(*parts[:i])
        try:
          await sandbox.fs.create_folder(str(current), mode="755")
        except Exception as e:
          # If folder already exists, Daytona may raise DaytonaConflictError
          # or similar. We check the message or type if we can, but safely
          # ignoring is fine since the ultimate upload will fail if it's a
          # real issue.
          from daytona import DaytonaConflictError

          if (
              isinstance(e, DaytonaConflictError)
              or "already exists" in str(e).lower()
          ):
            continue

    # Daytona's upload_file accepts bytes directly
    if isinstance(content, str):
      content_bytes = content.encode("utf-8")
    else:
      content_bytes = content

    await sandbox.fs.upload_file(content_bytes, resolved)

  async def _create_sandbox(self) -> AsyncSandbox:
    try:
      from daytona import AsyncDaytona
      from daytona import CreateSandboxFromImageParams  # type: ignore[attr-defined]  # Not in SDK 2.x.
      from daytona import CreateSandboxFromSnapshotParams  # type: ignore[attr-defined]  # Not in SDK 2.x.
      from daytona import DaytonaConfig
    except ImportError as e:
      raise ImportError(
          "The daytona package is required to use DaytonaEnvironment. Install"
          " it with `pip install google-adk[daytona]`."
      ) from e

    config_args: dict[str, Any] = {}
    if self._api_key:
      config_args["api_key"] = self._api_key
    if self._api_url:
      config_args["api_url"] = self._api_url

    config = DaytonaConfig(**config_args) if config_args else None
    # This is SDK 0.x, whose AsyncDaytona is the v0 client itself.
    client = cast("AsyncDaytonaV0Client", AsyncDaytona(config=config))
    self._client = client

    auto_stop_interval_mins = self._timeout // 60
    if self._timeout > 0 and auto_stop_interval_mins == 0:
      auto_stop_interval_mins = 1

    params: CreateSandboxFromImageParams | CreateSandboxFromSnapshotParams
    if self._image:
      params = CreateSandboxFromImageParams(
          image=self._image,
          env_vars=self._env_vars or {},
          auto_stop_interval=auto_stop_interval_mins,
          auto_delete_interval=0,
      )
    else:
      params = CreateSandboxFromSnapshotParams(
          language="python",
          env_vars=self._env_vars or {},
          auto_stop_interval=auto_stop_interval_mins,
          auto_delete_interval=0,
      )

    return await client.create(params)

  async def _ensure_sandbox(self) -> AsyncSandbox:
    sandbox = self._sandbox
    if sandbox is None:
      raise RuntimeError("Sandbox is not started. Call initialize() first.")
    await sandbox.refresh_activity()
    return sandbox

  def _resolve_path(self, path: str | os.PathLike[str]) -> str:
    """Resolve a relative path against the sandbox working directory."""
    return resolve_sandbox_path(path, workspace_root=_SANDBOX_HOME)
