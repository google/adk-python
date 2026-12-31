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

"""The Daytona v2 sandbox that DaytonaEnvironment uses with SDK 2.x.

SDK 0.x has no ``daytona.v2``, so this module can only be imported with 2.x.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from collections.abc import Awaitable
from collections.abc import Callable
import functools
import logging
import math
import os
import tempfile
import time
import uuid

from daytona import AsyncDaytona
from daytona import AsyncDaytonaV2Client
from daytona import DaytonaConfig
from daytona import DaytonaError
from daytona import DEFAULT_V2_API_URL
from daytona import V0_API_URL
from daytona.v2 import AsyncSandbox
from daytona.v2 import DISABLED
from daytona.v2 import FileNotFoundError as DaytonaFileNotFoundError
from daytona.v2 import ImageBuilder
from daytona.v2 import ImageNotFoundError
from daytona.v2 import SandboxCreateConnectionError
from daytona.v2 import SandboxCreateRequestTimeoutError
from daytona.v2 import SandboxTerminalStateError

from ...environment._base_environment import ExecutionResult

logger = logging.getLogger("google_adk." + __name__)

# Seconds a new sandbox has to get capacity and boot. SDK 0.x waits as long.
_START_TIMEOUT = 60
# Seconds the client waits beyond that, for Daytona to report a missed start.
_START_GRACE = 15
# Seconds an image import or build may take.
_IMAGE_TIMEOUT = 600
# Seconds a sandbox outlives the timeout of a command.
_COMMAND_GRACE = 30
# Seconds a sandbox lives at least. SDK 0.x rounds shorter timeouts up as well.
_MIN_LIFETIME = 60
# Seconds of the longest lifetime that Daytona allows by default.
_MAX_LIFETIME = 86_400
_READ_CHUNK_SIZE = 64 * 1024


class DaytonaV2Sandbox:
  """A Daytona v2 sandbox that is deleted by ``close()`` or when unused.

  Daytona v2 deletes a sandbox when its lifetime ends, even while it is in use.
  Each operation therefore renews the lifetime first, so that it only ends
  ``timeout`` seconds after the last operation.
  """

  def __init__(
      self,
      client: AsyncDaytona,
      sandbox: AsyncSandbox,
      *,
      timeout: int,
      lifetime: int,
      working_dir: str,
  ):
    self._client = client
    self._sandbox = sandbox
    self._timeout = timeout
    self._lifetime = lifetime
    self._working_dir = working_dir
    self._lifetime_lock = asyncio.Lock()
    # The time.monotonic() at which the lifetime ends. Zero makes the first
    # operation renew it.
    self._expires_at = 0.0

  @classmethod
  async def create(
      cls,
      *,
      image: str | ImageBuilder | None,
      timeout: int,
      api_key: str | None,
      api_url: str | None,
      env_vars: dict[str, str] | None,
      working_dir: str,
  ) -> DaytonaV2Sandbox:
    """Creates a sandbox and waits until it runs.

    The arguments are those of ``DaytonaEnvironment``, and ``working_dir`` is
    the directory to create and to run commands in.

    Raises:
      ValueError: If the API URL is not Daytona Cloud's.
      DaytonaError: If the sandbox is refused, fails, or does not start in time.
      RuntimeError: If the image or the working directory cannot be made.
    """
    _check_api_url(api_url)
    # With SDK 0.x, a timeout of 0 keeps the sandbox. The longest lifetime comes
    # closest to that.
    lifetime = max(timeout, _MIN_LIFETIME) if timeout else _MAX_LIFETIME
    client = AsyncDaytona(DaytonaConfig(api_key=api_key))
    try:
      sandbox = await _create_sandbox(
          client.v2,
          image,
          lifetime=lifetime,
          env_vars=env_vars,
          working_dir=working_dir,
      )
    except BaseException:
      await client.close()
      raise
    return cls(
        client,
        sandbox,
        timeout=timeout,
        lifetime=lifetime,
        working_dir=working_dir,
    )

  async def close(self) -> None:
    """Deletes the sandbox and closes the client."""
    try:
      await self._sandbox.delete()
    finally:
      await self._client.close()

  async def execute(
      self, command: str, *, timeout: float | None
  ) -> ExecutionResult:
    """Runs a shell command in the working directory."""
    if timeout is None:
      timeout = self._timeout
    # A timeout of 0 lets the command run without one.
    await self._renew_lifetime(
        timeout + _COMMAND_GRACE if timeout else _MAX_LIFETIME
    )
    result = await self._sandbox.exec(
        command, cwd=self._working_dir, execution_timeout=timeout
    )
    timed_out = result.reason == "timed_out"
    stderr = result.stderr
    if result.exit_code is None and not timed_out:
      cause = f"Command ended by {result.signal or result.reason}."
      stderr = f"{stderr}\n{cause}" if stderr else cause
    return ExecutionResult(
        exit_code=-1 if result.exit_code is None else result.exit_code,
        stdout=result.stdout,
        stderr=stderr,
        timed_out=timed_out,
    )

  async def read_file(self, path: str) -> bytes:
    """Returns the contents of the file at an absolute path."""
    await self._renew_lifetime()
    try:
      return await self._sandbox.fs.read_bytes(path)
    except DaytonaFileNotFoundError as e:
      raise FileNotFoundError(path) from e

  async def read_file_stream(self, path: str) -> AsyncGenerator[bytes, None]:
    """Yields the contents of the file at an absolute path in chunks."""
    await self._renew_lifetime()
    # The SDK streams a download only into a local file. Reading from that one
    # keeps a large file out of memory.
    with tempfile.TemporaryDirectory(prefix="adk_daytona_") as directory:
      local_path = os.path.join(directory, "download")
      try:
        await self._sandbox.fs.download_file(path, local_path)
      except DaytonaFileNotFoundError as e:
        raise FileNotFoundError(path) from e
      with await asyncio.to_thread(open, local_path, "rb") as file:
        while chunk := await asyncio.to_thread(file.read, _READ_CHUNK_SIZE):
          yield chunk

  async def write_file(self, path: str, content: bytes) -> None:
    """Writes a file at an absolute path, creating missing directories."""
    await self._renew_lifetime()
    await self._sandbox.fs.write_bytes(path, content)

  async def _renew_lifetime(self, seconds: float = 0) -> None:
    """Restarts the lifetime, extended to ``seconds`` if that is longer."""
    lifetime = math.ceil(max(self._lifetime, min(seconds, _MAX_LIFETIME)))
    async with self._lifetime_lock:
      expires_at = time.monotonic() + lifetime
      # Never shorten the lifetime: a longer command may still be running.
      if expires_at > self._expires_at:
        await self._sandbox.update_lifecycle_policy(timeout_seconds=lifetime)
        self._expires_at = expires_at


def _check_api_url(api_url: str | None) -> None:
  """Raises for an API URL other than Daytona Cloud's.

  SDK 2.x ignores ``DAYTONA_API_URL`` and always connects to Daytona Cloud, so
  the API key and files meant for a self-hosted Daytona would go there.
  """
  url = (api_url or os.environ.get("DAYTONA_API_URL", "")).strip().rstrip("/")
  if url and url not in (V0_API_URL, DEFAULT_V2_API_URL):
    raise ValueError(
        "Daytona SDK 2.x connects only to Daytona Cloud and cannot use the API"
        " URL from `api_url` or DAYTONA_API_URL. To use it, install"
        " `daytona>=0.191,<1` instead of the `daytona` extra."
    )


async def _create_sandbox(
    client: AsyncDaytonaV2Client,
    image: str | ImageBuilder | None,
    *,
    lifetime: int,
    env_vars: dict[str, str] | None,
    working_dir: str,
) -> AsyncSandbox:
  """Starts a sandbox, first building or importing its image if needed."""
  start = functools.partial(
      _start_sandbox,
      client,
      lifetime=lifetime,
      env_vars=env_vars,
      working_dir=working_dir,
  )
  if image is None:
    return await start(None)
  if not isinstance(image, str):
    return await start(await _build_image(client, image))
  try:
    return await start(image)
  except ImageNotFoundError:
    # Daytona v2 starts a sandbox only from an image it holds, so it first has
    # to import one that is a registry reference, such as "python:3.12".
    pulled = await client.images.pull(
        image, timeout=_IMAGE_TIMEOUT, create_timeout_seconds=_IMAGE_TIMEOUT
    )
    return await start(pulled.id)


async def _build_image(
    client: AsyncDaytonaV2Client, builder: ImageBuilder
) -> str:
  """Builds an image and returns its ID."""
  image = await client.images.build(
      builder, create_timeout_seconds=_IMAGE_TIMEOUT
  )
  image = await client.images.get(
      image.id, wait="ready", timeout=_IMAGE_TIMEOUT
  )
  if image.status != "ready":
    raise RuntimeError(f"Daytona could not build the image: {image.error}")
  return image.id


async def _start_sandbox(
    client: AsyncDaytonaV2Client,
    image: str | None,
    *,
    lifetime: int,
    env_vars: dict[str, str] | None,
    working_dir: str,
) -> AsyncSandbox:
  """Starts a sandbox, leaving none behind if that fails or is cancelled."""
  create = functools.partial(
      client.create,
      image,
      env=env_vars,
      lifecycle_policy={
          # Counts from the create, so it has to cover the start.
          "timeout_seconds": max(lifetime, 2 * _START_TIMEOUT),
          "on_timeout": "delete",
          # Overrides an idle timeout that the Daytona project may default to.
          "idle_expiry_seconds": DISABLED,
      },
      # By default, a sandbox without capacity stays queued for up to a day and
      # can start long after the caller has given up.
      create_timeout_seconds=_START_TIMEOUT,
      idempotency_key=uuid.uuid4().hex,
  )
  deadline = time.monotonic() + _START_TIMEOUT + _START_GRACE
  try:
    sandbox = await create(wait_seconds=_START_TIMEOUT + _START_GRACE)
  except SandboxTerminalStateError as e:
    await _delete_sandbox(client, e.sandbox_id)
    raise
  except (
      asyncio.CancelledError,
      SandboxCreateConnectionError,
      SandboxCreateRequestTimeoutError,
  ):
    await _delete_interrupted_create(client, create)
    raise
  try:
    if sandbox.state != "started":
      # create() returns early if it cannot read the state. A wait of 0 seconds
      # would have no limit.
      await sandbox.wait(timeout=max(1, deadline - time.monotonic()))
    # The user of a custom image may be unable to write to "/", so root creates
    # the directory and lets every user write to it.
    result = await sandbox.exec(
        argv=["mkdir", "-p", "-m", "777", working_dir],
        user="root",
        execution_timeout=_START_TIMEOUT,
    )
    if result.exit_code != 0:
      raise RuntimeError(f"Could not create {working_dir}: {result.stderr}")
  except BaseException:
    await _delete_sandbox(client, sandbox.id)
    raise
  logger.debug("Started Daytona sandbox %s", sandbox.id)
  return sandbox


async def _delete_interrupted_create(
    client: AsyncDaytonaV2Client, create: Callable[..., Awaitable[AsyncSandbox]]
) -> None:
  """Deletes the sandbox of a create that ended before returning its ID.

  Daytona may have accepted that create. Sending it again with the same
  idempotency key returns the same sandbox.
  """
  try:
    sandbox_id = (await create(wait_seconds=0)).id
  except SandboxTerminalStateError as e:
    sandbox_id = e.sandbox_id
  except DaytonaError:
    logger.warning(
        "Could not look for a Daytona sandbox left by an interrupted create."
        " If there is one, it is deleted when its lifetime ends.",
        exc_info=True,
    )
    return
  await _delete_sandbox(client, sandbox_id)


async def _delete_sandbox(
    client: AsyncDaytonaV2Client, sandbox_id: str
) -> None:
  """Deletes a sandbox that failed to start, logging a failure to do so."""
  try:
    await client.delete(sandbox_id)
  except DaytonaError:
    logger.warning(
        "Could not delete Daytona sandbox %s. It is deleted when its lifetime"
        " ends.",
        sandbox_id,
        exc_info=True,
    )
