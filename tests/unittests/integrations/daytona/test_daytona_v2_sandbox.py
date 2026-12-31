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

"""Tests for DaytonaEnvironment with SDK 2.x, which runs on Daytona v2.

Only the requests of the SDK are faked. The fakes have the signatures of the
installed SDK, and the errors and results are its own.
"""

import asyncio
import contextlib
from pathlib import Path
import tempfile
from unittest import mock

from daytona import AsyncDaytona
from daytona import DaytonaConfig
from daytona import DaytonaError
from daytona.v2 import AsyncFileSystemService
from daytona.v2 import AsyncImagesService
from daytona.v2 import AsyncSandbox
from daytona.v2 import FileNotFoundError as DaytonaFileNotFoundError
from daytona.v2 import ImageBuilder
from daytona.v2 import ImageNotFoundError
from daytona.v2 import ProcessResult
from daytona.v2 import QueueTimeoutError
from daytona.v2 import RequestTimeoutError
from daytona.v2 import SandboxCreateConnectionError
from daytona.v2 import SandboxCreateRequestTimeoutError
from daytona.v2 import SandboxTerminalStateError
from daytona.v2.daytona import AsyncDaytona as AsyncDaytonaV2
from google.adk.integrations.daytona import _daytona_v2_sandbox
from google.adk.integrations.daytona import DaytonaEnvironment
import pytest


def _result(**kwargs) -> ProcessResult:
  fields = {"process_id": "p_1", "reason": "exited", "exit_code": 0} | kwargs
  return ProcessResult(**fields)


@pytest.fixture(autouse=True)
def _no_api_url(monkeypatch):
  monkeypatch.delenv("DAYTONA_API_URL", raising=False)


@pytest.fixture(name="sandbox")
def _sandbox() -> mock.NonCallableMagicMock:
  """A started sandbox in which every command succeeds."""
  sandbox = mock.create_autospec(AsyncSandbox, instance=True)
  sandbox.id = "sbx_1"
  sandbox.state = "started"
  sandbox.exec.return_value = _result()
  sandbox.fs = mock.create_autospec(AsyncFileSystemService, instance=True)
  return sandbox


@pytest.fixture(name="client")
def _client(sandbox) -> mock.NonCallableMagicMock:
  """The v2 client, whose create returns the sandbox."""
  client = mock.create_autospec(AsyncDaytonaV2, instance=True)
  client.create.return_value = sandbox
  client.images = mock.create_autospec(AsyncImagesService, instance=True)
  return client


@pytest.fixture(name="root_class", autouse=True)
def _root_class(client):
  """The class of the root client that DaytonaEnvironment builds."""
  root = mock.create_autospec(AsyncDaytona, instance=True)
  root.v2 = client
  with mock.patch.object(
      _daytona_v2_sandbox, "AsyncDaytona", autospec=True, return_value=root
  ) as root_class:
    yield root_class


@pytest.fixture(name="env")
async def _env() -> DaytonaEnvironment:
  """An initialized environment."""
  env = DaytonaEnvironment()
  await env.initialize()
  return env


async def test_initialize_creates_sandbox_with_bounded_queue_and_lifetime(
    client,
):
  """Neither a queued nor an abandoned sandbox can live on by itself."""
  env = DaytonaEnvironment(env_vars={"A": "1"})

  await env.initialize()

  assert env.is_initialized is True
  client.create.assert_awaited_once_with(
      None,
      env={"A": "1"},
      lifecycle_policy={
          "timeout_seconds": 300,
          "on_timeout": "delete",
          "idle_expiry_seconds": -1,
      },
      create_timeout_seconds=60,
      idempotency_key=mock.ANY,
      wait_seconds=75,
  )


@pytest.mark.parametrize(
    ("timeout", "lifetime"),
    [
        pytest.param(600, 600, id="timeout"),
        pytest.param(5, 120, id="covers the start"),
        pytest.param(0, 86_400, id="no timeout"),
    ],
)
async def test_initialize_derives_lifetime_from_timeout(
    client, timeout, lifetime
):
  await DaytonaEnvironment(timeout=timeout).initialize()

  policy = client.create.call_args.kwargs["lifecycle_policy"]
  assert policy["timeout_seconds"] == lifetime


async def test_initialize_makes_working_dir_as_root(sandbox):
  """The user of a custom image may not be allowed to create it."""
  await DaytonaEnvironment().initialize()

  sandbox.exec.assert_awaited_once_with(
      argv=["mkdir", "-p", "-m", "777", "/workspaces"],
      user="root",
      execution_timeout=60,
  )


async def test_initialize_is_idempotent(client):
  env = DaytonaEnvironment()

  await env.initialize()
  await env.initialize()

  client.create.assert_awaited_once()


async def test_initialize_uses_api_key(root_class):
  await DaytonaEnvironment(api_key="my-key").initialize()

  root_class.assert_called_once_with(DaytonaConfig(api_key="my-key"))


async def test_empty_settings_select_the_defaults(client, root_class):
  """SDK 2.x refuses the empty strings that an unset variable can leave."""
  await DaytonaEnvironment(image="", api_key="", api_url="").initialize()

  root_class.assert_called_once_with(DaytonaConfig(api_key=None))
  assert client.create.await_args.args == (None,)


@pytest.mark.parametrize("source", ["argument", "environment variable"])
async def test_custom_api_url_is_refused(root_class, monkeypatch, source):
  """SDK 2.x would send the API key to Daytona Cloud instead."""
  url = "https://daytona.example.com/api"
  if source == "argument":
    env = DaytonaEnvironment(api_url=url)
  else:
    monkeypatch.setenv("DAYTONA_API_URL", url)
    env = DaytonaEnvironment()

  with pytest.raises(ValueError, match="daytona>=0.191,<1"):
    await env.initialize()

  root_class.assert_not_called()


@pytest.mark.parametrize(
    "url", ["https://app.daytona.io/api", "https://api.daytona.com/"]
)
async def test_daytona_cloud_api_url_is_accepted(url):
  env = DaytonaEnvironment(api_url=url)

  await env.initialize()

  assert env.is_initialized is True


async def test_image_in_daytona_is_used_directly(client):
  await DaytonaEnvironment(image="my-image").initialize()

  assert client.create.await_args.args == ("my-image",)
  client.images.pull.assert_not_awaited()


async def test_registry_reference_is_imported(client, sandbox):
  client.create.side_effect = [ImageNotFoundError("not found"), sandbox]
  client.images.pull.return_value = mock.Mock(id="img_1")

  await DaytonaEnvironment(image="python:3.12").initialize()

  client.images.pull.assert_awaited_once_with(
      "python:3.12", timeout=600, create_timeout_seconds=600
  )
  images = [call.args[0] for call in client.create.await_args_list]
  assert images == ["python:3.12", "img_1"]


async def test_image_builder_is_built(client):
  builder = ImageBuilder.debian_slim("3.12").pip_install("pandas")
  client.images.build.return_value = mock.Mock(id="img_1", status="pending")
  client.images.get.return_value = mock.Mock(id="img_1", status="ready")

  await DaytonaEnvironment(image=builder).initialize()

  client.images.build.assert_awaited_once_with(
      builder, create_timeout_seconds=600
  )
  client.images.get.assert_awaited_once_with("img_1", wait="ready", timeout=600)
  assert client.create.await_args.args == ("img_1",)


async def test_failed_image_build_raises_and_closes_client(client, root_class):
  client.images.build.return_value = mock.Mock(id="img_1", status="pending")
  client.images.get.return_value = mock.Mock(status="failed", error="no pip")
  env = DaytonaEnvironment(image=ImageBuilder.debian_slim("3.12"))

  with pytest.raises(RuntimeError, match="no pip"):
    await env.initialize()

  client.create.assert_not_awaited()
  root_class.return_value.close.assert_awaited_once()


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(
            QueueTimeoutError(
                "sbx_1", "error", reason="queue_timed_out", operation="create"
            ),
            id="no capacity",
        ),
        pytest.param(
            SandboxTerminalStateError(
                "sbx_1", "error", reason="boot_timed_out", operation="create"
            ),
            id="failed boot",
        ),
    ],
)
async def test_sandbox_that_does_not_start_is_deleted(
    client, root_class, error
):
  """The failure is raised as it is, and the create is not repeated."""
  client.create.side_effect = error
  env = DaytonaEnvironment()

  with pytest.raises(type(error)) as raised:
    await env.initialize()

  assert raised.value is error
  assert env.is_initialized is False
  client.create.assert_awaited_once()
  client.delete.assert_awaited_once_with("sbx_1")
  root_class.return_value.close.assert_awaited_once()


async def test_initialize_waits_for_sandbox_returned_early(sandbox, client):
  """create() returns a sandbox that is not started if a state read fails."""
  sandbox.state = "creating"

  await DaytonaEnvironment().initialize()

  sandbox.wait.assert_awaited_once()
  assert 0 < sandbox.wait.await_args.kwargs["timeout"] <= 75
  client.delete.assert_not_awaited()


async def test_sandbox_still_not_started_after_wait_is_deleted(sandbox, client):
  sandbox.state = "queued"
  sandbox.wait.side_effect = RequestTimeoutError("not started in time")

  with pytest.raises(RequestTimeoutError):
    await DaytonaEnvironment().initialize()

  client.delete.assert_awaited_once_with("sbx_1")


async def test_sandbox_without_working_dir_is_deleted(sandbox, client):
  sandbox.exec.return_value = _result(exit_code=1, stderr="read-only")

  with pytest.raises(RuntimeError, match="read-only"):
    await DaytonaEnvironment().initialize()

  client.delete.assert_awaited_once_with("sbx_1")


async def test_cancelled_initialize_deletes_sandbox(client, sandbox):
  """Repeating the create under its key finds the sandbox of a lost answer."""
  creating = asyncio.Event()

  async def _create(image, *, wait_seconds, **kwargs):
    if wait_seconds:
      creating.set()
      await asyncio.Event().wait()
    return sandbox

  client.create.side_effect = _create
  env = DaytonaEnvironment()
  task = asyncio.create_task(env.initialize())
  await creating.wait()

  task.cancel()
  with pytest.raises(asyncio.CancelledError):
    await task

  first, second = client.create.await_args_list
  assert second.kwargs == first.kwargs | {"wait_seconds": 0}
  client.delete.assert_awaited_once_with("sbx_1")
  assert env.is_initialized is False


async def test_initialize_cancelled_after_create_deletes_sandbox(
    client, sandbox
):
  sandbox.exec.side_effect = asyncio.CancelledError

  with pytest.raises(asyncio.CancelledError):
    await DaytonaEnvironment().initialize()

  client.create.assert_awaited_once()
  client.delete.assert_awaited_once_with("sbx_1")


@pytest.mark.parametrize(
    "error",
    [
        SandboxCreateConnectionError("key", "connection reset"),
        SandboxCreateRequestTimeoutError("key"),
    ],
    ids=["connection", "timeout"],
)
async def test_sandbox_of_create_without_answer_is_deleted(
    client, sandbox, error
):
  client.create.side_effect = [error, sandbox]

  with pytest.raises(type(error)):
    await DaytonaEnvironment().initialize()

  client.delete.assert_awaited_once_with("sbx_1")


async def test_failed_sandbox_of_create_without_answer_is_deleted(client):
  client.create.side_effect = [
      SandboxCreateConnectionError("key", "connection reset"),
      SandboxTerminalStateError("sbx_1", "error"),
  ]

  with pytest.raises(SandboxCreateConnectionError):
    await DaytonaEnvironment().initialize()

  client.delete.assert_awaited_once_with("sbx_1")


@pytest.mark.parametrize("failing", ["create", "delete"])
async def test_failed_cleanup_does_not_hide_cancellation(
    client, sandbox, failing
):
  client.create.side_effect = [asyncio.CancelledError, sandbox]
  if failing == "create":
    client.create.side_effect = [asyncio.CancelledError, DaytonaError("down")]
  else:
    client.delete.side_effect = DaytonaError("down")

  with pytest.raises(asyncio.CancelledError):
    await DaytonaEnvironment().initialize()


async def test_close_deletes_sandbox_and_is_idempotent(
    env, sandbox, root_class
):
  await env.close()
  await env.close()

  sandbox.delete.assert_awaited_once()
  root_class.return_value.close.assert_awaited_once()
  assert env.is_initialized is False


async def test_closed_environment_can_be_initialized_again(env, client):
  await env.close()

  await env.initialize()

  assert client.create.await_count == 2


async def test_failed_close_releases_client(env, sandbox, root_class):
  sandbox.delete.side_effect = DaytonaError("down")

  with pytest.raises(DaytonaError, match="down"):
    await env.close()

  root_class.return_value.close.assert_awaited_once()
  assert env.is_initialized is False


async def test_execute_returns_separate_streams(env, sandbox):
  sandbox.exec.return_value = _result(exit_code=3, stdout="out", stderr="err")

  result = await env.execute("make", timeout=2.5)

  assert (result.exit_code, result.stdout, result.stderr) == (3, "out", "err")
  assert result.timed_out is False
  sandbox.exec.assert_awaited_with(
      "make", cwd="/workspaces", execution_timeout=2.5
  )


async def test_execute_without_timeout_uses_that_of_environment(sandbox):
  env = DaytonaEnvironment(timeout=600)
  await env.initialize()

  await env.execute("make")

  assert sandbox.exec.await_args.kwargs["execution_timeout"] == 600


async def test_execute_timeout_keeps_output(env, sandbox):
  sandbox.exec.return_value = _result(
      reason="timed_out", exit_code=None, signal="KILL", stdout="so far"
  )

  result = await env.execute("sleep 999", timeout=1)

  assert result.timed_out is True
  assert (result.exit_code, result.stdout, result.stderr) == (-1, "so far", "")


async def test_execute_reports_command_without_exit_code(env, sandbox):
  sandbox.exec.return_value = _result(
      reason="signaled", exit_code=None, signal="KILL", stderr="oops"
  )

  result = await env.execute("make")

  assert result.exit_code == -1
  assert result.stderr == "oops\nCommand ended by KILL."
  assert result.timed_out is False


@pytest.mark.parametrize(
    "operation",
    [
        lambda env: env.execute("ls", timeout=30),
        lambda env: env.read_file("a.txt"),
        lambda env: env.write_file("a.txt", "x"),
    ],
    ids=["execute", "read_file", "write_file"],
)
async def test_operation_renews_lifetime(env, sandbox, operation):
  await operation(env)

  sandbox.update_lifecycle_policy.assert_awaited_once_with(timeout_seconds=300)


async def test_short_timeout_keeps_sandbox_for_a_minute(sandbox):
  """The model may need longer than a command timeout for its next step."""
  env = DaytonaEnvironment(timeout=5)
  await env.initialize()

  await env.write_file("a.txt", "x")

  sandbox.update_lifecycle_policy.assert_awaited_once_with(timeout_seconds=60)


async def test_lifetime_outlasts_long_command(env, sandbox):
  """A file read next to the command does not shorten the lifetime again."""
  await env.execute("train", timeout=3600)
  await env.read_file("log.txt")

  sandbox.update_lifecycle_policy.assert_awaited_once_with(timeout_seconds=3630)


async def test_lifetime_stays_within_maximum(sandbox):
  """Daytona refuses a longer lifetime than its maximum."""
  env = DaytonaEnvironment(timeout=86_400)
  await env.initialize()

  await env.execute("train")

  sandbox.update_lifecycle_policy.assert_awaited_once_with(
      timeout_seconds=86_400
  )


async def test_read_file_returns_bytes(env, sandbox):
  sandbox.fs.read_bytes.return_value = b"data"

  assert await env.read_file("sub/../notes.txt") == b"data"

  sandbox.fs.read_bytes.assert_awaited_once_with("/workspaces/notes.txt")


async def test_read_file_stream_yields_chunks_from_temporary_file(
    env, sandbox, monkeypatch, tmp_path
):
  data = bytes(range(256)) * 1024

  async def _download(remote_path, local_path):
    assert remote_path == "/workspaces/big.bin"
    Path(local_path).write_bytes(data)

  sandbox.fs.download_file.side_effect = _download
  monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

  chunks = [chunk async for chunk in env.read_file_stream("big.bin")]

  assert b"".join(chunks) == data
  assert len(chunks) > 1
  assert not list(tmp_path.iterdir())


async def test_read_file_stream_removes_temporary_file_on_early_exit(
    env, sandbox, monkeypatch, tmp_path
):
  async def _download(remote_path, local_path):
    Path(local_path).write_bytes(b"x" * 1_000_000)

  sandbox.fs.download_file.side_effect = _download
  monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))

  async with contextlib.aclosing(env.read_file_stream("big.bin")) as stream:
    async for _ in stream:
      break

  assert not list(tmp_path.iterdir())


async def test_missing_file_raises_file_not_found(env, sandbox):
  error = DaytonaFileNotFoundError("no such file")
  sandbox.fs.read_bytes.side_effect = error
  sandbox.fs.download_file.side_effect = error

  with pytest.raises(FileNotFoundError, match="/workspaces/missing.txt"):
    await env.read_file("missing.txt")
  with pytest.raises(FileNotFoundError, match="/workspaces/missing.txt"):
    await anext(env.read_file_stream("missing.txt"))


@pytest.mark.parametrize(
    ("content", "written"),
    [("grüße", "grüße".encode("utf-8")), (b"\x00\xff", b"\x00\xff")],
    ids=["text", "bytes"],
)
async def test_write_file_writes_bytes(env, sandbox, content, written):
  await env.write_file("sub/out.txt", content)

  sandbox.fs.write_bytes.assert_awaited_once_with(
      "/workspaces/sub/out.txt", written
  )


async def test_path_escape_is_rejected_before_any_request(env, sandbox):
  with pytest.raises(ValueError, match="escapes working directory"):
    await env.read_file("../../etc/passwd")

  sandbox.update_lifecycle_policy.assert_not_awaited()
  sandbox.fs.read_bytes.assert_not_awaited()
