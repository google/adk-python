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

from __future__ import annotations

import base64
import io
import logging
import mimetypes
import os
import posixpath
import tarfile
import threading
from typing import Any
from typing import cast
import weakref

import docker
from docker.client import DockerClient
from docker.models.containers import Container
from pydantic import Field
from pydantic import PrivateAttr
from typing_extensions import override

from ..agents.invocation_context import InvocationContext
from .base_code_executor import BaseCodeExecutor
from .code_execution_utils import CodeExecutionInput
from .code_execution_utils import CodeExecutionResult
from .code_execution_utils import File

logger = logging.getLogger('google_adk.' + __name__)
DEFAULT_IMAGE_TAG = 'adk-code-executor:latest'

# Reported by the supervisor below when it kills a run that hit the bound.
# Follows the convention of coreutils `timeout`; unlike 128 + SIGALRM it is not
# something the executed code produces by letting an alarm of its own fire.
_TIMEOUT_EXIT_CODE = 124

# Bounds what is read back from output_dir, since the executed code is untrusted
# and could otherwise exhaust the agent process's memory.
_MAX_OUTPUT_ARCHIVE_BYTES = 100 * 1024 * 1024

# Runs the code under a supervisor that enforces a hard wall-clock bound inside
# the container. The code runs in a forked child in its own process group; the
# supervisor waits for it and, when the bound expires, SIGKILLs the whole group
# and exits with `_TIMEOUT_EXIT_CODE`. The group is also swept once the code
# finishes normally, so nothing it started is left running in the shared
# container (a leftover process would also hold the exec's output open).
#
# Two properties matter for code that may be hostile: the deadline lives in a
# process the code never runs in, so it cannot be disarmed from inside (an
# alarm armed in the executing process could be cancelled with one call), and
# SIGKILL to the group reaches what the code spawned, not just its top frame.
# The code is passed as an argument rather than inlined so that tracebacks keep
# the original line numbers, and argv is restored to what `python3 -c` would
# have given so that code parsing arguments still works.
#
# Not covered: code that deliberately leaves the group (`os.setsid()`) or
# double-forks away survives the bound until the container is torn down.
_TIMEOUT_WRAPPER = """\
import os, signal, sys

_timeout = int(sys.argv[1])
_source = sys.argv[2]
del sys.argv[1:]

_pid = os.fork()
if _pid == 0:
  try:
    os.setpgid(0, 0)
  except OSError:
    pass
  exec(compile(_source, '<adk_code>', 'exec'), {'__name__': '__main__'})
else:

  def _sweep_group():
    try:
      os.killpg(_pid, signal.SIGKILL)
    except OSError:
      pass

  def _expire(_signum, _frame):
    _sweep_group()
    try:
      os.kill(_pid, signal.SIGKILL)
    except OSError:
      pass
    os._exit(%d)

  try:
    os.setpgid(_pid, _pid)
  except OSError:
    pass
  signal.signal(signal.SIGALRM, _expire)
  signal.alarm(_timeout)
  _status = os.waitpid(_pid, 0)[1]
  signal.alarm(0)
  _sweep_group()
  os._exit(
      128 + os.WTERMSIG(_status)
      if os.WIFSIGNALED(_status)
      else os.WEXITSTATUS(_status)
  )
""" % _TIMEOUT_EXIT_CODE


def _cleanup_container(container: Container | None) -> bool:
  """Stops and removes the container."""
  if not container:
    return True

  try:
    container.stop()
    container.remove()
    logger.info('Container %s stopped and removed.', container.id)
    return True
  except Exception as e:
    try:
      logger.warning('Failed to cleanup container: %s', e)
    except Exception:
      pass
    e.__traceback__ = None
    return False


class ContainerCodeExecutor(BaseCodeExecutor):
  """A code executor that uses a custom container to execute code.

  Security note: this executor runs model-generated code, which may be
  influenced by untrusted input (e.g. via prompt injection). By default the
  container is started with networking disabled and all Linux capabilities
  dropped so that the executed code cannot reach the network (including the
  cloud metadata endpoint at ``169.254.169.254``) or escalate privileges. For
  stronger, kernel-level isolation of untrusted code prefer
  ``GkeCodeExecutor`` (gVisor) or a managed executor
  (``VertexAiCodeExecutor`` / ``AgentEngineSandboxCodeExecutor``).

  Files: input files are written to ``input_dir`` and every file the code
  writes under ``output_dir`` is returned as an output file; both directories
  are emptied before each run. Because ``optimize_data_file`` is not supported,
  the agent flow does not stage files itself: add them with
  ``CodeExecutorContext.add_input_files()``. The code runs in the image's
  working directory, so it must use these absolute paths, and the model has to
  be told them, e.g. in the agent's instruction. Executions are serialized,
  since every run shares the one container and these two directories.

  Attributes:
    base_url: Optional. The base url of the user hosted Docker client.
    image: The tag of the predefined image or custom image to run on the
      container. Either docker_path or image must be set.
    docker_path: The path to the directory containing the Dockerfile. If set,
      build the image from the dockerfile path instead of using the predefined
      image. Either docker_path or image must be set.
    network_enabled: Whether to start the container with networking enabled.
      Defaults to False. Set to True only if the executed code must make network
      requests and you trust it.
    input_dir: The directory in the container where input files will be placed.
    output_dir: The directory in the container where output files will be
      retrieved from.
  """

  base_url: str | None = None
  """
  Optional. The base url of the user hosted Docker client.
  """

  image: str = DEFAULT_IMAGE_TAG
  """
  The tag of the predefined image or custom image to run on the container.
  Either docker_path or image must be set.
  """

  docker_path: str | None = None
  """
  The path to the directory containing the Dockerfile.
  If set, build the image from the dockerfile path instead of using the
  predefined image. Either docker_path or image must be set.
  """

  network_enabled: bool = False
  """
  Whether to start the code execution container with networking enabled.

  Defaults to False so that untrusted, model-generated code cannot reach the
  network -- in particular the cloud metadata endpoint at 169.254.169.254
  (which can yield the host's service-account credentials), internal services,
  or arbitrary exfiltration destinations. Set to True only if the executed
  code must make network requests and you trust it.
  """

  input_dir: str = '/tmp/inputs'
  """
  The directory in the container where input files will be placed.
  """

  output_dir: str = '/tmp/outputs'
  """
  The directory in the container where output files will be retrieved from.
  """

  # Overrides the BaseCodeExecutor attribute: unlike the base default of None,
  # the timeout here is always finite and must be positive (0 would mean no
  # bound at all).
  timeout_seconds: int = Field(default=300, gt=0)
  """The wall-clock timeout in seconds for a single code execution.

  Every execution shares one long-lived container, so an unbounded run (e.g. a
  loop emitted by the model) would keep burning that container's CPU for every
  later caller. Defaults to 300, matching ``GkeCodeExecutor``. A computation
  that legitimately runs longer than the timeout is killed, so raise it rather
  than removing it; ``None`` is rejected, unlike on the base class.

  When the timeout expires the executed code is killed along with the process
  group it runs in, so what it spawned goes with it. Code that deliberately
  detaches from that group keeps running until the container is torn down.
  """

  # Overrides the BaseCodeExecutor attribute: this executor cannot be stateful.
  stateful: bool = Field(default=False, frozen=True, exclude=True)

  # Overrides the BaseCodeExecutor attribute: this executor cannot
  # optimize_data_file.
  optimize_data_file: bool = Field(default=False, frozen=True, exclude=True)

  _client: DockerClient | None = PrivateAttr(default=None)
  _container: Container | None = PrivateAttr(default=None)
  _finalizer: (
      weakref.finalize[[Container | None], ContainerCodeExecutor] | None
  ) = PrivateAttr(default=None)
  _execution_lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)

  def __init__(
      self,
      base_url: str | None = None,
      image: str | None = None,
      docker_path: str | None = None,
      **data: Any,
  ) -> None:
    """Initializes the ContainerCodeExecutor.

    Args:
      base_url: Optional. The base url of the user hosted Docker client.
      image: The tag of the predefined image or custom image to run on the
        container. Either docker_path or image must be set.
      docker_path: The path to the directory containing the Dockerfile. If set,
        build the image from the dockerfile path instead of using the predefined
        image. Either docker_path or image must be set.
      **data: The data to initialize the ContainerCodeExecutor.
    """
    if not image and not docker_path:
      raise ValueError(
          'Either image or docker_path must be set for ContainerCodeExecutor.'
      )
    if 'stateful' in data and data['stateful']:
      raise ValueError('Cannot set `stateful=True` in ContainerCodeExecutor.')
    if 'optimize_data_file' in data and data['optimize_data_file']:
      raise ValueError(
          'Cannot set `optimize_data_file=True` in ContainerCodeExecutor.'
      )

    super().__init__(**data)
    input_dir = posixpath.normpath(self.input_dir)
    output_dir = posixpath.normpath(self.output_dir)
    if posixpath.commonpath([input_dir, output_dir]) in (input_dir, output_dir):
      raise ValueError(
          'input_dir and output_dir must not be the same or nested in each'
          ' other.'
      )
    self.base_url = base_url
    self.image = image if image else DEFAULT_IMAGE_TAG
    self.docker_path = os.path.abspath(docker_path) if docker_path else None

    self._client = (
        docker.from_env()
        if not self.base_url
        else docker.DockerClient(base_url=self.base_url)
    )
    # Initialize the container.
    self.__init_container()

  @override
  def execute_code(
      self,
      invocation_context: InvocationContext,
      code_execution_input: CodeExecutionInput,
  ) -> CodeExecutionResult:
    with self._execution_lock:
      return self._execute_code_locked(code_execution_input)

  def _execute_code_locked(
      self, code_execution_input: CodeExecutionInput
  ) -> CodeExecutionResult:
    """Runs the code; the caller holds `_execution_lock`."""
    self._prepare_directories()
    if code_execution_input.input_files:
      self._put_input_files(code_execution_input.input_files)

    output = ''
    error = ''
    exec_result = cast(Container, self._container).exec_run(
        [
            'python3',
            '-c',
            _TIMEOUT_WRAPPER,
            str(self.timeout_seconds),
            code_execution_input.code,
        ],
        demux=True,
    )
    logger.debug('Executed code:\n```\n%s\n```', code_execution_input.code)

    if exec_result.output and exec_result.output[0]:
      output = exec_result.output[0].decode('utf-8', errors='replace')
    if (
        exec_result.output
        and len(exec_result.output) > 1
        and exec_result.output[1]
    ):
      error = exec_result.output[1].decode('utf-8', errors='replace')

    if exec_result.exit_code == _TIMEOUT_EXIT_CODE:
      # Appended rather than assigned: whatever the code managed to write to
      # stderr before the alarm fired is still the useful diagnostic, but on
      # its own it would hide the fact that the run was cut short.
      timed_out = (
          f'Code execution timed out after {self.timeout_seconds} seconds.'
      )
      error = f'{error}\n{timed_out}' if error else timed_out
    elif exec_result.exit_code and not error:
      error = f'Code execution exited with status {exec_result.exit_code}.'

    output_files = self._get_output_files()

    # Collect the final result.
    return CodeExecutionResult(
        stdout=output,
        stderr=error,
        output_files=output_files,
        exit_code=exec_result.exit_code,
    )

  def _build_docker_image(self) -> None:
    """Builds the Docker image."""
    if not self.docker_path:
      raise ValueError('Docker path is not set.')
    if not os.path.exists(self.docker_path):
      raise FileNotFoundError(f'Invalid Docker path: {self.docker_path}')

    logger.info('Building Docker image...')
    cast(DockerClient, self._client).images.build(
        path=self.docker_path,
        tag=self.image,
        rm=True,
    )
    logger.info('Docker image: %s built.', self.image)

  def _verify_python_installation(self) -> None:
    """Verifies the container has python3 installed."""
    exec_result = cast(Container, self._container).exec_run(
        ['which', 'python3']
    )
    if exec_result.exit_code != 0:
      raise ValueError('python3 is not installed in the container.')

  def _prepare_directories(self) -> None:
    """Empties the input and output directories in the container."""
    container = cast(Container, self._container)
    for cmd in (
        ['rm', '-rf', self.input_dir, self.output_dir],
        ['mkdir', '-p', self.input_dir, self.output_dir],
    ):
      exec_result = container.exec_run(cmd)
      if exec_result.exit_code != 0:
        raise RuntimeError(
            f'Failed to prepare {self.input_dir} and {self.output_dir}:'
            f' {exec_result.output!r}'
        )

  def _put_input_files(self, input_files: list[File]) -> None:
    """Puts input files into the container using put_archive.

    Args:
      input_files: The list of input files to copy into the container.
    """
    tar_buffer = io.BytesIO()
    seen: set[str] = set()
    with tarfile.open(fileobj=tar_buffer, mode='w') as tar:
      for file in input_files:
        file_name = os.path.basename(file.name)
        if not file_name or file_name in ('.', '..'):
          raise ValueError(f'Invalid input file name: {file.name!r}')
        if file_name in seen:
          raise ValueError(f'Duplicate input file name: {file_name!r}')
        seen.add(file_name)
        content = (
            base64.b64decode(file.content, validate=True)
            if isinstance(file.content, str)
            else file.content
        )
        tarinfo = tarfile.TarInfo(name=file_name)
        tarinfo.size = len(content)
        tar.addfile(tarinfo, io.BytesIO(content))

    tar_buffer.seek(0)
    cast(Container, self._container).put_archive(
        self.input_dir,
        tar_buffer.read(),
    )
    logger.debug(
        'Copied %d input files to %s', len(input_files), self.input_dir
    )

  def _get_output_files(self) -> list[File]:
    """Gets output files from the container.

    Returns:
      The list of output files retrieved from the container.
    """
    try:
      tar_stream, _ = cast(Container, self._container).get_archive(
          self.output_dir
      )
    except docker.errors.APIError as e:
      if e.response is not None and e.response.status_code == 404:
        logger.debug('No output files found at %s', self.output_dir)
        return []
      raise
    chunks: list[bytes] = []
    total_size = 0
    for chunk in tar_stream:
      total_size += len(chunk)
      if total_size > _MAX_OUTPUT_ARCHIVE_BYTES:
        raise RuntimeError(
            f'Output files in {self.output_dir} exceed'
            f' {_MAX_OUTPUT_ARCHIVE_BYTES} bytes.'
        )
      chunks.append(chunk)
    tar_bytes = b''.join(chunks)
    if not tar_bytes:
      return []
    tar_buffer = io.BytesIO(tar_bytes)
    output_files = []
    total_output_bytes = 0

    with tarfile.open(fileobj=tar_buffer, mode='r') as tar:
      # Hard links are resolved here rather than by extractfile, which rescans
      # the members for each one. Docker also archives a hard link to a symlink
      # as a link entry, so only links that resolve to a regular file are kept.
      regular_file_contents: dict[str, bytes] = {}
      for member in tar.getmembers():
        if member.isfile():
          file_obj = tar.extractfile(member)
          if file_obj is None:
            continue
          content = file_obj.read()
        elif member.islnk() and member.linkname in regular_file_contents:
          content = regular_file_contents[member.linkname]
        else:
          continue
        regular_file_contents[member.name] = content
        # Hard links repeat file contents without growing the TAR archive.
        total_output_bytes += len(content)
        if total_output_bytes > _MAX_OUTPUT_ARCHIVE_BYTES:
          raise RuntimeError(
              f'Output files in {self.output_dir} exceed'
              f' {_MAX_OUTPUT_ARCHIVE_BYTES} bytes after resolving links.'
          )
        # The archive's top-level entry is output_dir itself.
        file_name = member.name.partition('/')[2]
        if file_name.startswith('user:'):
          raise RuntimeError(
              f'Output file name {file_name!r} is reserved for'
              ' user-scoped artifacts.'
          )
        if file_name:
          output_files.append(
              File(
                  name=file_name,
                  content=content,
                  mime_type=self._guess_mime_type(file_name),
              )
          )

    logger.debug(
        'Retrieved %d output files from %s', len(output_files), self.output_dir
    )
    return output_files

  def _guess_mime_type(self, file_name: str) -> str:
    """Guesses the MIME type based on the file extension.

    Args:
      file_name: The name of the file.

    Returns:
      The guessed MIME type, or 'application/octet-stream' if unknown.
    """
    mime_type, _ = mimetypes.guess_type(file_name)
    return mime_type if mime_type else 'application/octet-stream'

  def __init_container(self) -> None:
    """Initializes the container."""
    if not self._client:
      raise RuntimeError('Docker client is not initialized.')

    if self.docker_path:
      self._build_docker_image()

    logger.info('Starting container for ContainerCodeExecutor...')
    self._container = self._client.containers.run(
        image=self.image,
        detach=True,
        tty=True,
        # Harden the sandbox for untrusted, model-generated code: no network
        # (blocks metadata/SSRF/exfil), drop all Linux capabilities, and
        # forbid privilege escalation. Networking can be re-enabled via
        # `network_enabled=True` when the executed code is trusted.
        network_disabled=not self.network_enabled,
        cap_drop=['ALL'],
        security_opt=['no-new-privileges'],
    )
    self._finalizer = weakref.finalize(
        self, _cleanup_container, self._container
    )
    logger.info('Container %s started.', self._container.id)

    # Verify the container is able to run python3.
    self._verify_python_installation()

  def close(self) -> None:
    """Stops and removes the container."""
    container = getattr(self, '_container', None)
    if not container:
      return

    if _cleanup_container(container):
      self._container = None
      finalizer = getattr(self, '_finalizer', None)
      if finalizer:
        finalizer.detach()

  def __enter__(self) -> ContainerCodeExecutor:
    return self

  def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
    self.close()
