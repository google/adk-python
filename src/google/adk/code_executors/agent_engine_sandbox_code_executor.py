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

import asyncio
import collections
from collections.abc import Iterator
import contextlib
import json
import logging
import mimetypes
import os
import re
import threading
from typing import Any
from typing import cast
from typing import TYPE_CHECKING
import warnings

from pydantic import PrivateAttr
from typing_extensions import override

from ..agents.invocation_context import InvocationContext
from ..artifacts import artifact_util
from .base_code_executor import BaseCodeExecutor
from .code_execution_utils import CodeExecutionInput
from .code_execution_utils import CodeExecutionResult
from .code_execution_utils import File

logger = logging.getLogger('google_adk.' + __name__)

if TYPE_CHECKING:
  import agentplatform

_MAX_REMEMBERED_SESSIONS = 1024
_AGENT_ENGINE_RESOURCE_NAME_PATTERN = re.compile(
    r'projects/([a-zA-Z0-9_-]+)/locations/([a-zA-Z0-9_-]+)/reasoningEngines/(\d+)'
)
_SANDBOX_RESOURCE_NAME_PATTERN = re.compile(
    r'projects/([a-zA-Z0-9_-]+)/locations/([a-zA-Z0-9_-]+)/reasoningEngines/(\d+)/sandboxEnvironments/(\d+)'
)


def _belongs_to_agent_engine(
    sandbox_name: str, agent_engine_resource_name: str | None
) -> bool:
  """Returns whether sandbox_name belongs to agent_engine_resource_name."""
  if not agent_engine_resource_name:
    return False
  engine_match = _AGENT_ENGINE_RESOURCE_NAME_PATTERN.fullmatch(
      agent_engine_resource_name
  )
  sandbox_match = _SANDBOX_RESOURCE_NAME_PATTERN.fullmatch(sandbox_name)
  if not engine_match or not sandbox_match:
    return False
  return sandbox_match.groups()[:3] == engine_match.groups()


def _bind_sandbox_to_agent_engine(
    sandbox_name: str, agent_engine_resource_name: str | None
) -> str:
  """Rewrites a numeric-project create response onto a project-ID engine."""
  if not agent_engine_resource_name:
    return sandbox_name
  engine_match = _AGENT_ENGINE_RESOURCE_NAME_PATTERN.fullmatch(
      agent_engine_resource_name
  )
  sandbox_match = _SANDBOX_RESOURCE_NAME_PATTERN.fullmatch(sandbox_name)
  if not engine_match or not sandbox_match:
    return sandbox_name
  if (
      sandbox_match.groups()[1:3] == engine_match.groups()[1:3]
      and sandbox_match.group(1) != engine_match.group(1)
      and not engine_match.group(1).isdigit()
      and sandbox_match.group(1).isdigit()
  ):
    return (
        f'{agent_engine_resource_name}/sandboxEnvironments/'
        f'{sandbox_match.group(4)}'
    )
  return sandbox_name


class AgentEngineSandboxCodeExecutor(BaseCodeExecutor):
  """A code executor that uses Agent Engine Code Execution Sandbox to execute code.

  When ``sandbox_resource_name`` is omitted, each session gets its own sandbox
  remembered in process on this executor instance.

  Attributes:
    sandbox_resource_name: If set, load the existing resource name of the code
      interpreter extension instead of creating a new one. Format:
      projects/123/locations/us-central1/reasoningEngines/456/sandboxEnvironments/789
    agent_engine_resource_name: The resource name of the agent engine to use
      to create the code execution sandbox. Format:
      projects/123/locations/us-central1/reasoningEngines/456
    artifact_refs: Artifact filenames to load when a session sandbox starts.
      Use the ``user:`` prefix for user-scoped files. The sandbox sees the
      filename without the prefix. Changes take effect on sandbox replacement.
  """

  artifact_refs: tuple[str, ...] = ()
  sandbox_resource_name: str | None = None

  agent_engine_resource_name: str | None = None
  _agent_engine_creation_lock: threading.Lock | None = None
  _sandbox_lock: threading.Lock = PrivateAttr(default_factory=threading.Lock)
  _session_locks: dict[tuple[str, str, str], tuple[threading.Lock, int]] = (
      PrivateAttr(default_factory=dict)
  )
  _sandboxes_by_session: collections.OrderedDict[tuple[str, str, str], str] = (
      PrivateAttr(default_factory=collections.OrderedDict)
  )
  _project_id: str | None = PrivateAttr(default=None)
  _location: str = PrivateAttr(default='us-central1')

  def __init__(
      self,
      sandbox_resource_name: str | None = None,
      agent_engine_resource_name: str | None = None,
      **data: object,
  ) -> None:
    """Initializes the AgentEngineSandboxCodeExecutor.

    Args:
      sandbox_resource_name: If set, load the existing resource name of code
        execution sandbox, if not set, create a new one. Format:
        projects/123/locations/us-central1/reasoningEngines/456/
        sandboxEnvironments/789
      agent_engine_resource_name: The resource name of the agent engine to use
        to create the code execution sandbox. If not set, a new Agent Engine
        will be created automatically. Format:
        projects/123/locations/us-central1/reasoningEngines/456, when both
        sandbox_resource_name and agent_engine_resource_name are set,
        agent_engine_resource_name will be ignored.
      **data: Additional keyword arguments to be passed to the base class.
    """
    super().__init__(**data)
    self._agent_engine_creation_lock = threading.Lock()
    if self.artifact_refs and sandbox_resource_name is not None:
      raise ValueError('artifact_refs requires a per-session sandbox.')
    names = set()
    for ref in self.artifact_refs:
      name = ref.removeprefix('user:')
      artifact_util.validate_path_segment(name, 'artifact_refs')
      if '/' in name or '\\' in name or ':' in name:
        raise ValueError(f'Expected an artifact filename, got {ref!r}.')
      if name in names:
        raise ValueError(f'Duplicate sandbox filename: {name!r}.')
      names.add(name)

    # Case 1: sandbox_resource_name is provided.
    if sandbox_resource_name is not None:
      msg = (
          f'Using a static sandbox_resource_name ({sandbox_resource_name}) on'
          ' shared agent definitions may cause state leak across user sessions.'
          ' To avoid state leakage in multi-tenant applications, omit'
          ' sandbox_resource_name; the executor then auto-creates a sandbox'
          ' per session.'
      )
      logger.warning(msg)
      warnings.warn(msg, UserWarning, stacklevel=2)
      self._project_id, self._location = (
          self._get_project_id_and_location_from_resource_name(
              sandbox_resource_name, _SANDBOX_RESOURCE_NAME_PATTERN
          )
      )
      self.sandbox_resource_name = sandbox_resource_name

    # Case 2: Agent Engine resource name is not provided.
    elif agent_engine_resource_name is None:
      # The Agent Engine will be auto-created lazily within execute_code().
      self._project_id = os.environ.get('GOOGLE_CLOUD_PROJECT')
      self._location = os.environ.get('GOOGLE_CLOUD_LOCATION', 'us-central1')
      self.agent_engine_resource_name = None

    # Case 3: Use the provided agent_engine_resource_name.
    else:
      self._project_id, self._location = (
          self._get_project_id_and_location_from_resource_name(
              agent_engine_resource_name,
              _AGENT_ENGINE_RESOURCE_NAME_PATTERN,
          )
      )
      self.agent_engine_resource_name = agent_engine_resource_name

  @override
  def __deepcopy__(
      self, memo: dict[int, Any] | None = None
  ) -> AgentEngineSandboxCodeExecutor:
    """Supports deepcopy (e.g., for AdkApp.clone()) and serialization."""
    if memo is None:
      memo = {}
    if self._agent_engine_creation_lock is not None:
      memo[id(self._agent_engine_creation_lock)] = threading.Lock()
    memo[id(self._sandbox_lock)] = threading.Lock()
    memo[id(self._session_locks)] = {}
    memo[id(self._sandboxes_by_session)] = collections.OrderedDict()
    return super().__deepcopy__(memo=memo)

  def __getstate__(self) -> dict[str, Any]:
    """Excludes locks and session bindings from serialization state."""
    state = super().__getstate__()
    if (
        '__pydantic_private__' in state
        and state['__pydantic_private__'] is not None
    ):
      state['__pydantic_private__'] = {
          k: v
          for k, v in state['__pydantic_private__'].items()
          if k
          not in (
              '_agent_engine_creation_lock',
              '_sandbox_lock',
              '_session_locks',
              '_sandboxes_by_session',
          )
      }
    return state

  def __setstate__(self, state: dict[str, Any]) -> None:
    """Restores state and reinitializes locks and session bindings."""
    super().__setstate__(state)
    self._agent_engine_creation_lock = threading.Lock()
    self._sandbox_lock = threading.Lock()
    self._session_locks = {}
    self._sandboxes_by_session = collections.OrderedDict()

  @contextlib.contextmanager
  def _session_sandbox_lock(
      self, session_key: tuple[str, str, str]
  ) -> Iterator[None]:
    """Serializes sandbox lookup and creation for a single session."""
    with self._sandbox_lock:
      entry = self._session_locks.get(session_key)
      if entry is None:
        session_lock = threading.Lock()
        self._session_locks[session_key] = (session_lock, 1)
      else:
        session_lock, waiters = entry
        self._session_locks[session_key] = (session_lock, waiters + 1)
    try:
      with session_lock:
        yield
    finally:
      with self._sandbox_lock:
        lock, waiters = self._session_locks[session_key]
        if waiters <= 1:
          del self._session_locks[session_key]
        else:
          self._session_locks[session_key] = (lock, waiters - 1)

  async def _load_artifact_files(
      self, invocation_context: InvocationContext
  ) -> list[dict[str, str | bytes]]:
    service = invocation_context.artifact_service
    if service is None:
      raise ValueError('artifact_refs requires an artifact service.')
    session = invocation_context.session
    files: list[dict[str, str | bytes]] = []
    for ref in self.artifact_refs:
      part = await service.load_artifact(
          app_name=session.app_name,
          user_id=session.user_id,
          session_id=session.id,
          filename=ref,
      )
      if part is None:
        raise FileNotFoundError(f'Artifact {ref!r} was not found.')
      blob = part.inline_data
      if blob is None or blob.data is None:
        raise ValueError(f'Artifact {ref!r} must contain inline bytes.')
      # The Agent Platform SDK reads mimeType when constructing file chunks.
      files.append({
          'name': ref.removeprefix('user:'),
          'content': blob.data,
          'mimeType': blob.mime_type or 'application/octet-stream',
      })
    return files

  @override
  def execute_code(
      self,
      invocation_context: InvocationContext,
      code_execution_input: CodeExecutionInput,
  ) -> CodeExecutionResult:
    if self.artifact_refs and code_execution_input.input_files:
      names = {ref.removeprefix('user:') for ref in self.artifact_refs}
      for file in code_execution_input.input_files:
        if file.name in names:
          raise ValueError(
              f'Input file would overwrite artifact {file.name!r}.'
          )
    if (
        self.sandbox_resource_name is None
        and self.agent_engine_resource_name is None
    ):
      assert self._agent_engine_creation_lock is not None
      with self._agent_engine_creation_lock:
        if self.agent_engine_resource_name is None:
          logger.info(
              'No Agent Engine resource name provided. Creating a new one...'
          )
          try:
            # Create a default Agent Engine.
            created_engine = self._get_api_client().runtimes.create()
            self.agent_engine_resource_name = cast(
                str, created_engine.api_resource.name
            )
            logger.info(
                'Created Agent Engine: %s', self.agent_engine_resource_name
            )
          except Exception as e:
            logger.error('Failed to auto-create Agent Engine: %s', e)
            raise
    # default to the sandbox resource name if set.
    sandbox_name = self.sandbox_resource_name
    if self.sandbox_resource_name is None:
      from google.api_core import exceptions
      from google.genai import errors as genai_errors

      from ..dependencies._agentplatform import agentplatform

      types = agentplatform.types

      session = invocation_context.session
      session_key = (session.app_name, session.user_id, session.id)
      with self._session_sandbox_lock(session_key):
        with self._sandbox_lock:
          sandbox_name = self._sandboxes_by_session.get(session_key)
          if sandbox_name is not None:
            if _belongs_to_agent_engine(
                sandbox_name, self.agent_engine_resource_name
            ):
              self._sandboxes_by_session.move_to_end(session_key)
            else:
              del self._sandboxes_by_session[session_key]
              sandbox_name = None

        create_new_sandbox = False
        if sandbox_name is None:
          create_new_sandbox = True
        else:
          # Check if the sandbox is still running OR already expired due to ttl.
          try:
            sandbox = self._get_api_client().sandboxes.get(name=sandbox_name)
            if sandbox is None or sandbox.state != 'STATE_RUNNING':
              create_new_sandbox = True
          except exceptions.NotFound:
            create_new_sandbox = True
          except genai_errors.ClientError as exc:
            if exc.code == 404:
              create_new_sandbox = True
            else:
              raise

        if create_new_sandbox:
          # ADK runs the synchronous executor on a worker thread.
          artifacts = (
              asyncio.run(self._load_artifact_files(invocation_context))
              if self.artifact_refs
              else []
          )
          # Create a new sandbox and assign it to sandbox_name.
          operation = self._get_api_client().sandboxes.create(
              spec={'code_execution_environment': {}},
              name=self.agent_engine_resource_name,
              config=types.CreateRuntimeSandboxConfig(
                  # VertexAiSessionService has a default TTL of 1 year, so we
                  # set the sandbox TTL to 1 year as well. For the current code
                  # execution sandbox, if it hasn't been used for 14 days, the
                  # state will be lost.
                  display_name='default_sandbox',
                  ttl='31536000s',
              ),
          )
          sandbox_name = _bind_sandbox_to_agent_engine(
              cast(str, operation.response.name),
              self.agent_engine_resource_name,
          )
          # Publish the binding only after the first request has uploaded
          # its files. Concurrent callers must not see an empty sandbox.
          first_result = None
          if artifacts:
            first_result = self._execute_in_sandbox(
                sandbox_name, code_execution_input, artifacts
            )
          if _belongs_to_agent_engine(
              sandbox_name, self.agent_engine_resource_name
          ):
            with self._sandbox_lock:
              self._sandboxes_by_session[session_key] = sandbox_name
              self._sandboxes_by_session.move_to_end(session_key)
              if len(self._sandboxes_by_session) > _MAX_REMEMBERED_SESSIONS:
                self._sandboxes_by_session.popitem(last=False)

          if first_result is not None:
            return first_result

    assert sandbox_name is not None
    return self._execute_in_sandbox(sandbox_name, code_execution_input)

  def _execute_in_sandbox(
      self,
      sandbox_name: str,
      code_execution_input: CodeExecutionInput,
      artifacts: list[dict[str, str | bytes]] | None = None,
  ) -> CodeExecutionResult:
    input_data: dict[str, object] = {
        'code': code_execution_input.code,
    }
    files = [
        {'name': f.name, 'content': f.content, 'mime_type': f.mime_type}
        for f in code_execution_input.input_files
    ]
    if artifacts:
      files.extend(artifacts)
    if files:
      input_data['files'] = files

    code_execution_response = self._get_api_client().sandboxes.execute_code(
        name=sandbox_name,
        input_data=input_data,
    )
    logger.debug('Executed code:\n```\n%s\n```', code_execution_input.code)
    saved_files = []
    stdout = ''
    stderr = ''
    for output in code_execution_response.outputs:
      if output.mime_type == 'application/json' and (
          output.metadata is None
          or output.metadata.attributes is None
          or 'file_name' not in output.metadata.attributes
      ):
        json_output_data: dict[str, Any] = json.loads(
            output.data.decode('utf-8')
        )
        stdout = json_output_data.get('msg_out', '')
        stderr = json_output_data.get('msg_err', '')
      else:
        file_name = ''
        if (
            output.metadata is not None
            and output.metadata.attributes is not None
        ):
          raw_file_name = output.metadata.attributes.get('file_name', b'')
          if isinstance(raw_file_name, bytes):
            file_name = raw_file_name.decode('utf-8')
          elif isinstance(raw_file_name, str):
            file_name = raw_file_name
        mime_type = output.mime_type
        if not mime_type:
          mime_type, _ = mimetypes.guess_type(file_name)
        saved_files.append(
            File(
                name=file_name,
                content=output.data,
                mime_type=mime_type or 'application/octet-stream',
            )
        )

    # Collect the final result.
    return CodeExecutionResult(
        stdout=stdout,
        stderr=stderr,
        output_files=saved_files,
    )

  def _get_api_client(self) -> agentplatform.Client:
    """Instantiates an API client for the given project and location.

    It needs to be instantiated inside each request so that the event loop
    management can be properly propagated.

    Returns:
      An API client for the given project and location.
    """
    from ..dependencies._agentplatform import agentplatform
    from ..utils._dependency import require_agentplatform_attributes

    client = agentplatform.Client(
        project=self._project_id, location=self._location
    )
    require_agentplatform_attributes(
        client, ('runtimes', 'sandboxes'), 'AgentEngineSandboxCodeExecutor'
    )
    return client

  def _get_project_id_and_location_from_resource_name(
      self, resource_name: str, pattern: str | re.Pattern[str]
  ) -> tuple[str, str]:
    """Extracts the project ID and location from the resource name."""
    match = re.fullmatch(pattern, resource_name)

    if not match:
      raise ValueError(f'resource name {resource_name} is not valid.')

    return match.groups()[0], match.groups()[1]
