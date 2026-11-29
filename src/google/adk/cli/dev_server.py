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

"""Development server with all ADK endpoints.

This module provides the DevServer class which extends ApiServer with
development-only endpoints.
All production endpoints are inherited from ApiServer.
All dev-only endpoints (eval, debug, graph, test management, deploy) are added by DevServer.

Use this for local development with `adk web`.
For production deployments, use api_server.py instead.

Security: like ApiServer, every endpoint here is unauthenticated, and the
dev-only endpoints additionally read and write agent files on disk and run
evaluation and debugging code. This server is intended solely for local
development on a trusted machine. Never expose it to an untrusted or public
network, and never use it for a production or multi-user deployment.

Mutating ``/dev`` endpoints and the telemetry consent write additionally
reject callers that are not on the loopback interface, so that binding the
server to a routable address does not by itself hand out write or
code-execution access over the network. See
``_require_local_agent_builder_client``.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
import json
import logging
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any
from typing import cast
from typing import Optional
from typing import TYPE_CHECKING

import anyio
from fastapi import Depends
from fastapi import FastAPI
from fastapi import HTTPException
from fastapi import Request as FastAPIRequest
from fastapi import Response
from fastapi.responses import JSONResponse
from fastapi.responses import StreamingResponse
import graphviz
from pydantic import Field
from pydantic import TypeAdapter
from pydantic import ValidationError
from typing_extensions import deprecated

from . import agent_graph
from ..agents.base_agent import BaseAgent
from ..apps.app import App
from ..auth.auth_credential import _redact_credential_secrets
from ..errors.not_found_error import NotFoundError
from ..evaluation.base_eval_service import InferenceConfig
from ..evaluation.base_eval_service import InferenceRequest
from ..evaluation.eval_case import EvalCase
from ..evaluation.eval_case import SessionInput
from ..evaluation.eval_config import _UserSimulatorConfig
from ..evaluation.eval_config import LiveModelConfig
from ..evaluation.eval_metrics import EvalMetric
from ..evaluation.eval_metrics import EvalMetricResult
from ..evaluation.eval_metrics import EvalMetricResultPerInvocation
from ..evaluation.eval_metrics import EvalStatus
from ..evaluation.eval_metrics import MetricInfo
from ..evaluation.eval_result import EvalSetResult
from ..evaluation.eval_set import EvalSet
from ..sessions.session import Session
from ..telemetry._web_ui import ui_telemetry_from_otel
from ..telemetry._web_ui import WebUiLogExporter
from ..telemetry._web_ui import WebUiSpan
from ..utils._telemetry_config import read_telemetry_consent
from ..utils._telemetry_config import write_telemetry_consent
from ._dev_deploy import register_dev_deploy_endpoints
from .api_server import _is_local_client
from .api_server import _reject_foreign_origin
from .api_server import ApiServer

NESTED_APP_SEPARATOR = "."
from .utils import common
from .utils import evals
from .utils.base_agent_loader import _AgentLoadError
from .utils.graph_serialization import serialize_app_info
from .utils.graph_visualization import plot_workflow_graph
from .utils.state import create_empty_state

if TYPE_CHECKING:
  from opentelemetry.util.types import AttributeValue

  from ..evaluation.eval_set_results_manager import EvalSetResultsManager
  from ..evaluation.eval_sets_manager import EvalSetsManager

logger = logging.getLogger("google_adk." + __name__)

_EVAL_SET_FILE_EXTENSION = ".evalset.json"
_INITIAL_STATE_FILENAME = "initial_state.json"
_PROCESS_TERMINATION_GRACE_SECONDS = 0.5
_PROCESS_TERMINATOR_TIMEOUT_SECONDS = 1.0
_TEST_OUTPUT_CHUNK_BYTES = 64 * 1024
_IS_WINDOWS = os.name == "nt"

TAG_DEBUG = "Debug"
TAG_EVALUATION = "Evaluation"

_ALLOW_REMOTE_AGENT_BUILDER_ENV = "ADK_ALLOW_REMOTE_AGENT_BUILDER"
_TRUTHY_ENV_VALUES = frozenset({"1", "true", "yes"})


def _require_local_agent_builder_client(request: FastAPIRequest) -> None:
  """Rejects remote callers on mutating dev routes.

  The endpoints behind this check read or write files under ``agents_dir`` or
  in the user's ADK config, or spawn test, evaluation and deployment runs, and
  like every other endpoint on this server, are unauthenticated. The
  origin check in ``_OriginCheckMiddleware`` only stops a browser from being
  used as a confused deputy; it lets a request through when ``Origin`` is
  absent, so a non-browser client skips it just by omitting the header.
  Restricting these endpoints to loopback peers is what keeps
  ``adk web --host 0.0.0.0``, a forwarded container port or a tunnel from
  handing anyone on the network access to them.

  Args:
    request: The incoming request.

  Raises:
    HTTPException: 403, if the caller is not on the loopback interface and
      ``ADK_ALLOW_REMOTE_AGENT_BUILDER`` is not set, or if a browser sent it
      from a foreign origin.
  """
  _reject_foreign_origin()
  if _is_local_client(request.scope):
    return
  if (
      os.environ.get(_ALLOW_REMOTE_AGENT_BUILDER_ENV, "").strip().lower()
      in _TRUTHY_ENV_VALUES
  ):
    return
  raise HTTPException(
      status_code=403,
      detail=(
          "This endpoint only accepts requests from the machine running"
          " the server. Set"
          f" {_ALLOW_REMOTE_AGENT_BUILDER_ENV}=1 to allow remote access, and"
          " only on a network you trust: these endpoints are unauthenticated"
          " and write files to disk."
      ),
  )


class CreateTestRequest(common.BaseModel):
  session_data: dict[Any, Any]


class AddSessionToEvalSetRequest(common.BaseModel):
  eval_id: str
  session_id: str
  user_id: str


class RunEvalRequest(common.BaseModel):
  eval_ids: list[str] = Field(
      deprecated=True,
      default_factory=list,
      description="This field is deprecated, use eval_case_ids instead.",
  )
  eval_case_ids: list[str] = Field(
      default_factory=list,
      description=(
          "List of eval case ids to evaluate. if empty, then all eval cases in"
          " the eval set are run."
      ),
  )
  eval_metrics: list[EvalMetric]
  live_model_config: Optional[LiveModelConfig] = Field(
      default=None,
      description=(
          "Config for running inference in live (bidirectional streaming) mode."
          " Required for Live API models (e.g. `gemini-*-live-*`)."
      ),
  )
  # A raw mapping, not the typed `UserSimulatorConfig` union: the union is not
  # JSON-schema-able and would break OpenAPI generation. `run_eval` validates it.
  user_simulator_config: Optional[dict[str, Any]] = Field(
      default=None,
      description=(
          "Optional user-simulator configuration. The concrete type is selected"
          ' via the `type` discriminator (e.g. `{"type": "llm_audio", ...}`).'
      ),
  )


class RunEvalResult(common.BaseModel):
  eval_set_file: str
  eval_set_id: str
  eval_id: str
  final_eval_status: EvalStatus
  eval_metric_results: list[tuple[EvalMetric, EvalMetricResult]] = Field(
      deprecated=True,
      default=[],
      description=(
          "This field is deprecated, use overall_eval_metric_results instead."
      ),
  )
  overall_eval_metric_results: list[EvalMetricResult]
  eval_metric_result_per_invocation: list[EvalMetricResultPerInvocation]
  user_id: str
  session_id: str


class RunEvalResponse(common.BaseModel):
  run_eval_results: list[RunEvalResult]


class GetEventGraphResult(common.BaseModel):
  dot_src: str


class CreateEvalSetRequest(common.BaseModel):
  eval_set: EvalSet


class ListEvalSetsResponse(common.BaseModel):
  eval_set_ids: list[str]


class EvalResult(EvalSetResult):
  """This class has no field intentionally.

  The goal here is to just give a new name to the class to align with the API
  endpoint.
  """


class ListEvalResultsResponse(common.BaseModel):
  eval_result_ids: list[str]


class ListMetricsInfoResponse(common.BaseModel):
  metrics_info: list[MetricInfo]


class TelemetryConsentRequest(common.BaseModel):
  """Request body for setting the telemetry consent configuration."""

  telemetry: bool


async def _signal_process_tree(
    process: asyncio.subprocess.Process,
    *,
    force: bool,
) -> None:
  """Requests termination of a subprocess and its descendants."""
  if _IS_WINDOWS:
    command = ["taskkill", "/PID", str(process.pid), "/T"]
    if force:
      command.append("/F")
    try:
      terminator = await asyncio.create_subprocess_exec(
          *command,
          stdout=asyncio.subprocess.DEVNULL,
          stderr=asyncio.subprocess.DEVNULL,
      )
      try:
        await asyncio.wait_for(
            terminator.wait(), timeout=_PROCESS_TERMINATOR_TIMEOUT_SECONDS
        )
      except asyncio.TimeoutError:
        terminator.kill()
        try:
          await asyncio.wait_for(
              terminator.wait(), timeout=_PROCESS_TERMINATION_GRACE_SECONDS
          )
        except asyncio.TimeoutError:
          logger.warning("taskkill did not exit for process %d", process.pid)
    except OSError:
      logger.warning("Unable to run taskkill for process %d", process.pid)
      if force and process.returncode is None:
        process.kill()
    return

  kill_process_group = getattr(os, "killpg", None)
  if kill_process_group is not None:
    try:
      kill_process_group(
          process.pid,
          (
              getattr(signal, "SIGKILL", signal.SIGTERM)
              if force
              else signal.SIGTERM
          ),
      )
      return
    except ProcessLookupError:
      # No such group: everything already exited, or the child never led one.
      # The returncode check below tells those apart.
      pass
    except OSError:
      logger.warning("Unable to signal process group %d", process.pid)
  if process.returncode is None:
    (process.kill if force else process.terminate)()


async def _terminate_process_tree(
    process: asyncio.subprocess.Process,
) -> None:
  """Terminates a process tree within bounded waits."""
  if process.returncode is not None:
    return

  for force in (False, True):
    await _signal_process_tree(process, force=force)
    try:
      await asyncio.wait_for(
          process.wait(), timeout=_PROCESS_TERMINATION_GRACE_SECONDS
      )
      return
    except asyncio.TimeoutError:
      pass

  logger.error("Process tree %d did not terminate cleanly", process.pid)


async def _stream_test_output(
    *,
    agent_dir: str,
    test_name: str | None,
) -> AsyncIterator[bytes]:
  """Runs pytest and yields bounded output chunks until completion."""
  cmd_args = [
      sys.executable,
      "-m",
      "pytest",
      os.path.join(os.path.dirname(__file__), "agent_test_runner.py"),
      "-s",
      "-vv",
  ]
  if test_name:
    name_to_use = test_name[:-5] if test_name.endswith(".json") else test_name
    cmd_args.extend(["-k", name_to_use])

  env = os.environ.copy()
  env["ADK_TEST_FOLDER"] = agent_dir
  process = await asyncio.create_subprocess_exec(
      *cmd_args,
      stdout=subprocess.PIPE,
      stderr=subprocess.STDOUT,
      env=env,
      creationflags=(
          getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
          if _IS_WINDOWS
          else 0
      ),
      start_new_session=not _IS_WINDOWS,
  )

  try:
    if process.stdout is None:
      raise RuntimeError("pytest output pipe was not created")
    while chunk := await process.stdout.read(_TEST_OUTPUT_CHUNK_BYTES):
      yield chunk
    await process.wait()
  finally:
    with anyio.CancelScope(shield=True):
      await _terminate_process_tree(process)


class DevServer(ApiServer):
  """Development server that extends ApiServer with dev-only endpoints.

  Inherits all production endpoints from ApiServer and adds development-specific
  endpoints for evaluation, debugging, and developer UI features.

  Like ApiServer, all endpoints are unauthenticated. This server is intended
  for local development only and must not be exposed to untrusted networks.
  """

  _serves_debug_trace_endpoints: bool = True

  def _get_agent_dir(self, app_name: str) -> str:
    """Resolves the agent directory and validates the app name to prevent path traversal."""
    if not self.agents_dir:
      raise HTTPException(
          status_code=500, detail="Agents directory is not configured"
      )
    if not app_name:
      raise HTTPException(status_code=400, detail="App name cannot be empty")

    # Validate app_name structure (must be dot-separated identifiers)
    parts = app_name.split(NESTED_APP_SEPARATOR)
    for part in parts:
      if not part or not part.isidentifier():
        raise HTTPException(
            status_code=400,
            detail=(
                f"Invalid app name: {app_name!r}. App names must be valid "
                "Python identifiers or paths separated by dots."
            ),
        )

    # Resolve path
    app_path = app_name.replace(NESTED_APP_SEPARATOR, "/")
    agents_base = Path(self.agents_dir).resolve()
    resolved_path = (agents_base / app_path).resolve()

    if not resolved_path.is_relative_to(agents_base):
      raise HTTPException(
          status_code=400,
          detail=f"Access denied: {app_name!r} is outside the agents directory",
      )

    return str(resolved_path)

  def _get_eval_sets_manager(self) -> EvalSetsManager:
    if self.eval_sets_manager is None:
      raise HTTPException(
          status_code=500, detail="Eval sets manager is not configured"
      )
    return self.eval_sets_manager

  def _get_eval_set_results_manager(self) -> EvalSetResultsManager:
    if self.eval_set_results_manager is None:
      raise HTTPException(
          status_code=500, detail="Eval set results manager is not configured"
      )
    return self.eval_set_results_manager

  def _load_initial_state(self, app_name: str) -> dict[str, Any]:
    """Reads the optional ``initial_state.json`` next to an agent.

    The file is read on every call, so edits apply to the next session without
    restarting the server. A missing, unreadable or malformed file yields an
    empty state rather than failing session creation.
    """
    try:
      path = Path(self._get_agent_dir(app_name)) / _INITIAL_STATE_FILENAME
    except HTTPException:
      return {}
    if not path.is_file():
      return {}
    try:
      with open(path, "r", encoding="utf-8") as f:
        initial_state = json.load(f)
    except (OSError, ValueError) as e:
      logger.warning("Ignoring %s: %s", path, e)
      return {}
    if not isinstance(initial_state, dict):
      logger.warning("Ignoring %s: expected a JSON object", path)
      return {}
    return initial_state

  async def _create_session(
      self,
      *,
      app_name: str,
      user_id: str,
      session_id: Optional[str] = None,
      state: Optional[dict[str, Any]] = None,
  ) -> Session:
    """Creates a session seeded from the agent's ``initial_state.json``.

    State supplied by the caller takes precedence over the file's values, key by
    key. Only explicit session creation is seeded; a session that the runner
    creates itself (``--auto_create_session``) is not. ``app:`` and ``user:``
    keys in the file follow the usual state scoping.
    """
    initial_state = self._load_initial_state(app_name)
    if initial_state:
      state = {**initial_state, **(state or {})}
    return await super()._create_session(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id,
        state=state,
    )

  def _get_test_file_path(self, *, app_name: str, test_name: str) -> str:
    """Resolves a test file to a path inside the app's own tests directory.

    Every endpoint that turns a caller-supplied test name into a path goes
    through here, so that none of them can be steered elsewhere on disk.

    Raises:
      HTTPException: if the app name is invalid, or the test name is anything
        other than a plain file name sitting directly in that directory.
    """
    tests_dir = Path(self._get_agent_dir(app_name)) / "tests"
    invalid_test_name = HTTPException(
        status_code=400,
        detail=(
            f"Invalid test name: {test_name!r}. A test name must be the name"
            " of a file directly inside the app's tests directory, not a path."
        ),
    )

    # A bare file name only. Backslash is rejected because it separates path
    # components on Windows, where the route's single-segment match lets it
    # through.
    if not test_name or Path(test_name).name != test_name or "\\" in test_name:
      raise invalid_test_name

    if not test_name.endswith(".json"):
      test_name += ".json"

    # Resolve before testing containment, so a symlinked test file cannot
    # point outside either. A name the filesystem cannot resolve at all is
    # refused rather than allowed through unchecked.
    try:
      test_file_path = (tests_dir / test_name).resolve()
      resolved_tests_dir = tests_dir.resolve()
    except (OSError, ValueError) as exc:
      raise invalid_test_name from exc

    if test_file_path.parent != resolved_tests_dir:
      raise invalid_test_name

    return str(test_file_path)

  def _register_dev_endpoints(
      self,
      app: FastAPI,
      trace_dict: dict[str, dict[str, AttributeValue]],
      memory_exporter: Any,
      log_exporter: WebUiLogExporter,
      web_assets_dir: Optional[str] = None,
  ) -> None:
    """Register all development-only endpoints.

    This includes debug, evaluation, graph visualization, and telemetry consent
    endpoints. These endpoints should NOT be exposed in production deployments.
    """

    @app.get("/config/telemetry")
    async def get_telemetry_consent() -> dict[str, Any]:
      """Gets the user configuration for telemetry consent."""
      return {"telemetry": read_telemetry_consent()}

    @app.post(
        "/config/telemetry",
        dependencies=[Depends(_require_local_agent_builder_client)],
    )
    async def set_telemetry_consent(
        req: TelemetryConsentRequest, request: FastAPIRequest
    ) -> dict[str, Any]:
      """Sets the user configuration for telemetry consent."""
      if request.headers.get("x-adk-telemetry-request") != "true":
        raise HTTPException(
            status_code=400,
            detail="Forbidden: missing required security header",
        )
      write_telemetry_consent(req.telemetry)
      return {"telemetry": req.telemetry}

    # Import needed for eval endpoints
    from ..evaluation.constants import MISSING_EVAL_DEPENDENCIES_MESSAGE

    # ========== DEBUG & GRAPH ENDPOINTS ==========

    @app.get("/dev/apps/{app_name}/debug/trace/{event_id}", tags=[TAG_DEBUG])
    async def get_trace_dict(app_name: str, event_id: str) -> Any:
      event_dict = trace_dict.get(event_id, None)
      if event_dict is None:
        raise HTTPException(status_code=404, detail="Trace not found")
      return event_dict

    @app.get(
        "/dev/apps/{app_name}/debug/trace/session/{session_id}",
        tags=[TAG_DEBUG],
    )
    async def get_session_trace(
        app_name: str, session_id: str
    ) -> list[WebUiSpan]:
      spans = memory_exporter.get_finished_spans(session_id)
      if not spans:
        return []
      return ui_telemetry_from_otel(spans, log_exporter.get_finished_logs())

    if web_assets_dir:
      # TODO: remove this endpoint once build_graph_image is completed
      @app.get("/dev/apps/{app_name}/build_graph")
      async def get_app_info(app_name: str) -> Any:
        runner = await self.get_runner_async(app_name)

        if not runner.app:
          raise HTTPException(
              status_code=404, detail=f"App not found: {app_name}"
          )

        # Read README.md if it exists
        readme_content = None
        if self.agents_dir:
          import os

          agent_dir = self._get_agent_dir(app_name)
          readme_path = os.path.join(agent_dir, "README.md")
          if os.path.exists(readme_path):
            try:
              with open(readme_path, "r", encoding="utf-8") as f:
                readme_content = f.read()
            except Exception as e:
              print(f"Error reading README.md: {e}")

        return serialize_app_info(runner.app, readme_content)

    @app.get("/dev/apps/{app_name}/build_graph_image")
    async def get_app_info_image(
        app_name: str, dark_mode: bool = False, node: Optional[str] = None
    ) -> dict[str, GetEventGraphResult]:
      runner = await self.get_runner_async(app_name)

      if not runner.app:
        raise HTTPException(
            status_code=404, detail=f"App not found: {app_name}"
        )

      app_info = serialize_app_info(runner.app)

      # Navigate to specific level if node is provided
      if node:
        target_agent = self._navigate_to_node(app_info, node)
        if not target_agent:
          raise HTTPException(status_code=404, detail=f"Node not found: {node}")
        # Create a temporary app_info structure for the target level
        app_info = {"root_agent": target_agent}

      workflows = self._get_all_sub_workflows(app_info, node if node else "")

      # This allows plotting non-workflow agents as a tree.
      target_path = node if node else ""
      if target_path not in workflows:
        target_agent = app_info.get("root_agent")
        if target_agent:
          workflows[target_path] = target_agent

      results = {}
      for path, info in workflows.items():
        dot_string = plot_workflow_graph(
            {"root_agent": info}, format="dot", dark_mode=dark_mode
        )
        if dot_string:
          results[path] = GetEventGraphResult(dot_src=dot_string)

      return results

    # ========== AGENT TESTING ENDPOINTS ==========

    @app.get("/dev/apps/{app_name}/tests")
    async def list_tests(app_name: str) -> list[str]:
      """Lists all test JSON files for the given app."""
      agent_dir = self._get_agent_dir(app_name)
      tests_dir = os.path.join(agent_dir, "tests")
      if not os.path.exists(tests_dir):
        return []

      import glob

      pattern = os.path.join(tests_dir, "*.json")
      test_files = glob.glob(pattern)
      return sorted([os.path.basename(f) for f in test_files])

    @app.post(
        "/dev/apps/{app_name}/tests/rebuild",
        dependencies=[Depends(_require_local_agent_builder_client)],
    )
    async def rebuild_app_tests(
        app_name: str, test_name: Optional[str] = None
    ) -> dict[str, str]:
      """Rebuilds tests for the app."""
      if test_name:
        path = self._get_test_file_path(app_name=app_name, test_name=test_name)
      else:
        path = self._get_agent_dir(app_name)

      from .agent_test_runner import rebuild_tests

      await asyncio.to_thread(rebuild_tests, path)
      return {"status": "success"}

    @app.post(
        "/dev/apps/{app_name}/tests/run",
        dependencies=[Depends(_require_local_agent_builder_client)],
    )
    async def run_app_tests(
        app_name: str, test_name: Optional[str] = None
    ) -> StreamingResponse:
      """Runs tests and streams pytest output."""
      agent_dir = self._get_agent_dir(app_name)
      return StreamingResponse(
          _stream_test_output(agent_dir=agent_dir, test_name=test_name),
          media_type="text/plain",
      )

    @app.put(
        "/dev/apps/{app_name}/tests/{test_name}",
        dependencies=[Depends(_require_local_agent_builder_client)],
    )
    async def create_test(
        app_name: str, test_name: str, req: CreateTestRequest
    ) -> dict[str, str]:
      """Creates or updates a test file from session data."""
      test_file_path = self._get_test_file_path(
          app_name=app_name, test_name=test_name
      )
      os.makedirs(os.path.dirname(test_file_path), exist_ok=True)

      with open(test_file_path, "w", encoding="utf-8") as f:
        json.dump(
            req.session_data, f, indent=2, sort_keys=True, ensure_ascii=False
        )
        f.write("\n")

      return {"status": "success", "file": os.path.basename(test_file_path)}

    @app.delete(
        "/dev/apps/{app_name}/tests/{test_name}",
        dependencies=[Depends(_require_local_agent_builder_client)],
    )
    async def delete_test(app_name: str, test_name: str) -> dict[str, str]:
      """Deletes a specific test file."""
      test_file_path = self._get_test_file_path(
          app_name=app_name, test_name=test_name
      )

      if not os.path.exists(test_file_path):
        raise HTTPException(status_code=404, detail="Test file not found")

      os.remove(test_file_path)
      return {"status": "success"}

    @app.get("/dev/apps/{app_name}/tests/{test_name}")
    async def get_test_content(app_name: str, test_name: str) -> dict[str, Any]:
      """Fetches the content of a specific test file."""
      test_file_path = self._get_test_file_path(
          app_name=app_name, test_name=test_name
      )

      if not os.path.exists(test_file_path):
        raise HTTPException(status_code=404, detail="Test file not found")

      with open(test_file_path, "r", encoding="utf-8") as f:
        # A test file is a serialized JSON object.
        return cast(dict[str, Any], json.load(f))

    # ========== EVALUATION ENDPOINTS ==========

    @app.post(
        "/dev/apps/{app_name}/eval-sets",
        response_model_exclude_none=True,
        tags=[TAG_EVALUATION],
        dependencies=[Depends(_require_local_agent_builder_client)],
    )
    async def create_eval_set(
        app_name: str, create_eval_set_request: CreateEvalSetRequest
    ) -> EvalSet:
      try:
        return self._get_eval_sets_manager().create_eval_set(
            app_name=app_name,
            eval_set_id=create_eval_set_request.eval_set.eval_set_id,
        )
      except ValueError as ve:
        raise HTTPException(
            status_code=400,
            detail=str(ve),
        ) from ve

    # TODO - remove after migration
    @app.post(
        "/dev/apps/{app_name}/eval_sets/{eval_set_id}",
        response_model=None,
        response_model_exclude_none=True,
        tags=[TAG_EVALUATION],
        dependencies=[Depends(_require_local_agent_builder_client)],
    )
    @deprecated(
        "Please use create_eval_set instead. This will be removed in future"
        " releases."
    )
    async def create_eval_set_legacy(
        app_name: str,
        eval_set_id: str,
    ) -> None:
      """Creates an eval set, given the id."""
      await create_eval_set(
          app_name=app_name,
          create_eval_set_request=CreateEvalSetRequest(
              eval_set=EvalSet(eval_set_id=eval_set_id, eval_cases=[]),
          ),
      )

    # TODO - remove after migration
    @app.get(
        "/dev/apps/{app_name}/eval_sets",
        response_model_exclude_none=True,
        tags=[TAG_EVALUATION],
    )
    @deprecated(
        "Please use list_eval_sets instead. This will be removed in future"
        " releases."
    )
    async def list_eval_sets_legacy(app_name: str) -> list[str]:
      list_eval_sets_response = await list_eval_sets(app_name)
      return list_eval_sets_response.eval_set_ids

    # TODO - remove after migration
    @app.post(
        "/dev/apps/{app_name}/eval_sets/{eval_set_id}/run_eval",
        response_model_exclude_none=True,
        tags=[TAG_EVALUATION],
        dependencies=[Depends(_require_local_agent_builder_client)],
    )
    @deprecated(
        "Please use run_eval instead. This will be removed in future releases."
    )
    async def run_eval_legacy(
        app_name: str, eval_set_id: str, req: RunEvalRequest
    ) -> list[RunEvalResult]:
      run_eval_response = await run_eval(
          app_name=app_name, eval_set_id=eval_set_id, req=req
      )
      return run_eval_response.run_eval_results

    # TODO - remove after migration
    @app.get(
        "/dev/apps/{app_name}/eval_results/{eval_result_id}",
        response_model=EvalSetResult,
        response_model_exclude_none=True,
        tags=[TAG_EVALUATION],
    )
    @deprecated(
        "Please use get_eval_result instead. This will be removed in future"
        " releases."
    )
    async def get_eval_result_legacy(
        app_name: str,
        eval_result_id: str,
    ) -> Response:
      try:
        eval_set_result = (
            self._get_eval_set_results_manager().get_eval_set_result(
                app_name, eval_result_id
            )
        )
        return JSONResponse(
            content=_redact_credential_secrets(
                eval_set_result.model_dump(
                    exclude_none=True, by_alias=True, mode="json"
                )
            )
        )
      except (NotFoundError, ValueError) as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
      except ValidationError as ve:
        raise HTTPException(status_code=500, detail=str(ve)) from ve

    # TODO - remove after migration
    @app.get(
        "/dev/apps/{app_name}/eval_results",
        response_model_exclude_none=True,
        tags=[TAG_EVALUATION],
    )
    @deprecated(
        "Please use list_eval_results instead. This will be removed in future"
        " releases."
    )
    async def list_eval_results_legacy(app_name: str) -> list[str]:
      list_eval_results_response = await list_eval_results(app_name)
      return list_eval_results_response.eval_result_ids

    @app.get(
        "/dev/apps/{app_name}/eval-sets",
        response_model_exclude_none=True,
        tags=[TAG_EVALUATION],
    )
    async def list_eval_sets(app_name: str) -> ListEvalSetsResponse:
      """Lists all eval sets for the given app."""
      eval_sets: list[str] = []
      try:
        eval_sets = self._get_eval_sets_manager().list_eval_sets(app_name)
      except NotFoundError as e:
        logger.warning(e)

      return ListEvalSetsResponse(eval_set_ids=eval_sets)

    @app.post(
        "/dev/apps/{app_name}/eval-sets/{eval_set_id}/add-session",
        response_model=None,
        response_model_exclude_none=True,
        tags=[TAG_EVALUATION],
        dependencies=[Depends(_require_local_agent_builder_client)],
    )
    @app.post(
        "/dev/apps/{app_name}/eval_sets/{eval_set_id}/add_session",
        response_model=None,
        response_model_exclude_none=True,
        tags=[TAG_EVALUATION],
        dependencies=[Depends(_require_local_agent_builder_client)],
    )
    async def add_session_to_eval_set(
        app_name: str, eval_set_id: str, req: AddSessionToEvalSetRequest
    ) -> None:
      # Get the session
      session = await self.session_service.get_session(
          app_name=app_name, user_id=req.user_id, session_id=req.session_id
      )
      if not session:
        raise HTTPException(status_code=404, detail="Session not found")

      # Convert the session data to eval invocations
      invocations = evals.convert_session_to_eval_invocations(session)

      # Populate the session with initial session state.
      agent_or_app = self.agent_loader.load_agent(app_name)
      root_agent = self._get_root_agent(agent_or_app)
      initial_session_state = create_empty_state(root_agent)

      new_eval_case = EvalCase(
          eval_id=req.eval_id,
          conversation=invocations,
          session_input=SessionInput(
              app_name=app_name,
              user_id=req.user_id,
              state=initial_session_state,
          ),
          creation_timestamp=time.time(),
      )

      try:
        self._get_eval_sets_manager().add_eval_case(
            app_name, eval_set_id, new_eval_case
        )
      except NotFoundError as nfe:
        raise HTTPException(status_code=404, detail=str(nfe)) from nfe
      except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve)) from ve

    @app.get(
        "/dev/apps/{app_name}/eval_sets/{eval_set_id}/evals",
        response_model_exclude_none=True,
        tags=[TAG_EVALUATION],
    )
    async def list_evals_in_eval_set(
        app_name: str,
        eval_set_id: str,
    ) -> list[str]:
      """Lists all evals in an eval set."""
      eval_set_data = self._get_eval_sets_manager().get_eval_set(
          app_name, eval_set_id
      )

      if not eval_set_data:
        raise HTTPException(
            status_code=400, detail=f"Eval set `{eval_set_id}` not found."
        )

      return sorted([x.eval_id for x in eval_set_data.eval_cases])

    @app.get(
        "/dev/apps/{app_name}/eval-sets/{eval_set_id}/eval-cases/{eval_case_id}",
        response_model=EvalCase,
        response_model_exclude_none=True,
        tags=[TAG_EVALUATION],
    )
    @app.get(
        "/dev/apps/{app_name}/eval_sets/{eval_set_id}/evals/{eval_case_id}",
        response_model=EvalCase,
        response_model_exclude_none=True,
        tags=[TAG_EVALUATION],
    )
    async def get_eval(
        app_name: str, eval_set_id: str, eval_case_id: str
    ) -> Response:
      """Gets an eval case in an eval set."""
      eval_case_to_find = self._get_eval_sets_manager().get_eval_case(
          app_name, eval_set_id, eval_case_id
      )

      if eval_case_to_find:
        return JSONResponse(
            content=_redact_credential_secrets(
                eval_case_to_find.model_dump(
                    exclude_none=True, by_alias=True, mode="json"
                )
            )
        )

      raise HTTPException(
          status_code=404,
          detail=(
              f"Eval set `{eval_set_id}` or Eval `{eval_case_id}` not found."
          ),
      )

    @app.put(
        "/dev/apps/{app_name}/eval-sets/{eval_set_id}/eval-cases/{eval_case_id}",
        response_model=None,
        response_model_exclude_none=True,
        tags=[TAG_EVALUATION],
        dependencies=[Depends(_require_local_agent_builder_client)],
    )
    @app.put(
        "/dev/apps/{app_name}/eval_sets/{eval_set_id}/evals/{eval_case_id}",
        response_model=None,
        response_model_exclude_none=True,
        tags=[TAG_EVALUATION],
        dependencies=[Depends(_require_local_agent_builder_client)],
    )
    async def update_eval(
        app_name: str,
        eval_set_id: str,
        eval_case_id: str,
        updated_eval_case: EvalCase,
    ) -> None:
      if (
          updated_eval_case.eval_id
          and updated_eval_case.eval_id != eval_case_id
      ):
        raise HTTPException(
            status_code=400,
            detail=(
                "Eval id in EvalCase should match the eval id in the API route."
            ),
        )

      # Overwrite the value. We are either overwriting the same value or an empty
      # field.
      updated_eval_case.eval_id = eval_case_id
      try:
        self._get_eval_sets_manager().update_eval_case(
            app_name, eval_set_id, updated_eval_case
        )
      except NotFoundError as nfe:
        raise HTTPException(status_code=404, detail=str(nfe)) from nfe

    @app.delete(
        "/dev/apps/{app_name}/eval-sets/{eval_set_id}/eval-cases/{eval_case_id}",
        tags=[TAG_EVALUATION],
        dependencies=[Depends(_require_local_agent_builder_client)],
    )
    @app.delete(
        "/dev/apps/{app_name}/eval_sets/{eval_set_id}/evals/{eval_case_id}",
        tags=[TAG_EVALUATION],
        dependencies=[Depends(_require_local_agent_builder_client)],
    )
    async def delete_eval(
        app_name: str, eval_set_id: str, eval_case_id: str
    ) -> None:
      try:
        self._get_eval_sets_manager().delete_eval_case(
            app_name, eval_set_id, eval_case_id
        )
      except NotFoundError as nfe:
        raise HTTPException(status_code=404, detail=str(nfe)) from nfe

    @app.post(
        "/dev/apps/{app_name}/eval-sets/{eval_set_id}/run",
        response_model_exclude_none=True,
        tags=[TAG_EVALUATION],
        dependencies=[Depends(_require_local_agent_builder_client)],
    )
    async def run_eval(
        app_name: str, eval_set_id: str, req: RunEvalRequest
    ) -> RunEvalResponse:
      """Runs an eval given the details in the eval request."""
      # Create a mapping from eval set file to all the evals that needed to be
      # run.
      #
      # Only the eval imports are guarded: a `ModuleNotFoundError` raised
      # later (e.g. by the user's agent importing a missing package) is not
      # about the eval extra, and must not be reported as if it were.
      try:
        from ..evaluation.eval_config import append_default_efficiency_metrics
        from ..evaluation.local_eval_service import LocalEvalService
        from ..evaluation.simulation.user_simulator_provider import UserSimulatorProvider
        from .cli_eval import _collect_eval_results
        from .cli_eval import _collect_inferences
      except ModuleNotFoundError as e:
        logger.exception("%s", e)
        raise HTTPException(
            status_code=400, detail=MISSING_EVAL_DEPENDENCIES_MESSAGE
        ) from e

      eval_sets_manager = self._get_eval_sets_manager()
      eval_set = eval_sets_manager.get_eval_set(app_name, eval_set_id)

      if not eval_set:
        raise HTTPException(
            status_code=400, detail=f"Eval set `{eval_set_id}` not found."
        )

      # Like `_load_agent_or_raise`, but a missing package also names the
      # module, so the Dev UI can say what to install. Only the module name
      # is returned: the rest of a load error can carry paths or config, so
      # it goes to the log, as it does for the run endpoints.
      try:
        agent_or_app = self.agent_loader.load_agent(app_name)
      except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
      except (_AgentLoadError, ModuleNotFoundError) as e:
        logger.exception("Failed to load agent %s", app_name)
        detail = "Failed to load agent"
        if isinstance(e, ModuleNotFoundError) and e.name:
          detail += f": missing module {e.name!r}"
        raise HTTPException(status_code=500, detail=detail) from e
      root_agent = self._get_root_agent(agent_or_app)
      app = agent_or_app if isinstance(agent_or_app, App) else None

      eval_case_results = []

      # The request carries the config as a raw mapping (OpenAPI-safe), so
      # validate it into the typed `UserSimulatorConfig` union here.
      if req.user_simulator_config is not None:
        user_simulator_provider = UserSimulatorProvider(
            user_simulator_config=TypeAdapter(
                _UserSimulatorConfig
            ).validate_python(req.user_simulator_config)
        )
      else:
        user_simulator_provider = UserSimulatorProvider()

      eval_service = LocalEvalService(
          root_agent=root_agent,
          eval_sets_manager=eval_sets_manager,
          eval_set_results_manager=self.eval_set_results_manager,
          session_service=self.session_service,
          artifact_service=self.artifact_service,
          user_simulator_provider=user_simulator_provider,
          app=app,
      )
      if req.live_model_config:
        inference_config = InferenceConfig(
            use_live=True,
            live_timeout_seconds=req.live_model_config.timeout_seconds,
        )
      else:
        inference_config = InferenceConfig(use_live=False)

      inference_results = await _collect_inferences(
          inference_requests=[
              InferenceRequest(
                  app_name=app_name,
                  eval_set_id=eval_set.eval_set_id,
                  eval_case_ids=req.eval_case_ids or req.eval_ids,
                  inference_config=inference_config,
              )
          ],
          eval_service=eval_service,
      )

      # The request carries only what the user selected in the run dialog,
      # and the efficiency metrics are not selectable there: they take no
      # threshold, so the dialog has nothing to ask about. Adding them here
      # is what makes "reported for every eval" hold for a run started from
      # the Dev UI, and not only for one started from `adk eval`.
      eval_case_results = await _collect_eval_results(
          inference_results=inference_results,
          eval_service=eval_service,
          eval_metrics=append_default_efficiency_metrics(req.eval_metrics),
      )

      run_eval_results = []
      for eval_case_result in eval_case_results:
        run_eval_results.append(
            RunEvalResult(
                eval_set_file=eval_case_result.eval_set_file,
                eval_set_id=eval_set_id,
                eval_id=eval_case_result.eval_id,
                final_eval_status=eval_case_result.final_eval_status,
                overall_eval_metric_results=eval_case_result.overall_eval_metric_results,
                eval_metric_result_per_invocation=eval_case_result.eval_metric_result_per_invocation,
                user_id=eval_case_result.user_id,
                session_id=eval_case_result.session_id,
            )
        )

      return RunEvalResponse(run_eval_results=run_eval_results)

    @app.get(
        "/dev/apps/{app_name}/eval-results/{eval_result_id}",
        response_model=EvalResult,
        response_model_exclude_none=True,
        tags=[TAG_EVALUATION],
    )
    async def get_eval_result(
        app_name: str,
        eval_result_id: str,
    ) -> Response:
      """Gets the eval result for the given eval id."""
      try:
        eval_set_result = (
            self._get_eval_set_results_manager().get_eval_set_result(
                app_name, eval_result_id
            )
        )
        eval_result = EvalResult(**eval_set_result.model_dump())
        return JSONResponse(
            content=_redact_credential_secrets(
                eval_result.model_dump(
                    exclude_none=True, by_alias=True, mode="json"
                )
            )
        )
      except (NotFoundError, ValueError) as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
      except ValidationError as ve:
        raise HTTPException(status_code=500, detail=str(ve)) from ve

    @app.get(
        "/dev/apps/{app_name}/eval-results",
        response_model_exclude_none=True,
        tags=[TAG_EVALUATION],
    )
    async def list_eval_results(app_name: str) -> ListEvalResultsResponse:
      """Lists all eval results for the given app."""
      eval_result_ids = (
          self._get_eval_set_results_manager().list_eval_set_results(app_name)
      )
      return ListEvalResultsResponse(eval_result_ids=eval_result_ids)

    @app.get(
        "/dev/apps/{app_name}/metrics-info",
        response_model_exclude_none=True,
        tags=[TAG_EVALUATION],
    )
    async def list_metrics_info(app_name: str) -> ListMetricsInfoResponse:
      """Lists all eval metrics for the given app."""
      try:
        from ..evaluation.metric_evaluator_registry import DEFAULT_METRIC_EVALUATOR_REGISTRY

        # Right now we ignore the app_name as eval metrics are not tied to the
        # app_name, but they could be moving forward.
        #
        # Every registered metric is listed, including the ones that need no
        # threshold. A caller that asks the user to set thresholds decides for
        # itself which to offer -- `MetricInfo.requires_threshold` says which
        # those are -- while a caller that only describes metrics, such as the
        # Dev UI's result tooltips, needs the whole list.
        return ListMetricsInfoResponse(
            metrics_info=DEFAULT_METRIC_EVALUATOR_REGISTRY.get_registered_metrics()
        )
      except ModuleNotFoundError as e:
        logger.exception("%s\n%s", MISSING_EVAL_DEPENDENCIES_MESSAGE, e)
        raise HTTPException(
            status_code=400, detail=MISSING_EVAL_DEPENDENCIES_MESSAGE
        ) from e

    # ========== GRAPH VISUALIZATION ENDPOINTS ==========

    @app.get(
        "/dev/apps/{app_name}/graph",
        response_model_exclude_none=True,
        tags=[TAG_DEBUG],
    )
    async def get_app_graph_dot(
        app_name: str, dark_mode: bool = False
    ) -> GetEventGraphResult | dict[Any, Any]:
      """Returns the base agent graph in DOT format without any highlights.

      This endpoint allows the frontend to fetch the graph structure once
      and compute highlights client-side for better performance.

      Args:
        app_name: The name of the agent/app
        dark_mode: Whether to use dark theme background color
      """
      agent_or_app = self.agent_loader.load_agent(app_name)
      root_agent = self._get_root_agent(agent_or_app)
      # A Workflow root is drawn by the build_graph_image endpoint instead.
      if not isinstance(root_agent, BaseAgent):
        return {}

      # Get graph with NO highlights (empty list) and specified theme
      dot_graph = await agent_graph.get_agent_graph(
          root_agent, [], dark_mode=dark_mode
      )

      if dot_graph and isinstance(dot_graph, graphviz.Digraph):
        return GetEventGraphResult(dot_src=dot_graph.source)
      else:
        return {}

    # TODO: This endpoint can be removed once we update adk web to stop consuming it
    @app.get(
        "/dev/apps/{app_name}/users/{user_id}/sessions/{session_id}/events/{event_id}/graph",
        response_model=None,
        response_model_exclude_none=True,
        tags=[TAG_DEBUG],
    )
    async def get_event_graph(
        app_name: str, user_id: str, session_id: str, event_id: str
    ) -> GetEventGraphResult | dict[str, object]:
      session = await self.session_service.get_session(
          app_name=app_name, user_id=user_id, session_id=session_id
      )
      session_events = session.events if session else []
      event = next((x for x in session_events if x.id == event_id), None)
      if not event:
        return {}

      function_calls = event.get_function_calls()
      function_responses = event.get_function_responses()
      agent_or_app = self.agent_loader.load_agent(app_name)
      root_agent = self._get_root_agent(agent_or_app)
      if not isinstance(root_agent, BaseAgent):
        return {}
      dot_graph = None
      if function_calls:
        function_call_highlights = []
        for function_call in function_calls:
          from_name: str | None = event.author
          to_name: str | None = function_call.name
          function_call_highlights.append((from_name, to_name))
          dot_graph = await agent_graph.get_agent_graph(
              root_agent, function_call_highlights
          )
      elif function_responses:
        function_responses_highlights = []
        for function_response in function_responses:
          from_name = function_response.name
          to_name = event.author
          function_responses_highlights.append((from_name, to_name))
          dot_graph = await agent_graph.get_agent_graph(
              root_agent, function_responses_highlights
          )
      else:
        from_name = event.author
        to_name = ""
        dot_graph = await agent_graph.get_agent_graph(
            root_agent, [(from_name, to_name)]
        )
      if dot_graph and isinstance(dot_graph, graphviz.Digraph):
        return GetEventGraphResult(dot_src=dot_graph.source)
      else:
        return {}

    register_dev_deploy_endpoints(
        app,
        get_agent_dir=self._get_agent_dir,
        dependencies=[Depends(_require_local_agent_builder_client)],
    )

  def _navigate_to_node(
      self, app_info: dict[str, Any], node_path: str
  ) -> dict[str, Any] | None:
    """Navigate to a specific node in the agent hierarchy.

    Args:
      app_info: The full app info structure
      node_path: Path like "agent1/agent2/agent3"

    Returns:
      The agent data at that path, or None if not found
    """
    if not node_path:
      return app_info.get("root_agent")

    # Strip leading/trailing slashes and split, filter out empty strings
    path_parts = [p for p in node_path.strip("/").split("/") if p]
    # serialize_app_info emits every agent node as a dict.
    current: dict[str, Any] | None = app_info.get("root_agent")

    if not current:
      return None

    # Navigate through each level (skip first if it's the root name)
    start_idx = 0
    if path_parts[0] == current.get("name"):
      start_idx = 1

    for part in path_parts[start_idx:]:
      found: dict[str, Any] | None = None
      # Check potential containers in order of preference
      containers = []
      if current.get("graph") and current["graph"].get("nodes"):
        containers.append(current["graph"]["nodes"])
      if current.get("nodes"):
        containers.append(current["nodes"])
      if current.get("sub_agents"):
        containers.append(current["sub_agents"])

      for container in containers:
        for item in container:
          if item.get("name") == part:
            found = item
            break
        if found:
          break

      if not found:
        return None
      current = found

    return current

  def _get_all_sub_workflows(
      self, app_info: dict[str, Any], current_path: str = ""
  ) -> dict[str, dict[str, Any]]:
    """Recursively discover all sub-workflows within the given app info.

    Args:
      app_info: Current app_info snippet or agent dict
      current_path: The accumulated string path (e.g., 'agent_a/workflow_b')

    Returns:
      A dictionary mapping the node path to the corresponding agent info dict.
    """
    workflows: dict[str, dict[str, Any]] = {}

    agent_info = app_info.get("root_agent", app_info)
    if agent_info.get("graph"):
      workflows[current_path] = agent_info

    children = list(agent_info.get("sub_agents", []))
    children.extend(agent_info.get("nodes", []))
    graph = agent_info.get("graph")
    if graph:
      children.extend(graph.get("nodes", []))

    for child in children:
      child_name = child.get("name")
      if not child_name:
        continue
      child_path = (
          f"{current_path}/{child_name}" if current_path else child_name
      )
      workflows.update(
          self._get_all_sub_workflows({"root_agent": child}, child_path)
      )

    return workflows

  # Takes keyword arguments only, unlike ApiServer.get_fast_api_app.
  def get_fast_api_app(self, **kwargs: Any) -> FastAPI:  # type: ignore[override]
    """Override to add dev endpoints after production endpoints.

    Calls parent's get_fast_api_app() to get the base app with production
    endpoints, then registers dev-only endpoints.
    """
    app = super().get_fast_api_app(**kwargs)

    web_assets_dir = kwargs.get("web_assets_dir", None)
    self._register_dev_endpoints(
        app,
        self._trace_dict,
        self._memory_exporter,
        self._log_exporter,
        web_assets_dir,
    )

    return app
