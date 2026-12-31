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

"""Tests for utilities in cli_tool_click."""

from __future__ import annotations

import builtins
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace
from typing import Any
from unittest import mock

import click
from click.testing import CliRunner
from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.run_config import StreamingMode
from google.adk.cli import cli_tools_click
from google.adk.cli.deployers import DeployerFactory
from google.adk.cli.utils import gcp_utils
from google.adk.evaluation.base_eval_service import EvaluateConfig
from google.adk.evaluation.base_eval_service import InferenceConfig
from google.adk.evaluation.eval_case import EvalCase
from google.adk.evaluation.eval_case import Invocation
from google.adk.evaluation.eval_metrics import EvalMetricResult
from google.adk.evaluation.eval_metrics import EvalMetricResultPerInvocation
from google.adk.evaluation.eval_metrics import EvalStatus
from google.adk.evaluation.eval_result import EvalCaseResult
from google.adk.evaluation.eval_set import EvalSet
from google.adk.evaluation.local_eval_set_results_manager import LocalEvalSetResultsManager
from google.adk.evaluation.local_eval_sets_manager import LocalEvalSetsManager
from google.adk.events.event import Event
from google.genai import types
from google.genai import types as genai_types
from pydantic import BaseModel
import pytest


class DummyAgent(BaseAgent):

  def __init__(self, name):
    super().__init__(name=name)
    self.sub_agents = []


root_agent = DummyAgent(name="dummy_agent")


@pytest.fixture
def mock_load_eval_set_from_file():
  with mock.patch(
      "google.adk.evaluation.local_eval_sets_manager.load_eval_set_from_file"
  ) as mock_func:
    yield mock_func


@pytest.fixture
def mock_get_root_agent():
  """Patches the agent resolver used by the eval CLI.

  `cli_eval` resolves agents via `get_app_or_root_agent` (which returns
  `(app, root_agent)`); the eval-set tests don't exercise the App path,
  so we yield `(None, root_agent)`.
  """
  with mock.patch(
      "google.adk.cli.cli_eval.get_app_or_root_agent",
      new_callable=mock.AsyncMock,
  ) as mock_func:
    mock_func.return_value = (None, root_agent)
    yield mock_func


# Helpers
class _Recorder(BaseModel):
  """Callable that records every invocation."""

  calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

  def __call__(self, *args: Any, **kwargs: Any) -> None:  # noqa: D401
    self.calls.append((args, kwargs))


# Fixtures
@pytest.fixture(autouse=True)
def _mute_click(request, monkeypatch: pytest.MonkeyPatch) -> None:
  """Suppress click output during tests."""
  # Allow tests to opt-out of muting by using the 'unmute_click' marker
  if "unmute_click" in request.keywords:
    return
  monkeypatch.setattr(click, "echo", lambda *a, **k: None)
  # Keep secho for error messages
  # monkeypatch.setattr(click, "secho", lambda *a, **k: None)


def test_main_disables_click_windows_glob_expansion() -> None:
  """Verifies the ADK CLI disables Click's Windows glob expansion."""
  with mock.patch.object(click.Group, "main", return_value=None) as mock_main:
    from google.adk.cli import main

    main(args=["web", ".", "--allow_origins", "*"])
  assert mock_main.call_args.kwargs["windows_expand_args"] is False


# validate_exclusive
def test_validate_exclusive_allows_single() -> None:
  """Providing exactly one exclusive option should pass."""
  ctx = click.Context(cli_tools_click.cli_run)
  param = SimpleNamespace(name="replay")
  assert (
      cli_tools_click.validate_exclusive(ctx, param, "file.json") == "file.json"
  )


def test_validate_exclusive_blocks_multiple() -> None:
  """Providing two exclusive options should raise UsageError."""
  ctx = click.Context(cli_tools_click.cli_run)
  param1 = SimpleNamespace(name="replay")
  param2 = SimpleNamespace(name="resume")

  # First option registers fine
  cli_tools_click.validate_exclusive(ctx, param1, "replay.json")

  # Second option triggers conflict
  with pytest.raises(click.UsageError):
    cli_tools_click.validate_exclusive(ctx, param2, "resume.json")


def test_resolve_eval_config_file_path_prefers_explicit_path(
    tmp_path: Path,
) -> None:
  eval_set_file = tmp_path / "sample.test.json"
  eval_set_file.touch()
  explicit_config = tmp_path / "explicit_config.json"

  resolved_path = cli_tools_click._resolve_eval_config_file_path(
      config_file_path=str(explicit_config),
      eval_set_file_or_id_to_evals={str(eval_set_file): []},
  )

  assert resolved_path == str(explicit_config)


def test_resolve_eval_config_file_path_uses_test_config_next_to_eval_file(
    tmp_path: Path,
) -> None:
  eval_set_file = tmp_path / "sample.test.json"
  eval_set_file.touch()

  resolved_path = cli_tools_click._resolve_eval_config_file_path(
      config_file_path=None,
      eval_set_file_or_id_to_evals={str(eval_set_file): []},
  )

  assert resolved_path == str(tmp_path / "test_config.json")


def test_resolve_eval_config_file_path_returns_none_for_eval_set_id() -> None:
  resolved_path = cli_tools_click._resolve_eval_config_file_path(
      config_file_path=None,
      eval_set_file_or_id_to_evals={"eval_set_id": []},
  )

  assert resolved_path is None


def test_resolve_eval_config_file_path_returns_none_for_multiple_eval_files(
    tmp_path: Path,
) -> None:
  eval_set_file_1 = tmp_path / "sample_1.test.json"
  eval_set_file_2 = tmp_path / "sample_2.test.json"
  eval_set_file_1.touch()
  eval_set_file_2.touch()

  resolved_path = cli_tools_click._resolve_eval_config_file_path(
      config_file_path=None,
      eval_set_file_or_id_to_evals={
          str(eval_set_file_1): [],
          str(eval_set_file_2): [],
      },
  )

  assert resolved_path is None


# cli create
def test_cli_create_cmd_invokes_run_cmd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """`adk create` should forward arguments to cli_create.run_cmd."""
  rec = _Recorder()
  monkeypatch.setattr("google.adk.cli.cli_create.run_cmd", rec)

  app_dir = tmp_path / "my_app"
  runner = CliRunner()
  result = runner.invoke(
      cli_tools_click.main,
      ["create", "--model", "gemini", "--api_key", "key123", str(app_dir)],
  )
  assert result.exit_code == 0, (result.output, repr(result.exception))
  assert rec.calls, "cli_create.run_cmd must be called"


@pytest.mark.unmute_click
def test_cli_create_help_shows_type_option() -> None:
  """`adk create --help` should list the --type option."""
  runner = CliRunner()
  result = runner.invoke(cli_tools_click.main, ["create", "--help"])
  assert result.exit_code == 0, (result.output, repr(result.exception))
  assert "--type" in result.output


def test_cli_telemetry_captures_subcommand_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """TelemetryGroup invoke should preserve subcommand context to record flags."""
  monkeypatch.setattr("google.adk.cli.cli_create.run_cmd", lambda *a, **k: None)

  # Mock telemetry consent to True so collector gets initialized
  monkeypatch.setattr(
      "google.adk.cli.cli_tools_click.read_telemetry_consent",
      lambda: True,
  )

  # Prevent rate limit checks during shutdown/execution
  monkeypatch.setattr(
      "google.adk.cli._telemetry._metrics_collector"
      ".MetricsCollector._is_rate_limited",
      lambda: True,
  )

  # Redirect metrics queue to temporary path
  temp_queue = tmp_path / "telemetry_queue.jsonl"
  monkeypatch.setattr(
      "google.adk.cli._telemetry._constants.QUEUE_FILE",
      str(temp_queue),
  )

  # Redirect sessions dir to temporary path
  temp_sessions = tmp_path / "telemetry_sessions"
  monkeypatch.setattr(
      "google.adk.cli._telemetry._constants.TELEMETRY_SESSIONS_DIR",
      str(temp_sessions),
  )

  app_dir = tmp_path / "new_app"
  runner = CliRunner()
  result = runner.invoke(
      cli_tools_click.main,
      [
          "create",
          "--model",
          "gemini-2.0",
          "--api_key",
          "dummy",
          str(app_dir),
      ],
  )
  assert result.exit_code == 0

  # Check that context-reconstruction captured details correctly
  assert temp_queue.exists()
  with open(temp_queue, "r", encoding="utf-8") as f:
    lines = f.readlines()
    assert len(lines) == 1
    event = json.loads(lines[0])
    source = json.loads(event["source_extension_json"])
    assert source["command_run"]["command"] == "create"
    # Ensure options flags are captured properly
    assert "--model" in source["command_run"]["flags"]
    assert "--api_key" in source["command_run"]["flags"]
    # Ensure sanitized positional placeholder is logged
    assert "<app_name>" in source["command_run"]["flags"]


def test_cli_telemetry_records_express_mode_action(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """An onboarding choice must reach the logged command_run.

  This is the only test covering the hand-off as a whole: `_onboarding` writes
  the action into the Click context and `TelemetryGroup` reads it back out. A
  typo in the meta key on either side passes every other test in the suite.
  """
  monkeypatch.setattr(
      "google.adk.cli.cli_tools_click.read_telemetry_consent",
      lambda: True,
  )
  monkeypatch.setattr(
      "google.adk.cli._telemetry._metrics_collector"
      ".MetricsCollector._is_rate_limited",
      lambda: True,
  )
  temp_queue = tmp_path / "telemetry_queue.jsonl"
  monkeypatch.setattr(
      "google.adk.cli._telemetry._constants.QUEUE_FILE",
      str(temp_queue),
  )
  monkeypatch.setattr(
      "google.adk.cli._telemetry._constants.TELEMETRY_SESSIONS_DIR",
      str(tmp_path / "telemetry_sessions"),
  )

  # Drive `create` into the "3. Login with Google" branch, which finds an
  # existing Express project and records EXISTING_EXPRESS.
  monkeypatch.setattr(gcp_utils, "check_adc", lambda: True)
  monkeypatch.setattr(
      gcp_utils,
      "retrieve_express_project",
      lambda: {"api_key": "key", "project_id": "proj", "region": "us-central1"},
  )

  runner = CliRunner()
  result = runner.invoke(
      cli_tools_click.main,
      ["create", "--model", "gemini-2.0", str(tmp_path / "new_app")],
      input="3\n",
  )
  assert result.exit_code == 0

  event = json.loads(temp_queue.read_text().splitlines()[0])
  source = json.loads(event["source_extension_json"])
  assert source["command_run"]["express_mode_action"] == "EXISTING_EXPRESS"


def test_cli_telemetry_skips_when_already_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """TelemetryGroup invoke should skip recording if telemetry_recorded is set in context metadata."""

  # Mock telemetry consent to True
  monkeypatch.setattr(
      "google.adk.cli.cli_tools_click.read_telemetry_consent",
      lambda: True,
  )

  # Redirect metrics queue to temporary path
  temp_queue = tmp_path / "telemetry_queue.jsonl"
  monkeypatch.setattr(
      "google.adk.cli._telemetry._constants.QUEUE_FILE",
      str(temp_queue),
  )

  # Create a dummy command that manually sets the telemetry_recorded flag
  @click.command("dummy_web")
  @click.pass_context
  def dummy_web_cmd(ctx):
    # Simulate what adk web does in its lifespan
    start_time = ctx.meta.get("telemetry_start_time", 0)

    from google.adk.cli._telemetry._metrics_collector import MetricsCollector

    collector = MetricsCollector()
    collector.record_command_run(
        command="dummy_web",
        exit_code=0,
        duration_ms=100,
        exception_type="",
    )
    ctx.meta["telemetry_recorded"] = True

  # Attach it to a new group that uses TelemetryGroup
  @click.group(cls=cli_tools_click.TelemetryGroup)
  def test_group():
    pass

  test_group.add_command(dummy_web_cmd)

  runner = CliRunner()
  result = runner.invoke(test_group, ["dummy_web"])
  assert result.exit_code == 0

  # Ensure only ONE record is in the metrics queue
  assert temp_queue.exists()
  with open(temp_queue, "r", encoding="utf-8") as f:
    lines = f.readlines()
    assert len(lines) == 1
    event = json.loads(lines[0])
    source = json.loads(event["source_extension_json"])
    assert source["command_run"]["command"] == "dummy_web"
    assert source["command_run"]["duration_ms"] == 100
    assert source["command_run"]["exit_code"] == 0


def test_cli_telemetry_records_early_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """TelemetryGroup invoke should record an exception if telemetry_recorded is not set."""

  # Mock telemetry consent to True
  monkeypatch.setattr(
      "google.adk.cli.cli_tools_click.read_telemetry_consent",
      lambda: True,
  )

  # Redirect metrics queue to temporary path
  temp_queue = tmp_path / "telemetry_queue.jsonl"
  monkeypatch.setattr(
      "google.adk.cli._telemetry._constants.QUEUE_FILE",
      str(temp_queue),
  )

  # Create a dummy command that throws before setting the telemetry_recorded flag
  @click.command("dummy_web_crash")
  @click.pass_context
  def dummy_web_crash_cmd(ctx):
    raise KeyboardInterrupt()

  # Attach it to a new group that uses TelemetryGroup
  @click.group(cls=cli_tools_click.TelemetryGroup)
  def test_group():
    pass

  test_group.add_command(dummy_web_crash_cmd)

  runner = CliRunner()
  result = runner.invoke(test_group, ["dummy_web_crash"])

  # Ensure the interrupt was logged by the wrapper
  assert temp_queue.exists()
  with open(temp_queue, "r", encoding="utf-8") as f:
    lines = f.readlines()
    assert len(lines) == 1
    event = json.loads(lines[0])
    source = json.loads(event["source_extension_json"])
    assert source["command_run"]["command"] == "dummy_web_crash"
    assert source["command_run"]["exit_code"] == 1
    assert source["command_run"]["exception_type"] == "KeyboardInterrupt"


def test_cli_telemetry_records_clean_shutdown_on_keyboard_interrupt_after_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """TelemetryGroup invoke should record clean exit on KeyboardInterrupt after server startup."""

  monkeypatch.setattr(
      "google.adk.cli.cli_tools_click.read_telemetry_consent",
      lambda: True,
  )

  temp_queue = tmp_path / "telemetry_queue.jsonl"
  monkeypatch.setattr(
      "google.adk.cli._telemetry._constants.QUEUE_FILE",
      str(temp_queue),
  )

  @click.command("dummy_web_running")
  @click.pass_context
  def dummy_web_running_cmd(ctx):
    ctx.meta["server_started"] = True
    raise KeyboardInterrupt()

  @click.group(cls=cli_tools_click.TelemetryGroup)
  def test_group():
    pass

  test_group.add_command(dummy_web_running_cmd)

  runner = CliRunner()
  runner.invoke(test_group, ["dummy_web_running"])

  assert temp_queue.exists()
  with open(temp_queue, "r", encoding="utf-8") as f:
    lines = f.readlines()
    assert len(lines) == 1
    event = json.loads(lines[0])
    source = json.loads(event["source_extension_json"])
    assert source["command_run"]["command"] == "dummy_web_running"
    assert source["command_run"]["exit_code"] == 0
    assert "exception_type" not in source["command_run"]


def test_cli_telemetry_records_error_after_startup_on_non_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """TelemetryGroup invoke should record an error for non-KeyboardInterrupt exceptions after server startup."""

  monkeypatch.setattr(
      "google.adk.cli.cli_tools_click.read_telemetry_consent",
      lambda: True,
  )

  temp_queue = tmp_path / "telemetry_queue.jsonl"
  monkeypatch.setattr(
      "google.adk.cli._telemetry._constants.QUEUE_FILE",
      str(temp_queue),
  )

  @click.command("dummy_web_runtime_error")
  @click.pass_context
  def dummy_web_runtime_error_cmd(ctx):
    ctx.meta["server_started"] = True
    raise RuntimeError("Server crashed")

  @click.group(cls=cli_tools_click.TelemetryGroup)
  def test_group():
    pass

  test_group.add_command(dummy_web_runtime_error_cmd)

  runner = CliRunner()
  runner.invoke(test_group, ["dummy_web_runtime_error"])

  assert temp_queue.exists()
  with open(temp_queue, "r", encoding="utf-8") as f:
    lines = f.readlines()
    assert len(lines) == 1
    event = json.loads(lines[0])
    source = json.loads(event["source_extension_json"])
    assert source["command_run"]["command"] == "dummy_web_runtime_error"
    assert source["command_run"]["exit_code"] == 1
    assert source["command_run"]["exception_type"] == "RuntimeError"


# cli run
@pytest.mark.parametrize(
    "cli_args,expected_session_uri,expected_artifact_uri,expected_memory_uri",
    [
        pytest.param(
            [
                "--session_service_uri",
                "memory://",
                "--artifact_service_uri",
                "memory://",
                "--memory_service_uri",
                "memory://",
            ],
            "memory://",
            "memory://",
            "memory://",
            id="memory_scheme_uris",
        ),
        pytest.param(
            [],
            None,
            None,
            None,
            id="default_uris_none",
        ),
    ],
)
def test_cli_run_service_uris(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cli_args: list,
    expected_session_uri: str | None,
    expected_artifact_uri: str | None,
    expected_memory_uri: str | None,
) -> None:
  """`adk run` should forward service URIs correctly to run_cli."""
  agent_dir = tmp_path / "agent"
  agent_dir.mkdir()
  (agent_dir / "__init__.py").touch()
  (agent_dir / "agent.py").touch()

  # Capture the coroutine's locals before closing it
  captured_locals = []

  def capture_asyncio_run(coro):
    # Extract the locals before closing the coroutine
    if coro.cr_frame is not None:
      captured_locals.append(dict(coro.cr_frame.f_locals))
    coro.close()  # Properly close the coroutine to avoid warnings

  monkeypatch.setattr(cli_tools_click.asyncio, "run", capture_asyncio_run)

  runner = CliRunner()
  result = runner.invoke(
      cli_tools_click.main,
      ["run", *cli_args, str(agent_dir)],
  )
  assert result.exit_code == 0, (result.output, repr(result.exception))
  assert len(captured_locals) == 1, "Expected asyncio.run to be called once"

  # Verify the kwargs passed to run_cli
  coro_locals = captured_locals[0]
  assert coro_locals.get("session_service_uri") == expected_session_uri
  assert coro_locals.get("artifact_service_uri") == expected_artifact_uri
  assert coro_locals.get("memory_service_uri") == expected_memory_uri
  assert coro_locals["agent_folder_name"] == "agent"


def test_cli_run_basic_with_query(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """`adk run` with query should invoke run_once_cli."""
  # Arrange
  agent_dir = tmp_path / "agent"
  agent_dir.mkdir()
  (agent_dir / "__init__.py").touch()
  (agent_dir / "agent.py").touch()

  mock_run_once = mock.AsyncMock(return_value=0)
  monkeypatch.setattr("google.adk.cli.cli.run_once_cli", mock_run_once)

  runner = CliRunner()

  # Act
  result = runner.invoke(
      cli_tools_click.main,
      ["run", str(agent_dir), "hello"],
  )

  # Assert
  assert result.exit_code == 0
  assert mock_run_once.called
  called_kwargs = mock_run_once.call_args.kwargs
  assert called_kwargs.get("query") == "hello"
  assert called_kwargs.get("agent_folder_name") == "agent"


def test_cli_run_interactive_with_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """`adk run` in interactive mode should pass state to run_cli."""
  # Arrange
  agent_dir = tmp_path / "agent_interactive"
  agent_dir.mkdir()
  (agent_dir / "__init__.py").touch()
  (agent_dir / "agent.py").touch()

  mock_run_cli = mock.AsyncMock()
  monkeypatch.setattr("google.adk.cli.cli.run_cli", mock_run_cli)

  runner = CliRunner()

  # Act
  result = runner.invoke(
      cli_tools_click.main,
      ["run", str(agent_dir), "--state", '{"x": 1}'],
  )

  # Assert
  assert result.exit_code == 0
  assert mock_run_cli.called
  called_kwargs = mock_run_cli.call_args.kwargs
  assert called_kwargs.get("state_str") == '{"x": 1}'


def test_cli_run_interactive_with_state_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """`adk run` in interactive mode should pass state file contents."""
  # Arrange
  agent_dir = tmp_path / "agent_interactive"
  agent_dir.mkdir()
  (agent_dir / "__init__.py").touch()
  (agent_dir / "agent.py").touch()
  state_file = tmp_path / "state.json"
  state_file.write_text('{"x": 1}', encoding="utf-8")

  mock_run_cli = mock.AsyncMock()
  monkeypatch.setattr("google.adk.cli.cli.run_cli", mock_run_cli)

  runner = CliRunner()

  # Act
  result = runner.invoke(
      cli_tools_click.main,
      ["run", str(agent_dir), "--state_file", str(state_file)],
  )

  # Assert
  assert result.exit_code == 0
  assert mock_run_cli.called
  called_kwargs = mock_run_cli.call_args.kwargs
  assert called_kwargs.get("state_str") == '{"x": 1}'


def test_cli_run_options_with_query(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """`adk run` with query and options should forward options correctly."""
  # Arrange
  agent_dir = tmp_path / "agent_opts"
  agent_dir.mkdir()
  (agent_dir / "__init__.py").touch()

  mock_run_once = mock.AsyncMock(return_value=0)
  monkeypatch.setattr("google.adk.cli.cli.run_once_cli", mock_run_once)

  runner = CliRunner()

  # Act
  result = runner.invoke(
      cli_tools_click.main,
      [
          "run",
          str(agent_dir),
          "hello",
          "--state",
          '{"x": 1}',
          "--in_memory",
          "--jsonl",
      ],
  )

  # Assert
  assert result.exit_code == 0
  assert mock_run_once.called
  called_kwargs = mock_run_once.call_args.kwargs
  assert called_kwargs.get("query") == "hello"
  assert called_kwargs.get("state_str") == '{"x": 1}'
  assert called_kwargs.get("in_memory") is True
  assert called_kwargs.get("jsonl") is True


def test_cli_run_options_with_query_and_state_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """`adk run` with query should pass state file contents to run_once_cli."""
  # Arrange
  agent_dir = tmp_path / "agent_opts"
  agent_dir.mkdir()
  (agent_dir / "__init__.py").touch()
  state_file = tmp_path / "state.json"
  state_file.write_text('{"x": 1}', encoding="utf-8")

  mock_run_once = mock.AsyncMock(return_value=0)
  monkeypatch.setattr("google.adk.cli.cli.run_once_cli", mock_run_once)

  runner = CliRunner()

  # Act
  result = runner.invoke(
      cli_tools_click.main,
      ["run", str(agent_dir), "hello", "--state_file", str(state_file)],
  )

  # Assert
  assert result.exit_code == 0
  assert mock_run_once.called
  called_kwargs = mock_run_once.call_args.kwargs
  assert called_kwargs.get("query") == "hello"
  assert called_kwargs.get("state_str") == '{"x": 1}'


def test_cli_run_rejects_state_and_state_file_together(
    tmp_path: Path,
) -> None:
  """`adk run` should reject simultaneous --state and --state_file."""
  # Arrange
  agent_dir = tmp_path / "agent_opts"
  agent_dir.mkdir()
  (agent_dir / "__init__.py").touch()
  state_file = tmp_path / "state.json"
  state_file.write_text('{"x": 1}', encoding="utf-8")

  runner = CliRunner()

  # Act
  result = runner.invoke(
      cli_tools_click.main,
      [
          "run",
          str(agent_dir),
          "--state",
          '{"y": 2}',
          "--state_file",
          str(state_file),
      ],
  )

  # Assert
  assert result.exit_code != 0
  assert (
      "Options 'state' and 'state_file' cannot be set together."
      in result.output
  )


def test_cli_run_rejects_invalid_json_in_state_file(
    tmp_path: Path,
) -> None:
  """`adk run` should report --state_file when the state file is not JSON."""
  agent_dir = tmp_path / "agent_opts"
  agent_dir.mkdir()
  (agent_dir / "__init__.py").touch()
  state_file = tmp_path / "state.json"
  state_file.write_text("{not valid json", encoding="utf-8")

  runner = CliRunner()
  result = runner.invoke(
      cli_tools_click.main,
      ["run", str(agent_dir), "--state_file", str(state_file)],
  )

  assert result.exit_code != 0
  assert (
      f"Invalid JSON for --state_file '{state_file.resolve()}'" in result.output
  )


def test_cli_run_auto_resume_with_query(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """`adk run` with query should auto-resume if session has active interrupts."""
  # Arrange
  agent_dir = tmp_path / "agent_resume"
  agent_dir.mkdir()
  (agent_dir / "__init__.py").touch()
  (agent_dir / "agent.py").touch()

  # Mock session service
  mock_session = mock.Mock()
  mock_session.id = "s123"
  mock_session.user_id = "u123"
  mock_session.app_name = "agent_resume"

  # Create a mock event with long_running_tool_ids
  mock_event = Event(
      invocation_id="invocation_123",
      long_running_tool_ids={"interrupt_123"},
      author="agent",
  )
  mock_session.events = [mock_event]

  mock_session_service = mock.AsyncMock()
  mock_session_service.get_session.return_value = mock_session

  monkeypatch.setattr(
      "google.adk.cli.cli.create_session_service_from_options",
      mock.Mock(return_value=mock_session_service),
  )

  # Mock AgentLoader to avoid loading real files
  mock_agent_loader = mock.Mock()
  mock_agent_loader.load_agent.return_value = mock.Mock(name="agent_resume")
  monkeypatch.setattr(
      "google.adk.cli.cli.AgentLoader",
      mock.Mock(return_value=mock_agent_loader),
  )

  # Mock Runner
  mock_runner_instance = mock.Mock()

  # Create an async generator for run_async
  async def mock_run_async(*args, **kwargs):
    # Yield a mock event to simulate engine output
    ev = mock.Mock()
    ev.author = "agent"
    ev.node_info = mock.Mock(path="node")
    ev.content = None
    ev.long_running_tool_ids = []
    # Add model_dump method as it's called in _print_event
    ev.model_dump.return_value = {"author": "agent", "node_path": "node"}
    yield ev

  mock_runner_instance.run_async.side_effect = mock_run_async
  mock_runner_instance.close = mock.AsyncMock()

  monkeypatch.setattr(
      "google.adk.cli.cli.Runner",
      mock.Mock(return_value=mock_runner_instance),
  )

  # Mock _to_app to return a mock app
  monkeypatch.setattr(
      "google.adk.cli.cli._to_app",
      mock.Mock(return_value=mock.Mock(name="agent_resume")),
  )

  runner = CliRunner()

  # Act
  result = runner.invoke(
      cli_tools_click.main,
      [
          "run",
          str(agent_dir),
          "approve",
          "--session_id",
          "s123",
      ],
  )

  # Assert
  assert result.exit_code == 0

  # Verify run_async was called with FunctionResponse
  called_args = mock_runner_instance.run_async.call_args
  assert called_args is not None
  kwargs = called_args.kwargs
  new_message = kwargs.get("new_message")
  assert new_message is not None
  assert len(new_message.parts) == 1
  part = new_message.parts[0]
  assert part.function_response is not None
  assert part.function_response.id == "interrupt_123"
  assert part.function_response.response == {"result": "approve"}


def _confirmation_request_event() -> Event:
  """Returns an agent event paused on confirmation request interrupt_123."""
  return Event(
      invocation_id="invocation_123",
      author="agent",
      long_running_tool_ids={"interrupt_123"},
      content=types.Content(
          role="model",
          parts=[
              types.Part(
                  function_call=types.FunctionCall(
                      id="interrupt_123", name="adk_request_confirmation"
                  )
              )
          ],
      ),
  )


def test_cli_run_auto_resume_with_query_confirmation_yes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """`adk run` with query should auto-resume with confirmation=True if query is positive."""
  # Arrange
  agent_dir = tmp_path / "agent_resume_confirm_yes"
  agent_dir.mkdir()
  (agent_dir / "__init__.py").touch()
  (agent_dir / "agent.py").touch()

  # Mock session service
  mock_session = mock.Mock()
  mock_session.id = "s123"
  mock_session.user_id = "u123"
  mock_session.app_name = "agent_resume_confirm_yes"

  mock_session.events = [_confirmation_request_event()]

  mock_session_service = mock.AsyncMock()
  mock_session_service.get_session.return_value = mock_session

  monkeypatch.setattr(
      "google.adk.cli.cli.create_session_service_from_options",
      mock.Mock(return_value=mock_session_service),
  )

  # Mock AgentLoader to avoid loading real files
  mock_agent_loader = mock.Mock()
  mock_agent_loader.load_agent.return_value = mock.Mock(
      name="agent_resume_confirm_yes"
  )
  monkeypatch.setattr(
      "google.adk.cli.cli.AgentLoader",
      mock.Mock(return_value=mock_agent_loader),
  )

  # Mock Runner
  mock_runner_instance = mock.Mock()

  # Create an async generator for run_async
  async def mock_run_async(*args, **kwargs):
    ev = mock.Mock()
    ev.author = "agent"
    ev.node_info = mock.Mock(path="node")
    ev.content = None
    ev.long_running_tool_ids = []
    ev.model_dump.return_value = {"author": "agent", "node_path": "node"}
    yield ev

  mock_runner_instance.run_async.side_effect = mock_run_async
  mock_runner_instance.close = mock.AsyncMock()

  monkeypatch.setattr(
      "google.adk.cli.cli.Runner",
      mock.Mock(return_value=mock_runner_instance),
  )

  # Mock _to_app to return a mock app
  monkeypatch.setattr(
      "google.adk.cli.cli._to_app",
      mock.Mock(return_value=mock.Mock(name="agent_resume_confirm_yes")),
  )

  runner = CliRunner()

  # Act: Query is "yes" -> confirmed=True
  result = runner.invoke(
      cli_tools_click.main,
      [
          "run",
          str(agent_dir),
          "yes",
          "--session_id",
          "s123",
      ],
  )

  # Assert
  assert result.exit_code == 0
  called_args = mock_runner_instance.run_async.call_args
  assert called_args is not None
  kwargs = called_args.kwargs
  assert kwargs.get("invocation_id") == "invocation_123"
  new_message = kwargs.get("new_message")
  assert new_message is not None
  assert len(new_message.parts) == 1
  part = new_message.parts[0]
  assert part.function_response is not None
  assert part.function_response.id == "interrupt_123"
  assert part.function_response.name == "adk_request_confirmation"
  assert part.function_response.response == {"confirmed": True}


def test_cli_run_auto_resume_with_query_confirmation_no(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """`adk run` with query should auto-resume with confirmation=False if query is negative."""
  # Arrange
  agent_dir = tmp_path / "agent_resume_confirm_no"
  agent_dir.mkdir()
  (agent_dir / "__init__.py").touch()
  (agent_dir / "agent.py").touch()

  # Mock session service
  mock_session = mock.Mock()
  mock_session.id = "s123"
  mock_session.user_id = "u123"
  mock_session.app_name = "agent_resume_confirm_no"

  mock_session.events = [_confirmation_request_event()]

  mock_session_service = mock.AsyncMock()
  mock_session_service.get_session.return_value = mock_session

  monkeypatch.setattr(
      "google.adk.cli.cli.create_session_service_from_options",
      mock.Mock(return_value=mock_session_service),
  )

  # Mock AgentLoader to avoid loading real files
  mock_agent_loader = mock.Mock()
  mock_agent_loader.load_agent.return_value = mock.Mock(
      name="agent_resume_confirm_no"
  )
  monkeypatch.setattr(
      "google.adk.cli.cli.AgentLoader",
      mock.Mock(return_value=mock_agent_loader),
  )

  # Mock Runner
  mock_runner_instance = mock.Mock()

  # Create an async generator for run_async
  async def mock_run_async(*args, **kwargs):
    ev = mock.Mock()
    ev.author = "agent"
    ev.node_info = mock.Mock(path="node")
    ev.content = None
    ev.long_running_tool_ids = []
    ev.model_dump.return_value = {"author": "agent", "node_path": "node"}
    yield ev

  mock_runner_instance.run_async.side_effect = mock_run_async
  mock_runner_instance.close = mock.AsyncMock()

  monkeypatch.setattr(
      "google.adk.cli.cli.Runner",
      mock.Mock(return_value=mock_runner_instance),
  )

  # Mock _to_app to return a mock app
  monkeypatch.setattr(
      "google.adk.cli.cli._to_app",
      mock.Mock(return_value=mock.Mock(name="agent_resume_confirm_no")),
  )

  runner = CliRunner()

  # Act: Query is "no" -> confirmed=False
  result = runner.invoke(
      cli_tools_click.main,
      [
          "run",
          str(agent_dir),
          "no",
          "--session_id",
          "s123",
      ],
  )

  # Assert
  assert result.exit_code == 0
  called_args = mock_runner_instance.run_async.call_args
  assert called_args is not None
  kwargs = called_args.kwargs
  new_message = kwargs.get("new_message")
  assert new_message is not None
  assert len(new_message.parts) == 1
  part = new_message.parts[0]
  assert part.function_response is not None
  assert part.function_response.id == "interrupt_123"
  assert part.function_response.name == "adk_request_confirmation"
  assert part.function_response.response == {"confirmed": False}


def test_cli_run_auto_resume_with_query_confirmation_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """`adk run` with query should auto-resume with JSON response if query is valid JSON."""
  # Arrange
  agent_dir = tmp_path / "agent_resume_confirm_json"
  agent_dir.mkdir()
  (agent_dir / "__init__.py").touch()
  (agent_dir / "agent.py").touch()

  # Mock session service
  mock_session = mock.Mock()
  mock_session.id = "s123"
  mock_session.user_id = "u123"
  mock_session.app_name = "agent_resume_confirm_json"

  mock_session.events = [_confirmation_request_event()]

  mock_session_service = mock.AsyncMock()
  mock_session_service.get_session.return_value = mock_session

  monkeypatch.setattr(
      "google.adk.cli.cli.create_session_service_from_options",
      mock.Mock(return_value=mock_session_service),
  )

  # Mock AgentLoader to avoid loading real files
  mock_agent_loader = mock.Mock()
  mock_agent_loader.load_agent.return_value = mock.Mock(
      name="agent_resume_confirm_json"
  )
  monkeypatch.setattr(
      "google.adk.cli.cli.AgentLoader",
      mock.Mock(return_value=mock_agent_loader),
  )

  # Mock Runner
  mock_runner_instance = mock.Mock()

  # Create an async generator for run_async
  async def mock_run_async(*args, **kwargs):
    ev = mock.Mock()
    ev.author = "agent"
    ev.node_info = mock.Mock(path="node")
    ev.content = None
    ev.long_running_tool_ids = []
    ev.model_dump.return_value = {"author": "agent", "node_path": "node"}
    yield ev

  mock_runner_instance.run_async.side_effect = mock_run_async
  mock_runner_instance.close = mock.AsyncMock()

  monkeypatch.setattr(
      "google.adk.cli.cli.Runner",
      mock.Mock(return_value=mock_runner_instance),
  )

  # Mock _to_app to return a mock app
  monkeypatch.setattr(
      "google.adk.cli.cli._to_app",
      mock.Mock(return_value=mock.Mock(name="agent_resume_confirm_json")),
  )

  runner = CliRunner()

  # Act: Query is a JSON string
  json_query = '{"confirmed": true, "payload": {"amount": 100}}'
  result = runner.invoke(
      cli_tools_click.main,
      [
          "run",
          str(agent_dir),
          json_query,
          "--session_id",
          "s123",
      ],
  )

  # Assert
  assert result.exit_code == 0
  called_args = mock_runner_instance.run_async.call_args
  assert called_args is not None
  kwargs = called_args.kwargs
  new_message = kwargs.get("new_message")
  assert new_message is not None
  assert len(new_message.parts) == 1
  part = new_message.parts[0]
  assert part.function_response is not None
  assert part.function_response.id == "interrupt_123"
  assert part.function_response.name == "adk_request_confirmation"
  assert part.function_response.response == {
      "confirmed": True,
      "payload": {"amount": 100},
  }


def test_cli_run_with_query_after_answered_interrupt_sends_user_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """A query after an answered interrupt reaches the agent as a user message.

  Setup: the session paused on a tool confirmation, a later run answered it,
    and the agent finished its reply.
  Act: run `adk run` with a new query and the same --session_id.
  Assert: the query is sent as a new text message, not as another response
    to the confirmation that was already answered.
  """
  agent_dir = tmp_path / "agent_resume_answered"
  agent_dir.mkdir()
  (agent_dir / "__init__.py").touch()
  (agent_dir / "agent.py").touch()

  mock_session = mock.Mock()
  mock_session.id = "s123"
  mock_session.user_id = "u123"
  mock_session.app_name = "agent_resume_answered"
  mock_session.events = [
      _confirmation_request_event(),
      Event(
          invocation_id="invocation_123",
          author="user",
          content=types.Content(
              role="user",
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          id="interrupt_123",
                          name="adk_request_confirmation",
                          response={"confirmed": True},
                      )
                  )
              ],
          ),
      ),
      Event(
          invocation_id="invocation_123",
          author="agent",
          content=types.Content(
              role="model", parts=[types.Part(text="File deleted.")]
          ),
      ),
  ]

  mock_session_service = mock.AsyncMock()
  mock_session_service.get_session.return_value = mock_session
  monkeypatch.setattr(
      "google.adk.cli.cli.create_session_service_from_options",
      mock.Mock(return_value=mock_session_service),
  )

  mock_agent_loader = mock.Mock()
  mock_agent_loader.load_agent.return_value = mock.Mock(
      name="agent_resume_answered"
  )
  monkeypatch.setattr(
      "google.adk.cli.cli.AgentLoader",
      mock.Mock(return_value=mock_agent_loader),
  )

  mock_runner_instance = mock.Mock()

  async def mock_run_async(*args, **kwargs):
    ev = mock.Mock()
    ev.author = "agent"
    ev.node_info = mock.Mock(path="node")
    ev.content = None
    ev.long_running_tool_ids = []
    ev.model_dump.return_value = {"author": "agent", "node_path": "node"}
    yield ev

  mock_runner_instance.run_async.side_effect = mock_run_async
  mock_runner_instance.close = mock.AsyncMock()
  monkeypatch.setattr(
      "google.adk.cli.cli.Runner",
      mock.Mock(return_value=mock_runner_instance),
  )
  monkeypatch.setattr(
      "google.adk.cli.cli._to_app",
      mock.Mock(return_value=mock.Mock(name="agent_resume_answered")),
  )

  result = CliRunner().invoke(
      cli_tools_click.main,
      ["run", str(agent_dir), "what time is it?", "--session_id", "s123"],
  )

  assert result.exit_code == 0
  kwargs = mock_runner_instance.run_async.call_args.kwargs
  assert kwargs["invocation_id"] is None
  assert kwargs["new_message"] == types.Content(
      role="user", parts=[types.Part(text="what time is it?")]
  )
  assert "Auto-resuming" not in result.output


def test_cli_run_all_options_with_query(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """`adk run` with query should forward all options correctly."""
  # Arrange
  agent_dir = tmp_path / "agent_all_opts"
  agent_dir.mkdir()
  (agent_dir / "__init__.py").touch()

  mock_run_once = mock.AsyncMock(return_value=0)
  monkeypatch.setattr("google.adk.cli.cli.run_once_cli", mock_run_once)

  replay_file = tmp_path / "replay.json"
  replay_file.write_text('{"queries": ["hello"], "state": {}}')

  runner = CliRunner()

  # Act
  result = runner.invoke(
      cli_tools_click.main,
      [
          "run",
          str(agent_dir),
          "hello",
          "--state",
          '{"x": 1}',
          "--session_id",
          "s123",
          "--replay",
          str(replay_file),
          "--timeout",
          "30s",
          "--in_memory",
          "--session_service_uri",
          "memory://",
          "--artifact_service_uri",
          "memory://",
          "--memory_service_uri",
          "memory://",
      ],
  )

  # Assert
  assert result.exit_code == 0, f"Output: {result.output}"
  assert mock_run_once.called
  called_kwargs = mock_run_once.call_args.kwargs
  assert called_kwargs.get("query") == "hello"
  assert called_kwargs.get("state_str") == '{"x": 1}'
  assert called_kwargs.get("session_id") == "s123"
  assert called_kwargs.get("replay") == str(replay_file)
  assert called_kwargs.get("timeout") == "30s"
  assert called_kwargs.get("in_memory") is True
  assert called_kwargs.get("session_service_uri") == "memory://"
  assert called_kwargs.get("artifact_service_uri") == "memory://"
  assert called_kwargs.get("memory_service_uri") == "memory://"
  assert called_kwargs.get("use_local_storage") is True


def test_cli_run_no_use_local_storage_with_query(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """`adk run` with query should forward --no_use_local_storage correctly."""
  # Arrange
  agent_dir = tmp_path / "agent_no_local"
  agent_dir.mkdir()
  (agent_dir / "__init__.py").touch()

  mock_run_once = mock.AsyncMock(return_value=0)
  monkeypatch.setattr("google.adk.cli.cli.run_once_cli", mock_run_once)

  runner = CliRunner()

  # Act
  result = runner.invoke(
      cli_tools_click.main,
      [
          "run",
          str(agent_dir),
          "hello",
          "--no_use_local_storage",
      ],
  )

  # Assert
  assert result.exit_code == 0
  assert mock_run_once.called
  called_kwargs = mock_run_once.call_args.kwargs
  assert called_kwargs.get("use_local_storage") is False


# cli deploy cloud_run
def test_cli_deploy_cloud_run_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Successful path should call cli_deploy.run once."""
  rec = _Recorder()
  monkeypatch.setattr("google.adk.cli.cli_deploy.run", rec)

  agent_dir = tmp_path / "agent2"
  agent_dir.mkdir()
  runner = CliRunner()
  result = runner.invoke(
      cli_tools_click.main,
      [
          "deploy",
          "cloud_run",
          "--project",
          "proj",
          "--region",
          "asia-northeast1",
          str(agent_dir),
      ],
  )
  assert result.exit_code == 0
  assert rec.calls, "cli_deploy.run must be invoked"


def test_cli_deploy_docker_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Successful path should call cli_deploy.run once."""
  rec = _Recorder()
  monkeypatch.setattr("google.adk.cli.cli_deploy.run", rec)

  agent_dir = tmp_path / "agent2"
  agent_dir.mkdir()
  runner = CliRunner()
  result = runner.invoke(
      cli_tools_click.main,
      [
          "deploy",
          "docker",
          str(agent_dir),
      ],
  )
  assert result.exit_code == 0
  assert rec.calls, "cli_deploy.run must be invoked"


def test_cli_deploy_cloud_run_forwards_extra_packages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  rec = _Recorder()
  monkeypatch.setattr("google.adk.cli.cli_deploy.run", rec)
  agent_dir = tmp_path / "agent"
  agent_dir.mkdir()

  result = CliRunner().invoke(
      cli_tools_click.main,
      [
          "deploy",
          "cloud_run",
          "--extra_packages=shared_a",
          "--extra_packages=shared_b",
          str(agent_dir),
      ],
  )

  assert result.exit_code == 0
  assert rec.calls[0][1]["extra_packages"] == ["shared_a", "shared_b"]


def test_cli_deploy_cloud_run_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Exception from run should be caught and surfaced via click.secho with non-zero exit."""

  def _boom(*_a: Any, **_k: Any) -> None:  # noqa: D401
    raise RuntimeError("boom")

  monkeypatch.setattr("google.adk.cli.cli_deploy.run", _boom)

  agent_dir = tmp_path / "agent3"
  agent_dir.mkdir()
  runner = CliRunner()
  result = runner.invoke(
      cli_tools_click.main, ["deploy", "cloud_run", str(agent_dir)]
  )

  assert result.exit_code == 1
  assert "Deploy failed: boom" in result.output


def test_cli_deploy_docker_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Exception from run should be caught and surfaced via click.secho with non-zero exit."""

  def _boom(*_a: Any, **_k: Any) -> None:  # noqa: D401
    raise RuntimeError("boom")

  monkeypatch.setattr("google.adk.cli.cli_deploy.run", _boom)

  agent_dir = tmp_path / "agent4"
  agent_dir.mkdir()
  runner = CliRunner()
  result = runner.invoke(
      cli_tools_click.main, ["deploy", "docker", str(agent_dir)]
  )

  assert result.exit_code == 1
  assert "Deploy failed: boom" in result.output


def test_cli_deploy_agent_engine_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Exception from to_agent_engine should surface with a non-zero exit."""

  def _boom(*_a: Any, **_k: Any) -> None:  # noqa: D401
    raise RuntimeError("boom")

  monkeypatch.setattr("google.adk.cli.cli_deploy.to_agent_engine", _boom)

  agent_dir = tmp_path / "agent5"
  agent_dir.mkdir()
  runner = CliRunner()
  result = runner.invoke(
      cli_tools_click.main,
      [
          "deploy",
          "agent_engine",
          "--project",
          "test-proj",
          "--region",
          "us-central1",
          str(agent_dir),
      ],
  )

  assert result.exit_code == 1
  assert "Deploy failed: boom" in result.output


def test_cli_deploy_gke_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Exception from to_gke should surface with a non-zero exit."""

  def _boom(*_a: Any, **_k: Any) -> None:  # noqa: D401
    raise RuntimeError("boom")

  monkeypatch.setattr("google.adk.cli.cli_deploy.to_gke", _boom)

  agent_dir = tmp_path / "agent6"
  agent_dir.mkdir()
  runner = CliRunner()
  result = runner.invoke(
      cli_tools_click.main,
      [
          "deploy",
          "gke",
          "--project",
          "test-proj",
          "--region",
          "us-central1",
          "--cluster_name",
          "test-cluster",
          str(agent_dir),
      ],
  )

  assert result.exit_code == 1
  assert "Deploy failed: boom" in result.output


def test_cli_deploy_cloud_run_click_error_is_surfaced_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """A ClickException from the deployer keeps its own message."""

  def _reject(*_a: Any, **_k: Any) -> None:
    raise click.ClickException("extra_packages path not found: nope")

  monkeypatch.setattr("google.adk.cli.cli_deploy.run", _reject)

  agent_dir = tmp_path / "agent_click_error"
  agent_dir.mkdir()
  runner = CliRunner()
  result = runner.invoke(
      cli_tools_click.main, ["deploy", "cloud_run", str(agent_dir)]
  )

  assert result.exit_code == 1
  assert "Error: extra_packages path not found: nope" in result.output
  assert "Deploy failed" not in result.output


def test_cli_deploy_cloud_run_passthrough_args(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Extra args after '--' should be passed through to the gcloud command."""
  rec = _Recorder()
  monkeypatch.setattr("google.adk.cli.cli_deploy.run", rec)

  agent_dir = tmp_path / "agent_passthrough"
  agent_dir.mkdir()
  runner = CliRunner()
  result = runner.invoke(
      cli_tools_click.main,
      [
          "deploy",
          "cloud_run",
          "--project",
          "test-project",
          "--region",
          "us-central1",
          str(agent_dir),
          "--",
          "--labels=test-label=test",
          "--memory=1Gi",
          "--cpu=1",
      ],
  )
  # Print debug information if the test fails
  if result.exit_code != 0:
    print(f"Exit code: {result.exit_code}")
    print(f"Output: {result.output}")
    print(f"Exception: {result.exception}")

  assert result.exit_code == 0
  assert rec.calls, "cli_deploy.run must be invoked"

  # Check that extra_gcloud_args were passed correctly
  called_kwargs = rec.calls[0][1]
  extra_args = called_kwargs.get("extra_gcloud_args")
  assert extra_args is not None
  assert "--labels=test-label=test" in extra_args
  assert "--memory=1Gi" in extra_args
  assert "--cpu=1" in extra_args


def test_cli_deploy_cloud_run_allows_empty_gcloud_args(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """No gcloud args after '--' should be allowed."""
  rec = _Recorder()
  monkeypatch.setattr("google.adk.cli.cli_deploy.run", rec)

  agent_dir = tmp_path / "agent_empty_gcloud"
  agent_dir.mkdir()
  runner = CliRunner()
  result = runner.invoke(
      cli_tools_click.main,
      [
          "deploy",
          "cloud_run",
          "--project",
          "test-project",
          "--region",
          "us-central1",
          str(agent_dir),
          "--",
          # No gcloud args after --
      ],
  )

  assert result.exit_code == 0
  assert rec.calls, "cli_deploy.run must be invoked"

  # Check that extra_gcloud_args is empty
  called_kwargs = rec.calls[0][1]
  extra_args = called_kwargs.get("extra_gcloud_args")
  assert extra_args == ()


@pytest.mark.parametrize("with_sandbox", [True, False])
def test_cli_deploy_cloud_run_sandbox(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_sandbox: bool
) -> None:
  """Verify --with_cloud_run_sandbox parameter gets forwarded to run."""
  rec = _Recorder()
  monkeypatch.setattr("google.adk.cli.cli_deploy.run", rec)

  agent_dir = tmp_path / "agent_sandbox"
  agent_dir.mkdir()
  runner = CliRunner()
  args = ["deploy", "cloud_run", str(agent_dir)]
  if with_sandbox:
    args.append("--with_cloud_run_sandbox")
  result = runner.invoke(
      cli_tools_click.main,
      args,
  )
  assert result.exit_code == 0
  assert rec.calls, "cli_deploy.run must be invoked"
  assert rec.calls[0][1].get("with_cloud_run_sandbox") == with_sandbox


def test_cli_deploy_cloud_run_interspersed_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Options placed after the positional argument should be parsed correctly."""
  rec = _Recorder()
  monkeypatch.setattr("google.adk.cli.cli_deploy.run", rec)

  agent_dir = tmp_path / "agent_interspersed"
  agent_dir.mkdir()
  runner = CliRunner()
  result = runner.invoke(
      cli_tools_click.main,
      [
          "deploy",
          "cloud_run",
          str(agent_dir),
          "--project",
          "test-project",
          "--region",
          "us-central1",
      ],
  )

  assert result.exit_code == 0
  assert rec.calls, "cli_deploy.run must be invoked"

  called_kwargs = rec.calls[0][1]
  assert called_kwargs.get("project") == "test-project"
  assert called_kwargs.get("region") == "us-central1"


def test_cli_deploy_cloud_run_rejects_unknown_option_before_separator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Unknown option placed before '--' separator should be rejected by Click."""
  rec = _Recorder()
  monkeypatch.setattr("google.adk.cli.cli_deploy.run", rec)

  agent_dir = tmp_path / "agent_bad_order"
  agent_dir.mkdir()
  runner = CliRunner()
  result = runner.invoke(
      cli_tools_click.main,
      [
          "deploy",
          "cloud_run",
          "--project",
          "test-project",
          str(agent_dir),
          "--labels=test-label=test",
          "--",
      ],
  )

  assert result.exit_code == 2
  assert "No such option" in result.output
  assert not rec.calls, "cli_deploy.run should not be called"


def test_cli_deploy_cloud_run_forwards_extra_positional_arg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Extra positional argument before '--' is forwarded to the deployment runner."""
  rec = _Recorder()
  monkeypatch.setattr("google.adk.cli.cli_deploy.run", rec)

  agent_dir = tmp_path / "agent_extra_pos"
  agent_dir.mkdir()
  runner = CliRunner()
  result = runner.invoke(
      cli_tools_click.main,
      [
          "deploy",
          "cloud_run",
          "--project",
          "test-project",
          str(agent_dir),
          "unexpected_arg",
          "--",
          "--labels=test-label=test",
      ],
  )

  assert result.exit_code == 0
  extra_args = rec.calls[0][1].get("extra_gcloud_args")
  assert extra_args == ("unexpected_arg", "--labels=test-label=test")


# cli deploy agent_engine
def test_cli_deploy_agent_engine_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Successful path should call cli_deploy.to_agent_engine."""
  rec = _Recorder()
  monkeypatch.setattr("google.adk.cli.cli_deploy.to_agent_engine", rec)

  agent_dir = tmp_path / "agent_ae"
  agent_dir.mkdir()
  runner = CliRunner()
  result = runner.invoke(
      cli_tools_click.main,
      [
          "deploy",
          "agent_engine",
          "--project",
          "test-proj",
          "--region",
          "us-central1",
          str(agent_dir),
      ],
  )
  assert result.exit_code == 0
  assert rec.calls, "cli_deploy.to_agent_engine must be invoked"
  called_kwargs = rec.calls[0][1]
  assert called_kwargs.get("project") == "test-proj"
  assert called_kwargs.get("region") == "us-central1"


# cli deploy agent_engine with --otel_to_cloud
def test_cli_deploy_agent_engine_otel_to_cloud_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Successful path should call cli_deploy.to_agent_engine with --otel_to_cloud."""
  rec = _Recorder()
  monkeypatch.setattr("google.adk.cli.cli_deploy.to_agent_engine", rec)

  agent_dir = tmp_path / "agent_ae"
  agent_dir.mkdir()
  runner = CliRunner()
  result = runner.invoke(
      cli_tools_click.main,
      [
          "deploy",
          "agent_engine",
          "--project",
          "test-proj",
          "--region",
          "us-central1",
          "--otel_to_cloud",
          str(agent_dir),
      ],
  )
  assert result.exit_code == 0
  assert rec.calls, "cli_deploy.to_agent_engine must be invoked"
  called_kwargs = rec.calls[0][1]
  assert called_kwargs.get("project") == "test-proj"
  assert called_kwargs.get("region") == "us-central1"
  assert called_kwargs.get("otel_to_cloud")


def test_cli_deploy_agent_engine_usage_error_exits_two(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """A usage error keeps click's exit code 2 and its usage message."""
  rec = _Recorder()
  monkeypatch.setattr("google.adk.cli.cli_deploy.to_agent_engine", rec)

  agent_dir = tmp_path / "agent_ae_usage"
  agent_dir.mkdir()
  runner = CliRunner()
  result = runner.invoke(
      cli_tools_click.main,
      [
          "deploy",
          "agent_engine",
          "--project",
          "test-proj",
          "--region",
          "us-central1",
          "--validate-agent-import",
          "--skip-agent-import-validation",
          str(agent_dir),
      ],
  )

  assert result.exit_code == 2
  assert "Usage:" in result.output
  assert "Error: Do not pass both --validate-agent-import" in result.output
  assert "Deploy failed" not in result.output
  assert not rec.calls


# cli deploy gke
def test_cli_deploy_gke_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Successful path should call cli_deploy.to_gke."""
  rec = _Recorder()
  monkeypatch.setattr("google.adk.cli.cli_deploy.to_gke", rec)

  agent_dir = tmp_path / "agent_gke"
  agent_dir.mkdir()
  runner = CliRunner()
  result = runner.invoke(
      cli_tools_click.main,
      [
          "deploy",
          "gke",
          "--project",
          "test-proj",
          "--region",
          "us-central1",
          "--cluster_name",
          "my-cluster",
          str(agent_dir),
      ],
  )
  assert result.exit_code == 0
  assert rec.calls, "cli_deploy.to_gke must be invoked"
  called_kwargs = rec.calls[0][1]
  assert called_kwargs.get("project") == "test-proj"
  assert called_kwargs.get("region") == "us-central1"
  assert called_kwargs.get("cluster_name") == "my-cluster"


def test_cli_deploy_gke_forwards_extra_packages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  rec = _Recorder()
  monkeypatch.setattr("google.adk.cli.cli_deploy.to_gke", rec)
  agent_dir = tmp_path / "agent"
  agent_dir.mkdir()

  result = CliRunner().invoke(
      cli_tools_click.main,
      [
          "deploy",
          "gke",
          "--cluster_name=cluster",
          "--extra_packages=shared_a",
          "--extra_packages=shared_b",
          str(agent_dir),
      ],
  )

  assert result.exit_code == 0
  assert rec.calls[0][1]["extra_packages"] == ["shared_a", "shared_b"]


# cli eval
def test_cli_eval_missing_deps_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """If cli_eval sub-module is missing, command should raise ClickException."""
  orig_import = builtins.__import__

  def _fake_import(name: str, globals=None, locals=None, fromlist=(), level=0):
    if name == "google.adk.cli.cli_eval" or (level > 0 and "cli_eval" in name):
      raise ModuleNotFoundError(f"Simulating missing {name}")
    return orig_import(name, globals, locals, fromlist, level)

  monkeypatch.setattr(builtins, "__import__", _fake_import)

  agent_dir = tmp_path / "agent_missing_deps"
  agent_dir.mkdir()
  (agent_dir / "__init__.py").touch()
  eval_file = tmp_path / "dummy.json"
  eval_file.touch()

  runner = CliRunner()
  result = runner.invoke(
      cli_tools_click.main,
      ["eval", str(agent_dir), str(eval_file)],
  )
  assert result.exit_code != 0
  assert isinstance(result.exception, SystemExit)
  from google.adk.evaluation.constants import MISSING_EVAL_DEPENDENCIES_MESSAGE

  assert MISSING_EVAL_DEPENDENCIES_MESSAGE in result.output


def test_cli_eval_rejects_num_runs_less_than_one(tmp_path: Path) -> None:
  agent_dir = tmp_path / "agent_num_runs_validation"
  agent_dir.mkdir()
  (agent_dir / "__init__.py").touch()
  eval_file = tmp_path / "dummy.evalset.json"
  eval_file.touch()

  runner = CliRunner()
  result = runner.invoke(
      cli_tools_click.main,
      ["eval", str(agent_dir), str(eval_file), "--num_runs", "0"],
  )

  assert result.exit_code != 0
  assert "Invalid value for '--num_runs'" in result.output


# cli web & api_server (uvicorn patched)
@pytest.fixture()
def _patch_uvicorn(monkeypatch: pytest.MonkeyPatch) -> _Recorder:
  """Patch uvicorn.Config/Server to avoid real network operations."""
  rec = _Recorder()

  class _DummyServer:

    def __init__(self, *a: Any, **k: Any) -> None:
      ...

    def run(self) -> None:
      rec()

  monkeypatch.setattr("uvicorn.Config", lambda *a, **k: object())
  monkeypatch.setattr("uvicorn.Server", lambda *_a, **_k: _DummyServer())
  return rec


def test_cli_web_invokes_uvicorn(
    tmp_path: Path, _patch_uvicorn: _Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
  """`adk web` should configure and start uvicorn.Server.run."""
  agents_dir = tmp_path / "agents"
  agents_dir.mkdir()
  monkeypatch.setattr(
      "google.adk.cli.fast_api.get_fast_api_app", lambda **_k: object()
  )
  runner = CliRunner()
  result = runner.invoke(cli_tools_click.main, ["web", str(agents_dir)])
  assert result.exit_code == 0
  assert _patch_uvicorn.calls, "uvicorn.Server.run must be called"


def test_cli_api_server_invokes_uvicorn(
    tmp_path: Path, _patch_uvicorn: _Recorder, monkeypatch: pytest.MonkeyPatch
) -> None:
  """`adk api_server` should configure and start uvicorn.Server.run."""
  agents_dir = tmp_path / "agents_api"
  agents_dir.mkdir()
  monkeypatch.setattr(
      "google.adk.cli.fast_api.get_fast_api_app", lambda **_k: object()
  )
  runner = CliRunner()
  result = runner.invoke(cli_tools_click.main, ["api_server", str(agents_dir)])
  assert result.exit_code == 0
  assert _patch_uvicorn.calls, "uvicorn.Server.run must be called"


@pytest.mark.parametrize("command", ["web", "api_server"])
def test_cli_server_passes_avatar_config(
    tmp_path: Path,
    _patch_uvicorn: _Recorder,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
) -> None:
  """Both server commands pass parsed avatar configuration to the app."""
  agents_dir = tmp_path / "agents"
  agents_dir.mkdir()
  mock_get_app = _Recorder()
  monkeypatch.setattr("google.adk.cli.fast_api.get_fast_api_app", mock_get_app)

  result = CliRunner().invoke(
      cli_tools_click.main,
      [command, "--avatar_config", '{"avatarName":"Kai"}', str(agents_dir)],
  )

  assert result.exit_code == 0, (result.output, repr(result.exception))
  assert mock_get_app.calls[0][1]["avatar_config"].avatar_name == "Kai"


@pytest.mark.parametrize("command", ["web", "api_server"])
def test_cli_server_passes_max_llm_calls(
    tmp_path: Path,
    _patch_uvicorn: _Recorder,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
) -> None:
  """Both server commands pass the requested LLM call limit to the app."""
  agents_dir = tmp_path / "agents"
  agents_dir.mkdir()
  mock_get_app = _Recorder()
  monkeypatch.setattr("google.adk.cli.fast_api.get_fast_api_app", mock_get_app)

  result = CliRunner().invoke(
      cli_tools_click.main,
      [command, "--max_llm_calls", "37", str(agents_dir)],
  )

  assert result.exit_code == 0, (result.output, repr(result.exception))
  assert mock_get_app.calls[0][1]["max_llm_calls"] == 37


def test_cli_web_passes_service_uris(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _patch_uvicorn: _Recorder
) -> None:
  """`adk web` should pass service URIs to get_fast_api_app."""
  agents_dir = tmp_path / "agents"
  agents_dir.mkdir()

  mock_get_app = _Recorder()
  monkeypatch.setattr("google.adk.cli.fast_api.get_fast_api_app", mock_get_app)

  runner = CliRunner()
  result = runner.invoke(
      cli_tools_click.main,
      [
          "web",
          str(agents_dir),
          "--session_service_uri",
          "sqlite:///test.db",
          "--artifact_service_uri",
          "gs://mybucket",
          "--memory_service_uri",
          "rag://mycorpus",
      ],
  )
  assert result.exit_code == 0
  assert mock_get_app.calls
  called_kwargs = mock_get_app.calls[0][1]
  assert called_kwargs.get("session_service_uri") == "sqlite:///test.db"
  assert called_kwargs.get("artifact_service_uri") == "gs://mybucket"
  assert called_kwargs.get("memory_service_uri") == "rag://mycorpus"


def test_cli_api_server_passes_auto_create_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _patch_uvicorn: _Recorder,
) -> None:
  """`adk api_server --auto_create_session` enables automatic sessions."""
  agents_dir = tmp_path / "agents_api"
  agents_dir.mkdir()

  mock_get_app = _Recorder()
  monkeypatch.setattr("google.adk.cli.fast_api.get_fast_api_app", mock_get_app)

  runner = CliRunner()
  result = runner.invoke(
      cli_tools_click.main,
      [
          "api_server",
          str(agents_dir),
          "--auto_create_session",
      ],
  )

  assert result.exit_code == 0
  assert mock_get_app.calls

  called_kwargs = mock_get_app.calls[-1][1]
  assert called_kwargs["auto_create_session"] is True


@pytest.mark.parametrize("command", ["web", "api_server"])
@pytest.mark.parametrize("host", ["127.0.0.1", "0.0.0.0"])
def test_cli_arms_rebinding_guard_with_the_address_it_binds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str, host: str
) -> None:
  """The DNS-rebinding guard is off unless the CLI names the address it binds.

  Every other test of the guard supplies ``bind_host`` itself, so only this one
  fails if the CLI stops passing it and serves `adk web` unguarded again.
  """
  agents_dir = tmp_path / "agents"
  agents_dir.mkdir()

  app_kwargs: dict[str, Any] = {}
  uvicorn_kwargs: dict[str, Any] = {}

  def _record_get_fast_api_app(**kwargs: Any) -> object:
    app_kwargs.update(kwargs)
    return object()

  def _record_uvicorn_config(*_a: Any, **kwargs: Any) -> object:
    uvicorn_kwargs.update(kwargs)
    return object()

  class _DummyServer:

    def __init__(self, *a: Any, **k: Any) -> None:
      ...

    def run(self) -> None:
      ...

  monkeypatch.setattr(
      "google.adk.cli.fast_api.get_fast_api_app", _record_get_fast_api_app
  )
  monkeypatch.setattr("uvicorn.Config", _record_uvicorn_config)
  monkeypatch.setattr("uvicorn.Server", lambda *_a, **_k: _DummyServer())

  runner = CliRunner()
  result = runner.invoke(
      cli_tools_click.main, [command, "--host", host, str(agents_dir)]
  )

  assert result.exit_code == 0
  assert uvicorn_kwargs.get("host") == host, "the CLI binds --host"
  assert app_kwargs.get("bind_host") == host


@pytest.mark.parametrize(
    "flag",
    ["--allow-unsafe-unpickling", "--allow_unsafe_unpickling"],
)
def test_cli_migrate_session_allows_unsafe_unpickling_flag(
    monkeypatch: pytest.MonkeyPatch, flag: str
) -> None:
  calls: list[dict[str, Any]] = []

  def fake_upgrade(
      source_db_url: str,
      dest_db_url: str,
      *,
      allow_unsafe_unpickling: bool = False,
  ) -> None:
    calls.append({
        "source_db_url": source_db_url,
        "dest_db_url": dest_db_url,
        "allow_unsafe_unpickling": allow_unsafe_unpickling,
    })

  monkeypatch.setattr(
      "google.adk.sessions.migration.migration_runner.upgrade",
      fake_upgrade,
  )

  result = CliRunner().invoke(
      cli_tools_click.main,
      [
          "migrate",
          "session",
          "--source_db_url",
          "sqlite:///source.db",
          "--dest_db_url",
          "sqlite:///dest.db",
          flag,
      ],
  )

  assert result.exit_code == 0, (result.output, repr(result.exception))
  assert calls == [{
      "source_db_url": "sqlite:///source.db",
      "dest_db_url": "sqlite:///dest.db",
      "allow_unsafe_unpickling": True,
  }]


def test_cli_eval_with_eval_set_file_path(
    mock_load_eval_set_from_file,
    mock_get_root_agent,
    tmp_path,
):
  agent_path = tmp_path / "my_agent"
  agent_path.mkdir()
  (agent_path / "__init__.py").touch()

  eval_set_file = tmp_path / "my_evals.json"
  eval_set_file.write_text("{}")

  mock_load_eval_set_from_file.return_value = EvalSet(
      eval_set_id="my_evals",
      eval_cases=[EvalCase(eval_id="case1", conversation=[])],
  )

  result = CliRunner().invoke(
      cli_tools_click.cli_eval,
      [str(agent_path), str(eval_set_file)],
  )

  # This eval case has no invocations and no configured criteria, so it
  # never produces a PASSED verdict ("Tests failed: 1" in the printed
  # summary, unchanged by this assertion) -- exit_code == 1 is the correct,
  # honest reflection of that. This assertion used to read `== 0`, which
  # was only ever true because `cli_eval`'s exit code carried no real
  # signal at all prior to this fix; it was not a deliberate claim that
  # this specific eval run passed.
  assert result.exit_code == 1
  # Assert that we wrote eval set results
  eval_set_results_manager = LocalEvalSetResultsManager(
      agents_dir=str(tmp_path)
  )
  eval_set_results = eval_set_results_manager.list_eval_set_results(
      app_name="my_agent"
  )
  assert len(eval_set_results) == 1


def test_cli_eval_with_eval_set_id(
    mock_get_root_agent,
    tmp_path,
):
  app_name = "test_app"
  eval_set_id = "test_eval_set_id"
  agent_path = tmp_path / app_name
  agent_path.mkdir()
  (agent_path / "__init__.py").touch()

  eval_sets_manager = LocalEvalSetsManager(agents_dir=str(tmp_path))
  eval_sets_manager.create_eval_set(app_name=app_name, eval_set_id=eval_set_id)
  eval_sets_manager.add_eval_case(
      app_name=app_name,
      eval_set_id=eval_set_id,
      eval_case=EvalCase(eval_id="case1", conversation=[]),
  )
  eval_sets_manager.add_eval_case(
      app_name=app_name,
      eval_set_id=eval_set_id,
      eval_case=EvalCase(eval_id="case2", conversation=[]),
  )

  result = CliRunner().invoke(
      cli_tools_click.cli_eval,
      [str(agent_path), "test_eval_set_id:case1,case2"],
  )

  # Same reasoning as test_cli_eval_with_eval_set_file_path above: both
  # cases have no invocations and no configured criteria, so neither
  # produces a PASSED verdict -- exit_code == 1 is what this run actually
  # produces, now that the exit code reflects the real verdict.
  assert result.exit_code == 1
  # Assert that we wrote eval set results
  eval_set_results_manager = LocalEvalSetResultsManager(
      agents_dir=str(tmp_path)
  )
  eval_set_results = eval_set_results_manager.list_eval_set_results(
      app_name=app_name
  )
  assert len(eval_set_results) == 1


@pytest.mark.parametrize(
    "final_eval_status, expected_exit_code",
    [
        (pytest.param("PASSED", 0, id="all_passed_exits_zero")),
        (pytest.param("FAILED", 1, id="any_failed_exits_nonzero")),
    ],
)
def test_cli_eval_exit_code_reflects_final_eval_status(
    mock_load_eval_set_from_file,
    mock_get_root_agent,
    tmp_path,
    final_eval_status,
    expected_exit_code,
):
  """`cli_eval`'s process exit code must reflect PASSED/FAILED.

  Before this fix, `cli_eval` never called `sys.exit` at all, so the
  process always exited 0 regardless of the printed "Tests failed" count
  -- indistinguishable from every test genuinely passing, which made the
  command unusable as a CI gate on its own exit code.
  """
  from google.adk.evaluation.eval_result import EvalCaseResult
  from google.adk.evaluation.evaluator import EvalStatus

  agent_path = tmp_path / "my_agent"
  agent_path.mkdir()
  (agent_path / "__init__.py").touch()

  eval_set_file = tmp_path / "my_evals.json"
  eval_set_file.write_text("{}")

  mock_load_eval_set_from_file.return_value = EvalSet(
      eval_set_id="my_evals",
      eval_cases=[EvalCase(eval_id="case1", conversation=[])],
  )

  canned_result = EvalCaseResult(
      eval_set_file="my_evals",
      eval_set_id="my_evals",
      eval_id="case1",
      final_eval_status=getattr(EvalStatus, final_eval_status),
      overall_eval_metric_results=[],
      eval_metric_result_per_invocation=[],
      session_id="",
  )

  with (
      mock.patch(
          "google.adk.cli.cli_eval._collect_inferences",
          new_callable=mock.AsyncMock,
          return_value=[],
      ),
      mock.patch(
          "google.adk.cli.cli_eval._collect_eval_results",
          new_callable=mock.AsyncMock,
          return_value=[canned_result],
      ),
  ):
    result = CliRunner().invoke(
        cli_tools_click.cli_eval,
        [str(agent_path), str(eval_set_file)],
    )

  assert result.exit_code == expected_exit_code, (
      result.output,
      result.exception,
  )


def test_cli_eval_empty_results_exits_nonzero(
    mock_load_eval_set_from_file,
    mock_get_root_agent,
    tmp_path,
):
  """`cli_eval` must exit non-zero when no eval cases run."""
  agent_path = tmp_path / "my_agent"
  agent_path.mkdir()
  (agent_path / "__init__.py").touch()

  eval_set_file = tmp_path / "my_evals.json"
  eval_set_file.write_text("{}")

  mock_load_eval_set_from_file.return_value = EvalSet(
      eval_set_id="my_evals",
      eval_cases=[],
  )

  with (
      mock.patch(
          "google.adk.cli.cli_eval._collect_inferences",
          new_callable=mock.AsyncMock,
          return_value=[],
      ),
      mock.patch(
          "google.adk.cli.cli_eval._collect_eval_results",
          new_callable=mock.AsyncMock,
          return_value=[],
      ),
  ):
    result = CliRunner().invoke(
        cli_tools_click.cli_eval,
        [str(agent_path), str(eval_set_file)],
    )

  assert result.exit_code == 1, (
      result.output,
      result.exception,
  )


def _make_agent_with_eval_set(
    tmp_path: Path, app_name: str, eval_set_id: str
) -> Path:
  """Creates an agent folder whose eval set holds a single eval case, case1."""
  agent_path = tmp_path / app_name
  agent_path.mkdir()
  (agent_path / "__init__.py").touch()
  eval_sets_manager = LocalEvalSetsManager(agents_dir=str(tmp_path))
  eval_sets_manager.create_eval_set(app_name=app_name, eval_set_id=eval_set_id)
  eval_sets_manager.add_eval_case(
      app_name=app_name,
      eval_set_id=eval_set_id,
      eval_case=EvalCase(eval_id="case1", conversation=[]),
  )
  return agent_path


def _run_result(
    *, eval_set_id: str, score: float, repetition_index: int | None
) -> EvalCaseResult:
  """Returns the result of one run of case1, scored on a single invocation."""
  metric_result = EvalMetricResult(
      metric_name="response_match_score",
      threshold=0.8,
      score=score,
      eval_status=(EvalStatus.PASSED if score >= 0.8 else EvalStatus.FAILED),
  )
  return EvalCaseResult(
      eval_set_id=eval_set_id,
      eval_id="case1",
      final_eval_status=metric_result.eval_status,
      overall_eval_metric_results=[metric_result],
      eval_metric_result_per_invocation=[
          EvalMetricResultPerInvocation(
              actual_invocation=Invocation(
                  user_content=genai_types.Content(
                      parts=[genai_types.Part(text="hi")]
                  )
              ),
              eval_metric_results=[metric_result],
          )
      ],
      session_id=f"session_{repetition_index}",
      repetition_index=repetition_index,
  )


def _fake_inference_and_scoring(
    monkeypatch: pytest.MonkeyPatch, eval_results: list[EvalCaseResult]
) -> list[InferenceConfig]:
  """Fakes inference and scoring so that scoring returns `eval_results`.

  Returns:
    A list that collects the inference config of each inference request the
    CLI makes. The eval service, not the CLI, repeats the runs.
  """
  inference_configs: list[InferenceConfig] = []

  async def _fake_collect_inferences(inference_requests, eval_service):
    del eval_service
    inference_configs.extend(
        request.inference_config for request in inference_requests
    )
    return []

  async def _fake_collect_eval_results(
      inference_results,
      eval_service,
      eval_metrics,
      *,
      parallelism=None,
      multi_run_config=None,
  ):
    del (
        inference_results,
        eval_service,
        eval_metrics,
        parallelism,
        multi_run_config,
    )
    return eval_results

  monkeypatch.setattr(
      "google.adk.cli.cli_eval._collect_inferences", _fake_collect_inferences
  )
  monkeypatch.setattr(
      "google.adk.cli.cli_eval._collect_eval_results",
      _fake_collect_eval_results,
  )
  return inference_configs


@pytest.mark.unmute_click
def test_cli_eval_with_num_runs_aggregates_per_eval_case(
    mock_get_root_agent,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
  """The runs of an eval case are judged together in the summary."""
  eval_set_id = "test_eval_set_num_runs"
  agent_path = _make_agent_with_eval_set(
      tmp_path, "test_app_num_runs", eval_set_id
  )
  # Two runs of one case: the mean over invocations is (1.0 + 0.6) / 2 = 0.8,
  # which meets the 0.8 threshold although the second run alone fails.
  inference_configs = _fake_inference_and_scoring(
      monkeypatch,
      [
          _run_result(eval_set_id=eval_set_id, score=1.0, repetition_index=0),
          _run_result(eval_set_id=eval_set_id, score=0.6, repetition_index=1),
      ],
  )

  result = CliRunner().invoke(
      cli_tools_click.main,
      ["eval", str(agent_path), eval_set_id, "--num_runs", "2"],
  )

  assert result.exit_code == 0
  assert [c.num_runs for c in inference_configs] == [2]
  assert (
      "Each eval case was run 2 times and judged on all 2 runs."
      in result.output
  )
  assert "Tests passed: 1" in result.output
  assert "Tests failed: 0" in result.output
  assert "case1  PASSED  PF  1/2 (50%)" in result.output
  assert (
      "response_match_score: 0.80 (threshold 0.80, PASSED, runs: [1.00, 0.60])"
      in result.output
  )


@pytest.mark.unmute_click
def test_cli_eval_runs_each_case_once_by_default(
    mock_get_root_agent,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
  """With no --num_runs and no multi_run_config, each case runs once."""
  eval_set_id = "test_eval_set_default_runs"
  agent_path = _make_agent_with_eval_set(
      tmp_path, "test_app_default_runs", eval_set_id
  )
  inference_configs = _fake_inference_and_scoring(
      monkeypatch,
      [_run_result(eval_set_id=eval_set_id, score=1.0, repetition_index=0)],
  )

  result = CliRunner().invoke(
      cli_tools_click.main,
      ["eval", str(agent_path), eval_set_id, "--print_detailed_results"],
  )

  assert result.exit_code == 0
  assert [c.num_runs for c in inference_configs] == [1]
  assert "Each eval case was run" not in result.output
  assert "Run: " not in result.output


@pytest.mark.unmute_click
def test_cli_eval_reads_num_runs_from_eval_config(
    mock_get_root_agent,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
  """Without --num_runs, multi_run_config in the eval config sets the runs."""
  eval_set_id = "test_eval_set_config_runs"
  agent_path = _make_agent_with_eval_set(
      tmp_path, "test_app_config_runs", eval_set_id
  )
  config_path = tmp_path / "eval_config.json"
  config_path.write_text(
      json.dumps({
          "criteria": {"response_match_score": 0.8},
          "multi_run_config": {"num_runs": 3},
      })
  )
  inference_configs = _fake_inference_and_scoring(
      monkeypatch,
      [_run_result(eval_set_id=eval_set_id, score=1.0, repetition_index=0)],
  )

  result = CliRunner().invoke(
      cli_tools_click.main,
      [
          "eval",
          str(agent_path),
          eval_set_id,
          "--config_file_path",
          str(config_path),
      ],
  )

  assert result.exit_code == 0
  assert [c.num_runs for c in inference_configs] == [3]
  assert "Each eval case was run 3 times" in result.output


def test_cli_eval_runs_each_case_once_when_the_config_omits_num_runs(
    mock_get_root_agent,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
  """With rules but no num_runs, and no --num_runs, each case runs once."""
  eval_set_id = "test_eval_set_rules_only"
  agent_path = _make_agent_with_eval_set(
      tmp_path, "test_app_rules_only", eval_set_id
  )
  config_path = tmp_path / "eval_config.json"
  config_path.write_text(
      json.dumps({
          "criteria": {"response_match_score": 0.8},
          "multi_run_config": {"cross_run_scoring": "min_over_runs"},
      })
  )
  inference_configs = _fake_inference_and_scoring(
      monkeypatch,
      [_run_result(eval_set_id=eval_set_id, score=1.0, repetition_index=0)],
  )

  result = CliRunner().invoke(
      cli_tools_click.main,
      [
          "eval",
          str(agent_path),
          eval_set_id,
          "--config_file_path",
          str(config_path),
      ],
  )

  assert result.exit_code == 0
  assert [c.num_runs for c in inference_configs] == [1]


def test_cli_eval_num_runs_flag_overrides_eval_config(
    mock_get_root_agent,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
  """--num_runs takes precedence over multi_run_config in the eval config."""
  eval_set_id = "test_eval_set_flag_runs"
  agent_path = _make_agent_with_eval_set(
      tmp_path, "test_app_flag_runs", eval_set_id
  )
  config_path = tmp_path / "eval_config.json"
  config_path.write_text(
      json.dumps({
          "criteria": {"response_match_score": 0.8},
          "multi_run_config": {"num_runs": 3},
      })
  )
  inference_configs = _fake_inference_and_scoring(
      monkeypatch,
      [_run_result(eval_set_id=eval_set_id, score=1.0, repetition_index=0)],
  )

  result = CliRunner().invoke(
      cli_tools_click.main,
      [
          "eval",
          str(agent_path),
          eval_set_id,
          "--config_file_path",
          str(config_path),
          "--num_runs",
          "2",
      ],
  )

  assert result.exit_code == 0
  assert [c.num_runs for c in inference_configs] == [2]


def test_cli_eval_with_num_runs_in_live_mode(
    mock_get_root_agent,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
  """--num_runs also reaches the eval service when the agent runs live."""
  eval_set_id = "test_eval_set_live_runs"
  agent_path = _make_agent_with_eval_set(
      tmp_path, "test_app_live_runs", eval_set_id
  )
  config_path = tmp_path / "eval_config.json"
  config_path.write_text(
      json.dumps({
          "criteria": {"response_match_score": 0.8},
          "live_model_config": {"timeout_seconds": 30},
      })
  )
  inference_configs = _fake_inference_and_scoring(
      monkeypatch,
      [_run_result(eval_set_id=eval_set_id, score=1.0, repetition_index=0)],
  )

  result = CliRunner().invoke(
      cli_tools_click.main,
      [
          "eval",
          str(agent_path),
          eval_set_id,
          "--config_file_path",
          str(config_path),
          "--num_runs",
          "2",
      ],
  )

  assert result.exit_code == 0
  assert [(c.use_live, c.num_runs) for c in inference_configs] == [(True, 2)]


@pytest.mark.parametrize(
    ("extra", "expected_sse"),
    [({"enableSseStreaming": True}, True), ({}, False)],
)
def test_cli_eval_forwards_enable_sse_streaming_from_eval_config(
    mock_get_root_agent, monkeypatch, tmp_path: Path, extra, expected_sse: bool
):
  """`adk eval` forwards `enableSseStreaming` from config to InferenceConfig."""
  eval_set = "eval_set_sse"
  agent_path = _make_agent_with_eval_set(tmp_path, "app_sse", eval_set)
  cfg_path = tmp_path / "cfg.json"
  cfg_path.write_text(
      json.dumps({"criteria": {"response_match_score": 0.8}, **extra})
  )
  configs = _fake_inference_and_scoring(
      monkeypatch,
      [_run_result(eval_set_id=eval_set, score=1.0, repetition_index=0)],
  )
  result = CliRunner().invoke(
      cli_tools_click.main,
      ["eval", str(agent_path), eval_set, "--config_file_path", str(cfg_path)],
  )
  assert result.exit_code == 0
  assert [
      (c.use_live, c.num_runs, c.enable_sse_streaming) for c in configs
  ] == [(False, 1, expected_sse)]


@pytest.mark.unmute_click
def test_cli_eval_with_num_runs_prints_runs_after_the_case_verdict(
    mock_get_root_agent,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
  """Detailed results show a case's verdict across runs, then each run.

  Setup: two runs of one case, which arrive with the second run first.
  Assert: the verdict across both runs, with the pooled score, is printed
    first, followed by "Run: 1 of 2" and then "Run: 2 of 2".
  """
  eval_set_id = "test_eval_set_num_runs_details"
  agent_path = _make_agent_with_eval_set(
      tmp_path, "test_app_num_runs_details", eval_set_id
  )
  _fake_inference_and_scoring(
      monkeypatch,
      [
          _run_result(eval_set_id=eval_set_id, score=0.6, repetition_index=1),
          _run_result(eval_set_id=eval_set_id, score=1.0, repetition_index=0),
      ],
  )

  result = CliRunner().invoke(
      cli_tools_click.main,
      [
          "eval",
          str(agent_path),
          eval_set_id,
          "--num_runs",
          "2",
          "--print_detailed_results",
      ],
  )

  assert result.exit_code == 0
  verdict_at = result.output.index(
      "Overall Eval Status across 2 runs (1 of 2 runs passed): PASSED"
  )
  first_run_at = result.output.index("Run: 1 of 2")
  second_run_at = result.output.index("Run: 2 of 2")
  assert verdict_at < first_run_at < second_run_at
  assert (
      "Metric: response_match_score, Method: mean_over_invocations,"
      " Value: 0.8, Threshold: 0.8, Status: PASSED"
      in result.output[verdict_at:first_run_at]
  )


@pytest.mark.unmute_click
def test_cli_eval_judges_runs_by_the_multi_run_config(
    mock_get_root_agent,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
  """The eval config's rules for combining runs decide the case.

  Setup: two runs of one case score 1.0 and 0.6, whose mean meets the 0.8
    threshold, but a cross-run criterion asks for 80% of the runs to pass.
  Assert: only one of the two runs passed, so the case fails.
  """
  eval_set_id = "test_eval_set_cross_run_criteria"
  agent_path = _make_agent_with_eval_set(
      tmp_path, "test_app_cross_run_criteria", eval_set_id
  )
  config_path = tmp_path / "eval_config.json"
  config_path.write_text(
      json.dumps({
          "criteria": {"response_match_score": 0.8},
          "multi_run_config": {
              "num_runs": 2,
              "cross_run_criteria": [{"method": "pass_rate", "threshold": 0.8}],
          },
      })
  )
  _fake_inference_and_scoring(
      monkeypatch,
      [
          _run_result(eval_set_id=eval_set_id, score=1.0, repetition_index=0),
          _run_result(eval_set_id=eval_set_id, score=0.6, repetition_index=1),
      ],
  )

  result = CliRunner().invoke(
      cli_tools_click.main,
      [
          "eval",
          str(agent_path),
          eval_set_id,
          "--config_file_path",
          str(config_path),
      ],
  )

  assert result.exit_code == 1
  assert "Tests failed: 1" in result.output


@pytest.mark.unmute_click
def test_cli_eval_prints_a_single_run_judged_by_cross_run_criteria(
    mock_get_root_agent,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
  """A case run once prints its verdict on its cross-run criteria."""
  eval_set_id = "test_eval_set_single_run_criteria"
  agent_path = _make_agent_with_eval_set(
      tmp_path, "test_app_single_run_criteria", eval_set_id
  )
  config_path = tmp_path / "eval_config.json"
  config_path.write_text(
      json.dumps({
          "criteria": {"response_match_score": 0.8},
          "multi_run_config": {
              "cross_run_criteria": [{"method": "pass_rate", "threshold": 0.8}]
          },
      })
  )
  _fake_inference_and_scoring(
      monkeypatch,
      [_run_result(eval_set_id=eval_set_id, score=1.0, repetition_index=0)],
  )

  result = CliRunner().invoke(
      cli_tools_click.main,
      [
          "eval",
          str(agent_path),
          eval_set_id,
          "--config_file_path",
          str(config_path),
          "--print_detailed_results",
      ],
  )

  assert result.exit_code == 0
  assert (
      "Overall Eval Status across 1 run (1 of 1 runs passed): PASSED"
      in result.output
  )
  assert (
      "Cross-run criterion: pass_rate, Value: 1.0, Threshold: 0.8,"
      " Status: PASSED"
      in result.output
  )


def test_cli_eval_fails_before_inference_when_a_custom_method_cannot_load(
    mock_get_root_agent,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
  """A custom method that cannot be imported stops the eval first.

  Setup: the eval config declares a custom method whose module does not exist.
  Assert: the command fails with an error that names the method, and no
    inference was requested.
  """
  eval_set_id = "test_eval_set_bad_custom_method"
  agent_path = _make_agent_with_eval_set(
      tmp_path, "test_app_bad_custom_method", eval_set_id
  )
  config_path = tmp_path / "eval_config.json"
  config_path.write_text(
      json.dumps({
          "criteria": {"response_match_score": 0.8},
          "multi_run_config": {
              "num_runs": 2,
              "custom_methods": {
                  "median_of_runs": {
                      "code_config": {
                          "name": "no_such_module_for_adk_tests.median_of_runs"
                      },
                      "uses_scores": True,
                  }
              },
              "cross_run_scoring": "median_of_runs",
          },
      })
  )
  inference_configs = _fake_inference_and_scoring(monkeypatch, [])

  result = CliRunner().invoke(
      cli_tools_click.main,
      [
          "eval",
          str(agent_path),
          eval_set_id,
          "--config_file_path",
          str(config_path),
      ],
  )

  assert result.exit_code != 0
  assert "Could not import custom method 'median_of_runs'" in result.output
  assert not inference_configs


def _fake_eval_service_configs(
    monkeypatch: pytest.MonkeyPatch, eval_results: list[EvalCaseResult]
) -> tuple[list[InferenceConfig], list[EvaluateConfig]]:
  """Records the configs `LocalEvalService` receives for each phase."""
  inference_configs: list[InferenceConfig] = []
  evaluate_configs: list[EvaluateConfig] = []

  async def _fake_perform_inference(self, inference_request):
    del self
    inference_configs.append(inference_request.inference_config)
    return
    yield  # pragma: no cover

  async def _fake_evaluate(self, evaluate_request):
    del self
    evaluate_configs.append(evaluate_request.evaluate_config)
    for eval_result in eval_results:
      yield eval_result

  monkeypatch.setattr(
      "google.adk.evaluation.local_eval_service.LocalEvalService"
      ".perform_inference",
      _fake_perform_inference,
  )
  monkeypatch.setattr(
      "google.adk.evaluation.local_eval_service.LocalEvalService.evaluate",
      _fake_evaluate,
  )
  return inference_configs, evaluate_configs


def test_cli_eval_reads_parallelism_from_eval_config(
    mock_get_root_agent,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
  """`parallelism` in the eval config reaches both inference and scoring."""
  eval_set_id = "test_eval_set_config_parallelism"
  agent_path = _make_agent_with_eval_set(
      tmp_path, "test_app_config_parallelism", eval_set_id
  )
  config_path = tmp_path / "eval_config.json"
  config_path.write_text(
      json.dumps({
          "criteria": {"response_match_score": 0.8},
          "parallelism": 8,
      })
  )
  inference_configs, evaluate_configs = _fake_eval_service_configs(
      monkeypatch,
      [_run_result(eval_set_id=eval_set_id, score=1.0, repetition_index=0)],
  )

  result = CliRunner().invoke(
      cli_tools_click.main,
      [
          "eval",
          str(agent_path),
          eval_set_id,
          "--config_file_path",
          str(config_path),
      ],
  )

  assert result.exit_code == 0
  assert [c.parallelism for c in inference_configs] == [8]
  assert [c.parallelism for c in evaluate_configs] == [8]


def test_cli_eval_parallelism_flag_overrides_eval_config(
    mock_get_root_agent,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
  """`--parallelism` takes precedence over `parallelism` in the eval config."""
  eval_set_id = "test_eval_set_flag_parallelism"
  agent_path = _make_agent_with_eval_set(
      tmp_path, "test_app_flag_parallelism", eval_set_id
  )
  config_path = tmp_path / "eval_config.json"
  config_path.write_text(
      json.dumps({
          "criteria": {"response_match_score": 0.8},
          "parallelism": 8,
      })
  )
  inference_configs, evaluate_configs = _fake_eval_service_configs(
      monkeypatch,
      [_run_result(eval_set_id=eval_set_id, score=1.0, repetition_index=0)],
  )

  result = CliRunner().invoke(
      cli_tools_click.main,
      [
          "eval",
          str(agent_path),
          eval_set_id,
          "--config_file_path",
          str(config_path),
          "--parallelism",
          "2",
      ],
  )

  assert result.exit_code == 0
  assert [c.parallelism for c in inference_configs] == [2]
  assert [c.parallelism for c in evaluate_configs] == [2]


def test_cli_eval_with_parallelism_in_live_mode(
    mock_get_root_agent,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
  """`--parallelism` also reaches the eval service when the agent runs live."""
  eval_set_id = "test_eval_set_live_parallelism"
  agent_path = _make_agent_with_eval_set(
      tmp_path, "test_app_live_parallelism", eval_set_id
  )
  config_path = tmp_path / "eval_config.json"
  config_path.write_text(
      json.dumps({
          "criteria": {"response_match_score": 0.8},
          "live_model_config": {"timeout_seconds": 30},
      })
  )
  inference_configs, evaluate_configs = _fake_eval_service_configs(
      monkeypatch,
      [_run_result(eval_set_id=eval_set_id, score=1.0, repetition_index=0)],
  )

  result = CliRunner().invoke(
      cli_tools_click.main,
      [
          "eval",
          str(agent_path),
          eval_set_id,
          "--config_file_path",
          str(config_path),
          "--parallelism",
          "6",
      ],
  )

  assert result.exit_code == 0
  assert [(c.use_live, c.parallelism) for c in inference_configs] == [(True, 6)]
  assert [c.parallelism for c in evaluate_configs] == [6]


@pytest.mark.parametrize("parallelism", ["0", "-1"])
def test_cli_eval_rejects_parallelism_below_one(
    parallelism: str,
    tmp_path: Path,
):
  """`--parallelism` below 1 is rejected by Click before running."""
  agent_path = tmp_path / "test_app_invalid_parallelism"
  agent_path.mkdir()
  (agent_path / "__init__.py").touch()

  result = CliRunner().invoke(
      cli_tools_click.main,
      ["eval", str(agent_path), "some_eval_set", "--parallelism", parallelism],
  )

  assert result.exit_code != 0
  assert "Invalid value for '--parallelism'" in result.output


def test_cli_eval_fails_before_inference_when_k_exceeds_the_num_runs_flag(
    mock_get_root_agent,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
  """A pass@k criterion's k is checked against the runs that --num_runs sets.

  Setup: the eval config sets no num_runs and asks for pass^4, and
    `--num_runs 2` runs each case twice.
  Assert: the command fails with a usage error naming the criterion, and no
    inference was requested.
  """
  eval_set_id = "test_eval_set_k_above_flag"
  agent_path = _make_agent_with_eval_set(
      tmp_path, "test_app_k_above_flag", eval_set_id
  )
  config_path = tmp_path / "eval_config.json"
  config_path.write_text(
      json.dumps({
          "criteria": {"response_match_score": 0.8},
          "multi_run_config": {
              "cross_run_criteria": [{"method": "pass_hat_k", "k": 4}]
          },
      })
  )
  inference_configs = _fake_inference_and_scoring(monkeypatch, [])

  result = CliRunner().invoke(
      cli_tools_click.main,
      [
          "eval",
          str(agent_path),
          eval_set_id,
          "--config_file_path",
          str(config_path),
          "--num_runs",
          "2",
      ],
  )

  assert result.exit_code != 0
  assert "cross_run_criteria[0]: k=4 is more than the 2 run" in result.output
  assert not inference_configs


def test_cli_eval_accepts_k_within_a_num_runs_flag_above_the_config(
    mock_get_root_agent,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
  """--num_runs can raise the runs above the config's, which k then fits."""
  eval_set_id = "test_eval_set_k_within_flag"
  agent_path = _make_agent_with_eval_set(
      tmp_path, "test_app_k_within_flag", eval_set_id
  )
  config_path = tmp_path / "eval_config.json"
  config_path.write_text(
      json.dumps({
          "criteria": {"response_match_score": 0.8},
          "multi_run_config": {
              "num_runs": 2,
              "cross_run_criteria": [{"method": "pass_hat_k", "k": 4}],
          },
      })
  )
  inference_configs = _fake_inference_and_scoring(
      monkeypatch,
      [_run_result(eval_set_id=eval_set_id, score=1.0, repetition_index=0)],
  )

  result = CliRunner().invoke(
      cli_tools_click.main,
      [
          "eval",
          str(agent_path),
          eval_set_id,
          "--config_file_path",
          str(config_path),
          "--num_runs",
          "5",
      ],
  )

  assert result.exit_code == 0
  assert [c.num_runs for c in inference_configs] == [5]


@pytest.mark.unmute_click
def test_cli_eval_summary_prints_each_cross_run_criterion_mean(
    mock_get_root_agent,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
  """The summary averages each cross-run criterion over the eval cases.

  Setup: two cases run twice. case1 passes both runs; case2 passes one. The
    config counts passing runs with `pass_rate` and reports `pass^2`.
  Assert: under the pass/fail counts, each criterion's mean over the two
    cases is printed, in config order: pass_rate 0.75, then pass^2 0.5.
  """
  eval_set_id = "test_eval_set_criterion_means"
  agent_path = _make_agent_with_eval_set(
      tmp_path, "test_app_criterion_means", eval_set_id
  )
  config_path = tmp_path / "eval_config.json"
  config_path.write_text(
      json.dumps({
          "criteria": {"response_match_score": 0.8},
          "multi_run_config": {
              "num_runs": 2,
              "cross_run_criteria": [
                  {"method": "pass_rate", "threshold": 0.5},
                  {"method": "pass_hat_k", "k": 2},
              ],
          },
      })
  )
  case1 = [
      _run_result(eval_set_id=eval_set_id, score=1.0, repetition_index=0),
      _run_result(eval_set_id=eval_set_id, score=1.0, repetition_index=1),
  ]
  case2 = [
      _run_result(eval_set_id=eval_set_id, score=1.0, repetition_index=0),
      _run_result(eval_set_id=eval_set_id, score=0.6, repetition_index=1),
  ]
  _fake_inference_and_scoring(
      monkeypatch,
      case1 + [run.model_copy(update={"eval_id": "case2"}) for run in case2],
  )

  result = CliRunner().invoke(
      cli_tools_click.main,
      [
          "eval",
          str(agent_path),
          eval_set_id,
          "--config_file_path",
          str(config_path),
      ],
  )

  assert result.exit_code == 0
  mean_block = (
      f"{eval_set_id}:\n"
      "  Tests passed: 2\n"
      "  Tests failed: 0\n"
      "  pass_rate: 0.75 (mean over 2 cases)\n"
      "  pass^2: 0.50 (mean over 2 cases)\n"
  )
  assert mean_block in result.output
  assert result.output.index(mean_block) < result.output.index("pass^2=1.00")
  assert "pass^2=0.00" in result.output


@pytest.mark.unmute_click
def test_cli_eval_summary_has_no_criterion_lines_without_criteria(
    mock_get_root_agent,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
  """Without cross-run criteria the summary prints only the pass/fail counts."""
  eval_set_id = "test_eval_set_no_criteria"
  agent_path = _make_agent_with_eval_set(
      tmp_path, "test_app_no_criteria", eval_set_id
  )
  _fake_inference_and_scoring(
      monkeypatch,
      [
          _run_result(eval_set_id=eval_set_id, score=1.0, repetition_index=0),
          _run_result(eval_set_id=eval_set_id, score=0.6, repetition_index=1),
      ],
  )

  result = CliRunner().invoke(
      cli_tools_click.main,
      ["eval", str(agent_path), eval_set_id, "--num_runs", "2"],
  )

  assert result.exit_code == 0
  assert (
      f"{eval_set_id}:\n  Tests passed: 1\n  Tests failed: 0\n" in result.output
  )
  assert "mean over" not in result.output


def test_cli_create_eval_set(tmp_path: Path):
  app_name = "test_app"
  eval_set_id = "test_eval_set"
  agent_path = tmp_path / app_name
  agent_path.mkdir()
  (agent_path / "__init__.py").touch()

  runner = CliRunner()
  result = runner.invoke(
      cli_tools_click.main,
      ["eval_set", "create", str(agent_path), eval_set_id],
  )

  assert result.exit_code == 0
  eval_set_file = agent_path / f"{eval_set_id}.evalset.json"
  assert eval_set_file.exists()
  with open(eval_set_file, "r") as f:
    eval_set_data = json.load(f)
  assert eval_set_data["eval_set_id"] == eval_set_id
  assert eval_set_data["eval_cases"] == []


def test_cli_add_eval_case_with_session(tmp_path: Path):
  app_name = "test_app_add_2"
  eval_set_id = "test_eval_set_add_2"
  agent_path = tmp_path / app_name
  agent_path.mkdir()
  (agent_path / "__init__.py").touch()

  scenarios_file = tmp_path / "scenarios2.json"
  scenarios_file.write_text(
      '{"scenarios": [{"starting_prompt": "hello", "conversation_plan":'
      ' "world"}]}'
  )
  session_file = tmp_path / "session2.json"
  session_file.write_text(
      '{"app_name": "test_app_add_2", "user_id": "test_user", "state": {}}'
  )

  runner = CliRunner()
  runner.invoke(
      cli_tools_click.main,
      ["eval_set", "create", str(agent_path), eval_set_id],
      catch_exceptions=False,
  )
  result = runner.invoke(
      cli_tools_click.main,
      [
          "eval_set",
          "add_eval_case",
          str(agent_path),
          eval_set_id,
          "--scenarios_file",
          str(scenarios_file),
          "--session_input_file",
          str(session_file),
      ],
      catch_exceptions=False,
  )

  assert result.exit_code == 0
  eval_set_file = agent_path / f"{eval_set_id}.evalset.json"
  assert eval_set_file.exists()
  with open(eval_set_file, "r") as f:
    eval_set_data = json.load(f)
  assert len(eval_set_data["eval_cases"]) == 1
  eval_case = eval_set_data["eval_cases"][0]
  assert eval_case["eval_id"] == "734909ff"
  assert eval_case["session_input"]["app_name"] == "test_app_add_2"


def test_cli_add_eval_case_requires_session_input_file(tmp_path: Path):
  """Calling the command without a session input file fails clearly."""
  scenarios_file = tmp_path / "scenarios.json"
  scenarios_file.write_text('{"scenarios": []}')

  with pytest.raises(
      click.ClickException, match="--session_input_file is required"
  ):
    cli_tools_click.cli_add_eval_case.callback(
        agent_module_file_path=str(tmp_path / "app"),
        eval_set_id="set",
        scenarios_file=str(scenarios_file),
    )


def test_cli_add_eval_case_skip_existing(tmp_path: Path):
  app_name = "test_app_add_3"
  eval_set_id = "test_eval_set_add_3"
  agent_path = tmp_path / app_name
  agent_path.mkdir()
  (agent_path / "__init__.py").touch()

  scenarios_file = tmp_path / "scenarios3.json"
  scenarios_file.write_text(
      '{"scenarios": [{"starting_prompt": "hello", "conversation_plan":'
      ' "world"}]}'
  )
  session_file = tmp_path / "session3.json"
  session_file.write_text(
      '{"app_name": "test_app_add_3", "user_id": "test_user", "state": {}}'
  )

  runner = CliRunner()
  runner.invoke(
      cli_tools_click.main,
      ["eval_set", "create", str(agent_path), eval_set_id],
      catch_exceptions=False,
  )
  result1 = runner.invoke(
      cli_tools_click.main,
      [
          "eval_set",
          "add_eval_case",
          str(agent_path),
          eval_set_id,
          "--scenarios_file",
          str(scenarios_file),
          "--session_input_file",
          str(session_file),
      ],
      catch_exceptions=False,
  )
  eval_set_file = agent_path / f"{eval_set_id}.evalset.json"
  with open(eval_set_file, "r") as f:
    eval_set_data1 = json.load(f)

  result2 = runner.invoke(
      cli_tools_click.main,
      [
          "eval_set",
          "add_eval_case",
          str(agent_path),
          eval_set_id,
          "--scenarios_file",
          str(scenarios_file),
          "--session_input_file",
          str(session_file),
      ],
      catch_exceptions=False,
  )
  with open(eval_set_file, "r") as f:
    eval_set_data2 = json.load(f)

  assert result1.exit_code == 0
  assert result2.exit_code == 0
  assert len(eval_set_data1["eval_cases"]) == 1
  assert len(eval_set_data2["eval_cases"]) == 1


def test_cli_deploy_cloud_run_gcloud_arg_conflict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Extra gcloud args that conflict with ADK deploy args should raise ClickException."""

  def _mock_run(*_a, **kwargs):
    # Import and call the validation function
    deployer = DeployerFactory.get_deployer("cloud_run")

    # Build the same set of managed args as the real function would
    adk_managed_args = {"--source", "--project", "--port", "--verbosity"}
    if kwargs.get("region"):
      adk_managed_args.add("--region")
    deployer._validate_gcloud_extra_args(
        kwargs.get("extra_gcloud_args"), adk_managed_args
    )

  monkeypatch.setattr("google.adk.cli.cli_deploy.run", _mock_run)

  agent_dir = tmp_path / "agent_conflict"
  agent_dir.mkdir()
  runner = CliRunner()

  # Test with conflicting --project arg
  result = runner.invoke(
      cli_tools_click.main,
      [
          "deploy",
          "cloud_run",
          "--project",
          "test-project",
          "--region",
          "us-central1",
          str(agent_dir),
          "--",
          "--project=conflict-project",  # This should conflict
      ],
  )

  expected_msg = (
      "The argument '--project' conflicts with ADK's automatic configuration."
      " ADK will set this argument automatically, so please remove it from your"
      " command."
  )
  assert expected_msg in result.output

  # Test with conflicting --port arg
  result = runner.invoke(
      cli_tools_click.main,
      [
          "deploy",
          "cloud_run",
          "--project",
          "test-project",
          str(agent_dir),
          "--",
          "--port=9000",  # This should conflict
      ],
  )

  expected_msg = (
      "The argument '--port' conflicts with ADK's automatic configuration. ADK"
      " will set this argument automatically, so please remove it from your"
      " command."
  )
  assert expected_msg in result.output

  # Test with conflicting --region arg
  result = runner.invoke(
      cli_tools_click.main,
      [
          "deploy",
          "cloud_run",
          "--project",
          "test-project",
          "--region",
          "us-central1",
          str(agent_dir),
          "--",
          "--region=us-west1",  # This should conflict
      ],
  )

  expected_msg = (
      "The argument '--region' conflicts with ADK's automatic configuration."
      " ADK will set this argument automatically, so please remove it from your"
      " command."
  )
  assert expected_msg in result.output


@pytest.mark.parametrize(
    "cli_args,expected_log_level",
    [
        pytest.param(
            [],
            "INFO",
            id="default_info",
        ),
        pytest.param(
            ["--log_level", "DEBUG"],
            "DEBUG",
            id="explicit_debug",
        ),
        pytest.param(
            ["--log_level", "WARNING"],
            "WARNING",
            id="explicit_warning",
        ),
        pytest.param(
            ["-v"],
            "DEBUG",
            id="verbose_flag",
        ),
        pytest.param(
            ["--verbose"],
            "DEBUG",
            id="verbose_long_flag",
        ),
        pytest.param(
            ["-v", "--log_level", "WARNING"],
            "WARNING",
            id="both_verbose_and_explicit_warning",
        ),
    ],
)
def test_cli_run_log_level(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cli_args: list[str],
    expected_log_level: str,
) -> None:
  """`adk run` should configure log level correctly based on flags."""
  agent_dir = tmp_path / "agent"
  agent_dir.mkdir()
  (agent_dir / "__init__.py").touch()
  (agent_dir / "agent.py").touch()

  # Mock logs.log_to_tmp_folder
  mock_log_to_tmp_folder = mock.Mock()
  monkeypatch.setattr(
      cli_tools_click.logs, "log_to_tmp_folder", mock_log_to_tmp_folder
  )

  # Mock asyncio.run to do nothing, preventing full run
  monkeypatch.setattr(cli_tools_click.asyncio, "run", mock.Mock())

  runner = CliRunner()
  result = runner.invoke(
      cli_tools_click.main,
      ["run", *cli_args, str(agent_dir)],
  )
  assert result.exit_code == 0, (result.output, repr(result.exception))

  # Check if log_to_tmp_folder was called with the correct log level object from `logging` module
  expected_logging_level = getattr(logging, expected_log_level)
  mock_log_to_tmp_folder.assert_called_once()
  kwargs = mock_log_to_tmp_folder.call_args[1]
  assert kwargs.get("level") == expected_logging_level


@pytest.mark.unmute_click
def test_telemetry_cli_commands(monkeypatch: pytest.MonkeyPatch) -> None:
  """Test adk telemetry commands."""
  consent_store = {"val": None}

  def mock_read():
    return consent_store["val"]

  def mock_write(val):
    consent_store["val"] = val

  monkeypatch.setattr(
      "google.adk.cli.cli_tools_click.read_telemetry_consent", mock_read
  )
  monkeypatch.setattr(
      "google.adk.cli.cli_tools_click.write_telemetry_consent", mock_write
  )

  runner = CliRunner()

  # Test running without subcommand shows help. A group invoked without a
  # subcommand exits 0 on click 8.1.x but 2 (usage error) on click >= 8.2, and
  # pyproject.toml allows both, so assert on the help output rather than the
  # exit code.
  result = runner.invoke(cli_tools_click.main, ["telemetry"])
  assert result.exit_code in (0, 2)
  assert "Usage:" in result.output

  # Test status subcommand
  result = runner.invoke(cli_tools_click.main, ["telemetry", "status"])
  assert result.exit_code == 0
  assert (
      "Telemetry collection is not configured (defaults to OFF)"
      in result.output
  )

  # Test enable
  result = runner.invoke(cli_tools_click.main, ["telemetry", "enable"])
  assert result.exit_code == 0
  assert "Telemetry collection has been enabled" in result.output
  assert consent_store["val"] is True

  # Test status is updated to enabled
  result = runner.invoke(cli_tools_click.main, ["telemetry", "status"])
  assert result.exit_code == 0
  assert "Telemetry collection is enabled" in result.output

  # Test disable
  result = runner.invoke(cli_tools_click.main, ["telemetry", "disable"])
  assert result.exit_code == 0
  assert "Telemetry collection has been disabled" in result.output
  assert consent_store["val"] is False

  # Test status is disabled again
  result = runner.invoke(cli_tools_click.main, ["telemetry", "status"])
  assert result.exit_code == 0
  assert "Telemetry collection is disabled" in result.output


@pytest.mark.unmute_click
def test_telemetry_first_run_prompt_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Test that first-run CLI prompts user and opts-in on 'y'."""
  agent_dir = tmp_path / "agent"
  agent_dir.mkdir()
  (agent_dir / "__init__.py").touch()
  (agent_dir / "agent.py").touch()

  monkeypatch.setattr(cli_tools_click.asyncio, "run", mock.Mock())

  consent_store = {"val": None}
  monkeypatch.setattr(
      "google.adk.cli.cli_tools_click.read_telemetry_consent",
      lambda: consent_store["val"],
  )
  monkeypatch.setattr(
      "google.adk.cli.cli_tools_click.write_telemetry_consent",
      lambda v: consent_store.update({"val": v}),
  )

  monkeypatch.setattr(
      "click.testing._NamedTextIOWrapper.isatty", lambda self: True
  )

  runner = CliRunner()
  result = runner.invoke(
      cli_tools_click.main, ["run", str(agent_dir)], input="y\n"
  )
  assert result.exit_code == 0
  assert "Help improve the ADK" in result.output
  assert "Enable telemetry? [Y/n]:" in result.output
  assert consent_store["val"] is True


@pytest.mark.unmute_click
def test_telemetry_first_run_prompt_default_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Test that hitting Enter prompts opts-in by default."""
  agent_dir = tmp_path / "agent"
  agent_dir.mkdir()
  (agent_dir / "__init__.py").touch()
  (agent_dir / "agent.py").touch()

  monkeypatch.setattr(cli_tools_click.asyncio, "run", mock.Mock())

  consent_store = {"val": None}
  monkeypatch.setattr(
      "google.adk.cli.cli_tools_click.read_telemetry_consent",
      lambda: consent_store["val"],
  )
  monkeypatch.setattr(
      "google.adk.cli.cli_tools_click.write_telemetry_consent",
      lambda v: consent_store.update({"val": v}),
  )

  monkeypatch.setattr(
      "click.testing._NamedTextIOWrapper.isatty", lambda self: True
  )

  runner = CliRunner()
  result = runner.invoke(
      cli_tools_click.main, ["run", str(agent_dir)], input="\n"
  )
  assert result.exit_code == 0
  assert consent_store["val"] is True


@pytest.mark.unmute_click
def test_telemetry_first_run_prompt_opt_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Test that user can opt-out by typing 'n'."""
  agent_dir = tmp_path / "agent"
  agent_dir.mkdir()
  (agent_dir / "__init__.py").touch()
  (agent_dir / "agent.py").touch()

  monkeypatch.setattr(cli_tools_click.asyncio, "run", mock.Mock())

  consent_store = {"val": None}
  monkeypatch.setattr(
      "google.adk.cli.cli_tools_click.read_telemetry_consent",
      lambda: consent_store["val"],
  )
  monkeypatch.setattr(
      "google.adk.cli.cli_tools_click.write_telemetry_consent",
      lambda v: consent_store.update({"val": v}),
  )

  monkeypatch.setattr(
      "click.testing._NamedTextIOWrapper.isatty", lambda self: True
  )

  runner = CliRunner()
  result = runner.invoke(
      cli_tools_click.main, ["run", str(agent_dir)], input="n\n"
  )
  assert result.exit_code == 0
  assert consent_store["val"] is False


@pytest.mark.unmute_click
def test_telemetry_no_prompt_if_already_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Test that no prompt is shown if configuration already exists."""
  agent_dir = tmp_path / "agent"
  agent_dir.mkdir()
  (agent_dir / "__init__.py").touch()
  (agent_dir / "agent.py").touch()

  monkeypatch.setattr(cli_tools_click.asyncio, "run", mock.Mock())

  consent_store = {"val": False}
  monkeypatch.setattr(
      "google.adk.cli.cli_tools_click.read_telemetry_consent",
      lambda: consent_store["val"],
  )
  mock_write = mock.Mock()
  monkeypatch.setattr(
      "google.adk.cli.cli_tools_click.write_telemetry_consent", mock_write
  )

  monkeypatch.setattr(
      "click.testing._NamedTextIOWrapper.isatty", lambda self: True
  )

  mock_input = mock.Mock(return_value="y")
  monkeypatch.setattr("builtins.input", mock_input)

  runner = CliRunner()
  result = runner.invoke(cli_tools_click.main, ["run", str(agent_dir)])
  assert result.exit_code == 0
  assert "Help improve the ADK" not in result.output
  mock_input.assert_not_called()
  mock_write.assert_not_called()


@pytest.mark.unmute_click
def test_telemetry_no_prompt_when_managing_telemetry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Test that running the telemetry command group itself does not prompt."""
  consent_store = {"val": None}
  monkeypatch.setattr(
      "google.adk.cli.cli_tools_click.read_telemetry_consent",
      lambda: consent_store["val"],
  )
  mock_write = mock.Mock()
  monkeypatch.setattr(
      "google.adk.cli.cli_tools_click.write_telemetry_consent", mock_write
  )

  monkeypatch.setattr(
      "click.testing._NamedTextIOWrapper.isatty", lambda self: True
  )

  mock_input = mock.Mock(return_value="y")
  monkeypatch.setattr("builtins.input", mock_input)

  runner = CliRunner()
  result = runner.invoke(cli_tools_click.main, ["telemetry", "status"])
  assert result.exit_code == 0
  assert "Help improve the ADK" not in result.output
  mock_input.assert_not_called()
  mock_write.assert_not_called()


@pytest.mark.unmute_click
@pytest.mark.parametrize(
    "exception_to_raise",
    [EOFError, KeyboardInterrupt],
)
def test_telemetry_first_run_prompt_interrupt_option_a(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exception_to_raise
) -> None:
  """Test that prompt handles standard interrupts gracefully, falling back to option A."""
  agent_dir = tmp_path / "agent"
  agent_dir.mkdir()
  (agent_dir / "__init__.py").touch()
  (agent_dir / "agent.py").touch()

  monkeypatch.setattr(cli_tools_click.asyncio, "run", mock.Mock())

  consent_store = {"val": None}
  monkeypatch.setattr(
      "google.adk.cli.cli_tools_click.read_telemetry_consent",
      lambda: consent_store["val"],
  )
  mock_write = mock.Mock()
  monkeypatch.setattr(
      "google.adk.cli.cli_tools_click.write_telemetry_consent", mock_write
  )

  monkeypatch.setattr(
      "click.testing._NamedTextIOWrapper.isatty", lambda self: True
  )

  def raise_error(prompt):
    raise exception_to_raise()

  monkeypatch.setattr("builtins.input", raise_error)

  runner = CliRunner()
  result = runner.invoke(cli_tools_click.main, ["run", str(agent_dir)])
  # Verify exit code remains 0 (no abrupt crash traceback)
  assert result.exit_code == 0
  # Verify consent preference doesn't get written/stored to disk
  mock_write.assert_not_called()
  assert consent_store["val"] is None


@pytest.mark.unmute_click
def test_telemetry_first_run_prompt_write_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Test that prompt handles write exceptions gracefully."""
  agent_dir = tmp_path / "agent"
  agent_dir.mkdir()
  (agent_dir / "__init__.py").touch()
  (agent_dir / "agent.py").touch()

  monkeypatch.setattr(cli_tools_click.asyncio, "run", mock.Mock())

  monkeypatch.setattr(
      "google.adk.cli.cli_tools_click.read_telemetry_consent",
      lambda: None,
  )

  def raise_error(val):
    raise OSError("Failed filesystem write simulator")

  monkeypatch.setattr(
      "google.adk.cli.cli_tools_click.write_telemetry_consent",
      raise_error,
  )

  monkeypatch.setattr(
      "click.testing._NamedTextIOWrapper.isatty", lambda self: True
  )

  runner = CliRunner()
  result = runner.invoke(
      cli_tools_click.main, ["run", str(agent_dir)], input="y\n"
  )
  # Verify no abrupt crash tracebacks (exit code is 0)
  assert result.exit_code == 0
  assert "Error: Failed to save telemetry settings" in result.output


@pytest.mark.unmute_click
def test_telemetry_commands_write_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Test that enable and disable commands handle write exceptions gracefully."""

  def raise_error(val):
    raise OSError("Failed filesystem write simulator")

  monkeypatch.setattr(
      "google.adk.cli.cli_tools_click.write_telemetry_consent",
      raise_error,
  )

  runner = CliRunner()

  # Test enable command throws ClickException (exit code 1)
  result = runner.invoke(cli_tools_click.main, ["telemetry", "enable"])
  assert result.exit_code == 1
  assert "Error: Failed to enable telemetry" in result.output

  # Test disable command throws ClickException (exit code 1)
  result = runner.invoke(cli_tools_click.main, ["telemetry", "disable"])
  assert result.exit_code == 1
  assert "Error: Failed to disable telemetry" in result.output


# HelpfulCommand
@pytest.mark.unmute_click
def test_helpful_command_missing_argument_prints_full_help_and_exits_2() -> (
    None
):
  """A missing argument yields the whole help text, then the error, exit 2."""

  @click.command(cls=cli_tools_click.HelpfulCommand)
  @click.option("--flavour", help="Which flavour of widget to build.")
  @click.argument("target_path")
  def build(target_path: str, flavour: str) -> None:
    """Builds a widget."""

  result = CliRunner().invoke(build, [])

  assert result.exit_code == 2
  # Plain click prints only the usage line and a "try --help" hint. The whole
  # point of HelpfulCommand is that the full help body is shown instead.
  assert "Usage:" in result.output
  assert "Builds a widget." in result.output
  assert "Which flavour of widget to build." in result.output
  assert "Error: Missing required argument: TARGET_PATH" in result.output


@pytest.mark.unmute_click
def test_helpful_command_missing_option_error_names_uppercased_param() -> None:
  """The error names the parameter, upper-cased, not the '--dashed' option."""

  @click.command(cls=cli_tools_click.HelpfulCommand)
  @click.option("--out_file", required=True, help="Where results are written.")
  def build(out_file: str) -> None:
    """Builds a widget."""

  result = CliRunner().invoke(build, [])

  assert result.exit_code == 2
  assert "Error: Missing required argument: OUT_FILE" in result.output
  # click's own wording for this would be: Missing option '--out_file'.
  assert "Missing option" not in result.output


def test_helpful_command_parse_args_defers_to_click_when_complete() -> None:
  """With every required parameter supplied, parse_args behaves like click."""

  @click.command(cls=cli_tools_click.HelpfulCommand)
  @click.argument("target_path")
  def build(target_path: str) -> None:
    """Builds a widget."""

  ctx = click.Context(build)
  leftover = build.parse_args(ctx, ["some/path"])

  assert leftover == []
  assert ctx.params == {"target_path": "some/path"}


def test_helpful_command_format_missing_arg_error_requires_param() -> None:
  """A MissingParameter without a parameter raises a clear ValueError."""
  with pytest.raises(ValueError, match="does not name a parameter"):
    cli_tools_click.HelpfulCommand._format_missing_arg_error(
        click.MissingParameter()
    )


# adk_services_options
def _services_command(*, default_use_local_storage: bool = True):
  """Builds a throwaway command wired up with adk_services_options."""
  captured: dict[str, Any] = {}

  @click.command()
  @cli_tools_click.adk_services_options(
      default_use_local_storage=default_use_local_storage
  )
  def _cmd(**kwargs: Any) -> None:
    captured.update(kwargs)

  return _cmd, captured


def test_adk_services_options_rejects_local_storage_with_session_uri() -> None:
  """An explicit storage flag plus a session URI is a usage error."""
  command, captured = _services_command()

  result = CliRunner().invoke(
      command, ["--use_local_storage", "--session_service_uri", "memory://"]
  )

  assert result.exit_code == 2
  assert (
      "--use_local_storage/--no_use_local_storage cannot be used with"
      in result.output
  )
  assert not captured


def test_adk_services_options_rejects_no_local_storage_with_artifact_uri() -> (
    None
):
  """The negative form of the flag conflicts with an artifact URI too."""
  command, captured = _services_command()

  result = CliRunner().invoke(
      command,
      ["--no_use_local_storage", "--artifact_service_uri", "gs://a-bucket"],
  )

  assert result.exit_code == 2
  assert "cannot be used with" in result.output
  assert not captured


def test_adk_services_options_allows_memory_uri_with_local_storage() -> None:
  """Only the session and artifact URIs conflict; memory is unaffected."""
  command, captured = _services_command()

  result = CliRunner().invoke(
      command, ["--use_local_storage", "--memory_service_uri", "memory://"]
  )

  assert result.exit_code == 0, (result.output, repr(result.exception))
  assert captured["memory_service_uri"] == "memory://"
  assert captured["use_local_storage"] is True


def test_adk_services_options_allows_service_uri_when_flag_defaulted() -> None:
  """An unset storage flag is not a conflict, even though it has a value."""
  command, captured = _services_command()

  result = CliRunner().invoke(
      command, ["--session_service_uri", "sqlite:///sessions.db"]
  )

  assert result.exit_code == 0, (result.output, repr(result.exception))
  assert captured["session_service_uri"] == "sqlite:///sessions.db"
  assert captured["use_local_storage"] is True


def test_adk_services_options_honours_default_use_local_storage_false() -> None:
  """The decorator argument picks the default the command sees."""
  command, captured = _services_command(default_use_local_storage=False)

  result = CliRunner().invoke(command, [])

  assert result.exit_code == 0, (result.output, repr(result.exception))
  assert captured["use_local_storage"] is False
  assert captured["session_service_uri"] is None
  assert captured["artifact_service_uri"] is None


# fast_api_common_options
def _fast_api_command():
  """Builds a throwaway command wired up with fast_api_common_options."""
  captured: dict[str, Any] = {}

  @click.command()
  @cli_tools_click.fast_api_common_options()
  def _cmd(**kwargs: Any) -> None:
    captured.update(kwargs)

  return _cmd, captured


def test_fast_api_common_options_splits_trigger_sources_into_list() -> None:
  """Trigger sources arrive as a stripped list; blank entries are dropped."""
  command, captured = _fast_api_command()

  result = CliRunner().invoke(
      command, ["--trigger_sources", " pubsub , eventarc ,"]
  )

  assert result.exit_code == 0, (result.output, repr(result.exception))
  assert captured["trigger_sources"] == ["pubsub", "eventarc"]


def test_fast_api_common_options_leaves_trigger_sources_none_when_unset() -> (
    None
):
  """Unset stays None: an empty list would mean "triggers on, none enabled"."""
  command, captured = _fast_api_command()

  result = CliRunner().invoke(command, [])

  assert result.exit_code == 0, (result.output, repr(result.exception))
  assert captured["trigger_sources"] is None


def test_fast_api_common_options_trigger_oidc_options() -> None:
  """OIDC audience and comma-separated service accounts are passed and parsed."""
  command, captured = _fast_api_command()

  result = CliRunner().invoke(
      command,
      [
          "--trigger_oidc_audience",
          "https://my-service.run.app",
          "--trigger_oidc_service_accounts",
          " a@project.iam , b@project.iam ,",
      ],
  )

  assert result.exit_code == 0, (result.output, repr(result.exception))
  assert captured["trigger_oidc_audience"] == "https://my-service.run.app"
  assert captured["trigger_oidc_service_accounts"] == [
      "a@project.iam",
      "b@project.iam",
  ]


def test_fast_api_common_options_leaves_trigger_oidc_none_when_unset() -> None:
  """Unset OIDC options stay None."""
  command, captured = _fast_api_command()

  result = CliRunner().invoke(command, [])

  assert result.exit_code == 0, (result.output, repr(result.exception))
  assert captured["trigger_oidc_audience"] is None
  assert captured["trigger_oidc_service_accounts"] is None


def test_fast_api_common_options_verbose_only_overrides_default_log_level() -> (
    None
):
  """-v implies DEBUG, but an explicitly passed --log_level still wins."""
  command, captured = _fast_api_command()

  result = CliRunner().invoke(command, ["-v"])
  assert result.exit_code == 0, (result.output, repr(result.exception))
  assert captured["log_level"] == "DEBUG"

  captured.clear()
  result = CliRunner().invoke(command, ["-v", "--log_level", "ERROR"])
  assert result.exit_code == 0, (result.output, repr(result.exception))
  assert captured["log_level"] == "ERROR"


def test_fast_api_common_options_documented_defaults() -> None:
  """The server defaults to loopback:8000 with reload on and A2A off."""
  command, captured = _fast_api_command()

  result = CliRunner().invoke(command, [])

  assert result.exit_code == 0, (result.output, repr(result.exception))
  assert captured["host"] == "127.0.0.1"
  assert captured["port"] == 8000
  assert captured["reload"] is True
  assert captured["a2a"] is False
  assert captured["allow_origins"] == ()
  assert captured["log_level"] == "INFO"
  assert captured["avatar_config"] is None
  assert captured["max_llm_calls"] is None
  # --verbose is consumed while folding it into log_level.
  assert "verbose" not in captured


@pytest.mark.parametrize("from_file", [False, True])
def test_fast_api_common_options_parses_avatar_config(
    tmp_path: Path, from_file: bool
) -> None:
  """Avatar configuration accepts either inline JSON or a JSON file."""
  command, captured = _fast_api_command()
  config_json = '{"avatarName":"Kai","videoBitrateBps":1000000}'
  value = config_json
  if from_file:
    config_path = tmp_path / "avatar.json"
    config_path.write_text(config_json, encoding="utf-8")
    value = str(config_path)

  result = CliRunner().invoke(command, ["--avatar_config", value])

  assert result.exit_code == 0, (result.output, repr(result.exception))
  assert captured["avatar_config"].avatar_name == "Kai"
  assert captured["avatar_config"].video_bitrate_bps == 1000000


def test_fast_api_common_options_rejects_invalid_avatar_config() -> None:
  """Invalid inline avatar JSON fails before either server starts."""
  command, _ = _fast_api_command()

  result = CliRunner().invoke(command, ["--avatar_config", "{invalid}"])

  assert result.exit_code == 2
  assert "valid AvatarConfig JSON object" in result.output


def test_fast_api_common_options_rejects_missing_avatar_config_file(
    tmp_path: Path,
) -> None:
  """A non-JSON value that is not a readable file is a usage error."""
  command, _ = _fast_api_command()
  missing_path = tmp_path / "missing_avatar.json"

  result = CliRunner().invoke(command, ["--avatar_config", str(missing_path)])

  assert result.exit_code == 2
  assert "could not read avatar configuration file" in result.output
  assert "missing_avatar.json" in result.output


@pytest.mark.parametrize(
    "contents",
    [b'{"avatarName":"\xff"}', '{"avatarName":"Kai"}'.encode("utf-16")],
    ids=["invalid-utf8", "utf16"],
)
def test_fast_api_common_options_rejects_non_utf8_avatar_config_file(
    tmp_path: Path, contents: bytes
) -> None:
  """Non-UTF-8 avatar files produce a usage error before server startup."""
  command, captured = _fast_api_command()
  config_path = tmp_path / "avatar.json"
  config_path.write_bytes(contents)

  result = CliRunner().invoke(command, ["--avatar_config", str(config_path)])

  assert result.exit_code == 2
  assert "--avatar_config" in result.output
  assert "could not read avatar configuration file" in result.output
  assert "avatar.json" in result.output
  assert captured == {}


def test_fast_api_common_options_parses_max_llm_calls() -> None:
  """The common server option parses an explicit per-run LLM call limit."""
  command, captured = _fast_api_command()

  result = CliRunner().invoke(command, ["--max_llm_calls", "37"])

  assert result.exit_code == 0, (result.output, repr(result.exception))
  assert captured["max_llm_calls"] == 37


# adk test
@pytest.fixture
def fake_pytest_run(monkeypatch: pytest.MonkeyPatch):
  """Captures the argv that `adk test` hands to its pytest subprocess."""
  runs: list[list[str]] = []
  returncode = {"value": 0}

  def _fake_run(cmd, *args: Any, **kwargs: Any):
    runs.append(list(cmd))
    return SimpleNamespace(returncode=returncode["value"])

  monkeypatch.setattr("subprocess.run", _fake_run)
  return SimpleNamespace(runs=runs, returncode=returncode)


def test_cli_test_forwards_extra_args_to_the_pytest_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_pytest_run
) -> None:
  """Unrecognised args are appended to the pytest command line verbatim."""
  monkeypatch.setenv("ADK_TEST_FOLDER", "not-yet-set")

  result = CliRunner().invoke(
      cli_tools_click.main, ["test", str(tmp_path), "-k", "smoke"]
  )

  assert result.exit_code == 0, (result.output, repr(result.exception))
  assert len(fake_pytest_run.runs) == 1
  command = fake_pytest_run.runs[0]
  assert command[:3] == [sys.executable, "-m", "pytest"]
  assert command[3].endswith(os.path.join("cli", "agent_test_runner.py"))
  assert command[4:] == ["-v", "-s", "-k", "smoke"]
  # The runner discovers the folder through the environment, not argv.
  assert os.environ["ADK_TEST_FOLDER"] == os.path.realpath(tmp_path)


def test_cli_test_defaults_the_folder_to_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_pytest_run
) -> None:
  """Omitting FOLDER means "." -- the directory the command was run from."""
  monkeypatch.setenv("ADK_TEST_FOLDER", "not-yet-set")
  monkeypatch.chdir(tmp_path)

  result = CliRunner().invoke(cli_tools_click.main, ["test"])

  assert result.exit_code == 0, (result.output, repr(result.exception))
  assert os.environ["ADK_TEST_FOLDER"] == os.path.realpath(tmp_path)


def test_cli_test_exits_with_the_pytest_return_code(
    tmp_path: Path, fake_pytest_run
) -> None:
  """A failing pytest run must not be reported to the shell as success."""
  fake_pytest_run.returncode["value"] = 3

  result = CliRunner().invoke(cli_tools_click.main, ["test", str(tmp_path)])

  assert result.exit_code == 3


def test_cli_test_rebuild_skips_the_pytest_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_pytest_run
) -> None:
  """--rebuild regenerates the fixtures and stops; it does not run tests."""
  rebuilt: list[str] = []
  monkeypatch.setattr(
      "google.adk.cli.agent_test_runner.rebuild_tests", rebuilt.append
  )

  result = CliRunner().invoke(
      cli_tools_click.main, ["test", str(tmp_path), "--rebuild"]
  )

  assert result.exit_code == 0, (result.output, repr(result.exception))
  assert rebuilt == [os.path.realpath(tmp_path)]
  assert fake_pytest_run.runs == []


@pytest.mark.xfail(
    strict=True,
    reason="click consumes '--' before the guard sees it, so it never fires",
)
def test_cli_test_rejects_args_between_folder_and_double_dash(
    tmp_path: Path, fake_pytest_run
) -> None:
  """Args before '--' are meant to be rejected rather than sent to pytest."""
  result = CliRunner().invoke(
      cli_tools_click.main,
      ["test", str(tmp_path), "stray", "--", "-k", "smoke"],
  )

  assert result.exit_code == 2
  assert "Only arguments after '--' are passed" in result.output
  assert fake_pytest_run.runs == []


# adk conformance
@pytest.fixture
def fake_conformance_record(monkeypatch: pytest.MonkeyPatch):
  """Captures the (paths, streaming_mode) the record command dispatches."""
  calls: list[tuple[Any, Any]] = []

  async def _fake_record(paths, streaming_mode):
    calls.append((paths, streaming_mode))

  monkeypatch.setattr(
      "google.adk.cli.conformance.cli_record.run_conformance_record",
      _fake_record,
  )
  return calls


@pytest.fixture
def fake_conformance_test(monkeypatch: pytest.MonkeyPatch):
  """Captures the kwargs the conformance test command dispatches."""
  calls: list[dict[str, Any]] = []

  async def _fake_test(**kwargs: Any):
    calls.append(kwargs)

  monkeypatch.setattr(
      "google.adk.cli.conformance.cli_test.run_conformance_test", _fake_test
  )
  return calls


def test_cli_conformance_record_defaults_to_the_tests_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_conformance_record
) -> None:
  """With no PATHS, record resolves ./tests against the working directory."""
  monkeypatch.chdir(tmp_path)

  result = CliRunner().invoke(
      cli_tools_click.main, ["conformance", "record", "sse"]
  )

  assert result.exit_code == 0, (result.output, repr(result.exception))
  assert fake_conformance_record == [
      ([Path(os.path.realpath(tmp_path)) / "tests"], StreamingMode.SSE)
  ]


@pytest.mark.parametrize(
    "argument,expected",
    [
        ("sse", StreamingMode.SSE),
        ("BIDI", StreamingMode.BIDI),
        ("None", StreamingMode.NONE),
    ],
)
def test_cli_conformance_record_converts_streaming_mode_to_enum(
    tmp_path: Path,
    fake_conformance_record,
    argument: str,
    expected: StreamingMode,
) -> None:
  """The positional mode is matched case-insensitively and passed as an enum."""
  case_dir = tmp_path / "cases"
  case_dir.mkdir()

  result = CliRunner().invoke(
      cli_tools_click.main, ["conformance", "record", str(case_dir), argument]
  )

  assert result.exit_code == 0, (result.output, repr(result.exception))
  paths, streaming_mode = fake_conformance_record[0]
  assert streaming_mode is expected
  assert paths == [Path(os.path.realpath(case_dir))]


def test_cli_conformance_test_documented_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_conformance_test
) -> None:
  """Bare `conformance test` replays ./tests with no report and no override."""
  monkeypatch.chdir(tmp_path)

  result = CliRunner().invoke(cli_tools_click.main, ["conformance", "test"])

  assert result.exit_code == 0, (result.output, repr(result.exception))
  assert fake_conformance_test == [{
      "test_paths": [Path(os.path.realpath(tmp_path)) / "tests"],
      "mode": "replay",
      "generate_report": False,
      "report_dir": None,
      "streaming_mode": None,
  }]


def test_cli_conformance_test_forwards_mode_and_report_options(
    tmp_path: Path, fake_conformance_test
) -> None:
  """Every option reaches the runner, with paths and report dir resolved."""
  case_dir = tmp_path / "cases"
  case_dir.mkdir()
  report_dir = tmp_path / "reports"

  result = CliRunner().invoke(
      cli_tools_click.main,
      [
          "conformance",
          "test",
          str(case_dir),
          "--mode",
          "REPLAY",
          "--generate_report",
          "--report_dir",
          str(report_dir),
          "--streaming-mode",
          "sse",
      ],
  )

  assert result.exit_code == 0, (result.output, repr(result.exception))
  assert fake_conformance_test == [{
      "test_paths": [Path(os.path.realpath(case_dir))],
      "mode": "replay",
      "generate_report": True,
      "report_dir": os.path.realpath(report_dir),
      "streaming_mode": StreamingMode.SSE,
  }]


def test_cli_conformance_test_accepts_multiple_directories(
    tmp_path: Path, fake_conformance_test
) -> None:
  """Every PATHS argument is forwarded to the conformance runner."""
  first_dir = tmp_path / "cases_one"
  second_dir = tmp_path / "cases_two"
  first_dir.mkdir()
  second_dir.mkdir()

  result = CliRunner().invoke(
      cli_tools_click.main,
      ["conformance", "test", str(first_dir), str(second_dir)],
  )

  assert result.exit_code == 0, (result.output, repr(result.exception))
  assert fake_conformance_test == [{
      "test_paths": [
          Path(os.path.realpath(first_dir)),
          Path(os.path.realpath(second_dir)),
      ],
      "mode": "replay",
      "generate_report": False,
      "report_dir": None,
      "streaming_mode": None,
  }]


def test_cli_conformance_test_forwards_live_mode(
    tmp_path: Path, fake_conformance_test
) -> None:
  """--mode live is propagated to the conformance runner."""
  case_dir = tmp_path / "cases"
  case_dir.mkdir()

  result = CliRunner().invoke(
      cli_tools_click.main,
      ["conformance", "test", str(case_dir), "--mode", "live"],
  )

  assert result.exit_code == 0, (result.output, repr(result.exception))
  assert fake_conformance_test == [{
      "test_paths": [Path(os.path.realpath(case_dir))],
      "mode": "live",
      "generate_report": False,
      "report_dir": None,
      "streaming_mode": None,
  }]


def test_cli_conformance_test_forwards_bidi_streaming_mode(
    tmp_path: Path, fake_conformance_test
) -> None:
  """--streaming-mode bidi is parsed to the StreamingMode enum."""
  case_dir = tmp_path / "cases"
  case_dir.mkdir()

  result = CliRunner().invoke(
      cli_tools_click.main,
      ["conformance", "test", str(case_dir), "--streaming-mode", "bidi"],
  )

  assert result.exit_code == 0, (result.output, repr(result.exception))
  assert fake_conformance_test == [{
      "test_paths": [Path(os.path.realpath(case_dir))],
      "mode": "replay",
      "generate_report": False,
      "report_dir": None,
      "streaming_mode": StreamingMode.BIDI,
  }]


def test_cli_conformance_test_rejects_invalid_mode(
    tmp_path: Path,
) -> None:
  """An unknown --mode value is rejected by Click before any dispatch."""
  case_dir = tmp_path / "cases"
  case_dir.mkdir()

  result = CliRunner().invoke(
      cli_tools_click.main,
      ["conformance", "test", str(case_dir), "--mode", "fast"],
  )

  assert result.exit_code == 2
  assert "Invalid value for '--mode'" in result.output
  assert "'fast' is not one of 'replay', 'live'" in result.output


def test_cli_conformance_test_rejects_invalid_streaming_mode(
    tmp_path: Path,
) -> None:
  """An unknown --streaming-mode value is rejected by Click before dispatch."""
  case_dir = tmp_path / "cases"
  case_dir.mkdir()

  result = CliRunner().invoke(
      cli_tools_click.main,
      ["conformance", "test", str(case_dir), "--streaming-mode", "eventstream"],
  )

  assert result.exit_code == 2
  assert "Invalid value for '--streaming-mode'" in result.output


# adk eval_set create
def test_cli_create_eval_set_surfaces_duplicate_id_as_click_exception(
    tmp_path: Path,
) -> None:
  """Re-creating an eval set reports the manager's complaint, exit code 1."""
  agent_path = tmp_path / "dup_app"
  agent_path.mkdir()
  (agent_path / "__init__.py").touch()

  runner = CliRunner()
  first = runner.invoke(
      cli_tools_click.main, ["eval_set", "create", str(agent_path), "dup_set"]
  )
  assert first.exit_code == 0, (first.output, repr(first.exception))

  second = runner.invoke(
      cli_tools_click.main, ["eval_set", "create", str(agent_path), "dup_set"]
  )

  assert second.exit_code == 1
  assert "dup_set" in second.output
  assert "already exists" in second.output


# adk eval_set generate_eval_cases
def _write_generation_config(path: Path) -> None:
  path.write_text(json.dumps({"count": 1, "model_name": "a-model"}))


def test_cli_generate_eval_cases_creates_eval_set_and_skips_duplicates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mock_get_root_agent
) -> None:
  """The eval set is created on demand, and identical scenarios collapse."""
  from google.adk.evaluation.conversation_scenarios import ConversationScenario

  agent_path = tmp_path / "gen_app"
  agent_path.mkdir()
  (agent_path / "__init__.py").touch()
  config_file = tmp_path / "simulation.json"
  _write_generation_config(config_file)

  scenario = ConversationScenario(
      starting_prompt="hello", conversation_plan="say hello back"
  )

  class _FakeScenarioGenerator:

    def generate_scenarios(self, root_agent, config):
      return [scenario, scenario]

  monkeypatch.setattr(
      "google.adk.evaluation._vertex_ai_scenario_generation_facade"
      ".ScenarioGenerator",
      _FakeScenarioGenerator,
  )

  result = CliRunner().invoke(
      cli_tools_click.main,
      [
          "eval_set",
          "generate_eval_cases",
          str(agent_path),
          "gen_set",
          "--user_simulation_config_file",
          str(config_file),
      ],
  )

  assert result.exit_code == 0, (result.output, repr(result.exception))
  eval_set_data = json.loads((agent_path / "gen_set.evalset.json").read_text())
  # The eval id is the first 8 hex digits of the scenario's canonical digest,
  # so the same scenario twice must yield one case, not two.
  expected_id = hashlib.sha256(
      json.dumps(scenario.model_dump(), sort_keys=True).encode("utf-8")
  ).hexdigest()[:8]
  assert [case["eval_id"] for case in eval_set_data["eval_cases"]] == [
      expected_id
  ]
  session_input = eval_set_data["eval_cases"][0]["session_input"]
  assert session_input["app_name"] == "gen_app"
  assert session_input["user_id"] == "test_user_id"


@pytest.mark.unmute_click
def test_cli_generate_eval_cases_wraps_generator_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mock_get_root_agent
) -> None:
  """A generator blow-up becomes a ClickException naming the cause."""
  agent_path = tmp_path / "gen_fail_app"
  agent_path.mkdir()
  (agent_path / "__init__.py").touch()
  config_file = tmp_path / "simulation.json"
  _write_generation_config(config_file)

  class _ExplodingScenarioGenerator:

    def generate_scenarios(self, root_agent, config):
      raise RuntimeError("scenario quota exhausted")

  monkeypatch.setattr(
      "google.adk.evaluation._vertex_ai_scenario_generation_facade"
      ".ScenarioGenerator",
      _ExplodingScenarioGenerator,
  )

  result = CliRunner().invoke(
      cli_tools_click.main,
      [
          "eval_set",
          "generate_eval_cases",
          str(agent_path),
          "gen_fail_set",
          "--user_simulation_config_file",
          str(config_file),
      ],
  )

  assert result.exit_code == 1
  assert (
      "Failed to generate eval case(s): scenario quota exhausted"
      in result.output
  )


# adk optimize
def test_cli_optimize_rejects_sampler_config_for_a_different_app(
    tmp_path: Path, mock_get_root_agent
) -> None:
  """The agent folder name must match the sampler config's app_name."""
  agent_path = tmp_path / "my_agent"
  agent_path.mkdir()
  (agent_path / "__init__.py").touch()
  sampler_config_file = tmp_path / "sampler.json"
  sampler_config_file.write_text(
      json.dumps({
          "eval_config": {"criteria": {}},
          "app_name": "some_other_agent",
          "train_eval_set": "train_set",
      })
  )

  result = CliRunner().invoke(
      cli_tools_click.main,
      [
          "optimize",
          str(agent_path),
          "--sampler_config_file_path",
          str(sampler_config_file),
      ],
  )

  assert result.exit_code == 1
  assert "my_agent" in result.output
  assert "some_other_agent" in result.output


def test_cli_optimize_raises_when_gepa_result_missing(tmp_path: Path) -> None:
  """A result without gepa_result raises a clear ValueError."""
  agent_path = tmp_path / "my_agent"
  agent_path.mkdir()
  (agent_path / "__init__.py").touch()
  sampler_config_file = tmp_path / "sampler.json"
  sampler_config_file.write_text(
      json.dumps({
          "eval_config": {"criteria": {}},
          "app_name": "my_agent",
          "train_eval_set": "train_set",
      })
  )
  with (
      mock.patch("google.adk.cli.cli_eval.get_root_agent", autospec=True),
      mock.patch(
          "google.adk.optimization.local_eval_sampler.LocalEvalSampler",
          autospec=True,
      ),
      mock.patch(
          "google.adk.optimization.gepa_root_agent_prompt_optimizer.GEPARootAgentPromptOptimizer",
          autospec=True,
      ) as mock_optimizer_class,
  ):
    mock_optimizer_class.return_value.optimize.return_value = SimpleNamespace(
        gepa_result=None, optimized_agents=[]
    )
    result = CliRunner().invoke(
        cli_tools_click.main,
        [
            "optimize",
            str(agent_path),
            "--sampler_config_file_path",
            str(sampler_config_file),
        ],
    )

  assert isinstance(result.exception, ValueError)
  assert "gepa_result" in str(result.exception)


# adk migrate session
def test_cli_migrate_session_defaults_to_safe_unpickling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Unsafe pickle loading must be opt-in, never the default."""
  seen: list[bool] = []

  def fake_upgrade(
      source_db_url: str,
      dest_db_url: str,
      *,
      allow_unsafe_unpickling: bool = True,
  ) -> None:
    seen.append(allow_unsafe_unpickling)

  monkeypatch.setattr(
      "google.adk.sessions.migration.migration_runner.upgrade", fake_upgrade
  )

  result = CliRunner().invoke(
      cli_tools_click.main,
      [
          "migrate",
          "session",
          "--source_db_url",
          "sqlite:///source.db",
          "--dest_db_url",
          "sqlite:///dest.db",
      ],
  )

  assert result.exit_code == 0, (result.output, repr(result.exception))
  assert seen == [False]


@pytest.mark.unmute_click
def test_cli_migrate_session_reports_the_underlying_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  """A failed migration is reported to the user and exits non-zero."""

  def explode(*args: Any, **kwargs: Any) -> None:
    raise RuntimeError("destination schema is newer")

  monkeypatch.setattr(
      "google.adk.sessions.migration.migration_runner.upgrade", explode
  )

  result = CliRunner().invoke(
      cli_tools_click.main,
      [
          "migrate",
          "session",
          "--source_db_url",
          "sqlite:///source.db",
          "--dest_db_url",
          "sqlite:///dest.db",
      ],
  )

  assert result.exit_code == 1
  assert "Migration failed: destination schema is newer" in result.output


@pytest.fixture
def graph_agent_dir(tmp_path: Path) -> Path:
  # A name unique to the test, so sys.modules never serves a stale package.
  agent_dir = tmp_path / f"graph_agent_{tmp_path.name}"
  agent_dir.mkdir()
  (agent_dir / "__init__.py").write_text("from . import agent\n")
  (agent_dir / "agent.py").write_text(
      "from google.adk.agents import LlmAgent\n"
      "def lookup(q: str) -> str:\n"
      '  """Looks something up."""\n'
      "  return q\n"
      'helper = LlmAgent(name="helper", model="gemini-2.0-flash",'
      " tools=[lookup])\n"
      'root_agent = LlmAgent(name="root", model="gemini-2.0-flash",'
      " sub_agents=[helper])\n"
  )
  return agent_dir


@pytest.mark.unmute_click
def test_cli_graph_prints_dot_to_stdout(graph_agent_dir: Path) -> None:
  result = CliRunner().invoke(
      cli_tools_click.main, ["graph", str(graph_agent_dir)]
  )

  assert result.exit_code == 0, result.output
  assert "root -> helper" in result.output
  assert "helper -> lookup" in result.output
  assert "🤖 root" in result.output


@pytest.mark.unmute_click
def test_cli_graph_ascii_only_strips_non_ascii(
    graph_agent_dir: Path, tmp_path: Path
) -> None:
  out = tmp_path / "graph.dot"

  result = CliRunner().invoke(
      cli_tools_click.main,
      ["graph", str(graph_agent_dir), "--ascii-only", "--output", str(out)],
  )

  assert result.exit_code == 0, result.output
  dot = out.read_text(encoding="utf-8")
  assert dot.isascii()
  assert 'label="root"' in dot
  assert 'label="lookup"' in dot


@pytest.mark.unmute_click
def test_cli_graph_image_format_requires_output(graph_agent_dir: Path) -> None:
  result = CliRunner().invoke(
      cli_tools_click.main, ["graph", str(graph_agent_dir), "--format", "svg"]
  )

  assert result.exit_code == 2
  assert "--output is required" in result.output


@pytest.mark.unmute_click
def test_cli_graph_ascii_only_rejects_image_format(
    graph_agent_dir: Path, tmp_path: Path
) -> None:
  result = CliRunner().invoke(
      cli_tools_click.main,
      [
          "graph",
          str(graph_agent_dir),
          "--format",
          "png",
          "--ascii-only",
          "--output",
          str(tmp_path / "g.png"),
      ],
  )

  assert result.exit_code == 2
  assert "--ascii-only only applies" in result.output


@pytest.mark.unmute_click
def test_cli_graph_writes_rendered_image(
    graph_agent_dir: Path, tmp_path: Path
) -> None:
  out = tmp_path / "graph.svg"

  with mock.patch("graphviz.Digraph.pipe", return_value=b"<svg/>") as pipe:
    result = CliRunner().invoke(
        cli_tools_click.main,
        [
            "graph",
            str(graph_agent_dir),
            "--format",
            "svg",
            "--output",
            str(out),
        ],
    )

  assert result.exit_code == 0, result.output
  pipe.assert_called_once_with(format="svg")
  assert out.read_bytes() == b"<svg/>"


@pytest.mark.unmute_click
def test_cli_graph_reports_missing_graphviz(
    graph_agent_dir: Path, tmp_path: Path
) -> None:
  import graphviz

  with mock.patch(
      "graphviz.Digraph.pipe", side_effect=graphviz.ExecutableNotFound(["dot"])
  ):
    result = CliRunner().invoke(
        cli_tools_click.main,
        [
            "graph",
            str(graph_agent_dir),
            "--format",
            "png",
            "--output",
            str(tmp_path / "g.png"),
        ],
    )

  assert result.exit_code == 1
  assert "install Graphviz" in result.output
  assert not (tmp_path / "g.png").exists()


@pytest.mark.unmute_click
def test_cli_graph_ascii_only_keeps_non_ascii_names_distinct(
    tmp_path: Path,
) -> None:
  agent_dir = tmp_path / f"graph_names_{tmp_path.name}"
  agent_dir.mkdir()
  (agent_dir / "__init__.py").write_text("from . import agent\n")
  (agent_dir / "agent.py").write_text(
      "from google.adk.agents import LlmAgent\n"
      'a = LlmAgent(name="助手", model="gemini-2.0-flash")\n'
      'b = LlmAgent(name="café", model="gemini-2.0-flash")\n'
      'root_agent = LlmAgent(name="root", model="gemini-2.0-flash",'
      " sub_agents=[a, b])\n",
      encoding="utf-8",
  )
  out = tmp_path / "graph.dot"

  result = CliRunner().invoke(
      cli_tools_click.main,
      ["graph", str(agent_dir), "--ascii-only", "--output", str(out)],
  )

  assert result.exit_code == 0, result.output
  dot = out.read_text(encoding="utf-8")
  assert re.search(r'root -> "?助手"? ', dot)
  assert re.search(r'root -> "?café"? ', dot)
  assert 'label="助手"' in dot


@pytest.mark.unmute_click
def test_cli_graph_reports_unwritable_output(
    graph_agent_dir: Path, tmp_path: Path
) -> None:
  result = CliRunner().invoke(
      cli_tools_click.main,
      [
          "graph",
          str(graph_agent_dir),
          "--output",
          str(tmp_path / "missing_dir" / "graph.dot"),
      ],
  )

  assert result.exit_code == 1
  assert "Failed to write" in result.output
