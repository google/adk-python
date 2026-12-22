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

"""Unit tests for utilities in cli_eval."""

from __future__ import annotations

import sys
from types import ModuleType
from types import SimpleNamespace
from unittest import mock

from google.adk.agents.base_agent import BaseAgent
from google.adk.apps.app import App
from google.adk.cli.cli_eval import get_root_agent
import pytest


@pytest.mark.parametrize(
    ("input_eval_set", "expected"),
    [
        pytest.param(
            r"C:\tmp\agent\eval.evalset.json",
            {r"C:\tmp\agent\eval.evalset.json": []},
            id="windows-backslash-path-without-selectors",
        ),
        pytest.param(
            r"C:\tmp\agent\eval.evalset.json:case1",
            {r"C:\tmp\agent\eval.evalset.json": ["case1"]},
            id="windows-backslash-path-with-one-selector",
        ),
        pytest.param(
            r"C:\tmp\agent\eval.evalset.json:case1,case2",
            {r"C:\tmp\agent\eval.evalset.json": ["case1", "case2"]},
            id="windows-backslash-path-with-multiple-selectors",
        ),
        pytest.param(
            "C:/tmp/agent/eval.evalset.json:case1",
            {"C:/tmp/agent/eval.evalset.json": ["case1"]},
            id="windows-forward-slash-path",
        ),
        pytest.param(
            r"d:\tmp\agent\eval.evalset.json:case1",
            {r"d:\tmp\agent\eval.evalset.json": ["case1"]},
            id="lowercase-windows-drive",
        ),
        pytest.param(
            "/tmp/agent/eval.evalset.json:case1,case2",
            {"/tmp/agent/eval.evalset.json": ["case1", "case2"]},
            id="posix-path-with-selectors",
        ),
        pytest.param(
            "my_eval_set:case1,case2",
            {"my_eval_set": ["case1", "case2"]},
            id="eval-set-id-with-selectors",
        ),
        pytest.param(
            "my_eval_set",
            {"my_eval_set": []},
            id="eval-set-id-without-selectors",
        ),
        pytest.param(
            "/tmp/agent/eval.evalset.json",
            {"/tmp/agent/eval.evalset.json": []},
            id="posix-path-without-selectors",
        ),
    ],
)
def test_parse_and_get_evals_to_run_parses_eval_set_and_selectors(
    input_eval_set: str, expected: dict[str, list[str]]
):
  """Eval-set paths and IDs retain their optional case selectors."""
  from google.adk.cli.cli_eval import parse_and_get_evals_to_run

  assert parse_and_get_evals_to_run([input_eval_set]) == expected


def test_get_eval_sets_manager_local(monkeypatch):
  mock_local_manager = mock.MagicMock()
  monkeypatch.delenv("ADK_EVAL_STORAGE_URI", raising=False)
  monkeypatch.setattr(
      "google.adk.evaluation.local_eval_sets_manager.LocalEvalSetsManager",
      lambda *a, **k: mock_local_manager,
  )
  from google.adk.cli.cli_eval import get_eval_sets_manager

  manager = get_eval_sets_manager(eval_storage_uri=None, agents_dir="some/dir")
  assert manager == mock_local_manager


def test_get_eval_sets_manager_gcs(monkeypatch):
  mock_gcs_manager = mock.MagicMock()
  mock_create_gcs = mock.MagicMock()
  mock_create_gcs.return_value = SimpleNamespace(
      eval_sets_manager=mock_gcs_manager,
      eval_set_results_manager=mock.MagicMock(),
  )
  monkeypatch.setattr(
      "google.adk.cli.utils.evals.create_gcs_eval_managers_from_uri",
      mock_create_gcs,
  )
  from google.adk.cli.cli_eval import get_eval_sets_manager

  manager = get_eval_sets_manager(
      eval_storage_uri="gs://bucket", agents_dir="some/dir"
  )
  assert manager == mock_gcs_manager
  mock_create_gcs.assert_called_once_with("gs://bucket")


def test_get_eval_sets_manager_file_uri(monkeypatch, tmp_path):
  """file:// eval storage uses a local manager rooted at that directory."""
  captured = {}

  def fake_local_manager(*, agents_dir):
    captured["agents_dir"] = agents_dir
    return mock.MagicMock(name="local-manager")

  monkeypatch.setattr(
      "google.adk.evaluation.local_eval_sets_manager.LocalEvalSetsManager",
      fake_local_manager,
  )
  from google.adk.cli.cli_eval import get_eval_sets_manager

  storage_dir = tmp_path / "evals"
  manager = get_eval_sets_manager(
      eval_storage_uri=storage_dir.as_uri(), agents_dir="some/dir"
  )

  assert captured["agents_dir"] == str(storage_dir)
  assert storage_dir.is_dir()
  assert manager is not None


def test_get_eval_sets_manager_explicit_uri_beats_env(monkeypatch, tmp_path):
  """An explicit gs:// URI is used even when ADK_EVAL_STORAGE_URI is set."""
  mock_gcs_manager = mock.MagicMock()
  mock_create_gcs = mock.MagicMock()
  mock_create_gcs.return_value = SimpleNamespace(
      eval_sets_manager=mock_gcs_manager,
      eval_set_results_manager=mock.MagicMock(),
  )
  monkeypatch.setenv("ADK_EVAL_STORAGE_URI", (tmp_path / "from_env").as_uri())
  monkeypatch.setattr(
      "google.adk.cli.utils.evals.create_gcs_eval_managers_from_uri",
      mock_create_gcs,
  )
  from google.adk.cli.cli_eval import get_eval_sets_manager

  manager = get_eval_sets_manager(
      eval_storage_uri="gs://bucket", agents_dir="some/dir"
  )

  assert manager == mock_gcs_manager
  mock_create_gcs.assert_called_once_with("gs://bucket")


def test_get_eval_sets_manager_eval_storage_uri_env(monkeypatch):
  """ADK_EVAL_STORAGE_URI selects GCS when no explicit URI is passed."""
  mock_gcs_manager = mock.MagicMock()
  mock_create_gcs = mock.MagicMock()
  mock_create_gcs.return_value = SimpleNamespace(
      eval_sets_manager=mock_gcs_manager,
      eval_set_results_manager=mock.MagicMock(),
  )
  monkeypatch.setenv("ADK_EVAL_STORAGE_URI", "gs://from-env")
  monkeypatch.setattr(
      "google.adk.cli.utils.evals.create_gcs_eval_managers_from_uri",
      mock_create_gcs,
  )
  from google.adk.cli.cli_eval import get_eval_sets_manager

  manager = get_eval_sets_manager(eval_storage_uri=None, agents_dir="some/dir")

  assert manager == mock_gcs_manager
  mock_create_gcs.assert_called_once_with("gs://from-env")


def test_get_eval_sets_manager_invalid_uri_raises_value_error():
  """Invalid storage URIs raise ValueError from get_eval_sets_manager."""
  from google.adk.cli.cli_eval import get_eval_sets_manager

  with pytest.raises(ValueError, match="Unsupported evals storage URI"):
    get_eval_sets_manager(eval_storage_uri="s3://bucket", agents_dir="some/dir")


def test_cli_create_eval_set_invalid_storage_uri_raises_click_exception(
    tmp_path,
):
  """adk eval_set create wraps bad storage URIs in ClickException."""
  from click.testing import CliRunner
  from google.adk.cli import cli_tools_click

  agent_dir = tmp_path / "my_agent"
  agent_dir.mkdir()

  result = CliRunner().invoke(
      cli_tools_click.cli_create_eval_set,
      [str(agent_dir), "set_1", "--eval_storage_uri", "s3://bucket"],
  )

  assert result.exit_code == 1
  assert "Unsupported evals storage URI: s3://bucket" in result.output


def test_cli_add_eval_case_invalid_storage_uri_raises_click_exception(
    tmp_path,
):
  """adk eval_set add_eval_case wraps bad storage URIs in ClickException."""
  from click.testing import CliRunner
  from google.adk.cli import cli_tools_click

  agent_dir = tmp_path / "my_agent"
  agent_dir.mkdir()
  scenarios_file = tmp_path / "scenarios.json"
  scenarios_file.write_text("{}", encoding="utf-8")
  session_input_file = tmp_path / "session_input.json"
  session_input_file.write_text("{}", encoding="utf-8")

  result = CliRunner().invoke(
      cli_tools_click.cli_add_eval_case,
      [
          str(agent_dir),
          "set_1",
          "--scenarios_file",
          str(scenarios_file),
          "--session_input_file",
          str(session_input_file),
          "--eval_storage_uri",
          "s3://bucket",
      ],
  )

  assert result.exit_code == 1
  assert "Unsupported evals storage URI: s3://bucket" in result.output
  assert "Failed to add eval case(s):" not in result.output


def test_cli_eval_invalid_storage_uri_raises_click_exception(
    monkeypatch, tmp_path
):
  """adk eval wraps bad storage URIs in ClickException."""
  from click.testing import CliRunner
  from google.adk.cli import cli_tools_click

  agent_dir = tmp_path / "my_agent"
  agent_dir.mkdir()
  monkeypatch.setattr(
      "google.adk.cli.cli_eval.get_app_or_root_agent",
      mock.AsyncMock(return_value=(None, BaseAgent(name="root_agent"))),
  )

  result = CliRunner().invoke(
      cli_tools_click.cli_eval,
      [str(agent_dir), "--eval_storage_uri", "s3://bucket"],
  )

  assert result.exit_code == 1
  assert "Unsupported evals storage URI: s3://bucket" in result.output


@pytest.mark.asyncio
async def test_get_root_agent_supports_root_agent(monkeypatch):
  root_agent = mock.MagicMock()
  agent_module = SimpleNamespace(agent=SimpleNamespace(root_agent=root_agent))
  monkeypatch.setattr(
      "google.adk.cli.cli_eval._get_agent_module",
      lambda _agent_module_file_path: agent_module,
  )
  assert await get_root_agent("some/dir") == root_agent


@pytest.mark.asyncio
async def test_get_root_agent_supports_get_agent_async(monkeypatch):
  root_agent = mock.MagicMock()
  get_agent_async = mock.AsyncMock(return_value=(root_agent, object()))
  agent_module = SimpleNamespace(
      agent=SimpleNamespace(get_agent_async=get_agent_async)
  )
  monkeypatch.setattr(
      "google.adk.cli.cli_eval._get_agent_module",
      lambda _agent_module_file_path: agent_module,
  )
  assert await get_root_agent("some/dir") == root_agent
  get_agent_async.assert_awaited_once()


@pytest.mark.asyncio
async def test_get_root_agent_raises_without_supported_entrypoint(monkeypatch):
  agent_module = SimpleNamespace(agent=SimpleNamespace())
  monkeypatch.setattr(
      "google.adk.cli.cli_eval._get_agent_module",
      lambda _agent_module_file_path: agent_module,
  )
  with pytest.raises(ValueError, match="root_agent|get_agent_async"):
    await get_root_agent("some/dir")


def test_parse_evals_preserves_windows_drive_in_file_path(tmp_path):
  from google.adk.cli.cli_eval import parse_and_get_evals_to_run

  eval_set_file = tmp_path / "evals.json"
  eval_set_file.write_text("{}", encoding="utf-8")

  assert parse_and_get_evals_to_run([str(eval_set_file)]) == {
      str(eval_set_file): []
  }


def test_parse_evals_preserves_missing_windows_drive_path():
  from google.adk.cli.cli_eval import parse_and_get_evals_to_run

  eval_set_file = r"C:\missing\evals.json"

  assert parse_and_get_evals_to_run([eval_set_file]) == {eval_set_file: []}


def test_parse_evals_splits_case_selector_from_right():
  from google.adk.cli.cli_eval import parse_and_get_evals_to_run

  assert parse_and_get_evals_to_run([r"C:\evals\set.json:case1,case2"]) == {
      r"C:\evals\set.json": ["case1", "case2"]
  }


def _patch_agent_module(monkeypatch, agent_namespace):
  """Patches `_get_agent_module` to return a stub whose `.agent` matches."""
  monkeypatch.setattr(
      "google.adk.cli.cli_eval._get_agent_module",
      lambda _path: SimpleNamespace(agent=agent_namespace),
  )


@pytest.mark.asyncio
async def test_get_app_or_root_agent_with_app(monkeypatch):
  """When the module exposes an App, both app and its root_agent are returned."""
  root_agent = BaseAgent(name="root_agent")
  app = App(name="my_app", root_agent=root_agent)
  _patch_agent_module(
      monkeypatch, SimpleNamespace(root_agent=root_agent, app=app)
  )

  from google.adk.cli.cli_eval import get_app_or_root_agent

  resolved_app, resolved_root = await get_app_or_root_agent("some/path")
  assert resolved_app is app
  assert resolved_root is root_agent


@pytest.mark.asyncio
async def test_get_app_or_root_agent_without_app(monkeypatch):
  """When only `root_agent` is exposed, app is None."""
  root_agent = BaseAgent(name="root_agent")
  _patch_agent_module(monkeypatch, SimpleNamespace(root_agent=root_agent))

  from google.adk.cli.cli_eval import get_app_or_root_agent

  resolved_app, resolved_root = await get_app_or_root_agent("some/path")
  assert resolved_app is None
  assert resolved_root is root_agent


@pytest.mark.asyncio
async def test_get_app_or_root_agent_supports_get_agent_async(monkeypatch):
  """Modules exposing only `get_agent_async` still resolve, with app None."""
  root_agent = BaseAgent(name="root_agent")
  get_agent_async = mock.AsyncMock(return_value=(root_agent, object()))
  _patch_agent_module(
      monkeypatch, SimpleNamespace(get_agent_async=get_agent_async)
  )

  from google.adk.cli.cli_eval import get_app_or_root_agent

  resolved_app, resolved_root = await get_app_or_root_agent("some/path")
  assert resolved_app is None
  assert resolved_root is root_agent
  get_agent_async.assert_awaited_once()


@pytest.mark.asyncio
async def test_get_app_or_root_agent_app_attribute_not_an_app_instance(
    monkeypatch,
):
  """If `app` exists but is not an App, it is ignored and we fall back."""
  root_agent = BaseAgent(name="root_agent")
  _patch_agent_module(
      monkeypatch,
      SimpleNamespace(root_agent=root_agent, app="not-an-app"),
  )

  from google.adk.cli.cli_eval import get_app_or_root_agent

  resolved_app, resolved_root = await get_app_or_root_agent("some/path")
  assert resolved_app is None
  assert resolved_root is root_agent


def test_try_get_reset_func_returns_reset_data_of_agent_module(monkeypatch):
  """`reset_data` is read from the `agent` module, next to `root_agent`."""

  def reset_data():
    pass

  _patch_agent_module(monkeypatch, SimpleNamespace(reset_data=reset_data))

  from google.adk.cli.cli_eval import try_get_reset_func

  assert try_get_reset_func("some/path") is reset_data


def test_try_get_reset_func_reads_package_without_agent_module(monkeypatch):
  """Like `get_app_or_root_agent`, it falls back to the package itself."""

  def reset_data():
    pass

  monkeypatch.setattr(
      "google.adk.cli.cli_eval._get_agent_module",
      lambda _path: SimpleNamespace(reset_data=reset_data),
  )

  from google.adk.cli.cli_eval import try_get_reset_func

  assert try_get_reset_func("some/path") is reset_data


@pytest.mark.parametrize(
    "agent_module",
    [SimpleNamespace(agent=SimpleNamespace()), SimpleNamespace()],
    ids=["agent_module_without_reset_data", "empty_package"],
)
def test_try_get_reset_func_returns_none_without_reset_data(
    monkeypatch, agent_module
):
  monkeypatch.setattr(
      "google.adk.cli.cli_eval._get_agent_module",
      lambda _path: agent_module,
  )

  from google.adk.cli.cli_eval import try_get_reset_func

  assert try_get_reset_func("some/path") is None


def test_try_get_reset_func_rejects_reset_data_that_is_not_callable(
    monkeypatch,
):
  _patch_agent_module(monkeypatch, SimpleNamespace(reset_data="not callable"))

  from google.adk.cli.cli_eval import try_get_reset_func

  with pytest.raises(TypeError, match="reset_data must be callable"):
    try_get_reset_func("some/path")


@pytest.mark.parametrize("path_form", ["absolute", "relative"])
def test_try_get_reset_func_uses_the_imported_agent_package(
    monkeypatch, tmp_path, path_form
):
  """`reset_data` must reset the module state that the root agent works on.

  Importing the package again would give it a second copy of that state.
  """
  from google.adk.cli.cli_eval import _get_agent_module
  from google.adk.cli.cli_eval import try_get_reset_func

  agent_path = tmp_path / "my_agent"
  agent_path.mkdir()
  (agent_path / "__init__.py").write_text("def reset_data():\n  pass\n")
  monkeypatch.chdir(tmp_path)

  try:
    # `get_app_or_root_agent` imports the agent package like this.
    agent_module = _get_agent_module(str(agent_path))

    reset_func = try_get_reset_func(
        str(agent_path) if path_form == "absolute" else "my_agent"
    )

    assert reset_func is agent_module.reset_data
  finally:
    sys.modules.pop("agent", None)


def test_try_get_reset_func_imports_an_agent_package_not_imported_yet(
    tmp_path,
):
  """Another agent package imported under the same name is not used."""
  from google.adk.cli.cli_eval import _get_agent_module
  from google.adk.cli.cli_eval import try_get_reset_func

  for name in ("first_agent", "second_agent"):
    (tmp_path / name).mkdir()
    (tmp_path / name / "__init__.py").write_text(
        f"def reset_data():\n  return {name!r}\n"
    )

  try:
    _get_agent_module(str(tmp_path / "first_agent"))

    reset_func = try_get_reset_func(str(tmp_path / "second_agent"))

    assert reset_func() == "second_agent"
  finally:
    sys.modules.pop("agent", None)


def test_try_get_reset_func_ignores_an_agent_module_without_a_file(
    monkeypatch,
):
  """A module that was not imported from a file is never the agent package."""

  def reset_data():
    pass

  monkeypatch.setitem(sys.modules, "agent", ModuleType("agent"))
  _patch_agent_module(monkeypatch, SimpleNamespace(reset_data=reset_data))

  from google.adk.cli.cli_eval import try_get_reset_func

  assert try_get_reset_func("some/path") is reset_data


@pytest.mark.asyncio
async def test_get_root_agent_back_compat(monkeypatch):
  """Existing `get_root_agent` callers keep getting the bare agent back."""
  root_agent = BaseAgent(name="root_agent")
  app = App(name="my_app", root_agent=root_agent)
  _patch_agent_module(
      monkeypatch, SimpleNamespace(root_agent=root_agent, app=app)
  )

  assert await get_root_agent("some/path") is root_agent
