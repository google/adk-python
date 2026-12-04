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

"""Tests for ignore file support in cli_deploy."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
from unittest import mock

import click
import pytest

import src.google.adk.cli.cli_deploy as cli_deploy


@pytest.fixture(autouse=True)
def _mute_click(monkeypatch: pytest.MonkeyPatch) -> None:
  """Suppress click.echo to keep test output clean."""
  monkeypatch.setattr(click, "echo", lambda *_a, **_k: None)
  monkeypatch.setattr(click, "secho", lambda *_a, **_k: None)


def test_to_cloud_run_respects_ignore_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
  """Test that to_cloud_run respects .gitignore and .gcloudignore."""
  agent_dir = tmp_path / "agent"
  agent_dir.mkdir()
  (agent_dir / "agent.py").write_text("# agent")
  (agent_dir / "__init__.py").write_text("")
  (agent_dir / "ignored_by_git.txt").write_text("ignored")
  (agent_dir / "ignored_by_gcloud.txt").write_text("ignored")
  (agent_dir / "ignored_rooted.txt").write_text("ignored")
  (agent_dir / "not_ignored.txt").write_text("keep")

  # Use a root-anchored pattern (leading slash) to ensure it is honored.
  (agent_dir / ".gitignore").write_text(
      "ignored_by_git.txt\n/ignored_rooted.txt\n"
  )
  (agent_dir / ".gcloudignore").write_text("ignored_by_gcloud.txt\n")

  temp_deploy_dir = tmp_path / "temp_deploy"

  # Mock subprocess.run to avoid actual gcloud call
  monkeypatch.setattr(subprocess, "run", mock.Mock())
  # Mock shutil.rmtree to keep the temp folder for verification
  monkeypatch.setattr(
      shutil,
      "rmtree",
      lambda path, **kwargs: None
      if "temp_deploy" in str(path)
      else shutil.rmtree(path, **kwargs),
  )

  cli_deploy.to_cloud_run(
      agent_folder=str(agent_dir),
      project="proj",
      region="us-central1",
      service_name="svc",
      app_name="app",
      temp_folder=str(temp_deploy_dir),
      port=8080,
      trace_to_cloud=False,
      otel_to_cloud=False,
      with_ui=False,
      log_level="info",
      verbosity="info",
      adk_version="1.0.0",
  )

  agent_src_path = temp_deploy_dir / "agents" / "app"

  assert (agent_src_path / "agent.py").exists()
  assert (agent_src_path / "not_ignored.txt").exists()

  # These should be ignored
  assert not (
      agent_src_path / "ignored_by_git.txt"
  ).exists(), "Should respect .gitignore"
  assert not (
      agent_src_path / "ignored_by_gcloud.txt"
  ).exists(), "Should respect .gcloudignore"
  assert not (
      agent_src_path / "ignored_rooted.txt"
  ).exists(), "Should respect root-anchored (leading slash) patterns"


def test_to_cloud_run_excludes_local_adk_storage(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
  """Test that the local .adk folder is never copied into the image."""
  agent_dir = tmp_path / "agent"
  agent_dir.mkdir()
  (agent_dir / "agent.py").write_text("# agent")
  (agent_dir / "__init__.py").write_text("")
  dot_adk_dir = agent_dir / ".adk"
  (dot_adk_dir / "artifacts").mkdir(parents=True)
  (dot_adk_dir / "session.db").write_text("local sessions")
  (dot_adk_dir / "artifacts" / "upload.txt").write_text("user upload")
  # Single-character names collide with the characters of ".adk/" and must be
  # kept.
  for name in ["a", "d", "k"]:
    (agent_dir / name).write_text("keep")

  temp_deploy_dir = tmp_path / "temp_deploy"

  # Mock subprocess.run to avoid actual gcloud call
  monkeypatch.setattr(subprocess, "run", mock.Mock())
  # Mock shutil.rmtree to keep the temp folder for verification
  monkeypatch.setattr(
      shutil,
      "rmtree",
      lambda path, **kwargs: None
      if "temp_deploy" in str(path)
      else shutil.rmtree(path, **kwargs),
  )

  cli_deploy.run(
      agent_folder=str(agent_dir),
      provider="cloud_run",
      project="proj",
      region="us-central1",
      service_name="svc",
      app_name="app",
      temp_folder=str(temp_deploy_dir),
      port=8080,
      trace_to_cloud=False,
      otel_to_cloud=False,
      with_ui=False,
      log_level="info",
      verbosity="info",
      adk_version="1.0.0",
  )

  agent_src_path = temp_deploy_dir / "agents" / "app"

  assert (agent_src_path / "agent.py").exists()
  assert not (
      agent_src_path / ".adk"
  ).exists(), "Should not copy local .adk storage into the image"

  for name in ["a", "d", "k"]:
    assert (
        agent_src_path / name
    ).exists(), f"Should not drop a file named {name!r}"


def test_to_agent_engine_respects_multiple_ignore_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
  """Test that to_agent_engine respects .gitignore, .gcloudignore and .ae_ignore."""
  # We need to be in the project dir for to_agent_engine
  project_dir = tmp_path / "project"
  project_dir.mkdir()
  monkeypatch.chdir(project_dir)

  agent_dir = project_dir / "my_agent"
  agent_dir.mkdir()
  (agent_dir / "agent.py").write_text("root_agent = None")
  (agent_dir / "__init__.py").write_text("from . import agent")
  (agent_dir / "ignored_by_git.txt").write_text("ignored")
  (agent_dir / "ignored_by_ae.txt").write_text("ignored")

  (agent_dir / ".gitignore").write_text("ignored_by_git.txt\n")
  (agent_dir / ".ae_ignore").write_text("ignored_by_ae.txt\n")

  # Mock agentplatform.Client and other things to avoid network/complex setup.
  # The created agent runtime must expose a realistic resource name so the
  # downstream console-URL formatting does not choke on a bare Mock.
  mock_client = mock.Mock()
  mock_client.runtimes.create.return_value.api_resource.name = (
      "projects/proj/locations/us-central1/reasoningEngines/123"
  )
  monkeypatch.setattr(
      "agentplatform.Client", mock.Mock(return_value=mock_client)
  )
  # Mock shutil.rmtree to keep the temp folder for verification
  original_rmtree = shutil.rmtree

  def mock_rmtree(path, **kwargs):
    if "_tmp" in str(path):
      return None
    return original_rmtree(path, **kwargs)

  monkeypatch.setattr(shutil, "rmtree", mock_rmtree)

  cli_deploy.to_agent_engine(
      agent_folder=str(agent_dir),
      staging_bucket="gs://test",
      adk_app="adk_app",
      # Pass project/region explicitly so the function does not fall back to
      # the interactive `gcloud auth application-default login` onboarding flow,
      # which fails on CI runners without Application Default Credentials.
      project="proj",
      region="us-central1",
      adk_version="1.0.0",
  )
  mock_client.runtimes.create.assert_called_once()

  # Find the temp folder created by to_agent_engine
  temp_folders = [
      d for d in project_dir.iterdir() if d.is_dir() and "_tmp" in d.name
  ]
  assert len(temp_folders) == 1
  agent_src_path = temp_folders[0]

  copied_agent_dir = agent_src_path / "agents" / "my_agent"
  assert (copied_agent_dir / "agent.py").exists()
  assert not (
      copied_agent_dir / "ignored_by_git.txt"
  ).exists(), "Should respect .gitignore"
  assert not (
      copied_agent_dir / "ignored_by_ae.txt"
  ).exists(), "Should respect .ae_ignore"


def test_to_gke_respects_ignore_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
  """Test that to_gke respects ignore files."""
  agent_dir = tmp_path / "agent"
  agent_dir.mkdir()
  (agent_dir / "agent.py").write_text("# agent")
  (agent_dir / "__init__.py").write_text("")
  (agent_dir / "ignored.txt").write_text("ignored")
  (agent_dir / ".gitignore").write_text("ignored.txt\n")

  temp_deploy_dir = tmp_path / "temp_deploy"

  # Mock subprocess.run to avoid actual gcloud call
  mock_run = mock.Mock()
  mock_run.return_value.stdout = "deployment created"
  monkeypatch.setattr(subprocess, "run", mock_run)
  # Mock shutil.rmtree to keep the temp folder for verification
  monkeypatch.setattr(
      shutil,
      "rmtree",
      lambda path, **kwargs: None
      if "temp_deploy" in str(path)
      else shutil.rmtree(path, **kwargs),
  )

  cli_deploy.to_gke(
      agent_folder=str(agent_dir),
      project="proj",
      region="us-central1",
      cluster_name="cluster",
      service_name="svc",
      app_name="app",
      temp_folder=str(temp_deploy_dir),
      port=8080,
      trace_to_cloud=False,
      otel_to_cloud=False,
      with_ui=False,
      log_level="info",
      adk_version="1.0.0",
  )

  agent_src_path = temp_deploy_dir / "agents" / "app"

  assert (agent_src_path / "agent.py").exists()
  assert not (
      agent_src_path / "ignored.txt"
  ).exists(), "Should respect .gitignore"


def test_ignore_patterns_match_leading_double_star_in_any_directory(
    tmp_path: Path,
) -> None:
  """A leading '**/' matches at any depth, as in .gitignore."""
  agent_dir = tmp_path / "agent"
  (agent_dir / "node_modules" / "pkg").mkdir(parents=True)
  (agent_dir / "node_modules" / "pkg" / "index.js").write_text("ignored")
  (agent_dir / "tools" / "__pycache__").mkdir(parents=True)
  (agent_dir / "tools" / "__pycache__" / "tool.pyc").write_text("ignored")
  (agent_dir / "tools" / "tool.py").write_text("keep")
  (agent_dir / "agent.py").write_text("keep")
  (agent_dir / ".gitignore").write_text(
      "**/node_modules\n**/__pycache__/\n/**/*.log\n"
  )
  (agent_dir / "tools" / "debug.log").write_text("ignored")

  copy_dir = tmp_path / "copy"
  shutil.copytree(
      agent_dir,
      copy_dir,
      ignore=cli_deploy._get_ignore_patterns_func(str(agent_dir)),
  )

  assert (copy_dir / "agent.py").exists()
  assert (copy_dir / "tools" / "tool.py").exists()
  assert not (copy_dir / "node_modules").exists()
  assert not (copy_dir / "tools" / "__pycache__").exists()
  assert not (copy_dir / "tools" / "debug.log").exists()
