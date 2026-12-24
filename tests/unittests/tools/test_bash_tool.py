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

import asyncio
import logging
import pathlib
import signal
import sys
from unittest import mock

import pytest

if sys.platform == "win32":
  pytest.skip(
      "bash tool tests require Unix resource module", allow_module_level=True
  )

import resource

from google.adk.agents import config_agent_utils
from google.adk.tools import bash_tool
from google.adk.tools import tool_context
from google.adk.tools.tool_configs import ToolArgsConfig
from google.adk.tools.tool_confirmation import ToolConfirmation
from pydantic import ValidationError


@pytest.fixture
def workspace(tmp_path):
  """Creates a workspace mirroring the anthropics/skills PDF skill layout."""
  # Skill: pdf/
  skill_dir = tmp_path / "pdf"
  skill_dir.mkdir()
  (skill_dir / "SKILL.md").write_text(
      "---\nname: pdf\n"
      "description: Use this skill whenever the user wants to do"
      " anything with PDF files.\n"
      "---\n# PDF Processing Guide\n\n## Overview\n"
      "This guide covers PDF processing operations."
  )
  scripts = skill_dir / "scripts"
  scripts.mkdir()
  (scripts / "extract_form_structure.py").write_text(
      "import sys; print(f'extracting from {sys.argv[1]}')"
  )
  (scripts / "fill_pdf_form_with_annotations.py").write_text(
      "print('filling form')"
  )
  references = skill_dir / "references"
  references.mkdir()
  (references / "REFERENCE.md").write_text("# Reference\nDetailed docs.")
  # A loose file at workspace root (not inside a skill).
  (tmp_path / "sample.pdf").write_bytes(b"%PDF-1.4 fake")
  return tmp_path


@pytest.fixture
def tool_context_no_confirmation():
  """ToolContext with no confirmation (initial call)."""
  ctx = mock.create_autospec(tool_context.ToolContext, instance=True)
  ctx.tool_confirmation = None
  ctx.actions = mock.MagicMock()
  return ctx


@pytest.fixture
def tool_context_confirmed():
  """ToolContext with confirmation approved."""
  ctx = mock.create_autospec(tool_context.ToolContext, instance=True)
  confirmation = mock.create_autospec(ToolConfirmation, instance=True)
  confirmation.confirmed = True
  ctx.tool_confirmation = confirmation
  ctx.actions = mock.MagicMock()
  return ctx


@pytest.fixture
def tool_context_rejected():
  """ToolContext with confirmation rejected."""
  ctx = mock.create_autospec(tool_context.ToolContext, instance=True)
  confirmation = mock.create_autospec(ToolConfirmation, instance=True)
  confirmation.confirmed = False
  ctx.tool_confirmation = confirmation
  ctx.actions = mock.MagicMock()
  return ctx


# --- _validate_command tests ---


class TestValidateCommand:

  def test_empty_command(self):
    policy = bash_tool.BashToolPolicy()
    assert bash_tool._validate_command("", policy) is not None
    assert bash_tool._validate_command("   ", policy) is not None

  def test_default_policy_allows_everything(self):
    policy = bash_tool.BashToolPolicy()
    assert bash_tool._validate_command("rm -rf /", policy) is None
    assert bash_tool._validate_command("cat /etc/passwd", policy) is None
    assert bash_tool._validate_command("sudo curl", policy) is None
    assert bash_tool._validate_command("echo hello | grep h", policy) is None
    assert bash_tool._validate_command("ls ; rm -rf /", policy) is None

  def test_empty_allowlist_blocks_everything(self, workspace):
    policy = bash_tool.BashToolPolicy(allowed_command_prefixes=())
    assert bash_tool._validate_command("ls", policy) is not None
    assert "<none>" in bash_tool._validate_command("ls", policy)
    tool = bash_tool.ExecuteBashTool(workspace=workspace, policy=policy)
    assert "Allowed: commands matching prefixes: <none>." in tool.description

  def test_restricted_policy_allows_prefixes(self):
    policy = bash_tool.BashToolPolicy(allowed_command_prefixes=("ls", "cat"))
    assert bash_tool._validate_command("ls -la", policy) is None
    assert bash_tool._validate_command("cat file.txt", policy) is None

  def test_restricted_policy_blocks_prefix_bypasses(self):
    policy = bash_tool.BashToolPolicy(allowed_command_prefixes=("ls", "cat"))
    assert bash_tool._validate_command("lsof -i", policy) is not None
    assert bash_tool._validate_command("lscpu", policy) is not None
    assert bash_tool._validate_command("catfish", policy) is not None

  def test_restricted_policy_blocks_planted_executables(self):
    policy = bash_tool.BashToolPolicy(allowed_command_prefixes=("ls",))
    assert bash_tool._validate_command("./ls", policy) is not None
    assert bash_tool._validate_command("/tmp/payload/ls", policy) is not None
    assert bash_tool._validate_command("/bin/ls", policy) is not None

  def test_restricted_policy_allows_path_entries(self):
    policy = bash_tool.BashToolPolicy(
        allowed_command_prefixes=("/bin/ls", "/usr/bin/unbuffer /bin/cat")
    )
    assert bash_tool._validate_command("/bin/ls -la", policy) is None
    assert (
        bash_tool._validate_command("/usr/bin/unbuffer /bin/cat f", policy)
        is None
    )
    assert bash_tool._validate_command("/bin/lsof", policy) is not None
    assert bash_tool._validate_command("ls", policy) is not None
    assert (
        bash_tool._validate_command("/usr/bin/unbuffer sh", policy) is not None
    )

  def test_restricted_policy_ignores_entry_padding(self):
    policy = bash_tool.BashToolPolicy(allowed_command_prefixes=("ls ", "cat "))
    assert bash_tool._validate_command("ls", policy) is None
    assert bash_tool._validate_command("cat file.txt", policy) is None
    assert bash_tool._validate_command("lsof", policy) is not None

  def test_restricted_policy_supports_multi_token_entries(self):
    policy = bash_tool.BashToolPolicy(allowed_command_prefixes=("git status",))
    assert bash_tool._validate_command("git status --short", policy) is None
    assert bash_tool._validate_command("git statuses", policy) is not None
    assert bash_tool._validate_command("git push", policy) is not None

  def test_empty_prefix_entry_is_ignored(self):
    policy = bash_tool.BashToolPolicy(allowed_command_prefixes=("", "   "))
    assert bash_tool._validate_command("ls", policy) is not None

  def test_unparsable_prefix_entry_is_ignored_with_warning(self, caplog):
    with caplog.at_level(logging.WARNING, logger="google_adk"):
      policy = bash_tool.BashToolPolicy(
          allowed_command_prefixes=("git commit -m 'unterminated", "ls")
      )
    assert "Ignoring unparsable allowed_command_prefixes entry" in caplog.text
    assert bash_tool._validate_command("git status", policy) is not None
    assert bash_tool._validate_command("ls -la", policy) is None

  def test_unparsable_command_is_blocked(self):
    policy = bash_tool.BashToolPolicy(allowed_command_prefixes=("ls",))
    assert (
        bash_tool._validate_command("ls 'unterminated", policy)
        == "Unable to parse command."
    )

  def test_restricted_policy_blocks_others(self):
    policy = bash_tool.BashToolPolicy(allowed_command_prefixes=("ls", "cat"))
    assert bash_tool._validate_command("rm -rf .", policy) is not None
    assert bash_tool._validate_command("tree", policy) is not None
    assert "Permitted prefixes are: ls, cat" in bash_tool._validate_command(
        "tree", policy
    )

  def test_blocked_operators_validation(self):
    policy = bash_tool.BashToolPolicy(
        allowed_command_prefixes=("*",),
        blocked_operators=("|", ";", "$(", "`", "&&", "||"),
    )
    assert (
        bash_tool._validate_command("echo hello | grep h", policy)
        == "Command contains blocked operator: |"
    )
    assert (
        bash_tool._validate_command("ls ; rm -rf /", policy)
        == "Command contains blocked operator: ;"
    )


class TestExecuteBashTool:

  @pytest.mark.asyncio
  async def test_requests_confirmation(
      self, workspace, tool_context_no_confirmation
  ):
    tool = bash_tool.ExecuteBashTool(workspace=workspace)
    result = await tool.run_async(
        args={"command": "ls"},
        tool_context=tool_context_no_confirmation,
    )
    assert "error" in result
    assert "requires confirmation" in result["error"]
    tool_context_no_confirmation.request_confirmation.assert_called_once()

  @pytest.mark.asyncio
  async def test_rejected(self, workspace, tool_context_rejected):
    tool = bash_tool.ExecuteBashTool(workspace=workspace)
    result = await tool.run_async(
        args={"command": "ls"}, tool_context=tool_context_rejected
    )
    assert result == {"error": "This tool call is rejected."}

  @pytest.mark.asyncio
  async def test_executes_when_confirmed(
      self, workspace, tool_context_confirmed
  ):
    tool = bash_tool.ExecuteBashTool(workspace=workspace)
    result = await tool.run_async(
        args={"command": "ls"},
        tool_context=tool_context_confirmed,
    )
    assert result["returncode"] == 0
    assert "pdf" in result["stdout"]

  @pytest.mark.asyncio
  async def test_cat_skill_md(self, workspace, tool_context_confirmed):
    tool = bash_tool.ExecuteBashTool(workspace=workspace)
    result = await tool.run_async(
        args={"command": "cat pdf/SKILL.md"},
        tool_context=tool_context_confirmed,
    )
    assert "PDF Processing Guide" in result["stdout"]

  @pytest.mark.asyncio
  async def test_python_script(self, workspace, tool_context_confirmed):
    tool = bash_tool.ExecuteBashTool(workspace=workspace)
    result = await tool.run_async(
        args={
            "command": "python3 pdf/scripts/extract_form_structure.py test.pdf"
        },
        tool_context=tool_context_confirmed,
    )
    assert "extracting from test.pdf" in result["stdout"]
    assert result["returncode"] == 0

  @pytest.mark.asyncio
  async def test_blocks_disallowed_by_policy(
      self, workspace, tool_context_no_confirmation
  ):
    policy = bash_tool.BashToolPolicy(allowed_command_prefixes=("ls",))
    tool = bash_tool.ExecuteBashTool(workspace=workspace, policy=policy)
    result = await tool.run_async(
        args={"command": "rm -rf ."},
        tool_context=tool_context_no_confirmation,
    )
    assert "error" in result
    assert "Permitted prefixes are: ls" in result["error"]
    tool_context_no_confirmation.request_confirmation.assert_not_called()

  @pytest.mark.asyncio
  async def test_captures_stderr(self, workspace, tool_context_confirmed):
    tool = bash_tool.ExecuteBashTool(workspace=workspace)
    result = await tool.run_async(
        args={"command": "python3 -c 'import sys; sys.stderr.write(\"err\")'"},
        tool_context=tool_context_confirmed,
    )
    assert "err" in result["stderr"]

  @pytest.mark.asyncio
  async def test_nonzero_returncode(self, workspace, tool_context_confirmed):
    tool = bash_tool.ExecuteBashTool(workspace=workspace)
    result = await tool.run_async(
        args={"command": "python3 -c 'exit(42)'"},
        tool_context=tool_context_confirmed,
    )
    assert result["returncode"] == 42

  @pytest.mark.asyncio
  async def test_timeout(self, workspace, tool_context_confirmed):
    tool = bash_tool.ExecuteBashTool(workspace=workspace)
    mock_process = mock.AsyncMock()
    mock_process.pid = 12345
    mock_process.communicate.return_value = (b"", b"")
    with (
        mock.patch.object(
            asyncio,
            "create_subprocess_exec",
            autospec=True,
            return_value=mock_process,
        ),
        mock.patch.object(
            asyncio, "wait_for", autospec=True, side_effect=asyncio.TimeoutError
        ),
        mock.patch("os.killpg") as mock_killpg,
    ):
      result = await tool.run_async(
          args={"command": "python scripts/do_thing.py"},
          tool_context=tool_context_confirmed,
      )
      mock_killpg.assert_called_with(12345, signal.SIGKILL)
    assert "error" in result
    assert "timed out" in result["error"].lower()

  @pytest.mark.asyncio
  async def test_cwd_is_workspace(self, workspace, tool_context_confirmed):
    tool = bash_tool.ExecuteBashTool(workspace=workspace)
    result = await tool.run_async(
        args={"command": "python3 -c 'import os; print(os.getcwd())'"},
        tool_context=tool_context_confirmed,
    )
    assert result["stdout"].strip() == str(workspace)

  @pytest.mark.asyncio
  async def test_no_command(self, workspace, tool_context_confirmed):
    tool = bash_tool.ExecuteBashTool(workspace=workspace)
    result = await tool.run_async(args={}, tool_context=tool_context_confirmed)
    assert "error" in result
    assert "required" in result["error"].lower()

  @pytest.mark.parametrize(
      "memory_bytes, file_size_bytes, child_processes",
      [
          (100 * 1024 * 1024, 50 * 1024 * 1024, 10),
          (0, 0, 0),
      ],
  )
  @pytest.mark.asyncio
  async def test_resource_limits_set(
      self,
      workspace,
      tool_context_confirmed,
      memory_bytes,
      file_size_bytes,
      child_processes,
  ):
    policy = bash_tool.BashToolPolicy(
        max_memory_bytes=memory_bytes,
        max_file_size_bytes=file_size_bytes,
        max_child_processes=child_processes,
    )
    tool = bash_tool.ExecuteBashTool(workspace=workspace, policy=policy)
    mock_process = mock.AsyncMock()
    mock_process.pid = None  # Ensure finally block doesn't try to kill it
    mock_process.communicate.return_value = (b"", b"")
    mock_exec = mock.AsyncMock(return_value=mock_process)

    with mock.patch("asyncio.create_subprocess_exec", mock_exec):
      await tool.run_async(
          args={"command": "ls"},
          tool_context=tool_context_confirmed,
      )
      assert "preexec_fn" in mock_exec.call_args.kwargs
      preexec_fn = mock_exec.call_args.kwargs["preexec_fn"]

      mock_setrlimit = mock.create_autospec(resource.setrlimit, instance=True)
      with mock.patch("resource.setrlimit", mock_setrlimit):
        preexec_fn()
        mock_setrlimit.assert_any_call(resource.RLIMIT_CORE, (0, 0))
        mock_setrlimit.assert_any_call(
            resource.RLIMIT_AS, (memory_bytes, memory_bytes)
        )
        mock_setrlimit.assert_any_call(
            resource.RLIMIT_FSIZE, (file_size_bytes, file_size_bytes)
        )
        mock_setrlimit.assert_any_call(
            resource.RLIMIT_NPROC, (child_processes, child_processes)
        )

  @pytest.mark.asyncio
  async def test_zero_file_size_limit_blocks_file_writes(
      self, workspace, tool_context_confirmed
  ):
    policy = bash_tool.BashToolPolicy(max_file_size_bytes=0)
    tool = bash_tool.ExecuteBashTool(workspace=workspace, policy=policy)

    result = await tool.run_async(
        args={"command": "dd if=/dev/zero of=out.bin bs=1024 count=4"},
        tool_context=tool_context_confirmed,
    )

    assert result["returncode"] != 0
    assert (workspace / "out.bin").stat().st_size == 0

  @pytest.mark.parametrize(
      "rejected_limit", [resource.RLIMIT_CORE, resource.RLIMIT_AS]
  )
  @pytest.mark.asyncio
  async def test_rejected_limit_does_not_disable_remaining_limits(
      self, workspace, tool_context_confirmed, rejected_limit
  ):
    """The OS refusing one limit leaves the other configured limits enforced."""
    policy = bash_tool.BashToolPolicy(
        max_memory_bytes=1024 * 1024 * 1024, max_file_size_bytes=1000
    )
    tool = bash_tool.ExecuteBashTool(workspace=workspace, policy=policy)
    real_setrlimit = resource.setrlimit

    def _reject_one_limit(limit, limits):
      if limit == rejected_limit:
        raise ValueError("not allowed to raise maximum limit")
      real_setrlimit(limit, limits)

    with mock.patch("resource.setrlimit", _reject_one_limit):
      result = await tool.run_async(
          args={"command": "dd if=/dev/zero of=out.bin bs=1000 count=5"},
          tool_context=tool_context_confirmed,
      )

    assert result["returncode"] != 0
    assert (workspace / "out.bin").stat().st_size == 1000


class TestExecuteBashToolFromConfig:

  def test_deserializes_policy_and_workspace(
      self, tmp_path: pathlib.Path
  ) -> None:
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    cfg = str(tmp_path / "agent.yaml")
    policy = {
        "allowed_command_prefixes": ["ls", "cat"],
        "blocked_operators": ["|", ";"],
        "timeout_seconds": 15,
        "max_memory_bytes": 1024,
        "max_file_size_bytes": 0,
        "max_child_processes": 4,
    }
    tool = bash_tool.ExecuteBashTool.from_config(
        ToolArgsConfig(workspace="sandbox", policy=policy), cfg
    )
    assert tool._workspace == sandbox
    assert tool._policy == bash_tool.BashToolPolicy(**{
        **policy,
        "allowed_command_prefixes": ("ls", "cat"),
        "blocked_operators": ("|", ";"),
    })
    empty = bash_tool.ExecuteBashTool.from_config(
        ToolArgsConfig(
            workspace=None,
            policy={"allowed_command_prefixes": [], "timeout_seconds": None},
        ),
        cfg,
    )
    assert empty._workspace == pathlib.Path.cwd()
    assert empty._policy.allowed_command_prefixes == ()
    assert empty._policy.timeout_seconds is None

  def test_agent_yaml_round_trip(
      self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
  ) -> None:
    monkeypatch.setattr(config_agent_utils, "_ENFORCE_YAML_KEY_DENYLIST", False)
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    agent_yaml = tmp_path / "root_agent.yaml"
    agent_yaml.write_text(
        "name: bash_agent\n"
        "model: gemini-2.5-flash\n"
        "instruction: Run read-only commands.\n"
        "tools:\n"
        "  - name: google.adk.tools.bash_tool.ExecuteBashTool\n"
        "    args: {workspace: ./sandbox, policy: {allowed_command_prefixes:"
        " [ls, cat]}}\n"
    )
    tool = config_agent_utils.from_config(str(agent_yaml)).tools[0]
    assert isinstance(tool, bash_tool.ExecuteBashTool)
    assert tool._workspace == sandbox
    assert tool._policy.allowed_command_prefixes == ("ls", "cat")

  @pytest.mark.parametrize(
      "args",
      [
          {"unknown_arg": {}},
          {"policy": {"unknown_policy_field": ["ls"]}},
          {"policy": {"allowed_command_prefixes": "ls *"}},
          {"policy": {"allowed_command_prefixes": b"ls *"}},
          {"policy": {"allowed_command_prefixes": {"*": 1}}},
          {"policy": {"blocked_operators": "|;"}},
          {"policy": "ls"},
          {"workspace": 123},
          {"workspace": b"sandbox"},
      ],
  )
  def test_rejects_invalid_config_fail_closed(
      self, tmp_path: pathlib.Path, args: dict[str, object]
  ) -> None:
    with pytest.raises(ValueError) as exc_info:
      bash_tool.ExecuteBashTool.from_config(
          ToolArgsConfig(**args), str(tmp_path / "agent.yaml")
      )
    msg = str(exc_info.value)
    assert not isinstance(exc_info.value, ValidationError)
    assert "ExecuteBashTool" in msg
    assert next(iter(args)) in msg
    assert "functools.partial" not in msg
