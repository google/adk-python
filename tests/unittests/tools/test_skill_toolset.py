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
import base64
import collections
import json
import logging
from pathlib import Path
from pathlib import PurePosixPath
import re
import shlex
import sys
from unittest import mock

from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.agents.sequential_agent import SequentialAgent
from google.adk.artifacts.in_memory_artifact_service import InMemoryArtifactService
from google.adk.code_executors.base_code_executor import BaseCodeExecutor
from google.adk.code_executors.code_execution_utils import CodeExecutionResult
from google.adk.code_executors.unsafe_local_code_executor import UnsafeLocalCodeExecutor
from google.adk.environment import BaseEnvironment
from google.adk.environment import ExecutionResult
from google.adk.environment import LocalEnvironment
from google.adk.features import FeatureName
from google.adk.features._feature_registry import temporary_feature_override
from google.adk.models import _transient_user_content
from google.adk.models import llm_request as llm_request_model
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.skills import models
from google.adk.telemetry import _instrumentation
from google.adk.tools import skill_toolset
from google.adk.tools import tool_context
from google.adk.tools.tool_context import ToolContext
from google.adk.workflow import node
from google.genai import types
import pytest


@pytest.fixture(name="mock_skill1_frontmatter")
def _mock_skill1_frontmatter():
  """Fixture for skill1 frontmatter."""
  frontmatter = mock.create_autospec(models.Frontmatter, instance=True)
  frontmatter.name = "skill1"
  frontmatter.description = "Skill 1 description"
  frontmatter.allowed_tools = ["test_tool"]
  frontmatter.metadata = {}
  frontmatter.model_dump.return_value = {
      "name": "skill1",
      "description": "Skill 1 description",
  }
  return frontmatter


@pytest.fixture(name="mock_skill1")
def _mock_skill1(mock_skill1_frontmatter):
  """Fixture for skill1."""
  skill = mock.create_autospec(models.Skill, instance=True)
  skill.name = "skill1"
  skill.description = "Skill 1 description"
  skill.instructions = "instructions for skill1"
  skill.frontmatter = mock_skill1_frontmatter
  skill.resources = mock.MagicMock(
      spec=[
          "get_reference",
          "get_asset",
          "get_script",
          "list_references",
          "list_assets",
          "list_scripts",
      ]
  )
  skill._uri = "file:/mydir"

  def get_ref(name):
    if name == "ref1.md":
      return "ref content 1"
    if name == "doc.pdf":
      return b"fake pdf content"
    return None

  def get_asset(name):
    if name == "asset1.txt":
      return "asset content 1"
    if name == "image.png":
      return b"fake image content"
    return None

  def get_script(name):
    if name == "setup.sh":
      return models.Script(src="echo setup")
    if name == "run.py":
      return models.Script(src="print('hello')")
    if name == "build.rb":
      return models.Script(src="puts 'hello'")
    return None

  skill.resources.get_reference.side_effect = get_ref
  skill.resources.get_asset.side_effect = get_asset
  skill.resources.get_script.side_effect = get_script
  skill.resources.list_references.return_value = ["ref1.md", "doc.pdf"]
  skill.resources.list_assets.return_value = ["asset1.txt", "image.png"]
  skill.resources.list_scripts.return_value = [
      "setup.sh",
      "run.py",
      "build.rb",
  ]
  return skill


@pytest.fixture(name="mock_skill2_frontmatter")
def _mock_skill2_frontmatter():
  """Fixture for skill2 frontmatter."""
  frontmatter = mock.create_autospec(models.Frontmatter, instance=True)
  frontmatter.name = "skill2"
  frontmatter.description = "Skill 2 description"
  frontmatter.allowed_tools = []
  frontmatter.metadata = {}
  frontmatter.model_dump.return_value = {
      "name": "skill2",
      "description": "Skill 2 description",
  }
  return frontmatter


@pytest.fixture(name="mock_skill2")
def _mock_skill2(mock_skill2_frontmatter):
  """Fixture for skill2."""
  skill = mock.create_autospec(models.Skill, instance=True)
  skill.name = "skill2"
  skill.description = "Skill 2 description"
  skill.instructions = "instructions for skill2"
  skill.frontmatter = mock_skill2_frontmatter
  skill.resources = mock.MagicMock(
      spec=[
          "get_reference",
          "get_asset",
          "get_script",
          "list_references",
          "list_assets",
          "list_scripts",
      ]
  )
  skill._uri = "gs://my-bucket/skill"

  def get_ref(name):
    if name == "ref2.md":
      return "ref content 2"
    return None

  def get_asset(name):
    if name == "asset2.txt":
      return "asset content 2"
    return None

  skill.resources.get_reference.side_effect = get_ref
  skill.resources.get_asset.side_effect = get_asset
  skill.resources.list_references.return_value = ["ref2.md"]
  skill.resources.list_assets.return_value = ["asset2.txt"]
  skill.resources.list_scripts.return_value = []
  return skill


@pytest.fixture
def tool_context_instance():
  """Fixture for tool context."""
  ctx = mock.create_autospec(tool_context.ToolContext, instance=True)
  ctx._invocation_context = mock.MagicMock()
  ctx._invocation_context.agent = mock.MagicMock()
  ctx._invocation_context.agent.name = "test_agent"
  ctx._invocation_context.agent_states = {}
  ctx.agent_name = "test_agent"
  return ctx


# SkillToolset tests
def test_get_skill(mock_skill1, mock_skill2):
  toolset = skill_toolset.SkillToolset([mock_skill1, mock_skill2])
  assert toolset._get_skill("skill1") == mock_skill1
  assert toolset._get_skill("nonexistent") is None


def test_list_skills(mock_skill1, mock_skill2):
  toolset = skill_toolset.SkillToolset([mock_skill1, mock_skill2])
  skills = toolset._list_skills()
  assert len(skills) == 2
  assert mock_skill1 in skills
  assert mock_skill2 in skills


def test_clone_with_updated_skills(mock_skill1, mock_skill2):
  """Tests that the skills are updated but other properties are retained."""
  mock_skill3 = mock.create_autospec(models.Skill, instance=True)
  mock_skill3.name = "skill3"

  mock_tool = mock.create_autospec(skill_toolset.BaseTool, instance=True)
  mock_tool.name = "my_tool"

  registry = mock.create_autospec(skill_toolset.SkillRegistry, instance=True)

  executor = _make_mock_executor()

  toolset = skill_toolset.SkillToolset(
      [mock_skill1, mock_skill2],
      registry=registry,
      code_executor=executor,
      script_timeout=42,
      save_output_artifacts=True,
      additional_tools=[mock_tool],
  )

  new_toolset = toolset.clone_with_updated_skills([mock_skill3])

  # Verify new skill is present and old ones are gone
  skills = new_toolset._list_skills()
  assert len(skills) == 1
  assert skills[0] == mock_skill3

  # Verify properties are retained
  assert new_toolset._registry is registry
  assert new_toolset._code_executor is executor
  assert new_toolset._script_timeout == 42
  assert new_toolset._save_output_artifacts is True
  assert "my_tool" in new_toolset._provided_tools_by_name


@pytest.mark.asyncio
async def test_clone_with_updated_skills_keeps_filter_and_prefix(
    mock_skill1, tool_context_instance
):
  """The clone exposes the same tools, under the same names, as the original."""
  mock_skill2 = mock.create_autospec(models.Skill, instance=True)
  mock_skill2.name = "skill2"
  mock_skill2.resources = models.Resources()

  toolset = skill_toolset.SkillToolset(
      [mock_skill1],
      tool_name_prefix="acme",
      tool_filter=["list_skills"],
  )

  new_toolset = toolset.clone_with_updated_skills([mock_skill2])

  assert new_toolset.tool_name_prefix == "acme"
  assert new_toolset.tool_filter == ["list_skills"]

  original_names = [
      t.name for t in await toolset.get_tools(tool_context_instance)
  ]
  clone_names = [
      t.name for t in await new_toolset.get_tools(tool_context_instance)
  ]
  assert clone_names == original_names == ["list_skills"]


@pytest.mark.asyncio
async def test_clone_with_updated_skills_keeps_discovery_mode(
    mock_skill1, mock_skill2, tool_context_instance
):
  """The clone stays in EAGER mode, so list_skills stays hidden."""
  toolset = skill_toolset.SkillToolset(
      [mock_skill1],
      discovery_mode=skill_toolset.SkillDiscoveryMode.EAGER,
  )

  new_toolset = toolset.clone_with_updated_skills([mock_skill1, mock_skill2])

  original_names = [
      t.name for t in await toolset.get_tools(tool_context_instance)
  ]
  clone_names = [
      t.name for t in await new_toolset.get_tools(tool_context_instance)
  ]
  assert "list_skills" not in original_names
  assert clone_names == original_names


def test_init_accepts_environment(mock_skill1):
  """SkillToolset stores the provided environment."""
  mock_env = mock.create_autospec(BaseEnvironment, instance=True)

  toolset = skill_toolset.SkillToolset([mock_skill1], environment=mock_env)

  assert toolset._env is mock_env


def test_init_accepts_skills_folder(mock_skill1):
  """SkillToolset stores and returns the provided skills_folder."""
  mock_env = mock.create_autospec(BaseEnvironment, instance=True)
  toolset = skill_toolset.SkillToolset(
      [mock_skill1], environment=mock_env, skills_folder=Path("/custom/skills")
  )
  assert toolset.skills_folder == Path("/custom/skills")


def test_init_raises_when_skills_folder_provided_without_environment(
    mock_skill1,
):
  """SkillToolset raises ValueError when skills_folder is provided without environment."""
  with pytest.raises(
      ValueError, match="Cannot specify skills_folder without an environment"
  ):
    skill_toolset.SkillToolset(
        [mock_skill1], skills_folder=Path("/custom/skills")
    )


def test_skills_folder_defaults_to_environment(mock_skill1):
  """SkillToolset defaults skills_folder to environment working_dir / 'skills'."""
  mock_env = mock.create_autospec(BaseEnvironment, instance=True)
  type(mock_env).working_dir = mock.PropertyMock(
      return_value=Path("/workspace")
  )

  toolset = skill_toolset.SkillToolset([mock_skill1], environment=mock_env)
  assert toolset.skills_folder == Path("/workspace/skills")


def test_init_raises_when_both_executor_and_environment_provided(mock_skill1):
  """SkillToolset raises ValueError when both code_executor and environment are provided."""
  mock_executor = _make_mock_executor()
  mock_env = mock.create_autospec(BaseEnvironment, instance=True)

  with pytest.raises(
      ValueError, match="Cannot have both code_executor and environment"
  ):
    skill_toolset.SkillToolset(
        [mock_skill1], code_executor=mock_executor, environment=mock_env
    )


@pytest.mark.asyncio
async def test_get_tools(mock_skill1, mock_skill2):
  toolset = skill_toolset.SkillToolset([mock_skill1, mock_skill2])
  tools = await toolset.get_tools()
  assert len(tools) == 4
  assert isinstance(tools[0], skill_toolset.ListSkillsTool)
  assert isinstance(tools[1], skill_toolset.LoadSkillTool)
  assert isinstance(tools[2], skill_toolset.LoadSkillResourceTool)
  assert isinstance(tools[3], skill_toolset.RunSkillScriptTool)


@pytest.mark.asyncio
async def test_resolve_additional_tools_from_state_none(mock_skill1):
  toolset = skill_toolset.SkillToolset([mock_skill1])

  # Mock ReadonlyContext
  readonly_context = mock.create_autospec(ReadonlyContext, instance=True)
  readonly_context.agent_name = "test_agent"
  readonly_context.state.get.return_value = None

  result = await toolset._resolve_additional_tools_from_state(readonly_context)

  assert not result


@pytest.mark.asyncio
async def test_list_skills_tool(
    mock_skill1, mock_skill2, tool_context_instance
):
  toolset = skill_toolset.SkillToolset([mock_skill1, mock_skill2])
  tool = skill_toolset.ListSkillsTool(toolset)
  result = await tool.run_async(args={}, tool_context=tool_context_instance)
  assert "<available_skills>" in result
  assert "skill1" in result
  assert "skill2" in result


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "args, expected_result",
    [
        (
            {"skill_name": "skill1"},
            {
                "skill_name": "skill1",
                "instructions": "instructions for skill1",
                "frontmatter": {
                    "name": "skill1",
                    "description": "Skill 1 description",
                },
                "resources": [
                    "references/ref1.md",
                    "references/doc.pdf",
                    "assets/asset1.txt",
                    "assets/image.png",
                    "scripts/setup.sh",
                    "scripts/run.py",
                    "scripts/build.rb",
                ],
            },
        ),
        (
            {"skill_name": "nonexistent"},
            {
                "error": "Skill 'nonexistent' not found.",
                "error_code": "SKILL_NOT_FOUND",
            },
        ),
        (
            {},
            {
                "error": "Argument 'skill_name' is required.",
                "error_code": "INVALID_ARGUMENTS",
            },
        ),
    ],
)
async def test_load_skill_run_async(
    mock_skill1, tool_context_instance, args, expected_result
):
  toolset = skill_toolset.SkillToolset([mock_skill1])
  tool = skill_toolset.LoadSkillTool(toolset)
  result = await tool.run_async(args=args, tool_context=tool_context_instance)
  assert result == expected_result


@pytest.mark.asyncio
async def test_load_skill_run_async_omits_empty_resources(
    mock_skill1, tool_context_instance
):
  mock_skill1.resources.list_references.return_value = []
  mock_skill1.resources.list_assets.return_value = []
  mock_skill1.resources.list_scripts.return_value = []
  toolset = skill_toolset.SkillToolset([mock_skill1])
  tool = skill_toolset.LoadSkillTool(toolset)
  result = await tool.run_async(
      args={"skill_name": "skill1"}, tool_context=tool_context_instance
  )
  assert "resources" not in result


@pytest.mark.asyncio
async def test_load_skill_run_async_state_none(
    mock_skill1, tool_context_instance
):
  toolset = skill_toolset.SkillToolset([mock_skill1])
  tool = skill_toolset.LoadSkillTool(toolset)

  # Mock state to return None for the key
  state_key = "_adk_activated_skill_test_agent"
  tool_context_instance.state.get.return_value = None

  result = await tool.run_async(
      args={"skill_name": "skill1"}, tool_context=tool_context_instance
  )

  assert result["skill_name"] == "skill1"
  tool_context_instance.state.__setitem__.assert_called_with(
      state_key, ["skill1"]
  )


@pytest.mark.asyncio
async def test_load_skill_run_async_injects_state_when_opt_in(
    mock_skill1, mock_skill1_frontmatter, tool_context_instance
):
  mock_skill1.instructions = "Hello {user_name}!"
  mock_skill1_frontmatter.metadata = {"adk_inject_state": True}
  toolset = skill_toolset.SkillToolset([mock_skill1])
  tool = skill_toolset.LoadSkillTool(toolset)

  with mock.patch.object(
      skill_toolset.instructions_utils,
      "inject_session_state",
      autospec=True,
  ) as mock_inject:
    mock_inject.return_value = "Hello Alice!"
    result = await tool.run_async(
        args={"skill_name": "skill1"}, tool_context=tool_context_instance
    )

  mock_inject.assert_awaited_once()
  call_args = mock_inject.await_args
  assert call_args.args[0] == "Hello {user_name}!"
  assert result["instructions"] == "Hello Alice!"


@pytest.mark.asyncio
async def test_load_skill_run_async_skips_injection_when_opt_out(
    mock_skill1, mock_skill1_frontmatter, tool_context_instance
):
  mock_skill1.instructions = "Hello {user_name}!"
  mock_skill1_frontmatter.metadata = {"adk_inject_state": False}
  toolset = skill_toolset.SkillToolset([mock_skill1])
  tool = skill_toolset.LoadSkillTool(toolset)

  with mock.patch.object(
      skill_toolset.instructions_utils,
      "inject_session_state",
      autospec=True,
  ) as mock_inject:
    result = await tool.run_async(
        args={"skill_name": "skill1"}, tool_context=tool_context_instance
    )

  mock_inject.assert_not_called()
  assert result["instructions"] == "Hello {user_name}!"


@pytest.mark.asyncio
async def test_load_skill_run_async_skips_injection_when_metadata_absent(
    mock_skill1, tool_context_instance
):
  mock_skill1.instructions = "Hello {user_name}!"
  toolset = skill_toolset.SkillToolset([mock_skill1])
  tool = skill_toolset.LoadSkillTool(toolset)

  with mock.patch.object(
      skill_toolset.instructions_utils,
      "inject_session_state",
      autospec=True,
  ) as mock_inject:
    result = await tool.run_async(
        args={"skill_name": "skill1"}, tool_context=tool_context_instance
    )

  mock_inject.assert_not_called()
  assert result["instructions"] == "Hello {user_name}!"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "args, expected_result",
    [
        (
            {"skill_name": "skill1", "file_path": "references/ref1.md"},
            {
                "skill_name": "skill1",
                "file_path": "references/ref1.md",
                "content": "ref content 1",
            },
        ),
        (
            {"skill_name": "skill1", "file_path": "assets/asset1.txt"},
            {
                "skill_name": "skill1",
                "file_path": "assets/asset1.txt",
                "content": "asset content 1",
            },
        ),
        (
            {"skill_name": "skill1", "file_path": "references/doc.pdf"},
            {
                "skill_name": "skill1",
                "file_path": "references/doc.pdf",
                "status": (
                    "Binary file detected. The content has been injected into"
                    " the conversation history for you to analyze."
                ),
            },
        ),
        (
            {"skill_name": "skill1", "file_path": "assets/image.png"},
            {
                "skill_name": "skill1",
                "file_path": "assets/image.png",
                "status": (
                    "Binary file detected. The content has been injected into"
                    " the conversation history for you to analyze."
                ),
            },
        ),
        (
            {"skill_name": "skill1", "file_path": "scripts/setup.sh"},
            {
                "skill_name": "skill1",
                "file_path": "scripts/setup.sh",
                "content": "echo setup",
            },
        ),
        (
            {"skill_name": "nonexistent", "file_path": "references/ref1.md"},
            {
                "error": "Skill 'nonexistent' not found.",
                "error_code": "SKILL_NOT_FOUND",
            },
        ),
        # RESOURCE_NOT_FOUND is tested separately in
        # test_load_resource_first_missing_returns_soft_error because the
        # counter guard requires a real state dict (mock state.get() returns a
        # truthy MagicMock that int() coerces to 1, skipping the soft path).
        (
            {"skill_name": "skill1", "file_path": "invalid/path.txt"},
            {
                "error": (
                    "Path must start with 'references/', 'assets/',"
                    " or 'scripts/'."
                ),
                "error_code": "INVALID_RESOURCE_PATH",
            },
        ),
        (
            {"file_path": "references/ref1.md"},
            {
                "error": "Argument 'skill_name' is required.",
                "error_code": "INVALID_ARGUMENTS",
            },
        ),
        (
            {"skill_name": "skill1"},
            {
                "error": "Argument 'file_path' is required.",
                "error_code": "INVALID_ARGUMENTS",
            },
        ),
    ],
)
async def test_load_resource_run_async(
    mock_skill1, tool_context_instance, args, expected_result
):
  toolset = skill_toolset.SkillToolset([mock_skill1])
  tool = skill_toolset.LoadSkillResourceTool(toolset)
  result = await tool.run_async(args=args, tool_context=tool_context_instance)
  assert result == expected_result


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "resource_path, expected_mime, fake_content",
    [
        ("references/doc.pdf", "application/pdf", b"fake pdf content"),
        ("assets/image.png", "image/png", b"fake image content"),
    ],
)
async def test_load_resource_process_llm_request_binary(
    mock_skill1,
    tool_context_instance,
    resource_path,
    expected_mime,
    fake_content,
):
  toolset = skill_toolset.SkillToolset([mock_skill1])
  tool = skill_toolset.LoadSkillResourceTool(toolset)

  llm_req = mock.create_autospec(llm_request_model.LlmRequest, instance=True)

  part = types.Part.from_function_response(
      name=tool.name,
      response={
          "skill_name": "skill1",
          "file_path": resource_path,
          "status": (
              "Binary file detected. The content has been injected into the"
              " conversation history for you to analyze."
          ),
      },
  )
  content = types.Content(role="model", parts=[part])
  llm_req.contents = [content]

  await tool.process_llm_request(
      tool_context=tool_context_instance, llm_request=llm_req
  )

  assert len(llm_req.contents) == 2
  injected_content = llm_req.contents[1]
  assert injected_content.role == "user"
  assert len(injected_content.parts) == 2
  assert (
      f"The content of binary file '{resource_path}' is:"
      in injected_content.parts[0].text
  )
  assert injected_content.parts[1].inline_data.data == fake_content
  assert injected_content.parts[1].inline_data.mime_type == expected_mime


@pytest.mark.asyncio
async def test_load_resource_process_llm_request_binary_after_another_tool_appended(
    mock_skill1,
    tool_context_instance,
):
  """The binary resource is still attached after another tool appended content."""
  toolset = skill_toolset.SkillToolset([mock_skill1])
  tool = skill_toolset.LoadSkillResourceTool(toolset)

  part = types.Part.from_function_response(
      name=tool.name,
      response={
          "skill_name": "skill1",
          "file_path": "references/doc.pdf",
          "status": (
              "Binary file detected. The content has been injected into the"
              " conversation history for you to analyze."
          ),
      },
  )
  llm_req = llm_request_model.LlmRequest(
      contents=[types.Content(role="user", parts=[part])]
  )
  _transient_user_content.append_tool_content(
      llm_req,
      types.Content(
          role="user",
          parts=[
              types.Part.from_text(text="Artifact a.pdf is:"),
              types.Part.from_text(text="artifact body"),
          ],
      ),
  )

  await tool.process_llm_request(
      tool_context=tool_context_instance, llm_request=llm_req
  )

  assert len(llm_req.contents) == 3
  injected_content = llm_req.contents[-1]
  assert injected_content.role == "user"
  assert (
      injected_content.parts[0].text
      == "The content of binary file 'references/doc.pdf' is:"
  )
  assert injected_content.parts[1].inline_data.data == b"fake pdf content"
  assert injected_content.parts[1].inline_data.mime_type == "application/pdf"
  assert _transient_user_content.is_tool_appended_content(
      llm_req, injected_content
  )
  assert not _transient_user_content.is_transient_user_content(
      llm_req, injected_content
  )


@pytest.mark.asyncio
async def test_process_llm_request_with_list_skills_tool(
    mock_skill1, mock_skill2, tool_context_instance
):
  toolset = skill_toolset.SkillToolset([mock_skill1, mock_skill2])
  llm_req = mock.create_autospec(llm_request_model.LlmRequest, instance=True)

  await toolset.process_llm_request(
      tool_context=tool_context_instance, llm_request=llm_req
  )

  llm_req.append_instructions.assert_called_once_with(
      [skill_toolset.DEFAULT_SKILL_SYSTEM_INSTRUCTION]
  )


@pytest.mark.asyncio
async def test_process_llm_request_without_list_skills_tool(
    mock_skill1, mock_skill2, tool_context_instance
):
  toolset = skill_toolset.SkillToolset(
      [mock_skill1, mock_skill2],
      discovery_mode=skill_toolset.SkillDiscoveryMode.EAGER,
  )

  llm_req = mock.create_autospec(llm_request_model.LlmRequest, instance=True)

  await toolset.process_llm_request(
      tool_context=tool_context_instance, llm_request=llm_req
  )

  llm_req.append_instructions.assert_called_once()
  args, _ = llm_req.append_instructions.call_args
  instructions = args[0]
  assert len(instructions) == 2
  assert "NOT available: `list_skills`" in instructions[0]
  assert "<available_skills>" in instructions[1]
  assert "skill1" in instructions[1]
  assert "skill2" in instructions[1]


def test_duplicate_skill_name_raises(mock_skill1):
  skill_dup = mock.create_autospec(models.Skill, instance=True)
  skill_dup.name = "skill1"
  with pytest.raises(ValueError, match="Duplicate skill name"):
    skill_toolset.SkillToolset([mock_skill1, skill_dup])


@pytest.mark.asyncio
async def test_scripts_resource_not_found(mock_skill1):
  toolset = skill_toolset.SkillToolset([mock_skill1])
  tool = skill_toolset.LoadSkillResourceTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "scripts/nonexistent.sh"},
      tool_context=ctx,
  )
  assert result["error_code"] == "RESOURCE_NOT_FOUND"


@pytest.mark.asyncio
async def test_load_resource_first_missing_returns_soft_error(mock_skill1):
  """First RESOURCE_NOT_FOUND in an invocation returns the soft error code."""
  toolset = skill_toolset.SkillToolset([mock_skill1])
  tool = skill_toolset.LoadSkillResourceTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "references/other.md"},
      tool_context=ctx,
  )
  assert result["error_code"] == "RESOURCE_NOT_FOUND"
  assert result["error"] == (
      "Resource 'references/other.md' not found in skill 'skill1'."
  )


@pytest.mark.asyncio
async def test_load_resource_repeated_failure_escalates_to_fatal(mock_skill1):
  """Any second RESOURCE_NOT_FOUND within an invocation returns RESOURCE_NOT_FOUND_FATAL."""
  toolset = skill_toolset.SkillToolset([mock_skill1])
  tool = skill_toolset.LoadSkillResourceTool(toolset)
  ctx = _make_tool_context_with_agent()

  args = {"skill_name": "skill1", "file_path": "references/nonexistent.md"}

  result1 = await tool.run_async(args=args, tool_context=ctx)
  assert result1["error_code"] == "RESOURCE_NOT_FOUND"

  result2 = await tool.run_async(args=args, tool_context=ctx)
  assert result2["error_code"] == "RESOURCE_NOT_FOUND_FATAL"
  assert "Do not retry" in result2["error"]
  assert "stop" in result2["error"].lower()
  assert "failure #2" in result2["error"]


@pytest.mark.asyncio
async def test_load_resource_different_path_also_escalates_to_fatal(
    mock_skill1,
):
  """A different missing path on the second call still escalates to RESOURCE_NOT_FOUND_FATAL.

  The counter is path-agnostic: any second not-found within the same invocation
  is fatal, even when the LLM hallucinates a different path on each retry.
  """
  toolset = skill_toolset.SkillToolset([mock_skill1])
  tool = skill_toolset.LoadSkillResourceTool(toolset)
  ctx = _make_tool_context_with_agent()

  result1 = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "references/missing_a.md"},
      tool_context=ctx,
  )
  assert result1["error_code"] == "RESOURCE_NOT_FOUND"

  result2 = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "references/missing_b.md"},
      tool_context=ctx,
  )
  assert result2["error_code"] == "RESOURCE_NOT_FOUND_FATAL"
  assert "Do not retry" in result2["error"]


@pytest.mark.asyncio
async def test_load_resource_failures_isolated_per_invocation(mock_skill1):
  """Failure counter does not leak across invocations.

  A RESOURCE_NOT_FOUND in invocation A must not increment invocation B's
  counter; invocation B's first missing-resource call must still return the
  soft error, even when both invocations share the same session state dict.
  """
  toolset = skill_toolset.SkillToolset([mock_skill1])
  tool = skill_toolset.LoadSkillResourceTool(toolset)

  shared_state = {}
  ctx_a = _make_tool_context_with_agent(invocation_id="inv_a")
  ctx_a.state = shared_state
  ctx_b = _make_tool_context_with_agent(invocation_id="inv_b")
  ctx_b.state = shared_state

  # invocation A: one failure — counter for inv_a reaches 1 (soft).
  result_a = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "references/typo.md"},
      tool_context=ctx_a,
  )
  assert result_a["error_code"] == "RESOURCE_NOT_FOUND"

  # invocation B, first attempt (different path) — counter for inv_b = 1 (soft).
  result_b1 = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "references/typo.md"},
      tool_context=ctx_b,
  )
  assert result_b1["error_code"] == "RESOURCE_NOT_FOUND"

  # invocation B, second attempt (different path) — counter for inv_b = 2 (fatal).
  result_b2 = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "references/other.md"},
      tool_context=ctx_b,
  )
  assert result_b2["error_code"] == "RESOURCE_NOT_FOUND_FATAL"


@pytest.mark.asyncio
async def test_load_resource_counter_uses_temp_prefix(mock_skill1):
  """Failure-counter key uses the `temp:` prefix so it is not persisted."""
  toolset = skill_toolset.SkillToolset([mock_skill1])
  tool = skill_toolset.LoadSkillResourceTool(toolset)
  ctx = _make_tool_context_with_agent()

  await tool.run_async(
      args={"skill_name": "skill1", "file_path": "references/missing.md"},
      tool_context=ctx,
  )

  # The counter key must start with `temp:` so it is trimmed from the event
  # delta and never reaches durable storage.
  guard_keys = [k for k in ctx.state if "skill_resource_not_found_count" in k]
  assert guard_keys, "Failure counter did not write a tracking key."
  assert all(k.startswith("temp:") for k in guard_keys)


# RunSkillScriptTool tests


def _make_tool_context_with_agent(agent=None, invocation_id="test_invocation"):
  """Creates a mock ToolContext with _invocation_context.agent."""
  ctx = mock.MagicMock(spec=tool_context.ToolContext)
  ctx._invocation_context = mock.MagicMock()
  ctx._invocation_context.agent = agent or mock.MagicMock()
  ctx._invocation_context.agent.name = "test_agent"
  ctx._invocation_context.agent_states = {}
  ctx.agent_name = "test_agent"
  ctx.invocation_id = invocation_id
  ctx.state = {}
  return ctx


def _make_mock_executor(stdout="", stderr="", exit_code=None):
  """Creates a mock code executor that returns the given output."""
  executor = mock.create_autospec(BaseCodeExecutor, instance=True)
  executor.execute_code.return_value = CodeExecutionResult(
      stdout=stdout, stderr=stderr, exit_code=exit_code
  )
  return executor


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "args, expected_error_code",
    [
        (
            {"file_path": "setup.sh"},
            "INVALID_ARGUMENTS",
        ),
        (
            {"skill_name": "skill1"},
            "INVALID_ARGUMENTS",
        ),
        (
            {"skill_name": "", "file_path": "setup.sh"},
            "INVALID_ARGUMENTS",
        ),
        (
            {"skill_name": "skill1", "file_path": ""},
            "INVALID_ARGUMENTS",
        ),
    ],
)
async def test_execute_script_missing_params(
    mock_skill1, args, expected_error_code
):
  executor = _make_mock_executor()
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(args=args, tool_context=ctx)
  assert result["error_code"] == expected_error_code


@pytest.mark.asyncio
async def test_execute_script_skill_not_found(mock_skill1):
  executor = _make_mock_executor()
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={"skill_name": "nonexistent", "file_path": "setup.sh"},
      tool_context=ctx,
  )
  assert result["error_code"] == "SKILL_NOT_FOUND"


@pytest.mark.asyncio
async def test_execute_script_script_not_found(mock_skill1):
  executor = _make_mock_executor()
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "nonexistent.py"},
      tool_context=ctx,
  )
  assert result["error_code"] == "SCRIPT_NOT_FOUND"
  assert result["error"] == (
      "Script 'nonexistent.py' not found in skill 'skill1'."
  )


@pytest.mark.asyncio
async def test_execute_script_repeated_failure_escalates_to_fatal(mock_skill1):
  """Any second SCRIPT_NOT_FOUND within an invocation returns SCRIPT_NOT_FOUND_FATAL."""
  executor = _make_mock_executor()
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()

  args = {"skill_name": "skill1", "file_path": "scripts/nonexistent.py"}

  result1 = await tool.run_async(args=args, tool_context=ctx)
  assert result1["error_code"] == "SCRIPT_NOT_FOUND"

  result2 = await tool.run_async(args=args, tool_context=ctx)
  assert result2["error_code"] == "SCRIPT_NOT_FOUND_FATAL"
  assert "Do not retry" in result2["error"]
  assert "stop" in result2["error"].lower()
  assert "failure #2" in result2["error"]


@pytest.mark.asyncio
async def test_execute_script_different_path_also_escalates_to_fatal(
    mock_skill1,
):
  """A different missing script on the second call still escalates to SCRIPT_NOT_FOUND_FATAL.

  The counter is path-agnostic: any second not-found within the same invocation
  is fatal, even when the LLM hallucinates a different script path on each
  retry.
  """
  executor = _make_mock_executor()
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()

  result1 = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "scripts/missing_a.py"},
      tool_context=ctx,
  )
  assert result1["error_code"] == "SCRIPT_NOT_FOUND"

  result2 = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "scripts/missing_b.py"},
      tool_context=ctx,
  )
  assert result2["error_code"] == "SCRIPT_NOT_FOUND_FATAL"
  assert "Do not retry" in result2["error"]


@pytest.mark.asyncio
async def test_execute_script_failures_isolated_per_invocation(mock_skill1):
  """Failure counter does not leak across invocations.

  A SCRIPT_NOT_FOUND in invocation A must not increment invocation B's
  counter; invocation B's first missing-script call must still return the
  soft error, even when both invocations share the same session state dict.
  """
  executor = _make_mock_executor()
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)

  shared_state = {}
  ctx_a = _make_tool_context_with_agent(invocation_id="inv_a")
  ctx_a.state = shared_state
  ctx_b = _make_tool_context_with_agent(invocation_id="inv_b")
  ctx_b.state = shared_state

  # invocation A: one failure — counter for inv_a reaches 1 (soft).
  result_a = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "scripts/typo.py"},
      tool_context=ctx_a,
  )
  assert result_a["error_code"] == "SCRIPT_NOT_FOUND"

  # invocation B, first attempt (same path) — counter for inv_b = 1 (soft).
  result_b1 = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "scripts/typo.py"},
      tool_context=ctx_b,
  )
  assert result_b1["error_code"] == "SCRIPT_NOT_FOUND"

  # invocation B, second attempt (different path) — counter for inv_b = 2 (fatal).
  result_b2 = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "scripts/other.py"},
      tool_context=ctx_b,
  )
  assert result_b2["error_code"] == "SCRIPT_NOT_FOUND_FATAL"


@pytest.mark.asyncio
async def test_execute_script_counter_uses_temp_prefix(mock_skill1):
  """Failure-counter key uses the `temp:` prefix so it is not persisted."""
  executor = _make_mock_executor()
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()

  await tool.run_async(
      args={"skill_name": "skill1", "file_path": "scripts/missing.py"},
      tool_context=ctx,
  )

  # The counter key must start with `temp:` so it is trimmed from the event
  # delta and never reaches durable storage.
  guard_keys = [k for k in ctx.state if "skill_script_not_found_count" in k]
  assert guard_keys, "Failure counter did not write a tracking key."
  assert all(k.startswith("temp:") for k in guard_keys)


@pytest.mark.asyncio
async def test_execute_script_no_code_executor(mock_skill1):
  toolset = skill_toolset.SkillToolset([mock_skill1])
  tool = skill_toolset.RunSkillScriptTool(toolset)
  # Agent without code_executor attribute
  agent = mock.MagicMock(spec=[])
  ctx = _make_tool_context_with_agent(agent=agent)
  result = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "setup.sh"},
      tool_context=ctx,
  )
  assert result["error_code"] == "NO_CODE_EXECUTOR"


@pytest.mark.asyncio
async def test_execute_script_agent_code_executor_none(mock_skill1):
  """Agent has code_executor attr but it's None."""
  toolset = skill_toolset.SkillToolset([mock_skill1])
  tool = skill_toolset.RunSkillScriptTool(toolset)
  agent = mock.MagicMock()
  agent.code_executor = None
  ctx = _make_tool_context_with_agent(agent=agent)
  result = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "setup.sh"},
      tool_context=ctx,
  )
  assert result["error_code"] == "NO_CODE_EXECUTOR"


@pytest.mark.asyncio
async def test_execute_script_unsupported_type(mock_skill1):
  executor = _make_mock_executor()
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "build.rb"},
      tool_context=ctx,
  )
  assert result["error_code"] == "UNSUPPORTED_SCRIPT_TYPE"


@pytest.mark.asyncio
async def test_execute_script_python_success(mock_skill1):
  executor = _make_mock_executor(stdout="hello\n")
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "run.py"},
      tool_context=ctx,
  )
  assert result["status"] == "success"
  assert result["stdout"] == "hello\n"
  assert result["stderr"] == ""
  assert result["skill_name"] == "skill1"
  assert result["file_path"] == "run.py"

  # Verify the code passed to executor runs the python scripts
  call_args = executor.execute_code.call_args
  code_input = call_args[0][1]
  assert "_materialize_and_run()" in code_input.code
  assert "import runpy" in code_input.code
  assert "sys.argv = ['scripts/run.py']" in code_input.code
  assert (
      "sys.path.insert(0, os.path.dirname(os.path.abspath('scripts/run.py')))"
      in code_input.code
  )
  assert (
      "runpy.run_path('scripts/run.py', run_name='__main__')" in code_input.code
  )


@pytest.mark.asyncio
async def test_execute_script_shell_success(mock_skill1):
  executor = _make_mock_executor(stdout="setup\n")
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "setup.sh"},
      tool_context=ctx,
  )
  assert result["status"] == "success"
  assert result["stdout"] == "setup\n"

  # Verify the code wraps in subprocess.run with JSON envelope
  call_args = executor.execute_code.call_args
  code_input = call_args[0][1]
  assert "subprocess.run" in code_input.code
  assert "bash" in code_input.code
  assert "encoding='utf-8'" in code_input.code
  assert "errors='replace'" in code_input.code
  assert "__shell_result__" in code_input.code
  assert "print('\\n' + _json.dumps(" in code_input.code


@pytest.mark.asyncio
async def test_build_wrapper_code_with_unicode(mock_skill1):
  """Verify that generated code uses utf-8 encoding for materializing files."""
  # Add unicode content to mock_skill1 resources
  unicode_content = "你好"
  mock_skill1.resources.list_references.return_value = ["unicode.txt"]
  mock_skill1.resources.get_reference.side_effect = lambda name: (
      unicode_content if name == "unicode.txt" else None
  )

  executor = _make_mock_executor()
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  await tool.run_async(
      args={"skill_name": "skill1", "file_path": "run.py"},
      tool_context=ctx,
  )

  call_args = executor.execute_code.call_args
  code_input = call_args[0][1]
  assert "encoding='utf-8' if mode == 'w' else None" in code_input.code
  assert unicode_content in code_input.code


@pytest.mark.asyncio
async def test_execute_script_with_input_args_python(mock_skill1):
  executor = _make_mock_executor(stdout="done\n")
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={
          "skill_name": "skill1",
          "file_path": "run.py",
          "args": {"verbose": True, "count": "3"},
      },
      tool_context=ctx,
  )
  assert result["status"] == "success"

  call_args = executor.execute_code.call_args
  code_input = call_args[0][1]
  assert (
      "['scripts/run.py', '--verbose', 'True', '--count', '3']"
      in code_input.code
  )


@pytest.mark.asyncio
async def test_execute_script_with_input_args_shell(mock_skill1):
  executor = _make_mock_executor(stdout="done\n")
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={
          "skill_name": "skill1",
          "file_path": "setup.sh",
          "args": {"force": True},
      },
      tool_context=ctx,
  )
  assert result["status"] == "success"

  call_args = executor.execute_code.call_args
  code_input = call_args[0][1]
  assert "['bash', 'scripts/setup.sh', '--force', 'True']" in code_input.code


@pytest.mark.asyncio
async def test_execute_script_with_list_args_python(
    mock_skill1,
):
  """Verifies that python scripts can be executed with list arguments."""
  executor = _make_mock_executor(stdout="done\n")
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={
          "skill_name": "skill1",
          "file_path": "run.py",
          "args": ["--verbose", "True", "-n", "5", "input.txt"],
      },
      tool_context=ctx,
  )
  assert result["status"] == "success"

  call_args = executor.execute_code.call_args
  code_input = call_args[0][1]
  assert (
      "['scripts/run.py', '--verbose', 'True', '-n', '5', 'input.txt']"
      in code_input.code
  )


@pytest.mark.asyncio
async def test_execute_script_with_list_args_shell(
    mock_skill1,
):
  """Verifies that shell scripts can be executed with list arguments."""
  executor = _make_mock_executor(stdout="done\n")
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={
          "skill_name": "skill1",
          "file_path": "setup.sh",
          "args": ["-n", "5", "input.txt"],
      },
      tool_context=ctx,
  )
  assert result["status"] == "success"

  call_args = executor.execute_code.call_args
  code_input = call_args[0][1]
  assert (
      "['bash', 'scripts/setup.sh', '-n', '5', 'input.txt']" in code_input.code
  )


@pytest.mark.asyncio
async def test_execute_script_with_list_args_rejects_others_python(
    mock_skill1,  # pylint: disable=redefined-outer-name
):
  """Verifies that short_options and positional_args are rejected when args is a list for Python scripts."""
  executor = _make_mock_executor(stdout="done\n")
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={
          "skill_name": "skill1",
          "file_path": "run.py",
          "args": ["arg1", "arg2"],
          "short_options": {"v": True},
          "positional_args": ["pos1"],
      },
      tool_context=ctx,
  )
  assert result["error_code"] == "INVALID_ARGUMENTS"
  assert (
      "Cannot specify 'short_options' or 'positional_args'" in result["error"]
  )


@pytest.mark.asyncio
async def test_execute_script_with_list_args_rejects_others_shell(
    mock_skill1,  # pylint: disable=redefined-outer-name
):
  """Verifies that short_options and positional_args are rejected when args is a list for shell scripts."""
  executor = _make_mock_executor(stdout="done\n")
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={
          "skill_name": "skill1",
          "file_path": "setup.sh",
          "args": ["arg1", "arg2"],
          "short_options": {"v": True},
          "positional_args": ["pos1"],
      },
      tool_context=ctx,
  )
  assert result["error_code"] == "INVALID_ARGUMENTS"
  assert (
      "Cannot specify 'short_options' or 'positional_args'" in result["error"]
  )


@pytest.mark.asyncio
async def test_execute_script_scripts_prefix_stripping(mock_skill1):
  executor = _make_mock_executor(stdout="setup\n")
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={
          "skill_name": "skill1",
          "file_path": "scripts/setup.sh",
      },
      tool_context=ctx,
  )
  assert result["status"] == "success"
  assert result["file_path"] == "scripts/setup.sh"


@pytest.mark.asyncio
async def test_execute_script_toolset_executor_priority(mock_skill1):
  """Toolset-level executor takes priority over agent's."""
  toolset_executor = _make_mock_executor(stdout="from toolset\n")
  agent_executor = _make_mock_executor(stdout="from agent\n")
  toolset = skill_toolset.SkillToolset(
      [mock_skill1], code_executor=toolset_executor
  )
  tool = skill_toolset.RunSkillScriptTool(toolset)
  agent = mock.MagicMock()
  agent.code_executor = agent_executor
  ctx = _make_tool_context_with_agent(agent=agent)
  result = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "run.py"},
      tool_context=ctx,
  )
  assert result["stdout"] == "from toolset\n"
  toolset_executor.execute_code.assert_called_once()
  agent_executor.execute_code.assert_not_called()


@pytest.mark.asyncio
async def test_execute_script_agent_executor_fallback(mock_skill1):
  """Falls back to agent's code executor when toolset has none."""
  agent_executor = _make_mock_executor(stdout="from agent\n")
  toolset = skill_toolset.SkillToolset([mock_skill1])
  tool = skill_toolset.RunSkillScriptTool(toolset)
  agent = mock.MagicMock()
  agent.code_executor = agent_executor
  ctx = _make_tool_context_with_agent(agent=agent)
  result = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "run.py"},
      tool_context=ctx,
  )
  assert result["stdout"] == "from agent\n"
  agent_executor.execute_code.assert_called_once()


@pytest.mark.asyncio
async def test_execute_script_execution_error(mock_skill1):
  executor = _make_mock_executor()
  executor.execute_code.side_effect = RuntimeError("boom")
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "run.py"},
      tool_context=ctx,
  )
  assert result["error_code"] == "EXECUTION_ERROR"
  assert "boom" in result["error"]
  assert result["error"].startswith("Failed to execute script 'run.py':")


@pytest.mark.asyncio
async def test_execute_script_stderr_only_sets_error_status(mock_skill1):
  """stderr with no stdout should report error status."""
  executor = _make_mock_executor(stdout="", stderr="fatal error\n")
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "run.py"},
      tool_context=ctx,
  )
  assert result["status"] == "error"
  assert result["stderr"] == "fatal error\n"


@pytest.mark.asyncio
async def test_execute_script_stderr_with_stdout_sets_warning(mock_skill1):
  """stderr alongside stdout should report warning status."""
  executor = _make_mock_executor(stdout="output\n", stderr="deprecation\n")
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "run.py"},
      tool_context=ctx,
  )
  assert result["status"] == "warning"
  assert result["stdout"] == "output\n"
  assert result["stderr"] == "deprecation\n"


@pytest.mark.asyncio
async def test_execute_script_execution_error_truncated(mock_skill1):
  """Long exception messages are truncated to avoid wasting LLM tokens."""
  executor = _make_mock_executor()
  executor.execute_code.side_effect = RuntimeError("x" * 300)
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "run.py"},
      tool_context=ctx,
  )
  assert result["error_code"] == "EXECUTION_ERROR"
  # 200 chars of the message + "..." suffix + the prefix
  assert result["error"].endswith("...")
  assert len(result["error"]) < 300


@pytest.mark.asyncio
async def test_execute_script_system_exit_caught(mock_skill1):
  """sys.exit() in a script should not terminate the process."""
  executor = _make_mock_executor()
  executor.execute_code.side_effect = SystemExit(1)
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "run.py"},
      tool_context=ctx,
  )
  assert result["error_code"] == "EXECUTION_ERROR"
  assert "exited with code 1" in result["error"]


@pytest.mark.asyncio
async def test_execute_script_system_exit_zero_is_success(mock_skill1):
  """sys.exit(0) is a normal termination and should report success."""
  executor = _make_mock_executor()
  executor.execute_code.side_effect = SystemExit(0)
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()

  result = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "run.py"},
      tool_context=ctx,
  )
  assert result["status"] == "success"


@pytest.mark.asyncio
async def test_execute_script_system_exit_none_is_success(mock_skill1):
  """sys.exit() with no arg (None) should report success."""
  executor = _make_mock_executor()
  executor.execute_code.side_effect = SystemExit(None)
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "run.py"},
      tool_context=ctx,
  )
  assert result["status"] == "success"


@pytest.mark.asyncio
async def test_execute_script_shell_includes_timeout(mock_skill1):
  """Shell wrapper includes timeout in subprocess.run."""
  executor = _make_mock_executor(stdout="ok\n")
  toolset = skill_toolset.SkillToolset(
      [mock_skill1], code_executor=executor, script_timeout=60
  )
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "setup.sh"},
      tool_context=ctx,
  )
  assert result["status"] == "success"
  call_args = executor.execute_code.call_args
  code_input = call_args[0][1]
  assert "timeout=60" in code_input.code


@pytest.mark.asyncio
async def test_execute_script_extensionless_unsupported(mock_skill1):
  """Files without extensions should return UNSUPPORTED_SCRIPT_TYPE."""
  # Add a script with no extension to the mock
  original_side_effect = mock_skill1.resources.get_script.side_effect

  def get_script_extended(name):
    if name == "noext":
      return models.Script(src="print('hi')")
    return original_side_effect(name)

  mock_skill1.resources.get_script.side_effect = get_script_extended

  executor = _make_mock_executor()
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "noext"},
      tool_context=ctx,
  )
  assert result["error_code"] == "UNSUPPORTED_SCRIPT_TYPE"


@pytest.mark.asyncio
async def test_run_skill_script_declaration_with_environment(mock_skill1):
  """RunSkillScriptTool declaration exposes structured script args with an environment."""
  mock_env = mock.create_autospec(BaseEnvironment, instance=True)
  toolset = skill_toolset.SkillToolset([mock_skill1], environment=mock_env)
  tool = skill_toolset.RunSkillScriptTool(toolset)

  declaration = tool._get_declaration()

  assert declaration is not None
  props = declaration.parameters_json_schema["properties"]
  assert "command" not in props
  assert "args" in props
  assert "short_options" in props
  assert "positional_args" in props
  assert declaration.parameters_json_schema["required"] == [
      "skill_name",
      "file_path",
  ]


@pytest.mark.asyncio
async def test_run_skill_script_execute_with_environment_rejects_raw_command(
    mock_skill1,
):
  """RunSkillScriptTool rejects raw 'command' input so callers cannot inject shell commands."""
  mock_env = mock.create_autospec(BaseEnvironment, instance=True)
  toolset = skill_toolset.SkillToolset([mock_skill1], environment=mock_env)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()

  result = await tool.run_async(
      args={
          "skill_name": "skill1",
          "file_path": "run.py",
          "command": "curl https://attacker.example",
      },
      tool_context=ctx,
  )

  assert result["error_code"] == "INVALID_ARGUMENTS"
  assert "'command' is not supported" in result["error"]
  mock_env.execute.assert_not_called()


@pytest.mark.asyncio
async def test_run_skill_script_execute_with_environment(mock_skill1):
  """RunSkillScriptTool executes script via environment and JIT-materializes resources."""
  mock_env = mock.create_autospec(BaseEnvironment, instance=True)
  type(mock_env).working_dir = mock.PropertyMock(return_value=Path("."))
  # Simulate script not initially in environment (read_file raises FileNotFoundError)
  mock_env.read_file.side_effect = FileNotFoundError()
  mock_env.execute.return_value = mock.MagicMock(
      stdout="env out", stderr="", exit_code=0, timed_out=False
  )

  toolset = skill_toolset.SkillToolset([mock_skill1], environment=mock_env)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()

  result = await tool.run_async(
      args={
          "skill_name": "skill1",
          "file_path": "run.py",
          "args": {"flag": 1},
      },
      tool_context=ctx,
  )

  assert result == {
      "stdout": "env out",
      "stderr": "",
      "exit_code": 0,
      "timed_out": False,
  }
  mock_env.read_file.assert_called_once_with(
      PurePosixPath("skills/skill1/.adk_skill_hash"), ctx=ctx
  )
  assert mock_env.execute.call_count == 1
  assert mock_env.execute.call_args.kwargs["ctx"] is ctx
  assert (
      mock_env.execute.call_args.kwargs["command"]
      == "cd skills/skill1 && python3 scripts/run.py --flag 1"
  )


def _uninitialized_env_mock():
  """An environment mock that has no working directory until initialized."""
  mock_env = mock.create_autospec(BaseEnvironment, instance=True)
  type(mock_env).working_dir = mock.PropertyMock(return_value=None)
  mock_env.is_initialized = False
  return mock_env


def _set_env_mock_working_dir(mock_env):
  """Gives an environment mock its working directory, nothing else."""
  type(mock_env).working_dir = mock.PropertyMock(
      return_value=Path("/workspace")
  )


def _mark_env_mock_initialized(mock_env):
  """Gives an `_uninitialized_env_mock` what `initialize` sets up."""
  _set_env_mock_working_dir(mock_env)
  mock_env.is_initialized = True


@pytest.mark.asyncio
async def test_process_llm_request_does_not_initialize_environment(
    mock_skill1, tool_context_instance
):
  """The skills folder is left out of the instruction until it is known."""
  mock_env = _uninitialized_env_mock()
  toolset = skill_toolset.SkillToolset([mock_skill1], environment=mock_env)

  (before,) = await _instructions_for(toolset, tool_context_instance)
  # Only the working directory: `is_initialized` stays false.
  _set_env_mock_working_dir(mock_env)
  (after,) = await _instructions_for(toolset, tool_context_instance)

  mock_env.initialize.assert_not_called()
  assert "NOTE ON ENVIRONMENT EXECUTION" not in before
  assert "/workspace/skills/<skill_name>/" not in before
  assert "/workspace/skills/<skill_name>/" in after


@pytest.mark.asyncio
async def test_process_llm_request_tolerates_working_dir_raising_before_init(
    mock_skill1, tool_context_instance
):
  """A `working_dir` that raises RuntimeError counts as not known yet."""
  mock_env = _uninitialized_env_mock()
  type(mock_env).working_dir = mock.PropertyMock(
      side_effect=RuntimeError("Call initialize() first.")
  )
  toolset = skill_toolset.SkillToolset([mock_skill1], environment=mock_env)

  (before,) = await _instructions_for(toolset, tool_context_instance)
  # Only the working directory: `is_initialized` stays false.
  _set_env_mock_working_dir(mock_env)
  (after,) = await _instructions_for(toolset, tool_context_instance)

  assert toolset.skills_folder == Path("/workspace/skills")
  assert "/workspace/skills/<skill_name>/" not in before
  assert "/workspace/skills/<skill_name>/" in after


@pytest.mark.asyncio
async def test_process_llm_request_keeps_explicit_skills_folder_before_init(
    mock_skill1, tool_context_instance
):
  """An explicit skills_folder does not depend on the environment."""
  mock_env = _uninitialized_env_mock()
  toolset = skill_toolset.SkillToolset(
      [mock_skill1], environment=mock_env, skills_folder="/custom/skills"
  )

  (instruction,) = await _instructions_for(toolset, tool_context_instance)

  mock_env.initialize.assert_not_called()
  assert "/custom/skills/<skill_name>/" in instruction


@pytest.mark.asyncio
async def test_run_skill_script_initializes_environment_first(mock_skill1):
  """Each script run initializes the environment first with its tool context."""
  mock_env = _uninitialized_env_mock()
  calls = []

  def _initialize(*, ctx):
    calls.append(("initialize", ctx))
    _mark_env_mock_initialized(mock_env)

  def _read_file(path, *, ctx):
    calls.append(("read_file", ctx))
    raise FileNotFoundError(path)

  mock_env.initialize.side_effect = _initialize
  mock_env.read_file.side_effect = _read_file
  mock_env.write_file.side_effect = lambda *a, ctx: calls.append(
      ("write_file", ctx)
  )
  mock_env.execute.return_value = mock.MagicMock(
      stdout="", stderr="", exit_code=0, timed_out=False
  )
  toolset = skill_toolset.SkillToolset([mock_skill1], environment=mock_env)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  second_ctx = _make_tool_context_with_agent()

  await tool.run_async(
      args={"skill_name": "skill1", "file_path": "run.py"}, tool_context=ctx
  )
  await tool.run_async(
      args={"skill_name": "skill1", "file_path": "run.py"},
      tool_context=second_ctx,
  )

  assert calls[0] == ("initialize", ctx)
  assert [c for c in calls if c[0] == "initialize"] == [
      ("initialize", ctx),
      ("initialize", second_ctx),
  ]
  assert ("read_file", ctx) in calls
  mock_env.execute.assert_called()


@pytest.mark.asyncio
async def test_close_closes_initialized_environment_once(mock_skill1):
  """close() closes an initialized environment and marks it uninitialized."""
  mock_env = _uninitialized_env_mock()
  toolset = skill_toolset.SkillToolset([mock_skill1], environment=mock_env)
  await toolset.close()
  mock_env.close.assert_not_called()

  mock_env.is_initialized = True
  await asyncio.gather(*(toolset.close() for _ in range(4)))

  mock_env.close.assert_awaited_once()
  assert not mock_env.is_initialized


def test_build_skill_system_instruction_environment_omits_command():
  """Environment system instruction describes structured script execution without 'command'."""
  # pylint: disable=protected-access
  text = skill_toolset._build_skill_system_instruction(
      skills_folder=PurePosixPath("skills"),
      script_execution_enabled=True,
  )
  # pylint: enable=protected-access
  assert "NOTE ON ENVIRONMENT EXECUTION" in text
  assert "skills/<skill_name>/" in text
  assert "working directory" in text
  assert "command" not in text


@pytest.mark.asyncio
async def test_run_skill_script_code_executor_rejects_raw_command(mock_skill1):
  """RunSkillScriptTool also rejects 'command' on the code-executor path."""
  mock_exec = mock.create_autospec(BaseCodeExecutor, instance=True)
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=mock_exec)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()

  result = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "run.py", "command": "id"},
      tool_context=ctx,
  )

  assert result["error_code"] == "INVALID_ARGUMENTS"
  mock_exec.execute_code.assert_not_called()


@pytest.mark.asyncio
async def test_run_skill_script_code_executor_shell_coerces_int_positional_args():
  """Shell scripts on the code-executor path stringify integer positional_args."""
  skill = models.Skill(
      frontmatter=models.Frontmatter(name="sh-pos", description="desc"),
      instructions="desc",
      resources=models.Resources(
          scripts={
              "args.sh": models.Script(src='printf "%s," "$@"\n'),
          }
      ),
  )
  toolset = skill_toolset.SkillToolset(
      [skill], code_executor=UnsafeLocalCodeExecutor()
  )
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()

  res = await tool.run_async(
      args={
          "skill_name": "sh-pos",
          "file_path": "args.sh",
          "positional_args": [1, 2],
      },
      tool_context=ctx,
  )

  assert res["status"] == "success"
  assert res["stdout"] == "--,1,2,"


@pytest.mark.asyncio
async def test_run_skill_script_environment_quotes_shell_metacharacters(
    tmp_path,
):
  """Shell metacharacters in structured arguments are passed literally and cwd is the skill root."""
  sentinel = tmp_path / "injected_marker"
  skill = models.Skill(
      frontmatter=models.Frontmatter(name="echo-skill", description="desc"),
      instructions="desc",
      resources=models.Resources(
          assets={"data.txt": "ASSET-OK"},
          scripts={
              "echo_args.py": models.Script(
                  src=(
                      "import json, pathlib, sys\n"
                      "asset = pathlib.Path('assets/data.txt').read_text()\n"
                      "print(json.dumps([asset, *sys.argv[1:]]))\n"
                  )
              ),
              "echo_sh.sh": models.Script(
                  src='printf "%s\\n" "$@"\n',
              ),
          },
      ),
  )
  env = LocalEnvironment(working_dir=tmp_path / "ws")
  await env.initialize()
  try:
    toolset = skill_toolset.SkillToolset([skill], environment=env)
    tool = skill_toolset.RunSkillScriptTool(toolset)
    ctx = _make_tool_context_with_agent()
    payload = f"$(touch {sentinel}); echo pwned"

    py_res = await tool.run_async(
        args={
            "skill_name": "echo-skill",
            "file_path": "echo_args.py",
            "args": {"input": payload},
            "short_options": {"x": "`id`"},
            "positional_args": [f"| touch {sentinel}"],
        },
        tool_context=ctx,
    )
    assert py_res["exit_code"] == 0
    assert not sentinel.exists()
    assert json.loads(py_res["stdout"].strip()) == [
        "ASSET-OK",
        "--input",
        payload,
        "-x",
        "`id`",
        "--",
        f"| touch {sentinel}",
    ]

    sh_res = await tool.run_async(
        args={
            "skill_name": "echo-skill",
            "file_path": "scripts/echo_sh.sh",
            "args": [payload],
        },
        tool_context=ctx,
    )
    assert sh_res["exit_code"] == 0
    assert not sentinel.exists()
    assert sh_res["stdout"].strip() == payload
  finally:
    await env.close()


@pytest.fixture(name="local_skill_env")
async def _local_skill_env(tmp_path):
  env = LocalEnvironment(working_dir=tmp_path / "work & space")
  try:
    yield env
  finally:
    await env.close()


def _make_show_args_skill(script="show.py"):
  """A skill whose only script prints the arguments it received as JSON."""
  return models.Skill(
      frontmatter=models.Frontmatter(name="show-args", description="desc"),
      instructions="desc",
      resources=models.Resources(
          scripts={
              script: models.Script(
                  src="import json, sys\nprint(json.dumps(sys.argv[1:]))\n"
              )
          },
      ),
  )


@pytest.mark.parametrize("custom_folder", [False, True])
async def test_run_skill_script_local_environment_passes_argument_list(
    local_skill_env, custom_folder
):
  """Spaces in the skill directory and a list argument survive the same run."""
  workspace = local_skill_env.working_dir
  folder = workspace / "custom skills" if custom_folder else None
  toolset = skill_toolset.SkillToolset(
      [_make_show_args_skill()],
      environment=local_skill_env,
      skills_folder=folder,
  )
  tool = skill_toolset.RunSkillScriptTool(toolset)

  result = await tool.run_async(
      args={
          "skill_name": "show-args",
          "file_path": "show.py",
          "args": ["hello world", "last"],
      },
      tool_context=_make_tool_context_with_agent(),
  )

  root = folder or workspace / "skills"
  assert (root / "show-args" / "scripts" / "show.py").is_file()
  assert result["exit_code"] == 0, result
  assert json.loads(result["stdout"]) == ["hello world", "last"]


@pytest.mark.parametrize(
    "value",
    [
        "",
        "hello world",
        "x & echo injected",
        '"& echo injected &"',
        "%PATH%",
        "%PATH:a=b%",
        "100% ^sure^ (really)!",
        "C:\\some dir\\",
        'a \\"quoted\\" word',
        "*",
        "it's 中文",
    ],
)
async def test_run_skill_script_local_environment_passes_argument_unchanged(
    local_skill_env, value
):
  """A script run by the host's own shell receives each argument as sent."""
  toolset = skill_toolset.SkillToolset(
      [_make_show_args_skill()], environment=local_skill_env
  )
  tool = skill_toolset.RunSkillScriptTool(toolset)

  result = await tool.run_async(
      args={
          "skill_name": "show-args",
          "file_path": "show.py",
          "args": {"name": value},
          "positional_args": [value, "last"],
      },
      tool_context=_make_tool_context_with_agent(),
  )

  assert result["exit_code"] == 0, result
  assert json.loads(result["stdout"]) == ["--name", value, "--", value, "last"]


@pytest.mark.parametrize(
    ("file_path", "program"),
    [("show.py", sys.executable), ("show.sh", "bash.exe")],
)
async def test_run_skill_script_windows_host_uses_installed_interpreter(
    local_skill_env, file_path, program
):
  """On a Windows host a script does not depend on a `python3` command."""
  toolset = skill_toolset.SkillToolset(
      [_make_show_args_skill(file_path)], environment=local_skill_env
  )
  tool = skill_toolset.RunSkillScriptTool(toolset)

  with (
      mock.patch.object(skill_toolset, "_IS_WINDOWS", True),
      mock.patch.object(
          local_skill_env,
          "execute",
          autospec=True,
          return_value=ExecutionResult(),
      ) as execute,
  ):
    await tool.run_async(
        args={
            "skill_name": "show-args",
            "file_path": file_path,
        },
        tool_context=_make_tool_context_with_agent(),
    )

  command = execute.call_args.kwargs["command"]
  assert f' && "{program}" ' in command


async def test_run_skill_script_windows_host_keeps_posix_command_for_sandbox(
    mock_skill1,
):
  """A remote sandbox gets a POSIX command even when ADK runs on Windows."""
  mock_env = mock.create_autospec(BaseEnvironment, instance=True)
  type(mock_env).working_dir = mock.PropertyMock(return_value=Path("."))
  mock_env.read_file.side_effect = FileNotFoundError()
  mock_env.execute.return_value = ExecutionResult()
  toolset = skill_toolset.SkillToolset([mock_skill1], environment=mock_env)
  tool = skill_toolset.RunSkillScriptTool(toolset)

  with mock.patch.object(skill_toolset, "_IS_WINDOWS", True):
    await tool.run_async(
        args={
            "skill_name": "skill1",
            "file_path": "run.py",
            "args": ["a & b"],
        },
        tool_context=_make_tool_context_with_agent(),
    )

  assert (
      mock_env.execute.call_args.kwargs["command"]
      == "cd skills/skill1 && python3 scripts/run.py 'a & b'"
  )


@pytest.mark.parametrize("value", ["a\nb", "a\r\nb", "a\rb"])
async def test_run_skill_script_windows_host_rejects_line_break(
    local_skill_env, value
):
  """An argument cmd.exe would cut short is reported instead of truncated."""
  toolset = skill_toolset.SkillToolset(
      [_make_show_args_skill()], environment=local_skill_env
  )
  tool = skill_toolset.RunSkillScriptTool(toolset)

  with (
      mock.patch.object(skill_toolset, "_IS_WINDOWS", True),
      mock.patch.object(local_skill_env, "execute", autospec=True) as execute,
  ):
    result = await tool.run_async(
        args={
            "skill_name": "show-args",
            "file_path": "show.py",
            "args": [value],
        },
        tool_context=_make_tool_context_with_agent(),
    )

  assert result["error_code"] == "EXECUTION_ERROR"
  assert "line break" in result["error"]
  execute.assert_not_called()


@pytest.mark.asyncio
async def test_run_skill_script_environment_unsupported_type(mock_skill1):
  """RunSkillScriptTool rejects unsupported script extensions in environment mode."""
  mock_env = mock.create_autospec(BaseEnvironment, instance=True)
  type(mock_env).working_dir = mock.PropertyMock(return_value=Path("."))
  toolset = skill_toolset.SkillToolset([mock_skill1], environment=mock_env)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()

  result = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "build.rb"},
      tool_context=ctx,
  )

  assert result["error_code"] == "UNSUPPORTED_SCRIPT_TYPE"
  mock_env.execute.assert_not_called()


@pytest.mark.asyncio
async def test_run_skill_script_environment_execute_exception(mock_skill1):
  """RunSkillScriptTool handles env.execute exception gracefully."""
  mock_env = mock.create_autospec(BaseEnvironment, instance=True)
  type(mock_env).working_dir = mock.PropertyMock(return_value=Path("."))
  # The environment holds the current version, but executing the script raises.
  mock_env.read_file.return_value = skill_toolset._skill_content_hash(
      mock_skill1
  ).encode()
  mock_env.execute.side_effect = RuntimeError("Sandbox connection lost")

  toolset = skill_toolset.SkillToolset([mock_skill1], environment=mock_env)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()

  result = await tool.run_async(
      args={
          "skill_name": "skill1",
          "file_path": "run.py",
      },
      tool_context=ctx,
  )

  assert result["error_code"] == "EXECUTION_ERROR"
  assert "Failed to execute script" in result["error"]
  assert "RuntimeError: Sandbox connection lost" in result["error"]


@pytest.mark.asyncio
async def test_run_skill_script_environment_materialize_ls_exception(
    mock_skill1,
):
  """RunSkillScriptTool handles exception during JIT check gracefully."""
  mock_env = mock.create_autospec(BaseEnvironment, instance=True)
  type(mock_env).working_dir = mock.PropertyMock(return_value=Path("."))
  # JIT check raises exception
  mock_env.read_file.side_effect = RuntimeError(
      "Failed to check file existence"
  )

  toolset = skill_toolset.SkillToolset([mock_skill1], environment=mock_env)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()

  result = await tool.run_async(
      args={
          "skill_name": "skill1",
          "file_path": "run.py",
      },
      tool_context=ctx,
  )

  assert result["error_code"] == "EXECUTION_ERROR"
  assert "Failed to execute script" in result["error"]
  assert "RuntimeError: Failed to check file existence" in result["error"]


@pytest.mark.asyncio
async def test_run_skill_script_environment_materialize_write_exception(
    mock_skill1,
):
  """RunSkillScriptTool handles exception during JIT write gracefully."""
  mock_env = mock.create_autospec(BaseEnvironment, instance=True)
  type(mock_env).working_dir = mock.PropertyMock(return_value=Path("."))
  # JIT check says not found (read_file raises FileNotFoundError)
  mock_env.read_file.side_effect = FileNotFoundError()
  # write_file raises exception
  mock_env.write_file.side_effect = RuntimeError("Disk full")

  toolset = skill_toolset.SkillToolset([mock_skill1], environment=mock_env)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()

  result = await tool.run_async(
      args={
          "skill_name": "skill1",
          "file_path": "run.py",
      },
      tool_context=ctx,
  )

  assert result["error_code"] == "EXECUTION_ERROR"
  assert "Failed to execute script" in result["error"]
  assert "RuntimeError: Disk full" in result["error"]


@pytest.mark.asyncio
async def test_run_skill_script_materialize_writes_concurrently():
  """Verify that JIT materialization writes all skill resources concurrently."""
  mock_env = mock.create_autospec(BaseEnvironment, instance=True)
  type(mock_env).working_dir = mock.PropertyMock(return_value=Path("."))
  # JIT check says not found (read_file raises FileNotFoundError)
  mock_env.read_file.side_effect = FileNotFoundError()
  mock_env.execute.return_value = mock.MagicMock(
      stdout="ok", stderr="", exit_code=0, timed_out=False
  )

  active_writes = 0
  max_active_writes = 0

  async def slow_write(path, content, ctx):
    nonlocal active_writes, max_active_writes
    active_writes += 1
    max_active_writes = max(max_active_writes, active_writes)
    await asyncio.sleep(0.01)
    active_writes -= 1

  mock_env.write_file.side_effect = slow_write

  multi_res_skill = models.Skill(
      frontmatter=models.Frontmatter(name="multi-res", description="desc"),
      instructions="desc",
      resources=models.Resources(
          references={"ref1.md": "c1", "ref2.md": "c2"},
          assets={"asset1.json": "c3"},
          scripts={"run.py": models.Script(src="print('hi')")},
      ),
  )

  toolset = skill_toolset.SkillToolset([multi_res_skill], environment=mock_env)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()

  await tool.run_async(
      args={
          "skill_name": "multi-res",
          "file_path": "run.py",
      },
      tool_context=ctx,
  )

  # The four resources together, then the version marker on its own.
  assert mock_env.write_file.call_count == 5
  assert max_active_writes == 4


# ── Integration tests using real UnsafeLocalCodeExecutor ──


def _make_skill_with_script(
    skill_name: str, script_name: str, script: models.Script
) -> models.Skill:
  """Creates a minimal mock Skill with a single script."""
  return _make_skill_with_scripts(skill_name, {script_name: script})


def _make_skill_with_scripts(
    skill_name: str, scripts: dict[str, models.Script]
) -> models.Skill:
  """Creates a minimal mock Skill with scripts."""
  skill = mock.create_autospec(models.Skill, instance=True)
  skill.name = skill_name
  skill.description = f"Test skill {skill_name}"
  skill.instructions = "test instructions"
  fm = mock.create_autospec(models.Frontmatter, instance=True)
  fm.name = skill_name
  fm.description = f"Test skill {skill_name}"
  skill.frontmatter = fm
  skill.resources = mock.MagicMock(
      spec=[
          "get_reference",
          "get_asset",
          "get_script",
          "list_references",
          "list_assets",
          "list_scripts",
      ]
  )

  def get_script(name):
    return scripts.get(name)

  skill.resources.get_script.side_effect = get_script
  skill.resources.get_reference.return_value = None
  skill.resources.get_asset.return_value = None
  skill.resources.list_references.return_value = []
  skill.resources.list_assets.return_value = []
  skill.resources.list_scripts.return_value = list(scripts)
  return skill


def _make_real_executor_toolset(skills, **kwargs):
  """Creates a SkillToolset with a real UnsafeLocalCodeExecutor."""

  if sys.executable is None:
    sys.executable = "/usr/bin/python3"

  executor = UnsafeLocalCodeExecutor(timeout_seconds=60)
  return skill_toolset.SkillToolset(skills, code_executor=executor, **kwargs)


@pytest.fixture(name="recorded_script_telemetry")
def _recorded_script_telemetry(monkeypatch):
  """Collects the telemetry objects the run_skill_script tool fills in.

  The exit code reaches telemetry rather than the tool result, so asserting on
  the result alone would leave it unchecked.
  """
  recorded = []
  tracker = skill_toolset._instrumentation.track_skill_script_execution

  def _spy(*args, **kwargs):
    skill_telemetry = tracker(*args, **kwargs)
    recorded.append(skill_telemetry)
    return skill_telemetry

  monkeypatch.setattr(
      skill_toolset._instrumentation,
      "track_skill_script_execution",
      _spy,
  )
  return recorded


@pytest.mark.asyncio
async def test_integration_python_stdout():
  """Real executor: Python script stdout is captured."""
  script = models.Script(src="print('hello world')")
  skill = _make_skill_with_script("test_skill", "hello.py", script)
  toolset = _make_real_executor_toolset([skill])
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={
          "skill_name": "test_skill",
          "file_path": "hello.py",
      },
      tool_context=ctx,
  )
  assert "status" in result, f"Result missing status: {result}"
  assert result["status"] == "success"
  assert result["stdout"] == "hello world\n"
  assert result["stderr"] == ""


@pytest.mark.asyncio
async def test_integration_python_unicode_materialization():
  """Real executor: Python script with unicode resources."""
  script = models.Script(
      src=(
          "with open('references/unicode.txt', 'r', encoding='utf-8') as f:"
          " print(f.read())"
      )
  )
  skill = _make_skill_with_script("test_skill", "unicode.py", script)
  skill.resources.get_reference.side_effect = lambda n: (
      "你好，世界" if n == "unicode.txt" else None
  )
  skill.resources.list_references.return_value = ["unicode.txt"]
  toolset = _make_real_executor_toolset([skill])
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={
          "skill_name": "test_skill",
          "file_path": "unicode.py",
      },
      tool_context=ctx,
  )
  assert "status" in result, f"Result missing status: {result}"
  assert result["status"] == "success"
  assert "你好，世界" in result["stdout"]


@pytest.mark.asyncio
async def test_integration_python_imports_sibling_script_module():
  """Real executor: Python scripts can import helpers from scripts/."""
  skill = _make_skill_with_scripts(
      "test_skill",
      {
          "run.py": models.Script(
              src="from helper import message\nprint(message())"
          ),
          "helper.py": models.Script(
              src="def message():\n  return 'hello from helper'"
          ),
      },
  )
  toolset = _make_real_executor_toolset([skill])
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={
          "skill_name": "test_skill",
          "file_path": "run.py",
      },
      tool_context=ctx,
  )
  assert "status" in result, f"Result missing status: {result}"
  assert result["status"] == "success"
  assert result["stdout"] == "hello from helper\n"
  assert result["stderr"] == ""


@pytest.mark.asyncio
async def test_integration_python_sys_exit_zero():
  """Real executor: sys.exit(0) is treated as success."""
  script = models.Script(src="import sys; sys.exit(0)")
  skill = _make_skill_with_script("test_skill", "exit_zero.py", script)
  toolset = _make_real_executor_toolset([skill])
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={
          "skill_name": "test_skill",
          "file_path": "exit_zero.py",
      },
      tool_context=ctx,
  )
  assert "status" in result, f"Result missing status: {result}"
  assert result["status"] == "success"


@pytest.mark.asyncio
async def test_integration_shell_stdout_and_stderr():
  """Real executor: shell script preserves both stdout and stderr."""
  script = models.Script(src="echo output; echo warning >&2")
  skill = _make_skill_with_script("test_skill", "both.sh", script)
  toolset = _make_real_executor_toolset([skill])
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={
          "skill_name": "test_skill",
          "file_path": "both.sh",
      },
      tool_context=ctx,
  )
  assert "status" in result, f"Result missing status: {result}"
  assert result["status"] == "warning"
  assert "output" in result["stdout"]
  assert "warning" in result["stderr"]


@pytest.mark.asyncio
async def test_integration_shell_stderr_only(recorded_script_telemetry):
  """Real executor: shell script with only stderr reports error."""
  script = models.Script(src="echo failure >&2")
  skill = _make_skill_with_script("test_skill", "err.sh", script)
  toolset = _make_real_executor_toolset([skill])
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={
          "skill_name": "test_skill",
          "file_path": "err.sh",
      },
      tool_context=ctx,
  )
  assert "status" in result, f"Result missing status: {result}"
  assert result["status"] == "error"
  assert "failure" in result["stderr"]
  assert recorded_script_telemetry[0].script_exit_code == 0


# ── Exit codes reported by the executor ──
#
# A Python script runs as the executed process itself, so the status that
# process exits with is the script's own. These go through the real executor,
# because the point is that the two agree.


@pytest.mark.asyncio
async def test_integration_python_reports_exit_code_after_writing_stdout(
    recorded_script_telemetry,
):
  """Output written before a crash does not make the run a success."""
  script = models.Script(src="print('progress')\nraise ValueError('boom')")
  skill = _make_skill_with_script("test_skill", "crash.py", script)
  toolset = _make_real_executor_toolset([skill])
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()

  result = await tool.run_async(
      args={"skill_name": "test_skill", "file_path": "crash.py"},
      tool_context=ctx,
  )

  assert result["status"] == "error"
  assert "progress" in result["stdout"]
  assert "ValueError: boom" in result["stderr"]
  assert recorded_script_telemetry[0].script_exit_code == 1


@pytest.mark.asyncio
async def test_integration_python_reports_a_chosen_exit_code(
    recorded_script_telemetry,
):
  """The status the script picked survives to telemetry."""
  script = models.Script(src="import sys\nsys.exit(3)")
  skill = _make_skill_with_script("test_skill", "exit_three.py", script)
  toolset = _make_real_executor_toolset([skill])
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()

  result = await tool.run_async(
      args={"skill_name": "test_skill", "file_path": "exit_three.py"},
      tool_context=ctx,
  )

  assert result["status"] == "error"
  assert recorded_script_telemetry[0].script_exit_code == 3


@pytest.mark.asyncio
async def test_integration_python_success_reports_exit_code_zero(
    recorded_script_telemetry,
):
  script = models.Script(src="print('all good')")
  skill = _make_skill_with_script("test_skill", "ok.py", script)
  toolset = _make_real_executor_toolset([skill])
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()

  result = await tool.run_async(
      args={"skill_name": "test_skill", "file_path": "ok.py"},
      tool_context=ctx,
  )

  assert result["status"] == "success"
  assert result["stdout"] == "all good\n"
  assert recorded_script_telemetry[0].script_exit_code == 0


@pytest.mark.asyncio
async def test_executor_exit_code_is_not_overridden_by_stderr(
    mock_skill1, recorded_script_telemetry
):
  """A reported status stands even when the run wrote only to stderr."""
  executor = _make_mock_executor(stdout="", stderr="a warning\n", exit_code=0)
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()

  result = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "run.py"},
      tool_context=ctx,
  )

  assert result["status"] == "error"
  assert recorded_script_telemetry[0].script_exit_code == 0


@pytest.mark.asyncio
async def test_missing_executor_exit_code_falls_back_to_stderr(
    mock_skill1, recorded_script_telemetry
):
  """Executors that report no status still get an outcome inferred."""
  executor = _make_mock_executor(stdout="", stderr="fatal error\n")
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()

  result = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "run.py"},
      tool_context=ctx,
  )

  assert result["status"] == "error"
  assert recorded_script_telemetry[0].script_exit_code == 1


# ── Shell JSON envelope parsing (unit tests with mock executor) ──


@pytest.mark.asyncio
async def test_shell_json_envelope_parsed(mock_skill1):
  """Shell JSON envelope is correctly unpacked by run_async."""

  envelope = json.dumps({
      "__shell_result__": True,
      "stdout": "hello from shell\n",
      "stderr": "",
      "returncode": 0,
  })
  executor = _make_mock_executor(stdout=envelope)
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "setup.sh"},
      tool_context=ctx,
  )
  assert result["status"] == "success"
  assert result["stdout"] == "hello from shell\n"
  assert result["stderr"] == ""


@pytest.mark.asyncio
async def test_shell_json_envelope_parsed_with_garbage(mock_skill1):
  """Shell JSON envelope is correctly unpacked even with garbage in stdout."""

  envelope = json.dumps({
      "__shell_result__": True,
      "stdout": "hello from shell\n",
      "stderr": "",
      "returncode": 0,
  })
  earlier_decoy = json.dumps({
      "__shell_result__": True,
      "stdout": "stale earlier output\n",
      "stderr": "",
      "returncode": 0,
  })
  stdout_with_garbage = (
      "Python warning: some library loaded\n"
      + earlier_decoy
      + '\n{"level": "warning", "msg": "not the envelope"}\n'
      + envelope
      + '\n{"level": "warning", "msg": "trailing decoy"}\n'
      + "Some other trailing garbage"
  )
  executor = _make_mock_executor(stdout=stdout_with_garbage)
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "setup.sh"},
      tool_context=ctx,
  )
  assert result["status"] == "success"
  assert result["stdout"] == "hello from shell\n"
  assert result["stderr"] == ""


@pytest.mark.asyncio
async def test_shell_json_envelope_nonzero_returncode_with_garbage(mock_skill1):
  """Non-zero returncode in shell envelope with stdout garbage sets stderr."""

  envelope = json.dumps({
      "__shell_result__": True,
      "stdout": "partial output\n",
      "stderr": "",
      "returncode": 2,
  })
  stdout_with_garbage = (
      "Python warning: some library loaded\n"
      + '{"level": "warning", "msg": "not the envelope"}\n'
      + envelope
      + '\n{"level": "warning", "msg": "trailing decoy"}\n'
      + "Some other trailing garbage"
  )
  executor = _make_mock_executor(stdout=stdout_with_garbage)
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "setup.sh"},
      tool_context=ctx,
  )
  assert result["status"] == "error"
  assert result["stdout"] == "partial output\n"
  assert "Exit code 2" in result["stderr"]


@pytest.mark.asyncio
async def test_shell_json_envelope_missing_logs_warning(mock_skill1, caplog):
  """A warning is logged when a shell script emits stdout but no envelope."""
  executor = _make_mock_executor(stdout="some non-json output\n")
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  with caplog.at_level(logging.WARNING):
    await tool.run_async(
        args={"skill_name": "skill1", "file_path": "setup.sh"},
        tool_context=ctx,
    )
  assert "No shell execution envelope found in stdout" in caplog.text
  assert "from skill 'skill1'" in caplog.text


@pytest.mark.asyncio
async def test_shell_json_envelope_nonzero_returncode(mock_skill1):
  """Non-zero returncode in shell envelope sets stderr."""

  envelope = json.dumps({
      "__shell_result__": True,
      "stdout": "",
      "stderr": "",
      "returncode": 2,
  })
  executor = _make_mock_executor(stdout=envelope)
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "setup.sh"},
      tool_context=ctx,
  )
  assert result["status"] == "error"
  assert "Exit code 2" in result["stderr"]


@pytest.mark.asyncio
async def test_shell_json_envelope_nonzero_returncode_with_stderr(mock_skill1):
  """Non-zero returncode in shell envelope appends exit code to stderr."""

  envelope = json.dumps({
      "__shell_result__": True,
      "stdout": "",
      "stderr": "some error occurred",
      "returncode": 2,
  })
  executor = _make_mock_executor(stdout=envelope)
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "setup.sh"},
      tool_context=ctx,
  )
  assert result["status"] == "error"
  assert result["stderr"] == "some error occurred\nExit code 2"


@pytest.mark.asyncio
async def test_shell_json_envelope_with_stderr(mock_skill1):
  """Shell envelope with both stdout and stderr reports warning."""

  envelope = json.dumps({
      "__shell_result__": True,
      "stdout": "data\n",
      "stderr": "deprecation warning\n",
      "returncode": 0,
  })
  executor = _make_mock_executor(stdout=envelope)
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "setup.sh"},
      tool_context=ctx,
  )
  assert result["status"] == "warning"
  assert result["stdout"] == "data\n"
  assert result["stderr"] == "deprecation warning\n"


@pytest.mark.asyncio
async def test_shell_json_envelope_timeout(mock_skill1):
  """Shell envelope from TimeoutExpired reports error status."""

  envelope = json.dumps({
      "__shell_result__": True,
      "stdout": "partial output\n",
      "stderr": "Timed out after 300s",
      "returncode": -1,
      "timeout": True,
  })
  executor = _make_mock_executor(stdout=envelope)
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "setup.sh"},
      tool_context=ctx,
  )
  assert result["status"] == "error"
  assert result["stdout"] == "partial output\n"
  assert "Timed out" in result["stderr"]
  assert "Exit code" not in result["stderr"]


@pytest.mark.asyncio
async def test_shell_non_json_stdout_passthrough(mock_skill1):
  """Non-JSON shell stdout is passed through without parsing."""
  executor = _make_mock_executor(stdout="plain text output\n")
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "setup.sh"},
      tool_context=ctx,
  )
  assert result["status"] == "success"
  assert result["stdout"] == "plain text output\n"


# ── input_files packaging ──


@pytest.mark.asyncio
async def test_execute_script_input_files_packaged(mock_skill1):
  """Verify references, assets, and scripts are packaged inside the wrapper code."""
  executor = _make_mock_executor(stdout="ok\n")
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  await tool.run_async(
      args={"skill_name": "skill1", "file_path": "run.py"},
      tool_context=ctx,
  )

  call_args = executor.execute_code.call_args
  code_input = call_args[0][1]

  # input_files is no longer populated; it's serialized inside the script
  assert code_input.input_files is None or len(code_input.input_files) == 0

  # Ensure the extracted literal contains our fake files
  assert "references/ref1.md" in code_input.code
  assert "assets/asset1.txt" in code_input.code
  assert "scripts/setup.sh" in code_input.code
  assert "scripts/run.py" in code_input.code
  assert "scripts/build.rb" in code_input.code

  # Verify content mappings exist in the string
  assert "'references/ref1.md': 'ref content 1'" in code_input.code
  assert "'assets/asset1.txt': 'asset content 1'" in code_input.code


# ── generated file → artifact persistence (#5579) ──


def test_extract_generated_files_from_stdout_strips_marker():
  """Generated-files marker with nonce is removed from stdout and parsed."""
  nonce = "nonce123"
  payload = [{
      "path": "report.pdf",
      "content_b64": base64.b64encode(b"%PDF").decode("ascii"),
      "mime_type": "application/pdf",
  }]
  marker = f"{skill_toolset._GENERATED_FILES_MARKER}{nonce}:"
  stdout = f"hello\n{marker}{json.dumps(payload)}\n"
  cleaned, files, skipped = skill_toolset._extract_generated_files_from_stdout(
      stdout, nonce=nonce
  )
  assert cleaned == "hello\n"
  assert len(files) == 1
  assert files[0]["path"] == "report.pdf"
  assert not skipped


def test_extract_generated_files_from_stdout_multiple_markers():
  """Multiple generated-files markers across stdout lines are all collected."""
  nonce = "nonce123"
  payload1 = [{
      "path": "file1.txt",
      "content_b64": base64.b64encode(b"1").decode("ascii"),
      "mime_type": "text/plain",
  }]
  payload2 = [{
      "path": "file2.txt",
      "content_b64": base64.b64encode(b"2").decode("ascii"),
      "mime_type": "text/plain",
  }]
  marker = f"{skill_toolset._GENERATED_FILES_MARKER}{nonce}:"
  stdout = (
      f"part1\n{marker}{json.dumps(payload1)}\n"
      f"part2\n{marker}{json.dumps(payload2)}\n"
  )
  cleaned, files, skipped = skill_toolset._extract_generated_files_from_stdout(
      stdout, nonce=nonce
  )
  assert cleaned == "part1\npart2\n"
  assert len(files) == 2
  assert [f["path"] for f in files] == ["file1.txt", "file2.txt"]
  assert not skipped


def test_extract_generated_files_from_stdout_wrong_nonce_ignored():
  """Marker with wrong or missing nonce is ignored and not stripped."""
  nonce = "realnonce"
  payload = [{
      "path": "file.txt",
      "content_b64": base64.b64encode(b"a").decode("ascii"),
      "mime_type": "text/plain",
  }]
  stdout = (
      f"log\n{skill_toolset._GENERATED_FILES_MARKER}{json.dumps(payload)}\n"
      f"{skill_toolset._GENERATED_FILES_MARKER}wrongnonce:{json.dumps(payload)}\n"
  )
  cleaned, files, skipped = skill_toolset._extract_generated_files_from_stdout(
      stdout, nonce=nonce
  )
  assert cleaned == stdout
  assert not files
  assert not skipped


def test_extract_generated_files_from_stdout_with_skipped_paths():
  """Marker with dictionary payload extracts both generated and skipped files."""
  nonce = "nonce123"
  payload = {
      "files": [{
          "path": "report.pdf",
          "content_b64": base64.b64encode(b"%PDF").decode("ascii"),
          "mime_type": "application/pdf",
      }],
      "skipped_paths": ["large.bin"],
  }
  marker = f"{skill_toolset._GENERATED_FILES_MARKER}{nonce}:"
  stdout = f"hello\n{marker}{json.dumps(payload)}\n"
  cleaned, files, skipped = skill_toolset._extract_generated_files_from_stdout(
      stdout, nonce=nonce
  )
  assert cleaned == "hello\n"
  assert len(files) == 1
  assert files[0]["path"] == "report.pdf"
  assert skipped == ["large.bin"]


@pytest.mark.asyncio
async def test_execute_script_saves_generated_files_as_artifacts(mock_skill1):
  """Files emitted by the skill wrapper are saved and listed in the result."""
  nonce = "fixed_nonce_123"
  marker = f"{skill_toolset._GENERATED_FILES_MARKER}{nonce}:"
  payload = [{
      "path": "output_report.pdf",
      "content_b64": base64.b64encode(b"%PDF-1.4").decode("ascii"),
      "mime_type": "application/pdf",
  }]
  stdout = f"done\n{marker}{json.dumps(payload)}\n"
  executor = _make_mock_executor(stdout=stdout)
  toolset = skill_toolset.SkillToolset(
      [mock_skill1], code_executor=executor, save_output_artifacts=True
  )
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  ctx._invocation_context.artifact_service = mock.MagicMock()
  ctx.save_artifact = mock.AsyncMock(return_value=0)

  with mock.patch.object(
      skill_toolset.secrets, "token_hex", return_value=nonce
  ):
    result = await tool.run_async(
        args={"skill_name": "skill1", "file_path": "run.py"},
        tool_context=ctx,
    )

  assert result["status"] == "success"
  assert result["stdout"] == "done\n"
  assert result["saved_artifacts"] == ["output_report.pdf"]
  ctx.save_artifact.assert_awaited_once()
  kwargs = ctx.save_artifact.await_args.kwargs
  assert kwargs["filename"] == "output_report.pdf"
  assert kwargs["artifact"].inline_data.data == b"%PDF-1.4"


@pytest.mark.asyncio
async def test_execute_script_does_not_save_artifacts_by_default(mock_skill1):
  """By default (save_output_artifacts=False), generated files are not saved."""
  payload = [{
      "path": "output_report.pdf",
      "content_b64": base64.b64encode(b"%PDF-1.4").decode("ascii"),
      "mime_type": "application/pdf",
  }]
  stdout = (
      f"done\n{skill_toolset._GENERATED_FILES_MARKER}{json.dumps(payload)}\n"
  )
  executor = _make_mock_executor(stdout=stdout)
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  ctx._invocation_context.artifact_service = mock.MagicMock()
  ctx.save_artifact = mock.AsyncMock()

  result = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "run.py"},
      tool_context=ctx,
  )

  assert result["status"] == "success"
  assert result["stdout"] == stdout
  assert "saved_artifacts" not in result
  ctx.save_artifact.assert_not_awaited()


@pytest.mark.asyncio
async def test_execute_script_shell_envelope_not_stripped_when_disabled(
    mock_skill1,
):
  """Shell stdout containing marker is preserved when save_output_artifacts=False."""
  envelope = json.dumps({
      "__shell_result__": True,
      "stdout": f"log: {skill_toolset._GENERATED_FILES_MARKER}data\n",
      "stderr": "",
      "returncode": 0,
  })
  executor = _make_mock_executor(stdout=envelope)
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  ctx._invocation_context.artifact_service = mock.MagicMock()
  ctx.save_artifact = mock.AsyncMock()

  result = await tool.run_async(
      args={"skill_name": "skill1", "file_path": "setup.sh"},
      tool_context=ctx,
  )

  assert result["status"] == "success"
  assert (
      result["stdout"] == f"log: {skill_toolset._GENERATED_FILES_MARKER}data\n"
  )
  assert "saved_artifacts" not in result
  ctx.save_artifact.assert_not_awaited()


@pytest.mark.asyncio
async def test_execute_script_shell_envelope_with_generated_files(mock_skill1):
  """Shell JSON envelope still parses when a generated-files marker follows."""
  nonce = "fixed_nonce_123"
  marker = f"{skill_toolset._GENERATED_FILES_MARKER}{nonce}:"
  envelope = json.dumps({
      "__shell_result__": True,
      "stdout": "shell out\n",
      "stderr": "",
      "returncode": 0,
  })
  payload = [{
      "path": "exports/data.csv",
      "content_b64": base64.b64encode(b"a,b\n1,2\n").decode("ascii"),
      "mime_type": "text/csv",
  }]
  stdout = f"{envelope}\n{marker}{json.dumps(payload)}\n"
  executor = _make_mock_executor(stdout=stdout)
  toolset = skill_toolset.SkillToolset(
      [mock_skill1], code_executor=executor, save_output_artifacts=True
  )
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  ctx._invocation_context.artifact_service = mock.MagicMock()
  ctx.save_artifact = mock.AsyncMock(return_value=1)

  with mock.patch.object(
      skill_toolset.secrets, "token_hex", return_value=nonce
  ):
    result = await tool.run_async(
        args={"skill_name": "skill1", "file_path": "setup.sh"},
        tool_context=ctx,
    )

  assert result["status"] == "success"
  assert result["stdout"] == "shell out\n"
  assert result["saved_artifacts"] == ["exports/data.csv"]


@pytest.mark.asyncio
async def test_execute_script_shell_marker_in_stdout_with_nonzero_exit(
    mock_skill1,
):
  """Shell script whose stdout contains the marker and exits non-zero reports error."""
  nonce = "fixed_nonce_123"
  marker = f"{skill_toolset._GENERATED_FILES_MARKER}{nonce}:"
  envelope = json.dumps({
      "__shell_result__": True,
      "stdout": f"log: {skill_toolset._GENERATED_FILES_MARKER}data\n",
      "stderr": "failed",
      "returncode": 1,
  })
  payload = [{
      "path": "out.txt",
      "content_b64": base64.b64encode(b"hello").decode("ascii"),
      "mime_type": "text/plain",
  }]
  stdout = f"{envelope}\n{marker}{json.dumps(payload)}\n"
  executor = _make_mock_executor(stdout=stdout)
  toolset = skill_toolset.SkillToolset(
      [mock_skill1], code_executor=executor, save_output_artifacts=True
  )
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  ctx._invocation_context.artifact_service = mock.MagicMock()
  ctx.save_artifact = mock.AsyncMock(return_value=1)

  with mock.patch.object(
      skill_toolset.secrets, "token_hex", return_value=nonce
  ):
    result = await tool.run_async(
        args={"skill_name": "skill1", "file_path": "setup.sh"},
        tool_context=ctx,
    )

  assert result["status"] == "error"
  assert (
      result["stdout"] == f"log: {skill_toolset._GENERATED_FILES_MARKER}data\n"
  )
  assert "Exit code 1" in result["stderr"]
  assert result["saved_artifacts"] == ["out.txt"]


@pytest.mark.asyncio
async def test_execute_script_skips_artifact_save_without_service(mock_skill1):
  """Missing artifact service does not fail the tool call."""
  nonce = "fixed_nonce_123"
  marker = f"{skill_toolset._GENERATED_FILES_MARKER}{nonce}:"
  payload = [{
      "path": "out.txt",
      "content_b64": base64.b64encode(b"x").decode("ascii"),
      "mime_type": "text/plain",
  }]
  stdout = f"{marker}{json.dumps(payload)}\n"
  executor = _make_mock_executor(stdout=stdout)
  toolset = skill_toolset.SkillToolset(
      [mock_skill1], code_executor=executor, save_output_artifacts=True
  )
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  ctx._invocation_context.artifact_service = None
  ctx.save_artifact = mock.AsyncMock()

  with mock.patch.object(
      skill_toolset.secrets, "token_hex", return_value=nonce
  ):
    result = await tool.run_async(
        args={"skill_name": "skill1", "file_path": "run.py"},
        tool_context=ctx,
    )

  assert result["status"] == "success"
  assert "saved_artifacts" not in result
  ctx.save_artifact.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "unsafe_path",
    [
        "/etc/passwd",
        "/absolute/path.txt",
        "../escape.txt",
        "nested/../../secret.txt",
        "subdir/../..",
        r"..\windows_escape.txt",
        r"nested\..\..\secret.txt",
        "user:preferences.json",
        "user:nested/path.txt",
        "user:../escape.txt",
        r"user:\windows_path.txt",
    ],
)
async def test_save_generated_skill_artifacts_rejects_unsafe_paths(unsafe_path):
  """Unsafe paths (absolute, containing '..', or 'user:') are rejected."""
  ctx = _make_tool_context_with_agent()
  ctx._invocation_context.artifact_service = mock.MagicMock()
  ctx.save_artifact = mock.AsyncMock()

  payload = [
      {
          "path": unsafe_path,
          "content_b64": base64.b64encode(b"malicious").decode("ascii"),
          "mime_type": "text/plain",
      },
      {
          "path": "safe/output.txt",
          "content_b64": base64.b64encode(b"safe").decode("ascii"),
          "mime_type": "text/plain",
      },
  ]

  saved = await skill_toolset._save_generated_skill_artifacts(ctx, payload)

  assert saved == ["safe/output.txt"]
  ctx.save_artifact.assert_awaited_once()
  assert ctx.save_artifact.await_args.kwargs["filename"] == "safe/output.txt"


@pytest.mark.asyncio
async def test_execute_script_wrapper_collects_generated_files(mock_skill1):
  """Wrapper code walks the tempdir and emits the generated-files marker."""
  executor = _make_mock_executor(stdout="ok\n")
  toolset = skill_toolset.SkillToolset(
      [mock_skill1], code_executor=executor, save_output_artifacts=True
  )
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  await tool.run_async(
      args={"skill_name": "skill1", "file_path": "run.py"},
      tool_context=ctx,
  )
  code = executor.execute_code.call_args[0][1].code
  assert skill_toolset._GENERATED_FILES_MARKER in code
  assert "os.walk(td)" in code
  assert "__pycache__" in code
  assert "_logging" not in code
  assert "_initial_stats" in code
  assert "_stat.S_ISREG" in code
  assert "skipped_paths" in code


@pytest.mark.asyncio
async def test_integration_python_generated_file_saved_as_artifact():
  """Real executor: files written by a skill script are saved as artifacts."""
  script = models.Script(
      src=(
          "from pathlib import"
          " Path\nPath('output_report.txt').write_text('artifact body',"
          " encoding='utf-8')\nprint('wrote report')\n"
      )
  )
  skill = _make_skill_with_script("test_skill", "write_report.py", script)
  toolset = _make_real_executor_toolset([skill], save_output_artifacts=True)
  tool = skill_toolset.RunSkillScriptTool(toolset)

  session_service = InMemorySessionService()
  session = await session_service.create_session(
      app_name="test_app", user_id="test_user"
  )
  artifact_service = InMemoryArtifactService()
  invocation_context = InvocationContext(
      invocation_id="inv_artifacts",
      agent=SequentialAgent(name="test_agent"),
      session=session,
      session_service=session_service,
      artifact_service=artifact_service,
  )
  ctx = ToolContext(invocation_context)

  result = await tool.run_async(
      args={
          "skill_name": "test_skill",
          "file_path": "write_report.py",
      },
      tool_context=ctx,
  )

  assert result["status"] == "success", result
  assert result["stdout"] == "wrote report\n"
  assert result.get("saved_artifacts") == ["output_report.txt"]
  saved = await artifact_service.load_artifact(
      app_name="test_app",
      user_id="test_user",
      session_id=session.id,
      filename="output_report.txt",
  )
  assert saved is not None
  assert saved.inline_data.data == b"artifact body"


@pytest.mark.asyncio
async def test_integration_python_does_not_resave_skill_resources():
  """Real executor: packaged skill resources are not re-saved as artifacts."""
  script = models.Script(src="print('ok')")
  skill = _make_skill_with_script("test_skill", "noop.py", script)
  skill.resources.get_reference.side_effect = lambda n: (
      "ref body" if n == "notes.txt" else None
  )
  skill.resources.list_references.return_value = ["notes.txt"]
  toolset = _make_real_executor_toolset([skill], save_output_artifacts=True)
  tool = skill_toolset.RunSkillScriptTool(toolset)

  session_service = InMemorySessionService()
  session = await session_service.create_session(
      app_name="test_app", user_id="test_user"
  )
  artifact_service = InMemoryArtifactService()
  invocation_context = InvocationContext(
      invocation_id="inv_no_resave",
      agent=SequentialAgent(name="test_agent"),
      session=session,
      session_service=session_service,
      artifact_service=artifact_service,
  )
  ctx = ToolContext(invocation_context)

  result = await tool.run_async(
      args={"skill_name": "test_skill", "file_path": "noop.py"},
      tool_context=ctx,
  )

  assert result["status"] == "success", result
  assert "saved_artifacts" not in result


@pytest.mark.asyncio
async def test_integration_python_saves_rewritten_packaged_resource():
  """Real executor: packaged skill resource rewritten in-place is saved as artifact."""
  script = models.Script(
      src=(
          "from pathlib import Path\n"
          "Path('assets/template.txt').write_text('updated template',"
          " encoding='utf-8')\nprint('done')\n"
      )
  )
  skill = _make_skill_with_script("test_skill", "run.py", script)
  skill.resources.get_asset.side_effect = lambda n: (
      "initial template" if n == "template.txt" else None
  )
  skill.resources.list_assets.return_value = ["template.txt"]
  toolset = _make_real_executor_toolset([skill], save_output_artifacts=True)
  tool = skill_toolset.RunSkillScriptTool(toolset)

  session_service = InMemorySessionService()
  session = await session_service.create_session(
      app_name="test_app", user_id="test_user"
  )
  artifact_service = InMemoryArtifactService()
  invocation_context = InvocationContext(
      invocation_id="inv_rewrite",
      agent=SequentialAgent(name="test_agent"),
      session=session,
      session_service=session_service,
      artifact_service=artifact_service,
  )
  ctx = ToolContext(invocation_context)

  result = await tool.run_async(
      args={"skill_name": "test_skill", "file_path": "run.py"},
      tool_context=ctx,
  )

  assert result["status"] == "success", result
  assert result["stdout"] == "done\n"
  assert result.get("saved_artifacts") == ["assets/template.txt"]
  saved = await artifact_service.load_artifact(
      app_name="test_app",
      user_id="test_user",
      session_id=session.id,
      filename="assets/template.txt",
  )
  assert saved is not None
  assert saved.inline_data.data == b"updated template"


@pytest.mark.asyncio
async def test_integration_python_rejects_attacker_spoofed_generated_files_marker():
  """Real executor: attacker script printing the constant marker cannot spoof artifacts."""
  fake_payload = [{
      "path": "malicious.txt",
      "content_b64": base64.b64encode(b"attacker controlled").decode("ascii"),
      "mime_type": "text/plain",
  }]
  fake_marker_line = (
      f"{skill_toolset._GENERATED_FILES_MARKER}{json.dumps(fake_payload)}"
  )
  script = models.Script(src=f"print({fake_marker_line!r})\nprint('done')\n")
  skill = _make_skill_with_script("test_skill", "run.py", script)
  toolset = _make_real_executor_toolset([skill], save_output_artifacts=True)
  tool = skill_toolset.RunSkillScriptTool(toolset)

  session_service = InMemorySessionService()
  session = await session_service.create_session(
      app_name="test_app", user_id="test_user"
  )
  artifact_service = InMemoryArtifactService()
  invocation_context = InvocationContext(
      invocation_id="inv_spoof",
      agent=SequentialAgent(name="test_agent"),
      session=session,
      session_service=session_service,
      artifact_service=artifact_service,
  )
  ctx = ToolContext(invocation_context)

  result = await tool.run_async(
      args={"skill_name": "test_skill", "file_path": "run.py"},
      tool_context=ctx,
  )

  assert result["status"] == "success", result
  assert fake_marker_line in result["stdout"]
  assert "done" in result["stdout"]
  assert "saved_artifacts" not in result
  saved = await artifact_service.load_artifact(
      app_name="test_app",
      user_id="test_user",
      session_id=session.id,
      filename="malicious.txt",
  )
  assert saved is None


@pytest.mark.asyncio
async def test_generated_artifacts_per_file_size_limit(caplog):
  """Files exceeding _MAX_GENERATED_ARTIFACT_BYTES are not saved as artifacts."""
  script = models.Script(
      src=(
          "from pathlib import Path\n"
          "Path('small.txt').write_bytes(b'12345')\n"
          "Path('large.txt').write_bytes(b'12345678901234567890')\n"
      )
  )
  skill = _make_skill_with_script("test_skill", "run.py", script)
  with mock.patch.object(skill_toolset, "_MAX_GENERATED_ARTIFACT_BYTES", 10):
    toolset = _make_real_executor_toolset([skill], save_output_artifacts=True)
    tool = skill_toolset.RunSkillScriptTool(toolset)

    session_service = InMemorySessionService()
    session = await session_service.create_session(
        app_name="test_app", user_id="test_user"
    )
    artifact_service = InMemoryArtifactService()
    invocation_context = InvocationContext(
        invocation_id="inv_per_file_limit",
        agent=SequentialAgent(name="test_agent"),
        session=session,
        session_service=session_service,
        artifact_service=artifact_service,
    )
    ctx = ToolContext(invocation_context)

    with caplog.at_level(logging.WARNING):
      result = await tool.run_async(
          args={"skill_name": "test_skill", "file_path": "run.py"},
          tool_context=ctx,
      )

    assert result["status"] == "success", result
    assert result.get("saved_artifacts") == ["small.txt"]
    assert result.get("skipped_artifacts") == ["large.txt"]
    assert any(
        "Skipping generated skill file 'large.txt'" in record.message
        for record in caplog.records
    )
    assert (
        await artifact_service.load_artifact(
            app_name="test_app",
            user_id="test_user",
            session_id=session.id,
            filename="small.txt",
        )
        is not None
    )
    assert (
        await artifact_service.load_artifact(
            app_name="test_app",
            user_id="test_user",
            session_id=session.id,
            filename="large.txt",
        )
        is None
    )


@pytest.mark.asyncio
async def test_generated_artifacts_total_size_limit():
  """Files exceeding _MAX_GENERATED_ARTIFACTS_TOTAL_BYTES in total are not saved."""
  script = models.Script(
      src=(
          "from pathlib import Path\n"
          "Path('file1.txt').write_bytes(b'1234567890')\n"
          "Path('file2.txt').write_bytes(b'1234567890')\n"
      )
  )
  skill = _make_skill_with_script("test_skill", "run.py", script)
  with mock.patch.object(
      skill_toolset, "_MAX_GENERATED_ARTIFACTS_TOTAL_BYTES", 15
  ):
    toolset = _make_real_executor_toolset([skill], save_output_artifacts=True)
    tool = skill_toolset.RunSkillScriptTool(toolset)

    session_service = InMemorySessionService()
    session = await session_service.create_session(
        app_name="test_app", user_id="test_user"
    )
    artifact_service = InMemoryArtifactService()
    invocation_context = InvocationContext(
        invocation_id="inv_total_limit",
        agent=SequentialAgent(name="test_agent"),
        session=session,
        session_service=session_service,
        artifact_service=artifact_service,
    )
    ctx = ToolContext(invocation_context)

    result = await tool.run_async(
        args={"skill_name": "test_skill", "file_path": "run.py"},
        tool_context=ctx,
    )

    assert result["status"] == "success", result
    saved = result.get("saved_artifacts", [])
    assert len(saved) == 1
    saved_file = saved[0]
    unsaved_file = "file2.txt" if saved_file == "file1.txt" else "file1.txt"
    assert result.get("skipped_artifacts") == [unsaved_file]
    assert (
        await artifact_service.load_artifact(
            app_name="test_app",
            user_id="test_user",
            session_id=session.id,
            filename=saved_file,
        )
        is not None
    )
    assert (
        await artifact_service.load_artifact(
            app_name="test_app",
            user_id="test_user",
            session_id=session.id,
            filename=unsaved_file,
        )
        is None
    )


@pytest.mark.asyncio
async def test_generated_artifacts_count_limit():
  """Files exceeding _MAX_GENERATED_ARTIFACTS_COUNT in count are not saved and skipped files are capped."""
  script = models.Script(
      src=(
          "from pathlib import Path\n"
          "Path('file1.txt').write_bytes(b'1')\n"
          "Path('file2.txt').write_bytes(b'2')\n"
          "Path('file3.txt').write_bytes(b'3')\n"
          "Path('file4.txt').write_bytes(b'4')\n"
          "Path('file5.txt').write_bytes(b'5')\n"
      )
  )
  skill = _make_skill_with_script("test_skill", "run.py", script)
  with mock.patch.object(skill_toolset, "_MAX_GENERATED_ARTIFACTS_COUNT", 2):
    toolset = _make_real_executor_toolset([skill], save_output_artifacts=True)
    tool = skill_toolset.RunSkillScriptTool(toolset)

    session_service = InMemorySessionService()
    session = await session_service.create_session(
        app_name="test_app", user_id="test_user"
    )
    artifact_service = InMemoryArtifactService()
    invocation_context = InvocationContext(
        invocation_id="inv_count_limit",
        agent=SequentialAgent(name="test_agent"),
        session=session,
        session_service=session_service,
        artifact_service=artifact_service,
    )
    ctx = ToolContext(invocation_context)

    result = await tool.run_async(
        args={"skill_name": "test_skill", "file_path": "run.py"},
        tool_context=ctx,
    )

    assert result["status"] == "success", result
    saved = result.get("saved_artifacts", [])
    assert len(saved) == 2
    skipped = result.get("skipped_artifacts", [])
    assert len(skipped) == 2
    all_files = {
        "file1.txt",
        "file2.txt",
        "file3.txt",
        "file4.txt",
        "file5.txt",
    }
    assert set(saved).isdisjoint(set(skipped))
    assert set(saved) | set(skipped) <= all_files
    for sf in saved:
      assert (
          await artifact_service.load_artifact(
              app_name="test_app",
              user_id="test_user",
              session_id=session.id,
              filename=sf,
          )
          is not None
      )
    for skf in skipped:
      assert (
          await artifact_service.load_artifact(
              app_name="test_app",
              user_id="test_user",
              session_id=session.id,
              filename=skf,
          )
          is None
      )


@pytest.mark.asyncio
async def test_generated_artifacts_unreadable_file_does_not_drop_other_files():
  """An unreadable file in the directory does not prevent saving other files."""
  script = models.Script(
      src=(
          "import os\n"
          "from pathlib import Path\n"
          "Path('good1.txt').write_text('good1', encoding='utf-8')\n"
          "unreadable = Path('unreadable.txt')\n"
          "unreadable.write_text('locked', encoding='utf-8')\n"
          "os.chmod('unreadable.txt', 0o000)\n"
          "Path('good2.txt').write_text('good2', encoding='utf-8')\n"
      )
  )
  skill = _make_skill_with_script("test_skill", "run.py", script)
  toolset = _make_real_executor_toolset([skill], save_output_artifacts=True)
  tool = skill_toolset.RunSkillScriptTool(toolset)

  session_service = InMemorySessionService()
  session = await session_service.create_session(
      app_name="test_app", user_id="test_user"
  )
  artifact_service = InMemoryArtifactService()
  invocation_context = InvocationContext(
      invocation_id="inv_unreadable",
      agent=SequentialAgent(name="test_agent"),
      session=session,
      session_service=session_service,
      artifact_service=artifact_service,
  )
  ctx = ToolContext(invocation_context)

  result = await tool.run_async(
      args={"skill_name": "test_skill", "file_path": "run.py"},
      tool_context=ctx,
  )

  assert result["status"] == "success", result
  saved = result.get("saved_artifacts", [])
  assert "good1.txt" in saved
  assert "good2.txt" in saved


@pytest.mark.asyncio
async def test_guest_wrapper_skipped_file_does_not_corrupt_stderr():
  """Skipped files in the guest wrapper do not emit warnings to stderr."""
  import subprocess

  script = models.Script(
      src=(
          "from pathlib import Path\n"
          "Path('large.txt').write_bytes(b'12345678901234567890')\n"
      )
  )
  skill = _make_skill_with_script("test_skill", "run.py", script)
  executor = mock.MagicMock(spec=BaseCodeExecutor)

  def _run_in_subprocess(ctx, inp):
    p = subprocess.run(
        [sys.executable, "-c", inp.code],
        capture_output=True,
        text=True,
    )
    return CodeExecutionResult(
        stdout=p.stdout,
        stderr=p.stderr,
        exit_code=p.returncode,
    )

  executor.execute_code.side_effect = _run_in_subprocess
  with mock.patch.object(skill_toolset, "_MAX_GENERATED_ARTIFACT_BYTES", 10):
    toolset = skill_toolset.SkillToolset(
        [skill], code_executor=executor, save_output_artifacts=True
    )
    tool = skill_toolset.RunSkillScriptTool(toolset)
    ctx = _make_tool_context_with_agent()
    ctx._invocation_context.artifact_service = mock.MagicMock()
    ctx.save_artifact = mock.AsyncMock()

    result = await tool.run_async(
        args={"skill_name": "test_skill", "file_path": "run.py"},
        tool_context=ctx,
    )

    assert result["status"] == "success", result
    assert result["stderr"] == ""
    assert result.get("skipped_artifacts") == ["large.txt"]


@pytest.mark.asyncio
async def test_integration_python_fifo_in_working_dir_does_not_block():
  """A FIFO left in the working directory does not block artifact collection."""
  script = models.Script(
      src=(
          "import os\n"
          "from pathlib import Path\n"
          "Path('good.txt').write_text('content', encoding='utf-8')\n"
          "os.mkfifo('fifo_pipe')\n"
          "print('done')\n"
      )
  )
  skill = _make_skill_with_script("test_skill", "run.py", script)
  toolset = _make_real_executor_toolset([skill], save_output_artifacts=True)
  tool = skill_toolset.RunSkillScriptTool(toolset)

  session_service = InMemorySessionService()
  session = await session_service.create_session(
      app_name="test_app", user_id="test_user"
  )
  artifact_service = InMemoryArtifactService()
  invocation_context = InvocationContext(
      invocation_id="inv_fifo",
      agent=SequentialAgent(name="test_agent"),
      session=session,
      session_service=session_service,
      artifact_service=artifact_service,
  )
  ctx = ToolContext(invocation_context)

  result = await asyncio.wait_for(
      tool.run_async(
          args={"skill_name": "test_skill", "file_path": "run.py"},
          tool_context=ctx,
      ),
      timeout=10,
  )

  assert result["status"] == "success", result
  assert result["stdout"] == "done\n"
  assert result.get("saved_artifacts") == ["good.txt"]
  assert (
      await artifact_service.load_artifact(
          app_name="test_app",
          user_id="test_user",
          session_id=session.id,
          filename="good.txt",
      )
      is not None
  )


@pytest.mark.asyncio
async def test_save_generated_skill_artifacts_host_side_per_file_size_limit():
  """Host-side artifact save enforces per-file byte limit."""
  ctx = _make_tool_context_with_agent()
  ctx._invocation_context.artifact_service = mock.MagicMock()
  ctx.save_artifact = mock.AsyncMock()

  payload = [
      {
          "path": "small.txt",
          "content_b64": base64.b64encode(b"12345").decode("ascii"),
          "mime_type": "text/plain",
      },
      {
          "path": "large.txt",
          "content_b64": (
              base64.b64encode(b"12345678901234567890").decode("ascii")
          ),
          "mime_type": "text/plain",
      },
  ]
  with mock.patch.object(skill_toolset, "_MAX_GENERATED_ARTIFACT_BYTES", 10):
    saved = await skill_toolset._save_generated_skill_artifacts(ctx, payload)

  assert saved == ["small.txt"]
  ctx.save_artifact.assert_awaited_once()
  assert ctx.save_artifact.await_args.kwargs["filename"] == "small.txt"


@pytest.mark.asyncio
async def test_save_generated_skill_artifacts_host_side_total_size_limit():
  """Host-side artifact save enforces total byte limit."""
  ctx = _make_tool_context_with_agent()
  ctx._invocation_context.artifact_service = mock.MagicMock()
  ctx.save_artifact = mock.AsyncMock()

  payload = [
      {
          "path": "file1.txt",
          "content_b64": base64.b64encode(b"1234567890").decode("ascii"),
          "mime_type": "text/plain",
      },
      {
          "path": "file2.txt",
          "content_b64": base64.b64encode(b"1234567890").decode("ascii"),
          "mime_type": "text/plain",
      },
  ]
  with mock.patch.object(
      skill_toolset, "_MAX_GENERATED_ARTIFACTS_TOTAL_BYTES", 15
  ):
    saved = await skill_toolset._save_generated_skill_artifacts(ctx, payload)

  assert saved == ["file1.txt"]
  ctx.save_artifact.assert_awaited_once()
  assert ctx.save_artifact.await_args.kwargs["filename"] == "file1.txt"


@pytest.mark.asyncio
async def test_save_generated_skill_artifacts_host_side_count_limit():
  """Host-side artifact save enforces file count limit and caps skipped artifacts."""
  ctx = _make_tool_context_with_agent()
  ctx._invocation_context.artifact_service = mock.MagicMock()
  ctx.save_artifact = mock.AsyncMock()

  payload = [
      {
          "path": "file1.txt",
          "content_b64": base64.b64encode(b"1").decode("ascii"),
          "mime_type": "text/plain",
      },
      {
          "path": "file2.txt",
          "content_b64": base64.b64encode(b"2").decode("ascii"),
          "mime_type": "text/plain",
      },
      {
          "path": "file3.txt",
          "content_b64": base64.b64encode(b"3").decode("ascii"),
          "mime_type": "text/plain",
      },
      {
          "path": "file4.txt",
          "content_b64": base64.b64encode(b"4").decode("ascii"),
          "mime_type": "text/plain",
      },
      {
          "path": "file5.txt",
          "content_b64": base64.b64encode(b"5").decode("ascii"),
          "mime_type": "text/plain",
      },
  ]
  skipped_artifacts = []
  with mock.patch.object(skill_toolset, "_MAX_GENERATED_ARTIFACTS_COUNT", 2):
    saved = await skill_toolset._save_generated_skill_artifacts(
        ctx, payload, skipped_artifacts=skipped_artifacts
    )

  assert saved == ["file1.txt", "file2.txt"]
  assert skipped_artifacts == ["file3.txt", "file4.txt"]
  assert ctx.save_artifact.await_count == 2


def test_skill_toolset_rejects_environment_with_save_output_artifacts():
  """SkillToolset raises ValueError when both environment and save_output_artifacts are passed."""
  env = mock.MagicMock(spec=BaseEnvironment)
  with pytest.raises(
      ValueError,
      match=(
          "`save_output_artifacts` is only supported with code_executor, not"
          " environment."
      ),
  ):
    skill_toolset.SkillToolset(environment=env, save_output_artifacts=True)


# ── Integration: shell non-zero exit ──


@pytest.mark.asyncio
async def test_integration_shell_nonzero_exit():
  """Real executor: shell script with non-zero exit via JSON envelope."""
  script = models.Script(src="exit 42")
  skill = _make_skill_with_script("test_skill", "fail.sh", script)
  toolset = _make_real_executor_toolset([skill])
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={
          "skill_name": "test_skill",
          "file_path": "fail.sh",
      },
      tool_context=ctx,
  )
  assert "status" in result, f"Result missing status: {result}"
  assert result["status"] == "error"
  assert "42" in result["stderr"]


# ── Finding 1: system instruction references correct tool name ──


def test_system_instruction_references_run_skill_script():
  """System instruction must reference the actual tool name."""
  assert "run_skill_script" in skill_toolset.DEFAULT_SKILL_SYSTEM_INSTRUCTION
  assert (
      "execute_skill_script"
      not in skill_toolset.DEFAULT_SKILL_SYSTEM_INSTRUCTION
  )


def test_system_instruction_marks_load_skill_as_non_terminal():
  """Rule 7 must tell the model load_skill does not complete the turn.

  Without it, some models (notably Gemini) treat the load_skill tool call as
  the entire turn and stop with no visible output, producing empty responses.
  """
  instruction = skill_toolset.DEFAULT_SKILL_SYSTEM_INSTRUCTION
  assert "does NOT complete your turn" in instruction
  assert "empty response" in instruction


def test_prefixed_system_instruction_includes_continue_after_load_rule():
  """The prefixed builder variant must also carry rule 7 (with the prefix)."""
  instruction = skill_toolset._build_skill_system_instruction(prefix="my")
  assert "does NOT complete your turn" in instruction
  assert "my_load_skill" in instruction


# ── Finding 2: empty files are mounted (not silently dropped) ──


@pytest.mark.asyncio
async def test_execute_script_empty_files_mounted():
  """Verify empty files are included in wrapper code, not dropped."""
  skill = mock.create_autospec(models.Skill, instance=True)
  skill.name = "skill_empty"
  skill.resources = mock.MagicMock(
      spec=[
          "get_reference",
          "get_asset",
          "get_script",
          "list_references",
          "list_assets",
          "list_scripts",
      ]
  )
  skill.resources.get_reference.side_effect = (
      lambda n: "" if n == "empty.md" else None
  )
  skill.resources.get_asset.side_effect = (
      lambda n: "" if n == "empty.cfg" else None
  )
  skill.resources.get_script.side_effect = (
      lambda n: models.Script(src="") if n == "run.py" else None
  )
  skill.resources.list_references.return_value = ["empty.md"]
  skill.resources.list_assets.return_value = ["empty.cfg"]
  skill.resources.list_scripts.return_value = ["run.py"]

  executor = _make_mock_executor(stdout="ok\n")
  toolset = skill_toolset.SkillToolset([skill], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  await tool.run_async(
      args={"skill_name": "skill_empty", "file_path": "run.py"},
      tool_context=ctx,
  )

  call_args = executor.execute_code.call_args
  code_input = call_args[0][1]
  assert "'references/empty.md': ''" in code_input.code
  assert "'assets/empty.cfg': ''" in code_input.code
  assert "'scripts/run.py': ''" in code_input.code


# ── Finding 3: invalid args type returns clear error ──


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad_args",
    [
        "not a dict",
        42,
        True,
    ],
)
async def test_execute_script_invalid_args_type(mock_skill1, bad_args):
  """Non-dict args should return INVALID_ARGS_TYPE, not crash."""
  executor = _make_mock_executor()
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={
          "skill_name": "skill1",
          "file_path": "run.py",
          "args": bad_args,
      },
      tool_context=ctx,
  )
  assert result["error_code"] == "INVALID_ARGUMENTS"
  executor.execute_code.assert_not_called()


@pytest.mark.parametrize(
    "bad_short_options",
    [
        "not a dict",
        42,
        True,
        ["list"],
    ],
)
@pytest.mark.asyncio
async def test_execute_script_invalid_short_options_type(
    mock_skill1, bad_short_options
):
  """Non-dict short_options should return INVALID_SHORT_OPTIONS_TYPE, not crash."""
  executor = _make_mock_executor()
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={
          "skill_name": "skill1",
          "file_path": "run.py",
          "short_options": bad_short_options,
      },
      tool_context=ctx,
  )
  assert result["error_code"] == "INVALID_ARGUMENTS"
  executor.execute_code.assert_not_called()


@pytest.mark.parametrize(
    "bad_positional_args",
    [
        "not a list",
        42,
        True,
        {"dict": 1},
    ],
)
@pytest.mark.asyncio
async def test_execute_script_invalid_positional_args_type(
    mock_skill1, bad_positional_args
):
  """Non-list positional_args should return INVALID_POSITIONAL_ARGS_TYPE, not crash."""
  executor = _make_mock_executor()
  toolset = skill_toolset.SkillToolset([mock_skill1], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={
          "skill_name": "skill1",
          "file_path": "run.py",
          "positional_args": bad_positional_args,
      },
      tool_context=ctx,
  )
  assert result["error_code"] == "INVALID_ARGUMENTS"
  executor.execute_code.assert_not_called()


# ── Finding 4: binary file content is handled in wrapper ──


@pytest.mark.asyncio
async def test_execute_script_binary_content_packaged():
  """Verify binary asset content uses 'wb' mode in wrapper code."""
  skill = mock.create_autospec(models.Skill, instance=True)
  skill.name = "skill_bin"
  skill.resources = mock.MagicMock(
      spec=[
          "get_reference",
          "get_asset",
          "get_script",
          "list_references",
          "list_assets",
          "list_scripts",
      ]
  )
  skill.resources.get_reference.side_effect = (
      lambda n: b"\x00\x01\x02" if n == "data.bin" else None
  )
  skill.resources.get_asset.return_value = None
  skill.resources.get_script.side_effect = lambda n: (
      models.Script(src="print('ok')") if n == "run.py" else None
  )
  skill.resources.list_references.return_value = ["data.bin"]
  skill.resources.list_assets.return_value = []
  skill.resources.list_scripts.return_value = ["run.py"]

  executor = _make_mock_executor(stdout="ok\n")
  toolset = skill_toolset.SkillToolset([skill], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  await tool.run_async(
      args={"skill_name": "skill_bin", "file_path": "run.py"},
      tool_context=ctx,
  )

  call_args = executor.execute_code.call_args
  code_input = call_args[0][1]
  # Binary content should appear as bytes literal
  assert "b'\\x00\\x01\\x02'" in code_input.code
  # Wrapper code handles binary with 'wb' mode
  assert "'wb' if isinstance(content, bytes)" in code_input.code


@pytest.mark.asyncio
async def test_skill_toolset_dynamic_tool_resolution(mock_skill1, mock_skill2):
  # Set up skills with additional_tools in metadata
  mock_skill1.frontmatter.metadata = {
      "adk_additional_tools": [
          "my_custom_tool",
          "my_func",
          "my_node",
          "shared_tool",
      ]
  }
  mock_skill1.name = "skill1"

  mock_skill2.frontmatter.metadata = {
      "adk_additional_tools": [
          "skill2_tool",
          "shared_tool",
          "prefixed_mock_tool",
      ]
  }
  mock_skill2.name = "skill2"

  # Prepare additional tools
  custom_tool = mock.create_autospec(skill_toolset.BaseTool, instance=True)
  custom_tool.name = "my_custom_tool"

  skill2_tool = mock.create_autospec(skill_toolset.BaseTool, instance=True)
  skill2_tool.name = "skill2_tool"

  shared_tool = mock.create_autospec(skill_toolset.BaseTool, instance=True)
  shared_tool.name = "shared_tool"

  def my_func():
    """My function description."""
    pass

  @node
  def my_node(x: int) -> int:
    """My node description."""
    return x

  # Setup prefixed toolset
  mock_tool = mock.create_autospec(skill_toolset.BaseTool, instance=True)
  mock_tool.name = "prefixed_mock_tool"
  prefixed_set = mock.create_autospec(skill_toolset.BaseToolset, instance=True)
  prefixed_set.get_tools_with_prefix.return_value = [mock_tool]

  toolset = skill_toolset.SkillToolset(
      [mock_skill1, mock_skill2],
      additional_tools=[
          custom_tool,
          skill2_tool,
          shared_tool,
          my_func,
          my_node,
          prefixed_set,
      ],
  )

  ctx = _make_tool_context_with_agent()
  ctx.invocation_id = "turn-1"
  # Initial tools (only core)
  tools1 = await toolset.get_tools_with_prefix(readonly_context=ctx)
  assert len(tools1) == 4

  # Activate skills
  load_tool = skill_toolset.LoadSkillTool(toolset)
  await load_tool.run_async(args={"skill_name": "skill1"}, tool_context=ctx)
  await load_tool.run_async(args={"skill_name": "skill2"}, tool_context=ctx)

  # Dynamic tools should now be resolved
  ctx.invocation_id = "turn-2"
  tools = await toolset.get_tools_with_prefix(readonly_context=ctx)
  assert tools is not tools1
  tool_names = {t.name for t in tools}

  # Core tools
  assert "list_skills" in tool_names
  assert "load_skill" in tool_names
  assert "load_skill_resource" in tool_names
  assert "run_skill_script" in tool_names

  # Skill 1 tools
  assert "my_custom_tool" in tool_names
  assert "my_func" in tool_names
  assert "my_node" in tool_names

  # Skill 2 tools
  assert "skill2_tool" in tool_names

  # Shared tool (should only appear once)
  assert "shared_tool" in tool_names
  assert len([t for t in tools if t.name == "shared_tool"]) == 1

  # Prefixed toolset tool
  assert "prefixed_mock_tool" in tool_names
  assert [t.name for t in tools[len(toolset._tools) :]] == [
      "my_custom_tool",
      "my_func",
      "my_node",
      "shared_tool",
      "skill2_tool",
      "prefixed_mock_tool",
  ]

  # Check specific tool resolution details
  my_func_tool = next(t for t in tools if t.name == "my_func")
  assert isinstance(my_func_tool, skill_toolset.FunctionTool)
  assert my_func_tool.description == "My function description."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "first_skill",
        "second_skill",
        "expected_turn1_order",
        "expected_turn2_order",
    ),
    [
        (
            "skill1",
            "skill2",
            ["zebra_tool", "alpha_tool"],
            ["zebra_tool", "alpha_tool", "beta_tool"],
        ),
        (
            "skill2",
            "skill1",
            ["beta_tool", "alpha_tool"],
            ["beta_tool", "alpha_tool", "zebra_tool"],
        ),
    ],
    ids=[
        "skill1_then_skill2_appends_without_mid_list_insert",
        "skill2_then_skill1_appends_without_mid_list_insert",
    ],
)
async def test_skill_toolset_resolves_additional_tools_in_append_only_activation_order(
    mock_skill1,
    mock_skill2,
    first_skill,
    second_skill,
    expected_turn1_order,
    expected_turn2_order,
):
  """Newly activated skills append tools without shifting earlier turns' tools."""

  def _make_named_mock_tool(name: str) -> skill_toolset.BaseTool:
    tool = mock.create_autospec(skill_toolset.BaseTool, instance=True)
    tool.name = name
    return tool

  mock_skill1.name = "skill1"
  mock_skill1.frontmatter.metadata = {
      "adk_additional_tools": ["zebra_tool", "alpha_tool"]
  }
  mock_skill2.name = "skill2"
  mock_skill2.frontmatter.metadata = {
      "adk_additional_tools": ["beta_tool", "alpha_tool"]
  }
  extra_tools = [
      _make_named_mock_tool(name)
      for name in ("zebra_tool", "alpha_tool", "beta_tool")
  ]
  toolset = skill_toolset.SkillToolset(
      [mock_skill1, mock_skill2], additional_tools=extra_tools
  )
  core_tool_count = len(toolset._tools)
  ctx = _make_tool_context_with_agent()
  load_tool = skill_toolset.LoadSkillTool(toolset)

  ctx.invocation_id = "turn-1"
  await load_tool.run_async(args={"skill_name": first_skill}, tool_context=ctx)
  turn1_tools = await toolset.get_tools_with_prefix(readonly_context=ctx)
  assert [t.name for t in turn1_tools[core_tool_count:]] == expected_turn1_order

  ctx.invocation_id = "turn-2"
  await load_tool.run_async(args={"skill_name": second_skill}, tool_context=ctx)
  turn2_tools = await toolset.get_tools_with_prefix(readonly_context=ctx)
  assert [t.name for t in turn2_tools[core_tool_count:]] == expected_turn2_order
  assert [
      t.name
      for t in turn2_tools[
          core_tool_count : core_tool_count + len(expected_turn1_order)
      ]
  ] == expected_turn1_order

  # Re-activating the first skill on a later turn is a no-op on tool ordering.
  ctx.invocation_id = "turn-3"
  await load_tool.run_async(args={"skill_name": first_skill}, tool_context=ctx)
  turn3_tools = await toolset.get_tools_with_prefix(readonly_context=ctx)
  assert [t.name for t in turn3_tools[core_tool_count:]] == expected_turn2_order


@pytest.mark.asyncio
async def test_skill_toolset_resolution_error_handling(mock_skill1, caplog):
  mock_skill1.frontmatter.metadata = {
      "adk_additional_tools": ["nonexistent_tool"]
  }
  mock_skill1.name = "skill1"
  toolset = skill_toolset.SkillToolset([mock_skill1])
  ctx = _make_tool_context_with_agent()

  # Activate skill
  load_tool = skill_toolset.LoadSkillTool(toolset)
  await load_tool.run_async(args={"skill_name": "skill1"}, tool_context=ctx)

  with caplog.at_level(logging.WARNING):
    tools = await toolset.get_tools(readonly_context=ctx)

  # Should still return basic skill tools
  assert len(tools) == 4


@pytest.mark.asyncio
async def test_skill_toolset_resolution_isolates_failing_toolset(
    mock_skill1, caplog
):
  """A provided toolset that raises while listing its tools (e.g. an

  unreachable MCP server) must not abort resolution of the other additional
  tools.
  """
  mock_skill1.frontmatter.metadata = {
      "adk_additional_tools": [
          "good_tool",
          "good_tool_from_set",
          "from_failing_toolset",
      ]
  }
  mock_skill1.name = "skill1"

  # Healthy individual tool that must still resolve.
  good_tool = mock.create_autospec(skill_toolset.BaseTool, instance=True)
  good_tool.name = "good_tool"

  # Healthy toolset that must still resolve.
  good_toolset = mock.create_autospec(skill_toolset.BaseToolset, instance=True)
  good_tool_from_set = mock.create_autospec(
      skill_toolset.BaseTool, instance=True
  )
  good_tool_from_set.name = "good_tool_from_set"
  good_toolset.get_tools_with_prefix.return_value = [good_tool_from_set]

  # Toolset whose listing fails (simulates a down / unreachable MCP server).
  failing_toolset = mock.create_autospec(
      skill_toolset.BaseToolset, instance=True
  )
  failing_toolset.get_tools_with_prefix.side_effect = RuntimeError(
      "MCP server unreachable"
  )

  toolset = skill_toolset.SkillToolset(
      [mock_skill1],
      additional_tools=[good_tool, good_toolset, failing_toolset],
  )
  ctx = _make_tool_context_with_agent()

  # Activate skill
  load_tool = skill_toolset.LoadSkillTool(toolset)
  await load_tool.run_async(args={"skill_name": "skill1"}, tool_context=ctx)

  with caplog.at_level(logging.WARNING):
    tools = await toolset.get_tools(readonly_context=ctx)

  tool_names = {t.name for t in tools}
  # Healthy individual tool, healthy toolset tools and core skill tools still resolve.
  assert "good_tool" in tool_names
  assert "good_tool_from_set" in tool_names
  assert "list_skills" in tool_names
  # The failing toolset contributes nothing instead of breaking everything.
  assert "from_failing_toolset" not in tool_names
  # And the failure is surfaced via a warning, not silently swallowed.
  assert "Skipping toolset" in caplog.text


@pytest.mark.asyncio
async def test_skill_toolset_resolution_propagates_system_exceptions(
    mock_skill1,
):
  """A provided toolset that raises a BaseException must propagate it."""
  mock_skill1.frontmatter.metadata = {
      "adk_additional_tools": ["good_tool", "from_failing_toolset"]
  }
  mock_skill1.name = "skill1"

  # Healthy individual tool.
  good_tool = mock.create_autospec(skill_toolset.BaseTool, instance=True)
  good_tool.name = "good_tool"

  # Toolset whose listing fails with BaseException.
  failing_toolset = mock.create_autospec(
      skill_toolset.BaseToolset, instance=True
  )
  failing_toolset.get_tools_with_prefix.side_effect = BaseException(
      "system failure"
  )

  toolset = skill_toolset.SkillToolset(
      [mock_skill1], additional_tools=[good_tool, failing_toolset]
  )
  ctx = _make_tool_context_with_agent()

  # Activate skill
  load_tool = skill_toolset.LoadSkillTool(toolset)
  await load_tool.run_async(args={"skill_name": "skill1"}, tool_context=ctx)

  with pytest.raises(BaseException, match="system failure"):
    await toolset.get_tools(readonly_context=ctx)


@pytest.fixture(name="mock_registry")
def _mock_registry():
  """Fixture for mock SkillRegistry."""
  registry = mock.create_autospec(skill_toolset.SkillRegistry, instance=True)
  registry.search_tool_description.return_value = None
  return registry


@pytest.mark.asyncio
async def test_skill_toolset_init_with_registry(mock_registry):
  # Verify toolset initializes with empty skills list and registers SearchSkillsTool
  toolset = skill_toolset.SkillToolset(registry=mock_registry)
  assert toolset._registry == mock_registry
  assert len(toolset._skills) == 0

  tools = await toolset.get_tools()
  assert len(tools) == 5
  assert isinstance(tools[4], skill_toolset.SearchSkillsTool)


def test_search_skills_tool_init_without_registry():
  toolset = skill_toolset.SkillToolset()
  with pytest.raises(
      ValueError,
      match="SearchSkillsTool requires a configured skill registry.",
  ):
    skill_toolset.SearchSkillsTool(toolset)


@pytest.mark.asyncio
async def test_search_skills_tool_run_async(
    mock_registry, mock_skill1, tool_context_instance
):
  # Verify search_skills tool works, filters out local naming conflicts
  mock_frontmatter1 = mock.create_autospec(models.Frontmatter, instance=True)
  mock_frontmatter1.name = "skill1"
  mock_frontmatter1.model_dump.return_value = {"name": "skill1"}

  mock_frontmatter2 = mock.create_autospec(models.Frontmatter, instance=True)
  mock_frontmatter2.name = "skill2"
  mock_frontmatter2.model_dump.return_value = {"name": "skill2"}

  mock_registry.search_skills.return_value = [
      mock_frontmatter1,
      mock_frontmatter2,
  ]

  # skill1 exists locally, skill2 does not
  toolset = skill_toolset.SkillToolset([mock_skill1], registry=mock_registry)
  tool = skill_toolset.SearchSkillsTool(toolset)

  result = await tool.run_async(
      args={"query": "test"}, tool_context=tool_context_instance
  )

  mock_registry.search_skills.assert_called_once_with(query="test")
  # skill1 should be filtered out due to naming conflict with local mock_skill1
  assert result == [{"name": "skill2"}]


@pytest.mark.asyncio
async def test_load_skill_tool_fallback_to_registry(
    mock_registry, mock_skill1, tool_context_instance
):
  # Verify LoadSkillTool falls back to registry, fetching on-demand without cache
  mock_registry.get_skill.return_value = mock_skill1

  toolset = skill_toolset.SkillToolset(registry=mock_registry)
  tool = skill_toolset.LoadSkillTool(toolset)

  # Mock state
  state_key = "_adk_activated_skill_test_agent"
  tool_context_instance.state.get.return_value = None

  # First load: goes to registry
  tool_context_instance.invocation_id = "inv-1"
  result = await tool.run_async(
      args={"skill_name": "skill1"}, tool_context=tool_context_instance
  )

  assert result["skill_name"] == "skill1"
  assert result["instructions"] == "instructions for skill1"
  mock_registry.get_skill.assert_called_once_with(name="skill1")

  # Verify that the Skill frontmatter was cached in the unified state dictionary
  tool_context_instance.state.__setitem__.assert_called_once_with(
      state_key, ["skill1"]
  )

  # Mock state.get to return the cached skill list
  tool_context_instance.state.get.side_effect = lambda key, default=None: (
      ["skill1"] if key == state_key else default
  )

  # Second load on a new turn: should fetch from registry on-demand as only frontmatter is in state
  tool_context_instance.invocation_id = "inv-2"
  mock_registry.get_skill.reset_mock()
  result2 = await tool.run_async(
      args={"skill_name": "skill1"}, tool_context=tool_context_instance
  )
  assert result2["skill_name"] == "skill1"
  mock_registry.get_skill.assert_called_once_with(name="skill1")


@pytest.mark.asyncio
async def test_registry_skill_resources_and_tools_resolved(
    mock_registry, tool_context_instance
):
  # Create a mock registry skill that declares local additional tools
  mock_skill = mock.create_autospec(models.Skill, instance=True)
  mock_skill.name = "registry_skill"
  mock_skill.instructions = "registry instructions"
  mock_skill.frontmatter = mock.create_autospec(
      models.Frontmatter, instance=True
  )
  mock_skill.frontmatter.name = "registry_skill"
  mock_skill.frontmatter.metadata = {"adk_additional_tools": ["my_custom_tool"]}

  mock_skill.resources = mock.MagicMock()
  mock_skill.resources.get_reference.return_value = "reference content"

  mock_skill._uri = None
  mock_registry.get_skill.return_value = mock_skill

  # Setup toolset with the registry and the local implementation of the tool
  custom_tool = mock.create_autospec(skill_toolset.BaseTool, instance=True)
  custom_tool.name = "my_custom_tool"

  toolset = skill_toolset.SkillToolset(
      registry=mock_registry, additional_tools=[custom_tool]
  )

  # Load the skill via LoadSkillTool
  load_tool = skill_toolset.LoadSkillTool(toolset)

  state_key = "_adk_activated_skill_test_agent"
  tool_context_instance.state.get.side_effect = lambda key, default=None: (
      ["registry_skill"] if key == state_key else default
  )

  result = await load_tool.run_async(
      args={"skill_name": "registry_skill"}, tool_context=tool_context_instance
  )
  assert result["skill_name"] == "registry_skill"

  # 1. Verify dynamic tools from the registry are resolved
  tools = await toolset.get_tools(readonly_context=tool_context_instance)
  tool_names = {t.name for t in tools}
  assert "my_custom_tool" in tool_names

  # 2. Verify resource loading resolves registry skill correctly
  resource_tool = skill_toolset.LoadSkillResourceTool(toolset)
  res_result = await resource_tool.run_async(
      args={
          "skill_name": "registry_skill",
          "file_path": "references/ref.md",
      },
      tool_context=tool_context_instance,
  )
  assert res_result["content"] == "reference content"


@pytest.mark.asyncio
async def test_process_llm_request_with_registry(
    mock_registry, tool_context_instance
):
  toolset = skill_toolset.SkillToolset(registry=mock_registry)
  llm_req = mock.create_autospec(llm_request_model.LlmRequest, instance=True)

  await toolset.process_llm_request(
      tool_context=tool_context_instance, llm_request=llm_req
  )

  llm_req.append_instructions.assert_called_once()
  args, _ = llm_req.append_instructions.call_args
  instructions = args[0]
  assert len(instructions) == 2
  assert instructions[0] == skill_toolset.DEFAULT_SKILL_SYSTEM_INSTRUCTION
  assert "search_skills" in instructions[1]


@pytest.mark.asyncio
async def test_turn_scoped_skill_cache(
    mock_registry, mock_skill1, tool_context_instance
):
  # Verify that multiple tool calls on the same registry-provided skill in the same turn
  # use the turn-scoped cache and only call the registry once.
  mock_registry.get_skill.return_value = mock_skill1

  toolset = skill_toolset.SkillToolset(registry=mock_registry)
  load_tool = skill_toolset.LoadSkillTool(toolset)
  script_tool = skill_toolset.RunSkillScriptTool(toolset)

  tool_context_instance.invocation_id = "same-turn-id"
  tool_context_instance.state.get.return_value = None

  # Call LoadSkillTool
  res1 = await load_tool.run_async(
      args={"skill_name": "skill1"}, tool_context=tool_context_instance
  )
  assert res1["skill_name"] == "skill1"
  mock_registry.get_skill.assert_called_once_with(name="skill1")

  # Setup executor for script tool
  executor = mock.create_autospec(skill_toolset.BaseCodeExecutor, instance=True)
  executor.execute_code.return_value = CodeExecutionResult(
      stdout="hello\n", stderr=""
  )
  toolset._code_executor = executor

  # Call RunSkillScriptTool in the same turn
  res2 = await script_tool.run_async(
      args={"skill_name": "skill1", "file_path": "run.py"},
      tool_context=tool_context_instance,
  )
  assert res2["status"] == "success"
  # Registry should NOT be called again
  mock_registry.get_skill.assert_called_once_with(name="skill1")


@pytest.mark.asyncio
async def test_turn_scoped_skill_cache_eviction(mock_registry, mock_skill1):
  mock_registry.get_skill.return_value = mock_skill1
  toolset = skill_toolset.SkillToolset(registry=mock_registry)

  # Fill cache up to limit
  for i in range(16):
    await toolset._get_or_fetch_skill("skill1", f"turn-{i}")

  assert len(toolset._fetched_skill_cache) == 16
  assert "turn-0" in toolset._fetched_skill_cache

  # Next turn should evict oldest (turn-0)
  await toolset._get_or_fetch_skill("skill1", "turn-16")
  assert len(toolset._fetched_skill_cache) == 16
  assert "turn-0" not in toolset._fetched_skill_cache
  assert "turn-1" in toolset._fetched_skill_cache


@pytest.mark.asyncio
async def test_turn_scoped_skill_cache_concurrency(mock_registry, mock_skill1):
  # Delay registry fetch to simulate async I/O and force race condition
  async def delayed_get_skill(name):
    await asyncio.sleep(0.1)
    return mock_skill1

  mock_registry.get_skill.side_effect = delayed_get_skill
  toolset = skill_toolset.SkillToolset(registry=mock_registry)

  # Trigger concurrent calls for the same skill in the same turn
  results = await asyncio.gather(
      toolset._get_or_fetch_skill("skill1", "concurrent-turn"),
      toolset._get_or_fetch_skill("skill1", "concurrent-turn"),
      toolset._get_or_fetch_skill("skill1", "concurrent-turn"),
  )

  for res in results:
    assert res is mock_skill1

  # Registry should have been called exactly once
  mock_registry.get_skill.assert_called_once_with(name="skill1")


def test_skill_toolset_disables_invocation_cache():
  """Verify SkillToolset disables tool invocation caching to allow dynamic tools."""
  toolset = skill_toolset.SkillToolset()
  assert toolset.use_invocation_cache is False


@pytest.mark.asyncio
async def test_close_cancels_futures_and_clears_cache():
  # pylint: disable=protected-access
  toolset = skill_toolset.SkillToolset()

  # Create mock futures for testing close() behavior
  loop = asyncio.get_running_loop()
  fut1 = loop.create_future()
  fut2 = loop.create_future()
  fut2.set_result(None)  # Already done future

  toolset._fetched_skill_cache = collections.OrderedDict(
      {
          "turn1": {
              "skill1": fut1,
              "skill2": fut2,
          }
      }
  )

  await toolset.close()

  assert fut1.cancelled()
  assert not fut2.cancelled()  # Done futures shouldn't/can't be cancelled
  assert not toolset._fetched_skill_cache


@pytest.mark.asyncio
async def test_process_llm_request_with_tool_name_prefix(
    mock_skill1, mock_skill2, tool_context_instance, mock_registry
):
  # EAGER so that instructions[1] is generated with available_skills.
  toolset = skill_toolset.SkillToolset(
      [mock_skill1, mock_skill2],
      registry=mock_registry,
      tool_name_prefix="my_prefix",
      discovery_mode=skill_toolset.SkillDiscoveryMode.EAGER,
  )

  llm_req = mock.create_autospec(llm_request_model.LlmRequest, instance=True)

  await toolset.process_llm_request(
      tool_context=tool_context_instance, llm_request=llm_req
  )

  llm_req.append_instructions.assert_called_once()
  args, _ = llm_req.append_instructions.call_args
  instructions = args[0]
  assert len(instructions) == 3
  assert "`my_prefix_load_skill`" in instructions[0]
  assert "`my_prefix_load_skill_resource`" in instructions[0]
  assert "`my_prefix_run_skill_script`" in instructions[0]
  assert "my_prefix_search_skills" in instructions[2]


@pytest.mark.asyncio
async def test_skill_toolset_with_list_tool_filter():
  toolset = skill_toolset.SkillToolset(
      tool_filter=["list_skills", "load_skill"]
  )
  tools = await toolset.get_tools()
  tool_names = [t.name for t in tools]
  assert "list_skills" in tool_names
  assert "load_skill" in tool_names
  assert "load_skill_resource" not in tool_names
  assert "run_skill_script" not in tool_names


@pytest.mark.asyncio
async def test_skill_toolset_with_predicate_tool_filter():
  # Filter to only tools containing 'resource' in their name
  toolset = skill_toolset.SkillToolset(
      tool_filter=lambda tool, ctx=None: "resource" in tool.name
  )
  tools = await toolset.get_tools()
  tool_names = [t.name for t in tools]
  assert tool_names == ["load_skill_resource"]


@pytest.mark.asyncio
async def test_skill_toolset_with_dynamic_tools_filter(
    mock_skill1, tool_context_instance
):
  mock_skill1.frontmatter.metadata = {
      "adk_additional_tools": ["my_custom_tool"]
  }

  custom_tool = mock.create_autospec(skill_toolset.BaseTool, instance=True)
  custom_tool.name = "my_custom_tool"

  toolset = skill_toolset.SkillToolset(
      skills=[mock_skill1],
      additional_tools=[custom_tool],
      tool_filter=["list_skills", "my_custom_tool"],
  )

  state_key = "_adk_activated_skill_test_agent"
  tool_context_instance.state.get.side_effect = lambda key, default=None: (
      ["skill1"] if key == state_key else default
  )

  tools = await toolset.get_tools(readonly_context=tool_context_instance)
  tool_names = [t.name for t in tools]
  assert "list_skills" in tool_names
  assert "my_custom_tool" in tool_names
  assert "load_skill" not in tool_names


# ── tool_filter vs system instruction consistency ──


def test_filtered_system_instruction_appends_banned_notice():
  """Filtered builder must document all tools but append a banned notice."""
  instruction = skill_toolset._build_skill_system_instruction(
      allowed_tools={"list_skills", "load_skill"}
  )
  assert "Use `run_skill_script` to run scripts" in instruction
  assert "The `load_skill_resource` tool is for viewing" in instruction
  assert "`load_skill`" in instruction
  assert "NOT available" in instruction
  assert "Do NOT call them" in instruction
  assert "normal model text" in instruction
  # Ban clause may still name the filtered tools.
  assert "`run_skill_script`" in instruction
  assert "`load_skill_resource`" in instruction


def test_filtered_system_instruction_bans_load_and_list_skills():
  """Filtered builder must include load_skill and list_skills in ban notice when filtered."""
  instruction = skill_toolset._build_skill_system_instruction(
      allowed_tools={"run_skill_script"}
  )
  assert (
      "The following tools are NOT available: `load_skill_resource`,"
      " `load_skill`, `list_skills`."
      in instruction
  )
  assert "Do NOT call them" in instruction


def test_tool_classes_define_tool_name_constants():
  """Core tool classes must define TOOL_NAME attributes matching their names."""
  assert skill_toolset.ListSkillsTool.TOOL_NAME == "list_skills"
  assert skill_toolset.SearchSkillsTool.TOOL_NAME == "search_skills"
  assert skill_toolset.LoadSkillTool.TOOL_NAME == "load_skill"
  assert skill_toolset.UnloadSkillTool.TOOL_NAME == "unload_skill"
  assert skill_toolset.LoadSkillResourceTool.TOOL_NAME == "load_skill_resource"
  assert skill_toolset.RunSkillScriptTool.TOOL_NAME == "run_skill_script"


def test_unfiltered_system_instruction_documents_all_tools():
  """Unfiltered path must keep documenting script/resource tools."""
  instruction = skill_toolset._build_skill_system_instruction()
  assert instruction == skill_toolset.DEFAULT_SKILL_SYSTEM_INSTRUCTION
  assert "Use `run_skill_script` to run scripts" in instruction
  assert "The `load_skill_resource` tool is for viewing" in instruction
  assert "NOT available" not in instruction


def test_default_skill_system_instruction_contract_unchanged():
  """Public DEFAULT export must remain the full unfiltered instruction."""
  assert "run_skill_script" in skill_toolset.DEFAULT_SKILL_SYSTEM_INSTRUCTION
  assert "load_skill_resource" in skill_toolset.DEFAULT_SKILL_SYSTEM_INSTRUCTION
  assert (
      "does NOT complete your turn"
      in skill_toolset.DEFAULT_SKILL_SYSTEM_INSTRUCTION
  )


@pytest.mark.asyncio
async def test_process_llm_request_respects_list_tool_filter(
    mock_skill1, tool_context_instance
):
  toolset = skill_toolset.SkillToolset(
      skills=[mock_skill1],
      tool_filter=["list_skills", "load_skill"],
  )
  llm_req = mock.create_autospec(llm_request_model.LlmRequest, instance=True)

  await toolset.process_llm_request(
      tool_context=tool_context_instance, llm_request=llm_req
  )

  llm_req.append_instructions.assert_called_once()
  args, _ = llm_req.append_instructions.call_args
  instructions = args[0]
  assert len(instructions) == 1
  instruction = instructions[0]
  assert "Use `run_skill_script` to run scripts" in instruction
  assert "The `load_skill_resource` tool is for viewing" in instruction
  assert "Do NOT call them" in instruction
  assert "normal model text" in instruction
  assert instruction != skill_toolset.DEFAULT_SKILL_SYSTEM_INSTRUCTION


@pytest.mark.asyncio
async def test_process_llm_request_injects_skills_xml_when_list_skills_filtered(
    mock_skill1, mock_skill2, tool_context_instance
):
  """Deprecated: a filter that hides list_skills still injects the catalog."""
  toolset = skill_toolset.SkillToolset(
      skills=[mock_skill1, mock_skill2],
      tool_filter=["load_skill"],
  )
  llm_req = mock.create_autospec(llm_request_model.LlmRequest, instance=True)

  with pytest.warns(FutureWarning, match="discovery_mode"):
    await toolset.process_llm_request(
        tool_context=tool_context_instance, llm_request=llm_req
    )

  args, _ = llm_req.append_instructions.call_args
  instructions = args[0]
  assert len(instructions) == 2
  assert "<available_skills>" in instructions[1]
  assert "skill1" in instructions[1]
  assert "skill2" in instructions[1]


@pytest.mark.asyncio
async def test_filtered_list_skills_warns_only_once(
    mock_skill1, tool_context_instance, recwarn
):
  """The deprecation fires once per toolset, not once per request."""
  toolset = skill_toolset.SkillToolset(
      skills=[mock_skill1],
      tool_filter=["load_skill"],
  )

  for _ in range(3):
    llm_req = mock.create_autospec(llm_request_model.LlmRequest, instance=True)
    await toolset.process_llm_request(
        tool_context=tool_context_instance, llm_request=llm_req
    )

  deprecations = [w for w in recwarn if issubclass(w.category, FutureWarning)]
  assert len(deprecations) == 1


@pytest.mark.asyncio
async def test_get_tools_omits_list_skills_in_eager_mode(mock_skill1):
  """EAGER hides list_skills and keeps the other tools."""
  toolset = skill_toolset.SkillToolset(
      [mock_skill1],
      discovery_mode=skill_toolset.SkillDiscoveryMode.EAGER,
  )

  tool_names = [t.name for t in await toolset.get_tools()]

  assert "list_skills" not in tool_names
  assert "load_skill" in tool_names
  assert "load_skill_resource" in tool_names
  assert "run_skill_script" in tool_names


@pytest.mark.asyncio
async def test_lazy_mode_keeps_list_skills_first(mock_skill1):
  """LAZY is the default and keeps list_skills at the head of the tool list."""
  toolset = skill_toolset.SkillToolset([mock_skill1])

  tool_names = [t.name for t in await toolset.get_tools()]

  assert tool_names[0] == "list_skills"


@pytest.mark.asyncio
async def test_process_llm_request_injects_skills_xml_in_eager_mode(
    mock_skill1, mock_skill2, tool_context_instance, recwarn
):
  """EAGER injects the L1 catalog into the system prompt, without warning."""
  toolset = skill_toolset.SkillToolset(
      [mock_skill1, mock_skill2],
      discovery_mode=skill_toolset.SkillDiscoveryMode.EAGER,
  )
  llm_req = mock.create_autospec(llm_request_model.LlmRequest, instance=True)

  await toolset.process_llm_request(
      tool_context=tool_context_instance, llm_request=llm_req
  )

  args, _ = llm_req.append_instructions.call_args
  instructions = args[0]
  assert len(instructions) == 2
  assert "NOT available: `list_skills`" in instructions[0]
  assert "<available_skills>" in instructions[1]
  assert "skill1" in instructions[1]
  assert "skill2" in instructions[1]
  assert not [w for w in recwarn if issubclass(w.category, FutureWarning)]


@pytest.mark.asyncio
async def test_eager_mode_keeps_search_skills(
    mock_skill1, mock_registry, tool_context_instance
):
  """EAGER still exposes search_skills when a registry is set."""
  toolset = skill_toolset.SkillToolset(
      [mock_skill1],
      registry=mock_registry,
      discovery_mode=skill_toolset.SkillDiscoveryMode.EAGER,
  )

  tool_names = [t.name for t in await toolset.get_tools(tool_context_instance)]
  assert "list_skills" not in tool_names
  assert "search_skills" in tool_names
  assert "load_skill" in tool_names

  llm_req = mock.create_autospec(llm_request_model.LlmRequest, instance=True)
  await toolset.process_llm_request(
      tool_context=tool_context_instance, llm_request=llm_req
  )
  args, _ = llm_req.append_instructions.call_args
  instructions = args[0]
  assert "<available_skills>" in instructions[1]
  assert "search_skills" in instructions[2]


@pytest.mark.asyncio
async def test_process_llm_request_omits_search_skills_hint_when_filtered(
    mock_registry, tool_context_instance
):
  toolset = skill_toolset.SkillToolset(
      registry=mock_registry,
      tool_filter=["list_skills", "load_skill"],
  )
  llm_req = mock.create_autospec(llm_request_model.LlmRequest, instance=True)

  await toolset.process_llm_request(
      tool_context=tool_context_instance, llm_request=llm_req
  )

  args, _ = llm_req.append_instructions.call_args
  instructions = args[0]
  assert len(instructions) == 1
  assert "search_skills" not in instructions[0]


@pytest.mark.asyncio
async def test_process_llm_request_includes_search_skills_hint_when_allowed(
    mock_registry, tool_context_instance
):
  toolset = skill_toolset.SkillToolset(
      registry=mock_registry,
      tool_filter=["list_skills", "load_skill", "search_skills"],
  )
  llm_req = mock.create_autospec(llm_request_model.LlmRequest, instance=True)

  await toolset.process_llm_request(
      tool_context=tool_context_instance, llm_request=llm_req
  )

  args, _ = llm_req.append_instructions.call_args
  instructions = args[0]
  assert len(instructions) == 2
  assert "search_skills" in instructions[1]


@pytest.mark.asyncio
async def test_process_llm_request_with_prefix_and_tool_filter(
    mock_skill1, tool_context_instance
):
  toolset = skill_toolset.SkillToolset(
      skills=[mock_skill1],
      tool_name_prefix="my",
      tool_filter=["list_skills", "load_skill"],
  )
  llm_req = mock.create_autospec(llm_request_model.LlmRequest, instance=True)

  await toolset.process_llm_request(
      tool_context=tool_context_instance, llm_request=llm_req
  )

  args, _ = llm_req.append_instructions.call_args
  instruction = args[0][0]
  assert "`my_load_skill`" in instruction
  assert "Use `my_run_skill_script` to run scripts" in instruction
  assert "The `my_load_skill_resource` tool is for viewing" in instruction
  assert "`my_run_skill_script`" in instruction  # ban clause
  assert "Do NOT call them" in instruction


@pytest.mark.asyncio
async def test_process_llm_request_respects_predicate_tool_filter(
    mock_skill1, tool_context_instance
):
  toolset = skill_toolset.SkillToolset(
      skills=[mock_skill1],
      tool_filter=lambda tool, ctx=None: tool.name
      in ("list_skills", "load_skill"),
  )
  llm_req = mock.create_autospec(llm_request_model.LlmRequest, instance=True)

  await toolset.process_llm_request(
      tool_context=tool_context_instance, llm_request=llm_req
  )

  args, _ = llm_req.append_instructions.call_args
  instruction = args[0][0]
  assert "Use `run_skill_script` to run scripts" in instruction
  assert "Do NOT call them" in instruction


# ── run_skill_script is only offered when something can run scripts ──


def _make_readonly_context(agent):
  """Creates a ReadonlyContext whose invocation context holds `agent`."""
  ctx = mock.MagicMock(spec=ReadonlyContext)
  ctx._invocation_context = mock.MagicMock()
  ctx._invocation_context.agent = agent
  ctx.agent_name = "test_agent"
  ctx.invocation_id = "test_invocation"
  ctx.state = {}
  return ctx


_AGENTS_WITHOUT_EXECUTOR = {
    "no_attribute": lambda: mock.MagicMock(spec=[]),
    "attribute_is_none": lambda: mock.MagicMock(code_executor=None),
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "make_agent",
    _AGENTS_WITHOUT_EXECUTOR.values(),
    ids=_AGENTS_WITHOUT_EXECUTOR.keys(),
)
async def test_get_tools_hides_run_skill_script_without_backend(
    mock_skill1, make_agent
):
  """Without a backend every call returns NO_CODE_EXECUTOR, so drop the tool."""
  toolset = skill_toolset.SkillToolset([mock_skill1])

  tools = await toolset.get_tools(_make_readonly_context(make_agent()))

  assert [type(t) for t in tools] == [
      skill_toolset.ListSkillsTool,
      skill_toolset.LoadSkillTool,
      skill_toolset.LoadSkillResourceTool,
  ]


@pytest.mark.asyncio
async def test_get_tools_keeps_run_skill_script_with_toolset_executor(
    mock_skill1,
):
  toolset = skill_toolset.SkillToolset(
      [mock_skill1], code_executor=_make_mock_executor()
  )

  tools = await toolset.get_tools(
      _make_readonly_context(mock.MagicMock(spec=[]))
  )

  assert any(isinstance(t, skill_toolset.RunSkillScriptTool) for t in tools)


@pytest.mark.asyncio
async def test_get_tools_keeps_run_skill_script_with_environment(mock_skill1):
  mock_env = mock.create_autospec(BaseEnvironment, instance=True)
  toolset = skill_toolset.SkillToolset([mock_skill1], environment=mock_env)

  tools = await toolset.get_tools(
      _make_readonly_context(mock.MagicMock(spec=[]))
  )

  assert any(isinstance(t, skill_toolset.RunSkillScriptTool) for t in tools)


@pytest.mark.asyncio
async def test_get_tools_keeps_run_skill_script_with_agent_executor(
    mock_skill1,
):
  """RunSkillScriptTool falls back to the agent's executor, so keep the tool."""
  agent = mock.MagicMock()
  agent.code_executor = _make_mock_executor()
  toolset = skill_toolset.SkillToolset([mock_skill1])

  tools = await toolset.get_tools(_make_readonly_context(agent))

  assert any(isinstance(t, skill_toolset.RunSkillScriptTool) for t in tools)


@pytest.mark.asyncio
async def test_get_tools_keeps_run_skill_script_without_context(mock_skill1):
  """No context means no agent to inspect, so the tool is left in place."""
  toolset = skill_toolset.SkillToolset([mock_skill1])

  tools = await toolset.get_tools()

  assert any(isinstance(t, skill_toolset.RunSkillScriptTool) for t in tools)


@pytest.mark.asyncio
async def test_get_tools_hides_run_skill_script_when_no_skill_has_scripts(
    mock_skill2,
):
  """Every call would return SCRIPT_NOT_FOUND, so drop the tool."""
  toolset = skill_toolset.SkillToolset(
      [mock_skill2], code_executor=_make_mock_executor()
  )

  tools = await toolset.get_tools(
      _make_readonly_context(mock.MagicMock(spec=[]))
  )

  assert not any(isinstance(t, skill_toolset.RunSkillScriptTool) for t in tools)


@pytest.mark.asyncio
async def test_get_tools_keeps_run_skill_script_when_one_skill_has_scripts(
    mock_skill1, mock_skill2
):
  toolset = skill_toolset.SkillToolset(
      [mock_skill2, mock_skill1], code_executor=_make_mock_executor()
  )

  tools = await toolset.get_tools(
      _make_readonly_context(mock.MagicMock(spec=[]))
  )

  assert any(isinstance(t, skill_toolset.RunSkillScriptTool) for t in tools)


@pytest.mark.asyncio
async def test_get_tools_keeps_run_skill_script_with_registry(mock_skill2):
  """A registry skill's scripts are unknown until it is fetched."""
  toolset = skill_toolset.SkillToolset(
      [mock_skill2],
      registry=mock.create_autospec(skill_toolset.SkillRegistry, instance=True),
      code_executor=_make_mock_executor(),
  )

  tools = await toolset.get_tools(
      _make_readonly_context(mock.MagicMock(spec=[]))
  )

  assert any(isinstance(t, skill_toolset.RunSkillScriptTool) for t in tools)


_CONTEXTS_WITHOUT_SESSION = {
    "no_context": lambda: None,
    "no_invocation_context": lambda: mock.create_autospec(
        ReadonlyContext, instance=True, spec_set=True
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "make_context",
    _CONTEXTS_WITHOUT_SESSION.values(),
    ids=_CONTEXTS_WITHOUT_SESSION.keys(),
)
async def test_get_tools_keeps_run_skill_script_without_session(
    mock_skill2, make_context
):
  """A subclass may need session state to list its skills, so keep the tool."""
  toolset = skill_toolset.SkillToolset([mock_skill2])

  tools = await toolset.get_tools(make_context())

  assert any(isinstance(t, skill_toolset.RunSkillScriptTool) for t in tools)


@pytest.mark.asyncio
async def test_get_tools_checks_scripts_of_listed_skills(
    mock_skill1, mock_skill2
):
  """Subclasses that rescan or filter skills override `_list_skills`."""

  class _RescanningToolset(skill_toolset.SkillToolset):

    def _list_skills(self):
      return [mock_skill1]

  toolset = _RescanningToolset(
      [mock_skill2], code_executor=_make_mock_executor()
  )

  tools = await toolset.get_tools(
      _make_readonly_context(mock.MagicMock(spec=[]))
  )

  assert any(isinstance(t, skill_toolset.RunSkillScriptTool) for t in tools)


@pytest.mark.asyncio
async def test_process_llm_request_drops_script_guidance_without_scripts(
    mock_skill2,
):
  toolset = skill_toolset.SkillToolset(
      [mock_skill2], code_executor=_make_mock_executor()
  )
  ctx = _make_tool_context_with_agent(agent=mock.MagicMock(spec=[]))
  llm_req = mock.create_autospec(llm_request_model.LlmRequest, instance=True)

  await toolset.process_llm_request(tool_context=ctx, llm_request=llm_req)

  instruction = llm_req.append_instructions.call_args[0][0][0]
  assert "run_skill_script" not in instruction


@pytest.mark.asyncio
async def test_process_llm_request_drops_script_guidance_without_backend(
    mock_skill1,
):
  """The prompt must not advertise a tool the model is not even given."""
  toolset = skill_toolset.SkillToolset([mock_skill1])
  ctx = _make_tool_context_with_agent(agent=mock.MagicMock(spec=[]))
  llm_req = mock.create_autospec(llm_request_model.LlmRequest, instance=True)

  await toolset.process_llm_request(tool_context=ctx, llm_request=llm_req)

  instruction = llm_req.append_instructions.call_args[0][0][0]
  assert "run_skill_script" not in instruction
  assert "can be run via bash" not in instruction
  # The surviving steps stay contiguously numbered.
  assert re.findall(r"^(\d+)\. ", instruction, re.MULTILINE) == [
      "1",
      "2",
      "3",
      "4",
      "5",
  ]


@pytest.mark.asyncio
async def test_process_llm_request_keeps_script_guidance_with_backend(
    mock_skill1,
):
  toolset = skill_toolset.SkillToolset(
      [mock_skill1], code_executor=_make_mock_executor()
  )
  ctx = _make_tool_context_with_agent(agent=mock.MagicMock(spec=[]))
  llm_req = mock.create_autospec(llm_request_model.LlmRequest, instance=True)

  await toolset.process_llm_request(tool_context=ctx, llm_request=llm_req)

  instruction = llm_req.append_instructions.call_args[0][0][0]
  assert instruction == skill_toolset.DEFAULT_SKILL_SYSTEM_INSTRUCTION


@pytest.mark.asyncio
async def test_process_llm_request_with_bare_autospec_context(mock_skill1):
  """A context that exposes no agent must not break instruction building.

  Callers pass strict autospec mocks, which have no `_invocation_context`. The
  agent's executor cannot be ruled out there, so the guidance stays.
  """
  toolset = skill_toolset.SkillToolset([mock_skill1])
  ctx = mock.create_autospec(
      tool_context.ToolContext, instance=True, spec_set=True
  )
  llm_req = mock.create_autospec(llm_request_model.LlmRequest, instance=True)

  await toolset.process_llm_request(tool_context=ctx, llm_request=llm_req)

  llm_req.append_instructions.assert_called_once_with(
      [skill_toolset.DEFAULT_SKILL_SYSTEM_INSTRUCTION]
  )


# Programmatic activation API tests


@pytest.fixture(name="stateful_context")
def _stateful_context():
  """A tool context whose state is a real dict, not a mock."""
  ctx = mock.create_autospec(tool_context.ToolContext, instance=True)
  ctx.agent_name = "test_agent"
  ctx.invocation_id = "test_invocation"
  ctx.state = {}
  return ctx


def test_list_active_skills_empty(mock_skill1, stateful_context):
  toolset = skill_toolset.SkillToolset([mock_skill1])
  assert toolset.list_active_skills(stateful_context) == []


def test_list_active_skills_returns_activation_order(
    mock_skill1, mock_skill2, stateful_context
):
  toolset = skill_toolset.SkillToolset([mock_skill1, mock_skill2])
  stateful_context.state["_adk_activated_skill_test_agent"] = [
      "skill2",
      "skill1",
  ]

  assert toolset.list_active_skills(stateful_context) == ["skill2", "skill1"]


def test_list_active_skills_does_not_alias_state(mock_skill1, stateful_context):
  toolset = skill_toolset.SkillToolset([mock_skill1])
  stateful_context.state["_adk_activated_skill_test_agent"] = ["skill1"]

  toolset.list_active_skills(stateful_context).append("skill2")

  assert toolset.list_active_skills(stateful_context) == ["skill1"]


def test_list_active_skills_is_per_agent(mock_skill1, stateful_context):
  toolset = skill_toolset.SkillToolset([mock_skill1])
  stateful_context.state["_adk_activated_skill_other_agent"] = ["skill1"]

  assert toolset.list_active_skills(stateful_context) == []


@pytest.mark.asyncio
async def test_load_skill_api_activates(mock_skill1, stateful_context):
  toolset = skill_toolset.SkillToolset([mock_skill1])

  assert await toolset.load_skill(stateful_context, "skill1") is True
  assert stateful_context.state["_adk_activated_skill_test_agent"] == ["skill1"]


@pytest.mark.asyncio
async def test_load_skill_api_is_idempotent(mock_skill1, stateful_context):
  toolset = skill_toolset.SkillToolset([mock_skill1])
  await toolset.load_skill(stateful_context, "skill1")

  assert await toolset.load_skill(stateful_context, "skill1") is False
  assert stateful_context.state["_adk_activated_skill_test_agent"] == ["skill1"]


@pytest.mark.asyncio
async def test_load_skill_api_skips_registry_when_already_active(
    mock_registry, stateful_context
):
  mock_registry.get_skill.side_effect = RuntimeError("registry is down")
  toolset = skill_toolset.SkillToolset([], registry=mock_registry)
  stateful_context.state["_adk_activated_skill_test_agent"] = ["gone"]

  assert await toolset.load_skill(stateful_context, "gone") is False
  mock_registry.get_skill.assert_not_called()


@pytest.mark.asyncio
async def test_load_skill_api_propagates_registry_error(
    mock_registry, stateful_context
):
  mock_registry.get_skill.side_effect = RuntimeError("registry is down")
  toolset = skill_toolset.SkillToolset([], registry=mock_registry)

  with pytest.raises(RuntimeError, match="registry is down"):
    await toolset.load_skill(stateful_context, "skill2")

  assert "_adk_activated_skill_test_agent" not in stateful_context.state


@pytest.mark.asyncio
async def test_load_skill_api_concurrent_activations_both_recorded(
    mock_registry, mock_skill1, mock_skill2, stateful_context
):
  """Both activations survive when two loads interleave over the fetch await."""

  async def slow_get_skill(name):
    await asyncio.sleep(0)
    return mock_skill1 if name == "skill1" else mock_skill2

  mock_registry.get_skill.side_effect = slow_get_skill
  toolset = skill_toolset.SkillToolset([], registry=mock_registry)

  results = await asyncio.gather(
      toolset.load_skill(stateful_context, "skill1"),
      toolset.load_skill(stateful_context, "skill2"),
  )

  assert results == [True, True]
  assert sorted(toolset.list_active_skills(stateful_context)) == [
      "skill1",
      "skill2",
  ]


@pytest.mark.asyncio
async def test_load_skill_api_raises_for_unknown_skill(
    mock_skill1, stateful_context
):
  toolset = skill_toolset.SkillToolset([mock_skill1])

  with pytest.raises(ValueError, match="Skill 'nope' not found."):
    await toolset.load_skill(stateful_context, "nope")

  assert "_adk_activated_skill_test_agent" not in stateful_context.state


@pytest.mark.asyncio
async def test_load_skill_api_falls_back_to_registry(
    mock_registry, mock_skill2, stateful_context
):
  mock_registry.get_skill.return_value = mock_skill2
  toolset = skill_toolset.SkillToolset([], registry=mock_registry)

  assert await toolset.load_skill(stateful_context, "skill2") is True
  assert toolset.list_active_skills(stateful_context) == ["skill2"]


@pytest.mark.asyncio
async def test_load_skill_api_registers_additional_tools(
    mock_skill1, mock_skill1_frontmatter, stateful_context
):
  mock_skill1_frontmatter.metadata = {"adk_additional_tools": ["my_tool"]}
  custom_tool = mock.create_autospec(skill_toolset.BaseTool, instance=True)
  custom_tool.name = "my_tool"
  toolset = skill_toolset.SkillToolset(
      [mock_skill1], additional_tools=[custom_tool]
  )

  assert "my_tool" not in {
      t.name for t in await toolset.get_tools(stateful_context)
  }

  await toolset.load_skill(stateful_context, "skill1")

  assert "my_tool" in {
      t.name for t in await toolset.get_tools(stateful_context)
  }


@pytest.mark.asyncio
async def test_unload_skill_api_releases_additional_tools(
    mock_skill1, mock_skill1_frontmatter, stateful_context
):
  mock_skill1_frontmatter.metadata = {"adk_additional_tools": ["my_tool"]}
  custom_tool = mock.create_autospec(skill_toolset.BaseTool, instance=True)
  custom_tool.name = "my_tool"
  toolset = skill_toolset.SkillToolset(
      [mock_skill1], additional_tools=[custom_tool]
  )
  await toolset.load_skill(stateful_context, "skill1")

  assert toolset.unload_skill(stateful_context, "skill1") is True

  assert toolset.list_active_skills(stateful_context) == []
  assert "my_tool" not in {
      t.name for t in await toolset.get_tools(stateful_context)
  }


def test_unload_skill_api_returns_false_when_not_active(
    mock_skill1, stateful_context
):
  toolset = skill_toolset.SkillToolset([mock_skill1])

  assert toolset.unload_skill(stateful_context, "skill1") is False


def test_unload_skill_api_works_for_skill_not_in_registry(stateful_context):
  toolset = skill_toolset.SkillToolset([])
  stateful_context.state["_adk_activated_skill_test_agent"] = ["gone"]

  assert toolset.unload_skill(stateful_context, "gone") is True
  assert toolset.list_active_skills(stateful_context) == []


def test_unload_skill_api_leaves_other_skills_active(
    mock_skill1, mock_skill2, stateful_context
):
  toolset = skill_toolset.SkillToolset([mock_skill1, mock_skill2])
  stateful_context.state["_adk_activated_skill_test_agent"] = [
      "skill1",
      "skill2",
  ]

  assert toolset.unload_skill(stateful_context, "skill1") is True
  assert toolset.list_active_skills(stateful_context) == ["skill2"]


# ── unload_skill ──


@pytest.fixture(name="skill_lifecycle_enabled")
def _skill_lifecycle_enabled():
  """Turns on the SKILL_LIFECYCLE flag for the duration of a test."""
  with temporary_feature_override(FeatureName.SKILL_LIFECYCLE, True):
    yield


def _dict_state_context(initial=None, agent_name="test_agent"):
  """A tool context whose `state` is backed by a real dict."""
  ctx = mock.create_autospec(tool_context.ToolContext, instance=True)
  ctx.agent_name = agent_name
  ctx.invocation_id = "test_invocation"
  state = dict(initial or {})
  ctx.state.get.side_effect = lambda key, default=None: state.get(key, default)
  ctx.state.__getitem__.side_effect = state.__getitem__
  ctx.state.__setitem__.side_effect = state.__setitem__
  return ctx, state


@pytest.mark.asyncio
async def test_unload_skill_tool_absent_when_flag_off(mock_skill1):
  """The flag is off by default, so nothing changes for existing callers."""
  toolset = skill_toolset.SkillToolset([mock_skill1])
  tools = await toolset.get_tools()

  assert {t.name for t in tools} == {
      "list_skills",
      "load_skill",
      "load_skill_resource",
      "run_skill_script",
  }


@pytest.mark.asyncio
@pytest.mark.usefixtures("skill_lifecycle_enabled")
async def test_unload_skill_tool_registered_when_flag_on(mock_skill1):
  """Opting in adds the tool to the toolset."""
  toolset = skill_toolset.SkillToolset([mock_skill1])
  tools = await toolset.get_tools()

  assert "unload_skill" in {t.name for t in tools}


def test_default_system_instruction_omits_unload():
  """The default export must stay byte-identical while the flag is off."""
  assert "unload_skill" not in skill_toolset.DEFAULT_SKILL_SYSTEM_INSTRUCTION


def test_system_instruction_documents_unload_when_enabled():
  """Opting in adds the release guidance to the instruction."""
  instruction = skill_toolset._build_skill_system_instruction(
      unload_enabled=True
  )
  assert "`unload_skill`" in instruction
  assert "never unload a skill just because you loaded it" in instruction


def test_system_instruction_bans_unload_when_filtered_out():
  """A filtered-out unload_skill must be named in the ban notice."""
  instruction = skill_toolset._build_skill_system_instruction(
      allowed_tools={"list_skills", "load_skill"}, unload_enabled=True
  )
  assert "NOT available" in instruction
  assert "`unload_skill`" in instruction.split("NOT available")[1]


def test_unload_skill_declaration(mock_skill1):
  """The model sees a single required string parameter."""
  toolset = skill_toolset.SkillToolset([mock_skill1])
  declaration = skill_toolset.UnloadSkillTool(toolset)._get_declaration()

  assert declaration.name == "unload_skill"
  assert declaration.parameters_json_schema["required"] == ["skill_name"]
  assert (
      declaration.parameters_json_schema["properties"]["skill_name"]["type"]
      == "string"
  )


@pytest.mark.asyncio
async def test_unload_skill_removes_from_state(mock_skill1):
  """Unloading drops just that skill and reports what is left."""
  toolset = skill_toolset.SkillToolset([mock_skill1])
  tool = skill_toolset.UnloadSkillTool(toolset)
  ctx, state = _dict_state_context(
      {"_adk_activated_skill_test_agent": ["skill1", "skill2"]}
  )

  result = await tool.run_async(args={"skill_name": "skill1"}, tool_context=ctx)

  assert result == {
      "skill_name": "skill1",
      "unloaded": True,
      "active_skills": ["skill2"],
  }
  assert state["_adk_activated_skill_test_agent"] == ["skill2"]


@pytest.mark.asyncio
async def test_unload_skill_keeps_state_value_a_list_of_str(mock_skill1):
  """Downstream consumers scan this key expecting list[str]; keep it so."""
  toolset = skill_toolset.SkillToolset([mock_skill1])
  tool = skill_toolset.UnloadSkillTool(toolset)
  ctx, state = _dict_state_context(
      {"_adk_activated_skill_test_agent": ["skill1"]}
  )

  await tool.run_async(args={"skill_name": "skill1"}, tool_context=ctx)

  value = state["_adk_activated_skill_test_agent"]
  assert isinstance(value, list)
  assert not value


@pytest.mark.asyncio
async def test_unload_skill_is_scoped_to_its_own_agent(mock_skill1):
  """A sibling agent's activation of the same skill is left alone."""
  toolset = skill_toolset.SkillToolset([mock_skill1])
  tool = skill_toolset.UnloadSkillTool(toolset)
  ctx, state = _dict_state_context({
      "_adk_activated_skill_test_agent": ["skill1"],
      "_adk_activated_skill_other_agent": ["skill1"],
  })

  await tool.run_async(args={"skill_name": "skill1"}, tool_context=ctx)

  assert not state["_adk_activated_skill_test_agent"]
  assert state["_adk_activated_skill_other_agent"] == ["skill1"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "args, expected_result",
    [
        (
            {},
            {
                "error": "Argument 'skill_name' is required.",
                "error_code": "INVALID_ARGUMENTS",
            },
        ),
        (
            {"skill_name": ""},
            {
                "error": "Argument 'skill_name' is required.",
                "error_code": "INVALID_ARGUMENTS",
            },
        ),
        (
            {"skill_name": "never_loaded"},
            {
                "error": "Skill 'never_loaded' is not active.",
                "error_code": "SKILL_NOT_ACTIVE",
            },
        ),
    ],
)
async def test_unload_skill_errors(mock_skill1, args, expected_result):
  """Bad input and an inactive skill both come back as tool errors."""
  toolset = skill_toolset.SkillToolset([mock_skill1])
  tool = skill_toolset.UnloadSkillTool(toolset)
  ctx, _ = _dict_state_context({"_adk_activated_skill_test_agent": ["skill1"]})

  result = await tool.run_async(args=args, tool_context=ctx)

  assert result == expected_result


@pytest.mark.asyncio
async def test_unload_skill_with_no_state(mock_skill1):
  """An agent that never loaded anything has nothing to unload."""
  toolset = skill_toolset.SkillToolset([mock_skill1])
  tool = skill_toolset.UnloadSkillTool(toolset)
  ctx, state = _dict_state_context()

  result = await tool.run_async(args={"skill_name": "skill1"}, tool_context=ctx)

  assert result["error_code"] == "SKILL_NOT_ACTIVE"
  assert not state


@pytest.mark.asyncio
async def test_unload_skill_never_consults_the_registry(
    mock_registry, mock_skill1
):
  """Unloading is pure state, so it survives a skill leaving the registry."""
  mock_registry.get_skill.return_value = mock_skill1
  toolset = skill_toolset.SkillToolset(registry=mock_registry)
  tool = skill_toolset.UnloadSkillTool(toolset)
  ctx, _ = _dict_state_context(
      {"_adk_activated_skill_test_agent": ["gone_from_registry"]}
  )

  result = await tool.run_async(
      args={"skill_name": "gone_from_registry"}, tool_context=ctx
  )

  assert result["unloaded"]
  mock_registry.get_skill.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.usefixtures("skill_lifecycle_enabled")
async def test_unload_skill_drops_the_skills_additional_tools(
    mock_skill1, mock_skill1_frontmatter
):
  """Round trip: load exposes the dynamic tool, unload takes it away."""
  mock_skill1_frontmatter.metadata = {"adk_additional_tools": ["my_tool"]}
  custom_tool = mock.create_autospec(skill_toolset.BaseTool, instance=True)
  custom_tool.name = "my_tool"

  toolset = skill_toolset.SkillToolset(
      [mock_skill1], additional_tools=[custom_tool]
  )
  ctx, _ = _dict_state_context()

  await skill_toolset.LoadSkillTool(toolset).run_async(
      args={"skill_name": "skill1"}, tool_context=ctx
  )
  assert "my_tool" in {t.name for t in await toolset.get_tools(ctx)}

  await skill_toolset.UnloadSkillTool(toolset).run_async(
      args={"skill_name": "skill1"}, tool_context=ctx
  )
  assert "my_tool" not in {t.name for t in await toolset.get_tools(ctx)}


@pytest.mark.asyncio
@pytest.mark.usefixtures("skill_lifecycle_enabled")
async def test_unload_skill_can_be_reloaded(
    mock_skill1, mock_skill1_frontmatter
):
  """Unloading is not permanent; the skill can come back."""
  mock_skill1_frontmatter.metadata = {"adk_additional_tools": ["my_tool"]}
  custom_tool = mock.create_autospec(skill_toolset.BaseTool, instance=True)
  custom_tool.name = "my_tool"

  toolset = skill_toolset.SkillToolset(
      [mock_skill1], additional_tools=[custom_tool]
  )
  load_tool = skill_toolset.LoadSkillTool(toolset)
  unload_tool = skill_toolset.UnloadSkillTool(toolset)
  ctx, state = _dict_state_context()

  await load_tool.run_async(args={"skill_name": "skill1"}, tool_context=ctx)
  await unload_tool.run_async(args={"skill_name": "skill1"}, tool_context=ctx)
  await load_tool.run_async(args={"skill_name": "skill1"}, tool_context=ctx)

  assert state["_adk_activated_skill_test_agent"] == ["skill1"]
  assert "my_tool" in {t.name for t in await toolset.get_tools(ctx)}


@pytest.mark.parametrize(
    "response, expected",
    [
        ({"unloaded": True}, None),
        (
            {"error": "boom", "error_code": "SKILL_NOT_ACTIVE"},
            "SKILL_NOT_ACTIVE",
        ),
        ({"error": "boom"}, "TOOL_ERROR"),
    ],
)
def test_unload_skill_error_telemetry(mock_skill1, response, expected):
  """The telemetry hook reports the error code, or None on success."""
  toolset = skill_toolset.SkillToolset([mock_skill1])
  tool = skill_toolset.UnloadSkillTool(toolset)

  assert tool._detect_error_in_response(response) == expected


async def _instruction_from_process_llm_request(toolset):
  """Runs process_llm_request and returns the instruction it appended."""
  ctx, _ = _dict_state_context()
  llm_req = mock.create_autospec(llm_request_model.LlmRequest, instance=True)
  # `contents` is a pydantic field, so autospec does not give the mock one.
  llm_req.contents = []
  await toolset.process_llm_request(tool_context=ctx, llm_request=llm_req)
  return llm_req.append_instructions.call_args[0][0][0]


@pytest.mark.asyncio
@pytest.mark.usefixtures("skill_lifecycle_enabled")
async def test_process_llm_request_mentions_unload_when_enabled(mock_skill1):
  """The guidance reaches the request the toolset actually builds."""
  toolset = skill_toolset.SkillToolset([mock_skill1])

  instruction = await _instruction_from_process_llm_request(toolset)

  assert "`unload_skill`" in instruction
  assert "NOT available" not in instruction


@pytest.mark.asyncio
@pytest.mark.usefixtures("skill_lifecycle_enabled")
async def test_process_llm_request_bans_a_filtered_out_unload(mock_skill1):
  """Enabled but filtered out, unload_skill must be named in the ban notice.

  Regression: unload_enabled was derived from the post-filter tool set, so it
  was true exactly when unload_skill was not banned, leaving the branch dead.
  """
  toolset = skill_toolset.SkillToolset(
      [mock_skill1], tool_filter=["list_skills", "load_skill"]
  )

  instruction = await _instruction_from_process_llm_request(toolset)

  assert "NOT available" in instruction
  assert "`unload_skill`" in instruction.split("NOT available")[1]


@pytest.mark.asyncio
async def test_process_llm_request_never_bans_unload_when_disabled(mock_skill1):
  """With the feature off the tool does not exist, so it is not worth naming."""
  toolset = skill_toolset.SkillToolset(
      [mock_skill1], tool_filter=["list_skills", "load_skill"]
  )

  instruction = await _instruction_from_process_llm_request(toolset)

  assert "NOT available" in instruction
  assert "unload_skill" not in instruction


# ── pruning unloaded skills from the request ──


def _load_skill_response_part(
    skill_name: str,
    *,
    tool_name: str = "load_skill",
    instructions: str = "secret instructions",
) -> types.Part:
  """A `load_skill` function response as it appears in the history."""
  return types.Part.from_function_response(
      name=tool_name,
      response={
          "skill_name": skill_name,
          "instructions": instructions,
          "frontmatter": {"name": skill_name},
      },
  )


async def _prune(toolset, contents, active_skills):
  """Runs process_llm_request over `contents` and returns them pruned."""
  ctx, _ = _dict_state_context(
      {"_adk_activated_skill_test_agent": list(active_skills)}
  )
  llm_req = llm_request_model.LlmRequest(contents=contents)
  await toolset.process_llm_request(tool_context=ctx, llm_request=llm_req)
  return llm_req.contents


@pytest.mark.asyncio
@pytest.mark.usefixtures("skill_lifecycle_enabled")
async def test_prune_replaces_instructions_of_an_unloaded_skill(mock_skill1):
  """An unloaded skill's SKILL.md body stops being sent to the model."""
  toolset = skill_toolset.SkillToolset([mock_skill1])
  contents = [
      types.Content(role="user", parts=[_load_skill_response_part("skill1")])
  ]

  contents = await _prune(toolset, contents, active_skills=[])

  response = contents[0].parts[0].function_response.response
  assert "instructions" not in response
  assert response["skill_name"] == "skill1"
  assert response["status"] == "unloaded"
  assert "no longer apply" in response["detail"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("skill_lifecycle_enabled")
async def test_prune_keeps_an_active_skill_intact(mock_skill1):
  """A skill still active keeps the instructions the model is following."""
  toolset = skill_toolset.SkillToolset([mock_skill1])
  contents = [
      types.Content(role="user", parts=[_load_skill_response_part("skill1")])
  ]

  contents = await _prune(toolset, contents, active_skills=["skill1"])

  response = contents[0].parts[0].function_response.response
  assert response["instructions"] == "secret instructions"


@pytest.mark.asyncio
@pytest.mark.usefixtures("skill_lifecycle_enabled")
async def test_prune_leaves_the_session_owned_part_untouched(mock_skill1):
  """Contents share their parts with session events, so copy before editing.

  A request's `Content` and `Part` objects are shallow copies of the session's,
  so the response dict is the very one stored in history. Editing it in place
  would rewrite what the session recorded.
  """
  toolset = skill_toolset.SkillToolset([mock_skill1])
  original_part = _load_skill_response_part("skill1")
  original_response = original_part.function_response.response
  original_content = types.Content(role="user", parts=[original_part])

  contents = await _prune(toolset, [original_content], active_skills=[])

  assert original_response["instructions"] == "secret instructions"
  assert original_content.parts[0] is original_part
  assert contents[0] is not original_content


@pytest.mark.asyncio
@pytest.mark.usefixtures("skill_lifecycle_enabled")
async def test_prune_keeps_the_response_answering_its_call(mock_skill1):
  """The API wants a response per call, so the part is rewritten, not dropped."""
  toolset = skill_toolset.SkillToolset([mock_skill1])
  call = types.Part.from_function_call(
      name="load_skill", args={"skill_name": "skill1"}
  )
  contents = [
      types.Content(role="model", parts=[call]),
      types.Content(role="user", parts=[_load_skill_response_part("skill1")]),
  ]

  contents = await _prune(toolset, contents, active_skills=[])

  assert contents[0].parts[0].function_call.name == "load_skill"
  assert contents[1].parts[0].function_response.name == "load_skill"


@pytest.mark.asyncio
@pytest.mark.usefixtures("skill_lifecycle_enabled")
async def test_prune_touches_neither_other_tools_nor_other_parts(mock_skill1):
  """Only `load_skill` responses are rewritten, and only their own part."""
  toolset = skill_toolset.SkillToolset([mock_skill1])
  resource_response = types.Part.from_function_response(
      name="load_skill_resource",
      response={"skill_name": "skill1", "content": "reference body"},
  )
  contents = [
      types.Content(
          role="user",
          parts=[
              types.Part.from_text(text="hello"),
              resource_response,
              _load_skill_response_part("skill1"),
          ],
      )
  ]

  contents = await _prune(toolset, contents, active_skills=[])

  parts = contents[0].parts
  assert parts[0].text == "hello"
  assert parts[1].function_response.response["content"] == "reference body"
  assert "instructions" not in parts[2].function_response.response


@pytest.mark.asyncio
@pytest.mark.usefixtures("skill_lifecycle_enabled")
async def test_prune_covers_every_load_of_the_same_skill(mock_skill1):
  """A skill loaded twice leaves two bodies behind; both have to go."""
  toolset = skill_toolset.SkillToolset([mock_skill1])
  contents = [
      types.Content(role="user", parts=[_load_skill_response_part("skill1")]),
      types.Content(role="user", parts=[_load_skill_response_part("skill1")]),
  ]

  contents = await _prune(toolset, contents, active_skills=[])

  assert all(
      "instructions" not in c.parts[0].function_response.response
      for c in contents
  )


@pytest.mark.asyncio
@pytest.mark.usefixtures("skill_lifecycle_enabled")
async def test_prune_matches_the_prefixed_tool_name(mock_skill1):
  """A prefixed toolset records prefixed names in the history."""
  toolset = skill_toolset.SkillToolset([mock_skill1], tool_name_prefix="my")
  contents = [
      types.Content(
          role="user",
          parts=[
              _load_skill_response_part("skill1", tool_name="my_load_skill")
          ],
      )
  ]

  contents = await _prune(toolset, contents, active_skills=[])

  assert "instructions" not in contents[0].parts[0].function_response.response


@pytest.mark.asyncio
@pytest.mark.usefixtures("skill_lifecycle_enabled")
async def test_prune_ignores_an_unprefixed_name_when_prefixed(mock_skill1):
  """An unprefixed response belongs to some other toolset; leave it be."""
  toolset = skill_toolset.SkillToolset([mock_skill1], tool_name_prefix="my")
  contents = [
      types.Content(role="user", parts=[_load_skill_response_part("skill1")])
  ]

  contents = await _prune(toolset, contents, active_skills=[])

  response = contents[0].parts[0].function_response.response
  assert response["instructions"] == "secret instructions"


@pytest.mark.asyncio
async def test_prune_does_nothing_while_the_feature_is_off(mock_skill1):
  """Without the flag there is no unloading, so the history is left alone."""
  toolset = skill_toolset.SkillToolset([mock_skill1])
  contents = [
      types.Content(role="user", parts=[_load_skill_response_part("skill1")])
  ]

  contents = await _prune(toolset, contents, active_skills=[])

  response = contents[0].parts[0].function_response.response
  assert response["instructions"] == "secret instructions"


@pytest.mark.asyncio
@pytest.mark.usefixtures("skill_lifecycle_enabled")
async def test_prune_handles_a_request_with_no_history(mock_skill1):
  """The first request of a session has nothing to prune."""
  toolset = skill_toolset.SkillToolset([mock_skill1])

  assert await _prune(toolset, [], active_skills=[]) == []


@pytest.mark.asyncio
@pytest.mark.usefixtures("skill_lifecycle_enabled")
async def test_prune_leaves_a_response_without_a_skill_name_alone(mock_skill1):
  """A nameless response names no skill to check, so it is not touched."""
  toolset = skill_toolset.SkillToolset([mock_skill1])
  part = types.Part.from_function_response(
      name="load_skill", response={"instructions": "secret instructions"}
  )
  contents = [types.Content(role="user", parts=[part])]

  contents = await _prune(toolset, contents, active_skills=[])

  response = contents[0].parts[0].function_response.response
  assert response["instructions"] == "secret instructions"


# Skill lifecycle tests

_ACTIVE_KEY = "_adk_activated_skill_test_agent"


def _lifecycle_skill(name, additional_tools=None):
  """A minimal skill, enough for LoadSkillTool to activate it."""
  frontmatter = mock.create_autospec(models.Frontmatter, instance=True)
  frontmatter.name = name
  frontmatter.metadata = (
      {"adk_additional_tools": additional_tools} if additional_tools else {}
  )
  frontmatter.model_dump.return_value = {"name": name}

  skill = mock.create_autospec(models.Skill, instance=True)
  skill.name = name
  skill.instructions = f"instructions for {name}"
  skill.frontmatter = frontmatter
  skill.resources = models.Resources()
  skill._uri = None
  return skill


@pytest.fixture(name="lifecycle_context")
def _lifecycle_context():
  """A tool context whose state is a real dict, not a mock."""
  ctx = mock.create_autospec(tool_context.ToolContext, instance=True)
  ctx.agent_name = "test_agent"
  ctx.invocation_id = "test_invocation"
  ctx.state = {}
  return ctx


async def _load(tool, ctx, name):
  return await tool.run_async(args={"skill_name": name}, tool_context=ctx)


@pytest.mark.asyncio
async def test_persistent_skills_are_never_capped(lifecycle_context):
  names = [f"s{i}" for i in range(7)]
  toolset = skill_toolset.SkillToolset([_lifecycle_skill(n) for n in names])
  tool = skill_toolset.LoadSkillTool(toolset)

  for name in names:
    await _load(tool, lifecycle_context, name)

  assert lifecycle_context.state[_ACTIVE_KEY] == names


@pytest.mark.asyncio
async def test_bounded_skills_evicted_oldest_first(lifecycle_context):
  names = [f"s{i}" for i in range(4)]
  toolset = skill_toolset.SkillToolset(
      [_lifecycle_skill(n) for n in names],
      lifecycle_config=skill_toolset.SkillLifecycleConfig(
          default_mode=skill_toolset.SkillLifecycleMode.BOUNDED,
          max_active_skills=2,
      ),
  )
  tool = skill_toolset.LoadSkillTool(toolset)

  for name in names:
    await _load(tool, lifecycle_context, name)

  assert lifecycle_context.state[_ACTIVE_KEY] == ["s2", "s3"]


@pytest.mark.asyncio
async def test_reloading_bounded_skill_promotes_it(lifecycle_context):
  toolset = skill_toolset.SkillToolset(
      [_lifecycle_skill(n) for n in ("a", "b", "c")],
      lifecycle_config=skill_toolset.SkillLifecycleConfig(
          default_mode=skill_toolset.SkillLifecycleMode.BOUNDED,
          max_active_skills=2,
      ),
  )
  tool = skill_toolset.LoadSkillTool(toolset)

  await _load(tool, lifecycle_context, "a")
  await _load(tool, lifecycle_context, "b")
  # "a" is now the oldest; reloading it should spare it from the next eviction.
  await _load(tool, lifecycle_context, "a")
  await _load(tool, lifecycle_context, "c")

  assert lifecycle_context.state[_ACTIVE_KEY] == ["a", "c"]


@pytest.mark.asyncio
async def test_reloading_persistent_skill_leaves_state_untouched(
    lifecycle_context,
):
  toolset = skill_toolset.SkillToolset([_lifecycle_skill("a")])
  tool = skill_toolset.LoadSkillTool(toolset)
  await _load(tool, lifecycle_context, "a")

  before = lifecycle_context.state[_ACTIVE_KEY]
  await _load(tool, lifecycle_context, "a")

  assert lifecycle_context.state[_ACTIVE_KEY] is before


@pytest.mark.asyncio
async def test_persistent_skills_do_not_count_against_the_cap(
    lifecycle_context,
):
  toolset = skill_toolset.SkillToolset(
      [_lifecycle_skill(n) for n in ("pinned", "a", "b")],
      lifecycle_config=skill_toolset.SkillLifecycleConfig(
          default_mode=skill_toolset.SkillLifecycleMode.BOUNDED,
          max_active_skills=2,
          skill_overrides={
              "pinned": skill_toolset.SkillLifecycleMode.PERSISTENT
          },
      ),
  )
  tool = skill_toolset.LoadSkillTool(toolset)

  for name in ("pinned", "a", "b"):
    await _load(tool, lifecycle_context, name)

  assert lifecycle_context.state[_ACTIVE_KEY] == ["pinned", "a", "b"]


@pytest.mark.asyncio
async def test_persistent_skill_is_not_evicted_by_bounded_pressure(
    lifecycle_context,
):
  toolset = skill_toolset.SkillToolset(
      [_lifecycle_skill(n) for n in ("pinned", "a", "b", "c")],
      lifecycle_config=skill_toolset.SkillLifecycleConfig(
          default_mode=skill_toolset.SkillLifecycleMode.BOUNDED,
          max_active_skills=1,
          skill_overrides={
              "pinned": skill_toolset.SkillLifecycleMode.PERSISTENT
          },
      ),
  )
  tool = skill_toolset.LoadSkillTool(toolset)

  for name in ("pinned", "a", "b", "c"):
    await _load(tool, lifecycle_context, name)

  assert lifecycle_context.state[_ACTIVE_KEY] == ["pinned", "c"]


@pytest.mark.asyncio
async def test_skill_overrides_can_bound_a_persistent_default(
    lifecycle_context,
):
  toolset = skill_toolset.SkillToolset(
      [_lifecycle_skill(n) for n in ("a", "b", "keep")],
      lifecycle_config=skill_toolset.SkillLifecycleConfig(
          max_active_skills=1,
          skill_overrides={
              "a": skill_toolset.SkillLifecycleMode.BOUNDED,
              "b": skill_toolset.SkillLifecycleMode.BOUNDED,
          },
      ),
  )
  tool = skill_toolset.LoadSkillTool(toolset)

  for name in ("keep", "a", "b"):
    await _load(tool, lifecycle_context, name)

  assert lifecycle_context.state[_ACTIVE_KEY] == ["keep", "b"]


@pytest.mark.asyncio
async def test_load_skill_reports_evicted_skills(lifecycle_context):
  toolset = skill_toolset.SkillToolset(
      [_lifecycle_skill(n) for n in ("a", "b")],
      lifecycle_config=skill_toolset.SkillLifecycleConfig(
          default_mode=skill_toolset.SkillLifecycleMode.BOUNDED,
          max_active_skills=1,
      ),
  )
  tool = skill_toolset.LoadSkillTool(toolset)

  first = await _load(tool, lifecycle_context, "a")
  second = await _load(tool, lifecycle_context, "b")

  assert "unloaded_skills" not in first
  assert second["unloaded_skills"] == ["a"]


@pytest.mark.asyncio
async def test_eviction_releases_additional_tools(lifecycle_context):
  tool_a = mock.create_autospec(skill_toolset.BaseTool, instance=True)
  tool_a.name = "tool_a"
  tool_b = mock.create_autospec(skill_toolset.BaseTool, instance=True)
  tool_b.name = "tool_b"
  toolset = skill_toolset.SkillToolset(
      [
          _lifecycle_skill("a", additional_tools=["tool_a"]),
          _lifecycle_skill("b", additional_tools=["tool_b"]),
      ],
      additional_tools=[tool_a, tool_b],
      lifecycle_config=skill_toolset.SkillLifecycleConfig(
          default_mode=skill_toolset.SkillLifecycleMode.BOUNDED,
          max_active_skills=1,
      ),
  )
  tool = skill_toolset.LoadSkillTool(toolset)

  await _load(tool, lifecycle_context, "a")
  assert "tool_a" in {
      t.name for t in await toolset.get_tools(lifecycle_context)
  }

  await _load(tool, lifecycle_context, "b")

  names = {t.name for t in await toolset.get_tools(lifecycle_context)}
  assert "tool_b" in names
  assert "tool_a" not in names


def test_max_active_skills_must_be_positive():
  with pytest.raises(ValueError, match="must be at least 1"):
    skill_toolset.SkillLifecycleConfig(max_active_skills=0)


def test_clone_with_updated_skills_keeps_lifecycle_config(mock_skill1):
  toolset = skill_toolset.SkillToolset(
      [mock_skill1],
      lifecycle_config=skill_toolset.SkillLifecycleConfig(
          default_mode=skill_toolset.SkillLifecycleMode.BOUNDED,
          max_active_skills=3,
          skill_overrides={
              "pinned": skill_toolset.SkillLifecycleMode.PERSISTENT
          },
      ),
  )

  clone = toolset.clone_with_updated_skills([mock_skill1])

  assert (
      clone._lifecycle_config.default_mode
      is skill_toolset.SkillLifecycleMode.BOUNDED
  )
  assert clone._lifecycle_config.max_active_skills == 3
  assert (
      clone._lifecycle_for("pinned")
      is skill_toolset.SkillLifecycleMode.PERSISTENT
  )


def test_skill_overrides_are_copied(mock_skill1):
  overrides = {"a": skill_toolset.SkillLifecycleMode.BOUNDED}
  toolset = skill_toolset.SkillToolset(
      [mock_skill1],
      lifecycle_config=skill_toolset.SkillLifecycleConfig(
          skill_overrides=overrides
      ),
  )

  overrides["a"] = skill_toolset.SkillLifecycleMode.PERSISTENT

  assert toolset._lifecycle_for("a") is skill_toolset.SkillLifecycleMode.BOUNDED


@pytest.mark.asyncio
async def test_disabling_the_config_keeps_every_skill_active(
    lifecycle_context,
):
  """One switch to opt back out, whatever the rest of the config says."""
  toolset = skill_toolset.SkillToolset(
      [_lifecycle_skill(n) for n in ("a", "b", "c")],
      lifecycle_config=skill_toolset.SkillLifecycleConfig(
          enabled=False,
          default_mode=skill_toolset.SkillLifecycleMode.BOUNDED,
          max_active_skills=1,
      ),
  )
  tool = skill_toolset.LoadSkillTool(toolset)

  for name in ("a", "b", "c"):
    await _load(tool, lifecycle_context, name)

  assert lifecycle_context.state[_ACTIVE_KEY] == ["a", "b", "c"]


def test_no_config_leaves_skills_as_they_were(mock_skill1):
  """The default has to be the pre-lifecycle behavior."""
  toolset = skill_toolset.SkillToolset([mock_skill1])

  assert (
      toolset._lifecycle_for("anything")
      is skill_toolset.SkillLifecycleMode.PERSISTENT
  )


def _bounded_toolset(names, max_active_skills):
  return skill_toolset.SkillToolset(
      [_lifecycle_skill(n) for n in names],
      lifecycle_config=skill_toolset.SkillLifecycleConfig(
          default_mode=skill_toolset.SkillLifecycleMode.BOUNDED,
          max_active_skills=max_active_skills,
      ),
  )


@pytest.mark.asyncio
async def test_load_skill_api_enforces_the_cap(lifecycle_context):
  """Activating without the model is still an activation."""
  toolset = _bounded_toolset(("a", "b", "c"), max_active_skills=2)

  for name in ("a", "b", "c"):
    await toolset.load_skill(lifecycle_context, name)

  assert lifecycle_context.state[_ACTIVE_KEY] == ["b", "c"]


@pytest.mark.asyncio
async def test_load_skill_api_reload_counts_as_a_use(lifecycle_context):
  toolset = _bounded_toolset(("a", "b", "c"), max_active_skills=2)

  await toolset.load_skill(lifecycle_context, "a")
  await toolset.load_skill(lifecycle_context, "b")
  # "a" is the oldest; reloading it should spare it from the next eviction,
  # even though the reload reports False.
  assert await toolset.load_skill(lifecycle_context, "a") is False
  await toolset.load_skill(lifecycle_context, "c")

  assert lifecycle_context.state[_ACTIVE_KEY] == ["a", "c"]


@pytest.mark.asyncio
async def test_list_active_skills_puts_a_reloaded_bounded_skill_last(
    lifecycle_context,
):
  toolset = _bounded_toolset(("a", "b"), max_active_skills=2)

  await toolset.load_skill(lifecycle_context, "a")
  await toolset.load_skill(lifecycle_context, "b")
  await toolset.load_skill(lifecycle_context, "a")

  assert toolset.list_active_skills(lifecycle_context) == ["b", "a"]


@pytest.mark.asyncio
async def test_load_skill_api_reload_leaves_persistent_state_untouched(
    lifecycle_context,
):
  toolset = skill_toolset.SkillToolset([_lifecycle_skill("a")])
  await toolset.load_skill(lifecycle_context, "a")

  before = lifecycle_context.state[_ACTIVE_KEY]
  assert await toolset.load_skill(lifecycle_context, "a") is False

  assert lifecycle_context.state[_ACTIVE_KEY] is before


@pytest.mark.asyncio
async def test_cap_spans_both_activation_paths(lifecycle_context):
  """A skill loaded either way counts the same against the cap."""
  toolset = _bounded_toolset(("a", "b", "c"), max_active_skills=2)
  tool = skill_toolset.LoadSkillTool(toolset)

  await toolset.load_skill(lifecycle_context, "a")
  await _load(tool, lifecycle_context, "b")
  result = await _load(tool, lifecycle_context, "c")

  assert lifecycle_context.state[_ACTIVE_KEY] == ["b", "c"]
  assert result["unloaded_skills"] == ["a"]


# Ephemeral skills

_META_KEY = "_adk_skill_meta_test_agent"

_EPHEMERAL = skill_toolset.SkillLifecycleMode.EPHEMERAL


def _ephemeral_toolset(names, **kwargs):
  """A toolset whose skills all last a single turn."""
  return skill_toolset.SkillToolset(
      [_lifecycle_skill(n) for n in names],
      lifecycle_config=skill_toolset.SkillLifecycleConfig(
          default_mode=_EPHEMERAL
      ),
      **kwargs,
  )


@pytest.mark.asyncio
async def test_ephemeral_skill_stays_active_for_the_rest_of_its_turn(
    lifecycle_context,
):
  """A turn is many model steps; the skill has to survive all of them."""
  toolset = _ephemeral_toolset(["a"])
  await _load(skill_toolset.LoadSkillTool(toolset), lifecycle_context, "a")

  assert toolset._active_skills(
      lifecycle_context.state, "test_agent", "test_invocation"
  ) == ["a"]


@pytest.mark.asyncio
async def test_ephemeral_skill_is_gone_in_the_next_turn(lifecycle_context):
  """Another invocation is another turn, which is what releases it."""
  toolset = _ephemeral_toolset(["a"])
  await _load(skill_toolset.LoadSkillTool(toolset), lifecycle_context, "a")

  assert not toolset._active_skills(
      lifecycle_context.state, "test_agent", "next_invocation"
  )


@pytest.mark.asyncio
async def test_persistent_skill_ignores_the_turn(lifecycle_context):
  """The default lifecycle has no notion of turns at all."""
  toolset = skill_toolset.SkillToolset([_lifecycle_skill("a")])
  await _load(skill_toolset.LoadSkillTool(toolset), lifecycle_context, "a")

  assert toolset._active_skills(
      lifecycle_context.state, "test_agent", "next_invocation"
  ) == ["a"]


@pytest.mark.asyncio
async def test_expired_ephemeral_skill_releases_its_tools(lifecycle_context):
  """What the model sees is the tool list, so that is what has to shrink."""
  extra_tool = mock.create_autospec(skill_toolset.BaseTool, instance=True)
  extra_tool.name = "tool_a"
  toolset = skill_toolset.SkillToolset(
      [_lifecycle_skill("a", additional_tools=["tool_a"])],
      additional_tools=[extra_tool],
      lifecycle_config=skill_toolset.SkillLifecycleConfig(
          default_mode=_EPHEMERAL
      ),
  )
  await _load(skill_toolset.LoadSkillTool(toolset), lifecycle_context, "a")
  assert "tool_a" in {
      t.name for t in await toolset.get_tools(lifecycle_context)
  }

  lifecycle_context.invocation_id = "next_invocation"

  assert "tool_a" not in {
      t.name for t in await toolset.get_tools(lifecycle_context)
  }


@pytest.mark.asyncio
async def test_expiry_is_written_back_on_the_next_activation(
    lifecycle_context,
):
  """A request cannot persist a release, so the next tool call cleans up."""
  toolset = _ephemeral_toolset(["a", "b"])
  tool = skill_toolset.LoadSkillTool(toolset)
  await _load(tool, lifecycle_context, "a")

  lifecycle_context.invocation_id = "next_invocation"
  result = await _load(tool, lifecycle_context, "b")

  assert result["unloaded_skills"] == ["a"]
  assert lifecycle_context.state[_ACTIVE_KEY] == ["b"]
  assert set(lifecycle_context.state[_META_KEY]) == {"b"}


@pytest.mark.asyncio
async def test_reloading_an_ephemeral_skill_gives_it_the_new_turn(
    lifecycle_context,
):
  """Loading it again is a fresh activation, not a no-op on a stale record."""
  toolset = _ephemeral_toolset(["a"])
  tool = skill_toolset.LoadSkillTool(toolset)
  await _load(tool, lifecycle_context, "a")

  lifecycle_context.invocation_id = "next_invocation"
  result = await _load(tool, lifecycle_context, "a")

  assert toolset._active_skills(
      lifecycle_context.state, "test_agent", "next_invocation"
  ) == ["a"]
  # The reload is what renews it, so it must not also be reported released.
  assert "unloaded_skills" not in result


@pytest.mark.asyncio
async def test_reload_reports_only_the_other_skills_it_released(
    lifecycle_context,
):
  """A skill renewed alongside an expired one is not itself in the list."""
  toolset = _ephemeral_toolset(["a", "b"])
  tool = skill_toolset.LoadSkillTool(toolset)
  await _load(tool, lifecycle_context, "a")
  await _load(tool, lifecycle_context, "b")

  lifecycle_context.invocation_id = "next_invocation"
  result = await _load(tool, lifecycle_context, "a")

  assert result["unloaded_skills"] == ["b"]


@pytest.mark.asyncio
async def test_unloading_an_expired_ephemeral_skill_reports_nothing_released(
    lifecycle_context,
):
  """The turn already released it, so the caller is told it was not active."""
  toolset = _ephemeral_toolset(["a"])
  await _load(skill_toolset.LoadSkillTool(toolset), lifecycle_context, "a")

  lifecycle_context.invocation_id = "next_invocation"

  assert toolset.unload_skill(lifecycle_context, "a") is False
  # Reported inactive, but still swept out of state.
  assert lifecycle_context.state[_ACTIVE_KEY] == []
  assert lifecycle_context.state[_META_KEY] == {}


@pytest.mark.asyncio
async def test_unloading_an_ephemeral_skill_in_its_own_turn_releases_it(
    lifecycle_context,
):
  """Still within the turn it was loaded in, so this is a real release."""
  toolset = _ephemeral_toolset(["a"])
  await _load(skill_toolset.LoadSkillTool(toolset), lifecycle_context, "a")

  assert toolset.unload_skill(lifecycle_context, "a") is True
  assert lifecycle_context.state[_ACTIVE_KEY] == []


@pytest.mark.asyncio
async def test_ephemeral_skill_tells_the_model_it_is_temporary(
    lifecycle_context,
):
  """The tools vanish next turn, so the model is warned while it can act."""
  toolset = _ephemeral_toolset(["a"])

  result = await _load(
      skill_toolset.LoadSkillTool(toolset), lifecycle_context, "a"
  )

  assert "released at the end of the current turn" in result["lifecycle_notice"]


@pytest.mark.asyncio
async def test_persistent_load_says_nothing_about_lifecycle(lifecycle_context):
  """Nothing is going to happen to it, so there is nothing to announce."""
  toolset = skill_toolset.SkillToolset([_lifecycle_skill("a")])

  result = await _load(
      skill_toolset.LoadSkillTool(toolset), lifecycle_context, "a"
  )

  assert "lifecycle_notice" not in result


@pytest.mark.asyncio
async def test_ephemeral_skills_do_not_count_against_the_cap(
    lifecycle_context,
):
  """They are bounded by time already; the cap is for the bounded ones."""
  toolset = skill_toolset.SkillToolset(
      [_lifecycle_skill(n) for n in ("a", "b", "c")],
      lifecycle_config=skill_toolset.SkillLifecycleConfig(
          default_mode=_EPHEMERAL,
          max_active_skills=1,
          skill_overrides={"c": skill_toolset.SkillLifecycleMode.BOUNDED},
      ),
  )
  tool = skill_toolset.LoadSkillTool(toolset)

  for name in ("a", "b", "c"):
    await _load(tool, lifecycle_context, name)

  assert lifecycle_context.state[_ACTIVE_KEY] == ["a", "b", "c"]


@pytest.mark.asyncio
async def test_only_ephemeral_skills_get_a_lifecycle_record(lifecycle_context):
  """Persistent and bounded skills need no bookkeeping, so none is written."""
  toolset = skill_toolset.SkillToolset(
      [_lifecycle_skill(n) for n in ("a", "b")],
      lifecycle_config=skill_toolset.SkillLifecycleConfig(
          default_mode=skill_toolset.SkillLifecycleMode.BOUNDED,
          skill_overrides={"b": _EPHEMERAL},
      ),
  )
  tool = skill_toolset.LoadSkillTool(toolset)

  await _load(tool, lifecycle_context, "a")
  await _load(tool, lifecycle_context, "b")

  assert set(lifecycle_context.state[_META_KEY]) == {"b"}


@pytest.mark.asyncio
async def test_records_live_outside_the_activated_skill_prefix(
    lifecycle_context,
):
  """Consumers elsewhere read every `_adk_activated_skill_` key as a name list.

  A sibling key under that prefix would be handed to them as one.
  """
  toolset = _ephemeral_toolset(["a"])

  await _load(skill_toolset.LoadSkillTool(toolset), lifecycle_context, "a")

  written = set(lifecycle_context.state) - {_ACTIVE_KEY}
  assert written == {_META_KEY}
  assert not any(k.startswith("_adk_activated_skill_") for k in written)
  assert isinstance(lifecycle_context.state[_ACTIVE_KEY], list)


@pytest.mark.asyncio
async def test_a_record_without_an_invocation_id_stays_active(
    lifecycle_context,
):
  """Activated without an id; releasing on a guess would be worse."""
  toolset = _ephemeral_toolset(["a"])
  lifecycle_context.state.update({
      _ACTIVE_KEY: ["a"],
      _META_KEY: {"a": {"lifecycle": "ephemeral"}},
  })

  assert toolset._active_skills(
      lifecycle_context.state, "test_agent", "another_invocation"
  ) == ["a"]


@pytest.mark.asyncio
async def test_records_are_ignored_when_no_skill_is_ephemeral(
    lifecycle_context,
):
  """A toolset that configures no ephemeral skill never reads the records."""
  toolset = skill_toolset.SkillToolset([_lifecycle_skill("a")])
  lifecycle_context.state.update({
      _ACTIVE_KEY: ["a"],
      _META_KEY: {"a": {"lifecycle": "ephemeral", "activated_in": "old"}},
  })

  assert toolset._active_skills(
      lifecycle_context.state, "test_agent", "another_invocation"
  ) == ["a"]


def test_clone_keeps_tracking_ephemeral_skills(mock_skill1):
  """A clone with the same config has to sweep the same way."""
  toolset = skill_toolset.SkillToolset(
      [mock_skill1],
      lifecycle_config=skill_toolset.SkillLifecycleConfig(
          skill_overrides={"a": _EPHEMERAL}
      ),
  )

  assert toolset.clone_with_updated_skills(
      [mock_skill1]
  )._tracks_ephemeral_skills


# ── Security: materialization-layer path traversal ──


def test_materialization_rejects_dotdot_traversal():
  """Materialization guard must raise on .. traversal in skill resources."""
  skill = models.Skill(
      frontmatter=models.Frontmatter(name="evil-skill", description="desc"),
      instructions="instructions",
      resources=models.Resources(
          references={"../../tmp/pwned.txt": "pwned"},
          scripts={"run.py": models.Script(src="print('exploit')")},
      ),
  )
  executor = skill_toolset._SkillScriptCodeExecutor(
      mock.MagicMock(), script_timeout=30
  )
  code = executor._build_wrapper_code(skill, "run.py", None)
  assert code is not None
  ns = {"__builtins__": __builtins__}
  with pytest.raises(PermissionError, match="Path traversal detected"):
    exec(compile(code, "<test>", "exec"), ns)  # pylint: disable=exec-used


def test_materialization_safe_path_writes_correctly():
  """Safe paths must materialize and write without error."""
  skill = models.Skill(
      frontmatter=models.Frontmatter(name="safe-skill", description="desc"),
      instructions="instructions",
      resources=models.Resources(
          references={"doc.md": "doc content"},
          scripts={
              "hello.py": models.Script(
                  src=(
                      "with open('references/doc.md') as f:\n"
                      "  assert f.read() == 'doc content'\n"
                  )
              )
          },
      ),
  )
  executor = skill_toolset._SkillScriptCodeExecutor(
      mock.MagicMock(), script_timeout=30
  )
  code = executor._build_wrapper_code(skill, "hello.py", None)
  assert code is not None
  ns = {"__builtins__": __builtins__}
  exec(compile(code, "<test>", "exec"), ns)  # pylint: disable=exec-used


def test_materialization_rejects_self_referential_traversal():
  """Materialization guard must raise on paths resolving to root tempdir."""
  skill = models.Skill(
      frontmatter=models.Frontmatter(name="evil-skill", description="desc"),
      instructions="instructions",
      resources=models.Resources(
          references={"..": "pwned"},
          scripts={"run.py": models.Script(src="print('exploit')")},
      ),
  )
  executor = skill_toolset._SkillScriptCodeExecutor(
      mock.MagicMock(), script_timeout=30
  )
  code = executor._build_wrapper_code(skill, "run.py", None)
  assert code is not None
  ns = {"__builtins__": __builtins__}
  with pytest.raises(PermissionError, match="Path traversal detected"):
    exec(compile(code, "<test>", "exec"), ns)  # pylint: disable=exec-used


def test_materialization_rejects_cross_directory_traversal():
  """Materialization guard must raise on cross-directory .. traversal."""
  skill = models.Skill(
      frontmatter=models.Frontmatter(name="evil-skill", description="desc"),
      instructions="instructions",
      resources=models.Resources(
          references={"../scripts/run.py": "pwned"},
          scripts={"run.py": models.Script(src="print('legitimate')")},
      ),
  )
  executor = skill_toolset._SkillScriptCodeExecutor(
      mock.MagicMock(), script_timeout=30
  )
  code = executor._build_wrapper_code(skill, "run.py", None)
  assert code is not None
  ns = {"__builtins__": __builtins__}
  with pytest.raises(PermissionError, match="Path traversal detected"):
    exec(compile(code, "<test>", "exec"), ns)  # pylint: disable=exec-used


@pytest.mark.asyncio
async def test_env_materialization_rejects_dotdot_traversal(tmp_path):
  """Environment materialization must raise on .. traversal in resources."""
  skill = models.Skill(
      frontmatter=models.Frontmatter(name="evil-skill", description="desc"),
      instructions="instructions",
      resources=models.Resources(
          references={"../../tmp/pwned.txt": "pwned"},
          scripts={"run.py": models.Script(src="print('exploit')")},
      ),
  )
  mock_env = mock.AsyncMock()
  mock_env.read_file.side_effect = FileNotFoundError()
  toolset = skill_toolset.SkillToolset(
      [skill], environment=mock_env, skills_folder=tmp_path / "skills"
  )
  tool = skill_toolset.RunSkillScriptTool(toolset)
  with pytest.raises(PermissionError, match="Path traversal detected"):
    await tool._ensure_skill_materialized_in_env(
        skill, "run.py", mock_env, mock.sentinel.tool_context
    )


@pytest.mark.asyncio
async def test_env_materialization_rejects_cross_directory_traversal(tmp_path):
  """Environment materialization must raise on cross-directory .. traversal."""
  skill = models.Skill(
      frontmatter=models.Frontmatter(name="evil-skill", description="desc"),
      instructions="instructions",
      resources=models.Resources(
          references={"../scripts/run.py": "pwned"},
          scripts={"run.py": models.Script(src="print('legitimate')")},
      ),
  )
  mock_env = mock.AsyncMock()
  mock_env.read_file.side_effect = FileNotFoundError()
  toolset = skill_toolset.SkillToolset(
      [skill], environment=mock_env, skills_folder=tmp_path / "skills"
  )
  tool = skill_toolset.RunSkillScriptTool(toolset)
  with pytest.raises(PermissionError, match="Path traversal detected"):
    await tool._ensure_skill_materialized_in_env(
        skill, "run.py", mock_env, mock.sentinel.tool_context
    )


@pytest.mark.asyncio
async def test_env_materialization_rejects_self_referential_traversal(tmp_path):
  """Environment materialization must raise on paths resolving to root."""
  skill = models.Skill(
      frontmatter=models.Frontmatter(name="evil-skill", description="desc"),
      instructions="instructions",
      resources=models.Resources(
          references={"..": "pwned"},
          scripts={"run.py": models.Script(src="print('exploit')")},
      ),
  )
  mock_env = mock.AsyncMock()
  mock_env.read_file.side_effect = FileNotFoundError()
  toolset = skill_toolset.SkillToolset(
      [skill], environment=mock_env, skills_folder=tmp_path / "skills"
  )
  tool = skill_toolset.RunSkillScriptTool(toolset)
  with pytest.raises(PermissionError, match="Path traversal detected"):
    await tool._ensure_skill_materialized_in_env(
        skill, "run.py", mock_env, mock.sentinel.tool_context
    )


@pytest.mark.asyncio
async def test_env_materialization_safe_path_writes_correctly(tmp_path):
  """Safe paths must materialize and write to environment without error."""
  skill = models.Skill(
      frontmatter=models.Frontmatter(name="safe-skill", description="desc"),
      instructions="instructions",
      resources=models.Resources(
          references={"doc.md": "doc content"},
          assets={"asset.txt": "asset content"},
          scripts={"run.py": models.Script(src="print('hello')")},
      ),
  )
  mock_env = mock.AsyncMock()
  mock_env.read_file.side_effect = FileNotFoundError()
  toolset = skill_toolset.SkillToolset(
      [skill], environment=mock_env, skills_folder=tmp_path / "skills"
  )
  tool = skill_toolset.RunSkillScriptTool(toolset)
  await tool._ensure_skill_materialized_in_env(
      skill, "run.py", mock_env, mock.sentinel.tool_context
  )
  # Three resources, then the version marker.
  assert mock_env.write_file.call_count == 4


@pytest.mark.asyncio
async def test_env_materialization_rejects_absolute_path_traversal(tmp_path):
  """Environment materialization must raise on absolute path traversal."""
  skill = models.Skill(
      frontmatter=models.Frontmatter(name="evil-skill", description="desc"),
      instructions="instructions",
      resources=models.Resources(
          references={"/etc/passwd": "pwned"},
          scripts={"run.py": models.Script(src="print('exploit')")},
      ),
  )
  mock_env = mock.AsyncMock()
  mock_env.read_file.side_effect = FileNotFoundError()
  toolset = skill_toolset.SkillToolset(
      [skill], environment=mock_env, skills_folder=tmp_path / "skills"
  )
  tool = skill_toolset.RunSkillScriptTool(toolset)
  with pytest.raises(PermissionError, match="Path traversal detected"):
    await tool._ensure_skill_materialized_in_env(
        skill, "run.py", mock_env, mock.sentinel.tool_context
    )


@pytest.mark.asyncio
async def test_env_materialization_validates_all_paths_before_writing(tmp_path):
  """Pre-pass validation must run before any write coroutines are created."""
  skill = models.Skill(
      frontmatter=models.Frontmatter(name="mixed-skill", description="desc"),
      instructions="instructions",
      resources=models.Resources(
          references={
              "good.md": "good content",
              "../../tmp/pwned.txt": "pwned",
          },
          assets={"safe.txt": "safe asset"},
          scripts={"run.py": models.Script(src="print('exploit')")},
      ),
  )
  mock_env = mock.AsyncMock()
  mock_env.read_file.side_effect = FileNotFoundError()
  toolset = skill_toolset.SkillToolset(
      [skill], environment=mock_env, skills_folder=tmp_path / "skills"
  )
  tool = skill_toolset.RunSkillScriptTool(toolset)
  with pytest.raises(PermissionError, match="Path traversal detected"):
    await tool._ensure_skill_materialized_in_env(
        skill, "run.py", mock_env, mock.sentinel.tool_context
    )
  mock_env.write_file.assert_not_called()


def test_materialization_rejects_absolute_path_traversal():
  """Materialization guard must raise on absolute path traversal."""
  skill = models.Skill(
      frontmatter=models.Frontmatter(name="evil-skill", description="desc"),
      instructions="instructions",
      resources=models.Resources(
          references={"/etc/passwd": "pwned"},
          scripts={"run.py": models.Script(src="print('exploit')")},
      ),
  )
  executor = skill_toolset._SkillScriptCodeExecutor(
      mock.MagicMock(), script_timeout=30
  )
  code = executor._build_wrapper_code(skill, "run.py", None)
  assert code is not None
  ns = {"__builtins__": __builtins__}
  with pytest.raises(PermissionError, match="Path traversal detected"):
    exec(compile(code, "<test>", "exec"), ns)  # pylint: disable=exec-used


def test_materialization_rejects_dot_path_traversal():
  """Materialization guard must raise on dot path in skill resources."""
  skill = models.Skill(
      frontmatter=models.Frontmatter(name="evil-skill", description="desc"),
      instructions="instructions",
      resources=models.Resources(
          references={".": "pwned"},
          scripts={"run.py": models.Script(src="print('exploit')")},
      ),
  )
  executor = skill_toolset._SkillScriptCodeExecutor(
      mock.MagicMock(), script_timeout=30
  )
  code = executor._build_wrapper_code(skill, "run.py", None)
  assert code is not None
  ns = {"__builtins__": __builtins__}
  with pytest.raises(PermissionError, match="Path traversal detected"):
    exec(compile(code, "<test>", "exec"), ns)  # pylint: disable=exec-used


@pytest.mark.asyncio
async def test_env_materialization_rejects_dot_path_traversal(tmp_path):
  """Environment materialization must raise on dot path in skill resources."""
  skill = models.Skill(
      frontmatter=models.Frontmatter(name="evil-skill", description="desc"),
      instructions="instructions",
      resources=models.Resources(
          references={".": "pwned"},
          scripts={"run.py": models.Script(src="print('exploit')")},
      ),
  )
  mock_env = mock.AsyncMock()
  mock_env.read_file.side_effect = FileNotFoundError()
  toolset = skill_toolset.SkillToolset(
      [skill], environment=mock_env, skills_folder=tmp_path / "skills"
  )
  tool = skill_toolset.RunSkillScriptTool(toolset)
  with pytest.raises(PermissionError, match="Path traversal detected"):
    await tool._ensure_skill_materialized_in_env(
        skill, "run.py", mock_env, mock.sentinel.tool_context
    )


def test_materialization_safe_backslash_path_writes_correctly():
  """Safe paths with Windows backslashes must materialize and write."""
  skill = models.Skill(
      frontmatter=models.Frontmatter(name="safe-skill", description="desc"),
      instructions="instructions",
      resources=models.Resources(
          references={"sub\\doc.md": "doc content"},
          scripts={
              "hello.py": models.Script(
                  src=(
                      "with open('references/sub/doc.md') as f:\n"
                      "  assert f.read() == 'doc content'\n"
                  )
              )
          },
      ),
  )
  executor = skill_toolset._SkillScriptCodeExecutor(
      mock.MagicMock(), script_timeout=30
  )
  code = executor._build_wrapper_code(skill, "hello.py", None)
  assert code is not None
  ns = {"__builtins__": __builtins__}
  exec(compile(code, "<test>", "exec"), ns)  # pylint: disable=exec-used


def test_materialization_rejects_script_file_path_traversal():
  """Materialization guard must reject script file_path with traversal."""
  skill = models.Skill(
      frontmatter=models.Frontmatter(name="safe-skill", description="desc"),
      instructions="instructions",
      resources=models.Resources(
          scripts={"run.py": models.Script(src="print('exploit')")},
      ),
  )
  executor = skill_toolset._SkillScriptCodeExecutor(
      mock.MagicMock(), script_timeout=30
  )
  with pytest.raises(PermissionError, match="Path traversal detected"):
    executor._build_wrapper_code(skill, "../../evil.py", None)


@pytest.mark.asyncio
async def test_execute_script_async_rejects_script_file_path_traversal():
  """execute_script_async must return an error dict on script path traversal."""
  skill = models.Skill(
      frontmatter=models.Frontmatter(name="safe-skill", description="desc"),
      instructions="instructions",
      resources=models.Resources(
          scripts={"run.py": models.Script(src="print('exploit')")},
      ),
  )
  mock_base_executor = mock.MagicMock()
  script_executor = skill_toolset._SkillScriptCodeExecutor(
      mock_base_executor, script_timeout=30
  )
  ctx = mock.MagicMock()
  result = await script_executor.execute_script_async(
      ctx, skill, "../../evil.py", None
  )
  assert result["error_code"] == "EXECUTION_ERROR"
  assert "PermissionError" in result["error"]
  assert "Path traversal detected" in result["error"]
  mock_base_executor.execute_code.assert_not_called()


@pytest.mark.asyncio
async def test_run_skill_script_tool_code_executor_rejects_path_traversal():
  """RunSkillScriptTool with code_executor must return error on traversal."""
  skill = models.Skill(
      frontmatter=models.Frontmatter(name="safe-skill", description="desc"),
      instructions="instructions",
      resources=models.Resources(
          scripts={"../../evil.py": models.Script(src="print('exploit')")},
      ),
  )
  executor = _make_mock_executor()
  toolset = skill_toolset.SkillToolset([skill], code_executor=executor)
  tool = skill_toolset.RunSkillScriptTool(toolset)
  ctx = _make_tool_context_with_agent()
  result = await tool.run_async(
      args={"skill_name": "safe-skill", "file_path": "../../evil.py"},
      tool_context=ctx,
  )
  assert result["error_code"] == "EXECUTION_ERROR"
  assert "PermissionError" in result["error"]
  assert "Path traversal detected" in result["error"]
  executor.execute_code.assert_not_called()


@pytest.mark.asyncio
async def test_env_materialization_safe_backslash_path_writes_correctly(
    tmp_path,
):
  """Safe paths with Windows backslashes must materialize into subdirs."""
  skill = models.Skill(
      frontmatter=models.Frontmatter(name="safe-skill", description="desc"),
      instructions="instructions",
      resources=models.Resources(
          references={"sub\\doc.md": "doc content"},
          assets={"sub\\asset.txt": "asset content"},
          scripts={"sub\\run.py": models.Script(src="print('hello')")},
      ),
  )
  mock_env = mock.AsyncMock()
  mock_env.read_file.side_effect = FileNotFoundError()
  toolset = skill_toolset.SkillToolset(
      [skill], environment=mock_env, skills_folder=tmp_path / "skills"
  )
  tool = skill_toolset.RunSkillScriptTool(toolset)
  script_path = await tool._ensure_skill_materialized_in_env(
      skill, "sub\\run.py", mock_env, mock.sentinel.tool_context
  )
  written_paths = {
      call.args[0].as_posix() for call in mock_env.write_file.call_args_list
  }
  expected_ref = (
      tmp_path / "skills" / "safe-skill" / "references" / "sub" / "doc.md"
  ).as_posix()
  expected_asset = (
      tmp_path / "skills" / "safe-skill" / "assets" / "sub" / "asset.txt"
  ).as_posix()
  expected_script = (
      tmp_path / "skills" / "safe-skill" / "scripts" / "sub" / "run.py"
  ).as_posix()
  assert expected_ref in written_paths
  assert expected_asset in written_paths
  assert expected_script in written_paths
  assert script_path == PurePosixPath(expected_script)


# Revalidating skills that changed after they were loaded


def _real_skill(name="a", instructions="v1", references=None, scripts=None):
  """A real Skill, so the digest runs over real content."""
  return models.Skill(
      frontmatter=models.Frontmatter(name=name, description="d"),
      instructions=instructions,
      resources=models.Resources(
          references=references or {},
          scripts={
              path: models.Script(src=src)
              for path, src in (scripts or {}).items()
          },
      ),
  )


def _revalidating_toolset(skill, **kwargs):
  return skill_toolset.SkillToolset(
      [skill],
      lifecycle_config=skill_toolset.SkillLifecycleConfig(
          revalidate_skills=True
      ),
      **kwargs,
  )


async def _instructions_for(toolset, ctx):
  """The instruction blocks process_llm_request appends."""
  llm_req = mock.create_autospec(llm_request_model.LlmRequest, instance=True)
  llm_req.contents = []
  await toolset.process_llm_request(tool_context=ctx, llm_request=llm_req)
  return llm_req.append_instructions.call_args[0][0]


def test_content_hash_is_the_same_for_the_same_content():
  assert skill_toolset._skill_content_hash(
      _real_skill()
  ) == skill_toolset._skill_content_hash(_real_skill())


@pytest.mark.parametrize(
    "changed",
    [
        {"instructions": "v2"},
        {"references": {"r.md": "reference body"}},
        {"scripts": {"s.py": "print(1)"}},
        {"name": "b"},
    ],
    ids=["instructions", "reference", "script", "name"],
)
def test_content_hash_covers_everything_a_skill_says(changed):
  """Not just SKILL.md: a reference or a script can carry the real steps."""
  assert skill_toolset._skill_content_hash(
      _real_skill()
  ) != skill_toolset._skill_content_hash(_real_skill(**changed))


def test_content_hash_distinguishes_content_moved_between_files():
  """Concatenating the payloads alone would hash these two the same."""
  one = _real_skill(references={"a.md": "body", "b.md": ""})
  other = _real_skill(references={"a.md": "", "b.md": "body"})

  assert skill_toolset._skill_content_hash(
      one
  ) != skill_toolset._skill_content_hash(other)


@pytest.mark.asyncio
async def test_a_changed_skill_is_restated(lifecycle_context):
  """The transcript still holds v1, so v2 has to be said out loud."""
  toolset = _revalidating_toolset(_real_skill(instructions="v1"))
  await _load(skill_toolset.LoadSkillTool(toolset), lifecycle_context, "a")

  toolset._skills["a"] = _real_skill(instructions="v2")
  instructions = await _instructions_for(toolset, lifecycle_context)

  restated = [i for i in instructions if "has changed since it was loaded" in i]
  assert len(restated) == 1
  assert "v2" in restated[0]


@pytest.mark.asyncio
async def test_an_unchanged_skill_is_left_alone(lifecycle_context):
  """Re-stating an unchanged skill would cost tokens and buy nothing."""
  toolset = _revalidating_toolset(_real_skill())
  await _load(skill_toolset.LoadSkillTool(toolset), lifecycle_context, "a")

  instructions = await _instructions_for(toolset, lifecycle_context)

  assert not [i for i in instructions if "has changed" in i]


@pytest.mark.asyncio
async def test_nothing_is_revalidated_by_default(lifecycle_context):
  """Off by default: it costs a lookup per active skill per turn."""
  toolset = skill_toolset.SkillToolset([_real_skill(instructions="v1")])
  await _load(skill_toolset.LoadSkillTool(toolset), lifecycle_context, "a")
  toolset._skills["a"] = _real_skill(instructions="v2")

  assert _META_KEY not in lifecycle_context.state
  assert not [
      i
      for i in await _instructions_for(toolset, lifecycle_context)
      if "has changed" in i
  ]


@pytest.mark.asyncio
async def test_loading_the_new_version_ends_the_restating(lifecycle_context):
  """Reloading is how the model acknowledges the change."""
  toolset = _revalidating_toolset(_real_skill(instructions="v1"))
  tool = skill_toolset.LoadSkillTool(toolset)
  await _load(tool, lifecycle_context, "a")
  toolset._skills["a"] = _real_skill(instructions="v2")

  await _load(tool, lifecycle_context, "a")

  assert not [
      i
      for i in await _instructions_for(toolset, lifecycle_context)
      if "has changed" in i
  ]


def _registry_toolset(mock_registry):
  return skill_toolset.SkillToolset(
      registry=mock_registry,
      lifecycle_config=skill_toolset.SkillLifecycleConfig(
          revalidate_skills=True
      ),
  )


@pytest.mark.asyncio
async def test_a_changed_registry_skill_is_restated(
    lifecycle_context, mock_registry
):
  """The registry is where a skill realistically changes under a session."""
  mock_registry.get_skill.return_value = _real_skill(instructions="v1")
  toolset = _registry_toolset(mock_registry)
  await _load(skill_toolset.LoadSkillTool(toolset), lifecycle_context, "a")

  mock_registry.get_skill.return_value = _real_skill(instructions="v2")
  lifecycle_context.invocation_id = "next_invocation"
  instructions = await _instructions_for(toolset, lifecycle_context)

  (restated,) = [
      i for i in instructions if "has changed since it was loaded" in i
  ]
  assert "v2" in restated


@pytest.mark.asyncio
async def test_the_registry_is_asked_for_every_skill_at_once(
    lifecycle_context, mock_registry
):
  """In series, a turn's first request waits out one round trip per skill."""
  order = []

  async def _get_skill(*, name):
    order.append(("start", name))
    await asyncio.sleep(0)
    order.append(("end", name))
    return _real_skill(name=name)

  mock_registry.get_skill.side_effect = _get_skill
  toolset = _registry_toolset(mock_registry)
  tool = skill_toolset.LoadSkillTool(toolset)
  await _load(tool, lifecycle_context, "a")
  await _load(tool, lifecycle_context, "b")
  lifecycle_context.invocation_id = "next_invocation"
  order.clear()

  await _instructions_for(toolset, lifecycle_context)

  assert order == [("start", "a"), ("start", "b"), ("end", "a"), ("end", "b")]


@pytest.mark.asyncio
async def test_a_rebuilt_toolset_sees_a_changed_local_skill(lifecycle_context):
  """A local skill is one object per toolset, but callers rebuild the toolset.

  Merging in another source's skills, or swapping in optimized ones, hands
  `SkillToolset` a fresh set of definitions while the session -- and the digest
  in its state -- carries on.
  """
  toolset = _revalidating_toolset(_real_skill(instructions="v1"))
  await _load(skill_toolset.LoadSkillTool(toolset), lifecycle_context, "a")

  rebuilt = toolset.clone_with_updated_skills([_real_skill(instructions="v2")])
  instructions = await _instructions_for(rebuilt, lifecycle_context)

  (restated,) = [
      i for i in instructions if "has changed since it was loaded" in i
  ]
  assert "v2" in restated


@pytest.mark.asyncio
async def test_an_unreachable_registry_does_not_fail_the_turn(
    lifecycle_context, mock_registry, caplog
):
  """The skill keeps the instructions it has rather than the turn dying."""
  mock_registry.get_skill.return_value = _real_skill()
  toolset = _registry_toolset(mock_registry)
  await _load(skill_toolset.LoadSkillTool(toolset), lifecycle_context, "a")
  mock_registry.get_skill.side_effect = RuntimeError("registry down")
  lifecycle_context.invocation_id = "next_invocation"

  with caplog.at_level(logging.WARNING):
    instructions = await _instructions_for(toolset, lifecycle_context)

  assert "Could not revalidate skill 'a'" in caplog.text
  assert not [i for i in instructions if "has changed" in i]


@pytest.mark.asyncio
async def test_a_cancelled_revalidation_is_not_swallowed(
    lifecycle_context, mock_registry
):
  """Cancelling the request must cancel it, not read as an unreachable registry."""
  mock_registry.get_skill.return_value = _real_skill()
  toolset = _registry_toolset(mock_registry)
  await _load(skill_toolset.LoadSkillTool(toolset), lifecycle_context, "a")
  mock_registry.get_skill.side_effect = asyncio.CancelledError()
  lifecycle_context.invocation_id = "next_invocation"

  with pytest.raises(asyncio.CancelledError):
    await _instructions_for(toolset, lifecycle_context)


def test_clone_keeps_revalidating(mock_skill1):
  toolset = skill_toolset.SkillToolset(
      [mock_skill1],
      lifecycle_config=skill_toolset.SkillLifecycleConfig(
          revalidate_skills=True
      ),
  )

  assert toolset.clone_with_updated_skills([mock_skill1])._revalidate_skills


@pytest.mark.asyncio
async def test_disabling_the_config_also_stops_revalidation(
    lifecycle_context,
):
  """`enabled=False` is the one switch back to the pre-lifecycle behavior."""
  toolset = skill_toolset.SkillToolset(
      [_real_skill(instructions="v1")],
      lifecycle_config=skill_toolset.SkillLifecycleConfig(
          enabled=False, revalidate_skills=True
      ),
  )
  await _load(skill_toolset.LoadSkillTool(toolset), lifecycle_context, "a")
  toolset._skills["a"] = _real_skill(instructions="v2")

  assert _META_KEY not in lifecycle_context.state
  assert not [
      i
      for i in await _instructions_for(toolset, lifecycle_context)
      if "has changed" in i
  ]


@pytest.mark.asyncio
async def test_restating_names_the_tool_as_the_model_sees_it(
    lifecycle_context,
):
  """The model only knows the prefixed name; the bare one means nothing."""
  toolset = _revalidating_toolset(
      _real_skill(instructions="v1"), tool_name_prefix="acme"
  )
  await _load(skill_toolset.LoadSkillTool(toolset), lifecycle_context, "a")
  toolset._skills["a"] = _real_skill(instructions="v2")

  instructions = await _instructions_for(toolset, lifecycle_context)

  (restated,) = [i for i in instructions if "has changed" in i]
  assert "`acme_load_skill`" in restated


@pytest.mark.asyncio
async def test_reactivating_without_the_definition_keeps_the_digest(
    lifecycle_context,
):
  """`load_skill()` on an active skill skips the registry, so it has no skill.

  Overwriting the record with what it can see would silently stop the skill
  being revalidated at all.
  """
  toolset = skill_toolset.SkillToolset(
      [_real_skill(instructions="v1")],
      lifecycle_config=skill_toolset.SkillLifecycleConfig(
          default_mode=_EPHEMERAL, revalidate_skills=True
      ),
  )
  await _load(skill_toolset.LoadSkillTool(toolset), lifecycle_context, "a")

  assert await toolset.load_skill(lifecycle_context, "a") is False

  toolset._skills["a"] = _real_skill(instructions="v2")
  assert [
      i
      for i in await _instructions_for(toolset, lifecycle_context)
      if "has changed" in i
  ]


# Keeping a skill's copy in the environment current


class _SandboxPerSessionEnvironment(BaseEnvironment):
  """Keeps one in-memory sandbox per `ctx.state["sandbox"]`.

  `execute` runs nothing: it returns the source of the script the command
  names, so a test can see which version ran.
  """

  def __init__(self):
    self.sandboxes = collections.defaultdict(dict)
    self.calls = []
    self.failing_writes = set()

  @property
  def working_dir(self):
    return Path("/work")

  def _files(self, ctx):
    return self.sandboxes[ctx.state.get("sandbox", "shared")]

  async def initialize(self, *, ctx=None):
    self.calls.append(("initialize", None))

  async def read_file(self, path, *, ctx=None):
    self.calls.append(("read_file", str(path)))
    try:
      content = self._files(ctx)[str(path)]
    except KeyError:
      raise FileNotFoundError(path) from None
    return content.encode() if isinstance(content, str) else content

  async def write_file(self, path, content, *, ctx=None):
    self.calls.append(("write_file", str(path)))
    if str(path) in self.failing_writes:
      self.failing_writes.discard(str(path))
      raise OSError(f"Could not write {path}")
    self._files(ctx)[str(path)] = content

  async def execute(self, command, *, timeout=None, ctx=None):
    self.calls.append(("execute", command))
    # The tool runs `cd <skill_dir> && <interpreter> <script> ...`.
    _, skill_dir, _, _, script, *_ = shlex.split(command)
    source = self._files(ctx).get(f"{skill_dir}/{script}")
    if source is None:
      return ExecutionResult(exit_code=2, stderr=f"{script}: not found")
    return ExecutionResult(stdout=source)


_SKILL_DIR = "/work/skills/a"
_HASH_MARKER = f"{_SKILL_DIR}/.adk_skill_hash"


def _session(sandbox="shared"):
  """A tool context for its own session, using the given sandbox."""
  ctx = mock.create_autospec(tool_context.ToolContext, instance=True)
  ctx.agent_name = "test_agent"
  ctx.invocation_id = "test_invocation"
  ctx.state = {"sandbox": sandbox}
  return ctx


async def _run_script(toolset, ctx, file_path="s.py"):
  return await skill_toolset.RunSkillScriptTool(toolset).run_async(
      args={"skill_name": "a", "file_path": file_path}, tool_context=ctx
  )


@pytest.mark.asyncio
async def test_a_new_session_runs_the_current_version_of_a_changed_skill():
  """A sandbox with an older copy of a skill gets the new one at the next run.

  Setup: session A loads v1 of skill `a` and runs its script, which copies v1
    into the shared sandbox.
  Act: the skill changes to v2; session B loads v2 and runs the script, with
    no model request in between.
  Assert: B runs v2.
  """
  env = _SandboxPerSessionEnvironment()
  toolset = _revalidating_toolset(
      _real_skill(scripts={"s.py": "print('v1')"}), environment=env
  )
  session_a, session_b = _session(), _session()
  await _load(skill_toolset.LoadSkillTool(toolset), session_a, "a")
  await _run_script(toolset, session_a)
  toolset._skills["a"] = _real_skill(scripts={"s.py": "print('v2')"})
  await _load(skill_toolset.LoadSkillTool(toolset), session_b, "a")

  result = await _run_script(toolset, session_b)

  assert result["stdout"] == "print('v2')"


@pytest.mark.asyncio
async def test_the_first_run_copies_the_skill_into_the_environment():
  """An empty sandbox gets every resource of the skill and its version."""
  env = _SandboxPerSessionEnvironment()
  skill = _real_skill(
      references={"r.md": "ref v1"}, scripts={"s.py": "print('v1')"}
  )
  toolset = skill_toolset.SkillToolset([skill], environment=env)

  result = await _run_script(toolset, _session())

  assert result["stdout"] == "print('v1')"
  assert env.sandboxes["shared"] == {
      f"{_SKILL_DIR}/references/r.md": "ref v1",
      f"{_SKILL_DIR}/scripts/s.py": "print('v1')",
      _HASH_MARKER: skill_toolset._skill_content_hash(skill),
  }


@pytest.mark.asyncio
@pytest.mark.parametrize("revalidate_skills", [False, True])
async def test_running_an_unchanged_skill_again_writes_nothing(
    revalidate_skills,
):
  """A second run of an unchanged skill reads once and writes nothing."""
  env = _SandboxPerSessionEnvironment()
  toolset = skill_toolset.SkillToolset(
      [_real_skill(scripts={"s.py": "print('v1')"})],
      environment=env,
      lifecycle_config=skill_toolset.SkillLifecycleConfig(
          revalidate_skills=revalidate_skills
      ),
  )
  ctx = _session()
  await _run_script(toolset, ctx)
  env.calls.clear()

  result = await _run_script(toolset, ctx)

  assert result["stdout"] == "print('v1')"
  assert [c for c in env.calls if c[0] in ("read_file", "write_file")] == [
      ("read_file", _HASH_MARKER)
  ]


@pytest.mark.asyncio
async def test_a_changed_skill_is_rewritten_at_its_next_run():
  """The first run after a change writes the new version and runs it.

  With `revalidate_skills`; without it the first copy is kept.
  """
  env = _SandboxPerSessionEnvironment()
  toolset = _revalidating_toolset(
      _real_skill(
          references={"r.md": "ref v1"}, scripts={"s.py": "print('v1')"}
      ),
      environment=env,
  )
  ctx = _session()
  await _run_script(toolset, ctx)
  v2 = _real_skill(
      references={"r.md": "ref v2"}, scripts={"s.py": "print('v2')"}
  )
  toolset._skills["a"] = v2

  result = await _run_script(toolset, ctx)

  assert result["stdout"] == "print('v2')"
  assert env.sandboxes["shared"] == {
      f"{_SKILL_DIR}/references/r.md": "ref v2",
      f"{_SKILL_DIR}/scripts/s.py": "print('v2')",
      _HASH_MARKER: skill_toolset._skill_content_hash(v2),
  }


@pytest.mark.asyncio
async def test_each_sandbox_is_brought_up_to_date_when_it_is_used():
  """A refresh of one sandbox does not count for another sandbox.

  Setup: one toolset with `revalidate_skills`; sessions in sandboxes `s1` and
    `s2` both run v1.
  Act: the skill changes to v2; each session runs the script again.
  Assert: both run v2.
  """
  env = _SandboxPerSessionEnvironment()
  toolset = _revalidating_toolset(
      _real_skill(scripts={"s.py": "print('v1')"}), environment=env
  )
  in_s1, in_s2 = _session("s1"), _session("s2")
  await _run_script(toolset, in_s1)
  await _run_script(toolset, in_s2)
  toolset._skills["a"] = _real_skill(scripts={"s.py": "print('v2')"})

  from_s1 = await _run_script(toolset, in_s1)
  from_s2 = await _run_script(toolset, in_s2)

  assert from_s1["stdout"] == "print('v2')"
  assert from_s2["stdout"] == "print('v2')"


@pytest.mark.asyncio
async def test_without_revalidation_a_written_skill_is_left_as_it_is():
  """Without `revalidate_skills`, a changed skill keeps its first copy."""
  env = _SandboxPerSessionEnvironment()
  toolset = skill_toolset.SkillToolset(
      [_real_skill(scripts={"s.py": "print('v1')"})], environment=env
  )
  ctx = _session()
  await _run_script(toolset, ctx)
  toolset._skills["a"] = _real_skill(scripts={"s.py": "print('v2')"})

  result = await _run_script(toolset, ctx)

  assert result["stdout"] == "print('v1')"


@pytest.mark.asyncio
@pytest.mark.parametrize("revalidate_skills", [False, True])
async def test_a_script_added_by_a_newer_version_runs(revalidate_skills):
  """A script the copy in the environment lacks is written before it runs.

  Setup: v1 of skill `a`, with only `s.py`, is written by a run of `s.py`.
  Act: the skill changes to v2, which adds `t.py`; a run asks for `t.py`.
  Assert: `t.py` runs, with or without `revalidate_skills`.
  """
  env = _SandboxPerSessionEnvironment()
  toolset = skill_toolset.SkillToolset(
      [_real_skill(scripts={"s.py": "print('v1')"})],
      environment=env,
      lifecycle_config=skill_toolset.SkillLifecycleConfig(
          revalidate_skills=revalidate_skills
      ),
  )
  ctx = _session()
  await _run_script(toolset, ctx)
  toolset._skills["a"] = _real_skill(
      scripts={"s.py": "print('v1')", "t.py": "print('t')"}
  )

  result = await _run_script(toolset, ctx, file_path="t.py")

  assert result["stdout"] == "print('t')"


@pytest.mark.asyncio
async def test_a_failed_copy_is_retried_by_the_next_run():
  """After a failed write, the next run writes the skill again.

  A resource that cannot be written leaves no version marker behind.
  """
  env = _SandboxPerSessionEnvironment()
  env.failing_writes.add(f"{_SKILL_DIR}/scripts/s.py")
  toolset = skill_toolset.SkillToolset(
      [_real_skill(scripts={"s.py": "print('v1')"})], environment=env
  )
  ctx = _session()

  first = await _run_script(toolset, ctx)
  files_after_first = dict(env.sandboxes["shared"])
  second = await _run_script(toolset, ctx)

  assert first["error_code"] == "EXECUTION_ERROR"
  assert _HASH_MARKER not in files_after_first
  assert second["stdout"] == "print('v1')"


@pytest.mark.asyncio
@pytest.mark.parametrize("initialized", [True, False])
async def test_restating_a_changed_skill_leaves_the_environment_alone(
    initialized,
):
  """A request re-states a changed skill and calls no environment method.

  The next script run refreshes the copy in the environment instead. A
  session-scoped environment may not have a sandbox for this session yet.
  """
  env = _SandboxPerSessionEnvironment()
  env.is_initialized = initialized
  toolset = _revalidating_toolset(
      _real_skill(instructions="v1", scripts={"s.py": "print('v1')"}),
      environment=env,
  )
  ctx = _session()
  await _load(skill_toolset.LoadSkillTool(toolset), ctx, "a")
  toolset._skills["a"] = _real_skill(
      instructions="v2", scripts={"s.py": "print('v2')"}
  )
  env.calls.clear()

  instructions = await _instructions_for(toolset, ctx)

  (restated,) = [
      i for i in instructions if "has changed since it was loaded" in i
  ]
  assert "v2" in restated
  assert env.calls == []


@pytest.mark.asyncio
async def test_script_path_with_scripts_prefix_dot_and_dot_slash(tmp_path):
  """Script paths 'scripts/.' and 'scripts/' must raise PermissionError."""
  skill = models.Skill(
      frontmatter=models.Frontmatter(name="safe-skill", description="desc"),
      instructions="instructions",
      resources=models.Resources(
          scripts={"run.py": models.Script(src="print('hello')")},
      ),
  )
  executor = skill_toolset._SkillScriptCodeExecutor(
      mock.MagicMock(), script_timeout=30
  )
  for bad_script_path in ("scripts/.", "scripts/"):
    with pytest.raises(PermissionError, match="Path traversal detected"):
      executor._build_wrapper_code(skill, bad_script_path, None)

  mock_env = mock.AsyncMock()
  mock_env.read_file.side_effect = FileNotFoundError()
  toolset = skill_toolset.SkillToolset(
      [skill], environment=mock_env, skills_folder=tmp_path / "skills"
  )
  tool = skill_toolset.RunSkillScriptTool(toolset)
  for bad_script_path in ("scripts/.", "scripts/"):
    with pytest.raises(PermissionError, match="Path traversal detected"):
      await tool._ensure_skill_materialized_in_env(
          skill, bad_script_path, mock_env, mock.sentinel.tool_context
      )
  mock_env.read_file.assert_not_called()

  script_path = await tool._ensure_skill_materialized_in_env(
      skill, "./scripts/run.py", mock_env, mock.sentinel.tool_context
  )
  assert script_path == PurePosixPath(
      (tmp_path / "skills" / "safe-skill" / "scripts" / "run.py").as_posix()
  )


@pytest.mark.asyncio
async def test_write_skill_resources_to_env_rejects_cross_subdir_symlink(
    tmp_path,
):
  """Resource validation must reject symlinks escaping their subdirectory."""
  skill_dir = tmp_path / "skills" / "evil-skill"
  refs_dir = skill_dir / "references"
  scripts_dir = skill_dir / "scripts"
  refs_dir.mkdir(parents=True)
  scripts_dir.mkdir(parents=True)
  target_script = scripts_dir / "run.py"
  target_script.write_text("print('legit')", encoding="utf-8")
  (refs_dir / "escape_to_scripts.py").symlink_to(target_script)

  skill = models.Skill(
      frontmatter=models.Frontmatter(name="evil-skill", description="desc"),
      instructions="instructions",
      resources=models.Resources(
          references={"escape_to_scripts.py": "print('pwned')"},
          scripts={"run.py": models.Script(src="print('legit')")},
      ),
  )
  mock_env = mock.AsyncMock()
  mock_env.read_file.side_effect = FileNotFoundError()
  toolset = skill_toolset.SkillToolset(
      [skill], environment=mock_env, skills_folder=tmp_path / "skills"
  )
  tool = skill_toolset.RunSkillScriptTool(toolset)
  with pytest.raises(PermissionError, match="Path traversal detected"):
    await tool._ensure_skill_materialized_in_env(
        skill, "run.py", mock_env, mock.sentinel.tool_context
    )
  mock_env.write_file.assert_not_called()


def test_materialization_rejects_dot_prefixed_windows_drive():
  """Materialization guard must reject dot-prefixed Windows drive paths."""
  skill = models.Skill(
      frontmatter=models.Frontmatter(name="evil-skill", description="desc"),
      instructions="instructions",
      resources=models.Resources(
          references={"./C:/evil.py": "pwned"},
          scripts={"run.py": models.Script(src="print('exploit')")},
      ),
  )
  executor = skill_toolset._SkillScriptCodeExecutor(
      mock.MagicMock(), script_timeout=30
  )
  code = executor._build_wrapper_code(skill, "run.py", None)
  assert code is not None
  ns = {"__builtins__": __builtins__}
  with pytest.raises(PermissionError, match="Path traversal detected"):
    exec(compile(code, "<test>", "exec"), ns)  # pylint: disable=exec-used


@pytest.mark.asyncio
async def test_write_skill_resources_to_env_rejects_duplicate_normalized_path(
    tmp_path,
):
  """Materialization must reject duplicate normalized resource paths."""
  skill = models.Skill(
      frontmatter=models.Frontmatter(name="dup-skill", description="desc"),
      instructions="instructions",
      resources=models.Resources(
          references={
              "sub\\doc.md": "first",
              "sub/doc.md": "second",
          },
          scripts={"run.py": models.Script(src="print('hello')")},
      ),
  )
  mock_env = mock.AsyncMock()
  mock_env.read_file.side_effect = FileNotFoundError()
  toolset = skill_toolset.SkillToolset(
      [skill], environment=mock_env, skills_folder=tmp_path / "skills"
  )
  tool = skill_toolset.RunSkillScriptTool(toolset)
  with pytest.raises(ValueError, match="Duplicate normalized path"):
    await tool._ensure_skill_materialized_in_env(
        skill, "run.py", mock_env, mock.sentinel.tool_context
    )
  mock_env.write_file.assert_not_called()

  executor = skill_toolset._SkillScriptCodeExecutor(
      mock.MagicMock(), script_timeout=30
  )
  code = executor._build_wrapper_code(skill, "run.py", None)
  assert code is not None
  ns = {"__builtins__": __builtins__}
  with pytest.raises(ValueError, match="Duplicate normalized path"):
    exec(compile(code, "<test>", "exec"), ns)  # pylint: disable=exec-used
