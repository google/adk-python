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

import sys
from unittest.mock import Mock

from fastapi.openapi.models import APIKey
from fastapi.openapi.models import APIKeyIn
from google.adk.agents.llm_agent import LlmAgent
from google.adk.agents.remote_a2a_agent import RemoteA2aAgent
from google.adk.auth.auth_credential import AuthCredential
from google.adk.auth.auth_credential import AuthCredentialTypes
from google.adk.auth.auth_tool import AuthConfig
from google.adk.events.event import Event
from google.adk.tools._node_tool import NodeTool
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.function_tool import FunctionTool
from google.adk.workflow._base_node import BaseNode
from google.adk.workflow._base_node import START
from google.adk.workflow._errors import WorkflowConfigurationError
from google.adk.workflow._function_node import FunctionNode
from google.adk.workflow._tool_node import _ToolNode
from google.adk.workflow.utils._workflow_graph_utils import build_node
from google.adk.workflow.utils._workflow_graph_utils import is_node_like
from google.genai import types
import pytest

from ... import testing_utils


def _make_auth_config(credential_key: str = "test_key") -> AuthConfig:
  return AuthConfig(
      auth_scheme=APIKey(**{"in": APIKeyIn.header, "name": "X-Api-Key"}),
      raw_auth_credential=AuthCredential(
          auth_type=AuthCredentialTypes.API_KEY,
          api_key="placeholder",
      ),
      credential_key=credential_key,
  )


class TestIsNodeLike:

  def test_returns_true_for_base_node(self):
    """is_node_like returns True for BaseNode instances."""

    class DummyNode(BaseNode):

      async def _run_impl(self, *, ctx, node_input):
        yield node_input

    node = DummyNode(name="test")

    assert is_node_like(node) is True

  def test_returns_true_for_base_tool(self):
    """is_node_like returns True for BaseTool instances."""

    class DummyTool(BaseTool):

      def execute(self, **kwargs):
        return "done"

    tool = DummyTool(name="test", description="test")

    assert is_node_like(tool) is True

  def test_returns_true_for_callable(self):
    """is_node_like returns True for callables."""

    def my_func():
      pass

    assert is_node_like(my_func) is True

  def test_returns_true_for_start_string(self):
    """is_node_like returns True for 'START' string."""
    assert is_node_like("START") is True

  def test_returns_false_for_invalid_types(self):
    """is_node_like returns False for invalid types."""
    assert is_node_like(123) is False
    assert is_node_like("NOT_START") is False


class TestBuildNode:

  def test_returns_start_when_node_like_is_start(self):
    """build_node returns START sentinel when input is 'START'."""
    assert build_node("START") == START

  def test_returns_copy_of_base_node_with_overrides(self):
    """build_node returns a copy of BaseNode with provided overrides."""

    class DummyNode(BaseNode):

      async def _run_impl(self, *, ctx, node_input):
        yield node_input

    node = DummyNode(name="original")

    built = build_node(node, name="new_name")

    assert built != node
    assert built.name == "new_name"

  def test_returns_tool_node_for_base_tool(self):
    """build_node wraps BaseTool in a _ToolNode."""

    class DummyTool(BaseTool):

      def execute(self, **kwargs):
        return "done"

    tool = DummyTool(name="test", description="test")

    built = build_node(tool)

    assert isinstance(built, _ToolNode)

  def test_unwraps_node_tool_to_underlying_node(self):
    """build_node unwraps NodeTool and returns the underlying BaseNode."""

    class DummyNode(BaseNode):

      async def _run_impl(self, *, ctx, node_input):
        yield node_input

    inner_node = DummyNode(name="inner", input_schema=str)
    node_tool = NodeTool(node=inner_node)

    built = build_node(node_tool)

    assert built is inner_node
    assert not isinstance(built, _ToolNode)

  def test_unwraps_node_tool_with_overrides(self):
    """build_node unwraps NodeTool and applies property overrides."""

    class DummyNode(BaseNode):

      async def _run_impl(self, *, ctx, node_input):
        yield node_input

    inner_node = DummyNode(name="original_name", input_schema=str)
    node_tool = NodeTool(node=inner_node)

    built = build_node(node_tool, name="overridden_name", timeout=12.5)

    assert built.name == "overridden_name"
    assert built.timeout == 12.5
    assert not isinstance(built, _ToolNode)

  def test_unwraps_node_tool_preserves_tool_name(self):
    """build_node unwraps NodeTool and preserves custom tool name."""

    class DummyNode(BaseNode):

      async def _run_impl(self, *, ctx, node_input):
        yield node_input

    inner_node = DummyNode(name="inner", input_schema=str)
    node_tool = NodeTool(node=inner_node, name="custom_tool_name")

    built = build_node(node_tool)

    assert built.name == "custom_tool_name"
    assert not isinstance(built, _ToolNode)

  def test_wraps_function_tool_in_tool_node(self):
    """build_node wraps FunctionTool in _ToolNode."""

    def custom_func(x: int) -> int:
      return x * 2

    func_tool = FunctionTool(func=custom_func)

    built = build_node(func_tool)

    assert isinstance(built, _ToolNode)
    assert built.tool is func_tool

  def test_returns_function_node_for_callable(self):
    """build_node wraps callable in a FunctionNode."""

    def my_func(x):
      return x

    built = build_node(my_func)

    assert isinstance(built, FunctionNode)

  def test_raises_value_error_for_invalid_type(self):
    """build_node raises ValueError for invalid types."""
    with pytest.raises(ValueError, match="Invalid node type"):
      build_node(123)

  def test_llm_agent_mode_defaults(self):
    """build_node sets correct default mode for LlmAgent."""
    root_agent = LlmAgent(name="root", instruction="test")
    sub_agent = LlmAgent(name="sub", description="test")
    # Dynamic subagent attachment without model_post_init normalization
    sub_agent.parent_agent = root_agent

    # Subagent with parent_agent should default to chat mode
    built_sub = build_node(sub_agent)
    assert built_sub.mode == "chat"

    # Standalone agent without parent_agent should default to single_turn
    standalone = LlmAgent(name="standalone", instruction="test")
    built_standalone = build_node(standalone)
    assert built_standalone.mode == "single_turn"

    # Standalone agent with default_llm_mode='chat' should default to chat
    built_chat = build_node(standalone, default_llm_mode="chat")
    assert built_chat.mode == "chat"
    assert standalone.mode is None

    # Agent with sub_agents can have default_llm_mode='chat'
    coord_child = LlmAgent(name="coord_child", description="test")
    coordinator = LlmAgent(name="coord", sub_agents=[coord_child])
    built_coord = build_node(coordinator, default_llm_mode="chat")
    assert built_coord.mode == "chat"
    assert coordinator.mode is None

  def test_build_node_remote_a2a_agent_non_task(self):
    """build_node does not wrap RemoteA2aAgent in task wrapper if mode is not task."""

    class DummyRemoteAgent(RemoteA2aAgent):

      def __init__(self, mode=None):
        super().__init__(name="dummy", agent_card="dummy_card", mode=mode)
        self.parent_agent = None

      def clone(self, *args, **kwargs):
        raise AssertionError("clone should not be called")

    agent = DummyRemoteAgent(mode=None)
    built = build_node(agent)
    assert built == agent

  @pytest.mark.parametrize(
      "has_parent, agent_kwargs, build_kwargs, expected",
      [
          (True, {}, {}, True),
          (False, {}, {}, False),
          (True, {"rerun_on_resume": False}, {}, False),
          (True, {}, {"rerun_on_resume": False}, False),
      ],
      ids=[
          "transfer_target",
          "standalone",
          "explicit_opt_out",
          "build_node_override",
      ],
  )
  def test_build_node_remote_a2a_agent_rerun_on_resume(
      self, has_parent, agent_kwargs, build_kwargs, expected
  ):
    """Only a transfer target reruns by default to answer the remote agent."""
    agent = RemoteA2aAgent(
        name="dummy", agent_card="dummy_card", **agent_kwargs
    )
    if has_parent:
      LlmAgent(name="coordinator", sub_agents=[agent])

    assert build_node(agent, **build_kwargs).rerun_on_resume is expected

  def test_build_node_remote_a2a_transfer_target_rebinds_callbacks(self):
    """A transfer target copy keeps its parent and owns its method callbacks."""

    class CallbackRemoteAgent(RemoteA2aAgent):

      def before(self, callback_context):
        return None

    agent = CallbackRemoteAgent(name="remote", agent_card="dummy_card")
    agent.before_agent_callback = agent.before
    coordinator = LlmAgent(name="coordinator", sub_agents=[agent])

    built = build_node(agent)

    assert built is not agent
    assert built.parent_agent is coordinator
    assert built.before_agent_callback.__self__ is built

  @pytest.mark.asyncio
  async def test_remote_a2a_transfer_target_receives_interrupt_response(self):
    """A transfer target runs again when the call it left open is answered."""
    runs = []

    class FakeRemoteAgent(RemoteA2aAgent):

      async def _run_async_impl(self, ctx):
        runs.append(ctx.session.events[-1].get_function_responses())
        if len(runs) == 1:
          call = types.Part.from_function_call(name="long_task", args={})
          call.function_call.id = "call_long"
          yield Event(
              invocation_id=ctx.invocation_id,
              author=self.name,
              branch=ctx.branch,
              content=types.ModelContent([call]),
              long_running_tool_ids={"call_long"},
          )
        else:
          yield Event(
              invocation_id=ctx.invocation_id,
              author=self.name,
              branch=ctx.branch,
              content=types.ModelContent("done"),
          )

    coordinator = LlmAgent(
        name="coordinator",
        model=testing_utils.MockModel.create(
            responses=[
                types.Part.from_function_call(
                    name="transfer_to_agent", args={"agent_name": "remote"}
                )
            ]
        ),
        sub_agents=[FakeRemoteAgent(name="remote", agent_card="dummy_card")],
    )
    runner = testing_utils.InMemoryRunner(coordinator)
    await runner.run_async("Hi")

    answer = types.Part.from_function_response(
        name="long_task", response={"result": "ok"}
    )
    answer.function_response.id = "call_long"
    events = await runner.run_async(types.UserContent([answer]))

    assert len(runs) == 2
    assert [response.id for response in runs[1]] == ["call_long"]
    assert [e.content.parts[0].text for e in events if e.content] == ["done"]

  def test_build_node_remote_a2a_agent_task(self):
    """build_node raises ValueError if RemoteA2aAgent mode is task."""

    class DummyRemoteAgent(RemoteA2aAgent):

      def __init__(self, mode="task"):
        super().__init__(name="dummy", agent_card="dummy_card", mode=mode)
        self.parent_agent = None

    agent = DummyRemoteAgent(mode="task")
    with pytest.raises(
        ValueError,
        match=(
            "RemoteA2aAgent in task mode is not supported as a standalone"
            " workflow node. It is only supported in tool-delegation mode."
        ),
    ):
      build_node(agent)

  def test_build_node_remote_a2a_agent_task_with_parent(self):
    """build_node allows task-mode RemoteA2aAgent if parent_agent is set."""

    class DummyRemoteAgent(RemoteA2aAgent):

      def __init__(self, mode="task"):
        super().__init__(name="dummy", agent_card="dummy_card", mode=mode)
        self.parent_agent = Mock()

    agent = DummyRemoteAgent(mode="task")
    built = build_node(agent)
    assert built is not agent
    assert built.mode == "task"
    assert built.wait_for_output is True

  def test_auth_config_applied_to_existing_function_node(self):
    """build_node applies and replaces auth_config on FunctionNode copies."""
    auth1 = _make_auth_config("key_1")
    auth2 = _make_auth_config("key_2")
    base = FunctionNode(func=lambda: "ok", name="fn")
    resumable = FunctionNode(
        func=lambda: "ok", name="resumable_fn", rerun_on_resume=True
    )

    from_resumable = build_node(resumable, auth_config=auth1)
    assert isinstance(from_resumable, FunctionNode)
    assert from_resumable is not resumable
    assert from_resumable.auth_config is auth1
    assert from_resumable.rerun_on_resume is True
    assert resumable.auth_config is None

    from_base = build_node(base, auth_config=auth1, rerun_on_resume=True)
    assert isinstance(from_base, FunctionNode)
    assert from_base.auth_config is auth1
    assert from_base.rerun_on_resume is True
    assert base.auth_config is None

    with_confirm = build_node(
        base, require_confirmation=True, auth_config=auth1
    )
    assert isinstance(with_confirm, FunctionNode)
    assert with_confirm.auth_config is auth1
    assert with_confirm.require_confirmation is True
    assert with_confirm.rerun_on_resume is True

    replaced = build_node(from_base, auth_config=auth2)
    assert isinstance(replaced, FunctionNode)
    assert replaced.auth_config is auth2
    assert from_base.auth_config is auth1

    assert build_node(from_base) is from_base

  def test_auth_config_requires_rerun_on_resume_for_function_node(self):
    """build_node rejects FunctionNode auth_config without rerun_on_resume=True."""
    auth = _make_auth_config()
    base = FunctionNode(func=lambda: "ok", name="fn")
    resumable = FunctionNode(
        func=lambda: "ok", name="resumable_fn", rerun_on_resume=True
    )
    authed = FunctionNode(
        func=lambda: "ok",
        name="authed_fn",
        auth_config=auth,
        rerun_on_resume=True,
    )
    confirm_and_authed = FunctionNode(
        func=lambda: "ok",
        name="both_fn",
        auth_config=auth,
        require_confirmation=True,
        rerun_on_resume=True,
    )
    bypassed = authed.model_copy(update={"rerun_on_resume": False})

    for call in (
        lambda: build_node(base, auth_config=auth),
        lambda: build_node(resumable, auth_config=auth, rerun_on_resume=False),
        lambda: build_node(authed, rerun_on_resume=False),
        lambda: build_node(
            confirm_and_authed,
            require_confirmation=False,
            rerun_on_resume=False,
        ),
        lambda: build_node(bypassed),
    ):
      with pytest.raises(
          WorkflowConfigurationError,
          match="auth_config requires rerun_on_resume=True",
      ):
        call()

    confirmed = FunctionNode(
        func=lambda: "ok",
        name="confirmed_fn",
        require_confirmation=True,
        rerun_on_resume=True,
    )
    bypassed_confirm = confirmed.model_copy(update={"rerun_on_resume": False})
    with pytest.raises(
        WorkflowConfigurationError,
        match="require_confirmation requires rerun_on_resume=True",
    ):
      build_node(bypassed_confirm)
    restored_confirm = build_node(bypassed_confirm, rerun_on_resume=True)
    assert isinstance(restored_confirm, FunctionNode)
    assert restored_confirm.rerun_on_resume is True

  def test_auth_config_forwarded_when_unwrapping_node_tool(self):
    """build_node forwards and validates auth_config when unwrapping NodeTool."""
    auth = _make_auth_config()
    base = FunctionNode(func=lambda: "ok", name="fn")
    resumable = FunctionNode(
        func=lambda: "ok", name="resumable_fn", rerun_on_resume=True
    )
    authed = FunctionNode(
        func=lambda: "ok",
        name="authed_fn",
        auth_config=auth,
        rerun_on_resume=True,
    )

    built_resumable = build_node(NodeTool(node=resumable), auth_config=auth)
    assert isinstance(built_resumable, FunctionNode)
    assert built_resumable.auth_config is auth

    built_base = build_node(
        NodeTool(node=base), auth_config=auth, rerun_on_resume=True
    )
    assert isinstance(built_base, FunctionNode)
    assert built_base.auth_config is auth
    assert built_base.rerun_on_resume is True

    with pytest.raises(
        WorkflowConfigurationError,
        match="auth_config requires rerun_on_resume=True",
    ):
      build_node(NodeTool(node=base), auth_config=auth)

    with pytest.raises(
        WorkflowConfigurationError,
        match="auth_config requires rerun_on_resume=True",
    ):
      build_node(NodeTool(node=authed), rerun_on_resume=False)

    class DummyNode(BaseNode):

      async def _run_impl(self, *, ctx, node_input):
        yield node_input

    with pytest.raises(
        WorkflowConfigurationError,
        match="auth_config is only supported on FunctionNode",
    ):
      build_node(
          NodeTool(node=DummyNode(name="inner", input_schema=str)),
          auth_config=auth,
      )

  def test_auth_config_rejected_for_non_function_node_and_base_tool(self):
    """build_node raises when auth_config is passed for unsupported targets."""
    auth = _make_auth_config()

    class DummyNode(BaseNode):

      async def _run_impl(self, *, ctx, node_input):
        yield node_input

    class DummyTool(BaseTool):

      def execute(self, **kwargs):
        return "done"

    for target in (
        DummyNode(name="dummy"),
        LlmAgent(name="agent"),
        START,
        "START",
        _ToolNode(tool=DummyTool(name="dummy", description="dummy")),
    ):
      with pytest.raises(
          WorkflowConfigurationError,
          match="auth_config is only supported on FunctionNode",
      ):
        build_node(target, auth_config=auth)

    for target in (LlmAgent(name="agent"), START, "START"):
      with pytest.raises(
          WorkflowConfigurationError,
          match="auth_config is only supported on FunctionNode",
      ):
        build_node(target, require_confirmation=False, auth_config=auth)

    for confirmation in (True, lambda: True):
      with pytest.raises(
          WorkflowConfigurationError,
          match="require_confirmation is only supported on FunctionNode",
      ):
        build_node("START", require_confirmation=confirmation)
    assert build_node("START", require_confirmation=False) == START

    for tool in (
        DummyTool(name="dummy", description="dummy"),
        FunctionTool(func=lambda x: x),
    ):
      with pytest.raises(
          WorkflowConfigurationError,
          match="auth_config is only supported for FunctionNode or callable",
      ):
        build_node(tool, auth_config=auth)

  def test_tool_node_requires_rerun_on_resume(self):
    """build_node rejects rerun_on_resume=False on _ToolNode and BaseTool."""

    def sample_tool(x: int) -> int:
      return x

    func_tool = FunctionTool(func=sample_tool)
    tool_node = _ToolNode(tool=func_tool)
    tool_node_with_schema = tool_node.model_copy(update={"input_schema": str})
    bypassed = tool_node.model_copy(update={"rerun_on_resume": False})

    for call in (
        lambda: build_node(tool_node, rerun_on_resume=False),
        lambda: build_node(bypassed),
        lambda: build_node(
            NodeTool(node=tool_node_with_schema), rerun_on_resume=False
        ),
        lambda: build_node(func_tool, rerun_on_resume=False),
    ):
      with pytest.raises(
          WorkflowConfigurationError,
          match="Tool nodes require rerun_on_resume=True",
      ):
        call()

    renamed = build_node(tool_node, name="renamed_tool")
    assert isinstance(renamed, _ToolNode)
    assert renamed.name == "renamed_tool"
    assert renamed.rerun_on_resume is True

    restored = build_node(bypassed, rerun_on_resume=True)
    assert isinstance(restored, _ToolNode)
    assert restored.rerun_on_resume is True

    wrapped = build_node(func_tool, rerun_on_resume=True)
    assert isinstance(wrapped, _ToolNode)
    assert wrapped.rerun_on_resume is True

  @pytest.mark.parametrize(
      "kind",
      ["callable", "function_node", "llm_agent", "base_node"],
  )
  def test_build_node_does_not_import_a2a_when_absent(
      self,
      monkeypatch: pytest.MonkeyPatch,
      kind: str,
  ):
    """build_node does not import a2a modules for non-A2A nodes."""

    def sample_func() -> dict[str, bool]:
      return {"ran": True}

    class DummyNode(BaseNode):

      async def _run_impl(self, *, ctx, node_input):
        yield node_input

    if kind == "callable":
      node_like = sample_func
    elif kind == "function_node":
      node_like = FunctionNode(func=sample_func)
    elif kind == "llm_agent":
      node_like = LlmAgent(name="agent", instruction="test")
    else:
      node_like = DummyNode(name="dummy")

    a2a_modules = (
        "google.adk.agents.remote_a2a_agent",
        "google.adk.a2a.agent._remote_a2a_agent",
    )
    probed: list[str] = []

    class _RecordsA2aImports:

      def find_spec(self, fullname, path=None, target=None):
        del path, target
        if (
            fullname in a2a_modules
            or fullname == "a2a"
            or fullname.startswith("a2a.")
        ):
          probed.append(fullname)
          raise ModuleNotFoundError(fullname)
        return None

    for module_name in a2a_modules:
      monkeypatch.delitem(sys.modules, module_name, raising=False)
    monkeypatch.setattr(
        sys, "meta_path", [_RecordsA2aImports(), *sys.meta_path]
    )

    for _ in range(3):
      built = build_node(node_like)

    assert isinstance(built, BaseNode)
    assert not probed

  def test_build_node_detects_remote_a2a_agent_without_compat_module(
      self,
      monkeypatch: pytest.MonkeyPatch,
  ):
    """build_node detects task-mode RemoteA2aAgent via its defining module."""

    class DummyRemoteAgent(RemoteA2aAgent):

      def __init__(self, mode="task"):
        super().__init__(name="dummy", agent_card="dummy_card", mode=mode)
        self.parent_agent = None

    compat_module = "google.adk.agents.remote_a2a_agent"
    probed: list[str] = []

    class _RecordsCompatImport:

      def find_spec(self, fullname, path=None, target=None):
        del path, target
        if fullname == compat_module:
          probed.append(fullname)
          raise ModuleNotFoundError(fullname)
        return None

    monkeypatch.delitem(sys.modules, compat_module, raising=False)
    monkeypatch.setattr(
        sys, "meta_path", [_RecordsCompatImport(), *sys.meta_path]
    )
    agent = DummyRemoteAgent(mode="task")

    with pytest.raises(
        WorkflowConfigurationError,
        match=(
            "RemoteA2aAgent in task mode is not supported as a standalone"
            " workflow node. It is only supported in tool-delegation mode."
        ),
    ):
      build_node(agent)

    assert not probed

  def test_build_node_detects_remote_a2a_agent_loaded_after_earlier_calls(
      self,
      monkeypatch: pytest.MonkeyPatch,
  ):
    """build_node detects RemoteA2aAgent once its module is loaded later."""

    class DummyRemoteAgent(RemoteA2aAgent):

      def __init__(self, mode="task"):
        super().__init__(name="dummy", agent_card="dummy_card", mode=mode)
        self.parent_agent = None

    def sample_func() -> dict[str, bool]:
      return {"ran": True}

    a2a_modules = (
        "google.adk.agents.remote_a2a_agent",
        "google.adk.a2a.agent._remote_a2a_agent",
    )

    class _BlockA2aImports:

      def find_spec(self, fullname, path=None, target=None):
        del path, target
        if (
            fullname in a2a_modules
            or fullname == "a2a"
            or fullname.startswith("a2a.")
        ):
          raise ModuleNotFoundError(fullname)
        return None

    # Earlier calls while a2a is absent must not cache a negative result.
    with monkeypatch.context() as m:
      for module_name in a2a_modules:
        m.delitem(sys.modules, module_name, raising=False)
      m.setattr(sys, "meta_path", [_BlockA2aImports(), *sys.meta_path])
      built_fn = build_node(FunctionNode(func=sample_func))

    assert isinstance(built_fn, FunctionNode)

    # Once RemoteA2aAgent's module is present in sys.modules, task-mode
    # validation applies immediately without clearing any cache.
    agent = DummyRemoteAgent(mode="task")
    with pytest.raises(
        WorkflowConfigurationError,
        match=(
            "RemoteA2aAgent in task mode is not supported as a standalone"
            " workflow node. It is only supported in tool-delegation mode."
        ),
    ):
      build_node(agent)
