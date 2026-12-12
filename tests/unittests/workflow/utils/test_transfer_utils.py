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

"""Tests for agent transfer utilities."""

from __future__ import annotations

from unittest.mock import MagicMock

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.context import Context
from google.adk.agents.llm_agent import LlmAgent
from google.adk.workflow._errors import WorkflowDataError
from google.adk.workflow.utils._transfer_utils import resolve_and_derive_transfer_context
import pytest


def test_resolve_and_derive_transfer_context_raises_value_error_on_self_transfer():
  """resolve_and_derive_transfer_context raises ValueError when target is the current agent."""
  # Arrange
  current = LlmAgent(name='current')
  root = LlmAgent(name='root', sub_agents=[current])

  # Act & Assert
  with pytest.raises(ValueError, match='cannot transfer to itself'):
    resolve_and_derive_transfer_context(
        'current', current, root, MagicMock(), None
    )


def test_resolve_and_derive_transfer_context_returns_child_context():
  """resolve_and_derive_transfer_context returns current context as parent context for CHILD transfers."""
  # Arrange
  target = LlmAgent(name='target')
  current = LlmAgent(name='current', sub_agents=[target])
  root = LlmAgent(name='root', sub_agents=[current])

  curr_ctx = MagicMock()

  # Act
  resolved_agent, parent_ctx = resolve_and_derive_transfer_context(
      'target', current, root, curr_ctx, None
  )

  # Assert
  assert resolved_agent is target
  assert parent_ctx is curr_ctx


def test_resolve_and_derive_transfer_context_returns_sibling_context():
  """resolve_and_derive_transfer_context returns parent context for SIBLING transfers."""
  # Arrange
  current = LlmAgent(name='current')
  target = LlmAgent(name='target')
  root = LlmAgent(name='root', sub_agents=[current, target])

  parent_ctx = MagicMock()

  # Act
  resolved_agent, derived_ctx = resolve_and_derive_transfer_context(
      'target', current, root, MagicMock(), parent_ctx
  )

  # Assert
  assert resolved_agent is target
  assert derived_ctx is parent_ctx


def test_resolve_and_derive_transfer_context_climbs_parent_context():
  """resolve_and_derive_transfer_context climbs context chain to find the target parent's parent context."""
  # Arrange
  root_ctx = MagicMock()
  root_ctx.node = MagicMock()
  root_ctx.node.name = 'root'
  root_ctx.parent_ctx = MagicMock()
  root_ctx.parent_ctx.node = None
  root_ctx.parent_ctx.parent_ctx = None

  child_ctx = MagicMock()
  child_ctx.node = MagicMock()
  child_ctx.node.name = 'child'
  child_ctx.parent_ctx = root_ctx

  # Target is 'root', current is 'child'
  child = LlmAgent(name='child')
  root = LlmAgent(name='root', sub_agents=[child])
  child.parent_agent = root

  # Act
  resolved_agent, derived_ctx = resolve_and_derive_transfer_context(
      'root', child, root, child_ctx, None
  )

  # Assert
  assert resolved_agent is root
  assert derived_ctx is root_ctx.parent_ctx


def test_resolve_and_derive_transfer_context_returns_root_context_when_parent_bypassed():
  """resolve_and_derive_transfer_context returns root context for PARENT transfers when parent was bypassed."""
  # Arrange
  root_ctx = MagicMock()
  root_ctx.node = None
  root_ctx.parent_ctx = None

  child_ctx = MagicMock()
  child_ctx.node = MagicMock()
  child_ctx.node.name = 'child'
  child_ctx.parent_ctx = root_ctx

  # Target is 'root', current is 'child'
  child = LlmAgent(name='child')
  root = LlmAgent(name='root', sub_agents=[child])
  child.parent_agent = root

  # Act
  resolved_agent, derived_ctx = resolve_and_derive_transfer_context(
      'root', child, root, child_ctx, None
  )

  # Assert
  assert resolved_agent is root
  assert derived_ctx is root_ctx


def test_resolve_and_derive_transfer_context_returns_none_when_agent_not_found():
  """resolve_and_derive_transfer_context returns (None, None) when target agent is not found."""
  # Arrange
  current = LlmAgent(name='current')
  root = LlmAgent(name='root', sub_agents=[current])

  # Act
  resolved_agent, derived_ctx = resolve_and_derive_transfer_context(
      'target', current, root, MagicMock(), None
  )

  # Assert
  assert resolved_agent is None
  assert derived_ctx is None


def test_resolve_and_derive_transfer_context_returns_target_and_none_when_no_relationship():
  """resolve_and_derive_transfer_context returns (target_agent, None) for unrelated transfers."""
  # Arrange
  current = LlmAgent(name='current')
  target = LlmAgent(name='target')
  root1 = LlmAgent(name='root1', sub_agents=[current])
  root2 = LlmAgent(name='root2', sub_agents=[target])

  # Act
  resolved_agent, derived_ctx = resolve_and_derive_transfer_context(
      'target', current, root2, MagicMock(), None
  )

  # Assert
  assert resolved_agent is target
  assert derived_ctx is None


def test_resolve_and_derive_transfer_context_works_with_cloned_agents():
  """resolve_and_derive_transfer_context resolves a cloned agent's own child."""
  # Arrange
  target = LlmAgent(name='target')
  current = LlmAgent(name='current', sub_agents=[target])
  root = LlmAgent(name='root', sub_agents=[current])

  cloned_current = current.clone()
  assert cloned_current is not current
  assert cloned_current.name == current.name

  curr_ctx = MagicMock()

  # Act
  resolved_agent, derived_ctx = resolve_and_derive_transfer_context(
      'target', cloned_current, root, curr_ctx, None
  )

  # Assert
  assert resolved_agent is cloned_current.sub_agents[0]
  assert resolved_agent.name == 'target'
  assert derived_ctx is curr_ctx


def test_resolve_and_derive_transfer_context_prefers_own_child_over_namesake():
  """resolve_and_derive_transfer_context ignores a same-named agent elsewhere."""
  # Arrange
  undeclared = LlmAgent(name='shared_name')
  other_branch = LlmAgent(name='other_branch', sub_agents=[undeclared])
  declared = LlmAgent(name='shared_name')
  current = LlmAgent(name='current', sub_agents=[declared])
  root = LlmAgent(name='root', sub_agents=[other_branch, current])

  curr_ctx = MagicMock()

  # Act
  resolved_agent, derived_ctx = resolve_and_derive_transfer_context(
      'shared_name', current, root, curr_ctx, None
  )

  # Assert
  assert resolved_agent is declared
  assert derived_ctx is curr_ctx


def test_resolve_and_derive_transfer_context_prefers_parent_over_namesake_peer():
  """A peer named after the parent does not shadow a parent transfer."""
  # Arrange
  root_ctx = MagicMock()
  root_ctx.node = None
  root_ctx.parent_ctx = None

  curr_ctx = MagicMock()
  curr_ctx.node = MagicMock()
  curr_ctx.node.name = 'current'
  curr_ctx.parent_ctx = root_ctx

  current = LlmAgent(name='current', disallow_transfer_to_peers=True)
  namesake_peer = LlmAgent(name='shared_name')
  parent = LlmAgent(name='shared_name', sub_agents=[current, namesake_peer])
  root = LlmAgent(name='root', sub_agents=[parent])

  # Act
  resolved_agent, derived_ctx = resolve_and_derive_transfer_context(
      'shared_name', current, root, curr_ctx, None
  )

  # Assert
  assert resolved_agent is parent
  assert derived_ctx is root_ctx


def test_resolve_and_derive_transfer_context_rejects_namesake_parent_child():
  """A child of a same-named agent elsewhere is not routable as a child."""
  # Arrange
  undeclared = LlmAgent(name='target')
  namesake = LlmAgent(name='current', sub_agents=[undeclared])
  other_branch = LlmAgent(name='other_branch', sub_agents=[namesake])
  current = LlmAgent(name='current')
  own_branch = LlmAgent(name='own_branch', sub_agents=[current])
  root = LlmAgent(name='root', sub_agents=[other_branch, own_branch])

  # Act
  resolved_agent, derived_ctx = resolve_and_derive_transfer_context(
      'target', current, root, MagicMock(), None
  )

  # Assert
  assert resolved_agent is undeclared
  assert derived_ctx is None


@pytest.mark.parametrize('mode', ['task', 'single_turn'])
def test_resolve_and_derive_transfer_context_rejects_delegated_task_child(
    mode: str,
) -> None:
  """A sub-agent in a delegated task mode cannot be targeted via transfer."""
  target = LlmAgent(name='target', mode=mode)
  current = LlmAgent(name='current', sub_agents=[target])
  root = LlmAgent(name='root', sub_agents=[current])

  with pytest.raises(WorkflowDataError, match=f"mode '{mode}'"):
    resolve_and_derive_transfer_context(
        'target', current, root, MagicMock(spec=Context), None
    )


@pytest.mark.parametrize('mode', ['task', 'single_turn'])
def test_resolve_and_derive_transfer_context_rejects_delegated_task_peer(
    mode: str,
) -> None:
  """A peer in a delegated task mode cannot be targeted via transfer."""
  current = LlmAgent(name='current')
  target = LlmAgent(name='target', mode=mode)
  root = LlmAgent(name='root', sub_agents=[current, target])

  with pytest.raises(WorkflowDataError, match=f"mode '{mode}'"):
    resolve_and_derive_transfer_context(
        'target',
        current,
        root,
        MagicMock(spec=Context),
        MagicMock(spec=Context),
    )


def test_resolve_and_derive_transfer_context_rejects_non_llm_parent() -> None:
  """Transferring to a parent without transfer support is rejected."""
  current = LlmAgent(name='current')
  parent = BaseAgent(name='parent', sub_agents=[current])
  root = LlmAgent(name='root', sub_agents=[parent])
  curr_ctx = MagicMock(spec=Context)
  curr_ctx.node = None
  curr_ctx.parent_ctx = None

  with pytest.raises(
      WorkflowDataError,
      match="Cannot transfer from 'current' to parent agent 'parent'",
  ):
    resolve_and_derive_transfer_context('parent', current, root, curr_ctx, None)


def test_resolve_and_derive_transfer_context_rejects_peer_under_non_llm_parent() -> (
    None
):
  """Transferring to a peer under a parent without transfer support is rejected."""
  current = LlmAgent(name='current')
  peer = LlmAgent(name='peer')
  parent = BaseAgent(name='parent', sub_agents=[current, peer])
  root = LlmAgent(name='root', sub_agents=[parent])

  with pytest.raises(
      WorkflowDataError,
      match="Cannot transfer from 'current' to peer agent 'peer'",
  ):
    resolve_and_derive_transfer_context(
        'peer',
        current,
        root,
        MagicMock(spec=Context),
        MagicMock(spec=Context),
    )


def test_resolve_and_derive_transfer_context_allows_non_llm_child_and_peer() -> (
    None
):
  """Non-LLM sub-agents and peers under an LlmAgent parent remain routable."""
  custom_child = BaseAgent(name='custom_child')
  custom_peer = BaseAgent(name='custom_peer')
  current = LlmAgent(name='current', sub_agents=[custom_child])
  root = LlmAgent(name='root', sub_agents=[current, custom_peer])
  curr_ctx = MagicMock(spec=Context)
  parent_ctx = MagicMock(spec=Context)

  child_agent, child_parent_ctx = resolve_and_derive_transfer_context(
      'custom_child', current, root, curr_ctx, parent_ctx
  )
  peer_agent, peer_parent_ctx = resolve_and_derive_transfer_context(
      'custom_peer', current, root, curr_ctx, parent_ctx
  )

  assert child_agent is custom_child
  assert child_parent_ctx is curr_ctx
  assert peer_agent is custom_peer
  assert peer_parent_ctx is parent_ctx


def test_resolve_and_derive_transfer_context_allows_child_under_non_llm_parent() -> (
    None
):
  """An agent under a non-LLM parent can still transfer to its own chat child."""
  child = LlmAgent(name='child')
  current = LlmAgent(name='current', sub_agents=[child])
  parent = BaseAgent(name='parent', sub_agents=[current])
  curr_ctx = MagicMock(spec=Context)

  resolved_agent, derived_ctx = resolve_and_derive_transfer_context(
      'child', current, parent, curr_ctx, MagicMock(spec=Context)
  )

  assert resolved_agent is child
  assert derived_ctx is curr_ctx


def test_resolve_and_derive_transfer_context_allows_transfer_back_to_task_parent() -> (
    None
):
  """A chat sub-agent can still transfer back to a task-mode LlmAgent parent."""
  root_ctx = MagicMock(spec=Context)
  root_ctx.node = None
  root_ctx.parent_ctx = None

  child = LlmAgent(name='child')
  parent = LlmAgent(name='parent', mode='task', sub_agents=[child])
  root = LlmAgent(name='root', sub_agents=[parent])

  child_ctx = MagicMock(spec=Context)
  child_ctx.node = child
  child_ctx.parent_ctx = root_ctx

  resolved_agent, derived_ctx = resolve_and_derive_transfer_context(
      'parent', child, root, child_ctx, None
  )

  assert resolved_agent is parent
  assert derived_ctx is root_ctx


def test_resolve_and_derive_transfer_context_delegated_child_does_not_shadow_parent() -> (
    None
):
  """A delegated-task child sharing the parent's name does not block parent transfer."""
  root_ctx = MagicMock(spec=Context)
  root_ctx.node = None
  root_ctx.parent_ctx = None

  delegated_child = LlmAgent(name='shared', mode='task')
  current = LlmAgent(name='current', sub_agents=[delegated_child])
  parent = LlmAgent(name='shared', sub_agents=[current])

  curr_ctx = MagicMock(spec=Context)
  curr_ctx.node = current
  curr_ctx.parent_ctx = root_ctx

  resolved_agent, derived_ctx = resolve_and_derive_transfer_context(
      'shared', current, parent, curr_ctx, None
  )

  assert resolved_agent is parent
  assert derived_ctx is root_ctx


def test_resolve_and_derive_transfer_context_delegated_child_does_not_shadow_peer() -> (
    None
):
  """A delegated-task child sharing a peer's name does not block peer transfer."""
  delegated_child = LlmAgent(name='shared', mode='task')
  current = LlmAgent(name='current', sub_agents=[delegated_child])
  peer = LlmAgent(name='shared')
  root = LlmAgent(name='root', sub_agents=[current, peer])
  parent_ctx = MagicMock(spec=Context)

  resolved_agent, derived_ctx = resolve_and_derive_transfer_context(
      'shared', current, root, MagicMock(spec=Context), parent_ctx
  )

  assert resolved_agent is peer
  assert derived_ctx is parent_ctx
