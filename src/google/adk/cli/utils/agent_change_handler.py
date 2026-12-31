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
"""File system event handler for agent changes to trigger hot reload for agents."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import cast
from typing import Protocol
from typing import runtime_checkable
from typing import TYPE_CHECKING
import warnings

from watchdog.events import FileSystemEventHandler

from .agent_loader import is_single_agent_directory
from .shared_value import SharedValue

if TYPE_CHECKING:
  from watchdog.events import DirCreatedEvent
  from watchdog.events import DirDeletedEvent
  from watchdog.events import DirModifiedEvent
  from watchdog.events import DirMovedEvent
  from watchdog.events import FileCreatedEvent
  from watchdog.events import FileDeletedEvent
  from watchdog.events import FileModifiedEvent
  from watchdog.events import FileMovedEvent

  from .base_agent_loader import BaseAgentLoader

logger = logging.getLogger("google_adk." + __name__)

_AGENT_FILE_NAMES = frozenset({"agent.py", "root_agent.yaml"})


@runtime_checkable
class _CachingAgentLoader(Protocol):

  def remove_agent_from_cache(self, agent_name: str) -> None:
    ...


class AgentChangeEventHandler(FileSystemEventHandler):

  def __init__(
      self,
      agent_loader: BaseAgentLoader,
      runners_to_clean: set[str],
      current_app_name_ref: SharedValue[str] | None = None,
      agents_dir: str | None = None,
  ):
    if isinstance(current_app_name_ref, (str, Path)):
      agents_dir = str(current_app_name_ref)
      current_app_name_ref = None
    elif isinstance(agents_dir, SharedValue):
      current_app_name_ref = agents_dir
      agents_dir = None
    self.agent_loader = agent_loader
    self.runners_to_clean = runners_to_clean
    self.agents_dir = Path(agents_dir).resolve() if agents_dir else None
    self.current_app_name_ref = current_app_name_ref
    if current_app_name_ref is not None:
      warnings.warn(
          "current_app_name_ref is deprecated and will be removed in a future"
          " release. Use agents_dir instead.",
          DeprecationWarning,
          stacklevel=2,
      )

  def on_modified(self, event: DirModifiedEvent | FileModifiedEvent) -> None:
    # The observer watches a str path, so watchdog reports str paths.
    self._handle_change(cast(str, event.src_path))

  def on_created(self, event: DirCreatedEvent | FileCreatedEvent) -> None:
    self._handle_change(cast(str, event.src_path))

  def on_deleted(self, event: DirDeletedEvent | FileDeletedEvent) -> None:
    self._handle_change(cast(str, event.src_path))

  def on_moved(self, event: DirMovedEvent | FileMovedEvent) -> None:
    # Editors that save atomically write a temporary file and rename it over the
    # original, so the agent file is only ever named as the destination.
    self._handle_change(cast(str, event.src_path))
    self._handle_change(cast(str, event.dest_path))

  def _handle_change(self, path: str) -> None:
    if not path.endswith((".py", ".yaml", ".yml")):
      return
    logger.info("Change detected in agents directory: %s", path)
    if self.agents_dir is None:
      if self.current_app_name_ref is not None:
        self._remove_agent_from_cache(self.current_app_name_ref.value)
        self.runners_to_clean.add(self.current_app_name_ref.value)
      return

    file_path = Path(path).resolve()
    try:
      rel_path = file_path.relative_to(self.agents_dir)
    except ValueError:
      return

    agent_names: list[str] = []
    if not rel_path.parent.parts:
      agent_names.append(rel_path.stem)
    else:
      # Once its agent file is deleted or renamed, a folder no longer looks like
      # an agent, but the agent loaded from it is still cached.
      agent_file_dir = (
          file_path.parent if file_path.name in _AGENT_FILE_NAMES else None
      )
      curr = file_path.parent
      while curr != self.agents_dir and curr != curr.parent:
        if curr == agent_file_dir or is_single_agent_directory(curr):
          agent_names.append(".".join(curr.relative_to(self.agents_dir).parts))
        curr = curr.parent

      top_level_name = rel_path.parts[0]
      top_level_dir = self.agents_dir / top_level_name
      if (top_level_dir / "__init__.py").is_file() or agent_names:
        if top_level_name not in agent_names:
          agent_names.append(top_level_name)

    for agent_name in agent_names:
      self._remove_agent_from_cache(agent_name)
      self.runners_to_clean.add(agent_name)

  def _remove_agent_from_cache(self, agent_name: str) -> None:
    # Loaders that keep no cache are reloaded through runners_to_clean alone.
    if isinstance(self.agent_loader, _CachingAgentLoader):
      self.agent_loader.remove_agent_from_cache(agent_name)
