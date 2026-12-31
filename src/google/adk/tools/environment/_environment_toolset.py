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

"""Environment toolset that provides tools to interact with an environment."""

from __future__ import annotations

from collections.abc import Mapping
import logging
from typing import Any
from typing import cast
from typing import TYPE_CHECKING

from typing_extensions import override

from ..base_toolset import BaseToolset
from ._constants import ENVIRONMENT_INSTRUCTION
from ._constants import ENVIRONMENT_WORKING_DIR_INSTRUCTION
from ._edit_file_tool import EditFileTool
from ._execute_tool import ExecuteTool
from ._read_file_tool import ReadFileTool
from ._utils import close_if_initialized
from ._utils import working_dir_or_none
from ._write_file_tool import WriteFileTool

if TYPE_CHECKING:
  from ...agents.readonly_context import ReadonlyContext
  from ...environment._base_environment import BaseEnvironment
  from ...models.llm_request import LlmRequest
  from ..base_tool import BaseTool
  from ..tool_context import ToolContext

logger = logging.getLogger('google_adk.' + __name__)


class EnvironmentToolset(BaseToolset):
  """Toolset providing tools to interact with an environment.

  Tools provided:
    - **Execute** -- run shell commands
    - **ReadFile** -- read file contents
    - **EditFile** -- surgical text replacement
    - **WriteFile**q -- create/overwrite files

  The toolset injects an environment-level system instruction on each
  LLM call that establishes environment identity and tool selection
  rules.

  The environment is initialized on the first tool call that uses it, with
  that call's context, so ``initialize`` can write to session state.
  """

  def __init__(
      self,
      *,
      environment: BaseEnvironment,
      max_output_chars: int | None = None,
      **kwargs: Any,
  ):
    """Create an environment toolset.

    Args:
      environment: The environment used to execute commands and perform file
        I/O.
      max_output_chars: Maximum character limit for stdout/stderr/file
        truncation.
      **kwargs: Forwarded to ``BaseToolset.__init__``.
    """
    super().__init__(**kwargs)
    self._environment = environment
    self._max_output_chars = max_output_chars

  def __getstate__(self) -> dict[str, Any]:
    # object.__getstate__() returns the instance __dict__; keep super() so a
    # future BaseToolset.__getstate__ still runs.
    state = dict(cast(Mapping[str, Any], super().__getstate__()))
    # Cached prefixed tools wrap local functions, which cannot be pickled.
    state['_cached_prefixed_tools'] = None
    state['_cached_invocation_id'] = None
    return state

  def __setstate__(self, state: dict[str, Any]) -> None:
    super_setstate = getattr(super(), '__setstate__', None)
    if super_setstate is not None:
      super_setstate(state)
    else:
      self.__dict__.update(state)
    # What `initialize` set up, such as a temporary working directory, may not
    # exist in the process that unpickles the environment, so make the first
    # tool call initialize it again.
    if self._environment.is_initialized:
      try:
        self._environment.is_initialized = False
      except AttributeError:
        # `is_initialized` is a read-only property the environment manages.
        pass

  @override
  async def get_tools(
      self,
      readonly_context: ReadonlyContext | None = None,
  ) -> list[BaseTool]:
    return [
        ExecuteTool(self._environment, max_output_chars=self._max_output_chars),
        ReadFileTool(
            self._environment, max_output_chars=self._max_output_chars
        ),
        EditFileTool(self._environment),
        WriteFileTool(self._environment),
    ]

  @override
  async def process_llm_request(
      self, *, tool_context: ToolContext, llm_request: LlmRequest
  ) -> None:
    """Inject environment-level system instruction.

    Does not initialize the environment. While the environment has no
    working directory, the instruction leaves it out.
    """
    instruction = ENVIRONMENT_INSTRUCTION
    # TODO: Read the working directory through a method that takes `ctx`, so
    # a session-scoped environment can answer from `ctx.state`.
    working_dir = working_dir_or_none(self._environment)
    if working_dir is not None:
      # Render with forward slashes rather than with `str()`, whose output
      # follows the host's path flavour. The directory belongs to the
      # environment, and a remote environment is a Linux sandbox whose shell
      # runs the commands the instruction describes (`&&`, `cat`, ...), so on a
      # Windows host `str(WindowsPath('/home/user'))` would tell the model the
      # directory is `\home\user` while the sandbox runs at `/home/user`.
      instruction = (
          ENVIRONMENT_WORKING_DIR_INSTRUCTION.format(
              working_dir=working_dir.as_posix()
          )
          + '\n'
          + instruction
      )
    llm_request.append_instructions([instruction])

  @override
  async def close(self) -> None:
    await close_if_initialized(self._environment)
    self._cached_prefixed_tools = None
    self._cached_invocation_id = None
    await super().close()
