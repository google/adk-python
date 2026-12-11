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

from abc import ABC
from collections.abc import Callable as CallableABC
import dataclasses
import inspect
import logging
import os
from pathlib import Path
from pathlib import PurePath
from types import UnionType
from typing import Any
from typing import Callable
from typing import get_args
from typing import get_origin
from typing import get_type_hints
from typing import TYPE_CHECKING
from typing import TypeVar
from typing import Union

from google.genai import types
from pydantic import BaseModel

from ..utils.variant_utils import get_google_llm_variant
from ..utils.variant_utils import GoogleLLMVariant

logger = logging.getLogger("google_adk." + __name__)

if TYPE_CHECKING:
  from ..models.llm_request import LlmRequest
  from .tool_configs import ToolArgsConfig

# Re-exported for backward compatibility: existing code imports ToolContext
# from this module and annotates tool methods with base_tool.ToolContext, which
# ADK resolves at runtime via get_type_hints(), so it must be importable here.
from .tool_context import ToolContext  # pylint: disable=unused-import

SelfTool = TypeVar("SelfTool", bound="BaseTool")


def _is_callable_annotation(annotation: object) -> bool:
  """Returns whether a resolved annotation describes a callable."""
  return annotation is Callable or get_origin(annotation) is CallableABC


def _unwrap_optional(annotation: object) -> object:
  """Returns T for Optional[T] / T | None, otherwise the annotation itself."""
  # Before Python 3.14, `T | None` has origin UnionType rather than Union.
  if get_origin(annotation) in (Union, UnionType):
    args = get_args(annotation)
    if len(args) == 2 and type(None) in args:
      return args[0] if args[1] is type(None) else args[1]
  return annotation


def _build_path(path_type: type, value: Any, base_dir: str) -> Any:
  """Builds a path argument, resolving relative values against the config dir.

  A path written in a config file means "next to that file", the same way a
  sibling agent reference does, so it must not depend on the process cwd.
  """
  path = path_type(os.path.expanduser(str(value)))
  if base_dir and not path.is_absolute():
    path = Path(base_dir) / path
  return path


def _field_suffix(field_name: str) -> str:
  return f" for {field_name}" if field_name else ""


def _require_sequence(value: Any, field_name: str = "") -> None:
  """Rejects a scalar where a list or tuple is declared.

  Iterating a string yields its characters, so ``tuple("ls *")`` is
  ``("l", "s", " ", "*")``: one configured entry silently becomes per-character
  entries, and for a command allowlist that adds ``"*"``, allowing everything.
  """
  if isinstance(value, (str, bytes, bytearray, dict)) or not isinstance(
      value, (list, tuple, set, frozenset)
  ):
    raise ValueError(
        f"Expected a list of values{_field_suffix(field_name)}, got"
        f" {type(value).__name__}: {value!r}."
    )


def _require_mapping(value: Any, dataclass_type: type, field_name: str) -> None:
  """Rejects a scalar where a dataclass is declared.

  Dropping the value instead would leave the dataclass on its defaults, and for
  a policy that means a wider permission set than the config asked for.
  """
  if not isinstance(value, dict):
    raise ValueError(
        f"Expected a mapping{_field_suffix(field_name)} to build"
        f" {dataclass_type.__name__}, got {type(value).__name__}: {value!r}."
    )


def _coerce_config_value(
    annotation: object, value: Any, base_dir: str = "", field_name: str = ""
) -> Any:
  """Coerces a config value to the declared type of a dataclass field."""
  if value is None:
    return None
  annotation = _unwrap_optional(annotation)
  origin = get_origin(annotation)

  if origin is tuple:
    _require_sequence(value, field_name)
    args = get_args(annotation)
    if len(args) == 2 and args[1] is Ellipsis:
      return tuple(
          _coerce_config_value(args[0], item, base_dir, field_name)
          for item in value
      )
    return tuple(
        _coerce_config_value(arg, item, base_dir, field_name)
        for arg, item in zip(args, value)
    )
  if origin is list:
    _require_sequence(value, field_name)
    args = get_args(annotation)
    item_type = args[0] if args else Any
    return [
        _coerce_config_value(item_type, item, base_dir, field_name)
        for item in value
    ]
  if origin is dict:
    return dict(value)

  if inspect.isclass(annotation):
    if issubclass(annotation, PurePath):
      return _build_path(annotation, value, base_dir)
    if issubclass(annotation, BaseModel):
      return annotation.model_validate(value)
    if dataclasses.is_dataclass(annotation):
      return _build_dataclass(annotation, value, base_dir, field_name)
    if annotation in (list, set, tuple, dict) and not isinstance(value, dict):
      if annotation in (list, set, tuple):
        _require_sequence(value, field_name)
      return annotation(value)
  return value


def _build_dataclass(
    dataclass_type: type,
    values: dict[str, Any],
    base_dir: str = "",
    field_name: str = "",
) -> Any:
  """Builds a plain dataclass from a config dict, coercing declared fields.

  Unknown keys and non-mapping values raise instead of being dropped: silently
  ignoring a misspelled field would leave the dataclass on its default value,
  and for a policy that means falling back to a wider permission set than the
  config asked for.
  """
  _require_mapping(values, dataclass_type, field_name)
  field_types = get_type_hints(dataclass_type)
  fields = dataclasses.fields(dataclass_type)
  known = {field.name for field in fields}
  unknown = sorted(set(values) - known)
  if unknown:
    raise ValueError(
        f'Unknown field(s) {", ".join(unknown)} for'
        f" {dataclass_type.__name__}. Known fields:"
        f' {", ".join(sorted(known))}.'
    )
  kwargs = {
      field.name: _coerce_config_value(
          field_types.get(field.name),
          values[field.name],
          base_dir,
          field.name,
      )
      for field in fields
      if field.name in values
  }
  return dataclass_type(**kwargs)


class BaseTool(ABC):
  """The base class for all tools."""

  name: str
  """The name of the tool."""
  description: str
  """The description of the tool."""
  title: str | None = None
  """Optional human-readable display title; consumers fall back to ``name``
  when unset."""

  is_long_running: bool = False
  """Whether the tool is a long running operation, which typically returns a
  resource id first and finishes the operation later."""

  _defers_response: bool = False
  """⚠️ Internal — do not set this from external code.

  When True, the auto FunctionResponse build is skipped whenever
  ``run_async`` returns a falsy value (typically ``None``).  In that
  case, some other orchestrator (e.g., the LlmAgent wrapper for task
  delegation, or an external system for webhook-style callbacks)
  produces the matching FR later in the conversation.

  When ``run_async`` returns a non-falsy value, the FR is built
  normally — same as for any regular tool.

  Compare with ``is_long_running``, which has the same skip-on-empty
  semantics but additionally marks the call as long-running on the
  emitted event (``event.long_running_tool_ids``), affecting A2A
  conversion, plugin logging, and interrupt tracking.

  Currently set only by ADK-internal tools (e.g. ``_TaskAgentTool``).
  Not part of the public API and may change without notice.
  """

  custom_metadata: dict[str, Any] | None = None
  """The custom metadata of the BaseTool.

  An optional key-value pair for storing and retrieving tool-specific metadata,
  such as tool manifests, etc.

  NOTE: the entire dict must be JSON serializable.
  """

  behavior: types.Behavior | None = None
  """Controls whether the model waits for the tool's response (Live API only).

  Sent on the tool's function declaration. In live mode, ADK runs every
  function call in a background task regardless of this setting.

  - ``NON_BLOCKING``: the model continues the conversation while the tool
    runs.
  - ``BLOCKING``: the model waits for the tool response before continuing,
    unless the user interrupts.
  - ``None``: declared ``NON_BLOCKING`` if ``response_scheduling`` is set;
    otherwise left unset, so the model backend's default applies.
  """

  response_scheduling: types.FunctionResponseScheduling | None = None
  """Controls when the model reacts to the tool's response (Live API only).

  Applied to the emitted ``FunctionResponse`` for asynchronous function calling:
    - ``SILENT``: feeds the response back without triggering a model turn.
    - ``WHEN_IDLE``: defers the reaction until the model is idle.
    - ``INTERRUPT``: reacts immediately.

  This is the tool-wide default. A streaming tool can choose a different mode
  for one chunk by yielding a ``types.FunctionResponse`` carrying that chunk's
  payload in ``response`` and the mode in ``scheduling``; anything it yields
  plainly falls back to this setting.

  Ignored by models that don't support asynchronous function calling. ``None``
  preserves the default behavior.
  """

  def __init__(
      self,
      *,
      name: str,
      description: str,
      title: str | None = None,
      is_long_running: bool = False,
      custom_metadata: dict[str, Any] | None = None,
      behavior: types.Behavior | None = None,
      response_scheduling: types.FunctionResponseScheduling | None = None,
  ):
    self.name = name
    self.description = description
    if title is not None:
      self.title = title
    self.is_long_running = is_long_running
    self._defers_response = False
    self.custom_metadata = custom_metadata
    self.behavior = behavior
    self.response_scheduling = response_scheduling

  def _get_declaration(self) -> types.FunctionDeclaration | None:
    """Gets the OpenAPI specification of this tool in the form of a FunctionDeclaration.

    NOTE:
      - Required if subclass uses the default implementation of
        `process_llm_request` to add function declaration to LLM request.
      - Otherwise, can be skipped, e.g. for a built-in GoogleSearch tool for
        Gemini.

    Returns:
      The FunctionDeclaration of this tool, or None if it doesn't need to be
      added to LlmRequest.config.
    """
    return None

  async def run_async(
      self, *, args: dict[str, Any], tool_context: ToolContext
  ) -> Any:
    """Runs the tool with the given arguments and context.

    NOTE:
      - Required if this tool needs to run at the client side.
      - Otherwise, can be skipped, e.g. for a built-in GoogleSearch tool for
        Gemini.

    Args:
      args: The LLM-filled arguments.
      tool_context: The context of the tool.

    Returns:
      The result of running the tool.
    """
    raise NotImplementedError(f"{type(self)} is not implemented")

  async def process_llm_request(
      self, *, tool_context: ToolContext, llm_request: LlmRequest
  ) -> None:
    """Processes the outgoing LLM request for this tool.

    Use cases:
    - Most common use case is adding this tool to the LLM request.
    - Some tools may just preprocess the LLM request before it's sent out.

    Args:
      tool_context: The context of the tool.
      llm_request: The outgoing LLM request, mutable this method.
    """
    # Use the consolidated logic in LlmRequest.append_tools
    llm_request.append_tools([self])

  async def check_require_confirmation(
      self, args: dict[str, Any], tool_context: ToolContext
  ) -> bool:
    """Returns whether the tool requires confirmation for the given args."""
    return False

  @property
  def _api_variant(self) -> GoogleLLMVariant:
    return get_google_llm_variant()

  @classmethod
  def from_config(
      cls: type[SelfTool], config: ToolArgsConfig, config_abs_path: str
  ) -> SelfTool:
    """Creates a tool instance from a config.

    This default implementation uses inspect to automatically map config values
    to constructor arguments based on their type hints. Subclasses should
    override this method for custom initialization logic.

    Args:
      config: The config for the tool.
      config_abs_path: The absolute path to the config file that contains the
        tool config. Relative path arguments in the config are resolved
        against its directory.

    Returns:
      The tool instance.
    """
    from ..agents import config_agent_utils

    # Get the constructor signature and resolve type hints
    sig = inspect.signature(cls.__init__)
    type_hints = get_type_hints(cls.__init__)
    config_dict = config.model_dump()
    kwargs = {}
    # Relative paths in the config are relative to the config file itself.
    config_dir = os.path.dirname(config_abs_path) if config_abs_path else ""

    # Iterate through constructor parameters (skip "self")
    for param_name, _ in sig.parameters.items():
      if param_name == "self":
        continue
      param_type = type_hints.get(param_name)

      if param_name in config_dict:
        value = config_dict[param_name]

        # Get the actual type T of the parameter if it's Optional[T].
        param_type = _unwrap_optional(param_type)

        if param_type in (int, str, bool, float):
          kwargs[param_name] = value
        elif (
            inspect.isclass(param_type)
            and issubclass(param_type, BaseModel)
            and value is not None
        ):
          kwargs[param_name] = param_type.model_validate(value)
        elif inspect.isclass(param_type) and issubclass(param_type, PurePath):
          kwargs[param_name] = _build_path(param_type, value, config_dir)
        elif inspect.isclass(param_type) and dataclasses.is_dataclass(
            param_type
        ):
          if value is not None:
            kwargs[param_name] = _build_dataclass(
                param_type, value, config_dir, param_name
            )
        elif _is_callable_annotation(param_type):
          kwargs[param_name] = config_agent_utils.resolve_fully_qualified_name(
              value
          )
        elif param_type in (list, set, dict):
          if param_type in (list, set):
            _require_sequence(value, param_name)
          kwargs[param_name] = param_type(value)
        elif get_origin(param_type) is list:
          _require_sequence(value, param_name)
          list_args = get_args(param_type)
          if inspect.isclass(list_args[0]) and issubclass(
              list_args[0], BaseModel
          ):
            kwargs[param_name] = [
                list_args[0].model_validate(item) for item in value
            ]
          elif list_args[0] in (int, str, bool, float):
            kwargs[param_name] = value
          elif _is_callable_annotation(list_args[0]):
            kwargs[param_name] = [
                config_agent_utils.resolve_fully_qualified_name(item)
                for item in value
            ]
          else:
            logger.warning(
                "Unsupported parsing for list argument: %s.", param_name
            )
        else:
          logger.warning("Unsupported parsing for argument: %s.", param_name)
    return cls(**kwargs)
