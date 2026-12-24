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
import inspect
import logging
import os
import pathlib
from types import GenericAlias
from types import UnionType
from typing import Annotated
from typing import Any
from typing import Callable
from typing import get_args
from typing import get_origin
from typing import get_type_hints
from typing import TYPE_CHECKING
from typing import TypeVar
from typing import Union

from google.genai import types

# Re-exported for backward compatibility: callers import base_tool.BaseModel.
from pydantic import BaseModel  # noqa: F401  # pylint: disable=unused-import
from pydantic import BeforeValidator
from pydantic import ConfigDict
from pydantic import PydanticUserError
from pydantic import TypeAdapter
from pydantic import ValidationError

from ..utils.variant_utils import get_google_llm_variant
from ..utils.variant_utils import GoogleLLMVariant

# Kept for backward compatibility as a public module attribute.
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
  return (
      annotation is Callable
      or annotation is CallableABC
      or get_origin(annotation) is CallableABC
  )


def _resolve_callable(value: Any) -> Any:
  if not isinstance(value, str):
    return value
  from ..agents import config_agent_utils

  return config_agent_utils.resolve_fully_qualified_name(value)


def _make_path_validator(
    path_type: type[pathlib.PurePath], base_dir: str
) -> BeforeValidator:
  """Returns a validator coercing str/PathLike into ``path_type``."""

  def _coerce_path(value: Any) -> Any:
    if not isinstance(value, (str, os.PathLike)):
      return value
    raw = os.fspath(value)
    if not isinstance(raw, str):
      raise ValueError(f"Expected str path, got {type(raw).__name__}.")
    path = path_type(raw)
    if (
        base_dir
        and not path.is_absolute()
        and isinstance(path, type(pathlib.PurePath()))
    ):
      return path_type(base_dir) / path
    return path

  return BeforeValidator(_coerce_path)


def _unwrap_annotated(annotation: Any) -> Any:
  while get_origin(annotation) is Annotated:
    annotation = get_args(annotation)[0]
  return annotation


def _adapt_config_annotation(annotation: Any, base_dir: str) -> Any:
  """Wraps callable and path annotations for config deserialization."""
  if _is_callable_annotation(annotation):
    return Annotated[annotation, BeforeValidator(_resolve_callable)]
  if inspect.isclass(annotation) and issubclass(annotation, pathlib.PurePath):
    if (
        issubclass(annotation, pathlib.Path)
        and not issubclass(type(pathlib.Path()), annotation)
        and not issubclass(annotation, type(pathlib.Path()))
    ):
      raise TypeError(f"Unsupported path type on this OS: {annotation!r}")
    return Annotated[annotation, _make_path_validator(annotation, base_dir)]
  origin, args = get_origin(annotation), get_args(annotation)
  if origin is None or not args:
    return annotation
  if origin is Annotated:
    new_args = (_adapt_config_annotation(args[0], base_dir), *args[1:])
  else:
    if origin in (Union, UnionType) and any(
        _unwrap_annotated(a) is str for a in args
    ):
      new_args = tuple(
          a
          if _is_callable_annotation(_unwrap_annotated(a))
          else _adapt_config_annotation(a, base_dir)
          for a in args
      )
    else:
      new_args = tuple(_adapt_config_annotation(a, base_dir) for a in args)
    if origin is UnionType:
      origin = Union
  if all(new is old for new, old in zip(new_args, args)):
    return annotation
  return origin[new_args[0] if len(new_args) == 1 else new_args]


_INTERNAL_LOC_PREFIXES = (
    "function-before[",
    "function-after[",
    "function-plain[",
    "function-wrap[",
    "lax-or-strict[",
    "json-or-python[",
)


def _format_validation_error(error: ValidationError) -> str:
  parts = []
  for item in error.errors():
    loc = ".".join(
        str(part)
        for part in item["loc"][1:]
        if not (
            isinstance(part, str) and part.startswith(_INTERNAL_LOC_PREFIXES)
        )
    )
    parts.append(f"{loc}: {item['msg']}" if loc else item["msg"])
  return "; ".join(parts)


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

  replay_on_resume: bool = True
  """Whether a resumable LlmAgent may dispatch this tool again after a crash.

  Set False for non-idempotent tools. ADK records an intent before dispatch.
  If no result was saved, recovery reports an unknown outcome instead of
  repeating the attempt. A new model request can still call the tool again.
  Applies to ordinary tools only. Long-running and deferred responses keep
  their own lifecycle. Requires a session service that durably saves events
  (including custom metadata) before returning.
  """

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
      replay_on_resume: bool = True,
      custom_metadata: dict[str, Any] | None = None,
      behavior: types.Behavior | None = None,
      response_scheduling: types.FunctionResponseScheduling | None = None,
  ):
    self.name = name
    self.description = description
    if title is not None:
      self.title = title
    self.is_long_running = is_long_running
    self.replay_on_resume = replay_on_resume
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

  def _get_confirmation_hint(
      self, args: dict[str, Any], tool_context: ToolContext
  ) -> str:
    """Returns the hint shown to the user when confirmation is requested.

    Subclasses can override this to describe what the user is approving (for
    example, the shell command being executed).

    Args:
      args: The raw arguments of the tool call. When invoked by the
        confirmation gate prior to `run_async`, these arguments have not been
        validated yet and may be missing keys or have unexpected types.
        Implementations must not mutate `args`.
      tool_context: The context of the tool call.

    Returns:
      A non-empty hint string for the confirmation prompt. Subclasses should
      fall back to `super()._get_confirmation_hint(args, tool_context)` rather
      than returning an empty string.
    """
    del args, tool_context
    return (
        f"Please approve or reject the tool call {self.name}() by"
        " responding with a FunctionResponse with an expected"
        " ToolConfirmation payload."
    )

  @property
  def _api_variant(self) -> GoogleLLMVariant:
    return get_google_llm_variant()

  @classmethod
  def from_config(
      cls: type[SelfTool], config: ToolArgsConfig, config_abs_path: str
  ) -> SelfTool:
    """Creates a tool instance from a config.

    This default implementation validates config values against constructor type
    hints using Pydantic, forbidding extra fields on stdlib dataclasses and
    plain TypedDicts while honoring each BaseModel's, Pydantic dataclass's, and
    configured TypedDict's own config (stdlib dataclasses and plain TypedDicts
    nested inside one inherit the enclosing type's ``extra`` setting). Fully
    qualified callable names (except in unions that also include ``str``) and
    relative paths (resolved against ``config_abs_path``) are adapted for
    top-level parameters and standard container or union annotations, not fields
    nested inside dataclasses, Pydantic models, or TypedDicts. Subclasses should
    override this method for custom initialization logic.

    Args:
      config: The config for the tool.
      config_abs_path: The absolute path to the config file that contains the
        tool config.

    Returns:
      The tool instance.

    Raises:
      ValueError: If the config contains unknown arguments, invalid values, or
        parameters with unsupported type annotations.
    """
    params = inspect.signature(cls.__init__).parameters
    type_hints = get_type_hints(cls.__init__, include_extras=True)
    config_dict = config.model_dump()
    base_dir = os.path.dirname(config_abs_path) if config_abs_path else ""

    accepted: set[str] = set()
    var_kw: str | None = None
    for name, param in params.items():
      if name == "self":
        continue
      if param.kind in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY):
        accepted.add(name)
      elif param.kind is param.VAR_KEYWORD:
        var_kw = name

    if var_kw is None:
      unknown = sorted(set(config_dict) - accepted)
    else:
      unknown = ["self"] if "self" in config_dict else []
    if unknown:
      raise ValueError(
          f"Unknown arguments for {cls.__name__}: {', '.join(unknown)}."
      )

    kwargs: dict[str, Any] = {}
    for name, value in config_dict.items():
      hint_key = name if name in accepted else var_kw
      if hint_key is None or hint_key not in type_hints:
        raise ValueError(f"Unsupported parsing for argument: {name}.")
      try:
        # Wrapping in list[T] lets TypeAdapter apply extra="forbid" to stdlib
        # dataclasses and plain TypedDicts while honoring BaseModel config.
        adapter: TypeAdapter[Any] = TypeAdapter(
            GenericAlias(
                list,
                (_adapt_config_annotation(type_hints[hint_key], base_dir),),
            ),
            config=ConfigDict(extra="forbid"),
        )
        if not adapter.pydantic_complete and not adapter.rebuild():
          raise ValueError(f"Unsupported parsing for argument: {name}.")
      except (TypeError, NameError, PydanticUserError) as e:
        raise ValueError(f"Unsupported parsing for argument: {name}.") from e
      try:
        kwargs[name] = adapter.validate_python([value])[0]
      except ValidationError as e:
        raise ValueError(
            f"Invalid value for {cls.__name__} argument '{name}':"
            f" {_format_validation_error(e)}"
        ) from e
    return cls(**kwargs)
