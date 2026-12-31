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

import dataclasses
from enum import Enum
import functools
import inspect
import logging
import re
from types import TracebackType
from typing import Any
from typing import Callable
from typing import cast
from typing import Iterable
from typing import TYPE_CHECKING

from google.genai import types
import pydantic
from typing_extensions import override

from . import _function_tool_declarations
from ..features import FeatureName
from ..features import is_feature_enabled
from ..utils import _schema_utils
from ..utils._callable_utils import CallableSpec
from ..utils._callable_utils import unwrap_callable
from ..utils._callable_utils import unwrap_signature_chain
# Re-exported for callers importing from `function_tool`.
from ..utils._sync_runner import _use_sync_callable_context
from ..utils._sync_runner import invoke_callable as _invoke_callable
from ..utils._sync_runner import use_sync_callable_runner as _use_sync_callable_runner  # noqa: F401
from ..utils.variant_utils import GoogleLLMVariant
from ._automatic_function_calling_util import build_function_declaration
from .base_tool import BaseTool
from .tool_context import ToolContext

if TYPE_CHECKING:
  from ..workflow._function_node import FunctionNode

logger = logging.getLogger("google_adk." + __name__)


def _enum_members_to_values(args: dict[str, Any]) -> dict[str, Any]:
  """Returns args with each Enum member, alone or in a list, as its value."""

  def to_value(value: Any) -> Any:
    return value.value if isinstance(value, Enum) else value

  return {
      name: (
          [to_value(item) for item in value]
          if isinstance(value, list)
          else to_value(value)
      )
      for name, value in args.items()
  }


def _dataclass_instances_to_raw(
    args: dict[str, Any], raw_args: dict[str, Any]
) -> dict[str, Any]:
  """Returns args with each dataclass, alone or in a list, as it was sent."""

  def is_instance(value: Any) -> bool:
    return dataclasses.is_dataclass(value) and not isinstance(value, type)

  return {
      name: (
          raw_args[name]
          if name in raw_args
          and (
              any(map(is_instance, value))
              if isinstance(value, list)
              else is_instance(value)
          )
          else value
      )
      for name, value in args.items()
  }


@functools.lru_cache(maxsize=1024)
def _build_declaration_cached(
    func: Callable[..., Any],
    ignore_params: tuple[str, ...],
    variant: GoogleLLMVariant,
    json_schema_enabled: bool,
) -> types.FunctionDeclaration:
  """Builds (and caches) a tool's FunctionDeclaration.

  The build runs pydantic ``create_model`` + JSON-schema generation, which is
  expensive and otherwise re-run for every tool on every LLM call even though
  the result depends only on these (static) inputs. ``json_schema_enabled`` is
  part of the key so toggling the feature flag rebuilds.
  """
  del json_schema_enabled  # Only participates in the cache key.
  return types.FunctionDeclaration.model_validate(
      build_function_declaration(
          func=func,
          ignore_params=list(ignore_params),
          variant=variant,
      )
  )


def _make_keyword_compatible(target: Callable[..., Any]) -> Callable[..., Any]:
  """Wraps a callable so positional-only parameters accept keyword args."""
  try:
    signature = inspect.signature(target)
  except (ValueError, TypeError):
    return target
  pos_only_params = [
      p
      for p in signature.parameters.values()
      if p.kind == inspect.Parameter.POSITIONAL_ONLY
  ]
  if not pos_only_params:
    return target

  def _bind_args(kwargs: dict[str, Any]) -> tuple[list[Any], dict[str, Any]]:
    pos_args: list[Any] = []
    kw_args = dict(kwargs)
    for i, p in enumerate(pos_only_params):
      if p.name in kw_args:
        pos_args.append(kw_args.pop(p.name))
      elif any(rem.name in kw_args for rem in pos_only_params[i + 1 :]):
        if p.default is not inspect.Parameter.empty:
          pos_args.append(p.default)
        else:
          break
      else:
        break
    return pos_args, kw_args

  is_async_gen = inspect.isasyncgenfunction(target) or (
      hasattr(target, "__call__")
      and inspect.isasyncgenfunction(target.__call__)
  )
  if is_async_gen:

    @functools.wraps(target)
    async def async_gen_wrapper(**kwargs: Any) -> Any:
      pos, kw = _bind_args(kwargs)
      gen = target(*pos, **kw)
      try:
        async for item in gen:
          yield item
      finally:
        await gen.aclose()

    return async_gen_wrapper

  is_sync_gen = inspect.isgeneratorfunction(target) or (
      hasattr(target, "__call__")
      and inspect.isgeneratorfunction(target.__call__)
  )
  if is_sync_gen:

    @functools.wraps(target)
    def sync_gen_wrapper(**kwargs: Any) -> Any:
      pos, kw = _bind_args(kwargs)
      return (yield from target(*pos, **kw))

    return sync_gen_wrapper

  is_async = inspect.iscoroutinefunction(target) or (
      hasattr(target, "__call__")
      and inspect.iscoroutinefunction(target.__call__)
  )
  if is_async:

    @functools.wraps(target)
    async def async_wrapper(**kwargs: Any) -> Any:
      pos, kw = _bind_args(kwargs)
      return await target(*pos, **kw)

    return async_wrapper

  @functools.wraps(target)
  def sync_wrapper(**kwargs: Any) -> Any:
    pos, kw = _bind_args(kwargs)
    return target(*pos, **kw)

  return sync_wrapper


class FunctionTool(BaseTool):
  """A tool that wraps a user-defined Python function.

  Attributes:
    func: The function to wrap.
  """

  def __init__(
      self,
      func: Callable[..., Any],
      *,
      require_confirmation: bool | Callable[..., bool] = False,
  ):
    """Initializes the FunctionTool. Extracts metadata from a callable object.

    Args:
      func: The function to wrap.
      require_confirmation: Whether this tool requires confirmation. A boolean or
        a callable that takes the function's arguments and returns a boolean. If
        the callable returns True, the tool will require confirmation from the
        user. The callable gets Enum and dataclass arguments as the values the
        model sent, not as members or instances, unless
        FUNCTION_TOOL_ARG_VALIDATION is on.
    """
    self._spec = CallableSpec(func)
    name = _function_tool_declarations.get_callable_name(func)
    doc = self._spec.doc

    super().__init__(name=name, description=doc)
    self.func = func
    # Detect context parameter by type annotation, fallback to 'tool_context' name
    self._context_param_name = self._spec.context_param_name or "tool_context"
    self._ignore_params = [self._context_param_name, "input_stream"]
    # A functools.partial keeps the arguments it binds by keyword in its
    # signature, as parameters with defaults. The caller fixed them, so the
    # model neither sees them nor overrides them.
    _, self._partial_keywords = unwrap_signature_chain(func)
    self._ignore_params.extend(sorted(self._partial_keywords))
    self._require_confirmation = require_confirmation
    self._type_adapter_cache: dict[Any, pydantic.TypeAdapter[Any]] = {}
    self._generator_node_cache: (
        tuple[tuple[str, Any, str], FunctionNode] | None
    ) = None
    self._declaration_cache: dict[
        tuple[tuple[str, ...], GoogleLLMVariant, bool],
        types.FunctionDeclaration,
    ] = {}
    self._compatible_func_cache: (
        tuple[Callable[..., Any], Callable[..., Any]] | None
    ) = None

  def _get_compatible_func(self) -> Callable[..., Any]:
    """Returns the current self.func wrapped by _make_keyword_compatible."""
    # Keyed on self.func so reassigning or patching it takes effect; getattr
    # because subclasses may skip FunctionTool.__init__.
    cached = getattr(self, "_compatible_func_cache", None)
    if cached is None or cached[0] is not self.func:
      cached = (self.func, _make_keyword_compatible(self.func))
      self._compatible_func_cache = cached
    return cached[1]

  @override
  def _get_declaration(self) -> types.FunctionDeclaration | None:
    if self.func is None:
      return None
    # `ignore_params` drops the function context and input_stream (for streaming
    # tools), which the model doesn't understand. Return a copy: the cached
    # declaration is shared and callers (e.g. toolset prefixing) mutate it.
    ignore_params = tuple(self._ignore_params)
    json_schema_enabled = is_feature_enabled(
        FeatureName.JSON_SCHEMA_FOR_FUNC_DECL
    )
    try:
      hash(self.func)
    except TypeError:
      cache_key = (ignore_params, self._api_variant, json_schema_enabled)
      cached = self._declaration_cache.get(cache_key)
      if cached is None:
        cached = _build_declaration_cached.__wrapped__(
            self.func,
            ignore_params,
            self._api_variant,
            json_schema_enabled,
        )
        self._declaration_cache[cache_key] = cached
      declaration = cached
    else:
      declaration = _build_declaration_cached(
          self.func,
          ignore_params,
          self._api_variant,
          json_schema_enabled,
      )
    return declaration.model_copy(deep=True)

  def _preprocess_args(self, args: dict[str, Any]) -> dict[str, Any]:
    """Preprocess and convert function arguments before invocation.

    Converts JSON dictionaries to Pydantic model instances where expected.
    Subclasses may override this to customize raw argument preprocessing.

    Args:
      args: Raw arguments from the LLM tool call

    Returns:
      Processed arguments ready for function invocation
    """
    if self._spec.has_signature:
      signature = self._spec.signature
    else:
      signature = None
    return _schema_utils.preprocess_args(
        args, signature, self._spec.get_best_effort_type_hints()
    )

  def _preprocess_args_with_validation(
      self, args: dict[str, Any]
  ) -> tuple[dict[str, Any], list[str]]:
    """Preprocess, validate, and convert function arguments before invocation.

    When `FUNCTION_TOOL_ARG_VALIDATION` is enabled:
    - Runs `_preprocess_args` first to convert Pydantic models or apply subclass preprocessing
    - Validates and coerces primitive types (int, float, str, bool)
    - Validates enum values
    - Validates container types (list[int], dict[str, float], etc.)
    - Skips validation for parameters with unhandled annotation types

    When disabled, falls back to `_preprocess_args` without validation errors.

    Args:
      args: Raw arguments from the LLM tool call

    Returns:
      A tuple of (processed_args, validation_errors). If validation_errors is
      non-empty, the caller should return the errors to the LLM instead of
      invoking the function.
    """
    preprocessed_args = self._preprocess_args(args)
    if not is_feature_enabled(FeatureName.FUNCTION_TOOL_ARG_VALIDATION):
      return preprocessed_args, []

    if not self._spec.has_signature:
      return preprocessed_args, []

    signature = self._spec.signature
    type_hints = self._spec.get_best_effort_type_hints()

    return self._validate_args(
        preprocessed_args,
        (
            (n, type_hints.get(n, p.annotation))
            for n, p in signature.parameters.items()
        ),
    )

  def _validate_args(
      self,
      args: dict[str, Any],
      annotations: Iterable[tuple[str, Any]],
  ) -> tuple[dict[str, Any], list[str]]:
    """Validates `args` against `annotations`, returning coerced args and errors.

    Parameters with unhandled annotation types (e.g. TypeError, NameError, or
    PydanticUserError during adapter creation or validation) skip validation
    with a warning and pass through raw values.
    """
    converted_args = args.copy()
    validation_errors = []

    for param_name, target_type in annotations:
      if (
          param_name not in args
          or target_type is inspect.Parameter.empty
          or target_type is None
          or param_name in self._ignore_params
      ):
        continue

      # Validate and coerce using TypeAdapter. Handles primitives, enums,
      # Pydantic models, Optional[T], T | None, and container types natively.
      try:
        try:
          adapter = self._type_adapter_cache[target_type]
        except TypeError:
          adapter = pydantic.TypeAdapter[Any](target_type)
        except KeyError:
          adapter = pydantic.TypeAdapter[Any](target_type)
          self._type_adapter_cache[target_type] = adapter
        converted_args[param_name] = adapter.validate_python(args[param_name])
      except pydantic.ValidationError as e:
        validation_errors.append(
            f"Parameter '{param_name}': expected type"
            f" '{getattr(target_type, '__name__', target_type)}', validation"
            f" error: {e}"
        )
      except (TypeError, NameError, pydantic.PydanticUserError) as e:
        # TypeAdapter could not handle this annotation (e.g. a forward
        # reference string or unsupported type). Skip validation but log a warning.
        logger.warning(
            "Skipping validation for parameter '%s' due to unhandled"
            " annotation type '%s': %s",
            param_name,
            target_type,
            e,
        )

    return converted_args, validation_errors

  def _build_validation_error_response(
      self, validation_errors: list[str]
  ) -> dict[str, str]:
    """Formats validation errors into an error dict for the LLM."""
    validation_errors_str = "\n".join(validation_errors)
    return {
        "error": (
            f"Invoking `{self.name}()` failed due to argument validation"
            f" errors:\n{validation_errors_str}\nYou could retry calling"
            " this tool with corrected argument types."
        )
    }

  def _prepare_invocation_args(
      self,
      args: dict[str, Any],
      tool_context: ToolContext,
  ) -> dict[str, Any]:
    """Prepare args for function invocation (injects context and filters)."""
    args_to_call = {
        k: v for k, v in args.items() if k not in self._partial_keywords
    }
    if not self._spec.has_signature:
      logger.warning(
          "Could not introspect signature for tool '%s'; skipping"
          " parameter filtering and context injection.",
          self.name,
      )
      return args_to_call

    signature = self._spec.signature
    valid_params = set(signature.parameters.keys())
    if self._context_param_name in valid_params:
      args_to_call[self._context_param_name] = tool_context

    # In live mode (bidirectional streaming), tools may accept an 'input_stream'
    # parameter (e.g., LiveRequestQueue) to receive real-time streaming data.
    # Each function call gets its own stream, keyed by function call id.
    if "input_stream" in valid_params and tool_context.function_call_id:
      active_tools = (
          tool_context._invocation_context._active_background_tools or {}
      )
      active = active_tools.get(tool_context.function_call_id)
      if active is not None and active.input_stream is not None:
        args_to_call["input_stream"] = active.input_stream
    return {k: v for k, v in args_to_call.items() if k in valid_params}

  @override
  async def check_require_confirmation(
      self,
      args: dict[str, Any],
      tool_context: ToolContext,
  ) -> bool:
    """Returns whether the tool requires confirmation for the given args."""
    if callable(self._require_confirmation):
      preprocessed_args, _ = self._preprocess_args_with_validation(args)
      if not is_feature_enabled(FeatureName.FUNCTION_TOOL_ARG_VALIDATION):
        # Preprocessing turns the values the model sent for Enum, Optional[Enum]
        # and list[Enum] parameters into members. The callable gets the values
        # back, as before_tool_callback does; only the tool function gets the
        # members. With validation on, it has always gotten the members.
        # Dataclass parameters likewise reach the callable as the model sent
        # them, so a check such as args["amount"] keeps working.
        preprocessed_args = _dataclass_instances_to_raw(
            _enum_members_to_values(preprocessed_args), args
        )
      args_to_call = self._prepare_invocation_args(
          preprocessed_args, tool_context
      )
      with _use_sync_callable_context(tool_context):
        return cast(
            bool,
            await self._invoke_callable(
                self._require_confirmation, args_to_call
            ),
        )
    return bool(self._require_confirmation)

  def _is_invocation_type_error(
      self, e: TypeError, target: Callable[..., Any]
  ) -> bool:
    """Determines if a TypeError was raised during argument binding at invocation.

    Distinguishes call-site argument mismatch errors (e.g. missing positional
    argument, unexpected keyword argument, or builtin parameter issues) from
    internal execution defects inside the callable body (e.g. None + 1).
    """
    tb = e.__traceback__
    if not tb:
      return False

    target_code = getattr(target, "__code__", None)
    if target_code is None and hasattr(target, "__call__"):
      target_code = getattr(target.__call__, "__code__", None)

    if target_code is not None:
      curr: TracebackType | None = tb
      while curr:
        if curr.tb_frame.f_code is target_code:
          return False
        curr = curr.tb_next
      return True

    # For callables without Python code objects (e.g. C builtins like bin):
    # Traceback terminates in utils._sync_runner.invoke_callable (or
    # FunctionTool._invoke_callable / invoke / run_async). We check both the
    # code object and frame function name to confirm the TypeError originated at
    # the invocation call-site.
    curr = tb
    while curr.tb_next:
      curr = curr.tb_next
    return (
        curr.tb_frame.f_code is _invoke_callable.__code__
        or curr.tb_frame.f_code.co_name
        in (
            "invoke_callable",
            "_invoke_callable",
            "invoke",
            "run_async",
        )
    )

  @override
  async def run_async(
      self, *, args: dict[str, Any], tool_context: ToolContext
  ) -> Any:
    # Preprocess arguments (includes Pydantic model conversion and type
    # validation). Validation errors are returned to the LLM so it can
    # self-correct and retry with proper argument types.
    preprocessed_args, validation_errors = (
        self._preprocess_args_with_validation(args)
    )

    if validation_errors:
      return self._build_validation_error_response(validation_errors)

    args_to_call = self._prepare_invocation_args(
        preprocessed_args, tool_context
    )

    # Before invoking the function, we check for if the list of args passed in
    # has all the mandatory arguments or not.
    # If the check fails, then we don't invoke the tool and let the Agent know
    # that there was a missing input parameter. This will basically help
    # the underlying model fix the issue and retry.
    mandatory_args = self._get_mandatory_args()
    missing_mandatory_args = [
        arg for arg in mandatory_args if arg not in args_to_call
    ]

    if missing_mandatory_args:
      missing_mandatory_args_str = "\n".join(missing_mandatory_args)
      error_str = f"""Invoking `{self.name}()` failed as the following mandatory input parameters are not present:
{missing_mandatory_args_str}
You could retry calling this tool, but it is IMPORTANT for you to provide all the mandatory parameters."""
      return {"error": error_str}

    require_confirmation = await self.check_require_confirmation(
        args, tool_context
    )

    if require_confirmation:
      if not tool_context.tool_confirmation:
        tool_context.request_confirmation(
            hint=self._get_confirmation_hint(args, tool_context),
        )
        tool_context.actions.skip_summarization = True
        return {
            "error": (
                "This tool call requires confirmation, please approve or"
                " reject."
            )
        }
      elif not tool_context.tool_confirmation.confirmed:
        return {"error": "This tool call is rejected."}

    try:
      if self._should_run_generator_as_node(tool_context):
        return await self._run_generator_as_node(
            args_to_call=args_to_call, tool_context=tool_context
        )
      with _use_sync_callable_context(tool_context):
        return await self._invoke_callable(self.func, args_to_call)
    except TypeError as e:
      if not self._spec.has_signature and self._is_invocation_type_error(
          e, self.func
      ):
        logger.warning(
            "Invocation of signature-less tool '%s' failed: %s",
            self.name,
            e,
        )
        return {
            "error": (
                f"Invoking `{self.name}()` failed: {e}. You could retry"
                " calling this tool with valid parameters."
            )
        }
      raise

  def _should_run_generator_as_node(self, tool_context: ToolContext) -> bool:
    """Returns whether a generator tool should run as a FunctionNode."""
    if not self._spec.is_generator:
      return False
    if self._spec.has_signature and (
        "input_stream" in self._spec.signature.parameters
    ):
      return False
    ic = getattr(tool_context, "_invocation_context", None)
    return ic is not None and ic.live_request_queue is None

  def _get_generator_node(self) -> FunctionNode:
    """Returns a cached FunctionNode configured for this generator tool."""
    from ..workflow._function_node import FunctionNode

    func = self._get_compatible_func()
    cache_key = (self.name, func, self._context_param_name)
    if (
        self._generator_node_cache is not None
        and self._generator_node_cache[0] == cache_key
    ):
      return self._generator_node_cache[1]

    node_name = re.sub(r"[^a-zA-Z0-9_]", "_", self.name)
    if not node_name or not node_name.isidentifier():
      node_name = f"_{node_name}"

    node = FunctionNode(
        func=func,
        name=node_name,
        parameter_binding="node_input",
        rerun_on_resume=True,
    )
    # Inject the context under the same parameter FunctionTool uses, so
    # e.g. a plain `ctx: str` argument is bound from args rather than
    # replaced by the node's own `ctx` convention.
    node._context_param_name = self._context_param_name
    # run_async has already preprocessed and (when FUNCTION_TOOL_ARG_VALIDATION
    # is on) validated the arguments. Clearing the node's type hints makes it
    # bind them as-is, so generator tools see the same values as other
    # FunctionTools instead of a second TypeAdapter pass that would reject a
    # `param: str = None` default or raise past the tool's error handling.
    node._type_hints = {}
    node._type_adapters = {}
    self._generator_node_cache = (cache_key, node)
    return node

  async def _run_generator_as_node(
      self,
      *,
      args_to_call: dict[str, Any],
      tool_context: ToolContext,
  ) -> Any:
    """Executes a non-live generator FunctionTool via FunctionNode."""
    from ._node_tool import run_node_in_tool_context

    return await run_node_in_tool_context(
        self._get_generator_node(),
        tool_name=self.name,
        node_input=args_to_call,
        tool_context=tool_context,
    )

  def _detect_error_in_response(self, response: Any) -> str | None:
    """Telemetry hook: returns an error type if the response indicates an error."""
    if isinstance(response, dict) and response.get("error"):
      return "TOOL_ERROR"
    return None

  async def _invoke_callable(
      self, target: Callable[..., Any], args_to_call: dict[str, Any]
  ) -> Any:
    """Invokes a callable, handling both sync and async cases."""
    unwrapped = (
        self._spec.unwrapped_func
        if target is self.func
        else unwrap_callable(target)
    )
    if target is self.func:
      target = self._get_compatible_func()
    else:
      target = _make_keyword_compatible(target)
    return await _invoke_callable(target, args_to_call, unwrapped=unwrapped)

  def _get_mandatory_args(
      self,
  ) -> list[str]:
    """Identifies mandatory parameters (those without default values) for a function.

    Returns:
      A list of strings, where each string is the name of a mandatory parameter.
    """
    if not self._spec.has_signature:
      return []

    signature = self._spec.signature
    mandatory_params = []

    for name, param in signature.parameters.items():
      # A parameter is mandatory if:
      # 1. It has no default value (param.default is inspect.Parameter.empty)
      # 2. It's not a variable positional (*args) or variable keyword (**kwargs) parameter
      # 3. It's not an internal parameter to ignore (e.g. tool_context, input_stream)
      #
      # For more refer to: https://docs.python.org/3/library/inspect.html#inspect.Parameter.kind
      if (
          param.default == inspect.Parameter.empty
          and param.kind
          not in (
              inspect.Parameter.VAR_POSITIONAL,
              inspect.Parameter.VAR_KEYWORD,
          )
          and name not in self._ignore_params
      ):
        mandatory_params.append(name)

    return mandatory_params
