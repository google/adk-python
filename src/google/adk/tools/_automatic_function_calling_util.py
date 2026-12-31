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

import collections.abc
import functools
import inspect
import logging
from types import FunctionType
import typing
from typing import Any
from typing import Callable
from typing import cast
from typing import get_args
from typing import get_origin

from google.genai import types
import pydantic
from pydantic import BaseModel
from pydantic_core import PydanticUndefined

from . import _function_parameter_parse_util
from . import _function_tool_declarations
from ..features import FeatureName
from ..features import is_feature_enabled
from ..utils._callable_utils import get_callable_doc
from ..utils._callable_utils import get_callable_globals
from ..utils._callable_utils import has_explicit_signature
from ..utils._callable_utils import is_routine
from ..utils._callable_utils import unwrap_callable
from ..utils._callable_utils import unwrap_signature_chain
from ..utils.variant_utils import GoogleLLMVariant
from ._gemini_schema_util import sanitize_schema_formats_for_gemini

logger = logging.getLogger('google_adk.' + __name__)

_py_type_2_schema_type = {
    'str': types.Type.STRING,
    'int': types.Type.INTEGER,
    'float': types.Type.NUMBER,
    'bool': types.Type.BOOLEAN,
    'string': types.Type.STRING,
    'integer': types.Type.INTEGER,
    'number': types.Type.NUMBER,
    'boolean': types.Type.BOOLEAN,
    'list': types.Type.ARRAY,
    'array': types.Type.ARRAY,
    'tuple': types.Type.ARRAY,
    'object': types.Type.OBJECT,
    'Dict': types.Type.OBJECT,
    'List': types.Type.ARRAY,
    'Tuple': types.Type.ARRAY,
    'Any': types.Type.TYPE_UNSPECIFIED,
}

_JsonSchema = dict[str, Any]


def _get_fields_dict(func: Callable[..., Any]) -> _JsonSchema:
  param_signature = dict(inspect.signature(func).parameters)
  fields_dict = {
      name: (
          # 1. We infer the argument type here: use Any rather than None so
          # it will not try to auto-infer the type based on the default value.
          (
              param.annotation
              if param.annotation != inspect.Parameter.empty
              else Any
          ),
          pydantic.Field(
              # 2. We do not support default values for now.
              default=(
                  param.default
                  if param.default != inspect.Parameter.empty
                  # ! Need to use Undefined instead of None
                  else PydanticUndefined
              ),
              # 3. Do not support parameter description for now.
              description=None,
          ),
      )
      for name, param in param_signature.items()
      # We do not support *args or **kwargs
      if param.kind
      in (
          inspect.Parameter.POSITIONAL_OR_KEYWORD,
          inspect.Parameter.KEYWORD_ONLY,
          inspect.Parameter.POSITIONAL_ONLY,
      )
  }
  return fields_dict


def _annotate_nullable_fields(schema: _JsonSchema) -> None:
  for _, property_schema in schema.get('properties', {}).items():
    # for Optional[T], the pydantic schema is:
    # {
    #   "type": "object",
    #   "properties": {
    #     "anyOf": [
    #       {
    #         "type": "null"
    #       },
    #       {
    #         "type": "T"
    #       }
    #     ]
    #   }
    # }
    for type_ in property_schema.get('anyOf', []):
      if type_.get('type') == 'null':
        property_schema['nullable'] = True
        property_schema['anyOf'].remove(type_)
        break


def _annotate_required_fields(schema: _JsonSchema) -> None:
  required = [
      field_name
      for field_name, field_schema in schema.get('properties', {}).items()
      if not field_schema.get('nullable') and 'default' not in field_schema
  ]
  schema['required'] = required


def _remove_any_of(schema: _JsonSchema) -> None:
  for _, property_schema in schema.get('properties', {}).items():
    union_types = property_schema.pop('anyOf', None)
    # Take the first non-null type.
    if union_types:
      for type_ in union_types:
        if type_.get('type') != 'null':
          property_schema.update(type_)
          break


def _remove_default(schema: _JsonSchema) -> None:
  for _, property_schema in schema.get('properties', {}).items():
    property_schema.pop('default', None)


def _remove_nullable(schema: _JsonSchema) -> None:
  for _, property_schema in schema.get('properties', {}).items():
    property_schema.pop('nullable', None)


def _remove_title(schema: _JsonSchema) -> None:
  for _, property_schema in schema.get('properties', {}).items():
    property_schema.pop('title', None)


def _get_pydantic_schema(func: Callable[..., Any]) -> _JsonSchema:
  from ..utils.context_utils import find_context_parameter

  fields_dict = _get_fields_dict(func)
  # Remove context parameter (detected by type or fallback to 'tool_context' name)
  context_param = find_context_parameter(func) or 'tool_context'
  if context_param in fields_dict.keys():
    fields_dict.pop(context_param)
  return pydantic.create_model(  # type: ignore[misc]
      func.__name__, **fields_dict
  ).model_json_schema()


def _process_pydantic_schema(
    vertexai: bool, schema: _JsonSchema
) -> _JsonSchema:
  _annotate_nullable_fields(schema)
  _annotate_required_fields(schema)
  if not vertexai:
    _remove_any_of(schema)
    _remove_default(schema)
    _remove_nullable(schema)
    _remove_title(schema)
  return schema


def _map_pydantic_type_to_property_schema(
    property_schema: _JsonSchema,
) -> None:
  if 'type' in property_schema:
    property_schema['type'] = _py_type_2_schema_type.get(
        property_schema['type'], 'TYPE_UNSPECIFIED'
    )
    if property_schema['type'] == 'ARRAY' and 'items' in property_schema:
      _map_pydantic_type_to_property_schema(property_schema['items'])
  for type_ in property_schema.get('anyOf', []):
    if 'type' in type_:
      type_['type'] = _py_type_2_schema_type.get(
          type_['type'], 'TYPE_UNSPECIFIED'
      )
      # TODO: To investigate. Unclear why a Type is needed with 'anyOf' to
      # avoid google.genai.errors.ClientError: 400 INVALID_ARGUMENT.
      property_schema['type'] = type_['type']


def _map_pydantic_type_to_schema_type(schema: _JsonSchema) -> None:
  for _, property_schema in schema.get('properties', {}).items():
    _map_pydantic_type_to_property_schema(property_schema)


def _get_return_type(func: Callable[..., Any]) -> types.Type:
  return_annotation = inspect.signature(func).return_annotation
  annotation_name = getattr(return_annotation, '__name__', None)
  if not isinstance(annotation_name, str):
    return types.Type.TYPE_UNSPECIFIED
  return _py_type_2_schema_type.get(
      annotation_name, types.Type.TYPE_UNSPECIFIED
  )


def _placeholder_func() -> None:
  pass


def _get_legacy_target_globals(target: object) -> dict[str, Any]:
  """Returns module globals for resolving hints on a non-FunctionType target."""
  if isinstance(target, type) and not has_explicit_signature(target):
    meta_call = inspect.getattr_static(type(target), '__call__', None)
    if type(meta_call) is FunctionType:
      return get_callable_globals(meta_call)
    for base in target.__mro__:
      for dunder in ('__new__', '__init__'):
        method = base.__dict__.get(dunder)
        if isinstance(method, staticmethod):
          method = method.__func__
        if type(method) is FunctionType:
          return get_callable_globals(method)
  return get_callable_globals(target)


def _get_legacy_callable_doc(func: Callable[..., Any]) -> str | None:
  """Preserves raw __doc__ for routines, falling back to get_callable_doc."""
  # Python 3.14 reports a partial as a routine; its __doc__ is the class doc.
  if is_routine(func) and not isinstance(func, functools.partial):
    return func.__doc__
  return get_callable_doc(func) or None


def build_function_declaration(
    func: Callable[..., Any] | BaseModel,
    ignore_params: list[str] | None = None,
    variant: GoogleLLMVariant = GoogleLLMVariant.GEMINI_API,
) -> types.FunctionDeclaration:
  # A BaseModel instance gets past inspect.signature only if it is callable.
  func = cast(Callable[..., Any], func)
  # ========== Pydantic-based function tool declaration (new feature) ==========
  if is_feature_enabled(FeatureName.JSON_SCHEMA_FOR_FUNC_DECL):
    declaration = (
        _function_tool_declarations.build_function_declaration_with_json_schema(
            func, ignore_params=ignore_params
        )
    )
    # Add response schema only for VERTEX_AI
    # Pending cleanup: remove this check once the Gemini API accepts
    # response_json_schema.
    if variant != GoogleLLMVariant.VERTEX_AI:
      declaration.response_json_schema = None
    return declaration

  # ========== ADK defined function tool declaration (old behavior) ==========
  signature = inspect.signature(func)
  if not ignore_params:
    ignore_params = []
  should_update_signature = any(
      name in ignore_params for name in signature.parameters
  )
  if not should_update_signature:
    return from_function_with_options(func, variant)

  new_params = [
      param
      for name, param in signature.parameters.items()
      if name not in ignore_params
  ]
  new_sig = signature.replace(parameters=new_params)
  callable_func = func
  original, _ = unwrap_signature_chain(callable_func)
  func_name = _function_tool_declarations.get_callable_name(callable_func)
  if type(original) is FunctionType:
    new_func = FunctionType(
        original.__code__,
        original.__globals__,
        func_name,
        original.__defaults__,
        original.__closure__,
    )
  else:
    new_func = FunctionType(
        _placeholder_func.__code__,
        _get_legacy_target_globals(original),
        func_name,
    )
  setattr(new_func, '__signature__', new_sig)
  new_func.__doc__ = _get_legacy_callable_doc(callable_func)
  # Build annotations from new_sig so explicit __signature__ overrides are not
  # shadowed by __annotations__ and excluded params are omitted.
  annotations: dict[str, Any] = {
      param.name: param.annotation
      for param in new_params
      if param.annotation is not inspect.Parameter.empty
  }
  if new_sig.return_annotation is not inspect.Signature.empty:
    annotations['return'] = new_sig.return_annotation
  new_func.__annotations__ = annotations
  return from_function_with_options(new_func, variant)


def build_function_declaration_for_langchain(
    vertexai: bool,
    name: str,
    description: str | None,
    func: Callable[..., Any],
    param_pydantic_schema: _JsonSchema,
) -> types.FunctionDeclaration:
  processed_schema = _process_pydantic_schema(
      vertexai, {'properties': param_pydantic_schema}
  )
  return build_function_declaration_util(
      vertexai, name, description, func, processed_schema
  )


def build_function_declaration_for_params_for_crewai(
    vertexai: bool,
    name: str,
    description: str | None,
    func: Callable[..., Any],
    param_pydantic_schema: _JsonSchema,
) -> types.FunctionDeclaration:
  param_pydantic_schema = _process_pydantic_schema(
      vertexai, param_pydantic_schema
  )
  param_copy = param_pydantic_schema.copy()
  return build_function_declaration_util(
      vertexai, name, description, func, param_copy
  )


def build_function_declaration_util(
    vertexai: bool,
    name: str,
    description: str | None,
    func: Callable[..., Any],
    before_param_pydantic_schema: _JsonSchema,
) -> types.FunctionDeclaration:
  before_param_pydantic_schema = (
      _function_parameter_parse_util._normalize_tuple_schema_for_genai_schema(
          before_param_pydantic_schema
      )
  )
  _map_pydantic_type_to_schema_type(before_param_pydantic_schema)
  properties = before_param_pydantic_schema.get('properties', {})
  required = before_param_pydantic_schema.get('required', [])
  function_declaration = types.FunctionDeclaration(
      parameters=types.Schema(
          type='OBJECT',
          properties=properties,
          required=required,
      )
      if properties
      else None,
      description=description,
      name=name,
  )
  if vertexai and callable(func):
    return_pydantic_schema = _get_return_type(func)
    function_declaration.response = types.Schema(
        type=return_pydantic_schema,
    )
  return function_declaration


def from_function_with_options(
    func: Callable[..., Any],
    variant: GoogleLLMVariant = GoogleLLMVariant.GEMINI_API,
) -> types.FunctionDeclaration:

  # Same derivation the JSON-schema builder and FunctionTool use, so a callable
  # object is declared under the name it is registered under instead of raising.
  func_name = _function_tool_declarations.get_callable_name(func)
  parameters_properties: dict[str, types.Schema] = {}
  parameters_json_schema: dict[str, types.Schema] = {}
  try:
    annotation_under_future = typing.get_type_hints(
        unwrap_callable(func, follow_wrapped=True)
    )
  except TypeError:
    # This can happen if func is a mock object. A NameError is deliberately
    # not caught here: emptying the hints only turns its clear "name is not
    # defined" into a KeyError when the annotation is looked up later.
    annotation_under_future = {}
  try:
    for name, param in inspect.signature(func).parameters.items():
      if param.kind in (
          inspect.Parameter.POSITIONAL_OR_KEYWORD,
          inspect.Parameter.KEYWORD_ONLY,
          inspect.Parameter.POSITIONAL_ONLY,
      ):
        param = _function_parameter_parse_util._handle_params_as_deferred_annotations(
            param, annotation_under_future, name
        )

        schema = _function_parameter_parse_util._parse_schema_from_parameter(
            variant, param, func_name
        )
        parameters_properties[name] = schema
  except ValueError:
    # If the function has complex parameter types that fail in _parse_schema_from_parameter,
    # we try to generate a json schema for the parameter using pydantic.TypeAdapter.
    parameters_properties = {}
    for name, param in inspect.signature(func).parameters.items():
      if param.kind in (
          inspect.Parameter.POSITIONAL_OR_KEYWORD,
          inspect.Parameter.KEYWORD_ONLY,
          inspect.Parameter.POSITIONAL_ONLY,
      ):
        try:
          if param.annotation == inspect.Parameter.empty:
            param = param.replace(annotation=Any)

          param = _function_parameter_parse_util._handle_params_as_deferred_annotations(
              param, annotation_under_future, name
          )

          _function_parameter_parse_util._raise_for_invalid_enum_value(param)

          json_schema_dict = _function_parameter_parse_util._generate_json_schema_for_parameter(
              param
          )

          sanitized_schema = json_schema_dict
          if variant == GoogleLLMVariant.GEMINI_API:
            sanitized_schema = sanitize_schema_formats_for_gemini(
                json_schema_dict
            )
          parameters_json_schema[name] = types.Schema.model_validate(
              sanitized_schema
          )
          if param.default is not inspect.Parameter.empty:
            if param.default is not None:
              parameters_json_schema[name].default = (
                  _function_parameter_parse_util._json_schema_default(param)
              )
            else:
              parameters_json_schema[name].nullable = True
        except Exception as e:
          _function_parameter_parse_util._raise_for_unsupported_param(
              param, func_name, e
          )

  declaration = types.FunctionDeclaration(
      name=func_name,
      description=_get_legacy_callable_doc(func),
  )
  # Read from the signature, not the Schema: `nullable` means "may be null",
  # not "may be omitted", so `x: str | None` with no default is required.
  required_fields = [
      name
      for name, param in inspect.signature(func).parameters.items()
      if param.default is inspect.Parameter.empty
      and param.kind
      in (
          inspect.Parameter.POSITIONAL_OR_KEYWORD,
          inspect.Parameter.KEYWORD_ONLY,
          inspect.Parameter.POSITIONAL_ONLY,
      )
  ]
  if parameters_properties:
    declaration.parameters = types.Schema(
        type='OBJECT',
        properties=parameters_properties,
    )
    declaration.parameters.required = required_fields
  elif parameters_json_schema:
    declaration.parameters = types.Schema(
        type='OBJECT',
        properties=parameters_json_schema,
    )
    declaration.parameters.required = required_fields

  if variant == GoogleLLMVariant.GEMINI_API:
    return declaration

  return_annotation = inspect.signature(func).return_annotation

  # Handle AsyncGenerator and Generator return types (streaming tools)
  # AsyncGenerator[YieldType, SendType] -> use YieldType as response schema
  # Generator[YieldType, SendType, ReturnType] -> use YieldType as response schema
  origin = get_origin(return_annotation)
  if origin is not None and (
      origin is collections.abc.AsyncGenerator
      or origin is collections.abc.Generator
  ):
    type_args = get_args(return_annotation)
    if type_args:
      # First type argument is the yield type
      yield_type = type_args[0]
      return_annotation = yield_type

  # Handle functions with no return annotation
  if return_annotation is inspect._empty:
    # Functions with no return annotation can return any type
    return_value = inspect.Parameter(
        'return_value',
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        annotation=typing.Any,
    )
    declaration.response = (
        _function_parameter_parse_util._parse_schema_from_parameter(
            variant,
            return_value,
            func_name,
        )
    )
    return declaration

  # Handle functions that explicitly return None
  if (
      return_annotation is None
      or return_annotation is type(None)
      or (isinstance(return_annotation, str) and return_annotation == 'None')
  ):
    # Create a response schema for None/null return
    return_value = inspect.Parameter(
        'return_value',
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        annotation=None,
    )
    declaration.response = (
        _function_parameter_parse_util._parse_schema_from_parameter(
            variant,
            return_value,
            func_name,
        )
    )
    return declaration

  return_value = inspect.Parameter(
      'return_value',
      inspect.Parameter.POSITIONAL_OR_KEYWORD,
      annotation=return_annotation,
  )
  if isinstance(return_value.annotation, str):
    return_value = return_value.replace(
        annotation=typing.get_type_hints(
            unwrap_callable(func, follow_wrapped=True)
        )['return']
    )

  response_schema: types.Schema | None = None
  try:
    response_schema = (
        _function_parameter_parse_util._parse_schema_from_parameter(
            variant,
            return_value,
            func_name,
        )
    )
  # Intentionally broad: schema derivation can raise non-ValueError types
  # (newer Python/pydantic); any failure degrades with a warning below.
  except Exception as primary_error:
    try:
      response_json_schema = (
          _function_parameter_parse_util._generate_json_schema_for_parameter(
              return_value
          )
      )
      response_schema = types.Schema.model_validate(response_json_schema)
    except Exception as e:
      # Degrade like GEMINI_API instead of rejecting a valid return type: omit
      # the response schema and defer validation to the model API.
      logger.warning(
          'Could not generate a response schema for the return type of %s;'
          ' omitting it. Fallback error: %s. Original error: %s',
          func_name,
          e,
          primary_error,
      )
  if response_schema:
    declaration.response = response_schema
  return declaration
