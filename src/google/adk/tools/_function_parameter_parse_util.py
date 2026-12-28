# Copyright 2024 Google LLC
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
#

from __future__ import annotations

import dataclasses
from enum import Enum
import inspect
import json
import logging
import types as typing_types
from typing import _GenericAlias  # type: ignore[attr-defined]
from typing import Annotated
from typing import Any
from typing import cast
from typing import get_args
from typing import get_origin
from typing import Literal
from typing import Union

from google.genai import types
import pydantic
import pydantic.json_schema
import pydantic_core
from typing_extensions import override

from ..tools.tool_context import ToolContext
from ..utils.variant_utils import GoogleLLMVariant
from ._gemini_schema_util import _dereference_schema

_py_builtin_type_to_schema_type = {
    str: types.Type.STRING,
    int: types.Type.INTEGER,
    float: types.Type.NUMBER,
    bool: types.Type.BOOLEAN,
    list: types.Type.ARRAY,
    dict: types.Type.OBJECT,
    None: types.Type.NULL,
    # TODO requested google GenAI SDK to add a Type.ANY and do the mapping on
    # their side, once new enum is added, replace the below one with
    # Any: types.Type.ANY
    Any: None,
}

logger = logging.getLogger('google_adk.' + __name__)


def _handle_params_as_deferred_annotations(
    param: inspect.Parameter, annotation_under_future: dict[str, Any], name: str
) -> inspect.Parameter:
  """Catches the case when type hints are stored as strings."""
  if isinstance(param.annotation, str):
    param = param.replace(annotation=annotation_under_future[name])
  return param


def _add_unevaluated_items_to_fixed_len_tuple_schema(
    json_schema: dict[str, Any],
) -> dict[str, Any]:
  """Adds 'unevaluatedItems': False to schemas for fixed-length tuples.

  For example, the schema for a parameter of type `tuple[float, float]` would
  be:
  {
      "type": "array",
      "prefixItems": [
          {
              "type": "number"
          },
          {
              "type": "number"
          },
      ],
      "minItems": 2,
      "maxItems": 2,
      "unevaluatedItems": False
  }

  """
  if (
      json_schema.get('maxItems')
      and (
          json_schema.get('prefixItems')
          and len(json_schema['prefixItems']) == json_schema['maxItems']
      )
      and json_schema.get('type') == 'array'
  ):
    json_schema['unevaluatedItems'] = False
  return json_schema


def _normalize_tuple_schema_for_genai_schema(
    json_schema: Any,
) -> Any:
  """Normalizes tuple schema keywords unsupported by `types.Schema`.

  Pydantic emits `prefixItems` for fixed-length tuples. `types.Schema` does not
  support `prefixItems`, so we convert tuple item definitions into
  `items.anyOf`. We also drop `unevaluatedItems`, which is unsupported by
  `types.Schema`.

  Args:
    json_schema: The JSON schema to normalize.

  Returns:
    The normalized JSON schema.
  """
  if isinstance(json_schema, list):
    return [
        _normalize_tuple_schema_for_genai_schema(item) for item in json_schema
    ]
  if not isinstance(json_schema, dict):
    return json_schema

  normalized_schema: dict[str, Any] = {}
  for key, value in json_schema.items():
    if key == 'properties' and isinstance(value, dict):
      # Property names are user-defined, even when they match schema keywords.
      normalized_schema[key] = {
          name: _normalize_tuple_schema_for_genai_schema(schema)
          for name, schema in value.items()
      }
    elif key != 'unevaluatedItems':
      normalized_schema[key] = _normalize_tuple_schema_for_genai_schema(value)

  prefix_items = normalized_schema.pop('prefixItems', None)
  if isinstance(prefix_items, list):
    if len(prefix_items) == 1:
      normalized_schema['items'] = prefix_items[0]
    elif prefix_items:
      normalized_schema['items'] = {'anyOf': prefix_items}

  # Pydantic can emit `items: false` for tuple schemas, which is unsupported by
  # `types.Schema`.
  if normalized_schema.get('items') is False:  # pylint: disable=g-bool-id-comparison
    normalized_schema.pop('items')

  return normalized_schema


def _raise_for_unsupported_param(
    param: inspect.Parameter,
    func_name: str,
    exception: Exception,
) -> None:
  raise ValueError(
      f'Failed to parse the parameter {param} of function {func_name} for'
      ' automatic function calling.Automatic function calling works best with'
      ' simpler function signature schema, consider manually parsing your'
      f' function declaration for function {func_name}.'
  ) from exception


def _raise_for_invalid_enum_value(param: inspect.Parameter) -> None:
  """Raises an error if the default value is not a valid enum value."""
  if inspect.isclass(param.annotation) and issubclass(param.annotation, Enum):
    if param.default is not inspect.Parameter.empty:
      default_value = (
          param.default.value
          if isinstance(param.default, Enum)
          else param.default
      )
      if default_value not in [e.value for e in param.annotation]:
        raise ValueError(
            f'Default value {param.default} is not a valid enum value for'
            f' {param.annotation}.'
        )


def _render_enum_value(value: object, annotation: object) -> str:
  """Renders an enum value to string for legacy schema declarations."""
  if isinstance(value, str):
    return value
  try:
    return json.dumps(value)
  except TypeError as e:
    # Raising ValueError triggers the fallback to pydantic schema generation in
    # _automatic_function_calling_util.build_function_declaration.
    raise ValueError(
        f'Enum value {value!r} of {annotation} is not serializable for'
        ' automatic function calling.'
    ) from e


def _render_enum_json_value(value: object, annotation: object) -> str:
  """Renders an enum value to string from its JSON form.

  Unlike `_render_enum_value`, a value that `json.dumps` cannot encode but
  pydantic can, such as a date, is rendered as pydantic encodes it.
  """
  return _render_enum_value(pydantic_core.to_jsonable_python(value), annotation)


def _render_enum_members(value: object, *, by_alias: bool) -> Any:
  """Renders every Enum member in a default as its schema declares it.

  Enum members are looked up through lists, tuples, sets, dict keys and values,
  and models. Values that are not Enum members are left as they are.

  Args:
    value: The default to render.
    by_alias: Whether a model's fields are keyed by their aliases.

  Returns:
    `value` with each Enum member rendered like the values
    `_StringEnumGenerateJsonSchema` declares, each model as a dict, and each
    tuple or set as a list.
  """
  if isinstance(value, Enum):
    return _render_enum_json_value(value.value, type(value))
  if isinstance(value, pydantic.BaseModel):
    return _render_enum_members(
        value.model_dump(by_alias=by_alias), by_alias=by_alias
    )
  if isinstance(value, dict):
    return {
        (
            _render_enum_members(key, by_alias=by_alias)
            if isinstance(key, Enum)
            else key
        ): _render_enum_members(item, by_alias=by_alias)
        for key, item in value.items()
    }
  if isinstance(value, (list, tuple, set, frozenset)):
    rendered = [_render_enum_members(item, by_alias=by_alias) for item in value]
    if isinstance(value, (set, frozenset)):
      # A set has no order of its own; sorting keeps the declaration stable.
      try:
        rendered.sort()
      except TypeError:
        pass
    return rendered
  return value


def _contains_enum_member(value: object, *, _in_model: bool = False) -> bool:
  """Returns whether a default holds an Enum member with a non-string value.

  Pydantic already encodes a member with a string value as that value, as
  `_render_enum_members` does. Members are looked up where
  `_render_enum_members` renders them, including the fields of a dataclass
  inside a model, which a model dumps as a dict.
  """
  if isinstance(value, Enum):
    return not isinstance(value.value, str)
  if isinstance(value, pydantic.BaseModel):
    # Not `iter(value)`, which a model such as a RootModel may override.
    items = [*vars(value).values(), *(value.__pydantic_extra__ or {}).values()]
    return any(_contains_enum_member(item, _in_model=True) for item in items)
  if (
      _in_model
      and dataclasses.is_dataclass(value)
      and not isinstance(value, type)
  ):
    return any(
        _contains_enum_member(getattr(value, field.name, None), _in_model=True)
        for field in dataclasses.fields(value)
    )
  if isinstance(value, dict):
    return any(
        (isinstance(key, Enum) and _contains_enum_member(key))
        or _contains_enum_member(item, _in_model=_in_model)
        for key, item in value.items()
    )
  if isinstance(value, (list, tuple, set, frozenset)):
    return any(
        _contains_enum_member(item, _in_model=_in_model) for item in value
    )
  return False


class _StringEnumGenerateJsonSchema(pydantic.json_schema.GenerateJsonSchema):
  """Declares every Enum as a STRING schema with string values.

  `types.Schema.enum` only takes strings, so the schema pydantic emits for an
  Enum with other values, such as `{'enum': [1, 2], 'type': 'integer'}` for an
  IntEnum, cannot be converted to it. `_parse_schema_from_parameter` declares an
  Enum the same way. Enum members in field defaults are rendered to match,
  except in the default of an int, float or bool field.
  """

  _keep_enum_members = False

  @override
  def enum_schema(
      self, schema: pydantic_core.core_schema.EnumSchema
  ) -> pydantic.json_schema.JsonSchemaValue:
    json_schema = super().enum_schema(schema)
    json_schema['type'] = 'string'
    json_schema['enum'] = [
        _render_enum_json_value(member.value, schema['cls'])
        for member in schema['members']
    ]
    return json_schema

  @override
  def default_schema(
      self, schema: pydantic_core.core_schema.WithDefaultSchema
  ) -> pydantic.json_schema.JsonSchemaValue:
    """Generates a field's schema with its default from `encode_default`.

    Enum members are kept as they are in the default of an int, float or bool
    field, including one wrapped in Optional or a validator, which declares no
    enum.
    """
    inner_schema = schema['schema']
    while inner_schema['type'] in (
        'nullable',
        'function-after',
        'function-before',
        'function-wrap',
    ):
      inner_schema = inner_schema['schema']
    keep_enum_members = self._keep_enum_members
    self._keep_enum_members = inner_schema['type'] in ('int', 'float', 'bool')
    try:
      return super().default_schema(schema)
    finally:
      self._keep_enum_members = keep_enum_members

  @override
  def encode_default(self, dft: Any) -> Any:
    """Encodes a field default with its Enum members rendered as strings.

    Raises:
      pydantic_core.PydanticSerializationError: If the rendered default cannot
        be encoded, so that `default_schema` leaves it out.
    """
    if self._keep_enum_members or not _contains_enum_member(dft):
      return super().encode_default(dft)
    try:
      return super().encode_default(
          _render_enum_members(dft, by_alias=self.by_alias)
      )
    except pydantic_core.PydanticSerializationError:
      raise
    except Exception as e:
      # `default_schema` drops a default, rather than failing, only on this.
      raise pydantic_core.PydanticSerializationError(
          f'Unable to encode default value {dft}'
      ) from e


def _json_schema_default(param: inspect.Parameter) -> Any:
  """Returns the default of `param` as its pydantic-generated schema needs it.

  Args:
    param: The parameter, whose default is neither empty nor None.

  Returns:
    The default rendered by `_render_enum_members`, so an Enum member in it is
    one of the values of its schema's `enum`. The default of an int, float or
    bool parameter, which declares no `enum`, is returned as it is.
  """
  default = param.default
  annotation = param.annotation
  while True:
    if get_origin(annotation) is Annotated:
      annotation = get_args(annotation)[0]
      continue
    if get_origin(annotation) in (Union, typing_types.UnionType):
      members = [arg for arg in get_args(annotation) if arg is not type(None)]
      if len(members) == 1:
        annotation = members[0]
        continue
    break
  if annotation in (int, float, bool):
    return default
  if (
      inspect.isclass(param.annotation)
      and issubclass(param.annotation, Enum)
      and not isinstance(default, param.annotation)
  ):
    # `_raise_for_invalid_enum_value` has checked it is one of the values.
    default = param.annotation(
        default.value if isinstance(default, Enum) else default
    )
  # Keyed by field name, as google.genai dumps a model default.
  return _render_enum_members(default, by_alias=False)


def _generate_json_schema_for_parameter(
    param: inspect.Parameter,
) -> dict[str, Any]:
  """Generates a JSON schema for a parameter using pydantic.TypeAdapter."""

  if inspect.isclass(param.annotation) and issubclass(
      param.annotation, pydantic.BaseModel
  ):
    param_schema_adapter = pydantic.TypeAdapter(param.annotation)
  else:
    param_schema_adapter = pydantic.TypeAdapter(
        param.annotation,
        config=pydantic.ConfigDict(arbitrary_types_allowed=True),
    )
  json_schema_dict = param_schema_adapter.json_schema(
      schema_generator=_StringEnumGenerateJsonSchema
  )
  json_schema_dict = _dereference_schema(json_schema_dict)
  json_schema_dict = _add_unevaluated_items_to_fixed_len_tuple_schema(
      json_schema_dict
  )
  return cast(
      dict[str, Any],
      _normalize_tuple_schema_for_genai_schema(json_schema_dict),
  )


def _is_builtin_primitive_or_compound(
    annotation: object,
) -> bool:
  return annotation in _py_builtin_type_to_schema_type


def _raise_for_any_of_if_mldev(schema: types.Schema) -> None:
  if schema.any_of:
    raise ValueError(
        'AnyOf is not supported in function declaration schema for Google AI.'
    )


def _update_for_default_if_mldev(schema: types.Schema) -> None:
  if schema.default is not None:
    # TODO: Remove this workaround once mldev supports default value.
    schema.default = None
    logger.warning(
        'Default value is not supported in function declaration schema for'
        ' Google AI.'
    )


def _raise_if_schema_unsupported(
    variant: GoogleLLMVariant, schema: types.Schema
) -> None:
  if variant == GoogleLLMVariant.GEMINI_API:
    _raise_for_any_of_if_mldev(schema)
    # _update_for_default_if_mldev(schema) # No need of this since GEMINI now supports default value


def _is_default_value_compatible(
    default_value: object, annotation: object
) -> bool:
  # None type is expected to be handled external to this function
  if annotation is Any:
    return True
  if _is_builtin_primitive_or_compound(annotation):
    return isinstance(default_value, cast(type, annotation))

  if (
      isinstance(annotation, _GenericAlias)
      or isinstance(annotation, typing_types.GenericAlias)
      or isinstance(annotation, typing_types.UnionType)
  ):
    origin: Any = get_origin(annotation)
    if origin in (Union, typing_types.UnionType):
      return any(
          _is_default_value_compatible(default_value, arg)
          for arg in get_args(annotation)
      )

    if origin is dict:
      return isinstance(default_value, dict)

    if origin is list:
      if not isinstance(default_value, list):
        return False
      # most tricky case, element in list is union type
      # need to apply any logic within all
      # see test case test_generic_alias_complex_array_with_default_value
      # a: typing.List[int | str | float | bool]
      # default_value: [1, 'a', 1.1, True]
      return all(
          any(
              _is_default_value_compatible(item, arg)
              for arg in get_args(annotation)
          )
          for item in default_value
      )

    if origin is tuple:
      if not isinstance(default_value, tuple):
        return False
      args = get_args(annotation)
      if len(args) == 2 and args[-1] is Ellipsis:
        return all(
            _is_default_value_compatible(item, args[0])
            for item in default_value
        )
      if len(args) != len(default_value):
        return False
      return all(
          _is_default_value_compatible(item, arg)
          for item, arg in zip(default_value, args)
      )

    if origin is Literal:
      return default_value in get_args(annotation)

  # return False for any other unrecognized annotation
  # let caller handle the raise
  return False


def _parse_schema_from_parameter(
    variant: GoogleLLMVariant, param: inspect.Parameter, func_name: str
) -> types.Schema:
  """parse schema from parameter.

  from the simplest case to the most complex case.
  """
  schema = types.Schema()
  default_value_error_msg = (
      f'Default value {param.default} of parameter {param} of function'
      f' {func_name} is not compatible with the parameter annotation'
      f' {param.annotation}.'
  )
  if _is_builtin_primitive_or_compound(param.annotation):
    if param.default is not inspect.Parameter.empty:
      if not _is_default_value_compatible(param.default, param.annotation):
        raise ValueError(default_value_error_msg)
      schema.default = param.default
    schema.type = _py_builtin_type_to_schema_type[param.annotation]
    _raise_if_schema_unsupported(variant, schema)
    return schema
  if isinstance(param.annotation, type) and issubclass(param.annotation, Enum):
    # `schema.type` is always STRING here, so every enum value must be a
    # string too. Use `json.dumps` rather than `str` for parity with
    # `_gemini_schema_util._sanitize_schema_type` (e.g. `bool` values serialize
    # as 'true'/'false' rather than 'True'/'False').
    schema.type = types.Type.STRING
    values = [e.value for e in param.annotation]

    schema.enum = [_render_enum_value(v, param.annotation) for v in values]
    if param.default is not inspect.Parameter.empty:
      default_value = (
          param.default.value
          if isinstance(param.default, Enum)
          else param.default
      )
      if default_value not in values:
        raise ValueError(default_value_error_msg)
      # Emit the member's own value, so `default` is always one of `enum`.
      schema.default = schema.enum[values.index(default_value)]
    _raise_if_schema_unsupported(variant, schema)
    return schema
  if (
      get_origin(param.annotation) in (Union, typing_types.UnionType)
      # only parse simple UnionType, example int | str | float | bool
      # complex types.UnionType will be invoked in raise branch
      and all(
          (_is_builtin_primitive_or_compound(arg) or arg is type(None))
          for arg in get_args(param.annotation)
      )
  ):
    schema.type = types.Type.OBJECT
    schema.any_of = []
    unique_types = set()
    for arg in get_args(param.annotation):
      if arg.__name__ == 'NoneType':  # Optional type
        schema.nullable = True
        continue
      schema_in_any_of = _parse_schema_from_parameter(
          variant,
          inspect.Parameter(
              'item', inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=arg
          ),
          func_name,
      )
      schema_key = schema_in_any_of.model_dump_json(exclude_none=True)
      if schema_key not in unique_types:
        schema.any_of.append(schema_in_any_of)
        unique_types.add(schema_key)
    if len(schema.any_of) == 1:  # param: list | None -> Array
      collapsed = schema.any_of[0]
      if schema.nullable:
        collapsed.nullable = True
      schema = collapsed
    if (
        param.default is not inspect.Parameter.empty
        and param.default is not None
    ):
      if not _is_default_value_compatible(param.default, param.annotation):
        raise ValueError(default_value_error_msg)
      schema.default = param.default
    _raise_if_schema_unsupported(variant, schema)
    return schema
  if (
      isinstance(param.annotation, _GenericAlias)
      or isinstance(param.annotation, typing_types.GenericAlias)
      or isinstance(param.annotation, typing_types.UnionType)
  ):
    origin: Any = get_origin(param.annotation)
    args = get_args(param.annotation)
    if origin is dict:
      schema.type = types.Type.OBJECT
      # args[1] is the value type of dict[K, V]. Untyped dictionaries (where
      # len(args) == 0) intentionally leave additional_properties unset.
      # Google AI has no such field on its declaration schema and rejects the
      # whole request when it is present, so there the value type is dropped
      # and the parameter is declared as a plain object.
      if len(args) == 2 and variant != GoogleLLMVariant.GEMINI_API:
        value_type = args[1]
        schema.additional_properties = _parse_schema_from_parameter(
            variant,
            inspect.Parameter(
                'value',
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                annotation=value_type,
            ),
            func_name,
        )
      if param.default is not inspect.Parameter.empty:
        if not _is_default_value_compatible(param.default, param.annotation):
          raise ValueError(default_value_error_msg)
        schema.default = param.default
      _raise_if_schema_unsupported(variant, schema)
      return schema
    if origin is Literal:
      if not all(isinstance(arg, str) for arg in args):
        raise ValueError(
            f'Literal type {param.annotation} must be a list of strings.'
        )
      schema.type = types.Type.STRING
      schema.enum = list(args)
      if param.default is not inspect.Parameter.empty:
        if not _is_default_value_compatible(param.default, param.annotation):
          raise ValueError(default_value_error_msg)
        schema.default = param.default
      _raise_if_schema_unsupported(variant, schema)
      return schema
    if origin is list:
      schema.type = types.Type.ARRAY
      schema.items = _parse_schema_from_parameter(
          variant,
          inspect.Parameter(
              'item',
              inspect.Parameter.POSITIONAL_OR_KEYWORD,
              annotation=args[0],
          ),
          func_name,
      )
      if param.default is not inspect.Parameter.empty:
        if not _is_default_value_compatible(param.default, param.annotation):
          raise ValueError(default_value_error_msg)
        schema.default = param.default
      _raise_if_schema_unsupported(variant, schema)
      return schema
    if origin is tuple:
      # A genai array schema only carries a single `items` type, so only
      # homogeneous tuples can be represented. `tuple[T, ...]` maps to an
      # unbounded array, while a fixed-length homogeneous tuple
      # (e.g. `tuple[T, T]`) additionally pins min_items/max_items to the
      # arity. Heterogeneous tuples (e.g. `tuple[str, int]`) cannot be
      # represented and intentionally raise so that from_function_with_options
      # routes them through the standard unsupported-parameter handling.
      fixed_length = None
      if len(args) == 2 and args[-1] is Ellipsis:
        item_annotation = args[0]
      elif args and all(arg == args[0] for arg in args):
        item_annotation = args[0]
        fixed_length = len(args)
      else:
        raise ValueError(
            f'Tuple type {param.annotation} must use one repeated item type.'
        )
      schema.type = types.Type.ARRAY
      schema.items = _parse_schema_from_parameter(
          variant,
          inspect.Parameter(
              'item',
              inspect.Parameter.POSITIONAL_OR_KEYWORD,
              annotation=item_annotation,
          ),
          func_name,
      )
      if fixed_length is not None:
        schema.min_items = fixed_length
        schema.max_items = fixed_length
      if param.default is not inspect.Parameter.empty:
        if not _is_default_value_compatible(param.default, param.annotation):
          raise ValueError(default_value_error_msg)
        schema.default = param.default
      _raise_if_schema_unsupported(variant, schema)
      return schema
    if origin in (Union, typing_types.UnionType):
      schema.any_of = []
      schema.type = types.Type.OBJECT
      unique_types = set()
      for arg in args:
        if arg.__name__ == 'NoneType':  # Optional type
          schema.nullable = True
          continue
        schema_in_any_of = _parse_schema_from_parameter(
            variant,
            inspect.Parameter(
                'item',
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                annotation=arg,
            ),
            func_name,
        )
        if (
            len(param.annotation.__args__) == 2
            and type(None) in param.annotation.__args__
        ):  # Optional type
          for optional_arg in param.annotation.__args__:
            if (
                hasattr(optional_arg, '__origin__')
                and optional_arg.__origin__ is list
            ):
              # Optional type with list, for example Optional[list[str]]
              schema.items = schema_in_any_of.items
        schema_key = schema_in_any_of.model_dump_json(exclude_none=True)
        if schema_key not in unique_types:
          schema.any_of.append(schema_in_any_of)
          unique_types.add(schema_key)
      if len(schema.any_of) == 1:  # param: Union[List, None] -> Array
        collapsed = schema.any_of[0]
        if schema.nullable:
          collapsed.nullable = True
        schema = collapsed
      if (
          param.default is not None
          and param.default is not inspect.Parameter.empty
      ):
        if not _is_default_value_compatible(param.default, param.annotation):
          raise ValueError(default_value_error_msg)
        schema.default = param.default
      _raise_if_schema_unsupported(variant, schema)
      return schema
      # all other generic alias will be invoked in raise branch
  if (
      inspect.isclass(param.annotation)
      # for user defined class, we only support pydantic model
      and issubclass(param.annotation, pydantic.BaseModel)
  ):
    if (
        param.default is not inspect.Parameter.empty
        and param.default is not None
    ):
      schema.default = param.default
    schema.type = types.Type.OBJECT
    schema.properties = {}
    for field_name, field_info in param.annotation.model_fields.items():
      schema.properties[field_name] = _parse_schema_from_parameter(
          variant,
          inspect.Parameter(
              field_name,
              inspect.Parameter.POSITIONAL_OR_KEYWORD,
              annotation=field_info.annotation,
          ),
          func_name,
      )

    required_fields = [
        field_name
        for field_name, field_info in param.annotation.model_fields.items()
        if field_info.is_required()
    ]
    if required_fields:
      schema.required = required_fields
    _raise_if_schema_unsupported(variant, schema)
    return schema

  if inspect.isclass(param.annotation) and issubclass(
      param.annotation, ToolContext
  ):
    raise ValueError(
        '`ToolContext` parameter must be named as `tool_context`. Found'
        f' `{param.name}` instead in function `{func_name}`.'
    )
  if param.annotation is None:
    # https://swagger.io/docs/specification/v3_0/data-models/data-types/#null
    # null is not a valid type in schema, use object instead.
    schema.type = types.Type.OBJECT
    schema.nullable = True
    _raise_if_schema_unsupported(variant, schema)
    return schema
  raise ValueError(
      f'Failed to parse the parameter {param} of function {func_name} for'
      ' automatic function calling. Automatic function calling works best with'
      ' simpler function signature schema, consider manually parsing your'
      f' function declaration for function {func_name}.'
  )


def _get_required_fields(schema: types.Schema) -> list[str]:
  if not schema.properties:
    return []
  return [
      field_name
      for field_name, field_schema in schema.properties.items()
      if not field_schema.nullable and field_schema.default is None
  ]
