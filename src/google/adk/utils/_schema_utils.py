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

"""General schema utilities.

This module is for ADK internal use only.
Please do not rely on the implementation details.
"""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
import copy
import dataclasses
import datetime
from enum import Enum
import inspect
import json
import logging
import re
from types import UnionType
from typing import Any
from typing import cast
from typing import get_args
from typing import get_origin
from typing import TYPE_CHECKING
from typing import Union

from google.genai import types
from pydantic import AliasChoices
from pydantic import AliasPath
from pydantic import BaseModel
from pydantic import RootModel
from pydantic import TypeAdapter
from pydantic import ValidationInfo
from pydantic import ValidatorFunctionWrapHandler
from pydantic.fields import FieldInfo
from typing_extensions import Annotated
from typing_extensions import TypeGuard

from . import _json_utils
from .content_utils import extract_text_from_content

if TYPE_CHECKING:
  from ..models.llm_request import LlmRequest

logger = logging.getLogger("google_adk." + __name__)

# Use SchemaUnion from google.genai.types to support all schema types
# that the underlying API supports.
SchemaType = types.SchemaUnion
"""Type for schema fields (e.g., output_schema, input_schema).

Supports all schema types that the underlying Google GenAI API supports:
  - type[BaseModel]: A pydantic model class (e.g., MySchema)
  - GenericAlias: Generic types like list[str], list[MySchema], dict[str, int]
  - dict: Raw dict schemas
  - Schema: Google's Schema type
"""


def _has_dict_and_genai_schema(annotation: object) -> bool:
  """Returns whether annotation unions an untyped dict with types.Schema."""
  stack = [annotation]
  has_dict = False
  has_schema = False
  while stack:
    item = stack.pop()
    origin = get_origin(item)
    if origin in (Union, UnionType):
      stack.extend(get_args(item))
    elif origin is Annotated and item == SchemaType:
      stack.append(get_args(item)[0])
    elif item is dict or (
        origin is dict and get_args(item) in ((), (Any, Any))
    ):
      has_dict = True
    elif item is types.Schema:
      has_schema = True
  return has_dict and has_schema


def _has_only_schema_type_metadata(metadata: Sequence[object]) -> bool:
  """Returns whether field metadata adds no constraints beyond SchemaType."""
  if not metadata:
    return True
  return (
      get_origin(SchemaType) is Annotated
      and tuple(metadata) == get_args(SchemaType)[1:]
  )


def _has_inner_field_validator(cls: type[BaseModel], field_name: str) -> bool:
  """Returns whether cls runs another field_validator inside this wrap."""
  for decorator in cls.__pydantic_decorators__.field_validators.values():
    if (
        field_name not in decorator.info.fields
        and "*" not in decorator.info.fields
    ):
      continue
    if (
        getattr(decorator.func, "__func__", decorator.func)
        is validate_schema_field
    ):
      return False
    return True
  return False


def validate_schema_field(
    cls: type[BaseModel],
    value: object,
    handler: ValidatorFunctionWrapHandler,
    info: ValidationInfo,
) -> object:
  """Workaround for genai's CaseInSensitiveEnum raising AttributeError on lists.

  Runs Pydantic's normal validator first and falls back to a dict copy only
  when a Mapping triggers AttributeError on an unconstrained SchemaType field.
  Remove once google-genai guards CaseInSensitiveEnum._missing_ against
  non-string values across supported releases.

  Args:
    cls: The Pydantic model class being validated.
    value: Raw input value for the schema field.
    handler: Pydantic's inner field validator.
    info: Pydantic validation info identifying the field being validated.

  Returns:
    The validated schema value or a dict copy on the enum AttributeError.
  """
  try:
    return handler(value)
  except AttributeError as exc:
    if exc.name not in ("upper", "lower") or isinstance(exc.obj, str):
      raise
    is_strict = bool(info.config and info.config.get("strict"))
    if (
        isinstance(value, Mapping)
        and (isinstance(value, dict) or not is_strict)
        and info.field_name is not None
        and not _has_inner_field_validator(cls, info.field_name)
    ):
      field = cls.model_fields[info.field_name]
      if _has_only_schema_type_metadata(
          field.metadata
      ) and _has_dict_and_genai_schema(field.annotation):
        return dict(value)
    raise


def is_type_schema(schema: SchemaType) -> TypeGuard[type[object]]:
  """Check if the schema is a Python type rather than a JSON schema.

  Python types include classes and type expressions such as ``list[str]`` or
  ``int | None``, which is what ``TypeAdapter`` accepts. Anything other than a
  ``dict`` or ``types.Schema``, including a ``str``, returns ``True``, so this
  is not a safety check for untrusted or event-supplied schemas before
  ``TypeAdapter``.

  Args:
    schema: The schema to check.

  Returns:
    False if schema is a dict or ``types.Schema``, True otherwise.
  """
  return not isinstance(schema, (dict, types.Schema))


def is_basemodel_schema(schema: SchemaType) -> bool:
  """Check if the schema is a BaseModel type (not a generic alias).

  Args:
    schema: The schema to check.

  Returns:
    True if schema is a BaseModel class, False otherwise.
  """
  if get_origin(schema) is Annotated:
    schema = get_args(schema)[0]
  return isinstance(schema, type) and issubclass(schema, BaseModel)


def is_list_of_basemodel(
    schema: SchemaType,
) -> TypeGuard[type[list[BaseModel]]]:
  """Check if a schema represents a list of BaseModel objects.

  Args:
    schema: The schema to check.

  Returns:
    True if schema is list[SomeBaseModel], False otherwise.
  """
  if get_origin(schema) is Annotated:
    schema = get_args(schema)[0]

  origin = get_origin(schema)
  if origin is not list:
    return False

  args = get_args(schema)
  if not args:
    return False

  inner_type = args[0]
  if get_origin(inner_type) is Annotated:
    inner_type = get_args(inner_type)[0]
  return isinstance(inner_type, type) and issubclass(inner_type, BaseModel)


def get_list_inner_type(schema: SchemaType) -> type[BaseModel] | None:
  """Get the inner BaseModel type from a list[BaseModel] schema.

  Args:
    schema: The schema (expected to be list[SomeBaseModel]).

  Returns:
    The inner BaseModel type, or None if not a list of BaseModel.
  """
  if not is_list_of_basemodel(schema):
    return None

  if get_origin(schema) is Annotated:
    schema = get_args(schema)[0]

  args = get_args(schema)
  inner_type = args[0]
  if get_origin(inner_type) is Annotated:
    inner_type = get_args(inner_type)[0]
  # is_list_of_basemodel verified inner_type is a BaseModel subclass.
  return cast(type[BaseModel], inner_type)


def _is_dataclass_type(annotation: object) -> bool:
  """Returns True if the annotation is a dataclass class, stdlib or Pydantic."""
  return inspect.isclass(annotation) and dataclasses.is_dataclass(annotation)


def _get_list_dataclass_inner_type(annotation: object) -> type | None:
  """Returns T from a list[T] annotation where T is a dataclass, else None."""
  if get_origin(annotation) is Annotated:
    annotation = get_args(annotation)[0]
  if get_origin(annotation) is not list:
    return None
  args = get_args(annotation)
  if not args:
    return None
  inner_type = args[0]
  if get_origin(inner_type) is Annotated:
    inner_type = get_args(inner_type)[0]
  return inner_type if _is_dataclass_type(inner_type) else None


def schema_to_json_schema(schema: SchemaType) -> dict[str, Any]:
  """Converts a SchemaType to a JSON Schema dict.

  Args:
    schema: The schema to convert.

  Returns:
    A JSON Schema dict representation of the schema.
  """
  if isinstance(schema, dict):
    return schema
  if is_type_schema(schema):
    return TypeAdapter(schema).json_schema()
  # dict returned above; is_type_schema is False only for dict or types.Schema.
  json_schema = cast(types.Schema, schema).model_dump(
      by_alias=True, exclude_none=True, mode="json"
  )
  # Keeps nullable: workflow resume validation reads a string type.
  lowercase_schema_types(json_schema, convert_nullable=False)
  return json_schema


def _json_schema_equal(left: object, right: object) -> bool:
  """Compares JSON values, keeping booleans distinct from numbers."""
  if isinstance(left, bool) or isinstance(right, bool):
    return type(left) is type(right) and left == right
  if isinstance(left, list) and isinstance(right, list):
    return len(left) == len(right) and all(
        _json_schema_equal(a, b) for a, b in zip(left, right)
    )
  if isinstance(left, dict) and isinstance(right, dict):
    return left.keys() == right.keys() and all(
        _json_schema_equal(left[key], right[key]) for key in left
    )
  return left == right


def lowercase_schema_types(
    value: object, *, convert_nullable: bool = True
) -> None:
  """Normalizes GenAI type names and nullability for JSON Schema, in place.

  Only schema keywords are traversed; default and example values remain data.
  Nullable typed schemas use type lists, keeping subschemas and references at
  their original paths. Applicators that can reject null need a union instead.

  Args:
    value: A JSON Schema dict, or a list of them. Mutated in place.
    convert_nullable: Whether to convert nullable to JSON Schema unions. Set to
      False for Gemini schemas, which natively support nullable.
  """
  if isinstance(value, list):
    for item in value:
      lowercase_schema_types(item, convert_nullable=convert_nullable)
    return
  if not isinstance(value, dict):
    return

  for key in (
      "$defs",
      "definitions",
      "defs",
      "dependentSchemas",
      "patternProperties",
      "properties",
  ):
    children = value.get(key)
    if isinstance(children, dict):
      for child in children.values():
        lowercase_schema_types(child, convert_nullable=convert_nullable)
  for key in (
      "additionalItems",
      "additionalProperties",
      "additional_properties",
      "contains",
      "else",
      "if",
      "items",
      "not",
      "propertyNames",
      "then",
      "unevaluatedItems",
      "unevaluatedProperties",
      "allOf",
      "all_of",
      "anyOf",
      "any_of",
      "oneOf",
      "one_of",
      "prefixItems",
  ):
    lowercase_schema_types(value.get(key), convert_nullable=convert_nullable)

  schema_type = value.get("type")
  if isinstance(schema_type, str):
    value["type"] = schema_type.lower()
  elif isinstance(schema_type, list):
    value["type"] = [
        item.lower() if isinstance(item, str) else item for item in schema_type
    ]

  if not convert_nullable or value.pop("nullable", False) is not True:
    return

  # Widen type/enum in place, preserving properties, items and their descendants
  # as JSON Pointer targets even when applicators also need a null alternative.
  if "type" in value:
    schema_type = value["type"]
    if isinstance(schema_type, str):
      value["type"] = (
          [schema_type, "null"] if schema_type != "null" else ["null"]
      )
    elif isinstance(schema_type, list) and "null" not in schema_type:
      schema_type.append("null")
  if "const" in value:
    constant = value.pop("const")
    value["enum"] = (
        [constant]
        if "enum" not in value
        or any(_json_schema_equal(constant, item) for item in value["enum"])
        else []
    )
  if "enum" in value and not any(
      _json_schema_equal(None, item) for item in value["enum"]
  ):
    value["enum"].append(None)

  # Only applicators/references can still reject null. Move those constraints
  # into a union, leaving all other keywords and subschemas at their old paths.
  union_keys = (
      "$ref",
      "$dynamicRef",
      "allOf",
      "all_of",
      "oneOf",
      "one_of",
      "not",
      "if",
      "then",
      "else",
  )
  needs_union = any(key in value for key in union_keys) or (
      "type" in value and any(key in value for key in ("anyOf", "any_of"))
  )
  if needs_union:
    constraints = {
        key: value.pop(key)
        for key in (*union_keys, "anyOf", "any_of")
        if key in value
    }
    value["anyOf"] = [constraints, {"type": "null"}]
  elif "type" not in value:
    for key in ("anyOf", "any_of"):
      if key in value:
        value[key].append({"type": "null"})
    # Untyped type-specific keywords already accept null.


def enforce_strict_openai_schema(schema: dict[str, Any]) -> None:
  """Recursively transforms a JSON schema for OpenAI strict structured outputs.

  OpenAI strict mode requires:
  1. additionalProperties: false on all object schemas (including nested/$defs).
  2. All properties listed in 'required' (no optional omissions).
  3. $ref nodes must have no sibling keywords (e.g., no 'description' next to
     '$ref').

  This function mutates the schema dict in place.

  Args:
    schema: A JSON schema dictionary to transform.
  """
  if not isinstance(schema, dict):
    return

  # A root $ref beside $defs (Pydantic's form for a recursive model) is
  # inlined, so the root is an object and the $defs it points to are kept.
  # Root keys win over the definition's; `seen` stops a cyclic $ref chain.
  defs = schema.get("$defs")
  seen: set[str] = set()
  while isinstance(defs, dict):
    ref = schema.get("$ref")
    if not isinstance(ref, str) or not ref.startswith("#/$defs/"):
      break
    name = ref.removeprefix("#/$defs/")
    target = defs.get(name)
    if name in seen or not isinstance(target, dict):
      break
    seen.add(name)
    del schema["$ref"]
    for key, value in copy.deepcopy(target).items():
      schema.setdefault(key, value)

  # Strip sibling keywords from $ref nodes (OpenAI rejects them).
  if "$ref" in schema:
    for key in list(schema.keys()):
      if key != "$ref":
        del schema[key]
    return

  # Ensure all object schemas have additionalProperties: false and list every
  # property as required.
  schema_type = schema.get("type")
  is_object = schema_type == "object" or (
      isinstance(schema_type, list) and "object" in schema_type
  )
  if is_object and "properties" in schema:
    schema["additionalProperties"] = False
    schema["required"] = sorted(schema["properties"].keys())

  # Recurse into $defs (Pydantic's nested model definitions).
  for defn in schema.get("$defs", {}).values():
    enforce_strict_openai_schema(defn)

  # Recurse into property schemas.
  for prop in schema.get("properties", {}).values():
    enforce_strict_openai_schema(prop)

  # Recurse into combinators.
  for key in ("anyOf", "oneOf", "allOf"):
    for item in schema.get(key, []):
      enforce_strict_openai_schema(item)

  # Recurse into array item schemas.
  if "items" in schema and isinstance(schema["items"], dict):
    enforce_strict_openai_schema(schema["items"])


_SCHEMA_TYPE_TO_LABEL = {
    "object": "a JSON object",
    "array": "a JSON array",
    "string": "a string",
    "number": "a number",
    "integer": "an integer",
    "boolean": "a boolean",
    "null": "a null value",
}


def append_response_schema_to_description(
    description: str,
    function_declaration: types.FunctionDeclaration,
    *,
    schema_to_dict: Callable[[types.Schema], dict[str, Any]] | None = None,
    max_length: int | None = None,
    fenced: bool = False,
) -> str:
  """Appends a rendering of the function's output schema to its description.

  For model APIs whose tool definitions have no field for a tool's result
  schema. The description is returned unchanged when there is no output schema,
  when the schema carries no structure beyond its type, when it cannot be
  serialized, or when the result would exceed `max_length`.

  Untrusted declarations stay fenced: when the description ends with
  `UNTRUSTED_TOOL_DESCRIPTION_END`, the schema is inserted inside that fence;
  otherwise, when `fenced` is set or the description or the schema contains
  `UNTRUSTED_TOOL_DESCRIPTION_BEGIN`, the schema gets a fence of its own.

  Args:
    description: The original tool description.
    function_declaration: The declaration to read the output schema from.
      `response_json_schema` takes precedence over `response`.
    schema_to_dict: Converts a `types.Schema` to a JSON Schema dict. Defaults to
      `schema_to_json_schema`.
    max_length: The provider's ceiling on tool description length, or None for
      no ceiling.
    fenced: Whether the tool is untrusted (e.g. an MCP tool), so the schema is
      fenced even when the description is empty.

  Returns:
    The description, with the rendered output schema added when one exists
    and fits.
  """
  # Imported here: _fencing imports events, which import this module.
  from ..flows.llm_flows.context import _fencing  # pylint: disable=g-import-not-at-top

  begin_marker = _fencing.UNTRUSTED_TOOL_DESCRIPTION_BEGIN
  end_marker = _fencing.UNTRUSTED_TOOL_DESCRIPTION_END
  try:
    rendered = _render_response_schema(
        function_declaration, schema_to_dict or schema_to_json_schema
    )
  except (TypeError, ValueError) as e:
    logger.debug(
        "Omitting output schema for tool %s: cannot serialize it: %s",
        function_declaration.name,
        e,
    )
    return description
  if rendered is None:
    return description
  schema_type, raw_schema = rendered

  schema_fenced = begin_marker in raw_schema
  if schema_fenced:
    # The whole schema gets fenced below, so ADK's own per-property fences
    # (from fence_schema_descriptions) are redundant; drop them rather than
    # eliding them into placeholders.
    raw_schema = raw_schema.replace(f"{begin_marker}\\n", "").replace(
        f"\\n{end_marker}", ""
    )
  suffix = _fencing.elide_tool_description_markers(
      f"Returns {_schema_type_label(schema_type)} conforming to this schema:"
      f" {raw_schema}"
  )
  stripped_description = description.rstrip()
  if stripped_description.endswith(end_marker):
    candidate = (
        f"{stripped_description[:-len(end_marker)]}{suffix}\n{end_marker}"
    )
  elif fenced or schema_fenced or begin_marker in description:
    fenced_suffix = _fencing.fence_tool_description(suffix)
    candidate = (
        f"{description}\n{fenced_suffix}" if description else fenced_suffix
    )
  elif description:
    candidate = f"{description}\n{suffix}"
  else:
    candidate = suffix
  if max_length is not None and len(candidate) > max_length:
    logger.debug(
        "Omitting output schema for tool %s: rendered description length %d"
        " exceeds limit %d",
        function_declaration.name,
        len(candidate),
        max_length,
    )
    return description
  return candidate


def fenced_tool_names(llm_request: LlmRequest) -> frozenset[str]:
  """Returns the names of tools whose declarations are fenced as untrusted."""
  names = getattr(llm_request, "_fenced_tool_names", None)
  return frozenset(names) if isinstance(names, set) else frozenset()


# Anchored, linear-time removal of an optional leading language tag
# (e.g. the "json" in ```json). No overlapping whitespace quantifiers,
# so it cannot backtrack catastrophically.
_FENCE_LANG_RE = re.compile(r"^[A-Za-z0-9_]*[ \t]*\n?")


def _strip_json_code_fence(json_text: str) -> str:
  """Removes a markdown code fence wrapping the entire JSON payload, if present.

  A model asked for structured output occasionally wraps it in a
  ```json ... ``` fence, most often when tools are configured alongside an
  output schema and the schema constraint becomes best-effort. Well-formed JSON
  never starts with a fence, so this is a no-op on valid input.
  """
  stripped = json_text.strip()
  # NOTE: do NOT use a single regex such as r"```\w*\s*(.*?)\s*```" here.
  # Its overlapping whitespace quantifiers (leading \s*, the DOTALL-lazy
  # (.*?), and the trailing \s*) make re.fullmatch backtrack in O(n^3) on an
  # unclosed fence whose body is whitespace -- a ReDoS reachable from
  # (attacker-influenced) model output. Use O(n) string operations instead.
  if (
      len(stripped) >= 6
      and stripped.startswith("```")
      and stripped.endswith("```")
  ):
    inner = stripped[3:-3]
    inner = _FENCE_LANG_RE.sub("", inner, count=1)
    return inner.strip()
  return json_text


def dump_model(model: BaseModel) -> Any:
  """Dumps a model, omitting ``None`` only if it is a model field's default."""
  dumped = model.model_dump(exclude_none=True)
  if _dropped_non_default_none(model, dumped):
    excluded = _default_none_exclude(model, dumped)
    full = (
        model.model_dump(exclude=excluded) if excluded else model.model_dump()
    )
    _restore_none(model, dumped, full)
  return dumped


def _dropped_non_default_none(value: Any, dumped: Any) -> bool:
  """Whether ``dumped`` lacks a ``None`` in ``value`` that is not a default."""
  if isinstance(value, RootModel):
    return _dropped_non_default_none(value.root, dumped)
  if isinstance(value, BaseModel) and isinstance(dumped, dict):
    values = vars(value)
    for name, field in type(value).model_fields.items():
      if field.exclude:
        continue
      item = values.get(name)
      if item is None:
        if field.default is not None:
          return True
      elif _dropped_non_default_none(
          item, dumped.get(name, dumped.get(field.serialization_alias))
      ):
        return True
    return False
  if isinstance(value, (list, tuple)) and isinstance(dumped, (list, tuple)):
    return any(map(_dropped_non_default_none, value, dumped))
  if isinstance(value, dict) and isinstance(dumped, dict):
    return any(
        _dropped_non_default_none(item, dumped.get(key))
        for key, item in value.items()
    )
  return False


def _default_none_exclude(value: Any, dumped: Any) -> dict[Any, Any] | None:
  """Builds a ``model_dump(exclude=...)`` map for default-``None`` fields."""
  if isinstance(value, RootModel):
    return _default_none_exclude(value.root, dumped)
  if isinstance(value, BaseModel) and isinstance(dumped, dict):
    values = vars(value)
    excluded: dict[Any, Any] = {}
    for name, field in type(value).model_fields.items():
      if field.exclude:
        continue
      item = values.get(name)
      if item is None:
        if field.default is None:
          excluded[name] = True
      elif sub := _default_none_exclude(
          item, dumped.get(name, dumped.get(field.serialization_alias))
      ):
        excluded[name] = sub
    return excluded or None
  if isinstance(value, (list, tuple)) and isinstance(dumped, (list, tuple)):
    return {
        i: sub
        for i, (item, d_item) in enumerate(zip(value, dumped))
        if (sub := _default_none_exclude(item, d_item))
    } or None
  if isinstance(value, dict) and isinstance(dumped, dict):
    # Pydantic treats "__all__" in exclude maps as a wildcard over all entries.
    return {
        k: sub
        for k, item in value.items()
        if k != "__all__"
        and k in dumped
        and (sub := _default_none_exclude(item, dumped[k]))
    } or None
  return None


def _restore_none(value: Any, dumped: Any, full: Any) -> None:
  """Adds to ``dumped`` each ``None`` in ``full`` that is not a default."""
  if isinstance(value, RootModel):
    _restore_none(value.root, dumped, full)
  elif (
      isinstance(value, BaseModel)
      and isinstance(dumped, dict)
      and isinstance(full, dict)
  ):
    values = vars(value)
    for name, field in type(value).model_fields.items():
      key = name if name in full else field.serialization_alias
      if key in dumped and key in full:
        _restore_none(values.get(name), dumped[key], full[key])
      elif (
          key in full and field.default is not None and values.get(name) is None
      ):
        dumped[key] = full[key]
    in_dump_order = {key: dumped.pop(key) for key in full if key in dumped}
    dumped.update(in_dump_order)
  elif (
      isinstance(value, (list, tuple))
      and isinstance(dumped, (list, tuple))
      and isinstance(full, (list, tuple))
  ):
    for item, dumped_item, full_item in zip(value, dumped, full):
      _restore_none(item, dumped_item, full_item)
  elif (
      isinstance(value, dict)
      and isinstance(dumped, dict)
      and isinstance(full, dict)
  ):
    for key, item in value.items():
      if key in dumped and key in full:
        _restore_none(item, dumped[key], full[key])


def validate_schema(schema: SchemaType, json_text: str) -> Any:
  """Validate JSON text against a schema and return the result.

  Args:
    schema: The schema to validate against.
    json_text: The JSON text to validate.

  Returns:
    The validated result. Type depends on the schema:
      - dict for BaseModel
      - list of dicts for list[BaseModel]
      - raw value for other schema types (list[str], dict, etc.)
  """
  json_text = _strip_json_code_fence(json_text)

  if is_basemodel_schema(schema):
    # For regular BaseModel, use model_validate_json
    if get_origin(schema) is Annotated:
      schema = get_args(schema)[0]
    # is_basemodel_schema verified schema is now a BaseModel subclass.
    model = cast(type[BaseModel], schema)
    return dump_model(model.model_validate_json(json_text))
  elif is_list_of_basemodel(schema):
    # For list[BaseModel], use TypeAdapter to validate
    type_adapter: TypeAdapter[list[BaseModel]] = TypeAdapter(schema)
    validated = type_adapter.validate_json(json_text)
    return [dump_model(item) for item in validated]
  else:
    # For other schema types (list[str], dict, Schema, etc.),
    return _json_utils.safe_json_loads(json_text, context="schema value")


def _strip_annotated(tp: Any) -> Any:
  """Returns the underlying type of an ``Annotated`` type, else ``tp``."""
  return get_args(tp)[0] if get_origin(tp) is Annotated else tp


def annotation_expects_str(annotated_type: Any) -> bool:
  """Returns True if the annotation expects ``str`` rather than JSON data."""
  annotated_type = _strip_annotated(annotated_type)
  if annotated_type is str:
    return True
  if get_origin(annotated_type) in (Union, UnionType):
    args = [_strip_annotated(a) for a in get_args(annotated_type)]
    return any(annotation_expects_str(a) for a in args) and all(
        annotation_expects_str(a)
        or a is type(None)
        or (isinstance(a, type) and issubclass(a, types.Content))
        for a in args
    )
  return False


def annotation_accepts_content(annotated_type: Any) -> bool:
  """Returns True if the annotation accepts ``types.Content`` as-is."""
  annotated_type = _strip_annotated(annotated_type)
  if annotated_type in (Any, object, types.Content):
    return True
  if isinstance(annotated_type, type) and issubclass(
      annotated_type, types.Content
  ):
    return True
  if get_origin(annotated_type) in (Union, UnionType):
    return any(annotation_accepts_content(a) for a in get_args(annotated_type))
  return False


def _unwrap_content_payload(
    content: types.Content,
    annotation: Any = None,
    *,
    fan_out_list: bool = False,
) -> Any:
  """Unwraps non-thought text or parsed JSON from ``types.Content``."""
  if not fan_out_list and annotation_expects_str(annotation):
    return extract_text_from_content(content)
  if not (
      fan_out_list and _strip_annotated(annotation) in (Any, object)
  ) and annotation_accepts_content(annotation):
    return content
  if fan_out_list and (
      not content.parts or any(p.text is None for p in content.parts)
  ):
    return content

  text_str = extract_text_from_content(content)
  try:
    # Kept as json.loads: the surrounding except json.JSONDecodeError
    # distinguishes decode failure from schema validation failure.
    parsed = json.loads(text_str)
  except json.JSONDecodeError:
    return text_str
  if (
      fan_out_list
      and not isinstance(parsed, list)
      and annotation_expects_str(annotation)
  ):
    return text_str
  return parsed


def validate_node_data(
    schema: SchemaType | None,
    data: Any,
    *,
    preserve_content: bool = False,
) -> Any:
  """Validates and sanitizes node input or output data against a schema."""
  if data is None or schema is None:
    return data

  if not is_type_schema(schema):
    return data

  def _to_serializable(val: Any) -> Any:
    if isinstance(val, BaseModel):
      return dump_model(val)
    if isinstance(val, list):
      return [_to_serializable(item) for item in val]
    if isinstance(val, dict):
      return {k: _to_serializable(v) for k, v in val.items()}
    return val

  def _validate_python_object(val: Any) -> Any:
    # by_name accepts data a model dumped by field name, e.g. AgentTool input.
    validated: Any = TypeAdapter(schema).validate_python(val, by_name=True)
    return _to_serializable(validated)

  if isinstance(data, types.Content):
    payload = _unwrap_content_payload(data, schema)
    if payload is data:
      return _validate_python_object(data)
    validated_payload = (
        payload if schema is str else _validate_python_object(payload)
    )

    if not preserve_content:
      return validated_payload

    # Re-wrap in Content
    new_parts = [p for p in data.parts if not p.text] if data.parts else []
    new_parts.append(
        types.Part(
            text=json.dumps(validated_payload)
            if not isinstance(validated_payload, str)
            else validated_payload
        )
    )
    return types.Content(role=data.role, parts=new_parts)

  # If data is a string (but not wrapped in Content)
  if isinstance(data, str):
    if schema is str:
      return data
    return _validate_python_object(data)

  # For any other Python object (dict, BaseModel instance, etc.)
  return _validate_python_object(data)


def _find_enum_member(enum_type: type[Enum], value: object) -> Enum | None:
  """Returns the member of enum_type that value stands for, or None."""
  try:
    # Looking up a member returns the member itself.
    return enum_type(value)
  except (ValueError, TypeError):
    pass
  # Without json_schema_for_func_decl the declaration renders non-str values
  # with json.dumps, so the model sends that back.
  if isinstance(value, str):
    for candidate in enum_type:
      if isinstance(candidate.value, str):
        continue
      try:
        if json.dumps(candidate.value) == value:
          return candidate
      except TypeError:
        continue
  return None


# Types the declaration describes as an ISO 8601 string.
_ISO_8601_TYPES = (
    datetime.datetime,
    datetime.date,
    datetime.time,
    datetime.timedelta,
)


def preprocess_args(
    args: dict[str, Any],
    signature: inspect.Signature | None,
    type_hints: dict[str, Any] | None = None,
) -> dict[str, Any]:
  """Preprocess and convert incoming argument dictionary before invocation.

  Converts dictionary values to Pydantic model instances where the function
  signature expects a BaseModel subclass, an Optional or list of one, and to
  dataclass instances (stdlib or Pydantic) where it expects a dataclass, an
  Optional or list of one. Also converts raw values to the member where it
  expects an Enum, Optional[Enum] or list[Enum], ISO 8601 strings to the value
  where it expects a datetime, date, time or timedelta, and integral floats to
  int where it expects int or list[int].

  Args:
    args: The incoming argument dictionary to preprocess.
    signature: The inspected Signature of the target callable, or None if
      unintrospectable.
    type_hints: Optional cached type hints dictionary for the callable.

  Returns:
    A copy of args with applicable values converted to Pydantic model
    instances, dataclass instances, Enum members, dates and times, or ints.
  """
  converted_args = args.copy()
  if signature is None:
    return converted_args

  if type_hints is None:
    type_hints = {}

  for param_name, param in signature.parameters.items():
    if param_name in args:
      target_type = type_hints.get(param_name, param.annotation)
      if get_origin(target_type) is Annotated:
        # On the resolved path, get_type_hints strips Annotated. This branch only
        # fires on the fallback (e.g. unresolvable forward refs / NameError) where
        # target_type comes from param.annotation. Strip Annotated to get the raw type.
        target_type = get_args(target_type)[0]
      if target_type != inspect.Parameter.empty:
        origin = get_origin(target_type)
        if origin is Union or origin is UnionType:
          union_args = get_args(target_type)
          # Find the non-None type in Optional[T] (which is Union[T, None]).
          # Handle Optional[Annotated[...]]
          non_none_types = [
              get_args(arg)[0] if get_origin(arg) is Annotated else arg
              for arg in union_args
              if arg is not type(None)
          ]
          if len(non_none_types) == 1:
            target_type = non_none_types[0]
            origin = get_origin(target_type)
          elif len(non_none_types) > 1 and all(
              inspect.isclass(t) and issubclass(t, BaseModel)
              for t in non_none_types
          ):
            if args[param_name] is None or isinstance(
                args[param_name], tuple(non_none_types)
            ):
              continue
            try:
              converted_args[param_name] = TypeAdapter(
                  target_type
              ).validate_python(args[param_name])
            except Exception as e:
              logger.warning(
                  "Failed to convert argument '%s' to %s: %s",
                  param_name,
                  target_type,
                  e,
              )
            continue

        # The declaration lists the enum's values, so the model sends a value
        # back. Look up the member so the function gets the Enum it declared.
        if inspect.isclass(target_type) and issubclass(target_type, Enum):
          value = args[param_name]
          if value is not None and not isinstance(value, target_type):
            member = _find_enum_member(target_type, value)
            if member is None:
              logger.warning(
                  "Argument '%s' is not a value of enum %s: %r; passing it"
                  " through unchanged.",
                  param_name,
                  target_type.__name__,
                  value,
              )
            else:
              converted_args[param_name] = member
          continue

        # The declaration describes these types as ISO 8601 strings, so the
        # model sends a string back. Parse it into the declared type. Only the
        # scalar and Optional forms are parsed; a list of them is left as is.
        if target_type in _ISO_8601_TYPES:
          if isinstance(args[param_name], str):
            try:
              converted_args[param_name] = TypeAdapter(
                  target_type
              ).validate_python(args[param_name])
            except Exception as e:
              logger.warning(
                  "Failed to convert argument '%s' to %s: %s; passing it"
                  " through unchanged.",
                  param_name,
                  target_type.__name__,
                  e,
              )
          continue

        # Some session stores persist call args as a proto `Struct`, whose
        # only number type is double, so an int comes back as a float.
        if target_type is int and type(args[param_name]) is float:
          if args[param_name].is_integer():
            converted_args[param_name] = int(args[param_name])
          else:
            logger.warning(
                "Argument '%s' is typed int but got non-integral %r; passing it"
                " through unchanged.",
                param_name,
                args[param_name],
            )
          continue

        # The same round-trip turns every element of a list[int] argument
        # into a float, so coerce integral elements back as well. Only
        # concrete list[int] is coerced here; other int containers are not.
        # TODO: Consolidate ad-hoc container coercion once
        # FUNCTION_TOOL_ARG_VALIDATION graduates.
        if (
            get_origin(target_type) is list
            and get_args(target_type)[:1] == (int,)
            and isinstance(args[param_name], list)
        ):
          coerced_items = []
          non_integral_items = []
          for item in args[param_name]:
            if type(item) is float:
              if item.is_integer():
                item = int(item)
              else:
                non_integral_items.append(item)
            coerced_items.append(item)
          if non_integral_items:
            logger.warning(
                "Argument '%s' is typed list[int] but contains non-integral"
                " %r; passing through unchanged.",
                param_name,
                non_integral_items,
            )
          converted_args[param_name] = coerced_items
          continue

        # The declaration lists an enum's values, so each element of a
        # list[Enum] argument comes back as a value. Look up the members so
        # the function gets the Enums it declared.
        item_types = (
            get_args(target_type) if get_origin(target_type) is list else ()
        )
        if (
            len(item_types) == 1
            and inspect.isclass(item_types[0])
            and issubclass(item_types[0], Enum)
            and isinstance(args[param_name], list)
        ):
          enum_type = item_types[0]
          converted_items = []
          unknown_items = []
          for item in args[param_name]:
            member = _find_enum_member(enum_type, item)
            if member is None:
              unknown_items.append(item)
              converted_items.append(item)
            else:
              converted_items.append(member)
          if unknown_items:
            logger.warning(
                "Argument '%s' is typed list[%s] but contains values that are"
                " not members: %r; passing them through unchanged.",
                param_name,
                enum_type.__name__,
                unknown_items,
            )
          converted_args[param_name] = converted_items
          continue

        if inspect.isclass(target_type) and issubclass(target_type, BaseModel):
          if args[param_name] is None:
            continue
          if not isinstance(args[param_name], target_type):
            try:
              converted_args[param_name] = target_type.model_validate(
                  args[param_name]
              )
            except Exception as e:
              logger.warning(
                  "Failed to convert argument '%s' to Pydantic model %s: %s",
                  param_name,
                  target_type,
                  e,
              )
            continue

        # The declaration describes a dataclass as a JSON object, so the model
        # sends a dict back. Build the dataclass the function declared.
        if _is_dataclass_type(target_type):
          if isinstance(args[param_name], dict):
            try:
              converted_args[param_name] = TypeAdapter(
                  target_type
              ).validate_python(args[param_name])
            except Exception as e:
              logger.warning(
                  "Failed to convert argument '%s' to dataclass %s: %s",
                  param_name,
                  target_type,
                  e,
              )
          continue

        dataclass_item_type = _get_list_dataclass_inner_type(target_type)
        if dataclass_item_type is not None and isinstance(
            args[param_name], list
        ):
          # Built on the first dict item: it raises for a field type Pydantic
          # cannot describe, and values that need no conversion must pass.
          item_adapter: TypeAdapter[Any] | None = None
          converted_dataclass_items: list[object] = []
          for item in args[param_name]:
            if isinstance(item, dict):
              try:
                if item_adapter is None:
                  item_adapter = TypeAdapter(dataclass_item_type)
                converted_dataclass_items.append(
                    item_adapter.validate_python(item)
                )
              except Exception as e:
                logger.warning(
                    "Failed to convert item in '%s' to dataclass %s: %s",
                    param_name,
                    dataclass_item_type,
                    e,
                )
                converted_dataclass_items.append(item)
            else:
              converted_dataclass_items.append(item)
          converted_args[param_name] = converted_dataclass_items
          continue

        # Handle list of BaseModel subclasses
        if is_list_of_basemodel(target_type) and isinstance(
            args[param_name], list
        ):
          item_type = get_list_inner_type(target_type)
          if item_type is not None:
            converted_list: list[object] = []
            for item in args[param_name]:
              if isinstance(item, dict):
                try:
                  converted_list.append(item_type.model_validate(item))
                except Exception as e:
                  logger.warning(
                      "Failed to convert item in '%s' to %s: %s",
                      param_name,
                      item_type,
                      e,
                  )
                  converted_list.append(item)
              else:
                converted_list.append(item)
            converted_args[param_name] = converted_list

  return converted_args


def top_level_input_keys(fields: Mapping[str, FieldInfo]) -> set[str]:
  """Returns the top-level input keys that a model's fields consume."""
  keys = set(fields)
  for f in fields.values():
    if f.alias:
      keys.add(f.alias)
    # A validation alias may consume an entire top-level input container.
    validation_alias = f.validation_alias
    if isinstance(validation_alias, str):
      keys.add(validation_alias)
    elif isinstance(validation_alias, (AliasChoices, AliasPath)):
      alias_paths = (
          [validation_alias.path]
          if isinstance(validation_alias, AliasPath)
          else validation_alias.convert_to_aliases()
      )
      for alias_path in alias_paths:
        if alias_path and isinstance(alias_path[0], str):
          keys.add(alias_path[0])
  return keys


def _schema_type_label(schema_type: object) -> str:
  if not isinstance(schema_type, str):
    return "a value"
  schema_type_lower = schema_type.lower()
  if schema_type_lower in _SCHEMA_TYPE_TO_LABEL:
    return _SCHEMA_TYPE_TO_LABEL[schema_type_lower]
  article = (
      "an" if schema_type_lower and schema_type_lower[0] in "aeiou" else "a"
  )
  return f"{article} {schema_type}"


def _normalize_genai_schema_refs(schema: object) -> None:
  """Renames `ref`/`defs` keys to JSON Schema `$ref`/`$defs` in place."""
  if isinstance(schema, list):
    for item in schema:
      _normalize_genai_schema_refs(item)
    return
  if not isinstance(schema, dict):
    return
  if "ref" in schema and "$ref" not in schema:
    ref = schema.pop("ref")
    if isinstance(ref, str) and (ref == "#/defs" or ref.startswith("#/defs/")):
      ref = "#/$defs" + ref[len("#/defs") :]
    schema["$ref"] = ref
  if "defs" in schema and "$defs" not in schema:
    schema["$defs"] = schema.pop("defs")
  for key, value in schema.items():
    if key in ("properties", "$defs") and isinstance(value, dict):
      for sub_schema in value.values():
        _normalize_genai_schema_refs(sub_schema)
    elif key not in ("default", "enum", "example"):
      _normalize_genai_schema_refs(value)


def _render_response_schema(
    function_declaration: types.FunctionDeclaration,
    to_dict: Callable[[types.Schema], dict[str, Any]],
) -> tuple[object, str] | None:
  """Returns the output schema's type and compact JSON, or None if unstructured.

  Args:
    function_declaration: The declaration to read the output schema from.
    to_dict: Converts a `types.Schema` to a JSON Schema dict.

  Raises:
    TypeError: If the schema is not a mapping or holds a non-JSON value.
    ValueError: If the schema cannot be serialized, e.g. a circular reference.
  """
  response_schema: dict[str, Any] | None = None
  if function_declaration.response_json_schema:
    json_schema = function_declaration.response_json_schema
    if isinstance(json_schema, types.Schema):
      response_schema = to_dict(json_schema)
      _normalize_genai_schema_refs(response_schema)
    elif isinstance(json_schema, Mapping):
      response_schema = copy.deepcopy(dict(json_schema))
      _normalize_genai_schema_refs(response_schema)
    else:
      raise TypeError(
          f"response_json_schema is a {type(json_schema).__name__}, not a"
          " mapping"
      )
  elif function_declaration.response:
    response_schema = to_dict(function_declaration.response)
    _normalize_genai_schema_refs(response_schema)

  if not response_schema or set(response_schema) <= {"type"}:
    return None
  schema_type = response_schema.get("type")
  text = json.dumps(
      response_schema,
      sort_keys=True,
      separators=(",", ":"),
      ensure_ascii=False,
  )
  try:
    text.encode("utf-8")
  except UnicodeEncodeError:  # Lone surrogates; escape to ASCII.
    text = json.dumps(response_schema, sort_keys=True, separators=(",", ":"))
  return schema_type, text
