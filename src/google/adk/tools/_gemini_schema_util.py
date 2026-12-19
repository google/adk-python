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

import json
import re
from typing import Any
from typing import Literal
import urllib.parse

from google.genai.types import JSONSchema
from google.genai.types import Schema
from pydantic import Field

from ..utils.variant_utils import get_google_llm_variant
from ..utils.variant_utils import GoogleLLMVariant


class _ExtendedJSONSchema(JSONSchema):
  property_ordering: list[str] | None = Field(
      default=None,
      description="""Optional. The order of the properties. Not a standard field in open api spec. Only used to support the order of the properties.""",
  )


def _to_snake_case(text: str) -> str:
  """Converts a string into snake_case.

  Handles lowerCamelCase, UpperCamelCase, or space-separated case, acronyms
  (e.g., "REST API") and consecutive uppercase letters correctly.  Also handles
  mixed cases with and without spaces.

  Examples:
  ```
  to_snake_case('camelCase') -> 'camel_case'
  to_snake_case('UpperCamelCase') -> 'upper_camel_case'
  to_snake_case('space separated') -> 'space_separated'
  ```

  Args:
      text: The input string.

  Returns:
      The snake_case version of the string.
  """

  # Handle spaces and non-alphanumeric characters (replace with underscores)
  text = re.sub(r"[^a-zA-Z0-9]+", "_", text)

  # Insert underscores before uppercase letters (handling both CamelCases)
  text = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", text)  # lowerCamelCase
  text = re.sub(
      r"([A-Z]+)([A-Z][a-z])", r"\1_\2", text
  )  # UpperCamelCase and acronyms

  # Convert to lowercase
  text = text.lower()

  # Remove consecutive underscores (clean up extra underscores)
  text = re.sub(r"_+", "_", text)

  # Remove leading and trailing underscores
  text = text.strip("_")

  return text


def _sanitize_schema_type(
    schema: dict[str, Any], preserve_null_type: bool = False
) -> dict[str, Any]:
  if not schema:
    schema["type"] = "object"
  if isinstance(schema.get("type"), list):
    types_no_null = [t for t in schema["type"] if t != "null"]
    nullable = len(types_no_null) != len(schema["type"])
    if "array" in types_no_null:
      non_null_type = "array"
    else:
      non_null_type = types_no_null[0] if types_no_null else "object"
    if nullable:
      schema["type"] = [non_null_type, "null"]
    else:
      schema["type"] = non_null_type
  elif schema.get("type") == "null" and not preserve_null_type:
    schema["type"] = ["object", "null"]

  schema_type = schema.get("type")
  is_array = schema_type == "array" or (
      isinstance(schema_type, list) and "array" in schema_type
  )
  if is_array:
    schema.setdefault("items", {"type": "string"})

  effective_type = schema_type
  if isinstance(schema_type, list):
    non_null = [t for t in schema_type if t != "null"]
    effective_type = non_null[0] if non_null else None
  if effective_type == "string" and isinstance(schema.get("enum"), list):
    # Gemini rejects non-string enum values on a string-typed field; some
    # servers emit integer enums on string fields, so render them in their
    # JSON form. A null member is dropped: nullability is carried by the
    # schema type, not by an enum entry.
    schema["enum"] = [
        v if isinstance(v, str) else json.dumps(v)
        for v in schema["enum"]
        if v is not None
    ]

  return schema


def _resolve_json_pointer(ref_path: str, root: dict[str, Any]) -> object | None:
  """Resolves a URI-fragment JSON Pointer (e.g. '#' or '#/path/to/node').

  Returns the referenced value, or None if the pointer is not a valid URI
  fragment, the path does not exist, or the target value itself is None (JSON
  null, which callers treat the same as an unresolved path for defs fallback).
  """
  if ref_path == "#":
    return root
  if not ref_path.startswith("#/"):
    return None
  parts = [urllib.parse.unquote(part) for part in ref_path[2:].split("/")]
  current: object = root
  for part in parts:
    part = part.replace("~1", "/").replace("~0", "~")
    if isinstance(current, dict):
      if part not in current:
        return None
      current = current[part]
    elif isinstance(current, list):
      if not re.fullmatch(r"0|[1-9][0-9]*", part):
        return None
      idx = int(part)
      if idx >= len(current):
        return None
      current = current[idx]
    else:
      return None
  return current


_MAX_SCHEMA_REF_DEPTH = 32
_MAX_SCHEMA_EXPANSIONS = 2048


def dereference_schema(
    schema: dict[str, Any],
    *,
    max_depth: int = _MAX_SCHEMA_REF_DEPTH,
    max_expansions: int = _MAX_SCHEMA_EXPANSIONS,
) -> dict[str, Any]:
  """Resolves $ref pointers in a JSON schema.

  Unresolvable or dangling $ref nodes, as well as references resolving to
  non-dict values, are left unchanged in the returned schema. Downstream
  consumers are responsible for validating that all required references were
  dereferenced.

  Args:
    schema: JSON schema object whose `$ref` pointers should be resolved.
    max_depth: Maximum nested `$ref` resolution depth before raising
      `ValueError` (default: 32).
    max_expansions: Maximum total `$ref` expansions across the schema before
      raising `ValueError` (default: 2048).

  Raises:
    ValueError: If reference depth exceeds `max_depth` or total $ref expansions
      exceed `max_expansions`.
    TypeError: If the dereferenced schema is not an object.
  """

  # Support both the draft 2019-09+/2020-12 keyword (`$defs`) and the
  # draft-07 keyword (`definitions`). The MCP specification allows tool
  # `inputSchema`s to use either, so a server sending draft-07 schemas with
  # `definitions` + `$ref: "#/definitions/..."` must dereference correctly.
  # If the same definition key appears in both `definitions` and `$defs`,
  # `$defs` takes precedence. Note that JSON Pointer resolution takes
  # precedence over `defs` lookups.
  defs = {**schema.get("definitions", {}), **schema.get("$defs", {})}
  root_schema = {
      key: value
      for key, value in schema.items()
      if key not in ("$defs", "definitions")
  }
  expansions_count = 0

  def _resolve_refs(
      sub_schema: object, path_refs: frozenset[str], depth: int = 0
  ) -> object:
    nonlocal expansions_count
    if isinstance(sub_schema, dict):
      ref_uri = sub_schema.get("$ref")
      if isinstance(ref_uri, str):
        ref_key = ref_uri.split("/")[-1]

        if ref_uri in path_refs:
          return {
              "type": "object",
              "description": f"Circular ref to {ref_key}",
          }

        # Try to resolve as a JSON Pointer reference (e.g. #/properties/foo).
        resolved = _resolve_json_pointer(ref_uri, schema)
        if resolved is schema:
          resolved = root_schema
        elif not isinstance(resolved, dict):
          # Fall back to defs lookup if the definition key exists.
          if (
              resolved is None
              and ref_key in defs
              and isinstance(defs[ref_key], dict)
          ):
            resolved = defs[ref_key]
          else:
            # Reference not found or resolves to a non-dict, return as is.
            return sub_schema

        if depth >= max_depth:
          raise ValueError(
              f"Schema $ref recursion depth limit of {max_depth} exceeded."
          )
        expansions_count += 1
        if expansions_count > max_expansions:
          raise ValueError(
              f"Schema $ref expansion limit of {max_expansions} exceeded."
          )

        resolved_copy = resolved.copy()
        sub_schema_copy = sub_schema.copy()
        del sub_schema_copy["$ref"]
        resolved_copy.update(sub_schema_copy)
        return _resolve_refs(resolved_copy, path_refs | {ref_uri}, depth + 1)
      else:
        # No $ref, so traverse deeper into the dictionary.
        return {
            key: _resolve_refs(value, path_refs, depth)
            for key, value in sub_schema.items()
        }
    elif isinstance(sub_schema, list):
      # Traverse into lists.
      return [_resolve_refs(item, path_refs, depth) for item in sub_schema]
    else:
      # Not a dict or list, return as is.
      return sub_schema

  dereferenced_schema = _resolve_refs(root_schema, frozenset(), depth=0)
  if not isinstance(dereferenced_schema, dict) or not all(
      isinstance(key, str) for key in dereferenced_schema
  ):
    raise TypeError("Dereferenced JSON schema must remain an object.")
  # Remove the definition blocks after resolving so the leftover keywords do
  # not leak into the Gemini schema (which would otherwise raise a KeyError).
  for defs_keyword in ("$defs", "definitions"):
    if defs_keyword in dereferenced_schema:
      del dereferenced_schema[defs_keyword]
  return dereferenced_schema


# Temporary backward-compatibility alias; remove once callers migrate.
_dereference_schema = dereference_schema


def sanitize_schema_formats_for_gemini(
    schema: Any, preserve_null_type: bool = False
) -> Any:
  """Filters schemas to only include fields supported by JSONSchema."""
  if isinstance(schema, list):
    return [
        sanitize_schema_formats_for_gemini(
            item, preserve_null_type=preserve_null_type
        )
        for item in schema
    ]
  # JSON Schema allows boolean schemas: `true` (accept any value) and `false`
  # (reject all values). Gemini has no equivalent for either. `true` is
  # approximated as an unconstrained object schema; `false` has no meaningful
  # Gemini representation and is also mapped to an object schema as a safe
  # fallback so that schema conversion does not crash.
  if isinstance(schema, bool):
    return {"type": "object"}
  if not isinstance(schema, dict):
    return schema

  supported_fields: set[str] = set(_ExtendedJSONSchema.model_fields.keys())
  # Gemini rejects schemas that include `additionalProperties`, so drop it.
  supported_fields.discard("additional_properties")
  schema_field_names: set[str] = {"items"}
  list_schema_field_names: set[str] = {
      "any_of",
      "one_of",  # 'all_of', 'not' to come
  }
  snake_case_schema: dict[str, Any] = {}
  dict_schema_field_names: tuple[str, ...] = (
      "properties",
      "defs",
  )
  for field_name, field_value in schema.items():
    field_name = _to_snake_case(field_name)
    if field_name in schema_field_names:
      snake_case_schema[field_name] = sanitize_schema_formats_for_gemini(
          field_value
      )
    elif field_name in list_schema_field_names:
      should_preserve = field_name in ("any_of", "one_of")
      sanitized_branches = [
          sanitize_schema_formats_for_gemini(
              value, preserve_null_type=should_preserve
          )
          for value in field_value
      ]
      if field_name == "one_of":
        # Gemini's Schema has no one_of and the conversion drops an unknown
        # field silently, which would leave the property with no type at all.
        # Widening to any_of keeps the branch types; the difference is that
        # any_of also accepts a value matching more than one branch.
        field_name = "any_of"
      if field_name == "any_of":
        # A schema may carry both keywords, in either order, so accumulate
        # instead of letting whichever comes second win.
        sanitized_branches = (
            snake_case_schema.get("any_of", []) + sanitized_branches
        )
      snake_case_schema[field_name] = sanitized_branches
    elif field_name in dict_schema_field_names and field_value is not None:
      snake_case_schema[field_name] = {
          key: sanitize_schema_formats_for_gemini(value)
          for key, value in field_value.items()
      }
    # special handle of format field
    elif field_name == "format" and field_value:
      current_type = schema.get("type")
      if (
          # only "int32" and "int64" are supported for integer or number type
          (current_type == "integer" or current_type == "number")
          and field_value in ("int32", "int64")
          or
          # only 'enum' and 'date-time' are supported for STRING type"
          (current_type == "string" and field_value in ("date-time", "enum"))
      ):
        snake_case_schema[field_name] = field_value
    elif field_name in supported_fields and field_value is not None:
      snake_case_schema[field_name] = field_value

  return _sanitize_schema_type(snake_case_schema, preserve_null_type)


def _to_gemini_schema(openapi_schema: dict[str, Any]) -> Schema:
  """Converts an OpenAPI v3.1. schema dictionary to a Gemini Schema object."""
  if openapi_schema is None:
    return None

  if not isinstance(openapi_schema, dict):
    raise TypeError("openapi_schema must be a dictionary")

  dereferenced_schema = dereference_schema(openapi_schema)
  sanitized_schema = sanitize_schema_formats_for_gemini(dereferenced_schema)
  variant = get_google_llm_variant()
  api_option: Literal["VERTEX_AI", "GEMINI_API"] = (
      "VERTEX_AI" if variant is GoogleLLMVariant.VERTEX_AI else "GEMINI_API"
  )
  return Schema.from_json_schema(
      json_schema=_ExtendedJSONSchema.model_validate(sanitized_schema),
      api_option=api_option,
  )
