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

from collections.abc import Mapping
from typing import Any

from google.genai.types import Schema
from google.genai.types import Type

from ...dependencies._mcp import types as mcp_types
from ...utils._schema_utils import lowercase_schema_types
from ..base_tool import BaseTool


def _normalize_mcp_input_schema(input_schema: object) -> Any:
  """Ensures an MCP tool input schema is a valid JSON Schema object.

  Per the MCP specification, ``Tool.inputSchema`` must be a JSON Schema object
  with ``"type": "object"``. Returns a new dict when normalizing so cached or
  caller-owned ``FunctionDeclaration`` schemas are never mutated in place.
  """
  if not input_schema:
    return {"type": "object", "properties": {}}
  if not isinstance(input_schema, Mapping):
    return input_schema
  normalized = dict(input_schema)
  if not normalized.get("type"):
    normalized["type"] = "object"
  if (
      normalized.get("type") == "object"
      and normalized.get("properties") is None
  ):
    normalized["properties"] = {}
  return normalized


def adk_to_mcp_tool_type(tool: BaseTool) -> mcp_types.Tool:
  """Convert a Tool in ADK into MCP tool type.

  This function transforms an ADK tool definition into its equivalent
  representation in the MCP (Model Context Protocol) system.

  Args:
      tool: The ADK tool to convert. It should be an instance of a class derived
        from `BaseTool`.

  Returns:
      An object of MCP Tool type, representing the converted tool.

  Examples:
      # Assuming 'my_tool' is an instance of a BaseTool derived class
      mcp_tool = adk_to_mcp_tool_type(my_tool)
      print(mcp_tool)
  """
  tool_declaration = tool._get_declaration()
  # MCP tool arguments are always an object, so a nullable root drops nullable.
  if not tool_declaration:
    input_schema: object = None
  elif tool_declaration.parameters_json_schema:
    # Use JSON schema directly if available
    input_schema = _plain_copy(tool_declaration.parameters_json_schema)
    if isinstance(input_schema, dict):
      input_schema.pop("nullable", None)
      lowercase_schema_types(input_schema)
  elif tool_declaration.parameters:
    # Convert from Schema object
    parameters = tool_declaration.parameters
    if parameters.nullable is True:
      parameters = parameters.model_copy(update={"nullable": None})
    input_schema = gemini_to_json_schema(parameters)
  else:
    input_schema = None
  return mcp_types.Tool(
      name=tool.name,
      description=tool.description,
      inputSchema=_normalize_mcp_input_schema(input_schema),
  )


def _plain_copy(value: object) -> Any:  # Any JSON value.
  """Deep-copies a JSON value, turning read-only Mappings into dicts."""
  if isinstance(value, Mapping):
    return {key: _plain_copy(item) for key, item in value.items()}
  if isinstance(value, (list, tuple)):
    return [_plain_copy(item) for item in value]
  return value


def gemini_to_json_schema(gemini_schema: Schema) -> dict[str, Any]:
  """Converts a Gemini Schema object into a JSON Schema dictionary.

  Args:
      gemini_schema: An instance of the Gemini Schema class.

  Returns:
      A dictionary representing the equivalent JSON Schema.

  Raises:
      TypeError: If the input is not an instance of the expected Schema class.
      ValueError: If an invalid Gemini Type enum value is encountered.
  """
  # JSON Schema has no nullable keyword; this widens type/enum to accept null.
  json_schema: dict[str, Any] = _plain_copy(
      _gemini_to_json_schema(gemini_schema)
  )
  lowercase_schema_types(json_schema)
  return json_schema


def _gemini_to_json_schema(gemini_schema: Schema) -> dict[str, Any]:
  """Converts a Gemini Schema to a dict that still uses GenAI's nullable."""
  if not isinstance(gemini_schema, Schema):
    raise TypeError(
        f"Input must be an instance of Schema, got {type(gemini_schema)}"
    )

  json_schema_dict: dict[str, Any] = {}

  # Omitted/unspecified types impose no JSON Schema type constraint. In
  # particular, anyOf-only schemas must not also be restricted to null.
  # Vertex function declarations mark a union as OBJECT plus anyOf; that OBJECT
  # is a placeholder, so the anyOf branches carry the type.
  gemini_type = getattr(gemini_schema, "type", None)
  any_of_list = getattr(gemini_schema, "any_of", None)
  is_union_placeholder = gemini_type == Type.OBJECT and any(
      sub_schema.type not in (None, Type.TYPE_UNSPECIFIED, Type.OBJECT)
      for sub_schema in any_of_list or []
  )
  if (
      gemini_type
      and gemini_type != Type.TYPE_UNSPECIFIED
      and not is_union_placeholder
  ):
    json_schema_dict["type"] = gemini_type.lower()

  # Map Nullable
  if getattr(gemini_schema, "nullable", None) == True:
    json_schema_dict["nullable"] = True

  # --- Map direct fields ---
  direct_mappings = {
      "title": "title",
      "description": "description",
      "default": "default",
      "enum": "enum",
      "format": "format",
      "example": "example",
  }
  for gemini_key, json_key in direct_mappings.items():
    value = getattr(gemini_schema, gemini_key, None)
    if value is not None:
      json_schema_dict[json_key] = value

  # String validation
  if gemini_type == Type.STRING:
    str_mappings = {
        "pattern": "pattern",
        "min_length": "minLength",
        "max_length": "maxLength",
    }
    for gemini_key, json_key in str_mappings.items():
      value = getattr(gemini_schema, gemini_key, None)
      if value is not None:
        json_schema_dict[json_key] = value

  # Number/Integer validation
  if gemini_type in (Type.NUMBER, Type.INTEGER):
    num_mappings = {
        "minimum": "minimum",
        "maximum": "maximum",
    }
    for gemini_key, json_key in num_mappings.items():
      value = getattr(gemini_schema, gemini_key, None)
      if value is not None:
        json_schema_dict[json_key] = value

  # Array validation (Recursive call for items)
  if gemini_type == Type.ARRAY:
    items_schema = getattr(gemini_schema, "items", None)
    if items_schema is not None:
      json_schema_dict["items"] = _gemini_to_json_schema(items_schema)

    arr_mappings = {
        "min_items": "minItems",
        "max_items": "maxItems",
    }
    for gemini_key, json_key in arr_mappings.items():
      value = getattr(gemini_schema, gemini_key, None)
      if value is not None:
        json_schema_dict[json_key] = value

  # Object validation (Recursive call for properties)
  if gemini_type == Type.OBJECT:
    properties_dict = getattr(gemini_schema, "properties", None)
    if properties_dict is not None:
      json_schema_dict["properties"] = {
          prop_name: _gemini_to_json_schema(prop_schema)
          for prop_name, prop_schema in properties_dict.items()
      }

    obj_mappings = {
        "required": "required",
        "min_properties": "minProperties",
        "max_properties": "maxProperties",
        # Note: Ignoring 'property_ordering' as it's not standard JSON Schema
    }
    for gemini_key, json_key in obj_mappings.items():
      value = getattr(gemini_schema, gemini_key, None)
      if value is not None:
        json_schema_dict[json_key] = value

  # Map anyOf (Recursive call for subschemas)
  if any_of_list is not None:
    json_schema_dict["anyOf"] = [
        _gemini_to_json_schema(sub_schema) for sub_schema in any_of_list
    ]

  return json_schema_dict
