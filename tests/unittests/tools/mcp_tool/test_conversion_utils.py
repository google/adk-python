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

"""Tests for MCP tool conversion utilities."""

from __future__ import annotations

import copy
from types import MappingProxyType
from unittest import mock

from google.adk.features._feature_registry import FeatureName
from google.adk.features._feature_registry import temporary_feature_override
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.mcp_tool.conversion_utils import adk_to_mcp_tool_type
from google.adk.tools.mcp_tool.conversion_utils import gemini_to_json_schema
from google.adk.tools.tool_context import ToolContext
from google.genai import types
from jsonschema import Draft202012Validator
import mcp.types as mcp_types
import pytest

from ._sdk_compat import field


class TestAdkToMcpToolType:
  """Tests for adk_to_mcp_tool_type function."""

  @pytest.mark.parametrize("json_schema_enabled", [False, True])
  @pytest.mark.parametrize(
      "arguments",
      [
          {"query": None, "related_queries": ["rice"]},
          {"query": "rice", "related_queries": [None]},
          {"query": "rice", "related_queries": ["soup"]},
      ],
  )
  def test_function_tool_nullable_arguments_remain_valid(
      self, env_variables, json_schema_enabled, arguments
  ):
    """MCP clients accept null wherever the exported function allows it."""

    def lookup(query: str | None, related_queries: list[str | None]) -> str:
      """Look up records, optionally without a search query."""
      return query or "all"

    with temporary_feature_override(
        FeatureName.JSON_SCHEMA_FOR_FUNC_DECL, json_schema_enabled
    ):
      result = adk_to_mcp_tool_type(FunctionTool(lookup))
    validator = Draft202012Validator(field(result, "inputSchema"))

    validator.validate(arguments)
    assert not validator.is_valid({"query": 7, "related_queries": []})
    assert not validator.is_valid({"query": "rice", "related_queries": [7]})

  @pytest.mark.parametrize("json_schema_enabled", [False, True])
  @pytest.mark.parametrize("record_id", ["record-7", 7])
  def test_function_tool_union_arguments_remain_valid(
      self, env_variables, json_schema_enabled, record_id
  ):
    """Exported tools accept union arguments, including nested array items."""

    def lookup_records(
        record_id: str | int, related_ids: list[str | int]
    ) -> str:
      """Look up records by numeric ID or name."""
      return str(record_id)

    with temporary_feature_override(
        FeatureName.JSON_SCHEMA_FOR_FUNC_DECL, json_schema_enabled
    ):
      result = adk_to_mcp_tool_type(FunctionTool(lookup_records))
    validator = Draft202012Validator(field(result, "inputSchema"))

    validator.validate({"record_id": record_id, "related_ids": ["record-8", 8]})
    assert not validator.is_valid({"record_id": None, "related_ids": []})
    assert not validator.is_valid(
        {"record_id": record_id, "related_ids": [None]}
    )
    assert not validator.is_valid({"related_ids": []})

  def test_tool_with_no_declaration(self):
    """Test conversion when tool has no declaration."""
    mock_tool = mock.Mock(spec=BaseTool)
    mock_tool.name = "test_tool"
    mock_tool.description = "Test tool"
    mock_tool._get_declaration.return_value = None

    result = adk_to_mcp_tool_type(mock_tool)

    assert isinstance(result, mcp_types.Tool)
    assert result.name == "test_tool"
    assert result.description == "Test tool"
    assert field(result, "inputSchema") == {"type": "object", "properties": {}}

  def test_nullable_json_schema_preserves_data_and_source(self):
    """Schema conversion leaves user defaults and the declaration intact."""
    schema = {
        "type": "object",
        "properties": {
            "payload": {
                "type": "object",
                "nullable": True,
                "default": {"nullable": True, "type": "STRING"},
                "properties": {"nullable": {"type": "boolean"}},
            },
            "flag": {"type": "boolean", "nullable": False},
            "note": {
                "type": "STRING",
                "nullable": True,
                "default": None,
                "enum": ["a"],
            },
        },
    }
    original = copy.deepcopy(schema)
    mock_tool = mock.Mock(spec=BaseTool)
    mock_tool.name = "store"
    mock_tool.description = "Store a payload"
    declaration = types.FunctionDeclaration(parameters_json_schema=schema)
    mock_tool._get_declaration.return_value = declaration

    result = adk_to_mcp_tool_type(mock_tool)
    exported = field(result, "inputSchema")
    validator = Draft202012Validator(exported)
    validator.validate({"payload": None})
    validator.validate({"payload": {"nullable": False}})
    assert exported["properties"] == {
        "payload": {
            "type": ["object", "null"],
            "default": {"nullable": True, "type": "STRING"},
            "properties": {"nullable": {"type": "boolean"}},
        },
        "flag": {"type": "boolean"},
        "note": {
            "type": ["string", "null"],
            "default": None,
            "enum": ["a", None],
        },
    }
    assert declaration.parameters_json_schema == original

  def test_nullable_ref_has_no_annotation_siblings(self):
    """Annotations move to the outer schema instead of sitting beside $ref."""
    mock_tool = mock.Mock(spec=BaseTool)
    mock_tool.name = "store"
    mock_tool.description = "Store an item"
    mock_tool._get_declaration.return_value = types.FunctionDeclaration(
        parameters_json_schema={
            "$defs": {"Item": {"type": "string"}},
            "properties": {
                "item": MappingProxyType({
                    "$ref": "#/$defs/Item",
                    "description": "The item",
                    "nullable": True,
                })
            },
        }
    )

    exported = field(adk_to_mcp_tool_type(mock_tool), "inputSchema")

    assert exported["properties"]["item"] == {
        "description": "The item",
        "anyOf": [{"$ref": "#/$defs/Item"}, {"type": "null"}],
    }

  @pytest.mark.parametrize(
      ("key", "shape"),
      [
          (key, shape)
          for shape, keys in {
              "mapping": "patternProperties $defs definitions dependentSchemas",
              "single": (
                  "additionalProperties additionalItems contains not if then"
                  " else propertyNames unevaluatedProperties unevaluatedItems"
              ),
              "list": "items allOf anyOf oneOf prefixItems",
          }.items()
          for key in keys.split()
      ],
  )
  def test_nullable_subschema_is_converted_under_keyword(self, key, shape):
    """Nullable subschemas convert under every keyword that holds schemas."""
    wrap = {"mapping": lambda s: {"a": s}, "single": lambda s: s}.get(
        shape, lambda s: [s]
    )
    mock_tool = mock.Mock(spec=BaseTool)
    mock_tool.name = "store"
    mock_tool.description = "Store an item"
    mock_tool._get_declaration.return_value = types.FunctionDeclaration(
        parameters_json_schema={key: wrap({"type": "string", "nullable": True})}
    )

    exported = field(adk_to_mcp_tool_type(mock_tool), "inputSchema")

    assert exported[key] == wrap({"type": ["string", "null"]})

  def test_nullable_root_stays_object_and_refs_resolve(self):
    """The root stays an object; a nullable resource keeps its JSON Pointers."""
    mock_tool = mock.Mock(spec=BaseTool)
    mock_tool.name = "store"
    mock_tool.description = "Store an item"
    mock_tool._get_declaration.return_value = types.FunctionDeclaration(
        parameters_json_schema={
            "type": "object",
            "nullable": True,
            "properties": {
                "item": {
                    "$schema": "https://json-schema.org/draft/2020-12/schema",
                    "$id": "https://example.com/item",
                    "$defs": {"Name": {"type": "string"}},
                    "definitions": {"Count": {"type": "integer"}},
                    "type": "object",
                    "nullable": True,
                    "properties": {
                        "name": {"$ref": "#/$defs/Name"},
                        "count": {"$ref": "#/definitions/Count"},
                    },
                }
            },
        }
    )

    exported = field(adk_to_mcp_tool_type(mock_tool), "inputSchema")

    assert exported == {
        "type": "object",
        "properties": {
            "item": {
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "$id": "https://example.com/item",
                "$defs": {"Name": {"type": "string"}},
                "definitions": {"Count": {"type": "integer"}},
                "type": ["object", "null"],
                "properties": {
                    "name": {"$ref": "#/$defs/Name"},
                    "count": {"$ref": "#/definitions/Count"},
                },
            }
        },
    }
    validator = Draft202012Validator(exported)
    validator.validate({"item": None})
    validator.validate({"item": {"name": "a", "count": 1}})
    assert not validator.is_valid({"item": {"name": 1}})

  def test_tool_with_parameters_schema(self):
    """Test conversion when tool has parameters Schema object."""
    mock_tool = mock.Mock(spec=BaseTool)
    mock_tool.name = "get_weather"
    mock_tool.description = "Gets weather information"

    declaration = types.FunctionDeclaration(
        name="get_weather",
        description="Gets weather information",
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "location": types.Schema(
                    type=types.Type.STRING,
                    description="The location to get weather for",
                ),
                "units": types.Schema(
                    type=types.Type.STRING,
                    description="Temperature units",
                ),
            },
            required=["location"],
        ),
    )
    mock_tool._get_declaration.return_value = declaration

    result = adk_to_mcp_tool_type(mock_tool)

    assert isinstance(result, mcp_types.Tool)
    assert result.name == "get_weather"
    assert result.description == "Gets weather information"
    assert "type" in field(result, "inputSchema")
    assert field(result, "inputSchema")["type"] == "object"
    assert "properties" in field(result, "inputSchema")
    assert "location" in field(result, "inputSchema")["properties"]
    assert "units" in field(result, "inputSchema")["properties"]
    assert (
        field(result, "inputSchema")["properties"]["location"]["type"]
        == "string"
    )
    assert "required" in field(result, "inputSchema")
    assert "location" in field(result, "inputSchema")["required"]

  def test_tool_with_parameters_json_schema(self):
    """Test conversion when tool has parameters_json_schema."""
    mock_tool = mock.Mock(spec=BaseTool)
    mock_tool.name = "search_database"
    mock_tool.description = "Searches a database"

    json_schema = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The search query",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum number of results",
            },
        },
        "required": ["query"],
    }

    declaration = types.FunctionDeclaration(
        name="search_database",
        description="Searches a database",
        parameters_json_schema=json_schema,
    )
    mock_tool._get_declaration.return_value = declaration

    result = adk_to_mcp_tool_type(mock_tool)

    assert isinstance(result, mcp_types.Tool)
    assert result.name == "search_database"
    assert result.description == "Searches a database"
    # Should use the JSON schema directly
    assert field(result, "inputSchema") == json_schema

  def test_tool_with_no_parameters(self):
    """Test conversion when tool has declaration but no parameters."""
    mock_tool = mock.Mock(spec=BaseTool)
    mock_tool.name = "get_current_time"
    mock_tool.description = "Gets the current time"

    declaration = types.FunctionDeclaration(
        name="get_current_time",
        description="Gets the current time",
    )
    mock_tool._get_declaration.return_value = declaration

    result = adk_to_mcp_tool_type(mock_tool)

    assert isinstance(result, mcp_types.Tool)
    assert result.name == "get_current_time"
    assert result.description == "Gets the current time"
    assert field(result, "inputSchema") == {"type": "object", "properties": {}}

  def test_tool_prefers_json_schema_over_parameters(self):
    """Test that parameters_json_schema is preferred over parameters."""
    mock_tool = mock.Mock(spec=BaseTool)
    mock_tool.name = "test_tool"
    mock_tool.description = "Test tool"

    json_schema = {
        "type": "object",
        "properties": {
            "json_param": {"type": "string"},
        },
    }

    # Create a declaration with BOTH parameters and parameters_json_schema
    declaration = types.FunctionDeclaration(
        name="test_tool",
        description="Test tool",
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "schema_param": types.Schema(type=types.Type.STRING),
            },
        ),
        parameters_json_schema=json_schema,
    )
    mock_tool._get_declaration.return_value = declaration

    result = adk_to_mcp_tool_type(mock_tool)

    # Should use parameters_json_schema, not parameters
    assert field(result, "inputSchema") == json_schema
    assert "json_param" in field(result, "inputSchema")["properties"]
    assert "schema_param" not in field(result, "inputSchema")["properties"]

  def test_tool_with_complex_nested_schema(self):
    """Test conversion with complex nested parameters_json_schema."""
    mock_tool = mock.Mock(spec=BaseTool)
    mock_tool.name = "create_user"
    mock_tool.description = "Creates a new user"

    json_schema = {
        "type": "object",
        "properties": {
            "username": {"type": "string"},
            "profile": {
                "type": "object",
                "properties": {
                    "email": {"type": "string"},
                    "age": {"type": "integer"},
                    "tags": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                },
                "required": ["email"],
            },
        },
        "required": ["username", "profile"],
    }

    declaration = types.FunctionDeclaration(
        name="create_user",
        description="Creates a new user",
        parameters_json_schema=json_schema,
    )
    mock_tool._get_declaration.return_value = declaration

    result = adk_to_mcp_tool_type(mock_tool)

    assert isinstance(result, mcp_types.Tool)
    assert field(result, "inputSchema") == json_schema

  @pytest.mark.parametrize("json_schema_enabled", [False, True])
  def test_zero_arg_function_tool_emits_empty_object_schema(
      self, env_variables, json_schema_enabled
  ):
    """A zero-argument FunctionTool emits an MCP-compliant object schema."""

    def get_current_time() -> str:
      """Return the current time."""
      return "12:00"

    with temporary_feature_override(
        FeatureName.JSON_SCHEMA_FOR_FUNC_DECL, json_schema_enabled
    ):
      result = adk_to_mcp_tool_type(FunctionTool(get_current_time))

    schema = field(result, "inputSchema")
    assert schema == {"type": "object", "properties": {}}
    Draft202012Validator(schema).validate({})

  @pytest.mark.parametrize("json_schema_enabled", [False, True])
  def test_tool_context_only_function_tool_emits_empty_object_schema(
      self, env_variables, json_schema_enabled
  ):
    """ToolContext-only FunctionTool emits an empty object schema."""

    def get_user_name(tool_context: ToolContext) -> str:
      """Return the current user name."""
      del tool_context
      return "alice"

    with temporary_feature_override(
        FeatureName.JSON_SCHEMA_FOR_FUNC_DECL, json_schema_enabled
    ):
      result = adk_to_mcp_tool_type(FunctionTool(get_user_name))

    schema = field(result, "inputSchema")
    assert schema == {"type": "object", "properties": {}}
    Draft202012Validator(schema).validate({})

  @pytest.mark.parametrize(
      "parameters_schema",
      [
          types.Schema(),
          types.Schema(type=types.Type.TYPE_UNSPECIFIED),
          types.Schema(type=types.Type.OBJECT),
          types.Schema(type=types.Type.OBJECT, nullable=True),
      ],
  )
  def test_parameters_schema_without_type_or_properties_normalizes_to_object(
      self, parameters_schema
  ):
    """Root Schema missing type or properties normalizes to an object schema."""
    mock_tool = mock.Mock(spec=BaseTool)
    mock_tool.name = "ping"
    mock_tool.description = "Ping"
    mock_tool._get_declaration.return_value = types.FunctionDeclaration(
        name="ping",
        description="Ping",
        parameters=parameters_schema,
    )

    result = adk_to_mcp_tool_type(mock_tool)

    assert field(result, "inputSchema") == {"type": "object", "properties": {}}

  def test_parameters_json_schema_missing_type_defaults_to_object(self):
    """Adds type='object' to a schema missing type without mutating it."""
    mock_tool = mock.Mock(spec=BaseTool)
    mock_tool.name = "search"
    mock_tool.description = "Search"
    original_schema = {"properties": {"query": {"type": "string"}}}
    mock_tool._get_declaration.return_value = types.FunctionDeclaration(
        name="search",
        description="Search",
        parameters_json_schema=original_schema,
    )

    result = adk_to_mcp_tool_type(mock_tool)

    assert field(result, "inputSchema") == {
        "type": "object",
        "properties": {"query": {"type": "string"}},
    }
    assert "type" not in original_schema

  def test_parameters_json_schema_object_without_properties_adds_empty_properties(
      self,
  ):
    """Adds empty properties to an object schema without mutating it."""
    mock_tool = mock.Mock(spec=BaseTool)
    mock_tool.name = "noop"
    mock_tool.description = "No-op"
    original_schema = {"type": "object"}
    mock_tool._get_declaration.return_value = types.FunctionDeclaration(
        name="noop",
        description="No-op",
        parameters_json_schema=original_schema,
    )

    result = adk_to_mcp_tool_type(mock_tool)

    assert field(result, "inputSchema") == {"type": "object", "properties": {}}
    assert "properties" not in original_schema

  def test_empty_object_schema_returns_fresh_dict_per_call(self):
    """Mutating one tool's inputSchema does not affect subsequent calls."""
    mock_tool = mock.Mock(spec=BaseTool)
    mock_tool.name = "noop"
    mock_tool.description = "No-op"
    mock_tool._get_declaration.return_value = None

    first = adk_to_mcp_tool_type(mock_tool)
    field(first, "inputSchema")["additionalProperties"] = False
    second = adk_to_mcp_tool_type(mock_tool)

    assert field(second, "inputSchema") == {"type": "object", "properties": {}}

  @pytest.mark.parametrize(
      "original_schema",
      [
          {"type": None, "properties": None},
          {"type": "object", "properties": None},
          MappingProxyType(
              {"type": None, "properties": None, "nullable": True}
          ),
      ],
  )
  def test_parameters_json_schema_with_none_values_normalizes_to_object(
      self, original_schema
  ):
    """Explicit None type or properties normalize without mutating input."""
    snapshot = dict(original_schema)
    mock_tool = mock.Mock(spec=BaseTool)
    mock_tool.name = "noop"
    mock_tool.description = "No-op"
    mock_tool._get_declaration.return_value = types.FunctionDeclaration(
        name="noop",
        description="No-op",
        parameters_json_schema=original_schema,
    )

    result = adk_to_mcp_tool_type(mock_tool)

    schema = field(result, "inputSchema")
    assert schema == {"type": "object", "properties": {}}
    Draft202012Validator(schema).validate({})
    assert original_schema == snapshot

  def test_parameters_json_schema_read_only_mapping_normalizes_to_object(self):
    """Read-only Mapping schemas normalize to a mutable object schema dict."""
    mock_tool = mock.Mock(spec=BaseTool)
    mock_tool.name = "search"
    mock_tool.description = "Search"
    mock_tool._get_declaration.return_value = types.FunctionDeclaration(
        name="search",
        description="Search",
        parameters_json_schema=MappingProxyType(
            {"properties": {"query": {"type": "string"}}}
        ),
    )

    result = adk_to_mcp_tool_type(mock_tool)

    assert field(result, "inputSchema") == {
        "type": "object",
        "properties": {"query": {"type": "string"}},
    }

  def test_parameters_json_schema_non_object_root_type_omits_properties(self):
    """Explicit non-object root type does not get properties added."""
    mock_tool = mock.Mock(spec=BaseTool)
    mock_tool.name = "raw"
    mock_tool.description = "Raw"
    mock_tool._get_declaration.return_value = types.FunctionDeclaration(
        name="raw",
        description="Raw",
        parameters_json_schema={"type": "string"},
    )

    result = adk_to_mcp_tool_type(mock_tool)

    assert field(result, "inputSchema") == {"type": "string"}

  def test_parameters_json_schema_root_any_of_object_adds_empty_properties(
      self,
  ):
    """Root anyOf object schema without properties gets properties={}."""
    mock_tool = mock.Mock(spec=BaseTool)
    mock_tool.name = "filter_items"
    mock_tool.description = "Filter items"
    original_schema = {
        "type": "object",
        "anyOf": [{"required": ["a"]}, {"required": ["b"]}],
    }
    mock_tool._get_declaration.return_value = types.FunctionDeclaration(
        name="filter_items",
        description="Filter items",
        parameters_json_schema=original_schema,
    )

    result = adk_to_mcp_tool_type(mock_tool)

    schema = field(result, "inputSchema")
    assert schema == {
        "type": "object",
        "anyOf": [{"required": ["a"]}, {"required": ["b"]}],
        "properties": {},
    }
    validator = Draft202012Validator(schema)
    validator.validate({"a": 1})
    validator.validate({"b": 2})
    assert not validator.is_valid({})
    assert "properties" not in original_schema


class TestGeminiToJsonSchema:
  """Tests for gemini_to_json_schema function."""

  def test_non_schema_input_raises_type_error(self):
    """A plain dict is not a Schema and must be rejected, not coerced."""
    with pytest.raises(TypeError, match="Input must be an instance of Schema"):
      gemini_to_json_schema({"type": "STRING"})

  @pytest.mark.parametrize("schema_type", [None, types.Type.TYPE_UNSPECIFIED])
  def test_unspecified_type_does_not_restrict_values(self, schema_type):
    """Omitting a JSON Schema type imposes no type constraint."""
    result = gemini_to_json_schema(types.Schema(type=schema_type))
    validator = Draft202012Validator(result)

    assert "type" not in result
    for value in ["record-7", 7, True, None, [], {}]:
      validator.validate(value)

  def test_explicit_null_type_only_accepts_null(self):
    """An explicit NULL type still restricts values to null."""
    result = gemini_to_json_schema(types.Schema(type=types.Type.NULL))
    validator = Draft202012Validator(result)

    validator.validate(None)
    assert not validator.is_valid("record-7")
    assert not validator.is_valid(7)

  def test_type_is_lower_cased(self):
    """Gemini spells types upper case; JSON Schema requires lower case."""
    assert gemini_to_json_schema(types.Schema(type=types.Type.STRING)) == {
        "type": "string"
    }

  def test_direct_fields_are_copied_under_the_same_name(self):
    """title/description/default/enum/format/example carry over unchanged."""
    schema = types.Schema(
        type=types.Type.STRING,
        title="City",
        description="A city name",
        default="Paris",
        enum=["Paris", "Rome"],
        format="enum",
        example="Rome",
    )

    assert gemini_to_json_schema(schema) == {
        "type": "string",
        "title": "City",
        "description": "A city name",
        "default": "Paris",
        "enum": ["Paris", "Rome"],
        "format": "enum",
        "example": "Rome",
    }

  def test_nullable_true_accepts_null(self):
    schema = types.Schema(type=types.Type.STRING, nullable=True)

    assert gemini_to_json_schema(schema) == {"type": ["string", "null"]}

  def test_nullable_keeps_annotations_in_place(self):
    schema = types.Schema(
        type=types.Type.STRING,
        title="City",
        description="A city name",
        default="Paris",
        nullable=True,
    )

    assert gemini_to_json_schema(schema) == {
        "title": "City",
        "description": "A city name",
        "default": "Paris",
        "type": ["string", "null"],
    }

  @pytest.mark.parametrize(
      ("schema", "valid", "invalid"),
      [
          (
              types.Schema(type=types.Type.STRING, enum=["red"], nullable=True),
              "red",
              "blue",
          ),
          (
              types.Schema(
                  any_of=[types.Schema(type=types.Type.INTEGER, minimum=1)],
                  nullable=True,
              ),
              1,
              0,
          ),
      ],
  )
  def test_nullable_constraints_still_accept_null(self, schema, valid, invalid):
    """The null alternative is independent of enum and union constraints."""
    original = schema.model_copy(deep=True)
    validator = Draft202012Validator(gemini_to_json_schema(schema))
    assert validator.is_valid(None)
    assert validator.is_valid(valid)
    assert not validator.is_valid(invalid)
    assert schema == original

  def test_nullable_false_is_omitted(self):
    """Only an explicit True is meaningful; False is the default already."""
    schema = types.Schema(type=types.Type.STRING, nullable=False)

    assert gemini_to_json_schema(schema) == {"type": "string"}

  def test_string_constraints_are_renamed_to_camel_case(self):
    schema = types.Schema(
        type=types.Type.STRING,
        pattern="^a.*",
        min_length=2,
        max_length=8,
    )

    assert gemini_to_json_schema(schema) == {
        "type": "string",
        "pattern": "^a.*",
        "minLength": 2,
        "maxLength": 8,
    }

  def test_string_constraints_are_dropped_for_non_string_type(self):
    """minLength on an integer is not valid JSON Schema, so it must not leak."""
    schema = types.Schema(
        type=types.Type.INTEGER, min_length=2, max_length=8, minimum=1
    )

    assert gemini_to_json_schema(schema) == {"type": "integer", "minimum": 1}

  def test_numeric_constraints_are_dropped_for_string_type(self):
    """minimum/maximum are numeric keywords and do not apply to strings."""
    schema = types.Schema(
        type=types.Type.STRING, minimum=1, maximum=5, pattern="x"
    )

    assert gemini_to_json_schema(schema) == {"type": "string", "pattern": "x"}

  def test_numeric_constraints_are_kept_for_number_type(self):
    schema = types.Schema(type=types.Type.NUMBER, minimum=0.5, maximum=9.5)

    assert gemini_to_json_schema(schema) == {
        "type": "number",
        "minimum": 0.5,
        "maximum": 9.5,
    }

  def test_array_items_are_converted_recursively(self):
    """The item schema is itself a Gemini Schema and needs the same mapping."""
    schema = types.Schema(
        type=types.Type.ARRAY,
        items=types.Schema(type=types.Type.STRING, max_length=4),
        min_items=1,
        max_items=3,
    )

    assert gemini_to_json_schema(schema) == {
        "type": "array",
        "items": {"type": "string", "maxLength": 4},
        "minItems": 1,
        "maxItems": 3,
    }

  def test_array_without_items_omits_items_key(self):
    schema = types.Schema(type=types.Type.ARRAY)

    assert gemini_to_json_schema(schema) == {"type": "array"}

  def test_object_properties_are_converted_recursively(self):
    schema = types.Schema(
        type=types.Type.OBJECT,
        properties={
            "name": types.Schema(type=types.Type.STRING, max_length=10),
            "tags": types.Schema(
                type=types.Type.ARRAY,
                items=types.Schema(type=types.Type.STRING),
            ),
        },
        required=["name"],
        min_properties=1,
        max_properties=2,
    )

    assert gemini_to_json_schema(schema) == {
        "type": "object",
        "properties": {
            "name": {"type": "string", "maxLength": 10},
            "tags": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["name"],
        "minProperties": 1,
        "maxProperties": 2,
    }

  def test_property_ordering_is_not_emitted(self):
    """property_ordering is a Gemini hint with no JSON Schema equivalent."""
    schema = types.Schema(
        type=types.Type.OBJECT,
        properties={"b": types.Schema(type=types.Type.STRING)},
        property_ordering=["b"],
    )

    result = gemini_to_json_schema(schema)

    assert result == {"type": "object", "properties": {"b": {"type": "string"}}}

  def test_any_of_subschemas_are_converted_recursively(self):
    schema = types.Schema(
        any_of=[
            types.Schema(type=types.Type.STRING),
            types.Schema(type=types.Type.INTEGER, minimum=0),
        ]
    )

    result = gemini_to_json_schema(schema)

    assert result["anyOf"] == [
        {"type": "string"},
        {"type": "integer", "minimum": 0},
    ]
    validator = Draft202012Validator(result)
    validator.validate("record-7")
    validator.validate(7)
    for invalid in [None, -1, 1.5, True, [], {}]:
      assert not validator.is_valid(invalid)

  def test_explicit_type_still_constrains_any_of(self):
    """An explicit type is intersected with anyOf, not silently discarded."""
    schema = types.Schema(
        type=types.Type.STRING,
        any_of=[
            types.Schema(type=types.Type.STRING),
            types.Schema(type=types.Type.INTEGER),
        ],
    )

    result = gemini_to_json_schema(schema)
    validator = Draft202012Validator(result)

    validator.validate("record-7")
    assert not validator.is_valid(7)

  def test_object_any_of_of_objects_keeps_object_type(self):
    """OBJECT is kept when every anyOf branch is an object."""
    schema = types.Schema(
        type=types.Type.OBJECT,
        any_of=[
            types.Schema(type=types.Type.OBJECT, required=["a"]),
            types.Schema(type=types.Type.OBJECT, required=["b"]),
        ],
    )

    result = gemini_to_json_schema(schema)

    assert result["type"] == "object"
