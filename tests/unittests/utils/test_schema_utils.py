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

"""Tests for _schema_utils module."""

import functools
import inspect
import signal
import time
from typing import Annotated
from typing import Any
from typing import Optional

from google.adk.utils._callable_utils import get_type_hints_cached
from google.adk.utils._schema_utils import _strip_json_code_fence
from google.adk.utils._schema_utils import _unwrap_content_payload
from google.adk.utils._schema_utils import get_list_inner_type
from google.adk.utils._schema_utils import is_basemodel_schema
from google.adk.utils._schema_utils import is_list_of_basemodel
from google.adk.utils._schema_utils import lowercase_schema_types
from google.adk.utils._schema_utils import preprocess_args
from google.adk.utils._schema_utils import schema_to_json_schema
from google.adk.utils._schema_utils import validate_node_data
from google.adk.utils._schema_utils import validate_schema
from google.genai import types
import jsonschema
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import ValidationError
import pytest


class SampleModel(BaseModel):
  """Sample model for testing."""

  name: str
  value: int


class OtherModel(BaseModel):
  """Another model for testing."""

  tag: str


class TestIsBasemodelSchema:
  """Tests for is_basemodel_schema function."""

  def test_basemodel_class_returns_true(self):
    """Test that a BaseModel class returns True."""
    assert is_basemodel_schema(SampleModel)

  def test_list_of_basemodel_returns_false(self):
    """Test that list[BaseModel] returns False."""
    assert not is_basemodel_schema(list[SampleModel])

  def test_list_of_str_returns_false(self):
    """Test that list[str] returns False."""
    assert not is_basemodel_schema(list[str])

  def test_dict_returns_false(self):
    """Test that dict types return False."""
    assert not is_basemodel_schema(dict[str, int])

  def test_plain_str_returns_false(self):
    """Test that plain str returns False."""
    assert not is_basemodel_schema(str)

  def test_plain_int_returns_false(self):
    """Test that plain int returns False."""
    assert not is_basemodel_schema(int)

  def test_annotated_basemodel_returns_true(self):
    """Test that Annotated[BaseModel, ...] returns True."""
    assert is_basemodel_schema(
        Annotated[SampleModel, Field(description="A sample")]
    )


class TestIsListOfBasemodel:
  """Tests for is_list_of_basemodel function."""

  def test_list_of_basemodel_returns_true(self):
    """Test that list[BaseModel] returns True."""
    assert is_list_of_basemodel(list[SampleModel])

  def test_basemodel_class_returns_false(self):
    """Test that a plain BaseModel class returns False."""
    assert not is_list_of_basemodel(SampleModel)

  def test_list_of_str_returns_false(self):
    """Test that list[str] returns False."""
    assert not is_list_of_basemodel(list[str])

  def test_list_of_int_returns_false(self):
    """Test that list[int] returns False."""
    assert not is_list_of_basemodel(list[int])

  def test_dict_returns_false(self):
    """Test that dict types return False."""
    assert not is_list_of_basemodel(dict[str, int])

  def test_plain_list_returns_false(self):
    """Test that plain list (no type arg) returns False."""
    assert not is_list_of_basemodel(list)

  def test_is_list_of_basemodel_with_annotated(self):
    """Test is_list_of_basemodel unwraps Annotated inside list."""
    assert is_list_of_basemodel(
        list[Annotated[SampleModel, Field(description="A sample")]]
    )

  def test_is_list_of_basemodel_with_annotated_list(self):
    """Test is_list_of_basemodel unwraps outer Annotated on list[Model]."""
    schema = Annotated[list[SampleModel], Field(description="A list of models")]
    assert is_list_of_basemodel(schema)


class TestGetListInnerType:
  """Tests for get_list_inner_type function."""

  def test_list_of_basemodel_returns_inner_type(self):
    """Test that list[BaseModel] returns the inner type."""
    assert get_list_inner_type(list[SampleModel]) is SampleModel

  def test_get_list_inner_type_with_annotated(self):
    """Test get_list_inner_type unwraps Annotated inside list."""
    assert (
        get_list_inner_type(
            list[Annotated[SampleModel, Field(description="A sample")]]
        )
        is SampleModel
    )

  def test_get_list_inner_type_with_annotated_list(self):
    """Test get_list_inner_type unwraps outer Annotated on list[Model]."""
    schema = Annotated[list[SampleModel], Field(description="A list of models")]
    assert get_list_inner_type(schema) is SampleModel

  def test_basemodel_class_returns_none(self):
    """Test that a plain BaseModel class returns None."""
    assert get_list_inner_type(SampleModel) is None

  def test_list_of_str_returns_none(self):
    """Test that list[str] returns None."""
    assert get_list_inner_type(list[str]) is None

  def test_dict_returns_none(self):
    """Test that dict types return None."""
    assert get_list_inner_type(dict[str, int]) is None


class TestValidateSchema:
  """Tests for validate_schema function."""

  def test_basemodel_schema(self):
    """Test validation with a BaseModel schema."""
    json_text = '{"name": "test", "value": 42}'
    result = validate_schema(SampleModel, json_text)
    assert result == {"name": "test", "value": 42}

  def test_basemodel_schema_excludes_none(self):
    """Test that None values are excluded from the result."""

    class ModelWithOptional(BaseModel):
      name: str
      optional_field: str | None = None

    json_text = '{"name": "test", "optional_field": null}'
    result = validate_schema(ModelWithOptional, json_text)
    assert result == {"name": "test"}

  def test_list_of_basemodel_schema(self):
    """Test validation with a list[BaseModel] schema."""
    json_text = '[{"name": "item1", "value": 1}, {"name": "item2", "value": 2}]'
    result = validate_schema(list[SampleModel], json_text)
    assert result == [
        {"name": "item1", "value": 1},
        {"name": "item2", "value": 2},
    ]

  def test_validate_schema_with_annotated_list_of_basemodel(self):
    """Test validate_schema with list[Annotated[Model, ...]]."""
    json_text = '[{"name": "test", "value": 42}]'
    result = validate_schema(
        list[Annotated[SampleModel, Field(description="A sample")]], json_text
    )
    assert result == [{"name": "test", "value": 42}]

  def test_validate_schema_with_annotated_basemodel(self):
    """Test validate_schema with Annotated[SampleModel, ...] validates and parses."""
    json_text = '{"name": "test", "value": "42"}'
    result = validate_schema(
        Annotated[SampleModel, Field(description="A sample")], json_text
    )
    assert result == {"name": "test", "value": 42}

  def test_list_of_str_schema(self):
    """Test validation with a list[str] schema."""
    json_text = '["a", "b", "c"]'
    result = validate_schema(list[str], json_text)
    assert result == ["a", "b", "c"]

  def test_dict_schema(self):
    """Test validation with a dict schema."""
    json_text = '{"key1": 1, "key2": 2}'
    result = validate_schema(dict[str, int], json_text)
    assert result == {"key1": 1, "key2": 2}

  def test_list_of_str_schema_rejects_wrong_element_type(self):
    """Test that list[str] rejects a value with non-str elements."""
    with pytest.raises(ValidationError):
      validate_schema(list[str], "[1, 2, 3]")

  def test_dict_schema_rejects_wrong_value_type(self):
    """Test that dict[str, int] rejects a value with non-int values."""
    with pytest.raises(ValidationError):
      validate_schema(dict[str, int], '{"a": "x"}')

  def test_raw_json_schema_dict_validates(self):
    """Test that a raw JSON Schema dict validates the parsed value."""
    schema = {
        "type": "object",
        "properties": {"a": {"type": "string"}},
        "required": ["a"],
    }
    assert validate_schema(schema, '{"a": "ok"}') == {"a": "ok"}

  def test_raw_json_schema_dict_rejects_invalid_value(self):
    """Test that a raw JSON Schema dict rejects a non-conforming value."""
    schema = {
        "type": "object",
        "properties": {"a": {"type": "string"}},
        "required": ["a"],
    }
    with pytest.raises(jsonschema.ValidationError):
      validate_schema(schema, '{"a": 1}')

  def test_types_schema_validates(self):
    """Test that a types.Schema validates the parsed value."""
    schema = types.Schema(
        type="OBJECT",
        properties={"a": types.Schema(type="STRING")},
        required=["a"],
    )
    assert validate_schema(schema, '{"a": "ok"}') == {"a": "ok"}

  def test_types_schema_rejects_invalid_value(self):
    """Test that a types.Schema rejects a non-conforming value."""
    schema = types.Schema(
        type="OBJECT",
        properties={"a": types.Schema(type="STRING")},
        required=["a"],
    )
    with pytest.raises(jsonschema.ValidationError):
      validate_schema(schema, '{"a": 1}')

  @pytest.mark.parametrize(
      ("schema", "payload", "expected"),
      [
          (types.Schema(type="STRING", nullable=True), "null", None),
          (types.Schema(type="STRING", nullable=True), '"value"', "value"),
          (
              types.Schema(
                  type="OBJECT",
                  properties={"a": types.Schema(type="STRING", nullable=True)},
                  required=["a"],
              ),
              '{"a": null}',
              {"a": None},
          ),
          (
              types.Schema(
                  type="ARRAY",
                  items=types.Schema(type="INTEGER", nullable=True),
              ),
              "[null, 1]",
              [None, 1],
          ),
          (
              types.Schema(any_of=[types.Schema(type="STRING")], nullable=True),
              "null",
              None,
          ),
      ],
  )
  def test_types_schema_preserves_nullable(self, schema, payload, expected):
    assert validate_schema(schema, payload) == expected

  def test_types_schema_any_of_rejects_invalid_value(self):
    """Test that types.Schema's any_of (aliased to anyOf) is enforced."""
    schema = types.Schema(
        type="OBJECT",
        properties={
            "a": types.Schema(
                any_of=[
                    types.Schema(type="STRING"),
                    types.Schema(type="NUMBER"),
                ]
            )
        },
        required=["a"],
    )
    with pytest.raises(jsonschema.ValidationError):
      validate_schema(schema, '{"a": true}')

  def test_types_schema_additional_properties_rejects_extra_field(self):
    """Test that types.Schema's additional_properties (aliased) is enforced."""
    schema = types.Schema(
        type="OBJECT",
        properties={"a": types.Schema(type="STRING")},
        required=["a"],
        additional_properties=False,
    )
    with pytest.raises(jsonschema.ValidationError):
      validate_schema(schema, '{"a": "ok", "unexpected_extra_field": 123}')

  def test_json_code_fence_is_stripped(self):
    """Test that a ```json fenced payload is unwrapped before validation."""
    json_text = '```json\n{"name": "test", "value": 42}\n```'
    result = validate_schema(SampleModel, json_text)
    assert result == {"name": "test", "value": 42}

  def test_uppercase_json_code_fence_is_stripped(self):
    """Test that an uppercase language tag is not left in the payload."""
    json_text = '```JSON\n{"name": "test", "value": 42}\n```'
    result = validate_schema(SampleModel, json_text)
    assert result == {"name": "test", "value": 42}

  def test_other_language_tag_code_fence_is_stripped(self):
    """Test that any language tag on the fence is unwrapped."""
    json_text = '```python\n{"name": "test", "value": 42}\n```'
    result = validate_schema(SampleModel, json_text)
    assert result == {"name": "test", "value": 42}

  def test_bare_code_fence_is_stripped(self):
    """Test that a fence without a language tag is unwrapped."""
    json_text = '```\n{"name": "test", "value": 42}\n```'
    result = validate_schema(SampleModel, json_text)
    assert result == {"name": "test", "value": 42}

  def test_code_fence_with_surrounding_whitespace_is_stripped(self):
    """Test that whitespace around the fence does not break unwrapping."""
    json_text = '  \n```json\n{"name": "test", "value": 42}\n```  \n'
    result = validate_schema(SampleModel, json_text)
    assert result == {"name": "test", "value": 42}

  def test_list_schema_code_fence_is_stripped(self):
    """Test that a fenced list[BaseModel] payload is unwrapped."""
    json_text = '```json\n[{"name": "item1", "value": 1}]\n```'
    result = validate_schema(list[SampleModel], json_text)
    assert result == [{"name": "item1", "value": 1}]

  def test_plain_json_is_unaffected(self):
    """Test that unfenced JSON is validated unchanged."""
    json_text = '{"name": "test", "value": 42}'
    result = validate_schema(SampleModel, json_text)
    assert result == {"name": "test", "value": 42}

  def test_backticks_inside_value_are_preserved(self):
    """Test that triple backticks inside a valid JSON value are not stripped."""
    json_text = '{"name": "```", "value": 42}'
    result = validate_schema(SampleModel, json_text)
    assert result == {"name": "```", "value": 42}

  def test_unclosed_code_fence_with_whitespace_does_not_hang(self):
    """Test that an unclosed code fence with large whitespace runs does not ReDoS."""
    payload = "```json\n" + " " * 5000 + "x"
    if hasattr(signal, "SIGALRM"):
      old_handler = signal.signal(
          signal.SIGALRM,
          lambda s, f: pytest.fail("Test timed out - possible ReDoS"),
      )
      signal.alarm(2)
      try:
        start = time.perf_counter()
        result = _strip_json_code_fence(payload)
        elapsed = time.perf_counter() - start
      finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)
    else:
      start = time.perf_counter()
      result = _strip_json_code_fence(payload)
      elapsed = time.perf_counter() - start
    assert result == payload
    assert elapsed < 1.0

  def test_strip_json_code_fence_variations(self):
    """Test various markdown fence configurations."""
    assert _strip_json_code_fence('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert _strip_json_code_fence('```\n{"a": 1}\n```') == '{"a": 1}'
    assert _strip_json_code_fence('```   \n{"a": 1}\n```') == '{"a": 1}'
    assert _strip_json_code_fence('```json  {"a": 1}```') == '{"a": 1}'
    assert _strip_json_code_fence('{"a": 1}') == '{"a": 1}'
    assert _strip_json_code_fence("```") == "```"
    assert _strip_json_code_fence("") == ""


class TestValidateNodeData:
  """Tests for validate_node_data function."""

  @pytest.mark.parametrize("with_media", [False, True])
  @pytest.mark.parametrize("preserve_content", [False, True])
  @pytest.mark.parametrize("schema", [str, SampleModel, str | SampleModel])
  def test_content_thoughts_are_excluded_from_validated_text(
      self, schema, preserve_content, with_media
  ):
    """Only answer text is validated or returned as a typed node payload."""
    answer = "hello" if schema is str else '{"name": "test", "value": 42}'
    media = (
        [types.Part(inline_data=types.Blob(data=b"img", mime_type="image/png"))]
        if with_media
        else []
    )
    data = types.Content(
        role="model",
        parts=[
            *media,
            types.Part(text="Let me think first.", thought=True),
            types.Part(text=answer),
        ],
    )

    result = validate_node_data(schema, data, preserve_content=preserve_content)

    if preserve_content:
      assert result == types.Content(
          role="model", parts=[*media, types.Part(text=answer)]
      )
    else:
      assert result == (
          answer if schema is str else {"name": "test", "value": 42}
      )

  def test_none_schema_or_data_returns_data(self):
    """Bypasses validation if schema or data is None."""
    assert validate_node_data(None, "some_data") == "some_data"
    assert validate_node_data(SampleModel, None) is None

  def test_dict_or_types_schema_returns_data(self):
    """Bypasses validation if schema is dict or types.Schema."""
    assert validate_node_data({"key": int}, "some_data") == "some_data"
    # Mock types.Schema
    schema = types.Schema(type=types.Type.STRING)
    assert validate_node_data(schema, "some_data") == "some_data"

  def test_content_schema_returns_data(self):
    """Bypasses validation if target schema is types.Content or subclass."""
    result = validate_node_data(
        types.Content, types.Content(role="user", parts=[])
    )
    assert result == {"role": "user", "parts": []}

  @pytest.mark.parametrize(
      "schema",
      [
          Annotated[types.Content, "content"],
          Annotated[types.Content, "content"] | None,
      ],
  )
  def test_annotated_content_schema_preserves_content(self, schema):
    """Content annotations keep the message instead of parsing its text."""
    data = types.Content(role="user", parts=[types.Part(text='{"value": 42}')])

    assert validate_node_data(schema, data) == data.model_dump(
        exclude_none=True
    )

  def test_annotated_string_schema_enforces_constraints(self):
    """Text conversion still validates the metadata on the string schema."""
    data = types.Content(parts=[types.Part(text="1")])

    with pytest.raises(ValidationError, match="at least 2 characters"):
      validate_node_data(Annotated[str, Field(min_length=2)], data)

  @pytest.mark.parametrize(
      "schema",
      [
          str | Annotated[types.Content, "content"],
          Annotated[str, "text"] | Annotated[types.Content, "content"],
      ],
  )
  def test_union_with_annotated_content_arm_expects_text(self, schema):
    """An Annotated Content arm does not stop a str union from taking text."""
    data = types.Content(parts=[types.Part(text='{"value": 42}')])

    assert validate_node_data(schema, data) == '{"value": 42}'

  @pytest.mark.parametrize(
      "annotation", [Annotated[Any, "x"], Annotated[object, "x"]]
  )
  def test_fan_out_with_annotated_any_parses_list(self, annotation):
    """Annotated Any fans out a JSON list like plain Any does."""
    data = types.Content(parts=[types.Part(text="[1, 2]")])

    assert _unwrap_content_payload(data, annotation, fan_out_list=True) == [
        1,
        2,
    ]

  def test_plain_basemodel_schema_validates_raw_dict(self):
    """Validates raw dict data against BaseModel schema."""
    result = validate_node_data(SampleModel, {"name": "test", "value": 42})
    assert result == {"name": "test", "value": 42}

  @pytest.mark.parametrize(
      "data", [{"city_name": "Paris"}, {"cityName": "Paris"}]
  )
  def test_aliased_schema_accepts_field_name_and_alias(self, data):
    """Data keyed by field name validates even if the schema disallows it."""

    class Stop(BaseModel):
      model_config = ConfigDict(validate_by_name=False)
      city_name: str = Field(validation_alias="cityName")

    assert validate_node_data(Stop, data) == {"city_name": "Paris"}

  def test_content_data_and_preserve_content(self):
    """Validates wrapped content and wraps result back into Content."""
    data = types.Content(
        role="user",
        parts=[types.Part(text='{"name": "test", "value": 42}')],
    )
    result = validate_node_data(SampleModel, data, preserve_content=True)
    assert isinstance(result, types.Content)
    assert result.role == "user"
    assert len(result.parts) == 1
    assert result.parts[0].text == '{"name": "test", "value": 42}'

  def test_content_data_no_preserve_content(self):
    """Validates wrapped content and returns unwrapped dictionary."""
    data = types.Content(
        role="user",
        parts=[types.Part(text='{"name": "test", "value": 42}')],
    )
    result = validate_node_data(SampleModel, data, preserve_content=False)
    assert isinstance(result, dict)
    assert result == {"name": "test", "value": 42}

  def test_raw_json_string_validated_against_basemodel_schema(self):
    """Raw JSON string fails validation against BaseModel schema (not auto-parsed)."""
    with pytest.raises(ValidationError):
      validate_node_data(SampleModel, '{"name": "test", "value": 42}')

  def test_raw_string_not_parsed_with_str_schema(self):
    """Bypasses JSON parsing if schema is str."""
    result = validate_node_data(str, "hello")
    assert result == "hello"


class TestSchemaToJsonSchema:
  """Tests for schema_to_json_schema function."""

  def test_dict_schema_is_returned_unchanged(self):
    """A raw dict is already JSON Schema, so it must not be re-derived."""
    raw = {"type": "object", "properties": {"name": {"type": "string"}}}
    assert schema_to_json_schema(raw) is raw

  def test_basemodel_schema_describes_its_fields(self):
    result = schema_to_json_schema(SampleModel)
    assert result["type"] == "object"
    assert result["properties"]["name"]["type"] == "string"
    assert result["properties"]["value"]["type"] == "integer"
    # Neither field has a default, so both are required.
    assert sorted(result["required"]) == ["name", "value"]

  def test_builtin_generic_schema_becomes_an_array(self):
    result = schema_to_json_schema(list[str])
    assert result == {"type": "array", "items": {"type": "string"}}

  def test_list_of_basemodel_schema_becomes_an_array_of_objects(self):
    result = schema_to_json_schema(list[SampleModel])
    assert result["type"] == "array"
    # The item schema is emitted by reference into $defs rather than inline.
    ref = result["items"]["$ref"].rsplit("/", 1)[-1]
    assert result["$defs"][ref]["properties"]["name"]["type"] == "string"

  def test_genai_schema_becomes_lowercase_json_schema(self):
    schema = types.Schema(
        type=types.Type.OBJECT,
        properties={
            "name": types.Schema(type=types.Type.STRING),
            "note": types.Schema(
                any_of=[
                    types.Schema(type=types.Type.STRING),
                    types.Schema(type=types.Type.NULL),
                ]
            ),
        },
    )
    assert schema_to_json_schema(schema) == {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "note": {
                "anyOf": [
                    {"type": "string"},
                    {"type": "null"},
                ]
            },
        },
    }


class TestLowercaseSchemaTypes:
  """Tests for lowercase_schema_types function."""

  def test_properties_and_items_are_lowercased(self):
    schema = {
        "type": "OBJECT",
        "properties": {
            "name": {"type": "STRING"},
            "age": {"type": "INTEGER"},
            "tags": {"type": "ARRAY", "items": {"type": "STRING"}},
        },
    }
    lowercase_schema_types(schema)
    assert schema["type"] == "object"
    assert schema["properties"]["name"]["type"] == "string"
    assert schema["properties"]["age"]["type"] == "integer"
    assert schema["properties"]["tags"]["type"] == "array"
    assert schema["properties"]["tags"]["items"]["type"] == "string"

  def test_union_branches_are_lowercased_under_either_spelling(self):
    schema = {"anyOf": [{"type": "STRING"}], "any_of": [{"type": "NUMBER"}]}
    lowercase_schema_types(schema)
    assert schema["anyOf"][0]["type"] == "string"
    assert schema["any_of"][0]["type"] == "number"

  def test_a_list_valued_type_is_lowercased_entry_by_entry(self):
    schema = {"type": ["STRING", "NULL"]}
    lowercase_schema_types(schema)
    assert schema["type"] == ["string", "null"]

  def test_referenced_definitions_are_lowercased(self):
    schema = {
        "$defs": {"Item": {"type": "OBJECT"}},
        "definitions": {"LegacyItem": {"type": "STRING"}},
    }
    lowercase_schema_types(schema)
    assert schema["$defs"]["Item"]["type"] == "object"
    assert schema["definitions"]["LegacyItem"]["type"] == "string"

  def test_a_list_of_schemas_is_accepted(self):
    schemas = [{"type": "STRING"}, {"type": "BOOLEAN"}]
    lowercase_schema_types(schemas)
    assert [schema["type"] for schema in schemas] == ["string", "boolean"]

  def test_non_schema_values_keep_their_type_key(self):
    """A ``type`` key inside a default value is data, not a schema keyword."""
    schema = {"type": "OBJECT", "default": {"type": "NOT_A_SCHEMA"}}
    lowercase_schema_types(schema)
    assert schema["type"] == "object"
    assert schema["default"]["type"] == "NOT_A_SCHEMA"

  def test_a_genai_schema_dump_is_lowercased(self):
    schema = types.Schema(
        type=types.Type.OBJECT,
        properties={"name": types.Schema(type=types.Type.STRING)},
    ).model_dump(exclude_none=True, mode="json")
    lowercase_schema_types(schema)
    assert schema["type"] == "object"
    assert schema["properties"]["name"]["type"] == "string"


class TestPreprocessArgs:
  """Tests for preprocess_args function."""

  def test_preprocess_args_converts_pydantic_model(self):
    def model_fn(data: SampleModel, note: Optional[SampleModel] = None):
      pass

    sig = inspect.signature(model_fn)
    hints = get_type_hints_cached(model_fn)
    raw_args = {
        "data": {"name": "custom", "value": 42},
        "note": {"name": "default", "value": 10},
    }
    coerced = preprocess_args(raw_args, sig, hints)

    assert isinstance(coerced["data"], SampleModel)
    assert coerced["data"].value == 42
    assert coerced["data"].name == "custom"
    assert isinstance(coerced["note"], SampleModel)
    assert coerced["note"].value == 10

  def test_preprocess_args_converts_list_of_models(self):
    def list_fn(items: list[SampleModel]):
      pass

    sig = inspect.signature(list_fn)
    hints = get_type_hints_cached(list_fn)
    raw_args = {
        "items": [{"name": "one", "value": 1}, {"name": "two", "value": 2}]
    }
    coerced = preprocess_args(raw_args, sig, hints)

    assert len(coerced["items"]) == 2
    assert isinstance(coerced["items"][0], SampleModel)
    assert coerced["items"][0].value == 1
    assert isinstance(coerced["items"][1], SampleModel)
    assert coerced["items"][1].value == 2

  def test_preprocess_args_optional_and_union(self):
    def union_fn(
        user: SampleModel | None = None,
        item: Optional[OtherModel] = None,
        count: int = 10,
    ):
      pass

    sig = inspect.signature(union_fn)
    hints = get_type_hints_cached(union_fn)
    dict_args = {
        "user": {"name": "Alice", "value": 42},
        "item": {"tag": "custom_tag"},
        "count": 20,
    }
    coerced = preprocess_args(dict_args, sig, hints)
    assert isinstance(coerced["user"], SampleModel)
    assert coerced["user"].name == "Alice"
    assert isinstance(coerced["item"], OtherModel)
    assert coerced["item"].tag == "custom_tag"
    assert coerced["count"] == 20

    existing = SampleModel(name="existing", value=99)
    existing_other = OtherModel(tag="existing_tag")
    raw_args = {"user": existing, "item": existing_other, "count": 20}
    coerced_existing = preprocess_args(raw_args, sig, hints)
    assert coerced_existing["user"] is existing
    assert coerced_existing["item"] is existing_other

    invalid_args = {"user": "not_a_dict", "item": 123}
    coerced_invalid = preprocess_args(invalid_args, sig, hints)
    assert coerced_invalid["user"] == "not_a_dict"
    assert coerced_invalid["item"] == 123

  def test_preprocess_args_optional_list_of_models(self):
    def optional_list_fn(
        items: Optional[list[SampleModel]] = None,
        pipe_items: list[OtherModel] | None = None,
    ):
      pass

    sig = inspect.signature(optional_list_fn)
    hints = get_type_hints_cached(optional_list_fn)
    raw_args = {
        "items": [{"name": "one", "value": 1}],
        "pipe_items": [{"tag": "tagged"}],
    }
    coerced = preprocess_args(raw_args, sig, hints)
    assert isinstance(coerced["items"], list)
    assert len(coerced["items"]) == 1
    assert isinstance(coerced["items"][0], SampleModel)
    assert coerced["items"][0].name == "one"
    assert coerced["items"][0].value == 1

    assert isinstance(coerced["pipe_items"], list)
    assert len(coerced["pipe_items"]) == 1
    assert isinstance(coerced["pipe_items"][0], OtherModel)
    assert coerced["pipe_items"][0].tag == "tagged"

  def test_preprocess_args_partial_converts_pydantic_model(self):
    def model_fn(x: int, data: SampleModel) -> int:
      return x + data.value

    partial_fn = functools.partial(model_fn, x=10)
    sig = inspect.signature(partial_fn)
    hints = get_type_hints_cached(partial_fn)
    raw_args = {"data": {"name": "partial", "value": 32}}
    coerced = preprocess_args(raw_args, sig, hints)

    assert isinstance(coerced["data"], SampleModel)
    assert coerced["data"].value == 32
    assert coerced["data"].name == "partial"

  def test_preprocess_args_signature_none_returns_copy(self):
    raw_args = {"a": 1, "b": "val"}
    result = preprocess_args(raw_args, None)
    assert result == raw_args
    assert result is not raw_args
