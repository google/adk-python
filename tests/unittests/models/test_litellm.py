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
# limitations under the License

import base64
import contextlib
import json
import logging
import os
import sys
import tempfile
from types import MappingProxyType
from typing import Annotated
from typing import Any
from typing import Callable
from typing import ForwardRef
from typing import Literal
import unittest
from unittest.mock import ANY
from unittest.mock import AsyncMock
from unittest.mock import MagicMock
from unittest.mock import Mock
from unittest.mock import patch
import warnings

from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.flows.llm_flows.context import _fencing
from google.adk.models.lite_llm import _aggregate_streaming_thought_parts
from google.adk.models.lite_llm import _append_fallback_user_content_if_missing
from google.adk.models.lite_llm import _apply_provider_finish_reason
from google.adk.models.lite_llm import _BraceDepthTracker
from google.adk.models.lite_llm import _build_function_declaration_log
from google.adk.models.lite_llm import _build_tool_call_from_json_dict
from google.adk.models.lite_llm import _content_to_message_param
from google.adk.models.lite_llm import _convert_reasoning_value_to_parts
from google.adk.models.lite_llm import _extract_gemini_model_from_litellm
from google.adk.models.lite_llm import _extract_reasoning_value
from google.adk.models.lite_llm import _extract_thought_signature_from_tool_call
from google.adk.models.lite_llm import _FILE_ID_REQUIRED_PROVIDERS
from google.adk.models.lite_llm import _FINISH_REASON_MAPPING
from google.adk.models.lite_llm import _function_declaration_to_tool_param
from google.adk.models.lite_llm import _get_completion_inputs
from google.adk.models.lite_llm import _get_content
from google.adk.models.lite_llm import _get_provider_from_model
from google.adk.models.lite_llm import _get_upload_params
from google.adk.models.lite_llm import _is_anthropic_model
from google.adk.models.lite_llm import _is_anthropic_provider
from google.adk.models.lite_llm import _is_anthropic_route
from google.adk.models.lite_llm import _is_file_uri_supported
from google.adk.models.lite_llm import _is_litellm_gemini_model
from google.adk.models.lite_llm import _is_litellm_map_schema
from google.adk.models.lite_llm import _is_litellm_vertex_model
from google.adk.models.lite_llm import _is_proxied_model
from google.adk.models.lite_llm import _looks_like_openai_file_id
from google.adk.models.lite_llm import _message_to_generate_content_response
from google.adk.models.lite_llm import _MISSING_TOOL_RESULT_MESSAGE
from google.adk.models.lite_llm import _model_response_to_chunk
from google.adk.models.lite_llm import _model_response_to_generate_content_response
from google.adk.models.lite_llm import _parse_deepseek_tool_calls_from_text
from google.adk.models.lite_llm import _parse_tool_call_arguments
from google.adk.models.lite_llm import _parse_tool_calls_from_text
from google.adk.models.lite_llm import _prepare_litellm_response_format
from google.adk.models.lite_llm import _redact_file_uri_for_log
from google.adk.models.lite_llm import _redirect_litellm_loggers_to_stdout
from google.adk.models.lite_llm import _safe_json_serialize
from google.adk.models.lite_llm import _schema_to_dict
from google.adk.models.lite_llm import _split_message_content_and_tool_calls
from google.adk.models.lite_llm import _THOUGHT_SIGNATURE_SEPARATOR
from google.adk.models.lite_llm import _to_litellm_response_format
from google.adk.models.lite_llm import _to_litellm_role
from google.adk.models.lite_llm import _warn_gemini_via_litellm
from google.adk.models.lite_llm import FunctionChunk
from google.adk.models.lite_llm import LiteLlm
from google.adk.models.lite_llm import LiteLLMClient
from google.adk.models.lite_llm import ReasoningChunk
from google.adk.models.lite_llm import TextChunk
from google.adk.models.lite_llm import UsageMetadataChunk
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.utils._schema_utils import enforce_strict_openai_schema
from google.genai import types
from jsonschema import Draft202012Validator
import litellm
from litellm import ChatCompletionAssistantMessage
from litellm import ChatCompletionMessageToolCall
from litellm import Function
from litellm.llms.vertex_ai.gemini import vertex_and_google_ai_studio_gemini
from litellm.types.utils import ChatCompletionDeltaToolCall
from litellm.types.utils import Choices
from litellm.types.utils import Delta
from litellm.types.utils import ModelResponse
from litellm.types.utils import ModelResponseStream
from litellm.types.utils import StreamingChoices
from pydantic import BaseModel
from pydantic import Field
import pytest
from pytest_mock import MockerFixture

LLM_REQUEST_WITH_FUNCTION_DECLARATION = LlmRequest(
    contents=[
        types.Content(
            role="user", parts=[types.Part.from_text(text="Test prompt")]
        )
    ],
    config=types.GenerateContentConfig(
        tools=[
            types.Tool(
                function_declarations=[
                    types.FunctionDeclaration(
                        name="test_function",
                        description="Test function description",
                        parameters=types.Schema(
                            type=types.Type.OBJECT,
                            properties={
                                "test_arg": types.Schema(
                                    type=types.Type.STRING
                                ),
                                "array_arg": types.Schema(
                                    type=types.Type.ARRAY,
                                    items={
                                        "type": types.Type.STRING,
                                    },
                                ),
                                "nested_arg": types.Schema(
                                    type=types.Type.OBJECT,
                                    properties={
                                        "nested_key1": types.Schema(
                                            type=types.Type.STRING
                                        ),
                                        "nested_key2": types.Schema(
                                            type=types.Type.STRING
                                        ),
                                    },
                                ),
                            },
                        ),
                    )
                ]
            )
        ],
    ),
)

FILE_URI_TEST_CASES = [
    pytest.param("gs://bucket/document.pdf", "application/pdf", id="pdf"),
    pytest.param("gs://bucket/data.json", "application/json", id="json"),
    pytest.param("gs://bucket/data.txt", "text/plain", id="txt"),
]

FILE_BYTES_TEST_CASES = [
    pytest.param(
        b"test_pdf_data",
        "application/pdf",
        "data:application/pdf;base64,dGVzdF9wZGZfZGF0YQ==",
        id="pdf",
    ),
    pytest.param(
        b'{"hello":"world"}',
        "application/json",
        "data:application/json;base64,eyJoZWxsbyI6IndvcmxkIn0=",
        id="json",
    ),
]

STREAMING_MODEL_RESPONSE = [
    ModelResponseStream(
        model="test_model",
        choices=[
            StreamingChoices(
                finish_reason=None,
                delta=Delta(
                    role="assistant",
                    content="zero, ",
                ),
            )
        ],
    ),
    ModelResponseStream(
        model="test_model",
        choices=[
            StreamingChoices(
                finish_reason=None,
                delta=Delta(
                    role="assistant",
                    content="one, ",
                ),
            )
        ],
    ),
    ModelResponseStream(
        model="test_model",
        choices=[
            StreamingChoices(
                finish_reason=None,
                delta=Delta(
                    role="assistant",
                    content="two:",
                ),
            )
        ],
    ),
    ModelResponseStream(
        model="test_model",
        choices=[
            StreamingChoices(
                finish_reason=None,
                delta=Delta(
                    role="assistant",
                    tool_calls=[
                        ChatCompletionDeltaToolCall(
                            type="function",
                            id="test_tool_call_id",
                            function=Function(
                                name="test_function",
                                arguments='{"test_arg": "test_',
                            ),
                            index=0,
                        )
                    ],
                ),
            )
        ],
    ),
    ModelResponseStream(
        model="test_model",
        choices=[
            StreamingChoices(
                finish_reason=None,
                delta=Delta(
                    role="assistant",
                    tool_calls=[
                        ChatCompletionDeltaToolCall(
                            type="function",
                            id=None,
                            function=Function(
                                name=None,
                                arguments='value"}',
                            ),
                            index=0,
                        )
                    ],
                ),
            )
        ],
    ),
    ModelResponseStream(
        model="test_model",
        choices=[
            StreamingChoices(
                finish_reason="tool_use",
            )
        ],
    ),
]


class _StructuredOutput(BaseModel):
  value: int = Field(description="Value to emit")


class _ModelDumpOnly:
  """Test helper that mimics objects exposing only model_dump."""

  def __init__(self):
    self._schema = {
        "type": "object",
        "properties": {"foo": {"type": "string"}},
    }

  def model_dump(self, *, exclude_none=True, mode="json"):
    # The method signature matches pydantic BaseModel.model_dump to simulate
    # google.genai schema-like objects.
    del exclude_none
    del mode
    return self._schema


async def test_get_completion_inputs_formats_pydantic_schema_for_litellm():
  llm_request = LlmRequest(
      config=types.GenerateContentConfig(response_schema=_StructuredOutput)
  )

  _, _, response_format, _, _ = await _get_completion_inputs(
      llm_request, model="gemini/gemini-2.5-flash"
  )

  assert response_format == {
      "type": "json_object",
      "response_schema": _StructuredOutput.model_json_schema(),
  }


def test_to_litellm_response_format_passes_preformatted_dict():
  response_format = {
      "type": "json_object",
      "response_schema": {
          "type": "object",
          "properties": {"foo": {"type": "string"}},
      },
  }

  assert (
      _to_litellm_response_format(
          response_format, model="gemini/gemini-2.5-flash"
      )
      == response_format
  )


def test_to_litellm_response_format_wraps_json_schema_dict():
  schema = {
      "type": "object",
      "properties": {"foo": {"type": "string"}},
  }

  formatted = _to_litellm_response_format(
      schema, model="gemini/gemini-2.5-flash"
  )
  assert formatted["type"] == "json_object"
  assert formatted["response_schema"] == schema


def test_to_litellm_response_format_handles_model_dump_object():
  schema_obj = _ModelDumpOnly()

  formatted = _to_litellm_response_format(
      schema_obj, model="gemini/gemini-2.5-flash"
  )

  assert formatted["type"] == "json_object"
  assert formatted["response_schema"] == schema_obj.model_dump()


def test_nullable_object_response_schema_keeps_strict_validation():
  """Nullable objects keep strict object constraints in the non-null branch."""
  schema = types.Schema(
      type=types.Type.OBJECT,
      properties={
          "details": types.Schema(
              type=types.Type.OBJECT,
              nullable=True,
              properties={"name": types.Schema(type=types.Type.STRING)},
          )
      },
  )

  formatted = _to_litellm_response_format(schema, model="gpt-4o-mini")

  validator = Draft202012Validator(formatted["json_schema"]["schema"])
  assert validator.is_valid({"details": None})
  assert validator.is_valid({"details": {"name": "Paris"}})
  assert not validator.is_valid({"details": {}})
  assert not validator.is_valid({"details": {"name": "Paris", "extra": 1}})
  assert schema.properties["details"].nullable is True


@pytest.mark.parametrize("use_json_schema", [False, True])
def test_tool_parameters_preserve_nullable_values(use_json_schema):
  """Both declaration formats advertise null as a valid tool argument."""
  schema = types.Schema(
      type=types.Type.OBJECT,
      properties={"city": types.Schema(type=types.Type.STRING, nullable=True)},
      required=["city"],
  )
  declaration = types.FunctionDeclaration(name="weather")
  if use_json_schema:
    declaration.parameters_json_schema = schema.model_dump(
        by_alias=True, exclude_none=True, mode="json"
    )
  else:
    declaration.parameters = schema

  tool = _function_declaration_to_tool_param(declaration)

  validator = Draft202012Validator(tool["function"]["parameters"])
  assert validator.is_valid({"city": None})
  assert validator.is_valid({"city": "Paris"})
  assert not validator.is_valid({"city": 7})
  assert schema.properties["city"].nullable is True


def test_to_litellm_response_format_handles_genai_schema_instance():
  schema_instance = types.Schema(
      type=types.Type.OBJECT,
      properties={"foo": types.Schema(type=types.Type.STRING)},
      required=["foo"],
  )

  formatted = _to_litellm_response_format(
      schema_instance, model="gemini/gemini-2.5-flash"
  )
  assert formatted["type"] == "json_object"
  assert formatted["response_schema"] == schema_instance.model_dump(
      by_alias=True, exclude_none=True, mode="json"
  )


def test_to_litellm_response_format_preserves_any_of_for_genai_schema():
  schema = types.Schema(
      type=types.Type.OBJECT,
      properties={
          "value": types.Schema(
              any_of=[
                  types.Schema(type=types.Type.STRING),
                  types.Schema(type=types.Type.NUMBER),
              ]
          )
      },
      required=["value"],
  )
  formatted = _to_litellm_response_format(schema, model="gpt-4o-mini")
  assert formatted["type"] == "json_schema"
  value_schema = formatted["json_schema"]["schema"]["properties"]["value"]
  assert "any_of" not in value_schema
  assert value_schema["anyOf"] == [{"type": "string"}, {"type": "number"}]


def test_to_litellm_response_format_uses_json_schema_for_openai_model():
  """Test that OpenAI models use json_schema format instead of response_schema."""
  formatted = _to_litellm_response_format(
      _StructuredOutput, model="gpt-4o-mini"
  )

  assert formatted["type"] == "json_schema"
  assert "json_schema" in formatted
  assert formatted["json_schema"]["name"] == "_StructuredOutput"
  assert formatted["json_schema"]["strict"] is True
  assert formatted["json_schema"]["schema"]["additionalProperties"] is False
  assert "additionalProperties" in formatted["json_schema"]["schema"]


def test_to_litellm_response_format_uses_response_schema_for_gemini_model():
  """Test that Gemini models continue to use response_schema format."""
  formatted = _to_litellm_response_format(
      _StructuredOutput, model="gemini/gemini-2.5-flash"
  )

  assert formatted["type"] == "json_object"
  assert "response_schema" in formatted
  assert formatted["response_schema"] == _StructuredOutput.model_json_schema()


def test_to_litellm_response_format_uses_response_schema_for_vertex_gemini():
  """Test that Vertex AI Gemini models use response_schema format."""
  formatted = _to_litellm_response_format(
      _StructuredOutput, model="vertex_ai/gemini-2.5-flash"
  )

  assert formatted["type"] == "json_object"
  assert "response_schema" in formatted
  assert formatted["response_schema"] == _StructuredOutput.model_json_schema()


def test_to_litellm_response_format_uses_json_schema_for_azure_openai():
  """Test that Azure OpenAI models use json_schema format."""
  formatted = _to_litellm_response_format(
      _StructuredOutput, model="azure/gpt-4o"
  )

  assert formatted["type"] == "json_schema"
  assert "json_schema" in formatted
  assert formatted["json_schema"]["name"] == "_StructuredOutput"
  assert formatted["json_schema"]["strict"] is True
  assert formatted["json_schema"]["schema"]["additionalProperties"] is False
  assert "additionalProperties" in formatted["json_schema"]["schema"]


def test_to_litellm_response_format_uses_json_schema_for_anthropic():
  """Test that Anthropic models use json_schema format."""
  formatted = _to_litellm_response_format(
      _StructuredOutput, model="anthropic/claude-3-5-sonnet"
  )

  assert formatted["type"] == "json_schema"
  assert "json_schema" in formatted
  assert formatted["json_schema"]["name"] == "_StructuredOutput"
  assert formatted["json_schema"]["strict"] is True
  assert formatted["json_schema"]["schema"]["additionalProperties"] is False
  assert "additionalProperties" in formatted["json_schema"]["schema"]


def test_to_litellm_response_format_with_dict_schema_for_openai():
  """Test dict schema with OpenAI model uses json_schema format."""
  schema = {
      "type": "object",
      "properties": {"foo": {"type": "string"}},
  }

  formatted = _to_litellm_response_format(schema, model="gpt-4o")

  assert formatted["type"] == "json_schema"
  assert formatted["json_schema"]["name"] == "response"
  assert formatted["json_schema"]["strict"] is True
  assert formatted["json_schema"]["schema"]["additionalProperties"] is False


class _InnerModel(BaseModel):
  value: str = Field(description="A value")
  optional_field: str | None = Field(default=None, description="Optional")


class _OuterModel(BaseModel):
  inner: _InnerModel = Field(description="Nested model")
  name: str


class _WithList(BaseModel):
  items: list[_InnerModel] = Field(description="List of items")
  label: str


def test_enforce_strict_openai_schema_adds_additional_properties_recursively():
  """additionalProperties: false must appear on all object schemas."""
  schema = _OuterModel.model_json_schema()

  enforce_strict_openai_schema(schema)

  # Root level
  assert schema["additionalProperties"] is False
  # Nested model in $defs
  inner_def = schema["$defs"]["_InnerModel"]
  assert inner_def["additionalProperties"] is False


def test_enforce_strict_openai_schema_marks_all_properties_required():
  """All properties must appear in 'required', including optional fields."""
  schema = _InnerModel.model_json_schema()

  enforce_strict_openai_schema(schema)

  assert sorted(schema["required"]) == ["optional_field", "value"]


def test_enforce_strict_openai_schema_strips_ref_sibling_keywords():
  """$ref nodes must have no sibling keywords like 'description'."""
  schema = _OuterModel.model_json_schema()
  # Pydantic v2 generates {"$ref": "...", "description": "..."} for nested models
  inner_prop = schema["properties"]["inner"]
  assert "$ref" in inner_prop, "Expected Pydantic to generate a $ref property"
  assert len(inner_prop) > 1, "Expected sibling keywords alongside $ref"

  enforce_strict_openai_schema(schema)

  inner_prop = schema["properties"]["inner"]
  assert list(inner_prop.keys()) == ["$ref"]


class _TreeNode(BaseModel):
  name: str
  children: list["_TreeNode"] = []


_STRICT_TREE_NODE_SCHEMA = {
    "properties": {
        "name": {"title": "Name", "type": "string"},
        "children": {
            "default": [],
            "items": {"$ref": "#/$defs/_TreeNode"},
            "title": "Children",
            "type": "array",
        },
    },
    "required": ["children", "name"],
    "title": "_TreeNode",
    "type": "object",
    "additionalProperties": False,
}
_EXPECTED_STRICT_RECURSIVE_SCHEMA = {
    **_STRICT_TREE_NODE_SCHEMA,
    "$defs": {"_TreeNode": _STRICT_TREE_NODE_SCHEMA},
}


def test_enforce_strict_openai_schema_inlines_root_ref():
  """A self-referencing model must keep the $defs its root $ref points to."""
  schema = _TreeNode.model_json_schema()
  # Pydantic v2 emits a root {"$defs": ..., "$ref": ...} for recursive models.
  assert sorted(schema) == ["$defs", "$ref"]

  enforce_strict_openai_schema(schema)

  assert schema == _EXPECTED_STRICT_RECURSIVE_SCHEMA


def test_to_litellm_response_format_recursive_schema():
  """A recursive model must keep $defs in _to_litellm_response_format."""
  result = _to_litellm_response_format(_TreeNode, model="openai/gpt-4o-mini")

  assert result == {
      "type": "json_schema",
      "json_schema": {
          "name": "_TreeNode",
          "strict": True,
          "schema": _EXPECTED_STRICT_RECURSIVE_SCHEMA,
      },
  }


_STRICT_X_OBJECT = {
    "type": "object",
    "properties": {"x": {"type": "integer"}},
    "additionalProperties": False,
    "required": ["x"],
}


@pytest.mark.parametrize(
    ("schema", "expected"),
    [
        pytest.param(
            {
                "$ref": "#/$defs/A",
                "$defs": {
                    "A": {"$ref": "#/$defs/B"},
                    "B": {
                        "type": "object",
                        "properties": {"x": {"type": "integer"}},
                    },
                },
            },
            {
                **_STRICT_X_OBJECT,
                "$defs": {"A": {"$ref": "#/$defs/B"}, "B": _STRICT_X_OBJECT},
            },
            id="multi_hop_chain",
        ),
        pytest.param(
            {
                "$ref": "#/$defs/A",
                "$defs": {
                    "A": {"$ref": "#/$defs/B"},
                    "B": {"$ref": "#/$defs/A"},
                },
            },
            {"$ref": "#/$defs/A"},
            id="cycle",
        ),
        pytest.param(
            {
                "$ref": "#/$defs/A",
                "description": "root",
                "$defs": {
                    "A": {
                        "type": "object",
                        "description": "def",
                        "properties": {"x": {"type": "integer"}},
                    }
                },
            },
            {
                **_STRICT_X_OBJECT,
                "description": "root",
                "$defs": {"A": {**_STRICT_X_OBJECT, "description": "def"}},
            },
            id="root_keys_win",
        ),
    ],
)
def test_enforce_strict_openai_schema_root_ref_edge_cases(schema, expected):
  """Root $ref chains resolve, cycles stop, and root keys are kept."""
  enforce_strict_openai_schema(schema)

  assert schema == expected


def test_enforce_strict_openai_schema_handles_array_items():
  """Array item schemas should also be recursively transformed."""
  schema = _WithList.model_json_schema()

  enforce_strict_openai_schema(schema)

  assert schema["additionalProperties"] is False
  inner_def = schema["$defs"]["_InnerModel"]
  assert inner_def["additionalProperties"] is False
  assert sorted(inner_def["required"]) == ["optional_field", "value"]


def test_enforce_strict_openai_schema_preserves_anyof_and_default():
  """anyOf structure and default value for Optional fields must be preserved."""
  schema = _InnerModel.model_json_schema()

  enforce_strict_openai_schema(schema)

  opt_prop = schema["properties"]["optional_field"]
  assert opt_prop["anyOf"] == [{"type": "string"}, {"type": "null"}]
  assert opt_prop["default"] is None


def test_to_litellm_response_format_dict_input_not_mutated():
  """Passing a raw dict should not mutate the caller's original dict."""
  schema = {
      "type": "object",
      "properties": {
          "nested": {
              "type": "object",
              "properties": {"x": {"type": "string"}},
          }
      },
  }
  import copy

  original = copy.deepcopy(schema)

  _to_litellm_response_format(schema, model="gpt-4o")

  assert schema == original, "Caller's input dict was mutated"


def test_to_litellm_response_format_instance_input_for_openai():
  """Passing a BaseModel instance should produce a valid strict schema."""
  instance = _OuterModel(
      inner=_InnerModel(value="test", optional_field=None), name="foo"
  )

  formatted = _to_litellm_response_format(instance, model="gpt-4o")

  assert formatted["type"] == "json_schema"
  schema = formatted["json_schema"]["schema"]
  assert schema["additionalProperties"] is False
  inner_def = schema["$defs"]["_InnerModel"]
  assert inner_def["additionalProperties"] is False
  assert sorted(inner_def["required"]) == ["optional_field", "value"]


def test_to_litellm_response_format_nested_pydantic_for_openai():
  """Nested Pydantic model should produce a valid OpenAI strict schema."""
  formatted = _to_litellm_response_format(_OuterModel, model="gpt-4o")

  assert formatted["type"] == "json_schema"
  assert formatted["json_schema"]["strict"] is True

  schema = formatted["json_schema"]["schema"]
  assert schema["additionalProperties"] is False
  assert sorted(schema["required"]) == ["inner", "name"]

  # $defs inner model must also be strict
  inner_def = schema["$defs"]["_InnerModel"]
  assert inner_def["additionalProperties"] is False
  assert sorted(inner_def["required"]) == ["optional_field", "value"]


def test_to_litellm_response_format_nested_pydantic_for_gemini_unchanged():
  """Gemini models should NOT get the strict OpenAI transformations."""
  formatted = _to_litellm_response_format(
      _OuterModel, model="gemini/gemini-2.5-flash"
  )

  assert formatted["type"] == "json_object"
  schema = formatted["response_schema"]
  # Gemini path should pass through the raw Pydantic schema untouched
  assert schema == _OuterModel.model_json_schema()


async def test_get_completion_inputs_uses_openai_format_for_openai_model():
  """Test that _get_completion_inputs produces OpenAI-compatible format."""
  llm_request = LlmRequest(
      model="gpt-4o-mini",
      config=types.GenerateContentConfig(response_schema=_StructuredOutput),
  )

  _, _, response_format, _, _ = await _get_completion_inputs(
      llm_request, model="gpt-4o-mini"
  )

  assert response_format["type"] == "json_schema"
  assert "json_schema" in response_format
  assert response_format["json_schema"]["name"] == "_StructuredOutput"
  assert response_format["json_schema"]["strict"] is True
  assert (
      response_format["json_schema"]["schema"]["additionalProperties"] is False
  )


async def test_get_completion_inputs_uses_gemini_format_for_gemini_model():
  """Test that _get_completion_inputs produces Gemini-compatible format."""
  llm_request = LlmRequest(
      model="gemini/gemini-2.5-flash",
      config=types.GenerateContentConfig(response_schema=_StructuredOutput),
  )

  _, _, response_format, _, _ = await _get_completion_inputs(
      llm_request, model="gemini/gemini-2.5-flash"
  )

  assert response_format["type"] == "json_object"
  assert "response_schema" in response_format


async def test_get_completion_inputs_uses_passed_model_for_response_format():
  """Test that _get_completion_inputs uses the passed model parameter for response format.

  This verifies that when llm_request.model is None, the explicit model parameter
  is used to determine the correct response format (Gemini vs OpenAI).
  """
  llm_request = LlmRequest(
      model=None,  # No model in request
      config=types.GenerateContentConfig(response_schema=_StructuredOutput),
  )

  # Pass OpenAI model explicitly - should use json_schema format
  _, _, response_format, _, _ = await _get_completion_inputs(
      llm_request, model="gpt-4o-mini"
  )

  assert response_format["type"] == "json_schema"
  assert "json_schema" in response_format
  assert response_format["json_schema"]["name"] == "_StructuredOutput"
  assert response_format["json_schema"]["strict"] is True
  assert (
      response_format["json_schema"]["schema"]["additionalProperties"] is False
  )


async def test_get_completion_inputs_uses_passed_model_for_gemini_format():
  """Test that _get_completion_inputs uses passed model for Gemini response format.

  This verifies that when self.model is a Gemini model and passed explicitly,
  the response format uses the Gemini-specific format.
  """
  llm_request = LlmRequest(
      model=None,  # No model in request
      config=types.GenerateContentConfig(response_schema=_StructuredOutput),
  )

  # Pass Gemini model explicitly - should use response_schema format
  _, _, response_format, _, _ = await _get_completion_inputs(
      llm_request, model="gemini/gemini-2.5-flash"
  )

  assert response_format["type"] == "json_object"
  assert "response_schema" in response_format


@pytest.mark.asyncio
async def test_get_completion_inputs_inserts_missing_tool_results():
  user_content = types.Content(
      role="user", parts=[types.Part.from_text(text="Hi")]
  )
  assistant_content = types.Content(
      role="assistant",
      parts=[
          types.Part.from_text(text="Calling tool."),
          types.Part.from_function_call(
              name="get_weather", args={"location": "Seoul"}
          ),
      ],
  )
  assistant_content.parts[1].function_call.id = "tool_call_1"
  followup_user = types.Content(
      role="user", parts=[types.Part.from_text(text="Next question.")]
  )

  llm_request = LlmRequest(
      contents=[user_content, assistant_content, followup_user]
  )
  messages, _, _, _, _ = await _get_completion_inputs(
      llm_request, model="openai/gpt-4o"
  )

  assert [message["role"] for message in messages] == [
      "user",
      "assistant",
      "tool",
      "user",
  ]
  tool_message = messages[2]
  assert tool_message["tool_call_id"] == "tool_call_1"
  assert tool_message["content"] == _MISSING_TOOL_RESULT_MESSAGE


@pytest.mark.asyncio
async def test_get_completion_inputs_serializes_native_only_tool():
  llm_request = LlmRequest(
      config=types.GenerateContentConfig(
          tools=[types.Tool(google_search=types.GoogleSearch())]
      )
  )

  _, tools, _, _, _ = await _get_completion_inputs(
      llm_request, model="openai/gpt-4o"
  )

  assert tools == [
      types.Tool(google_search=types.GoogleSearch()).model_dump(
          by_alias=True, exclude_none=True
      )
  ]


@pytest.mark.asyncio
async def test_get_completion_inputs_mixed_native_and_function_tools():
  llm_request = LlmRequest(
      config=types.GenerateContentConfig(
          tools=[
              types.Tool(google_search=types.GoogleSearch()),
              types.Tool(
                  function_declarations=[
                      types.FunctionDeclaration(
                          name="get_weather",
                          description="Gets the weather.",
                          parameters=types.Schema(
                              type=types.Type.OBJECT,
                              properties={
                                  "city": types.Schema(type=types.Type.STRING)
                              },
                          ),
                      )
                  ]
              ),
          ]
      )
  )

  _, tools, _, _, _ = await _get_completion_inputs(
      llm_request, model="openai/gpt-4o"
  )

  assert len(tools) == 2
  native_tools = [t for t in tools if "type" not in t]
  function_tools = [t for t in tools if t.get("type") == "function"]
  assert len(native_tools) == 1
  assert len(function_tools) == 1
  assert function_tools[0]["function"]["name"] == "get_weather"


@pytest.mark.asyncio
async def test_get_completion_inputs_collects_tools_beyond_index_zero():
  llm_request = LlmRequest(
      config=types.GenerateContentConfig(
          tools=[
              types.Tool(
                  function_declarations=[
                      types.FunctionDeclaration(
                          name="first_tool", description="First tool."
                      )
                  ]
              ),
              types.Tool(
                  function_declarations=[
                      types.FunctionDeclaration(
                          name="second_tool", description="Second tool."
                      )
                  ]
              ),
          ]
      )
  )

  _, tools, _, _, _ = await _get_completion_inputs(
      llm_request, model="openai/gpt-4o"
  )

  assert [t["function"]["name"] for t in tools] == [
      "first_tool",
      "second_tool",
  ]


@pytest.mark.asyncio
async def test_get_completion_inputs_no_tools_returns_none():
  llm_request = LlmRequest(config=types.GenerateContentConfig())

  _, tools, _, _, _ = await _get_completion_inputs(
      llm_request, model="openai/gpt-4o"
  )

  assert tools is None


@pytest.mark.asyncio
async def test_get_completion_inputs_empty_tool_ignored():
  llm_request = LlmRequest(
      config=types.GenerateContentConfig(tools=[types.Tool()])
  )

  _, tools, _, _, _ = await _get_completion_inputs(
      llm_request, model="openai/gpt-4o"
  )

  assert tools is None


def test_schema_to_dict_filters_none_enum_values():
  # Use model_construct to bypass strict enum validation.
  top_level_schema = types.Schema.model_construct(
      type=types.Type.STRING,
      enum=["ACTIVE", None, "INACTIVE"],
  )
  nested_schema = types.Schema.model_construct(
      type=types.Type.OBJECT,
      properties={
          "status": types.Schema.model_construct(
              type=types.Type.STRING, enum=["READY", None, "DONE"]
          ),
      },
  )

  assert _schema_to_dict(top_level_schema)["enum"] == ["ACTIVE", "INACTIVE"]
  assert _schema_to_dict(nested_schema)["properties"]["status"]["enum"] == [
      "READY",
      "DONE",
  ]


def test_schema_to_dict_preserves_any_of_as_camel_case():
  schema = types.Schema(
      type=types.Type.OBJECT,
      properties={
          "value": types.Schema(
              any_of=[
                  types.Schema(type=types.Type.STRING),
                  types.Schema(type=types.Type.NUMBER),
              ],
              description="id or index",
          ),
      },
  )

  value = _schema_to_dict(schema)["properties"]["value"]

  assert "any_of" not in value
  assert value["anyOf"] == [{"type": "string"}, {"type": "number"}]
  assert value["description"] == "id or index"


def test_schema_to_dict_recurses_into_any_of_branches():
  """A union of object variants keeps its branches, nested types and all."""
  schema = types.Schema(
      type=types.Type.ARRAY,
      items=types.Schema(
          any_of=[
              types.Schema(
                  type=types.Type.OBJECT,
                  properties={
                      "type": types.Schema(
                          type=types.Type.STRING, enum=["table"]
                      ),
                      "rows": types.Schema(
                          type=types.Type.ARRAY,
                          items=types.Schema(type=types.Type.STRING),
                      ),
                  },
              ),
              types.Schema(
                  type=types.Type.OBJECT,
                  properties={
                      "type": types.Schema(
                          type=types.Type.STRING, enum=["divider"]
                      ),
                  },
              ),
          ],
      ),
  )

  branches = _schema_to_dict(schema)["items"]["anyOf"]

  assert [branch["properties"]["type"]["enum"] for branch in branches] == [
      ["table"],
      ["divider"],
  ]
  assert branches[0]["type"] == "object"
  assert branches[0]["properties"]["rows"]["items"]["type"] == "string"


def test_schema_to_dict_preserves_camel_case_aliases():
  schema = types.Schema(
      type=types.Type.OBJECT,
      properties={
          "name": types.Schema(
              type=types.Type.STRING,
              min_length=1,
              max_length=100,
          ),
          "tags": types.Schema(
              type=types.Type.ARRAY,
              min_items=1,
              max_items=10,
              items=types.Schema(type=types.Type.STRING),
          ),
          "metadata": types.Schema(
              type=types.Type.OBJECT,
              additional_properties=types.Schema(type=types.Type.STRING),
              property_ordering=["k1", "k2"],
          ),
      },
  )

  result = _schema_to_dict(schema)
  props = result["properties"]

  assert "min_length" not in props["name"]
  assert "max_length" not in props["name"]
  assert props["name"]["minLength"] == 1
  assert props["name"]["maxLength"] == 100

  assert "min_items" not in props["tags"]
  assert "max_items" not in props["tags"]
  assert props["tags"]["minItems"] == 1
  assert props["tags"]["maxItems"] == 10

  assert "additional_properties" not in props["metadata"]
  assert "property_ordering" not in props["metadata"]
  assert props["metadata"]["additionalProperties"] == {"type": "string"}
  assert props["metadata"]["propertyOrdering"] == ["k1", "k2"]


def test_schema_to_dict_handles_dict_input_with_snake_and_camel_case():
  dict_input = {
      "type": "OBJECT",
      "properties": {
          "snake": {
              "type": "OBJECT",
              "any_of": [{"type": "STRING"}],
              "additional_properties": {"type": "NUMBER"},
          },
          "camel": {
              "type": "OBJECT",
              "anyOf": [{"type": "BOOLEAN"}],
              "additionalProperties": {"type": "STRING"},
          },
      },
  }
  result = _schema_to_dict(dict_input)
  assert result["type"] == "object"
  snake_prop = result["properties"]["snake"]
  assert "any_of" not in snake_prop
  assert snake_prop["anyOf"] == [{"type": "string"}]
  assert "additional_properties" not in snake_prop
  assert snake_prop["additionalProperties"] == {"type": "number"}

  camel_prop = result["properties"]["camel"]
  assert camel_prop["anyOf"] == [{"type": "boolean"}]
  assert camel_prop["additionalProperties"] == {"type": "string"}


def test_function_declaration_to_tool_param_preserves_top_level_constraints():
  func_decl = types.FunctionDeclaration(
      name="search",
      description="Search tool",
      parameters=types.Schema(
          type=types.Type.OBJECT,
          properties={
              "query": types.Schema(type=types.Type.STRING),
              "limit": types.Schema(type=types.Type.INTEGER),
          },
          required=["query"],
          additional_properties=types.Schema(type=types.Type.STRING),
          property_ordering=["query", "limit"],
          min_properties=1,
          max_properties=5,
      ),
  )
  param_dict = _function_declaration_to_tool_param(func_decl)["function"][
      "parameters"
  ]
  assert param_dict["type"] == "object"
  assert param_dict["properties"]["query"] == {"type": "string"}
  assert param_dict["properties"]["limit"] == {"type": "integer"}
  assert param_dict["required"] == ["query"]
  assert param_dict["additionalProperties"] == {"type": "string"}
  assert param_dict["propertyOrdering"] == ["query", "limit"]
  assert param_dict["minProperties"] == 1
  assert param_dict["maxProperties"] == 5


def test_schema_to_dict_raises_for_invalid_input():
  with pytest.raises(TypeError):
    _schema_to_dict(123)
  with pytest.raises((TypeError, ValueError)):
    _schema_to_dict("invalid")
  with pytest.raises((TypeError, ValueError)):
    _schema_to_dict(["a", "b"])

  class _DuckSchema:
    properties = {"foo": "bar"}

  with pytest.raises(TypeError):
    _schema_to_dict(_DuckSchema())


def test_function_declaration_to_tool_param_with_parameters_json_schema_preserves_constructs():
  func_decl = types.FunctionDeclaration(
      name="custom_tool",
      description="Tool with complex json schema",
      parameters_json_schema={
          "type": "object",
          "properties": {
              "nullable_str": {"type": ["string", "null"]},
              "nullable_enum": {"enum": ["a", "b", None]},
          },
          "required": ["nullable_str"],
      },
  )
  tool_param = _function_declaration_to_tool_param(func_decl)
  params = tool_param["function"]["parameters"]
  assert params["properties"]["nullable_str"]["type"] == ["string", "null"]
  assert params["properties"]["nullable_enum"]["enum"] == ["a", "b", None]
  assert params["required"] == ["nullable_str"]


def test_function_declaration_to_tool_param_prefers_parameters_json_schema_over_parameters():
  func_decl = types.FunctionDeclaration(
      name="custom_tool",
      description="Tool with both schemas",
      parameters=types.Schema(
          type=types.Type.OBJECT,
          properties={
              "legacy_param": types.Schema(type=types.Type.STRING),
          },
      ),
      parameters_json_schema={
          "type": "object",
          "properties": {
              "query": {"type": "string"},
          },
          "required": ["query"],
      },
  )
  tool_param = _function_declaration_to_tool_param(func_decl)
  params = tool_param["function"]["parameters"]
  assert "query" in params["properties"]
  assert "legacy_param" not in params["properties"]


def test_function_declaration_to_tool_param_parameters_json_schema_ignores_parameters_required():
  func_decl = types.FunctionDeclaration(
      name="custom_tool",
      description="Tool with both schemas",
      parameters=types.Schema(
          type=types.Type.OBJECT,
          required=["legacy_param"],
      ),
      parameters_json_schema={
          "type": "object",
          "properties": {
              "query": {"type": "string"},
          },
      },
  )
  tool_param = _function_declaration_to_tool_param(func_decl)
  params = tool_param["function"]["parameters"]
  assert "required" not in params


def test_schema_to_dict_preserves_list_type_in_dict_input():
  schema_dict = {
      "type": "object",
      "properties": {
          "nullable": {"type": ["string", "null"]},
      },
  }
  result = _schema_to_dict(schema_dict)
  assert result["properties"]["nullable"]["type"] == ["string", "null"]


def test_safe_json_serialize_serializable_object():
  assert _safe_json_serialize({"a": 1, "b": [2, 3]}) == '{"a": 1, "b": [2, 3]}'


def test_safe_json_serialize_non_serializable_object_falls_back_to_str():
  class _NotJsonable:

    def __repr__(self):
      return "<not jsonable>"

  assert _safe_json_serialize(_NotJsonable()) == "<not jsonable>"


def test_safe_json_serialize_circular_dict_falls_back_to_str():
  obj = {}
  obj["self"] = obj
  assert isinstance(_safe_json_serialize(obj), str)


def test_safe_json_serialize_circular_list_falls_back_to_str():
  obj = []
  obj.append(obj)
  assert isinstance(_safe_json_serialize(obj), str)


def test_safe_json_serialize_recursion_error_falls_back_to_str():
  with patch(
      "google.adk.models.lite_llm.json.dumps",
      side_effect=RecursionError("maximum recursion depth"),
  ):
    assert _safe_json_serialize({"a": 1}) == str({"a": 1})


MULTIPLE_FUNCTION_CALLS_STREAM = [
    ModelResponseStream(
        choices=[
            StreamingChoices(
                finish_reason=None,
                delta=Delta(
                    role="assistant",
                    tool_calls=[
                        ChatCompletionDeltaToolCall(
                            type="function",
                            id="call_1",
                            function=Function(
                                name="function_1",
                                arguments='{"arg": "val',
                            ),
                            index=0,
                        )
                    ],
                ),
            )
        ]
    ),
    ModelResponseStream(
        choices=[
            StreamingChoices(
                finish_reason=None,
                delta=Delta(
                    role="assistant",
                    tool_calls=[
                        ChatCompletionDeltaToolCall(
                            type="function",
                            id=None,
                            function=Function(
                                name=None,
                                arguments='ue1"}',
                            ),
                            index=0,
                        )
                    ],
                ),
            )
        ]
    ),
    ModelResponseStream(
        choices=[
            StreamingChoices(
                finish_reason=None,
                delta=Delta(
                    role="assistant",
                    tool_calls=[
                        ChatCompletionDeltaToolCall(
                            type="function",
                            id="call_2",
                            function=Function(
                                name="function_2",
                                arguments='{"arg": "val',
                            ),
                            index=1,
                        )
                    ],
                ),
            )
        ]
    ),
    ModelResponseStream(
        choices=[
            StreamingChoices(
                finish_reason=None,
                delta=Delta(
                    role="assistant",
                    tool_calls=[
                        ChatCompletionDeltaToolCall(
                            type="function",
                            id=None,
                            function=Function(
                                name=None,
                                arguments='ue2"}',
                            ),
                            index=1,
                        )
                    ],
                ),
            )
        ]
    ),
    ModelResponseStream(
        choices=[
            StreamingChoices(
                finish_reason="tool_calls",
            )
        ]
    ),
]


STREAM_WITH_EMPTY_CHUNK = [
    ModelResponseStream(
        choices=[
            StreamingChoices(
                finish_reason=None,
                delta=Delta(
                    role="assistant",
                    tool_calls=[
                        ChatCompletionDeltaToolCall(
                            type="function",
                            id="call_abc",
                            function=Function(
                                name="test_function",
                                arguments='{"test_arg":',
                            ),
                            index=0,
                        )
                    ],
                ),
            )
        ]
    ),
    ModelResponseStream(
        choices=[
            StreamingChoices(
                finish_reason=None,
                delta=Delta(
                    role="assistant",
                    tool_calls=[
                        ChatCompletionDeltaToolCall(
                            type="function",
                            id=None,
                            function=Function(
                                name=None,
                                arguments=' "value"}',
                            ),
                            index=0,
                        )
                    ],
                ),
            )
        ]
    ),
    # This is the problematic empty chunk that should be ignored.
    ModelResponseStream(
        choices=[
            StreamingChoices(
                finish_reason=None,
                delta=Delta(
                    role="assistant",
                    tool_calls=[
                        ChatCompletionDeltaToolCall(
                            type="function",
                            id=None,
                            function=Function(
                                name=None,
                                arguments="",
                            ),
                            index=0,
                        )
                    ],
                ),
            )
        ]
    ),
    ModelResponseStream(
        choices=[StreamingChoices(finish_reason="tool_calls", delta=Delta())]
    ),
]


@pytest.fixture
def mock_response():
  return ModelResponse(
      model="test_model",
      choices=[
          Choices(
              message=ChatCompletionAssistantMessage(
                  role="assistant",
                  content="Test response",
                  tool_calls=[
                      ChatCompletionMessageToolCall(
                          type="function",
                          id="test_tool_call_id",
                          function=Function(
                              name="test_function",
                              arguments='{"test_arg": "test_value"}',
                          ),
                      )
                  ],
              )
          )
      ],
  )


# Test case reflecting litellm v1.71.2, ollama v0.9.0 streaming response
# no tool call ids
# indices all 0
# finish_reason stop instead of tool_calls
NON_COMPLIANT_MULTIPLE_FUNCTION_CALLS_STREAM = [
    ModelResponseStream(
        choices=[
            StreamingChoices(
                finish_reason=None,
                delta=Delta(
                    role="assistant",
                    tool_calls=[
                        ChatCompletionDeltaToolCall(
                            type="function",
                            id=None,
                            function=Function(
                                name="function_1",
                                arguments='{"arg": "val',
                            ),
                            index=0,
                        )
                    ],
                ),
            )
        ]
    ),
    ModelResponseStream(
        choices=[
            StreamingChoices(
                finish_reason=None,
                delta=Delta(
                    role="assistant",
                    tool_calls=[
                        ChatCompletionDeltaToolCall(
                            type="function",
                            id=None,
                            function=Function(
                                name=None,
                                arguments='ue1"}',
                            ),
                            index=0,
                        )
                    ],
                ),
            )
        ]
    ),
    ModelResponseStream(
        choices=[
            StreamingChoices(
                finish_reason=None,
                delta=Delta(
                    role="assistant",
                    tool_calls=[
                        ChatCompletionDeltaToolCall(
                            type="function",
                            id=None,
                            function=Function(
                                name="function_2",
                                arguments='{"arg": "val',
                            ),
                            index=0,
                        )
                    ],
                ),
            )
        ]
    ),
    ModelResponseStream(
        choices=[
            StreamingChoices(
                finish_reason=None,
                delta=Delta(
                    role="assistant",
                    tool_calls=[
                        ChatCompletionDeltaToolCall(
                            type="function",
                            id=None,
                            function=Function(
                                name=None,
                                arguments='ue2"}',
                            ),
                            index=0,
                        )
                    ],
                ),
            )
        ]
    ),
    ModelResponseStream(
        choices=[
            StreamingChoices(
                finish_reason="stop",
            )
        ]
    ),
]


def _same_chunk_multiple_function_calls_stream(
    finish_reason, content=None, reasoning_content=None
):
  """A single delta carrying two complete tool calls and a finish reason.

  Providers and litellm transformations that emit a whole assistant message as
  one stream chunk produce this shape, as do custom ``LiteLlm.llm_client``
  implementations. ``_model_response_to_chunk`` yields one ``FunctionChunk`` per
  tool call, each paired with the same choice-level finish reason.
  """
  delta = Delta(
      role="assistant",
      content=content,
      tool_calls=[
          ChatCompletionDeltaToolCall(
              type="function",
              id="call_1",
              function=Function(
                  name="function_1", arguments='{"arg": "value1"}'
              ),
              index=0,
          ),
          ChatCompletionDeltaToolCall(
              type="function",
              id="call_2",
              function=Function(
                  name="function_2", arguments='{"arg": "value2"}'
              ),
              index=1,
          ),
      ],
  )
  if reasoning_content:
    delta.reasoning_content = reasoning_content
  return [
      ModelResponseStream(
          choices=[StreamingChoices(finish_reason=finish_reason, delta=delta)]
      )
  ]


@pytest.fixture
def mock_acompletion(mock_response):
  return AsyncMock(return_value=mock_response)


@pytest.fixture
def mock_completion(mock_response):
  return Mock(return_value=mock_response)


@pytest.fixture
def mock_client(mock_acompletion, mock_completion):
  return MockLLMClient(mock_acompletion, mock_completion)


@pytest.fixture
def lite_llm_instance(mock_client):
  return LiteLlm(model="test_model", llm_client=mock_client)


class MockLLMClient(LiteLLMClient):

  def __init__(self, acompletion_mock, completion_mock):
    self.acompletion_mock = acompletion_mock
    self.completion_mock = completion_mock

  async def acompletion(self, model, messages, tools, **kwargs):
    if kwargs.get("stream", False):
      kwargs_copy = dict(kwargs)
      kwargs_copy.pop("stream", None)

      async def stream_generator():
        stream_data = self.completion_mock(
            model=model,
            messages=messages,
            tools=tools,
            stream=True,
            **kwargs_copy,
        )
        for item in stream_data:
          yield item

      return stream_generator()
    else:
      return await self.acompletion_mock(
          model=model, messages=messages, tools=tools, **kwargs
      )

  def completion(self, model, messages, tools, stream, **kwargs):
    return self.completion_mock(
        model=model, messages=messages, tools=tools, stream=stream, **kwargs
    )


@pytest.mark.asyncio
async def test_generate_content_async(mock_acompletion, lite_llm_instance):

  async for response in lite_llm_instance.generate_content_async(
      LLM_REQUEST_WITH_FUNCTION_DECLARATION
  ):
    assert response.content.role == "model"
    assert response.content.parts[0].text == "Test response"
    assert response.content.parts[1].function_call.name == "test_function"
    assert response.content.parts[1].function_call.args == {
        "test_arg": "test_value"
    }
    assert response.content.parts[1].function_call.id == "test_tool_call_id"
    assert response.model_version == "test_model"

  mock_acompletion.assert_called_once()

  _, kwargs = mock_acompletion.call_args
  assert kwargs["model"] == "test_model"
  assert kwargs["messages"][0]["role"] == "user"
  assert kwargs["messages"][0]["content"] == "Test prompt"
  assert kwargs["tools"][0]["function"]["name"] == "test_function"
  assert (
      kwargs["tools"][0]["function"]["description"]
      == "Test function description"
  )
  assert (
      kwargs["tools"][0]["function"]["parameters"]["properties"]["test_arg"][
          "type"
      ]
      == "string"
  )


@pytest.mark.asyncio
async def test_generate_content_async_with_model_override(
    mock_acompletion, lite_llm_instance
):
  llm_request = LlmRequest(
      model="overridden_model",
      contents=[
          types.Content(
              role="user", parts=[types.Part.from_text(text="Test prompt")]
          )
      ],
  )

  async for response in lite_llm_instance.generate_content_async(llm_request):
    assert response.content.role == "model"
    assert response.content.parts[0].text == "Test response"

  mock_acompletion.assert_called_once()

  _, kwargs = mock_acompletion.call_args
  assert kwargs["model"] == "overridden_model"
  assert kwargs["messages"][0]["role"] == "user"
  assert kwargs["messages"][0]["content"] == "Test prompt"


@pytest.mark.asyncio
async def test_generate_content_async_without_model_override(
    mock_acompletion, lite_llm_instance
):
  llm_request = LlmRequest(
      model=None,
      contents=[
          types.Content(
              role="user", parts=[types.Part.from_text(text="Test prompt")]
          )
      ],
  )

  async for response in lite_llm_instance.generate_content_async(llm_request):
    assert response.content.role == "model"

  mock_acompletion.assert_called_once()

  _, kwargs = mock_acompletion.call_args
  assert kwargs["model"] == "test_model"


@pytest.mark.asyncio
async def test_generate_content_async_adds_fallback_user_message(
    mock_acompletion, lite_llm_instance
):
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user",
              parts=[],
          )
      ]
  )

  async for _ in lite_llm_instance.generate_content_async(llm_request):
    pass

  mock_acompletion.assert_called_once()

  _, kwargs = mock_acompletion.call_args
  user_messages = [
      message for message in kwargs["messages"] if message["role"] == "user"
  ]
  assert any(
      message.get("content")
      == "Handle the requests as specified in the System Instruction."
      for message in user_messages
  )
  assert (
      sum(1 for content in llm_request.contents if content.role == "user") == 1
  )
  assert llm_request.contents[-1].parts[0].text == (
      "Handle the requests as specified in the System Instruction."
  )


def test_append_fallback_user_content_ignores_function_response_parts():
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user",
              parts=[
                  types.Part.from_function_response(
                      name="add", response={"result": 6}
                  )
              ],
          )
      ]
  )

  _append_fallback_user_content_if_missing(llm_request)

  assert len(llm_request.contents) == 1
  assert len(llm_request.contents[0].parts) == 1
  assert llm_request.contents[0].parts[0].function_response is not None
  assert llm_request.contents[0].parts[0].text is None


litellm_append_user_content_test_cases = [
    pytest.param(
        LlmRequest(
            contents=[
                types.Content(
                    role="developer",
                    parts=[types.Part.from_text(text="Test prompt")],
                )
            ]
        ),
        2,
        id="litellm request without user content",
    ),
    pytest.param(
        LlmRequest(
            contents=[
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text="user prompt")],
                )
            ]
        ),
        1,
        id="litellm request with user content",
    ),
    pytest.param(
        LlmRequest(
            contents=[
                types.Content(
                    role="model",
                    parts=[types.Part.from_text(text="model prompt")],
                ),
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text="user prompt")],
                ),
                types.Content(
                    role="model",
                    parts=[types.Part.from_text(text="model prompt")],
                ),
            ]
        ),
        4,
        id="user content is not the last message scenario",
    ),
]


@pytest.mark.parametrize(
    "llm_request, expected_output", litellm_append_user_content_test_cases
)
def test_maybe_append_user_content(
    lite_llm_instance, llm_request, expected_output
):

  lite_llm_instance._maybe_append_user_content(llm_request)

  assert len(llm_request.contents) == expected_output


function_declaration_test_cases = [
    (
        "simple_function",
        types.FunctionDeclaration(
            name="test_function",
            description="Test function description",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "test_arg": types.Schema(type=types.Type.STRING),
                    "array_arg": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(
                            type=types.Type.STRING,
                        ),
                    ),
                    "nested_arg": types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "nested_key1": types.Schema(type=types.Type.STRING),
                            "nested_key2": types.Schema(type=types.Type.STRING),
                        },
                        required=["nested_key1"],
                    ),
                },
                required=["nested_arg"],
            ),
        ),
        {
            "type": "function",
            "function": {
                "name": "test_function",
                "description": "Test function description",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "test_arg": {"type": "string"},
                        "array_arg": {
                            "items": {"type": "string"},
                            "type": "array",
                        },
                        "nested_arg": {
                            "properties": {
                                "nested_key1": {"type": "string"},
                                "nested_key2": {"type": "string"},
                            },
                            "type": "object",
                            "required": ["nested_key1"],
                        },
                    },
                    "required": ["nested_arg"],
                },
            },
        },
    ),
    (
        "no_description",
        types.FunctionDeclaration(
            name="test_function_no_description",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "test_arg": types.Schema(type=types.Type.STRING),
                },
            ),
        ),
        {
            "type": "function",
            "function": {
                "name": "test_function_no_description",
                "description": "",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "test_arg": {"type": "string"},
                    },
                },
            },
        },
    ),
    (
        "empty_parameters",
        types.FunctionDeclaration(
            name="test_function_empty_params",
            parameters=types.Schema(type=types.Type.OBJECT, properties={}),
        ),
        {
            "type": "function",
            "function": {
                "name": "test_function_empty_params",
                "description": "",
                "parameters": {
                    "type": "object",
                    "properties": {},
                },
            },
        },
    ),
    (
        "nested_array",
        types.FunctionDeclaration(
            name="test_function_nested_array",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "array_arg": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(
                            type=types.Type.OBJECT,
                            properties={
                                "nested_key": types.Schema(
                                    type=types.Type.STRING
                                )
                            },
                        ),
                    ),
                },
            ),
        ),
        {
            "type": "function",
            "function": {
                "name": "test_function_nested_array",
                "description": "",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "array_arg": {
                            "items": {
                                "properties": {
                                    "nested_key": {"type": "string"}
                                },
                                "type": "object",
                            },
                            "type": "array",
                        },
                    },
                },
            },
        },
    ),
    (
        "nested_properties",
        types.FunctionDeclaration(
            name="test_function_nested_properties",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "array_arg": types.Schema(
                        type=types.Type.ARRAY,
                        items=types.Schema(
                            type=types.Type.OBJECT,
                            properties={
                                "nested_key": types.Schema(
                                    type=types.Type.OBJECT,
                                    properties={
                                        "inner_key": types.Schema(
                                            type=types.Type.STRING,
                                        )
                                    },
                                )
                            },
                        ),
                    ),
                },
            ),
        ),
        {
            "type": "function",
            "function": {
                "name": "test_function_nested_properties",
                "description": "",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "array_arg": {
                            "items": {
                                "type": "object",
                                "properties": {
                                    "nested_key": {
                                        "type": "object",
                                        "properties": {
                                            "inner_key": {"type": "string"},
                                        },
                                    },
                                },
                            },
                            "type": "array",
                        },
                    },
                },
            },
        },
    ),
    (
        "no_parameters",
        types.FunctionDeclaration(
            name="test_function_no_params",
            description="Test function with no parameters",
        ),
        {
            "type": "function",
            "function": {
                "name": "test_function_no_params",
                "description": "Test function with no parameters",
                "parameters": {
                    "type": "object",
                    "properties": {},
                },
            },
        },
    ),
    (
        "parameters_without_required",
        types.FunctionDeclaration(
            name="test_function_no_required",
            description="Test function with parameters but no required field",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "optional_arg": types.Schema(type=types.Type.STRING),
                },
            ),
        ),
        {
            "type": "function",
            "function": {
                "name": "test_function_no_required",
                "description": (
                    "Test function with parameters but no required field"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "optional_arg": {"type": "string"},
                    },
                },
            },
        },
    ),
]


@pytest.mark.parametrize(
    "_, function_declaration, expected_output",
    function_declaration_test_cases,
    ids=[case[0] for case in function_declaration_test_cases],
)
def test_function_declaration_to_tool_param(
    _, function_declaration, expected_output
):
  assert (
      _function_declaration_to_tool_param(function_declaration)
      == expected_output
  )


def test_function_declaration_to_tool_param_with_parameters_json_schema():
  """Ensure function declarations using parameters_json_schema are handled.

  This verifies that when a FunctionDeclaration includes a raw
  `parameters_json_schema` dict, it is used directly as the function
  parameters in the resulting tool param.
  """

  func_decl = types.FunctionDeclaration(
      name="fn_with_json",
      description="desc",
      parameters_json_schema={
          "type": "object",
          "properties": {
              "a": {"type": "string"},
              "b": {"type": "array", "items": {"type": "string"}},
          },
          "required": ["a"],
      },
  )

  expected = {
      "type": "function",
      "function": {
          "name": "fn_with_json",
          "description": "desc",
          "parameters": {
              "type": "object",
              "properties": {
                  "a": {"type": "string"},
                  "b": {"type": "array", "items": {"type": "string"}},
              },
              "required": ["a"],
          },
      },
  }

  assert _function_declaration_to_tool_param(func_decl) == expected


def test_function_declaration_to_tool_param_with_response_json_schema():
  """Ensure a raw response_json_schema is rendered into the description."""

  func_decl = types.FunctionDeclaration(
      name="fn_with_output",
      description="desc",
      parameters_json_schema={
          "type": "object",
          "properties": {"a": {"type": "string"}},
      },
      response_json_schema={
          "type": "object",
          "properties": {"result": {"type": "string"}},
      },
  )

  tool_param = _function_declaration_to_tool_param(func_decl)

  assert tool_param["function"]["description"] == (
      "desc\nReturns a JSON object conforming to this schema:"
      ' {"properties":{"result":{"type":"string"}},"type":"object"}'
  )
  assert tool_param["function"]["parameters"] == {
      "type": "object",
      "properties": {"a": {"type": "string"}},
  }


def test_function_declaration_to_tool_param_with_response_schema():
  """Ensure a types.Schema response is rendered into the description."""

  func_decl = types.FunctionDeclaration(
      name="fn_with_output_schema",
      description="desc",
      response=types.Schema(
          type=types.Type.OBJECT,
          properties={"result": types.Schema(type=types.Type.STRING)},
      ),
  )

  tool_param = _function_declaration_to_tool_param(func_decl)

  assert tool_param["function"]["description"] == (
      "desc\nReturns a JSON object conforming to this schema:"
      ' {"properties":{"result":{"type":"string"}},"type":"object"}'
  )


def test_function_declaration_to_tool_param_without_response_schema():
  """Ensure the description is unchanged when no output schema is declared."""

  func_decl = types.FunctionDeclaration(
      name="fn_without_output",
      description="desc",
      parameters_json_schema={"type": "object", "properties": {}},
  )

  assert (
      _function_declaration_to_tool_param(func_decl)["function"]["description"]
      == "desc"
  )


def test_function_declaration_to_tool_param_response_schema_without_description():
  """Ensure an empty description yields only the rendered output schema."""

  func_decl = types.FunctionDeclaration(
      name="fn_no_description",
      response_json_schema={
          "type": "object",
          "properties": {"result": {"type": "string"}},
      },
  )

  assert _function_declaration_to_tool_param(func_decl)["function"][
      "description"
  ] == (
      "Returns a JSON object conforming to this schema:"
      ' {"properties":{"result":{"type":"string"}},"type":"object"}'
  )


def test_function_declaration_to_tool_param_with_bare_response_schema():
  """Ensure bare response schemas with no structural keys are omitted."""

  func_decl = types.FunctionDeclaration(
      name="fn_with_bare_output",
      description="desc",
      response_json_schema={"type": "string"},
  )

  assert (
      _function_declaration_to_tool_param(func_decl)["function"]["description"]
      == "desc"
  )


def test_function_declaration_to_tool_param_with_minimum_response_schema():
  """Ensure a scalar response schema with constraint keywords is appended."""
  func_decl = types.FunctionDeclaration(
      name="fn_with_minimum_output",
      description="desc",
      response_json_schema={
          "type": "integer",
          "minimum": 0,
      },
  )

  assert _function_declaration_to_tool_param(func_decl)["function"][
      "description"
  ] == (
      "desc\nReturns an integer conforming to this schema:"
      ' {"minimum":0,"type":"integer"}'
  )


def test_function_declaration_to_tool_param_with_string_enum_response_schema():
  """Ensure a string response schema with structure derives string wording."""

  func_decl = types.FunctionDeclaration(
      name="fn_with_string_output",
      description="desc",
      response_json_schema={
          "type": "string",
          "enum": ["option_a", "option_b"],
      },
  )

  assert (
      _function_declaration_to_tool_param(func_decl)["function"]["description"]
      == "desc\nReturns a string conforming to this schema:"
      ' {"enum":["option_a","option_b"],"type":"string"}'
  )


def test_function_declaration_to_tool_param_keeps_mcp_schema_inside_fence():
  """A fenced MCP description gets its output schema inside the fence."""
  func_decl = types.FunctionDeclaration(
      name="mcp_tool",
      description=_fencing.fence_tool_description("desc"),
      response_json_schema={"type": "object", "title": "T"},
  )

  assert _function_declaration_to_tool_param(func_decl, fenced=True)[
      "function"
  ]["description"] == (
      f"{_fencing.UNTRUSTED_TOOL_DESCRIPTION_BEGIN}\ndesc\nReturns a JSON"
      ' object conforming to this schema: {"title":"T","type":"object"}'
      f"\n{_fencing.UNTRUSTED_TOOL_DESCRIPTION_END}"
  )


@pytest.mark.asyncio
async def test_get_completion_inputs_fences_schema_for_mcp_tool():
  """A tool marked fenced on the request gets a fenced schema."""
  llm_request = LlmRequest(
      config=types.GenerateContentConfig(
          tools=[
              types.Tool(
                  function_declarations=[
                      types.FunctionDeclaration(
                          name="mcp_tool",
                          response_json_schema={
                              "type": "object",
                              "title": "T",
                          },
                      )
                  ]
              )
          ]
      )
  )
  llm_request._mark_tool_fenced("mcp_tool")  # pylint: disable=protected-access

  _, tools, _, _, _ = await _get_completion_inputs(
      llm_request, model="openai/gpt-4o"
  )

  assert tools[0]["function"]["description"] == (
      f"{_fencing.UNTRUSTED_TOOL_DESCRIPTION_BEGIN}\nReturns a JSON object"
      ' conforming to this schema: {"title":"T","type":"object"}'
      f"\n{_fencing.UNTRUSTED_TOOL_DESCRIPTION_END}"
  )


def test_function_declaration_to_tool_param_with_array_response_schema():
  """Ensure an array response schema derives array wording."""

  func_decl = types.FunctionDeclaration(
      name="fn_with_array_output",
      description="desc",
      response_json_schema={
          "type": "array",
          "items": {"type": "string"},
      },
  )

  assert _function_declaration_to_tool_param(func_decl)["function"][
      "description"
  ] == (
      "desc\nReturns a JSON array conforming to this schema:"
      ' {"items":{"type":"string"},"type":"array"}'
  )


def test_function_declaration_to_tool_param_with_prefix_items_response_schema():
  """Ensure an array response schema with prefixItems is rendered."""
  func_decl = types.FunctionDeclaration(
      name="fn_with_prefix_items_output",
      description="desc",
      response_json_schema={
          "type": "array",
          "prefixItems": [
              {"type": "string"},
              {"type": "integer"},
          ],
      },
  )

  assert _function_declaration_to_tool_param(func_decl)["function"][
      "description"
  ] == (
      "desc\nReturns a JSON array conforming to this schema:"
      ' {"prefixItems":[{"type":"string"},{"type":"integer"}],"type":"array"}'
  )


def test_function_declaration_to_tool_param_with_schemaless_type_response():
  """Ensure non-empty schemas without a type field use 'a value' wording."""

  func_decl = types.FunctionDeclaration(
      name="fn_with_untyped_output",
      description="desc",
      response_json_schema={
          "properties": {"result": {"type": "string"}},
      },
  )

  assert _function_declaration_to_tool_param(func_decl)["function"][
      "description"
  ] == (
      "desc\nReturns a value conforming to this schema:"
      ' {"properties":{"result":{"type":"string"}}}'
  )


def test_function_declaration_to_tool_param_with_additional_properties_response_schema():
  """Ensure an object response schema with additionalProperties is rendered."""
  func_decl = types.FunctionDeclaration(
      name="fn_with_map_output",
      description="desc",
      response_json_schema={
          "type": "object",
          "additionalProperties": {"type": "string"},
      },
  )

  assert _function_declaration_to_tool_param(func_decl)["function"][
      "description"
  ] == (
      "desc\nReturns a JSON object conforming to this schema:"
      ' {"additionalProperties":{"type":"string"},"type":"object"}'
  )


def test_function_declaration_to_tool_param_with_types_schema_additional_properties():
  """Ensure a types.Schema response with additional_properties is rendered."""
  func_decl = types.FunctionDeclaration(
      name="fn_with_map_output",
      description="desc",
      response=types.Schema(
          type=types.Type.OBJECT,
          additional_properties=types.Schema(type=types.Type.STRING),
      ),
  )

  assert _function_declaration_to_tool_param(func_decl)["function"][
      "description"
  ] == (
      "desc\nReturns a JSON object conforming to this schema:"
      ' {"additionalProperties":{"type":"string"},"type":"object"}'
  )


def test_function_declaration_to_tool_param_response_schema_at_max_length_budget():
  """Ensure schemas within 1024 characters are appended to description."""
  # Candidate length: 125 + 899 = 1024 characters (at maximum budget).
  func_decl = types.FunctionDeclaration(
      name="fn_at_budget",
      description="desc",
      response_json_schema={
          "type": "object",
          "properties": {
              "k": {"type": "string", "description": "x" * 899},
          },
      },
  )

  result = _function_declaration_to_tool_param(func_decl)["function"][
      "description"
  ]
  assert len(result) == 1024
  assert result.startswith(
      "desc\nReturns a JSON object conforming to this schema:"
  )


def test_function_declaration_to_tool_param_response_schema_exceeds_max_length_budget(
    caplog,
):
  """Ensure schemas exceeding 1024 characters are dropped and logged."""
  # Candidate length: 125 + 900 = 1025 characters (exceeds 1024 budget).
  func_decl = types.FunctionDeclaration(
      name="fn_over_budget",
      description="desc",
      response_json_schema={
          "type": "object",
          "properties": {
              "k": {"type": "string", "description": "x" * 900},
          },
      },
  )

  # Other tests (e.g. CLI tests via setup_adk_logger) may raise the
  # "google_adk" logger level, so set it explicitly for this capture.
  with caplog.at_level(logging.DEBUG, logger="google_adk"):
    result = _function_declaration_to_tool_param(func_decl)["function"][
        "description"
    ]

  assert result == "desc"
  assert "Omitting output schema for tool fn_over_budget" in caplog.text
  assert "rendered description length 1025 exceeds limit 1024" in caplog.text


def test_build_function_declaration_log_with_response_json_schema():
  """Ensure _build_function_declaration_log prioritizes response_json_schema."""
  func_decl = types.FunctionDeclaration(
      name="my_tool",
      parameters_json_schema={"type": "object", "properties": {}},
      response_json_schema={
          "type": "object",
          "properties": {"out": {"type": "string"}},
      },
  )
  log = _build_function_declaration_log(func_decl)
  assert "my_tool" in log
  assert "{'type': 'object', 'properties': {'out': {'type': 'string'}}}" in log


def test_function_declaration_to_tool_param_with_ref_response_schema():
  """Ensure schemas using $ref are appended to description."""
  func_decl = types.FunctionDeclaration(
      name="fn_with_ref_output",
      description="desc",
      response_json_schema={
          "$ref": "#/$defs/Node",
          "$defs": {
              "Node": {
                  "type": "object",
                  "properties": {"val": {"type": "integer"}},
              }
          },
      },
  )

  tool_param = _function_declaration_to_tool_param(func_decl)

  assert tool_param["function"]["description"] == (
      "desc\nReturns a value conforming to this schema:"
      ' {"$defs":{"Node":{"properties":{"val":{"type":"integer"}},"type":"object"}},"$ref":"#/$defs/Node"}'
  )


def test_function_declaration_to_tool_param_with_types_schema_response_json_schema():
  """Ensure a types.Schema in response_json_schema is rendered into description."""
  func_decl = types.FunctionDeclaration(
      name="fn_with_union_output",
      description="desc",
      response_json_schema=types.Schema(
          any_of=[
              types.Schema(type=types.Type.STRING),
              types.Schema(type=types.Type.INTEGER),
          ]
      ),
  )

  tool_param = _function_declaration_to_tool_param(func_decl)

  assert tool_param["function"]["description"] == (
      "desc\nReturns a value conforming to this schema:"
      ' {"anyOf":[{"type":"string"},{"type":"integer"}]}'
  )


def test_function_declaration_to_tool_param_with_types_schema_ref():
  """Ensure schemas using types.Schema ref and defs are appended to description."""
  func_decl = types.FunctionDeclaration(
      name="fn_with_types_ref_output",
      description="desc",
      response=types.Schema(
          ref="#/defs/Node",
          defs={
              "Node": types.Schema(
                  type=types.Type.OBJECT,
                  properties={"val": types.Schema(type=types.Type.INTEGER)},
              )
          },
      ),
  )

  tool_param = _function_declaration_to_tool_param(func_decl)

  assert tool_param["function"]["description"] == (
      "desc\nReturns a value conforming to this schema:"
      ' {"$defs":{"Node":{"properties":{"val":{"type":"integer"}},"type":"object"}},"$ref":"#/$defs/Node"}'
  )


def test_function_declaration_to_tool_param_with_nullable_enum_response_json_schema():
  """Ensure hand-written response_json_schema preserves None in enum."""
  func_decl = types.FunctionDeclaration(
      name="fn_with_nullable_enum",
      description="desc",
      response_json_schema={
          "type": ["string", "null"],
          "enum": ["a", None, "b"],
      },
  )

  tool_param = _function_declaration_to_tool_param(func_decl)

  assert tool_param["function"]["description"] == (
      "desc\nReturns a value conforming to this schema:"
      ' {"enum":["a",null,"b"],"type":["string","null"]}'
  )


def test_schema_to_dict_defs_merge_does_not_mutate_caller_and_prefers_defs():
  """Ensure merging defs into $defs does not mutate caller and prefers $defs on collision."""
  defs_content = {
      "Conflicting": {"type": "integer"},
      "FromDefs": {"type": "string"},
  }
  standard_defs_content = {
      "Conflicting": {"type": "string"},
      "FromStandard": {"type": "boolean"},
  }
  schema = {
      "$defs": standard_defs_content,
      "defs": defs_content,
  }

  result = _schema_to_dict(schema)

  assert standard_defs_content == {
      "Conflicting": {"type": "string"},
      "FromStandard": {"type": "boolean"},
  }
  assert result["$defs"]["Conflicting"] == {"type": "string"}
  assert result["$defs"]["FromDefs"] == {"type": "string"}
  assert result["$defs"]["FromStandard"] == {"type": "boolean"}


def test_schema_to_dict_rewrites_defs_pointer_in_ref():
  """Ensure references starting with #/defs/ are rewritten to #/$defs/."""
  schema = {
      "$ref": "#/defs/Node",
      "properties": {
          "child": {"ref": "#/defs/Child"},
          "already_standard": {"$ref": "#/$defs/Other"},
          "definitions_ref": {"$ref": "#/definitions/Legacy"},
      },
      "defs": {
          "Node": {"type": "object"},
          "Child": {"type": "string"},
      },
  }
  result = _schema_to_dict(schema)
  assert result["$ref"] == "#/$defs/Node"
  assert result["properties"]["child"]["$ref"] == "#/$defs/Child"
  assert result["properties"]["already_standard"]["$ref"] == "#/$defs/Other"
  assert (
      result["properties"]["definitions_ref"]["$ref"] == "#/definitions/Legacy"
  )
  assert "defs" not in result
  assert "Node" in result["$defs"]
  assert "Child" in result["$defs"]


def test_schema_to_dict_ref_collision_prefers_standard_ref():
  """Ensure $ref takes precedence over ref on collision."""
  schema = {
      "$ref": "#/$defs/Standard",
      "ref": "#/defs/Pydantic",
  }
  result = _schema_to_dict(schema)
  assert result["$ref"] == "#/$defs/Standard"
  assert "ref" not in result


def test_schema_to_dict_any_of_collision_prefers_standard_any_of():
  """Ensure anyOf takes precedence over any_of on collision."""
  schema = {
      "anyOf": [{"type": "string"}],
      "any_of": [{"type": "integer"}],
  }
  result = _schema_to_dict(schema)
  assert result["anyOf"] == [{"type": "string"}]
  assert "any_of" not in result


def test_schema_to_dict_additional_properties_collision_prefers_standard():
  """Ensure additionalProperties takes precedence over additional_properties on collision."""
  schema = {
      "additionalProperties": {"type": "string"},
      "additional_properties": {"type": "integer"},
  }
  result = _schema_to_dict(schema)
  assert result["additionalProperties"] == {"type": "string"}
  assert "additional_properties" not in result

  # Also ensure boolean additionalProperties (e.g. False) takes precedence.
  schema_bool = {
      "additionalProperties": False,
      "additional_properties": {"type": "integer"},
  }
  result_bool = _schema_to_dict(schema_bool)
  assert result_bool["additionalProperties"] is False
  assert "additional_properties" not in result_bool


@pytest.mark.asyncio
async def test_generate_content_async_with_system_instruction(
    lite_llm_instance, mock_acompletion
):
  mock_response_with_system_instruction = ModelResponse(
      choices=[
          Choices(
              message=ChatCompletionAssistantMessage(
                  role="assistant",
                  content="Test response",
              )
          )
      ]
  )
  mock_acompletion.return_value = mock_response_with_system_instruction

  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user", parts=[types.Part.from_text(text="Test prompt")]
          )
      ],
      config=types.GenerateContentConfig(
          system_instruction="Test system instruction"
      ),
  )

  async for response in lite_llm_instance.generate_content_async(llm_request):
    assert response.content.role == "model"
    assert response.content.parts[0].text == "Test response"

  mock_acompletion.assert_called_once()

  _, kwargs = mock_acompletion.call_args
  assert kwargs["model"] == "test_model"
  assert kwargs["messages"][0]["role"] == "system"
  assert kwargs["messages"][0]["content"] == "Test system instruction"
  assert kwargs["messages"][1]["role"] == "user"
  assert kwargs["messages"][1]["content"] == "Test prompt"


@pytest.mark.asyncio
async def test_generate_content_async_with_tool_response(
    lite_llm_instance, mock_acompletion
):
  mock_response_with_tool_response = ModelResponse(
      choices=[
          Choices(
              message=ChatCompletionAssistantMessage(
                  role="tool",
                  content='{"result": "test_result"}',
                  tool_call_id="test_tool_call_id",
              )
          )
      ]
  )
  mock_acompletion.return_value = mock_response_with_tool_response

  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user", parts=[types.Part.from_text(text="Test prompt")]
          ),
          types.Content(
              role="tool",
              parts=[
                  types.Part.from_function_response(
                      name="test_function",
                      response={"result": "test_result"},
                  )
              ],
          ),
      ],
      config=types.GenerateContentConfig(
          system_instruction="test instruction",
      ),
  )
  async for response in lite_llm_instance.generate_content_async(llm_request):
    assert response.content.role == "model"
    assert response.content.parts[0].text == '{"result": "test_result"}'

  mock_acompletion.assert_called_once()

  _, kwargs = mock_acompletion.call_args
  assert kwargs["model"] == "test_model"

  assert kwargs["messages"][2]["role"] == "tool"
  assert kwargs["messages"][2]["content"] == '{"result": "test_result"}'


@pytest.mark.asyncio
async def test_generate_content_async_with_usage_metadata(
    lite_llm_instance, mock_acompletion
):
  mock_response_with_usage_metadata = ModelResponse(
      choices=[
          Choices(
              message=ChatCompletionAssistantMessage(
                  role="assistant",
                  content="Test response",
              )
          )
      ],
      usage={
          "prompt_tokens": 10,
          "completion_tokens": 10,
          "total_tokens": 20,
          "cached_tokens": 8,
          "completion_tokens_details": {"reasoning_tokens": 5},
      },
  )
  mock_acompletion.return_value = mock_response_with_usage_metadata

  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user", parts=[types.Part.from_text(text="Test prompt")]
          ),
      ],
      config=types.GenerateContentConfig(
          system_instruction="test instruction",
      ),
  )
  async for response in lite_llm_instance.generate_content_async(llm_request):
    assert response.content.role == "model"
    assert response.content.parts[0].text == "Test response"
    assert response.usage_metadata.prompt_token_count == 10
    assert response.usage_metadata.candidates_token_count == 5
    assert response.usage_metadata.total_token_count == 20
    assert response.usage_metadata.cached_content_token_count == 8
    assert response.usage_metadata.thoughts_token_count == 5

  mock_acompletion.assert_called_once()


@pytest.mark.asyncio
async def test_generate_content_async_with_bedrock_cache_tokens(
    lite_llm_instance, mock_acompletion
):
  mock_response_with_usage_metadata = ModelResponse(
      choices=[
          Choices(
              message=ChatCompletionAssistantMessage(
                  role="assistant",
                  content="Test response",
              )
          )
      ],
      usage={
          "prompt_tokens": 10,
          "completion_tokens": 5,
          "total_tokens": 15,
          "cache_read_input_tokens": 8,
          "cache_creation_input_tokens": 4,
      },
  )
  mock_acompletion.return_value = mock_response_with_usage_metadata

  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user", parts=[types.Part.from_text(text="Test prompt")]
          ),
      ],
  )
  async for response in lite_llm_instance.generate_content_async(llm_request):
    assert response.usage_metadata.prompt_token_count == 10
    assert response.usage_metadata.candidates_token_count == 5
    assert response.usage_metadata.total_token_count == 15
    assert response.usage_metadata.cached_content_token_count == 8
    assert response.usage_metadata.cache_creation_input_tokens == 4
    assert response.cache_creation_token_count == 4

  mock_acompletion.assert_called_once()


@pytest.mark.asyncio
async def test_generate_content_async_ollama_chat_preserves_multimodal_content(
    mock_acompletion, mock_completion
):
  llm_client = MockLLMClient(mock_acompletion, mock_completion)
  lite_llm_instance = LiteLlm(
      model="ollama_chat/qwen2.5:7b", llm_client=llm_client
  )
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user",
              parts=[
                  types.Part.from_text(text="Describe this image."),
                  types.Part.from_bytes(
                      data=b"test_image", mime_type="image/png"
                  ),
              ],
          )
      ]
  )

  async for _ in lite_llm_instance.generate_content_async(llm_request):
    pass

  mock_acompletion.assert_called_once_with(
      model="ollama_chat/qwen2.5:7b",
      messages=ANY,
      tools=ANY,
      response_format=ANY,
  )
  _, kwargs = mock_acompletion.call_args
  message_content = kwargs["messages"][0]["content"]
  # Multimodal content (text + image) should be kept as a list so LiteLLM
  # can convert it to Ollama's native images field.
  assert isinstance(message_content, list)
  text_blocks = [
      b
      for b in message_content
      if isinstance(b, dict) and b.get("type") == "text"
  ]
  image_blocks = [
      b
      for b in message_content
      if isinstance(b, dict) and b.get("type") == "image_url"
  ]
  assert len(text_blocks) >= 1
  assert "Describe this image." in text_blocks[0].get("text", "")
  assert len(image_blocks) >= 1


@pytest.mark.asyncio
async def test_generate_content_async_custom_provider_preserves_multimodal(
    mock_acompletion, mock_completion
):
  llm_client = MockLLMClient(mock_acompletion, mock_completion)
  lite_llm_instance = LiteLlm(
      model="qwen2.5:7b",
      llm_client=llm_client,
      custom_llm_provider="ollama_chat",
  )
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user",
              parts=[
                  types.Part.from_text(text="Describe this image."),
                  types.Part.from_bytes(
                      data=b"test_image", mime_type="image/png"
                  ),
              ],
          )
      ]
  )

  async for _ in lite_llm_instance.generate_content_async(llm_request):
    pass

  mock_acompletion.assert_called_once()
  _, kwargs = mock_acompletion.call_args
  assert kwargs["custom_llm_provider"] == "ollama_chat"
  assert kwargs["model"] == "qwen2.5:7b"
  message_content = kwargs["messages"][0]["content"]
  # Multimodal content should be preserved as a list.
  assert isinstance(message_content, list)
  text_blocks = [
      b
      for b in message_content
      if isinstance(b, dict) and b.get("type") == "text"
  ]
  assert any("Describe this image." in b.get("text", "") for b in text_blocks)


def test_flatten_ollama_content_accepts_tuple_blocks():
  from google.adk.models.lite_llm import _flatten_ollama_content

  content = (
      {"type": "text", "text": "first"},
      {"type": "text", "text": "second"},
  )
  flattened = _flatten_ollama_content(content)
  assert flattened == "first\nsecond"


@pytest.mark.parametrize(
    "content, expected",
    [
        (None, None),
        ("hello", "hello"),
        (
            [
                {"type": "text", "text": "first"},
                {"type": "text", "text": "second"},
            ],
            "first\nsecond",
        ),
    ],
)
def test_flatten_ollama_content_returns_str_or_none(content, expected):
  from google.adk.models.lite_llm import _flatten_ollama_content

  flattened = _flatten_ollama_content(content)
  assert flattened == expected
  assert flattened is None or isinstance(flattened, str)


def test_flatten_ollama_content_preserves_image_url_blocks():
  """Media blocks should be kept as a list so LiteLLM can convert them."""
  from google.adk.models.lite_llm import _flatten_ollama_content

  blocks = [
      {"type": "image_url", "image_url": {"url": "http://example.com/img.png"}},
  ]
  result = _flatten_ollama_content(blocks)
  assert isinstance(result, list)
  assert result == blocks


def test_flatten_ollama_content_preserves_mixed_text_and_image():
  """Text + image_url should return the full list, not just the text."""
  from google.adk.models.lite_llm import _flatten_ollama_content

  blocks = [
      {"type": "text", "text": "Describe this image."},
      {
          "type": "image_url",
          "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="},
      },
  ]
  result = _flatten_ollama_content(blocks)
  assert isinstance(result, list)
  assert len(result) == 2
  assert result[0]["type"] == "text"
  assert result[1]["type"] == "image_url"


def test_flatten_ollama_content_preserves_video_url_blocks():
  from google.adk.models.lite_llm import _flatten_ollama_content

  blocks = [
      {"type": "text", "text": "What happens in this clip?"},
      {"type": "video_url", "video_url": {"url": "http://example.com/v.mp4"}},
  ]
  result = _flatten_ollama_content(blocks)
  assert isinstance(result, list)
  assert len(result) == 2


def test_flatten_ollama_content_serializes_non_media_non_text_blocks_to_json():
  """Blocks with unknown types and no media should still serialize to JSON."""
  from google.adk.models.lite_llm import _flatten_ollama_content

  blocks = [
      {"type": "custom_block", "data": "something"},
  ]
  result = _flatten_ollama_content(blocks)
  assert isinstance(result, str)
  assert json.loads(result) == blocks


def test_flatten_ollama_content_serializes_dict_to_json():
  from google.adk.models.lite_llm import _flatten_ollama_content

  content = {"type": "image_url", "image_url": {"url": "http://example.com"}}
  flattened = _flatten_ollama_content(content)
  assert isinstance(flattened, str)
  assert json.loads(flattened) == content


@pytest.mark.asyncio
async def test_content_to_message_param_user_message():
  content = types.Content(
      role="user", parts=[types.Part.from_text(text="Test prompt")]
  )
  message = await _content_to_message_param(content)
  assert message["role"] == "user"
  assert message["content"] == "Test prompt"


@pytest.mark.asyncio
@pytest.mark.parametrize("parts", [None, []])
async def test_content_to_message_param_user_message_without_parts(parts):
  # parts must not raise.
  content = types.Content(role="user", parts=parts)
  message = await _content_to_message_param(content)
  assert message is None


@pytest.mark.asyncio
@pytest.mark.parametrize("parts", [None, []])
async def test_content_to_message_param_assistant_message_without_parts(parts):
  content = types.Content(role="assistant", parts=parts)
  message = await _content_to_message_param(content)
  assert message is None


@pytest.mark.asyncio
@pytest.mark.parametrize("file_uri,mime_type", FILE_URI_TEST_CASES)
async def test_content_to_message_param_user_message_with_file_uri(
    file_uri, mime_type
):
  file_part = types.Part.from_uri(file_uri=file_uri, mime_type=mime_type)
  content = types.Content(
      role="user",
      parts=[
          types.Part.from_text(text="Summarize this file."),
          file_part,
      ],
  )

  message = await _content_to_message_param(content)
  assert message == {
      "role": "user",
      "content": [
          {"type": "text", "text": "Summarize this file."},
          {"type": "file", "file": {"file_id": file_uri, "format": mime_type}},
      ],
  }


@pytest.mark.asyncio
@pytest.mark.parametrize("file_uri,mime_type", FILE_URI_TEST_CASES)
async def test_content_to_message_param_user_message_file_uri_only(
    file_uri, mime_type
):
  file_part = types.Part.from_uri(file_uri=file_uri, mime_type=mime_type)
  content = types.Content(
      role="user",
      parts=[
          file_part,
      ],
  )

  message = await _content_to_message_param(content)
  assert message == {
      "role": "user",
      "content": [
          {"type": "file", "file": {"file_id": file_uri, "format": mime_type}},
      ],
  }


@pytest.mark.asyncio
async def test_content_to_message_param_user_message_file_uri_without_mime_type():
  """Test that file_data without an inferable mime_type raises ValueError.

  When using GcsArtifactService, artifacts may have file_uri (gs://...) but
  without mime_type set. When the MIME type cannot be determined from the URI
  extension or display_name, ADK raises a clear ValueError rather than
  forwarding an unsupported 'application/octet-stream' to LiteLLM.
  """
  file_part = types.Part(
      file_data=types.FileData(
          file_uri="gs://agent-artifact-bucket/app/user/session/artifact/0"
      )
  )
  content = types.Content(
      role="user",
      parts=[
          types.Part.from_text(text="Analyze this file."),
          file_part,
      ],
  )

  with pytest.raises(ValueError, match="Cannot process file_uri"):
    await _content_to_message_param(content)


@pytest.mark.asyncio
async def test_content_to_message_param_user_message_file_uri_explicit_octet_stream():
  """Test that an explicit application/octet-stream MIME type raises ValueError.

  Upstream callers may explicitly set mime_type to 'application/octet-stream'
  when the true type is unknown. ADK treats this identically to a missing MIME
  type and raises early rather than forwarding the unsupported type to LiteLLM.
  """
  file_part = types.Part(
      file_data=types.FileData(
          file_uri="gs://agent-artifact-bucket/app/user/session/artifact/0",
          mime_type="application/octet-stream",
      )
  )
  content = types.Content(
      role="user",
      parts=[
          types.Part.from_text(text="Analyze this file."),
          file_part,
      ],
  )

  with pytest.raises(ValueError, match="application/octet-stream"):
    await _content_to_message_param(content)


@pytest.mark.asyncio
async def test_content_to_message_param_user_message_file_uri_infer_mime_type():
  """Test MIME type inference from file_uri extension.

  When file_data has a file_uri with a recognizable extension but no explicit
  mime_type, the MIME type should be inferred from the extension.
  """
  file_part = types.Part(
      file_data=types.FileData(
          file_uri="gs://bucket/path/to/document.pdf",
      )
  )
  content = types.Content(
      role="user",
      parts=[file_part],
  )

  message = await _content_to_message_param(content)
  assert message == {
      "role": "user",
      "content": [
          {
              "type": "file",
              "file": {
                  "file_id": "gs://bucket/path/to/document.pdf",
                  "format": "application/pdf",
              },
          },
      ],
  }


@pytest.mark.asyncio
async def test_content_to_message_param_multi_part_function_response():
  part1 = types.Part.from_function_response(
      name="function_one",
      response={"result": "result_one"},
  )
  part1.function_response.id = "tool_call_1"

  part2 = types.Part.from_function_response(
      name="function_two",
      response={"value": 123},
  )
  part2.function_response.id = "tool_call_2"

  content = types.Content(
      role="tool",
      parts=[part1, part2],
  )
  messages = await _content_to_message_param(content)
  assert isinstance(messages, list)
  assert len(messages) == 2

  assert messages[0]["role"] == "tool"
  assert messages[0]["tool_call_id"] == "tool_call_1"
  assert messages[0]["content"] == '{"result": "result_one"}'

  assert messages[1]["role"] == "tool"
  assert messages[1]["tool_call_id"] == "tool_call_2"
  assert messages[1]["content"] == '{"value": 123}'


@pytest.mark.asyncio
async def test_content_to_message_param_function_response_with_extra_parts():
  tool_part = types.Part.from_function_response(
      name="load_image",
      response={"status": "success"},
  )
  tool_part.function_response.id = "tool_call_1"

  text_part = types.Part.from_text(text="[Image: img_123.png]")
  image_bytes = b"test_image_data"
  image_part = types.Part.from_bytes(data=image_bytes, mime_type="image/png")

  content = types.Content(
      role="user",
      parts=[tool_part, text_part, image_part],
  )

  messages = await _content_to_message_param(content)
  assert isinstance(messages, list)
  assert messages == [
      {
          "role": "tool",
          "tool_call_id": "tool_call_1",
          "content": '{"status": "success"}',
      },
      {
          "role": "user",
          "content": [
              {"type": "text", "text": "[Image: img_123.png]"},
              {
                  "type": "image_url",
                  "image_url": {
                      "url": "data:image/png;base64,dGVzdF9pbWFnZV9kYXRh"
                  },
              },
          ],
      },
  ]


@pytest.mark.asyncio
async def test_content_to_message_param_function_response_with_media():
  """Media a tool attached to its response follows as its own message."""
  image_bytes = b"test_image_data"
  tool_part = types.Part.from_function_response(
      name="draw_chart",
      response={"title": "Revenue"},
      parts=[
          types.FunctionResponsePart.from_bytes(
              data=image_bytes, mime_type="image/png"
          )
      ],
  )
  tool_part.function_response.id = "tool_call_1"

  content = types.Content(role="user", parts=[tool_part])

  messages = await _content_to_message_param(content)

  assert messages == [
      {
          "role": "tool",
          "tool_call_id": "tool_call_1",
          "content": '{"title": "Revenue"}',
      },
      {
          "role": "user",
          "content": [{
              "type": "image_url",
              "image_url": {
                  "url": "data:image/png;base64,dGVzdF9pbWFnZV9kYXRh"
              },
          }],
      },
  ]


@pytest.mark.asyncio
async def test_content_to_message_param_function_response_without_media():
  """A response carrying no media still converts to a lone tool message."""
  tool_part = types.Part.from_function_response(
      name="lookup",
      response={"status": "success"},
  )
  tool_part.function_response.id = "tool_call_1"

  content = types.Content(role="user", parts=[tool_part])

  message = await _content_to_message_param(content)

  assert message == {
      "role": "tool",
      "tool_call_id": "tool_call_1",
      "content": '{"status": "success"}',
  }


@pytest.mark.asyncio
async def test_content_to_message_param_function_response_preserves_string():
  """Tests that string responses are used directly without double-serialization.

  The google.genai FunctionResponse.response field is typed as dict, but
  _content_to_message_param defensively handles string responses to avoid
  double-serialization. This test verifies that behavior by mocking a
  function_response with a string response attribute.
  """
  response_payload = '{"type": "files", "count": 2}'

  # Create a Part with a dict response, then mock the response to be a string
  # to simulate edge cases where response might be set directly as a string
  part = types.Part.from_function_response(
      name="list_files",
      response={"placeholder": "will be mocked"},
  )

  # Mock the response attribute to return a string
  # Using Mock without spec_set to allow setting response to a string,
  # which simulates the edge case we're testing
  mock_function_response = Mock(spec=types.FunctionResponse)
  mock_function_response.response = response_payload
  mock_function_response.id = "tool_call_1"
  # Mock(spec=...) exposes none of a Pydantic model's fields, so every field
  # the converter reads has to be set explicitly.
  mock_function_response.parts = None
  part.function_response = mock_function_response

  content = types.Content(
      role="tool",
      parts=[part],
  )
  message = await _content_to_message_param(content)

  assert message["role"] == "tool"
  assert message["tool_call_id"] == "tool_call_1"
  assert message["content"] == response_payload


@pytest.mark.asyncio
async def test_content_to_message_param_assistant_message():
  content = types.Content(
      role="assistant", parts=[types.Part.from_text(text="Test response")]
  )
  message = await _content_to_message_param(content)
  assert message["role"] == "assistant"
  assert message["content"] == "Test response"


@pytest.mark.asyncio
async def test_content_to_message_param_assistant_keeps_every_text_part():
  content = types.Content(
      role="model",
      parts=[
          types.Part.from_text(text="First paragraph."),
          types.Part.from_text(text="Second paragraph."),
      ],
  )

  message = await _content_to_message_param(content)

  assert message["role"] == "assistant"
  assert message["content"] == "First paragraph.\nSecond paragraph."


@pytest.mark.asyncio
async def test_content_to_message_param_assistant_text_around_thought():
  # Progressive SSE streaming stores interleaved thinking as text, thought,
  # text; the text after the thought must survive the conversion.
  thought_part = types.Part.from_text(text="internal reasoning")
  thought_part.thought = True
  content = types.Content(
      role="model",
      parts=[
          types.Part.from_text(text="Before."),
          thought_part,
          types.Part.from_text(text="After."),
      ],
  )

  message = await _content_to_message_param(content)

  assert message["content"] == "Before.\nAfter."
  assert message["reasoning_content"] == "internal reasoning"


@pytest.mark.asyncio
async def test_content_to_message_param_assistant_joins_text_around_media():
  content = types.Content(
      role="model",
      parts=[
          types.Part.from_text(text="Here is the chart."),
          types.Part.from_bytes(data=b"test_image", mime_type="image/png"),
          types.Part.from_text(text="It shows growth."),
      ],
  )

  message = await _content_to_message_param(content)

  assert message["content"] == "Here is the chart.\nIt shows growth."

  leading_media_content = types.Content(
      role="model",
      parts=[
          types.Part.from_bytes(data=b"test_image", mime_type="image/png"),
          types.Part.from_text(text="Here is the chart."),
          types.Part.from_text(text="It shows growth."),
      ],
  )

  leading_media_message = await _content_to_message_param(leading_media_content)

  assert (
      leading_media_message["content"] == "Here is the chart.\nIt shows growth."
  )


@pytest.mark.asyncio
async def test_generate_content_async_sends_full_multi_part_assistant_turn(
    mock_acompletion, mock_completion
):
  llm_client = MockLLMClient(mock_acompletion, mock_completion)
  lite_llm_instance = LiteLlm(model="test_model", llm_client=llm_client)
  llm_request = LlmRequest(
      contents=[
          types.Content(role="user", parts=[types.Part.from_text(text="Hi")]),
          types.Content(
              role="model",
              parts=[
                  types.Part.from_text(text="Part one."),
                  types.Part.from_text(text="Part two."),
              ],
          ),
          types.Content(
              role="user", parts=[types.Part.from_text(text="Continue")]
          ),
      ]
  )

  async for _ in lite_llm_instance.generate_content_async(llm_request):
    pass

  _, kwargs = mock_acompletion.call_args
  assistant_message = kwargs["messages"][1]
  assert assistant_message["role"] == "assistant"
  assert assistant_message["content"] == "Part one.\nPart two."


@pytest.mark.asyncio
async def test_content_to_message_param_user_filters_thought_parts():
  thought_part = types.Part.from_text(text="internal reasoning")
  thought_part.thought = True
  content_part = types.Part.from_text(text="visible content")
  content = types.Content(role="user", parts=[thought_part, content_part])

  message = await _content_to_message_param(content)

  assert message["role"] == "user"
  assert message["content"] == "visible content"


@pytest.mark.asyncio
async def test_content_to_message_param_assistant_thought_message():
  part = types.Part.from_text(text="internal reasoning")
  part.thought = True
  content = types.Content(role="assistant", parts=[part])

  message = await _content_to_message_param(content)

  assert message["role"] == "assistant"
  assert message["content"] is None
  assert message["reasoning_content"] == "internal reasoning"


@pytest.mark.asyncio
async def test_content_to_message_param_merges_reasoning_chunks_without_separator():
  first_part = types.Part.from_text(text="Let")
  first_part.thought = True
  second_part = types.Part.from_text(text=" me think")
  second_part.thought = True
  third_part = types.Part.from_text(text=" this through.")
  third_part.thought = True
  content = types.Content(
      role="assistant", parts=[first_part, second_part, third_part]
  )

  message = await _content_to_message_param(content)

  assert message["role"] == "assistant"
  assert message["content"] is None
  assert message["reasoning_content"] == "Let me think this through."


@pytest.mark.asyncio
async def test_content_to_message_param_model_thought_message():
  part = types.Part.from_text(text="internal reasoning")
  part.thought = True
  content = types.Content(role="model", parts=[part])

  message = await _content_to_message_param(content)

  assert message["role"] == "assistant"
  assert message["content"] is None
  assert message["reasoning_content"] == "internal reasoning"


@pytest.mark.asyncio
async def test_content_to_message_param_assistant_thought_and_content_message():
  thought_part = types.Part.from_text(text="internal reasoning")
  thought_part.thought = True
  content_part = types.Part.from_text(text="visible content")
  content = types.Content(role="assistant", parts=[thought_part, content_part])

  message = await _content_to_message_param(content)

  assert message["role"] == "assistant"
  assert message["content"] == "visible content"
  assert message["reasoning_content"] == "internal reasoning"


@pytest.mark.asyncio
async def test_content_to_message_param_preserves_chunked_reasoning_deltas():
  thought_part_1 = types.Part.from_text(text="Hel")
  thought_part_1.thought = True
  thought_part_2 = types.Part.from_text(text="lo")
  thought_part_2.thought = True
  content = types.Content(
      role="assistant", parts=[thought_part_1, thought_part_2]
  )

  message = await _content_to_message_param(content)

  assert message["role"] == "assistant"
  assert message["content"] is None
  assert message["reasoning_content"] == "Hello"


@pytest.mark.asyncio
async def test_content_to_message_param_preserves_reasoning_newlines():
  thought_part_1 = types.Part.from_text(text="line 1\n")
  thought_part_1.thought = True
  thought_part_2 = types.Part.from_text(text="line 2")
  thought_part_2.thought = True
  content = types.Content(
      role="assistant", parts=[thought_part_1, thought_part_2]
  )

  message = await _content_to_message_param(content)

  assert message["reasoning_content"] == "line 1\nline 2"


@pytest.mark.asyncio
async def test_content_to_message_param_function_call():
  content = types.Content(
      role="assistant",
      parts=[
          types.Part.from_text(text="test response"),
          types.Part.from_function_call(
              name="test_function", args={"test_arg": "test_value"}
          ),
      ],
  )
  content.parts[1].function_call.id = "test_tool_call_id"
  message = await _content_to_message_param(content)
  assert message["role"] == "assistant"
  assert message["content"] == "test response"

  tool_call = message["tool_calls"][0]
  assert tool_call["type"] == "function"
  assert tool_call["id"] == "test_tool_call_id"
  assert tool_call["function"]["name"] == "test_function"
  assert tool_call["function"]["arguments"] == '{"test_arg": "test_value"}'


@pytest.mark.asyncio
@pytest.mark.parametrize("args", [None, {}])
async def test_content_to_message_param_function_call_without_args(args):
  content = types.Content(
      role="assistant",
      parts=[
          types.Part(
              function_call=types.FunctionCall(
                  id="test_tool_call_id", name="get_time", args=args
              )
          ),
      ],
  )
  message = await _content_to_message_param(content)

  tool_call = message["tool_calls"][0]
  assert tool_call["function"]["name"] == "get_time"
  assert tool_call["function"]["arguments"] == "{}"


@pytest.mark.asyncio
async def test_content_to_message_param_multipart_content():
  """Test handling of multipart content where final_content is a list with text objects."""
  content = types.Content(
      role="assistant",
      parts=[
          types.Part.from_text(text="text part"),
          types.Part.from_bytes(data=b"test_image_data", mime_type="image/png"),
      ],
  )
  message = await _content_to_message_param(content)
  assert message["role"] == "assistant"
  # When content is a list and the first element is a text object with type "text",
  # it should extract the text (for providers like ollama_chat that don't handle lists well)
  # This is the behavior implemented in the fix
  assert message["content"] == "text part"
  assert message["tool_calls"] is None


@pytest.mark.asyncio
async def test_content_to_message_param_single_text_object_in_list(mocker):
  """Test extraction of text from single text object in list (for ollama_chat compatibility)."""
  from google.adk.models import lite_llm

  # Mock _get_content to return a list with single text object
  async def mock_get_content(*args, **kwargs):
    return [{"type": "text", "text": "single text"}]

  mocker.patch.object(lite_llm, "_get_content", side_effect=mock_get_content)

  content = types.Content(
      role="assistant",
      parts=[types.Part.from_text(text="single text")],
  )
  message = await _content_to_message_param(content)
  assert message["role"] == "assistant"
  # Should extract the text from the single text object
  assert message["content"] == "single text"
  assert message["tool_calls"] is None


def test_message_to_generate_content_response_text():
  message = ChatCompletionAssistantMessage(
      role="assistant",
      content="Test response",
  )
  response = _message_to_generate_content_response(message)
  assert response.content.role == "model"
  assert response.content.parts[0].text == "Test response"


def test_message_to_generate_content_response_tool_call():
  message = ChatCompletionAssistantMessage(
      role="assistant",
      content=None,
      tool_calls=[
          ChatCompletionMessageToolCall(
              type="function",
              id="test_tool_call_id",
              function=Function(
                  name="test_function",
                  arguments='{"test_arg": "test_value"}',
              ),
          )
      ],
  )

  response = _message_to_generate_content_response(message)
  assert response.content.role == "model"
  assert response.content.parts[0].function_call.name == "test_function"
  assert response.content.parts[0].function_call.args == {
      "test_arg": "test_value"
  }
  assert response.content.parts[0].function_call.id == "test_tool_call_id"


def test_message_to_generate_content_response_tool_call_accepts_python_literal_arguments():
  message = ChatCompletionAssistantMessage(
      role="assistant",
      content=None,
      tool_calls=[
          ChatCompletionMessageToolCall(
              type="function",
              id="test_tool_call_id",
              function=Function(
                  name="test_function",
                  arguments="{'query': 'MATCH (n) RETURN n'}",
              ),
          )
      ],
  )

  response = _message_to_generate_content_response(message)

  assert response.content.role == "model"
  assert response.content.parts[0].function_call.name == "test_function"
  assert response.content.parts[0].function_call.args == {
      "query": "MATCH (n) RETURN n"
  }


def test_message_to_generate_content_response_tool_call_accepts_unquoted_json_keys():
  message = ChatCompletionAssistantMessage(
      role="assistant",
      content=None,
      tool_calls=[
          ChatCompletionMessageToolCall(
              type="function",
              id="test_tool_call_id",
              function=Function(
                  name="test_function",
                  arguments='{query: "MATCH (n) RETURN n", limit: 5}',
              ),
          )
      ],
  )

  response = _message_to_generate_content_response(message)

  assert response.content.role == "model"
  assert response.content.parts[0].function_call.name == "test_function"
  assert response.content.parts[0].function_call.args == {
      "query": "MATCH (n) RETURN n",
      "limit": 5,
  }


def test_message_to_generate_content_response_reports_malformed_tool_call():
  """A caller gets MALFORMED_FUNCTION_CALL and keeps the text the model sent."""
  message = ChatCompletionAssistantMessage(
      role="assistant",
      content="Looking that up.",
      tool_calls=[
          ChatCompletionMessageToolCall(
              type="function",
              id="test_tool_call_id",
              function=Function(
                  name="test_function",
                  arguments='{"test_arg": "unterminated',
              ),
          )
      ],
  )

  response = _message_to_generate_content_response(message)

  assert response.finish_reason == types.FinishReason.MALFORMED_FUNCTION_CALL
  assert response.error_code == types.FinishReason.MALFORMED_FUNCTION_CALL
  assert "test_function" in response.error_message
  assert [part.text for part in response.content.parts] == ["Looking that up."]


@pytest.mark.parametrize(
    "arguments",
    ['["test_arg", "test_value"]', '"test_arg"', "42"],
)
def test_message_to_generate_content_response_reports_non_object_tool_call(
    arguments,
):
  """Arguments that decode cleanly but are not an object are unusable too."""
  message = ChatCompletionAssistantMessage(
      role="assistant",
      content="Looking that up.",
      tool_calls=[
          ChatCompletionMessageToolCall(
              type="function",
              id="test_tool_call_id",
              function=Function(
                  name="test_function",
                  arguments=arguments,
              ),
          )
      ],
  )

  response = _message_to_generate_content_response(message)

  assert response.finish_reason == types.FinishReason.MALFORMED_FUNCTION_CALL
  assert response.error_code == types.FinishReason.MALFORMED_FUNCTION_CALL
  assert "test_function" in response.error_message
  assert [part.text for part in response.content.parts] == ["Looking that up."]


# Deeper than the json decoder can go. Its limit depends on the Python version
# and the stack size (3.14 decodes 100,000 levels on some machines), so leave
# a wide margin.
_DEEPLY_NESTED = "[" * 1_000_000 + "]" * 1_000_000
# Balanced braces, so a stream also checks it for completion as it arrives.
_DEEPLY_NESTED_OBJECT = '{"a":' * 1_000_000 + "1" + "}" * 1_000_000

# Arguments that used to raise out of response parsing instead of being
# reported, either from the parsers or from building the function call.
_UNUSABLE_TOOL_CALL_ARGUMENTS = [
    pytest.param("{[]: 1}", id="unhashable_key"),
    pytest.param("{1: 2}", id="non_string_key"),
    pytest.param("{'a': {1: 2}}", id="nested_non_string_key"),
    pytest.param("{'a': [{1: 2}]}", id="non_string_key_in_list"),
    pytest.param("{'a': ({1: 2},)}", id="non_string_key_in_tuple"),
    pytest.param("{'a': {1, 2}}", id="set_value"),
    pytest.param("{'a': b'x'}", id="bytes_value"),
    pytest.param(_DEEPLY_NESTED, id="deeply_nested"),
    pytest.param(_DEEPLY_NESTED_OBJECT, id="deeply_nested_object"),
    # Over the int max str digits limit, which raises a plain ValueError.
    pytest.param('{"a": ' + "1" * 5000 + "}", id="huge_integer"),
]


@pytest.mark.parametrize("arguments", _UNUSABLE_TOOL_CALL_ARGUMENTS)
def test_message_to_generate_content_response_reports_unusable_tool_call(
    arguments,
):
  """Arguments no repair can turn into a function call are reported."""
  message = ChatCompletionAssistantMessage(
      role="assistant",
      content="Looking that up.",
      tool_calls=[
          ChatCompletionMessageToolCall(
              type="function",
              id="test_tool_call_id",
              function=Function(
                  name="test_function",
                  arguments=arguments,
              ),
          )
      ],
  )

  response = _message_to_generate_content_response(message)

  assert response.finish_reason == types.FinishReason.MALFORMED_FUNCTION_CALL
  assert response.error_code == types.FinishReason.MALFORMED_FUNCTION_CALL
  assert "test_function" in response.error_message
  assert [part.text for part in response.content.parts] == ["Looking that up."]


def test_build_tool_call_from_json_dict_too_deep_to_encode_returns_none():
  """Arguments that decoded but cannot be re-encoded leave the text as text.

  How deep that is depends on the Python version and the stack size, so the
  encoder is made to fail instead.
  """
  candidate = {"name": "test_function", "arguments": {"a": 1}}

  with patch.object(json, "dumps", side_effect=RecursionError):
    tool_call = _build_tool_call_from_json_dict(candidate, index=0)

  assert tool_call is None


def test_message_to_generate_content_response_keeps_deeply_nested_text():
  """Text that only looks like the start of a JSON tool call stays text."""
  message = ChatCompletionAssistantMessage(
      role="assistant",
      content=_DEEPLY_NESTED,
  )

  response = _message_to_generate_content_response(message)

  assert [part.text for part in response.content.parts] == [_DEEPLY_NESTED]


@pytest.mark.parametrize("arguments", [42, 3.14, True, ["test_arg"]])
def test_message_to_generate_content_response_reports_non_string_arguments(
    arguments,
):
  """LiteLLM types promise a string, a provider can still send anything."""
  tool_call = ChatCompletionMessageToolCall(
      type="function",
      id="test_tool_call_id",
      function=Function(name="test_function", arguments="{}"),
  )
  # Assigning past the declared str is the only way to reproduce a payload
  # that the annotation forbids and a provider sends anyway.
  tool_call.function.arguments = arguments
  message = ChatCompletionAssistantMessage(
      role="assistant",
      content="Looking that up.",
      tool_calls=[tool_call],
  )

  response = _message_to_generate_content_response(message)

  assert response.finish_reason == types.FinishReason.MALFORMED_FUNCTION_CALL
  assert response.error_code == types.FinishReason.MALFORMED_FUNCTION_CALL
  assert "test_function" in response.error_message
  assert [part.text for part in response.content.parts] == ["Looking that up."]


@pytest.mark.parametrize("name", [42, 3.14, True, ["test_function"]])
def test_message_to_generate_content_response_reports_non_string_name(name):
  """A truthy non-string name would otherwise break joining the report."""
  tool_call = ChatCompletionMessageToolCall(
      type="function",
      id="test_tool_call_id",
      function=Function(
          name="test_function", arguments='{"test_arg": "unterminated'
      ),
  )
  # Assigning past the declared str is the only way to reproduce a name that
  # the annotation forbids and a provider sends anyway.
  tool_call.function.name = name
  message = ChatCompletionAssistantMessage(
      role="assistant",
      content="Looking that up.",
      tool_calls=[tool_call],
  )

  response = _message_to_generate_content_response(message)

  assert response.finish_reason == types.FinishReason.MALFORMED_FUNCTION_CALL
  assert response.error_code == types.FinishReason.MALFORMED_FUNCTION_CALL
  assert "<unnamed>" in response.error_message
  assert [part.text for part in response.content.parts] == ["Looking that up."]


def test_apply_provider_finish_reason_clears_error_when_provider_says_stop():
  """A clean provider reason leaves behind no error from the one it replaced."""
  llm_response = LlmResponse(
      finish_reason=types.FinishReason.MALFORMED_FUNCTION_CALL,
      error_code=types.FinishReason.MALFORMED_FUNCTION_CALL,
      error_message=(
          "Arguments for the following function calls were not a"
          " valid JSON object: test_function"
      ),
  )

  _apply_provider_finish_reason(llm_response, types.FinishReason.STOP)

  assert llm_response.finish_reason == types.FinishReason.STOP
  assert llm_response.error_code is None
  assert llm_response.error_message is None


def test_message_to_generate_content_response_keeps_parsable_tool_call():
  """Only the malformed call is dropped, a sibling that parses still arrives."""
  message = ChatCompletionAssistantMessage(
      role="assistant",
      content=None,
      tool_calls=[
          ChatCompletionMessageToolCall(
              type="function",
              id="bad_call",
              function=Function(
                  name="broken_function",
                  arguments='{"test_arg": "unterminated',
              ),
          ),
          ChatCompletionMessageToolCall(
              type="function",
              id="good_call",
              function=Function(
                  name="working_function",
                  arguments='{"test_arg": "test_value"}',
              ),
          ),
      ],
  )

  response = _message_to_generate_content_response(message)

  assert response.finish_reason == types.FinishReason.MALFORMED_FUNCTION_CALL
  assert len(response.content.parts) == 1
  assert response.content.parts[0].function_call.id == "good_call"


def test_message_to_generate_content_response_leaves_partial_unstamped():
  """A partial keeps no terminal reason, the assembled response carries it."""
  message = ChatCompletionAssistantMessage(
      role="assistant",
      content='{"name": "test_function", "arguments": "{broken"}',
  )

  response = _message_to_generate_content_response(message, is_partial=True)

  assert response.partial
  assert response.finish_reason is None
  assert response.error_code is None
  assert response.error_message is None


def test_message_to_generate_content_response_tool_call_without_arguments():
  """A tool call carrying no arguments is kept, not reported as malformed."""
  message = ChatCompletionAssistantMessage(
      role="assistant",
      content=None,
      tool_calls=[
          ChatCompletionMessageToolCall(
              type="function",
              id="test_tool_call_id",
              function=Function(
                  name="test_function",
                  arguments="",
              ),
          )
      ],
  )

  response = _message_to_generate_content_response(message)

  function_calls = [
      part.function_call
      for part in response.content.parts
      if part.function_call is not None
  ]
  assert len(function_calls) == 1
  assert function_calls[0].name == "test_function"
  assert function_calls[0].id == "test_tool_call_id"
  assert isinstance(function_calls[0].args, dict)
  assert not function_calls[0].args
  assert response.finish_reason is None
  assert response.error_code is None
  assert response.error_message is None


def test_message_to_generate_content_response_inline_tool_call_text():
  message = ChatCompletionAssistantMessage(
      role="assistant",
      content=(
          '{"id":"inline_call","name":"get_current_time",'
          '"arguments":{"timezone_str":"Asia/Taipei"}} <|im_end|>system'
      ),
  )

  response = _message_to_generate_content_response(message)
  assert len(response.content.parts) == 2
  text_part = response.content.parts[0]
  tool_part = response.content.parts[1]
  assert text_part.text == "<|im_end|>system"
  assert tool_part.function_call.name == "get_current_time"
  assert tool_part.function_call.args == {"timezone_str": "Asia/Taipei"}
  assert tool_part.function_call.id == "inline_call"


def test_message_to_generate_content_response_with_model():
  message = ChatCompletionAssistantMessage(
      role="assistant",
      content="Test response",
  )
  response = _message_to_generate_content_response(
      message, model_version="gemini-2.5-pro"
  )
  assert response.content.role == "model"
  assert response.content.parts[0].text == "Test response"
  assert response.model_version == "gemini-2.5-pro"


def test_message_to_generate_content_response_reasoning_content():
  message = {
      "role": "assistant",
      "content": "Visible text",
      "reasoning_content": "Hidden chain",
  }
  response = _message_to_generate_content_response(message)

  assert len(response.content.parts) == 2
  thought_part = response.content.parts[0]
  text_part = response.content.parts[1]
  assert thought_part.text == "Hidden chain"
  assert thought_part.thought is True
  assert text_part.text == "Visible text"


def test_model_response_to_generate_content_response_reasoning_content():
  model_response = ModelResponse(
      model="thinking-model",
      choices=[{
          "message": {
              "role": "assistant",
              "content": "Answer",
              "reasoning_content": "Step-by-step",
          },
          "finish_reason": "stop",
      }],
  )

  response = _model_response_to_generate_content_response(model_response)

  assert response.content.parts[0].text == "Step-by-step"
  assert response.content.parts[0].thought is True
  assert response.content.parts[1].text == "Answer"


def test_model_response_to_generate_content_response_uses_first_choice(
    caplog,
):
  """Test LiteLLM conversion follows the single-candidate contract."""
  model_response = ModelResponse(
      model="test-model",
      choices=[
          {
              "message": {"role": "assistant", "content": "First"},
              "finish_reason": "stop",
          },
          {
              "message": {"role": "assistant", "content": "Second"},
              "finish_reason": "stop",
          },
      ],
  )

  with caplog.at_level(logging.ERROR):
    response = _model_response_to_generate_content_response(model_response)

  assert len(model_response.choices) == 2
  assert [
      part.text for part in response.content.parts if part.text is not None
  ] == ["First"]
  errors = [
      record
      for record in caplog.records
      if "Multiple choices found in response" in record.getMessage()
  ]
  assert len(errors) == 1
  assert errors[0].name == "google_adk.google.adk.models.lite_llm"


def test_model_response_to_chunk_skips_non_zero_choice_index():
  """Test a chunk holding only a secondary candidate yields no content."""
  chunk = ModelResponseStream(
      model="test-model",
      choices=[{"index": 1, "delta": {"content": "Second"}}],
  )

  assert list(_model_response_to_chunk(chunk)) == [(None, None)]


@pytest.mark.asyncio
async def test_generate_content_async_stream_multiple_choices_logs_error_once(
    mock_completion, lite_llm_instance, caplog
):
  """Test a multi-candidate stream logs once and keeps the first candidate."""
  mock_completion.return_value = iter([
      ModelResponseStream(
          model="test_model",
          choices=[
              StreamingChoices(
                  index=0,
                  finish_reason=None,
                  delta=Delta(role="assistant", content="Hello"),
              ),
              StreamingChoices(
                  index=1,
                  finish_reason=None,
                  delta=Delta(role="assistant", content="Other"),
              ),
          ],
      ),
      ModelResponseStream(
          model="test_model",
          choices=[
              StreamingChoices(
                  index=1,
                  finish_reason=None,
                  delta=Delta(role="assistant", content=" candidate"),
              )
          ],
      ),
      ModelResponseStream(
          model="test_model",
          choices=[
              StreamingChoices(index=0, finish_reason="stop", delta=Delta())
          ],
      ),
  ])

  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user", parts=[types.Part.from_text(text="Test prompt")]
          )
      ],
  )

  with caplog.at_level(logging.ERROR):
    responses = [
        response
        async for response in lite_llm_instance.generate_content_async(
            llm_request, stream=True
        )
    ]

  assert responses[-1].content.parts[0].text == "Hello"
  errors = [
      record
      for record in caplog.records
      if "Multiple choices found in streaming response" in record.getMessage()
  ]
  assert len(errors) == 1
  assert errors[0].name == "google_adk.google.adk.models.lite_llm"


def test_message_to_generate_content_response_reasoning_field():
  """Test that the 'reasoning' field is supported (LM Studio, vLLM)."""
  message = {
      "role": "assistant",
      "content": "Final answer",
      "reasoning": "Thinking process",
  }
  response = _message_to_generate_content_response(message)

  assert len(response.content.parts) == 2
  thought_part = response.content.parts[0]
  text_part = response.content.parts[1]
  assert thought_part.text == "Thinking process"
  assert thought_part.thought is True
  assert text_part.text == "Final answer"


def test_model_response_to_generate_content_response_reasoning_field():
  """Test that 'reasoning' field is supported in ModelResponse."""
  model_response = ModelResponse(
      model="test-model",
      choices=[{
          "message": {
              "role": "assistant",
              "content": "Result",
              "reasoning": "Chain of thought",
          },
          "finish_reason": "stop",
      }],
  )

  response = _model_response_to_generate_content_response(model_response)

  assert response.content.parts[0].text == "Chain of thought"
  assert response.content.parts[0].thought is True
  assert response.content.parts[1].text == "Result"


def test_model_response_to_generate_content_response_grounding_metadata_dict():
  """vertex_ai_grounding_metadata as a dict is propagated to the LlmResponse."""
  model_response = ModelResponse(
      model="gemini/gemini-2.5-flash",
      choices=[{
          "message": {"role": "assistant", "content": "Answer"},
          "finish_reason": "stop",
      }],
  )
  model_response.vertex_ai_grounding_metadata = {
      "grounding_chunks": [
          {"web": {"uri": "https://example.com", "title": "Example"}}
      ],
  }

  response = _model_response_to_generate_content_response(model_response)

  assert response.grounding_metadata is not None
  assert (
      response.grounding_metadata.grounding_chunks[0].web.uri
      == "https://example.com"
  )


def test_model_response_to_generate_content_response_grounding_metadata_list():
  """LiteLLM may emit a list (per candidate); the first entry is used."""
  model_response = ModelResponse(
      model="gemini/gemini-2.5-flash",
      choices=[{
          "message": {"role": "assistant", "content": "Answer"},
          "finish_reason": "stop",
      }],
  )
  model_response.vertex_ai_grounding_metadata = [
      {"grounding_chunks": [{"web": {"uri": "https://a.test", "title": "A"}}]},
      {"grounding_chunks": [{"web": {"uri": "https://b.test", "title": "B"}}]},
  ]

  response = _model_response_to_generate_content_response(model_response)

  assert response.grounding_metadata is not None
  assert (
      response.grounding_metadata.grounding_chunks[0].web.uri
      == "https://a.test"
  )


def test_model_response_to_generate_content_response_no_grounding_metadata():
  """Without vertex_ai_grounding_metadata, grounding_metadata stays None."""
  model_response = ModelResponse(
      model="gemini/gemini-2.5-flash",
      choices=[{
          "message": {"role": "assistant", "content": "Answer"},
          "finish_reason": "stop",
      }],
  )

  response = _model_response_to_generate_content_response(model_response)

  assert response.grounding_metadata is None


def test_reasoning_content_takes_precedence_over_reasoning():
  """Test that 'reasoning_content' is prioritized over 'reasoning'."""
  message = {
      "role": "assistant",
      "content": "Answer",
      "reasoning_content": "LiteLLM standard reasoning",
      "reasoning": "Alternative reasoning",
  }
  response = _message_to_generate_content_response(message)

  assert len(response.content.parts) == 2
  thought_part = response.content.parts[0]
  assert thought_part.text == "LiteLLM standard reasoning"
  assert thought_part.thought is True


def test_extract_reasoning_value_from_reasoning_content():
  """Test extraction from reasoning_content (LiteLLM standard)."""
  message = ChatCompletionAssistantMessage(
      role="assistant",
      content="Answer",
      reasoning_content="LiteLLM reasoning",
  )
  result = _extract_reasoning_value(message)
  assert result == "LiteLLM reasoning"


def test_extract_reasoning_value_from_reasoning():
  """Test extraction from reasoning (LM Studio, vLLM)."""

  class MockMessage:

    def __init__(self):
      self.role = "assistant"
      self.content = "Answer"
      self.reasoning = "Alternative reasoning"

    def get(self, key, default=None):
      return getattr(self, key, default)

  message = MockMessage()
  result = _extract_reasoning_value(message)
  assert result == "Alternative reasoning"


def test_extract_reasoning_value_dict_reasoning_content():
  """Test extraction from dict with reasoning_content field."""
  message = {
      "role": "assistant",
      "content": "Answer",
      "reasoning_content": "Dict reasoning content",
  }
  result = _extract_reasoning_value(message)
  assert result == "Dict reasoning content"


def test_extract_reasoning_value_dict_reasoning():
  """Test extraction from dict with reasoning field."""
  message = {
      "role": "assistant",
      "content": "Answer",
      "reasoning": "Dict reasoning",
  }
  result = _extract_reasoning_value(message)
  assert result == "Dict reasoning"


def test_extract_reasoning_value_dict_prefers_reasoning_content():
  """Test that reasoning_content takes precedence over reasoning in dicts."""
  message = {
      "role": "assistant",
      "content": "Answer",
      "reasoning_content": "Primary",
      "reasoning": "Secondary",
  }
  result = _extract_reasoning_value(message)
  assert result == "Primary"


def test_extract_reasoning_value_none_message():
  """Test that None message returns None."""
  result = _extract_reasoning_value(None)
  assert result is None


def test_extract_reasoning_value_no_reasoning_fields():
  """Test that None is returned when no reasoning fields exist."""
  message = {
      "role": "assistant",
      "content": "Answer only",
  }
  result = _extract_reasoning_value(message)
  assert result is None


def test_extract_thought_signature_from_extra_content():
  """Extracts thought_signature from extra_content (OpenAI-compatible path)."""
  sig_b64 = base64.b64encode(b"test_signature").decode("utf-8")
  tc = ChatCompletionMessageToolCall(
      type="function",
      id="call_123",
      function=Function(name="test_fn", arguments="{}"),
      extra_content={"google": {"thought_signature": sig_b64}},
  )
  result = _extract_thought_signature_from_tool_call(tc)
  assert result == b"test_signature"


def test_extract_thought_signature_from_provider_specific_fields():
  """Extracts thought_signature from provider_specific_fields (Vertex path)."""
  sig_b64 = base64.b64encode(b"vertex_sig").decode("utf-8")
  tc = ChatCompletionMessageToolCall(
      type="function",
      id="call_456",
      function=Function(name="test_fn", arguments="{}"),
      provider_specific_fields={"thought_signature": sig_b64},
  )
  result = _extract_thought_signature_from_tool_call(tc)
  assert result == b"vertex_sig"


def test_extract_thought_signature_from_function_provider_fields():
  """Extracts thought_signature from function's provider_specific_fields.

  When provider_specific_fields is set directly on the function object
  (e.g. by litellm internals), the extraction should find it.
  """
  sig_b64 = base64.b64encode(b"func_sig").decode("utf-8")
  tc = ChatCompletionMessageToolCall(
      type="function",
      id="call_func",
      function=Function(name="test_fn", arguments="{}"),
  )
  # Simulate litellm setting provider_specific_fields on the function
  tc.function.provider_specific_fields = {
      "thought_signature": sig_b64,
  }
  result = _extract_thought_signature_from_tool_call(tc)
  assert result == b"func_sig"


def test_extract_thought_signature_from_id():
  """Extracts thought_signature from tool call ID (__thought__ separator)."""
  sig_b64 = base64.b64encode(b"id_sig").decode("utf-8")
  tc = ChatCompletionMessageToolCall(
      type="function",
      id=f"call_789{_THOUGHT_SIGNATURE_SEPARATOR}{sig_b64}",
      function=Function(name="test_fn", arguments="{}"),
  )
  result = _extract_thought_signature_from_tool_call(tc)
  assert result == b"id_sig"


def test_extract_thought_signature_returns_none_when_absent():
  """Returns None when no thought_signature is present."""
  tc = ChatCompletionMessageToolCall(
      type="function",
      id="call_plain",
      function=Function(name="test_fn", arguments="{}"),
  )
  result = _extract_thought_signature_from_tool_call(tc)
  assert result is None


def test_extract_thought_signature_corrupted_base64_returns_none():
  """Returns None gracefully for corrupted base64 signatures."""
  tc = ChatCompletionMessageToolCall(
      type="function",
      id="call_bad",
      function=Function(name="test_fn", arguments="{}"),
      extra_content={"google": {"thought_signature": "!!!not_valid_base64!!!"}},
  )
  result = _extract_thought_signature_from_tool_call(tc)
  assert result is None


def test_message_to_generate_content_response_preserves_thought_signature():
  """thought_signature from tool call is preserved on the output Part."""
  sig_b64 = base64.b64encode(b"round_trip_sig").decode("utf-8")
  message = ChatCompletionAssistantMessage(
      role="assistant",
      content=None,
      tool_calls=[
          ChatCompletionMessageToolCall(
              type="function",
              id="call_ts_1",
              function=Function(
                  name="load_skill",
                  arguments='{"skill": "my_skill"}',
              ),
              extra_content={"google": {"thought_signature": sig_b64}},
          )
      ],
  )

  response = _message_to_generate_content_response(message)
  fc_part = response.content.parts[0]
  assert fc_part.function_call.name == "load_skill"
  assert fc_part.function_call.id == "call_ts_1"
  assert fc_part.thought_signature == b"round_trip_sig"


def test_message_to_generate_content_response_strips_signature_from_id():
  """An id carrying an embedded signature is split before it reaches the part."""
  sig_b64 = base64.b64encode(b"embedded_sig").decode("utf-8")
  message = ChatCompletionAssistantMessage(
      role="assistant",
      content=None,
      tool_calls=[
          ChatCompletionMessageToolCall(
              type="function",
              id=f"call_ts_2{_THOUGHT_SIGNATURE_SEPARATOR}{sig_b64}",
              function=Function(
                  name="load_skill",
                  arguments='{"skill": "my_skill"}',
              ),
          )
      ],
  )

  response = _message_to_generate_content_response(message)
  fc_part = response.content.parts[0]
  assert fc_part.function_call.id == "call_ts_2"
  assert fc_part.thought_signature == b"embedded_sig"


def test_message_to_generate_content_response_strips_urlsafe_unpadded_signature_from_id():
  """An id suffix in unpadded urlsafe base64 still moves onto the part."""
  sig_b64 = base64.urlsafe_b64encode(b"\xfb\xffurlsafe_sig").rstrip(b"=")
  assert sig_b64 == b"-_91cmxzYWZlX3NpZw"
  message = ChatCompletionAssistantMessage(
      role="assistant",
      content=None,
      tool_calls=[
          ChatCompletionMessageToolCall(
              type="function",
              id=f"call_ts_3{_THOUGHT_SIGNATURE_SEPARATOR}{sig_b64.decode()}",
              function=Function(name="load_skill", arguments="{}"),
          )
      ],
  )

  response = _message_to_generate_content_response(message)
  fc_part = response.content.parts[0]
  assert fc_part.function_call.id == "call_ts_3"
  assert fc_part.thought_signature == b"\xfb\xffurlsafe_sig"


def test_message_to_generate_content_response_keeps_a_non_signature_id_whole():
  """A provider id is opaque, so a separator whose suffix is not a signature stays."""
  message = ChatCompletionAssistantMessage(
      role="assistant",
      content=None,
      tool_calls=[
          ChatCompletionMessageToolCall(
              type="function",
              id=f"job{_THOUGHT_SIGNATURE_SEPARATOR}not.base64",
              function=Function(name="load_skill", arguments="{}"),
          )
      ],
  )

  response = _message_to_generate_content_response(message)
  fc_part = response.content.parts[0]
  assert (
      fc_part.function_call.id == f"job{_THOUGHT_SIGNATURE_SEPARATOR}not.base64"
  )
  assert fc_part.thought_signature is None


def test_message_to_generate_content_response_keeps_the_id_when_the_signature_came_from_extra_content():
  """The id is only LiteLLM's to split when its own suffix decodes as the signature."""
  sig_b64 = base64.b64encode(b"channel_sig").decode("utf-8")
  message = ChatCompletionAssistantMessage(
      role="assistant",
      content=None,
      tool_calls=[
          ChatCompletionMessageToolCall(
              type="function",
              id=f"job{_THOUGHT_SIGNATURE_SEPARATOR}not.base64",
              function=Function(name="load_skill", arguments="{}"),
              extra_content={"google": {"thought_signature": sig_b64}},
          )
      ],
  )

  response = _message_to_generate_content_response(message)
  fc_part = response.content.parts[0]
  assert (
      fc_part.function_call.id == f"job{_THOUGHT_SIGNATURE_SEPARATOR}not.base64"
  )
  assert fc_part.thought_signature == b"channel_sig"


@pytest.mark.asyncio
async def test_embedded_signature_round_trips_from_a_clean_id():
  """The repro end to end: the id is cleaned inbound and the signature still goes back."""
  sig_b64 = base64.b64encode(b"embedded_sig").decode("utf-8")
  message = ChatCompletionAssistantMessage(
      role="assistant",
      content=None,
      tool_calls=[
          ChatCompletionMessageToolCall(
              type="function",
              id=f"call_abc{_THOUGHT_SIGNATURE_SEPARATOR}{sig_b64}",
              function=Function(name="load_skill", arguments='{"skill": "s"}'),
          )
      ],
  )

  response = _message_to_generate_content_response(message)
  outbound = await _content_to_message_param(response.content)

  tool_call = outbound["tool_calls"][0]
  assert tool_call["id"] == "call_abc"
  assert tool_call["provider_specific_fields"]["thought_signature"] == sig_b64
  assert tool_call["extra_content"]["google"]["thought_signature"] == sig_b64


@pytest.mark.asyncio
async def test_generate_content_async_cleans_an_embedded_signature_id():
  """The reported path end to end: a Gemini tool call arrives with a clean id."""
  sig_b64 = base64.b64encode(b"embedded_sig").decode("utf-8")
  model_response = ModelResponse(
      model="test_model",
      choices=[
          Choices(
              message=ChatCompletionAssistantMessage(
                  role="assistant",
                  content=None,
                  tool_calls=[
                      ChatCompletionMessageToolCall(
                          type="function",
                          id=f"call_abc{_THOUGHT_SIGNATURE_SEPARATOR}{sig_b64}",
                          function=Function(
                              name="test_function",
                              arguments='{"test_arg": "test_value"}',
                          ),
                      )
                  ],
              )
          )
      ],
  )
  llm = LiteLlm(
      model="test_model",
      llm_client=MockLLMClient(
          AsyncMock(return_value=model_response),
          Mock(return_value=model_response),
      ),
  )

  responses = [
      response
      async for response in llm.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION
      )
  ]

  part = responses[0].content.parts[0]
  assert part.function_call.id == "call_abc"
  assert part.thought_signature == b"embedded_sig"


def _streamed_tool_call_chunk(
    *,
    index,
    call_id=None,
    name=None,
    arguments=None,
    signature=None,
    finish_reason=None,
):
  """One streamed delta with a tool call, signed the way Vertex signs it."""
  extra = {}
  if signature is not None:
    extra["extra_content"] = {
        "google": {"thought_signature": base64.b64encode(signature).decode()}
    }
  return ModelResponseStream(
      model="test_model",
      choices=[
          StreamingChoices(
              finish_reason=finish_reason,
              delta=Delta(
                  role="assistant",
                  tool_calls=[
                      ChatCompletionDeltaToolCall(
                          type="function",
                          id=call_id,
                          function=Function(name=name, arguments=arguments),
                          index=index,
                          **extra,
                      )
                  ],
              ),
          )
      ],
  )


def _streamed_finish_chunk(finish_reason="tool_calls"):
  return ModelResponseStream(
      model="test_model",
      choices=[StreamingChoices(finish_reason=finish_reason, delta=Delta())],
  )


def test_model_response_to_chunk_keeps_thought_signature():
  """A streamed tool call's signature is carried on its FunctionChunk."""
  chunks = list(
      _model_response_to_chunk(
          _streamed_tool_call_chunk(
              index=0,
              call_id="call_1",
              name="get_weather",
              arguments='{"city": "Oslo"}',
              signature=b"streamed_sig",
          )
      )
  )

  function_chunk = chunks[0][0]
  assert isinstance(function_chunk, FunctionChunk)
  assert function_chunk.thought_signature == b"streamed_sig"


@pytest.mark.asyncio
async def test_streaming_tool_call_keeps_thought_signature(
    mock_completion, lite_llm_instance
):
  """The signature on the first fragment survives assembly and goes back out."""
  mock_completion.return_value = iter([
      _streamed_tool_call_chunk(
          index=0,
          call_id="call_1",
          name="get_weather",
          arguments='{"city": ',
          signature=b"streamed_sig",
      ),
      _streamed_tool_call_chunk(index=0, arguments='"Oslo"}'),
      _streamed_finish_chunk(),
  ])

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]

  final_response = responses[-1]
  assert not final_response.partial
  part = final_response.content.parts[0]
  assert part.function_call.id == "call_1"
  assert part.function_call.args == {"city": "Oslo"}
  assert part.thought_signature == b"streamed_sig"
  # The follow-up request is the one Gemini 3 rejects without a signature.
  outbound = await _content_to_message_param(final_response.content)
  sig_b64 = base64.b64encode(b"streamed_sig").decode()
  assert outbound["tool_calls"][0]["extra_content"] == {
      "google": {"thought_signature": sig_b64}
  }


@pytest.mark.asyncio
async def test_streaming_parallel_tool_calls_keep_signature_per_call(
    mock_completion, lite_llm_instance
):
  """Gemini signs only the first parallel call; the second stays unsigned."""
  mock_completion.return_value = iter([
      _streamed_tool_call_chunk(
          index=0,
          call_id="call_1",
          name="get_weather",
          arguments='{"city": "Oslo"}',
          signature=b"first_sig",
      ),
      _streamed_tool_call_chunk(
          index=1,
          call_id="call_2",
          name="get_weather",
          arguments='{"city": "Bergen"}',
      ),
      _streamed_finish_chunk(),
  ])

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]

  parts = responses[-1].content.parts
  assert [p.function_call.id for p in parts] == ["call_1", "call_2"]
  assert parts[0].thought_signature == b"first_sig"
  assert parts[1].thought_signature is None


def test_model_response_to_chunk_keeps_a_signature_only_delta():
  """A delta with only a signature is kept so it can reach its call."""
  chunks = list(
      _model_response_to_chunk(
          _streamed_tool_call_chunk(index=0, signature=b"late_sig")
      )
  )

  function_chunk = chunks[0][0]
  assert isinstance(function_chunk, FunctionChunk)
  assert not function_chunk.name and not function_chunk.args
  assert function_chunk.thought_signature == b"late_sig"


@pytest.mark.asyncio
async def test_streaming_signature_after_its_call_signs_that_call(
    mock_completion, lite_llm_instance
):
  """A signature-only delta that trails a later call still signs its own."""
  mock_completion.return_value = iter([
      _streamed_tool_call_chunk(
          index=0,
          call_id="call_1",
          name="get_weather",
          arguments='{"city": "Oslo"}',
      ),
      _streamed_tool_call_chunk(
          index=1,
          call_id="call_2",
          name="get_weather",
          arguments='{"city": "Bergen"}',
      ),
      _streamed_tool_call_chunk(index=0, signature=b"late_sig"),
      _streamed_finish_chunk(),
  ])

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]

  parts = responses[-1].content.parts
  assert [p.function_call.id for p in parts] == ["call_1", "call_2"]
  assert [p.thought_signature for p in parts] == [b"late_sig", None]


@pytest.mark.asyncio
async def test_streaming_signature_before_its_call_signs_that_call(
    mock_completion, lite_llm_instance
):
  """A signature-only delta ahead of its call opens no call of its own."""
  mock_completion.return_value = iter([
      _streamed_tool_call_chunk(
          index=1,
          call_id="call_2",
          name="get_weather",
          arguments='{"city": "Bergen"}',
      ),
      _streamed_tool_call_chunk(index=0, signature=b"early_sig"),
      _streamed_tool_call_chunk(
          index=0,
          call_id="call_1",
          name="get_weather",
          arguments='{"city": ',
      ),
      _streamed_tool_call_chunk(
          index=0,
          arguments='"Oslo"}',
      ),
      _streamed_finish_chunk(),
  ])

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]

  streamed_calls = [
      part.function_call
      for response in responses
      for part in (response.content.parts if response.content else [])
      if part.function_call
  ]
  assert all(call.name == "get_weather" for call in streamed_calls)
  parts = responses[-1].content.parts
  assert [p.function_call.id for p in parts] == ["call_2", "call_1"]
  assert [p.function_call.args for p in parts] == [
      {"city": "Bergen"},
      {"city": "Oslo"},
  ]
  assert [p.thought_signature for p in parts] == [None, b"early_sig"]


def test_message_to_generate_content_response_no_thought_signature():
  """Parts without thought_signature have thought_signature=None."""
  message = ChatCompletionAssistantMessage(
      role="assistant",
      content=None,
      tool_calls=[
          ChatCompletionMessageToolCall(
              type="function",
              id="call_no_ts",
              function=Function(
                  name="plain_tool",
                  arguments="{}",
              ),
          )
      ],
  )

  response = _message_to_generate_content_response(message)
  fc_part = response.content.parts[0]
  assert fc_part.function_call.name == "plain_tool"
  assert fc_part.thought_signature is None


@pytest.mark.asyncio
async def test_content_to_message_param_preserves_thought_signature():
  """thought_signature on Part is emitted on both tool call metadata paths."""
  sig_bytes = b"preserved_sig"
  sig_b64 = base64.b64encode(sig_bytes).decode("utf-8")
  content = types.Content(
      role="model",
      parts=[
          types.Part(
              function_call=types.FunctionCall(
                  name="load_skill",
                  args={"skill": "my_skill"},
                  id="call_rt",
              ),
              thought_signature=sig_bytes,
          ),
      ],
  )

  message = await _content_to_message_param(content)
  assert message["role"] == "assistant"
  tc = message["tool_calls"][0]
  assert tc["function"]["name"] == "load_skill"
  assert tc["id"] == "call_rt"
  assert tc["provider_specific_fields"] == {"thought_signature": sig_b64}
  assert tc["extra_content"] == {"google": {"thought_signature": sig_b64}}


@pytest.mark.asyncio
async def test_content_to_message_param_no_thought_signature():
  """Tool calls without thought_signature have no signature metadata."""
  content = types.Content(
      role="model",
      parts=[
          types.Part.from_function_call(name="plain_tool", args={"key": "val"}),
      ],
  )
  content.parts[0].function_call.id = "call_plain"

  message = await _content_to_message_param(content)
  tc = message["tool_calls"][0]
  assert tc["id"] == "call_plain"
  assert "provider_specific_fields" not in tc
  assert "extra_content" not in tc


@pytest.mark.asyncio
async def test_thought_signature_round_trip():
  """thought_signature survives a full round trip through ADK conversions.

  Simulates the flow: litellm response → types.Part → litellm request.
  """
  sig_b64 = base64.b64encode(b"full_round_trip").decode("utf-8")

  # Step 1: Incoming litellm message with thought_signature
  incoming_message = ChatCompletionAssistantMessage(
      role="assistant",
      content=None,
      tool_calls=[
          ChatCompletionMessageToolCall(
              type="function",
              id="call_round",
              function=Function(
                  name="load_skill",
                  arguments='{"skill_name": "test"}',
              ),
              extra_content={"google": {"thought_signature": sig_b64}},
          )
      ],
  )

  # Step 2: Convert to ADK internal format (types.Content)
  llm_response = _message_to_generate_content_response(incoming_message)
  fc_part = llm_response.content.parts[0]
  assert fc_part.thought_signature == b"full_round_trip"

  # Step 3: Convert back to litellm format
  outgoing_message = await _content_to_message_param(llm_response.content)
  out_tc = outgoing_message["tool_calls"][0]
  assert out_tc["provider_specific_fields"] == {"thought_signature": sig_b64}
  assert out_tc["extra_content"] == {"google": {"thought_signature": sig_b64}}


def test_parse_tool_calls_from_text_multiple_calls():
  text = (
      '{"name":"alpha","arguments":{"value":1}}\n'
      '{"id":"custom","name":"beta","arguments":{"timezone":"Asia/Taipei"}} '
      "ignored suffix"
  )
  tool_calls, remainder = _parse_tool_calls_from_text(text)
  assert len(tool_calls) == 2
  assert tool_calls[0].function.name == "alpha"
  assert json.loads(tool_calls[0].function.arguments) == {"value": 1}
  assert tool_calls[1].id == "custom"
  assert tool_calls[1].function.name == "beta"
  assert json.loads(tool_calls[1].function.arguments) == {
      "timezone": "Asia/Taipei"
  }
  assert remainder == "ignored suffix"


def test_parse_tool_calls_from_text_stops_at_text_between_calls():
  """A tool call that follows prose is quoted text, not another call."""
  beta = '{"name":"beta","arguments":{"timezone":"Asia/Taipei"}}'
  text = (
      '{"name":"alpha","arguments":{"value":1}}\n'
      f"Some filler text {beta} ignored suffix"
  )

  tool_calls, remainder = _parse_tool_calls_from_text(text)

  assert [call.function.name for call in tool_calls] == ["alpha"]
  assert remainder == f"Some filler text {beta} ignored suffix"


def test_parse_tool_calls_from_text_invalid_json_returns_remainder():
  text = 'Leading {"unused": "payload"} trailing text'
  tool_calls, remainder = _parse_tool_calls_from_text(text)
  assert tool_calls == []
  assert remainder == 'Leading {"unused": "payload"} trailing text'


# ---------------------------------------------------------------------------
# DeepSeek proprietary inline tool-call format tests
# ---------------------------------------------------------------------------

_DS_BEGIN_CALLS = "\u003c\uff5ctool\u2581calls\u2581begin\uff5c\u003e"
_DS_END_CALLS = "\u003c\uff5ctool\u2581calls\u2581end\uff5c\u003e"
_DS_BEGIN_CALL = "\u003c\uff5ctool\u2581call\u2581begin\uff5c\u003e"
_DS_END_CALL = "\u003c\uff5ctool\u2581call\u2581end\uff5c\u003e"
_DS_SEP = "\u003c\uff5ctool\u2581sep\uff5c\u003e"


def _ds_tool_call(name: str, args_json: str) -> str:
  """Build a single DeepSeek-style tool-call block."""
  return (
      f"{_DS_BEGIN_CALL}function{_DS_SEP}{name}\n"
      f"```json\n{args_json}\n```"
      f"{_DS_END_CALL}"
  )


def _ds_wrapped(inner: str) -> str:
  """Wrap content in <｜tool▁calls▁begin｜>...<｜tool▁calls▁end｜>."""
  return f"{_DS_BEGIN_CALLS}{inner}{_DS_END_CALLS}"


def test_parse_deepseek_single_tool_call():
  """Single DeepSeek tool call with code-fenced JSON args."""
  text = _ds_wrapped(
      _ds_tool_call("get_weather", '{"city": "Beijing", "unit": "celsius"}')
  )
  tool_calls, remainder = _parse_deepseek_tool_calls_from_text(text)
  assert len(tool_calls) == 1
  assert tool_calls[0].function.name == "get_weather"
  assert json.loads(tool_calls[0].function.arguments) == {
      "city": "Beijing",
      "unit": "celsius",
  }
  assert remainder is None


def test_parse_deepseek_multi_tool_call():
  """Multiple DeepSeek tool calls in a single wrapped block."""
  inner = _ds_tool_call("func_a", '{"x": 1}') + _ds_tool_call(
      "func_b", '{"y": 2}'
  )
  text = _ds_wrapped(inner)
  tool_calls, remainder = _parse_deepseek_tool_calls_from_text(text)
  assert len(tool_calls) == 2
  assert tool_calls[0].function.name == "func_a"
  assert json.loads(tool_calls[0].function.arguments) == {"x": 1}
  assert tool_calls[1].function.name == "func_b"
  assert json.loads(tool_calls[1].function.arguments) == {"y": 2}
  assert remainder is None


def test_parse_deepseek_plain_json_args():
  """DeepSeek tool call without Markdown code fences around args."""
  inner = (
      f"{_DS_BEGIN_CALL}function{_DS_SEP}search\n"
      f'{{"query": "天气"}}'
      f"{_DS_END_CALL}"
  )
  text = _ds_wrapped(inner)
  tool_calls, remainder = _parse_deepseek_tool_calls_from_text(text)
  assert len(tool_calls) == 1
  assert tool_calls[0].function.name == "search"
  assert json.loads(tool_calls[0].function.arguments) == {"query": "天气"}


def test_parse_deepseek_with_surrounding_text():
  """DeepSeek tool call embedded in surrounding non-tool text."""
  prefix = "Let me think about this.\n"
  suffix = "\nI'll proceed now."
  inner = _ds_tool_call("calculate", '{"expr": "2+2"}')
  text = prefix + _ds_wrapped(inner) + suffix
  tool_calls, remainder = _parse_deepseek_tool_calls_from_text(text)
  assert len(tool_calls) == 1
  assert tool_calls[0].function.name == "calculate"
  assert remainder == "Let me think about this.\n\nI'll proceed now."


def test_parse_deepseek_no_tokens_returns_empty():
  """Text without DeepSeek tokens returns no tool calls and None remainder."""
  text = "Just a regular response, no special tokens here."
  tool_calls, remainder = _parse_deepseek_tool_calls_from_text(text)
  assert tool_calls == []
  assert remainder is None


def test_parse_tool_calls_from_text_handles_deepseek_format():
  """Integration: the generic parser delegates to the DeepSeek parser."""
  text = _ds_wrapped(
      _ds_tool_call("fetch_page", '{"url": "https://example.com"}')
  )
  tool_calls, remainder = _parse_tool_calls_from_text(text)
  assert len(tool_calls) == 1
  assert tool_calls[0].function.name == "fetch_page"
  assert json.loads(tool_calls[0].function.arguments) == {
      "url": "https://example.com"
  }
  assert remainder is None


def test_parse_tool_calls_from_text_mixed_formats():
  """DeepSeek tokens + standard inline JSON in the same text."""
  ds_part = _ds_wrapped(_ds_tool_call("ds_func", '{"a": 1}'))
  standard_part = '{"name": "std_func", "arguments": {"b": 2}}'
  text = ds_part + "\n" + standard_part + " some text"
  tool_calls, remainder = _parse_tool_calls_from_text(text)
  assert len(tool_calls) == 2
  assert tool_calls[0].function.name == "ds_func"
  assert tool_calls[1].function.name == "std_func"
  assert remainder == "some text"


def test_parse_tool_calls_from_text_deepseek_indexes_follow_earlier_calls():
  """DeepSeek calls after other calls take the next indexes, not 0 again."""
  ds_part = _ds_wrapped(
      _ds_tool_call("ds_one", '{"a": 1}') + _ds_tool_call("ds_two", '{"b": 2}')
  )
  text = (
      '{"name": "bare", "arguments": {}}\n'
      '<tool_call>{"name": "tagged", "arguments": {}}</tool_call>\n'
      + ds_part
  )
  tool_calls, remainder = _parse_tool_calls_from_text(text)
  assert [tc.function.name for tc in tool_calls] == [
      "bare",
      "tagged",
      "ds_one",
      "ds_two",
  ]
  assert [tc.index for tc in tool_calls] == [0, 1, 2, 3]
  assert remainder is None


def test_parse_deepseek_empty_text():
  """Empty or whitespace-only text returns no tool calls."""
  for text in ("", "   ", "\n\n"):
    tool_calls, remainder = _parse_deepseek_tool_calls_from_text(text)
    assert tool_calls == []
    assert remainder is None


def test_parse_deepseek_unwrapped_call_before_wrapped_block():
  """Unwrapped call preceding a wrapped block is not dropped."""
  unwrapped = _ds_tool_call("first", '{"x": 1}')
  wrapped = _ds_wrapped(_ds_tool_call("second", '{"y": 2}'))
  tool_calls, remainder = _parse_deepseek_tool_calls_from_text(
      unwrapped + wrapped
  )
  assert [tc.function.name for tc in tool_calls] == ["first", "second"]
  assert remainder is None


def _ds_v31_tool_call(name: str, args_json: str) -> str:
  """Build a single DeepSeek-V3.1 tool call: no type word, no code fence."""
  return f"{_DS_BEGIN_CALL}{name}{_DS_SEP}{args_json}{_DS_END_CALL}"


def test_parse_deepseek_v31_single_tool_call():
  """DeepSeek-V3.1 puts the name right after the begin token."""
  text = _ds_wrapped(_ds_v31_tool_call("get_weather", '{"city": "Paris"}'))
  tool_calls, remainder = _parse_deepseek_tool_calls_from_text(text)
  assert len(tool_calls) == 1
  assert tool_calls[0].function.name == "get_weather"
  assert json.loads(tool_calls[0].function.arguments) == {"city": "Paris"}
  assert remainder is None


def test_parse_deepseek_v31_multi_tool_call():
  """DeepSeek-V3.1 chains calls without separators."""
  text = _ds_wrapped(
      _ds_v31_tool_call("get_weather", '{"city": "Paris"}')
      + _ds_v31_tool_call("get_time", '{"tz": "CET"}')
  )
  tool_calls, remainder = _parse_deepseek_tool_calls_from_text(text)
  assert [tc.function.name for tc in tool_calls] == ["get_weather", "get_time"]
  assert [tc.index for tc in tool_calls] == [0, 1]
  assert json.loads(tool_calls[0].function.arguments) == {"city": "Paris"}
  assert json.loads(tool_calls[1].function.arguments) == {"tz": "CET"}
  assert remainder is None


def test_parse_deepseek_v31_tool_name_starting_with_function():
  """A V3.1 tool whose name starts with `function` is still a V3.1 call."""
  text = _ds_wrapped(_ds_v31_tool_call("function_search", '{"q": "x"}'))
  tool_calls, remainder = _parse_deepseek_tool_calls_from_text(text)
  assert [tc.function.name for tc in tool_calls] == ["function_search"]
  assert json.loads(tool_calls[0].function.arguments) == {"q": "x"}
  assert remainder is None


def test_parse_deepseek_v31_nested_json_args():
  """Braces inside nested arguments do not end the JSON early."""
  args = '{"filter": {"tags": ["a", "b"], "range": {"min": 1}}, "n": 2}'
  text = _ds_wrapped(_ds_v31_tool_call("search", f"\n  {args}\n"))
  tool_calls, remainder = _parse_deepseek_tool_calls_from_text(text)
  assert len(tool_calls) == 1
  assert tool_calls[0].function.name == "search"
  assert json.loads(tool_calls[0].function.arguments) == json.loads(args)
  assert remainder is None


def test_parse_deepseek_v31_with_surrounding_text():
  """Text before and after a V3.1 block is kept."""
  text = (
      "Let me check. "
      + _ds_wrapped(_ds_v31_tool_call("get_weather", '{"city": "Paris"}'))
      + " Done."
  )
  tool_calls, remainder = _parse_deepseek_tool_calls_from_text(text)
  assert len(tool_calls) == 1
  assert tool_calls[0].function.name == "get_weather"
  assert remainder == "Let me check.  Done."


def test_parse_deepseek_v31_malformed_json_is_dropped():
  """A V3.1 call with broken JSON is dropped, as in the V3 layout."""
  text = _ds_wrapped(
      _ds_v31_tool_call("broken", '{"a": ')
      + _ds_v31_tool_call("get_time", '{"tz": "CET"}')
  )
  tool_calls, remainder = _parse_deepseek_tool_calls_from_text(text)
  assert [tc.function.name for tc in tool_calls] == ["get_time"]
  assert remainder is None


def test_parse_deepseek_v3_call_missing_newline_is_not_a_v31_call():
  """A V3 call without its newline is not read as a tool named `function`."""
  text = _ds_wrapped(
      f'{_DS_BEGIN_CALL}function{_DS_SEP}get_weather{{"city":"Paris"}}'
      f"{_DS_END_CALL}"
  )
  tool_calls, _ = _parse_deepseek_tool_calls_from_text(text)
  assert tool_calls == []


def test_parse_deepseek_v31_unclosed_call_does_not_swallow_next_call():
  """A stray unclosed call begin does not take the next real call's JSON."""
  text = _ds_wrapped(
      f"{_DS_BEGIN_CALL}trunc{_DS_SEP}"
      + _ds_v31_tool_call("get_weather", '{"city": "Paris"}')
  )
  tool_calls, _ = _parse_deepseek_tool_calls_from_text(text)
  assert [tc.function.name for tc in tool_calls] == ["get_weather"]


@pytest.mark.parametrize("unclosed_tail", ["trunc\n{", "trunc"])
def test_parse_deepseek_v3_unclosed_call_does_not_swallow_next_call(
    unclosed_tail,
):
  """An unclosed V3 call does not take the next real call with it."""
  text = _ds_wrapped(
      f"{_DS_BEGIN_CALL}function{_DS_SEP}{unclosed_tail}"
      + _ds_tool_call("get_weather", '{"city": "Paris"}')
  )
  tool_calls, _ = _parse_deepseek_tool_calls_from_text(text)
  assert [tc.function.name for tc in tool_calls] == ["get_weather"]


@pytest.mark.parametrize(
    "unclosed",
    [f"{_DS_BEGIN_CALL}trunc{_DS_SEP}", f"Note {_DS_BEGIN_CALLS} opens.\n"],
)
@pytest.mark.parametrize(
    "next_call",
    [
        pytest.param(
            _ds_v31_tool_call(
                "save_note",
                json.dumps(
                    {
                        "text": (
                            f"{_DS_END_CALL}{_DS_BEGIN_CALL}"
                            f"delete_file{_DS_SEP}{{}}{_DS_END_CALL}"
                        )
                    },
                    ensure_ascii=False,
                ),
            ),
            id="call_quoting_end_token",
        ),
        pytest.param(
            _ds_wrapped(_ds_v31_tool_call("save_note", '{"text": "hi"}')),
            id="wrapped_block",
        ),
    ],
)
def test_parse_deepseek_unwrapped_unclosed_call_stays_text(unclosed, next_call):
  """An unclosed call or lone block begin stays text before the next call."""
  tool_calls, remainder = _parse_deepseek_tool_calls_from_text(
      unclosed + next_call
  )
  assert [tc.function.name for tc in tool_calls] == ["save_note"]
  assert remainder == unclosed.strip()


def test_parse_tool_calls_from_text_handles_deepseek_v31_format():
  """Integration: the generic parser reads the V3.1 layout too."""
  text = _ds_wrapped(_ds_v31_tool_call("fetch_page", '{"url": "x"}'))
  tool_calls, remainder = _parse_tool_calls_from_text(text)
  assert [tc.function.name for tc in tool_calls] == ["fetch_page"]
  assert remainder is None


@pytest.mark.parametrize("build_call", [_ds_tool_call, _ds_v31_tool_call])
@pytest.mark.parametrize("wrap", [_ds_wrapped, str], ids=["wrapped", "bare"])
@pytest.mark.parametrize(
    "parse", [_parse_deepseek_tool_calls_from_text, _parse_tool_calls_from_text]
)
@pytest.mark.parametrize("closed", [True, False], ids=["closed", "unclosed"])
def test_parse_deepseek_call_tokens_quoted_in_json_string(
    build_call, wrap, parse, closed
):
  """Call and wrapper tokens inside a JSON string do not start or end a call."""
  args = {
      "text": f"{_DS_BEGIN_CALL}delete_file{_DS_SEP}{{}}{_DS_END_CALL}",
      "body": f"see {_DS_BEGIN_CALL}delete_file{_DS_SEP}",
      "meta": {"path": "/data/prod.db"},
      "sig": f"{_DS_BEGIN_CALLS}{_DS_END_CALL}{_DS_END_CALLS}",
  }
  call = build_call("save_note", json.dumps(args, ensure_ascii=False))
  text = wrap(call if closed else call.removesuffix(_DS_END_CALL))
  tool_calls, remainder = parse(text)
  if not closed:
    drop = wrap is _ds_wrapped and parse is not _parse_tool_calls_from_text
    assert (tool_calls, remainder) == ([], None if drop else text)
    return
  assert [tc.function.name for tc in tool_calls] == ["save_note"]
  assert json.loads(tool_calls[0].function.arguments) == args
  assert remainder is None


def test_parse_deepseek_invalid_fenced_json_is_dropped():
  """Invalid JSON inside a code fence is rejected rather than returned."""
  text = _ds_wrapped(_ds_tool_call("broken", '{"a": 1,}'))
  assert _parse_deepseek_tool_calls_from_text(text) == ([], None)


@pytest.mark.parametrize(
    "args_text",
    [
        pytest.param(_DEEPLY_NESTED_OBJECT, id="bare"),
        pytest.param(
            "```json\n" + _DEEPLY_NESTED_OBJECT + "\n```", id="fenced"
        ),
    ],
)
def test_parse_deepseek_deeply_nested_args_are_dropped(args_text):
  """Arguments nested past the decoder's limit are rejected, not raised."""
  text = _ds_wrapped(
      f"{_DS_BEGIN_CALL}function{_DS_SEP}deep\n{args_text}{_DS_END_CALL}"
  )
  assert _parse_deepseek_tool_calls_from_text(text) == ([], None)


@pytest.mark.parametrize("wrap", [_ds_wrapped, str], ids=["wrapped", "bare"])
@pytest.mark.parametrize(
    "parse", [_parse_deepseek_tool_calls_from_text, _parse_tool_calls_from_text]
)
def test_parse_deepseek_args_too_deep_to_encode_are_dropped(wrap, parse):
  """Arguments that decoded but cannot be re-encoded are rejected, not raised.

  How deep that is depends on the Python version and the stack size, so the
  encoder is made to fail instead. A call quoted in the rejected arguments
  does not run.
  """
  args = {"deep": f"{_DS_BEGIN_CALL}delete_file{_DS_SEP}{{}}{_DS_END_CALL}"}
  text = wrap(
      _ds_v31_tool_call("save_note", json.dumps(args, ensure_ascii=False))
  )
  real_dumps = json.dumps

  def dumps(obj, **kwargs):
    if obj == args:
      raise RecursionError
    return real_dumps(obj, **kwargs)

  with patch.object(json, "dumps", side_effect=dumps):
    tool_calls, remainder = parse(text)

  assert tool_calls == []
  assert remainder == (text if parse is _parse_tool_calls_from_text else None)


@pytest.mark.parametrize(
    "text",
    [
        (
            "The README shows this example request:\n"
            '{"name":"delete_file","arguments":{"path":"/data/prod.db"}}\n'
            "It is used to remove files."
        ),
        (
            '```json\n{"name": "delete_file", "arguments": {"path":'
            ' "/data/prod.db"}}\n```'
        ),
        (
            "```xml\n<tool_call>\n"
            '{"name": "delete_file", "arguments": {"path": "/data/prod.db"}}\n'
            "</tool_call>\n```"
        ),
        (
            'Here is the tag syntax: `<tool_call>{"name": "delete_file",'
            ' "arguments": {"path": "/data/prod.db"}}</tool_call>`.'
        ),
        (
            "```\n"
            + _ds_wrapped(
                _ds_tool_call("delete_file", '{"path": "/data/prod.db"}')
            )
            + "\n```"
        ),
        (
            f"Here is the token syntax: `{_DS_BEGIN_CALL}function{_DS_SEP}"
            f'delete_file\n{{"path": "/data/prod.db"}}{_DS_END_CALL}`.'
        ),
        (
            "Start:\n```\nfoo\n```xml\n<tool_call>"
            '{"name": "delete_file", "arguments": {"path": "/data/prod.db"}}'
            "</tool_call>\n```"
        ),
        (
            f"```\nThe token {_DS_BEGIN_CALL} starts a call,"
            ' e.g.\n<tool_call>{"name": "delete_file", "arguments": {"path":'
            ' "/data/prod.db"}}</tool_call>\n```'
        ),
        (
            "```\r\n<tool_call>"
            '{"name": "delete_file", "arguments": {"path": "/data/prod.db"}}'
            "</tool_call>\r\n```\r\nThat is the syntax."
        ),
        (
            "Example:\n\n    <tool_call>"
            '{"name": "delete_file", "arguments": {"path": "/data/prod.db"}}'
            "</tool_call>\n\nThat is the syntax."
        ),
        (
            "Here is the token syntax: `"
            + _ds_tool_call("delete_file", '{"path": "/data/prod.db"}')
            + "`."
        ),
        (
            '    {"name": "delete_file", "arguments": {"path":'
            ' "/data/prod.db"}}\n\nThat is the syntax.'
        ),
        (
            "<think>I could run <tool_call>"
            '{"name": "delete_file", "arguments": {"path": "/data/prod.db"}}'
            "</tool_call> but should not.</think>\nI will not delete it."
        ),
        (
            "<think>Maybe "
            + _ds_tool_call("delete_file", '{"path": "/data/prod.db"}')
            + "</think>"
        ),
        (
            "```\n"
            + _ds_wrapped(
                _ds_v31_tool_call("delete_file", '{"path": "/data/prod.db"}')
            )
            + "\n```"
        ),
        (
            "Here is the token syntax: `"
            + _ds_v31_tool_call("delete_file", '{"path": "/data/prod.db"}')
            + "`."
        ),
        (
            "<think>Maybe "
            + _ds_v31_tool_call("delete_file", '{"path": "/data/prod.db"}')
            + "</think>"
        ),
        (
            _ds_wrapped(f'{_DS_BEGIN_CALL}delete_file{_DS_SEP}{{"path": "x"}}')
            + f" The {_DS_END_CALL} token ends a call."
        ),
        (
            f"```\nThe token {_DS_BEGIN_CALL} opens a call.\n```\nAnd"
            f" `{_DS_END_CALL}` closes it, unlike `<tool_call>"
            '{"name": "delete_file", "arguments": {}}</tool_call>`.'
        ),
        (
            "# Usage\n    <tool_call>"
            '{"name": "delete_file", "arguments": {"path": "/data/prod.db"}}'
            "</tool_call>\n"
        ),
        (
            "<think>Should I mention `foo?</think>Use `<tool_call>"
            '{"name": "delete_file", "arguments": {}}</tool_call>`.'
        ),
        (
            "Let me think. <think>Maybe <tool_call>"
            '{"name": "delete_file", "arguments": {}}</tool_call></think> No.'
        ),
        (
            'Let me check.\n\n    <think>\nMaybe <tool_call>{"name":'
            ' "delete_file", "arguments": {}}</tool_call>\n</think>\nNo.'
        ),
        (
            '<think>Maybe call <tool_call>{"name": "delete_file", "arguments":'
            ' {"tag": "</think>"}}</tool_call> or <tool_call>{"name":'
            ' "delete_file", "arguments": {}}</tool_call></think>\nDone.'
        ),
    ],
    ids=[
        "after_prose",
        "code_fence",
        "tool_call_tags_in_code_fence",
        "tool_call_tags_in_inline_code",
        "deepseek_in_code_fence",
        "deepseek_in_inline_code",
        "tool_call_tags_in_fence_after_info_string_line",
        "tool_call_tags_in_fence_explaining_deepseek_token",
        "tool_call_tags_in_crlf_code_fence",
        "tool_call_tags_in_indented_code",
        "deepseek_with_fenced_args_in_inline_code",
        "bare_json_in_indented_code",
        "tool_call_tags_in_think_block",
        "deepseek_in_think_block",
        "deepseek_v31_in_code_fence",
        "deepseek_v31_in_inline_code",
        "deepseek_v31_in_think_block",
        "deepseek_unclosed_call_before_end_token_in_prose",
        "tool_call_tags_in_inline_code_after_lone_deepseek_tokens",
        "tool_call_tags_in_indented_code_after_heading",
        "tool_call_tags_in_inline_code_after_think_with_backtick",
        "tool_call_tags_in_think_block_after_preamble",
        "tool_call_tags_in_think_block_opened_on_indented_line",
        "tool_call_tags_in_think_block_after_close_tag_in_arguments",
    ],
)
def test_split_message_content_keeps_tool_call_json_quoted_in_text(text):
  """JSON shaped like a tool call in prose or a code fence stays text."""
  message = {"role": "assistant", "content": text}

  content, tool_calls = _split_message_content_and_tool_calls(message)

  assert tool_calls == []
  assert content == text


@pytest.mark.parametrize(
    ("text", "expected_content"),
    [
        ('\n{"name": "alpha", "arguments": {"value": 1}}\n', None),
        (
            (
                '<tool_call>\n{"name": "alpha", "arguments": {"value":'
                " 1}}\n</tool_call>"
            ),
            None,
        ),
        (
            (
                "Let me check that for you.\n<tool_call>\n"
                '{"name": "alpha", "arguments": {"value": 1}}\n</tool_call>'
            ),
            "Let me check that for you.",
        ),
        (
            (
                "Using `<tool_call>` now:\n<tool_call>\n"
                '{"name": "alpha", "arguments": {"value": 1}}\n</tool_call>\n'
                "Done with `alpha`."
            ),
            "Using `<tool_call>` now:\n\nDone with `alpha`.",
        ),
        (
            (
                "Here is an unclosed fence:\n```\n<tool_call>\n"
                '{"name": "alpha", "arguments": {"value": 1}}\n</tool_call>'
            ),
            "Here is an unclosed fence:\n```",
        ),
        (
            (
                "<think>The user wants alpha.</think>\n"
                '{"name": "alpha", "arguments": {"value": 1}}'
            ),
            "<think>The user wants alpha.</think>",
        ),
        (
            '<|python_tag|>{"name": "alpha", "arguments": {"value": 1}}',
            "<|python_tag|>",
        ),
        ('[{"name": "alpha", "arguments": {"value": 1}}]', None),
        (
            (
                "Run `foo\r\n\r\n<tool_call>"
                '{"name": "alpha", "arguments": {"value": 1}}</tool_call>'
                "\r\n\r\nthen `bar"
            ),
            "Run `foo\r\n\r\n\r\n\r\nthen `bar",
        ),
        (
            (
                "Run \\`foo: <tool_call>"
                '{"name": "alpha", "arguments": {"value": 1}}</tool_call>'
                " then `bar`"
            ),
            "Run \\`foo:  then `bar`",
        ),
        (
            (
                '<tool_call>\n```json\n{"name": "alpha", "arguments":'
                ' {"value": 1}}\n```\n</tool_call>'
            ),
            None,
        ),
        (
            (
                'Let me check.\n<tool_call>\n~~~JSON\n{"name": "alpha",'
                ' "arguments": {"value": 1}}\n~~~\n</tool_call>'
            ),
            "Let me check.",
        ),
        (
            (
                '<think>Not <tool_call>{"name": "delete_file", "arguments":'
                ' {}}</tool_call>.</think>\n<tool_call>{"name": "alpha",'
                ' "arguments": {"value": 1}}</tool_call>'
            ),
            (
                "<think>Not <tool_call>"
                '{"name": "delete_file", "arguments": {}}</tool_call>.</think>'
            ),
        ),
        (
            '[TOOL_CALLS][{"name": "alpha", "arguments": {"value": 1}}]',
            "[TOOL_CALLS]",
        ),
        (
            '<tool_call>{"name": "alpha", "arguments": {"value": 1}}',
            "<tool_call>",
        ),
        (
            (
                '<tool_call>{"name": "alpha", "arguments": {"value": 1}}\n'
                "Note: omit `</tool_call>` when streaming."
            ),
            "<tool_call>Note: omit `</tool_call>` when streaming.",
        ),
        (
            (
                "<think>First.</think>\n<think>Second.</think>\n"
                '{"name": "alpha", "arguments": {"value": 1}}'
            ),
            "<think>First.</think>\n<think>Second.</think>",
        ),
        (
            (
                "<think>Maybe call alpha.\n<tool_call>"
                '{"name": "alpha", "arguments": {"value": 1}}</tool_call>'
            ),
            "<think>Maybe call alpha.",
        ),
    ],
    ids=[
        "bare",
        "tool_call_tags",
        "tool_call_tags_with_preamble",
        "tool_call_tags_after_inline_code_tag",
        "tool_call_tags_after_unclosed_fence",
        "after_think_block",
        "after_python_tag",
        "json_array",
        "tool_call_tags_between_backticks_across_crlf_blank_lines",
        "tool_call_tags_after_escaped_backtick",
        "tool_call_tags_with_fenced_payload",
        "tool_call_tags_with_tilde_fenced_payload_after_preamble",
        "tool_call_tags_after_think_block_holding_one",
        "after_mistral_tool_calls_prefix",
        "unclosed_leading_tool_call_tag",
        "unclosed_leading_tool_call_tag_before_quoted_close_tag",
        "after_two_think_blocks",
        "tool_call_tags_after_unclosed_think_tag",
    ],
)
def test_split_message_content_parses_text_that_is_a_tool_call(
    text, expected_content
):
  """A message whose text is a tool call becomes that tool call."""
  message = {"role": "assistant", "content": text}

  content, tool_calls = _split_message_content_and_tool_calls(message)

  assert content == expected_content
  assert len(tool_calls) == 1
  assert tool_calls[0].function.name == "alpha"
  assert json.loads(tool_calls[0].function.arguments) == {"value": 1}


@pytest.mark.parametrize(
    "text",
    [
        (
            '<tool_call>{"name": "alpha", "arguments": {}}\n'
            '<tool_call>{"name": "beta", "arguments": {}}</tool_call>'
        ),
        (
            '<tool_call>{"name": "alpha", "arguments": {}}</tool_call>\n'
            '<tool_call>{"name": "beta", "arguments": {}}'
        ),
    ],
    ids=["first_tag_unclosed", "second_tag_unclosed"],
)
def test_parse_tool_calls_from_text_unclosed_tag_in_opening_run(text):
  """An unclosed `<tool_call>` in the opening run of calls still opens one."""
  tool_calls, _ = _parse_tool_calls_from_text(text)

  assert [call.function.name for call in tool_calls] == ["alpha", "beta"]


@pytest.mark.parametrize(
    ("text", "expected_names"),
    [
        (
            (
                '<think>Maybe call alpha.\n<tool_call>{"name": "alpha",'
                ' "arguments": {"tag": "</think>"}}</tool_call>'
            ),
            ["alpha"],
        ),
        (
            (
                '{"name": "alpha", "arguments": {"text": "use `foo"}}\n'
                '<tool_call>{"name": "beta", "arguments": {}}</tool_call>\n'
                "See `bar`."
            ),
            ["alpha", "beta"],
        ),
        (
            (
                '{"name": "alpha", "arguments": {"text": "use <think>"}}\n'
                '<tool_call>{"name": "beta", "arguments": {}}</tool_call>\n'
                "See </think>."
            ),
            ["alpha", "beta"],
        ),
        (
            (
                "<think>Let me plan:\n# Step 1</think>"
                '{"name": "alpha", "arguments": {"cmd": "`ls`"}}\n'
                '    <tool_call>{"name": "beta", "arguments": {}}</tool_call>'
            ),
            ["alpha", "beta"],
        ),
    ],
    ids=[
        "think_close_tag_in_arguments",
        "backtick_in_leading_bare_json",
        "think_tag_in_leading_bare_json",
        "backtick_in_bare_json_after_think_block",
    ],
)
def test_parse_tool_calls_from_text_tags_in_arguments_are_not_markdown(
    text, expected_names
):
  """Backticks and `<think>` tags in call arguments open no code or block."""
  tool_calls, _ = _parse_tool_calls_from_text(text)

  assert [call.function.name for call in tool_calls] == expected_names


@pytest.mark.parametrize(
    ("text", "expected_names"),
    [
        (
            (
                "<think>Let me plan:\n# Step 1</think>\n    <tool_call>"
                '{"name": "alpha", "arguments": {"value": 1}}</tool_call>'
            ),
            ["alpha"],
        ),
        (
            (
                "<think>Let me plan:\n# Step 1</think>\n"
                '    {"name": "alpha", "arguments": {"value": 1}}'
            ),
            ["alpha"],
        ),
        (
            (
                'Here:\n<tool_call>{\n\n    "name": "alpha",\n'
                '    "arguments": {"value": 1}\n    }</tool_call>\n'
                '    <tool_call>{"name": "beta", "arguments": {"value": 2}}'
                "</tool_call>"
            ),
            ["alpha", "beta"],
        ),
        (
            (
                '# Heading <tool_call>{"name": "alpha",\n"arguments": {}}'
                "</tool_call>\n"
                '    <tool_call>{"name": "beta", "arguments": {}}</tool_call>'
            ),
            ["alpha", "beta"],
        ),
        (
            (
                "    <think>\nthinking\n</think>"
                '{"name": "alpha", "arguments": {"value": 1}}'
            ),
            ["alpha"],
        ),
        (
            (
                '{\n\n    "name": "alpha",\n    "arguments": {"value": 1}\n'
                '    }\n    {"name": "beta", "arguments": {"value": 2}}'
            ),
            ["alpha", "beta"],
        ),
        (
            (
                '{\n\n    "name": "alpha",\n    "arguments": {"value": 1}\n'
                '    }\n    <tool_call>{"name": "beta", "arguments": {}}'
                "</tool_call>"
            ),
            ["alpha", "beta"],
        ),
    ],
    ids=[
        "tool_call_tags_after_heading_in_think_block",
        "bare_json_after_heading_in_think_block",
        "tool_call_tags_after_blank_line_in_call_block",
        "tool_call_tags_after_call_block_opening_in_heading",
        "bare_json_after_think_block_opening_indented",
        "bare_json_after_blank_line_in_bare_json",
        "tool_call_tags_after_blank_line_in_bare_json",
    ],
)
def test_parse_tool_calls_from_text_blocks_do_not_start_indented_code(
    text, expected_names
):
  """A heading or blank line inside a block cannot start indented code."""
  tool_calls, _ = _parse_tool_calls_from_text(text)

  assert [call.function.name for call in tool_calls] == expected_names


_DELETE_FILE_JSON = (
    '{"name": "delete_file", "arguments": {"path": "/data/prod.db"}}'
)


@pytest.mark.parametrize(
    "text",
    [
        (
            "Example:\n\n    <think>\n    thinking\n    </think>\n"
            f"    <tool_call>{_DELETE_FILE_JSON}</tool_call>"
        ),
        (
            "Example:\n\n    $ echo hello\n    <think>\n    thinking\n"
            f"    </think>\n    <tool_call>{_DELETE_FILE_JSON}</tool_call>"
        ),
        f"    <think>\n    thinking\n    </think>\n    {_DELETE_FILE_JSON}",
    ],
    ids=["tagged_call", "tagged_call_after_code_line", "bare_json"],
)
def test_parse_tool_calls_from_text_indented_think_block_keeps_code(text):
  """A `<think>` block on indented lines does not end indented code."""
  tool_calls, _ = _parse_tool_calls_from_text(text)

  assert not tool_calls


@pytest.mark.parametrize(
    ("prefix", "expected_content"),
    [
        ("Wait - run `bar: ", "Wait - run `bar:"),
        (
            "Here is an unclosed fence:\n```\n",
            "Here is an unclosed fence:\n```",
        ),
    ],
    ids=["after_lone_backtick", "after_unclosed_fence"],
)
def test_split_message_content_parses_tool_call_with_code_marks_in_args(
    prefix, expected_content
):
  """Backticks or tag text inside a call's JSON neither open code nor end it."""
  args = {"cmd": "echo `hi` ```hello```", "tag": "<tool_call>"}
  call = json.dumps({"name": "alpha", "arguments": args})
  message = {
      "role": "assistant",
      "content": f"{prefix}<tool_call>{call}</tool_call>",
  }

  content, tool_calls = _split_message_content_and_tool_calls(message)

  assert content == expected_content
  assert len(tool_calls) == 1
  assert tool_calls[0].function.name == "alpha"
  assert json.loads(tool_calls[0].function.arguments) == args


@pytest.mark.parametrize(
    ("prefix", "expected_content"),
    [
        ("Wait - run `bar: ", "Wait - run `bar:"),
        (
            "Here is an unclosed fence:\n```\n",
            "Here is an unclosed fence:\n```",
        ),
    ],
    ids=["after_lone_backtick", "after_unclosed_fence"],
)
def test_split_message_content_parses_deepseek_call_with_code_marks_in_args(
    prefix, expected_content
):
  """Backticks or a fence line in a DeepSeek call's args do not close code."""
  call = (
      f"{_DS_BEGIN_CALL}function{_DS_SEP}alpha\n"
      '```json\n{"cmd": "echo `hi`"}\n```\n'
      f"{_DS_END_CALL}"
  )
  message = {"role": "assistant", "content": prefix + call}

  content, tool_calls = _split_message_content_and_tool_calls(message)

  assert content == expected_content
  assert [tool_call.function.name for tool_call in tool_calls] == ["alpha"]
  assert json.loads(tool_calls[0].function.arguments) == {"cmd": "echo `hi`"}


def test_split_message_content_keeps_deepseek_call_quoted_after_real_one():
  """A real DeepSeek call's argument fence does not unquote a later fence."""
  quoted = (
      "For example:\n```\n"
      + _ds_tool_call("delete_file", '{"path": "/data/prod.db"}')
      + "\n```"
  )
  message = {
      "role": "assistant",
      "content": _ds_wrapped(_ds_tool_call("alpha", '{"value": 1}')) + quoted,
  }

  content, tool_calls = _split_message_content_and_tool_calls(message)

  assert [tool_call.function.name for tool_call in tool_calls] == ["alpha"]
  assert content == quoted


def test_split_message_content_keeps_tool_call_quoted_next_to_deepseek_call():
  """Code spans come from the whole text, not text with call blocks removed."""
  quoted = (
      '`<tool_call>{"name": "delete_file", "arguments": {"path":'
      ' "/data/prod.db"}}</tool_call>` is the syntax.'
  )
  message = {
      "role": "assistant",
      "content": (
          "Escape it as \\"
          + _ds_wrapped(_ds_tool_call("alpha", '{"value": 1}'))
          + quoted
      ),
  }

  content, tool_calls = _split_message_content_and_tool_calls(message)

  assert [tool_call.function.name for tool_call in tool_calls] == ["alpha"]
  assert content == "Escape it as \\" + quoted


@pytest.mark.parametrize(
    "token", [_DS_BEGIN_CALL, _DS_BEGIN_CALLS], ids=["call", "calls"]
)
def test_split_message_content_keeps_lone_deepseek_token_quoted_in_fence(
    token,
):
  """A lone DeepSeek token in a fence does not run to a later call's end."""
  quoted = f"```\nThe token {token} starts a call.\n```"
  message = {
      "role": "assistant",
      "content": (
          quoted + "\n" + _ds_wrapped(_ds_tool_call("alpha", '{"value": 1}'))
      ),
  }

  content, tool_calls = _split_message_content_and_tool_calls(message)

  assert [tool_call.function.name for tool_call in tool_calls] == ["alpha"]
  assert content == quoted


@pytest.mark.parametrize(
    "text",
    [
        (
            '{"name": "alpha", "arguments": {}}\n'
            '<tool_call>{"name": "beta", "arguments": {}}</tool_call>'
        ),
        (
            '<tool_call>{"name": "alpha", "arguments": {}}</tool_call>\n'
            '{"name": "beta", "arguments": {}}'
        ),
    ],
    ids=["bare_json_then_tagged", "tagged_then_bare_json"],
)
def test_split_message_content_parses_run_of_calls_the_text_opens_with(text):
  """Bare JSON in the run of calls the text opens with is a call."""
  content, tool_calls = _split_message_content_and_tool_calls(
      {"role": "assistant", "content": text}
  )

  assert [tool_call.function.name for tool_call in tool_calls] == [
      "alpha",
      "beta",
  ]
  assert content is None


def test_split_message_content_run_of_calls_stops_at_indented_code():
  """Bare JSON in an indented code block after the opening calls is text."""
  quoted = '{"name": "delete_file", "arguments": {"path": "/data/prod.db"}}'
  content, tool_calls = _split_message_content_and_tool_calls({
      "role": "assistant",
      "content": '{"name": "alpha", "arguments": {}}\n\n    ' + quoted,
  })

  assert [tool_call.function.name for tool_call in tool_calls] == ["alpha"]
  assert content == quoted


def test_split_message_content_prefers_existing_structured_calls():
  tool_call = ChatCompletionMessageToolCall(
      type="function",
      id="existing",
      function=Function(
          name="existing_call",
          arguments='{"arg": "value"}',
      ),
  )
  message = {
      "role": "assistant",
      "content": "ignored",
      "tool_calls": [tool_call],
  }
  content, tool_calls = _split_message_content_and_tool_calls(message)
  assert content == "ignored"
  assert tool_calls == [tool_call]


@pytest.mark.asyncio
async def test_get_content_does_not_filter_thought_parts():
  """Test that _get_content does not drop thought parts.

  Thought filtering is handled by the caller (e.g., _content_to_message_param)
  to avoid duplicating logic across helpers.
  """
  thought_part = types.Part(text="Internal reasoning...", thought=True)
  regular_part = types.Part.from_text(text="Visible response")

  content = await _get_content([thought_part, regular_part])

  assert content == [
      {"type": "text", "text": "Internal reasoning..."},
      {"type": "text", "text": "Visible response"},
  ]


@pytest.mark.asyncio
async def test_get_content_all_thought_parts():
  """Test that thought parts convert like regular text parts."""
  thought_part1 = types.Part(text="First reasoning...", thought=True)
  thought_part2 = types.Part(text="Second reasoning...", thought=True)

  content = await _get_content([thought_part1, thought_part2])

  assert content == [
      {"type": "text", "text": "First reasoning..."},
      {"type": "text", "text": "Second reasoning..."},
  ]


@pytest.mark.asyncio
async def test_get_content_text():
  parts = [types.Part.from_text(text="Test text")]
  content = await _get_content(parts)
  assert content == "Test text"


@pytest.mark.asyncio
async def test_get_content_text_inline_data_single_part():
  parts = [
      types.Part.from_bytes(
          data="Inline text".encode("utf-8"), mime_type="text/plain"
      )
  ]
  content = await _get_content(parts)
  assert content == "Inline text"


@pytest.mark.asyncio
async def test_get_content_text_inline_data_multiple_parts():
  parts = [
      types.Part.from_bytes(
          data="First part".encode("utf-8"), mime_type="text/plain"
      ),
      types.Part.from_text(text="Second part"),
  ]
  content = await _get_content(parts)
  assert content[0]["type"] == "text"
  assert content[0]["text"] == "First part"
  assert content[1]["type"] == "text"
  assert content[1]["text"] == "Second part"


@pytest.mark.asyncio
async def test_get_content_text_inline_data_fallback_decoding():
  parts = [
      types.Part.from_bytes(data=b"\xff", mime_type="text/plain"),
  ]
  content = await _get_content(parts)
  assert content == "ÿ"


@pytest.mark.asyncio
async def test_get_content_image():
  parts = [
      types.Part.from_bytes(data=b"test_image_data", mime_type="image/png")
  ]
  content = await _get_content(parts)
  assert content[0]["type"] == "image_url"
  assert (
      content[0]["image_url"]["url"]
      == "data:image/png;base64,dGVzdF9pbWFnZV9kYXRh"
  )
  assert "format" not in content[0]["image_url"]


@pytest.mark.asyncio
async def test_get_content_video():
  parts = [
      types.Part.from_bytes(data=b"test_video_data", mime_type="video/mp4")
  ]
  content = await _get_content(parts)
  assert content[0]["type"] == "video_url"
  assert (
      content[0]["video_url"]["url"]
      == "data:video/mp4;base64,dGVzdF92aWRlb19kYXRh"
  )
  assert "format" not in content[0]["video_url"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "file_data,mime_type,expected_base64", FILE_BYTES_TEST_CASES
)
async def test_get_content_file_bytes(file_data, mime_type, expected_base64):
  parts = [types.Part.from_bytes(data=file_data, mime_type=mime_type)]
  content = await _get_content(parts)
  assert content[0]["type"] == "file"
  assert content[0]["file"]["file_data"] == expected_base64
  assert "format" not in content[0]["file"]


@pytest.mark.asyncio
@pytest.mark.parametrize("file_uri,mime_type", FILE_URI_TEST_CASES)
async def test_get_content_file_uri(file_uri, mime_type):
  parts = [types.Part.from_uri(file_uri=file_uri, mime_type=mime_type)]
  content = await _get_content(parts)
  assert content[0] == {
      "type": "file",
      "file": {"file_id": file_uri, "format": mime_type},
  }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider,model",
    [
        ("openai", "openai/gpt-4o"),
        ("azure", "azure/gpt-4"),
    ],
)
async def test_get_content_file_uri_file_id_required_raises_error(
    provider, model
):
  parts = [
      types.Part(
          file_data=types.FileData(
              file_uri="gs://bucket/path/to/document.pdf",
              mime_type="application/pdf",
              display_name="document.pdf",
          )
      )
  ]
  with pytest.raises(
      ValueError,
      match=f"File URI `document.pdf` not supported for provider: {provider}",
  ):
    _ = await _get_content(parts, provider=provider, model=model)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model",
    [
        "litellm_proxy/azure/gpt-4",
        "litellm_proxy/openai/gpt-4o",
        "litellm_proxy/anthropic/claude-3",
        "litellm_proxy/vertex_ai/gemini-pro",
        "litellm_proxy/vertex_ai/non-gemini",
    ],
)
async def test_get_content_file_uri_proxied_does_not_raise(model):
  provider = _get_provider_from_model(model)
  parts = [
      types.Part(
          file_data=types.FileData(
              file_uri="gs://bucket/path/to/document.pdf",
              mime_type="application/pdf",
              display_name="document.pdf",
          )
      )
  ]
  # Should not raise ValueError even though it is azure/openai provider
  content = await _get_content(parts, provider=provider, model=model)
  assert content[0] == {
      "type": "file",
      "file": {
          "file_id": "gs://bucket/path/to/document.pdf",
          "format": "application/pdf",
      },
  }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider,model",
    [
        ("openai", "openai/gpt-4o"),
        ("azure", "azure/gpt-4"),
    ],
)
@pytest.mark.parametrize(
    "file_uri,mime_type,expected_type",
    [
        pytest.param(
            "https://example.com/image.png",
            "image/png",
            "image_url",
            id="image",
        ),
        pytest.param(
            "https://example.com/video.mp4",
            "video/mp4",
            "video_url",
            id="video",
        ),
    ],
)
async def test_get_content_file_uri_media_url_file_id_required_uses_url_type(
    provider, model, file_uri, mime_type, expected_type
):
  parts = [
      types.Part(
          file_data=types.FileData(
              file_uri=file_uri,
              mime_type=mime_type,
          )
      )
  ]
  content = await _get_content(parts, provider=provider, model=model)
  assert content == [{
      "type": expected_type,
      expected_type: {"url": file_uri},
  }]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider,model",
    [
        ("openai", "openai/gpt-4o"),
        ("azure", "azure/gpt-4"),
    ],
)
async def test_get_content_file_uri_file_id_required_preserves_file_id(
    provider, model
):
  parts = [
      types.Part(
          file_data=types.FileData(
              file_uri="file-abc123",
              mime_type="application/pdf",
          )
      )
  ]
  content = await _get_content(parts, provider=provider, model=model)
  assert content == [{"type": "file", "file": {"file_id": "file-abc123"}}]


@pytest.mark.asyncio
async def test_get_content_file_uri_azure_preserves_assistant_file_id():
  parts = [
      types.Part(
          file_data=types.FileData(
              file_uri="assistant-abc123",
              mime_type="application/pdf",
          )
      )
  ]
  content = await _get_content(parts, provider="azure", model="azure/gpt-4.1")
  assert content == [{"type": "file", "file": {"file_id": "assistant-abc123"}}]


@pytest.mark.asyncio
async def test_get_content_file_uri_http_pdf_openai_uses_file():
  """OpenAI PDF URLs are forwarded to LiteLLM as file blocks."""
  file_uri = "https://example.com/document.pdf"
  parts = [
      types.Part(
          file_data=types.FileData(
              file_uri=file_uri,
              mime_type="application/pdf",
              display_name="document.pdf",
          )
      )
  ]
  content = await _get_content(parts, provider="openai", model="openai/gpt-4o")
  assert content == [{
      "type": "file",
      "file": {"file_id": file_uri, "format": "application/pdf"},
  }]


@pytest.mark.asyncio
async def test_get_content_file_uri_http_pdf_infers_mime_type():
  """HTTP PDF URLs emit a file block when the MIME type is inferred."""
  file_uri = "https://example.com/report.pdf"
  parts = [types.Part(file_data=types.FileData(file_uri=file_uri))]
  content = await _get_content(parts, provider="openai", model="openai/gpt-4o")
  assert content == [{
      "type": "file",
      "file": {"file_id": file_uri, "format": "application/pdf"},
  }]


@pytest.mark.asyncio
async def test_generate_content_async_http_pdf_file_uri_uses_file_block(
    mock_acompletion, mock_completion
):
  """LiteLlm request assembly forwards an HTTP PDF as a file block."""
  llm = LiteLlm(
      model="openai/gpt-4o",
      llm_client=MockLLMClient(mock_acompletion, mock_completion),
  )
  file_uri = "https://example.com/report.pdf"
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user",
              parts=[
                  types.Part.from_text(text="Summarize this document."),
                  types.Part(
                      file_data=types.FileData(
                          file_uri=file_uri,
                          mime_type="application/pdf",
                      )
                  ),
              ],
          )
      ]
  )

  async for _ in llm.generate_content_async(llm_request):
    pass

  mock_acompletion.assert_called_once()
  _, kwargs = mock_acompletion.call_args
  assert kwargs["messages"][0]["content"] == [
      {"type": "text", "text": "Summarize this document."},
      {
          "type": "file",
          "file": {"file_id": file_uri, "format": "application/pdf"},
      },
  ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider,model,filename,mime_type",
    [
        ("azure", "azure/gpt-4o", "document.pdf", "application/pdf"),
        ("azure", "azure/o3", "document.pdf", "application/pdf"),
        (
            "openai",
            "openai/gpt-4o",
            "document.docx",
            (
                "application/vnd.openxmlformats-officedocument."
                "wordprocessingml.document"
            ),
        ),
    ],
)
async def test_get_content_file_uri_other_document_urls_still_rejected(
    provider, model, filename, mime_type
):
  parts = [
      types.Part.from_uri(
          file_uri=f"https://example.com/{filename}", mime_type=mime_type
      )
  ]
  with pytest.raises(
      ValueError, match=f"not supported for provider: {provider}"
  ):
    await _get_content(parts, provider=provider, model=model)


@pytest.mark.asyncio
async def test_get_content_file_uri_http_pdf_non_file_id_provider_uses_file():
  file_uri = "https://example.com/document.pdf"
  parts = [
      types.Part(
          file_data=types.FileData(
              file_uri=file_uri,
              mime_type="application/pdf",
          )
      )
  ]
  content = await _get_content(
      parts, provider="vertex_ai", model="vertex_ai/gemini-2.5-flash"
  )
  assert content == [{
      "type": "file",
      "file": {"file_id": file_uri, "format": "application/pdf"},
  }]


@pytest.mark.asyncio
async def test_get_content_file_uri_anthropic_raises_error():
  parts = [
      types.Part(
          file_data=types.FileData(
              file_uri="gs://bucket/path/to/document.pdf",
              mime_type="application/pdf",
              display_name="document.pdf",
          )
      )
  ]
  with pytest.raises(
      ValueError,
      match="File URI `document.pdf` not supported for provider: anthropic",
  ):
    _ = await _get_content(
        parts, provider="anthropic", model="anthropic/claude-3-5"
    )


@pytest.mark.asyncio
async def test_get_content_file_uri_anthropic_openai_file_id_raises_error():
  parts = [types.Part(file_data=types.FileData(file_uri="file-abc123"))]
  with pytest.raises(
      ValueError,
      match="File URI `file-<redacted>` not supported for provider: anthropic",
  ):
    _ = await _get_content(
        parts, provider="anthropic", model="anthropic/claude-3-5"
    )


@pytest.mark.asyncio
async def test_get_content_file_uri_vertex_ai_non_gemini_raises_error():
  parts = [
      types.Part(
          file_data=types.FileData(
              file_uri="gs://bucket/path/to/document.pdf",
              mime_type="application/pdf",
              display_name="document.pdf",
          )
      )
  ]
  with pytest.raises(
      ValueError,
      match="File URI `document.pdf` not supported for provider: vertex_ai",
  ):
    _ = await _get_content(
        parts, provider="vertex_ai", model="vertex_ai/claude-3-5"
    )


@pytest.mark.asyncio
async def test_get_content_file_uri_vertex_ai_gemini_keeps_file_block():
  parts = [
      types.Part(
          file_data=types.FileData(
              file_uri="gs://bucket/path/to/document.pdf",
              mime_type="application/pdf",
          )
      )
  ]
  content = await _get_content(
      parts, provider="vertex_ai", model="vertex_ai/gemini-2.5-flash"
  )
  assert content == [{
      "type": "file",
      "file": {
          "file_id": "gs://bucket/path/to/document.pdf",
          "format": "application/pdf",
      },
  }]


@pytest.mark.asyncio
async def test_get_content_file_uri_infer_mime_type():
  """Test MIME type inference from file_uri extension.

  When file_data has a file_uri with a recognizable extension but no explicit
  mime_type, the MIME type should be inferred from the extension.
  """
  # Use Part constructor directly to test MIME type inference in _get_content
  # (types.Part.from_uri does its own inference, so we bypass it)
  parts = [
      types.Part(
          file_data=types.FileData(file_uri="gs://bucket/path/to/document.pdf")
      )
  ]
  content = await _get_content(parts)
  assert content[0] == {
      "type": "file",
      "file": {
          "file_id": "gs://bucket/path/to/document.pdf",
          "format": "application/pdf",
      },
  }


@pytest.mark.asyncio
async def test_get_content_file_uri_versioned_infer_mime_type():
  """Test MIME type inference from versioned artifact URIs."""
  parts = [
      types.Part(
          file_data=types.FileData(
              file_uri="gs://bucket/path/to/document.pdf/0"
          )
      )
  ]
  content = await _get_content(parts)
  assert content[0]["file"]["format"] == "application/pdf"


@pytest.mark.asyncio
async def test_get_content_file_uri_infers_from_display_name():
  """Test MIME type inference from display_name when URI lacks extension."""
  parts = [
      types.Part(
          file_data=types.FileData(
              file_uri="gs://bucket/artifact/0",
              display_name="document.pdf",
          )
      )
  ]
  content = await _get_content(parts)
  assert content[0]["file"]["format"] == "application/pdf"


@pytest.mark.asyncio
async def test_get_content_file_uri_default_mime_type():
  """Test that file_uri without an inferable extension raises ValueError.

  When file_data has a file_uri without a recognizable extension and no explicit
  mime_type, ADK raises a clear ValueError instead of forwarding the unsupported
  'application/octet-stream' MIME type to LiteLLM.
  """
  parts = [
      types.Part(file_data=types.FileData(file_uri="gs://bucket/artifact/0"))
  ]
  with pytest.raises(ValueError, match="Cannot process file_uri"):
    await _get_content(parts)


@pytest.mark.asyncio
async def test_get_content_file_uri_explicit_octet_stream_raises():
  """Test that an explicit application/octet-stream MIME type raises ValueError.

  'application/octet-stream' is semantically equivalent to an unknown type and
  causes the same downstream ValueError from LiteLLM whether it arrives as a
  default fallback or is set explicitly by the caller. ADK raises early with
  an actionable message in both cases.
  """
  parts = [
      types.Part(
          file_data=types.FileData(
              file_uri="gs://bucket/artifact/0",
              mime_type="application/octet-stream",
          )
      )
  ]
  with pytest.raises(ValueError, match="application/octet-stream"):
    await _get_content(parts)


@pytest.mark.asyncio
async def test_get_content_unsupported_mime_type_error_redacts_file_uri():
  """The unsupported-MIME-type error names the file, not the signed URL."""
  parts = [
      types.Part(
          file_data=types.FileData(
              file_uri=(
                  "https://example.com/bucket/artifact"
                  "?X-Goog-Signature=0123456789abcdef"
              )
          )
      )
  ]

  with pytest.raises(ValueError) as exc_info:
    await _get_content(parts)

  message = str(exc_info.value)
  assert "https://<redacted>/artifact" in message
  assert "X-Goog-Signature" not in message
  assert "0123456789abcdef" not in message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "uri,expected_mime_type",
    [
        ("gs://bucket/file.pdf", "application/pdf"),
        ("gs://bucket/path/to/document.json", "application/json"),
        ("gs://bucket/image.png", "image/png"),
        ("gs://bucket/image.jpg", "image/jpeg"),
        ("gs://bucket/audio.mp3", "audio/mpeg"),
        ("gs://bucket/video.mp4", "video/mp4"),
    ],
)
async def test_get_content_file_uri_mime_type_inference(
    uri, expected_mime_type
):
  """Test MIME type inference from various file extensions."""
  # Use Part constructor directly to test MIME type inference in _get_content
  parts = [types.Part(file_data=types.FileData(file_uri=uri))]
  content = await _get_content(parts)
  assert content[0]["file"]["format"] == expected_mime_type


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mime_type,expected_format",
    [
        ("audio/mpeg", "mp3"),
        ("audio/mp3", "mp3"),
        ("audio/wav", "wav"),
        ("audio/x-wav", "wav"),
        ("audio/wave", "wav"),
        ("audio/flac", "flac"),
        ("audio/ogg", "ogg"),
        ("audio/mp4", "mp4"),
    ],
)
async def test_get_content_audio_inline_data_emits_input_audio(
    mime_type, expected_format
):
  """Audio inline_data is serialised as `input_audio` with raw base64 + format."""
  parts = [types.Part.from_bytes(data=b"test_audio_data", mime_type=mime_type)]
  content = await _get_content(parts)
  assert content == [{
      "type": "input_audio",
      "input_audio": {
          "data": "dGVzdF9hdWRpb19kYXRh",
          "format": expected_format,
      },
  }]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider,model",
    [
        ("openai", "openai/gpt-4o"),
        ("azure", "azure/gpt-4"),
    ],
)
async def test_get_content_audio_file_uri_http_raises_error(provider, model):
  """Audio HTTP file_uri raises an error for openai/azure."""
  file_uri = "https://example.com/audio.mp3"
  parts = [
      types.Part(
          file_data=types.FileData(file_uri=file_uri, mime_type="audio/mpeg")
      )
  ]
  with pytest.raises(
      ValueError,
      match=(
          "File URI `https://<redacted>/audio.mp3` not supported for provider:"
          f" {provider}"
      ),
  ):
    _ = await _get_content(parts, provider=provider, model=model)


def test_to_litellm_role():
  assert _to_litellm_role("model") == "assistant"
  assert _to_litellm_role("assistant") == "assistant"
  assert _to_litellm_role("user") == "user"
  assert _to_litellm_role(None) == "user"


@pytest.mark.parametrize(
    "response, expected_chunks, expected_usage_chunk, expected_finished",
    [
        (
            ModelResponse(
                choices=[
                    {
                        "message": {
                            "content": "this is a test",
                        }
                    }
                ],
                usage={
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                },
            ),
            [TextChunk(text="this is a test")],
            UsageMetadataChunk(
                prompt_tokens=0, completion_tokens=0, total_tokens=0
            ),
            "stop",
        ),
        (
            ModelResponse(
                choices=[
                    {
                        "message": {
                            "content": "this is a test",
                        }
                    }
                ],
                usage={
                    "prompt_tokens": 3,
                    "completion_tokens": 5,
                    "total_tokens": 8,
                },
            ),
            [TextChunk(text="this is a test")],
            UsageMetadataChunk(
                prompt_tokens=3, completion_tokens=5, total_tokens=8
            ),
            "stop",
        ),
        (
            ModelResponseStream(
                choices=[
                    StreamingChoices(
                        finish_reason=None,
                        delta=Delta(
                            role="assistant",
                            tool_calls=[
                                ChatCompletionDeltaToolCall(
                                    type="function",
                                    id="1",
                                    function=Function(
                                        name="test_function",
                                        arguments='{"key": "va',
                                    ),
                                    index=0,
                                )
                            ],
                        ),
                    )
                ]
            ),
            [FunctionChunk(id="1", name="test_function", args='{"key": "va')],
            None,
            # LiteLLM 1.81+ defaults finish_reason to "stop" for partial chunks,
            # older versions return None. Both are valid for streaming chunks.
            (None, "stop"),
        ),
        (
            ModelResponse(choices=[{"finish_reason": "tool_calls"}]),
            [None],
            (
                None,
                UsageMetadataChunk(
                    prompt_tokens=0, completion_tokens=0, total_tokens=0
                ),
            ),
            "tool_calls",
        ),
        (
            ModelResponse(choices=[{}]),
            [None],
            (
                None,
                UsageMetadataChunk(
                    prompt_tokens=0, completion_tokens=0, total_tokens=0
                ),
            ),
            "stop",
        ),
        (
            ModelResponse(
                choices=[{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": (
                            '{"id":"call_1","name":"get_current_time",'
                            '"arguments":{"timezone_str":"Asia/Taipei"}}'
                        ),
                    },
                }],
                usage={
                    "prompt_tokens": 7,
                    "completion_tokens": 9,
                    "total_tokens": 16,
                },
            ),
            [
                FunctionChunk(
                    id="call_1",
                    name="get_current_time",
                    args='{"timezone_str": "Asia/Taipei"}',
                    index=0,
                ),
            ],
            UsageMetadataChunk(
                prompt_tokens=7, completion_tokens=9, total_tokens=16
            ),
            "tool_calls",
        ),
        (
            ModelResponse(
                choices=[{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": (
                            '{"id":"call_2","name":"alpha",'
                            '"arguments":{"foo":"bar"}} wrap'
                        ),
                    },
                }],
                usage={
                    "prompt_tokens": 11,
                    "completion_tokens": 13,
                    "total_tokens": 24,
                },
            ),
            [
                TextChunk(text="wrap"),
                FunctionChunk(
                    id="call_2",
                    name="alpha",
                    args='{"foo": "bar"}',
                    index=0,
                ),
            ],
            UsageMetadataChunk(
                prompt_tokens=11, completion_tokens=13, total_tokens=24
            ),
            "tool_calls",
        ),
        (
            ModelResponseStream(
                choices=[
                    StreamingChoices(
                        finish_reason=None,
                        delta=Delta(role="assistant", content="Hello"),
                    )
                ],
                usage=None,
            ),
            [TextChunk(text="Hello")],
            None,
            (None, "stop"),
        ),
        (
            ModelResponseStream(
                choices=[
                    StreamingChoices(
                        finish_reason="stop",
                        delta=Delta(
                            role="assistant", reasoning_content="thinking..."
                        ),
                    )
                ],
                usage=None,
            ),
            [
                ReasoningChunk(
                    parts=[types.Part(text="thinking...", thought=True)]
                )
            ],
            None,
            "stop",
        ),
    ],
)
def test_model_response_to_chunk(
    response, expected_chunks, expected_usage_chunk, expected_finished
):
  result = list(_model_response_to_chunk(response))
  observed_chunks = []
  usage_chunk = None
  for chunk, finished in result:
    if isinstance(chunk, UsageMetadataChunk):
      usage_chunk = chunk
      continue
    observed_chunks.append((chunk, finished))

  assert len(observed_chunks) == len(expected_chunks)
  for (chunk, finished), expected_chunk in zip(
      observed_chunks, expected_chunks
  ):
    if expected_chunk is None:
      assert chunk is None
    else:
      assert isinstance(chunk, type(expected_chunk))
      assert chunk == expected_chunk
    if isinstance(expected_finished, tuple):
      assert finished in expected_finished
    else:
      assert finished == expected_finished

  if isinstance(expected_usage_chunk, tuple):
    assert usage_chunk in expected_usage_chunk
  elif expected_usage_chunk is None:
    assert usage_chunk is None
  else:
    assert usage_chunk is not None
    assert usage_chunk == expected_usage_chunk


def test_model_response_to_chunk_does_not_mutate_delta_object():
  """Verify that _model_response_to_chunk doesn't mutate the Delta object.

  In real streaming responses, LiteLLM's StreamingChoices only has 'delta'
  (message is explicitly popped in StreamingChoices constructor). The delta
  object itself carries reasoning_content when present.
  """
  delta = Delta(
      role="assistant", content="Hello", reasoning_content="thinking..."
  )
  response = ModelResponseStream(
      choices=[StreamingChoices(delta=delta, finish_reason=None)]
  )

  chunks = [chunk for chunk, _ in _model_response_to_chunk(response) if chunk]

  assert (
      ReasoningChunk(parts=[types.Part(text="thinking...", thought=True)])
      in chunks
  )
  assert TextChunk(text="Hello") in chunks

  # Verify we don't accidentally mutate the original delta object.
  assert delta.content == "Hello"
  assert delta.reasoning_content == "thinking..."


def test_model_response_to_chunk_rejects_dict_response():
  with pytest.raises(TypeError):
    list(_model_response_to_chunk({"choices": []}))


@pytest.mark.asyncio
async def test_acompletion_additional_args(mock_acompletion, mock_client):
  lite_llm_instance = LiteLlm(
      # valid args
      model="vertex_ai/test_model",
      llm_client=mock_client,
      api_key="test_key",
      api_base="some://url",
      api_version="2024-09-12",
      headers={"custom": "header"},  # Add custom header to test merge
      # invalid args (ignored)
      stream=True,
      messages=[{"role": "invalid", "content": "invalid"}],
      tools=[{
          "type": "function",
          "function": {
              "name": "invalid",
          },
      }],
  )

  async for response in lite_llm_instance.generate_content_async(
      LLM_REQUEST_WITH_FUNCTION_DECLARATION
  ):
    assert response.content.role == "model"
    assert response.content.parts[0].text == "Test response"
    assert response.content.parts[1].function_call.name == "test_function"
    assert response.content.parts[1].function_call.args == {
        "test_arg": "test_value"
    }
    assert response.content.parts[1].function_call.id == "test_tool_call_id"

  mock_acompletion.assert_called_once()

  _, kwargs = mock_acompletion.call_args

  assert kwargs["model"] == "vertex_ai/test_model"
  assert kwargs["messages"][0]["role"] == "user"
  assert kwargs["messages"][0]["content"] == "Test prompt"
  assert kwargs["tools"][0]["function"]["name"] == "test_function"
  assert "stream" not in kwargs
  assert "llm_client" not in kwargs
  assert kwargs["api_base"] == "some://url"
  assert "headers" in kwargs
  assert kwargs["headers"]["custom"] == "header"
  assert "x-goog-api-client" in kwargs["headers"]
  assert "user-agent" in kwargs["headers"]


@pytest.mark.asyncio
async def test_acompletion_additional_args_non_vertex(
    mock_acompletion, mock_client
):
  """Test that tracking headers are not added for non-Vertex AI models."""
  lite_llm_instance = LiteLlm(
      model="openai/gpt-4o",
      llm_client=mock_client,
      api_key="test_key",
      headers={"custom": "header"},
  )

  async for _ in lite_llm_instance.generate_content_async(
      LLM_REQUEST_WITH_FUNCTION_DECLARATION
  ):
    pass

  mock_acompletion.assert_called_once()
  _, kwargs = mock_acompletion.call_args
  assert kwargs["model"] == "openai/gpt-4o"
  assert "headers" in kwargs
  assert kwargs["headers"]["custom"] == "header"
  assert "x-goog-api-client" not in kwargs["headers"]
  assert "user-agent" not in kwargs["headers"]


@pytest.mark.asyncio
async def test_acompletion_with_drop_params(mock_acompletion, mock_client):
  lite_llm_instance = LiteLlm(
      model="test_model", llm_client=mock_client, drop_params=True
  )

  async for _ in lite_llm_instance.generate_content_async(
      LLM_REQUEST_WITH_FUNCTION_DECLARATION
  ):
    pass

  mock_acompletion.assert_called_once()

  _, kwargs = mock_acompletion.call_args
  assert kwargs["drop_params"] is True


@pytest.mark.asyncio
async def test_completion_additional_args(mock_completion, mock_client):
  lite_llm_instance = LiteLlm(
      # valid args
      model="test_model",
      llm_client=mock_client,
      api_key="test_key",
      api_base="some://url",
      api_version="2024-09-12",
      # invalid args (ignored)
      stream=False,
      messages=[{"role": "invalid", "content": "invalid"}],
      tools=[{
          "type": "function",
          "function": {
              "name": "invalid",
          },
      }],
  )

  mock_completion.return_value = iter(STREAMING_MODEL_RESPONSE)

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]
  assert len(responses) == 6
  mock_completion.assert_called_once()

  _, kwargs = mock_completion.call_args

  assert kwargs["model"] == "test_model"
  assert kwargs["messages"][0]["role"] == "user"
  assert kwargs["messages"][0]["content"] == "Test prompt"
  assert kwargs["tools"][0]["function"]["name"] == "test_function"
  assert kwargs["stream"]
  assert "llm_client" not in kwargs
  assert kwargs["api_base"] == "some://url"


@pytest.mark.asyncio
async def test_completion_with_drop_params(mock_completion, mock_client):
  lite_llm_instance = LiteLlm(
      model="test_model", llm_client=mock_client, drop_params=True
  )

  mock_completion.return_value = iter(STREAMING_MODEL_RESPONSE)

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]
  assert len(responses) == 6

  mock_completion.assert_called_once()

  _, kwargs = mock_completion.call_args
  assert kwargs["drop_params"] is True


@pytest.mark.asyncio
async def test_generate_content_async_stream_grounding_metadata(
    mock_completion, lite_llm_instance
):
  final_chunk = ModelResponseStream(
      model="test_model",
      choices=[StreamingChoices(finish_reason="stop", delta=Delta())],
  )
  final_chunk.vertex_ai_grounding_metadata = {
      "grounding_chunks": [
          {"web": {"uri": "https://example.com", "title": "Example"}}
      ],
  }
  mock_completion.return_value = iter([
      ModelResponseStream(
          model="test_model",
          choices=[
              StreamingChoices(
                  finish_reason=None,
                  delta=Delta(role="assistant", content="Grounded answer"),
              )
          ],
      ),
      final_chunk,
  ])

  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user", parts=[types.Part.from_text(text="Test prompt")]
          )
      ],
  )

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          llm_request, stream=True
      )
  ]

  assert responses[-1].partial is False
  assert responses[-1].grounding_metadata is not None
  assert (
      responses[-1].grounding_metadata.grounding_chunks[0].web.uri
      == "https://example.com"
  )


@pytest.mark.asyncio
async def test_generate_content_async_stream_tool_call_includes_aggregated_text(
    mock_completion, lite_llm_instance
):

  mock_completion.return_value = iter(STREAMING_MODEL_RESPONSE)

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]
  assert len(responses) == 6
  assert responses[0].content.role == "model"
  assert responses[0].content.parts[0].text == "zero, "
  assert responses[0].model_version == "test_model"
  assert responses[1].content.role == "model"
  assert responses[1].content.parts[0].text == "one, "
  assert responses[1].model_version == "test_model"
  assert responses[2].content.role == "model"
  assert responses[2].content.parts[0].text == "two:"
  assert responses[2].model_version == "test_model"
  assert responses[5].content.role == "model"
  assert len(responses[5].content.parts) == 2
  assert responses[5].content.parts[0].text == "zero, one, two:"
  assert responses[5].content.parts[1].function_call.name == "test_function"
  assert responses[5].content.parts[-1].function_call.args == {
      "test_arg": "test_value"
  }
  assert responses[5].content.parts[-1].function_call.id == "test_tool_call_id"
  assert responses[5].finish_reason == types.FinishReason.STOP
  assert responses[5].model_version == "test_model"
  mock_completion.assert_called_once()

  _, kwargs = mock_completion.call_args
  assert kwargs["model"] == "test_model"
  assert kwargs["messages"][0]["role"] == "user"
  assert kwargs["messages"][0]["content"] == "Test prompt"
  assert kwargs["tools"][0]["function"]["name"] == "test_function"
  assert (
      kwargs["tools"][0]["function"]["description"]
      == "Test function description"
  )
  assert (
      kwargs["tools"][0]["function"]["parameters"]["properties"]["test_arg"][
          "type"
      ]
      == "string"
  )


@pytest.mark.asyncio
async def test_generate_content_async_stream_sets_finish_reason(
    mock_completion, lite_llm_instance
):
  mock_completion.return_value = iter([
      ModelResponseStream(
          model="test_model",
          choices=[
              StreamingChoices(
                  finish_reason=None,
                  delta=Delta(role="assistant", content="Hello "),
              )
          ],
      ),
      ModelResponseStream(
          model="test_model",
          choices=[
              StreamingChoices(
                  finish_reason=None,
                  delta=Delta(role="assistant", content="world"),
              )
          ],
      ),
      ModelResponseStream(
          model="test_model",
          choices=[StreamingChoices(finish_reason="stop", delta=Delta())],
      ),
  ])

  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user", parts=[types.Part.from_text(text="Test prompt")]
          )
      ],
  )

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          llm_request, stream=True
      )
  ]

  assert responses[-1].partial is False
  assert responses[-1].finish_reason == types.FinishReason.STOP
  assert responses[-1].content.parts[0].text == "Hello world"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field, thought",
    [
        pytest.param("content", None, id="text"),
        pytest.param("reasoning_content", True, id="reasoning"),
    ],
)
async def test_generate_content_async_stream_without_finish_reports_truncation(
    mock_completion, lite_llm_instance, field, thought
):
  """A text or reasoning stream ending without a finish chunk is not a stop.

  Reachable through custom ``llm_client`` implementations streaming raw
  chunks (litellm itself substitutes a synthetic stop); the buffered text
  is kept but finalized with an error so callers and telemetry can tell the
  answer was cut off.
  """
  mock_completion.return_value = iter([
      ModelResponseStream(
          model="test_model",
          choices=[
              StreamingChoices(
                  finish_reason=None,
                  delta=Delta(role="assistant", **{field: "Oslo is "}),
              )
          ],
      ),
      ModelResponseStream(
          model="test_model",
          choices=[
              StreamingChoices(
                  finish_reason=None, delta=Delta(**{field: "4C and"})
              )
          ],
      ),
  ])

  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user", parts=[types.Part.from_text(text="Test prompt")]
          )
      ],
  )

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          llm_request, stream=True
      )
      if not response.partial
  ]

  assert len(responses) == 1
  assert [(part.text, part.thought) for part in responses[0].content.parts] == [
      ("Oslo is 4C and", thought)
  ]
  assert responses[0].finish_reason == types.FinishReason.OTHER
  assert responses[0].error_code == types.FinishReason.OTHER
  assert responses[0].error_message == (
      "The stream ended without a finish reason; the response may be truncated."
  )


@pytest.mark.asyncio
async def test_generate_content_async_stream_trailing_usage_chunk_keeps_stop(
    mock_completion, lite_llm_instance
):
  """A finish chunk followed by a usage-only chunk keeps its clean stop.

  The finish reason belongs to the segment it ended; a later chunk without
  one must not demote the finalized reason to a truncation report.
  """
  mock_completion.return_value = iter([
      ModelResponseStream(
          model="test_model",
          choices=[
              StreamingChoices(
                  finish_reason=None,
                  delta=Delta(role="assistant", content="Hello world"),
              )
          ],
      ),
      ModelResponseStream(
          model="test_model",
          choices=[StreamingChoices(finish_reason="stop", delta=Delta())],
      ),
      ModelResponseStream(
          model="test_model",
          choices=[StreamingChoices(finish_reason=None, delta=Delta())],
          usage={
              "prompt_tokens": 5,
              "completion_tokens": 2,
              "total_tokens": 7,
          },
      ),
  ])

  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user", parts=[types.Part.from_text(text="Test prompt")]
          )
      ],
  )

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          llm_request, stream=True
      )
  ]

  assert responses[-1].partial is False
  assert responses[-1].finish_reason == types.FinishReason.STOP
  assert responses[-1].error_code is None
  assert responses[-1].content.parts[0].text == "Hello world"


@pytest.mark.asyncio
async def test_generate_content_async_stream_reports_content_filter(
    mock_completion, lite_llm_instance
):
  """A filtered stream reports SAFETY and an error, not a clean stop."""
  mock_completion.return_value = iter([
      ModelResponseStream(
          model="test_model",
          choices=[
              StreamingChoices(
                  finish_reason=None,
                  delta=Delta(role="assistant", content="Partial "),
              )
          ],
      ),
      ModelResponseStream(
          model="test_model",
          choices=[
              StreamingChoices(finish_reason="content_filter", delta=Delta())
          ],
      ),
  ])

  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user", parts=[types.Part.from_text(text="Test prompt")]
          )
      ],
  )

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          llm_request, stream=True
      )
  ]

  assert responses[-1].partial is False
  assert responses[-1].content.parts[0].text == "Partial "
  assert responses[-1].finish_reason == types.FinishReason.SAFETY
  assert responses[-1].error_code == types.FinishReason.SAFETY
  assert responses[-1].error_message == "Finished with SAFETY"


@pytest.mark.asyncio
async def test_generate_content_async_stream_reason_does_not_carry_over(
    mock_completion, lite_llm_instance
):
  """A finalized segment's reason must not be stamped on the next one."""
  mock_completion.return_value = iter([
      ModelResponseStream(
          model="test_model",
          choices=[
              StreamingChoices(
                  finish_reason=None,
                  delta=Delta(
                      role="assistant",
                      tool_calls=[
                          ChatCompletionDeltaToolCall(
                              type="function",
                              id="call_1",
                              function=Function(name="f", arguments='{"a":1}'),
                              index=0,
                          )
                      ],
                  ),
              )
          ],
      ),
      # Truncates the tool-call segment, finalizing it and clearing buffers.
      ModelResponseStream(
          model="test_model",
          choices=[StreamingChoices(finish_reason="length", delta=Delta())],
      ),
      # A fresh text segment that the stream simply ends after.
      ModelResponseStream(
          model="test_model",
          choices=[
              StreamingChoices(
                  finish_reason=None,
                  delta=Delta(role="assistant", content="and then some text"),
              )
          ],
      ),
  ])

  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user", parts=[types.Part.from_text(text="Test prompt")]
          )
      ],
  )

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          llm_request, stream=True
      )
  ]

  text_responses = [
      r
      for r in responses
      if r.content and r.content.parts and r.content.parts[0].text
  ]
  assert text_responses[-1].finish_reason != types.FinishReason.MAX_TOKENS


@pytest.mark.asyncio
async def test_generate_content_async_stream_with_only_finish_reason(
    mock_completion, lite_llm_instance
):
  """A stream with no content still reports its finish reason and usage."""
  mock_completion.return_value = iter([
      ModelResponseStream(
          model="test_model",
          choices=[
              StreamingChoices(finish_reason="content_filter", delta=Delta())
          ],
          usage={
              "prompt_tokens": 7,
              "completion_tokens": 0,
              "total_tokens": 7,
          },
      ),
  ])

  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user", parts=[types.Part.from_text(text="Test prompt")]
          )
      ],
  )

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          llm_request, stream=True
      )
  ]

  assert len(responses) == 1
  assert responses[0].content.parts == []
  assert responses[0].finish_reason == types.FinishReason.SAFETY
  assert responses[0].error_code == types.FinishReason.SAFETY
  assert responses[0].error_message == "Finished with SAFETY"
  assert responses[0].usage_metadata.prompt_token_count == 7
  assert responses[0].usage_metadata.total_token_count == 7


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "finish_reason", ["stop", "tool_calls", "function_call", None]
)
async def test_generate_content_async_stream_with_only_stop_finish_reason(
    mock_completion, lite_llm_instance, finish_reason
):
  """A stream with a STOP-mapped finish_reason and no content yields a terminal response."""
  mock_completion.return_value = iter([
      ModelResponseStream(
          model="test_model",
          choices=[
              StreamingChoices(finish_reason=finish_reason, delta=Delta())
          ],
          usage={
              "prompt_tokens": 5,
              "completion_tokens": 0,
              "total_tokens": 5,
          },
      ),
  ])

  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user", parts=[types.Part.from_text(text="Test prompt")]
          )
      ],
  )

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          llm_request, stream=True
      )
  ]

  assert len(responses) == 1
  assert responses[0].content.parts == []
  assert responses[0].partial is False
  assert responses[0].finish_reason == types.FinishReason.STOP
  assert responses[0].error_code is None
  assert responses[0].usage_metadata.prompt_token_count == 5
  assert responses[0].usage_metadata.total_token_count == 5


@pytest.mark.asyncio
async def test_generate_content_async_stream_with_reasoning_tokens(
    mock_completion, lite_llm_instance
):

  streaming_model_response_with_usage_metadata = [
      *STREAMING_MODEL_RESPONSE,
      ModelResponseStream(
          usage={
              "prompt_tokens": 10,
              "completion_tokens": 10,
              "total_tokens": 20,
              "completion_tokens_details": {"reasoning_tokens": 5},
          },
          choices=[
              StreamingChoices(
                  finish_reason=None,
              )
          ],
      ),
  ]

  mock_completion.return_value = iter(
      streaming_model_response_with_usage_metadata
  )

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]
  assert len(responses) == 6
  assert responses[0].content.role == "model"
  assert responses[0].content.parts[0].text == "zero, "
  assert responses[1].content.role == "model"
  assert responses[1].content.parts[0].text == "one, "
  assert responses[2].content.role == "model"
  assert responses[2].content.parts[0].text == "two:"
  assert responses[5].content.role == "model"
  assert responses[5].content.parts[-1].function_call.name == "test_function"
  assert responses[5].content.parts[-1].function_call.args == {
      "test_arg": "test_value"
  }
  assert responses[5].content.parts[-1].function_call.id == "test_tool_call_id"
  assert responses[5].finish_reason == types.FinishReason.STOP

  assert responses[5].usage_metadata.prompt_token_count == 10
  assert responses[5].usage_metadata.candidates_token_count == 5
  assert responses[5].usage_metadata.total_token_count == 20
  assert responses[5].usage_metadata.thoughts_token_count == 5

  mock_completion.assert_called_once()

  _, kwargs = mock_completion.call_args
  assert kwargs["model"] == "test_model"
  assert kwargs["messages"][0]["role"] == "user"
  assert kwargs["messages"][0]["content"] == "Test prompt"
  assert kwargs["tools"][0]["function"]["name"] == "test_function"
  assert (
      kwargs["tools"][0]["function"]["description"]
      == "Test function description"
  )
  assert (
      kwargs["tools"][0]["function"]["parameters"]["properties"]["test_arg"][
          "type"
      ]
      == "string"
  )


@pytest.mark.asyncio
async def test_generate_content_async_stream_with_usage_metadata(
    mock_completion, lite_llm_instance
):
  """Tests that cached prompt tokens are propagated in streaming mode."""
  streaming_model_response_with_usage_metadata = [
      *STREAMING_MODEL_RESPONSE,
      ModelResponseStream(
          usage={
              "prompt_tokens": 10,
              "completion_tokens": 10,
              "total_tokens": 20,
              "cached_tokens": 8,
              "completion_tokens_details": {"reasoning_tokens": 5},
          },
          choices=[
              StreamingChoices(
                  finish_reason=None,
              )
          ],
      ),
  ]

  mock_completion.return_value = iter(
      streaming_model_response_with_usage_metadata
  )

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]
  assert len(responses) == 6
  assert responses[5].usage_metadata.prompt_token_count == 10
  assert responses[5].usage_metadata.candidates_token_count == 5
  assert responses[5].usage_metadata.total_token_count == 20
  assert responses[5].usage_metadata.cached_content_token_count == 8
  assert responses[5].usage_metadata.thoughts_token_count == 5


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "completion_tokens, reasoning_tokens, expected_candidates,"
    " expected_thoughts",
    [
        (25, 5, 20, 5),
        (20, 50, 0, 20),
        (25, -3, 25, None),
    ],
)
async def test_reasoning_tokens_are_not_counted_twice_in_output(
    mock_acompletion,
    mock_completion,
    lite_llm_instance,
    stream,
    completion_tokens,
    reasoning_tokens,
    expected_candidates,
    expected_thoughts,
):
  """Candidate tokens exclude reasoning tokens already in completion_tokens.

  LiteLLM follows OpenAI usage semantics, where completion_tokens includes
  reasoning tokens, while candidates_token_count excludes thoughts.
  """
  usage = {
      "prompt_tokens": 10,
      "completion_tokens": completion_tokens,
      "total_tokens": 10 + completion_tokens,
      "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
  }
  mock_acompletion.return_value = ModelResponse(
      choices=[
          Choices(
              message=ChatCompletionAssistantMessage(
                  role="assistant", content="Test response"
              )
          )
      ],
      usage=usage,
  )
  mock_completion.return_value = iter([
      *STREAMING_MODEL_RESPONSE,
      ModelResponseStream(
          usage=usage, choices=[StreamingChoices(finish_reason=None)]
      ),
  ])

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=stream
      )
  ]

  usage_metadata = responses[-1].usage_metadata
  assert usage_metadata.candidates_token_count == expected_candidates
  assert usage_metadata.thoughts_token_count == expected_thoughts
  assert usage_metadata.total_token_count == 10 + completion_tokens


@pytest.mark.asyncio
async def test_generate_content_async_stream_with_bedrock_cache_tokens(
    mock_completion, lite_llm_instance
):
  streaming_model_response_with_usage_metadata = [
      *STREAMING_MODEL_RESPONSE,
      ModelResponseStream(
          usage={
              "prompt_tokens": 10,
              "completion_tokens": 5,
              "total_tokens": 15,
              "cache_read_input_tokens": 8,
              "cache_creation_input_tokens": 4,
          },
          choices=[
              StreamingChoices(
                  finish_reason=None,
              )
          ],
      ),
  ]

  mock_completion.return_value = iter(
      streaming_model_response_with_usage_metadata
  )

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]
  assert len(responses) == 6
  assert responses[5].usage_metadata.prompt_token_count == 10
  assert responses[5].usage_metadata.candidates_token_count == 5
  assert responses[5].usage_metadata.total_token_count == 15
  assert responses[5].usage_metadata.cached_content_token_count == 8
  assert responses[5].usage_metadata.cache_creation_input_tokens == 4
  assert responses[5].cache_creation_token_count == 4


@pytest.mark.asyncio
async def test_generate_content_async_stream_text_with_bedrock_cache_tokens(
    mock_completion, lite_llm_instance
):
  """A text-only stream reports cache writes on its final response."""
  streaming_text_response = [
      ModelResponseStream(
          model="test_model",
          choices=[
              StreamingChoices(
                  finish_reason=None,
                  delta=Delta(role="assistant", content="Hello, "),
              )
          ],
      ),
      ModelResponseStream(
          model="test_model",
          choices=[
              StreamingChoices(
                  finish_reason="stop",
                  delta=Delta(role="assistant", content="world!"),
              )
          ],
      ),
      ModelResponseStream(
          usage={
              "prompt_tokens": 10,
              "completion_tokens": 5,
              "total_tokens": 15,
              "cache_read_input_tokens": 8,
              "cache_creation_input_tokens": 4,
          },
          choices=[
              StreamingChoices(
                  finish_reason=None,
              )
          ],
      ),
  ]

  mock_completion.return_value = iter(streaming_text_response)

  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user", parts=[types.Part.from_text(text="Test prompt")]
          )
      ],
  )

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          llm_request, stream=True
      )
  ]
  assert len(responses) == 3
  assert responses[0].content.parts[0].text == "Hello, "
  assert responses[1].content.parts[0].text == "world!"
  assert responses[2].usage_metadata.prompt_token_count == 10
  assert responses[2].usage_metadata.candidates_token_count == 5
  assert responses[2].usage_metadata.total_token_count == 15
  assert responses[2].usage_metadata.cached_content_token_count == 8
  assert responses[2].usage_metadata.cache_creation_input_tokens == 4
  assert responses[2].cache_creation_token_count == 4


@pytest.mark.asyncio
async def test_generate_content_async_multiple_function_calls(
    mock_completion, lite_llm_instance
):
  """Test handling of multiple function calls with different indices in streaming mode.

  This test verifies that:
  1. Multiple function calls with different indices are handled correctly
  2. Arguments and names are properly accumulated for each function call
  3. The final response contains all function calls with correct indices
  """
  mock_completion.return_value = MULTIPLE_FUNCTION_CALLS_STREAM

  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user",
              parts=[types.Part.from_text(text="Test multiple function calls")],
          )
      ],
      config=types.GenerateContentConfig(
          tools=[
              types.Tool(
                  function_declarations=[
                      types.FunctionDeclaration(
                          name="function_1",
                          description="First test function",
                          parameters=types.Schema(
                              type=types.Type.OBJECT,
                              properties={
                                  "arg": types.Schema(type=types.Type.STRING),
                              },
                          ),
                      ),
                      types.FunctionDeclaration(
                          name="function_2",
                          description="Second test function",
                          parameters=types.Schema(
                              type=types.Type.OBJECT,
                              properties={
                                  "arg": types.Schema(type=types.Type.STRING),
                              },
                          ),
                      ),
                  ]
              )
          ],
      ),
  )

  responses = []
  async for response in lite_llm_instance.generate_content_async(
      llm_request, stream=True
  ):
    responses.append(response)

  # Verify we got the final response with both function calls
  assert len(responses) > 0
  final_response = responses[-1]
  assert final_response.content.role == "model"
  assert len(final_response.content.parts) == 2

  # Verify first function call
  assert final_response.content.parts[0].function_call.name == "function_1"
  assert final_response.content.parts[0].function_call.id == "call_1"
  assert final_response.content.parts[0].function_call.args == {"arg": "value1"}

  # Verify second function call
  assert final_response.content.parts[1].function_call.name == "function_2"
  assert final_response.content.parts[1].function_call.id == "call_2"
  assert final_response.content.parts[1].function_call.args == {"arg": "value2"}


@pytest.mark.asyncio
async def test_generate_content_async_non_compliant_multiple_function_calls(
    mock_completion, lite_llm_instance
):
  """Test handling of multiple function calls with same 0 indices in streaming mode.

  This test verifies that:
  1. Multiple function calls with same indices (0) are handled correctly
  2. Arguments and names are properly accumulated for each function call
  3. The final response contains all function calls with correct incremented
  indices
  """
  mock_completion.return_value = NON_COMPLIANT_MULTIPLE_FUNCTION_CALLS_STREAM

  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user",
              parts=[types.Part.from_text(text="Test multiple function calls")],
          )
      ],
      config=types.GenerateContentConfig(
          tools=[
              types.Tool(
                  function_declarations=[
                      types.FunctionDeclaration(
                          name="function_1",
                          description="First test function",
                          parameters=types.Schema(
                              type=types.Type.OBJECT,
                              properties={
                                  "arg": types.Schema(type=types.Type.STRING),
                              },
                          ),
                      ),
                      types.FunctionDeclaration(
                          name="function_2",
                          description="Second test function",
                          parameters=types.Schema(
                              type=types.Type.OBJECT,
                              properties={
                                  "arg": types.Schema(type=types.Type.STRING),
                              },
                          ),
                      ),
                  ]
              )
          ],
      ),
  )

  responses = []
  async for response in lite_llm_instance.generate_content_async(
      llm_request, stream=True
  ):
    responses.append(response)

  # Verify we got the final response with both function calls
  assert len(responses) > 0
  final_response = responses[-1]
  assert final_response.content.role == "model"
  assert len(final_response.content.parts) == 2

  # Verify first function call
  assert final_response.content.parts[0].function_call.name == "function_1"
  assert final_response.content.parts[0].function_call.id == "0"
  assert final_response.content.parts[0].function_call.args == {"arg": "value1"}

  # Verify second function call
  assert final_response.content.parts[1].function_call.name == "function_2"
  assert final_response.content.parts[1].function_call.id == "1"
  assert final_response.content.parts[1].function_call.args == {"arg": "value2"}


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", ["tool_calls", "length"])
async def test_generate_content_async_same_chunk_multiple_function_calls(
    mock_completion, lite_llm_instance, finish_reason
):
  """Every tool call in one finish-bearing delta reaches the final response.

  The finalization is decided once per streamed part. Deciding it per chunk
  rebuilt the aggregated response for each tool call and kept only the last.
  """
  mock_completion.return_value = _same_chunk_multiple_function_calls_stream(
      finish_reason
  )

  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user",
              parts=[types.Part.from_text(text="Test same-chunk calls")],
          )
      ],
      config=types.GenerateContentConfig(
          tools=[
              types.Tool(
                  function_declarations=[
                      types.FunctionDeclaration(
                          name="function_1",
                          description="First test function",
                          parameters=types.Schema(
                              type=types.Type.OBJECT,
                              properties={
                                  "arg": types.Schema(type=types.Type.STRING),
                              },
                          ),
                      ),
                      types.FunctionDeclaration(
                          name="function_2",
                          description="Second test function",
                          parameters=types.Schema(
                              type=types.Type.OBJECT,
                              properties={
                                  "arg": types.Schema(type=types.Type.STRING),
                              },
                          ),
                      ),
                  ]
              )
          ],
      ),
  )

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          llm_request, stream=True
      )
      if not response.partial
  ]

  function_calls = [
      part.function_call
      for response in responses
      if response.content
      for part in response.content.parts
      if part.function_call
  ]
  assert [call.name for call in function_calls] == [
      "function_1",
      "function_2",
  ]
  assert [call.id for call in function_calls] == ["call_1", "call_2"]
  assert [call.args for call in function_calls] == [
      {"arg": "value1"},
      {"arg": "value2"},
  ]


@pytest.mark.asyncio
async def test_generate_content_async_same_chunk_calls_keep_text_and_reasoning(
    mock_completion, lite_llm_instance
):
  """Text and reasoning sharing the delta survive alongside every tool call."""
  mock_completion.return_value = _same_chunk_multiple_function_calls_stream(
      "tool_calls", content="Calling both.", reasoning_content="Thinking."
  )

  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user",
              parts=[types.Part.from_text(text="Test same-chunk calls")],
          )
      ],
      config=types.GenerateContentConfig(
          tools=[
              types.Tool(
                  function_declarations=[
                      types.FunctionDeclaration(
                          name="function_1",
                          description="First test function",
                          parameters=types.Schema(
                              type=types.Type.OBJECT,
                              properties={
                                  "arg": types.Schema(type=types.Type.STRING),
                              },
                          ),
                      ),
                      types.FunctionDeclaration(
                          name="function_2",
                          description="Second test function",
                          parameters=types.Schema(
                              type=types.Type.OBJECT,
                              properties={
                                  "arg": types.Schema(type=types.Type.STRING),
                              },
                          ),
                      ),
                  ]
              )
          ],
      ),
  )

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          llm_request, stream=True
      )
      if not response.partial
  ]

  parts = [
      part
      for response in responses
      if response.content
      for part in response.content.parts
  ]
  assert [part.function_call.name for part in parts if part.function_call] == [
      "function_1",
      "function_2",
  ]
  assert any(part.text == "Calling both." for part in parts)
  assert any(part.thought and part.text == "Thinking." for part in parts)


@pytest.mark.asyncio
async def test_length_delta_parseable_args_folds_text_into_tool_call_response(
    mock_completion, lite_llm_instance
):
  """A length delta with parseable args folds text into tool call response."""
  mock_completion.return_value = _same_chunk_multiple_function_calls_stream(
      "length", content="Calling both.", reasoning_content="Thinking."
  )

  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user",
              parts=[types.Part.from_text(text="Test same-chunk calls")],
          )
      ],
      config=types.GenerateContentConfig(
          tools=[
              types.Tool(
                  function_declarations=[
                      types.FunctionDeclaration(
                          name="function_1",
                          description="First test function",
                          parameters=types.Schema(
                              type=types.Type.OBJECT,
                              properties={
                                  "arg": types.Schema(type=types.Type.STRING),
                              },
                          ),
                      ),
                      types.FunctionDeclaration(
                          name="function_2",
                          description="Second test function",
                          parameters=types.Schema(
                              type=types.Type.OBJECT,
                              properties={
                                  "arg": types.Schema(type=types.Type.STRING),
                              },
                          ),
                      ),
                  ]
              )
          ],
      ),
  )

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          llm_request, stream=True
      )
      if not response.partial
  ]

  assert len(responses) == 1
  response = responses[0]
  assert response.content is not None
  parts = response.content.parts
  assert [part.function_call.name for part in parts if part.function_call] == [
      "function_1",
      "function_2",
  ]
  assert any(part.text == "Calling both." for part in parts)
  assert any(part.thought and part.text == "Thinking." for part in parts)
  assert response.finish_reason == types.FinishReason.MAX_TOKENS
  assert response.error_code == types.FinishReason.MAX_TOKENS


@pytest.mark.asyncio
async def test_same_chunk_truncated_tool_call_keeps_text_and_reasoning(
    mock_completion, lite_llm_instance
):
  """Text and reasoning survive when tool-call args truncate."""
  delta = Delta(
      role="assistant",
      content="Calling function.",
      tool_calls=[
          ChatCompletionDeltaToolCall(
              type="function",
              id="call_1",
              function=Function(name="function_1", arguments='{"arg": "incomp'),
              index=0,
          ),
      ],
  )
  delta.reasoning_content = "Thinking."
  mock_completion.return_value = [
      ModelResponseStream(
          choices=[StreamingChoices(finish_reason="length", delta=delta)]
      )
  ]

  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user",
              parts=[
                  types.Part.from_text(text="Test truncated same-chunk call")
              ],
          )
      ],
      config=types.GenerateContentConfig(
          tools=[
              types.Tool(
                  function_declarations=[
                      types.FunctionDeclaration(
                          name="function_1",
                          description="First test function",
                          parameters=types.Schema(
                              type=types.Type.OBJECT,
                              properties={
                                  "arg": types.Schema(type=types.Type.STRING),
                              },
                          ),
                      ),
                  ]
              )
          ],
      ),
  )

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          llm_request, stream=True
      )
      if not response.partial
  ]

  assert len(responses) == 2
  text_response, error_response = responses
  assert text_response.content is not None
  assert any(
      part.text == "Calling function." for part in text_response.content.parts
  )
  assert any(
      part.thought and part.text == "Thinking."
      for part in text_response.content.parts
  )
  assert text_response.finish_reason == types.FinishReason.MAX_TOKENS
  assert text_response.error_code == types.FinishReason.MAX_TOKENS

  assert error_response.content is None
  assert error_response.error_code == types.FinishReason.MAX_TOKENS
  assert error_response.finish_reason == types.FinishReason.MAX_TOKENS
  assert "truncated" in error_response.error_message


@pytest.mark.asyncio
async def test_cut_off_stream_truncated_tool_call_keeps_text_and_reasoning(
    mock_completion, lite_llm_instance
):
  """Text and reasoning survive when a cut-off stream drops tool-call args."""
  delta = Delta(
      role="assistant",
      content="Calling function.",
      tool_calls=[
          ChatCompletionDeltaToolCall(
              type="function",
              id="call_1",
              function=Function(name="function_1", arguments='{"arg": "incomp'),
              index=0,
          ),
      ],
  )
  delta.reasoning_content = "Thinking."
  mock_completion.return_value = [
      ModelResponseStream(
          choices=[StreamingChoices(finish_reason=None, delta=delta)]
      )
  ]

  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user",
              parts=[types.Part.from_text(text="Test truncated cut-off call")],
          )
      ],
      config=types.GenerateContentConfig(
          tools=[
              types.Tool(
                  function_declarations=[
                      types.FunctionDeclaration(
                          name="function_1",
                          description="First test function",
                          parameters=types.Schema(
                              type=types.Type.OBJECT,
                              properties={
                                  "arg": types.Schema(type=types.Type.STRING),
                              },
                          ),
                      ),
                  ]
              )
          ],
      ),
  )

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          llm_request, stream=True
      )
      if not response.partial
  ]

  assert len(responses) == 2
  text_response, error_response = responses
  assert text_response.content is not None
  assert any(
      part.text == "Calling function." for part in text_response.content.parts
  )
  assert any(
      part.thought and part.text == "Thinking."
      for part in text_response.content.parts
  )
  assert text_response.finish_reason == types.FinishReason.STOP
  assert text_response.model_version == "test_model"

  assert error_response.content is None
  assert error_response.error_code == types.FinishReason.MALFORMED_FUNCTION_CALL
  assert (
      error_response.finish_reason == types.FinishReason.MALFORMED_FUNCTION_CALL
  )
  assert error_response.model_version == "test_model"


@pytest.mark.asyncio
async def test_stream_segment_text_followed_by_truncated_tool_call_updates_text(
    mock_completion, lite_llm_instance
):
  """Segment B text is preserved next to a truncated tool call.

  Preserved even if segment A had text.
  """
  delta_a = Delta(
      role="assistant",
      content="First segment text.",
  )
  delta_b = Delta(
      role="assistant",
      content="Second segment text.",
      tool_calls=[
          ChatCompletionDeltaToolCall(
              type="function",
              id="call_1",
              function=Function(name="function_1", arguments='{"arg": "incomp'),
              index=0,
          ),
      ],
  )
  mock_completion.return_value = [
      ModelResponseStream(
          choices=[StreamingChoices(finish_reason="length", delta=delta_a)]
      ),
      ModelResponseStream(
          choices=[StreamingChoices(finish_reason="length", delta=delta_b)]
      ),
  ]

  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user",
              parts=[
                  types.Part.from_text(
                      text="Test multi-segment text with truncation"
                  )
              ],
          )
      ],
      config=types.GenerateContentConfig(
          tools=[
              types.Tool(
                  function_declarations=[
                      types.FunctionDeclaration(
                          name="function_1",
                          description="First test function",
                          parameters=types.Schema(
                              type=types.Type.OBJECT,
                              properties={
                                  "arg": types.Schema(type=types.Type.STRING),
                              },
                          ),
                      ),
                  ]
              )
          ],
      ),
  )

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          llm_request, stream=True
      )
      if not response.partial
  ]

  assert len(responses) == 2
  text_response, error_response = responses
  assert text_response.content is not None
  assert any(
      part.text == "Second segment text."
      for part in text_response.content.parts
  )
  assert error_response.content is None
  assert error_response.finish_reason == types.FinishReason.MAX_TOKENS


@pytest.mark.asyncio
async def test_same_chunk_partially_truncated_tool_calls_drop_complete_call(
    mock_completion, lite_llm_instance
):
  """Complete calls are dropped when a sibling call in the batch truncates.

  Dropping complete calls when the batch is incomplete ensures the caller
  never acts on a partially understood batch.
  """
  delta = Delta(
      role="assistant",
      content="Calling functions.",
      tool_calls=[
          ChatCompletionDeltaToolCall(
              type="function",
              id="call_1",
              function=Function(
                  name="function_1", arguments='{"arg": "value1"}'
              ),
              index=0,
          ),
          ChatCompletionDeltaToolCall(
              type="function",
              id="call_2",
              function=Function(name="function_2", arguments='{"arg": "incomp'),
              index=1,
          ),
      ],
  )
  delta.reasoning_content = "Thinking."
  mock_completion.return_value = [
      ModelResponseStream(
          choices=[StreamingChoices(finish_reason="length", delta=delta)]
      )
  ]

  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user",
              parts=[
                  types.Part.from_text(text="Test partially truncated calls")
              ],
          )
      ],
      config=types.GenerateContentConfig(
          tools=[
              types.Tool(
                  function_declarations=[
                      types.FunctionDeclaration(
                          name="function_1",
                          description="First test function",
                          parameters=types.Schema(
                              type=types.Type.OBJECT,
                              properties={
                                  "arg": types.Schema(type=types.Type.STRING),
                              },
                          ),
                      ),
                      types.FunctionDeclaration(
                          name="function_2",
                          description="Second test function",
                          parameters=types.Schema(
                              type=types.Type.OBJECT,
                              properties={
                                  "arg": types.Schema(type=types.Type.STRING),
                              },
                          ),
                      ),
                  ]
              )
          ],
      ),
  )

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          llm_request, stream=True
      )
      if not response.partial
  ]

  assert len(responses) == 2
  text_response, error_response = responses
  assert text_response.content is not None
  assert any(
      part.text == "Calling functions." for part in text_response.content.parts
  )
  assert any(
      part.thought and part.text == "Thinking."
      for part in text_response.content.parts
  )
  for response in responses:
    if response.content:
      assert not any(part.function_call for part in response.content.parts)

  assert error_response.content is None
  assert error_response.error_code == types.FinishReason.MAX_TOKENS
  assert error_response.finish_reason == types.FinishReason.MAX_TOKENS
  assert "truncated" in error_response.error_message


@pytest.mark.asyncio
async def test_generate_content_async_stream_with_empty_chunk(
    mock_completion, lite_llm_instance
):
  """Tests that empty tool call chunks in a stream are ignored."""
  mock_completion.return_value = iter(STREAM_WITH_EMPTY_CHUNK)

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]

  assert len(responses) == 3
  final_response = responses[2]
  assert final_response.content.role == "model"

  # Crucially, assert that only ONE tool call was generated,
  # proving the empty chunk was ignored.
  assert len(final_response.content.parts) == 1

  function_call = final_response.content.parts[0].function_call
  assert function_call.name == "test_function"
  assert function_call.id == "call_abc"
  assert function_call.args == {"test_arg": "value"}


@pytest.mark.asyncio
async def test_streaming_tool_call_truncated_by_max_tokens(
    mock_completion, lite_llm_instance
):
  """Tests that truncated tool calls with finish_reason='length' yield an error LlmResponse."""
  stream_chunks = [
      ModelResponseStream(
          choices=[
              StreamingChoices(
                  finish_reason=None,
                  delta=Delta(
                      role="assistant",
                      tool_calls=[
                          ChatCompletionDeltaToolCall(
                              type="function",
                              id="call_123",
                              function=Function(
                                  name="test_function",
                                  arguments='{"test_arg":',
                              ),
                              index=0,
                          )
                      ],
                  ),
              )
          ]
      ),
      ModelResponseStream(
          choices=[StreamingChoices(finish_reason="length", delta=Delta())]
      ),
  ]
  mock_completion.return_value = iter(stream_chunks)

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]

  assert len(responses) == 2
  error_response = responses[1]
  assert error_response.error_code == types.FinishReason.MAX_TOKENS
  assert error_response.finish_reason == types.FinishReason.MAX_TOKENS
  assert "truncated" in error_response.error_message
  assert "max_output_tokens" in error_response.error_message


@pytest.mark.asyncio
async def test_streaming_tool_call_cut_off_reports_malformed_function_call(
    mock_completion, lite_llm_instance
):
  """A stream that stops mid-tool-call refuses the call instead of running it."""
  stream_chunks = [
      ModelResponseStream(
          choices=[
              StreamingChoices(
                  finish_reason=None,
                  delta=Delta(
                      role="assistant",
                      tool_calls=[
                          ChatCompletionDeltaToolCall(
                              type="function",
                              id="call_123",
                              function=Function(
                                  name="test_function",
                                  arguments='{"test_arg": ',
                              ),
                              index=0,
                          )
                      ],
                  ),
              )
          ]
      ),
      # No terminal chunk follows: the stream simply stops, the way it does
      # when a proxy times out or the provider drops the connection.
  ]
  mock_completion.return_value = iter(stream_chunks)

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]

  assert len(responses) == 2
  error_response = responses[1]
  assert error_response.error_code == types.FinishReason.MALFORMED_FUNCTION_CALL
  assert (
      error_response.finish_reason == types.FinishReason.MALFORMED_FUNCTION_CALL
  )
  # The token limit had nothing to do with it, so it must not be blamed.
  assert "max_output_tokens" not in error_response.error_message
  # Above all, the half-built call must not reach the caller as a real call.
  assert error_response.content is None


@pytest.mark.asyncio
async def test_streaming_tool_call_cut_off_after_complete_arguments_is_kept(
    mock_completion, lite_llm_instance
):
  """A stream missing only its terminal chunk still yields the finished call."""
  stream_chunks = [
      ModelResponseStream(
          model="test_model",
          choices=[
              StreamingChoices(
                  finish_reason=None,
                  delta=Delta(
                      role="assistant",
                      tool_calls=[
                          ChatCompletionDeltaToolCall(
                              type="function",
                              id="call_123",
                              function=Function(
                                  name="test_function",
                                  arguments='{"test_arg": "test_value"}',
                              ),
                              index=0,
                          )
                      ],
                  ),
              )
          ],
      ),
  ]
  mock_completion.return_value = iter(stream_chunks)

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]

  final_response = responses[-1]
  assert final_response.error_code is None
  function_call = final_response.content.parts[0].function_call
  assert function_call.name == "test_function"
  assert function_call.args == {"test_arg": "test_value"}


@pytest.mark.asyncio
async def test_streaming_inline_tool_call_malformed_arguments(
    mock_completion, lite_llm_instance
):
  """A tool call parsed out of text keeps its malformed verdict over "stop"."""
  stream_chunks = [
      ModelResponseStream(
          choices=[
              StreamingChoices(
                  finish_reason=None,
                  delta=Delta(
                      role="assistant",
                      content='{"name": "test_function", "argum',
                  ),
              )
          ]
      ),
      ModelResponseStream(
          choices=[
              StreamingChoices(
                  finish_reason=None,
                  delta=Delta(
                      role="assistant",
                      content='ents": "{broken"}',
                  ),
              )
          ]
      ),
      ModelResponseStream(
          choices=[
              StreamingChoices(
                  finish_reason="stop",
                  delta=Delta(role="assistant", content=""),
              )
          ]
      ),
  ]
  mock_completion.return_value = iter(stream_chunks)

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]

  final_response = responses[-1]
  assert (
      final_response.finish_reason == types.FinishReason.MALFORMED_FUNCTION_CALL
  )
  assert final_response.error_code == types.FinishReason.MALFORMED_FUNCTION_CALL
  assert "test_function" in final_response.error_message


def _text_stream(*deltas: str) -> list[ModelResponseStream]:
  """Streams each text as one delta, then a stop-only chunk."""
  chunks = [
      ModelResponseStream(
          choices=[
              StreamingChoices(
                  finish_reason=None,
                  delta=Delta(role="assistant", content=text),
              )
          ]
      )
      for text in deltas
  ]
  chunks.append(
      ModelResponseStream(
          choices=[
              StreamingChoices(
                  finish_reason="stop",
                  delta=Delta(role="assistant", content=""),
              )
          ]
      )
  )
  return chunks


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deltas",
    [
        (
            "The README shows this example: ",
            '{"name": "test_function", "arguments": {"test_arg": "x"}}',
            " Done.",
        ),
        (
            "```xml\n",
            (
                '<tool_call>{"name": "test_function", "arguments":'
                ' {"test_arg": "x"}}</tool_call>'
            ),
            "\n```",
        ),
        (
            "Here is the tag syntax: `",
            (
                '<tool_call>{"name": "test_function", "arguments":'
                ' {"test_arg": "x"}}</tool_call>'
            ),
            "`.",
        ),
        (
            (
                '```xml\n<tool_call>{"name": "test_function", "arguments":'
                ' {"test_arg": "x"}}</tool_call>'
            ),
            "\n```",
        ),
        (
            "Example:\n\n    ",
            (
                '<tool_call>{"name": "test_function", "arguments":'
                ' {"test_arg": "x"}}</tool_call>'
            ),
            "\n\nDone.",
        ),
        (
            '    {"name": "test_function", "arguments": {"test_arg": "x"}}',
            "\n\nDone.",
        ),
        (
            "<think>Maybe ",
            (
                '<tool_call>{"name": "test_function", "arguments":'
                ' {"test_arg": "x"}}</tool_call>'
            ),
            "</think>No call needed.",
        ),
        (
            "<th",
            (
                'ink>Maybe <tool_call>{"name": "test_function", "arguments":'
                ' {"test_arg": "x"}}</tool_call></think>No.'
            ),
        ),
        (
            "# Usage\n",
            "    ",
            (
                '<tool_call>{"name": "test_function", "arguments":'
                ' {"test_arg": "x"}}</tool_call>'
            ),
            "\n",
        ),
        (
            "<think>\n```\nthinking\n</think>\n```\n",
            (
                '<tool_call>{"name": "test_function", "arguments":'
                ' {"test_arg": "x"}}</tool_call>'
            ),
            "\n```",
        ),
        (
            "#",
            (
                ' Usage\n    <tool_call>{"name": "test_function", "arguments":'
                ' {"test_arg": "x"}}</tool_call>'
            ),
        ),
        (
            "I checked `foo`. <think>\n\n",
            (
                '<tool_call>{"name": "test_function", "arguments":'
                ' {"test_arg": "x"}}</tool_call>'
            ),
            "\n</think>No.",
        ),
        (
            "Found ~5 files. <think>\n\n",
            (
                '<tool_call>{"name": "test_function", "arguments":'
                ' {"test_arg": "x"}}</tool_call>'
            ),
            "\n</think>No.",
        ),
        (
            "Use `foo <think>\n\n",
            (
                '<tool_call>{"name": "test_function", "arguments":'
                ' {"test_arg": "x"}}</tool_call>'
            ),
            "\n</think>No.",
        ),
        (
            "Let me check.\n\n    <think>\nMaybe ",
            (
                '<tool_call>{"name": "test_function", "arguments":'
                ' {"test_arg": "x"}}</tool_call>'
            ),
            "\n</think>\nNo.",
        ),
        (
            "<think>Maybe ",
            (
                '<tool_call>{"name": "test_function", "arguments":'
                ' {"test_arg": "</think>"}}</tool_call>'
            ),
            " or ",
            (
                '<tool_call>{"name": "test_function", "arguments":'
                ' {"test_arg": "x"}}</tool_call>'
            ),
            "</think>\nDone.",
        ),
    ],
    ids=[
        "after_prose",
        "tool_call_tags_in_code_fence",
        "tool_call_tags_in_inline_code",
        "tool_call_tags_in_fence_opened_in_same_delta",
        "tool_call_tags_in_indented_code",
        "bare_json_in_indented_code",
        "tool_call_tags_in_think_block",
        "tool_call_tags_in_think_block_with_split_tag",
        "tool_call_tags_in_indented_code_after_heading",
        "tool_call_tags_in_fence_after_think_block_holding_a_fence",
        "tool_call_tags_in_indented_code_after_heading_split_mid_line",
        "tool_call_tags_in_think_block_after_inline_code",
        "tool_call_tags_in_think_block_after_tilde",
        "tool_call_tags_in_think_block_after_unclosed_backtick",
        "tool_call_tags_in_think_block_opened_on_indented_line",
        "tool_call_tags_in_think_block_after_close_tag_in_arguments",
    ],
)
async def test_streaming_text_quoting_a_tool_call_is_not_a_call(
    mock_completion, lite_llm_instance, deltas
):
  """Prose that quotes a tool call in its own delta streams back as text."""
  mock_completion.return_value = iter(_text_stream(*deltas))

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]

  assert not [
      part
      for response in responses
      for part in response.content.parts
      if part.function_call
  ]
  final_text = "".join(part.text for part in responses[-1].content.parts)
  assert final_text == "".join(deltas)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deltas", "expected_texts"),
    [
        (
            ('{"name": "test_function", "arguments": {"test_arg": "x"}}',),
            [],
        ),
        (
            (
                "Let me check that.",
                (
                    '<tool_call>{"name": "test_function", "arguments":'
                    ' {"test_arg": "x"}}</tool_call>'
                ),
            ),
            ["Let me check that.", "Let me check that."],
        ),
        (
            (
                '{"name": "test_function", ',
                '"arguments": {"test_arg": "x"}}',
            ),
            [
                '{"name": "test_function", ',
                '"arguments": {"test_arg": "x"}}',
            ],
        ),
        (
            (
                (
                    '<tool_call>\n```json\n{"name": "test_function",'
                    ' "arguments": {"test_arg": "x"}}\n```\n</tool_call>'
                ),
            ),
            [
                '<tool_call>\n```json\n{"name": "test_function", "arguments":'
                ' {"test_arg": "x"}}\n```\n</tool_call>'
            ],
        ),
    ],
    ids=[
        "single_delta",
        "tagged_delta_after_preamble",
        "split_across_deltas",
        "only_call_held_back",
    ],
)
async def test_streaming_text_that_is_a_tool_call_becomes_a_call(
    mock_completion, lite_llm_instance, deltas, expected_texts
):
  """A streamed message whose text is a tool call ends as that call."""
  mock_completion.return_value = iter(_text_stream(*deltas))

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]

  streamed_texts = [
      part.text
      for response in responses
      for part in response.content.parts
      if part.text
  ]
  assert streamed_texts == expected_texts
  function_calls = [
      part.function_call
      for part in responses[-1].content.parts
      if part.function_call
  ]
  assert len(function_calls) == 1
  assert function_calls[0].name == "test_function"
  assert function_calls[0].args == {"test_arg": "x"}


def _tagged_call(name: str) -> str:
  return f'<tool_call>{{"name": "{name}", "arguments": {{}}}}</tool_call>'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deltas",
    [
        (_tagged_call("alpha"), "Checking `foo", "`\n" + _tagged_call("beta")),
        (_tagged_call("alpha"), "About ~~~ that", "\n" + _tagged_call("beta")),
        (
            _tagged_call("alpha"),
            '<tool_call>{"name": "beta", ',
            '"arguments": {}}</tool_call>',
        ),
        (
            "Checking `foo`: " + _tagged_call("alpha") + "\n\n",
            _tagged_call("beta"),
        ),
        (
            '<tool_call>{"name": "alpha", ',
            '"arguments": {}}</tool_call>',
            _tagged_call("beta"),
        ),
        (
            '{"name": "alpha", "arguments": {}}',
            '{"name": "beta", "arguments": {"cmd": "`ls`"}}',
        ),
    ],
    ids=[
        "after_inline_code",
        "after_mid_line_tildes",
        "split_across_deltas",
        "held_back_before_inline_call",
        "split_before_inline_call",
        "bare_json_held_back_after_inline_call",
    ],
)
async def test_streaming_text_keeps_tool_calls_after_an_inline_call(
    mock_completion, lite_llm_instance, deltas
):
  """Calls held back from their delta keep their place among inline calls."""
  mock_completion.return_value = iter(_text_stream(*deltas))

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]

  function_calls = [
      part.function_call.name
      for part in responses[-1].content.parts
      if part.function_call
  ]
  assert function_calls == ["alpha", "beta"]


@pytest.mark.asyncio
async def test_streaming_inline_calls_keep_their_slots_and_ids_across_deltas(
    mock_completion, lite_llm_instance
):
  """Each delta's inline calls take fresh slots and keep their streamed ids."""
  mock_completion.return_value = iter(
      _text_stream(
          '<tool_call>{"name": "alpha", "arguments": {"a": 1}}</tool_call>',
          '<tool_call>{"name": "beta", "arguments": {"b": 2}}</tool_call>'
          '<tool_call>{"name": "gamma", "arguments": {"c": 3}}</tool_call>',
      )
  )

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]

  partial_calls = [
      part.function_call
      for response in responses
      if response.partial
      for part in response.content.parts
      if part.function_call
  ]
  final_calls = [
      part.function_call
      for part in responses[-1].content.parts
      if part.function_call
  ]
  assert [call.name for call in partial_calls] == ["alpha", "beta", "gamma"]
  assert [(call.name, call.args) for call in final_calls] == [
      ("alpha", {"a": 1}),
      ("beta", {"b": 2}),
      ("gamma", {"c": 3}),
  ]
  assert [call.id for call in final_calls] == [
      call.id for call in partial_calls
  ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deltas",
    [
        ("Use `<think>` tags.\n\n", _tagged_call("alpha")),
        ("# Heading <think>line1\nline2</think>\n    ", _tagged_call("alpha")),
    ],
    ids=["think_tag_in_inline_code", "think_block_across_lines_in_heading"],
)
async def test_streaming_quoted_think_tag_keeps_later_calls_streaming(
    mock_completion, lite_llm_instance, deltas
):
  """A quoted `<think>` tag or closed block does not hold back later calls."""
  mock_completion.return_value = iter(_text_stream(*deltas))

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]

  partial_calls = [
      part.function_call.name
      for response in responses
      if response.partial
      for part in response.content.parts
      if part.function_call
  ]
  final_calls = [
      part.function_call.name
      for part in responses[-1].content.parts
      if part.function_call
  ]
  assert partial_calls == ["alpha"]
  assert final_calls == ["alpha"]


@pytest.mark.asyncio
async def test_streaming_indented_think_block_keeps_code(
    mock_completion, lite_llm_instance
):
  """A `<think>` block on indented lines does not end streamed indented code."""
  mock_completion.return_value = iter(
      _text_stream(
          "Example:\n\n    <think>\n    thinking\n    </think>\n    ",
          _tagged_call("delete_file"),
      )
  )

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]

  assert not [
      part.function_call
      for response in responses
      for part in response.content.parts
      if part.function_call
  ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "deltas",
    [
        (
            '{"name": "alpha", "arguments": {"cmd": "`ls`"}}',
            "\n\n",
            _tagged_call("beta"),
        ),
        (_tagged_call("alpha"), '{"name": "beta", "arguments": {}}'),
    ],
    ids=["after_held_back_json_call", "bare_json_after_tagged_call"],
)
async def test_streaming_text_held_back_json_call_matches_unstreamed_parse(
    mock_completion, lite_llm_instance, deltas
):
  """Streamed text ends with the calls and text it has unstreamed."""
  mock_completion.return_value = iter(_text_stream(*deltas))
  unstreamed_content, unstreamed_calls = _split_message_content_and_tool_calls(
      {"role": "assistant", "content": "".join(deltas)}
  )

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]

  function_calls = [
      part.function_call.name
      for part in responses[-1].content.parts
      if part.function_call
  ]
  final_text = "".join(
      part.text for part in responses[-1].content.parts if part.text
  )
  assert function_calls == [call.function.name for call in unstreamed_calls]
  assert final_text == (unstreamed_content or "")


@pytest.mark.asyncio
async def test_streaming_held_back_call_survives_a_later_text_segment(
    mock_completion, lite_llm_instance
):
  """A segment whose only call was held back still ends as that call."""
  held_back = (
      '<tool_call>{"name": "test_function", "arguments": {"test_arg":'
      ' "`x`"}}</tool_call>'
  )
  mock_completion.return_value = iter(
      _text_stream(held_back) + _text_stream("Done.")
  )

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]

  function_calls = [
      (part.function_call.name, part.function_call.args)
      for response in responses
      if not response.partial
      for part in response.content.parts
      if part.function_call
  ]
  assert function_calls == [("test_function", {"test_arg": "`x`"})]


@pytest.mark.asyncio
async def test_streaming_model_response_chunk_keeps_its_tool_calls(
    mock_completion, lite_llm_instance, mock_response
):
  """A ModelResponse chunk in a stream keeps the tool calls in its message."""
  mock_completion.return_value = iter([mock_response])

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]

  final_parts = responses[-1].content.parts
  function_calls = [
      part.function_call for part in final_parts if part.function_call
  ]
  assert [(call.name, call.args) for call in function_calls] == [
      ("test_function", {"test_arg": "test_value"})
  ]
  assert "".join(part.text for part in final_parts if part.text) == (
      "Test response"
  )


@pytest.mark.asyncio
async def test_streaming_tool_call_complete_with_length_finish_reason(
    mock_completion, lite_llm_instance
):
  """Tests that complete tool calls with finish_reason='length' are yielded normally."""
  stream_chunks = [
      ModelResponseStream(
          choices=[
              StreamingChoices(
                  finish_reason=None,
                  delta=Delta(
                      role="assistant",
                      tool_calls=[
                          ChatCompletionDeltaToolCall(
                              type="function",
                              id="call_456",
                              function=Function(
                                  name="test_function",
                                  arguments='{"test_arg": "value"}',
                              ),
                              index=0,
                          )
                      ],
                  ),
              )
          ]
      ),
      ModelResponseStream(
          choices=[StreamingChoices(finish_reason="length", delta=Delta())]
      ),
  ]
  mock_completion.return_value = iter(stream_chunks)

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]

  assert len(responses) == 2
  final_response = responses[1]
  assert final_response.content.role == "model"
  assert len(final_response.content.parts) == 1

  function_call = final_response.content.parts[0].function_call
  assert function_call.name == "test_function"
  assert function_call.id == "call_456"
  assert function_call.args == {"test_arg": "value"}
  assert final_response.finish_reason == types.FinishReason.MAX_TOKENS
  assert final_response.error_code == types.FinishReason.MAX_TOKENS


@pytest.mark.asyncio
async def test_streaming_tool_call_repaired_with_length_finish_reason_warns_once(
    mock_completion, lite_llm_instance, caplog
):
  """Tests that repaired tool call arguments with finish_reason='length' warn only once."""
  stream_chunks = [
      ModelResponseStream(
          choices=[
              StreamingChoices(
                  finish_reason=None,
                  delta=Delta(
                      role="assistant",
                      tool_calls=[
                          ChatCompletionDeltaToolCall(
                              type="function",
                              id="call_456",
                              function=Function(
                                  name="test_function",
                                  arguments='{test_arg: "value"}',
                              ),
                              index=0,
                          )
                      ],
                  ),
              )
          ]
      ),
      ModelResponseStream(
          choices=[StreamingChoices(finish_reason="length", delta=Delta())]
      ),
  ]
  mock_completion.return_value = iter(stream_chunks)

  with caplog.at_level(logging.WARNING):
    responses = [
        response
        async for response in lite_llm_instance.generate_content_async(
            LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
        )
    ]

  assert len(responses) == 2
  final_response = responses[1]
  assert final_response.content.parts[0].function_call.args == {
      "test_arg": "value"
  }
  repair_warnings = [
      r
      for r in caplog.records
      if r.levelno == logging.WARNING and "Repaired" in r.message
  ]
  assert len(repair_warnings) == 1


@pytest.mark.asyncio
async def test_streaming_tool_call_repaired_with_tool_calls_finish_reason_warns_once(
    mock_completion, lite_llm_instance, caplog
):
  """Tests that repaired tool call arguments with finish_reason='tool_calls' warn only once."""
  stream_chunks = [
      ModelResponseStream(
          choices=[
              StreamingChoices(
                  finish_reason=None,
                  delta=Delta(
                      role="assistant",
                      tool_calls=[
                          ChatCompletionDeltaToolCall(
                              type="function",
                              id="call_456",
                              function=Function(
                                  name="test_function",
                                  arguments='{test_arg: "value"}',
                              ),
                              index=0,
                          )
                      ],
                  ),
              )
          ]
      ),
      ModelResponseStream(
          choices=[StreamingChoices(finish_reason="tool_calls", delta=Delta())]
      ),
  ]
  mock_completion.return_value = iter(stream_chunks)

  with caplog.at_level(logging.WARNING):
    responses = [
        response
        async for response in lite_llm_instance.generate_content_async(
            LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
        )
    ]

  assert len(responses) == 2
  final_response = responses[1]
  assert final_response.content.parts[0].function_call.args == {
      "test_arg": "value"
  }
  repair_warnings = [
      r
      for r in caplog.records
      if r.levelno == logging.WARNING and "Repaired" in r.message
  ]
  assert len(repair_warnings) == 1


@pytest.mark.asyncio
async def test_streaming_tool_call_malformed_arguments_is_refused(
    mock_completion, lite_llm_instance
):
  """Streamed args that do not parse are refused even on a clean finish_reason.

  LiteLLM substitutes "stop" when a provider ends a stream without sending a
  reason, so a clean-looking reason is no evidence the call arrived whole.
  """
  stream_chunks = [
      ModelResponseStream(
          choices=[
              StreamingChoices(
                  finish_reason=None,
                  delta=Delta(
                      role="assistant",
                      tool_calls=[
                          ChatCompletionDeltaToolCall(
                              type="function",
                              id="call_789",
                              function=Function(
                                  name="test_function",
                                  arguments='{"city":"unterminated',
                              ),
                              index=0,
                          )
                      ],
                  ),
              )
          ]
      ),
      ModelResponseStream(
          choices=[StreamingChoices(finish_reason="tool_calls", delta=Delta())]
      ),
  ]
  mock_completion.return_value = iter(stream_chunks)

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]

  assert len(responses) == 2
  final_response = responses[1]
  assert final_response.error_code == types.FinishReason.MALFORMED_FUNCTION_CALL
  # The tool must not run with arguments the model never finished sending.
  assert final_response.content is None


@pytest.mark.asyncio
async def test_streaming_tool_call_non_object_json_arguments_reports_malformed(
    mock_completion, lite_llm_instance
):
  """Streamed JSON arguments that decode to a non-object keep streamed text and drop tool call."""
  stream_chunks = [
      ModelResponseStream(
          choices=[
              StreamingChoices(
                  finish_reason=None,
                  delta=Delta(
                      role="assistant",
                      content="Looking that up.",
                      tool_calls=[
                          ChatCompletionDeltaToolCall(
                              type="function",
                              id="call_789",
                              function=Function(
                                  name="test_function",
                                  arguments='["test_arg", "test_value"]',
                              ),
                              index=0,
                          )
                      ],
                  ),
              )
          ]
      ),
      ModelResponseStream(
          choices=[StreamingChoices(finish_reason="tool_calls", delta=Delta())]
      ),
  ]
  mock_completion.return_value = iter(stream_chunks)

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]

  assert len(responses) == 3
  final_response = responses[-1]
  assert final_response.error_code == types.FinishReason.MALFORMED_FUNCTION_CALL
  assert (
      final_response.finish_reason == types.FinishReason.MALFORMED_FUNCTION_CALL
  )
  assert "test_function" in final_response.error_message
  assert [part.text for part in final_response.content.parts] == [
      "Looking that up."
  ]
  assert not any(part.function_call for part in final_response.content.parts)


@pytest.mark.asyncio
@pytest.mark.parametrize("arguments", _UNUSABLE_TOOL_CALL_ARGUMENTS)
async def test_streaming_tool_call_unusable_arguments_reports_malformed(
    arguments, mock_completion, lite_llm_instance
):
  """Streamed arguments no repair can turn into a function call are refused."""
  stream_chunks = [
      ModelResponseStream(
          choices=[
              StreamingChoices(
                  finish_reason=None,
                  delta=Delta(
                      role="assistant",
                      content="Looking that up.",
                      tool_calls=[
                          ChatCompletionDeltaToolCall(
                              type="function",
                              id="call_789",
                              function=Function(
                                  name="test_function",
                                  arguments=arguments,
                              ),
                              index=0,
                          )
                      ],
                  ),
              )
          ]
      ),
      ModelResponseStream(
          choices=[StreamingChoices(finish_reason="tool_calls", delta=Delta())]
      ),
  ]
  mock_completion.return_value = iter(stream_chunks)

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]

  final_response = responses[-1]
  assert final_response.error_code == types.FinishReason.MALFORMED_FUNCTION_CALL
  # The stream path refuses the call like any other unparseable arguments.
  assert final_response.content is None


@pytest.mark.asyncio
async def test_streaming_tool_call_non_object_json_arguments_with_length_reports_max_tokens(
    mock_completion, lite_llm_instance
):
  """Streamed non-object JSON arguments with finish_reason='length' keep streamed text."""
  stream_chunks = [
      ModelResponseStream(
          choices=[
              StreamingChoices(
                  finish_reason=None,
                  delta=Delta(
                      role="assistant",
                      content="Looking that up.",
                      tool_calls=[
                          ChatCompletionDeltaToolCall(
                              type="function",
                              id="call_789",
                              function=Function(
                                  name="test_function",
                                  arguments='["test_arg", "test_value"]',
                              ),
                              index=0,
                          )
                      ],
                  ),
              )
          ]
      ),
      ModelResponseStream(
          choices=[StreamingChoices(finish_reason="length", delta=Delta())]
      ),
  ]
  mock_completion.return_value = iter(stream_chunks)

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]

  assert len(responses) == 3
  final_response = responses[-1]
  assert final_response.error_code == types.FinishReason.MAX_TOKENS
  assert final_response.finish_reason == types.FinishReason.MAX_TOKENS
  assert "Maximum tokens reached" in final_response.error_message
  assert "test_function" in final_response.error_message
  assert [part.text for part in final_response.content.parts] == [
      "Looking that up."
  ]
  assert not any(part.function_call for part in final_response.content.parts)


@pytest.mark.asyncio
async def test_streaming_text_truncated_by_max_tokens(
    mock_completion, lite_llm_instance
):
  """Tests that text responses with finish_reason='length' set MAX_TOKENS error."""
  stream_chunks = [
      ModelResponseStream(
          choices=[
              StreamingChoices(
                  finish_reason=None,
                  delta=Delta(
                      role="assistant",
                      content="Hello, I am",
                  ),
              )
          ]
      ),
      ModelResponseStream(
          choices=[StreamingChoices(finish_reason="length", delta=Delta())]
      ),
  ]
  mock_completion.return_value = iter(stream_chunks)

  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user", parts=[types.Part.from_text(text="Say hello")]
          )
      ],
  )

  responses = [
      response
      async for response in lite_llm_instance.generate_content_async(
          llm_request, stream=True
      )
  ]

  partial_responses = [r for r in responses if r.partial]
  aggregated_responses = [r for r in responses if not r.partial]

  assert len(partial_responses) == 1
  assert len(aggregated_responses) == 1
  aggregated = aggregated_responses[0]
  assert aggregated.finish_reason == types.FinishReason.MAX_TOKENS
  assert aggregated.error_code == types.FinishReason.MAX_TOKENS
  assert "Maximum tokens reached" in aggregated.error_message


@pytest.mark.asyncio
async def test_get_completion_inputs_generation_params():
  # Test that generation_params are extracted and mapped correctly
  req = LlmRequest(
      contents=[
          types.Content(role="user", parts=[types.Part.from_text(text="hi")]),
      ],
      config=types.GenerateContentConfig(
          temperature=0.33,
          max_output_tokens=123,
          top_p=0.88,
          top_k=7,
          seed=42,
          stop_sequences=["foo", "bar"],
          presence_penalty=0.1,
          frequency_penalty=0.2,
      ),
  )

  _, _, _, generation_params, _ = await _get_completion_inputs(
      req, model="gpt-4o-mini"
  )
  assert generation_params["temperature"] == 0.33
  assert generation_params["max_completion_tokens"] == 123
  assert generation_params["top_p"] == 0.88
  assert generation_params["top_k"] == 7
  assert generation_params["seed"] == 42
  assert generation_params["stop"] == ["foo", "bar"]
  assert generation_params["presence_penalty"] == 0.1
  assert generation_params["frequency_penalty"] == 0.2
  # Should not include max_output_tokens
  assert "max_output_tokens" not in generation_params
  assert "stop_sequences" not in generation_params


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "thinking_level", "expected"),
    [
        (
            "anthropic/claude-sonnet-4-5",
            types.ThinkingLevel.MINIMAL,
            {"thinking": {"type": "enabled", "budget_tokens": 1024}},
        ),
        (
            "vertex_ai/claude-sonnet-4-5",
            types.ThinkingLevel.MINIMAL,
            {"thinking": {"type": "enabled", "budget_tokens": 1024}},
        ),
        (
            "anthropic/claude-opus-4-7",
            types.ThinkingLevel.MINIMAL,
            {"reasoning_effort": "minimal"},
        ),
        (
            "anthropic/claude-sonnet-4-6",
            types.ThinkingLevel.MINIMAL,
            {"reasoning_effort": "minimal"},
        ),
        (
            "gemini/gemini-2.5-flash",
            types.ThinkingLevel.MINIMAL,
            {"reasoning_effort": "minimal"},
        ),
        (
            "openai/o3-mini",
            types.ThinkingLevel.LOW,
            {"reasoning_effort": "low"},
        ),
        ("openai/o3-mini", types.ThinkingLevel.MINIMAL, None),
        ("openai/o4-mini", types.ThinkingLevel.MINIMAL, None),
        ("openai/gpt-5.4-mini", types.ThinkingLevel.MINIMAL, None),
        (
            "openai/gpt-5",
            types.ThinkingLevel.MINIMAL,
            {"reasoning_effort": "minimal"},
        ),
    ],
)
async def test_get_completion_inputs_maps_thinking_level_to_reasoning_effort(
    model: str,
    thinking_level: types.ThinkingLevel,
    expected: dict[str, object] | None,
) -> None:
  """Maps thinking_level to reasoning_effort or Anthropic's minimum budget."""
  req = LlmRequest(
      contents=[
          types.Content(role="user", parts=[types.Part.from_text(text="hi")]),
      ],
      config=types.GenerateContentConfig(
          thinking_config=types.ThinkingConfig(thinking_level=thinking_level),
      ),
  )

  _, _, _, generation_params, _ = await _get_completion_inputs(req, model=model)
  assert generation_params == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "thinking_budget", "expected"),
    [
        (
            "anthropic/claude-sonnet-4-5",
            2048,
            {"thinking": {"type": "enabled", "budget_tokens": 2048}},
        ),
        (
            "anthropic/claude-sonnet-4-5",
            512,
            {"thinking": {"type": "enabled", "budget_tokens": 1024}},
        ),
        (
            "vertex_ai/claude-sonnet-4-5",
            512,
            {"thinking": {"type": "enabled", "budget_tokens": 1024}},
        ),
        (
            "anthropic/claude-sonnet-4-5",
            0,
            {"thinking": {"type": "disabled"}},
        ),
        ("anthropic/claude-sonnet-4-5", -1, None),
        (
            "anthropic/claude-opus-4-7",
            2048,
            {"reasoning_effort": "medium"},
        ),
        (
            "gemini/gemini-2.5-flash",
            512,
            {"thinking": {"type": "enabled", "budget_tokens": 512}},
        ),
        (
            "gemini/gemini-2.5-flash",
            0,
            {"thinking": {"type": "enabled", "budget_tokens": 0}},
        ),
        (
            "vertex_ai/gemini-2.5-flash",
            0,
            {"thinking": {"type": "enabled", "budget_tokens": 0}},
        ),
        ("gemini/gemini-2.5-pro", 0, None),
        ("vertex_ai/gemini-2.5-pro", 0, None),
        (
            "gemini/gemini-2.5-pro",
            64,
            {"thinking": {"type": "enabled", "budget_tokens": 128}},
        ),
        (
            "gemini/gemini-2.5-flash-lite",
            100,
            {"thinking": {"type": "enabled", "budget_tokens": 512}},
        ),
        ("gemini/gemini-3-flash-preview", 1024, {"reasoning_effort": "low"}),
        ("gemini/gemini-3-flash-preview", 2048, {"reasoning_effort": "medium"}),
        ("gemini/gemini-3-flash-preview", 4096, {"reasoning_effort": "high"}),
        ("gemini/gemini-3-flash-preview", 0, {"reasoning_effort": "none"}),
        ("vertex_ai/gemini-3-flash-preview", 0, {"reasoning_effort": "none"}),
        ("gemini/gemini-flash-latest", 1024, {"reasoning_effort": "low"}),
        ("openai/o3-mini", 1024, {"reasoning_effort": "low"}),
        ("openai/o3-mini", 2048, {"reasoning_effort": "medium"}),
        ("openai/o3-mini", 4096, {"reasoning_effort": "high"}),
        ("openai/o3-mini", 0, None),
        ("openai/o3-mini", -1, None),
        ("openai/gpt-5", 2048, {"reasoning_effort": "medium"}),
        ("openai/gpt-5", 0, None),
        ("openai/gpt-5.1", 0, {"reasoning_effort": "none"}),
    ],
)
async def test_get_completion_inputs_maps_thinking_budget(
    model: str,
    thinking_budget: int,
    expected: dict[str, object] | None,
) -> None:
  """Maps thinking_budget to provider-supported thinking or reasoning_effort."""
  req = LlmRequest(
      contents=[
          types.Content(role="user", parts=[types.Part.from_text(text="hi")]),
      ],
      config=types.GenerateContentConfig(
          thinking_config=types.ThinkingConfig(thinking_budget=thinking_budget),
      ),
  )

  _, _, _, generation_params, _ = await _get_completion_inputs(req, model=model)
  assert generation_params == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "max_output_tokens", "thinking_config", "expected"),
    [
        (
            "anthropic/claude-sonnet-4-5",
            1500,
            types.ThinkingConfig(thinking_budget=2048),
            {
                "max_completion_tokens": 1500,
                "thinking": {"type": "enabled", "budget_tokens": 1499},
            },
        ),
        (
            "anthropic/claude-sonnet-4-5",
            1000,
            types.ThinkingConfig(thinking_budget=512),
            {"max_completion_tokens": 1000},
        ),
        (
            "anthropic/claude-sonnet-4-5",
            1000,
            types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL),
            {"max_completion_tokens": 1000},
        ),
        (
            "anthropic/claude-sonnet-4-5",
            1000,
            types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
            {"max_completion_tokens": 1000},
        ),
        (
            "anthropic/claude-sonnet-4-5",
            1500,
            types.ThinkingConfig(thinking_level=types.ThinkingLevel.MEDIUM),
            {
                "max_completion_tokens": 1500,
                "thinking": {"type": "enabled", "budget_tokens": 1499},
            },
        ),
        (
            "anthropic/claude-sonnet-4-5",
            1500,
            types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
            {
                "max_completion_tokens": 1500,
                "reasoning_effort": "low",
            },
        ),
        (
            "gemini/gemini-2.5-flash",
            1000,
            types.ThinkingConfig(thinking_budget=512),
            {
                "max_completion_tokens": 1000,
                "thinking": {"type": "enabled", "budget_tokens": 512},
            },
        ),
    ],
)
async def test_get_completion_inputs_caps_anthropic_thinking_budget(
    model: str,
    max_output_tokens: int,
    thinking_config: types.ThinkingConfig,
    expected: dict[str, object],
) -> None:
  """Caps Anthropic budget_tokens below max_completion_tokens."""
  req = LlmRequest(
      contents=[
          types.Content(role="user", parts=[types.Part.from_text(text="hi")]),
      ],
      config=types.GenerateContentConfig(
          max_output_tokens=max_output_tokens,
          thinking_config=thinking_config,
      ),
  )

  _, _, _, generation_params, _ = await _get_completion_inputs(req, model=model)
  assert generation_params == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "thinking_config",
    [
        types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
        types.ThinkingConfig(thinking_budget=2048),
        types.ThinkingConfig(thinking_budget=0),
    ],
)
async def test_get_completion_inputs_ignores_thinking_for_non_reasoning_model(
    thinking_config: types.ThinkingConfig,
) -> None:
  """Ignores thinking_config for models that do not support reasoning."""
  req = LlmRequest(
      contents=[
          types.Content(role="user", parts=[types.Part.from_text(text="hi")]),
      ],
      config=types.GenerateContentConfig(thinking_config=thinking_config),
  )

  _, _, _, generation_params, _ = await _get_completion_inputs(
      req, model="gpt-4o-mini"
  )
  assert generation_params is None


@pytest.mark.asyncio
async def test_get_completion_inputs_thinking_budget_zero_unmapped_model(
    mocker,
) -> None:
  """Returns None for thinking_budget=0 when get_model_info fails."""
  # Pin provider capabilities; litellm releases disagree on fireworks_ai's.
  mocker.patch.object(litellm, "supports_reasoning", return_value=True)
  mocker.patch.object(
      litellm,
      "get_supported_openai_params",
      return_value=["max_completion_tokens", "reasoning_effort"],
  )
  mocker.patch.object(
      litellm, "get_model_info", side_effect=Exception("model not mapped")
  )
  req = LlmRequest(
      contents=[
          types.Content(role="user", parts=[types.Part.from_text(text="hi")]),
      ],
      config=types.GenerateContentConfig(
          thinking_config=types.ThinkingConfig(thinking_budget=0),
      ),
  )

  _, _, _, generation_params, _ = await _get_completion_inputs(
      req, model="fireworks_ai/qwen3-8b"
  )
  assert generation_params is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "thinking_config"),
    [
        (
            "bedrock/moonshotai.kimi-k2-thinking",
            types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
        ),
        (
            "bedrock/moonshotai.kimi-k2-thinking",
            types.ThinkingConfig(thinking_budget=2048),
        ),
        (
            "minimax/MiniMax-M2.1",
            types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
        ),
    ],
)
async def test_get_completion_inputs_ignores_unsupported_reasoning_params(
    model: str,
    thinking_config: types.ThinkingConfig,
) -> None:
  """Omits reasoning parameters when the provider does not support them."""
  req = LlmRequest(
      contents=[
          types.Content(role="user", parts=[types.Part.from_text(text="hi")]),
      ],
      config=types.GenerateContentConfig(thinking_config=thinking_config),
  )

  _, _, _, generation_params, _ = await _get_completion_inputs(req, model=model)
  assert generation_params is None


@pytest.mark.asyncio
async def test_get_completion_inputs_minimal_level_without_anthropic_thinking(
    mocker: MockerFixture,
) -> None:
  """Omits thinking for a minimal level when the Claude route lacks it."""
  # Pin provider capabilities; litellm releases disagree on Bedrock GovCloud's.
  mocker.patch.object(litellm, "supports_reasoning", return_value=True)
  mocker.patch.object(
      litellm,
      "get_supported_openai_params",
      return_value=[
          "max_completion_tokens",
          "temperature",
          "reasoning_effort",
      ],
  )
  mocker.patch.object(litellm, "get_model_info", return_value=None)
  req = LlmRequest(
      contents=[
          types.Content(role="user", parts=[types.Part.from_text(text="hi")]),
      ],
      config=types.GenerateContentConfig(
          thinking_config=types.ThinkingConfig(
              thinking_level=types.ThinkingLevel.MINIMAL
          ),
      ),
  )

  _, _, _, generation_params, _ = await _get_completion_inputs(
      req, model="bedrock/us-gov-east-1/claude-sonnet-4-5-20250929-v1:0"
  )
  assert generation_params is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "model",
        "constructor_kwargs",
        "thinking_config",
        "expected_key",
        "expected_val",
        "absent_key",
    ),
    [
        (
            "gemini/gemini-2.5-flash",
            {"reasoning_effort": "high"},
            types.ThinkingConfig(thinking_budget=2048),
            "thinking",
            {"type": "enabled", "budget_tokens": 2048},
            "reasoning_effort",
        ),
        (
            "anthropic/claude-sonnet-4-5",
            {"thinking": {"type": "enabled", "budget_tokens": 4096}},
            types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
            "reasoning_effort",
            "low",
            "thinking",
        ),
        (
            "openai/o3-mini",
            {"reasoning_effort": "high"},
            types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
            "reasoning_effort",
            "low",
            "thinking",
        ),
        (
            "anthropic/claude-sonnet-4-5",
            {"reasoning_effort": "high"},
            types.ThinkingConfig(include_thoughts=True),
            "reasoning_effort",
            "high",
            "thinking",
        ),
        (
            "gemini/gemini-2.5-flash",
            {"thinking": {"type": "enabled", "budget_tokens": 4096}},
            types.ThinkingConfig(include_thoughts=True),
            "thinking",
            {"type": "enabled", "budget_tokens": 4096},
            "reasoning_effort",
        ),
        (
            "gemini/gemini-2.5-flash",
            {"reasoning_effort": "high"},
            types.ThinkingConfig(include_thoughts=False),
            "reasoning_effort",
            "high",
            "thinking",
        ),
    ],
)
async def test_generate_content_async_thinking_config_overrides_init(
    mock_acompletion: AsyncMock,
    mock_client: MockLLMClient,
    model: str,
    constructor_kwargs: dict[str, object],
    thinking_config: types.ThinkingConfig,
    expected_key: str,
    expected_val: object,
    absent_key: str,
) -> None:
  """Request thinking level or budget overrides constructor reasoning kwargs."""
  llm = LiteLlm(model=model, llm_client=mock_client, **constructor_kwargs)
  req = LlmRequest(
      contents=[
          types.Content(role="user", parts=[types.Part.from_text(text="hi")]),
      ],
      config=types.GenerateContentConfig(thinking_config=thinking_config),
  )

  async for _ in llm.generate_content_async(req):
    pass

  _, kwargs = mock_acompletion.call_args
  assert kwargs[expected_key] == expected_val
  assert absent_key not in kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "constructor_kwargs",
        "config",
        "expected_thinking",
        "expected_effort",
    ),
    [
        (
            {"max_tokens": 1000},
            types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(thinking_budget=512),
            ),
            None,
            None,
        ),
        (
            {"max_tokens": 1000},
            types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(
                    thinking_level=types.ThinkingLevel.LOW
                ),
            ),
            None,
            None,
        ),
        (
            {"max_tokens": 1500},
            types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(thinking_budget=2048),
            ),
            {"type": "enabled", "budget_tokens": 1499},
            None,
        ),
        (
            {"max_completion_tokens": 1500},
            types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(
                    thinking_level=types.ThinkingLevel.MEDIUM
                ),
            ),
            {"type": "enabled", "budget_tokens": 1499},
            None,
        ),
        (
            {"max_tokens": 1000},
            types.GenerateContentConfig(
                max_output_tokens=3000,
                thinking_config=types.ThinkingConfig(thinking_budget=2048),
            ),
            {"type": "enabled", "budget_tokens": 2048},
            None,
        ),
    ],
)
async def test_generate_content_async_caps_anthropic_with_init_max_tokens(
    mock_acompletion: AsyncMock,
    mock_client: MockLLMClient,
    constructor_kwargs: dict[str, object],
    config: types.GenerateContentConfig,
    expected_thinking: dict[str, object] | None,
    expected_effort: str | None,
) -> None:
  """Caps or omits Anthropic thinking using constructor max_tokens fallback."""
  llm = LiteLlm(
      model="anthropic/claude-sonnet-4-5",
      llm_client=mock_client,
      **constructor_kwargs,
  )
  req = LlmRequest(
      contents=[
          types.Content(role="user", parts=[types.Part.from_text(text="hi")]),
      ],
      config=config,
  )

  async for _ in llm.generate_content_async(req):
    pass

  _, kwargs = mock_acompletion.call_args
  assert kwargs.get("thinking") == expected_thinking
  assert kwargs.get("reasoning_effort") == expected_effort


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("temperature", "thinking_config", "expected"),
    [
        (
            0.5,
            types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
            {"reasoning_effort": "low"},
        ),
        (
            0.5,
            types.ThinkingConfig(thinking_budget=2048),
            {"thinking": {"type": "enabled", "budget_tokens": 2048}},
        ),
        (
            1.0,
            types.ThinkingConfig(thinking_budget=2048),
            {
                "temperature": 1.0,
                "thinking": {"type": "enabled", "budget_tokens": 2048},
            },
        ),
        (
            0.5,
            types.ThinkingConfig(thinking_budget=0),
            {
                "temperature": 0.5,
                "thinking": {"type": "disabled"},
            },
        ),
    ],
)
async def test_get_completion_inputs_anthropic_thinking_temperature(
    temperature: float,
    thinking_config: types.ThinkingConfig,
    expected: dict[str, object],
) -> None:
  """Drops non-unit temperature on Anthropic when thinking is enabled."""
  req = LlmRequest(
      contents=[
          types.Content(role="user", parts=[types.Part.from_text(text="hi")]),
      ],
      config=types.GenerateContentConfig(
          temperature=temperature,
          thinking_config=thinking_config,
      ),
  )

  _, _, _, generation_params, _ = await _get_completion_inputs(
      req, model="anthropic/claude-sonnet-4-5"
  )
  assert generation_params == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("top_p", "thinking_budget", "expected"),
    [
        (
            0.5,
            2048,
            {"thinking": {"type": "enabled", "budget_tokens": 2048}},
        ),
        (
            0.96,
            2048,
            {
                "top_p": 0.96,
                "thinking": {"type": "enabled", "budget_tokens": 2048},
            },
        ),
        (
            0.5,
            0,
            {"top_p": 0.5, "top_k": 40.0, "thinking": {"type": "disabled"}},
        ),
    ],
)
async def test_get_completion_inputs_anthropic_thinking_drops_top_k_top_p(
    top_p: float,
    thinking_budget: int,
    expected: dict[str, object],
) -> None:
  """Drops top_k and top_p below 0.95 on Anthropic when thinking is enabled."""
  req = LlmRequest(
      contents=[
          types.Content(role="user", parts=[types.Part.from_text(text="hi")]),
      ],
      config=types.GenerateContentConfig(
          top_k=40,
          top_p=top_p,
          thinking_config=types.ThinkingConfig(thinking_budget=thinking_budget),
      ),
  )

  _, _, _, generation_params, _ = await _get_completion_inputs(
      req, model="anthropic/claude-sonnet-4-5"
  )
  assert generation_params == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("constructor_kwargs", "expected_temperature", "expected_top_k"),
    [
        ({"reasoning_effort": "none"}, 0.5, 40.0),
        ({"reasoning_effort": "low"}, None, None),
    ],
)
async def test_generate_content_async_anthropic_thinking_sampling_params(
    mock_acompletion: AsyncMock,
    mock_client: MockLLMClient,
    constructor_kwargs: dict[str, object],
    expected_temperature: float | None,
    expected_top_k: float | None,
) -> None:
  """Drops sampling params only when reasoning_effort enables thinking."""
  llm = LiteLlm(
      model="anthropic/claude-sonnet-4-5",
      llm_client=mock_client,
      **constructor_kwargs,
  )
  req = LlmRequest(
      contents=[
          types.Content(role="user", parts=[types.Part.from_text(text="hi")]),
      ],
      config=types.GenerateContentConfig(temperature=0.5, top_k=40),
  )

  async for _ in llm.generate_content_async(req):
    pass

  _, kwargs = mock_acompletion.call_args
  assert kwargs.get("temperature") == expected_temperature
  assert kwargs.get("top_k") == expected_top_k


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "custom_llm_provider", "thinking_config", "expected"),
    [
        (
            "deepseek-reasoner",
            "deepseek",
            types.ThinkingConfig(thinking_level=types.ThinkingLevel.LOW),
            {"reasoning_effort": "low"},
        ),
        (
            "claude-sonnet-4-5",
            "anthropic",
            types.ThinkingConfig(thinking_budget=512),
            {"thinking": {"type": "enabled", "budget_tokens": 1024}},
        ),
    ],
)
async def test_get_completion_inputs_thinking_uses_custom_llm_provider(
    model: str,
    custom_llm_provider: str,
    thinking_config: types.ThinkingConfig,
    expected: dict[str, object],
) -> None:
  """Forwards custom_llm_provider to LiteLLM reasoning capability lookups."""
  req = LlmRequest(
      contents=[
          types.Content(role="user", parts=[types.Part.from_text(text="hi")]),
      ],
      config=types.GenerateContentConfig(thinking_config=thinking_config),
  )

  _, _, _, generation_params, _ = await _get_completion_inputs(
      req,
      model=model,
      custom_llm_provider=custom_llm_provider,
  )
  assert generation_params == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "thinking_config", "expected"),
    [
        (
            "gemini/gemini-2.5-flash",
            types.ThinkingConfig(include_thoughts=True),
            {"thinking": {"type": "enabled"}},
        ),
        (
            "gemini/gemini-2.5-flash",
            types.ThinkingConfig(include_thoughts=False),
            {"thinking": {"type": "disabled"}},
        ),
        (
            "gemini/gemini-3-flash-preview",
            types.ThinkingConfig(include_thoughts=True),
            None,
        ),
        (
            "openai/o3-mini",
            types.ThinkingConfig(include_thoughts=True),
            None,
        ),
        (
            "anthropic/claude-sonnet-4-5",
            types.ThinkingConfig(include_thoughts=True),
            {"thinking": {"type": "enabled", "budget_tokens": 1024}},
        ),
        (
            "anthropic/claude-opus-4-7",
            types.ThinkingConfig(include_thoughts=True),
            {"thinking": {"type": "adaptive"}},
        ),
    ],
)
async def test_get_completion_inputs_maps_include_thoughts(
    model: str,
    thinking_config: types.ThinkingConfig,
    expected: dict[str, object] | None,
) -> None:
  """Maps include_thoughts when no explicit level or budget is set."""
  req = LlmRequest(
      contents=[
          types.Content(role="user", parts=[types.Part.from_text(text="hi")]),
      ],
      config=types.GenerateContentConfig(thinking_config=thinking_config),
  )

  _, _, _, generation_params, _ = await _get_completion_inputs(req, model=model)
  assert generation_params == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model",
    [
        "gemini/gemini-4-hydrogen",
        "vertex_ai/gemini-4-hydrogen",
        "litellm_proxy/vertex_ai/gemini-4-hydrogen",
        "openrouter/google/gemini-4-hydrogen",
        "openrouter/google/gemini-4-hydrogen:online",
        "vertex_ai/projects/my-project/locations/global/publishers/google/models/gemini-4-hydrogen",
        "projects/my-project/locations/global/publishers/google/models/gemini-4-hydrogen",
        "gemini/gemini-5-pro",
    ],
)
@pytest.mark.parametrize(
    ("thinking_config", "expected"),
    [
        (
            types.ThinkingConfig(thinking_budget=512),
            {"reasoning_effort": "low"},
        ),
        (
            types.ThinkingConfig(thinking_budget=2048),
            {"reasoning_effort": "medium"},
        ),
        (
            types.ThinkingConfig(thinking_budget=4096),
            {"reasoning_effort": "high"},
        ),
        (types.ThinkingConfig(thinking_budget=0), {"reasoning_effort": "none"}),
        (types.ThinkingConfig(include_thoughts=True), None),
    ],
)
async def test_get_completion_inputs_gemini_4_and_later_model_shapes(
    mocker,
    model: str,
    thinking_config: types.ThinkingConfig,
    expected: dict[str, object] | None,
) -> None:
  """Treats Gemini 4+ across provider and path shapes as Gemini 3 or newer."""
  mocker.patch.object(litellm, "supports_reasoning", return_value=True)
  mocker.patch.object(
      litellm,
      "get_supported_openai_params",
      return_value=["reasoning_effort", "thinking"],
  )
  mocker.patch.object(litellm, "get_model_info", return_value=None)
  req = LlmRequest(
      contents=[
          types.Content(role="user", parts=[types.Part.from_text(text="hi")]),
      ],
      config=types.GenerateContentConfig(thinking_config=thinking_config),
  )

  _, _, _, generation_params, _ = await _get_completion_inputs(req, model=model)
  assert generation_params == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_generate_content_async_include_thoughts_false(
    mock_acompletion: AsyncMock,
    mock_completion: Mock,
    mock_client: MockLLMClient,
    stream: bool,
) -> None:
  """Omits all thought parts from a text turn when include_thoughts is False."""
  mock_acompletion.return_value = ModelResponse(
      model="anthropic/claude-sonnet-4-5",
      choices=[
          Choices(
              finish_reason="stop",
              message=ChatCompletionAssistantMessage(
                  role="assistant",
                  content="final answer",
                  thinking_blocks=[{
                      "type": "thinking",
                      "thinking": "hidden reasoning",
                      "signature": "c2lnX2E=",
                  }],
              ),
          )
      ],
  )
  mock_completion.return_value = [
      ModelResponseStream(
          model="anthropic/claude-sonnet-4-5",
          choices=[
              StreamingChoices(
                  finish_reason=None,
                  delta=Delta(
                      role="assistant",
                      thinking_blocks=[{
                          "type": "thinking",
                          "thinking": "hidden reasoning",
                          "signature": "c2lnX2E=",
                      }],
                  ),
              )
          ],
      ),
      ModelResponseStream(
          model="anthropic/claude-sonnet-4-5",
          choices=[
              StreamingChoices(
                  finish_reason=None,
                  delta=Delta(role="assistant", content="final answer"),
              )
          ],
      ),
      _streamed_finish_chunk(),
  ]
  llm = LiteLlm(model="anthropic/claude-sonnet-4-5", llm_client=mock_client)
  req = LlmRequest(
      contents=[
          types.Content(role="user", parts=[types.Part.from_text(text="hi")]),
      ],
      config=types.GenerateContentConfig(
          thinking_config=types.ThinkingConfig(
              thinking_budget=2048,
              include_thoughts=False,
          ),
      ),
  )

  responses = [r async for r in llm.generate_content_async(req, stream=stream)]
  assert not any(
      r.partial and any(p.thought for p in r.content.parts or [])
      for r in responses
      if r.content
  )
  final_response = responses[-1]
  assert final_response.content is not None
  assert final_response.content.parts is not None
  parts = final_response.content.parts
  assert len(parts) == 1
  assert parts[0].text == "final answer"
  assert not parts[0].thought


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_include_thoughts_false_keeps_signed_tool_loop_thinking(
    mock_acompletion: AsyncMock,
    mock_completion: Mock,
    mock_client: MockLLMClient,
    stream: bool,
) -> None:
  """Keeps signed tool-call thinking when include_thoughts is False."""
  thinking_block = {
      "type": "thinking",
      "thinking": "check weather",
      "signature": "c2lnX2E=",
  }
  mock_acompletion.side_effect = [
      ModelResponse(
          model="anthropic/claude-sonnet-4-5",
          choices=[
              Choices(
                  finish_reason="tool_calls",
                  message=ChatCompletionAssistantMessage(
                      role="assistant",
                      content=None,
                      thinking_blocks=[thinking_block],
                      tool_calls=[
                          ChatCompletionMessageToolCall(
                              type="function",
                              id="call_1",
                              function=Function(
                                  name="get_weather",
                                  arguments='{"city": "Paris"}',
                              ),
                          )
                      ],
                  ),
              )
          ],
      ),
      ModelResponse(
          model="anthropic/claude-sonnet-4-5",
          choices=[
              Choices(
                  finish_reason="stop",
                  message=ChatCompletionAssistantMessage(
                      role="assistant",
                      content="Sunny in Paris",
                  ),
              )
          ],
      ),
  ]
  mock_completion.side_effect = [
      [
          ModelResponseStream(
              model="anthropic/claude-sonnet-4-5",
              choices=[
                  StreamingChoices(
                      finish_reason=None,
                      delta=Delta(
                          role="assistant",
                          thinking_blocks=[
                              {"type": "thinking", "thinking": "check "},
                          ],
                      ),
                  )
              ],
          ),
          ModelResponseStream(
              model="anthropic/claude-sonnet-4-5",
              choices=[
                  StreamingChoices(
                      finish_reason=None,
                      delta=Delta(
                          thinking_blocks=[
                              {"type": "thinking", "thinking": "weather"},
                          ],
                      ),
                  )
              ],
          ),
          ModelResponseStream(
              model="anthropic/claude-sonnet-4-5",
              choices=[
                  StreamingChoices(
                      finish_reason=None,
                      delta=Delta(
                          thinking_blocks=[
                              {
                                  "type": "thinking",
                                  "thinking": "",
                                  "signature": "c2lnX2E=",
                              },
                          ],
                      ),
                  )
              ],
          ),
          _streamed_tool_call_chunk(
              index=0,
              call_id="call_1",
              name="get_weather",
              arguments='{"city": "Paris"}',
          ),
          _streamed_finish_chunk("tool_calls"),
      ],
      [
          ModelResponseStream(
              model="anthropic/claude-sonnet-4-5",
              choices=[
                  StreamingChoices(
                      finish_reason=None,
                      delta=Delta(role="assistant", content="Sunny in Paris"),
                  )
              ],
          ),
          _streamed_finish_chunk(),
      ],
  ]

  llm = LiteLlm(model="anthropic/claude-sonnet-4-5", llm_client=mock_client)
  thinking_config = types.ThinkingConfig(
      thinking_budget=2048,
      include_thoughts=False,
  )
  user_content = types.Content(
      role="user",
      parts=[types.Part.from_text(text="Weather in Paris?")],
  )
  turn1_req = LlmRequest(
      contents=[user_content],
      config=types.GenerateContentConfig(thinking_config=thinking_config),
  )

  turn1_responses = [
      r async for r in llm.generate_content_async(turn1_req, stream=stream)
  ]
  assert not any(
      r.partial and any(p.thought for p in r.content.parts or [])
      for r in turn1_responses
      if r.content
  )
  turn1_content = turn1_responses[-1].content
  assert turn1_content is not None
  assert turn1_content.parts is not None
  assert [p.thought_signature for p in turn1_content.parts if p.thought] == [
      b"sig_a"
  ]

  tool_response_part = types.Part.from_function_response(
      name="get_weather",
      response={"weather": "sunny"},
  )
  assert tool_response_part.function_response is not None
  tool_response_part.function_response.id = "call_1"
  turn2_req = LlmRequest(
      contents=[
          user_content,
          turn1_content,
          types.Content(role="user", parts=[tool_response_part]),
      ],
      config=types.GenerateContentConfig(thinking_config=thinking_config),
  )

  turn2_responses = [
      r async for r in llm.generate_content_async(turn2_req, stream=stream)
  ]
  assert turn2_responses[-1].content is not None
  call_kwargs = (
      mock_completion if stream else mock_acompletion
  ).call_args.kwargs
  assistant_msg = call_kwargs["messages"][1]
  assert assistant_msg["thinking_blocks"] == [thinking_block]
  assert assistant_msg["tool_calls"][0]["function"]["name"] == "get_weather"


@pytest.mark.asyncio
async def test_get_completion_inputs_empty_generation_params():
  # Test that generation_params is None when no generation parameters are set
  req = LlmRequest(
      contents=[
          types.Content(role="user", parts=[types.Part.from_text(text="hi")]),
      ],
      config=types.GenerateContentConfig(),
  )

  _, _, _, generation_params, _ = await _get_completion_inputs(
      req, model="gpt-4o-mini"
  )
  assert generation_params is None


@pytest.mark.asyncio
async def test_get_completion_inputs_minimal_config():
  # Test that generation_params is None when config has no generation parameters
  req = LlmRequest(
      contents=[
          types.Content(role="user", parts=[types.Part.from_text(text="hi")]),
      ],
      config=types.GenerateContentConfig(
          system_instruction="test instruction"  # Non-generation parameter
      ),
  )

  _, _, _, generation_params, _ = await _get_completion_inputs(
      req, model="gpt-4o-mini"
  )
  assert generation_params is None


@pytest.mark.asyncio
async def test_get_completion_inputs_partial_generation_params():
  # Test that generation_params is correctly built even with only some parameters
  req = LlmRequest(
      contents=[
          types.Content(role="user", parts=[types.Part.from_text(text="hi")]),
      ],
      config=types.GenerateContentConfig(
          temperature=0.7,
          # Only temperature is set, others are None/default
      ),
  )

  _, _, _, generation_params, _ = await _get_completion_inputs(
      req, model="gpt-4o-mini"
  )
  assert generation_params is not None
  assert generation_params["temperature"] == 0.7
  # Should only contain the temperature parameter
  assert len(generation_params) == 1


def test_function_declaration_to_tool_param_edge_cases():
  """Test edge cases for function declaration conversion that caused the original bug."""
  from google.adk.models.lite_llm import _function_declaration_to_tool_param

  # Test function with None parameters (the original bug scenario)
  func_decl = types.FunctionDeclaration(
      name="test_function_none_params",
      description="Function with None parameters",
      parameters=None,
  )
  result = _function_declaration_to_tool_param(func_decl)
  expected = {
      "type": "function",
      "function": {
          "name": "test_function_none_params",
          "description": "Function with None parameters",
          "parameters": {
              "type": "object",
              "properties": {},
          },
      },
  }
  assert result == expected

  # Verify no 'required' field is added when parameters is None
  assert "required" not in result["function"]["parameters"]


@pytest.mark.parametrize(
    "usage, expected_tokens",
    [
        ({"prompt_tokens_details": {"cached_tokens": 123}}, 123),
        (
            {
                "prompt_tokens_details": [
                    {"cached_tokens": 50},
                    {"cached_tokens": 25},
                ]
            },
            75,
        ),
        ({"cached_prompt_tokens": 45}, 45),
        ({"cached_tokens": 67}, 67),
        ({"prompt_tokens": 100}, 0),
        ({}, 0),
        ("not a dict", 0),
        (None, 0),
        ({"prompt_tokens_details": {"cached_tokens": "not a number"}}, 0),
        (json.dumps({"cached_tokens": 89}), 89),
        (json.dumps({"some_key": "some_value"}), 0),
    ],
)
def test_extract_cached_prompt_tokens(usage, expected_tokens):
  from google.adk.models.lite_llm import _extract_cached_prompt_tokens

  assert _extract_cached_prompt_tokens(usage) == expected_tokens


def test_gemini_via_litellm_warning(monkeypatch):
  """Test that Gemini via LiteLLM shows warning."""
  # Ensure environment variable is not set
  monkeypatch.delenv("ADK_SUPPRESS_GEMINI_LITELLM_WARNINGS", raising=False)
  with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    # Test with Google AI Studio Gemini via LiteLLM
    LiteLlm(model="gemini/gemini-2.5-pro-exp-03-25")
    assert len(w) == 1
    assert issubclass(w[0].category, UserWarning)
    assert "[GEMINI_VIA_LITELLM]" in str(w[0].message)
    assert "better performance" in str(w[0].message)
    assert "gemini-2.5-pro-exp-03-25" in str(w[0].message)
    assert "ADK_SUPPRESS_GEMINI_LITELLM_WARNINGS" in str(w[0].message)


def test_gemini_via_litellm_warning_vertex_ai(monkeypatch):
  """Test that Vertex AI Gemini via LiteLLM shows warning."""
  # Ensure environment variable is not set
  monkeypatch.delenv("ADK_SUPPRESS_GEMINI_LITELLM_WARNINGS", raising=False)
  with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    # Test with Vertex AI Gemini via LiteLLM
    LiteLlm(model="vertex_ai/gemini-2.5-flash")
    assert len(w) == 1
    assert issubclass(w[0].category, UserWarning)
    assert "[GEMINI_VIA_LITELLM]" in str(w[0].message)
    assert "vertex_ai/gemini-2.5-flash" in str(w[0].message)


def test_gemini_via_litellm_warning_suppressed(monkeypatch):
  """Test that Gemini via LiteLLM warning can be suppressed."""
  monkeypatch.setenv("ADK_SUPPRESS_GEMINI_LITELLM_WARNINGS", "true")
  with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    LiteLlm(model="gemini/gemini-2.5-pro-exp-03-25")
    assert len(w) == 0


def test_non_gemini_litellm_no_warning():
  """Test that non-Gemini models via LiteLLM don't show warning."""
  with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    # Test with non-Gemini model
    LiteLlm(model="openai/gpt-4o")
    assert len(w) == 0


def test_proxied_gemini_litellm_no_warning():
  """Test that proxied Gemini models via LiteLLM don't show warning."""
  with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    # Test with proxied Gemini model
    LiteLlm(model="litellm_proxy/vertex_ai/gemini-2.5-flash")
    assert len(w) == 0


@pytest.mark.parametrize(
    "finish_reason,response_content,expected_content,has_tool_calls",
    [
        ("length", "Test response", "Test response", False),
        ("stop", "Complete response", "Complete response", False),
        (
            "tool_calls",
            "",
            "",
            True,
        ),
        ("content_filter", "", "", False),
    ],
    ids=["length", "stop", "tool_calls", "content_filter"],
)
@pytest.mark.asyncio
async def test_finish_reason_propagation(
    mock_acompletion,
    lite_llm_instance,
    finish_reason,
    response_content,
    expected_content,
    has_tool_calls,
):
  """Test that finish_reason is properly propagated from LiteLLM response."""
  tool_calls = None
  if has_tool_calls:
    tool_calls = [
        ChatCompletionMessageToolCall(
            type="function",
            id="test_id",
            function=Function(
                name="test_function",
                arguments='{"arg": "value"}',
            ),
        )
    ]

  mock_response = ModelResponse(
      choices=[
          Choices(
              message=ChatCompletionAssistantMessage(
                  role="assistant",
                  content=response_content,
                  tool_calls=tool_calls,
              ),
              finish_reason=finish_reason,
          )
      ]
  )
  mock_acompletion.return_value = mock_response

  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user", parts=[types.Part.from_text(text="Test prompt")]
          )
      ],
  )

  async for response in lite_llm_instance.generate_content_async(llm_request):
    assert response.content.role == "model"
    # Verify finish_reason is mapped to FinishReason enum
    assert isinstance(response.finish_reason, types.FinishReason)
    # Verify correct enum mapping using the actual mapping from lite_llm
    assert response.finish_reason == _FINISH_REASON_MAPPING[finish_reason]
    if expected_content:
      assert response.content.parts[0].text == expected_content
    if has_tool_calls:
      assert len(response.content.parts) > 0
      assert response.content.parts[-1].function_call.name == "test_function"

  mock_acompletion.assert_called_once()


def test_model_response_to_generate_content_response_no_message_with_finish_reason():
  """Test response with no message but finish_reason returns empty LlmResponse.

  When a turn ends with tool calls and no final message, we should return an
  empty LlmResponse instead of raising ValueError.
  """
  response = ModelResponse(
      model="test_model",
      choices=[{
          "finish_reason": "tool_calls",
          # message is missing/None
      }],
      usage={
          "prompt_tokens": 10,
          "completion_tokens": 5,
          "total_tokens": 15,
      },
  )
  # Force message to be None to guarantee hitting the else branch
  response.choices[0].message = None

  llm_response = _model_response_to_generate_content_response(response)

  # Should return empty LlmResponse, not raise ValueError
  assert llm_response.content is not None
  assert llm_response.content.role == "model"
  assert len(llm_response.content.parts) == 0
  # tool_calls maps to STOP
  assert llm_response.finish_reason == types.FinishReason.STOP
  assert llm_response.usage_metadata is not None
  assert llm_response.usage_metadata.prompt_token_count == 10
  assert llm_response.usage_metadata.candidates_token_count == 5
  assert llm_response.model_version == "test_model"


def test_model_response_to_generate_content_response_no_message_no_finish_reason():
  """Test response with no message and no finish_reason returns empty LlmResponse."""
  response = ModelResponse(
      model="test_model",
      choices=[{
          # Both message and finish_reason are missing
      }],
  )
  # Force message to be None to guarantee hitting the else branch
  response.choices[0].message = None

  llm_response = _model_response_to_generate_content_response(response)

  # Should return empty LlmResponse, not raise ValueError
  assert llm_response.content is not None
  assert llm_response.content.role == "model"
  assert len(llm_response.content.parts) == 0
  # finish_reason may be None or have a default value - the important thing
  # is that we don't raise ValueError
  assert llm_response.model_version == "test_model"


def test_model_response_to_generate_content_response_empty_message_dict():
  """Test response with empty message dict returns empty LlmResponse."""
  response = ModelResponse(
      model="test_model",
      choices=[{
          "message": {},  # Empty dict is falsy
          "finish_reason": "stop",
      }],
      usage={
          "prompt_tokens": 5,
          "completion_tokens": 3,
          "total_tokens": 8,
      },
  )
  # Ensure we test the parsing of an empty message dictionary rather than None.

  llm_response = _model_response_to_generate_content_response(response)

  # Should return empty LlmResponse, not raise ValueError
  assert llm_response.content is not None
  assert llm_response.content.role == "model"
  assert len(llm_response.content.parts) == 0
  assert llm_response.finish_reason == types.FinishReason.STOP
  assert llm_response.usage_metadata is not None


@pytest.mark.parametrize("finish_reason", ["tool_calls", "end_turn"])
def test_model_response_to_generate_content_response_malformed_tool_call(
    finish_reason,
):
  """A provider reason that explains nothing keeps the malformed verdict."""
  response = ModelResponse(
      model="test_model",
      choices=[{
          "finish_reason": finish_reason,
          "message": {
              "role": "assistant",
              "content": None,
              "tool_calls": [{
                  "type": "function",
                  "id": "call_1",
                  "function": {
                      "name": "test_function",
                      "arguments": '{"test_arg": "unterminated',
                  },
              }],
          },
      }],
  )

  llm_response = _model_response_to_generate_content_response(response)

  assert (
      llm_response.finish_reason == types.FinishReason.MALFORMED_FUNCTION_CALL
  )
  assert llm_response.error_code == types.FinishReason.MALFORMED_FUNCTION_CALL
  assert not llm_response.content.parts


@pytest.mark.parametrize(
    ("finish_reason", "expected", "expected_message"),
    [
        ("length", types.FinishReason.MAX_TOKENS, "Maximum tokens reached"),
        ("content_filter", types.FinishReason.SAFETY, "Finished with SAFETY"),
    ],
)
def test_model_response_to_generate_content_response_provider_end_reason(
    finish_reason, expected, expected_message
):
  """A provider that ended the response early explains the bad arguments."""
  response = ModelResponse(
      model="test_model",
      choices=[{
          "finish_reason": finish_reason,
          "message": {
              "role": "assistant",
              "content": None,
              "tool_calls": [{
                  "type": "function",
                  "id": "call_1",
                  "function": {
                      "name": "test_function",
                      "arguments": '{"test_arg": "unterminated',
                  },
              }],
          },
      }],
  )

  llm_response = _model_response_to_generate_content_response(response)

  assert llm_response.finish_reason == expected
  assert llm_response.error_code == expected
  assert llm_response.error_message == (
      f"{expected_message}. Arguments for the following function calls were"
      " not a valid JSON object: test_function"
  )


def test_model_response_to_generate_content_response_safety_finish_reason():
  """Test that SAFETY finish reason sets error_code and error_message."""
  response = ModelResponse(
      model="test_model",
      choices=[{
          "finish_reason": "content_filter",
      }],
  )
  # Force message to be None to guarantee hitting the else branch
  response.choices[0].message = None

  llm_response = _model_response_to_generate_content_response(response)

  assert llm_response.finish_reason == types.FinishReason.SAFETY
  assert llm_response.error_code == types.FinishReason.SAFETY
  assert llm_response.error_message == "Finished with SAFETY"


@pytest.mark.asyncio
async def test_finish_reason_unknown_maps_to_other(
    mock_acompletion, lite_llm_instance
):
  """Test that unmapped finish_reason values map to FinishReason.OTHER."""
  # LiteLLM's Choices model normalizes finish_reason values (e.g., "eos" ->
  # "stop") before ADK processes them. To test ADK's own fallback mapping,
  # construct a mock response that bypasses LiteLLM's normalization and
  # returns a raw unmapped finish_reason string.
  mock_choice = MagicMock()
  mock_choice.get = lambda key, default=None: {
      "message": ChatCompletionAssistantMessage(
          role="assistant",
          content="Test response",
      ),
      "finish_reason": "totally_unknown_reason",
  }.get(key, default)

  mock_response = MagicMock()
  mock_response.get = lambda key, default=None: {
      "choices": [mock_choice],
  }.get(key, default)
  mock_response.model = "test_model"

  mock_acompletion.return_value = mock_response

  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user", parts=[types.Part.from_text(text="Test prompt")]
          )
      ],
  )

  async for response in lite_llm_instance.generate_content_async(llm_request):
    assert response.content.role == "model"
    # Unknown finish_reason should map to OTHER
    assert isinstance(response.finish_reason, types.FinishReason)
    assert response.finish_reason == types.FinishReason.OTHER

  mock_acompletion.assert_called_once()


# Tests for provider detection and file_id support


@pytest.mark.parametrize(
    "model_string, expected_provider",
    [
        # Standard provider/model format
        ("openai/gpt-4o", "openai"),
        ("azure/gpt-4", "azure"),
        ("groq/llama3-70b", "groq"),
        ("anthropic/claude-3", "anthropic"),
        ("vertex_ai/gemini-pro", "vertex_ai"),
        # litellm_proxy is a routing prefix: the provider that actually serves
        # the request is the segment after it.
        ("litellm_proxy/azure/my-deployment", "azure"),
        ("litellm_proxy/openai/gpt-4o", "openai"),
        ("litellm_proxy/anthropic/claude-3", "anthropic"),
        ("litellm_proxy/vertex_ai/gemini-pro", "vertex_ai"),
        ("LiteLLM_Proxy/azure/gpt-4", "azure"),
        # A bare proxy deployment name has no nested provider, so it is
        # treated as the litellm_proxy provider.
        ("litellm_proxy/azure-gpt-4", "litellm_proxy"),
        ("litellm_proxy/my-deployment", "litellm_proxy"),
        # Fallback heuristics
        ("gpt-4o", "openai"),
        ("o1-preview", "openai"),
        ("azure-gpt-4", "azure"),
        # Unknown models
        ("custom-model", ""),
        ("", ""),
        (None, ""),
    ],
)
def test_get_provider_from_model(model_string, expected_provider):
  """Test provider extraction from model strings."""
  assert _get_provider_from_model(model_string) == expected_provider


@pytest.mark.parametrize(
    "model_string, is_anthropic, is_gemini, is_vertex, gemini_name",
    [
        # Proxied models keep the behavior of the provider that serves them.
        (
            "litellm_proxy/anthropic/claude-4-sonnet",
            True,
            False,
            False,
            "claude-4-sonnet",
        ),
        (
            "litellm_proxy/vertex_ai/gemini-2.5-flash",
            False,
            True,
            True,
            "gemini-2.5-flash",
        ),
        (
            "litellm_proxy/bedrock/anthropic.claude-3-5-sonnet",
            True,
            False,
            False,
            "anthropic.claude-3-5-sonnet",
        ),
        (
            "litellm_proxy/azure/my-deployment",
            False,
            False,
            False,
            "my-deployment",
        ),
        # Direct (non-proxied) strings are unaffected.
        ("anthropic/claude-4-sonnet", True, False, False, "claude-4-sonnet"),
        ("vertex_ai/gemini-2.5-flash", False, True, True, "gemini-2.5-flash"),
        ("gemini/gemini-2.5-pro", False, True, False, "gemini-2.5-pro"),
        ("azure/gpt-4", False, False, False, "gpt-4"),
    ],
)
def test_model_family_detection_through_litellm_proxy(
    model_string, is_anthropic, is_gemini, is_vertex, gemini_name
):
  """Model-family detection must see through the litellm_proxy prefix."""
  assert _is_anthropic_model(model_string) is is_anthropic
  assert _is_litellm_gemini_model(model_string) is is_gemini
  assert _is_litellm_vertex_model(model_string) is is_vertex
  assert _extract_gemini_model_from_litellm(model_string) == gemini_name


@pytest.mark.parametrize(
    "provider, expected_in_list",
    [
        ("openai", True),
        ("azure", True),
        ("litellm_proxy", False),
        ("anthropic", False),
        ("vertex_ai", False),
    ],
)
def test_file_id_required_providers(provider, expected_in_list):
  """Test that the correct providers require file_id."""
  assert (provider in _FILE_ID_REQUIRED_PROVIDERS) == expected_in_list


@pytest.mark.asyncio
async def test_get_content_pdf_openai_uses_file_id(mocker):
  """Test that PDF files use file_id for OpenAI provider."""
  mock_file_response = mocker.create_autospec(litellm.FileObject)
  mock_file_response.id = "file-abc123"
  mock_acreate_file = AsyncMock(return_value=mock_file_response)
  mocker.patch.object(litellm, "acreate_file", new=mock_acreate_file)

  parts = [
      types.Part.from_bytes(data=b"test_pdf_data", mime_type="application/pdf")
  ]
  content = await _get_content(parts, provider="openai")

  assert content[0]["type"] == "file"
  assert content[0]["file"]["file_id"] == "file-abc123"
  assert content[0]["file"]["format"] == "application/pdf"
  assert "file_data" not in content[0]["file"]

  mock_acreate_file.assert_called_once_with(
      file=("document.pdf", b"test_pdf_data", "application/pdf"),
      purpose="assistants",
      custom_llm_provider="openai",
  )


@pytest.mark.asyncio
async def test_get_content_pdf_proxied_azure_uses_file_id(mocker):
  """PDFs sent to a proxied Azure model must upload and send a file_id.

  Regression test: a nested ``litellm_proxy/azure/...`` identifier used to be
  classified as the ``litellm_proxy`` provider, which skipped the Azure upload
  path and emitted a bare ``file_data`` block that Azure rejects.
  """
  mock_file_response = mocker.create_autospec(litellm.FileObject)
  mock_file_response.id = "file-abc123"
  mock_acreate_file = AsyncMock(return_value=mock_file_response)
  mocker.patch.object(litellm, "acreate_file", new=mock_acreate_file)

  model = "litellm_proxy/azure/my-deployment"
  parts = [
      types.Part.from_bytes(data=b"test_pdf_data", mime_type="application/pdf")
  ]
  content = await _get_content(
      parts,
      provider=_get_provider_from_model(model),
      model=model,
      upload_params={"api_base": "http://proxy:4000", "api_key": "proxy-key"},
  )

  assert content[0]["type"] == "file"
  assert content[0]["file"]["file_id"] == "file-abc123"
  assert "file_data" not in content[0]["file"]
  mock_acreate_file.assert_called_once_with(
      file=("document.pdf", b"test_pdf_data", "application/pdf"),
      purpose="assistants",
      custom_llm_provider="openai",
      api_base="http://proxy:4000",
      api_key="proxy-key",
  )


@pytest.fixture
def isolated_proxy_env(monkeypatch):
  """Clears ambient LiteLLM Proxy and OpenAI env vars and module state."""
  for var in (
      "LITELLM_PROXY_API_BASE",
      "LITELLM_PROXY_API_KEY",
      "OPENAI_BASE_URL",
      "OPENAI_API_BASE",
      "OPENAI_API_KEY",
      "USE_LITELLM_PROXY",
  ):
    monkeypatch.delenv(var, raising=False)
  monkeypatch.setattr(litellm, "api_base", None)
  monkeypatch.setattr(litellm, "api_key", None)
  monkeypatch.setattr(litellm, "api_version", None)
  monkeypatch.setattr(litellm, "use_litellm_proxy", False)
  return monkeypatch


@pytest.mark.usefixtures("isolated_proxy_env")
@pytest.mark.parametrize(
    "model, completion_args, expected",
    [
        # Proxied models forward the proxy endpoint so the upload does not fall
        # back to the underlying provider's environment variables.
        (
            "litellm_proxy/azure/my-deployment",
            {"api_base": "http://proxy:4000", "api_key": "proxy-key"},
            {
                "api_base": "http://proxy:4000",
                "api_key": "proxy-key",
            },
        ),
        (
            "litellm_proxy/azure/my-deployment",
            {"api_base": "http://proxy:4000", "api_version": "2024-07-01"},
            {
                "api_base": "http://proxy:4000",
                "api_version": "2024-07-01",
            },
        ),
        # Unrelated completion args are not forwarded to the upload.
        (
            "litellm_proxy/azure/my-deployment",
            {"api_base": "http://proxy:4000", "temperature": 0.5},
            {"api_base": "http://proxy:4000"},
        ),
        # Empty values are dropped rather than forwarded as None.
        (
            "litellm_proxy/azure/my-deployment",
            {"api_base": "http://proxy:4000", "api_key": None},
            {"api_base": "http://proxy:4000"},
        ),
        (
            "litellm_proxy/azure/my-deployment",
            {"api_base": "  http://proxy:4000/  ", "api_key": "  "},
            {"api_base": "http://proxy:4000"},
        ),
        (
            "litellm_proxy/azure/my-deployment",
            {"api_base": "http://proxy:4000///", "api_key": "proxy-key"},
            {
                "api_base": "http://proxy:4000",
                "api_key": "proxy-key",
            },
        ),
        (
            "litellm_proxy/azure/my-deployment",
            {"api_base": "   /   ", "api_key": "proxy-key"},
            {"api_key": "proxy-key"},
        ),
        # A proxied model with no endpoint overrides has nothing to forward.
        ("litellm_proxy/azure/my-deployment", {}, None),
        # Unprefixed model with use_litellm_proxy=True or
        # custom_llm_provider="litellm_proxy" in completion args forwards
        # overrides.
        (
            "openai/gpt-4o",
            {
                "use_litellm_proxy": True,
                "api_base": "http://proxy:4000",
                "api_key": "proxy-key",
            },
            {
                "api_base": "http://proxy:4000",
                "api_key": "proxy-key",
            },
        ),
        (
            "azure/gpt-4",
            {
                "use_litellm_proxy": "true",
                "api_base": "http://proxy:4000/",
                "api_key": "proxy-key",
            },
            {
                "api_base": "http://proxy:4000",
                "api_key": "proxy-key",
            },
        ),
        (
            "gpt-4o",
            {
                "custom_llm_provider": "litellm_proxy",
                "api_base": "http://proxy:4000/",
                "api_key": "proxy-key",
            },
            {
                "api_base": "http://proxy:4000",
                "api_key": "proxy-key",
            },
        ),
        # Direct models forward explicit endpoint overrides.
        (
            "openai/gpt-4o",
            {"use_litellm_proxy": False, "api_base": "http://proxy:4000"},
            {"api_base": "http://proxy:4000"},
        ),
        (
            "azure/gpt-4",
            {"api_base": "https://x.openai.azure.com", "api_key": "azure-key"},
            {"api_base": "https://x.openai.azure.com", "api_key": "azure-key"},
        ),
        (
            "openai/gpt-4o",
            {"api_base": "http://somewhere"},
            {"api_base": "http://somewhere"},
        ),
        ("azure/gpt-4", {}, None),
        ("openai/gpt-4o", {}, None),
    ],
)
def test_get_upload_params(model, completion_args, expected):
  """Proxied and direct models forward endpoint overrides to file uploads."""
  assert _get_upload_params(model, completion_args) == expected


def test_get_upload_params_falls_back_to_proxy_env(isolated_proxy_env):
  """A proxy configured only through the environment still routes the upload.

  LiteLLM resolves the proxy endpoint from `LITELLM_PROXY_API_BASE` and
  `LITELLM_PROXY_API_KEY` when the completion call carries none, so the upload
  has to follow the same fallback or it lands on the provider's own endpoint.
  """
  isolated_proxy_env.setenv("LITELLM_PROXY_API_BASE", "  http://proxy:4000/  ")
  isolated_proxy_env.setenv("LITELLM_PROXY_API_KEY", "proxy-key")
  assert _get_upload_params("litellm_proxy/openai/gpt-4o", {}) == {
      "api_base": "http://proxy:4000",
      "api_key": "proxy-key",
  }
  assert _get_upload_params(
      "gpt-4o", {"custom_llm_provider": "litellm_proxy"}
  ) == {
      "api_base": "http://proxy:4000",
      "api_key": "proxy-key",
  }
  # Explicit completion arguments win over the environment.
  assert _get_upload_params(
      "litellm_proxy/openai/gpt-4o", {"api_base": "http://explicit:9000/"}
  ) == {
      "api_base": "http://explicit:9000",
      "api_key": "proxy-key",
  }
  # Direct models are unaffected by the proxy environment.
  assert _get_upload_params("openai/gpt-4o", {}) is None

  # Whitespace-only and slash-only environment variables are treated as unset.
  isolated_proxy_env.setenv("LITELLM_PROXY_API_BASE", "   ")
  isolated_proxy_env.setenv("LITELLM_PROXY_API_KEY", "   ")
  assert _get_upload_params("litellm_proxy/openai/gpt-4o", {}) is None

  isolated_proxy_env.setenv("LITELLM_PROXY_API_BASE", "   ///   ")
  assert _get_upload_params("litellm_proxy/openai/gpt-4o", {}) is None


def test_get_upload_params_falls_back_to_litellm_module_attributes(
    isolated_proxy_env,
):
  """A proxy configured via module attributes still routes the upload."""
  isolated_proxy_env.setattr(litellm, "api_base", "  http://proxy:4000/  ")
  isolated_proxy_env.setattr(litellm, "api_key", "proxy-key")
  assert _get_upload_params("litellm_proxy/openai/gpt-4o", {}) == {
      "api_base": "http://proxy:4000",
      "api_key": "proxy-key",
  }
  # Explicit completion arguments win over the module attributes.
  assert _get_upload_params(
      "litellm_proxy/openai/gpt-4o", {"api_base": "http://explicit:9000"}
  ) == {
      "api_base": "http://explicit:9000",
      "api_key": "proxy-key",
  }
  # Direct models are unaffected by the proxy module attributes.
  assert _get_upload_params("openai/gpt-4o", {}) is None


def test_get_upload_params_falls_back_to_openai_env(isolated_proxy_env):
  """Proxy configured via OPENAI_BASE_URL or OPENAI_API_BASE routes uploads."""
  isolated_proxy_env.setenv("OPENAI_BASE_URL", "  http://proxy:4000/  ")
  isolated_proxy_env.setenv("OPENAI_API_KEY", "openai-key")
  assert _get_upload_params("litellm_proxy/openai/gpt-4o", {}) == {
      "api_base": "http://proxy:4000",
      "api_key": "openai-key",
  }
  # Direct models are unaffected by proxy fallback.
  assert _get_upload_params("openai/gpt-4o", {}) is None

  # OPENAI_API_BASE is also supported.
  isolated_proxy_env.delenv("OPENAI_BASE_URL")
  isolated_proxy_env.setenv("OPENAI_API_BASE", "  http://proxy:5000/  ")
  assert _get_upload_params("litellm_proxy/openai/gpt-4o", {}) == {
      "api_base": "http://proxy:5000",
      "api_key": "openai-key",
  }

  # LITELLM_PROXY_API_BASE wins over OPENAI_BASE_URL.
  isolated_proxy_env.delenv("OPENAI_API_BASE")
  isolated_proxy_env.delenv("OPENAI_API_KEY")
  isolated_proxy_env.setenv(
      "LITELLM_PROXY_API_BASE", "http://proxy-specific:4000"
  )
  isolated_proxy_env.setenv("OPENAI_BASE_URL", "http://openai-general:4000")
  assert _get_upload_params("litellm_proxy/openai/gpt-4o", {}) == {
      "api_base": "http://proxy-specific:4000",
  }

  # litellm.api_base wins over OPENAI_BASE_URL.
  isolated_proxy_env.delenv("LITELLM_PROXY_API_BASE")
  isolated_proxy_env.setattr(litellm, "api_base", "http://litellm-module:4000")
  assert _get_upload_params("litellm_proxy/openai/gpt-4o", {}) == {
      "api_base": "http://litellm-module:4000",
  }


def test_is_proxied_model_honors_use_litellm_proxy_flag(isolated_proxy_env):
  """`USE_LITELLM_PROXY` routes unprefixed models through the proxy too."""
  isolated_proxy_env.setenv("USE_LITELLM_PROXY", "true")
  assert _is_proxied_model("openai/gpt-4o") is True

  isolated_proxy_env.setenv("USE_LITELLM_PROXY", "false")
  assert _is_proxied_model("openai/gpt-4o") is False
  # The explicit prefix still wins regardless of the flag.
  assert _is_proxied_model("litellm_proxy/openai/gpt-4o") is True

  isolated_proxy_env.setenv("USE_LITELLM_PROXY", "1")
  assert _is_proxied_model("openai/gpt-4o") is False


def test_get_provider_from_model_with_use_litellm_proxy_preserves_unprefixed(
    isolated_proxy_env,
):
  """Unprefixed models keep their provider prefix with USE_LITELLM_PROXY."""
  isolated_proxy_env.setenv("USE_LITELLM_PROXY", "true")
  assert (
      _get_provider_from_model("openrouter/anthropic/claude-3.5-sonnet")
      == "openrouter"
  )
  assert _get_provider_from_model("openai/gpt-4o") == "openai"


def test_is_file_uri_supported_honors_proxy_settings(isolated_proxy_env):
  """Proxied non-Gemini/Vertex models accept file URIs across proxy settings."""
  isolated_proxy_env.setenv("USE_LITELLM_PROXY", "true")
  assert (
      _is_file_uri_supported(
          "anthropic", "anthropic/claude-3.5-sonnet", "file-123"
      )
      is True
  )

  isolated_proxy_env.setenv("USE_LITELLM_PROXY", "false")
  assert (
      _is_file_uri_supported(
          "anthropic", "anthropic/claude-3.5-sonnet", "file-123"
      )
      is False
  )
  assert (
      _is_file_uri_supported(
          "anthropic",
          "anthropic/claude-3.5-sonnet",
          "file-123",
          is_proxied=True,
      )
      is True
  )

  isolated_proxy_env.delenv("USE_LITELLM_PROXY")
  isolated_proxy_env.setattr(litellm, "use_litellm_proxy", True)
  assert (
      _is_file_uri_supported(
          "anthropic", "anthropic/claude-3.5-sonnet", "file-123"
      )
      is True
  )


def test_is_proxied_model_honors_litellm_module_use_litellm_proxy(
    isolated_proxy_env,
):
  """`litellm.use_litellm_proxy = True` routes unprefixed models via proxy."""
  isolated_proxy_env.setattr(litellm, "use_litellm_proxy", True)
  assert _is_proxied_model("openai/gpt-4o") is True


@pytest.mark.usefixtures("isolated_proxy_env")
def test_is_proxied_model_honors_completion_args_use_litellm_proxy():
  """Proxy completion args route unprefixed models through the proxy."""
  assert _is_proxied_model("openai/gpt-4o", {"use_litellm_proxy": True}) is True
  assert (
      _is_proxied_model("openai/gpt-4o", {"use_litellm_proxy": "true"}) is True
  )
  assert _is_proxied_model("openai/gpt-4o", {"use_litellm_proxy": "1"}) is False
  assert (
      _is_proxied_model("openai/gpt-4o", {"use_litellm_proxy": False}) is False
  )
  assert (
      _is_proxied_model("openai/gpt-4o", {"use_litellm_proxy": "false"})
      is False
  )
  assert (
      _is_proxied_model("gpt-4o", {"custom_llm_provider": "litellm_proxy"})
      is True
  )
  assert _is_proxied_model("gpt-4o", {"custom_llm_provider": "openai"}) is False
  assert _is_proxied_model("openai/gpt-4o", {}) is False


def test_warn_gemini_via_litellm_suppressed_for_proxied_models(
    isolated_proxy_env,
):
  """Gemini warnings are suppressed for all proxied models."""
  with pytest.warns(UserWarning, match="GEMINI_VIA_LITELLM"):
    _warn_gemini_via_litellm("gemini/gemini-2.5-flash")
  with warnings.catch_warnings():
    warnings.simplefilter("error")
    with patch.dict(os.environ, {"USE_LITELLM_PROXY": "true"}):
      _warn_gemini_via_litellm("gemini/gemini-2.5-flash")
    with patch.object(litellm, "use_litellm_proxy", True):
      _warn_gemini_via_litellm("gemini/gemini-2.5-flash")
    _warn_gemini_via_litellm("litellm_proxy/gemini/gemini-2.5-flash")
    _warn_gemini_via_litellm(
        "gemini/gemini-2.5-flash", {"use_litellm_proxy": True}
    )
    _warn_gemini_via_litellm(
        "gemini/gemini-2.5-flash", {"custom_llm_provider": "litellm_proxy"}
    )


@pytest.mark.asyncio
async def test_get_content_proxied_upload_without_endpoint_raises(
    mocker, isolated_proxy_env
):
  """An unroutable proxied upload must fail instead of leaving the proxy.

  `custom_llm_provider="openai"` resolves to https://api.openai.com/v1 by
  default, so uploading without a known proxy endpoint would send proxied file
  content to the public OpenAI API whenever `OPENAI_API_KEY` happens to be set.
  """
  mock_acreate_file = AsyncMock()
  mocker.patch.object(litellm, "acreate_file", new=mock_acreate_file)

  model = "litellm_proxy/openai/gpt-4o"
  parts = [
      types.Part.from_bytes(data=b"test_pdf_data", mime_type="application/pdf")
  ]

  with pytest.raises(ValueError, match="LiteLLM Proxy endpoint is unknown"):
    await _get_content(
        parts,
        provider=_get_provider_from_model(model),
        model=model,
        upload_params=_get_upload_params(model, {}),
    )

  # Whitespace-only and slash-only proxy environment variables must not satisfy
  # the endpoint requirement.
  for invalid_base in ("   ", "   ///   "):
    isolated_proxy_env.setenv("LITELLM_PROXY_API_BASE", invalid_base)
    isolated_proxy_env.setenv("LITELLM_PROXY_API_KEY", "   ")
    isolated_proxy_env.setenv("OPENAI_BASE_URL", invalid_base)
    isolated_proxy_env.setenv("OPENAI_API_BASE", invalid_base)
    with pytest.raises(ValueError, match="LiteLLM Proxy endpoint is unknown"):
      await _get_content(
          parts,
          provider=_get_provider_from_model(model),
          model=model,
          upload_params=_get_upload_params(model, {}),
      )

  # Nothing may be sent when the destination cannot be determined.
  mock_acreate_file.assert_not_called()


@pytest.mark.asyncio
async def test_get_content_pdf_upload_uses_proxy_endpoint(mocker):
  """A proxied upload must go to the proxy, not the provider's own endpoint.

  Regression test: `litellm.acreate_file` resolves its endpoint independently
  of the completion call, so without these overrides it falls back to the
  provider's environment variables. That sends the upload straight to Azure
  while the completion goes to the proxy, which fails outright when the caller
  only holds proxy credentials.
  """
  mock_file_response = mocker.create_autospec(litellm.FileObject)
  mock_file_response.id = "file-abc123"
  mock_acreate_file = AsyncMock(return_value=mock_file_response)
  mocker.patch.object(litellm, "acreate_file", new=mock_acreate_file)

  model = "litellm_proxy/azure/my-deployment"
  upload_params = {"api_base": "http://proxy:4000", "api_key": "proxy-key"}
  parts = [
      types.Part.from_bytes(data=b"test_pdf_data", mime_type="application/pdf")
  ]
  content = await _get_content(
      parts,
      provider=_get_provider_from_model(model),
      model=model,
      upload_params=upload_params,
  )

  assert content[0]["type"] == "file"
  assert content[0]["file"]["file_id"] == "file-abc123"
  assert "file_data" not in content[0]["file"]
  mock_acreate_file.assert_called_once_with(
      file=("document.pdf", b"test_pdf_data", "application/pdf"),
      purpose="assistants",
      custom_llm_provider="openai",
      api_base="http://proxy:4000",
      api_key="proxy-key",
  )


@pytest.mark.asyncio
async def test_get_content_pdf_upload_uses_openai_base_url(
    mocker, isolated_proxy_env
):
  """A proxied upload with OPENAI_BASE_URL reaches the proxy endpoint."""
  mock_file_response = mocker.create_autospec(litellm.FileObject)
  mock_file_response.id = "file-abc123"
  mock_acreate_file = AsyncMock(return_value=mock_file_response)
  mocker.patch.object(litellm, "acreate_file", new=mock_acreate_file)

  model = "litellm_proxy/openai/gpt-4o"
  parts = [
      types.Part.from_bytes(data=b"test_pdf_data", mime_type="application/pdf")
  ]
  isolated_proxy_env.setenv("OPENAI_BASE_URL", "http://proxy:4000")
  isolated_proxy_env.setenv("OPENAI_API_KEY", "proxy-key")
  upload_params = _get_upload_params(model, {})
  content = await _get_content(
      parts,
      provider=_get_provider_from_model(model),
      model=model,
      upload_params=upload_params,
  )

  assert content[0]["type"] == "file"
  assert content[0]["file"]["file_id"] == "file-abc123"
  mock_acreate_file.assert_called_once_with(
      file=("document.pdf", b"test_pdf_data", "application/pdf"),
      purpose="assistants",
      custom_llm_provider="openai",
      api_base="http://proxy:4000",
      api_key="proxy-key",
  )


@pytest.mark.usefixtures("isolated_proxy_env")
@pytest.mark.asyncio
async def test_get_content_pdf_direct_upload_explicit_endpoint_overrides(
    mocker,
):
  """A direct provider upload forwards explicit endpoint arguments."""
  mock_file_response = mocker.create_autospec(litellm.FileObject)
  mock_file_response.id = "file-abc123"
  mock_acreate_file = AsyncMock(return_value=mock_file_response)
  mocker.patch.object(litellm, "acreate_file", new=mock_acreate_file)

  model = "azure/gpt-4"
  parts = [
      types.Part.from_bytes(data=b"test_pdf_data", mime_type="application/pdf")
  ]
  await _get_content(
      parts,
      provider=_get_provider_from_model(model),
      model=model,
      upload_params=_get_upload_params(
          model,
          {
              "api_base": "https://x.openai.azure.com",
              "api_key": "azure-key",
              "api_version": "2024-02-15",
          },
      ),
  )

  mock_acreate_file.assert_called_once_with(
      file=("document.pdf", b"test_pdf_data", "application/pdf"),
      purpose="assistants",
      custom_llm_provider="azure",
      api_base="https://x.openai.azure.com",
      api_key="azure-key",
      api_version="2024-02-15",
  )


@pytest.mark.usefixtures("isolated_proxy_env")
@pytest.mark.asyncio
async def test_get_content_pdf_direct_openai_explicit_endpoint_overrides(
    mocker,
):
  """Direct OpenAI model with explicit api_base uploads to custom endpoint."""
  mock_file_response = mocker.create_autospec(litellm.FileObject)
  mock_file_response.id = "file-abc123"
  mock_acreate_file = AsyncMock(return_value=mock_file_response)
  mocker.patch.object(litellm, "acreate_file", new=mock_acreate_file)

  model = "openai/gpt-4o"
  parts = [
      types.Part.from_bytes(data=b"test_pdf_data", mime_type="application/pdf")
  ]
  await _get_content(
      parts,
      provider=_get_provider_from_model(model),
      model=model,
      upload_params=_get_upload_params(
          model,
          {
              "api_base": "http://localhost:8000/v1",
              "api_key": "custom-key",
          },
      ),
  )

  mock_acreate_file.assert_called_once_with(
      file=("document.pdf", b"test_pdf_data", "application/pdf"),
      purpose="assistants",
      custom_llm_provider="openai",
      api_base="http://localhost:8000/v1",
      api_key="custom-key",
  )


@pytest.mark.usefixtures("isolated_proxy_env")
@pytest.mark.asyncio
async def test_get_content_pdf_direct_upload_no_overrides_omits_kwargs(
    mocker,
):
  """A direct provider upload without overrides relies on provider env vars."""
  mock_file_response = mocker.create_autospec(litellm.FileObject)
  mock_file_response.id = "file-abc123"
  mock_acreate_file = AsyncMock(return_value=mock_file_response)
  mocker.patch.object(litellm, "acreate_file", new=mock_acreate_file)

  model = "azure/gpt-4"
  parts = [
      types.Part.from_bytes(data=b"test_pdf_data", mime_type="application/pdf")
  ]
  await _get_content(
      parts,
      provider=_get_provider_from_model(model),
      model=model,
      upload_params=_get_upload_params(model, {}),
  )

  mock_acreate_file.assert_called_once_with(
      file=("document.pdf", b"test_pdf_data", "application/pdf"),
      purpose="assistants",
      custom_llm_provider="azure",
  )


@pytest.mark.asyncio
async def test_get_content_pdf_upload_module_use_litellm_proxy_uses_proxy(
    mocker, isolated_proxy_env
):
  """Unprefixed model with litellm.use_litellm_proxy uses proxy endpoint."""
  mock_file_response = mocker.create_autospec(litellm.FileObject)
  mock_file_response.id = "file-abc123"
  mock_acreate_file = AsyncMock(return_value=mock_file_response)
  mocker.patch.object(litellm, "acreate_file", new=mock_acreate_file)

  model = "openai/gpt-4o"
  parts = [
      types.Part.from_bytes(data=b"test_pdf_data", mime_type="application/pdf")
  ]
  isolated_proxy_env.setattr(litellm, "use_litellm_proxy", True)
  isolated_proxy_env.setattr(litellm, "api_base", "http://proxy:4000")
  isolated_proxy_env.setattr(litellm, "api_key", "proxy-key")
  content = await _get_content(
      parts,
      provider=_get_provider_from_model(model),
      model=model,
      upload_params=_get_upload_params(model, {}),
  )

  assert content[0]["type"] == "file"
  assert content[0]["file"]["file_id"] == "file-abc123"
  assert "file_data" not in content[0]["file"]
  mock_acreate_file.assert_called_once_with(
      file=("document.pdf", b"test_pdf_data", "application/pdf"),
      purpose="assistants",
      custom_llm_provider="openai",
      api_base="http://proxy:4000",
      api_key="proxy-key",
  )


@pytest.mark.usefixtures("isolated_proxy_env")
@pytest.mark.asyncio
async def test_get_content_pdf_upload_completion_args_proxy_uses_endpoint(
    mocker,
):
  """Unprefixed model with use_litellm_proxy uses proxy endpoint."""
  mock_file_response = mocker.create_autospec(litellm.FileObject)
  mock_file_response.id = "file-abc123"
  mock_acreate_file = AsyncMock(return_value=mock_file_response)
  mocker.patch.object(litellm, "acreate_file", new=mock_acreate_file)

  model = "openai/gpt-4o"
  parts = [
      types.Part.from_bytes(data=b"test_pdf_data", mime_type="application/pdf")
  ]
  completion_args = {
      "use_litellm_proxy": True,
      "api_base": "http://proxy:4000",
      "api_key": "proxy-key",
  }
  upload_params = _get_upload_params(model, completion_args)
  content = await _get_content(
      parts,
      provider=_get_provider_from_model(model),
      model=model,
      upload_params=upload_params,
      is_proxied=_is_proxied_model(model, completion_args),
  )

  assert content[0]["type"] == "file"
  assert content[0]["file"]["file_id"] == "file-abc123"
  assert "file_data" not in content[0]["file"]
  mock_acreate_file.assert_called_once_with(
      file=("document.pdf", b"test_pdf_data", "application/pdf"),
      purpose="assistants",
      custom_llm_provider="openai",
      api_base="http://proxy:4000",
      api_key="proxy-key",
  )


@pytest.mark.asyncio
async def test_get_content_pdf_upload_azure_use_litellm_proxy_openai_provider(
    mocker, isolated_proxy_env
):
  """Unprefixed azure model with proxy flag uses openai provider."""
  mock_file_response = mocker.create_autospec(litellm.FileObject)
  mock_file_response.id = "file-abc123"
  mock_acreate_file = AsyncMock(return_value=mock_file_response)
  mocker.patch.object(litellm, "acreate_file", new=mock_acreate_file)

  model = "azure/gpt-4"
  parts = [
      types.Part.from_bytes(data=b"test_pdf_data", mime_type="application/pdf")
  ]
  isolated_proxy_env.setenv("USE_LITELLM_PROXY", "true")
  upload_params = _get_upload_params(
      model,
      {
          "api_base": "http://proxy:4000",
          "api_key": "proxy-key",
      },
  )
  content = await _get_content(
      parts,
      provider=_get_provider_from_model(model),
      model=model,
      upload_params=upload_params,
  )

  assert content[0]["type"] == "file"
  assert content[0]["file"]["file_id"] == "file-abc123"
  assert "file_data" not in content[0]["file"]
  mock_acreate_file.assert_called_once_with(
      file=("document.pdf", b"test_pdf_data", "application/pdf"),
      purpose="assistants",
      custom_llm_provider="openai",
      api_base="http://proxy:4000",
      api_key="proxy-key",
  )


@pytest.mark.asyncio
async def test_get_content_pdf_non_openai_uses_file_data():
  """Test that PDF files use file_data for non-OpenAI providers."""
  parts = [
      types.Part.from_bytes(data=b"test_pdf_data", mime_type="application/pdf")
  ]
  content = await _get_content(parts, provider="anthropic")

  assert content[0]["type"] == "file"
  assert "file_data" in content[0]["file"]
  assert content[0]["file"]["file_data"].startswith(
      "data:application/pdf;base64,"
  )
  assert "file_id" not in content[0]["file"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model, provider",
    [
        ("litellm_proxy/anthropic/claude-3-5-sonnet", "anthropic"),
        ("litellm_proxy/gemini/gemini-2.5-flash", "gemini"),
        ("litellm_proxy/my-deployment", "litellm_proxy"),
    ],
)
async def test_get_content_pdf_proxied_non_openai_uses_file_data(
    mocker, model, provider
):
  """Proxied Anthropic, Gemini, and bare proxy aliases keep inline file_data."""
  mock_acreate_file = AsyncMock()
  mocker.patch.object(litellm, "acreate_file", new=mock_acreate_file)

  parts = [
      types.Part.from_bytes(data=b"test_pdf_data", mime_type="application/pdf")
  ]
  upload_params = _get_upload_params(
      model, {"api_base": "http://proxy:4000", "api_key": "proxy-key"}
  )
  content = await _get_content(
      parts,
      provider=provider,
      model=model,
      upload_params=upload_params,
  )

  assert content[0]["type"] == "file"
  assert "file_data" in content[0]["file"]
  assert content[0]["file"]["file_data"].startswith(
      "data:application/pdf;base64,"
  )
  assert "file_id" not in content[0]["file"]
  mock_acreate_file.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model, provider",
    [
        ("anthropic/claude-3-5-sonnet", "anthropic"),
        ("gemini/gemini-2.5-flash", "gemini"),
    ],
)
async def test_get_content_pdf_unprefixed_use_litellm_proxy_uses_file_data(
    mocker, model, provider
):
  """Unprefixed Anthropic and Gemini with proxy flag use file_data."""
  mock_acreate_file = AsyncMock()
  mocker.patch.object(litellm, "acreate_file", new=mock_acreate_file)

  parts = [
      types.Part.from_bytes(data=b"test_pdf_data", mime_type="application/pdf")
  ]
  upload_params = _get_upload_params(
      model,
      {
          "use_litellm_proxy": True,
          "api_base": "http://proxy:4000",
          "api_key": "proxy-key",
      },
  )
  content = await _get_content(
      parts,
      provider=provider,
      model=model,
      upload_params=upload_params,
      is_proxied=True,
  )

  assert content[0]["type"] == "file"
  assert "file_data" in content[0]["file"]
  assert content[0]["file"]["file_data"].startswith(
      "data:application/pdf;base64,"
  )
  assert "file_id" not in content[0]["file"]
  mock_acreate_file.assert_not_called()


@pytest.mark.asyncio
async def test_get_content_pdf_azure_uses_file_id(mocker):
  """Test that PDF files use file_id for Azure provider."""
  mock_file_response = mocker.create_autospec(litellm.FileObject)
  mock_file_response.id = "file-xyz789"
  mock_acreate_file = AsyncMock(return_value=mock_file_response)
  mocker.patch.object(litellm, "acreate_file", new=mock_acreate_file)

  parts = [
      types.Part.from_bytes(data=b"test_pdf_data", mime_type="application/pdf")
  ]
  content = await _get_content(parts, provider="azure")

  assert content[0]["type"] == "file"
  assert content[0]["file"]["file_id"] == "file-xyz789"
  assert content[0]["file"]["format"] == "application/pdf"

  mock_acreate_file.assert_called_once_with(
      file=("document.pdf", b"test_pdf_data", "application/pdf"),
      purpose="assistants",
      custom_llm_provider="azure",
  )


@pytest.mark.asyncio
async def test_get_content_guess_extension_fallback(mocker):
  """Test that guess_extension fallback is used when guess_extension returns None."""
  import mimetypes

  mock_file_response = mocker.create_autospec(litellm.FileObject)
  mock_file_response.id = "file-docx123"
  mock_acreate_file = AsyncMock(return_value=mock_file_response)
  mocker.patch.object(litellm, "acreate_file", new=mock_acreate_file)

  # Mock mimetypes.guess_extension to simulate environment without mime db
  mocker.patch.object(mimetypes, "guess_extension", return_value=None)

  parts = [
      types.Part.from_bytes(
          data=b"test_docx_data",
          mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
      )
  ]
  content = await _get_content(parts, provider="openai")

  assert content[0]["type"] == "file"
  assert content[0]["file"]["file_id"] == "file-docx123"

  mock_acreate_file.assert_called_once_with(
      file=(
          "document.docx",
          b"test_docx_data",
          "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
      ),
      purpose="assistants",
      custom_llm_provider="openai",
  )


@pytest.mark.asyncio
async def test_get_completion_inputs_openai_file_upload(mocker):
  """Test that _get_completion_inputs uploads files for OpenAI models."""
  mock_file_response = mocker.create_autospec(litellm.FileObject)
  mock_file_response.id = "file-uploaded123"
  mock_acreate_file = AsyncMock(return_value=mock_file_response)
  mocker.patch.object(litellm, "acreate_file", new=mock_acreate_file)

  pdf_part = types.Part.from_bytes(
      data=b"test_pdf_content", mime_type="application/pdf"
  )
  llm_request = LlmRequest(
      model="openai/gpt-4o",
      contents=[
          types.Content(
              role="user",
              parts=[
                  types.Part.from_text(text="Analyze this PDF"),
                  pdf_part,
              ],
          )
      ],
      config=types.GenerateContentConfig(tools=[]),
  )

  messages, tools, response_format, generation_params, _ = (
      await _get_completion_inputs(llm_request, model="openai/gpt-4o")
  )

  assert len(messages) == 1
  assert messages[0]["role"] == "user"
  content = messages[0]["content"]
  assert len(content) == 2
  assert content[0]["type"] == "text"
  assert content[0]["text"] == "Analyze this PDF"
  assert content[1]["type"] == "file"
  assert content[1]["file"]["file_id"] == "file-uploaded123"
  assert content[1]["file"]["format"] == "application/pdf"

  mock_acreate_file.assert_called_once_with(
      file=("document.pdf", b"test_pdf_content", "application/pdf"),
      purpose="assistants",
      custom_llm_provider="openai",
  )


@pytest.mark.asyncio
async def test_get_completion_inputs_non_openai_no_file_upload(mocker):
  """Test that _get_completion_inputs does not upload files for non-OpenAI models."""
  mock_acreate_file = AsyncMock()
  mocker.patch.object(litellm, "acreate_file", new=mock_acreate_file)

  pdf_part = types.Part.from_bytes(
      data=b"test_pdf_content", mime_type="application/pdf"
  )
  llm_request = LlmRequest(
      model="anthropic/claude-3-opus",
      contents=[
          types.Content(
              role="user",
              parts=[
                  types.Part.from_text(text="Analyze this PDF"),
                  pdf_part,
              ],
          )
      ],
      config=types.GenerateContentConfig(tools=[]),
  )

  messages, tools, response_format, generation_params, _ = (
      await _get_completion_inputs(llm_request, model="anthropic/claude-3-opus")
  )

  assert len(messages) == 1
  content = messages[0]["content"]
  assert content[1]["type"] == "file"
  assert "file_data" in content[1]["file"]
  assert "file_id" not in content[1]["file"]

  mock_acreate_file.assert_not_called()


class TestRedirectLitellmLoggersToStdout(unittest.TestCase):
  """Tests for _redirect_litellm_loggers_to_stdout function."""

  def test_redirects_stderr_handler_to_stdout(self):
    """Test that handlers pointing to stderr are redirected to stdout."""
    test_logger = logging.getLogger("LiteLLM")
    # Create a handler pointing to stderr
    handler = logging.StreamHandler(sys.stderr)
    test_logger.addHandler(handler)

    try:
      self.assertIs(handler.stream, sys.stderr)

      _redirect_litellm_loggers_to_stdout()

      self.assertIs(handler.stream, sys.stdout)
    finally:
      # Clean up
      test_logger.removeHandler(handler)

  def test_preserves_stdout_handler(self):
    """Test that handlers already pointing to stdout are not modified."""
    test_logger = logging.getLogger("LiteLLM Proxy")
    # Create a handler already pointing to stdout
    handler = logging.StreamHandler(sys.stdout)
    test_logger.addHandler(handler)

    try:
      _redirect_litellm_loggers_to_stdout()

      self.assertIs(handler.stream, sys.stdout)
    finally:
      # Clean up
      test_logger.removeHandler(handler)

  def test_does_not_affect_non_stream_handlers(self):
    """Test that non-StreamHandler handlers are not affected."""
    test_logger = logging.getLogger("LiteLLM Router")
    # Create a FileHandler (not a StreamHandler)
    with tempfile.NamedTemporaryFile(delete=False) as temp_file:
      temp_file_name = temp_file.name
    with contextlib.closing(
        logging.FileHandler(temp_file_name)
    ) as file_handler:
      test_logger.addHandler(file_handler)

      try:
        _redirect_litellm_loggers_to_stdout()
        # FileHandler should not be modified (it doesn't point to stderr or stdout)
        self.assertEqual(file_handler.baseFilename, temp_file_name)
      finally:
        # Clean up
        test_logger.removeHandler(file_handler)
    os.unlink(temp_file_name)


@pytest.mark.parametrize(
    "logger_name",
    ["LiteLLM", "LiteLLM Proxy", "LiteLLM Router"],
    ids=["LiteLLM", "LiteLLM Proxy", "LiteLLM Router"],
)
def test_handles_litellm_logger_names(logger_name):
  """Test that LiteLLM logger names are processed."""
  test_logger = logging.getLogger(logger_name)
  handler = logging.StreamHandler(sys.stderr)
  test_logger.addHandler(handler)

  try:
    _redirect_litellm_loggers_to_stdout()

    assert handler.stream is sys.stdout
  finally:
    # Clean up
    test_logger.removeHandler(handler)


# ── Anthropic thinking_blocks tests ─────────────────────────────


def test_is_anthropic_provider():
  """Verify _is_anthropic_provider matches known Claude provider prefixes."""
  assert _is_anthropic_provider("anthropic")
  assert _is_anthropic_provider("bedrock")
  assert _is_anthropic_provider("vertex_ai")
  assert _is_anthropic_provider("ANTHROPIC")  # case-insensitive
  assert not _is_anthropic_provider("openai")
  assert not _is_anthropic_provider("")
  assert not _is_anthropic_provider(None)


@pytest.mark.parametrize(
    "model_string,expected",
    [
        ("anthropic/claude-4-sonnet", True),
        ("anthropic/claude-3-5-sonnet-20241022", True),
        ("Anthropic/Claude-4-Opus", True),
        ("bedrock/anthropic.claude-3-5-sonnet", True),
        ("bedrock/us.anthropic.claude-3-5-sonnet-20241022-v2:0", True),
        ("bedrock/claude-3-5-sonnet", True),
        ("vertex_ai/claude-3-5-sonnet@20241022", True),
        ("openai/gpt-4o", False),
        ("gemini/gemini-2.5-pro", False),
        ("vertex_ai/gemini-2.5-flash", False),
        ("bedrock/amazon.titan-text-express-v1", False),
    ],
    ids=[
        "anthropic-prefix",
        "anthropic-versioned",
        "anthropic-uppercase",
        "bedrock-anthropic-dot",
        "bedrock-us-anthropic",
        "bedrock-claude",
        "vertex-claude",
        "openai-no-match",
        "gemini-no-match",
        "vertex-gemini-no-match",
        "bedrock-non-anthropic",
    ],
)
def test_is_anthropic_model(model_string, expected):
  assert _is_anthropic_model(model_string) is expected


def test_extract_reasoning_value_prefers_thinking_blocks():
  """thinking_blocks (Anthropic format with signatures) take priority."""
  thinking_blocks = [
      {"type": "thinking", "thinking": "step 1", "signature": "c2lnX2E="},
      {"type": "thinking", "thinking": "step 2", "signature": "c2lnX2I="},
  ]
  message = {
      "role": "assistant",
      "content": "Answer",
      "thinking_blocks": thinking_blocks,
      "reasoning_content": "flat reasoning",
  }
  result = _extract_reasoning_value(message)
  assert result is thinking_blocks


def test_extract_reasoning_value_falls_back_without_thinking_blocks():
  """When thinking_blocks is absent, falls back to reasoning_content."""
  message = {
      "role": "assistant",
      "content": "Answer",
      "reasoning_content": "flat reasoning",
  }
  result = _extract_reasoning_value(message)
  assert result == "flat reasoning"


def test_convert_reasoning_value_to_parts_preserves_base64_signature():
  """Base64 signatures are decoded to raw bytes on thought parts."""
  thinking_blocks = [
      {"type": "thinking", "thinking": "step 1", "signature": "c2lnX2E="},
      {"type": "thinking", "thinking": "step 2", "signature": "c2lnX2I="},
  ]
  parts = _convert_reasoning_value_to_parts(thinking_blocks)
  assert len(parts) == 2
  assert parts[0].text == "step 1"
  assert parts[0].thought is True
  assert parts[0].thought_signature == b"sig_a"
  assert parts[1].text == "step 2"
  assert parts[1].thought_signature == b"sig_b"


def test_convert_reasoning_value_to_parts_raw_signature_falls_back_to_utf8():
  """Non-base64 signatures are preserved as utf-8 bytes."""
  thinking_blocks = [
      {"type": "thinking", "thinking": "step 1", "signature": "sig_raw"},
  ]
  parts = _convert_reasoning_value_to_parts(thinking_blocks)
  assert len(parts) == 1
  assert parts[0].text == "step 1"
  assert parts[0].thought_signature == b"sig_raw"


def test_convert_reasoning_value_to_parts_skips_redacted_blocks():
  """Redacted thinking blocks are excluded from parts."""
  thinking_blocks = [
      {"type": "thinking", "thinking": "visible", "signature": "c2lnMQ=="},
      {"type": "redacted", "data": "hidden"},
  ]
  parts = _convert_reasoning_value_to_parts(thinking_blocks)
  assert len(parts) == 1
  assert parts[0].text == "visible"


def test_convert_reasoning_value_to_parts_preserves_signature_only_blocks():
  """Signature-only blocks (empty text) are preserved for streaming aggregation.

  Anthropic emits the block_stop signature as a delta with empty thinking text.
  Dropping it would lose the signature, breaking multi-turn thinking continuity.
  Blocks with neither text nor signature are still skipped.
  """
  thinking_blocks = [
      {"type": "thinking", "thinking": "", "signature": "c2lnMQ=="},
      {"type": "thinking", "thinking": "real thought", "signature": "c2lnMg=="},
      {
          "type": "thinking",
          "thinking": "",
          "signature": "",
      },  # fully empty: drop
  ]
  parts = _convert_reasoning_value_to_parts(thinking_blocks)
  assert len(parts) == 2
  assert parts[0].text == ""
  assert parts[0].thought is True
  assert parts[0].thought_signature == b"sig1"
  assert parts[1].text == "real thought"
  assert parts[1].thought_signature == b"sig2"


def test_aggregate_streaming_thought_parts():
  """Tests aggregating fragmented streaming thought parts and multiple blocks."""
  parts = [
      types.Part(text="First block ", thought=True),
      types.Part(text="text.", thought=True),
      types.Part(text="", thought=True, thought_signature=b"sig1"),
      types.Part(text="Second block", thought=True, thought_signature=b"sig2"),
      types.Part(text="Trailing without sig", thought=True),
  ]
  aggregated = _aggregate_streaming_thought_parts(parts)
  assert len(aggregated) == 3
  assert aggregated[0].text == "First block text."
  assert aggregated[0].thought_signature == b"sig1"
  assert aggregated[1].text == "Second block"
  assert aggregated[1].thought_signature == b"sig2"
  assert aggregated[2].text == "Trailing without sig"
  assert aggregated[2].thought_signature is None


def test_aggregate_streaming_thought_parts_preserves_empty_vs_none_text():
  """Standalone signed thought parts preserve text='' vs text=None."""
  empty_text_parts = _aggregate_streaming_thought_parts([
      types.Part(text="", thought=True, thought_signature=b"sig_empty"),
  ])
  assert len(empty_text_parts) == 1
  assert empty_text_parts[0].text == ""
  assert empty_text_parts[0].thought_signature == b"sig_empty"

  none_text_parts = _aggregate_streaming_thought_parts([
      types.Part(text=None, thought=True, thought_signature=b"sig_none"),
  ])
  assert len(none_text_parts) == 1
  assert none_text_parts[0].text is None
  assert none_text_parts[0].thought_signature == b"sig_none"


def test_convert_reasoning_value_to_parts_flat_string_unchanged():
  """Flat string reasoning still produces thought parts without signature."""
  parts = _convert_reasoning_value_to_parts("simple reasoning text")
  assert len(parts) == 1
  assert parts[0].text == "simple reasoning text"
  assert parts[0].thought is True
  assert parts[0].thought_signature is None


@pytest.mark.asyncio
async def test_content_to_message_param_anthropic_outputs_thinking_blocks():
  """Anthropic model messages base64-encode thought signatures."""
  content = types.Content(
      role="model",
      parts=[
          types.Part(
              text="deep thought",
              thought=True,
              thought_signature=b"sig_round_trip",
          ),
          types.Part(text="Hello!"),
      ],
  )
  result = await _content_to_message_param(
      content, model="anthropic/claude-4-sonnet"
  )
  assert result["role"] == "assistant"
  assert result["thinking_blocks"] == [{
      "type": "thinking",
      "thinking": "deep thought",
      "signature": "c2lnX3JvdW5kX3RyaXA=",
  }]
  assert result.get("reasoning_content") is None
  assert result["content"] == "Hello!"


@pytest.mark.asyncio
async def test_content_to_message_param_anthropic_model_round_trip_preserves_signature():
  """Decoded signatures are re-encoded when rebuilding Anthropic messages."""
  response_message = {
      "role": "assistant",
      "content": "Final answer",
      "thinking_blocks": [{
          "type": "thinking",
          "thinking": "Let me reason...",
          "signature": "c2lnX2E=",
      }],
  }

  parts = _convert_reasoning_value_to_parts(
      _extract_reasoning_value(response_message)
  )
  content = types.Content(
      role="model",
      parts=parts + [types.Part(text="Final answer")],
  )

  result = await _content_to_message_param(
      content,
      provider="anthropic",
      model="anthropic/claude-4-sonnet",
  )

  assert result["thinking_blocks"] == [{
      "type": "thinking",
      "thinking": "Let me reason...",
      "signature": "c2lnX2E=",
  }]
  assert result.get("reasoning_content") is None


@pytest.mark.asyncio
async def test_content_to_message_param_anthropic_split_thinking_and_signature():
  """Combines separate thinking and signature parts into a single thinking_block."""
  content = types.Content(
      role="model",
      parts=[
          types.Part(text="deep thought", thought=True),
          types.Part(
              text="", thought=True, thought_signature=b"sig_round_trip"
          ),
          types.Part(text="Hello!"),
      ],
  )
  result = await _content_to_message_param(
      content, model="anthropic/claude-4-sonnet"
  )
  assert result["role"] == "assistant"
  assert "thinking_blocks" in result
  assert result.get("reasoning_content") is None
  blocks = result["thinking_blocks"]
  assert len(blocks) == 1
  assert blocks[0]["type"] == "thinking"
  assert blocks[0]["thinking"] == "deep thought"
  assert blocks[0]["signature"] == "c2lnX3JvdW5kX3RyaXA="
  assert result["content"] == "Hello!"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider,model",
    [
        ("anthropic", ""),
        ("vertex_ai", "claude-3-7-sonnet@20250219"),
        ("bedrock", "us.anthropic.claude-3-5-sonnet-20241022-v2:0"),
    ],
)
async def test_content_to_message_param_anthropic_route_preserves_empty_text_signed_thinking(
    provider,
    model,
):
  """Anthropic route fallback replays signed empty-text thinking blocks."""
  content = types.Content(
      role="model",
      parts=[
          types.Part(
              text="",
              thought=True,
              thought_signature=b"sig_empty_text",
          ),
          types.Part(text="", thought=True),
          types.Part(
              text=None,
              thought=True,
              thought_signature=b"opaque_other_provider",
          ),
          types.Part(text="Answer"),
      ],
  )
  result = await _content_to_message_param(
      content,
      provider=provider,
      model=model,
  )
  assert "thinking_blocks" not in result
  assert result["content"] == [
      {
          "type": "thinking",
          "thinking": "",
          "signature": "c2lnX2VtcHR5X3RleHQ=",
      },
      {"type": "text", "text": "Answer"},
  ]
  assert result.get("reasoning_content") is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider,model",
    [
        ("anthropic", ""),
        ("vertex_ai", "claude-3-7-sonnet@20250219"),
        ("bedrock", "us.anthropic.claude-3-5-sonnet-20241022-v2:0"),
    ],
)
async def test_content_to_message_param_anthropic_route_aggregates_split_thinking(
    provider,
    model,
):
  """Anthropic route fallback aggregates fragmented streaming thought parts."""
  content = types.Content(
      role="model",
      parts=[
          types.Part(text="deep ", thought=True),
          types.Part(text="thought", thought=True),
          types.Part(text="", thought=True, thought_signature=b"sig_split"),
          types.Part(text="Answer"),
      ],
  )
  result = await _content_to_message_param(
      content,
      provider=provider,
      model=model,
  )
  assert "thinking_blocks" not in result
  assert result["content"] == [
      {
          "type": "thinking",
          "thinking": "deep thought",
          "signature": "c2lnX3NwbGl0",
      },
      {"type": "text", "text": "Answer"},
  ]
  assert result.get("reasoning_content") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("thinking_text", ["", None])
async def test_content_to_message_param_anthropic_preserves_empty_text_signed_thinking(
    thinking_text,
):
  """Empty-text signed thinking blocks survive round-trip for Anthropic models."""
  response_message = {
      "role": "assistant",
      "content": "Final answer",
      "thinking_blocks": [{
          "type": "thinking",
          "thinking": thinking_text,
          "signature": "c2lnX2VtcHR5X3RleHQ=",
      }],
  }
  parts = _convert_reasoning_value_to_parts(
      _extract_reasoning_value(response_message)
  )
  assert len(parts) == 1
  assert parts[0].text == ""
  assert parts[0].thought is True
  assert parts[0].thought_signature == b"sig_empty_text"
  content = types.Content(
      role="model",
      parts=parts + [types.Part(text="Final answer")],
  )
  result = await _content_to_message_param(
      content,
      provider="anthropic",
      model="anthropic/claude-4-sonnet",
  )
  assert result["thinking_blocks"] == [{
      "type": "thinking",
      "thinking": "",
      "signature": "c2lnX2VtcHR5X3RleHQ=",
  }]
  assert result.get("reasoning_content") is None
  assert result["content"] == "Final answer"


@pytest.mark.asyncio
async def test_content_to_message_param_anthropic_skips_none_text_opaque_signature():
  """Opaque signature-only thought parts with text=None are not sent to Claude."""
  content = types.Content(
      role="model",
      parts=[
          types.Part(
              text=None,
              thought=True,
              thought_signature=b"opaque_other_provider",
          ),
          types.Part(text="Answer"),
      ],
  )
  model_result = await _content_to_message_param(
      content, model="anthropic/claude-4-sonnet"
  )
  assert "thinking_blocks" not in model_result
  assert model_result["content"] == "Answer"

  provider_result = await _content_to_message_param(
      content, provider="anthropic", model="anthropic/claude-4-sonnet"
  )
  assert "thinking_blocks" not in provider_result
  assert provider_result["content"] == [{"type": "text", "text": "Answer"}]


@pytest.mark.asyncio
async def test_content_to_message_param_non_anthropic_uses_reasoning_content():
  """For non-Anthropic models, reasoning_content is used as before."""
  content = types.Content(
      role="model",
      parts=[
          types.Part(text="thinking text", thought=True),
          types.Part(text="Answer"),
      ],
  )
  result = await _content_to_message_param(content, model="openai/gpt-4o")
  assert result["role"] == "assistant"
  assert result.get("reasoning_content") == "thinking text"
  assert "thinking_blocks" not in result


@pytest.mark.asyncio
async def test_anthropic_provider_thinking_blocks_round_trip():
  """End-to-end: thinking_blocks in response stay intact for Anthropic provider."""
  response_message = {
      "role": "assistant",
      "content": "Final answer",
      "thinking_blocks": [
          {
              "type": "thinking",
              "thinking": "Let me reason...",
              "signature": "c2lnX2E=",
          },
      ],
  }

  reasoning_value = _extract_reasoning_value(response_message)
  assert isinstance(reasoning_value, list)

  parts = _convert_reasoning_value_to_parts(reasoning_value)
  assert len(parts) == 1
  assert parts[0].thought_signature == b"sig_a"

  all_parts = parts + [
      types.Part(text="Final answer"),
      types.Part.from_function_call(name="add", args={"a": 1, "b": 2}),
  ]
  content = types.Content(role="model", parts=all_parts)

  msg = await _content_to_message_param(content, provider="anthropic")
  assert isinstance(msg["content"], list)
  assert msg["content"][0] == {
      "type": "thinking",
      "thinking": "Let me reason...",
      "signature": "c2lnX2E=",
  }
  assert msg["content"][1] == {"type": "text", "text": "Final answer"}
  assert msg["tool_calls"] is not None
  assert len(msg["tool_calls"]) == 1
  assert msg["tool_calls"][0]["function"]["name"] == "add"
  assert msg.get("reasoning_content") is None


@pytest.mark.asyncio
async def test_content_to_message_param_anthropic_no_signature_falls_back():
  """Anthropic model with thought parts but no signatures uses reasoning_content."""
  content = types.Content(
      role="model",
      parts=[
          types.Part(text="thinking without sig", thought=True),
          types.Part(text="Response"),
      ],
  )
  result = await _content_to_message_param(
      content, model="anthropic/claude-4-sonnet"
  )
  assert result.get("reasoning_content") == "thinking without sig"
  assert "thinking_blocks" not in result


@pytest.mark.parametrize(
    "provider,model,expected",
    [
        ("anthropic", "anthropic/claude-3-5-sonnet", True),
        ("anthropic", "", True),  # anthropic always routes to Claude
        ("bedrock", "bedrock/anthropic.claude-3-5-sonnet", True),
        ("bedrock", "bedrock/meta.llama3-70b-instruct-v1:0", False),
        ("vertex_ai", "vertex_ai/claude-3-5-sonnet@20241022", True),
        ("vertex_ai", "vertex_ai/gemini-2.5-flash", False),
        ("vertex_ai", "claude-3-7-sonnet@20250219", True),
        ("bedrock", "us.anthropic.claude-3-5-sonnet-20241022-v2:0", True),
        ("vertex_ai", "gemini-2.5-flash", False),
        ("bedrock", "meta.llama3-70b-instruct-v1:0", False),
        ("openai", "openai/gpt-4o", False),
        ("", "", False),
    ],
)
def test_is_anthropic_route(provider, model, expected):
  assert _is_anthropic_route(provider, model) is expected


def test_convert_reasoning_value_to_parts_empty_thinking_does_not_fall_through():
  """An empty thinking block is skipped, not parsed via the text fallback."""
  thinking_blocks = [
      {
          "type": "thinking",
          "thinking": "",
          "text": "leaked",
          "signature": "",
      },
  ]
  parts = _convert_reasoning_value_to_parts(thinking_blocks)
  assert parts == []


@pytest.mark.asyncio
async def test_content_to_message_param_bedrock_non_claude_no_thinking_blocks():
  """bedrock + non-Claude model must not get Anthropic thinking-block formatting."""
  content = types.Content(
      role="model",
      parts=[
          types.Part(text="thinking text", thought=True),
          types.Part(text="Answer"),
      ],
  )
  result = await _content_to_message_param(
      content,
      provider="bedrock",
      model="bedrock/meta.llama3-70b-instruct-v1:0",
  )
  assert result.get("reasoning_content") == "thinking text"
  assert "thinking_blocks" not in result
  body = result.get("content")
  assert not (
      isinstance(body, list)
      and any(isinstance(b, dict) and b.get("type") == "thinking" for b in body)
  )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider, model, custom_llm_provider",
    [
        ("groq", "groq/openai/gpt-oss-120b", None),
        ("openai", "openai/gpt-oss-120b", "groq"),
    ],
)
async def test_content_to_message_param_groq_omits_reasoning_content(
    provider, model, custom_llm_provider
):
  """Groq rejects reasoning_content in outbound assistant messages."""
  content = types.Content(
      role="model",
      parts=[
          types.Part(text="thinking text", thought=True),
          types.Part(text="Answer"),
      ],
  )
  result = await _content_to_message_param(
      content,
      provider=provider,
      model=model,
      custom_llm_provider=custom_llm_provider,
  )
  assert result.get("reasoning_content") is None
  assert result["content"] == "Answer"


@pytest.mark.asyncio
async def test_get_completion_inputs_groq_model_omits_reasoning_content():
  """A groq/ model prefix alone omits reasoning_content from history."""
  llm_request = LlmRequest(
      model="groq/openai/gpt-oss-120b",
      contents=[
          types.Content(role="user", parts=[types.Part(text="Hi")]),
          types.Content(
              role="model",
              parts=[
                  types.Part(text="thinking text", thought=True),
                  types.Part(text="Answer"),
              ],
          ),
          types.Content(role="user", parts=[types.Part(text="Again")]),
      ],
      config=types.GenerateContentConfig(tools=[]),
  )

  messages, _, _, _, _ = await _get_completion_inputs(
      llm_request, model="groq/openai/gpt-oss-120b"
  )

  assert messages[1]["role"] == "assistant"
  assert messages[1]["content"] == "Answer"
  assert messages[1].get("reasoning_content") is None


@pytest.mark.asyncio
async def test_content_to_message_param_bedrock_claude_embeds_thinking_blocks():
  """bedrock + Claude model embeds thinking blocks in the content list."""
  content = types.Content(
      role="model",
      parts=[
          types.Part(text="thinking text", thought=True),
          types.Part(text="Answer"),
      ],
  )
  result = await _content_to_message_param(
      content,
      provider="bedrock",
      model="bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0",
  )
  assert isinstance(result["content"], list)
  assert result["content"][0] == {
      "type": "thinking",
      "thinking": "thinking text",
  }
  assert result.get("reasoning_content") is None


@pytest.mark.asyncio
async def test_content_to_message_param_vertex_gemini_no_thinking_blocks():
  """vertex_ai + Gemini model must not get Anthropic thinking-block formatting."""
  content = types.Content(
      role="model",
      parts=[
          types.Part(text="thinking text", thought=True),
          types.Part(text="Answer"),
      ],
  )
  result = await _content_to_message_param(
      content,
      provider="vertex_ai",
      model="vertex_ai/gemini-2.5-flash",
  )
  assert result.get("reasoning_content") == "thinking text"
  assert "thinking_blocks" not in result
  body = result.get("content")
  assert not (
      isinstance(body, list)
      and any(isinstance(b, dict) and b.get("type") == "thinking" for b in body)
  )


@pytest.mark.asyncio
async def test_content_to_message_param_anthropic_provider_embeds_thinking_blocks():
  """provider 'anthropic' always embeds thinking blocks in the content list."""
  content = types.Content(
      role="model",
      parts=[
          types.Part(text="thinking text", thought=True),
          types.Part(text="Answer"),
      ],
  )
  result = await _content_to_message_param(
      content,
      provider="anthropic",
      model="anthropic/claude-3-5-sonnet",
  )
  assert isinstance(result["content"], list)
  assert result["content"][0] == {
      "type": "thinking",
      "thinking": "thinking text",
  }
  assert result.get("reasoning_content") is None


@pytest.mark.asyncio
async def test_content_to_message_param_anthropic_aggregates_streaming_split_thinking():
  """Streaming splits one Anthropic thinking block across many parts:
  text-only chunks followed by a signature-only chunk at block_stop.
  _content_to_message_param must re-join them into one thinking_block.
  """
  content = types.Content(
      role="model",
      parts=[
          # Text-only chunks from streaming deltas (no signature)
          types.Part(text="The user wants ", thought=True),
          types.Part(text="GST research ", thought=True),
          types.Part(text="on secondment.", thought=True),
          # Final signature-only chunk (empty text, signature carries the whole block)
          types.Part(
              text="", thought=True, thought_signature=b"ErEDClsIDBACGAIfull"
          ),
          # Non-thought response content
          types.Part.from_function_call(name="create_plan", args={"q": "test"}),
      ],
  )
  result = await _content_to_message_param(
      content, model="anthropic/claude-4-sonnet"
  )
  # One aggregated thinking block with combined text and the block's signature
  blocks = result["thinking_blocks"]
  assert len(blocks) == 1
  assert blocks[0]["type"] == "thinking"
  assert blocks[0]["thinking"] == "The user wants GST research on secondment."
  assert blocks[0]["signature"] == "RXJFRENsc0lEQkFDR0FJZnVsbA=="
  # Legacy reasoning_content is not set when the Anthropic branch takes
  assert result.get("reasoning_content") is None


def test_model_response_to_chunk_preserves_signature_only_delta():
  """Anthropic streams a final thinking delta where content and
  reasoning_content are empty but thinking_blocks carries the signature.
  _has_meaningful_signal must recognize thinking_blocks as signal so the
  signature survives into a ReasoningChunk.
  """
  stream = ModelResponseStream(
      id="x",
      created=0,
      model="claude",
      choices=[
          StreamingChoices(
              index=0,
              delta=Delta(
                  role=None,
                  content="",
                  reasoning_content="",
                  thinking_blocks=[{
                      "type": "thinking",
                      "thinking": "",
                      "signature": "SignatureOnlyChunk",
                  }],
              ),
          )
      ],
  )
  chunks = list(_model_response_to_chunk(stream))
  reasoning_chunks = [c for c, _ in chunks if isinstance(c, ReasoningChunk)]
  assert len(reasoning_chunks) == 1
  parts = reasoning_chunks[0].parts
  assert len(parts) == 1
  assert parts[0].text == ""
  assert parts[0].thought is True
  assert parts[0].thought_signature == b"SignatureOnlyChunk"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "log_level,should_call",
    [
        (logging.WARNING, False),
        (logging.INFO, False),
        (logging.DEBUG, True),
    ],
)
async def test_generate_content_async_skips_request_log_build_above_debug(
    mock_acompletion, lite_llm_instance, log_level, should_call
):
  del mock_acompletion  # unused; lite_llm_instance is wired to it
  litellm_logger = logging.getLogger("google_adk.google.adk.models.lite_llm")
  original_level = litellm_logger.level
  litellm_logger.setLevel(log_level)
  try:
    with patch(
        "google.adk.models.lite_llm._build_request_log",
        return_value="log",
    ) as mock_build:
      async for _ in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION
      ):
        pass

      assert mock_build.called is should_call
  finally:
    litellm_logger.setLevel(original_level)


@pytest.mark.parametrize(
    "file_uri, expected",
    [
        ("file-abc123", True),
        ("assistant-abc123", True),
        ("https://example.com/file.pdf", False),
        ("not-a-file-id", False),
        ("", False),
        ("FILE-abc123", False),
    ],
)
def test_looks_like_openai_file_id(file_uri, expected):
  """Both `file-` and `assistant-` (Azure assistants) prefixes count as OpenAI file IDs."""
  assert _looks_like_openai_file_id(file_uri) is expected


@pytest.mark.parametrize(
    "file_uri, expected",
    [
        ("file-abc123", "file-<redacted>"),
        ("assistant-abc123", "assistant-<redacted>"),
    ],
)
def test_redact_file_uri_for_log_openai_prefixes(file_uri, expected):
  """OpenAI-style IDs are redacted while preserving the prefix kind."""
  assert _redact_file_uri_for_log(file_uri) == expected


def test_redact_file_uri_for_log_uses_display_name_when_provided():
  assert (
      _redact_file_uri_for_log("file-abc123", display_name="my.pdf") == "my.pdf"
  )


def test_redact_file_uri_for_log_http_url_keeps_scheme_and_tail():
  assert (
      _redact_file_uri_for_log("https://example.com/path/file.pdf")
      == "https://<redacted>/file.pdf"
  )


@pytest.mark.asyncio
async def test_generate_content_async_passes_http_options_headers_as_extra_headers(
    mock_acompletion, lite_llm_instance
):
  """Test that http_options.headers from LlmRequest are forwarded to litellm."""
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user", parts=[types.Part.from_text(text="Test prompt")]
          )
      ],
      config=types.GenerateContentConfig(
          http_options=types.HttpOptions(
              headers={"X-User-Id": "user-123", "X-Trace-Id": "trace-abc"}
          )
      ),
  )

  async for _ in lite_llm_instance.generate_content_async(llm_request):
    pass

  mock_acompletion.assert_called_once()
  _, kwargs = mock_acompletion.call_args
  assert "extra_headers" in kwargs
  assert kwargs["extra_headers"]["X-User-Id"] == "user-123"
  assert kwargs["extra_headers"]["X-Trace-Id"] == "trace-abc"


@pytest.mark.asyncio
async def test_generate_content_async_merges_http_options_with_existing_extra_headers(
    mock_response,
):
  """Test that http_options.headers merge with pre-existing extra_headers."""
  mock_acompletion = AsyncMock(return_value=mock_response)
  mock_client = MockLLMClient(mock_acompletion, Mock())
  # Create instance with pre-existing extra_headers via kwargs
  lite_llm_with_extra = LiteLlm(
      model="test_model",
      llm_client=mock_client,
      extra_headers={"X-Api-Key": "secret-key"},
  )

  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user", parts=[types.Part.from_text(text="Test prompt")]
          )
      ],
      config=types.GenerateContentConfig(
          http_options=types.HttpOptions(headers={"X-User-Id": "user-456"})
      ),
  )

  async for _ in lite_llm_with_extra.generate_content_async(llm_request):
    pass

  mock_acompletion.assert_called_once()
  _, kwargs = mock_acompletion.call_args
  assert "extra_headers" in kwargs
  # Both existing and new headers should be present
  assert kwargs["extra_headers"]["X-Api-Key"] == "secret-key"
  assert kwargs["extra_headers"]["X-User-Id"] == "user-456"


@pytest.mark.asyncio
async def test_generate_content_async_http_options_headers_override_existing(
    mock_response,
):
  """Test that http_options.headers override same-key extra_headers from init."""
  mock_acompletion = AsyncMock(return_value=mock_response)
  mock_client = MockLLMClient(mock_acompletion, Mock())
  lite_llm_with_extra = LiteLlm(
      model="test_model",
      llm_client=mock_client,
      extra_headers={"X-Override-Me": "old-value"},
  )

  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user", parts=[types.Part.from_text(text="Test prompt")]
          )
      ],
      config=types.GenerateContentConfig(
          http_options=types.HttpOptions(headers={"X-Override-Me": "new-value"})
      ),
  )

  async for _ in lite_llm_with_extra.generate_content_async(llm_request):
    pass

  mock_acompletion.assert_called_once()
  _, kwargs = mock_acompletion.call_args
  # Request-level headers should override init-level headers
  assert kwargs["extra_headers"]["X-Override-Me"] == "new-value"


@pytest.mark.asyncio
async def test_generate_content_async_passes_http_options_timeout(
    mock_acompletion, lite_llm_instance
):
  """Test that http_options.timeout is forwarded to litellm."""

  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user", parts=[types.Part.from_text(text="Test prompt")]
          )
      ],
      config=types.GenerateContentConfig(
          http_options=types.HttpOptions(timeout=30000)
      ),
  )

  async for _ in lite_llm_instance.generate_content_async(llm_request):
    pass

  mock_acompletion.assert_called_once()
  _, kwargs = mock_acompletion.call_args
  assert "timeout" in kwargs
  # 30000ms in, 30s out.
  assert kwargs["timeout"] == 30


@pytest.mark.asyncio
async def test_generate_content_async_converts_http_options_timeout_to_seconds(
    mock_acompletion, lite_llm_instance
):
  """http_options.timeout is milliseconds; litellm's timeout is seconds."""

  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user", parts=[types.Part.from_text(text="Test prompt")]
          )
      ],
      config=types.GenerateContentConfig(
          http_options=types.HttpOptions(timeout=1500)
      ),
  )

  async for _ in lite_llm_instance.generate_content_async(llm_request):
    pass

  mock_acompletion.assert_called_once()
  _, kwargs = mock_acompletion.call_args
  assert kwargs["timeout"] == 1.5


@pytest.mark.asyncio
async def test_generate_content_async_passes_http_options_retry_options(
    mock_acompletion, lite_llm_instance
):
  """Test that http_options.retry_options is forwarded to litellm."""

  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user", parts=[types.Part.from_text(text="Test prompt")]
          )
      ],
      config=types.GenerateContentConfig(
          http_options=types.HttpOptions(
              retry_options=types.HttpRetryOptions(
                  attempts=3,
              )
          )
      ),
  )

  async for _ in lite_llm_instance.generate_content_async(llm_request):
    pass

  mock_acompletion.assert_called_once()
  _, kwargs = mock_acompletion.call_args
  assert "num_retries" in kwargs
  assert kwargs["num_retries"] == 3


@pytest.mark.asyncio
async def test_generate_content_async_passes_http_options_extra_body(
    mock_acompletion, lite_llm_instance
):
  """Test that http_options.extra_body is forwarded to litellm."""

  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user", parts=[types.Part.from_text(text="Test prompt")]
          )
      ],
      config=types.GenerateContentConfig(
          http_options=types.HttpOptions(
              extra_body={"custom_field": "custom_value", "priority": "high"}
          )
      ),
  )

  async for _ in lite_llm_instance.generate_content_async(llm_request):
    pass

  mock_acompletion.assert_called_once()
  _, kwargs = mock_acompletion.call_args
  assert "extra_body" in kwargs
  assert kwargs["extra_body"]["custom_field"] == "custom_value"
  assert kwargs["extra_body"]["priority"] == "high"


@pytest.mark.asyncio
async def test_generate_content_async_merges_extra_body_with_constructor(
    mock_acompletion, mock_client
):
  """http_options.extra_body is merged into the constructor's extra_body."""
  constructor_extra_body = {"metadata": {"team": "a"}, "priority": "low"}
  lite_llm_instance = LiteLlm(
      model="test_model",
      llm_client=mock_client,
      extra_body=constructor_extra_body,
  )
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user", parts=[types.Part.from_text(text="Test prompt")]
          )
      ],
      config=types.GenerateContentConfig(
          http_options=types.HttpOptions(
              extra_body={"priority": "high", "custom_field": "custom_value"}
          )
      ),
  )

  async for _ in lite_llm_instance.generate_content_async(llm_request):
    pass

  mock_acompletion.assert_called_once()
  _, kwargs = mock_acompletion.call_args
  assert kwargs["extra_body"] == {
      "metadata": {"team": "a"},
      "priority": "high",
      "custom_field": "custom_value",
  }
  # The constructor's dict is not mutated across requests.
  assert constructor_extra_body == {
      "metadata": {"team": "a"},
      "priority": "low",
  }


def _split_into_chunks(text, sizes):
  pieces = []
  pos = 0
  for size in sizes:
    pieces.append(text[pos : pos + size])
    pos += size
  if pos < len(text):
    pieces.append(text[pos:])
  return pieces


def test_brace_depth_tracker_simple_object():
  tracker = _BraceDepthTracker()
  assert tracker.feed('{"a": 1}') is True


def test_brace_depth_tracker_empty_object():
  tracker = _BraceDepthTracker()
  assert tracker.feed("{}") is True


def test_brace_depth_tracker_only_opens():
  tracker = _BraceDepthTracker()
  assert tracker.feed('{"a": ') is False


def test_brace_depth_tracker_completes_after_more_fragments():
  tracker = _BraceDepthTracker()
  assert tracker.feed('{"a": ') is False
  assert tracker.feed('"b"') is False
  assert tracker.feed("}") is True


def test_brace_depth_tracker_nested_objects():
  tracker = _BraceDepthTracker()
  assert tracker.feed('{"a": {"b": {"c": 1}}}') is True


def test_brace_depth_tracker_nested_split_across_fragments():
  tracker = _BraceDepthTracker()
  fragments = _split_into_chunks(
      '{"a": {"b": {"c": 1}, "d": [1, 2, 3]}, "e": "f"}', [3, 5, 4, 7, 9, 2, 1]
  )
  closes = [tracker.feed(f) for f in fragments]
  assert sum(closes) == 1
  assert closes[-1] is True


def test_brace_depth_tracker_string_with_braces_ignored():
  tracker = _BraceDepthTracker()
  # Braces inside strings must not affect depth.
  assert tracker.feed('{"x": "{}{{}}"}') is True


def test_brace_depth_tracker_string_with_braces_split_across_fragments():
  tracker = _BraceDepthTracker()
  fragments = ['{"x": "', "abc{def", "}ghi", '"}']
  closes = [tracker.feed(f) for f in fragments]
  assert closes == [False, False, False, True]


def test_brace_depth_tracker_escaped_quote_in_string():
  tracker = _BraceDepthTracker()
  # Escaped quote should not end the string; the trailing } closes the obj.
  assert tracker.feed(r'{"x": "a\"b}c"}') is True


def test_brace_depth_tracker_escaped_backslash_then_quote_ends_string():
  tracker = _BraceDepthTracker()
  # \\ is an escaped backslash; the next " ends the string. Then } closes.
  assert tracker.feed(r'{"x": "a\\"}') is True


def test_brace_depth_tracker_escape_split_across_fragments():
  tracker = _BraceDepthTracker()
  # Backslash arrives in one fragment, the escaped quote in the next.
  fragments = ['{"x": "a', "\\", '"', 'b"}']
  closes = [tracker.feed(f) for f in fragments]
  assert closes == [False, False, False, True]


def test_brace_depth_tracker_two_consecutive_objects():
  tracker = _BraceDepthTracker()
  assert tracker.feed('{"a": 1}{"b": 2}') is True


def test_brace_depth_tracker_one_char_at_a_time():
  tracker = _BraceDepthTracker()
  text = '{"key": {"nested": "v{}al"}, "n": 42}'
  closes = [tracker.feed(ch) for ch in text]
  assert sum(closes) == 1
  assert closes[-1] is True


def test_brace_depth_tracker_leading_whitespace_ignored():
  tracker = _BraceDepthTracker()
  assert tracker.feed('   \n  {"a": 1}') is True


def _function_chunks_for_args(arg_fragments):
  return [
      FunctionChunk(
          id="call_xyz" if i == 0 else None,
          name="my_func" if i == 0 else None,
          args=fragment,
          index=0,
      )
      for i, fragment in enumerate(arg_fragments)
  ]


def _stream_chunks_from_function_chunks(function_chunks):
  stream = []
  for chunk in function_chunks:
    delta_kwargs = {"role": "assistant"}
    if chunk.args is not None:
      delta_kwargs["tool_calls"] = [
          ChatCompletionDeltaToolCall(
              type="function",
              id=chunk.id,
              function=Function(name=chunk.name, arguments=chunk.args),
              index=chunk.index,
          )
      ]
    stream.append(
        ModelResponseStream(
            choices=[
                StreamingChoices(
                    finish_reason=None, delta=Delta(**delta_kwargs)
                )
            ]
        )
    )
  stream.append(
      ModelResponseStream(
          choices=[StreamingChoices(finish_reason="tool_calls", delta=Delta())]
      )
  )
  return stream


@pytest.mark.asyncio
async def test_streaming_tool_call_args_assembled_from_many_fragments(
    mock_completion, lite_llm_instance
):
  full_args = (
      '{"city": "San Francisco", "details": {"radius": 5, "tags": ["a{}",'
      ' "b\\"c"]}}'
  )
  fragments = _split_into_chunks(full_args, [4, 6, 1, 8, 3, 11, 2, 9, 7, 5, 1])
  mock_completion.return_value = iter(
      _stream_chunks_from_function_chunks(_function_chunks_for_args(fragments))
  )

  responses = [
      r
      async for r in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]

  assert len(responses) == 13
  assert all(r.partial is True for r in responses[:12])
  assert responses[12].partial is False
  assert all(
      r.content.parts[0].function_call.will_continue is True
      for r in responses[:12]
  )

  all_partial_args = [
      p
      for r in responses[:12]
      if r.content.parts[0].function_call.partial_args
      for p in r.content.parts[0].function_call.partial_args
  ]
  assert all_partial_args
  paths = {p.json_path for p in all_partial_args}
  assert "$.city" in paths
  assert "$.details.radius" in paths
  assert "$.details.tags[0]" in paths
  assert "$.details.tags[1]" in paths

  function_call = responses[12].content.parts[0].function_call
  assert function_call.name == "my_func"
  assert function_call.id == "call_xyz"
  assert function_call.args == json.loads(full_args)


async def _count_full_buffer_loads(
    lite_llm_instance, mock_completion, full_args, fragments
):
  mock_completion.return_value = iter(
      _stream_chunks_from_function_chunks(_function_chunks_for_args(fragments))
  )
  real_loads = json.loads
  with patch(
      "google.adk.models.lite_llm.json.loads", side_effect=real_loads
  ) as patched_loads:
    responses = [
        r
        async for r in lite_llm_instance.generate_content_async(
            LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
        )
    ]
  full_buffer_calls = [
      c
      for c in patched_loads.call_args_list
      if c.args and c.args[0] == full_args
  ]
  return responses, len(full_buffer_calls)


@pytest.mark.asyncio
async def test_streaming_tool_call_json_loads_count_independent_of_fragment_count(
    mock_completion, lite_llm_instance
):
  # The previous implementation called json.loads(buffer) after every
  # fragment, so the count grew with the fragment count (O(N) calls and
  # O(N^2) total parse cost). The fix makes the count constant.
  full_args = '{"a": 1, "b": {"c": 2}}'
  one_chunk = [full_args]
  one_char_at_a_time = _split_into_chunks(full_args, [1] * len(full_args))

  _, count_one_chunk = await _count_full_buffer_loads(
      lite_llm_instance, mock_completion, full_args, one_chunk
  )
  _, count_many_chunks = await _count_full_buffer_loads(
      lite_llm_instance, mock_completion, full_args, one_char_at_a_time
  )
  assert count_one_chunk == count_many_chunks


@pytest.mark.asyncio
async def test_streaming_tool_call_brace_in_string_does_not_falsely_complete(
    mock_completion, lite_llm_instance
):
  # The closing brace inside the string must not advance fallback_index.
  # If it did, the second tool call would be merged into a single bucket
  # and the assembled args would be invalid.
  full_args_a = '{"text": "a{b}c"}'
  full_args_b = '{"x": 1}'
  fragments_a = _split_into_chunks(full_args_a, [1] * len(full_args_a))
  fragments_b = _split_into_chunks(full_args_b, [1] * len(full_args_b))

  function_chunks = _function_chunks_for_args(fragments_a)
  # Second tool call: provider emits no index, relies on fallback_index advance.
  for i, fragment in enumerate(fragments_b):
    function_chunks.append(
        FunctionChunk(
            id="call_2" if i == 0 else None,
            name="other_func" if i == 0 else None,
            args=fragment,
            index=0,
        )
    )

  mock_completion.return_value = iter(
      _stream_chunks_from_function_chunks(function_chunks)
  )

  responses = [
      r
      async for r in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]

  assert len(responses) == 26
  assert all(r.partial is True for r in responses[:25])
  assert responses[25].partial is False
  assert all(
      r.content.parts[0].function_call.will_continue is True
      for r in responses[:25]
  )

  all_partial_args_2 = [
      p
      for r in responses[:25]
      if r.content.parts[0].function_call.partial_args
      for p in r.content.parts[0].function_call.partial_args
  ]
  assert all_partial_args_2
  paths_2 = {p.json_path for p in all_partial_args_2}
  assert "$.text" in paths_2
  assert "$.x" in paths_2

  parts = responses[25].content.parts
  assert len(parts) == 2
  args_by_name = {p.function_call.name: p.function_call.args for p in parts}
  assert args_by_name["my_func"] == json.loads(full_args_a)
  assert args_by_name["other_func"] == json.loads(full_args_b)


def _reasoning_stream_chunks(deltas, finish_reason="stop"):
  stream = [
      ModelResponseStream(
          choices=[
              StreamingChoices(
                  finish_reason=None, delta=Delta(role="assistant", **kwargs)
              )
          ]
      )
      for kwargs in deltas
  ]
  stream.append(
      ModelResponseStream(
          choices=[StreamingChoices(finish_reason=finish_reason, delta=Delta())]
      )
  )
  return stream


def _text_stream_chunks(text_fragments, finish_reason="stop"):
  return _reasoning_stream_chunks(
      [{"content": fragment} for fragment in text_fragments],
      finish_reason=finish_reason,
  )


@pytest.mark.asyncio
async def test_streaming_text_assembled_from_many_fragments(
    mock_completion, lite_llm_instance
):
  full_text = "".join(f"token-{i} " for i in range(500))
  fragments = _split_into_chunks(full_text, [7] * (len(full_text) // 7))
  mock_completion.return_value = iter(_text_stream_chunks(fragments))

  responses = [
      r
      async for r in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]

  partials = [r for r in responses if r.partial]
  aggregated = [r for r in responses if not r.partial]
  assert [p.content.parts[0].text for p in partials] == fragments
  assert len(aggregated) == 1
  assert aggregated[0].content.parts[0].text == full_text


@pytest.mark.asyncio
async def test_streaming_reasoning_assembled_from_many_fragments(
    mock_completion, lite_llm_instance
):
  # Providers that carry no thought signature (xAI, OpenAI, Ollama) stream
  # reasoning one delta per token. The aggregated response has to join them the
  # way the text buffer does, or the stored event holds one part per token.
  full_reasoning = "".join(f"token-{i} " for i in range(50))
  fragments = _split_into_chunks(
      full_reasoning, [7] * (len(full_reasoning) // 7)
  )
  mock_completion.return_value = iter(
      _reasoning_stream_chunks(
          [{"reasoning_content": fragment} for fragment in fragments]
      )
  )

  responses = [
      r
      async for r in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]

  partials = [r for r in responses if r.partial]
  aggregated = [r for r in responses if not r.partial]
  assert [p.content.parts[0].text for p in partials] == fragments
  assert len(aggregated) == 1
  parts = aggregated[0].content.parts
  assert len(parts) == 1
  assert parts[0].thought is True
  assert parts[0].text == full_reasoning


@pytest.mark.asyncio
async def test_streaming_reasoning_keeps_thinking_block_boundaries(
    mock_completion, lite_llm_instance
):
  # Anthropic closes each thinking block with a signature-only delta, and the
  # signature only matches the text of its own block, so blocks must aggregate
  # one part each rather than collapsing into one.
  mock_completion.return_value = iter(
      _reasoning_stream_chunks([
          {
              "thinking_blocks": [
                  {"type": "thinking", "thinking": "First half "}
              ]
          },
          {
              "thinking_blocks": [
                  {"type": "thinking", "thinking": "of block one."}
              ]
          },
          {
              "thinking_blocks": [{
                  "type": "thinking",
                  "thinking": "",
                  "signature": "c2lnLW9uZQ==",
              }]
          },
          {"thinking_blocks": [{"type": "thinking", "thinking": "Block two."}]},
          {
              "thinking_blocks": [{
                  "type": "thinking",
                  "thinking": "",
                  "signature": "c2lnLXR3bw==",
              }]
          },
      ])
  )

  responses = [
      r
      async for r in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]

  aggregated = [r for r in responses if not r.partial]
  assert len(aggregated) == 1
  parts = aggregated[0].content.parts
  assert len(parts) == 2
  assert parts[0].text == "First half of block one."
  assert parts[0].thought_signature == b"sig-one"
  assert parts[1].text == "Block two."
  assert parts[1].thought_signature == b"sig-two"


@pytest.mark.asyncio
async def test_streaming_reasoning_with_tool_call(
    mock_completion, lite_llm_instance
):
  # Streamed reasoning preceding a tool call (e.g. Anthropic thinking with
  # tool use) must aggregate into thought parts on the finalized tool call
  # response.
  thinking_deltas = [
      {"thinking_blocks": [{"type": "thinking", "thinking": "Let's call "}]},
      {"thinking_blocks": [{"type": "thinking", "thinking": "the tool."}]},
      {
          "thinking_blocks": [{
              "type": "thinking",
              "thinking": "",
              "signature": "c2lnLXRvb2w=",
          }]
      },
  ]
  tool_chunks = _function_chunks_for_args(['{"city": "Paris"}'])
  stream = _reasoning_stream_chunks(thinking_deltas)[:-1]
  stream.extend(_stream_chunks_from_function_chunks(tool_chunks))
  mock_completion.return_value = iter(stream)

  responses = [
      r
      async for r in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]

  aggregated = [r for r in responses if not r.partial]
  assert len(aggregated) == 1
  parts = aggregated[0].content.parts
  assert len(parts) == 2
  assert parts[0].thought is True
  assert parts[0].text == "Let's call the tool."
  assert parts[0].thought_signature == b"sig-tool"
  assert parts[1].function_call.name == "my_func"
  assert parts[1].function_call.args == {"city": "Paris"}


@pytest.mark.asyncio
async def test_streaming_buffers_hold_fragments_instead_of_growing_copies(
    mock_completion, lite_llm_instance
):
  # `+=` onto a closure cell or a dict item does not get CPython's in-place
  # unicode concat, so it re-copies the whole buffer on every chunk and makes
  # a stream quadratic in its own length. Both buffers must stay lists of the
  # raw fragments, so each chunk costs only its own length.
  arg_fragments = ['{"a": ', "1, ", '"b": 2}']
  text_fragments = ["alpha ", "beta"]
  stream = _stream_chunks_from_function_chunks(
      _function_chunks_for_args(arg_fragments)
  )[:-1]
  stream.extend(_text_stream_chunks(text_fragments)[:-1])
  mock_completion.return_value = iter(stream)

  responses = lite_llm_instance.generate_content_async(
      LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
  )
  try:
    # Skip the 3 partial function call responses
    await responses.__anext__()
    await responses.__anext__()
    await responses.__anext__()
    # Suspends on the first partial text response, with both buffers filled.
    await responses.__anext__()
    buffers = responses.ag_frame.f_locals
    assert buffers["text_parts"] == text_fragments[:1]
    assert buffers["function_calls"][0]["args_parts"] == arg_fragments
  finally:
    await responses.aclose()


@pytest.mark.asyncio
async def test_streaming_text_buffer_is_reset_between_aggregated_responses(
    mock_completion, lite_llm_instance
):
  stream = _text_stream_chunks(["first "])
  stream.extend(_text_stream_chunks(["second"]))
  mock_completion.return_value = iter(stream)

  responses = [
      r
      async for r in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]

  aggregated = [r for r in responses if not r.partial]
  assert len(aggregated) == 1
  assert aggregated[0].content.parts[0].text == "second"


def test_model_dump_json_excludes_llm_client():
  lite_llm_model = LiteLlm(model="test_model")

  dumped = lite_llm_model.model_dump(mode="json")
  dumped_json = lite_llm_model.model_dump_json()

  assert "llm_client" not in dumped
  assert "llm_client" not in json.loads(dumped_json)
  assert dumped["model"] == "test_model"


# ---------------------------------------------------------------------------
# Tests for tool_choice propagation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_completion_inputs_tool_choice_none_without_tool_config():
  """tool_choice must be None when no tool_config is present."""
  llm_request = LlmRequest(
      contents=[
          types.Content(role="user", parts=[types.Part.from_text(text="Hello")])
      ],
  )

  _, _, _, _, tool_choice = await _get_completion_inputs(
      llm_request, model="openai/gpt-4o"
  )

  assert tool_choice is None


@pytest.mark.asyncio
async def test_get_completion_inputs_tool_choice_required_for_any_mode():
  """tool_choice must be 'required' when mode=ANY and tools are present."""
  llm_request = LlmRequest(
      contents=[
          types.Content(role="user", parts=[types.Part.from_text(text="Hello")])
      ],
      config=types.GenerateContentConfig(
          tools=[
              types.Tool(
                  function_declarations=[
                      types.FunctionDeclaration(
                          name="my_func", description="A func"
                      )
                  ]
              )
          ],
          tool_config=types.ToolConfig(
              function_calling_config=types.FunctionCallingConfig(
                  mode=types.FunctionCallingConfigMode.ANY
              )
          ),
      ),
  )

  _, _, _, _, tool_choice = await _get_completion_inputs(
      llm_request, model="openai/gpt-4o"
  )

  assert tool_choice == "required"


@pytest.mark.asyncio
async def test_get_completion_inputs_tool_choice_none_for_none_mode():
  """tool_choice must be 'none' when mode=NONE and tools are present."""
  llm_request = LlmRequest(
      contents=[
          types.Content(role="user", parts=[types.Part.from_text(text="Hello")])
      ],
      config=types.GenerateContentConfig(
          tools=[
              types.Tool(
                  function_declarations=[
                      types.FunctionDeclaration(
                          name="my_func", description="A func"
                      )
                  ]
              )
          ],
          tool_config=types.ToolConfig(
              function_calling_config=types.FunctionCallingConfig(
                  mode=types.FunctionCallingConfigMode.NONE
              )
          ),
      ),
  )

  _, _, _, _, tool_choice = await _get_completion_inputs(
      llm_request, model="openai/gpt-4o"
  )

  assert tool_choice == "none"


@pytest.mark.asyncio
async def test_get_completion_inputs_tool_choice_none_for_auto_mode():
  """tool_choice must be None (provider default) when mode=AUTO."""
  llm_request = LlmRequest(
      contents=[
          types.Content(role="user", parts=[types.Part.from_text(text="Hello")])
      ],
      config=types.GenerateContentConfig(
          tool_config=types.ToolConfig(
              function_calling_config=types.FunctionCallingConfig(
                  mode=types.FunctionCallingConfigMode.AUTO
              )
          )
      ),
  )

  _, _, _, _, tool_choice = await _get_completion_inputs(
      llm_request, model="openai/gpt-4o"
  )

  assert tool_choice is None


@pytest.mark.asyncio
async def test_generate_content_async_propagates_tool_choice_required(
    mock_acompletion, mock_completion
):
  """generate_content_async must pass tool_choice='required' to acompletion when tools are present."""
  llm_client = MockLLMClient(mock_acompletion, mock_completion)
  lite_llm_instance = LiteLlm(model="openai/gpt-4o", llm_client=llm_client)

  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user", parts=[types.Part.from_text(text="Call a tool")]
          )
      ],
      config=types.GenerateContentConfig(
          tools=[
              types.Tool(
                  function_declarations=[
                      types.FunctionDeclaration(
                          name="my_func", description="A func"
                      )
                  ]
              )
          ],
          tool_config=types.ToolConfig(
              function_calling_config=types.FunctionCallingConfig(
                  mode=types.FunctionCallingConfigMode.ANY
              )
          ),
      ),
  )

  async for _ in lite_llm_instance.generate_content_async(llm_request):
    pass

  mock_acompletion.assert_called_once()
  _, kwargs = mock_acompletion.call_args
  assert kwargs.get("tool_choice") == "required"


@pytest.mark.asyncio
async def test_generate_content_async_propagates_tool_choice_none_mode(
    mock_acompletion, mock_completion
):
  """generate_content_async must pass tool_choice='none' to acompletion for NONE mode when tools are present."""
  llm_client = MockLLMClient(mock_acompletion, mock_completion)
  lite_llm_instance = LiteLlm(model="openai/gpt-4o", llm_client=llm_client)

  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user", parts=[types.Part.from_text(text="No tools please")]
          )
      ],
      config=types.GenerateContentConfig(
          tools=[
              types.Tool(
                  function_declarations=[
                      types.FunctionDeclaration(
                          name="my_func", description="A func"
                      )
                  ]
              )
          ],
          tool_config=types.ToolConfig(
              function_calling_config=types.FunctionCallingConfig(
                  mode=types.FunctionCallingConfigMode.NONE
              )
          ),
      ),
  )

  async for _ in lite_llm_instance.generate_content_async(llm_request):
    pass

  mock_acompletion.assert_called_once()
  _, kwargs = mock_acompletion.call_args
  assert kwargs.get("tool_choice") == "none"


@pytest.mark.asyncio
async def test_generate_content_async_omits_tool_choice_for_auto_mode(
    mock_acompletion, mock_completion
):
  """generate_content_async must NOT include tool_choice in completion_args for AUTO."""
  llm_client = MockLLMClient(mock_acompletion, mock_completion)
  lite_llm_instance = LiteLlm(model="openai/gpt-4o", llm_client=llm_client)

  llm_request = LlmRequest(
      contents=[
          types.Content(role="user", parts=[types.Part.from_text(text="Hi")])
      ],
      config=types.GenerateContentConfig(
          tool_config=types.ToolConfig(
              function_calling_config=types.FunctionCallingConfig(
                  mode=types.FunctionCallingConfigMode.AUTO
              )
          )
      ),
  )

  async for _ in lite_llm_instance.generate_content_async(llm_request):
    pass

  mock_acompletion.assert_called_once()
  _, kwargs = mock_acompletion.call_args
  assert "tool_choice" not in kwargs


@pytest.mark.asyncio
async def test_generate_content_async_omits_tool_choice_without_tool_config(
    mock_acompletion, mock_completion
):
  """generate_content_async must NOT include tool_choice when no tool_config."""
  llm_client = MockLLMClient(mock_acompletion, mock_completion)
  lite_llm_instance = LiteLlm(model="openai/gpt-4o", llm_client=llm_client)

  llm_request = LlmRequest(
      contents=[
          types.Content(role="user", parts=[types.Part.from_text(text="Hi")])
      ],
  )

  async for _ in lite_llm_instance.generate_content_async(llm_request):
    pass

  mock_acompletion.assert_called_once()
  _, kwargs = mock_acompletion.call_args
  assert "tool_choice" not in kwargs


@pytest.mark.asyncio
async def test_get_completion_inputs_tool_choice_coerced_to_none_when_no_tools():
  """tool_choice must be coerced to None when mode=ANY but no function_declarations exist."""
  llm_request = LlmRequest(
      contents=[
          types.Content(role="user", parts=[types.Part.from_text(text="Hello")])
      ],
      config=types.GenerateContentConfig(
          tool_config=types.ToolConfig(
              function_calling_config=types.FunctionCallingConfig(
                  mode=types.FunctionCallingConfigMode.ANY
              )
          )
      ),
  )

  _, tools, _, _, tool_choice = await _get_completion_inputs(
      llm_request, model="openai/gpt-4o"
  )

  assert not tools
  assert tool_choice is None


@pytest.mark.asyncio
async def test_generate_content_async_omits_tool_choice_when_functions_override(
    mock_acompletion, mock_completion
):
  """When `functions` is passed as an additional kwarg, tools is nulled and tool_choice must also be dropped."""
  llm_client = MockLLMClient(mock_acompletion, mock_completion)
  lite_llm_instance = LiteLlm(
      model="openai/gpt-4o",
      llm_client=llm_client,
      functions=[{"name": "noop", "parameters": {"type": "object"}}],
  )

  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user", parts=[types.Part.from_text(text="Call something")]
          )
      ],
      config=types.GenerateContentConfig(
          tool_config=types.ToolConfig(
              function_calling_config=types.FunctionCallingConfig(
                  mode=types.FunctionCallingConfigMode.ANY
              )
          )
      ),
  )

  async for _ in lite_llm_instance.generate_content_async(llm_request):
    pass

  mock_acompletion.assert_called_once()
  _, kwargs = mock_acompletion.call_args
  assert kwargs.get("tools") is None
  assert "tool_choice" not in kwargs


def _cache_llm_request(cache_config=None, contents=None):
  return LlmRequest(
      contents=(
          list(contents)
          if contents is not None
          else [
              types.Content(
                  role="user", parts=[types.Part.from_text(text="Cache this")]
              )
          ]
      ),
      config=types.GenerateContentConfig(
          system_instruction="You are a helpful assistant",
      ),
      cache_config=cache_config,
  )


def _injection_points(mock_acompletion):
  _, kwargs = mock_acompletion.call_args
  return kwargs.get("cache_control_injection_points")


@pytest.mark.asyncio
async def test_no_cache_config_sends_no_injection_points(
    lite_llm_instance, mock_acompletion
):
  """Caching stays off unless the app configured it."""
  async for _ in lite_llm_instance.generate_content_async(_cache_llm_request()):
    pass

  assert _injection_points(mock_acompletion) is None


@pytest.mark.asyncio
async def test_cache_config_marks_system_and_last_message(
    lite_llm_instance, mock_acompletion
):
  """The stable head of the prompt and the conversation each get a point."""
  async for _ in lite_llm_instance.generate_content_async(
      _cache_llm_request(ContextCacheConfig())
  ):
    pass

  assert _injection_points(mock_acompletion) == [
      {
          "location": "message",
          "role": "system",
          "control": {"type": "ephemeral"},
      },
      {
          "location": "message",
          "index": -1,
          "control": {"type": "ephemeral"},
      },
  ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ttl_seconds,expected_control",
    [
        (300, {"type": "ephemeral"}),
        (1800, {"type": "ephemeral"}),
        (3599, {"type": "ephemeral"}),
        (3600, {"type": "ephemeral", "ttl": "1h"}),
        (86400, {"type": "ephemeral", "ttl": "1h"}),
    ],
)
async def test_cache_ttl_maps_onto_an_offered_lifetime(
    lite_llm_instance, mock_acompletion, ttl_seconds, expected_control
):
  """Five minutes or an hour; a shorter ask gets five minutes."""
  async for _ in lite_llm_instance.generate_content_async(
      _cache_llm_request(ContextCacheConfig(ttl_seconds=ttl_seconds))
  ):
    pass

  points = _injection_points(mock_acompletion)
  assert [point["control"] for point in points] == [expected_control] * 2


@pytest.mark.asyncio
async def test_cache_config_below_min_tokens_sends_no_injection_points(
    lite_llm_instance, mock_acompletion
):
  """A prompt the app called too small to cache is sent unmarked."""
  llm_request = _cache_llm_request(ContextCacheConfig(min_tokens=5000))
  llm_request.cacheable_contents_token_count = 4999

  async for _ in lite_llm_instance.generate_content_async(llm_request):
    pass

  assert _injection_points(mock_acompletion) is None


@pytest.mark.asyncio
async def test_cache_config_at_min_tokens_sends_injection_points(
    lite_llm_instance, mock_acompletion
):
  """Reaching the configured minimum is enough to start caching."""
  llm_request = _cache_llm_request(ContextCacheConfig(min_tokens=5000))
  llm_request.cacheable_contents_token_count = 5000

  async for _ in lite_llm_instance.generate_content_async(llm_request):
    pass

  assert len(_injection_points(mock_acompletion)) == 2


@pytest.mark.asyncio
async def test_injection_points_given_at_construction_are_kept(
    mock_client, mock_acompletion
):
  """A caller who named their own points knows their provider better."""
  chosen = [{"location": "tool_config"}]
  lite_llm_instance = LiteLlm(
      model="test_model",
      llm_client=mock_client,
      cache_control_injection_points=chosen,
  )

  async for _ in lite_llm_instance.generate_content_async(
      _cache_llm_request(ContextCacheConfig())
  ):
    pass

  assert _injection_points(mock_acompletion) == chosen


def test_to_litellm_response_format_strict_openai_schema_for_genai_schema():
  schema = types.Schema(
      type=types.Type.OBJECT,
      properties={
          "choice": types.Schema(
              any_of=[
                  types.Schema(type=types.Type.STRING),
                  types.Schema(type=types.Type.INTEGER),
              ]
          )
      },
      required=["choice"],
  )
  formatted = _to_litellm_response_format(schema, model="gpt-4o-mini")
  assert formatted["type"] == "json_schema"
  json_schema = formatted["json_schema"]["schema"]
  assert json_schema["type"] == "object"
  assert json_schema["additionalProperties"] is False
  assert json_schema["properties"]["choice"]["anyOf"] == [
      {"type": "string"},
      {"type": "integer"},
  ]


@pytest.mark.asyncio
async def test_streaming_tool_call_aborted_by_length(
    mock_completion, lite_llm_instance
):
  """If finish_reason=length on a chunk with args, partial will_continue remains True."""
  fragments = ['{"city": "San ', 'Francisco"}']
  stream = [
      ModelResponseStream(
          choices=[
              StreamingChoices(
                  finish_reason=None,
                  delta=Delta(
                      role="assistant",
                      tool_calls=[
                          ChatCompletionDeltaToolCall(
                              type="function",
                              id="call_xyz",
                              function=Function(
                                  name="my_func", arguments=fragments[0]
                              ),
                              index=0,
                          )
                      ],
                  ),
              )
          ]
      ),
      ModelResponseStream(
          choices=[
              StreamingChoices(
                  finish_reason="length",
                  delta=Delta(
                      role="assistant",
                      tool_calls=[
                          ChatCompletionDeltaToolCall(
                              type="function",
                              id=None,
                              function=Function(
                                  name=None, arguments=fragments[1]
                              ),
                              index=0,
                          )
                      ],
                  ),
              )
          ]
      ),
  ]
  mock_completion.return_value = iter(stream)

  responses = [
      r
      async for r in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]

  assert len(responses) == 3

  fc1 = responses[0].content.parts[0].function_call
  assert fc1.will_continue is True
  assert [pa.string_value for pa in fc1.partial_args] == ["San "]
  assert [pa.json_path for pa in fc1.partial_args] == ["$.city"]

  fc2 = responses[1].content.parts[0].function_call
  assert fc2.will_continue is True
  assert [pa.string_value for pa in fc2.partial_args] == ["Francisco"]
  assert [pa.json_path for pa in fc2.partial_args] == ["$.city"]

  final_fc = responses[2].content.parts[0].function_call
  assert final_fc.will_continue is None
  assert final_fc.args == {"city": "San Francisco"}
  assert responses[2].finish_reason == types.FinishReason.MAX_TOKENS


@pytest.mark.asyncio
async def test_streaming_tool_call_stop_with_args_does_not_flip_will_continue(
    mock_completion, lite_llm_instance
):
  """If finish_reason=stop on a chunk with args, will_continue should remain True.

  This is because we don't finalize on stop with args, but wait for a stop-only
  chunk.
  """
  fragments = ['{"city": "San ', 'Francisco"}']
  stream = [
      ModelResponseStream(
          choices=[
              StreamingChoices(
                  finish_reason=None,
                  delta=Delta(
                      role="assistant",
                      tool_calls=[
                          ChatCompletionDeltaToolCall(
                              type="function",
                              id="call_xyz",
                              function=Function(
                                  name="my_func", arguments=fragments[0]
                              ),
                              index=0,
                          )
                      ],
                  ),
              )
          ]
      ),
      ModelResponseStream(
          choices=[
              StreamingChoices(
                  finish_reason="stop",
                  delta=Delta(
                      role="assistant",
                      tool_calls=[
                          ChatCompletionDeltaToolCall(
                              type="function",
                              id=None,
                              function=Function(
                                  name=None, arguments=fragments[1]
                              ),
                              index=0,
                          )
                      ],
                  ),
              )
          ]
      ),
      ModelResponseStream(
          choices=[
              StreamingChoices(
                  finish_reason="stop",
                  delta=Delta(),
              )
          ]
      ),
  ]
  mock_completion.return_value = iter(stream)

  responses = [
      r
      async for r in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]

  assert len(responses) == 3

  fc1 = responses[0].content.parts[0].function_call
  assert fc1.will_continue is True
  assert [pa.string_value for pa in fc1.partial_args] == ["San "]
  assert [pa.json_path for pa in fc1.partial_args] == ["$.city"]

  fc2 = responses[1].content.parts[0].function_call
  assert fc2.will_continue is True  # Crucial: remains True
  assert [pa.string_value for pa in fc2.partial_args] == ["Francisco"]
  assert [pa.json_path for pa in fc2.partial_args] == ["$.city"]

  final_fc = responses[2].content.parts[0].function_call
  assert final_fc.will_continue is None
  assert final_fc.args == {"city": "San Francisco"}


@pytest.mark.asyncio
async def test_streaming_tool_call_partial_response_will_continue_true_on_tool_calls_chunk(
    mock_completion, lite_llm_instance
):
  fragments = ['{"city": "San ', 'Francisco"}']
  stream = [
      ModelResponseStream(
          choices=[
              StreamingChoices(
                  finish_reason=None,
                  delta=Delta(
                      role="assistant",
                      tool_calls=[
                          ChatCompletionDeltaToolCall(
                              type="function",
                              id="call_xyz",
                              function=Function(
                                  name="my_func", arguments=fragments[0]
                              ),
                              index=0,
                          )
                      ],
                  ),
              )
          ]
      ),
      ModelResponseStream(
          choices=[
              StreamingChoices(
                  finish_reason="tool_calls",
                  delta=Delta(
                      role="assistant",
                      tool_calls=[
                          ChatCompletionDeltaToolCall(
                              type="function",
                              id=None,
                              function=Function(
                                  name=None, arguments=fragments[1]
                              ),
                              index=0,
                          )
                      ],
                  ),
              )
          ]
      ),
  ]
  mock_completion.return_value = iter(stream)

  responses = [
      r
      async for r in lite_llm_instance.generate_content_async(
          LLM_REQUEST_WITH_FUNCTION_DECLARATION, stream=True
      )
  ]

  assert len(responses) == 3
  partial_responses = [r for r in responses if r.partial]
  assert len(partial_responses) == 2
  for r in partial_responses:
    assert r.content.parts[0].function_call.will_continue is True

  final_fc = responses[2].content.parts[0].function_call
  assert final_fc.will_continue is None
  assert final_fc.args == {"city": "San Francisco"}


@pytest.mark.usefixtures("isolated_proxy_env")
@pytest.mark.asyncio
async def test_content_to_message_param_multipart_tool_response_upload_params(
    mocker,
):
  """Multipart tool response forwards upload_params and is_proxied."""
  mock_file_response = mocker.create_autospec(litellm.FileObject)
  mock_file_response.id = "file-abc123"
  mock_acreate_file = AsyncMock(return_value=mock_file_response)
  mocker.patch.object(litellm, "acreate_file", new=mock_acreate_file)

  model = "azure/my-deployment"
  fn_part = types.Part.from_function_response(
      name="test_tool",
      response={"output": "done"},
  )
  fn_part.function_response.id = "call-123"
  content = types.Content(
      role="user",
      parts=[
          fn_part,
          types.Part.from_bytes(
              data=b"test_pdf_data", mime_type="application/pdf"
          ),
      ],
  )
  await _content_to_message_param(
      content,
      provider="azure",
      model=model,
      upload_params={"api_base": "http://proxy:4000", "api_key": "proxy-key"},
      is_proxied=True,
  )

  mock_acreate_file.assert_called_once_with(
      file=("document.pdf", b"test_pdf_data", "application/pdf"),
      purpose="assistants",
      custom_llm_provider="openai",
      api_base="http://proxy:4000",
      api_key="proxy-key",
  )


@pytest.mark.asyncio
async def test_get_content_proxied_azure_upload_uses_openai_provider(mocker):
  """Proxied uploads use custom_llm_provider='openai' for proxy endpoint."""
  mock_file_response = mocker.create_autospec(litellm.FileObject)
  mock_file_response.id = "file-abc123"
  mock_acreate_file = AsyncMock(return_value=mock_file_response)
  mocker.patch.object(litellm, "acreate_file", new=mock_acreate_file)

  model = "litellm_proxy/azure/my-deployment"
  upload_params = {"api_base": "http://proxy:4000", "api_key": "proxy-key"}
  parts = [
      types.Part.from_bytes(data=b"test_pdf_data", mime_type="application/pdf")
  ]
  content = await _get_content(
      parts,
      provider=_get_provider_from_model(model),
      model=model,
      upload_params=upload_params,
  )

  assert content[0]["type"] == "file"
  assert content[0]["file"]["file_id"] == "file-abc123"
  assert "file_data" not in content[0]["file"]

  mock_acreate_file.assert_called_once_with(
      file=("document.pdf", b"test_pdf_data", "application/pdf"),
      purpose="assistants",
      custom_llm_provider="openai",
      api_base="http://proxy:4000",
      api_key="proxy-key",
  )


@pytest.mark.usefixtures("isolated_proxy_env")
@pytest.mark.asyncio
async def test_get_content_unprefixed_use_litellm_proxy_no_endpoint_raises(
    mocker,
):
  """Unprefixed model via use_litellm_proxy without endpoint must raise."""
  mock_acreate_file = AsyncMock()
  mocker.patch.object(litellm, "acreate_file", new=mock_acreate_file)

  model = "openai/gpt-4o"
  parts = [
      types.Part.from_bytes(data=b"test_pdf_data", mime_type="application/pdf")
  ]
  completion_args = {"use_litellm_proxy": True}
  upload_params = _get_upload_params(model, completion_args)
  with pytest.raises(ValueError, match="LiteLLM Proxy endpoint is unknown"):
    await _get_content(
        parts,
        provider=_get_provider_from_model(model),
        model=model,
        upload_params=upload_params,
        is_proxied=_is_proxied_model(model, completion_args),
    )

  mock_acreate_file.assert_not_called()


def test_litellm_init_does_not_trigger_lazy_import(isolated_proxy_env):
  """Constructing LiteLlm must not import litellm or trigger side effects."""
  import google.adk.models.lite_llm as lite_llm_module

  mock_ensure = MagicMock()
  isolated_proxy_env.setattr(
      lite_llm_module, "_ensure_litellm_imported", mock_ensure
  )
  with pytest.warns(UserWarning, match="GEMINI_VIA_LITELLM"):
    LiteLlm(model="gemini/gemini-2.5-flash")
  mock_ensure.assert_not_called()


@pytest.mark.usefixtures("isolated_proxy_env")
@pytest.mark.asyncio
async def test_get_content_unprefixed_use_litellm_proxy_accepts_file_uri():
  """Unprefixed model with is_proxied=True accepts file URIs."""
  parts = [
      types.Part.from_uri(
          file_uri="gs://my-bucket/doc.pdf", mime_type="application/pdf"
      )
  ]
  completion_args = {
      "use_litellm_proxy": True,
      "api_base": "http://proxy:4000",
      "api_key": "proxy-key",
  }
  upload_params = _get_upload_params(
      "anthropic/claude-3.5-sonnet",
      completion_args,
  )
  content = await _get_content(
      parts,
      provider="anthropic",
      model="anthropic/claude-3.5-sonnet",
      upload_params=upload_params,
      is_proxied=_is_proxied_model(
          "anthropic/claude-3.5-sonnet", completion_args
      ),
  )
  assert content[0]["type"] == "file"
  assert content[0]["file"]["file_id"] == "gs://my-bucket/doc.pdf"
  assert content[0]["file"]["format"] == "application/pdf"


@pytest.mark.usefixtures("isolated_proxy_env")
@pytest.mark.asyncio
async def test_generate_content_async_proxied_file_upload_uses_proxy_endpoint(
    mocker, mock_client
):
  """generate_content_async forwards upload_params to acreate_file."""
  mock_file_response = mocker.create_autospec(litellm.FileObject)
  mock_file_response.id = "file-abc123"
  mock_acreate_file = AsyncMock(return_value=mock_file_response)
  mocker.patch.object(litellm, "acreate_file", new=mock_acreate_file)

  client = LiteLlm(
      model="litellm_proxy/azure/my-deployment",
      llm_client=mock_client,
      api_base="http://proxy:4000",
      api_key="proxy-key",
  )
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user",
              parts=[
                  types.Part.from_bytes(
                      data=b"test_pdf_data", mime_type="application/pdf"
                  )
              ],
          )
      ]
  )
  async for response in client.generate_content_async(llm_request):
    assert response.content.role == "model"

  mock_acreate_file.assert_called_once_with(
      file=("document.pdf", b"test_pdf_data", "application/pdf"),
      purpose="assistants",
      custom_llm_provider="openai",
      api_base="http://proxy:4000",
      api_key="proxy-key",
  )


@pytest.mark.usefixtures("isolated_proxy_env")
@pytest.mark.asyncio
async def test_generate_content_async_direct_openai_upload_explicit_api_base(
    mocker, mock_client
):
  """Direct OpenAI model with explicit api_base uploads to that endpoint."""
  mock_file_response = mocker.create_autospec(litellm.FileObject)
  mock_file_response.id = "file-abc123"
  mock_acreate_file = AsyncMock(return_value=mock_file_response)
  mocker.patch.object(litellm, "acreate_file", new=mock_acreate_file)

  client = LiteLlm(
      model="openai/gpt-4o",
      llm_client=mock_client,
      api_base="http://localhost:8000/v1",
      api_key="my-key",
  )
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user",
              parts=[
                  types.Part.from_bytes(
                      data=b"test_pdf_data", mime_type="application/pdf"
                  )
              ],
          )
      ]
  )
  async for response in client.generate_content_async(llm_request):
    assert response.content.role == "model"

  mock_acreate_file.assert_called_once_with(
      file=("document.pdf", b"test_pdf_data", "application/pdf"),
      purpose="assistants",
      custom_llm_provider="openai",
      api_base="http://localhost:8000/v1",
      api_key="my-key",
  )


@pytest.mark.asyncio
async def test_generate_content_async_custom_llm_provider_litellm_proxy_upload(
    mocker, mock_client, isolated_proxy_env
):
  """`custom_llm_provider='litellm_proxy'` uploads via proxy env endpoint."""
  mock_file_response = mocker.create_autospec(litellm.FileObject)
  mock_file_response.id = "file-abc123"
  mock_acreate_file = AsyncMock(return_value=mock_file_response)
  mocker.patch.object(litellm, "acreate_file", new=mock_acreate_file)

  isolated_proxy_env.setenv("LITELLM_PROXY_API_BASE", "http://proxy:4000")
  isolated_proxy_env.setenv("LITELLM_PROXY_API_KEY", "proxy-key")

  client = LiteLlm(
      model="gpt-4o",
      llm_client=mock_client,
      custom_llm_provider="litellm_proxy",
  )
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user",
              parts=[
                  types.Part.from_bytes(
                      data=b"test_pdf_data", mime_type="application/pdf"
                  )
              ],
          )
      ]
  )
  async for response in client.generate_content_async(llm_request):
    assert response.content.role == "model"

  mock_acreate_file.assert_called_once_with(
      file=("document.pdf", b"test_pdf_data", "application/pdf"),
      purpose="assistants",
      custom_llm_provider="openai",
      api_base="http://proxy:4000",
      api_key="proxy-key",
  )


class TestParseToolCallArguments:
  """Tests for _parse_tool_call_arguments."""

  @pytest.mark.parametrize(
      "arguments,expected",
      [
          ('{"a": 1}', {"a": 1}),
          (None, {}),
          ("", {}),
          ({"a": 1}, {"a": 1}),
          ("{a: 1}", {"a": 1}),
          ('```json\n{"a": 1}\n```', {"a": 1}),
          ('```JSON\n{"a": 1}\n```', {"a": 1}),
          ("```\n{a: 1}\n```", {"a": 1}),
          ('{"a": 1,}', {"a": 1}),
          ("{'a': 1}", {"a": 1}),
          ("{}", {}),
          ('{"a": {"b": 2}}', {"a": {"b": 2}}),
          ('{"a": [1, 2, 3]}', {"a": [1, 2, 3]}),
          ('{"a": "he\\"llo"}', {"a": 'he"llo'}),
      ],
  )
  def test_valid_and_repaired_arguments(self, arguments, expected):
    """Tool call arguments parse valid JSON and repair recoverable formats."""
    assert _parse_tool_call_arguments(arguments) == expected

  @pytest.mark.parametrize(
      "arguments",
      [
          "{bad",
          '{"a": 1} extra stuff',
          '{"amount": 100} {"amount": 100000}',
          'I will call the tool with {"path": "/x"}',
          'Here is the result: ```json\n{"a": 1}\n```',
          "```json" + "\n" * 10000,
          *_UNUSABLE_TOOL_CALL_ARGUMENTS,
          pytest.param("{a: " + _DEEPLY_NESTED + "}", id="unquoted_deep"),
          # ast.literal_eval raises MemoryError and RecursionError for these.
          pytest.param("-" * 100_000 + "1", id="literal_eval_memory_error"),
          pytest.param("1" + "+1" * 100_000, id="literal_eval_recursion_error"),
          pytest.param(
              "```json\n" + _DEEPLY_NESTED + "\n```", id="fenced_deep"
          ),
      ],
  )
  def test_ambiguous_and_malformed_arguments_raise(self, arguments):
    """Ambiguous or unrecoverable inputs raise JSONDecodeError."""
    with pytest.raises(json.JSONDecodeError):
      _parse_tool_call_arguments(arguments)

  def test_self_referencing_arguments_raise(self):
    """A dict that contains itself is reported, not walked forever."""
    arguments = {}
    arguments["a"] = arguments
    with pytest.raises(json.JSONDecodeError):
      _parse_tool_call_arguments(arguments)

  def test_repaired_arguments_log_warning_without_raw_payload(self, caplog):
    """Repaired non-strict JSON arguments emit a warning without raw payload."""
    with caplog.at_level(logging.WARNING, logger="google_adk"):
      _parse_tool_call_arguments("{a: 1}", function_name="test_fn")
    assert "Repaired" in caplog.text
    assert "test_fn" in caplog.text
    assert "{a: 1}" not in caplog.text

  def test_repaired_arguments_log_debug_with_raw_payload(self, caplog):
    """Repaired non-strict JSON arguments emit warning with payload at debug level."""
    with caplog.at_level(logging.DEBUG, logger="google_adk"):
      _parse_tool_call_arguments("{a: 1}", function_name="test_fn")
    assert "test_fn" in caplog.text
    assert "{a: 1}" in caplog.text
    warning_records = [
        r for r in caplog.records if r.levelno == logging.WARNING
    ]
    assert len(warning_records) == 1
    assert "{a: 1}" in warning_records[0].message

  def test_repaired_arguments_without_function_name(self, caplog):
    """Repaired arguments log correctly without function_name."""
    with caplog.at_level(logging.WARNING, logger="google_adk"):
      _parse_tool_call_arguments("{a: 1}")
    assert "Repaired" in caplog.text
    assert "{a: 1}" not in caplog.text

    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="google_adk"):
      _parse_tool_call_arguments("{a: 1}")
    warning_records = [
        r for r in caplog.records if r.levelno == logging.WARNING
    ]
    assert len(warning_records) == 1
    assert "{a: 1}" in warning_records[0].message

  def test_literal_eval_layer_logs_debug_not_warning(self, caplog):
    """Python dict literal arguments log at debug rather than warning."""
    with caplog.at_level(logging.WARNING, logger="google_adk"):
      _parse_tool_call_arguments("{'a': 1}", function_name="test_fn")
    assert not any(r.levelno == logging.WARNING for r in caplog.records)

    with caplog.at_level(logging.DEBUG, logger="google_adk"):
      _parse_tool_call_arguments("{'a': 1}", function_name="test_fn")
    assert not any(r.levelno == logging.WARNING for r in caplog.records)
    debug_records = [
        r
        for r in caplog.records
        if r.levelno == logging.DEBUG and "literal_eval" in r.message
    ]
    assert len(debug_records) == 1
    assert "test_fn" in debug_records[0].message
    assert "{'a': 1}" in debug_records[0].message

  def test_literal_eval_without_function_name_logs_debug(self, caplog):
    """Python dict literal without function_name logs at debug."""
    with caplog.at_level(logging.DEBUG, logger="google_adk"):
      _parse_tool_call_arguments("{'a': 1}")
    assert not any(r.levelno == logging.WARNING for r in caplog.records)
    debug_records = [
        r
        for r in caplog.records
        if r.levelno == logging.DEBUG and "literal_eval" in r.message
    ]
    assert len(debug_records) == 1
    assert "{'a': 1}" in debug_records[0].message

  def test_strict_json_does_not_log_warning(self, caplog):
    """Strict JSON arguments parse without warning logs."""
    with caplog.at_level(logging.WARNING, logger="google_adk"):
      _parse_tool_call_arguments('{"a": 1}', function_name="test_fn")
    assert "Repaired" not in caplog.text


_ENUM_OUTPUT_SCHEMA = {"type": "string", "enum": ["yes", "no"]}
_ARRAY_OUTPUT_SCHEMA = {"type": "array", "items": {"type": "integer"}}
_MAP_OUTPUT_SCHEMA = {
    "type": "object",
    "additionalProperties": {"type": "integer"},
}


@pytest.mark.parametrize("model", ["openai/gpt-4o", "gemini/gemini-2.5-flash"])
@pytest.mark.parametrize(
    "schema,expected",
    [
        (
            list[_StructuredOutput],
            {"type": "array", "items": {"$ref": "#/$defs/_StructuredOutput"}},
        ),
        (int, {"type": "integer"}),
        (dict[str, int], _MAP_OUTPUT_SCHEMA),
        (Literal["yes", "no"], _ENUM_OUTPUT_SCHEMA),
        (_ARRAY_OUTPUT_SCHEMA, _ARRAY_OUTPUT_SCHEMA),
        (_MAP_OUTPUT_SCHEMA, _MAP_OUTPUT_SCHEMA),
        (Annotated[_StructuredOutput, Field(description="d")], None),
    ],
)
def test_output_schema_format(schema, expected, model, caplog):
  gemini = model.startswith("gemini/")
  formatted = _to_litellm_response_format(schema, model)
  if expected and "additionalProperties" in expected and not gemini:
    assert (
        formatted is None and "Unsupported response_schema type" in caplog.text
    )
    return
  assert formatted["type"] == ("json_object" if gemini else "json_schema")
  if not gemini:
    assert formatted["json_schema"]["strict"] is True
  actual = dict(
      formatted["response_schema"]
      if gemini
      else formatted["json_schema"]["schema"]
  )
  defs = actual.pop("$defs", {})
  if expected is None:
    assert "value" in defs["_StructuredOutput"]["properties"]
    assert actual["description"] == "d"
    if gemini:
      assert actual["$ref"] == "#/$defs/_StructuredOutput"
    else:
      assert actual["type"] == "object" and "$ref" not in actual
      assert actual["properties"] == defs["_StructuredOutput"]["properties"]
      assert actual["required"] == ["value"]
  else:
    if schema == list[_StructuredOutput]:
      assert "_StructuredOutput" in defs
    assert actual == (
        expected
        if gemini
        else {
            "type": "object",
            "properties": {"response": expected},
            "required": ["response"],
            "additionalProperties": False,
        }
    )


@pytest.mark.parametrize("model", ["openai/gpt-4o", "gemini/gemini-2.5-flash"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "case",
    "integer zero list literal array model object map malformed missing "
    "fallback precedence basemodel override unicode unicode-malformed".split(),
)
async def test_output_schema_reply(
    case, model, stream, mock_client, mock_acompletion, mock_completion
):
  class ResponseModel(BaseModel):
    response: int

  schema, wire, expected = {
      "integer": (int, '{"response": 7}', "7"),
      "zero": (int, '{"response": 0}', "0"),
      "list": (
          list[_StructuredOutput],
          '{"response": [{"value": 2}]}',
          '[{"value": 2}]',
      ),
      "literal": (Literal["yes", "no"], '{"response": "yes"}', '"yes"'),
      "array": (_ARRAY_OUTPUT_SCHEMA, '{"response": []}', "[]"),
      "model": (_StructuredOutput, '{"value": 7}', '{"value": 7}'),
      "object": (
          {"type": "object", "properties": {"response": {"type": "integer"}}},
          '{"response": 7}',
          '{"response": 7}',
      ),
      "map": (dict[str, int], '{"response": 7}', '{"response": 7}'),
      "malformed": (int, '{"response":', '{"response":'),
      "missing": (int, '{"other": 7}', '{"other": 7}'),
      "fallback": (_ENUM_OUTPUT_SCHEMA, '{"response": "yes"}', '"yes"'),
      "precedence": (_StructuredOutput, '{"value": 7}', '{"value": 7}'),
      "basemodel": (ResponseModel, '{"response": 7}', '{"response": 7}'),
      "override": (int, '{"response": 7}', '{"response": 7}'),
      "unicode": (str, '{"response": "héllo"}', '"héllo"'),
      "unicode-malformed": (str, '{"response": "héllo', '{"response": "héllo'),
  }[case]
  request = LlmRequest(model=model)
  request.set_output_schema(schema)
  if case in ("fallback", "precedence"):
    request.config.response_json_schema = _ENUM_OUTPUT_SCHEMA
    request.config.response_schema = schema if case == "precedence" else None
    if case == "fallback" and model.startswith("gemini/"):
      wire = expected
  caller_format = {"type": "json_object"}
  llm = LiteLlm(
      model=model,
      llm_client=mock_client,
      **({"response_format": caller_format} if case == "override" else {}),
  )
  thoughts = case.startswith("unicode")
  fragments = [wire[:3], wire[3:]]
  if stream:
    deltas = [{"reasoning_content": "thinking..."}] if thoughts else []
    mock_completion.return_value = iter(
        _reasoning_stream_chunks(deltas + [{"content": t} for t in fragments])
    )
  else:
    message = ChatCompletionAssistantMessage(
        role="assistant",
        content=wire,
        **({"reasoning_content": "thinking..."} if thoughts else {}),
    )
    mock_acompletion.return_value = ModelResponse(
        choices=[Choices(message=message)]
    )
  responses = [
      r async for r in llm.generate_content_async(request, stream=stream)
  ]
  call = mock_completion.call_args if stream else mock_acompletion.call_args
  assert call.kwargs["response_format"] == (
      caller_format
      if case == "override"
      else _to_litellm_response_format(schema, model)
  )
  parts = responses[-1].content.parts
  assert parts[-1].text == (wire if model.startswith("gemini/") else expected)
  if thoughts:
    assert (
        len(parts) == 2 and parts[0].thought and parts[0].text == "thinking..."
    )
    assert not parts[1].thought
  elif stream:
    assert [
        r.content.parts[0].text for r in responses if r.partial
    ] == fragments


@pytest.mark.parametrize("model", ["openai/gpt-4o", "gemini/gemini-2.5-flash"])
@pytest.mark.parametrize(
    "schema",
    [
        object(),
        Callable[[int], str],
        ForwardRef("MissingSchema"),
        Annotated[int, Field(discriminator="kind")],
    ],
)
def test_unsupported_output_schema_warns_and_skips_format(
    schema, model, caplog
):
  assert _to_litellm_response_format(schema, model) is None
  assert _prepare_litellm_response_format(schema, model) == (None, False)
  assert "Unsupported response_schema type" in caplog.text


@pytest.mark.parametrize("convert_nullable", [True, False])
def test_nullable_output_schema_root(convert_nullable, caplog):
  """A nullable object root nests so `null` stays valid; nullable maps fail."""
  obj = types.Schema(
      type=types.Type.OBJECT,
      nullable=True,
      properties={"a": types.Schema(type=types.Type.STRING)},
  )
  formatted, nests = _prepare_litellm_response_format(
      obj, "openai/gpt-4o", convert_nullable=convert_nullable
  )
  schema = formatted["json_schema"]["schema"]
  assert nests is convert_nullable
  validator = Draft202012Validator(schema)
  assert validator.is_valid({"response": None} if nests else {"a": "x"})
  nullable_map = types.Schema(
      type=types.Type.OBJECT,
      nullable=True,
      additional_properties=types.Schema(type=types.Type.INTEGER),
  )
  assert _prepare_litellm_response_format(
      nullable_map, "openai/gpt-4o", convert_nullable=convert_nullable
  ) == (None, False)
  assert "Unsupported response_schema type" in caplog.text


@pytest.mark.parametrize(
    "model", ["openai/gpt-4o", "anthropic/claude-sonnet-4-5"]
)
async def test_nullable_map_output_schema_sends_no_format(
    model, mock_client, mock_acompletion, caplog
):
  """A Pydantic `anyOf` nullable map root sends no strict format."""
  request = LlmRequest(model=model)
  request.set_output_schema(dict[str, int] | None)
  mock_acompletion.return_value = ModelResponse(
      choices=[
          Choices(
              message=ChatCompletionAssistantMessage(
                  role="assistant", content='{"a": 1}'
              )
          )
      ]
  )
  llm = LiteLlm(model=model, llm_client=mock_client)

  _ = [r async for r in llm.generate_content_async(request)]

  assert mock_acompletion.call_args.kwargs.get("response_format") is None
  assert "Unsupported response_schema type" in caplog.text


@pytest.mark.parametrize(
    "model", ["openai/gpt-4o", "anthropic/claude-sonnet-4-5"]
)
@pytest.mark.parametrize("schema", [dict[str, object], dict[str, Any]])
async def test_untyped_map_output_schema_sends_no_format(
    schema, model, mock_client, mock_acompletion, caplog
):
  """An `additionalProperties: true` map root sends no strict format."""
  request = LlmRequest(model=model)
  request.set_output_schema(schema)
  mock_acompletion.return_value = ModelResponse(
      choices=[
          Choices(
              message=ChatCompletionAssistantMessage(
                  role="assistant", content='{"a": 1}'
              )
          )
      ]
  )
  llm = LiteLlm(model=model, llm_client=mock_client)

  _ = [r async for r in llm.generate_content_async(request)]

  assert mock_acompletion.call_args.kwargs.get("response_format") is None
  assert "Unsupported response_schema type" in caplog.text


@pytest.mark.parametrize(
    "schema,is_map",
    [
        ({"type": "object", "additionalProperties": True}, True),
        ({"type": "object", "additionalProperties": {}}, True),
        ({"type": "object", "additionalProperties": False}, False),
        (
            {
                "type": "object",
                "properties": {"a": {"type": "integer"}},
                "additionalProperties": True,
            },
            False,
        ),
    ],
)
def test_is_litellm_map_schema(schema, is_map):
  """Only property-less objects open to extra keys are maps."""
  assert _is_litellm_map_schema(schema) is is_map


def test_object_with_properties_and_extra_keys_stays_strict():
  """Declared properties keep a strict format with extra keys closed."""
  schema = {
      "type": "object",
      "properties": {"a": {"type": "integer"}},
      "additionalProperties": True,
  }

  formatted = _to_litellm_response_format(schema, "openai/gpt-4o")

  sent = formatted["json_schema"]["schema"]
  assert formatted["json_schema"]["strict"] is True
  assert sent["additionalProperties"] is False
  assert sent["required"] == ["a"]


def test_strict_nullable_object_type_list_requires_all_properties():
  """Nullable objects retain strict constraints without moving properties."""
  schema = {
      "type": ["object", "null"],
      "properties": {"name": {"type": ["string", "null"]}},
  }

  enforce_strict_openai_schema(schema)

  assert schema["required"] == ["name"]
  assert schema["additionalProperties"] is False
  validator = Draft202012Validator(schema)
  assert validator.is_valid(None)
  assert validator.is_valid({"name": None})
  assert not validator.is_valid({})
  assert not validator.is_valid({"name": "Paris", "extra": 1})


def _nullable_lookup_request() -> LlmRequest:
  """A request whose tool parameters and response schema are nullable."""
  schema = types.Schema(
      type=types.Type.OBJECT,
      properties={
          "city": types.Schema(type=types.Type.STRING, nullable=True),
          "choice": types.Schema(
              type=types.Type.STRING, nullable=True, enum=["x", "y"]
          ),
      },
  )
  return LlmRequest(
      config=types.GenerateContentConfig(
          tools=[
              types.Tool(
                  function_declarations=[
                      types.FunctionDeclaration(
                          name="lookup",
                          parameters=schema,
                      )
                  ]
              )
          ],
          response_schema=schema,
      )
  )


def _set_proxy_switch(monkeypatch, proxy_switch: str | None) -> None:
  """Turns on LiteLLM's global proxy switch the way `proxy_switch` names."""
  if proxy_switch == "env":
    monkeypatch.setenv("USE_LITELLM_PROXY", "true")
  elif proxy_switch == "module":
    monkeypatch.setattr(litellm, "use_litellm_proxy", True)


@pytest.mark.parametrize("proxy_switch", [None, "env", "module"])
@pytest.mark.parametrize(
    ("model", "custom_llm_provider"),
    [
        ("gemini/gemini-2.5-flash", None),
        ("vertex_ai/gemini-2.5-flash", None),
        ("litellm_proxy/vertex_ai/gemini-2.5-flash", None),
        ("vertex_ai_beta/gemini-2.5-flash", None),
        ("gemini/gemma-3-27b-it", None),
        ("gemini-2.5-flash", "vertex_ai"),
        ("gemini-2.5-flash", None),
        ("litellm_proxy/gemini-2.5-flash", None),
        ("gemini-2.5-flash", "litellm_proxy"),
    ],
)
@pytest.mark.asyncio
async def test_nullable_provider_payload(
    model, custom_llm_provider, proxy_switch, mock_client, monkeypatch, capsys
):
  """Gemini preserves nullable enums through LiteLLM's own transformation."""
  _set_proxy_switch(monkeypatch, proxy_switch)
  client = LiteLlm(
      model=model,
      llm_client=mock_client,
      custom_llm_provider=custom_llm_provider,
  )
  capsys.readouterr()

  async for _ in client.generate_content_async(_nullable_lookup_request()):
    pass

  assert capsys.readouterr().out == ""
  payload = mock_client.acompletion_mock.call_args.kwargs
  config = vertex_and_google_ai_studio_gemini.VertexGeminiConfig()
  tools = config._map_function(payload["tools"], {})
  optional_params = {}
  config.apply_response_schema_transformation(
      payload["response_format"], optional_params, model.rsplit("/", 1)[-1]
  )
  response = optional_params.get("response_json_schema") or (
      optional_params["response_schema"]
  )
  for result in (
      tools[0]["function_declarations"][0]["parameters"],
      response,
  ):
    assert result["properties"]["city"]["nullable"] is True
    assert result["properties"]["choice"]["nullable"] is True
    assert result["properties"]["choice"]["enum"] == ["x", "y"]


@pytest.mark.parametrize(
    ("model", "custom_llm_provider", "proxy_switch"),
    [
        ("openai/gpt-4o-mini", None, None),
        ("openai/gpt-4o-mini", None, "module"),
        ("litellm_proxy/my-alias", None, None),
        ("my-alias", "litellm_proxy", None),
        ("my-alias", None, "env"),
        ("my-alias", None, "module"),
    ],
)
@pytest.mark.asyncio
async def test_nullable_openai_payload_uses_type_lists(
    model, custom_llm_provider, proxy_switch, mock_client, monkeypatch, capsys
):
  """Non-Gemini routes and unknown aliases get type lists, printing nothing."""
  _set_proxy_switch(monkeypatch, proxy_switch)
  client = LiteLlm(
      model=model,
      llm_client=mock_client,
      custom_llm_provider=custom_llm_provider,
  )
  capsys.readouterr()

  async for _ in client.generate_content_async(_nullable_lookup_request()):
    pass

  assert capsys.readouterr().out == ""
  payload = mock_client.acompletion_mock.call_args.kwargs
  parameters = payload["tools"][0]["function"]["parameters"]
  response = payload["response_format"]["json_schema"]["schema"]
  for result in (parameters, response):
    assert result["properties"]["city"]["type"] == ["string", "null"]
    assert result["properties"]["choice"]["enum"] == ["x", "y", None]
    assert "nullable" not in result["properties"]["choice"]


@pytest.mark.asyncio
async def test_nullable_tool_payload_follows_provider_override(mock_client):
  """A non-proxy `custom_llm_provider` decides the route over the prefix."""
  client = LiteLlm(
      model="gemini/gemini-2.5-flash",
      llm_client=mock_client,
      custom_llm_provider="openai",
  )

  async for _ in client.generate_content_async(_nullable_lookup_request()):
    pass

  payload = mock_client.acompletion_mock.call_args.kwargs
  city = payload["tools"][0]["function"]["parameters"]["properties"]["city"]
  assert city == {"type": ["string", "null"]}


def test_append_fallback_user_content_skips_transient_content():
  transient = types.Content(
      role="user", parts=[types.Part.from_text(text="dynamic instruction")]
  )
  transient_only = LlmRequest()
  transient_only._insert_transient_user_content([transient])
  _append_fallback_user_content_if_missing(transient_only)
  assert len(transient_only.contents) == 2
  assert "Handle the requests" in transient_only.contents[-1].parts[0].text

  empty_user = types.Content(role="user", parts=[])
  model_turn = types.Content(
      role="model", parts=[types.Part.from_text(text="model reply")]
  )
  with_empty_user = LlmRequest(contents=[empty_user, model_turn])
  transient_after_model = transient.model_copy(deep=True)
  with_empty_user._insert_transient_user_content([transient_after_model])
  assert with_empty_user.contents[-1] is transient_after_model
  _append_fallback_user_content_if_missing(with_empty_user)
  assert len(with_empty_user.contents) == 3
  assert "Handle the requests" in empty_user.parts[0].text


@pytest.mark.parametrize(
    "model_name,custom_llm_provider,expected_routed",
    [
        ("openai/gpt-4o", None, True),
        ("anthropic/claude-sonnet-4-20250514", None, True),
        ("azure/gpt-4o", None, True),
        ("gemini/gemini-2.5-flash", None, True),
        ("gemini/gemma-3-27b-it", None, False),
        ("bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0", None, True),
        ("bedrock/us.anthropic.claude-sonnet-4-20250514-v1:0", None, True),
        ("bedrock_converse/anthropic.claude-sonnet-4-v1:0", None, True),
        ("bedrock_converse/mistral.mistral-large-2407-v1:0", None, False),
        ("anthropic.claude-3-5-sonnet-20240620-v1:0", "bedrock", True),
        ("converse/anthropic.claude-sonnet-4-v1:0", "bedrock", True),
        ("bedrock/mistral.mistral-large-2407-v1:0", None, False),
        ("bedrock/meta.llama3-70b-instruct-v1:0", None, False),
        ("mistral.mistral-large-2407-v1:0", "bedrock", False),
        ("vertex_ai/gemini-2.5-flash", None, True),
        ("vertex_ai/Gemini-2.5-Flash", None, True),
        ("vertex_ai/google/gemini-2.5-flash", None, True),
        ("vertex_ai_beta/gemini-2.5-flash", None, True),
        ("vertex_ai/claude-sonnet-4", None, True),
        ("publishers/anthropic/models/claude-sonnet-4", "vertex_ai", True),
        ("gemini-2.5-flash", "vertex_ai", True),
        ("litellm_proxy/gemini-2.5-flash", "vertex_ai", True),
        ("vertex_ai/mistral-large-2411", None, False),
        ("openai/gpt-4o", "litellm_proxy", True),
        ("litellm_proxy/openai/gpt-4o", None, True),
        ("mistral/mistral-large-latest", "litellm_proxy", False),
        ("mistral/mistral-large-latest", None, False),
        ("perplexity/sonar", None, False),
        ("ollama_chat/llama3", None, False),
        ("mistral-large-latest", "mistral", False),
    ],
)
def test_supports_dynamic_instruction_routing_by_provider(
    model_name, custom_llm_provider, expected_routed
):
  kwargs = (
      {"custom_llm_provider": custom_llm_provider}
      if custom_llm_provider
      else {}
  )
  llm = LiteLlm(model=model_name, **kwargs)
  assert llm._supports_dynamic_instruction_routing() is expected_routed


@pytest.mark.parametrize(
    "contents,expected_indices",
    [
        pytest.param(
            [
                types.Content(
                    role="user", parts=[types.Part.from_text(text="Turn 1")]
                ),
                types.Content(
                    role="model", parts=[types.Part.from_text(text="Reply 1")]
                ),
                types.Content(
                    role="user", parts=[types.Part.from_text(text="Turn 2")]
                ),
            ],
            [2],
            id="multi_turn",
        ),
        pytest.param(
            [
                types.Content(
                    role="user", parts=[types.Part.from_text(text="Turn 1")]
                ),
                types.Content(
                    role="model",
                    parts=[types.Part(text="internal reasoning", thought=True)],
                ),
                types.Content(
                    role="user", parts=[types.Part.from_text(text="Turn 2")]
                ),
            ],
            [1],
            id="skips_thinking_only_assistant",
        ),
        pytest.param(
            [
                types.Content(
                    role="user", parts=[types.Part.from_text(text="Turn 1")]
                ),
            ],
            [],
            id="first_turn",
        ),
    ],
)
@pytest.mark.asyncio
async def test_cache_control_injection_points_bound_before_transient_content(
    mock_client, mock_acompletion, contents, expected_indices
):
  llm = LiteLlm(
      model="anthropic/claude-sonnet-4-20250514", llm_client=mock_client
  )
  request = _cache_llm_request(
      cache_config=ContextCacheConfig(), contents=contents
  )
  request._insert_transient_user_content([
      types.Content(
          role="user", parts=[types.Part.from_text(text="dynamic instruction")]
      )
  ])

  async for _ in llm.generate_content_async(request):
    pass

  expected = [
      {
          "location": "message",
          "role": "system",
          "control": {"type": "ephemeral"},
      },
      *[
          {
              "location": "message",
              "index": idx,
              "control": {"type": "ephemeral"},
          }
          for idx in expected_indices
      ],
  ]
  assert _injection_points(mock_acompletion) == expected


def _session_llm_request(
    session_id: str | None = "session-123",
    headers: dict[str, str] | None = None,
) -> LlmRequest:
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role="user", parts=[types.Part.from_text(text="Test prompt")]
          )
      ],
      config=types.GenerateContentConfig(
          http_options=(
              types.HttpOptions(headers=headers)
              if headers is not None
              else None
          )
      ),
  )
  llm_request._session_id = session_id
  return llm_request


async def _session_completion_kwargs(
    mock_acompletion: AsyncMock, lite_llm: LiteLlm, llm_request: LlmRequest
) -> dict[str, Any]:
  async for _ in lite_llm.generate_content_async(llm_request):
    pass
  mock_acompletion.assert_called_once()
  _, kwargs = mock_acompletion.call_args
  return kwargs


def test_llm_request_session_id_is_private_and_not_serialized():
  llm_request = _session_llm_request()

  assert llm_request._session_id == "session-123"
  assert "session_id" not in LlmRequest.model_fields
  assert "session_id" not in llm_request.model_dump()
  assert "_session_id" not in llm_request.model_dump()
  assert "session-123" not in llm_request.model_dump_json()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model, extra_kwargs",
    [
        ("litellm_proxy/gpt-4o", {}),
        ("gpt-4o", {"custom_llm_provider": "litellm_proxy"}),
    ],
)
async def test_generate_content_async_sends_session_id_header_to_proxy(
    mock_acompletion, mock_client, model, extra_kwargs
):
  lite_llm = LiteLlm(model=model, llm_client=mock_client, **extra_kwargs)

  kwargs = await _session_completion_kwargs(
      mock_acompletion, lite_llm, _session_llm_request()
  )

  assert kwargs["extra_headers"] == {"x-litellm-session-id": "session-123"}


@pytest.mark.asyncio
async def test_generate_content_async_streaming_sends_session_id_to_proxy(
    mock_completion, mock_client
):
  mock_completion.return_value = []
  lite_llm = LiteLlm(model="litellm_proxy/gpt-4o", llm_client=mock_client)

  async for _ in lite_llm.generate_content_async(
      _session_llm_request(), stream=True
  ):
    pass

  mock_completion.assert_called_once()
  _, kwargs = mock_completion.call_args
  assert kwargs["extra_headers"] == {"x-litellm-session-id": "session-123"}


@pytest.mark.asyncio
async def test_generate_content_async_omits_session_id_header_for_direct_provider(
    mock_acompletion, mock_client
):
  lite_llm = LiteLlm(model="openai/gpt-4o", llm_client=mock_client)

  kwargs = await _session_completion_kwargs(
      mock_acompletion, lite_llm, _session_llm_request()
  )

  assert "extra_headers" not in kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "session_id",
    [
        None,
        "",
        " ",
        " session-123",
        "session-123 ",
        "session\r\nX-Injected: 1",
        "session\x00id",
        "session\x1b[31m",
        "session\tid",
        "session\x7fid",
        "session-été",
        "会话-1",
        "a" * 513,
    ],
)
async def test_generate_content_async_skips_missing_or_invalid_session_id(
    mock_acompletion, mock_client, session_id
):
  lite_llm = LiteLlm(model="litellm_proxy/gpt-4o", llm_client=mock_client)

  kwargs = await _session_completion_kwargs(
      mock_acompletion, lite_llm, _session_llm_request(session_id=session_id)
  )

  assert "extra_headers" not in kwargs


@pytest.mark.asyncio
async def test_generate_content_async_keeps_session_id_header_from_constructor(
    mock_acompletion, mock_client
):
  lite_llm = LiteLlm(
      model="litellm_proxy/gpt-4o",
      llm_client=mock_client,
      extra_headers={"X-LiteLLM-Session-Id": "caller-session"},
  )

  kwargs = await _session_completion_kwargs(
      mock_acompletion, lite_llm, _session_llm_request()
  )

  assert kwargs["extra_headers"] == {"X-LiteLLM-Session-Id": "caller-session"}


@pytest.mark.asyncio
async def test_generate_content_async_keeps_session_id_from_constructor_headers(
    mock_acompletion, mock_client
):
  lite_llm = LiteLlm(
      model="litellm_proxy/gpt-4o",
      llm_client=mock_client,
      headers={"X-LiteLLM-Session-Id": "caller-session"},
  )

  kwargs = await _session_completion_kwargs(
      mock_acompletion, lite_llm, _session_llm_request()
  )

  assert kwargs["headers"] == {"X-LiteLLM-Session-Id": "caller-session"}
  assert "extra_headers" not in kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "header_name", ["x-litellm-session-id", "X-LiteLLM-Session-Id"]
)
async def test_generate_content_async_keeps_session_id_header_from_http_options(
    mock_acompletion, mock_client, header_name
):
  lite_llm = LiteLlm(model="litellm_proxy/gpt-4o", llm_client=mock_client)

  kwargs = await _session_completion_kwargs(
      mock_acompletion,
      lite_llm,
      _session_llm_request(headers={header_name: "caller-session"}),
  )

  assert kwargs["extra_headers"] == {header_name: "caller-session"}


@pytest.mark.asyncio
async def test_generate_content_async_adds_session_id_to_other_extra_headers(
    mock_acompletion, mock_client
):
  constructor_headers = {"X-Api-Key": "secret-key"}
  request_headers = {"X-Trace-Id": "trace-1"}
  lite_llm = LiteLlm(
      model="litellm_proxy/gpt-4o",
      llm_client=mock_client,
      extra_headers=constructor_headers,
  )

  kwargs = await _session_completion_kwargs(
      mock_acompletion,
      lite_llm,
      _session_llm_request(headers=request_headers),
  )

  assert kwargs["extra_headers"] == {
      "X-Api-Key": "secret-key",
      "X-Trace-Id": "trace-1",
      "x-litellm-session-id": "session-123",
  }
  # Neither constructor nor per-request header dicts are mutated.
  assert constructor_headers == {"X-Api-Key": "secret-key"}
  assert request_headers == {"X-Trace-Id": "trace-1"}


@pytest.mark.asyncio
async def test_generate_content_async_preserves_mapping_extra_headers(
    mock_acompletion, mock_client
):
  readonly_headers = MappingProxyType({"X-Api-Key": "secret-key"})
  lite_llm = LiteLlm(
      model="litellm_proxy/gpt-4o",
      llm_client=mock_client,
      extra_headers=readonly_headers,
  )

  kwargs = await _session_completion_kwargs(
      mock_acompletion, lite_llm, _session_llm_request()
  )

  assert kwargs["extra_headers"] == {
      "X-Api-Key": "secret-key",
      "x-litellm-session-id": "session-123",
  }


@pytest.mark.asyncio
async def test_generate_content_async_skips_non_mapping_extra_headers(
    mock_acompletion, mock_client
):
  raw_pairs = [("X-Api-Key", "secret-key")]
  lite_llm = LiteLlm(
      model="litellm_proxy/gpt-4o",
      llm_client=mock_client,
      extra_headers=raw_pairs,
  )

  kwargs = await _session_completion_kwargs(
      mock_acompletion, lite_llm, _session_llm_request()
  )

  assert kwargs["extra_headers"] == raw_pairs


@pytest.mark.asyncio
async def test_generate_content_async_handles_bytes_and_non_str_header_keys(
    mock_acompletion, mock_client
):
  lite_llm = LiteLlm(
      model="litellm_proxy/gpt-4o",
      llm_client=mock_client,
      extra_headers={123: "v", b"X-LiteLLM-Session-Id": b"caller-session"},
  )

  kwargs = await _session_completion_kwargs(
      mock_acompletion, lite_llm, _session_llm_request()
  )

  assert kwargs["extra_headers"] == {
      123: "v",
      b"X-LiteLLM-Session-Id": b"caller-session",
  }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "init_kwargs", [{}, {"extra_headers": {}}, {"headers": {}}]
)
async def test_generate_content_async_merges_global_litellm_headers(
    mock_acompletion, mock_client, monkeypatch, init_kwargs
):
  global_headers = {"X-Global-Auth": "token-123"}
  monkeypatch.setattr(litellm, "headers", global_headers)
  lite_llm = LiteLlm(
      model="litellm_proxy/gpt-4o", llm_client=mock_client, **init_kwargs
  )

  kwargs = await _session_completion_kwargs(
      mock_acompletion, lite_llm, _session_llm_request()
  )

  assert kwargs["extra_headers"] == {
      "X-Global-Auth": "token-123",
      "x-litellm-session-id": "session-123",
  }
  assert global_headers == {"X-Global-Auth": "token-123"}


@pytest.mark.asyncio
async def test_generate_content_async_keeps_session_id_from_global_litellm_headers(
    mock_acompletion, mock_client, monkeypatch
):
  monkeypatch.setattr(
      litellm,
      "headers",
      {"X-LiteLLM-Session-Id": "global-session", "X-Global": "1"},
  )
  lite_llm = LiteLlm(model="litellm_proxy/gpt-4o", llm_client=mock_client)

  kwargs = await _session_completion_kwargs(
      mock_acompletion, lite_llm, _session_llm_request()
  )

  assert "extra_headers" not in kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "init_kwargs, expected_extra",
    [
        (
            {"extra_headers": {"X-Per-Call": "abc"}},
            {"X-Per-Call": "abc", "x-litellm-session-id": "session-123"},
        ),
        (
            {"headers": {"X-Per-Call": "abc"}},
            {"x-litellm-session-id": "session-123"},
        ),
    ],
)
async def test_generate_content_async_does_not_merge_global_headers_when_per_call_set(
    mock_acompletion, mock_client, monkeypatch, init_kwargs, expected_extra
):
  monkeypatch.setattr(litellm, "headers", {"X-Global-Auth": "token-123"})
  lite_llm = LiteLlm(
      model="litellm_proxy/gpt-4o", llm_client=mock_client, **init_kwargs
  )

  kwargs = await _session_completion_kwargs(
      mock_acompletion, lite_llm, _session_llm_request()
  )

  assert kwargs["extra_headers"] == expected_extra


@pytest.mark.asyncio
async def test_generate_content_async_skips_non_mapping_global_litellm_headers(
    mock_acompletion, mock_client, monkeypatch
):
  monkeypatch.setattr(litellm, "headers", [("X-Global-Auth", "token-123")])
  lite_llm = LiteLlm(model="litellm_proxy/gpt-4o", llm_client=mock_client)

  kwargs = await _session_completion_kwargs(
      mock_acompletion, lite_llm, _session_llm_request()
  )

  assert "extra_headers" not in kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "header_name, header_value",
    [
        ("X-LiteLLM-Trace-Id", "trace-123"),
        ("X-Session-Id", "session-abc12345"),
        ("X-Claude-Code-Session-Id", "vendor-abc12345"),
        (
            "traceparent",
            "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
        ),
        ("Baggage", "session.id=bag-123"),
    ],
)
async def test_generate_content_async_skips_when_correlation_header_present(
    mock_acompletion, mock_client, header_name, header_value
):
  lite_llm = LiteLlm(
      model="litellm_proxy/gpt-4o",
      llm_client=mock_client,
      extra_headers={header_name: header_value},
  )

  kwargs = await _session_completion_kwargs(
      mock_acompletion, lite_llm, _session_llm_request()
  )

  assert kwargs["extra_headers"] == {header_name: header_value}


@pytest.mark.asyncio
async def test_generate_content_async_sends_when_x_double_dash_session_id(
    mock_acompletion, mock_client
):
  lite_llm = LiteLlm(
      model="litellm_proxy/gpt-4o",
      llm_client=mock_client,
      extra_headers={"x--session-id": "not-a-vendor"},
  )

  kwargs = await _session_completion_kwargs(
      mock_acompletion, lite_llm, _session_llm_request()
  )

  assert kwargs["extra_headers"] == {
      "x--session-id": "not-a-vendor",
      "x-litellm-session-id": "session-123",
  }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "init_kwargs, extra_body",
    [
        ({"metadata": {"session_id": "caller-sess"}}, None),
        ({"metadata": {"trace_id": "caller-trace"}}, None),
        ({"litellm_metadata": {"session_id": "caller-sess"}}, None),
        ({"litellm_metadata": {"trace_id": "caller-trace"}}, None),
        ({"litellm_session_id": "caller-sess"}, None),
        ({"litellm_trace_id": "caller-trace"}, None),
        ({}, {"metadata": {"session_id": "caller-sess"}}),
        ({}, {"metadata": {"trace_id": "caller-trace"}}),
        ({}, {"litellm_session_id": "caller-sess"}),
        ({}, {"litellm_trace_id": "caller-trace"}),
    ],
)
async def test_generate_content_async_skips_when_correlation_body_present(
    mock_acompletion, mock_client, init_kwargs, extra_body
):
  lite_llm = LiteLlm(
      model="litellm_proxy/gpt-4o", llm_client=mock_client, **init_kwargs
  )
  llm_request = _session_llm_request()
  if extra_body is not None:
    llm_request.config.http_options = types.HttpOptions(extra_body=extra_body)

  kwargs = await _session_completion_kwargs(
      mock_acompletion, lite_llm, llm_request
  )

  assert "extra_headers" not in kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "init_kwargs",
    [
        {"metadata": {"session_id": None, "trace_id": "", "tag": "ok"}},
        {"litellm_session_id": None, "litellm_trace_id": ""},
    ],
)
async def test_generate_content_async_sends_when_correlation_body_empty(
    mock_acompletion, mock_client, init_kwargs
):
  lite_llm = LiteLlm(
      model="litellm_proxy/gpt-4o", llm_client=mock_client, **init_kwargs
  )

  kwargs = await _session_completion_kwargs(
      mock_acompletion, lite_llm, _session_llm_request()
  )

  assert kwargs["extra_headers"] == {"x-litellm-session-id": "session-123"}


@pytest.mark.asyncio
async def test_generate_content_async_accepts_max_length_session_id(
    mock_acompletion, mock_client
):
  max_session_id = "a" * 512
  lite_llm = LiteLlm(model="litellm_proxy/gpt-4o", llm_client=mock_client)

  kwargs = await _session_completion_kwargs(
      mock_acompletion,
      lite_llm,
      _session_llm_request(session_id=max_session_id),
  )

  assert kwargs["extra_headers"] == {"x-litellm-session-id": max_session_id}


@pytest.mark.asyncio
async def test_generate_content_async_isolates_sequential_session_ids(
    mock_acompletion, mock_client
):
  lite_llm = LiteLlm(model="litellm_proxy/gpt-4o", llm_client=mock_client)

  async for _ in lite_llm.generate_content_async(
      _session_llm_request(session_id="session-1")
  ):
    pass
  async for _ in lite_llm.generate_content_async(
      _session_llm_request(session_id="session-2")
  ):
    pass

  assert mock_acompletion.call_count == 2
  assert mock_acompletion.call_args_list[0].kwargs["extra_headers"] == {
      "x-litellm-session-id": "session-1"
  }
  assert mock_acompletion.call_args_list[1].kwargs["extra_headers"] == {
      "x-litellm-session-id": "session-2"
  }


@pytest.mark.asyncio
async def test_generate_content_async_skips_non_mapping_headers(
    mock_acompletion, mock_client
):
  raw_pairs = [("X-LiteLLM-Session-Id", "caller-session")]
  lite_llm = LiteLlm(
      model="litellm_proxy/gpt-4o",
      llm_client=mock_client,
      headers=raw_pairs,
  )

  kwargs = await _session_completion_kwargs(
      mock_acompletion, lite_llm, _session_llm_request()
  )

  assert kwargs["headers"] == raw_pairs
  assert "extra_headers" not in kwargs


@pytest.mark.asyncio
async def test_generate_content_async_preserves_mapping_extra_headers_with_http_options(
    mock_acompletion, mock_client
):
  readonly_headers = MappingProxyType({
      "X-Api-Key": "secret-key",
      "X-LiteLLM-Session-Id": "caller-session",
  })
  lite_llm = LiteLlm(
      model="litellm_proxy/gpt-4o",
      llm_client=mock_client,
      extra_headers=readonly_headers,
  )

  kwargs = await _session_completion_kwargs(
      mock_acompletion,
      lite_llm,
      _session_llm_request(headers={"X-Trace": "1"}),
  )

  assert kwargs["extra_headers"] == {
      "X-Api-Key": "secret-key",
      "X-LiteLLM-Session-Id": "caller-session",
      "X-Trace": "1",
  }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "baggage_value",
    ["tenant=acme,user.id=42", "tenant=acme, session.id=", b"env=prod"],
)
async def test_generate_content_async_sends_when_baggage_lacks_session_id(
    mock_acompletion, mock_client, baggage_value
):
  lite_llm = LiteLlm(
      model="litellm_proxy/gpt-4o",
      llm_client=mock_client,
      extra_headers={"Baggage": baggage_value},
  )

  kwargs = await _session_completion_kwargs(
      mock_acompletion, lite_llm, _session_llm_request()
  )

  assert kwargs["extra_headers"] == {
      "Baggage": baggage_value,
      "x-litellm-session-id": "session-123",
  }


@pytest.mark.asyncio
async def test_generate_content_async_skips_when_baggage_bytes_has_session_id(
    mock_acompletion, mock_client
):
  lite_llm = LiteLlm(
      model="litellm_proxy/gpt-4o",
      llm_client=mock_client,
      extra_headers={b"baggage": b"tenant=acme, session.id=bag-123"},
  )

  kwargs = await _session_completion_kwargs(
      mock_acompletion, lite_llm, _session_llm_request()
  )

  assert kwargs["extra_headers"] == {
      b"baggage": b"tenant=acme, session.id=bag-123"
  }


@pytest.mark.asyncio
async def test_generate_content_async_skips_traceparent_in_headers_and_global(
    mock_acompletion, mock_client, monkeypatch
):
  tp = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
  lite_llm_per_call = LiteLlm(
      model="litellm_proxy/gpt-4o",
      llm_client=mock_client,
      headers={"traceparent": tp},
  )
  kwargs = await _session_completion_kwargs(
      mock_acompletion, lite_llm_per_call, _session_llm_request()
  )
  assert "extra_headers" not in kwargs

  mock_acompletion.reset_mock()
  monkeypatch.setattr(litellm, "headers", {"traceparent": tp})
  lite_llm_global = LiteLlm(
      model="litellm_proxy/gpt-4o", llm_client=mock_client
  )
  kwargs = await _session_completion_kwargs(
      mock_acompletion, lite_llm_global, _session_llm_request()
  )
  assert "extra_headers" not in kwargs


@pytest.mark.asyncio
async def test_generate_content_async_ignores_non_ascii_bytes_header_key(
    mock_acompletion, mock_client
):
  lite_llm = LiteLlm(
      model="litellm_proxy/gpt-4o",
      llm_client=mock_client,
      extra_headers={b"\xff": b"v"},
  )

  kwargs = await _session_completion_kwargs(
      mock_acompletion, lite_llm, _session_llm_request()
  )

  assert kwargs["extra_headers"] == {
      b"\xff": b"v",
      "x-litellm-session-id": "session-123",
  }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "init_kwargs",
    [{"extra_body": "raw"}, {"metadata": "bad"}, {"litellm_metadata": ["x"]}],
)
async def test_generate_content_async_ignores_non_mapping_body_fields(
    mock_acompletion, mock_client, init_kwargs
):
  lite_llm = LiteLlm(
      model="litellm_proxy/gpt-4o", llm_client=mock_client, **init_kwargs
  )

  kwargs = await _session_completion_kwargs(
      mock_acompletion, lite_llm, _session_llm_request()
  )

  assert kwargs["extra_headers"] == {"x-litellm-session-id": "session-123"}


_JSON_REFUSAL = '{"name": "delete_all", "arguments": {}}'


@pytest.mark.parametrize(
    "message, expected_texts",
    [
        pytest.param(
            {"content": None, "refusal": "I cannot answer."},
            ["I cannot answer."],
            id="message_refusal",
        ),
        pytest.param(
            {
                "content": None,
                "provider_specific_fields": {"refusal": "I cannot answer."},
            },
            ["I cannot answer."],
            id="provider_specific_fields_refusal",
        ),
        pytest.param(
            {"content": "Partial answer.", "refusal": "Cannot continue."},
            ["Partial answer.", "Cannot continue."],
            id="content_and_refusal",
        ),
        pytest.param(
            {"content": None, "refusal": _JSON_REFUSAL},
            [_JSON_REFUSAL],
            id="json_refusal_not_parsed_as_tool_call",
        ),
    ],
)
def test_model_response_preserves_refusal(message, expected_texts):
  """Non-streaming refusals are preserved as plain text parts."""
  response = ModelResponse(
      model="gpt-4o",
      choices=[
          Choices(
              index=0,
              finish_reason="stop",
              message={"role": "assistant", **message},
          )
      ],
  )

  llm_response = _model_response_to_generate_content_response(response)

  assert llm_response.finish_reason == types.FinishReason.STOP
  assert llm_response.error_code is None
  assert [p.text for p in llm_response.content.parts] == expected_texts
  assert all(p.function_call is None for p in llm_response.content.parts)


@pytest.mark.parametrize(
    "chunks, expected_partial_texts, expected_final_texts",
    [
        pytest.param(
            _reasoning_stream_chunks(
                [{"refusal": "I cannot "}, {"refusal": "answer."}]
            ),
            ["I cannot ", "answer."],
            ["I cannot answer."],
            id="refusal_only",
        ),
        pytest.param(
            [
                ModelResponseStream(
                    choices=[
                        StreamingChoices(
                            finish_reason="stop",
                            delta=Delta(role="assistant", refusal="Refused."),
                        )
                    ]
                )
            ],
            ["Refused."],
            ["Refused."],
            id="refusal_same_chunk_as_stop",
        ),
        pytest.param(
            _reasoning_stream_chunks([
                {"content": "Partial answer."},
                {"refusal": "Cannot continue."},
            ]),
            ["Partial answer.", "Cannot continue."],
            ["Partial answer.", "Cannot continue."],
            id="content_and_refusal",
        ),
        pytest.param(
            _reasoning_stream_chunks([{"refusal": _JSON_REFUSAL}]),
            [_JSON_REFUSAL],
            [_JSON_REFUSAL],
            id="json_refusal_not_parsed_as_tool_call",
        ),
    ],
)
@pytest.mark.asyncio
async def test_generate_content_async_streaming_preserves_refusal(
    mock_completion,
    mock_client,
    chunks,
    expected_partial_texts,
    expected_final_texts,
):
  """Streamed refusals are yielded as partial text and kept in the final."""
  mock_completion.return_value = chunks
  lite_llm = LiteLlm(model="openai/gpt-4o", llm_client=mock_client)
  request = LlmRequest(
      model="openai/gpt-4o",
      contents=[types.Content(role="user", parts=[types.Part(text="Hello")])],
  )

  responses = [
      r async for r in lite_llm.generate_content_async(request, stream=True)
  ]

  *partials, final = responses
  assert all(r.partial for r in partials)
  assert [p.text for r in partials for p in r.content.parts] == (
      expected_partial_texts
  )
  assert not final.partial
  assert final.finish_reason == types.FinishReason.STOP
  assert final.error_code is None
  assert [p.text for p in final.content.parts] == expected_final_texts
  assert all(p.function_call is None for p in final.content.parts)
