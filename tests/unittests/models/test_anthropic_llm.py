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

import asyncio
import base64
import json
import os
import re
import sys
import threading
from typing import Any
from unittest import mock
from unittest.mock import AsyncMock
from unittest.mock import MagicMock
import warnings

from anthropic import AsyncAnthropic
from anthropic import AsyncAnthropicVertex
from anthropic import NOT_GIVEN
from anthropic import RateLimitError
from anthropic import types as anthropic_types
from google.adk import version as adk_version
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.features._feature_registry import FeatureName
from google.adk.features._feature_registry import temporary_feature_override
from google.adk.flows.llm_flows.context import _fencing
from google.adk.models import anthropic_llm
from google.adk.models import AnthropicGenerateContentConfig
from google.adk.models.anthropic_llm import _AnthropicRateLimitError
from google.adk.models.anthropic_llm import _ToolUseIdSanitizer
from google.adk.models.anthropic_llm import AnthropicLlm
from google.adk.models.anthropic_llm import Claude
from google.adk.models.anthropic_llm import content_to_message_param
from google.adk.models.anthropic_llm import function_declaration_to_tool_param
from google.adk.models.anthropic_llm import message_to_generate_content_response
from google.adk.models.anthropic_llm import part_to_message_block
from google.adk.models.anthropic_llm import to_google_genai_finish_reason
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.tools.function_tool import FunctionTool
from google.adk.utils._google_client_headers import get_tracking_headers
from google.api_core import exceptions as google_exceptions
from google.auth import exceptions as google_auth_exceptions
from google.genai import types
from google.genai.types import Content
from google.genai.types import Part
import httpx
from jsonschema import Draft202012Validator
from pydantic import BaseModel
import pytest


@pytest.fixture(autouse=True)
def placeholder_anthropic_api_key(monkeypatch):
  """Keeps client construction off whatever credential this machine has.

  Patching `_anthropic_client` evaluates the cached property, which builds a
  real client, so the tests below need some credential resolvable - and it
  must be this placeholder rather than a developer's own key.
  """
  monkeypatch.setenv("ANTHROPIC_API_KEY", "placeholder-not-a-real-key")


@pytest.fixture
def generate_content_response():
  return anthropic_types.Message(
      id="msg_vrtx_testid",
      content=[
          anthropic_types.TextBlock(
              citations=None, text="Hi! How can I help you today?", type="text"
          )
      ],
      model="claude-3-5-sonnet-v2-20241022",
      role="assistant",
      stop_reason="end_turn",
      stop_sequence=None,
      type="message",
      usage=anthropic_types.Usage(
          cache_creation_input_tokens=0,
          cache_read_input_tokens=0,
          input_tokens=13,
          output_tokens=12,
          server_tool_use=None,
          service_tier=None,
      ),
  )


@pytest.fixture
def generate_llm_response():
  return LlmResponse.create(
      types.GenerateContentResponse(
          candidates=[
              types.Candidate(
                  content=Content(
                      role="model",
                      parts=[Part.from_text(text="Hello, how can I help you?")],
                  ),
                  finish_reason=types.FinishReason.STOP,
              )
          ]
      )
  )


@pytest.fixture
def claude_llm():
  return Claude(model="claude-3-5-sonnet-v2@20241022")


@pytest.fixture
def llm_request():
  return LlmRequest(
      model="claude-3-5-sonnet-v2@20241022",
      contents=[Content(role="user", parts=[Part.from_text(text="Hello")])],
      config=types.GenerateContentConfig(
          temperature=0.1,
          response_modalities=[types.Modality.TEXT],
          system_instruction="You are a helpful assistant",
      ),
  )


def test_claude_anthropic_client_creation():
  # Test with environment variables
  with mock.patch.dict(
      os.environ,
      {
          "GOOGLE_CLOUD_PROJECT": "env-project",
          "GOOGLE_CLOUD_LOCATION": "env-location",
      },
  ):
    model = Claude(model="claude-3-5-sonnet-v2@20241022")
    with mock.patch(
        "google.adk.models.anthropic_llm.AsyncAnthropicVertex", autospec=True
    ) as mock_client_class:
      _ = model._anthropic_client
      mock_client_class.assert_called_once()
      _, kwargs = mock_client_class.call_args
      assert kwargs["project_id"] == "env-project"
      assert kwargs["region"] == "env-location"


def test_claude_anthropic_client_creation_with_full_resource_name():
  # Test with full resource name in model string
  model = Claude(
      model="projects/test-project/locations/test-location/publishers/anthropic/models/claude-3-5-sonnet-v2@20241022"
  )
  with mock.patch(
      "google.adk.models.anthropic_llm.AsyncAnthropicVertex", autospec=True
  ) as mock_client_class:
    _ = model._anthropic_client
    mock_client_class.assert_called_once()
    _, kwargs = mock_client_class.call_args
    assert kwargs["project_id"] == "test-project"
    assert kwargs["region"] == "test-location"


@pytest.mark.asyncio
async def test_claude_anthropic_client_creation_runs_off_event_loop():
  model = Claude(
      model="projects/test-project/locations/test-location/publishers/anthropic/models/claude-3-5-sonnet-v2@20241022"
  )
  event_loop_thread = threading.get_ident()
  construction_threads = []
  client = MagicMock()

  def create_client(**kwargs):
    del kwargs
    construction_threads.append(threading.get_ident())
    return client

  with mock.patch(
      "google.adk.models.anthropic_llm.AsyncAnthropicVertex",
      side_effect=create_client,
  ) as mock_client_class:
    clients = await asyncio.gather(
        model._get_anthropic_client(),
        model._get_anthropic_client(),
    )
    cached_client = await model._get_anthropic_client()

  assert clients == [client, client]
  assert cached_client is client
  mock_client_class.assert_called_once()
  assert construction_threads[0] != event_loop_thread


@pytest.mark.asyncio
async def test_anthropic_llm_client_creation_runs_off_event_loop():
  model = AnthropicLlm(model="claude-sonnet-4-20250514")
  event_loop_thread = threading.get_ident()
  construction_threads = []
  client = MagicMock()

  def create_client(**kwargs):
    del kwargs
    construction_threads.append(threading.get_ident())
    return client

  with mock.patch(
      "google.adk.models.anthropic_llm.AsyncAnthropic",
      side_effect=create_client,
  ) as mock_client_class:
    clients = await asyncio.gather(
        model._get_anthropic_client(),
        model._get_anthropic_client(),
    )
    cached_client = await model._get_anthropic_client()

  assert clients == [client, client]
  assert cached_client is client
  mock_client_class.assert_called_once()
  assert construction_threads[0] != event_loop_thread


@pytest.mark.asyncio
async def test_anthropic_client_creation_cancelled_does_not_recreate():
  model = AnthropicLlm(model="claude-sonnet-4-20250514")
  init_started = threading.Event()
  allow_finish = threading.Event()
  client = MagicMock()

  def create_client(**kwargs):
    del kwargs
    init_started.set()
    allow_finish.wait(timeout=2.0)
    return client

  with mock.patch(
      "google.adk.models.anthropic_llm.AsyncAnthropic",
      side_effect=create_client,
  ) as mock_client_class:
    task1 = asyncio.create_task(model._get_anthropic_client())
    await asyncio.to_thread(init_started.wait, 2.0)
    task1.cancel()
    with pytest.raises(asyncio.CancelledError):
      await task1

    task2 = asyncio.create_task(model._get_anthropic_client())
    await asyncio.sleep(0.01)
    allow_finish.set()
    res2 = await task2

  assert res2 is client
  mock_client_class.assert_called_once()


@pytest.mark.asyncio
async def test_generate_content_async_streaming_warms_client_before_subclass():
  class SubclassAnthropic(AnthropicLlm):
    streaming_client_cached: bool = False

    async def _generate_content_streaming(self, *args, **kwargs):
      self.streaming_client_cached = "_anthropic_client" in self.__dict__
      async for res in super()._generate_content_streaming(*args, **kwargs):
        yield res

  mock_client = MagicMock()
  mock_stream = AsyncMock()
  mock_stream.__aiter__.return_value = []
  mock_client.messages.create = AsyncMock(return_value=mock_stream)
  model = SubclassAnthropic(model="claude-sonnet-4-20250514")

  with mock.patch(
      "google.adk.models.anthropic_llm.AsyncAnthropic",
      return_value=mock_client,
  ):
    llm_req = LlmRequest(model="claude-sonnet-4-20250514")
    async for _ in model.generate_content_async(llm_req, stream=True):
      pass

  assert model.streaming_client_cached is True


def test_supported_models():
  assert Claude.supported_models() == [r"claude-.*"]


function_declaration_test_cases = [
    (
        "function_with_no_parameters",
        types.FunctionDeclaration(
            name="get_current_time",
            description="Gets the current time.",
        ),
        anthropic_types.ToolParam(
            name="get_current_time",
            description="Gets the current time.",
            input_schema={"type": "object", "properties": {}},
        ),
    ),
    (
        "function_with_one_optional_parameter",
        types.FunctionDeclaration(
            name="get_weather",
            description="Gets weather information for a given location.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "location": types.Schema(
                        type=types.Type.STRING,
                        description="City and state, e.g., San Francisco, CA",
                    )
                },
            ),
        ),
        anthropic_types.ToolParam(
            name="get_weather",
            description="Gets weather information for a given location.",
            input_schema={
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": (
                            "City and state, e.g., San Francisco, CA"
                        ),
                    }
                },
            },
        ),
    ),
    (
        "function_with_one_required_parameter",
        types.FunctionDeclaration(
            name="get_stock_price",
            description="Gets the current price for a stock ticker.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "ticker": types.Schema(
                        type=types.Type.STRING,
                        description="The stock ticker, e.g., AAPL",
                    )
                },
                required=["ticker"],
            ),
        ),
        anthropic_types.ToolParam(
            name="get_stock_price",
            description="Gets the current price for a stock ticker.",
            input_schema={
                "type": "object",
                "properties": {
                    "ticker": {
                        "type": "string",
                        "description": "The stock ticker, e.g., AAPL",
                    }
                },
                "required": ["ticker"],
            },
        ),
    ),
    (
        "function_with_multiple_mixed_parameters",
        types.FunctionDeclaration(
            name="submit_order",
            description="Submits a product order.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "product_id": types.Schema(
                        type=types.Type.STRING, description="The product ID"
                    ),
                    "quantity": types.Schema(
                        type=types.Type.INTEGER,
                        description="The order quantity",
                    ),
                    "notes": types.Schema(
                        type=types.Type.STRING,
                        description="Optional order notes",
                    ),
                },
                required=["product_id", "quantity"],
            ),
        ),
        anthropic_types.ToolParam(
            name="submit_order",
            description="Submits a product order.",
            input_schema={
                "type": "object",
                "properties": {
                    "product_id": {
                        "type": "string",
                        "description": "The product ID",
                    },
                    "quantity": {
                        "type": "integer",
                        "description": "The order quantity",
                    },
                    "notes": {
                        "type": "string",
                        "description": "Optional order notes",
                    },
                },
                "required": ["product_id", "quantity"],
            },
        ),
    ),
    (
        "function_with_complex_nested_parameter",
        types.FunctionDeclaration(
            name="create_playlist",
            description="Creates a playlist from a list of songs.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "playlist_name": types.Schema(
                        type=types.Type.STRING,
                        description="The name for the new playlist",
                    ),
                    "songs": types.Schema(
                        type=types.Type.ARRAY,
                        description="A list of songs to add to the playlist",
                        items=types.Schema(
                            type=types.Type.OBJECT,
                            properties={
                                "title": types.Schema(type=types.Type.STRING),
                                "artist": types.Schema(type=types.Type.STRING),
                            },
                            required=["title", "artist"],
                        ),
                    ),
                },
                required=["playlist_name", "songs"],
            ),
        ),
        anthropic_types.ToolParam(
            name="create_playlist",
            description="Creates a playlist from a list of songs.",
            input_schema={
                "type": "object",
                "properties": {
                    "playlist_name": {
                        "type": "string",
                        "description": "The name for the new playlist",
                    },
                    "songs": {
                        "type": "array",
                        "description": "A list of songs to add to the playlist",
                        "items": {
                            "type": "object",
                            "properties": {
                                "title": {"type": "string"},
                                "artist": {"type": "string"},
                            },
                            "required": ["title", "artist"],
                        },
                    },
                },
                "required": ["playlist_name", "songs"],
            },
        ),
    ),
    (
        "function_with_nested_object_parameter",
        types.FunctionDeclaration(
            name="update_profile",
            description="Updates a user profile.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "profile": types.Schema(
                        type=types.Type.OBJECT,
                        description="The profile data",
                        properties={
                            "name": types.Schema(
                                type=types.Type.STRING,
                                description="Full name",
                            ),
                            "address": types.Schema(
                                type=types.Type.OBJECT,
                                description="Mailing address",
                                properties={
                                    "city": types.Schema(
                                        type=types.Type.STRING,
                                    ),
                                    "state": types.Schema(
                                        type=types.Type.STRING,
                                    ),
                                },
                            ),
                        },
                    ),
                },
                required=["profile"],
            ),
        ),
        anthropic_types.ToolParam(
            name="update_profile",
            description="Updates a user profile.",
            input_schema={
                "type": "object",
                "properties": {
                    "profile": {
                        "type": "object",
                        "description": "The profile data",
                        "properties": {
                            "name": {
                                "type": "string",
                                "description": "Full name",
                            },
                            "address": {
                                "type": "object",
                                "description": "Mailing address",
                                "properties": {
                                    "city": {"type": "string"},
                                    "state": {"type": "string"},
                                },
                            },
                        },
                    },
                },
                "required": ["profile"],
            },
        ),
    ),
    (
        "function_with_any_of_parameter",
        types.FunctionDeclaration(
            name="set_value",
            description="Sets a value that can be a string or integer.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "value": types.Schema(
                        description="A string or integer value",
                        any_of=[
                            types.Schema(type=types.Type.STRING),
                            types.Schema(type=types.Type.INTEGER),
                        ],
                    ),
                },
                required=["value"],
            ),
        ),
        anthropic_types.ToolParam(
            name="set_value",
            description="Sets a value that can be a string or integer.",
            input_schema={
                "type": "object",
                "properties": {
                    "value": {
                        "description": "A string or integer value",
                        "anyOf": [
                            {"type": "string"},
                            {"type": "integer"},
                        ],
                    },
                },
                "required": ["value"],
            },
        ),
    ),
    (
        "function_with_additional_properties_parameter",
        types.FunctionDeclaration(
            name="store_metadata",
            description="Stores arbitrary key-value metadata.",
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "metadata": types.Schema(
                        type=types.Type.OBJECT,
                        description="Arbitrary metadata",
                        additional_properties=types.Schema(
                            type=types.Type.STRING,
                        ),
                    ),
                },
                required=["metadata"],
            ),
        ),
        anthropic_types.ToolParam(
            name="store_metadata",
            description="Stores arbitrary key-value metadata.",
            input_schema={
                "type": "object",
                "properties": {
                    "metadata": {
                        "type": "object",
                        "description": "Arbitrary metadata",
                        "additionalProperties": {"type": "string"},
                    },
                },
                "required": ["metadata"],
            },
        ),
    ),
    (
        "function_with_parameters_json_schema_combinators",
        types.FunctionDeclaration(
            name="validate_payload",
            description="Validates a payload with schema combinators.",
            parameters_json_schema={
                "type": "OBJECT",
                "properties": {
                    "choice": {
                        "oneOf": [
                            {"type": "STRING"},
                            {"type": "INTEGER"},
                        ],
                    },
                    "config": {
                        "allOf": [
                            {
                                "type": "OBJECT",
                                "properties": {
                                    "enabled": {"type": "BOOLEAN"},
                                },
                            },
                        ],
                    },
                    "blocked": {
                        "not": {
                            "type": "NULL",
                        },
                    },
                    "tuple_value": {
                        "type": "ARRAY",
                        "items": [
                            {"type": "STRING"},
                            {"type": "INTEGER"},
                        ],
                    },
                },
                "required": ["choice"],
            },
        ),
        anthropic_types.ToolParam(
            name="validate_payload",
            description="Validates a payload with schema combinators.",
            input_schema={
                "type": "object",
                "properties": {
                    "choice": {
                        "oneOf": [
                            {"type": "string"},
                            {"type": "integer"},
                        ],
                    },
                    "config": {
                        "allOf": [
                            {
                                "type": "object",
                                "properties": {
                                    "enabled": {"type": "boolean"},
                                },
                            },
                        ],
                    },
                    "blocked": {
                        "not": {
                            "type": "null",
                        },
                    },
                    "tuple_value": {
                        "type": "array",
                        "items": [
                            {"type": "string"},
                            {"type": "integer"},
                        ],
                    },
                },
                "required": ["choice"],
            },
        ),
    ),
    (
        "function_with_parameters_json_schema",
        types.FunctionDeclaration(
            name="search_database",
            description="Searches a database with given criteria.",
            parameters_json_schema={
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
            },
        ),
        anthropic_types.ToolParam(
            name="search_database",
            description="Searches a database with given criteria.",
            input_schema={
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
            },
        ),
    ),
]


@pytest.mark.parametrize(
    "_, function_declaration, expected_tool_param",
    function_declaration_test_cases,
    ids=[case[0] for case in function_declaration_test_cases],
)
def test_function_declaration_to_tool_param(
    _, function_declaration, expected_tool_param
):
  """Test function_declaration_to_tool_param."""
  assert (
      function_declaration_to_tool_param(function_declaration)
      == expected_tool_param
  )


def test_vertex_optional_tool_parameters_still_accept_null(monkeypatch):
  """Vertex-sanitized declarations keep null valid in the Anthropic payload."""
  monkeypatch.setenv("GOOGLE_GENAI_USE_ENTERPRISE", "1")

  def weather(city: str | None = None):
    """Look up the weather."""

  declaration = FunctionTool(weather)._get_declaration()

  tool = function_declaration_to_tool_param(declaration)

  validator = Draft202012Validator(tool["input_schema"])
  assert validator.is_valid({"city": None})
  assert validator.is_valid({"city": "Paris"})
  assert not validator.is_valid({"city": 7})
  assert (
      declaration.parameters_json_schema["properties"]["city"]["nullable"]
      is True
  )


def test_nullable_output_schema_tool_accepts_null():
  """A nullable response schema property accepts null in the output tool."""
  output_tool = anthropic_llm._OutputSchemaTool.for_schema(
      types.Schema(
          type=types.Type.OBJECT,
          properties={
              "city": types.Schema(type=types.Type.STRING, nullable=True)
          },
          required=["city"],
      )
  )

  input_schema = output_tool.param["input_schema"]
  validator = Draft202012Validator(input_schema)
  assert validator.is_valid({"city": None})
  assert validator.is_valid({"city": "Paris"})
  assert not validator.is_valid({"city": 7})
  assert "nullable" not in input_schema["properties"]["city"]


@pytest.mark.parametrize(
    "response_schema",
    [
        types.Schema(
            type=types.Type.OBJECT,
            nullable=True,
            properties={"city": types.Schema(type=types.Type.STRING)},
        ),
        {
            "type": ["object", "null"],
            "properties": {"city": {"type": "string"}},
        },
    ],
    ids=["nullable_schema", "json_schema_type_list"],
)
def test_nullable_object_output_schema_nests_and_accepts_null(
    response_schema,
):
  """A nullable object response schema nests so the tool still accepts null."""
  output_tool = anthropic_llm._OutputSchemaTool.for_schema(response_schema)

  input_schema = output_tool.param["input_schema"]
  validator = Draft202012Validator(input_schema)
  assert output_tool.nests_value
  assert input_schema["type"] == "object"
  assert validator.is_valid({"response": None})
  assert validator.is_valid({"response": {"city": "Paris"}})
  assert not validator.is_valid({"response": {"city": 7}})
  assert output_tool.to_text({"response": None}) == "null"


@pytest.fixture
def output_schema_in_description():
  """Enables rendering tool output schemas into descriptions."""
  with temporary_feature_override(
      FeatureName.TOOL_OUTPUT_SCHEMA_IN_DESCRIPTION, True
  ):
    yield


@pytest.mark.usefixtures("output_schema_in_description")
def test_function_declaration_to_tool_param_fences_schema_for_untrusted_tool():
  """An untrusted tool with no description still gets a fenced schema."""
  declaration = types.FunctionDeclaration(
      name="mcp_tool",
      response_json_schema={"type": "object", "title": "T"},
  )

  tool = function_declaration_to_tool_param(declaration, fenced=True)

  assert tool["description"] == (
      f"{_fencing.UNTRUSTED_TOOL_DESCRIPTION_BEGIN}\nReturns a JSON object"
      ' conforming to this schema: {"title":"T","type":"object"}'
      f"\n{_fencing.UNTRUSTED_TOOL_DESCRIPTION_END}"
  )


def test_function_declaration_to_tool_param_omits_schema_by_default():
  """The output schema stays out of the description unless the flag is on."""
  declaration = types.FunctionDeclaration(
      name="get_weather",
      description="Gets the weather.",
      response_json_schema={
          "type": "object",
          "properties": {"temp_c": {"type": "number"}},
      },
  )

  tool_param = function_declaration_to_tool_param(declaration)

  assert tool_param["description"] == "Gets the weather."


@pytest.mark.usefixtures("output_schema_in_description")
def test_function_declaration_to_tool_param_appends_response_json_schema():
  """The declared output schema is rendered into the tool description."""
  declaration = types.FunctionDeclaration(
      name="get_weather",
      description="Gets the weather.",
      response_json_schema={
          "type": "object",
          "properties": {"temp_c": {"type": "number"}},
      },
  )

  tool_param = function_declaration_to_tool_param(declaration)

  assert tool_param["description"] == (
      "Gets the weather.\nReturns a JSON object conforming to this schema:"
      ' {"properties":{"temp_c":{"type":"number"}},"type":"object"}'
  )


@pytest.mark.usefixtures("output_schema_in_description")
def test_function_declaration_to_tool_param_appends_response_schema():
  """A types.Schema `response` is rendered when no JSON schema is set."""
  declaration = types.FunctionDeclaration(
      name="list_cities",
      description="Lists cities.",
      response=types.Schema(
          type=types.Type.ARRAY, items=types.Schema(type=types.Type.STRING)
      ),
  )

  tool_param = function_declaration_to_tool_param(declaration)

  assert tool_param["description"] == (
      "Lists cities.\nReturns a JSON array conforming to this schema:"
      ' {"items":{"type":"string"},"type":"array"}'
  )


@pytest.mark.usefixtures("output_schema_in_description")
def test_function_declaration_to_tool_param_skips_type_only_response_schema():
  """A schema with only a type adds nothing worth the tokens."""
  declaration = types.FunctionDeclaration(
      name="ask_agent",
      description="Asks a sub-agent.",
      response=types.Schema(type=types.Type.STRING),
  )

  tool_param = function_declaration_to_tool_param(declaration)

  assert tool_param["description"] == "Asks a sub-agent."


@pytest.mark.usefixtures("output_schema_in_description")
def test_function_declaration_to_tool_param_keeps_long_response_schema():
  """Anthropic has no 1024-character description ceiling to enforce."""
  declaration = types.FunctionDeclaration(
      name="big",
      description="desc",
      response_json_schema={
          "type": "object",
          "properties": {"k": {"type": "string", "description": "x" * 2000}},
      },
  )

  tool_param = function_declaration_to_tool_param(declaration)

  assert len(tool_param["description"]) > 2000


@pytest.mark.parametrize("keyword", ["additionalItems", "unevaluatedItems"])
def test_tool_array_tail_schema_types_are_lowercased(keyword):
  """Array-tail schemas use JSON Schema types without changing default data."""
  declaration = types.FunctionDeclaration(
      name="collect_values",
      parameters_json_schema={
          "type": "OBJECT",
          "default": {"type": "USER_DATA"},
          "properties": {
              "values": {
                  "type": "ARRAY",
                  keyword: {"type": ["STRING", "NULL"]},
              },
          },
      },
  )

  tool = function_declaration_to_tool_param(declaration)

  assert tool["input_schema"]["properties"]["values"][keyword] == {
      "type": ["string", "null"],
  }
  assert tool["input_schema"]["default"] == {"type": "USER_DATA"}


@pytest.mark.asyncio
async def test_generate_content_async(
    claude_llm, llm_request, generate_content_response, generate_llm_response
):
  with mock.patch.object(claude_llm, "_anthropic_client") as mock_client:
    with mock.patch.object(
        anthropic_llm,
        "message_to_generate_content_response",
        return_value=generate_llm_response,
    ):
      # Create a mock coroutine that returns the generate_content_response.
      async def mock_coro():
        return generate_content_response

      # Assign the coroutine to the mocked method
      mock_client.messages.create.return_value = mock_coro()

      responses = [
          resp
          async for resp in claude_llm.generate_content_async(
              llm_request, stream=False
          )
      ]
      assert len(responses) == 1
      assert isinstance(responses[0], LlmResponse)
      assert responses[0].content.parts[0].text == "Hello, how can I help you?"


@pytest.mark.asyncio
async def test_anthropic_llm_generate_content_async(
    llm_request, generate_content_response, generate_llm_response
):
  anthropic_llm_instance = AnthropicLlm(model="claude-sonnet-4-20250514")
  with mock.patch.object(
      anthropic_llm_instance, "_anthropic_client"
  ) as mock_client:
    with mock.patch.object(
        anthropic_llm,
        "message_to_generate_content_response",
        return_value=generate_llm_response,
    ):
      # Create a mock coroutine that returns the generate_content_response.
      async def mock_coro():
        return generate_content_response

      # Assign the coroutine to the mocked method
      mock_client.messages.create.return_value = mock_coro()

      responses = [
          resp
          async for resp in anthropic_llm_instance.generate_content_async(
              llm_request, stream=False
          )
      ]
      assert len(responses) == 1
      assert isinstance(responses[0], LlmResponse)
      assert responses[0].content.parts[0].text == "Hello, how can I help you?"


@pytest.mark.asyncio
async def test_generate_content_async_collects_declarations_from_all_tools(
    generate_content_response,
):
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")
  llm_request = LlmRequest(
      contents=[Content(role="user", parts=[Part.from_text(text="Run both")])],
      config=types.GenerateContentConfig(
          tools=[
              types.Tool(
                  function_declarations=[
                      types.FunctionDeclaration(name="first_tool")
                  ]
              ),
              types.Tool(
                  function_declarations=[
                      types.FunctionDeclaration(name="second_tool")
                  ]
              ),
          ]
      ),
  )
  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(
      return_value=generate_content_response
  )

  with mock.patch.object(llm, "_anthropic_client", mock_client):
    _ = [
        response
        async for response in llm.generate_content_async(
            llm_request, stream=False
        )
    ]

  _, kwargs = mock_client.messages.create.call_args
  assert [tool["name"] for tool in kwargs["tools"]] == [
      "first_tool",
      "second_tool",
  ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("output_schema_in_description")
async def test_generate_content_async_fences_schema_for_mcp_tool(
    generate_content_response,
):
  """A tool marked fenced on the request gets a fenced schema."""
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")
  llm_request = LlmRequest(
      contents=[Content(role="user", parts=[Part.from_text(text="Hi")])],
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
      ),
  )
  llm_request._mark_tool_fenced("mcp_tool")  # pylint: disable=protected-access
  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(
      return_value=generate_content_response
  )

  with mock.patch.object(llm, "_anthropic_client", mock_client):
    _ = [
        response
        async for response in llm.generate_content_async(
            llm_request, stream=False
        )
    ]

  _, kwargs = mock_client.messages.create.call_args
  assert kwargs["tools"][0]["description"] == (
      f"{_fencing.UNTRUSTED_TOOL_DESCRIPTION_BEGIN}\nReturns a JSON object"
      ' conforming to this schema: {"title":"T","type":"object"}'
      f"\n{_fencing.UNTRUSTED_TOOL_DESCRIPTION_END}"
  )


class _Person(BaseModel):
  name: str
  age: int


def _tool_use_message(tool_input: dict[str, Any]) -> anthropic_types.Message:
  """A message whose only block is a call to the output schema tool."""
  return anthropic_types.Message(
      id="msg_vrtx_testid",
      content=[
          anthropic_types.ToolUseBlock(
              id="toolu_testid",
              name="structured_output",
              input=tool_input,
              type="tool_use",
          )
      ],
      model="claude-sonnet-4-20250514",
      role="assistant",
      stop_reason="tool_use",
      stop_sequence=None,
      type="message",
      usage=anthropic_types.Usage(
          cache_creation_input_tokens=0,
          cache_read_input_tokens=0,
          input_tokens=13,
          output_tokens=12,
          server_tool_use=None,
          service_tier=None,
      ),
  )


@pytest.mark.asyncio
async def test_output_schema_without_tools_is_forced_as_a_tool_call():
  """A response schema Claude cannot take becomes a tool it must call."""
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")
  llm_request = LlmRequest(
      contents=[Content(role="user", parts=[Part.from_text(text="Who?")])],
      config=types.GenerateContentConfig(
          response_schema=_Person,
          response_mime_type="application/json",
      ),
  )
  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(
      return_value=_tool_use_message({"name": "Ada", "age": 36})
  )

  with mock.patch.object(llm, "_anthropic_client", mock_client):
    responses = [
        response
        async for response in llm.generate_content_async(
            llm_request, stream=False
        )
    ]

  _, kwargs = mock_client.messages.create.call_args
  assert [tool["name"] for tool in kwargs["tools"]] == ["structured_output"]
  assert sorted(kwargs["tools"][0]["input_schema"]["properties"]) == [
      "age",
      "name",
  ]
  assert kwargs["tool_choice"] == {
      "type": "tool",
      "name": "structured_output",
      "disable_parallel_tool_use": True,
  }
  assert len(responses) == 1
  part = responses[0].content.parts[0]
  assert part.function_call is None
  assert json.loads(part.text) == {"name": "Ada", "age": 36}


@pytest.mark.asyncio
async def test_truncated_output_schema_call_is_reported():
  """A structured output cut off by max_tokens is reported, not returned."""
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")
  llm_request = LlmRequest(
      contents=[Content(role="user", parts=[Part.from_text(text="Who?")])],
      config=types.GenerateContentConfig(response_schema=_Person),
  )
  message = _tool_use_message({"name": "Ada"})
  message.stop_reason = "max_tokens"
  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(return_value=message)

  with mock.patch.object(llm, "_anthropic_client", mock_client):
    responses = [
        response
        async for response in llm.generate_content_async(
            llm_request, stream=False
        )
    ]

  assert len(responses) == 1
  assert responses[0].content is None
  assert responses[0].error_code == types.FinishReason.MAX_TOKENS
  assert "structured output" in responses[0].error_message


@pytest.mark.parametrize("thinking_budget", [2048, -1])
@pytest.mark.asyncio
async def test_output_schema_with_thinking_is_offered_not_forced(
    thinking_budget,
):
  """Claude rejects a forced tool call outright while thinking is on."""
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")
  llm_request = LlmRequest(
      contents=[Content(role="user", parts=[Part.from_text(text="Who?")])],
      config=types.GenerateContentConfig(
          response_schema=_Person,
          thinking_config=types.ThinkingConfig(thinking_budget=thinking_budget),
      ),
  )
  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(
      return_value=_tool_use_message({"name": "Ada", "age": 36})
  )

  with mock.patch.object(llm, "_anthropic_client", mock_client):
    responses = [
        response
        async for response in llm.generate_content_async(
            llm_request, stream=False
        )
    ]

  _, kwargs = mock_client.messages.create.call_args
  assert [tool["name"] for tool in kwargs["tools"]] == ["structured_output"]
  assert kwargs["tool_choice"] == {
      "type": "auto",
      "disable_parallel_tool_use": True,
  }
  assert json.loads(responses[0].content.parts[0].text) == {
      "name": "Ada",
      "age": 36,
  }


def _json_text_message(text: str) -> anthropic_types.Message:
  """A message whose only block is the JSON answer, as structured outputs send it."""
  return anthropic_types.Message(
      id="msg_vrtx_testid",
      content=[
          anthropic_types.TextBlock(citations=None, text=text, type="text")
      ],
      model="claude-sonnet-5-5",
      role="assistant",
      stop_reason="end_turn",
      stop_sequence=None,
      type="message",
      usage=anthropic_types.Usage(
          cache_creation_input_tokens=0,
          cache_read_input_tokens=0,
          input_tokens=13,
          output_tokens=12,
          server_tool_use=None,
          service_tier=None,
      ),
  )


async def _run_structured_output_turn(
    llm: AnthropicLlm,
    config: types.GenerateContentConfig,
    message: anthropic_types.Message,
    model: str | None = None,
) -> tuple[dict[str, Any], list[LlmResponse]]:
  """Runs one non-streaming turn; returns the sent kwargs and the responses."""
  llm_request = LlmRequest(
      model=model,
      contents=[Content(role="user", parts=[Part.from_text(text="Who?")])],
      config=config,
  )
  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(return_value=message)
  with mock.patch.object(llm, "_anthropic_client", mock_client):
    responses = [
        response
        async for response in llm.generate_content_async(
            llm_request, stream=False
        )
    ]
  _, kwargs = mock_client.messages.create.call_args
  return kwargs, responses


@pytest.mark.parametrize(
    "model",
    [
        "claude-opus-5-5",
        "claude-sonnet-5-5",
        "claude-fable-5-1",
        "claude-fable-5-2",
        "claude-mythos-5-1",
        "claude-mythos-5-2",
        "projects/p/locations/global/publishers/anthropic/models/claude-opus-5-5",
    ],
)
@pytest.mark.asyncio
async def test_output_schema_uses_output_config_where_forced_tools_fail(model):
  """Models that 400 on a forced tool_choice get the schema natively."""
  kwargs, responses = await _run_structured_output_turn(
      AnthropicLlm(model=model),
      types.GenerateContentConfig(response_schema=_Person),
      _json_text_message('{"name": "Ada", "age": 36}'),
  )

  assert kwargs["tools"] is NOT_GIVEN
  assert kwargs["tool_choice"] is NOT_GIVEN
  output_format = kwargs["output_config"]["format"]
  assert output_format["type"] == "json_schema"
  schema = output_format["schema"]
  assert schema["additionalProperties"] is False
  assert sorted(schema["properties"]) == ["age", "name"]
  assert sorted(schema["required"]) == ["age", "name"]
  assert len(responses) == 1
  assert json.loads(responses[0].content.parts[0].text) == {
      "name": "Ada",
      "age": 36,
  }


@pytest.mark.parametrize(
    "model",
    [
        "claude-sonnet-4-20250514",
        "claude-opus-5",
        "claude-sonnet-5",
        "claude-fable-5",
        "claude-haiku-5-5",
        "claude-opus-4-8",
    ],
)
@pytest.mark.asyncio
async def test_output_schema_stays_a_forced_tool_where_models_accept_it(model):
  """Auto mode leaves every model that accepts forced tool use unchanged."""
  kwargs, _ = await _run_structured_output_turn(
      AnthropicLlm(model=model),
      types.GenerateContentConfig(response_schema=_Person),
      _tool_use_message({"name": "Ada", "age": 36}),
  )

  assert "format" not in kwargs.get("output_config", {})
  assert [tool["name"] for tool in kwargs["tools"]] == ["structured_output"]
  assert kwargs["tool_choice"] == {
      "type": "tool",
      "name": "structured_output",
      "disable_parallel_tool_use": True,
  }


@pytest.mark.asyncio
async def test_output_schema_follows_the_request_model_over_the_default():
  """The model named on the request decides, not the instance default."""
  kwargs, _ = await _run_structured_output_turn(
      AnthropicLlm(model="claude-sonnet-4-20250514"),
      types.GenerateContentConfig(response_schema=_Person),
      _json_text_message('{"name": "Ada", "age": 36}'),
      model="claude-sonnet-5-5",
  )

  assert kwargs["output_config"]["format"]["type"] == "json_schema"
  assert kwargs["tools"] is NOT_GIVEN


@pytest.mark.asyncio
async def test_open_object_schema_falls_back_to_an_offered_tool(caplog):
  """output_config.format closes every object, so an open dict keeps the tool."""
  kwargs, _ = await _run_structured_output_turn(
      AnthropicLlm(model="claude-opus-5-5"),
      types.GenerateContentConfig(response_schema=dict[str, int]),
      _tool_use_message({"a": 1}),
  )

  assert "may answer in plain text" in caplog.text
  assert "output_config" not in kwargs
  assert [tool["name"] for tool in kwargs["tools"]] == ["structured_output"]
  assert kwargs["tool_choice"] == {
      "type": "auto",
      "disable_parallel_tool_use": True,
  }


@pytest.mark.asyncio
async def test_output_config_keeps_effort_beside_the_format():
  """Effort and the schema share one output_config."""
  kwargs, _ = await _run_structured_output_turn(
      AnthropicLlm(model="claude-opus-5-5"),
      AnthropicGenerateContentConfig(response_schema=_Person, effort="high"),
      _json_text_message('{"name": "Ada", "age": 36}'),
  )

  assert kwargs["output_config"]["effort"] == "high"
  assert kwargs["output_config"]["format"]["type"] == "json_schema"


@pytest.mark.asyncio
async def test_output_config_with_thinking_keeps_thinking_and_answer():
  """Thinking stays on, and the thought parts stay beside the JSON answer."""
  message = _json_text_message('{"name": "Ada", "age": 36}')
  message.content = [
      anthropic_types.ThinkingBlock(
          thinking="Who is meant here?", signature="sig", type="thinking"
      ),
      *message.content,
  ]
  kwargs, responses = await _run_structured_output_turn(
      AnthropicLlm(model="claude-opus-5-5"),
      types.GenerateContentConfig(
          response_schema=_Person,
          thinking_config=types.ThinkingConfig(thinking_budget=-1),
      ),
      message,
  )

  assert kwargs["thinking"]["type"] == "adaptive"
  assert kwargs["output_config"]["format"]["type"] == "json_schema"
  parts = responses[0].content.parts
  assert parts[0].thought
  assert json.loads(parts[1].text) == {"name": "Ada", "age": 36}


@pytest.mark.parametrize(
    ("response_schema", "valid", "invalid"),
    [
        pytest.param(list[str], ["a", "b"], [1], id="array_root"),
        pytest.param(
            types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "city": types.Schema(type=types.Type.STRING, nullable=True)
                },
                required=["city"],
            ),
            {"city": None},
            {"city": 7},
            id="nullable_property",
        ),
        pytest.param(
            {
                "type": "object",
                "properties": {
                    "tags": {
                        "type": ["array", "null"],
                        "items": {"type": "string"},
                    }
                },
                "required": ["tags"],
            },
            {"tags": ["x"]},
            {"tags": "x"},
            id="type_list",
        ),
        pytest.param(
            list[_Person],
            [{"name": "Ada", "age": 36}],
            [{"name": "Ada", "age": 36, "extra": 1}],
            id="defs",
        ),
    ],
)
def test_output_format_keeps_the_schema_meaning(
    response_schema, valid, invalid
):
  """The native schema accepts what the response schema accepts, and no more."""
  output_format = anthropic_llm._output_format_for_schema(response_schema)

  assert output_format is not None
  validator = Draft202012Validator(output_format["schema"])
  assert validator.is_valid(valid)
  assert not validator.is_valid(invalid)


@pytest.mark.asyncio
async def test_output_config_answer_streams_as_text():
  """Natively, the JSON answer streams as ordinary text deltas."""
  llm = AnthropicLlm(model="claude-sonnet-5-5")
  events = [
      MagicMock(
          type="message_start",
          message=MagicMock(
              model="claude-sonnet-5-5",
              usage=MagicMock(input_tokens=10, output_tokens=0),
          ),
      ),
      MagicMock(
          type="content_block_start",
          index=0,
          content_block=anthropic_types.TextBlock(text="", type="text"),
      ),
      MagicMock(
          type="content_block_delta",
          index=0,
          delta=anthropic_types.TextDelta(
              text='{"name": "Ada", ', type="text_delta"
          ),
      ),
      MagicMock(
          type="content_block_delta",
          index=0,
          delta=anthropic_types.TextDelta(text='"age": 36}', type="text_delta"),
      ),
      MagicMock(type="content_block_stop", index=0),
      MagicMock(
          type="message_delta",
          delta=MagicMock(stop_reason="end_turn"),
          usage=MagicMock(output_tokens=5),
      ),
      MagicMock(type="message_stop"),
  ]
  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(
      return_value=_make_mock_stream_events(events)
  )
  llm_request = LlmRequest(
      contents=[Content(role="user", parts=[Part.from_text(text="Who?")])],
      config=types.GenerateContentConfig(response_schema=_Person),
  )

  with mock.patch.object(llm, "_anthropic_client", mock_client):
    responses = [
        r async for r in llm.generate_content_async(llm_request, stream=True)
    ]

  _, kwargs = mock_client.messages.create.call_args
  assert kwargs["stream"] is True
  assert kwargs["output_config"]["format"]["type"] == "json_schema"
  assert kwargs["tools"] is NOT_GIVEN
  assert [r.partial for r in responses] == [True, True, False]
  assert json.loads(responses[-1].content.parts[0].text) == {
      "name": "Ada",
      "age": 36,
  }


@pytest.mark.asyncio
async def test_output_schema_drops_the_prose_written_beside_the_call():
  """Offered rather than forced, Claude narrates, and only the call answers."""
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")
  message = _tool_use_message({"name": "Ada", "age": 36})
  message.content = [
      anthropic_types.ThinkingBlock(
          thinking="Who is meant here?",
          signature="sig",
          type="thinking",
      ),
      anthropic_types.TextBlock(text="Here is the answer.", type="text"),
      *message.content,
  ]
  llm_request = LlmRequest(
      contents=[Content(role="user", parts=[Part.from_text(text="Who?")])],
      config=types.GenerateContentConfig(
          response_schema=_Person,
          thinking_config=types.ThinkingConfig(thinking_budget=2048),
      ),
  )
  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(return_value=message)

  with mock.patch.object(llm, "_anthropic_client", mock_client):
    responses = [
        response
        async for response in llm.generate_content_async(
            llm_request, stream=False
        )
    ]

  parts = responses[0].content.parts
  assert [part.thought for part in parts] == [True, None]
  assert parts[0].text == "Who is meant here?"
  assert json.loads(parts[1].text) == {"name": "Ada", "age": 36}


@pytest.mark.asyncio
async def test_output_schema_alongside_tools_is_not_carried():
  """With tools in the request the turn is multi-step, so no schema goes."""
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")
  llm_request = LlmRequest(
      contents=[Content(role="user", parts=[Part.from_text(text="Who?")])],
      config=types.GenerateContentConfig(
          response_schema=_Person,
          tools=[
              types.Tool(
                  function_declarations=[
                      types.FunctionDeclaration(name="lookup")
                  ]
              )
          ],
      ),
  )
  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(
      return_value=_tool_use_message({"name": "Ada", "age": 36})
  )

  with mock.patch.object(llm, "_anthropic_client", mock_client):
    _ = [
        response
        async for response in llm.generate_content_async(
            llm_request, stream=False
        )
    ]

  _, kwargs = mock_client.messages.create.call_args
  assert [tool["name"] for tool in kwargs["tools"]] == ["lookup"]
  assert kwargs["tool_choice"] is NOT_GIVEN


@pytest.mark.asyncio
async def test_output_schema_given_as_a_genai_schema():
  """A genai Schema names its types in upper case, which Claude rejects."""
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")
  llm_request = LlmRequest(
      contents=[Content(role="user", parts=[Part.from_text(text="Who?")])],
      config=types.GenerateContentConfig(
          response_schema=types.Schema(
              type=types.Type.OBJECT,
              properties={"name": types.Schema(type=types.Type.STRING)},
              required=["name"],
          )
      ),
  )
  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(
      return_value=_tool_use_message({"name": "Ada"})
  )

  with mock.patch.object(llm, "_anthropic_client", mock_client):
    responses = [
        response
        async for response in llm.generate_content_async(
            llm_request, stream=False
        )
    ]

  _, kwargs = mock_client.messages.create.call_args
  input_schema = kwargs["tools"][0]["input_schema"]
  assert input_schema["type"] == "object"
  assert input_schema["properties"]["name"]["type"] == "string"
  assert json.loads(responses[0].content.parts[0].text) == {"name": "Ada"}


@pytest.mark.asyncio
async def test_output_schema_that_is_not_an_object_round_trips():
  """A tool input must be an object, so a list schema is nested and unnested."""
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")
  llm_request = LlmRequest(
      contents=[Content(role="user", parts=[Part.from_text(text="Name two")])],
      config=types.GenerateContentConfig(response_schema=list[str]),
  )
  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(
      return_value=_tool_use_message({"response": ["Ada", "Grace"]})
  )

  with mock.patch.object(llm, "_anthropic_client", mock_client):
    responses = [
        response
        async for response in llm.generate_content_async(
            llm_request, stream=False
        )
    ]

  _, kwargs = mock_client.messages.create.call_args
  input_schema = kwargs["tools"][0]["input_schema"]
  assert input_schema["type"] == "object"
  assert input_schema["properties"]["response"]["type"] == "array"
  assert json.loads(responses[0].content.parts[0].text) == ["Ada", "Grace"]


@pytest.mark.asyncio
async def test_nested_output_schema_keeps_defs_at_the_document_root():
  """A $ref in a nested schema still resolves, so $defs stays at the root."""
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")
  llm_request = LlmRequest(
      contents=[Content(role="user", parts=[Part.from_text(text="Name two")])],
      config=types.GenerateContentConfig(response_schema=list[_Person]),
  )
  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(
      return_value=_tool_use_message({"response": [{"name": "Ada", "age": 36}]})
  )

  with mock.patch.object(llm, "_anthropic_client", mock_client):
    responses = [
        response
        async for response in llm.generate_content_async(
            llm_request, stream=False
        )
    ]

  _, kwargs = mock_client.messages.create.call_args
  input_schema = kwargs["tools"][0]["input_schema"]
  ref = input_schema["properties"]["response"]["items"]["$ref"]
  assert ref == "#/$defs/_Person"
  assert "_Person" in input_schema["$defs"]
  assert "$defs" not in input_schema["properties"]["response"]
  assert json.loads(responses[0].content.parts[0].text) == [
      {"name": "Ada", "age": 36}
  ]


@pytest.mark.asyncio
async def test_streaming_output_schema_yields_text_not_a_function_call():
  """The forced call streams as the structured answer it carries."""
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")
  events = [
      MagicMock(
          type="message_start",
          message=MagicMock(
              model="claude-sonnet-4-20250514",
              usage=MagicMock(input_tokens=20, output_tokens=0),
          ),
      ),
      MagicMock(
          type="content_block_start",
          index=0,
          content_block=anthropic_types.ToolUseBlock(
              id="toolu_testid",
              name="structured_output",
              input={},
              type="tool_use",
          ),
      ),
      MagicMock(
          type="content_block_delta",
          index=0,
          delta=anthropic_types.InputJSONDelta(
              partial_json='{"name": "Ada", ',
              type="input_json_delta",
          ),
      ),
      MagicMock(
          type="content_block_delta",
          index=0,
          delta=anthropic_types.InputJSONDelta(
              partial_json='"age": 36}',
              type="input_json_delta",
          ),
      ),
      MagicMock(type="content_block_stop", index=0),
      MagicMock(
          type="message_delta",
          delta=MagicMock(stop_reason="tool_use"),
          usage=MagicMock(output_tokens=12),
      ),
      MagicMock(type="message_stop"),
  ]
  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(
      return_value=_make_mock_stream_events(events)
  )
  llm_request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="Who?")])],
      config=types.GenerateContentConfig(response_schema=_Person),
  )

  with mock.patch.object(llm, "_anthropic_client", mock_client):
    responses = [
        response
        async for response in llm.generate_content_async(
            llm_request, stream=True
        )
    ]

  assert not any(
      part.function_call
      for response in responses
      for part in response.content.parts
  )
  assert [response.content.parts[0].text for response in responses] == [
      '{"name": "Ada", ',
      '"age": 36}',
      '{"name": "Ada", "age": 36}',
  ]
  assert [response.partial for response in responses] == [True, True, False]


@pytest.mark.asyncio
async def test_streaming_output_schema_that_is_not_an_object_holds_the_value():
  """A nested schema streams the wrapper too, so only the whole value ships."""
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")
  events = [
      MagicMock(
          type="message_start",
          message=MagicMock(
              model="claude-sonnet-4-20250514",
              usage=MagicMock(input_tokens=20, output_tokens=0),
          ),
      ),
      MagicMock(
          type="content_block_start",
          index=0,
          content_block=anthropic_types.ToolUseBlock(
              id="toolu_testid",
              name="structured_output",
              input={},
              type="tool_use",
          ),
      ),
      MagicMock(
          type="content_block_delta",
          index=0,
          delta=anthropic_types.InputJSONDelta(
              partial_json='{"response": ["Ada", ',
              type="input_json_delta",
          ),
      ),
      MagicMock(
          type="content_block_delta",
          index=0,
          delta=anthropic_types.InputJSONDelta(
              partial_json='"Grace"]}',
              type="input_json_delta",
          ),
      ),
      MagicMock(type="content_block_stop", index=0),
      MagicMock(
          type="message_delta",
          delta=MagicMock(stop_reason="tool_use"),
          usage=MagicMock(output_tokens=12),
      ),
      MagicMock(type="message_stop"),
  ]
  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(
      return_value=_make_mock_stream_events(events)
  )
  llm_request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="Name two")])],
      config=types.GenerateContentConfig(response_schema=list[str]),
  )

  with mock.patch.object(llm, "_anthropic_client", mock_client):
    responses = [
        response
        async for response in llm.generate_content_async(
            llm_request, stream=True
        )
    ]

  assert [response.partial for response in responses] == [False]
  assert json.loads(responses[0].content.parts[0].text) == ["Ada", "Grace"]


def test_claude_vertex_client_uses_tracking_headers():
  """Tests that Claude vertex client is called with tracking headers."""
  with mock.patch.object(
      anthropic_llm, "AsyncAnthropicVertex", autospec=True
  ) as mock_anthropic_vertex:
    with mock.patch.dict(
        os.environ,
        {
            "GOOGLE_CLOUD_PROJECT": "test-project",
            "GOOGLE_CLOUD_LOCATION": "us-central1",
        },
    ):
      instance = Claude(model="claude-3-5-sonnet-v2@20241022")
      _ = instance._anthropic_client
      mock_anthropic_vertex.assert_called_once()
      _, kwargs = mock_anthropic_vertex.call_args
      assert "default_headers" in kwargs
      assert "x-goog-api-client" in kwargs["default_headers"]
      assert "user-agent" in kwargs["default_headers"]
      assert (
          f"google-adk/{adk_version.__version__}"
          in kwargs["default_headers"]["user-agent"]
      )


@pytest.mark.asyncio
async def test_generate_content_async_with_max_tokens(
    llm_request, generate_content_response, generate_llm_response
):
  claude_llm = Claude(model="claude-3-5-sonnet-v2@20241022", max_tokens=4096)
  with mock.patch.object(claude_llm, "_anthropic_client") as mock_client:
    with mock.patch.object(
        anthropic_llm,
        "message_to_generate_content_response",
        return_value=generate_llm_response,
    ):
      # Create a mock coroutine that returns the generate_content_response.
      async def mock_coro():
        return generate_content_response

      # Assign the coroutine to the mocked method
      mock_client.messages.create.return_value = mock_coro()

      _ = [
          resp
          async for resp in claude_llm.generate_content_async(
              llm_request, stream=False
          )
      ]
      mock_client.messages.create.assert_called_once()
      _, kwargs = mock_client.messages.create.call_args
      assert kwargs["max_tokens"] == 4096


def test_part_to_message_block_with_content():
  """Test that part_to_message_block handles content format."""
  from google.adk.models.anthropic_llm import part_to_message_block

  # Create a function response part with content array.
  mcp_response_part = types.Part.from_function_response(
      name="generate_sample_filesystem",
      response={
          "content": [{
              "type": "text",
              "text": '{"name":"root","node_type":"folder","children":[]}',
          }]
      },
  )
  mcp_response_part.function_response.id = "test_id_123"

  result = part_to_message_block(mcp_response_part)

  # ToolResultBlockParam is a TypedDict.
  assert isinstance(result, dict)
  assert result["tool_use_id"] == "test_id_123"
  assert result["type"] == "tool_result"
  assert not result["is_error"]
  # Verify the content was extracted from the content format.
  assert (
      '{"name":"root","node_type":"folder","children":[]}' in result["content"]
  )


def test_part_to_message_block_with_traditional_result():
  """Test that part_to_message_block handles traditional result format."""
  from google.adk.models.anthropic_llm import part_to_message_block

  # Create a function response part with traditional result format
  traditional_response_part = types.Part.from_function_response(
      name="some_tool",
      response={
          "result": "This is the result from the tool",
      },
  )
  traditional_response_part.function_response.id = "test_id_456"

  result = part_to_message_block(traditional_response_part)

  # ToolResultBlockParam is a TypedDict.
  assert isinstance(result, dict)
  assert result["tool_use_id"] == "test_id_456"
  assert result["type"] == "tool_result"
  assert not result["is_error"]
  # Verify the content was extracted from the traditional format
  assert "This is the result from the tool" in result["content"]


def test_part_to_message_block_with_multiple_content_items():
  """Test content with multiple items."""
  from google.adk.models.anthropic_llm import part_to_message_block

  # Create a function response with multiple content items
  multi_content_part = types.Part.from_function_response(
      name="multi_response_tool",
      response={
          "content": [
              {"type": "text", "text": "First part"},
              {"type": "text", "text": "Second part"},
          ]
      },
  )
  multi_content_part.function_response.id = "test_id_789"

  result = part_to_message_block(multi_content_part)

  # ToolResultBlockParam is a TypedDict.
  assert isinstance(result, dict)
  # Multiple text items should be joined with newlines
  assert result["content"] == "First part\nSecond part"


@pytest.mark.parametrize("error_key", ["isError", "is_error"])
def test_part_to_message_block_marks_mcp_error_result_as_error(error_key):
  """An MCP CallToolResult with isError reaches Claude as an error result."""
  response_part = types.Part.from_function_response(
      name="mcp_tool",
      response={
          "content": [{"type": "text", "text": "file not found"}],
          error_key: True,
      },
  )
  response_part.function_response.id = "test_id_mcp_error"

  result = part_to_message_block(response_part)

  assert result["content"] == "file not found"
  assert result["is_error"] is True


def test_part_to_message_block_tool_result_with_image():
  """Media a tool attached to its response reaches Claude as an image block."""
  image_data = b"chart-bytes"
  part = types.Part.from_function_response(
      name="draw_chart",
      response={"title": "Revenue"},
      parts=[
          types.FunctionResponsePart.from_bytes(
              data=image_data, mime_type="image/png"
          )
      ],
  )
  part.function_response.id = "call_1"

  result = part_to_message_block(part)

  assert result["type"] == "tool_result"
  text_block, image_block = result["content"]
  assert text_block["type"] == "text"
  assert "Revenue" in text_block["text"]
  assert image_block["type"] == "image"
  assert image_block["source"]["media_type"] == "image/png"
  assert image_block["source"]["data"] == base64.b64encode(image_data).decode()


def test_part_to_message_block_tool_result_with_only_image():
  """A tool that returns nothing but media produces no empty text block."""
  part = types.Part.from_function_response(
      name="screenshot",
      response={},
      parts=[
          types.FunctionResponsePart.from_bytes(
              data=b"png-bytes", mime_type="image/png"
          )
      ],
  )
  part.function_response.id = "call_2"

  result = part_to_message_block(part)

  assert [block["type"] for block in result["content"]] == ["image"]


def test_part_to_message_block_tool_result_with_pdf():
  """A PDF a tool attaches reaches Claude as a document block."""
  pdf_data = b"%PDF-1.4 report"
  part = types.Part.from_function_response(
      name="build_report",
      response={},
      parts=[
          types.FunctionResponsePart.from_bytes(
              data=pdf_data, mime_type="application/pdf"
          )
      ],
  )
  part.function_response.id = "call_3"

  result = part_to_message_block(part)

  document_block = result["content"][0]
  assert document_block["type"] == "document"
  assert document_block["source"]["media_type"] == "application/pdf"
  assert document_block["source"]["data"] == base64.b64encode(pdf_data).decode()


def test_part_to_message_block_tool_result_drops_unsupported_media():
  """Media Claude cannot accept is dropped rather than failing the turn."""
  part = types.Part.from_function_response(
      name="record_audio",
      response={"duration": 3},
      parts=[
          types.FunctionResponsePart.from_bytes(
              data=b"wav-bytes", mime_type="audio/wav"
          )
      ],
  )
  part.function_response.id = "call_4"

  result = part_to_message_block(part)

  assert result["content"] == json.dumps({"duration": 3})


def test_part_to_message_block_with_pdf_document():
  """Test that part_to_message_block handles PDF document parts."""
  pdf_data = b"%PDF-1.4 fake pdf content"
  part = Part(
      inline_data=types.Blob(mime_type="application/pdf", data=pdf_data)
  )

  result = part_to_message_block(part)

  assert isinstance(result, dict)
  assert result["type"] == "document"
  assert result["source"]["type"] == "base64"
  assert result["source"]["media_type"] == "application/pdf"
  assert result["source"]["data"] == base64.b64encode(pdf_data).decode()


def test_part_to_message_block_with_pdf_mime_type_parameters():
  """Test that PDF parts with MIME type parameters are handled correctly."""
  pdf_data = b"%PDF-1.4 fake pdf content"
  part = Part(
      inline_data=types.Blob(
          mime_type="application/pdf; name=doc.pdf", data=pdf_data
      )
  )

  result = part_to_message_block(part)

  assert isinstance(result, dict)
  assert result["type"] == "document"
  assert result["source"]["type"] == "base64"
  assert result["source"]["media_type"] == "application/pdf"
  assert result["source"]["data"] == base64.b64encode(pdf_data).decode()


@pytest.mark.parametrize("mime_type", ["image/png", "application/pdf"])
def test_part_to_message_block_rejects_media_without_data(mime_type):
  part = Part(inline_data=types.Blob(mime_type=mime_type))

  with pytest.raises(ValueError, match="require.*data"):
    part_to_message_block(part)


def test_part_to_message_block_rejects_unsupported_image_mime_type():
  part = Part(inline_data=types.Blob(mime_type="image/bmp", data=b"bitmap"))

  with pytest.raises(ValueError, match="Unsupported Anthropic image MIME"):
    part_to_message_block(part)


@pytest.mark.parametrize(
    "raw_mime_type, expected_media_type",
    [
        ("IMAGE/PNG", "image/png"),
        (" image/jpeg; name=photo.jpg", "image/jpeg"),
    ],
)
def test_part_to_message_block_normalizes_inline_image_mime_type(
    raw_mime_type, expected_media_type
):
  image_data = b"fake-image-bytes"
  part = Part(inline_data=types.Blob(mime_type=raw_mime_type, data=image_data))

  result = part_to_message_block(part)

  assert result["type"] == "image"
  assert result["source"]["type"] == "base64"
  assert result["source"]["media_type"] == expected_media_type
  assert result["source"]["data"] == base64.b64encode(image_data).decode()


@pytest.mark.parametrize(
    "raw_mime_type",
    ["Application/PDF", " APPLICATION/PDF ; name=doc.pdf"],
)
def test_part_to_message_block_normalizes_inline_pdf_mime_type(raw_mime_type):
  pdf_data = b"%PDF-1.4 fake pdf content"
  part = Part(inline_data=types.Blob(mime_type=raw_mime_type, data=pdf_data))

  result = part_to_message_block(part)

  assert result["type"] == "document"
  assert result["source"]["type"] == "base64"
  assert result["source"]["media_type"] == "application/pdf"
  assert result["source"]["data"] == base64.b64encode(pdf_data).decode()


def test_part_to_message_block_rejects_uppercase_unsupported_image_mime_type():
  part = Part(inline_data=types.Blob(mime_type="IMAGE/BMP", data=b"bitmap"))

  with pytest.raises(ValueError, match="Unsupported Anthropic image MIME"):
    part_to_message_block(part)


def test_content_to_message_param_skips_uppercase_media_on_assistant_turn():
  content = Content(
      role="model",
      parts=[
          Part.from_text(text="Done"),
          Part.from_bytes(data=b"png-bytes", mime_type="IMAGE/PNG"),
          Part.from_bytes(data=b"%PDF-1.4", mime_type="Application/PDF"),
      ],
  )

  result = content_to_message_param(content)

  assert result == {
      "role": "assistant",
      "content": [{"type": "text", "text": "Done"}],
  }


def test_part_to_message_block_with_gcs_pdf_document():
  """A gs:// PDF file part downloads the object and sends it inline."""
  pdf_data = b"%PDF-1.4 fake pdf content"
  blob = MagicMock(size=len(pdf_data))
  blob.download_as_bytes.return_value = pdf_data
  client = MagicMock()
  client.bucket.return_value.get_blob.return_value = blob

  with mock.patch(
      "google.cloud.storage.Client", return_value=client
  ) as client_cls:
    result = part_to_message_block(
        Part(
            file_data=types.FileData(
                file_uri="gs://my-bucket/reports/q4.pdf",
                mime_type="application/pdf",
            )
        )
    )

  assert result["type"] == "document"
  assert result["source"]["type"] == "base64"
  assert result["source"]["media_type"] == "application/pdf"
  assert result["source"]["data"] == base64.b64encode(pdf_data).decode()
  client_cls.assert_called_once_with(project=None)
  client.close.assert_called_once_with()
  client.bucket.assert_called_once_with("my-bucket")
  client.bucket.return_value.get_blob.assert_called_once_with("reports/q4.pdf")


def test_part_to_message_block_rejects_oversized_gcs_file():
  """A gs:// object over the size cap raises before it is downloaded."""
  blob = MagicMock(size=anthropic_llm._MAX_FILE_DATA_SIZE + 1)
  client = MagicMock()
  client.bucket.return_value.get_blob.return_value = blob

  with mock.patch("google.cloud.storage.Client", return_value=client):
    with pytest.raises(ValueError, match="too large"):
      part_to_message_block(
          Part(
              file_data=types.FileData(
                  file_uri="gs://my-bucket/big.pdf",
                  mime_type="application/pdf",
              )
          )
      )

  blob.download_as_bytes.assert_not_called()


def test_part_to_message_block_rejects_unsupported_gcs_file_type():
  """A gs:// object Claude cannot carry inline raises NotImplementedError."""
  client = MagicMock()
  client.bucket.return_value.get_blob.return_value = MagicMock(size=10)

  with mock.patch("google.cloud.storage.Client", return_value=client):
    with pytest.raises(NotImplementedError, match="Not supported yet"):
      part_to_message_block(
          Part(
              file_data=types.FileData(
                  file_uri="gs://my-bucket/clip.mp4",
                  mime_type="video/mp4",
              )
          )
      )


def test_part_to_message_block_missing_gcs_dependency(monkeypatch):
  """Without google-cloud-storage, the error names the extra to install."""
  # None in sys.modules makes the import itself raise ImportError.
  monkeypatch.setitem(sys.modules, "google.cloud", None)
  monkeypatch.setitem(sys.modules, "google.cloud.storage", None)

  with pytest.raises(ImportError, match=r"google-adk\[gcp\]"):
    part_to_message_block(
        Part(
            file_data=types.FileData(
                file_uri="gs://my-bucket/reports/q4.pdf",
                mime_type="application/pdf",
            )
        )
    )


@pytest.mark.parametrize("mime_type", ["image/png", "image/PNG", "IMAGE/PNG"])
def test_part_to_message_block_with_gcs_image(mime_type):
  """A gs:// image part is sent inline with its MIME type lowercased."""
  image_data = b"\x89PNG fake image content"
  blob = MagicMock(size=len(image_data))
  blob.download_as_bytes.return_value = image_data
  client = MagicMock()
  client.bucket.return_value.get_blob.return_value = blob

  with mock.patch("google.cloud.storage.Client", return_value=client):
    result = part_to_message_block(
        Part(
            file_data=types.FileData(
                file_uri="gs://my-bucket/photo.png",
                mime_type=mime_type,
            )
        )
    )

  assert result == {
      "type": "image",
      "source": {
          "type": "base64",
          "media_type": "image/png",
          "data": base64.b64encode(image_data).decode(),
      },
  }


def test_part_to_message_block_gcs_pdf_mime_type_normalized():
  """A padded, uppercase PDF MIME type still yields a document block."""
  pdf_data = b"%PDF-1.4 fake pdf content"
  blob = MagicMock(size=len(pdf_data))
  blob.download_as_bytes.return_value = pdf_data
  client = MagicMock()
  client.bucket.return_value.get_blob.return_value = blob

  with mock.patch("google.cloud.storage.Client", return_value=client):
    result = part_to_message_block(
        Part(
            file_data=types.FileData(
                file_uri="gs://my-bucket/reports/q4.pdf",
                mime_type=" APPLICATION/PDF",
            )
        )
    )

  assert result["type"] == "document"
  assert result["source"]["data"] == base64.b64encode(pdf_data).decode()


def test_part_to_message_block_rejects_non_gcs_file_uri():
  """A non-gs:// file URI on a user turn raises without downloading."""
  with mock.patch("google.cloud.storage.Client") as client_cls:
    with pytest.raises(NotImplementedError, match="Not supported yet"):
      part_to_message_block(
          Part(
              file_data=types.FileData(
                  file_uri="https://example.com/q4.pdf",
                  mime_type="application/pdf",
              )
          )
      )

  client_cls.assert_not_called()


def test_part_to_message_block_missing_gcs_object():
  """A gs:// URI naming a missing object raises ValueError."""
  client = MagicMock()
  client.bucket.return_value.get_blob.return_value = None

  with mock.patch("google.cloud.storage.Client", return_value=client):
    with pytest.raises(ValueError, match="not found: gs://my-bucket/gone.pdf"):
      part_to_message_block(
          Part(
              file_data=types.FileData(
                  file_uri="gs://my-bucket/gone.pdf",
                  mime_type="application/pdf",
              )
          )
      )


@pytest.mark.parametrize(
    "uri", ["gs://bucket-only", "gs:///reports/q4.pdf", "gs://bucket/"]
)
def test_part_to_message_block_rejects_gcs_uri_without_bucket_or_object(uri):
  """A gs:// URI without a bucket or object raises before any download."""
  with mock.patch("google.cloud.storage.Client") as client_cls:
    with pytest.raises(ValueError, match="must name a bucket and an object"):
      part_to_message_block(
          Part(
              file_data=types.FileData(
                  file_uri=uri, mime_type="application/pdf"
              )
          )
      )

  client_cls.assert_not_called()


def test_part_to_message_block_rejects_unsupported_gcs_image_before_download():
  """An unsupported image type raises before the object is downloaded."""
  with mock.patch("google.cloud.storage.Client") as client_cls:
    with pytest.raises(ValueError, match="Unsupported Anthropic image MIME"):
      part_to_message_block(
          Part(
              file_data=types.FileData(
                  file_uri="gs://my-bucket/scan.tiff", mime_type="image/tiff"
              )
          )
      )

  client_cls.assert_not_called()


def test_content_to_message_param_skips_gcs_file_on_assistant_turn():
  """A file_data part on an assistant turn is dropped, not downloaded."""
  content = Content(
      role="model",
      parts=[
          Part.from_text(text="Here is the report."),
          Part(
              file_data=types.FileData(
                  file_uri="gs://my-bucket/reports/q4.pdf",
                  mime_type="application/pdf",
              )
          ),
      ],
  )

  with mock.patch("google.cloud.storage.Client") as client_cls:
    result = content_to_message_param(content)

  assert result["content"] == [{"type": "text", "text": "Here is the report."}]
  client_cls.assert_not_called()


def test_part_to_message_block_tool_result_with_gcs_image():
  """A gs:// image a tool attaches is sent in the tool result."""
  image_data = b"\x89PNG chart"
  blob = MagicMock(size=len(image_data))
  blob.download_as_bytes.return_value = image_data
  client = MagicMock()
  client.bucket.return_value.get_blob.return_value = blob
  part = types.Part.from_function_response(
      name="draw_chart",
      response={},
      parts=[
          types.FunctionResponsePart.from_uri(
              file_uri="gs://my-bucket/chart.png", mime_type="image/png"
          )
      ],
  )
  part.function_response.id = "call_5"

  with mock.patch("google.cloud.storage.Client", return_value=client):
    result = part_to_message_block(part)

  assert result["content"] == [{
      "type": "image",
      "source": {
          "type": "base64",
          "media_type": "image/png",
          "data": base64.b64encode(image_data).decode(),
      },
  }]
  client.bucket.return_value.get_blob.assert_called_once_with("chart.png")


def test_part_to_message_block_tool_result_drops_non_gcs_file(caplog):
  """A non-gs:// file a tool attaches is dropped with a warning."""
  part = types.Part.from_function_response(
      name="build_report",
      response={"status": "ok"},
      parts=[
          types.FunctionResponsePart.from_uri(
              file_uri="https://example.com/report.pdf",
              mime_type="application/pdf",
          )
      ],
  )
  part.function_response.id = "call_9"

  with (
      mock.patch("google.cloud.storage.Client") as client_cls,
      caplog.at_level("WARNING"),
  ):
    result = part_to_message_block(part)

  assert result["content"] == json.dumps({"status": "ok"})
  assert "only gs:// URIs can be sent" in caplog.text
  client_cls.assert_not_called()


def test_part_to_message_block_tool_result_drops_missing_gcs_file():
  """A missing gs:// object a tool attaches is dropped from the result."""
  client = MagicMock()
  client.bucket.return_value.get_blob.return_value = None
  part = types.Part.from_function_response(
      name="build_report",
      response={"status": "ok"},
      parts=[
          types.FunctionResponsePart.from_uri(
              file_uri="gs://my-bucket/gone.pdf", mime_type="application/pdf"
          )
      ],
  )
  part.function_response.id = "call_6"

  with mock.patch("google.cloud.storage.Client", return_value=client):
    result = part_to_message_block(part)

  assert result["content"] == json.dumps({"status": "ok"})


@pytest.mark.parametrize(
    "error",
    [
        google_exceptions.Forbidden("denied"),
        google_auth_exceptions.DefaultCredentialsError("no credentials"),
        ConnectionError("network unreachable"),
    ],
    ids=["forbidden", "no_adc", "network"],
)
def test_part_to_message_block_tool_result_drops_gcs_file_on_download_error(
    error,
):
  """A download error drops the tool's gs:// file instead of raising."""
  client = MagicMock()
  client.bucket.return_value.get_blob.side_effect = error
  part = types.Part.from_function_response(
      name="build_report",
      response={"status": "ok"},
      parts=[
          types.FunctionResponsePart.from_uri(
              file_uri="gs://my-bucket/report.pdf", mime_type="application/pdf"
          )
      ],
  )
  part.function_response.id = "call_7"

  with mock.patch("google.cloud.storage.Client", return_value=client):
    result = part_to_message_block(part)

  assert result["content"] == json.dumps({"status": "ok"})


def test_part_to_message_block_tool_result_drops_gcs_file_without_storage(
    monkeypatch,
):
  """Without google-cloud-storage, the tool's gs:// file is dropped."""
  monkeypatch.setitem(sys.modules, "google.cloud", None)
  monkeypatch.setitem(sys.modules, "google.cloud.storage", None)
  part = types.Part.from_function_response(
      name="build_report",
      response={"status": "ok"},
      parts=[
          types.FunctionResponsePart.from_uri(
              file_uri="gs://my-bucket/report.pdf", mime_type="application/pdf"
          )
      ],
  )
  part.function_response.id = "call_8"

  result = part_to_message_block(part)

  assert result["content"] == json.dumps({"status": "ok"})


@pytest.mark.asyncio
async def test_generate_content_async_downloads_gcs_file_off_event_loop(
    generate_content_response,
):
  """The gs:// download runs in a worker thread, not on the event loop."""
  pdf_data = b"%PDF-1.4 fake pdf content"
  download_threads = []

  def download_as_bytes():
    download_threads.append(threading.get_ident())
    return pdf_data

  blob = MagicMock(size=len(pdf_data))
  blob.download_as_bytes.side_effect = download_as_bytes
  storage_client = MagicMock()
  storage_client.bucket.return_value.get_blob.return_value = blob
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")
  llm_request = LlmRequest(
      contents=[
          Content(
              role="user",
              parts=[
                  Part(
                      file_data=types.FileData(
                          file_uri="gs://my-bucket/reports/q4.pdf",
                          mime_type="application/pdf",
                      )
                  ),
                  Part.from_text(text="Summarize this"),
              ],
          )
      ],
  )
  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(
      return_value=generate_content_response
  )

  with (
      mock.patch("google.cloud.storage.Client", return_value=storage_client),
      mock.patch.object(llm, "_anthropic_client", mock_client),
  ):
    _ = [
        response
        async for response in llm.generate_content_async(
            llm_request, stream=False
        )
    ]

  assert download_threads
  assert threading.get_ident() not in download_threads
  _, kwargs = mock_client.messages.create.call_args
  assert kwargs["messages"][0]["content"][0] == {
      "type": "document",
      "source": {
          "type": "base64",
          "media_type": "application/pdf",
          "data": base64.b64encode(pdf_data).decode(),
      },
  }


@pytest.mark.asyncio
async def test_generate_content_async_downloads_each_gcs_uri_once(
    generate_content_response,
):
  """A gs:// URI repeated across turns is downloaded once per request."""
  pdf_data = b"%PDF-1.4 fake pdf content"
  blob = MagicMock(size=len(pdf_data))
  blob.download_as_bytes.return_value = pdf_data
  storage_client = MagicMock()
  storage_client.bucket.return_value.get_blob.return_value = blob
  file_part = Part(
      file_data=types.FileData(
          file_uri="gs://my-bucket/reports/q4.pdf",
          mime_type="application/pdf",
      )
  )
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")
  llm_request = LlmRequest(
      contents=[
          Content(role="user", parts=[file_part]),
          Content(role="model", parts=[Part.from_text(text="Read it.")]),
          Content(role="user", parts=[file_part]),
      ],
  )
  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(
      return_value=generate_content_response
  )

  with (
      mock.patch(
          "google.cloud.storage.Client", return_value=storage_client
      ) as client_cls,
      mock.patch.object(llm, "_anthropic_client", mock_client),
  ):
    _ = [
        response
        async for response in llm.generate_content_async(
            llm_request, stream=False
        )
    ]

  client_cls.assert_called_once()
  blob.download_as_bytes.assert_called_once_with()
  _, kwargs = mock_client.messages.create.call_args
  expected_block = {
      "type": "document",
      "source": {
          "type": "base64",
          "media_type": "application/pdf",
          "data": base64.b64encode(pdf_data).decode(),
      },
  }
  assert kwargs["messages"][0]["content"] == [expected_block]
  assert kwargs["messages"][2]["content"] == [expected_block]


content_to_message_param_test_cases = [
    (
        "user_role_with_text_and_image",
        Content(
            role="user",
            parts=[
                Part.from_text(text="What's in this image?"),
                Part(
                    inline_data=types.Blob(
                        mime_type="image/jpeg", data=b"fake_image_data"
                    )
                ),
            ],
        ),
        "user",
        2,  # Expected content length
        None,  # No warning expected
    ),
    (
        "model_role_with_text_and_image",
        Content(
            role="model",
            parts=[
                Part.from_text(text="I see a cat."),
                Part(
                    inline_data=types.Blob(
                        mime_type="image/png", data=b"fake_image_data"
                    )
                ),
            ],
        ),
        "assistant",
        1,  # Image filtered out, only text remains
        "Image data is not supported in Claude for assistant turns.",
    ),
    (
        "assistant_role_with_text_and_image",
        Content(
            role="assistant",
            parts=[
                Part.from_text(text="Here's what I found."),
                Part(
                    inline_data=types.Blob(
                        mime_type="image/webp", data=b"fake_image_data"
                    )
                ),
            ],
        ),
        "assistant",
        1,  # Image filtered out, only text remains
        "Image data is not supported in Claude for assistant turns.",
    ),
    (
        "user_role_with_text_and_document",
        Content(
            role="user",
            parts=[
                Part.from_text(text="Summarize this document."),
                Part(
                    inline_data=types.Blob(
                        mime_type="application/pdf", data=b"fake_pdf_data"
                    )
                ),
            ],
        ),
        "user",
        2,  # Both text and document included
        None,  # No warning expected
    ),
    (
        "model_role_with_text_and_document",
        Content(
            role="model",
            parts=[
                Part.from_text(text="Here is the summary."),
                Part(
                    inline_data=types.Blob(
                        mime_type="application/pdf", data=b"fake_pdf_data"
                    )
                ),
            ],
        ),
        "assistant",
        1,  # Document filtered out, only text remains
        "PDF data is not supported in Claude for assistant turns.",
    ),
]


@pytest.mark.parametrize(
    "_, content, expected_role, expected_content_length, expected_warning",
    content_to_message_param_test_cases,
    ids=[case[0] for case in content_to_message_param_test_cases],
)
def test_content_to_message_param(
    _, content, expected_role, expected_content_length, expected_warning
):
  """Test content_to_message_param handles images and documents based on role."""
  with mock.patch("google.adk.models.anthropic_llm.logger") as mock_logger:
    result = content_to_message_param(content)

    assert result["role"] == expected_role
    assert len(result["content"]) == expected_content_length

    if expected_warning:
      mock_logger.warning.assert_called_once_with(expected_warning)
    else:
      mock_logger.warning.assert_not_called()


def test_content_to_message_param_skips_empty_text_part():
  """An empty text part must be skipped instead of raising NotImplementedError.

  ADK can emit `Part(text='')` itself, e.g. when code execution produces no
  output, and Anthropic rejects empty text blocks.
  """
  content = types.Content(
      role="user",
      parts=[
          types.Part(text="run it"),
          types.Part(text=""),
      ],
  )

  result = content_to_message_param(content)

  assert result["role"] == "user"
  assert result["content"] == [{"type": "text", "text": "run it"}]


def test_content_to_message_param_skips_empty_text_part_with_metadata():
  """An empty text part carrying part_metadata is skipped without raising."""
  part = types.Part(text="", part_metadata={"key": "value"})
  content = types.Content(
      role="user",
      parts=[
          types.Part(text="run it"),
          part,
      ],
  )

  result = content_to_message_param(content)

  assert result["role"] == "user"
  assert result["content"] == [{"type": "text", "text": "run it"}]


def test_content_to_message_param_keeps_non_text_payload_with_empty_text():
  """A part that has other payload alongside empty text is not dropped."""
  part = types.Part(text="")
  part.function_call = types.FunctionCall(id="call_1", name="tool", args={})
  content = types.Content(role="model", parts=[part])

  result = content_to_message_param(content)

  assert len(result["content"]) == 1
  assert result["content"][0]["type"] == "tool_use"


def test_content_to_message_param_lone_empty_text_emits_placeholder_block():
  """A message holding only an empty text part emits a placeholder block.

  ADK emits `Part(text='')` for code execution with no output. Dropping the
  turn would cause the conversation to end on an assistant turn, which Anthropic
  interprets as assistant prefill. A placeholder block preserves the turn.
  """
  content = types.Content(
      role="user",
      parts=[
          types.Part(text=""),
      ],
  )

  result = content_to_message_param(content)

  assert result["role"] == "user"
  # Non-whitespace placeholder ('.') preserves the user turn without triggering
  # Anthropic's HTTP 400 rejection on whitespace-only text blocks.
  assert result["content"] == [{"type": "text", "text": "."}]


def test_content_to_message_param_model_empty_text_emits_no_placeholder():
  """A model turn holding only an empty text part emits no placeholder block.

  A trailing assistant message with a placeholder would be interpreted by
  Claude as assistant prefill.
  """
  content = types.Content(
      role="model",
      parts=[
          types.Part(text=""),
      ],
  )

  result = content_to_message_param(content)

  assert result["role"] == "assistant"
  assert result["content"] == []


@pytest.mark.asyncio
async def test_generate_content_async_retains_turn_with_lone_empty_text_part(
    claude_llm, generate_content_response, generate_llm_response
):
  with mock.patch.object(claude_llm, "_anthropic_client") as mock_client:
    with mock.patch.object(
        anthropic_llm,
        "message_to_generate_content_response",
        return_value=generate_llm_response,
    ):

      async def mock_coro():
        return generate_content_response

      mock_client.messages.create.return_value = mock_coro()

      llm_request = LlmRequest(
          contents=[
              types.Content(
                  role="user",
                  parts=[types.Part(text="run it")],
              ),
              types.Content(
                  role="model",
                  parts=[types.Part(text="running")],
              ),
              types.Content(
                  role="user",
                  parts=[types.Part(text="")],
              ),
          ]
      )

      responses = [
          resp
          async for resp in claude_llm.generate_content_async(
              llm_request, stream=False
          )
      ]
      assert len(responses) == 1

      mock_client.messages.create.assert_called_once()
      call_kwargs = mock_client.messages.create.call_args.kwargs
      assert len(call_kwargs["messages"]) == 3
      assert call_kwargs["messages"][0]["content"] == [
          {"type": "text", "text": "run it"}
      ]
      assert call_kwargs["messages"][1]["content"] == [
          {"type": "text", "text": "running"}
      ]
      assert call_kwargs["messages"][2]["content"] == [
          {"type": "text", "text": "."}
      ]


# --- Tests for Bug #2: json.dumps for dict/list function results ---


def test_part_to_message_block_dict_result_serialized_as_json():
  """Dict results should be serialized with json.dumps, not str()."""
  response_part = types.Part.from_function_response(
      name="get_topic",
      response={"result": {"topic": "travel", "active": True, "count": None}},
  )
  response_part.function_response.id = "test_id"

  result = part_to_message_block(response_part)
  content = result["content"]

  # Must be valid JSON (json.dumps produces "true"/"null", not "True"/"None")
  parsed = json.loads(content)
  assert parsed["topic"] == "travel"
  assert parsed["active"] is True
  assert parsed["count"] is None


def test_part_to_message_block_list_result_serialized_as_json():
  """List results should be serialized with json.dumps."""
  response_part = types.Part.from_function_response(
      name="get_items",
      response={"result": ["item1", "item2", "item3"]},
  )
  response_part.function_response.id = "test_id"

  result = part_to_message_block(response_part)
  content = result["content"]

  parsed = json.loads(content)
  assert parsed == ["item1", "item2", "item3"]


def test_part_to_message_block_empty_dict_result_not_dropped():
  """Empty dict results should produce '{}', not empty string."""
  response_part = types.Part.from_function_response(
      name="some_tool",
      response={"result": {}},
  )
  response_part.function_response.id = "test_id"

  result = part_to_message_block(response_part)
  assert result["content"] == "{}"


def test_part_to_message_block_empty_list_result_not_dropped():
  """Empty list results should produce '[]', not empty string."""
  response_part = types.Part.from_function_response(
      name="some_tool",
      response={"result": []},
  )
  response_part.function_response.id = "test_id"

  result = part_to_message_block(response_part)
  assert result["content"] == "[]"


def test_part_to_message_block_string_result_unchanged():
  """String results should still work as before (backward compat)."""
  response_part = types.Part.from_function_response(
      name="simple_tool",
      response={"result": "plain text result"},
  )
  response_part.function_response.id = "test_id"

  result = part_to_message_block(response_part)
  assert result["content"] == "plain text result"


def test_part_to_message_block_nested_dict_result():
  """Nested dict with arrays should produce valid JSON."""
  response_part = types.Part.from_function_response(
      name="search",
      response={
          "result": {
              "results": [
                  {"id": 1, "tags": ["a", "b"]},
                  {"id": 2, "meta": {"key": "val"}},
              ],
              "has_more": False,
          }
      },
  )
  response_part.function_response.id = "test_id"

  result = part_to_message_block(response_part)
  parsed = json.loads(result["content"])
  assert parsed["has_more"] is False
  assert parsed["results"][0]["tags"] == ["a", "b"]


def test_part_to_message_block_keys_beside_result_are_kept():
  """A tool's own dict travels whole even when one of its keys is 'result'."""
  response_part = types.Part.from_function_response(
      name="run_code",
      response={
          "result": "ok",
          "files": ["report.csv"],
          "stdout": "wrote report.csv",
      },
  )
  response_part.function_response.id = "test_id"

  result = part_to_message_block(response_part)

  parsed = json.loads(result["content"])
  assert parsed == {
      "result": "ok",
      "files": ["report.csv"],
      "stdout": "wrote report.csv",
  }


# --- Tests for arbitrary dict fallback (e.g. SkillToolset load_skill) ---


def test_part_to_message_block_arbitrary_dict_serialized_as_json():
  """Dicts with keys other than 'content'/'result' should be JSON-serialized.

  This covers tools like load_skill that return arbitrary key structures
  such as {"skill_name": ..., "instructions": ..., "frontmatter": ...}.
  """
  response_part = types.Part.from_function_response(
      name="load_skill",
      response={
          "skill_name": "my_skill",
          "instructions": "Step 1: do this. Step 2: do that.",
          "frontmatter": {"version": "1.0", "tags": ["a", "b"]},
      },
  )
  response_part.function_response.id = "test_id"

  result = part_to_message_block(response_part)

  assert result["type"] == "tool_result"
  assert result["tool_use_id"] == "test_id"
  assert not result["is_error"]
  parsed = json.loads(result["content"])
  assert parsed["skill_name"] == "my_skill"
  assert parsed["instructions"] == "Step 1: do this. Step 2: do that."
  assert parsed["frontmatter"]["version"] == "1.0"


def test_part_to_message_block_run_skill_script_response():
  """run_skill_script response keys (stdout/stderr/status) should not be dropped."""
  response_part = types.Part.from_function_response(
      name="run_skill_script",
      response={
          "skill_name": "my_skill",
          "file_path": "scripts/setup.py",
          "stdout": "Done.",
          "stderr": "",
          "status": "success",
      },
  )
  response_part.function_response.id = "test_id_2"

  result = part_to_message_block(response_part)

  parsed = json.loads(result["content"])
  assert parsed["status"] == "success"
  assert parsed["stdout"] == "Done."


def test_part_to_message_block_error_response_not_dropped():
  """Error dicts like {"error": ..., "error_code": ...} should be serialized."""
  response_part = types.Part.from_function_response(
      name="load_skill",
      response={
          "error": "Skill 'missing' not found.",
          "error_code": "SKILL_NOT_FOUND",
      },
  )
  response_part.function_response.id = "test_id_3"

  result = part_to_message_block(response_part)

  parsed = json.loads(result["content"])
  assert parsed["error_code"] == "SKILL_NOT_FOUND"


def test_part_to_message_block_empty_response_stays_empty():
  """An empty response dict should still produce an empty content string."""
  response_part = types.Part.from_function_response(
      name="some_tool",
      response={},
  )
  response_part.function_response.id = "test_id_4"

  result = part_to_message_block(response_part)

  assert result["content"] == ""


def test_part_to_message_block_string_content_passes_through():
  """A scalar string `content` value must not be iterated char-by-char."""
  response_part = types.Part.from_function_response(
      name="some_tool",
      response={"content": "Hello"},
  )
  response_part.function_response.id = "test_id_str_content"

  result = part_to_message_block(response_part)

  assert result["content"] == "Hello"


def test_part_to_message_block_load_skill_resource_response():
  """LoadSkillResourceTool returns {content: <file text>} as a string."""
  file_text = "Line one\nLine two\nLine three"
  response_part = types.Part.from_function_response(
      name="load_skill_resource",
      response={
          "skill_name": "my-skill",
          "file_path": "references/doc.md",
          "content": file_text,
      },
  )
  response_part.function_response.id = "test_id_load_skill"

  result = part_to_message_block(response_part)

  assert result["content"] == file_text


def test_part_to_message_block_empty_string_content_falls_through():
  """`{"content": ""}` falls through to the JSON-dump fallback, not a crash."""
  response_part = types.Part.from_function_response(
      name="some_tool",
      response={"content": ""},
  )
  response_part.function_response.id = "test_id_empty_content_only"

  result = part_to_message_block(response_part)

  assert json.loads(result["content"]) == {"content": ""}


def test_part_to_message_block_empty_content_with_metadata_keeps_metadata():
  """`content: ""` is falsy; sibling keys still reach the model via JSON dump."""
  response_part = types.Part.from_function_response(
      name="some_tool",
      response={"content": "", "extra": "keep me"},
  )
  response_part.function_response.id = "test_id_empty_content_with_meta"

  result = part_to_message_block(response_part)

  parsed = json.loads(result["content"])
  assert parsed["content"] == ""
  assert parsed["extra"] == "keep me"


# --- Tests for Bug #1: Streaming support ---


def _make_mock_stream_events(events):
  """Helper to create an async iterable from a list of events."""

  async def _stream():
    for event in events:
      yield event

  return _stream()


@pytest.mark.asyncio
async def test_streaming_text_yields_partial_and_final():
  """Streaming text should yield partial chunks then a final response."""
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")

  events = [
      MagicMock(
          type="message_start",
          message=MagicMock(
              model="claude-sonnet-4-20250514",
              usage=MagicMock(input_tokens=10, output_tokens=0),
          ),
      ),
      MagicMock(
          type="content_block_start",
          index=0,
          content_block=anthropic_types.TextBlock(text="", type="text"),
      ),
      MagicMock(
          type="content_block_delta",
          index=0,
          delta=anthropic_types.TextDelta(text="Hello ", type="text_delta"),
      ),
      MagicMock(
          type="content_block_delta",
          index=0,
          delta=anthropic_types.TextDelta(text="world!", type="text_delta"),
      ),
      MagicMock(type="content_block_stop", index=0),
      MagicMock(
          type="message_delta",
          delta=MagicMock(stop_reason="end_turn"),
          usage=MagicMock(output_tokens=5),
      ),
      MagicMock(type="message_stop"),
  ]

  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(
      return_value=_make_mock_stream_events(events)
  )

  llm_request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="Hi")])],
      config=types.GenerateContentConfig(
          system_instruction="You are helpful",
      ),
  )

  with mock.patch.object(llm, "_anthropic_client", mock_client):
    responses = [
        r async for r in llm.generate_content_async(llm_request, stream=True)
    ]

  # 2 partial text chunks + 1 final aggregated
  assert len(responses) == 3
  assert responses[0].partial is True
  assert responses[0].content.parts[0].text == "Hello "
  assert responses[1].partial is True
  assert responses[1].content.parts[0].text == "world!"
  assert responses[2].partial is False
  assert responses[2].content.parts[0].text == "Hello world!"
  assert responses[2].usage_metadata.prompt_token_count == 10
  assert responses[2].usage_metadata.candidates_token_count == 5
  assert responses[2].finish_reason == "STOP"


@pytest.mark.parametrize(
    (
        "delta_cache_read",
        "delta_cache_creation",
        "expected_prompt",
        "expected_cached",
        "expected_creation",
    ),
    [
        pytest.param(30, 10, 160, 30, 10, id="delta_has_cache_counts"),
        pytest.param(None, None, 150, 25, 5, id="delta_omits_cache_counts"),
    ],
)
@pytest.mark.asyncio
async def test_streaming_takes_input_and_cache_counts_from_message_delta(
    delta_cache_read,
    delta_cache_creation,
    expected_prompt,
    expected_cached,
    expected_creation,
):
  """Streamed usage takes each count from message_delta, else message_start."""
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")

  events = [
      MagicMock(
          type="message_start",
          message=MagicMock(
              model="claude-sonnet-4-20250514",
              usage=anthropic_types.Usage(
                  input_tokens=3,
                  output_tokens=1,
                  cache_read_input_tokens=25,
                  cache_creation_input_tokens=5,
              ),
          ),
      ),
      MagicMock(
          type="content_block_start",
          index=0,
          content_block=anthropic_types.TextBlock(text="", type="text"),
      ),
      MagicMock(
          type="content_block_delta",
          index=0,
          delta=anthropic_types.TextDelta(text="Hi", type="text_delta"),
      ),
      MagicMock(type="content_block_stop", index=0),
      MagicMock(
          type="message_delta",
          delta=MagicMock(stop_reason="end_turn"),
          usage=anthropic_types.MessageDeltaUsage(
              output_tokens=7,
              input_tokens=120,
              cache_read_input_tokens=delta_cache_read,
              cache_creation_input_tokens=delta_cache_creation,
          ),
      ),
      MagicMock(type="message_stop"),
  ]

  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(
      return_value=_make_mock_stream_events(events)
  )

  llm_request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="Hi")])],
      config=types.GenerateContentConfig(system_instruction="You are helpful"),
  )

  with mock.patch.object(llm, "_anthropic_client", mock_client):
    responses = [
        r async for r in llm.generate_content_async(llm_request, stream=True)
    ]

  usage = responses[-1].usage_metadata
  assert usage.prompt_token_count == expected_prompt
  assert usage.cached_content_token_count == expected_cached
  assert usage.candidates_token_count == 7
  assert usage.total_token_count == expected_prompt + 7
  assert usage.cache_creation_input_tokens == expected_creation


@pytest.mark.asyncio
async def test_streaming_tool_use_yields_function_call():
  """Streaming tool_use should accumulate args and yield in final."""
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")

  events = [
      MagicMock(
          type="message_start",
          message=MagicMock(
              model="claude-sonnet-4-20250514",
              usage=MagicMock(input_tokens=20, output_tokens=0),
          ),
      ),
      MagicMock(
          type="content_block_start",
          index=0,
          content_block=anthropic_types.TextBlock(text="", type="text"),
      ),
      MagicMock(
          type="content_block_delta",
          index=0,
          delta=anthropic_types.TextDelta(text="Checking.", type="text_delta"),
      ),
      MagicMock(type="content_block_stop", index=0),
      MagicMock(
          type="content_block_start",
          index=1,
          content_block=anthropic_types.ToolUseBlock(
              id="toolu_abc",
              name="get_weather",
              input={},
              type="tool_use",
          ),
      ),
      MagicMock(
          type="content_block_delta",
          index=1,
          delta=anthropic_types.InputJSONDelta(
              partial_json='{"city": "Paris"}',
              type="input_json_delta",
          ),
      ),
      MagicMock(type="content_block_stop", index=1),
      MagicMock(
          type="message_delta",
          delta=MagicMock(stop_reason="tool_use"),
          usage=MagicMock(output_tokens=12),
      ),
      MagicMock(type="message_stop"),
  ]

  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(
      return_value=_make_mock_stream_events(events)
  )

  llm_request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[
          Content(
              role="user",
              parts=[Part.from_text(text="Weather?")],
          )
      ],
      config=types.GenerateContentConfig(
          system_instruction="You are helpful",
      ),
  )

  with mock.patch.object(llm, "_anthropic_client", mock_client):
    responses = [
        r async for r in llm.generate_content_async(llm_request, stream=True)
    ]

  # 1 text partial + 1 final
  assert len(responses) == 4

  # responses[0]: text partial
  assert responses[0].partial is True
  assert responses[0].content.parts[0].text == "Checking."

  # responses[1]: tool use block start
  assert responses[1].partial is True
  assert responses[1].content.parts[0].function_call.id == "toolu_abc"
  assert responses[1].content.parts[0].function_call.name == "get_weather"
  assert responses[1].content.parts[0].function_call.will_continue is True

  # responses[2]: input JSON delta
  assert responses[2].partial is True
  assert responses[2].content.parts[0].function_call.id == "toolu_abc"
  assert (
      responses[2].content.parts[0].function_call.partial_args[0].json_path
      == "$.city"
  )
  assert (
      responses[2].content.parts[0].function_call.partial_args[0].string_value
      == "Paris"
  )
  assert responses[2].content.parts[0].function_call.will_continue is True

  # responses[3]: final
  final = responses[3]
  assert final.partial is False
  assert len(final.content.parts) == 2
  assert final.content.parts[0].text == "Checking."
  assert final.content.parts[1].function_call.name == "get_weather"
  assert final.content.parts[1].function_call.args == {"city": "Paris"}
  assert final.content.parts[1].function_call.id == "toolu_abc"


@pytest.mark.asyncio
async def test_streaming_passes_stream_true_to_create():
  """When stream=True, messages.create should be called with stream=True."""
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")

  events = [
      MagicMock(
          type="message_start",
          message=MagicMock(
              model="claude-sonnet-4-20250514",
              usage=MagicMock(input_tokens=5, output_tokens=0),
          ),
      ),
      MagicMock(
          type="content_block_start",
          index=0,
          content_block=anthropic_types.TextBlock(text="", type="text"),
      ),
      MagicMock(
          type="content_block_delta",
          index=0,
          delta=anthropic_types.TextDelta(text="Hi", type="text_delta"),
      ),
      MagicMock(type="content_block_stop", index=0),
      MagicMock(
          type="message_delta",
          delta=MagicMock(stop_reason="end_turn"),
          usage=MagicMock(output_tokens=1),
      ),
      MagicMock(type="message_stop"),
  ]

  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(
      return_value=_make_mock_stream_events(events)
  )

  llm_request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="Hi")])],
      config=types.GenerateContentConfig(
          system_instruction="Test",
      ),
  )

  with mock.patch.object(llm, "_anthropic_client", mock_client):
    _ = [r async for r in llm.generate_content_async(llm_request, stream=True)]

  mock_client.messages.create.assert_called_once()
  _, kwargs = mock_client.messages.create.call_args
  assert kwargs["stream"] is True


@pytest.mark.asyncio
async def test_non_streaming_does_not_pass_stream_param():
  """When stream=False, messages.create should NOT get stream param."""
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")

  mock_message = anthropic_types.Message(
      id="msg_test",
      content=[
          anthropic_types.TextBlock(text="Hello!", type="text", citations=None)
      ],
      model="claude-sonnet-4-20250514",
      role="assistant",
      stop_reason="end_turn",
      stop_sequence=None,
      type="message",
      usage=anthropic_types.Usage(
          input_tokens=5,
          output_tokens=2,
          cache_creation_input_tokens=0,
          cache_read_input_tokens=0,
          server_tool_use=None,
          service_tier=None,
      ),
  )

  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(return_value=mock_message)

  llm_request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="Hi")])],
      config=types.GenerateContentConfig(
          system_instruction="Test",
      ),
  )

  with mock.patch.object(llm, "_anthropic_client", mock_client):
    responses = [
        r async for r in llm.generate_content_async(llm_request, stream=False)
    ]

  assert len(responses) == 1
  mock_client.messages.create.assert_called_once()
  _, kwargs = mock_client.messages.create.call_args
  assert "stream" not in kwargs


def test_part_to_message_block_function_call_preserves_valid_id():
  """Valid Anthropic ids must round-trip byte-for-byte."""
  part = types.Part.from_function_call(name="test_tool", args={"k": "v"})
  part.function_call.id = "toolu_01abc"

  result = part_to_message_block(part)

  assert result["id"] == "toolu_01abc"


def test_part_to_message_block_function_response_preserves_valid_id():
  """function_response ids must round-trip byte-for-byte to tool_use_id."""
  part = types.Part.from_function_response(
      name="test_tool", response={"result": "ok"}
  )
  part.function_response.id = "toolu_01abc"

  result = part_to_message_block(part)

  assert result["tool_use_id"] == "toolu_01abc"


def test_part_to_message_block_preserves_adk_fallback_id():
  """ADK-generated ``adk-<uuid>`` ids match Anthropic's regex and round-trip.

  This is the path exercised by the contents.py fix: when Vertex Claude
  returns id=None, ``populate_client_function_call_id`` writes ``adk-<uuid>``,
  and contents.py preserves it through replay. ``part_to_message_block`` must
  pass it through to Anthropic unchanged so call/response stay paired.
  """
  call_part = types.Part.from_function_call(name="t", args={"a": 1})
  call_part.function_call.id = "adk-12345678-1234-1234-1234-123456789012"
  response_part = types.Part.from_function_response(
      name="t", response={"result": "ok"}
  )
  response_part.function_response.id = (
      "adk-12345678-1234-1234-1234-123456789012"
  )

  call_result = part_to_message_block(call_part)
  response_result = part_to_message_block(response_part)

  assert call_result["id"] == "adk-12345678-1234-1234-1234-123456789012"
  assert (
      response_result["tool_use_id"]
      == "adk-12345678-1234-1234-1234-123456789012"
  )
  # The pair must remain matched after conversion.
  assert call_result["id"] == response_result["tool_use_id"]


# --- Tests for extended thinking support ---


def test_build_anthropic_thinking_param_with_config():
  """When thinking_config has a positive budget, return ThinkingConfigEnabledParam."""
  from google.adk.models.anthropic_llm import _build_anthropic_thinking_param

  config = types.GenerateContentConfig(
      thinking_config=types.ThinkingConfig(thinking_budget=5000),
  )
  result = _build_anthropic_thinking_param(config)
  assert result == anthropic_types.ThinkingConfigEnabledParam(
      type="enabled", budget_tokens=5000
  )


def test_build_anthropic_thinking_param_zero_budget_disabled():
  """thinking_budget=0 maps to ThinkingConfigDisabledParam (genai DISABLED)."""
  from google.adk.models.anthropic_llm import _build_anthropic_thinking_param

  config = types.GenerateContentConfig(
      thinking_config=types.ThinkingConfig(thinking_budget=0),
  )
  result = _build_anthropic_thinking_param(config)
  assert result == anthropic_types.ThinkingConfigDisabledParam(type="disabled")


def test_build_anthropic_thinking_param_none_budget_raises():
  """thinking_budget=None must be set explicitly; raises ValueError."""
  from google.adk.models.anthropic_llm import _build_anthropic_thinking_param

  config = types.GenerateContentConfig(
      thinking_config=types.ThinkingConfig(),
  )
  with pytest.raises(
      ValueError, match="thinking_budget must be set explicitly"
  ):
    _build_anthropic_thinking_param(config)


def test_build_anthropic_thinking_param_automatic_budget_uses_adaptive():
  """thinking_budget=-1 (genai AUTOMATIC) maps to Anthropic adaptive thinking.

  Required for Claude Opus 4.7 (which rejects ``"enabled"`` with a 400 error)
  and recommended for Opus 4.6 / Sonnet 4.6 where ``"enabled"`` is deprecated.
  """
  from google.adk.models.anthropic_llm import _build_anthropic_thinking_param

  config = types.GenerateContentConfig(
      thinking_config=types.ThinkingConfig(thinking_budget=-1),
  )
  result = _build_anthropic_thinking_param(config)
  assert result == anthropic_types.ThinkingConfigAdaptiveParam(
      type="adaptive", display="summarized"
  )


def test_build_anthropic_thinking_param_other_negative_uses_adaptive():
  """Any negative thinking_budget (not just -1) maps to adaptive thinking."""
  from google.adk.models.anthropic_llm import _build_anthropic_thinking_param

  config = types.GenerateContentConfig(
      thinking_config=types.ThinkingConfig(thinking_budget=-5),
  )
  result = _build_anthropic_thinking_param(config)
  assert result == anthropic_types.ThinkingConfigAdaptiveParam(
      type="adaptive", display="summarized"
  )


def test_build_anthropic_thinking_param_manual_budget_omits_display():
  """``display`` belongs to adaptive thinking only, not to a manual budget."""
  from google.adk.models.anthropic_llm import _build_anthropic_thinking_param

  config = types.GenerateContentConfig(
      thinking_config=types.ThinkingConfig(thinking_budget=2048),
  )
  result = _build_anthropic_thinking_param(config)
  assert "display" not in result


def test_build_anthropic_thinking_param_no_config():
  """Returns NOT_GIVEN when no thinking config is set."""
  from anthropic import NOT_GIVEN
  from google.adk.models.anthropic_llm import _build_anthropic_thinking_param

  result_none = _build_anthropic_thinking_param(None)
  assert result_none is NOT_GIVEN

  config_no_thinking = types.GenerateContentConfig(
      system_instruction="test",
  )
  result_no_thinking = _build_anthropic_thinking_param(config_no_thinking)
  assert result_no_thinking is NOT_GIVEN


def test_content_block_to_part_thinking_block():
  """ThinkingBlock should produce Part with thought=True and signature."""
  from google.adk.models.anthropic_llm import content_block_to_part

  block = anthropic_types.ThinkingBlock(
      thinking="Let me reason about this.",
      signature="sig_abc123",
      type="thinking",
  )
  part = content_block_to_part(block)

  assert part is not None
  assert part.text == "Let me reason about this."
  assert part.thought is True
  assert part.thought_signature == b"sig_abc123"


def test_content_block_to_part_redacted_thinking():
  """RedactedThinkingBlock should preserve the encrypted blob for round-trip."""
  from google.adk.models.anthropic_llm import content_block_to_part

  block = anthropic_types.RedactedThinkingBlock(
      data="redacted_data",
      type="redacted_thinking",
  )
  part = content_block_to_part(block)

  assert part.thought is True
  assert part.text is None
  assert part.thought_signature == b"redacted_data"


def test_content_to_message_param_drops_content_free_signature():
  """A signature with no content of its own used to wedge the session.

  It matched no branch in `_part_to_message_block`, so the turn raised
  NotImplementedError. The part stays in session history, so every later turn
  raised again and the session was dead for good. It came from another model,
  carries nothing, and Claude cannot verify it, so it is dropped.
  """
  from google.adk.models.anthropic_llm import content_to_message_param

  content = types.Content(
      role="model",
      parts=[
          types.Part(text="", thought_signature=b"\x01\x8f=k_\xae@L"),  # binary
          types.Part(thought_signature=b"AY89a18D"),  # and one that is text
          types.Part(text="hello"),
      ],
  )

  message = content_to_message_param(content)

  assert [block["type"] for block in message["content"]] == ["text"]


@pytest.mark.asyncio
async def test_turn_of_only_dropped_parts_is_not_sent_as_empty_message():
  """A turn that is nothing but a foreign signature must not become `content: []`.

  Dropping the part is right -- there is nothing Claude can be given -- but
  emitting the message anyway trades NotImplementedError for a 400 that
  repeats on every later turn, which is the same permanent wedge.
  """
  request = _cache_test_request(
      contents=[
          Content(role="user", parts=[Part.from_text(text="Question")]),
          Content(
              role="model",
              parts=[types.Part(thought_signature=b"\x01\x8f=k_")],
          ),
      ]
  )

  kwargs = await _sent_anthropic_kwargs(request)

  assert all(m["content"] for m in kwargs["messages"])
  assert [m["role"] for m in kwargs["messages"]] == ["user"]


def test_content_to_message_param_keeps_signature_on_real_content():
  """A signature riding along with content must not take the part with it."""
  from google.adk.models.anthropic_llm import content_to_message_param

  content = types.Content(
      role="model",
      parts=[
          types.Part(
              function_call=types.FunctionCall(id="c1", name="do_it", args={}),
              thought_signature=b"\x01\x8f=k_",
          ),
          types.Part(text="hi", thought=True, thought_signature=b"sig"),
          # Claude's own redacted thinking: no content, but the flag is intact,
          # so it must be sent back rather than dropped.
          types.Part(thought=True, thought_signature=b"opaque"),
          # An annotation is not content, so this one still goes.
          types.Part(thought_signature=b"gone", part_metadata={"a": 1}),
      ],
  )

  message = content_to_message_param(content)

  assert [block["type"] for block in message["content"]] == [
      "tool_use",
      "thinking",
      "redacted_thinking",
  ]


def test_message_to_generate_content_response_with_thinking():
  """Message with ThinkingBlock + TextBlock yields both parts."""
  from google.adk.models.anthropic_llm import message_to_generate_content_response

  message = anthropic_types.Message(
      id="msg_test_thinking",
      content=[
          anthropic_types.ThinkingBlock(
              thinking="I need to think about this.",
              signature="sig_xyz",
              type="thinking",
          ),
          anthropic_types.RedactedThinkingBlock(
              data="hidden",
              type="redacted_thinking",
          ),
          anthropic_types.TextBlock(
              text="Here is my answer.",
              type="text",
              citations=None,
          ),
      ],
      model="claude-sonnet-4-20250514",
      role="assistant",
      stop_reason="end_turn",
      stop_sequence=None,
      type="message",
      usage=anthropic_types.Usage(
          input_tokens=10,
          output_tokens=20,
          cache_creation_input_tokens=0,
          cache_read_input_tokens=0,
          server_tool_use=None,
          service_tier=None,
      ),
  )

  response = message_to_generate_content_response(message)

  assert len(response.content.parts) == 3

  thinking_part = response.content.parts[0]
  assert thinking_part.text == "I need to think about this."
  assert thinking_part.thought is True
  assert thinking_part.thought_signature == b"sig_xyz"

  redacted_part = response.content.parts[1]
  assert redacted_part.thought is True
  assert redacted_part.text is None
  assert redacted_part.thought_signature == b"hidden"

  text_part = response.content.parts[2]
  assert text_part.text == "Here is my answer."
  assert text_part.thought is not True


def test_message_to_generate_content_response_reports_cache_read_tokens():
  """cache_read_input_tokens maps to usage_metadata.cached_content_token_count."""
  from google.adk.models.anthropic_llm import message_to_generate_content_response

  message = anthropic_types.Message(
      id="msg_cache_read",
      content=[
          anthropic_types.TextBlock(text="hi", type="text", citations=None)
      ],
      model="claude-sonnet-4-20250514",
      role="assistant",
      stop_reason="end_turn",
      stop_sequence=None,
      type="message",
      usage=anthropic_types.Usage(
          input_tokens=100,
          output_tokens=20,
          cache_creation_input_tokens=0,
          cache_read_input_tokens=75,
          server_tool_use=None,
          service_tier=None,
      ),
  )

  response = message_to_generate_content_response(message)

  assert response.usage_metadata.cached_content_token_count == 75


def test_message_to_generate_content_response_sets_model_version():
  """LlmResponse.model_version reflects the resolved snapshot Anthropic served.

  The requested model can be an alias (e.g. "claude-sonnet-4-5"); the
  response's `model` field is the concrete snapshot that actually served it,
  and that is what should end up in model_version.
  """
  message = anthropic_types.Message(
      id="msg_model_version",
      content=[
          anthropic_types.TextBlock(text="hi", type="text", citations=None)
      ],
      model="claude-sonnet-4-20250514",
      role="assistant",
      stop_reason="end_turn",
      stop_sequence=None,
      type="message",
      usage=anthropic_types.Usage(
          input_tokens=100,
          output_tokens=20,
          cache_creation_input_tokens=0,
          cache_read_input_tokens=0,
          server_tool_use=None,
          service_tier=None,
      ),
  )

  response = message_to_generate_content_response(message)

  assert response.model_version == "claude-sonnet-4-20250514"


def test_message_to_generate_content_response_no_cache_read_tokens():
  """Absent cache_read_input_tokens yields cached_content_token_count=None."""
  from google.adk.models.anthropic_llm import message_to_generate_content_response

  message = anthropic_types.Message(
      id="msg_no_cache",
      content=[
          anthropic_types.TextBlock(text="hi", type="text", citations=None)
      ],
      model="claude-sonnet-4-20250514",
      role="assistant",
      stop_reason="end_turn",
      stop_sequence=None,
      type="message",
      usage=anthropic_types.Usage(
          input_tokens=100,
          output_tokens=20,
          cache_creation_input_tokens=0,
          cache_read_input_tokens=None,
          server_tool_use=None,
          service_tier=None,
      ),
  )

  response = message_to_generate_content_response(message)

  assert response.usage_metadata.cached_content_token_count is None


def _message_with_usage(
    usage: anthropic_types.Usage,
) -> anthropic_types.Message:
  """Builds a minimal text-only Message carrying the given usage."""
  return anthropic_types.Message(
      id="msg_usage",
      content=[
          anthropic_types.TextBlock(text="hi", type="text", citations=None)
      ],
      model="claude-sonnet-4-20250514",
      role="assistant",
      stop_reason="end_turn",
      stop_sequence=None,
      type="message",
      usage=usage,
  )


@pytest.mark.parametrize(
    "output_tokens, thinking_tokens, expected_candidates, expected_thoughts",
    [
        (100, 60, 40, 60),
        (20, 0, 20, 0),
        (20, None, 20, None),
        # Defensive: the two counters should never disagree, but a thinking
        # count above the inclusive total must not make candidates negative.
        (20, 50, 0, 20),
    ],
)
def test_message_to_generate_content_response_splits_thinking_tokens(
    output_tokens, thinking_tokens, expected_candidates, expected_thoughts
):
  """Thinking tokens move out of the candidate count into the thoughts count."""
  details = (
      None
      if thinking_tokens is None
      else anthropic_types.OutputTokensDetails(thinking_tokens=thinking_tokens)
  )
  message = _message_with_usage(
      anthropic_types.Usage(
          input_tokens=10,
          output_tokens=output_tokens,
          output_tokens_details=details,
      )
  )

  response = message_to_generate_content_response(message)

  assert response.usage_metadata.candidates_token_count == expected_candidates
  assert response.usage_metadata.thoughts_token_count == expected_thoughts


def test_message_to_generate_content_response_thinking_tokens_not_double_counted():
  """Candidate and thought counts stay disjoint, so the summed total holds."""
  from google.adk.telemetry._token_usage import TokenUsage

  message = _message_with_usage(
      anthropic_types.Usage(
          input_tokens=10,
          output_tokens=100,
          output_tokens_details=anthropic_types.OutputTokensDetails(
              thinking_tokens=60
          ),
      )
  )

  usage_metadata = message_to_generate_content_response(message).usage_metadata

  # Anthropic bills 10 in and 100 out, 60 of which are thinking; neither the
  # total nor the downstream output aggregation may count those 60 twice.
  assert usage_metadata.thoughts_token_count == 60
  assert usage_metadata.total_token_count == 110
  assert TokenUsage.from_usage_metadata(usage_metadata).output_tokens == 100
  assert TokenUsage.from_usage_metadata(usage_metadata).input_tokens == 10


def test_message_to_generate_content_response_prompt_count_includes_cache_tokens():
  """Cache-read and cache-creation tokens are part of the prompt count."""
  message = _message_with_usage(
      anthropic_types.Usage(
          input_tokens=10,
          output_tokens=20,
          cache_read_input_tokens=75,
          cache_creation_input_tokens=15,
      )
  )

  usage_metadata = message_to_generate_content_response(message).usage_metadata

  assert usage_metadata.prompt_token_count == 100
  assert usage_metadata.cached_content_token_count == 75
  assert usage_metadata.total_token_count == 120


@pytest.mark.parametrize(
    "stop_reason, expected_finish_reason",
    [
        ("end_turn", "STOP"),
        ("stop_sequence", "STOP"),
        ("tool_use", "STOP"),
        ("max_tokens", "MAX_TOKENS"),
        (None, None),
    ],
)
def test_message_to_generate_content_response_maps_finish_reason(
    stop_reason, expected_finish_reason
):
  """Anthropic stop_reason maps to the genai finish_reason on the response."""
  message = anthropic_types.Message(
      id="msg_finish_reason",
      content=[
          anthropic_types.TextBlock(text="hi", type="text", citations=None)
      ],
      model="claude-sonnet-4-20250514",
      role="assistant",
      stop_reason=stop_reason,
      stop_sequence=None,
      type="message",
      usage=anthropic_types.Usage(
          input_tokens=5,
          output_tokens=2,
          cache_creation_input_tokens=0,
          cache_read_input_tokens=0,
          server_tool_use=None,
          service_tier=None,
      ),
  )

  response = message_to_generate_content_response(message)

  assert response.finish_reason == expected_finish_reason


@pytest.mark.parametrize(
    "stop_reason", ["max_tokens", "model_context_window_exceeded"]
)
def test_message_to_generate_content_response_reports_truncated_tool_use(
    stop_reason,
):
  """A truncated tool_use is reported, not returned as a call."""
  message = anthropic_types.Message(
      id="msg_truncated",
      content=[
          anthropic_types.TextBlock(
              text="Writing the file.", type="text", citations=None
          ),
          anthropic_types.ToolUseBlock(
              id="toolu_1",
              name="write_file",
              input={"path": "app.py", "content": "def main():\n    retu"},
              type="tool_use",
          ),
      ],
      model="claude-sonnet-4-20250514",
      role="assistant",
      stop_reason="max_tokens",
      stop_sequence=None,
      type="message",
      usage=anthropic_types.Usage(
          input_tokens=5,
          output_tokens=2,
          cache_creation_input_tokens=7,
          cache_read_input_tokens=0,
          server_tool_use=None,
          service_tier=None,
      ),
  )
  # The SDK's StopReason literal lacks "model_context_window_exceeded",
  # so it is assigned after construction, as an unvalidated API response.
  message.stop_reason = stop_reason

  response = message_to_generate_content_response(message)

  assert response.content is None
  assert response.error_code == types.FinishReason.MAX_TOKENS
  assert response.finish_reason == types.FinishReason.MAX_TOKENS
  assert "max_output_tokens" in response.error_message
  assert response.cache_creation_token_count == 7


def test_message_to_generate_content_response_reports_cache_creation_tokens():
  """cache_creation_input_tokens maps to usage_metadata.cache_creation_input_tokens."""
  from google.adk.models.anthropic_llm import message_to_generate_content_response

  message = anthropic_types.Message(
      id="msg_cache_creation",
      content=[
          anthropic_types.TextBlock(text="hi", type="text", citations=None)
      ],
      model="claude-sonnet-4-20250514",
      role="assistant",
      stop_reason="end_turn",
      stop_sequence=None,
      type="message",
      usage=anthropic_types.Usage(
          input_tokens=100,
          output_tokens=20,
          cache_creation_input_tokens=50,
          cache_read_input_tokens=0,
          server_tool_use=None,
          service_tier=None,
      ),
  )

  response = message_to_generate_content_response(message)

  assert response.usage_metadata.cache_creation_input_tokens == 50
  # Serializable mirror: the usage_metadata attribute above is dropped by
  # model_dump (google.genai forbids extra fields), so the count is also
  # exposed on LlmResponse.cache_creation_token_count for event consumers.
  assert response.cache_creation_token_count == 50
  assert (
      response.model_dump(by_alias=True, exclude_none=True)[
          "cacheCreationTokenCount"
      ]
      == 50
  )
  dumped = response.model_dump()
  assert "usage_metadata" in dumped
  assert "cache_creation_input_tokens" not in dumped["usage_metadata"]


def test_message_to_generate_content_response_no_cache_creation_tokens():
  """Absent cache_creation_input_tokens yields cache_creation_input_tokens=None."""
  from google.adk.models.anthropic_llm import message_to_generate_content_response

  message = anthropic_types.Message(
      id="msg_no_cache_creation",
      content=[
          anthropic_types.TextBlock(text="hi", type="text", citations=None)
      ],
      model="claude-sonnet-4-20250514",
      role="assistant",
      stop_reason="end_turn",
      stop_sequence=None,
      type="message",
      usage=anthropic_types.Usage(
          input_tokens=100,
          output_tokens=20,
          cache_creation_input_tokens=None,
          cache_read_input_tokens=0,
          server_tool_use=None,
          service_tier=None,
      ),
  )

  response = message_to_generate_content_response(message)

  assert not hasattr(response.usage_metadata, "cache_creation_input_tokens")
  assert response.cache_creation_token_count is None


@pytest.mark.asyncio
async def test_streaming_reports_cache_creation_tokens():
  """Anthropic streaming extracts and attaches cache_creation_input_tokens."""
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")

  events = [
      MagicMock(
          type="message_start",
          message=MagicMock(
              model="claude-sonnet-4-20250514",
              usage=MagicMock(
                  input_tokens=100,
                  output_tokens=0,
                  cache_creation_input_tokens=50,
                  cache_read_input_tokens=0,
              ),
          ),
      ),
      MagicMock(
          type="content_block_start",
          index=0,
          content_block=anthropic_types.TextBlock(text="", type="text"),
      ),
      MagicMock(
          type="content_block_delta",
          index=0,
          delta=anthropic_types.TextDelta(text="Hi", type="text_delta"),
      ),
      MagicMock(type="content_block_stop", index=0),
      MagicMock(
          type="message_delta",
          delta=MagicMock(stop_reason="end_turn"),
          usage=MagicMock(output_tokens=20),
      ),
      MagicMock(type="message_stop"),
  ]

  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(
      return_value=_make_mock_stream_events(events)
  )

  llm_request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="Hi")])],
  )

  with mock.patch.object(llm, "_anthropic_client", mock_client):
    responses = [
        r async for r in llm.generate_content_async(llm_request, stream=True)
    ]

  assert len(responses) == 2
  final_response = responses[-1]
  assert final_response.usage_metadata.cache_creation_input_tokens == 50
  assert final_response.cache_creation_token_count == 50
  dumped = final_response.model_dump()
  assert "usage_metadata" in dumped
  assert "cache_creation_input_tokens" not in dumped["usage_metadata"]


async def test_streaming_sets_model_version():
  """model_version is set on every streamed response, partials included.

  message_start carries the resolved snapshot before any content arrives, so
  every LlmResponse yielded afterwards -- partial deltas and the final
  aggregated response alike -- should carry it, matching the parity
  lite_llm.py already has for its own partial yields.
  """
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")

  events = [
      MagicMock(
          type="message_start",
          message=MagicMock(
              model="claude-sonnet-4-20250514",
              usage=MagicMock(
                  input_tokens=100,
                  output_tokens=0,
                  cache_creation_input_tokens=0,
                  cache_read_input_tokens=0,
              ),
          ),
      ),
      MagicMock(
          type="content_block_start",
          index=0,
          content_block=anthropic_types.TextBlock(text="", type="text"),
      ),
      MagicMock(
          type="content_block_delta",
          index=0,
          delta=anthropic_types.TextDelta(text="Hi", type="text_delta"),
      ),
      MagicMock(type="content_block_stop", index=0),
      MagicMock(
          type="message_delta",
          delta=MagicMock(stop_reason="end_turn"),
          usage=MagicMock(output_tokens=20),
      ),
      MagicMock(type="message_stop"),
  ]

  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(
      return_value=_make_mock_stream_events(events)
  )

  llm_request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="Hi")])],
  )

  with mock.patch.object(llm, "_anthropic_client", mock_client):
    responses = [
        r async for r in llm.generate_content_async(llm_request, stream=True)
    ]

  assert len(responses) == 2
  partial_response, final_response = responses
  assert partial_response.partial is True
  assert partial_response.model_version == "claude-sonnet-4-20250514"
  assert final_response.partial is False
  assert final_response.model_version == "claude-sonnet-4-20250514"


@pytest.mark.parametrize("thinking_text", ["My reasoning steps.", ""])
def test_part_to_message_block_thinking_roundtrip(thinking_text):
  """Part with thought=True and signature creates ThinkingBlockParam."""
  part = Part(
      text=thinking_text,
      thought=True,
      thought_signature=b"roundtrip_sig",
  )

  result = part_to_message_block(part)

  assert isinstance(result, dict)
  assert result["type"] == "thinking"
  assert result["thinking"] == thinking_text
  assert result["signature"] == "roundtrip_sig"


def test_part_to_message_block_redacted_thinking_roundtrip():
  """Part with thought=True, no text, signature -> RedactedThinkingBlockParam."""
  part = Part(thought=True, thought_signature=b"encrypted_blob")

  result = part_to_message_block(part)

  assert isinstance(result, dict)
  assert result["type"] == "redacted_thinking"
  assert result["data"] == "encrypted_blob"


@pytest.mark.asyncio
async def test_non_streaming_passes_thinking_param():
  """When thinking_config is set, messages.create gets thinking kwarg."""
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")

  mock_message = anthropic_types.Message(
      id="msg_think",
      content=[
          anthropic_types.TextBlock(text="Answer.", type="text", citations=None)
      ],
      model="claude-sonnet-4-20250514",
      role="assistant",
      stop_reason="end_turn",
      stop_sequence=None,
      type="message",
      usage=anthropic_types.Usage(
          input_tokens=5,
          output_tokens=2,
          cache_creation_input_tokens=0,
          cache_read_input_tokens=0,
          server_tool_use=None,
          service_tier=None,
      ),
  )

  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(return_value=mock_message)

  request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="Think")])],
      config=types.GenerateContentConfig(
          system_instruction="Test",
          thinking_config=types.ThinkingConfig(thinking_budget=8000),
      ),
  )

  with mock.patch.object(llm, "_anthropic_client", mock_client):
    _ = [r async for r in llm.generate_content_async(request, stream=False)]

  mock_client.messages.create.assert_called_once()
  _, kwargs = mock_client.messages.create.call_args
  assert kwargs["thinking"] == anthropic_types.ThinkingConfigEnabledParam(
      type="enabled", budget_tokens=8000
  )


@pytest.mark.asyncio
async def test_non_streaming_no_thinking_param_without_config():
  """Without thinking_config, thinking kwarg should be NOT_GIVEN."""
  from anthropic import NOT_GIVEN

  llm = AnthropicLlm(model="claude-sonnet-4-20250514")

  mock_message = anthropic_types.Message(
      id="msg_no_think",
      content=[
          anthropic_types.TextBlock(text="Hello!", type="text", citations=None)
      ],
      model="claude-sonnet-4-20250514",
      role="assistant",
      stop_reason="end_turn",
      stop_sequence=None,
      type="message",
      usage=anthropic_types.Usage(
          input_tokens=5,
          output_tokens=2,
          cache_creation_input_tokens=0,
          cache_read_input_tokens=0,
          server_tool_use=None,
          service_tier=None,
      ),
  )

  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(return_value=mock_message)

  request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="Hi")])],
      config=types.GenerateContentConfig(
          system_instruction="Test",
      ),
  )

  with mock.patch.object(llm, "_anthropic_client", mock_client):
    _ = [r async for r in llm.generate_content_async(request, stream=False)]

  mock_client.messages.create.assert_called_once()
  _, kwargs = mock_client.messages.create.call_args
  assert kwargs["thinking"] is NOT_GIVEN


@pytest.mark.asyncio
async def test_streaming_thinking_yields_partial_and_final():
  """Streaming with thinking blocks yields partial thought then final."""
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")

  events = [
      MagicMock(
          type="message_start",
          message=MagicMock(
              model="claude-sonnet-4-20250514",
              usage=MagicMock(input_tokens=15, output_tokens=0),
          ),
      ),
      # Thinking block start
      MagicMock(
          type="content_block_start",
          index=0,
          content_block=anthropic_types.ThinkingBlock(
              thinking="", signature="", type="thinking"
          ),
      ),
      # Thinking deltas
      MagicMock(
          type="content_block_delta",
          index=0,
          delta=anthropic_types.ThinkingDelta(
              thinking="Step 1: ", type="thinking_delta"
          ),
      ),
      MagicMock(
          type="content_block_delta",
          index=0,
          delta=anthropic_types.ThinkingDelta(
              thinking="analyze.", type="thinking_delta"
          ),
      ),
      MagicMock(type="content_block_stop", index=0),
      # Text block start
      MagicMock(
          type="content_block_start",
          index=1,
          content_block=anthropic_types.TextBlock(text="", type="text"),
      ),
      MagicMock(
          type="content_block_delta",
          index=1,
          delta=anthropic_types.TextDelta(
              text="The answer is 42.", type="text_delta"
          ),
      ),
      MagicMock(type="content_block_stop", index=1),
      MagicMock(
          type="message_delta",
          delta=MagicMock(stop_reason="end_turn"),
          usage=MagicMock(output_tokens=10),
      ),
      MagicMock(type="message_stop"),
  ]

  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(
      return_value=_make_mock_stream_events(events)
  )

  request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="What?")])],
      config=types.GenerateContentConfig(
          system_instruction="Think carefully",
          thinking_config=types.ThinkingConfig(thinking_budget=5000),
      ),
  )

  with mock.patch.object(llm, "_anthropic_client", mock_client):
    responses = [
        r async for r in llm.generate_content_async(request, stream=True)
    ]

  # 2 thinking partials + 1 text partial + 1 final = 4 responses
  assert len(responses) == 4

  # First two partials are thinking chunks.
  assert responses[0].partial is True
  assert responses[0].content.parts[0].thought is True
  assert responses[0].content.parts[0].text == "Step 1: "

  assert responses[1].partial is True
  assert responses[1].content.parts[0].thought is True
  assert responses[1].content.parts[0].text == "analyze."

  # Third partial is text.
  assert responses[2].partial is True
  assert responses[2].content.parts[0].text == "The answer is 42."

  # Final aggregated response has both thinking and text parts.
  final = responses[3]
  assert final.partial is False
  assert len(final.content.parts) == 2

  thinking_part = final.content.parts[0]
  assert thinking_part.thought is True
  assert thinking_part.text == "Step 1: analyze."

  text_part = final.content.parts[1]
  assert text_part.text == "The answer is 42."

  assert final.usage_metadata.prompt_token_count == 15
  assert final.usage_metadata.candidates_token_count == 10


@pytest.mark.asyncio
async def test_streaming_reports_thinking_tokens_disjoint_from_candidates():
  """The final streamed usage splits thinking tokens out of the candidates."""
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")

  events = [
      MagicMock(
          type="message_start",
          message=MagicMock(
              model="claude-sonnet-4-20250514",
              usage=anthropic_types.Usage(
                  input_tokens=15,
                  output_tokens=0,
                  cache_read_input_tokens=5,
                  cache_creation_input_tokens=0,
              ),
          ),
      ),
      MagicMock(
          type="content_block_start",
          index=0,
          content_block=anthropic_types.ThinkingBlock(
              thinking="", signature="", type="thinking"
          ),
      ),
      MagicMock(
          type="content_block_delta",
          index=0,
          delta=anthropic_types.ThinkingDelta(
              thinking="ponder.", type="thinking_delta"
          ),
      ),
      MagicMock(type="content_block_stop", index=0),
      MagicMock(
          type="content_block_start",
          index=1,
          content_block=anthropic_types.TextBlock(text="", type="text"),
      ),
      MagicMock(
          type="content_block_delta",
          index=1,
          delta=anthropic_types.TextDelta(text="42.", type="text_delta"),
      ),
      MagicMock(type="content_block_stop", index=1),
      MagicMock(
          type="message_delta",
          delta=MagicMock(stop_reason="end_turn"),
          usage=anthropic_types.MessageDeltaUsage(
              output_tokens=100,
              output_tokens_details=anthropic_types.OutputTokensDetails(
                  thinking_tokens=60
              ),
          ),
      ),
      MagicMock(type="message_stop"),
  ]

  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(
      return_value=_make_mock_stream_events(events)
  )

  request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="What?")])],
      config=types.GenerateContentConfig(
          thinking_config=types.ThinkingConfig(thinking_budget=5000),
      ),
  )

  with mock.patch.object(llm, "_anthropic_client", mock_client):
    responses = [
        r async for r in llm.generate_content_async(request, stream=True)
    ]

  usage_metadata = responses[-1].usage_metadata
  assert usage_metadata.prompt_token_count == 20
  assert usage_metadata.cached_content_token_count == 5
  assert usage_metadata.thoughts_token_count == 60
  assert usage_metadata.candidates_token_count == 40
  assert usage_metadata.total_token_count == 120


@pytest.mark.asyncio
@pytest.mark.parametrize("thinking_deltas", [["Reason."], []])
async def test_streaming_thinking_captures_signature_delta(thinking_deltas):
  """A streamed signature_delta must land on the final thinking Part.

  Without this the aggregated thinking Part has no ``thought_signature`` and
  cannot round-trip back to Claude on the follow-up request after a tool call
  (extended thinking + tool use), which raises when re-serializing history.
  """
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")

  events = [
      MagicMock(
          type="message_start",
          message=MagicMock(
              model="claude-sonnet-4-20250514",
              usage=MagicMock(input_tokens=15, output_tokens=0),
          ),
      ),
      MagicMock(
          type="content_block_start",
          index=0,
          content_block=anthropic_types.ThinkingBlock(
              thinking="", signature="", type="thinking"
          ),
      ),
      *[
          MagicMock(
              type="content_block_delta",
              index=0,
              delta=anthropic_types.ThinkingDelta(
                  thinking=text, type="thinking_delta"
              ),
          )
          for text in thinking_deltas
      ],
      MagicMock(
          type="content_block_delta",
          index=0,
          delta=anthropic_types.SignatureDelta(
              signature="sig_stream_123", type="signature_delta"
          ),
      ),
      MagicMock(type="content_block_stop", index=0),
      MagicMock(
          type="message_delta",
          delta=MagicMock(stop_reason="end_turn"),
          usage=MagicMock(output_tokens=5),
      ),
      MagicMock(type="message_stop"),
  ]

  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(
      return_value=_make_mock_stream_events(events)
  )
  request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="What?")])],
      config=types.GenerateContentConfig(
          thinking_config=types.ThinkingConfig(thinking_budget=5000),
      ),
  )

  with mock.patch.object(llm, "_anthropic_client", mock_client):
    responses = [
        r async for r in llm.generate_content_async(request, stream=True)
    ]

  final = responses[-1]
  assert not final.partial
  thinking_part = final.content.parts[0]
  assert thinking_part.thought
  assert thinking_part.text == "".join(thinking_deltas)
  assert thinking_part.thought_signature == b"sig_stream_123"

  # Preserve the thinking block on the follow-up request, including when
  # the stream contains a signature without any thinking text deltas.
  block = part_to_message_block(thinking_part)
  assert block["type"] == "thinking"
  assert block["thinking"] == "".join(thinking_deltas)
  assert block["signature"] == "sig_stream_123"
  assert final.content is not None
  assert content_to_message_param(final.content) == {
      "role": "assistant",
      "content": [block],
  }


@pytest.mark.asyncio
async def test_streaming_passes_thinking_param():
  """When thinking_config is set and stream=True, thinking kwarg is passed."""
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")

  events = [
      MagicMock(
          type="message_start",
          message=MagicMock(
              model="claude-sonnet-4-20250514",
              usage=MagicMock(input_tokens=5, output_tokens=0),
          ),
      ),
      MagicMock(
          type="content_block_start",
          index=0,
          content_block=anthropic_types.TextBlock(text="", type="text"),
      ),
      MagicMock(
          type="content_block_delta",
          index=0,
          delta=anthropic_types.TextDelta(text="Ok", type="text_delta"),
      ),
      MagicMock(type="content_block_stop", index=0),
      MagicMock(
          type="message_delta",
          delta=MagicMock(stop_reason="end_turn"),
          usage=MagicMock(output_tokens=1),
      ),
      MagicMock(type="message_stop"),
  ]

  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(
      return_value=_make_mock_stream_events(events)
  )

  request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="Hi")])],
      config=types.GenerateContentConfig(
          system_instruction="Test",
          thinking_config=types.ThinkingConfig(thinking_budget=3000),
      ),
  )

  with mock.patch.object(llm, "_anthropic_client", mock_client):
    _ = [r async for r in llm.generate_content_async(request, stream=True)]

  mock_client.messages.create.assert_called_once()
  _, kwargs = mock_client.messages.create.call_args
  assert kwargs["thinking"] == anthropic_types.ThinkingConfigEnabledParam(
      type="enabled", budget_tokens=3000
  )
  assert kwargs["stream"] is True


@pytest.mark.asyncio
async def test_streaming_redacted_thinking_block_preserved_in_final():
  """Streaming RedactedThinkingBlock arrives at start and ends up in final."""
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")

  events = [
      MagicMock(
          type="message_start",
          message=MagicMock(
              model="claude-sonnet-4-20250514",
              usage=MagicMock(input_tokens=8, output_tokens=0),
          ),
      ),
      MagicMock(
          type="content_block_start",
          index=0,
          content_block=anthropic_types.RedactedThinkingBlock(
              data="encrypted_blob", type="redacted_thinking"
          ),
      ),
      MagicMock(type="content_block_stop", index=0),
      MagicMock(
          type="content_block_start",
          index=1,
          content_block=anthropic_types.TextBlock(text="", type="text"),
      ),
      MagicMock(
          type="content_block_delta",
          index=1,
          delta=anthropic_types.TextDelta(text="Done.", type="text_delta"),
      ),
      MagicMock(type="content_block_stop", index=1),
      MagicMock(
          type="message_delta",
          delta=MagicMock(stop_reason="end_turn"),
          usage=MagicMock(output_tokens=4),
      ),
      MagicMock(type="message_stop"),
  ]

  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(
      return_value=_make_mock_stream_events(events)
  )

  request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="Hi")])],
      config=types.GenerateContentConfig(
          system_instruction="Test",
          thinking_config=types.ThinkingConfig(thinking_budget=3000),
      ),
  )

  with mock.patch.object(llm, "_anthropic_client", mock_client):
    responses = [
        r async for r in llm.generate_content_async(request, stream=True)
    ]

  final = responses[-1]
  assert final.partial is False
  assert len(final.content.parts) == 2

  redacted_part = final.content.parts[0]
  assert redacted_part.thought is True
  assert redacted_part.text is None
  assert redacted_part.thought_signature == b"encrypted_blob"

  text_part = final.content.parts[1]
  assert text_part.text == "Done."


def test_part_to_message_block_function_call_none_id():
  """Function call with None ID should get a valid generated ID."""
  part = types.Part.from_function_call(name="test_tool", args={"key": "value"})
  part.function_call.id = None

  result = part_to_message_block(part)
  assert result["id"].startswith("toolu_")
  assert re.fullmatch(r"[a-zA-Z0-9_-]+", result["id"])


def test_part_to_message_block_function_call_empty_id():
  """Function call with empty string ID should get a valid generated ID."""
  part = types.Part.from_function_call(name="test_tool", args={"key": "value"})
  part.function_call.id = ""

  result = part_to_message_block(part)
  assert result["id"].startswith("toolu_")
  assert re.fullmatch(r"[a-zA-Z0-9_-]+", result["id"])


def test_part_to_message_block_function_call_invalid_chars_id():
  """Function call with invalid chars in ID should get a valid generated ID."""
  part = types.Part.from_function_call(name="test_tool", args={"key": "value"})
  part.function_call.id = "invalid id with spaces!"

  result = part_to_message_block(part)
  assert result["id"].startswith("toolu_")
  assert re.fullmatch(r"[a-zA-Z0-9_-]+", result["id"])


def test_part_to_message_block_function_response_none_id():
  """Function response with None ID should get a valid generated ID."""
  part = types.Part.from_function_response(
      name="test_tool", response={"result": "ok"}
  )
  part.function_response.id = None

  result = part_to_message_block(part)
  assert result["tool_use_id"].startswith("toolu_")
  assert re.fullmatch(r"[a-zA-Z0-9_-]+", result["tool_use_id"])


def test_part_to_message_block_function_response_empty_id():
  """Function response with empty ID should get a valid generated ID."""
  part = types.Part.from_function_response(
      name="test_tool", response={"result": "ok"}
  )
  part.function_response.id = ""

  result = part_to_message_block(part)
  assert result["tool_use_id"].startswith("toolu_")
  assert re.fullmatch(r"[a-zA-Z0-9_-]+", result["tool_use_id"])


def _make_tool_call_part(name: str, call_id: str | None) -> Part:
  part = types.Part.from_function_call(name=name, args={})
  part.function_call.id = call_id
  return part


def _make_tool_response_part(name: str, response_id: str | None) -> Part:
  part = types.Part.from_function_response(name=name, response={"result": "ok"})
  part.function_response.id = response_id
  return part


async def _capture_anthropic_messages(
    llm: AnthropicLlm,
    contents: list[Content],
    generate_content_response,
    generate_llm_response,
) -> list[dict]:
  llm_request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=contents,
      config=types.GenerateContentConfig(system_instruction="You are helpful"),
  )
  with mock.patch.object(llm, "_anthropic_client") as mock_client:
    with mock.patch.object(
        anthropic_llm,
        "message_to_generate_content_response",
        return_value=generate_llm_response,
    ):

      async def mock_coro():
        return generate_content_response

      mock_client.messages.create.return_value = mock_coro()
      _ = [
          r async for r in llm.generate_content_async(llm_request, stream=False)
      ]

  _, kwargs = mock_client.messages.create.call_args
  return kwargs["messages"]


@pytest.mark.parametrize(
    "case_id,call_ids,response_ids,expected_unique",
    [
        (
            "distinct_invalid_pair_uniquely",
            ["bad A!", "bad B!"],
            ["bad A!", "bad B!"],
            2,
        ),
        ("matching_empty_ids_pair", [""], [""], 1),
        ("multiple_empty_ids_pair_distinctly", ["", ""], ["", ""], 2),
        ("multiple_none_ids_pair_distinctly", [None, None], [None, None], 2),
        ("none_and_empty_collapse", [None], [""], 1),
        ("repeated_invalid_id_consistent", ["bad!"], ["bad!"], 1),
    ],
    ids=lambda v: v if isinstance(v, str) else None,
)
@pytest.mark.asyncio
async def test_generate_content_async_pairs_invalid_tool_ids(
    case_id,
    call_ids,
    response_ids,
    expected_unique,
    generate_content_response,
    generate_llm_response,
):
  """Anthropic requests have matching, properly-counted tool_use/tool_result IDs."""
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")
  contents = [
      Content(role="user", parts=[Part.from_text(text="Hi")]),
      Content(
          role="model",
          parts=[
              _make_tool_call_part(f"tool_{i}", cid)
              for i, cid in enumerate(call_ids)
          ],
      ),
      Content(
          role="user",
          parts=[
              _make_tool_response_part(f"tool_{i}", rid)
              for i, rid in enumerate(response_ids)
          ],
      ),
  ]

  messages = await _capture_anthropic_messages(
      llm, contents, generate_content_response, generate_llm_response
  )

  use_ids = [b["id"] for b in messages[1]["content"] if b["type"] == "tool_use"]
  result_ids = [
      b["tool_use_id"]
      for b in messages[2]["content"]
      if b["type"] == "tool_result"
  ]
  assert len(set(use_ids)) == expected_unique
  assert set(use_ids) == set(result_ids)


@pytest.mark.parametrize(
    "call_id",
    [
        pytest.param("call.hivemind:1", id="id-present-but-invalid"),
        pytest.param(None, id="id-absent"),
        pytest.param("", id="id-empty"),
    ],
)
def test_tool_use_id_sanitizer_pairs_id_less_result_with_call(
    call_id: str | None,
):
  """An ID-less result pairs with a call whose ID was absent or invalid."""
  sanitizer = _ToolUseIdSanitizer()

  assigned_call_id = sanitizer.sanitize(
      is_call=True, tool_id=call_id, tool_name="get_weather"
  )
  assigned_result_id = sanitizer.sanitize(
      is_call=False, tool_id="", tool_name="get_weather"
  )

  assert assigned_call_id == "toolu_fallback_0"
  assert re.fullmatch(r"[a-zA-Z0-9_-]+", assigned_call_id)
  assert assigned_result_id == assigned_call_id


def test_tool_use_id_sanitizer_pairs_multiple_invalid_id_calls_in_order():
  """Several invalid-ID calls pair with ID-less results in call order."""
  sanitizer = _ToolUseIdSanitizer()
  call_ids = [
      sanitizer.sanitize(is_call=True, tool_id="bad:1", tool_name="t"),
      sanitizer.sanitize(is_call=True, tool_id="bad:2", tool_name="t"),
  ]
  result_ids = [
      sanitizer.sanitize(is_call=False, tool_id="", tool_name="t"),
      sanitizer.sanitize(is_call=False, tool_id="", tool_name="t"),
  ]

  assert call_ids == ["toolu_fallback_0", "toolu_fallback_1"]
  assert result_ids == call_ids


def test_tool_use_id_sanitizer_does_not_let_a_stray_result_be_claimed():
  """A result with an unknown invalid id never becomes a pairing target.

  Only calls are pending: a result whose id was never seen gets a fallback of
  its own, so a later ID-less result cannot be paired with it.
  """
  sanitizer = _ToolUseIdSanitizer()
  stray_result_id = sanitizer.sanitize(
      is_call=False, tool_id="bad:9", tool_name="t"
  )
  call_id = sanitizer.sanitize(is_call=True, tool_id="bad:1", tool_name="t")
  id_less_result_id = sanitizer.sanitize(
      is_call=False, tool_id="", tool_name="t"
  )

  assert id_less_result_id == call_id
  assert id_less_result_id != stray_result_id


def test_tool_use_id_sanitizer_does_not_reclaim_an_answered_call():
  """A call answered through its own invalid ID is not claimed again."""
  sanitizer = _ToolUseIdSanitizer()
  invalid_call_id = sanitizer.sanitize(
      is_call=True, tool_id="bad:1", tool_name="t"
  )
  unanswered_call_id = sanitizer.sanitize(
      is_call=True, tool_id="bad:2", tool_name="t"
  )

  answered_id = sanitizer.sanitize(
      is_call=False, tool_id="bad:1", tool_name="t"
  )
  id_less_result_id = sanitizer.sanitize(
      is_call=False, tool_id="", tool_name="t"
  )

  assert answered_id == invalid_call_id
  assert id_less_result_id == unanswered_call_id
  assert id_less_result_id != invalid_call_id


def test_tool_use_id_sanitizer_id_less_result_skips_call_with_invalid_id():
  """An ID-less result leaves a call with an invalid ID to its own result."""
  sanitizer = _ToolUseIdSanitizer()
  invalid_call_id = sanitizer.sanitize(
      is_call=True, tool_id="bad:1", tool_name="t"
  )
  id_less_call_id = sanitizer.sanitize(
      is_call=True, tool_id=None, tool_name="t"
  )

  id_less_result_id = sanitizer.sanitize(
      is_call=False, tool_id="", tool_name="t"
  )
  answered_id = sanitizer.sanitize(
      is_call=False, tool_id="bad:1", tool_name="t"
  )

  assert id_less_result_id == id_less_call_id
  assert answered_id == invalid_call_id


@pytest.mark.parametrize(
    "call_ids, response_ids, expected_unique",
    [
        # An invalid-but-present call id and a result that lost its id.
        pytest.param(["call.hivemind:1"], [""], 1, id="invalid-then-id-less"),
        pytest.param(
            ["bad:1", "bad:2"],
            ["", ""],
            2,
            id="two-invalid-two-id-less",
        ),
        pytest.param(["bad:1", None], ["", ""], 2, id="invalid-and-absent"),
        pytest.param([None], [""], 1, id="absent-then-id-less-control"),
    ],
)
@pytest.mark.asyncio
async def test_generate_content_async_pairs_id_less_results_with_invalid_calls(
    call_ids,
    response_ids,
    expected_unique,
    generate_content_response,
    generate_llm_response,
):
  """Converted requests keep every tool_result pointing at a tool_use."""
  llm = AnthropicLlm(model="")
  contents = [
      Content(role="user", parts=[Part.from_text(text="Hi")]),
      Content(
          role="model",
          parts=[
              _make_tool_call_part(f"tool_{i}", cid)
              for i, cid in enumerate(call_ids)
          ],
      ),
      Content(
          role="user",
          parts=[
              _make_tool_response_part(f"tool_{i}", rid)
              for i, rid in enumerate(response_ids)
          ],
      ),
  ]

  messages = await _capture_anthropic_messages(
      llm, contents, generate_content_response, generate_llm_response
  )

  use_ids = [
      block["id"]
      for block in messages[1]["content"]
      if block["type"] == "tool_use"
  ]
  result_ids = [
      block["tool_use_id"]
      for block in messages[2]["content"]
      if block["type"] == "tool_result"
  ]
  assert len(set(use_ids)) == expected_unique
  assert use_ids == result_ids
  for tool_id in use_ids + result_ids:
    assert re.fullmatch(r"[a-zA-Z0-9_-]+", tool_id)


@pytest.mark.asyncio
async def test_generate_content_async_multiturn_empty_tool_ids_unique(
    generate_content_response,
    generate_llm_response,
):
  """Multi-turn conversation with empty tool IDs assigns unique paired tool IDs."""
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")
  contents = [
      Content(role="user", parts=[Part.from_text(text="Question 1")]),
      Content(
          role="model",
          parts=[_make_tool_call_part("execute_sql", "")],
      ),
      Content(
          role="user",
          parts=[_make_tool_response_part("execute_sql", "")],
      ),
      Content(role="user", parts=[Part.from_text(text="Question 2")]),
      Content(
          role="model",
          parts=[_make_tool_call_part("execute_sql", "")],
      ),
      Content(
          role="user",
          parts=[_make_tool_response_part("execute_sql", "")],
      ),
  ]

  messages = await _capture_anthropic_messages(
      llm, contents, generate_content_response, generate_llm_response
  )

  use_ids = [
      b["id"]
      for m in messages
      if m["role"] == "assistant"
      for b in m["content"]
      if b["type"] == "tool_use"
  ]
  result_ids = [
      b["tool_use_id"]
      for m in messages
      if m["role"] == "user"
      for b in m["content"]
      if b["type"] == "tool_result"
  ]
  assert len(use_ids) == 2
  assert len(set(use_ids)) == 2
  assert use_ids == result_ids


@pytest.mark.asyncio
async def test_generate_content_async_named_response_removes_from_fallback_list(
    generate_content_response,
    generate_llm_response,
):
  """Named response removes assigned ID from fallback list so anonymous response gets next call."""
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")
  contents = [
      Content(role="user", parts=[Part.from_text(text="Question 1")]),
      Content(
          role="model",
          parts=[
              _make_tool_call_part("fetch_schema", ""),
              _make_tool_call_part("execute_sql", ""),
          ],
      ),
      Content(
          role="user",
          parts=[
              _make_tool_response_part("fetch_schema", ""),
              _make_tool_response_part("", ""),
          ],
      ),
  ]

  messages = await _capture_anthropic_messages(
      llm, contents, generate_content_response, generate_llm_response
  )

  use_ids = [
      b["id"]
      for m in messages
      if m["role"] == "assistant"
      for b in m["content"]
      if b["type"] == "tool_use"
  ]
  result_ids = [
      b["tool_use_id"]
      for m in messages
      if m["role"] == "user"
      for b in m["content"]
      if b["type"] == "tool_result"
  ]
  assert len(use_ids) == 2
  assert len(set(use_ids)) == 2
  assert len(set(result_ids)) == 2
  assert use_ids == result_ids


@pytest.mark.asyncio
async def test_generate_content_async_anonymous_response_removes_from_named_map(
    generate_content_response,
    generate_llm_response,
):
  """Anonymous response removes assigned ID from named map so named response gets next call."""
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")
  contents = [
      Content(role="user", parts=[Part.from_text(text="Question 1")]),
      Content(
          role="model",
          parts=[
              _make_tool_call_part("fetch_schema", ""),
              _make_tool_call_part("fetch_schema", ""),
          ],
      ),
      Content(
          role="user",
          parts=[
              _make_tool_response_part("", ""),
              _make_tool_response_part("fetch_schema", ""),
          ],
      ),
  ]

  messages = await _capture_anthropic_messages(
      llm, contents, generate_content_response, generate_llm_response
  )

  use_ids = [
      b["id"]
      for m in messages
      if m["role"] == "assistant"
      for b in m["content"]
      if b["type"] == "tool_use"
  ]
  result_ids = [
      b["tool_use_id"]
      for m in messages
      if m["role"] == "user"
      for b in m["content"]
      if b["type"] == "tool_result"
  ]
  assert len(use_ids) == 2
  assert len(set(use_ids)) == 2
  assert len(set(result_ids)) == 2
  assert use_ids == result_ids


@pytest.mark.asyncio
async def test_non_streaming_no_system_instruction_passes_not_given():
  """system=NOT_GIVEN when LlmRequest has no system_instruction."""
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")

  mock_message = anthropic_types.Message(
      id="msg_test",
      content=[
          anthropic_types.TextBlock(text="ok", type="text", citations=None)
      ],
      model="claude-sonnet-4-20250514",
      role="assistant",
      stop_reason="end_turn",
      stop_sequence=None,
      type="message",
      usage=anthropic_types.Usage(
          input_tokens=1,
          output_tokens=1,
          cache_creation_input_tokens=0,
          cache_read_input_tokens=0,
          server_tool_use=None,
          service_tier=None,
      ),
  )

  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(return_value=mock_message)

  request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="Hi")])],
  )
  assert request.config.system_instruction is None

  with mock.patch.object(llm, "_anthropic_client", mock_client):
    _ = [r async for r in llm.generate_content_async(request, stream=False)]

  mock_client.messages.create.assert_called_once()
  _, kwargs = mock_client.messages.create.call_args
  assert kwargs["system"] is NOT_GIVEN


@pytest.mark.asyncio
async def test_streaming_no_system_instruction_passes_not_given():
  """system=NOT_GIVEN on the streaming path when no system_instruction."""
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")

  events = [
      MagicMock(
          type="message_start",
          message=MagicMock(
              model="claude-sonnet-4-20250514",
              usage=MagicMock(input_tokens=1, output_tokens=0),
          ),
      ),
      MagicMock(
          type="content_block_start",
          index=0,
          content_block=anthropic_types.TextBlock(text="", type="text"),
      ),
      MagicMock(
          type="content_block_delta",
          index=0,
          delta=anthropic_types.TextDelta(text="ok", type="text_delta"),
      ),
      MagicMock(type="content_block_stop", index=0),
      MagicMock(
          type="message_delta",
          delta=MagicMock(stop_reason="end_turn"),
          usage=MagicMock(output_tokens=1),
      ),
      MagicMock(type="message_stop"),
  ]

  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(
      return_value=_make_mock_stream_events(events)
  )

  request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="Hi")])],
  )
  assert request.config.system_instruction is None

  with mock.patch.object(llm, "_anthropic_client", mock_client):
    _ = [r async for r in llm.generate_content_async(request, stream=True)]

  mock_client.messages.create.assert_called_once()
  _, kwargs = mock_client.messages.create.call_args
  assert kwargs["system"] is NOT_GIVEN


@pytest.mark.asyncio
async def test_generate_content_async_with_generation_config(
    generate_content_response, generate_llm_response, monkeypatch
):
  monkeypatch.setattr(anthropic_llm.anthropic, "__version__", "1.0.0")
  claude_llm = Claude(model="claude-3-5-sonnet-v2@20241022")
  llm_request = LlmRequest(
      model="claude-3-5-sonnet-v2@20241022",
      contents=[Content(role="user", parts=[Part.from_text(text="Hello")])],
      config=types.GenerateContentConfig(
          temperature=0.7,
          top_p=0.9,
          top_k=50,
          stop_sequences=["##"],
          max_output_tokens=1024,
      ),
  )
  with mock.patch.object(claude_llm, "_anthropic_client") as mock_client:
    with mock.patch.object(
        anthropic_llm,
        "message_to_generate_content_response",
        return_value=generate_llm_response,
    ):

      async def mock_coro():
        return generate_content_response

      mock_client.messages.create.return_value = mock_coro()

      _ = [
          resp
          async for resp in claude_llm.generate_content_async(
              llm_request, stream=False
          )
      ]
      mock_client.messages.create.assert_called_once()
      _, kwargs = mock_client.messages.create.call_args
      assert kwargs["extra_body"] == {
          "temperature": 0.7,
          "top_p": 0.9,
          "top_k": 50,
      }
      assert kwargs["stop_sequences"] == ["##"]
      assert kwargs["max_tokens"] == 1024


@pytest.mark.asyncio
async def test_generate_content_streaming_with_generation_config(
    generate_content_response, monkeypatch
):
  monkeypatch.setattr(anthropic_llm.anthropic, "__version__", "1.0.0")
  claude_llm = Claude(model="claude-3-5-sonnet-v2@20241022")
  llm_request = LlmRequest(
      model="claude-3-5-sonnet-v2@20241022",
      contents=[Content(role="user", parts=[Part.from_text(text="Hello")])],
      config=types.GenerateContentConfig(
          temperature=0.7,
          top_p=0.9,
          top_k=50,
          stop_sequences=["##"],
          max_output_tokens=1024,
      ),
  )
  with mock.patch.object(claude_llm, "_anthropic_client") as mock_client:

    async def mock_coro(*args, **kwargs):
      async def async_gen():
        if False:
          yield None

      return async_gen()

    mock_client.messages.create.side_effect = mock_coro

    _ = [
        resp
        async for resp in claude_llm.generate_content_async(
            llm_request, stream=True
        )
    ]
    mock_client.messages.create.assert_called_once()
    _, kwargs = mock_client.messages.create.call_args
    assert kwargs["extra_body"] == {
        "temperature": 0.7,
        "top_p": 0.9,
        "top_k": 50,
    }
    assert kwargs["stop_sequences"] == ["##"]
    assert kwargs["max_tokens"] == 1024
    assert kwargs["stream"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_sampling_config_fits_installed_sdk_create_signature(
    stream, generate_content_response
):
  """Sampling settings must reach create() in a form the installed SDK takes."""
  client = AsyncAnthropic(
      api_key="placeholder-not-a-real-key",
      default_headers={"anthropic-version": "2023-06-01"},
  )
  llm = AnthropicLlm(model="claude-sonnet-4-20250514", client=client)
  request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="Hello")])],
      config=types.GenerateContentConfig(temperature=0.7, top_p=0.9, top_k=50),
  )

  async def reply(**kwargs):
    if kwargs.get("stream"):
      return _make_mock_stream_events([])
    return generate_content_response

  with mock.patch.object(
      client.messages, "create", autospec=True, side_effect=reply
  ) as create:
    _ = [
        resp
        async for resp in llm.generate_content_async(request, stream=stream)
    ]

  create.assert_called_once()
  assert create.call_args.kwargs["extra_body"] == {
      "temperature": 0.7,
      "top_p": 0.9,
      "top_k": 50,
  }


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("via_http_options", [False, True])
@pytest.mark.parametrize(
    ("header_name", "header_value"),
    [
        ("anthropic-version", "2026-10-21"),
        ("Anthropic-Version", " 2026-10-21 "),
    ],
)
async def test_sampling_config_omitted_on_api_2026_10_21(
    stream,
    via_http_options,
    header_name,
    header_value,
    generate_content_response,
):
  """API version 2026-10-21 rejects sampling params, so drop them and warn."""
  headers = {header_name: header_value}
  client = AsyncAnthropic(
      api_key="placeholder-not-a-real-key",
      default_headers=None if via_http_options else headers,
  )
  llm = AnthropicLlm(model="claude-sonnet-4-20250514", client=client)
  request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="Hello")])],
      config=types.GenerateContentConfig(
          temperature=0.7,
          top_p=0.9,
          top_k=50,
          http_options=(
              types.HttpOptions(headers=headers) if via_http_options else None
          ),
      ),
  )

  async def reply(**kwargs):
    if kwargs.get("stream"):
      return _make_mock_stream_events([])
    return generate_content_response

  with (
      mock.patch.object(
          client.messages, "create", autospec=True, side_effect=reply
      ) as create,
      pytest.warns(UserWarning, match="2026-10-21"),
  ):
    _ = [
        resp
        async for resp in llm.generate_content_async(request, stream=stream)
    ]

  create.assert_called_once()
  assert create.call_args.kwargs.keys().isdisjoint(
      {"temperature", "top_p", "top_k", "extra_body"}
  )


@pytest.mark.asyncio
async def test_sampling_config_sent_on_sdk_v2_when_header_pins_2023_06_01(
    generate_content_response, monkeypatch
):
  """An explicit 2023-06-01 header overrides the anthropic 2.x default."""

  class _V2AsyncAnthropic(AsyncAnthropic):

    @property
    def default_headers(self):
      return {
          **super().default_headers,
          "anthropic-version": "2026-10-21",
          **self._custom_headers,
      }

  monkeypatch.setattr(anthropic_llm.anthropic, "__version__", "2.12.0")
  client = _V2AsyncAnthropic(
      api_key="placeholder-not-a-real-key",
      default_headers={"Anthropic-Version": "2023-06-01"},
  )
  llm = AnthropicLlm(model="claude-sonnet-4-20250514", client=client)
  request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="Hello")])],
      config=types.GenerateContentConfig(temperature=0.7, top_p=0.9, top_k=50),
  )

  async def reply(**kwargs):
    del kwargs
    return generate_content_response

  with (
      mock.patch.object(
          client.messages, "create", autospec=True, side_effect=reply
      ) as create,
      warnings.catch_warnings(record=True) as caught,
  ):
    warnings.simplefilter("always")
    _ = [
        resp async for resp in llm.generate_content_async(request, stream=False)
    ]

  create.assert_called_once()
  assert create.call_args.kwargs["extra_body"] == {
      "temperature": 0.7,
      "top_p": 0.9,
      "top_k": 50,
  }
  assert not [w for w in caught if issubclass(w.category, UserWarning)]


def test_build_anthropic_kwargs_accepts_five_positional_args(monkeypatch):
  """_build_anthropic_kwargs keeps client optional for direct callers."""
  monkeypatch.setattr(anthropic_llm.anthropic, "__version__", "1.17.0")
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")
  request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="Hello")])],
      config=types.GenerateContentConfig(temperature=0.0),
  )
  kwargs = llm._build_anthropic_kwargs(
      request,
      [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}],
      NOT_GIVEN,
      NOT_GIVEN,
      NOT_GIVEN,
  )
  assert kwargs["extra_body"] == {"temperature": 0.0}


def test_build_anthropic_kwargs_five_args_respects_configured_client(
    monkeypatch,
):
  """A 5-arg _build_anthropic_kwargs call still honors a pinned self.client."""
  monkeypatch.setattr(anthropic_llm.anthropic, "__version__", "2.12.0")
  client = AsyncAnthropic(
      api_key="placeholder-not-a-real-key",
      default_headers={"anthropic-version": "2023-06-01"},
  )
  llm = AnthropicLlm(model="claude-sonnet-4-20250514", client=client)
  request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="Hello")])],
      config=types.GenerateContentConfig(temperature=0.7),
  )
  kwargs = llm._build_anthropic_kwargs(
      request,
      [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}],
      NOT_GIVEN,
      NOT_GIVEN,
      NOT_GIVEN,
  )
  assert kwargs["extra_body"] == {"temperature": 0.7}


def test_build_anthropic_kwargs_five_args_respects_cached_client(monkeypatch):
  """A 5-arg _build_anthropic_kwargs call honors cached _anthropic_client."""
  monkeypatch.setattr(anthropic_llm.anthropic, "__version__", "2.12.0")
  client = AsyncAnthropic(
      api_key="placeholder-not-a-real-key",
      default_headers={"anthropic-version": "2023-06-01"},
  )
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")
  llm.__dict__["_anthropic_client"] = client
  assert llm.client is None
  request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="Hello")])],
      config=types.GenerateContentConfig(temperature=0.7),
  )
  kwargs = llm._build_anthropic_kwargs(
      request,
      [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}],
      NOT_GIVEN,
      NOT_GIVEN,
      NOT_GIVEN,
  )
  assert kwargs["extra_body"] == {"temperature": 0.7}


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_sampling_config_uses_client_from_get_anthropic_client(
    stream, generate_content_response, monkeypatch
):
  """Both streaming and non-streaming pass the fetched client into kwargs."""
  monkeypatch.setattr(anthropic_llm.anthropic, "__version__", "2.12.0")
  client = AsyncAnthropic(
      api_key="placeholder-not-a-real-key",
      default_headers={"anthropic-version": "2023-06-01"},
  )
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")
  assert llm.client is None
  assert "_anthropic_client" not in llm.__dict__
  request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="Hello")])],
      config=types.GenerateContentConfig(temperature=0.7),
  )

  async def reply(**kwargs):
    if kwargs.get("stream"):
      return _make_mock_stream_events([])
    return generate_content_response

  with (
      mock.patch.object(
          llm, "_get_anthropic_client", autospec=True, return_value=client
      ),
      mock.patch.object(
          client.messages, "create", autospec=True, side_effect=reply
      ) as create,
      warnings.catch_warnings(record=True) as caught,
  ):
    warnings.simplefilter("always")
    _ = [
        resp
        async for resp in llm.generate_content_async(request, stream=stream)
    ]

  create.assert_called_once()
  assert create.call_args.kwargs["extra_body"] == {"temperature": 0.7}
  assert not [w for w in caught if issubclass(w.category, UserWarning)]


@pytest.mark.asyncio
@pytest.mark.parametrize("header_value", ["   ", "2026-10-21-beta"])
async def test_sampling_config_falls_back_to_sdk_v2_on_non_date_header(
    header_value, generate_content_response, monkeypatch
):
  """Blank or non-YYYY-MM-DD anthropic-version headers fall back to SDK 2.x."""
  monkeypatch.setattr(anthropic_llm.anthropic, "__version__", "2.12.0")
  client = AsyncAnthropic(
      api_key="placeholder-not-a-real-key",
      default_headers={"anthropic-version": header_value},
  )
  llm = AnthropicLlm(model="claude-sonnet-4-20250514", client=client)
  request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="Hello")])],
      config=types.GenerateContentConfig(temperature=0.7),
  )

  async def reply(**kwargs):
    del kwargs
    return generate_content_response

  with (
      mock.patch.object(
          client.messages, "create", autospec=True, side_effect=reply
      ) as create,
      pytest.warns(UserWarning, match="2026-10-21"),
  ):
    _ = [
        resp async for resp in llm.generate_content_async(request, stream=False)
    ]

  create.assert_called_once()
  assert create.call_args.kwargs.keys().isdisjoint(
      {"temperature", "top_p", "top_k", "extra_body"}
  )


@pytest.mark.asyncio
async def test_sampling_config_no_warning_on_api_2026_10_21_when_unset(
    generate_content_response,
):
  """Requests without sampling params should not warn on API 2026-10-21."""
  client = AsyncAnthropic(
      api_key="placeholder-not-a-real-key",
      default_headers={"anthropic-version": "2026-10-21"},
  )
  llm = AnthropicLlm(model="claude-sonnet-4-20250514", client=client)
  request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="Hello")])],
      config=types.GenerateContentConfig(max_output_tokens=1024),
  )

  async def reply(**kwargs):
    del kwargs
    return generate_content_response

  with (
      mock.patch.object(
          client.messages, "create", autospec=True, side_effect=reply
      ) as create,
      warnings.catch_warnings(record=True) as caught,
  ):
    warnings.simplefilter("always")
    _ = [
        resp async for resp in llm.generate_content_async(request, stream=False)
    ]

  create.assert_called_once()
  assert create.call_args.kwargs.keys().isdisjoint(
      {"temperature", "top_p", "top_k", "extra_body"}
  )
  assert not [w for w in caught if issubclass(w.category, UserWarning)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sdk_version", "should_send"),
    [("1.17.0", True), ("2.0.0", False)],
)
async def test_vertex_sampling_config_respects_sdk_major_version(
    sdk_version, should_send, generate_content_response, monkeypatch
):
  """Vertex ignores anthropic-version headers and follows the SDK major."""
  monkeypatch.setattr(anthropic_llm.anthropic, "__version__", sdk_version)
  client = AsyncAnthropicVertex(
      project_id="test-project",
      region="us-east5",
      default_headers={"anthropic-version": "2023-06-01"},
  )
  llm = Claude(model="claude-sonnet-4-6", client=client)
  request = LlmRequest(
      model="claude-sonnet-4-6",
      contents=[Content(role="user", parts=[Part.from_text(text="Hello")])],
      config=types.GenerateContentConfig(temperature=0.7, top_p=0.9, top_k=50),
  )

  async def reply(**kwargs):
    del kwargs
    return generate_content_response

  with mock.patch.object(
      client.messages, "create", autospec=True, side_effect=reply
  ) as create:
    if should_send:
      with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _ = [
            resp
            async for resp in llm.generate_content_async(request, stream=False)
        ]
      assert create.call_args.kwargs["extra_body"] == {
          "temperature": 0.7,
          "top_p": 0.9,
          "top_k": 50,
      }
      assert not [w for w in caught if issubclass(w.category, UserWarning)]
    else:
      with pytest.warns(UserWarning, match="2026-10-21"):
        _ = [
            resp
            async for resp in llm.generate_content_async(request, stream=False)
        ]
      assert create.call_args.kwargs.keys().isdisjoint(
          {"temperature", "top_p", "top_k", "extra_body"}
      )


@pytest.mark.asyncio
async def test_generate_content_async_with_thinking_level_warns_and_ignores(
    generate_content_response,
    generate_llm_response,
):
  """Tests that generate_content_async with standard thinking_level warns and ignores it."""
  claude_llm = AnthropicLlm(model="claude-sonnet-4-20250514")
  llm_request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="Hello")])],
      config=types.GenerateContentConfig(
          thinking_config=types.ThinkingConfig(
              thinking_budget=-1,
              thinking_level=types.ThinkingLevel.MINIMAL,
          )
      ),
  )
  with mock.patch.object(claude_llm, "_anthropic_client") as mock_client:
    with mock.patch.object(
        anthropic_llm,
        "message_to_generate_content_response",
        return_value=generate_llm_response,
    ):

      async def mock_coro():
        return generate_content_response

      mock_client.messages.create.return_value = mock_coro()

      with pytest.warns(
          UserWarning,
          match="Standard thinking_config.thinking_level is not supported",
      ):
        _ = [
            resp
            async for resp in claude_llm.generate_content_async(
                llm_request, stream=False
            )
        ]
      mock_client.messages.create.assert_called_once()
      _, kwargs = mock_client.messages.create.call_args
      # Verify that thinking_level was ignored (but budget -1 still enabled adaptive thinking).
      assert kwargs["thinking"] == {
          "type": "adaptive",
          "display": "summarized",
      }
      assert "output_config" not in kwargs


@pytest.mark.asyncio
async def test_generate_content_async_anthropic_config_with_thinking_level_raises_error():
  """Tests that AnthropicGenerateContentConfig with standard thinking_level raises ValueError."""
  with pytest.raises(
      ValueError,
      match="thinking_level is not supported in AnthropicGenerateContentConfig",
  ):
    _ = AnthropicGenerateContentConfig(
        effort="xhigh",
        thinking_config=types.ThinkingConfig(
            thinking_budget=-1,
            thinking_level=types.ThinkingLevel.MINIMAL,
        ),
    )


@pytest.mark.asyncio
async def test_generate_content_async_with_anthropic_config_effort(
    generate_content_response,
    generate_llm_response,
):
  """Tests generate_content_async with Anthropic-specific effort configuration."""
  claude_llm = AnthropicLlm(model="claude-sonnet-4-20250514")
  llm_request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="Hello")])],
      config=AnthropicGenerateContentConfig(
          effort="xhigh",
      ),
  )
  with mock.patch.object(claude_llm, "_anthropic_client") as mock_client:
    with mock.patch.object(
        anthropic_llm,
        "message_to_generate_content_response",
        return_value=generate_llm_response,
    ):

      async def mock_coro():
        return generate_content_response

      mock_client.messages.create.return_value = mock_coro()

      _ = [
          resp
          async for resp in claude_llm.generate_content_async(
              llm_request, stream=False
          )
      ]
      mock_client.messages.create.assert_called_once()
      _, kwargs = mock_client.messages.create.call_args
      assert kwargs["output_config"] == {"effort": "xhigh"}
      assert kwargs["thinking"] is NOT_GIVEN


@pytest.mark.asyncio
async def test_generate_content_async_excludes_sampling_when_thinking(
    generate_content_response,
    generate_llm_response,
    monkeypatch,
):
  """Tests that sampling parameters are excluded when thinking is enabled."""
  monkeypatch.setattr(anthropic_llm.anthropic, "__version__", "1.0.0")
  claude_llm = AnthropicLlm(model="claude-sonnet-4-20250514")
  llm_request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="Hello")])],
      config=types.GenerateContentConfig(
          temperature=0.7,
          top_p=0.9,
          top_k=50,
          thinking_config=types.ThinkingConfig(
              thinking_budget=1024,
          ),
      ),
  )
  with mock.patch.object(claude_llm, "_anthropic_client") as mock_client:
    with mock.patch.object(
        anthropic_llm,
        "message_to_generate_content_response",
        return_value=generate_llm_response,
    ):

      async def mock_coro():
        return generate_content_response

      mock_client.messages.create.return_value = mock_coro()

      with pytest.warns(
          UserWarning,
          match=(
              "Sampling parameters .* are ignored because thinking/effort is"
              " enabled"
          ),
      ):
        _ = [
            resp
            async for resp in claude_llm.generate_content_async(
                llm_request, stream=False
            )
        ]
      mock_client.messages.create.assert_called_once()
      _, kwargs = mock_client.messages.create.call_args
      assert "temperature" not in kwargs
      assert "top_p" not in kwargs
      assert "top_k" not in kwargs
      assert "extra_body" not in kwargs
      assert kwargs["max_tokens"] == 8192
      assert kwargs["thinking"] == {"type": "enabled", "budget_tokens": 1024}


@pytest.mark.asyncio
async def test_generate_content_async_excludes_sampling_when_effort(
    generate_content_response,
    generate_llm_response,
    monkeypatch,
):
  """Tests that sampling parameters are excluded when effort is enabled."""
  monkeypatch.setattr(anthropic_llm.anthropic, "__version__", "1.0.0")
  claude_llm = AnthropicLlm(model="claude-sonnet-4-20250514")
  llm_request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="Hello")])],
      config=AnthropicGenerateContentConfig(
          temperature=0.7,
          top_p=0.9,
          top_k=50,
          effort="xhigh",
      ),
  )
  with mock.patch.object(claude_llm, "_anthropic_client") as mock_client:
    with mock.patch.object(
        anthropic_llm,
        "message_to_generate_content_response",
        return_value=generate_llm_response,
    ):

      async def mock_coro():
        return generate_content_response

      mock_client.messages.create.return_value = mock_coro()

      with pytest.warns(
          UserWarning,
          match=(
              "Sampling parameters .* are ignored because thinking/effort is"
              " enabled"
          ),
      ):
        _ = [
            resp
            async for resp in claude_llm.generate_content_async(
                llm_request, stream=False
            )
        ]
      mock_client.messages.create.assert_called_once()
      _, kwargs = mock_client.messages.create.call_args
      assert "temperature" not in kwargs
      assert "top_p" not in kwargs
      assert "top_k" not in kwargs
      assert "extra_body" not in kwargs
      assert kwargs["output_config"] == {"effort": "xhigh"}


@pytest.mark.parametrize(
    "stop_reason,expected_finish_reason",
    [
        ("end_turn", types.FinishReason.STOP),
        ("stop_sequence", types.FinishReason.STOP),
        ("tool_use", types.FinishReason.STOP),
        ("max_tokens", types.FinishReason.MAX_TOKENS),
        ("model_context_window_exceeded", types.FinishReason.MAX_TOKENS),
        ("pause_turn", types.FinishReason.STOP),
        ("refusal", types.FinishReason.SAFETY),
        (None, None),
        ("unknown", types.FinishReason.FINISH_REASON_UNSPECIFIED),
    ],
)
def test_to_google_genai_finish_reason(stop_reason, expected_finish_reason):
  """All Anthropic stop_reason values map to the correct ADK FinishReason."""
  assert to_google_genai_finish_reason(stop_reason) == expected_finish_reason


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stop_reason,has_content,expected_finish_reason,expected_error_code",
    [
        ("end_turn", True, types.FinishReason.STOP, None),
        ("max_tokens", True, types.FinishReason.MAX_TOKENS, None),
        ("refusal", True, types.FinishReason.SAFETY, None),
        ("end_turn", False, types.FinishReason.STOP, None),
        (
            "max_tokens",
            False,
            types.FinishReason.MAX_TOKENS,
            types.FinishReason.MAX_TOKENS,
        ),
        (
            "refusal",
            False,
            types.FinishReason.SAFETY,
            types.FinishReason.SAFETY,
        ),
    ],
)
async def test_non_streaming_sets_finish_reason(
    stop_reason, has_content, expected_finish_reason, expected_error_code
):
  """finish_reason and error_code are set on the non-streaming LlmResponse."""
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")
  mock_message = anthropic_types.Message(
      id="msg_test",
      content=(
          [anthropic_types.TextBlock(text="Hi", type="text", citations=None)]
          if has_content
          else []
      ),
      model="claude-sonnet-4-20250514",
      role="assistant",
      stop_reason=stop_reason,
      stop_sequence=None,
      type="message",
      usage=anthropic_types.Usage(
          input_tokens=5,
          output_tokens=2,
          cache_creation_input_tokens=0,
          cache_read_input_tokens=0,
          server_tool_use=None,
          service_tier=None,
      ),
  )
  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(return_value=mock_message)

  llm_request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="Hi")])],
      config=types.GenerateContentConfig(system_instruction="Test"),
  )

  with mock.patch.object(llm, "_anthropic_client", mock_client):
    responses = [
        r async for r in llm.generate_content_async(llm_request, stream=False)
    ]

  assert len(responses) == 1
  assert responses[0].finish_reason == expected_finish_reason
  assert responses[0].error_code == expected_error_code
  if expected_error_code:
    assert repr(stop_reason) in responses[0].error_message
  else:
    assert responses[0].error_message is None
  assert responses[0].usage_metadata.prompt_token_count == 5
  assert responses[0].usage_metadata.candidates_token_count == 2
  assert responses[0].model_version == "claude-sonnet-4-20250514"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "stop_reason,has_content,expected_finish_reason,expected_error_code",
    [
        ("end_turn", True, types.FinishReason.STOP, None),
        ("max_tokens", True, types.FinishReason.MAX_TOKENS, None),
        ("refusal", True, types.FinishReason.SAFETY, None),
        ("end_turn", False, types.FinishReason.STOP, None),
        (
            "max_tokens",
            False,
            types.FinishReason.MAX_TOKENS,
            types.FinishReason.MAX_TOKENS,
        ),
        (
            "refusal",
            False,
            types.FinishReason.SAFETY,
            types.FinishReason.SAFETY,
        ),
        (
            "unknown",
            False,
            types.FinishReason.FINISH_REASON_UNSPECIFIED,
            types.FinishReason.FINISH_REASON_UNSPECIFIED,
        ),
    ],
)
async def test_streaming_sets_finish_reason(
    stop_reason, has_content, expected_finish_reason, expected_error_code
):
  """finish_reason and error_code are set on the final streaming LlmResponse."""
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")

  events = [
      MagicMock(
          type="message_start",
          message=MagicMock(
              model="claude-sonnet-4-20250514",
              usage=MagicMock(input_tokens=5, output_tokens=0),
          ),
      ),
      MagicMock(
          type="content_block_start",
          index=0,
          content_block=anthropic_types.TextBlock(text="", type="text"),
      ),
      MagicMock(
          type="content_block_delta",
          index=0,
          delta=anthropic_types.TextDelta(text="Hi", type="text_delta"),
      ),
      MagicMock(type="content_block_stop", index=0),
      MagicMock(
          type="message_delta",
          delta=MagicMock(stop_reason=stop_reason),
          usage=MagicMock(output_tokens=1),
      ),
      MagicMock(type="message_stop"),
  ]
  if not has_content:
    events = [
        event for event in events if not event.type.startswith("content_")
    ]

  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(
      return_value=_make_mock_stream_events(events)
  )

  llm_request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="Hi")])],
      config=types.GenerateContentConfig(system_instruction="Test"),
  )

  with mock.patch.object(llm, "_anthropic_client", mock_client):
    responses = [
        r async for r in llm.generate_content_async(llm_request, stream=True)
    ]

  final = responses[-1]
  assert final.finish_reason == expected_finish_reason
  assert final.error_code == expected_error_code
  if expected_error_code:
    assert repr(stop_reason) in final.error_message
  else:
    assert final.error_message is None
  assert final.usage_metadata.prompt_token_count == 5
  assert final.usage_metadata.candidates_token_count == 1
  assert final.model_version == "claude-sonnet-4-20250514"


def test_non_streaming_thinking_and_empty_text_max_tokens_sets_error_code():
  """A max_tokens turn with only thinking and empty text is an error."""
  message = anthropic_types.Message(
      id="msg_test",
      content=[
          anthropic_types.ThinkingBlock(
              thinking="Reason.", signature="sig", type="thinking"
          ),
          anthropic_types.RedactedThinkingBlock(
              data="hidden", type="redacted_thinking"
          ),
          anthropic_types.TextBlock(text="", type="text"),
      ],
      model="claude-sonnet-4-20250514",
      role="assistant",
      stop_reason="max_tokens",
      stop_sequence=None,
      type="message",
      usage=anthropic_types.Usage(input_tokens=5, output_tokens=2),
  )

  response = message_to_generate_content_response(message)

  assert len(response.content.parts) == 3
  assert response.error_code == types.FinishReason.MAX_TOKENS
  assert "'max_tokens'" in response.error_message


@pytest.mark.asyncio
async def test_streaming_thinking_and_empty_text_max_tokens_sets_error_code():
  """A streamed max_tokens turn of thinking and empty text is an error."""
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")
  events = [
      MagicMock(
          type="message_start",
          message=MagicMock(
              model="claude-sonnet-4-20250514",
              usage=MagicMock(input_tokens=5, output_tokens=0),
          ),
      ),
      MagicMock(
          type="content_block_start",
          index=0,
          content_block=anthropic_types.ThinkingBlock(
              thinking="", signature="", type="thinking"
          ),
      ),
      MagicMock(
          type="content_block_delta",
          index=0,
          delta=anthropic_types.ThinkingDelta(
              thinking="Reason.", type="thinking_delta"
          ),
      ),
      MagicMock(type="content_block_stop", index=0),
      MagicMock(
          type="content_block_start",
          index=1,
          content_block=anthropic_types.TextBlock(text="", type="text"),
      ),
      MagicMock(
          type="message_delta",
          delta=MagicMock(stop_reason="max_tokens"),
          usage=MagicMock(output_tokens=1),
      ),
      MagicMock(type="message_stop"),
  ]
  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(
      return_value=_make_mock_stream_events(events)
  )
  llm_request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="Hi")])],
      config=types.GenerateContentConfig(system_instruction="Test"),
  )

  with mock.patch.object(llm, "_anthropic_client", mock_client):
    responses = [
        r async for r in llm.generate_content_async(llm_request, stream=True)
    ]

  final = responses[-1]
  assert [part.thought for part in final.content.parts] == [True, None]
  assert final.error_code == types.FinishReason.MAX_TOKENS
  assert "'max_tokens'" in final.error_message


@pytest.mark.parametrize(
    "stop_reason", ["max_tokens", "model_context_window_exceeded"]
)
@pytest.mark.asyncio
async def test_streaming_truncated_tool_use_is_reported(stop_reason):
  """A streamed tool_use cut off mid-input ends in a MAX_TOKENS error."""
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")
  events = [
      MagicMock(
          type="message_start",
          message=MagicMock(
              model="claude-sonnet-4-20250514",
              usage=MagicMock(
                  input_tokens=5,
                  output_tokens=0,
                  cache_creation_input_tokens=7,
                  cache_read_input_tokens=0,
              ),
          ),
      ),
      MagicMock(
          type="content_block_start",
          index=0,
          content_block=anthropic_types.ToolUseBlock(
              id="toolu_1", name="write_file", input={}, type="tool_use"
          ),
      ),
      MagicMock(
          type="content_block_delta",
          index=0,
          delta=anthropic_types.InputJSONDelta(
              partial_json='{"path": "app.py", "content": "def ma',
              type="input_json_delta",
          ),
      ),
      MagicMock(
          type="message_delta",
          delta=MagicMock(stop_reason=stop_reason),
          usage=MagicMock(output_tokens=1),
      ),
      MagicMock(type="message_stop"),
  ]
  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(
      return_value=_make_mock_stream_events(events)
  )
  llm_request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="Write")])],
      config=types.GenerateContentConfig(system_instruction="Test"),
  )

  with mock.patch.object(llm, "_anthropic_client", mock_client):
    responses = [
        r async for r in llm.generate_content_async(llm_request, stream=True)
    ]

  final = responses[-1]
  assert final.content is None
  assert final.error_code == types.FinishReason.MAX_TOKENS
  assert final.finish_reason == types.FinishReason.MAX_TOKENS
  assert final.cache_creation_token_count == 7


def _make_rate_limit_error() -> RateLimitError:
  request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
  response = httpx.Response(429, request=request)
  return RateLimitError(
      "rate limited",
      response=response,
      body={"type": "error", "error": {"type": "rate_limit_error"}},
  )


@pytest.mark.asyncio
async def test_non_streaming_wraps_anthropic_rate_limit_error():
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")
  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(side_effect=_make_rate_limit_error())

  llm_request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="Hi")])],
      config=types.GenerateContentConfig(system_instruction="Test"),
  )

  with mock.patch.object(llm, "_anthropic_client", mock_client):
    with pytest.raises(_AnthropicRateLimitError) as excinfo:
      _ = [r async for r in llm.generate_content_async(llm_request)]

  assert "docs.anthropic.com/en/api/errors#http-errors" in str(excinfo.value)
  assert "rate limited" in str(excinfo.value)


@pytest.mark.asyncio
async def test_streaming_wraps_anthropic_rate_limit_error():
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")
  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(side_effect=_make_rate_limit_error())

  llm_request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="Hi")])],
      config=types.GenerateContentConfig(system_instruction="Test"),
  )

  with mock.patch.object(llm, "_anthropic_client", mock_client):
    with pytest.raises(_AnthropicRateLimitError) as excinfo:
      _ = [
          r async for r in llm.generate_content_async(llm_request, stream=True)
      ]

  assert "docs.anthropic.com/en/api/errors#http-errors" in str(excinfo.value)
  assert "rate limited" in str(excinfo.value)


@pytest.fixture
def no_anthropic_credentials(
    placeholder_anthropic_api_key, monkeypatch, tmp_path
):
  """An environment where the Anthropic SDK can resolve no credential at all.

  Clears every credential environment variable the SDK reads and points the
  home directory at an empty one, so a developer who happens to be signed in
  on this machine does not make these tests pass or fail by accident. Takes
  the placeholder-key fixture as an argument only to run after it, undoing it.
  """
  del placeholder_anthropic_api_key
  for name in (
      "ANTHROPIC_API_KEY",
      "ANTHROPIC_AUTH_TOKEN",
      "ANTHROPIC_PROFILE",
      "ANTHROPIC_CONFIG_DIR",
      "ANTHROPIC_IDENTITY_TOKEN",
      "ANTHROPIC_IDENTITY_TOKEN_FILE",
      "ANTHROPIC_FEDERATION_RULE_ID",
      "ANTHROPIC_ORGANIZATION_ID",
  ):
    monkeypatch.delenv(name, raising=False)
  for name in ("HOME", "USERPROFILE", "APPDATA"):
    monkeypatch.setenv(name, str(tmp_path))


def test_anthropic_client_raises_when_sdk_resolves_no_credential(
    no_anthropic_credentials,
):
  """A missing credential names the variable instead of failing mid-request."""
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")

  with pytest.raises(ValueError) as exc_info:
    _ = llm._anthropic_client

  message = str(exc_info.value)
  assert "ANTHROPIC_API_KEY" in message
  assert "export ANTHROPIC_API_KEY=" in message


def test_anthropic_client_created_from_api_key_env_var(
    no_anthropic_credentials, monkeypatch
):
  monkeypatch.setenv("ANTHROPIC_API_KEY", "placeholder-not-a-real-key")
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")

  assert llm._anthropic_client.api_key


def test_anthropic_client_created_from_auth_token_env_var(
    no_anthropic_credentials, monkeypatch
):
  """The SDK also authenticates from a bearer token; do not reject it."""
  monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "placeholder-not-a-real-token")
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")

  assert llm._anthropic_client.auth_token


def test_anthropic_client_created_from_sdk_credential_provider(
    no_anthropic_credentials, monkeypatch
):
  """A provider-backed credential counts even with no API key or token.

  Workload identity is used here because it needs nothing on disk, but the
  same path is what a developer signed in through the Anthropic command line
  gets: the SDK hands back a credential provider, not an API key.
  """
  monkeypatch.setenv("ANTHROPIC_FEDERATION_RULE_ID", "placeholder-rule")
  monkeypatch.setenv("ANTHROPIC_ORGANIZATION_ID", "placeholder-org")
  monkeypatch.setenv("ANTHROPIC_IDENTITY_TOKEN", "placeholder-not-a-real-token")
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")

  client = llm._anthropic_client
  assert client.api_key is None
  assert client.auth_token is None
  assert client.credentials is not None


def test_anthropic_client_accepts_credential_resolved_without_env_vars(
    no_anthropic_credentials,
):
  """Nothing in the environment, yet the SDK resolved a credential anyway.

  This is the on-disk profile case: the client is authenticated, so building
  it must succeed rather than report a missing key.
  """
  resolved_client = mock.Mock(
      api_key=None, auth_token=None, credentials=mock.Mock()
  )
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")

  with mock.patch.object(
      anthropic_llm, "AsyncAnthropic", return_value=resolved_client
  ):
    assert llm._anthropic_client is resolved_client


def test_claude_vertex_error_explains_direct_anthropic_alternative(monkeypatch):
  """The Vertex error says it resolved to Vertex and what to do instead."""
  monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
  monkeypatch.delenv("GOOGLE_CLOUD_LOCATION", raising=False)
  model = Claude(model="claude-3-5-sonnet-v2@20241022")

  with pytest.raises(ValueError) as exc_info:
    _ = model._anthropic_client

  message = str(exc_info.value)
  assert "claude-3-5-sonnet-v2@20241022" in message
  assert "Vertex AI" in message
  assert "GOOGLE_CLOUD_PROJECT" in message
  assert "GOOGLE_CLOUD_LOCATION" in message
  assert "ANTHROPIC_API_KEY" in message
  # The hint must not send a reader at a symbol the models package does not
  # export.
  assert "AnthropicLlm" not in message
  assert "anthropic_llm" not in message


@pytest.mark.parametrize(
    "adk_role,expected_claude_role",
    [
        ("model", "assistant"),
        ("assistant", "assistant"),
        ("user", "user"),
        # Tool results arrive on a non-model role; Claude only accepts them
        # inside a user turn, so everything that is not the model maps to
        # "user" rather than being passed through.
        ("function", "user"),
        ("tool", "user"),
        ("", "user"),
        (None, "user"),
    ],
)
def test_to_claude_role_collapses_roles_to_user_or_assistant(
    adk_role, expected_claude_role
):
  """Claude only has two roles; only the model turn becomes "assistant"."""
  assert anthropic_llm.to_claude_role(adk_role) == expected_claude_role


def test_anthropic_config_allows_thinking_budget_without_thinking_level():
  """The thinking_level guard must not reject a plain thinking_budget."""
  config = AnthropicGenerateContentConfig(
      effort="high",
      thinking_config=types.ThinkingConfig(thinking_budget=2048),
  )

  assert config.effort == "high"
  assert config.thinking_config.thinking_budget == 2048
  assert config.thinking_config.thinking_level is None


_EPHEMERAL = {"type": "ephemeral"}


def _cache_test_message():
  return anthropic_types.Message(
      id="msg_cache_breakpoints",
      content=[
          anthropic_types.TextBlock(text="Hi", type="text", citations=None)
      ],
      model="claude-sonnet-4-20250514",
      role="assistant",
      stop_reason="end_turn",
      stop_sequence=None,
      type="message",
      usage=anthropic_types.Usage(
          cache_creation_input_tokens=0,
          cache_read_input_tokens=0,
          input_tokens=5,
          output_tokens=2,
          server_tool_use=None,
          service_tier=None,
      ),
  )


def _cache_test_request(
    cache_config=ContextCacheConfig(),
    contents=None,
):
  return LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=contents
      or [
          Content(role="user", parts=[Part.from_text(text="Cache this")]),
          Content(role="model", parts=[Part.from_text(text="Sure")]),
          Content(role="user", parts=[Part.from_text(text="And this")]),
      ],
      config=types.GenerateContentConfig(
          system_instruction="You are a helpful assistant",
          tools=[
              types.Tool(
                  function_declarations=[
                      types.FunctionDeclaration(name="first", description="a"),
                      types.FunctionDeclaration(name="second", description="b"),
                  ]
              )
          ],
      ),
      cache_config=cache_config,
  )


async def _sent_anthropic_kwargs(llm_request, stream=False):
  """Runs one turn and returns the payload that reached messages.create."""
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")
  mock_client = MagicMock()
  if stream:
    mock_client.messages.create = AsyncMock(
        return_value=_make_mock_stream_events([])
    )
  else:
    mock_client.messages.create = AsyncMock(return_value=_cache_test_message())

  with mock.patch.object(llm, "_anthropic_client", mock_client):
    _ = [
        response
        async for response in llm.generate_content_async(
            llm_request, stream=stream
        )
    ]

  _, kwargs = mock_client.messages.create.call_args
  return kwargs


def _breakpoints(kwargs):
  """Collects every cache breakpoint in the payload, keyed by where it sits."""
  found = {}
  system = kwargs["system"]
  if isinstance(system, list):
    for index, block in enumerate(system):
      if "cache_control" in block:
        found[f"system[{index}]"] = block["cache_control"]
  for index, tool in enumerate(kwargs["tools"]):
    if "cache_control" in tool:
      found[f"tools[{index}]"] = tool["cache_control"]
  for message_index, message in enumerate(kwargs["messages"]):
    for block_index, block in enumerate(message["content"]):
      if "cache_control" in block:
        found[f"messages[{message_index}][{block_index}]"] = block[
            "cache_control"
        ]
  return found


@pytest.mark.asyncio
async def test_no_cache_config_sends_no_cache_breakpoints():
  """Caching stays off unless the app configured it."""
  kwargs = await _sent_anthropic_kwargs(_cache_test_request(cache_config=None))

  assert kwargs["system"] == "You are a helpful assistant"
  assert _breakpoints(kwargs) == {}


@pytest.mark.asyncio
async def test_cache_config_marks_tools_system_and_conversation():
  """One breakpoint per prefix level, each at the end of that level."""
  kwargs = await _sent_anthropic_kwargs(_cache_test_request())

  assert kwargs["system"] == [{
      "type": "text",
      "text": "You are a helpful assistant",
      "cache_control": _EPHEMERAL,
  }]
  assert _breakpoints(kwargs) == {
      "system[0]": _EPHEMERAL,
      "tools[1]": _EPHEMERAL,
      "messages[2][0]": _EPHEMERAL,
  }


@pytest.mark.asyncio
async def test_cache_config_marks_breakpoints_when_streaming():
  """The streaming path shares the caching behavior of the blocking one."""
  kwargs = await _sent_anthropic_kwargs(_cache_test_request(), stream=True)

  assert _breakpoints(kwargs) == {
      "system[0]": _EPHEMERAL,
      "tools[1]": _EPHEMERAL,
      "messages[2][0]": _EPHEMERAL,
  }


@pytest.mark.asyncio
async def test_cache_config_without_system_instruction_still_marks_the_rest():
  """An absent system instruction must not suppress the other breakpoints."""
  request = _cache_test_request()
  request.config.system_instruction = None

  kwargs = await _sent_anthropic_kwargs(request)

  assert kwargs["system"] is NOT_GIVEN
  assert _breakpoints(kwargs) == {
      "tools[1]": _EPHEMERAL,
      "messages[2][0]": _EPHEMERAL,
  }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ttl_seconds,expected_cache_control",
    [
        (300, {"type": "ephemeral"}),
        (1800, {"type": "ephemeral"}),
        (3599, {"type": "ephemeral"}),
        (3600, {"type": "ephemeral", "ttl": "1h"}),
        (86400, {"type": "ephemeral", "ttl": "1h"}),
    ],
)
async def test_cache_ttl_maps_onto_a_lifetime_claude_offers(
    ttl_seconds, expected_cache_control
):
  """Claude serves five minutes or an hour; a shorter ask gets five minutes."""
  kwargs = await _sent_anthropic_kwargs(
      _cache_test_request(
          cache_config=ContextCacheConfig(ttl_seconds=ttl_seconds)
      )
  )

  assert kwargs["system"][0]["cache_control"] == expected_cache_control


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "trailing_part,expected_block_type",
    [
        (types.Part(text="reasoning", thought=True), "thinking"),
        (
            types.Part(thought=True, thought_signature=b"opaque"),
            "redacted_thinking",
        ),
    ],
)
async def test_cache_breakpoint_skips_a_reasoning_block(
    trailing_part, expected_block_type
):
  """Claude rejects a breakpoint on a reasoning block, so it moves back one."""
  request = _cache_test_request(
      contents=[
          Content(role="user", parts=[Part.from_text(text="Question")]),
          Content(
              role="model",
              parts=[Part.from_text(text="Answer"), trailing_part],
          ),
      ]
  )

  kwargs = await _sent_anthropic_kwargs(request)

  blocks = kwargs["messages"][1]["content"]
  assert blocks[-1]["type"] == expected_block_type
  assert "cache_control" not in blocks[-1]
  assert blocks[-2]["cache_control"] == _EPHEMERAL
  assert "cache_control" not in kwargs["messages"][-1]["content"][0]


@pytest.mark.asyncio
async def test_cache_breakpoint_skips_a_turn_left_with_no_blocks():
  """An assistant turn holding only an image is dropped, so it cannot carry one.

  It used to be sent as a message with empty content, which Anthropic rejects;
  the turn is now left out of the request entirely.
  """
  request = _cache_test_request(
      contents=[
          Content(role="user", parts=[Part.from_text(text="Question")]),
          Content(
              role="model",
              parts=[
                  Part.from_bytes(data=b"not-a-real-png", mime_type="image/png")
              ],
          ),
      ]
  )

  kwargs = await _sent_anthropic_kwargs(request)

  assert [m["role"] for m in kwargs["messages"]] == ["user"]
  assert all(m["content"] for m in kwargs["messages"])
  assert _breakpoints(kwargs) == {
      "system[0]": _EPHEMERAL,
      "tools[1]": _EPHEMERAL,
      "messages[0][0]": _EPHEMERAL,
  }


_HAIKU_USER = Content(role="user", parts=[Part.from_text(text="Write a haiku")])
_HAIKU_MODEL = Content(
    role="model", parts=[Part.from_text(text="An old silent pond")]
)
_CONTINUE_TEXT = (
    "Continue processing previous requests as instructed."
    " Exit or provide a summary if no more outputs are needed."
)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "contents,expected_roles,expected_text",
    [
        pytest.param(
            [_HAIKU_USER, _HAIKU_MODEL],
            ["user", "assistant", "user"],
            _CONTINUE_TEXT,
            id="ends_on_assistant",
        ),
        pytest.param(
            [_HAIKU_USER, _HAIKU_MODEL, Content(role="user", parts=[])],
            ["user", "assistant", "user"],
            _CONTINUE_TEXT,
            id="trailing_user_turn_dropped",
        ),
        pytest.param(
            [],
            ["user"],
            "Handle the requests as specified in the System Instruction.",
            id="no_contents",
        ),
        pytest.param(
            [_HAIKU_USER],
            ["user"],
            "Write a haiku",
            id="ends_on_user",
        ),
    ],
)
async def test_request_ends_on_a_user_turn(
    contents, expected_roles, expected_text, stream
):
  """Claude reads a trailing assistant turn as prefill, which 4.6+ rejects."""
  request = LlmRequest(model="claude-sonnet-4-20250514", contents=contents)

  kwargs = await _sent_anthropic_kwargs(request, stream=stream)

  assert [m["role"] for m in kwargs["messages"]] == expected_roles
  assert kwargs["messages"][-1]["content"] == [
      {"type": "text", "text": expected_text}
  ]


@pytest.mark.asyncio
async def test_cache_config_below_min_tokens_sends_no_breakpoints():
  """A prompt the app called too small to cache is sent unmarked."""
  request = _cache_test_request(
      cache_config=ContextCacheConfig(min_tokens=5000)
  )
  request.cacheable_contents_token_count = 4999

  kwargs = await _sent_anthropic_kwargs(request)

  assert kwargs["system"] == "You are a helpful assistant"
  assert _breakpoints(kwargs) == {}


@pytest.mark.asyncio
async def test_cache_config_at_min_tokens_sends_breakpoints():
  """Reaching the configured minimum is enough to start caching."""
  request = _cache_test_request(
      cache_config=ContextCacheConfig(min_tokens=5000)
  )
  request.cacheable_contents_token_count = 5000

  kwargs = await _sent_anthropic_kwargs(request)

  assert _breakpoints(kwargs) == {
      "system[0]": _EPHEMERAL,
      "tools[1]": _EPHEMERAL,
      "messages[2][0]": _EPHEMERAL,
  }


@pytest.mark.asyncio
async def test_cache_config_marks_the_first_turn_of_a_session():
  """No previous token count is known yet, and marking still costs nothing."""
  request = _cache_test_request()
  assert request.cacheable_contents_token_count is None

  kwargs = await _sent_anthropic_kwargs(request)

  assert _breakpoints(kwargs) == {
      "system[0]": _EPHEMERAL,
      "tools[1]": _EPHEMERAL,
      "messages[2][0]": _EPHEMERAL,
  }


def _get_weather(city: str) -> str:
  """Returns the weather for a city."""
  return f"Sunny in {city}"


def _get_time(city: str) -> str:
  """Returns the time in a city."""
  return f"Noon in {city}"


def _tool_choice_request(
    function_calling_config: types.FunctionCallingConfig | None,
    thinking_budget: int | None = None,
) -> LlmRequest:
  """A request with two tools, as an agent's flow builds it."""
  llm_request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="Paris?")])],
      config=types.GenerateContentConfig(
          tool_config=(
              types.ToolConfig(function_calling_config=function_calling_config)
              if function_calling_config
              else None
          ),
          thinking_config=(
              types.ThinkingConfig(thinking_budget=thinking_budget)
              if thinking_budget is not None
              else None
          ),
      ),
  )
  llm_request.append_tools(
      [FunctionTool(func=_get_weather), FunctionTool(func=_get_time)]
  )
  return llm_request


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("function_calling_config", "expected_tool_choice"),
    [
        (None, {"type": "auto"}),
        (types.FunctionCallingConfig(mode="AUTO"), {"type": "auto"}),
        (types.FunctionCallingConfig(mode="NONE"), {"type": "none"}),
        (types.FunctionCallingConfig(mode="ANY"), {"type": "any"}),
        (
            types.FunctionCallingConfig(
                mode="ANY", allowed_function_names=["_get_weather"]
            ),
            {"type": "tool", "name": "_get_weather"},
        ),
        # Claude's tool_choice cannot name a subset of several tools.
        (
            types.FunctionCallingConfig(
                mode="ANY",
                allowed_function_names=["_get_weather", "_get_time"],
            ),
            {"type": "any"},
        ),
        (types.FunctionCallingConfig(mode="VALIDATED"), {"type": "auto"}),
    ],
)
@pytest.mark.asyncio
async def test_tool_config_mode_reaches_claude_tool_choice(
    function_calling_config, expected_tool_choice, stream
):
  """The function calling mode an agent configures is the one Claude gets."""
  kwargs = await _sent_anthropic_kwargs(
      _tool_choice_request(function_calling_config), stream=stream
  )

  assert [tool["name"] for tool in kwargs["tools"]] == [
      "_get_weather",
      "_get_time",
  ]
  assert kwargs["tool_choice"] == expected_tool_choice


@pytest.mark.parametrize(
    "function_calling_config",
    [
        types.FunctionCallingConfig(mode="ANY"),
        types.FunctionCallingConfig(
            mode="ANY", allowed_function_names=["_get_weather"]
        ),
    ],
)
@pytest.mark.asyncio
async def test_forced_tool_choice_with_manual_thinking_falls_back_to_auto(
    function_calling_config,
):
  """Claude rejects forced tool use with manual thinking, so it is offered."""
  kwargs = await _sent_anthropic_kwargs(
      _tool_choice_request(function_calling_config, thinking_budget=2048)
  )

  assert kwargs["thinking"]["type"] == "enabled"
  assert kwargs["tool_choice"] == {"type": "auto"}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "model",
    [
        "claude-opus-5-5",
        "claude-sonnet-5-5",
        "claude-fable-5-1",
        "claude-fable-5-2",
        "claude-mythos-5-1",
        "claude-mythos-5-2",
    ],
)
@pytest.mark.parametrize(
    "function_calling_config",
    [
        types.FunctionCallingConfig(mode="ANY"),
        types.FunctionCallingConfig(
            mode="ANY", allowed_function_names=["_get_weather"]
        ),
    ],
)
@pytest.mark.asyncio
async def test_forced_tool_choice_falls_back_to_auto_where_the_model_rejects_it(
    function_calling_config, model, stream
):
  """These models reject tool_choice any and tool, so the tools are offered."""
  llm_request = _tool_choice_request(function_calling_config)
  llm_request.model = model

  kwargs = await _sent_anthropic_kwargs(llm_request, stream=stream)

  assert [tool["name"] for tool in kwargs["tools"]] == [
      "_get_weather",
      "_get_time",
  ]
  assert kwargs["tool_choice"] == {"type": "auto"}


@pytest.mark.parametrize(
    "model", ["claude-opus-5", "claude-sonnet-5", "claude-haiku-5-5"]
)
@pytest.mark.asyncio
async def test_forced_tool_choice_is_kept_where_the_model_accepts_it(model):
  """Models that accept forced tool use still get the configured mode."""
  llm_request = _tool_choice_request(
      types.FunctionCallingConfig(
          mode="ANY", allowed_function_names=["_get_weather"]
      )
  )
  llm_request.model = model

  kwargs = await _sent_anthropic_kwargs(llm_request)

  assert kwargs["tool_choice"] == {"type": "tool", "name": "_get_weather"}


@pytest.mark.parametrize(
    "mode,expected", [("NONE", {"type": "none"}), ("AUTO", {"type": "auto"})]
)
@pytest.mark.asyncio
async def test_unforced_tool_choice_is_unchanged_where_forcing_is_rejected(
    mode, expected
):
  """Only forced modes change on these models."""
  llm_request = _tool_choice_request(types.FunctionCallingConfig(mode=mode))
  llm_request.model = "claude-sonnet-5-5"

  kwargs = await _sent_anthropic_kwargs(llm_request)

  assert kwargs["tool_choice"] == expected


@pytest.mark.asyncio
async def test_forced_tool_choice_is_kept_with_adaptive_thinking():
  """Claude accepts forced tool use with adaptive thinking."""
  kwargs = await _sent_anthropic_kwargs(
      _tool_choice_request(
          types.FunctionCallingConfig(mode="ANY"), thinking_budget=-1
      )
  )

  assert kwargs["thinking"]["type"] == "adaptive"
  assert kwargs["tool_choice"] == {"type": "any"}


@pytest.mark.asyncio
async def test_forced_tool_choice_is_kept_with_effort():
  """Claude accepts forced tool use alongside effort."""
  llm_request = _tool_choice_request(types.FunctionCallingConfig(mode="ANY"))
  llm_request.config = AnthropicGenerateContentConfig(
      **llm_request.config.model_dump(exclude_none=True), effort="high"
  )

  kwargs = await _sent_anthropic_kwargs(llm_request)

  assert kwargs["output_config"] == {"effort": "high"}
  assert kwargs["tool_choice"] == {"type": "any"}


@pytest.mark.asyncio
async def test_tool_config_none_mode_is_kept_with_thinking():
  """Claude accepts tool_choice none alongside thinking."""
  kwargs = await _sent_anthropic_kwargs(
      _tool_choice_request(
          types.FunctionCallingConfig(mode="NONE"), thinking_budget=2048
      )
  )

  assert kwargs["tool_choice"] == {"type": "none"}


def _cached_message_indices(messages) -> list[int]:
  return [
      i
      for i, msg in enumerate(messages)
      if any("cache_control" in block for block in msg["content"])
  ]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "contents,expected_roles,expected_tail,expected_cached",
    [
        pytest.param(
            [
                Content(role="user", parts=[Part.from_text(text="Start")]),
                Content(role="model", parts=[Part.from_text(text="iter_done")]),
            ],
            ["user", "assistant", "user", "user"],
            "Continue processing",
            [1],
            id="after_model",
        ),
        pytest.param(
            [], ["user", "user"], "Handle the requests", [], id="transient_only"
        ),
        pytest.param(
            [
                Content(role="user", parts=[Part.from_text(text="Turn 1")]),
                Content(role="model", parts=[Part.from_text(text="Reply 1")]),
                Content(role="user", parts=[Part.from_text(text="Turn 2")]),
            ],
            ["user", "assistant", "user", "user"],
            "Turn 2",
            [1],
            id="mid_conversation",
        ),
    ],
)
@pytest.mark.asyncio
async def test_transient_content_continuation_and_cache_breakpoints(
    stream, contents, expected_roles, expected_tail, expected_cached
):
  llm_request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=list(contents),
      cache_config=ContextCacheConfig(),
  )
  llm_request._insert_transient_user_content(
      [Content(role="user", parts=[Part.from_text(text="dynamic instruction")])]
  )

  kwargs = await _sent_anthropic_kwargs(llm_request, stream=stream)

  messages = kwargs["messages"]
  assert [m["role"] for m in messages] == expected_roles
  assert expected_tail in messages[-1]["content"][0]["text"]
  assert _cached_message_indices(messages) == expected_cached


@pytest.mark.asyncio
async def test_static_instruction_prefix_keeps_cache_breakpoint_on_conversation():
  llm_request = LlmRequest(
      model="claude-sonnet-4-20250514",
      cache_config=ContextCacheConfig(),
  )
  static_prefix = llm_request.append_instructions(
      Content(
          parts=[
              Part(
                  inline_data=types.Blob(
                      mime_type="application/pdf", data=b"%PDF-1.4 static"
                  )
              )
          ]
      )
  )
  llm_request.contents = [
      Content(role="user", parts=[Part.from_text(text="Turn 1")]),
      Content(role="model", parts=[Part.from_text(text="Reply 1")]),
      Content(role="user", parts=[Part.from_text(text="Turn 2")]),
  ]
  llm_request._insert_transient_user_content(static_prefix)

  messages = (await _sent_anthropic_kwargs(llm_request))["messages"]
  assert _cached_message_indices(messages) == [3]

  llm_request._insert_transient_user_content(
      [Content(role="user", parts=[Part.from_text(text="dynamic instruction")])]
  )
  messages_with_dynamic = (await _sent_anthropic_kwargs(llm_request))[
      "messages"
  ]
  assert _cached_message_indices(messages_with_dynamic) == [2]


@pytest.mark.asyncio
async def test_transient_assistant_tail_still_appends_user_turn_and_fixed_sig_subclass():
  trailing_model = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[
          Content(role="user", parts=[Part.from_text(text="Hi")]),
          Content(
              role="model",
              parts=[Part.from_function_call(name="tool", args={})],
          ),
          Content(
              role="user",
              parts=[Part.from_function_response(name="tool", response={})],
          ),
      ],
  )
  trailing_model._insert_transient_user_content(
      [Content(role="model", parts=[Part.from_text(text="prefill")])]
  )
  messages = (await _sent_anthropic_kwargs(trailing_model))["messages"]
  assert [m["role"] for m in messages] == [
      "user",
      "assistant",
      "user",
      "assistant",
      "user",
  ]

  class _FixedSigAnthropic(AnthropicLlm):

    def _build_anthropic_kwargs(
        self, llm_request, messages, tools, tool_choice, thinking
    ):
      return super()._build_anthropic_kwargs(
          llm_request, messages, tools, tool_choice, thinking
      )

    async def _generate_content_streaming(
        self,
        llm_request,
        messages,
        tools,
        tool_choice,
        thinking=NOT_GIVEN,
        *,
        output_schema_tool=None,
    ):
      async for r in super()._generate_content_streaming(
          llm_request,
          messages,
          tools,
          tool_choice,
          thinking,
          output_schema_tool=output_schema_tool,
      ):
        yield r

  llm = _FixedSigAnthropic(model="claude-sonnet-4-20250514")
  plain = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="Hi")])],
  )
  for stream, result in (
      (False, _cache_test_message()),
      (True, _make_mock_stream_events([])),
  ):
    mock_client = mock.Mock(spec=["messages"])
    mock_client.messages = mock.Mock(spec=["create"])
    mock_client.messages.create = AsyncMock(return_value=result)
    with mock.patch.object(llm, "_anthropic_client", mock_client):
      _ = [r async for r in llm.generate_content_async(plain, stream=stream)]
    assert mock_client.messages.create.called


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("llm_cls", "model", "client_cls"),
    [
        (AnthropicLlm, "claude-sonnet-4-20250514", AsyncAnthropic),
        (Claude, "claude-sonnet-4@20250514", AsyncAnthropicVertex),
    ],
)
async def test_forwards_http_options_headers_and_timeout(
    generate_content_response, llm_cls, model, client_cls
):
  """http_options headers and timeout (ms -> s) reach messages.create."""
  mock_client = mock.MagicMock(spec=client_cls)
  mock_client.messages = mock.MagicMock()
  mock_client.messages.create = mock.AsyncMock(
      return_value=generate_content_response
  )
  llm = llm_cls(model=model)

  llm_request = LlmRequest(
      model=model,
      contents=[
          types.Content(role="user", parts=[types.Part.from_text(text="Hello")])
      ],
      config=types.GenerateContentConfig(
          http_options=types.HttpOptions(
              headers={"x-request-id": "abc123", "User-Agent": "my-app/1.0"},
              timeout=500,
          )
      ),
  )

  with mock.patch.object(llm, "_anthropic_client", mock_client):
    async for _ in llm.generate_content_async(llm_request):
      pass

  _, kwargs = mock_client.messages.create.call_args
  if client_cls is AsyncAnthropicVertex:
    tracking = get_tracking_headers()
    assert kwargs["extra_headers"] == {
        "x-request-id": "abc123",
        "user-agent": f"{tracking['user-agent']} my-app/1.0",
        "x-goog-api-client": tracking["x-goog-api-client"],
    }
  else:
    assert kwargs["extra_headers"] == {
        "x-request-id": "abc123",
        "User-Agent": "my-app/1.0",
    }
  assert kwargs["timeout"] == 0.5


@pytest.mark.asyncio
async def test_http_options_extra_body_merges_with_sampling_extra_body(
    generate_content_response,
):
  """http_options.extra_body is merged with the sampling extra_body."""
  mock_client = mock.MagicMock()
  mock_client.messages.create = mock.AsyncMock(
      return_value=generate_content_response
  )
  llm = AnthropicLlm(model="claude-3-5-sonnet-20241022")

  llm_request = LlmRequest(
      model="claude-3-5-sonnet-20241022",
      contents=[
          types.Content(role="user", parts=[types.Part.from_text(text="Hello")])
      ],
      config=types.GenerateContentConfig(
          temperature=0.3,
          top_p=0.9,
          http_options=types.HttpOptions(
              extra_body={"custom_flag": True},
          ),
      ),
  )

  with (
      mock.patch.object(llm, "_get_anthropic_client", return_value=mock_client),
      mock.patch.object(
          anthropic_llm, "_client_rejects_sampling", return_value=False
      ),
  ):
    async for _ in llm.generate_content_async(llm_request):
      pass

  _, kwargs = mock_client.messages.create.call_args
  assert kwargs["extra_body"] == {
      "temperature": 0.3,
      "top_p": 0.9,
      "custom_flag": True,
  }


@pytest.mark.asyncio
async def test_streaming_forwards_http_options_headers_and_timeout():
  """The streaming path forwards http_options headers and timeout too."""
  mock_client = MagicMock()
  mock_client.messages.create = AsyncMock(
      return_value=_make_mock_stream_events([])
  )
  llm = AnthropicLlm(model="claude-sonnet-4-20250514")
  llm_request = LlmRequest(
      model="claude-sonnet-4-20250514",
      contents=[Content(role="user", parts=[Part.from_text(text="Hi")])],
      config=types.GenerateContentConfig(
          http_options=types.HttpOptions(
              headers={"x-request-id": "stream-789"},
              timeout=2000,
          )
      ),
  )

  with mock.patch.object(llm, "_anthropic_client", mock_client):
    _ = [r async for r in llm.generate_content_async(llm_request, stream=True)]

  _, kwargs = mock_client.messages.create.call_args
  assert kwargs["stream"] is True
  assert kwargs["extra_headers"] == {"x-request-id": "stream-789"}
  assert kwargs["timeout"] == 2.0
