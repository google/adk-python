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

from unittest.mock import MagicMock

from google.adk.events.event_actions import EventActions
from google.adk.integrations.langchain import LangchainTool
from google.adk.tools.tool_configs import ToolArgsConfig
from langchain_core.tools import tool
from langchain_core.tools import ToolException
from langchain_core.tools.structured import StructuredTool
from pydantic import BaseModel
import pytest


@tool
async def async_add_with_annotation(x, y) -> int:
  """Adds two numbers"""
  return x + y


@tool
def sync_add_with_annotation(x, y) -> int:
  """Adds two numbers"""
  return x + y


@tool(return_direct=True)
def direct_add(x, y) -> int:
  """Adds two numbers"""
  return x + y


@tool(return_direct=True)
def direct_payload_with_error_key(x) -> dict:
  """Returns a payload that carries a falsy error key"""
  return {"error": None, "value": x}


async def async_add(x, y) -> int:
  return x + y


def sync_add(x, y) -> int:
  return x + y


class AddSchema(BaseModel):
  x: int
  y: int


test_langchain_async_add_tool = StructuredTool.from_function(
    async_add,
    name="add",
    description="Adds two numbers",
    args_schema=AddSchema,
)

test_langchain_sync_add_tool = StructuredTool.from_function(
    sync_add,
    name="add",
    description="Adds two numbers",
    args_schema=AddSchema,
)


@pytest.mark.asyncio
async def test_raw_async_function_works():
  """Test that passing a raw async function to LangchainTool works correctly."""
  langchain_tool = LangchainTool(tool=test_langchain_async_add_tool)
  result = await langchain_tool.run_async(
      args={"x": 1, "y": 3}, tool_context=MagicMock()
  )
  assert result == 4


@pytest.mark.asyncio
async def test_raw_sync_function_works():
  """Test that passing a raw sync function to LangchainTool works correctly."""
  langchain_tool = LangchainTool(tool=test_langchain_sync_add_tool)
  result = await langchain_tool.run_async(
      args={"x": 1, "y": 3}, tool_context=MagicMock()
  )
  assert result == 4


@pytest.mark.asyncio
async def test_raw_async_function_with_annotation_works():
  """Test that passing a raw async function to LangchainTool works correctly."""
  langchain_tool = LangchainTool(tool=async_add_with_annotation)
  result = await langchain_tool.run_async(
      args={"x": 1, "y": 3}, tool_context=MagicMock()
  )
  assert result == 4


@pytest.mark.asyncio
async def test_raw_sync_function_with_annotation_works():
  """Test that passing a raw sync function to LangchainTool works correctly."""
  langchain_tool = LangchainTool(tool=sync_add_with_annotation)
  result = await langchain_tool.run_async(
      args={"x": 1, "y": 3}, tool_context=MagicMock()
  )
  assert result == 4


@pytest.mark.asyncio
async def test_structured_tool_subclass_without_func_uses_run():
  """A StructuredTool subclass that overrides _run runs through _run."""

  class AddTool(StructuredTool):

    def _run(self, x: int, y: int) -> int:
      return x + y

  langchain_tool = LangchainTool(
      tool=AddTool(name="add", description="Adds", args_schema=AddSchema)
  )
  result = await langchain_tool.run_async(
      args={"x": 1, "y": 3}, tool_context=MagicMock()
  )
  assert result == 4


def test_plain_structured_tool_without_func_raises():
  """A plain StructuredTool has no runnable function, so it is rejected."""
  tool = StructuredTool(name="add", description="Adds", args_schema=AddSchema)

  with pytest.raises(ValueError, match="must have a func"):
    LangchainTool(tool=tool)


@pytest.mark.asyncio
async def test_return_direct_sets_skip_summarization():
  """A tool with return_direct=True skips summarization on run."""
  langchain_tool = LangchainTool(tool=direct_add)
  assert langchain_tool._return_direct is True

  tool_context = MagicMock()
  tool_context.actions = EventActions()
  result = await langchain_tool.run_async(
      args={"x": 1, "y": 2}, tool_context=tool_context
  )

  assert result == 3
  assert tool_context.actions.skip_summarization is True


@pytest.mark.asyncio
async def test_return_direct_leaves_skip_summarization_on_error():
  """A missing-argument error stays summarizable so the model can retry."""
  langchain_tool = LangchainTool(tool=direct_add)

  tool_context = MagicMock()
  tool_context.actions = EventActions()
  result = await langchain_tool.run_async(
      args={"x": 1}, tool_context=tool_context
  )

  assert "error" in result
  assert tool_context.actions.skip_summarization is None


@pytest.mark.asyncio
async def test_return_direct_skips_summarization_for_falsy_error_key():
  """A payload whose error key is falsy is a real result, not an error."""
  langchain_tool = LangchainTool(tool=direct_payload_with_error_key)

  tool_context = MagicMock()
  tool_context.actions = EventActions()
  result = await langchain_tool.run_async(
      args={"x": 1}, tool_context=tool_context
  )

  assert result == {"error": None, "value": 1}
  assert tool_context.actions.skip_summarization is True


@pytest.mark.asyncio
async def test_return_direct_default_false_leaves_skip_summarization():
  """A tool without return_direct does not touch skip_summarization."""
  langchain_tool = LangchainTool(tool=test_langchain_sync_add_tool)
  assert langchain_tool._return_direct is False

  tool_context = MagicMock()
  tool_context.actions = EventActions()
  result = await langchain_tool.run_async(
      args={"x": 1, "y": 3}, tool_context=tool_context
  )

  assert result == 4
  assert tool_context.actions.skip_summarization is None


def test_from_config_keeps_the_tool_name_and_description():
  """Options a config leaves out keep the wrapped tool's own metadata."""
  config = ToolArgsConfig(tool=f"{__name__}.sync_add_with_annotation")

  langchain_tool = LangchainTool.from_config(config, "")

  assert langchain_tool.name == "sync_add_with_annotation"
  assert langchain_tool.description == "Adds two numbers"


def test_from_config_overrides_only_the_name_it_sets():
  """A config that sets only a name keeps the tool's description."""
  config = ToolArgsConfig(
      tool=f"{__name__}.sync_add_with_annotation", name="adder"
  )

  langchain_tool = LangchainTool.from_config(config, "")

  assert langchain_tool.name == "adder"
  assert langchain_tool.description == "Adds two numbers"


def test_from_config_overrides_only_the_description_it_sets():
  """A config that sets only a description keeps the tool's name."""
  config = ToolArgsConfig(
      tool=f"{__name__}.sync_add_with_annotation", description="Adds"
  )

  langchain_tool = LangchainTool.from_config(config, "")

  assert langchain_tool.name == "sync_add_with_annotation"
  assert langchain_tool.description == "Adds"


@pytest.mark.asyncio
async def test_content_and_artifact_returns_only_content():
  """A content_and_artifact tool returns the content, not the artifact."""

  @tool(response_format="content_and_artifact")
  def retrieve(query: str):
    """Retrieve documents."""
    docs = [{"id": i, "text": f"chunk {i}"} for i in range(2)]
    return f"Found {len(docs)} docs for {query}", docs

  langchain_tool = LangchainTool(tool=retrieve)

  result = await langchain_tool.run_async(
      args={"query": "adk"}, tool_context=MagicMock()
  )

  assert result == "Found 2 docs for adk"


@pytest.mark.asyncio
async def test_handle_tool_error_returns_error_text():
  """A handled ToolException comes back as text instead of raising."""

  def get_order(order_id: str) -> str:
    raise ToolException(f"order {order_id} not found")

  order = StructuredTool.from_function(
      get_order,
      name="get_order",
      description="Get an order",
      handle_tool_error=True,
  )
  langchain_tool = LangchainTool(tool=order)

  result = await langchain_tool.run_async(
      args={"order_id": "A1"}, tool_context=MagicMock()
  )

  assert result == "order A1 not found"


@pytest.mark.asyncio
async def test_args_schema_default_is_applied_when_omitted():
  """A schema default fills an argument the model leaves out."""

  class SearchInput(BaseModel):
    query: str
    k: int = 5

  def search(query: str, k: int) -> str:
    return f"top {k} for {query}"

  search_tool = StructuredTool.from_function(
      search,
      name="search",
      description="Search",
      args_schema=SearchInput,
  )
  langchain_tool = LangchainTool(tool=search_tool)
  declaration = langchain_tool._get_declaration()

  assert declaration.parameters.required == ["query"]

  result = await langchain_tool.run_async(
      args={"query": "adk"}, tool_context=MagicMock()
  )

  assert result == "top 5 for adk"


@pytest.mark.asyncio
async def test_missing_required_arg_stays_retryable_error():
  """Omitting a required schema field returns an error dict, not an exception."""

  class SearchInput(BaseModel):
    query: str
    k: int = 5

  def search(query: str, k: int) -> str:
    return f"top {k} for {query}"

  search_tool = StructuredTool.from_function(
      search,
      name="search",
      description="Search",
      args_schema=SearchInput,
  )
  langchain_tool = LangchainTool(tool=search_tool)

  result = await langchain_tool.run_async(args={}, tool_context=MagicMock())

  assert result == {
      "error": (
          "Invoking `search()` failed as the following mandatory input"
          " parameters are not present:\nquery\nYou could retry calling this"
          " tool, but it is IMPORTANT for you to provide all the mandatory"
          " parameters."
      )
  }
