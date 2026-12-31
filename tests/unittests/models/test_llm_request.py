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

"""Tests for LlmRequest functionality."""

import asyncio
import logging
from types import SimpleNamespace
from unittest import mock

from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.sequential_agent import SequentialAgent
from google.adk.models._transient_user_content import append_tool_content
from google.adk.models._transient_user_content import is_tool_appended_content
from google.adk.models.llm_request import _is_transient_user_content
from google.adk.models.llm_request import _last_non_transient_content
from google.adk.models.llm_request import LlmRequest
from google.adk.plugins.global_instruction_plugin import GlobalInstructionPlugin
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.sessions.session import Session
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types
import pytest


def dummy_tool(query: str) -> str:
  """A dummy tool for testing."""
  return f'Searched for: {query}'


def test_append_tools_with_none_config_tools():
  """Test that append_tools initializes config.tools when it's None."""
  request = LlmRequest()

  # Initially config.tools should be None
  assert request.config.tools is None

  # Create a tool to append
  tool = FunctionTool(func=dummy_tool)

  # This should not raise an AttributeError
  request.append_tools([tool])

  # Now config.tools should be initialized and contain the tool
  assert request.config.tools is not None
  assert len(request.config.tools) == 1
  assert len(request.config.tools[0].function_declarations) == 1
  assert request.config.tools[0].function_declarations[0].name == 'dummy_tool'

  # Tool should also be in tools_dict
  assert 'dummy_tool' in request.tools_dict
  assert request.tools_dict['dummy_tool'] == tool


def test_append_tools_with_existing_tools():
  """Test that append_tools works correctly when config.tools already exists."""
  request = LlmRequest()

  # Pre-initialize config.tools with an existing tool
  existing_declaration = types.FunctionDeclaration(
      name='existing_tool', description='An existing tool', parameters={}
  )
  request.config.tools = [
      types.Tool(function_declarations=[existing_declaration])
  ]

  # Create a new tool to append
  tool = FunctionTool(func=dummy_tool)

  # Append the new tool
  request.append_tools([tool])

  # Should still have 1 tool but now with 2 function declarations
  assert len(request.config.tools) == 1
  assert len(request.config.tools[0].function_declarations) == 2

  # Verify both declarations are present
  decl_names = {
      decl.name for decl in request.config.tools[0].function_declarations
  }
  assert decl_names == {'existing_tool', 'dummy_tool'}


def test_append_tools_empty_list():
  """Test that append_tools handles empty list correctly."""
  request = LlmRequest()

  # This should not modify anything
  request.append_tools([])

  # config.tools should still be None
  assert request.config.tools is None
  assert len(request.tools_dict) == 0


def test_append_tools_tool_with_no_declaration():
  """Test append_tools with a BaseTool that returns None from _get_declaration."""
  from google.adk.tools.base_tool import BaseTool

  request = LlmRequest()

  # Create a mock tool that inherits from BaseTool and returns None for declaration
  class NoDeclarationTool(BaseTool):

    def __init__(self):
      super().__init__(
          name='no_decl_tool', description='A tool with no declaration'
      )

    def _get_declaration(self):
      return None

  tool = NoDeclarationTool()

  # This should not add anything to config.tools but should handle gracefully
  request.append_tools([tool])

  # config.tools should still be None since no declarations were added
  assert request.config.tools is None
  # tools_dict should be empty since no valid declaration
  assert len(request.tools_dict) == 0


def test_append_tools_consolidates_declarations_in_single_tool():
  """Test that append_tools puts all function declarations in a single Tool."""
  request = LlmRequest()

  # Create multiple tools
  tool1 = FunctionTool(func=dummy_tool)

  def another_tool(param: str) -> str:
    return f'Another: {param}'

  def third_tool(value: int) -> int:
    return value * 2

  tool2 = FunctionTool(func=another_tool)
  tool3 = FunctionTool(func=third_tool)

  # Append all tools at once
  request.append_tools([tool1, tool2, tool3])

  # Should have exactly 1 Tool with 3 function declarations
  assert len(request.config.tools) == 1
  assert len(request.config.tools[0].function_declarations) == 3

  # Verify all tools are in tools_dict
  assert len(request.tools_dict) == 3
  assert 'dummy_tool' in request.tools_dict
  assert 'another_tool' in request.tools_dict
  assert 'third_tool' in request.tools_dict


def test_append_instructions_with_string_list():
  """Test that append_instructions works with list of strings (existing behavior)."""
  request = LlmRequest()

  # Initially system_instruction should be None
  assert request.config.system_instruction is None

  # Append first set of instructions
  request.append_instructions(['First instruction', 'Second instruction'])

  # Should be joined with double newlines
  expected = 'First instruction\n\nSecond instruction'
  assert request.config.system_instruction == expected
  assert len(request.contents) == 0


def test_append_instructions_with_string_list_multiple_calls():
  """Test multiple calls to append_instructions with string lists."""
  request = LlmRequest()

  # First call
  request.append_instructions(['First instruction'])
  assert request.config.system_instruction == 'First instruction'

  # Second call should append with double newlines
  request.append_instructions(['Second instruction', 'Third instruction'])
  expected = 'First instruction\n\nSecond instruction\n\nThird instruction'
  assert request.config.system_instruction == expected


def test_append_instructions_empty_string_list():
  """Test append_instructions with empty list of strings."""
  request = LlmRequest()

  # Empty list should not modify anything
  request.append_instructions([])

  assert request.config.system_instruction is None
  assert len(request.contents) == 0


def test_append_instructions_content_without_parts_is_noop():
  """An SDK Content with omitted parts is an empty instruction."""
  request = LlmRequest()

  user_contents = request.append_instructions(types.Content(role='user'))

  assert user_contents == []
  assert request.config.system_instruction is None
  assert request.contents == []


def test_append_instructions_invalid_input():
  """Test append_instructions with invalid input types."""
  request = LlmRequest()

  # Test with invalid types
  with pytest.raises(
      TypeError,
      match=r'instructions must be list\[str\] or types.Content, got str\.',
  ):
    request.append_instructions('single string')  # Should be list[str]

  with pytest.raises(
      TypeError,
      match=r'instructions must be list\[str\] or types.Content, got int\.',
  ):
    request.append_instructions(123)  # Invalid type

  with pytest.raises(
      TypeError,
      match=r'instructions must be list\[str\] or types.Content, got list\.',
  ):
    request.append_instructions(
        ['valid string', 123]
    )  # Mixed valid/invalid in list

  with pytest.raises(
      TypeError,
      match=r'instructions must be list\[str\] or types.Content, got dict\.',
  ):
    request.append_instructions({'instruction': 'test'})


def test_append_instructions_content_preserves_role_and_parts():
  """Test that Content objects have text extracted regardless of role or parts."""
  request = LlmRequest()

  # Create Content with specific role and parts
  content = types.Content(
      role='system',  # Different role
      parts=[
          types.Part(text='System instruction'),
          types.Part(text='Additional system part'),
      ],
  )

  request.append_instructions(content)

  # Text should be extracted and concatenated to system_instruction string
  assert len(request.contents) == 0
  assert (
      request.config.system_instruction
      == 'System instruction\n\nAdditional system part'
  )


async def _create_tool_context() -> ToolContext:
  """Helper to create a ToolContext for testing."""
  session_service = InMemorySessionService()
  session = await session_service.create_session(
      app_name='test_app', user_id='test_user'
  )
  agent = SequentialAgent(name='test_agent')
  invocation_context = InvocationContext(
      invocation_id='invocation_id',
      agent=agent,
      session=session,
      session_service=session_service,
  )
  return ToolContext(invocation_context)


class _MockTool(BaseTool):
  """Mock tool for testing process_llm_request behavior."""

  def __init__(self, name: str):
    super().__init__(name=name, description=f'Mock tool {name}')

  def _get_declaration(self) -> types.FunctionDeclaration | None:
    return types.FunctionDeclaration(
        name=self.name,
        description=self.description,
        parameters=types.Schema(type=types.Type.STRING, title='param'),
    )


@pytest.mark.asyncio
async def test_process_llm_request_consolidates_declarations_in_single_tool():
  """Test that multiple process_llm_request calls consolidate in single Tool."""
  request = LlmRequest()
  tool_context = await _create_tool_context()

  # Create multiple tools
  tool1 = _MockTool('tool1')
  tool2 = _MockTool('tool2')
  tool3 = _MockTool('tool3')

  # Process each tool individually (simulating what happens in real usage)
  await tool1.process_llm_request(
      tool_context=tool_context, llm_request=request
  )
  await tool2.process_llm_request(
      tool_context=tool_context, llm_request=request
  )
  await tool3.process_llm_request(
      tool_context=tool_context, llm_request=request
  )

  # Should have exactly 1 Tool with 3 function declarations
  assert len(request.config.tools) == 1
  assert len(request.config.tools[0].function_declarations) == 3

  # Verify all function declaration names
  decl_names = [
      decl.name for decl in request.config.tools[0].function_declarations
  ]
  assert 'tool1' in decl_names
  assert 'tool2' in decl_names
  assert 'tool3' in decl_names

  # Verify all tools are in tools_dict
  assert len(request.tools_dict) == 3
  assert 'tool1' in request.tools_dict
  assert 'tool2' in request.tools_dict
  assert 'tool3' in request.tools_dict


@pytest.mark.asyncio
async def test_append_tools_and_process_llm_request_consistent_behavior():
  """Test that append_tools and process_llm_request produce same structure."""
  tool_context = await _create_tool_context()

  # Test 1: Using append_tools
  request1 = LlmRequest()
  tool1 = _MockTool('tool1')
  tool2 = _MockTool('tool2')
  tool3 = _MockTool('tool3')
  request1.append_tools([tool1, tool2, tool3])

  # Test 2: Using process_llm_request
  request2 = LlmRequest()
  tool4 = _MockTool('tool1')  # Same names for comparison
  tool5 = _MockTool('tool2')
  tool6 = _MockTool('tool3')
  await tool4.process_llm_request(
      tool_context=tool_context, llm_request=request2
  )
  await tool5.process_llm_request(
      tool_context=tool_context, llm_request=request2
  )
  await tool6.process_llm_request(
      tool_context=tool_context, llm_request=request2
  )

  # Both approaches should produce identical structure
  assert len(request1.config.tools) == len(request2.config.tools) == 1
  assert len(request1.config.tools[0].function_declarations) == 3
  assert len(request2.config.tools[0].function_declarations) == 3

  # Function declaration names should match
  decl_names1 = {
      decl.name for decl in request1.config.tools[0].function_declarations
  }
  decl_names2 = {
      decl.name for decl in request2.config.tools[0].function_declarations
  }
  assert decl_names1 == decl_names2 == {'tool1', 'tool2', 'tool3'}


def test_multiple_append_tools_calls_consolidate():
  """Test that multiple append_tools calls add to the same Tool."""
  request = LlmRequest()

  # First call to append_tools
  tool1 = FunctionTool(func=dummy_tool)
  request.append_tools([tool1])

  # Should have 1 tool with 1 declaration
  assert len(request.config.tools) == 1
  assert len(request.config.tools[0].function_declarations) == 1
  assert request.config.tools[0].function_declarations[0].name == 'dummy_tool'

  # Second call to append_tools with different tools
  def another_tool(param: str) -> str:
    return f'Another: {param}'

  def third_tool(value: int) -> int:
    return value * 2

  tool2 = FunctionTool(func=another_tool)
  tool3 = FunctionTool(func=third_tool)
  request.append_tools([tool2, tool3])

  # Should still have 1 tool but now with 3 declarations
  assert len(request.config.tools) == 1
  assert len(request.config.tools[0].function_declarations) == 3

  # Verify all declaration names are present
  decl_names = {
      decl.name for decl in request.config.tools[0].function_declarations
  }
  assert decl_names == {'dummy_tool', 'another_tool', 'third_tool'}

  # Verify all tools are in tools_dict
  assert len(request.tools_dict) == 3
  assert 'dummy_tool' in request.tools_dict
  assert 'another_tool' in request.tools_dict
  assert 'third_tool' in request.tools_dict


# Updated tests for simplified string-only append_instructions behavior


def test_append_instructions_with_content():
  """Test that append_instructions extracts text from types.Content."""
  request = LlmRequest()

  # Create a Content object
  content = types.Content(
      role='user', parts=[types.Part(text='This is content-based instruction')]
  )

  # Append content
  request.append_instructions(content)

  # Should extract text and set as system_instruction string
  assert len(request.contents) == 0
  assert (
      request.config.system_instruction == 'This is content-based instruction'
  )


def test_append_instructions_with_content_multiple_calls():
  """Test multiple calls to append_instructions with Content objects."""
  request = LlmRequest()

  # Add some existing content first
  existing_content = types.Content(
      role='user', parts=[types.Part(text='Existing content')]
  )
  request.contents.append(existing_content)

  # First Content instruction
  content1 = types.Content(
      role='user', parts=[types.Part(text='First instruction')]
  )
  request.append_instructions(content1)

  # Should extract text and set as system_instruction, existing content unchanged
  assert len(request.contents) == 1
  assert request.contents[0] == existing_content
  assert request.config.system_instruction == 'First instruction'

  # Second Content instruction
  content2 = types.Content(
      role='user', parts=[types.Part(text='Second instruction')]
  )
  request.append_instructions(content2)

  # Second Content text should be appended to existing string
  assert len(request.contents) == 1
  assert request.contents[0] == existing_content
  assert (
      request.config.system_instruction
      == 'First instruction\n\nSecond instruction'
  )


def test_append_instructions_with_content_multipart():
  """Test append_instructions with Content containing multiple text parts."""
  request = LlmRequest()

  # Create Content with multiple text parts
  content = types.Content(
      role='user',
      parts=[
          types.Part(text='Text instruction'),
          types.Part(text='Additional text part'),
      ],
  )

  request.append_instructions(content)

  # Should extract and join all text parts
  assert len(request.contents) == 0
  assert (
      request.config.system_instruction
      == 'Text instruction\n\nAdditional text part'
  )


def test_append_instructions_mixed_string_and_content():
  """Test mixing string list and Content instructions."""
  request = LlmRequest()

  # First add string instructions
  request.append_instructions(['String instruction'])
  assert request.config.system_instruction == 'String instruction'

  # Then add Content instruction
  content = types.Content(
      role='user', parts=[types.Part(text='Content instruction')]
  )
  request.append_instructions(content)

  # Content text should be appended to existing string
  assert len(request.contents) == 0
  assert (
      request.config.system_instruction
      == 'String instruction\n\nContent instruction'
  )


def test_append_instructions_content_extracts_text_only():
  """Test that Content objects have text extracted regardless of role."""
  request = LlmRequest()

  # Create Content with specific role and parts
  content = types.Content(
      role='system',  # Different role
      parts=[
          types.Part(text='System instruction'),
          types.Part(text='Additional system part'),
      ],
  )

  request.append_instructions(content)

  # Only text should be extracted and concatenated
  assert len(request.contents) == 0
  assert (
      request.config.system_instruction
      == 'System instruction\n\nAdditional system part'
  )


def test_append_instructions_content_with_non_text_parts():
  """Test that non-text parts in Content are processed with references."""
  request = LlmRequest()

  # Create Content with text and non-text parts
  content = types.Content(
      role='user',
      parts=[
          types.Part(text='Text instruction'),
          types.Part(
              inline_data=types.Blob(data=b'file_data', mime_type='text/plain')
          ),
          types.Part(text='More text'),
      ],
  )

  user_contents = request.append_instructions(content)

  # Text parts should be extracted with references to non-text parts
  expected_system = (
      'Text instruction\n\n'
      '[Reference to inline binary data: inline_data_0 (type: text/plain)]\n\n'
      'More text'
  )
  assert request.config.system_instruction == expected_system

  # Should return user content for the non-text part
  assert len(user_contents) == 1
  assert user_contents[0].role == 'user'
  assert len(user_contents[0].parts) == 2
  assert (
      user_contents[0].parts[0].text == 'Referenced inline data: inline_data_0'
  )
  assert user_contents[0].parts[1].inline_data.data == b'file_data'


def test_append_instructions_content_no_text_parts():
  """Test that Content with no text parts processes non-text parts with references."""
  request = LlmRequest()

  # Set initial system instruction
  request.config.system_instruction = 'Initial'

  # Create Content with only non-text parts
  content = types.Content(
      role='user',
      parts=[
          types.Part(
              inline_data=types.Blob(data=b'file_data', mime_type='text/plain')
          ),
      ],
  )

  user_contents = request.append_instructions(content)

  # Should add reference to non-text part to system instruction
  expected_system = (
      'Initial\n\n[Reference to inline binary data: inline_data_0 (type:'
      ' text/plain)]'
  )
  assert request.config.system_instruction == expected_system

  # Should return user content for the non-text part
  assert len(user_contents) == 1
  assert user_contents[0].role == 'user'
  assert len(user_contents[0].parts) == 2
  assert (
      user_contents[0].parts[0].text == 'Referenced inline data: inline_data_0'
  )
  assert user_contents[0].parts[1].inline_data.data == b'file_data'


def test_append_instructions_content_empty_text_parts():
  """Test that Content with empty text parts are skipped."""
  request = LlmRequest()

  # Create Content with empty and non-empty text parts
  content = types.Content(
      role='user',
      parts=[
          types.Part(text='Valid text'),
          types.Part(text=''),  # Empty text
          types.Part(text=None),  # None text
          types.Part(text='More valid text'),
      ],
  )

  request.append_instructions(content)

  # Only non-empty text should be extracted
  assert request.config.system_instruction == 'Valid text\n\nMore valid text'


def test_append_instructions_warning_unsupported_system_instruction_type(
    caplog,
):
  """Test that warnings are logged for unsupported system_instruction types."""
  import logging

  request = LlmRequest()

  # Set unsupported type as system_instruction
  request.config.system_instruction = {'unsupported': 'dict'}

  with caplog.at_level(logging.WARNING):
    # Try appending Content - should log warning and skip
    content = types.Content(role='user', parts=[types.Part(text='Test')])
    request.append_instructions(content)

    # Should remain unchanged
    assert request.config.system_instruction == {'unsupported': 'dict'}

    # Try appending strings - should also log warning and skip
    request.append_instructions(['Test string'])

    # Should remain unchanged
    assert request.config.system_instruction == {'unsupported': 'dict'}

  # Check that warnings were logged
  assert (
      len(
          [record for record in caplog.records if record.levelname == 'WARNING']
      )
      >= 1
  )
  assert (
      'Cannot append to system_instruction of unsupported type' in caplog.text
  )


def test_append_instructions_with_mixed_content():
  """Test append_instructions with mixed text and non-text content."""
  request = LlmRequest()

  # Create static instruction with mixed content
  static_content = types.Content(
      role='user',
      parts=[
          types.Part(text='Analyze this:'),
          types.Part(
              inline_data=types.Blob(
                  data=b'test_data',
                  mime_type='image/png',
                  display_name='test.png',
              )
          ),
          types.Part(text='Focus on details.'),
          types.Part(
              file_data=types.FileData(
                  file_uri='files/doc123',
                  mime_type='text/plain',
                  display_name='document.txt',
              )
          ),
      ],
  )

  user_contents = request.append_instructions(static_content)

  # System instruction should contain text with references
  expected_system = (
      'Analyze this:\n\n[Reference to inline binary data: inline_data_0'
      " ('test.png', type: image/png)]\n\nFocus on details.\n\n[Reference to"
      " file data: file_data_1 ('document.txt', URI: files/doc123, type:"
      ' text/plain)]'
  )
  assert request.config.system_instruction == expected_system

  # Should return user contents for non-text parts
  assert len(user_contents) == 2

  # Check inline_data content
  assert user_contents[0].role == 'user'
  assert len(user_contents[0].parts) == 2
  assert (
      user_contents[0].parts[0].text == 'Referenced inline data: inline_data_0'
  )
  assert user_contents[0].parts[1].inline_data.data == b'test_data'
  assert user_contents[0].parts[1].inline_data.display_name == 'test.png'

  # Check file_data content
  assert user_contents[1].role == 'user'
  assert len(user_contents[1].parts) == 2
  assert user_contents[1].parts[0].text == 'Referenced file data: file_data_1'
  assert user_contents[1].parts[1].file_data.file_uri == 'files/doc123'
  assert user_contents[1].parts[1].file_data.display_name == 'document.txt'


def test_append_instructions_with_only_text_parts():
  """Test append_instructions with only text parts."""
  request = LlmRequest()

  static_content = types.Content(
      role='user',
      parts=[
          types.Part(text='First instruction'),
          types.Part(text='Second instruction'),
      ],
  )

  user_contents = request.append_instructions(static_content)

  # Should only have text in system instruction
  assert (
      request.config.system_instruction
      == 'First instruction\n\nSecond instruction'
  )

  # Should return empty list since no non-text parts
  assert user_contents == []


def test_is_managed_agent_defaults_false():
  """_is_managed_agent defaults to False for ordinary requests."""
  request = LlmRequest()
  assert request._is_managed_agent is False


def test_is_managed_agent_can_be_set_true():
  """_is_managed_agent is an internal flag set after construction."""
  request = LlmRequest()
  request._is_managed_agent = True
  assert request._is_managed_agent is True


def test_append_tools_declared_name_matches_registered_name():
  """A callable object is advertised under the name it is registered as."""

  class Calc:
    """Adds two numbers."""

    def __call__(self, a: int, b: int) -> int:
      return a + b

  request = LlmRequest()
  request.append_tools([FunctionTool(Calc())])

  declaration = request.config.tools[0].function_declarations[0]
  assert declaration.name in request.tools_dict


def test_append_tools_warns_on_duplicate_tool_name(caplog):
  """A shadowed duplicate tool name is reported rather than silently dropped."""

  def search(q: str) -> str:
    """Search."""
    return q

  request = LlmRequest()
  with caplog.at_level(logging.WARNING):
    request.append_tools([FunctionTool(search), FunctionTool(search)])

  assert 'Duplicate tool name' in caplog.text
  assert len(request.tools_dict) == 1


def test_set_output_schema_sets_schema_and_forces_json_mime_type():
  """Structured output requires both the schema and the JSON mime type."""
  request = LlmRequest()
  schema = types.Schema(
      type=types.Type.OBJECT,
      properties={'answer': types.Schema(type=types.Type.STRING)},
  )

  request.set_output_schema(schema)

  assert request.config.response_schema is schema
  assert request.config.response_mime_type == 'application/json'


def test_set_output_schema_accepts_deprecated_base_model_alias():
  """base_model is a deprecated alias and must behave like output_schema."""
  request = LlmRequest()
  schema = {'type': 'object', 'properties': {'answer': {'type': 'string'}}}

  request.set_output_schema(base_model=schema)

  assert request.config.response_schema == schema
  assert request.config.response_mime_type == 'application/json'


def test_set_output_schema_prefers_output_schema_over_base_model():
  """When both are supplied the non-deprecated argument wins."""
  request = LlmRequest()
  preferred = types.Schema(type=types.Type.STRING)
  legacy = types.Schema(type=types.Type.INTEGER)

  request.set_output_schema(preferred, base_model=legacy)

  assert request.config.response_schema is preferred


def test_set_output_schema_without_any_schema_raises_value_error():
  """Calling with neither argument is a caller error, not a silent no-op."""
  request = LlmRequest()

  with pytest.raises(
      ValueError,
      match=(
          r'Either output_schema or base_model must be provided\.'
          r' Pass output_schema=<your_schema> \(base_model is deprecated\)\.'
      ),
  ):
    request.set_output_schema()

  assert request.config.response_schema is None
  assert request.config.response_mime_type is None


def test_append_tools_adds_function_tool_after_non_function_tools():
  """A function tool gets its own Tool entry after a google_search Tool."""
  request = LlmRequest()
  request.config.tools = [types.Tool(google_search=types.GoogleSearch())]

  request.append_tools([FunctionTool(func=dummy_tool)])

  assert len(request.config.tools) == 2
  assert request.config.tools[0].google_search is not None
  declarations = request.config.tools[1].function_declarations
  assert [d.name for d in declarations] == ['dummy_tool']


def test_append_instructions_with_text_returns_no_references():
  request = LlmRequest()
  assert request.append_instructions(['Base system instruction']) == []


def _user_text(text: str) -> types.Content:
  return types.Content(role='user', parts=[types.Part(text=text)])


def _request_with_static_refs(
    contents: list[types.Content],
) -> tuple[LlmRequest, list[types.Content]]:
  """Returns a request whose static instruction references an image."""
  request = LlmRequest()
  request.append_instructions(['Base system instruction'])
  static_refs = request.append_instructions(
      types.Content(
          role='user',
          parts=[
              types.Part(
                  inline_data=types.Blob(
                      data=b'img', mime_type='image/png', display_name='a.png'
                  )
              )
          ],
      )
  )
  request.contents = contents
  return request, static_refs


def _texts(request: LlmRequest) -> list[str]:
  return [c.parts[0].text for c in request.contents]


def test_insert_transient_user_content_ignores_empty_list():
  """An empty insert does not consume the static prefix's first placement."""
  request, static_refs = _request_with_static_refs([
      _user_text('first question'),
      types.Content(role='model', parts=[types.Part(text='first answer')]),
  ])

  request._insert_transient_user_content([])
  request._insert_transient_user_content(static_refs)

  assert request.contents[0] == static_refs[0]


def test_insert_transient_user_content_goes_before_trailing_user_turns():
  request, static_refs = _request_with_static_refs([
      _user_text('first question'),
      types.Content(role='model', parts=[types.Part(text='first answer')]),
      _user_text('follow-up part 1'),
      _user_text('follow-up part 2'),
  ])
  request._insert_transient_user_content(static_refs)

  request._insert_transient_user_content([_user_text('transient context')])

  assert _texts(request) == [
      'Referenced inline data: inline_data_0',
      'first question',
      'first answer',
      'transient context',
      'follow-up part 1',
      'follow-up part 2',
  ]


def test_transient_user_content_identity_survives_deep_copy():
  inserted = _user_text('transient context')
  user_copy = _user_text('transient context')
  request = LlmRequest(contents=[user_copy])
  request._insert_transient_user_content([inserted])

  assert _is_transient_user_content(request, inserted)
  assert not _is_transient_user_content(request, user_copy)

  copied = request.model_copy(deep=True)
  assert _is_transient_user_content(copied, copied.contents[0])
  assert not _is_transient_user_content(copied, copied.contents[1])


def test_insert_transient_user_content_keeps_static_prefix_non_transient():
  request, static_refs = _request_with_static_refs([_user_text('user turn')])
  request._insert_transient_user_content(static_refs)
  request._insert_transient_user_content([_user_text('dynamic instruction')])

  assert not _is_transient_user_content(request, request.contents[0])
  assert _is_transient_user_content(request, request.contents[1])
  assert not _is_transient_user_content(request, request.contents[2])


def test_append_tool_content_preserves_order_and_identity():
  function_response = types.Content(
      role='user',
      parts=[
          types.Part(
              function_response=types.FunctionResponse(
                  name='load_artifacts', response={'artifact_names': ['a.pdf']}
              )
          )
      ],
  )
  first = _user_text('Artifact a.pdf is:')
  second = _user_text('Resource res1 is:')
  request = LlmRequest(contents=[function_response])

  append_tool_content(request, first)
  append_tool_content(request, second)

  assert request.contents == [function_response, first, second]
  assert is_tool_appended_content(request, first)
  assert is_tool_appended_content(request, second)
  assert not _is_transient_user_content(request, first)
  assert not _is_transient_user_content(request, second)
  assert _last_non_transient_content(request) is second

  copied = request.model_copy(deep=True)
  assert is_tool_appended_content(copied, copied.contents[1])
  assert is_tool_appended_content(copied, copied.contents[2])
  assert not _is_transient_user_content(copied, copied.contents[1])
  assert not _is_transient_user_content(copied, copied.contents[2])
  assert _last_non_transient_content(copied) is copied.contents[2]


def test_transient_helpers_handle_mock_and_duck_typed_requests():
  content = _user_text('hello')
  appended = _user_text('attached')
  spec_mock = mock.Mock(spec=LlmRequest)
  spec_mock.contents = [content]
  spec_set_mock = mock.Mock(spec_set=['contents'])
  spec_set_mock.contents = [content]
  non_list_attr = SimpleNamespace(
      contents=[content],
      _transient_user_contents=object(),
      _tool_appended_contents=object(),
  )
  namespace = SimpleNamespace(contents=[content])

  for request in (spec_mock, spec_set_mock, non_list_attr, namespace):
    assert not _is_transient_user_content(request, content)
    assert not is_tool_appended_content(request, content)
    assert _last_non_transient_content(request) is content
    append_tool_content(request, appended)
    assert request.contents == [content, appended]
    assert not is_tool_appended_content(request, appended)


def test_append_instructions_preserves_content_system_instruction():
  """Appending to a Content system_instruction preserves existing parts."""
  original = types.Content(
      role='user', parts=[types.Part.from_text(text='Static policy')]
  )
  request = LlmRequest(
      config=types.GenerateContentConfig(system_instruction=original)
  )

  request.append_instructions(['Dynamic instruction'])

  result = request.config.system_instruction
  assert isinstance(result, types.Content)
  assert result.parts is not None
  assert original.parts is not None
  assert [p.text for p in result.parts] == [
      'Static policy',
      'Dynamic instruction',
  ]
  assert [p.text for p in original.parts] == ['Static policy']
  assert types.GenerateContentConfig(system_instruction=result)

  mixed = types.Content(
      role='user',
      parts=[
          types.Part.from_text(text='See asset'),
          types.Part(
              inline_data=types.Blob(data=b'img', mime_type='image/png')
          ),
      ],
  )
  user_contents = request.append_instructions(mixed)
  assert len(user_contents) == 1
  result = request.config.system_instruction
  assert isinstance(result, types.Content)
  assert result.parts is not None
  assert [p.text for p in result.parts] == [
      'Static policy',
      'Dynamic instruction',
      (
          'See asset\n\n[Reference to inline binary data: inline_data_0'
          ' (type: image/png)]'
      ),
  ]


def test_append_instructions_fills_content_system_instruction_with_none_parts():
  """A Content system_instruction with parts=None receives appended text."""
  original = types.Content(role='user', parts=None)
  request = LlmRequest(
      config=types.GenerateContentConfig(system_instruction=original)
  )

  request.append_instructions(['Dynamic instruction'])

  result = request.config.system_instruction
  assert isinstance(result, types.Content)
  assert result.parts is not None
  assert [p.text for p in result.parts] == ['Dynamic instruction']
  assert original.parts is None


def test_append_instructions_preserves_list_system_instruction():
  """Appending to list[str] or list[Part] creates a new list."""
  str_list = ['Static one']
  req_str = LlmRequest(
      config=types.GenerateContentConfig(system_instruction=str_list)
  )
  req_str.append_instructions(['Dynamic two'])
  assert req_str.config.system_instruction == ['Static one', 'Dynamic two']
  assert str_list == ['Static one']
  assert types.GenerateContentConfig(
      system_instruction=req_str.config.system_instruction
  )

  part_list = [types.Part.from_text(text='Part one')]
  req_part = LlmRequest(
      config=types.GenerateContentConfig(system_instruction=part_list)
  )
  req_part.append_instructions(
      types.Content(
          role='user', parts=[types.Part.from_text(text='Content two')]
      )
  )
  assert req_part.config.system_instruction == [
      types.Part.from_text(text='Part one'),
      'Content two',
  ]
  assert len(part_list) == 1
  assert types.GenerateContentConfig(
      system_instruction=req_part.config.system_instruction
  )


def test_append_instructions_preserves_part_system_instruction():
  """Appending to a single Part preserves the Part and appended text."""
  part = types.Part.from_text(text='Static part')
  request = LlmRequest(
      config=types.GenerateContentConfig(system_instruction=part)
  )

  request.append_instructions(['Dynamic instruction'])

  assert request.config.system_instruction == [part, 'Dynamic instruction']
  assert types.GenerateContentConfig(
      system_instruction=request.config.system_instruction
  )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'existing',
    [
        ['Agent instruction'],
        types.Content(parts=[types.Part.from_text(text='Agent instruction')]),
    ],
)
async def test_append_instructions_after_global_instruction_plugin(existing):
  """GlobalInstructionPlugin followed by append_instructions keeps all text."""
  plugin = GlobalInstructionPlugin(global_instruction='Global instruction')
  inv_ctx = mock.Mock(spec=InvocationContext)
  inv_ctx.session = Session(
      app_name='test_app', user_id='test_user', id='test_session', state={}
  )
  cb_ctx = mock.Mock(spec=CallbackContext)
  cb_ctx._invocation_context = inv_ctx
  request = LlmRequest(
      config=types.GenerateContentConfig(system_instruction=existing)
  )

  await plugin.before_model_callback(
      callback_context=cb_ctx, llm_request=request
  )
  request.append_instructions(['Dynamic instruction'])

  result = request.config.system_instruction
  if isinstance(existing, types.Content):
    assert isinstance(result, types.Content)
    assert result.parts is not None
    assert [p.text for p in result.parts] == [
        'Global instruction',
        'Agent instruction',
        'Dynamic instruction',
    ]
  else:
    assert result == [
        'Global instruction',
        'Agent instruction',
        'Dynamic instruction',
    ]
