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

from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.llm_agent import Agent
from google.adk.models.llm_response import LlmResponse
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.tools.google_search_agent_tool import create_google_search_agent
from google.adk.tools.google_search_agent_tool import GoogleSearchAgentTool
from google.adk.tools.google_search_tool import google_search
from google.adk.tools.tool_context import ToolContext
from google.genai import types
from google.genai.types import Part
from pytest import mark

from .. import testing_utils


def test_create_google_search_agent_only_carries_the_search_tool():
  """The whole point of the workaround is a sub-agent isolated to search."""
  agent = create_google_search_agent('gemini-2.0-flash')

  assert agent.name == 'google_search_agent'
  assert agent.tools == [google_search]


def test_create_google_search_agent_uses_the_given_model():
  """The caller's model must reach the sub-agent, not a hard-coded one."""
  model = testing_utils.MockModel.create(responses=['ignored'])

  agent = create_google_search_agent(model)

  assert agent.canonical_model is model


def test_create_google_search_agent_turn1_request_directs_builtin_grounding():
  """Turn-1 request must attach built-in grounding without function calls."""
  model = testing_utils.MockModel.create(responses=['grounded search answer'])
  model.model = 'gemini-2.0-flash'
  agent = create_google_search_agent(model)

  runner = testing_utils.InMemoryRunner(agent)
  runner.run('test search query')

  assert len(model.requests) == 1
  turn1_request = model.requests[0]
  assert not turn1_request.tools_dict
  assert any(
      tool.google_search is not None for tool in turn1_request.config.tools
  )
  assert 'built-in Google Search' in turn1_request.config.system_instruction
  assert (
      'Do not attempt to invoke a client-side function'
      in turn1_request.config.system_instruction
  )
  assert (
      'use the `google_search` tool'
      not in turn1_request.config.system_instruction
  )


function_call_no_schema = Part.from_function_call(
    name='tool_agent', args={'request': 'test1'}
)

grounding_metadata = types.GroundingMetadata(web_search_queries=['test query'])


# Pending cleanup: remove test_grounding_metadata_ tests once the workaround
# is no longer needed.


@mark.asyncio
async def test_grounding_metadata_is_stored_in_state_during_invocation():
  """Verify grounding_metadata is stored in the state during invocation."""

  # Mock model for the tool_agent that returns grounding_metadata
  tool_agent_model = testing_utils.MockModel.create(
      responses=[
          LlmResponse(
              content=types.Content(
                  parts=[Part.from_text(text='response from tool')]
              ),
              grounding_metadata=grounding_metadata,
          )
      ]
  )

  tool_agent = Agent(
      name='tool_agent',
      model=tool_agent_model,
  )

  agent_tool = GoogleSearchAgentTool(agent=tool_agent)

  session_service = InMemorySessionService()
  session = await session_service.create_session(
      app_name='test_app', user_id='test_user'
  )

  invocation_context = InvocationContext(
      invocation_id='invocation_id',
      agent=tool_agent,
      session=session,
      session_service=session_service,
  )
  tool_context = ToolContext(invocation_context=invocation_context)
  tool_result = await agent_tool.run_async(
      args=function_call_no_schema.function_call.args, tool_context=tool_context
  )

  # Verify the tool result
  assert tool_result == 'response from tool'

  # Verify grounding_metadata is stored in the state
  assert tool_context.state['temp:_adk_grounding_metadata'] == (
      grounding_metadata
  )


@mark.asyncio
async def test_grounding_metadata_is_not_stored_in_state_after_invocation():
  """Verify grounding_metadata is not stored in the state after invocation."""

  # Mock model for the tool_agent that returns grounding_metadata
  tool_agent_model = testing_utils.MockModel.create(
      responses=[
          LlmResponse(
              content=types.Content(
                  parts=[Part.from_text(text='response from tool')]
              ),
              grounding_metadata=grounding_metadata,
          )
      ]
  )

  tool_agent = Agent(
      name='tool_agent',
      model=tool_agent_model,
  )

  # Mock model for the root_agent
  root_agent_model = testing_utils.MockModel.create(
      responses=[
          function_call_no_schema,  # Call the tool_agent
          'Final response from root',
      ]
  )

  root_agent = Agent(
      name='root_agent',
      model=root_agent_model,
      tools=[GoogleSearchAgentTool(agent=tool_agent)],
  )

  runner = testing_utils.InMemoryRunner(root_agent)
  events = runner.run('test input')

  # Find the function response event
  function_response_event = None
  for event in events:
    if event.get_function_responses():
      function_response_event = event
      break

  # Verify the function response
  assert function_response_event is not None
  function_responses = function_response_event.get_function_responses()
  assert len(function_responses) == 1
  tool_output = function_responses[0].response
  assert tool_output == {'result': 'response from tool'}

  # Verify grounding_metadata is not stored in the root_agent's state
  assert 'temp:_adk_grounding_metadata' not in runner.session.state


@mark.parametrize(
    'second_metadata',
    [None, types.GroundingMetadata(web_search_queries=['second query'])],
    ids=['with_plain_tool', 'with_second_grounding_tool'],
)
@mark.asyncio
async def test_grounding_metadata_after_parallel_tool_calls(
    second_metadata: types.GroundingMetadata | None,
):
  """Metadata stays typed, and parallel grounding calls combine queries."""
  first_metadata = types.GroundingMetadata(
      web_search_queries=['first query'],
      search_entry_point=types.SearchEntryPoint(
          rendered_content='<div>first suggestions</div>'
      ),
  )

  def create_search_agent_tool(
      name: str, metadata: types.GroundingMetadata
  ) -> GoogleSearchAgentTool:
    model = testing_utils.MockModel.create(
        responses=[
            LlmResponse(
                content=types.Content(
                    parts=[Part.from_text(text=f'response from {name}')]
                ),
                grounding_metadata=metadata,
            )
        ]
    )
    return GoogleSearchAgentTool(agent=Agent(name=name, model=model))

  def second_tool(request: str) -> str:
    return 'plain result'

  # Both calls come in one model response, so they run in parallel and their
  # response events are merged.
  root_agent_model = testing_utils.MockModel.create(
      responses=[
          [
              Part.from_function_call(
                  name='first_tool', args={'request': 'test1'}
              ),
              Part.from_function_call(
                  name='second_tool', args={'request': 'test2'}
              ),
          ],
          'Final response from root',
      ]
  )
  root_agent = Agent(
      name='root_agent',
      model=root_agent_model,
      tools=[
          create_search_agent_tool('first_tool', first_metadata),
          create_search_agent_tool('second_tool', second_metadata)
          if second_metadata
          else second_tool,
      ],
  )

  runner = testing_utils.InMemoryRunner(root_agent)
  events = runner.run('test input')

  assert any(len(event.get_function_responses()) == 2 for event in events)
  final_event = events[-1]
  assert final_event.content.parts[0].text == 'Final response from root'
  assert isinstance(final_event.grounding_metadata, types.GroundingMetadata)
  expected_metadata = (
      types.GroundingMetadata(
          web_search_queries=['first query', 'second query']
      )
      if second_metadata
      else first_metadata
  )
  assert final_event.grounding_metadata == expected_metadata


@mark.asyncio
async def test_grounding_metadata_keeps_citations_of_parallel_searches():
  """Sources of both searches are kept when two run in the same step."""

  def search_agent(name: str, uri: str, query: str) -> Agent:
    metadata = types.GroundingMetadata(
        web_search_queries=[query],
        grounding_chunks=[
            types.GroundingChunk(web=types.GroundingChunkWeb(uri=uri))
        ],
        grounding_supports=[
            types.GroundingSupport(
                segment=types.Segment(text=f'answer from {name}'),
                grounding_chunk_indices=[0],
            )
        ],
    )
    model = testing_utils.MockModel.create(
        responses=[
            LlmResponse(
                content=types.Content(
                    parts=[Part.from_text(text=f'answer from {name}')]
                ),
                grounding_metadata=metadata,
            )
        ]
    )
    return Agent(name=name, model=model)

  # Both calls come in one model response, so they run in parallel and their
  # response events are merged.
  root_agent_model = testing_utils.MockModel.create(
      responses=[
          [
              Part.from_function_call(
                  name='first_search', args={'request': 'first'}
              ),
              Part.from_function_call(
                  name='second_search', args={'request': 'second'}
              ),
          ],
          'Final response from root',
      ]
  )

  root_agent = Agent(
      name='root_agent',
      model=root_agent_model,
      tools=[
          GoogleSearchAgentTool(
              agent=search_agent('first_search', 'https://a.test', 'q1')
          ),
          GoogleSearchAgentTool(
              agent=search_agent('second_search', 'https://b.test', 'q2')
          ),
      ],
  )

  runner = testing_utils.InMemoryRunner(root_agent)
  events = runner.run('test input')

  assert any(len(event.get_function_responses()) == 2 for event in events)
  final_event = events[-1]
  assert final_event.content.parts[0].text == 'Final response from root'
  metadata = final_event.grounding_metadata
  assert isinstance(metadata, types.GroundingMetadata)
  assert metadata.web_search_queries == ['q1', 'q2']
  assert [chunk.web.uri for chunk in metadata.grounding_chunks] == [
      'https://a.test',
      'https://b.test',
  ]
  # Each citation still points at the source of the search that produced it.
  assert [
      (support.segment.text, support.grounding_chunk_indices)
      for support in metadata.grounding_supports
  ] == [
      ('answer from first_search', [0]),
      ('answer from second_search', [1]),
  ]
