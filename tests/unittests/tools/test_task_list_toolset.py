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

from google.adk.agents.llm_agent import LlmAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.sessions.sqlite_session_service import SqliteSessionService
from google.adk.tools.task_list_toolset import TaskListToolset
from google.adk.tools.tool_context import ToolContext
from google.genai import types
import pytest

from .. import testing_utils


async def _tool_context(state_key: str = 'tasks'):
  service = InMemorySessionService()
  session = await service.create_session(app_name='app', user_id='u')
  agent = LlmAgent(name='a', model=testing_utils.MockModel.create(['x']))
  ctx = InvocationContext(
      invocation_id='i',
      agent=agent,
      session=session,
      session_service=service,
  )
  return ToolContext(ctx)


async def _tools(toolset: TaskListToolset) -> dict:
  return {t.name: t for t in await toolset.get_tools()}


@pytest.mark.asyncio
async def test_exposes_three_tools_and_honors_filter_and_prefix():
  names = set(await _tools(TaskListToolset()))
  assert names == {'create_task', 'update_task', 'list_tasks'}

  filtered = await _tools(TaskListToolset(tool_filter=['list_tasks']))
  assert set(filtered) == {'list_tasks'}


@pytest.mark.asyncio
async def test_create_update_list_flow():
  tools = await _tools(TaskListToolset())
  ctx = await _tool_context()

  first = await tools['create_task'].run_async(
      args={'title': 'Write code', 'description': ''}, tool_context=ctx
  )
  second = await tools['create_task'].run_async(
      args={'title': 'Run tests', 'description': 'all of them'},
      tool_context=ctx,
  )
  assert first['task']['id'] == '1'
  assert second['task']['id'] == '2'
  assert first['task']['status'] == 'pending'

  updated = await tools['update_task'].run_async(
      args={'task_id': '1', 'status': 'in_progress'}, tool_context=ctx
  )
  assert updated['task']['status'] == 'in_progress'
  await tools['update_task'].run_async(
      args={'task_id': '1', 'status': 'completed', 'title': 'Wrote code'},
      tool_context=ctx,
  )

  listed = await tools['list_tasks'].run_async(args={}, tool_context=ctx)
  assert [(t['id'], t['title'], t['status']) for t in listed['tasks']] == [
      ('1', 'Wrote code', 'completed'),
      ('2', 'Run tests', 'pending'),
  ]
  assert listed['counts'] == {'pending': 1, 'in_progress': 0, 'completed': 1}


@pytest.mark.asyncio
async def test_update_rejects_unknown_id_and_invalid_status():
  tools = await _tools(TaskListToolset())
  ctx = await _tool_context()
  await tools['create_task'].run_async(
      args={'title': 'A', 'description': ''}, tool_context=ctx
  )

  missing = await tools['update_task'].run_async(
      args={'task_id': '9', 'status': 'completed'}, tool_context=ctx
  )
  bad_status = await tools['update_task'].run_async(
      args={'task_id': '1', 'status': 'done'}, tool_context=ctx
  )

  assert 'No task with id' in missing['error']
  assert 'Invalid status' in bad_status['error']
  listed = await tools['list_tasks'].run_async(args={}, tool_context=ctx)
  assert listed['tasks'][0]['status'] == 'pending'


@pytest.mark.asyncio
async def test_create_rejects_empty_title():
  tools = await _tools(TaskListToolset())
  ctx = await _tool_context()

  result = await tools['create_task'].run_async(
      args={'title': '  ', 'description': ''}, tool_context=ctx
  )

  assert 'error' in result


@pytest.mark.asyncio
async def test_ids_are_not_reused_after_a_task_is_added_later():
  tools = await _tools(TaskListToolset())
  ctx = await _tool_context()
  for title in ('A', 'B', 'C'):
    await tools['create_task'].run_async(
        args={'title': title, 'description': ''}, tool_context=ctx
    )

  last = await tools['create_task'].run_async(
      args={'title': 'D', 'description': ''}, tool_context=ctx
  )

  assert last['task']['id'] == '4'


@pytest.mark.asyncio
async def test_custom_state_key():
  tools = await _tools(TaskListToolset(state_key='user:todo'))
  ctx = await _tool_context()

  await tools['create_task'].run_async(
      args={'title': 'A', 'description': ''}, tool_context=ctx
  )

  assert ctx.state['user:todo'][0]['title'] == 'A'
  assert 'tasks' not in ctx.state


@pytest.mark.asyncio
async def test_tasks_persist_in_sqlite_across_service_instances(tmp_path):
  db_path = str(tmp_path / 'sessions.db')
  model = testing_utils.MockModel.create(
      responses=[
          types.Part.from_function_call(
              name='create_task', args={'title': 'Plan', 'description': ''}
          ),
          types.Part.from_function_call(
              name='create_task', args={'title': 'Build', 'description': ''}
          ),
          types.Part.from_function_call(
              name='update_task', args={'task_id': '1', 'status': 'completed'}
          ),
          'planned two tasks, finished the first',
      ]
  )
  agent = LlmAgent(name='worker', model=model, tools=[TaskListToolset()])
  service = SqliteSessionService(db_path)
  runner = Runner(app_name='app', agent=agent, session_service=service)
  session = await service.create_session(app_name='app', user_id='u')

  async for _ in runner.run_async(
      user_id='u',
      session_id=session.id,
      new_message=types.Content(role='user', parts=[types.Part(text='go')]),
  ):
    pass

  # A new service instance reads the same database file.
  reopened = await SqliteSessionService(db_path).get_session(
      app_name='app', user_id='u', session_id=session.id
  )
  assert [(t['title'], t['status']) for t in reopened.state['tasks']] == [
      ('Plan', 'completed'),
      ('Build', 'pending'),
  ]
