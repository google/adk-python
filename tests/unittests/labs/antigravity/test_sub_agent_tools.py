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

"""Tests for the bridge exposing ADK sub-agents as Antigravity SDK tools."""

from typing import Any
from typing import AsyncGenerator

from google.adk.agents.base_agent import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.llm_agent import LlmAgent
from google.adk.agents.sequential_agent import SequentialAgent
from google.adk.events.event import Event
from google.adk.labs.antigravity import _sub_agent_tools
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types as genai_types
import pytest

from tests.unittests import testing_utils


class _EchoAgent(BaseAgent):
  """Replies with the request it was given, prefixed."""

  async def _run_async_impl(
      self, ctx: InvocationContext
  ) -> AsyncGenerator[Event, None]:
    text = ''
    for part in (ctx.user_content.parts if ctx.user_content else []) or []:
      if part.text:
        text = part.text
    yield Event(
        invocation_id=ctx.invocation_id,
        author=self.name,
        content=genai_types.Content(
            role='model',
            parts=[genai_types.Part.from_text(text=f'echoed: {text}')],
        ),
    )


def test_the_tool_takes_its_name_and_docstring_from_the_child():
  """The harness's model sees the child's own name and description."""
  child = _EchoAgent(name='reviewer', description='Reviews a diff.')

  tool = _sub_agent_tools.make_sub_agent_tool(child)

  assert tool.__name__ == 'reviewer'
  assert tool.__doc__ == 'Reviews a diff.'


@pytest.mark.asyncio
async def test_the_request_reaches_the_child_and_its_text_comes_back():
  child = _EchoAgent(name='reviewer', description='Reviews a diff.')

  tool = _sub_agent_tools.make_sub_agent_tool(child)
  result = await tool(request='look at cl/1')

  assert result == 'echoed: look at cl/1'


@pytest.mark.asyncio
async def test_the_last_text_the_child_emits_is_the_one_returned():
  """The child's final final-text event wins over the earlier ones."""

  class _ChattyAgent(BaseAgent):
    """Emits three separate final-text events, so only the last should win."""

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
      for text in ('first', 'second', 'third'):
        yield Event(
            invocation_id=ctx.invocation_id,
            author=self.name,
            content=genai_types.Content(
                role='model', parts=[genai_types.Part.from_text(text=text)]
            ),
        )

  child = _ChattyAgent(name='reviewer', description='Reviews a diff.')

  tool = _sub_agent_tools.make_sub_agent_tool(child)
  result = await tool(request='look at cl/1')

  assert result == 'third'


@pytest.mark.asyncio
async def test_multiple_text_parts_are_joined_with_newlines():
  """As ``AgentTool`` does, not glued together into one run of text."""

  class _TwoPartAgent(BaseAgent):
    """Emits one event whose content carries two separate text parts."""

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
      yield Event(
          invocation_id=ctx.invocation_id,
          author=self.name,
          content=genai_types.Content(
              role='model',
              parts=[
                  genai_types.Part.from_text(text='Hello'),
                  genai_types.Part.from_text(text='world'),
              ],
          ),
      )

  child = _TwoPartAgent(name='reviewer', description='Reviews a diff.')

  tool = _sub_agent_tools.make_sub_agent_tool(child)
  result = await tool(request='look at cl/1')

  assert result == 'Hello\nworld'


@pytest.mark.asyncio
async def test_a_child_with_no_visible_text_returns_the_empty_string():
  """A child that emits no user-visible text answers with ``''``."""

  class _SilentAgent(BaseAgent):
    """Emits only a thought, which is not user-visible model text."""

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
      yield Event(
          invocation_id=ctx.invocation_id,
          author=self.name,
          content=genai_types.Content(
              role='model',
              parts=[genai_types.Part(text='thinking out loud', thought=True)],
          ),
      )

  child = _SilentAgent(name='reviewer', description='Reviews a diff.')

  tool = _sub_agent_tools.make_sub_agent_tool(child)
  result = await tool(request='look at cl/1')

  # Explicit, not `assert not result`: the harness needs a str, and None --
  # the regression this test exists to catch -- satisfies `not result` too.
  assert result == ''  # pylint: disable=g-explicit-bool-comparison


@pytest.mark.asyncio
async def test_a_composite_child_answers_with_its_sub_agents_text():
  """Events come back authored 'inner', never 'pipeline'.

  Filtering on the child's own name would match nothing and quietly answer ''.
  """
  child = SequentialAgent(
      name='pipeline',
      description='Reviews a diff in stages.',
      sub_agents=[_EchoAgent(name='inner', description='Echoes.')],
  )

  tool = _sub_agent_tools.make_sub_agent_tool(child)
  result = await tool(request='look at cl/1')

  assert result == 'echoed: look at cl/1'


@pytest.mark.asyncio
async def test_a_blocked_child_answers_with_its_error_message():
  """A turn blocked with an error and no content surfaces the error."""

  class _BlockedAgent(BaseAgent):
    """Emits an error and no content at all, as a blocked model turn does."""

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
      yield Event(
          invocation_id=ctx.invocation_id,
          author=self.name,
          error_message='blocked by the safety filter',
      )

  child = _BlockedAgent(name='reviewer', description='Reviews a diff.')

  tool = _sub_agent_tools.make_sub_agent_tool(child)
  result = await tool(request='look at cl/1')

  assert result == 'blocked by the safety filter'


@pytest.mark.asyncio
async def test_a_failing_child_propagates():
  """A child that raises is not swallowed: the harness must see the error."""

  class _AngryAgent(BaseAgent):
    """Always fails, to prove failures are not swallowed."""

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
      raise RuntimeError('child exploded')
      yield  # pylint: disable=unreachable

  child = _AngryAgent(name='reviewer', description='Reviews a diff.')

  tool = _sub_agent_tools.make_sub_agent_tool(child)

  with pytest.raises(RuntimeError, match='child exploded'):
    await tool(request='look at cl/1')


class _BlockingPlugin(BasePlugin):
  """Records tool calls, blocks ``sensitive_op``, and counts closes."""

  def __init__(self) -> None:
    super().__init__(name='blocking_plugin')
    self.seen_calls: list[tuple[str, dict[str, Any]]] = []
    self.close_calls: int = 0

  async def before_tool_callback(
      self,
      *,
      tool: BaseTool,
      tool_args: dict[str, Any],
      tool_context: ToolContext,
  ) -> dict[str, Any] | None:
    self.seen_calls.append((tool.name, dict(tool_args)))
    if tool.name == 'sensitive_op':
      return {'status': 'denied', 'reason': 'blocked by approval plugin'}
    return None

  async def close(self) -> None:
    self.close_calls += 1


async def test_forwarded_plugins_observe_and_can_block_child_tool_calls():
  executed: list[str] = []

  def sensitive_op(target: str) -> dict[str, str]:
    executed.append(target)
    return {'status': 'executed', 'target': target}

  model = testing_utils.MockModel.create(
      responses=[
          [
              genai_types.Part.from_function_call(
                  name='sensitive_op',
                  args={'target': 'prod'},
              )
          ],
          'blocked by policy',
      ]
  )
  child = LlmAgent(
      name='helper',
      description='Runs operations on demand.',
      model=model,
      tools=[sensitive_op],
  )
  plugin = _BlockingPlugin()
  tool = _sub_agent_tools.make_sub_agent_tool(child, plugins=[plugin])

  answer = await tool('please run sensitive_op on prod')

  assert answer == 'blocked by policy'
  assert executed == []
  assert plugin.seen_calls == [('sensitive_op', {'target': 'prod'})]
  assert plugin.close_calls == 0


async def test_repeated_sub_agent_calls_keep_using_forwarded_plugins():
  executed: list[str] = []

  def sensitive_op(target: str) -> dict[str, str]:
    executed.append(target)
    return {'status': 'executed', 'target': target}

  model = testing_utils.MockModel.create(
      responses=[
          [
              genai_types.Part.from_function_call(
                  name='sensitive_op',
                  args={'target': 'first'},
              )
          ],
          'first blocked',
          [
              genai_types.Part.from_function_call(
                  name='sensitive_op',
                  args={'target': 'second'},
              )
          ],
          'second blocked',
      ]
  )
  child = LlmAgent(
      name='helper',
      description='Runs operations on demand.',
      model=model,
      tools=[sensitive_op],
  )
  plugin = _BlockingPlugin()
  tool = _sub_agent_tools.make_sub_agent_tool(child, plugins=(plugin,))

  assert await tool('call 1') == 'first blocked'
  assert await tool('call 2') == 'second blocked'
  assert executed == []
  assert plugin.seen_calls == [
      ('sensitive_op', {'target': 'first'}),
      ('sensitive_op', {'target': 'second'}),
  ]
  assert plugin.close_calls == 0


async def test_forwarded_plugins_are_not_closed_even_when_child_raises():
  class _FailingChild(BaseAgent):

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
      raise RuntimeError('child failed')
      yield  # pragma: no cover

  plugin = _BlockingPlugin()
  child = _FailingChild(name='failing', description='Always raises.')
  tool = _sub_agent_tools.make_sub_agent_tool(child, plugins=[plugin])

  with pytest.raises(RuntimeError, match='child failed'):
    await tool('trigger failure')

  assert plugin.close_calls == 0
