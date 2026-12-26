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

"""End-to-end test: tool sub-branch events + event compaction.

A generator FunctionTool and a single-turn sub-agent run on the isolated
sub-branch `<tool>@<function_call_id>`. The agent that called the tool only
gets its FunctionResponse: the contents processor leaves the sub-branch events
out of its prompts. Compaction must leave them out of the summary too,
otherwise the summary hands them to the agent in every later prompt.
"""

from google.adk.agents.llm_agent import Agent
from google.adk.apps.app import App
from google.adk.apps.app import EventsCompactionConfig
from google.adk.apps.llm_event_summarizer import LlmEventSummarizer
from google.adk.events.event import Event
from google.adk.models.llm_response import LlmResponse
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.genai import types
from google.genai.types import Content
from google.genai.types import Part
import pytest

from .. import testing_utils

# Text published only on the tool's sub-branch.
_SUB_BRANCH_TEXT = "SUB_BRANCH_ONLY_TEXT"

# Text of the first user message, which the summary must still cover.
_FIRST_QUESTION = "FIRST_USER_QUESTION"

# Prefix the echo summarizer stamps on every summary, so the test can confirm a
# compaction summary actually reached the agent's prompt.
_SUMMARY_MARKER = "COMPACTED_SUMMARY_MARKER"

# Every model response reports a prompt over the token threshold.
_USAGE = types.GenerateContentResponseUsageMetadata(prompt_token_count=1000)


def _all_request_text(requests):
  """Returns every text part across the given LLM requests, joined."""
  texts = []
  for request in requests:
    for content in request.contents or []:
      for part in content.parts or []:
        if part.text:
          texts.append(part.text)
  return "\n".join(texts)


class _EchoSummarizerModel(testing_utils.MockModel):
  """A summarizer model whose summary echoes the text it is given."""

  async def generate_content_async(self, llm_request, stream=False):
    self.requests.append(llm_request)
    echoed = _all_request_text([llm_request])
    yield LlmResponse(
        content=testing_utils.ModelContent(
            [Part(text=f"{_SUMMARY_MARKER} {echoed}")]
        )
    )


async def write_report(topic: str):
  """Writes a report, publishing its progress on the way."""
  yield Event(message=_SUB_BRANCH_TEXT)
  yield {"status": "done", "topic": topic}


def look_up_vendor() -> dict:
  """Looks up the vendor."""
  return {"vendor": "Acme"}


def _call(name, args):
  return [Part.from_function_call(name=name, args=args)]


def _generator_tool_agent():
  model = testing_utils.MockModel.create(
      responses=[
          _call("write_report", {"topic": "q3"}),
          "report ready",
          "nothing else",
      ],
      usage_metadata=_USAGE,
  )
  return Agent(name="agent", model=model, tools=[write_report]), model


def _single_turn_sub_agent():
  checker = Agent(
      name="checker",
      description="Checks the vendor.",
      mode="single_turn",
      tools=[look_up_vendor],
      model=testing_utils.MockModel.create(
          responses=[
              [Part(text=_SUB_BRANCH_TEXT)] + _call("look_up_vendor", {}),
              "vendor approved",
          ],
          usage_metadata=_USAGE,
      ),
  )
  model = testing_utils.MockModel.create(
      responses=[
          _call("checker", {"request": "check the vendor"}),
          "vendor approved",
          "nothing else",
      ],
      usage_metadata=_USAGE,
  )
  return Agent(name="agent", model=model, sub_agents=[checker]), model


def _sliding_window_config(summarizer):
  return EventsCompactionConfig(
      compaction_interval=1, overlap_size=0, summarizer=summarizer
  )


def _token_threshold_config(summarizer):
  return EventsCompactionConfig(
      token_threshold=1, event_retention_size=1, summarizer=summarizer
  )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "make_config",
    [_sliding_window_config, _token_threshold_config],
    ids=["sliding_window", "token_threshold"],
)
@pytest.mark.parametrize(
    "make_agent",
    [_generator_tool_agent, _single_turn_sub_agent],
    ids=["generator_tool", "single_turn_sub_agent"],
)
async def test_compaction_summary_leaves_out_tool_sub_branch_events(
    make_agent, make_config
):
  """The summary does not carry a tool's sub-branch events to the agent.

  Setup: the agent calls a tool that publishes text on its sub-branch: a
    generator FunctionTool yields it as progress, or a single-turn
    sub-agent says it before calling its own tool.
  Act: two turns, with compaction configured to summarize the first one.
  Assert:
    - The summarizer ran and was given the first user message.
    - The summarizer was not given the sub-branch text.
    - The summary reached the agent's second-turn prompt, and the sub-branch
      text did not.
  """
  summarizer_model = _EchoSummarizerModel.create(responses=["unused"])
  agent, agent_model = make_agent()
  app = App(
      name="test_app",
      root_agent=agent,
      events_compaction_config=make_config(
          LlmEventSummarizer(llm=summarizer_model)
      ),
  )
  session_service = InMemorySessionService()
  await session_service.create_session(
      app_name="test_app", user_id="u1", session_id="s1"
  )
  runner = Runner(app=app, session_service=session_service)

  for text in [_FIRST_QUESTION, "anything else?"]:
    async for _ in runner.run_async(
        user_id="u1",
        session_id="s1",
        new_message=Content(role="user", parts=[Part(text=text)]),
    ):
      pass

  summarizer_input = _all_request_text(summarizer_model.requests)
  final_agent_prompt = _all_request_text([agent_model.requests[-1]])

  assert _FIRST_QUESTION in summarizer_input, "compaction did not run"
  assert _SUB_BRANCH_TEXT not in summarizer_input
  assert (
      _SUMMARY_MARKER in final_agent_prompt
  ), "compaction summary did not reach the agent prompt"
  assert _SUB_BRANCH_TEXT not in final_agent_prompt
