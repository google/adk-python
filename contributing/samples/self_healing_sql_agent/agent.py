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
"""Self-healing SQL analyst sample.

A small, fully local text-to-SQL agent that recovers from its own SQL
errors. No cloud setup and no extra services are required:

  * An in-memory SQLite database (seeded with a sample ``employees`` table).
  * ``SqlWriterAgent``: an ``LlmAgent`` that writes a SQLite ``SELECT``
    statement from the table schema and the user's question.
  * ``run_select_query``: a tool that runs the query on a read-only
    connection, rejecting anything that isn't a single ``SELECT``.
  * ``SelfHealingSqlLoop``: a ``LoopAgent`` that feeds SQL errors back to
    ``SqlWriterAgent`` so it can fix the query and retry, bounded by
    ``max_iterations``.
  * ``SqlAnswerAgent``: an ``LlmAgent`` that turns the final result into a
    natural-language answer, alongside the SQL that produced it.

Input:  a natural-language question, e.g. "Who are the top 2 earners in
        Engineering?".
Output: the final answer and the SQL query that produced it.

Run it with:
    adk run contributing/samples/self_healing_sql_agent
"""

from __future__ import annotations

import json
import os
from typing import AsyncGenerator

from google.adk.agents import BaseAgent
from google.adk.agents import LlmAgent
from google.adk.agents import LoopAgent
from google.adk.agents import SequentialAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event
from google.adk.events import EventActions
from google.genai import types

from .database import get_schema, run_select_query


def _select_model():
  """Returns a Groq model (via LiteLlm) if GROQ_MODEL is set, else Gemini."""
  groq_model = os.getenv("GROQ_MODEL")
  if groq_model:
    from google.adk.models.lite_llm import LiteLlm

    return LiteLlm(model=f"groq/{groq_model}")
  return os.getenv("GOOGLE_GENAI_MODEL", "gemini-3.8-flash")


GEMINI_MODEL = _select_model()

# --- Session state keys used to pass the query between loop iterations ---
STATE_SQL_QUERY = "sql_query"
STATE_SQL_RESULT = "sql_result"
STATE_SQL_ERROR = "sql_error"

# Caps the number of (write -> run -> fix) attempts so a persistently wrong
# query can't loop forever.
MAX_ITERATIONS = 5


# The database implementation is isolated in database.py so its security and
# query behavior can be tested without importing ADK or calling an LLM.
_SCHEMA_JSON = json.dumps(get_schema())

# --- Step 1: SQL writer (an LlmAgent, as requested in the proposal) ------

sql_writer_agent = LlmAgent(
    name="SqlWriterAgent",
    model=GEMINI_MODEL,
    instruction=f"""You are a meticulous SQLite analyst.

Table schema (JSON): {_SCHEMA_JSON}

Write a SQLite query that answers the user's latest question.

If a previous attempt failed, you'll see it below -- write a corrected
query that avoids the same mistake.
Previous query: {{sql_query?}}
Previous error: {{sql_error?}}

Rules:
- Write exactly one SQLite `SELECT` statement that answers the question.
- Only use the table and columns listed in the schema above.
- Do not use any statement other than SELECT.
- Respond with ONLY the raw SQL. No markdown fences, no explanation, no
  trailing semicolon.
""",
    output_key=STATE_SQL_QUERY,
)


# --- Step 2: query executor (deterministic, uses the read-only tool) ----


class SqlExecutorAgent(BaseAgent):
  """Runs the latest `sql_query` and decides whether to stop the loop.

  This agent is intentionally not LLM-backed: running the query and
  checking whether it succeeded is a deterministic operation, which keeps
  the sample's self-healing behavior easy to follow and to test.
  """

  async def _run_async_impl(
      self, ctx: InvocationContext
  ) -> AsyncGenerator[Event, None]:
    query = ctx.session.state.get(STATE_SQL_QUERY, "")
    result = run_select_query(query)

    if "error" in result:
      state_delta = {STATE_SQL_ERROR: result["error"], STATE_SQL_RESULT: None}
      message = f"Query failed, will retry: {result['error']}"
      actions = EventActions(state_delta=state_delta)
    else:
      state_delta = {
          STATE_SQL_ERROR: None,
          STATE_SQL_RESULT: result["rows"],
      }
      message = f"Query succeeded with {len(result['rows'])} row(s)."
      # Query ran cleanly: signal the LoopAgent to stop iterating.
      actions = EventActions(state_delta=state_delta, escalate=True)

    yield Event(
        author=self.name,
        actions=actions,
        content=types.Content(role="model", parts=[types.Part(text=message)]),
    )


sql_executor_agent = SqlExecutorAgent(name="SqlExecutorAgent")

# --- Step 3: the self-healing loop ---------------------------------------
# Writes a query, runs it, and -- if it failed -- feeds the error back to
# SqlWriterAgent for another attempt, up to `max_iterations` times.
self_healing_sql_loop = LoopAgent(
    name="SelfHealingSqlLoop",
    sub_agents=[sql_writer_agent, sql_executor_agent],
    max_iterations=MAX_ITERATIONS,
)

# --- Step 4: turn the result into a final natural-language answer -------

sql_answer_agent = LlmAgent(
    name="SqlAnswerAgent",
    model=GEMINI_MODEL,
    instruction="""Look back at the user's original question in this
conversation.

SQL that was run: {sql_query}
Result rows (JSON, empty if the query never succeeded): {sql_result?}
Final error (only set if every attempt failed): {sql_error?}

Write a short, direct natural-language answer to the user's question using
the result rows. If `sql_error` is set, apologize briefly and explain that
the query could not be completed after several attempts.

End your reply with a line of the form:
SQL: <the query that was run>
""",
)

root_agent = SequentialAgent(
    name="SelfHealingSqlAnalyst",
    sub_agents=[self_healing_sql_loop, sql_answer_agent],
)