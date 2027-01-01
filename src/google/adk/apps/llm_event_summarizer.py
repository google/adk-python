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
from __future__ import annotations

import logging
import re

from google.genai.types import Content
from google.genai.types import FinishReason
from google.genai.types import Part

from ..apps.base_events_summarizer import BaseEventsSummarizer
from ..events.event import Event
from ..events.event_actions import EventActions
from ..events.event_actions import EventCompaction
from ..models.base_llm import BaseLlm
from ..models.llm_request import LlmRequest
from ..utils.context_utils import Aclosing

logger = logging.getLogger('google_adk.' + __name__)

# A summary that ended for any other reason (e.g. MAX_TOKENS or SAFETY) is
# incomplete and must not replace the events it was meant to summarize.
_COMPLETE_FINISH_REASONS = (
    None,
    FinishReason.STOP,
    FinishReason.FINISH_REASON_UNSPECIFIED,
)


def _has_summary_text(content: Content) -> bool:
  """Whether `content` has a non-blank text part that is not a thought."""
  return any(
      part.text and part.text.strip() and not part.thought
      for part in content.parts or ()
  )


# Characters that can be part of one value, such as an ID, number, date, URL
# or file path. Used to avoid cutting a value in half.
_VALUE_CHAR = re.compile(r'[\w./:\\-]')


def _is_escaped_break(text: str, i: int) -> bool:
  """Whether text[i] starts a str()-escaped newline, tab or CR (\\n, \\t, \\r).

  An even run of backslashes before the letter is a literal backslash, as in
  a Windows path (C:\\\\new), so it is not a break.
  """
  if text[i] != '\\' or text[i + 1 : i + 2] not in ('n', 't', 'r'):
    return False
  start = i
  while start > 0 and text[start - 1] == '\\':
    start -= 1
  return (i - start) % 2 == 0


def _is_value_char(text: str, i: int) -> bool:
  if _is_escaped_break(text, i) or (i > 0 and _is_escaped_break(text, i - 1)):
    return False
  return bool(_VALUE_CHAR.match(text[i]))


class LlmEventSummarizer(BaseEventsSummarizer):
  """An LLM-based event summarizer for sliding window compaction.

  This class is responsible for summarizing a provided list of events into a
  single compacted event. It is designed to be used as part of a sliding window
  compaction process.

  The actual logic for determining *when* to trigger compaction and *which*
  events form the sliding window (based on parameters like
  `compaction_invocation_threshold` and `overlap_size` from
  `EventsCompactionConfig`) is handled by an external component, such as an ADK
  "Runner". This compactor focuses solely on generating a summary of the events
  it receives.

  When `maybe_compact_events` is called with a list of events, this class
  formats the events, generates a summary using an LLM, and returns a new
  `Event` containing the summary within an `EventCompaction`.
  """

  _DEFAULT_PROMPT_TEMPLATE = (
      'The following is a conversation history between a user and an AI agent.'
      ' It may or may not start from a compacted history. Please identify and'
      ' reiterate the user request, summarize the context so far, focusing on'
      ' key decisions made and information obtained, as well as any unresolved'
      ' questions or tasks. '
      'CRITICAL INSTRUCTIONS: '
      '1. Explicitly identify and state the primary language used by the user '
      'at the top of your summary (e.g., "Conversation Language: English"). '
      '2. If the agent called any tools, accurately list the exact tool names '
      'used to maintain tool grounding. '
      '3. Copy exact identifiers and values verbatim (for example IDs, codes, '
      'numbers, amounts, dates, URLs and file paths) that may be needed later; '
      'never shorten, round or invent them. '
      'The rest of the summary should be concise and capture the'
      ' essence of the interaction.\n\n{conversation_history}'
  )

  # Tool call args and responses can be large (e.g. search results). Cap how
  # much of each is rendered so compaction does not inflate the very context
  # it exists to shrink.
  _MAX_TOOL_CONTENT_CHARS = 2000

  def __init__(
      self,
      llm: BaseLlm,
      prompt_template: str | None = None,
  ):
    """Initializes the LlmEventSummarizer.

    Args:
        llm: The LLM used for summarization.
        prompt_template: An optional template string for the summarization
          prompt. If not provided, a default template will be used. The template
          should contain a '{conversation_history}' placeholder.
    """
    self._llm = llm
    self._prompt_template = prompt_template or self._DEFAULT_PROMPT_TEMPLATE

  def _format_events_for_prompt(self, events: list[Event]) -> str:
    """Formats events into prompt text, including thoughts and tool calls.

    Thoughts carry the agent's analysis of tool responses, and tool calls and
    responses carry the evidence retrieved so far, so all three are included.
    Thoughts emitted by a compaction event are skipped so a prior summary's
    reasoning does not leak into the next summary. Credential-request events
    are skipped because their payload is the end user's credential rather than
    conversation context, which is why the request path drops them too.
    """
    # Deferred: the context package imports this module via apps.compaction.
    from ..flows.llm_flows.context._contents import is_auth_event

    formatted_history = []
    for event in events:
      if not (event.content and event.content.parts):
        continue
      if is_auth_event(event):
        continue
      is_compaction = bool(event.actions and event.actions.compaction)
      for part in event.content.parts:
        if part.thought and part.text:
          if not is_compaction:
            formatted_history.append(f'{event.author} (thought): {part.text}')
        elif part.text:
          formatted_history.append(f'{event.author}: {part.text}')
        if part.function_call:
          args = self._truncate(str(part.function_call.args))
          formatted_history.append(
              f'{event.author} called tool: {part.function_call.name}({args})'
          )
        if part.function_response:
          response = self._truncate(str(part.function_response.response))
          formatted_history.append(
              f'Tool response from {part.function_response.name}: {response}'
          )
    return '\n'.join(formatted_history)

  def _truncate(self, text: str) -> str:
    """Caps `text` at the tool-content limit, marking dropped characters."""
    limit = self._MAX_TOOL_CONTENT_CHARS
    if len(text) <= limit:
      return text
    cut = limit
    # If the limit falls inside a value (an ID, number, date, URL or path),
    # end before that value, so it is dropped whole instead of arriving cut
    # short, where it would look complete. Spaces, punctuation and str()-escaped
    # newlines, tabs and CRs end a value, so this also covers compact JSON and
    # one value per line. A run longer than half the limit is cut at the limit.
    if _is_value_char(text, limit):
      start = limit
      while start > limit // 2 and _is_value_char(text, start - 1):
        start -= 1
      if start > limit // 2:
        cut = start
    # Never end between a backslash and its escape letter, or on a break.
    if _is_escaped_break(text, cut - 1):
      cut -= 1
    elif _is_escaped_break(text, cut - 2):
      cut -= 2
    return f'{text[:cut]}... [truncated {len(text) - cut} chars]'

  async def maybe_summarize_events(
      self, *, events: list[Event]
  ) -> Event | None:
    """Compacts given events and returns the compacted content.

    Args:
      events: A list of events to compact.

    Returns:
      The new compacted event, or None if no compaction is needed or the
      summary is incomplete or has no text.
    """
    if not events:
      return None

    conversation_history = self._format_events_for_prompt(events)
    prompt = self._prompt_template.format(
        conversation_history=conversation_history
    )

    llm_request = LlmRequest(
        model=self._llm.model,
        contents=[Content(role='user', parts=[Part(text=prompt)])],
    )
    summary_content = None
    summary_usage_metadata = None
    summary_finish_reason = None
    async with Aclosing(
        self._llm.generate_content_async(llm_request, stream=False)
    ) as agen:
      async for llm_response in agen:
        if llm_response.content:
          summary_content = llm_response.content
          summary_usage_metadata = llm_response.usage_metadata
          summary_finish_reason = llm_response.finish_reason
          break

    if summary_content is None:
      return None

    if summary_finish_reason not in _COMPLETE_FINISH_REASONS:
      logger.warning(
          'Discarding summary that ended with finish reason %s; keeping the'
          ' uncompacted history.',
          summary_finish_reason,
      )
      return None

    # An empty or thought-only summary would hide the history just the same.
    if not _has_summary_text(summary_content):
      logger.warning(
          'Discarding summary without summary text; keeping the uncompacted'
          ' history.'
      )
      return None

    # Ensure the compacted content has the role 'model'
    summary_content.role = 'model'

    start_timestamp = events[0].timestamp
    end_timestamp = events[-1].timestamp

    compaction = EventCompaction(
        start_timestamp=start_timestamp,
        end_timestamp=end_timestamp,
        compacted_content=summary_content,
    )

    actions = EventActions(compaction=compaction)

    return Event(
        author='user',
        actions=actions,
        invocation_id=Event.new_id(),
        usage_metadata=summary_usage_metadata,
    )
