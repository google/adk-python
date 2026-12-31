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

import json
import re
from typing import Any
from typing import AsyncGenerator

from google.genai import types

from ..features import FeatureName
from ..features import is_feature_enabled
from ..flows.llm_flows.tools import _functions
from ..models.llm_response import LlmResponse

_MAX_ARRAY_INDEX = 10_000

_JSON_PATH_TOKEN_RE = re.compile(
    r"""
    \[\s*(\d+)\s*\]
    | \['((?:[^'\\]|\\.)*)'\]
    | \["((?:[^"\\]|\\.)*)"\]
    | (?:\.?((?:[^.\[\]\\]|\\.)+))
    """,
    re.VERBOSE,
)

_JSON_HIGH_SURROGATE_ESCAPE_RE = re.compile(r'\\u[dD][89aAbB][0-9a-fA-F]{2}')


def _unescape_json_path_string(s: str) -> str:
  def replace(match: re.Match[str]) -> str:
    if match.group(1):
      return chr(int(match.group(1), 16))
    ch = match.group(2)
    escapes = {
        'n': '\n',
        'r': '\r',
        't': '\t',
        'b': '\b',
        'f': '\f',
    }
    return escapes.get(ch, ch)

  return re.sub(r'\\u([0-9a-fA-F]{4})|\\(.)', replace, s)


def _parse_json_path(json_path: str) -> list[str | int]:
  if json_path.startswith('$.'):
    path = json_path[2:]
  elif json_path.startswith('$'):
    path = json_path[1:]
  else:
    path = json_path

  result: list[str | int] = []
  for match in _JSON_PATH_TOKEN_RE.finditer(path):
    if match.group(1) is not None:
      result.append(int(match.group(1)))
    elif match.group(2) is not None:
      result.append(_unescape_json_path_string(match.group(2)))
    elif match.group(3) is not None:
      result.append(_unescape_json_path_string(match.group(3)))
    elif match.group(4) is not None:
      result.append(_unescape_json_path_string(match.group(4)))
  return result


def _append_json_path_key(path: str, key: str) -> str:
  if re.fullmatch(r'[a-zA-Z_][a-zA-Z0-9_]*', key):
    return f'{path}.{key}'
  escaped = (
      key.replace('\\', '\\\\')
      .replace("'", "\\'")
      .replace('\n', '\\n')
      .replace('\r', '\\r')
      .replace('\t', '\\t')
      .replace('\b', '\\b')
      .replace('\f', '\\f')
  )
  return f"{path}['{escaped}']"


def _get_value_by_json_path(
    target: Any, parsed_path: list[str | int]
) -> tuple[Any, bool]:
  current = target
  for part in parsed_path:
    if isinstance(part, str):
      if isinstance(current, dict) and part in current:
        current = current[part]
      else:
        return None, False
    elif isinstance(part, int):
      if isinstance(current, list) and 0 <= part < len(current):
        current = current[part]
      else:
        return None, False
  return current, True


def _set_value_by_json_path(
    target: dict[str, Any] | list[Any],
    parsed_path: list[str | int],
    value: Any,
) -> None:
  if not parsed_path:
    return

  current = target
  for i, part in enumerate(parsed_path[:-1]):
    next_part = parsed_path[i + 1]

    if isinstance(part, str):
      if not isinstance(current, dict):
        return
      if part not in current:
        current[part] = [] if isinstance(next_part, int) else {}
      current = current[part]
    elif isinstance(part, int):
      if not isinstance(current, list) or part < 0 or part > _MAX_ARRAY_INDEX:
        return
      while len(current) <= part:
        current.append(None)
      if current[part] is None:
        current[part] = [] if isinstance(next_part, int) else {}
      current = current[part]

  last_part = parsed_path[-1]
  if isinstance(last_part, str):
    if not isinstance(current, dict):
      return
    current[last_part] = value
  elif isinstance(last_part, int):
    if (
        not isinstance(current, list)
        or last_part < 0
        or last_part > _MAX_ARRAY_INDEX
    ):
      return
    while len(current) <= last_part:
      current.append(None)
    current[last_part] = value


def _empty_container_from_path(
    json_path: str,
) -> tuple[str, list[Any] | dict[str, Any]] | None:
  if json_path.endswith('[]'):
    return json_path[:-2], []
  if json_path.endswith('{}'):
    return json_path[:-2], {}
  return None


class _ActiveFunctionCall:
  """State tracker for an in-flight streaming function call."""

  def __init__(self) -> None:
    self.name: str | None = None
    self.args: dict[str, Any] = {}
    self.arg_chunks: dict[str, list[str]] = {}
    self.id: str | None = None
    self.thought_signature: bytes | None = None
    self.sequence_index: int | None = None


class StreamingResponseAggregator:
  """Aggregates partial streaming responses.

  It aggregates content from partial responses, and generates LlmResponses for
  individual (partial) model responses, as well as for aggregated content.
  """

  def __init__(self) -> None:
    self._text: list[str] = []
    self._thought_text: list[str] = []
    self._usage_metadata: types.GenerateContentResponseUsageMetadata | None = (
        None
    )
    self._grounding_metadata: types.GroundingMetadata | None = None
    self._citation_metadata: types.CitationMetadata | None = None
    self._url_context_metadata: types.UrlContextMetadata | None = None
    self._response: types.GenerateContentResponse | None = None

    # For progressive SSE streaming mode: accumulate parts in order
    self._parts_sequence: list[types.Part | None] = []
    self._current_text_buffer: list[str] = []
    self._current_text_is_thought: bool | None = None
    self._current_text_thought_signature: bytes | None = None
    self._empty_text_part: types.Part | None = None
    self._finish_reason: types.FinishReason | None = None
    self._finish_message: str | None = None

    # For streaming function call arguments
    self._active_function_call: _ActiveFunctionCall | None = None
    self._has_implicitly_closed_function_call: bool = False

  def _flush_text_buffer_to_sequence(self) -> None:
    """Flush current text buffer to parts sequence.

    This helper is used in progressive SSE mode to maintain part ordering.
    It only merges consecutive text parts of the same type (thought or regular).

    The merged part is built from scratch, so any thought signature seen on the
    chunks that fed the buffer has to be carried over explicitly. The model
    expects that signature back verbatim on the next request, and dropping it
    makes it redo the reasoning the signature stood for.
    """
    if self._current_text_buffer:
      buffered_text = ''.join(self._current_text_buffer)
      if self._current_text_is_thought:
        merged_part = types.Part(text=buffered_text, thought=True)
      else:
        merged_part = types.Part.from_text(text=buffered_text)
      if self._current_text_thought_signature:
        merged_part.thought_signature = self._current_text_thought_signature
      self._parts_sequence.append(merged_part)
      self._current_text_buffer = []
      self._current_text_is_thought = None
      self._current_text_thought_signature = None

  def _buffer_string_chunk(self, json_path: str, string_chunk: str) -> None:
    """Buffer a streamed string chunk for a JSONPath.

    Chunks are kept in a list and joined once, when the function call is
    flushed, so accumulating a large argument stays linear in its length.

    Args:
      json_path: JSONPath for this argument
      string_chunk: The chunk to append
    """
    if not self._active_function_call:
      return
    chunks = self._active_function_call.arg_chunks.get(json_path)
    if chunks is None:
      parsed_path = _parse_json_path(json_path)
      existing_value, found = _get_value_by_json_path(
          self._active_function_call.args, parsed_path
      )
      chunks = (
          [existing_value]
          if (found and isinstance(existing_value, str))
          else []
      )
      self._active_function_call.arg_chunks[json_path] = chunks
      # Reserve the key so the flushed args keep their arrival order.
      self._set_value_by_json_path(json_path, '')

    chunks.append(string_chunk)

  def _get_value_from_partial_arg(
      self, partial_arg: types.PartialArg
  ) -> tuple[Any, bool]:
    """Extract a non-string value from a partial argument.

    Partial arguments without a populated value field return has_value=False.

    Args:
      partial_arg: The partial argument object

    Returns:
      Tuple of (value, has_value) where has_value indicates if a value exists
    """
    value: Any = None
    has_value = False

    if partial_arg.number_value is not None:
      value = partial_arg.number_value
      has_value = True
    elif partial_arg.bool_value is not None:
      value = partial_arg.bool_value
      has_value = True
    elif partial_arg.null_value is not None:
      value = None
      has_value = True

    return value, has_value

  def _set_value_by_json_path(self, json_path: str, value: Any) -> None:
    """Set a value in active function call args using JSONPath notation.

    Args:
      json_path: JSONPath string like '$.location' or '$.location.latitude'
      value: The value to set
    """
    if not self._active_function_call:
      return
    parsed_path = _parse_json_path(json_path)
    _set_value_by_json_path(self._active_function_call.args, parsed_path, value)

  def _flush_function_call_to_sequence(self) -> None:
    """Flush active function call to parts sequence.

    This creates a complete FunctionCall part from accumulated partial args.
    """
    if not self._active_function_call or not self._active_function_call.name:
      self._active_function_call = None
      return

    state = self._active_function_call
    assert state.name is not None

    # Join the buffered string chunks into their final values
    for json_path, chunks in state.arg_chunks.items():
      self._set_value_by_json_path(json_path, ''.join(chunks))

    # Create function call part with accumulated args
    fc_part = types.Part.from_function_call(
        name=state.name,
        args=state.args.copy(),
    )

    # Set the ID if provided (directly on the function_call object)
    if state.id and fc_part.function_call:
      fc_part.function_call.id = state.id

    # Set thought_signature if provided (on the Part, not FunctionCall)
    if state.thought_signature:
      fc_part.thought_signature = state.thought_signature

    if (
        state.sequence_index is not None
        and 0 <= state.sequence_index < len(self._parts_sequence)
        and self._parts_sequence[state.sequence_index] is None
    ):
      self._parts_sequence[state.sequence_index] = fc_part
    else:
      self._parts_sequence.append(fc_part)

    # Reset FC state
    self._active_function_call = None

  def _process_streaming_function_call(self, fc: types.FunctionCall) -> None:
    """Process a streaming function call with partialArgs.

    Args:
      fc: The function call object with partial_args
    """
    state = self._active_function_call
    if not state:
      return

    # Process each partial argument
    for partial_arg in fc.partial_args or []:
      json_path = partial_arg.json_path
      if not json_path:
        continue

      if partial_arg.string_value is not None:
        self._buffer_string_chunk(json_path, partial_arg.string_value)
        continue

      # Extract value from partial arg
      value, has_value = self._get_value_from_partial_arg(partial_arg)

      # Set the value using JSONPath (only if a value was provided)
      if has_value:
        # A scalar replaces anything buffered for this path.
        state.arg_chunks.pop(json_path, None)
        self._set_value_by_json_path(json_path, value)
      elif (container := _empty_container_from_path(json_path)) is not None:
        container_path, empty_container = container
        parsed_path = _parse_json_path(container_path)
        if parsed_path:
          existing_value, found = _get_value_by_json_path(
              state.args, parsed_path
          )
          if not found or (
              existing_value is None and isinstance(parsed_path[-1], int)
          ):
            _set_value_by_json_path(state.args, parsed_path, empty_container)

    # Check if function call is complete.
    # Vertex omits will_continue on a closing continuation chunk (or sends
    # False). Proto3 drops false booleans over JSON/REST, surfacing None.
    # Therefore `not fc.will_continue` treats False and None as complete.
    if not fc.will_continue:
      self._flush_text_buffer_to_sequence()
      self._flush_function_call_to_sequence()

  def _process_function_call_part(self, part: types.Part) -> None:
    """Process a function call part (streaming or non-streaming).

    Args:
      part: The part containing a function call
    """
    fc = part.function_call
    if fc is None:
      return

    # Check if this is a streaming FC (has partial_args or will_continue is not
    # None or continuation of an active function call).
    is_streaming_chunk = (
        bool(fc.partial_args)
        or fc.will_continue is not None
        or (self._active_function_call is not None and not fc.args)
    )

    if is_streaming_chunk:
      # If a new named call arrives while one is already open, flush the
      # previous call first.
      if (
          fc.name
          and self._active_function_call
          and self._active_function_call.name
          and fc.name != self._active_function_call.name
      ):
        self._has_implicitly_closed_function_call = True
        self._flush_text_buffer_to_sequence()
        self._flush_function_call_to_sequence()

      if self._active_function_call is None:
        self._active_function_call = _ActiveFunctionCall()
        self._flush_text_buffer_to_sequence()
        self._active_function_call.sequence_index = len(self._parts_sequence)
        self._parts_sequence.append(None)
        if not fc.id:
          fc.id = _functions._new_client_function_call_id()
        self._active_function_call.id = fc.id

      state = self._active_function_call
      if fc.name:
        state.name = fc.name
      if fc.id and not state.id:
        state.id = fc.id
      if not fc.id and state.id:
        fc.id = state.id
      if part.thought_signature and not state.thought_signature:
        state.thought_signature = part.thought_signature

      self._process_streaming_function_call(fc)
    else:
      # Non-streaming function call (standard format with args).
      # Flush any active streaming function call first.
      if self._active_function_call is not None:
        self._has_implicitly_closed_function_call = True
      self._flush_text_buffer_to_sequence()
      self._flush_function_call_to_sequence()

      if fc.name:
        if not fc.id:
          fc.id = _functions._new_client_function_call_id()
        self._parts_sequence.append(part)

  async def process_response(
      self, response: types.GenerateContentResponse
  ) -> AsyncGenerator[LlmResponse, None]:
    """Processes a single model response.

    Args:
      response: The response to process.

    Yields:
      The generated LlmResponse(s), for the partial response, and the aggregated
      response if needed.
    """
    # results = []
    self._response = response
    llm_response = LlmResponse.create(response)
    # Usage is typically reported on a single chunk; keep the last reported
    # value rather than letting a usage-less trailing chunk erase it.
    if llm_response.usage_metadata:
      self._usage_metadata = llm_response.usage_metadata
    if llm_response.grounding_metadata:
      self._grounding_metadata = llm_response.grounding_metadata
    if llm_response.citation_metadata:
      self._citation_metadata = llm_response.citation_metadata
    if llm_response.url_context_metadata:
      self._url_context_metadata = llm_response.url_context_metadata

    # ========== Progressive SSE Streaming (new feature) ==========
    # Save finish_reason and finish_message for final aggregation so a trailing
    # usage-only chunk does not erase them.
    candidate = response.candidates[0] if response.candidates else None
    if llm_response.finish_reason:
      self._finish_reason = llm_response.finish_reason
    if candidate and candidate.finish_message:
      self._finish_message = candidate.finish_message

    if is_feature_enabled(FeatureName.PROGRESSIVE_SSE_STREAMING):
      # Accumulate parts while preserving their order
      # Only merge consecutive text parts of the same type (thought or regular)
      if llm_response.content and llm_response.content.parts:
        for part in llm_response.content.parts:
          if self._absorb_empty_text_part(part):
            continue
          if part.text:
            # Check if we need to flush the current buffer first
            # (when text type changes from thought to regular or vice versa)
            if (
                self._current_text_buffer
                and part.thought != self._current_text_is_thought
            ):
              self._flush_text_buffer_to_sequence()

            # Accumulate text to buffer
            if not self._current_text_buffer:
              self._current_text_is_thought = part.thought
            self._current_text_buffer.append(part.text)
            # Carry the signature over to whatever part this buffer becomes.
            # It can land on any chunk of the run, so keep the first one seen.
            if (
                part.thought_signature
                and not self._current_text_thought_signature
            ):
              self._current_text_thought_signature = part.thought_signature
          elif part.function_call:
            # Process function call (handles both streaming Args and
            # non-streaming Args)
            self._process_function_call_part(part)
          else:
            # Other non-text parts (bytes, etc.)
            # Flush any buffered text first, then add the non-text part
            self._flush_text_buffer_to_sequence()
            self._parts_sequence.append(part)

      # Mark ALL intermediate chunks as partial
      llm_response.partial = True
      yield llm_response
      return

    # ========== Non-Progressive SSE Streaming (old behavior) ==========
    # Gate on the first part so a chunk led by a function call stays a
    # non-partial event and the call still runs.
    if (
        llm_response.content
        and llm_response.content.parts
        and llm_response.content.parts[0].text
    ):
      for part in llm_response.content.parts:
        if not part.text:
          continue
        if part.thought:
          self._thought_text.append(part.text)
        else:
          self._text.append(part.text)
      llm_response.partial = True
    elif (self._thought_text or self._text) and (
        not llm_response.content
        or not llm_response.content.parts
        # don't yield the merged text event when receiving audio data
        or not all(part.inline_data for part in llm_response.content.parts)
    ):
      parts = []
      if self._thought_text:
        parts.append(types.Part(text=''.join(self._thought_text), thought=True))
      if self._text:
        parts.append(types.Part.from_text(text=''.join(self._text)))
      yield LlmResponse(
          content=types.ModelContent(parts=parts),
          usage_metadata=llm_response.usage_metadata,
          grounding_metadata=llm_response.grounding_metadata,
          citation_metadata=llm_response.citation_metadata,
          url_context_metadata=self._url_context_metadata,
          finish_reason=llm_response.finish_reason,
          model_version=llm_response.model_version,
      )
      self._thought_text = []
      self._text = []

    yield llm_response

  def _deduplicate_function_calls(
      self, parts: list[types.Part]
  ) -> list[types.Part]:
    """Drops function call parts that repeat a model-provided ID.

    Calls without a model-provided ID are all kept: two identical calls in one
    turn are two calls, as they are without streaming.
    """
    seen_fc_ids: set[str] = set()
    deduped_parts: list[types.Part] = []
    for part in parts:
      fc = part.function_call
      if fc and fc.id and not fc.id.startswith('adk-'):
        if fc.id in seen_fc_ids:
          continue
        seen_fc_ids.add(fc.id)
      deduped_parts.append(part)
    return deduped_parts

  def close(self) -> LlmResponse | None:
    """Generate an aggregated response at the end, if needed.

    This should be called after all the model responses are processed.

    Returns:
      The aggregated LlmResponse.
    """
    if not self._response:
      return None

    candidate = (
        self._response.candidates[0] if self._response.candidates else None
    )

    finish_reason = self._finish_reason
    if not finish_reason and candidate:
      finish_reason = candidate.finish_reason

    finish_message = self._finish_message
    if finish_message is None and candidate:
      finish_message = candidate.finish_message

    error_code: str | None = None
    error_message = None
    if finish_reason and finish_reason != types.FinishReason.STOP:
      error_code = finish_reason
      error_message = finish_message
    elif not candidate and self._response.prompt_feedback:
      error_code = self._response.prompt_feedback.block_reason
      error_message = self._response.prompt_feedback.block_reason_message

    # ========== Progressive SSE Streaming (new feature) ==========
    if is_feature_enabled(FeatureName.PROGRESSIVE_SSE_STREAMING):
      has_unclosed_streamed_call = (
          self._active_function_call is not None
          or self._has_implicitly_closed_function_call
      )
      if (
          has_unclosed_streamed_call
          and finish_reason != types.FinishReason.STOP
      ):
        self._current_text_buffer = []
        self._current_text_is_thought = None
        self._current_text_thought_signature = None
        self._active_function_call = None
        self._parts_sequence = []
        if error_code is None:
          if finish_reason is None:
            finish_reason = types.FinishReason.MALFORMED_FUNCTION_CALL
          error_code = finish_reason
        if error_message is None:
          if finish_reason == types.FinishReason.MAX_TOKENS:
            error_message = (
                'Streamed function call arguments were truncated before'
                ' completion (`MAX_TOKENS`). Increase `max_output_tokens` and'
                ' retry.'
            )
          else:
            error_message = (
                'Streamed function call arguments ended before receiving a'
                ' completion signal.'
            )
        return LlmResponse(
            content=None,
            grounding_metadata=self._grounding_metadata,
            citation_metadata=self._citation_metadata,
            url_context_metadata=self._url_context_metadata,
            error_code=error_code,
            error_message=error_message,
            usage_metadata=self._usage_metadata,
            finish_reason=finish_reason,
            partial=False,
            model_version=self._response.model_version,
        )

      self._flush_text_buffer_to_sequence()
      self._flush_function_call_to_sequence()

      valid_parts = [p for p in self._parts_sequence if p is not None]
      deduped_parts = self._deduplicate_function_calls(valid_parts)
      # An all-empty turn must keep a part to be reported as having no content.
      if not deduped_parts and self._empty_text_part:
        deduped_parts = [self._empty_text_part]

      content = (
          types.ModelContent(parts=deduped_parts) if deduped_parts else None
      )

      return LlmResponse(
          content=content,
          grounding_metadata=self._grounding_metadata,
          citation_metadata=self._citation_metadata,
          url_context_metadata=self._url_context_metadata,
          error_code=error_code,
          error_message=error_message,
          usage_metadata=self._usage_metadata,
          finish_reason=finish_reason,
          partial=False,
          model_version=self._response.model_version,
      )

    # ========== Non-Progressive SSE Streaming (old behavior) ==========
    parts = []
    if self._thought_text:
      parts.append(types.Part(text=''.join(self._thought_text), thought=True))
    if self._text:
      parts.append(types.Part.from_text(text=''.join(self._text)))

    content = types.ModelContent(parts=parts) if parts else None

    return LlmResponse(
        content=content,
        grounding_metadata=self._grounding_metadata,
        citation_metadata=self._citation_metadata,
        url_context_metadata=self._url_context_metadata,
        error_code=error_code,
        error_message=error_message,
        usage_metadata=self._usage_metadata,
        finish_reason=finish_reason,
        partial=False,
        model_version=self._response.model_version,
    )

  def _absorb_empty_text_part(self, part: types.Part) -> bool:
    """Returns True if the part is an empty text chunk that can be dropped."""
    if part.text is None or part.text:
      return False
    # A signature must go back to the model in the part it arrived in.
    if part.model_dump(exclude={'text', 'thought'}, exclude_none=True):
      return False

    if self._empty_text_part is None:
      self._empty_text_part = part
    return True


class _JsonPathTracker:
  """Tracks JSON paths and values from a streaming JSON string."""

  def __init__(self) -> None:
    self.accumulated_parts: list[str] = []
    self.previous_dict: dict[str, Any] = {}
    self.previous_completed = ''
    self.need_reset = False
    self._stack: list[str] = []
    self._in_string = False
    self._escaped = False
    self._seen_open = False
    self._current_path: str | None = None
    self._parsed_current_path: list[str | int] | None = None
    self._open_string_path: str | None = None

  def handle_chunk(self, chunk: str) -> list[types.PartialArg]:
    """Handles a new chunk of JSON and returns the detected PartialArgs."""
    if not chunk:
      return []

    if self.need_reset:
      self.accumulated_parts = []
      self.previous_completed = ''
      self.previous_dict = {}
      self.need_reset = False
      self._stack = []
      self._in_string = False
      self._escaped = False
      self._seen_open = False
      self._current_path = None
      self._parsed_current_path = None
      self._open_string_path = None

    # Fast-path for incremental string streaming: avoids O(N^2) re-parsing
    # and re-joining when appending plain characters to an open string.
    if (
        self._in_string
        and not self._escaped
        and self._current_path is not None
        and self._parsed_current_path is not None
        and '"' not in chunk
        and '\\' not in chunk
    ):
      self.accumulated_parts.append(chunk)
      existing_val, found = _get_value_by_json_path(
          self.previous_dict, self._parsed_current_path
      )
      new_val = (
          existing_val if (found and isinstance(existing_val, str)) else ''
      ) + chunk
      _set_value_by_json_path(
          self.previous_dict, self._parsed_current_path, new_val
      )
      return [
          types.PartialArg(
              json_path=self._current_path,
              string_value=chunk,
              will_continue=True,
          )
      ]

    self.accumulated_parts.append(chunk)
    self._current_path = None
    self._parsed_current_path = None

    for char in chunk:
      if self._in_string:
        if self._escaped:
          self._escaped = False
        elif char == '\\':
          self._escaped = True
        elif char == '"':
          self._in_string = False
      else:
        if char == '"':
          self._in_string = True
        elif char in '{[':
          self._stack.append(char)
          self._seen_open = True
        elif char in '}]':
          if self._stack and (
              (char == '}' and self._stack[-1] == '{')
              or (char == ']' and self._stack[-1] == '[')
          ):
            self._stack.pop()

    if self._seen_open and not self._stack and not self._in_string:
      self.need_reset = True

    completed = self._complete_json()
    if not completed:
      return []

    if completed == self.previous_completed:
      if not self._in_string and self._open_string_path is not None:
        closed_path = self._open_string_path
        self._open_string_path = None
        return [
            types.PartialArg(
                json_path=closed_path,
                string_value='',
                will_continue=False,
            )
        ]
      return []
    self.previous_completed = completed

    try:
      current_dict = json.loads(completed)
    except (ValueError, RecursionError):
      # ValueError also covers an integer over the int max str digits limit.
      return []

    if not isinstance(current_dict, dict):
      return []

    try:
      diffs = self._get_diff(self.previous_dict, current_dict)
    except RecursionError:
      # The diff walks the value recursively; nesting the decoder accepted
      # can still be too deep for it. Partial args are optional.
      return []
    self.previous_dict = current_dict

    if self._open_string_path is not None and not any(
        d.json_path == self._open_string_path for d in diffs
    ):
      diffs.insert(
          0,
          types.PartialArg(
              json_path=self._open_string_path,
              string_value='',
              will_continue=False,
          ),
      )
      self._open_string_path = None

    if self._in_string:
      if diffs:
        for d in reversed(diffs):
          if d.string_value is not None and d.json_path is not None:
            self._current_path = d.json_path
            self._parsed_current_path = _parse_json_path(d.json_path)
            self._open_string_path = d.json_path
            d.will_continue = True
            break
    else:
      self._current_path = None
      self._parsed_current_path = None
      self._open_string_path = None

    return diffs

  def _complete_json(self) -> str:
    if not self._seen_open:
      return ''

    if self._in_string:
      if self._escaped:
        return ''
      prefix = ''.join(self.accumulated_parts)
      # A high surrogate needs the following low surrogate before json.loads
      # can decode the pair into a character that can be serialized as UTF-8.
      # Escaped backslashes are literal text and must not delay streaming.
      # Only the tail is inspected so long strings are not rescanned per chunk.
      escape_start = len(prefix) - 6
      if escape_start >= 0 and _JSON_HIGH_SURROGATE_ESCAPE_RE.fullmatch(
          prefix, escape_start
      ):
        i = escape_start - 1
        while i >= 0 and prefix[i] == '\\':
          i -= 1
        if (escape_start - 1 - i) % 2 == 0:
          return ''
      suffix = '"' + ''.join(
          '}' if op == '{' else ']' for op in reversed(self._stack)
      )
      return prefix + suffix

    last_non_ws = ''
    last_part_idx = -1
    last_char_idx = -1
    for i in range(len(self.accumulated_parts) - 1, -1, -1):
      part = self.accumulated_parts[i]
      stripped = part.rstrip()
      if stripped:
        last_non_ws = stripped[-1]
        last_part_idx = i
        last_char_idx = len(stripped) - 1
        break

    if not last_non_ws:
      return ''

    # A dangling colon or a trailing numeric literal not yet terminated by
    # whitespace/delimiter must not be prematurely completed.
    if last_non_ws == ':' or last_non_ws.isdigit():
      return ''
    elif (last_non_ws == '{' and len(self._stack) > 1) or last_non_ws == '[':
      return ''
    elif last_non_ws == ',':
      prefix = ''.join(self.accumulated_parts[:last_part_idx]) + (
          self.accumulated_parts[last_part_idx][:last_char_idx]
      )
      suffix = ''.join(
          '}' if op == '{' else ']' for op in reversed(self._stack)
      )
      return prefix + suffix
    else:
      suffix = ''.join(
          '}' if op == '{' else ']' for op in reversed(self._stack)
      )
      return ''.join(self.accumulated_parts) + suffix

  def _get_diff(
      self, prev: Any, curr: Any, path: str = '$'
  ) -> list[types.PartialArg]:
    diffs = []
    if isinstance(curr, dict) and isinstance(prev, dict):
      for k, v in curr.items():
        curr_path = _append_json_path_key(path, k)
        if k not in prev:
          diffs.extend(self._get_diff_new_value(curr_path, v))
        else:
          diffs.extend(self._get_diff(prev[k], v, curr_path))
    elif isinstance(curr, list) and isinstance(prev, list):
      for i, v in enumerate(curr):
        curr_path = f'{path}[{i}]'
        if i >= len(prev):
          diffs.extend(self._get_diff_new_value(curr_path, v))
        else:
          diffs.extend(self._get_diff(prev[i], v, curr_path))
    else:
      if prev != curr:
        if isinstance(curr, str) and isinstance(prev, str):
          if curr.startswith(prev):
            delta = curr[len(prev) :]
            if delta:
              diffs.append(
                  types.PartialArg(
                      json_path=path,
                      string_value=delta,
                      will_continue=False,
                  )
              )
          else:
            diffs.append(
                types.PartialArg(
                    json_path=path,
                    string_value=curr,
                    will_continue=False,
                )
            )
        else:
          diffs.extend(self._get_diff_new_value(path, curr))
    return diffs

  def _get_diff_new_value(self, path: str, val: Any) -> list[types.PartialArg]:
    diffs = []
    if isinstance(val, dict) and val:
      for k, v in val.items():
        diffs.extend(
            self._get_diff_new_value(_append_json_path_key(path, k), v)
        )
    elif isinstance(val, list) and val:
      for i, v in enumerate(val):
        diffs.extend(self._get_diff_new_value(f'{path}[{i}]', v))
    else:
      diffs.append(self._create_partial_arg(path, val))
    return diffs

  def _create_partial_arg(self, path: str, val: Any) -> types.PartialArg:
    """Creates a PartialArg for a leaf value.

    PartialArg only carries scalar fields (string, number, bool, null). This
    tracker emits bare json_path entries without [] or {} container suffixes
    for empty containers, which downstream aggregators drop.

    Args:
      path: JSONPath for this argument.
      val: The leaf value.

    Returns:
      A PartialArg with the corresponding value field set, or a valueless
      PartialArg for unsupported non-scalar leaf values like empty containers.
    """
    if isinstance(val, str):
      return types.PartialArg(
          json_path=path, string_value=val, will_continue=False
      )
    elif isinstance(val, (int, float)) and not isinstance(val, bool):
      try:
        float(val)
      except OverflowError:
        # number_value is a float; an integer too large for one is left
        # valueless like other unsupported leaves.
        return types.PartialArg(json_path=path, will_continue=False)
      return types.PartialArg(
          json_path=path, number_value=val, will_continue=False
      )
    elif isinstance(val, bool):
      return types.PartialArg(
          json_path=path, bool_value=val, will_continue=False
      )
    elif val is None:
      return types.PartialArg(
          json_path=path, null_value='NULL_VALUE', will_continue=False
      )
    return types.PartialArg(json_path=path, will_continue=False)
