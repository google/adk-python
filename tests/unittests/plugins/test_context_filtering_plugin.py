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

"""Unit tests for the ContextFilteringPlugin."""

from unittest import mock

from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.flows.llm_flows.context._contents import add_instructions_to_user_content
from google.adk.models.llm_request import LlmRequest
from google.adk.plugins.context_filter_plugin import ContextFilterPlugin
from google.genai import types
import pytest


def _create_content(role: str, text: str) -> types.Content:
  return types.Content(parts=[types.Part(text=text)], role=role)


@pytest.mark.asyncio
async def test_filter_last_n_invocations():
  """Tests that the context is truncated to the last N invocations."""
  plugin = ContextFilterPlugin(num_invocations_to_keep=1)
  contents = [
      _create_content("user", "user_prompt_1"),
      _create_content("model", "model_response_1"),
      _create_content("user", "user_prompt_2"),
      _create_content("model", "model_response_2"),
  ]
  llm_request = LlmRequest(contents=contents)

  await plugin.before_model_callback(
      callback_context=mock.create_autospec(CallbackContext, instance=True),
      llm_request=llm_request,
  )

  assert len(llm_request.contents) == 2
  assert llm_request.contents[0].parts[0].text == "user_prompt_2"
  assert llm_request.contents[1].parts[0].text == "model_response_2"


@pytest.mark.asyncio
async def test_filter_with_function():
  """Tests that a custom filter function is applied to the context."""

  def remove_model_responses(contents):
    return [c for c in contents if c.role != "model"]

  plugin = ContextFilterPlugin(custom_filter=remove_model_responses)
  contents = [
      _create_content("user", "user_prompt_1"),
      _create_content("model", "model_response_1"),
      _create_content("user", "user_prompt_2"),
      _create_content("model", "model_response_2"),
  ]
  llm_request = LlmRequest(contents=contents)

  await plugin.before_model_callback(
      callback_context=mock.create_autospec(CallbackContext, instance=True),
      llm_request=llm_request,
  )

  assert len(llm_request.contents) == 2
  assert all(c.role == "user" for c in llm_request.contents)


@pytest.mark.asyncio
async def test_filter_with_function_and_last_n_invocations():
  """Tests that both filtering methods are applied correctly."""

  def remove_first_invocation(contents):
    return contents[2:]

  plugin = ContextFilterPlugin(
      num_invocations_to_keep=1, custom_filter=remove_first_invocation
  )
  contents = [
      _create_content("user", "user_prompt_1"),
      _create_content("model", "model_response_1"),
      _create_content("user", "user_prompt_2"),
      _create_content("model", "model_response_2"),
      _create_content("user", "user_prompt_3"),
      _create_content("model", "model_response_3"),
  ]
  llm_request = LlmRequest(contents=contents)

  await plugin.before_model_callback(
      callback_context=mock.create_autospec(CallbackContext, instance=True),
      llm_request=llm_request,
  )

  assert len(llm_request.contents) == 0


@pytest.mark.asyncio
async def test_no_filtering_when_no_options_provided():
  """Tests that no filtering occurs when no options are provided."""
  plugin = ContextFilterPlugin()
  contents = [
      _create_content("user", "user_prompt_1"),
      _create_content("model", "model_response_1"),
  ]
  llm_request = LlmRequest(contents=contents)
  original_contents = list(llm_request.contents)

  await plugin.before_model_callback(
      callback_context=mock.create_autospec(CallbackContext, instance=True),
      llm_request=llm_request,
  )

  assert llm_request.contents == original_contents


@pytest.mark.asyncio
async def test_last_n_invocations_with_multiple_user_turns():
  """Tests filtering with multiple user turns in a single invocation."""
  plugin = ContextFilterPlugin(num_invocations_to_keep=1)
  contents = [
      _create_content("user", "user_prompt_1"),
      _create_content("model", "model_response_1"),
      _create_content("user", "user_prompt_2a"),
      _create_content("user", "user_prompt_2b"),
      _create_content("model", "model_response_2"),
  ]
  llm_request = LlmRequest(contents=contents)

  await plugin.before_model_callback(
      callback_context=mock.create_autospec(CallbackContext, instance=True),
      llm_request=llm_request,
  )

  assert len(llm_request.contents) == 3
  assert llm_request.contents[0].parts[0].text == "user_prompt_2a"
  assert llm_request.contents[1].parts[0].text == "user_prompt_2b"
  assert llm_request.contents[2].parts[0].text == "model_response_2"


@pytest.mark.asyncio
async def test_last_n_invocations_more_than_existing_invocations():
  """Tests that no filtering occurs if last_n_invocations is greater than

  the number of invocations.
  """
  plugin = ContextFilterPlugin(num_invocations_to_keep=3)
  contents = [
      _create_content("user", "user_prompt_1"),
      _create_content("model", "model_response_1"),
      _create_content("user", "user_prompt_2"),
      _create_content("model", "model_response_2"),
  ]
  llm_request = LlmRequest(contents=contents)
  original_contents = list(llm_request.contents)

  await plugin.before_model_callback(
      callback_context=mock.create_autospec(CallbackContext, instance=True),
      llm_request=llm_request,
  )

  assert llm_request.contents == original_contents


@pytest.mark.asyncio
async def test_filter_function_raises_exception():
  """Tests that the plugin handles exceptions from the filter function."""

  def faulty_filter(contents):
    raise ValueError("Filter error")

  plugin = ContextFilterPlugin(custom_filter=faulty_filter)
  contents = [
      _create_content("user", "user_prompt_1"),
      _create_content("model", "model_response_1"),
  ]
  llm_request = LlmRequest(contents=contents)
  original_contents = list(llm_request.contents)

  await plugin.before_model_callback(
      callback_context=mock.create_autospec(CallbackContext, instance=True),
      llm_request=llm_request,
  )

  assert llm_request.contents == original_contents


def _create_function_call_content(name: str, call_id: str) -> types.Content:
  """Creates a model content with a function call."""
  return types.Content(
      parts=[
          types.Part(
              function_call=types.FunctionCall(id=call_id, name=name, args={})
          )
      ],
      role="model",
  )


def _create_function_response_content(name: str, call_id: str) -> types.Content:
  """Creates a user content with a function response."""
  return types.Content(
      parts=[
          types.Part(
              function_response=types.FunctionResponse(
                  id=call_id, name=name, response={"result": "ok"}
              )
          )
      ],
      role="user",
  )


@pytest.mark.asyncio
async def test_filter_preserves_function_call_response_pairs():
  """Tests that function_call and function_response pairs are kept together.

  This tests the fix for the case where filtering could create orphaned
  function_response messages without their corresponding function_call.
  """
  plugin = ContextFilterPlugin(num_invocations_to_keep=2)

  # Simulate the reported conversation:
  # user -> model -> user -> model(function_call) -> user(function_response)
  # -> model -> user -> model(function_call) -> user(function_response)
  contents = [
      _create_content("user", "Hello"),
      _create_content("model", "Hi there!"),
      _create_content("user", "I want to know about X"),
      _create_function_call_content("knowledge_base", "call_1"),
      _create_function_response_content("knowledge_base", "call_1"),
      _create_content("model", "I found some information..."),
      _create_content("user", "can you explain more about Y"),
      _create_function_call_content("knowledge_base", "call_2"),
      _create_function_response_content("knowledge_base", "call_2"),
  ]
  llm_request = LlmRequest(contents=contents)

  await plugin.before_model_callback(
      callback_context=mock.create_autospec(CallbackContext, instance=True),
      llm_request=llm_request,
  )

  # Verify function_call for call_1 is included (not orphaned function_response)
  call_ids_present = set()
  response_ids_present = set()
  for content in llm_request.contents:
    if content.parts:
      for part in content.parts:
        if part.function_call and part.function_call.id:
          call_ids_present.add(part.function_call.id)
        if part.function_response and part.function_response.id:
          response_ids_present.add(part.function_response.id)

  # Every function_response should have a matching function_call
  assert response_ids_present.issubset(call_ids_present), (
      "Orphaned function_responses found. "
      f"Responses: {response_ids_present}, Calls: {call_ids_present}"
  )


@pytest.mark.asyncio
async def test_filter_with_nested_function_calls():
  """Tests filtering with multiple nested function call sequences."""
  plugin = ContextFilterPlugin(num_invocations_to_keep=1)

  contents = [
      _create_content("user", "Hello"),
      _create_content("model", "Hi!"),
      _create_content("user", "Do task"),
      _create_function_call_content("tool_a", "call_a"),
      _create_function_response_content("tool_a", "call_a"),
      _create_function_call_content("tool_b", "call_b"),
      _create_function_response_content("tool_b", "call_b"),
      _create_content("model", "Done with tasks"),
  ]
  llm_request = LlmRequest(contents=contents)

  await plugin.before_model_callback(
      callback_context=mock.create_autospec(CallbackContext, instance=True),
      llm_request=llm_request,
  )

  # Verify no orphaned function_responses
  call_ids = set()
  response_ids = set()
  for content in llm_request.contents:
    if content.parts:
      for part in content.parts:
        if part.function_call and part.function_call.id:
          call_ids.add(part.function_call.id)
        if part.function_response and part.function_response.id:
          response_ids.add(part.function_response.id)

  texts = []
  for content in llm_request.contents:
    if content.parts:
      for part in content.parts:
        if part.text:
          texts.append(part.text)

  assert "Do task" in texts
  assert "Done with tasks" in texts
  assert "Hello" not in texts
  assert "Hi!" not in texts

  assert response_ids.issubset(call_ids)


@pytest.mark.asyncio
async def test_last_invocation_with_tool_call_keeps_user_prompt():
  """Tests that multi-model-turn invocations keep the initial user prompt."""
  plugin = ContextFilterPlugin(num_invocations_to_keep=1)

  contents = [
      _create_content("user", "user_prompt_1"),
      _create_content("model", "model_response_1"),
      _create_content("user", "user_prompt_2"),
      _create_function_call_content("get_weather", "call_1"),
      _create_function_response_content("get_weather", "call_1"),
      _create_content("model", "final_answer_2"),
  ]
  llm_request = LlmRequest(contents=contents)

  await plugin.before_model_callback(
      callback_context=mock.create_autospec(CallbackContext, instance=True),
      llm_request=llm_request,
  )

  texts = []
  for content in llm_request.contents:
    if content.parts:
      for part in content.parts:
        if part.text:
          texts.append(part.text)

  assert "user_prompt_2" in texts
  assert "final_answer_2" in texts


@pytest.mark.asyncio
async def test_filter_with_remove_amount():
  """Tests that remove_amount correctly removes additional invocations."""
  plugin = ContextFilterPlugin(num_invocations_to_keep=2, remove_amount=1)
  contents = [
      _create_content("user", "user_prompt_1"),
      _create_content("model", "model_response_1"),
      _create_content("user", "user_prompt_2"),
      _create_content("model", "model_response_2"),
      _create_content("user", "user_prompt_3"),
      _create_content("model", "model_response_3"),
  ]
  llm_request = LlmRequest(contents=contents)

  await plugin.before_model_callback(
      callback_context=mock.create_autospec(CallbackContext, instance=True),
      llm_request=llm_request,
  )

  # With num_invocations_to_keep=2 and remove_amount=1, keeps last 2.
  assert len(llm_request.contents) == 4
  assert llm_request.contents[0].parts[0].text == "user_prompt_2"
  assert llm_request.contents[1].parts[0].text == "model_response_2"
  assert llm_request.contents[2].parts[0].text == "user_prompt_3"
  assert llm_request.contents[3].parts[0].text == "model_response_3"


@pytest.mark.asyncio
async def test_filter_with_higher_remove_amount():
  """Tests remove_amount with a higher value to remove more invocations."""
  plugin = ContextFilterPlugin(num_invocations_to_keep=3, remove_amount=2)
  contents = [
      _create_content("user", "user_prompt_1"),
      _create_content("model", "model_response_1"),
      _create_content("user", "user_prompt_2"),
      _create_content("model", "model_response_2"),
      _create_content("user", "user_prompt_3"),
      _create_content("model", "model_response_3"),
      _create_content("user", "user_prompt_4"),
      _create_content("model", "model_response_4"),
      _create_content("user", "user_prompt_5"),
      _create_content("model", "model_response_5"),
  ]
  llm_request = LlmRequest(contents=contents)

  await plugin.before_model_callback(
      callback_context=mock.create_autospec(CallbackContext, instance=True),
      llm_request=llm_request,
  )

  # With num_invocations_to_keep=3 and remove_amount=2, keeps last 3.
  assert len(llm_request.contents) == 6
  assert llm_request.contents[0].parts[0].text == "user_prompt_3"
  assert llm_request.contents[1].parts[0].text == "model_response_3"
  assert llm_request.contents[2].parts[0].text == "user_prompt_4"
  assert llm_request.contents[3].parts[0].text == "model_response_4"
  assert llm_request.contents[4].parts[0].text == "user_prompt_5"
  assert llm_request.contents[5].parts[0].text == "model_response_5"


def test_invalid_remove_amount():
  """Tests that initializing with remove_amount < 1 raises ValueError."""
  with pytest.raises(ValueError, match="remove_amount must be at least 1"):
    ContextFilterPlugin(num_invocations_to_keep=1, remove_amount=0)

  with pytest.raises(ValueError, match="remove_amount must be at least 1"):
    ContextFilterPlugin(num_invocations_to_keep=1, remove_amount=-1)


@pytest.mark.asyncio
async def test_filter_remove_amount_with_multiple_user_turns():
  """Tests remove_amount with multiple user turns in invocations."""
  plugin = ContextFilterPlugin(num_invocations_to_keep=2, remove_amount=1)
  contents = [
      _create_content("user", "user_prompt_1"),
      _create_content("model", "model_response_1"),
      _create_content("user", "user_prompt_2a"),
      _create_content("user", "user_prompt_2b"),
      _create_content("model", "model_response_2"),
      _create_content("user", "user_prompt_3"),
      _create_content("model", "model_response_3"),
  ]
  llm_request = LlmRequest(contents=contents)

  await plugin.before_model_callback(
      callback_context=mock.create_autospec(CallbackContext, instance=True),
      llm_request=llm_request,
  )

  # Should keep last 2 invocations including multiple user turns
  assert len(llm_request.contents) == 5
  assert llm_request.contents[0].parts[0].text == "user_prompt_2a"
  assert llm_request.contents[1].parts[0].text == "user_prompt_2b"
  assert llm_request.contents[2].parts[0].text == "model_response_2"
  assert llm_request.contents[3].parts[0].text == "user_prompt_3"
  assert llm_request.contents[4].parts[0].text == "model_response_3"


@pytest.mark.asyncio
async def test_filter_bypass_when_under_remove_threshold():
  """Tests that filtering is bypassed when total invocations are between keep limit and keep+remove limit."""
  plugin = ContextFilterPlugin(num_invocations_to_keep=2, remove_amount=2)
  contents = [
      _create_content("user", "user_prompt_1"),
      _create_content("model", "model_response_1"),
      _create_content("user", "user_prompt_2"),
      _create_content("model", "model_response_2"),
      _create_content("user", "user_prompt_3"),
      _create_content("model", "model_response_3"),
  ]
  llm_request = LlmRequest(contents=contents)
  original_contents = list(llm_request.contents)

  await plugin.before_model_callback(
      callback_context=mock.create_autospec(CallbackContext, instance=True),
      llm_request=llm_request,
  )

  # With num_invocations_to_keep=2 and remove_amount=2, threshold is 4.
  # We have 3 invocations, so no filtering should occur.
  assert llm_request.contents == original_contents


@pytest.mark.parametrize("num_to_keep", [0, -1])
@pytest.mark.asyncio
async def test_filter_with_non_positive_invocations_to_keep_does_not_truncate(
    num_to_keep: int,
):
  """num_invocations_to_keep of 0 or less keeps every invocation."""
  plugin = ContextFilterPlugin(num_invocations_to_keep=num_to_keep)
  original_contents = [
      _create_content("model", "initial_greeting"),
      _create_content("user", "user_prompt_1"),
      _create_content("model", "model_response_1"),
      _create_content("user", "user_prompt_2"),
      _create_content("model", "model_response_2"),
  ]
  llm_request = LlmRequest(contents=list(original_contents))

  await plugin.before_model_callback(
      callback_context=mock.create_autospec(CallbackContext, instance=True),
      llm_request=llm_request,
  )

  assert llm_request.contents == original_contents


async def _filter_keeping_one_invocation(
    contents: list[types.Content],
    *,
    transient: list[types.Content] | None = None,
) -> list[types.Content]:
  plugin = ContextFilterPlugin(num_invocations_to_keep=1)
  llm_request = LlmRequest(contents=list(contents))
  if transient:
    llm_request._insert_transient_user_content(transient)
  await plugin.before_model_callback(
      callback_context=mock.create_autospec(CallbackContext, instance=True),
      llm_request=llm_request,
  )
  return llm_request.contents


@pytest.mark.asyncio
async def test_filter_tolerates_content_with_none_parts():
  """A content whose parts are None is dropped like any older content."""
  contents = [
      types.Content(role="user", parts=None),
      _create_content("user", "old_prompt"),
      _create_content("model", "old_answer"),
      _create_content("user", "latest_prompt"),
      _create_content("model", "final_answer"),
  ]

  assert await _filter_keeping_one_invocation(contents) == contents[3:]


@pytest.mark.asyncio
async def test_filter_ignores_function_call_and_response_without_ids():
  """A call and response without ids do not move the split point."""
  contents = [
      _create_content("user", "old_prompt"),
      _create_content("model", "old_answer"),
      _create_content("user", "latest_prompt"),
      types.Content(
          role="model",
          parts=[
              types.Part(
                  function_call=types.FunctionCall(id=None, name="no_id_tool")
              )
          ],
      ),
      types.Content(
          role="user",
          parts=[
              types.Part(
                  function_response=types.FunctionResponse(
                      id=None, name="no_id_tool", response={"ok": True}
                  )
              )
          ],
      ),
      _create_content("model", "final_answer"),
  ]

  assert await _filter_keeping_one_invocation(contents) == contents[2:]


@pytest.mark.asyncio
async def test_filter_keeps_everything_when_response_has_no_matching_call():
  """A function response whose call is never found keeps all contents."""
  contents = [
      _create_content("user", "old_prompt"),
      _create_content("model", "old_answer"),
      _create_content("user", "latest_prompt"),
      _create_function_response_content("orphan_tool", "unmatched_call_id"),
  ]

  assert await _filter_keeping_one_invocation(contents) == contents


@pytest.mark.asyncio
async def test_filter_skips_transient_user_content_as_invocation_start():
  transient = _create_content("user", "dynamic instruction")
  post_tool = [
      _create_content("user", "question"),
      _create_function_call_content("get_weather", "call_1"),
      _create_function_response_content("get_weather", "call_1"),
  ]
  assert await _filter_keeping_one_invocation(
      post_tool, transient=[transient]
  ) == [*post_tool, transient]

  multi_turn = [
      _create_content("user", "old_prompt"),
      _create_content("model", "old_answer"),
      _create_content("user", "latest_prompt"),
  ]
  filtered = await _filter_keeping_one_invocation(
      multi_turn, transient=[transient]
  )
  assert [c.parts[0].text for c in filtered] == [
      "dynamic instruction",
      "latest_prompt",
  ]


async def _build_request_with_static_instructions(
    contents: list[types.Content],
    *,
    num_assets: int = 1,
    dynamic_instruction: types.Content | None = None,
) -> tuple[LlmRequest, list[types.Content]]:
  """Builds a request through the real static_instruction runtime path."""
  llm_request = LlmRequest()
  llm_request.append_instructions(["Base system instruction"])
  asset_parts = [
      types.Part(
          inline_data=types.Blob(
              data=f"img-{i}".encode(),
              mime_type="image/png",
              display_name=f"asset_{i}.png",
          )
      )
      for i in range(num_assets)
  ]
  static_refs = llm_request.append_instructions(
      types.Content(role="user", parts=asset_parts)
  )
  llm_request.contents = list(contents)
  inv_ctx = mock.create_autospec(InvocationContext, instance=True)
  await add_instructions_to_user_content(inv_ctx, llm_request, static_refs)
  if dynamic_instruction is not None:
    await add_instructions_to_user_content(
        inv_ctx, llm_request, [dynamic_instruction]
    )
  return llm_request, static_refs


@pytest.mark.asyncio
async def test_filter_preserves_single_static_instruction_prefix():
  """A static instruction prefix is never counted or dropped as history."""
  contents = [
      _create_content("user", "old_prompt"),
      _create_content("model", "old_answer"),
      _create_content("user", "latest_prompt"),
      _create_content("model", "latest_answer"),
  ]
  plugin = ContextFilterPlugin(num_invocations_to_keep=1)
  llm_request, static_refs = await _build_request_with_static_instructions(
      contents
  )

  await plugin.before_model_callback(
      callback_context=mock.create_autospec(CallbackContext, instance=True),
      llm_request=llm_request,
  )

  assert llm_request.contents == [*static_refs, *contents[2:]]


@pytest.mark.asyncio
async def test_filter_preserves_multi_content_static_prefix_and_transient():
  """Multi-content static prefixes and later dynamic instructions stay intact."""
  dynamic = _create_content("user", "dynamic instruction")
  contents = [
      _create_content("user", "old_prompt"),
      _create_content("model", "old_answer"),
      _create_content("user", "latest_prompt"),
  ]
  plugin = ContextFilterPlugin(num_invocations_to_keep=1)
  llm_request, static_refs = await _build_request_with_static_instructions(
      contents, num_assets=2, dynamic_instruction=dynamic
  )

  await plugin.before_model_callback(
      callback_context=mock.create_autospec(CallbackContext, instance=True),
      llm_request=llm_request,
  )

  assert llm_request.contents == [*static_refs, dynamic, contents[2]]


@pytest.mark.asyncio
async def test_filter_does_not_drop_single_invocation_after_static_prefix():
  """A single invocation with a static prefix must not trigger truncation."""
  contents = [
      _create_content("user", "only_prompt"),
      _create_function_call_content("lookup", "call_1"),
      _create_function_response_content("lookup", "call_1"),
  ]
  plugin = ContextFilterPlugin(num_invocations_to_keep=1)
  llm_request, static_refs = await _build_request_with_static_instructions(
      contents
  )

  await plugin.before_model_callback(
      callback_context=mock.create_autospec(CallbackContext, instance=True),
      llm_request=llm_request,
  )

  assert llm_request.contents == [*static_refs, *contents]


@pytest.mark.asyncio
async def test_filter_preserves_static_prefix_with_orphan_pair_repair():
  """Orphan function_response repair keeps both the pair and static prefix."""
  contents = [
      _create_content("user", "turn_1"),
      _create_content("model", "answer_1"),
      _create_content("user", "turn_2"),
      _create_function_call_content("lookup", "call_2"),
      _create_content("user", "turn_3"),
      _create_function_response_content("lookup", "call_2"),
  ]
  plugin = ContextFilterPlugin(num_invocations_to_keep=1)
  llm_request, static_refs = await _build_request_with_static_instructions(
      contents
  )

  await plugin.before_model_callback(
      callback_context=mock.create_autospec(CallbackContext, instance=True),
      llm_request=llm_request,
  )

  assert llm_request.contents == [*static_refs, *contents[3:]]
