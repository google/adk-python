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

from google.adk.models.llm_response import LlmResponse
from google.adk.optimization._gepa_utils import generate_reflection_response
from google.genai import types as genai_types
import pytest


class _FakeLlm:
  """Captures the request instead of calling a model."""

  def __init__(self):
    self.requests = []

  async def generate_content_async(self, request):
    self.requests.append(request)
    yield LlmResponse(
        content=genai_types.Content(
            parts=[genai_types.Part(text="reflected")], role="model"
        )
    )


def _texts(request):
  return [
      (content.role, [part.text for part in content.parts])
      for content in request.contents
  ]


@pytest.mark.asyncio
async def test_string_prompt_is_a_single_user_turn():
  llm = _FakeLlm()
  config = genai_types.GenerateContentConfig(system_instruction="Base.")

  result = await generate_reflection_response(
      llm=llm, model="model", config=config, prompt="Improve it."
  )

  assert result == "reflected"
  assert _texts(llm.requests[0]) == [("user", ["Improve it."])]
  assert llm.requests[0].config.system_instruction == "Base."


@pytest.mark.asyncio
async def test_chat_message_prompt_preserves_roles_and_system_text():
  llm = _FakeLlm()
  config = genai_types.GenerateContentConfig(system_instruction="Base.")

  result = await generate_reflection_response(
      llm=llm,
      model="model",
      config=config,
      prompt=[
          {"role": "system", "content": "Be terse."},
          {"role": "user", "content": "Improve it."},
          {
              "role": "assistant",
              "content": [{"type": "text", "text": "First try."}],
          },
          {"role": "user", "content": "Try again."},
      ],
  )

  assert result == "reflected"
  assert _texts(llm.requests[0]) == [
      ("user", ["Improve it."]),
      ("model", ["First try."]),
      ("user", ["Try again."]),
  ]
  assert llm.requests[0].config.system_instruction == "Base.\n\nBe terse."
  # The shared config must not accumulate system text across calls.
  assert config.system_instruction == "Base."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "existing",
    [
        genai_types.Content(parts=[genai_types.Part(text="Base.")]),
        genai_types.Content(
            parts=[
                genai_types.Part(text="Base."),
                genai_types.Part(text="Be exact."),
            ]
        ),
        genai_types.Part(text="Base."),
    ],
)
async def test_text_system_instruction_keeps_system_role(existing):
  llm = _FakeLlm()
  config = genai_types.GenerateContentConfig(system_instruction=existing)

  await generate_reflection_response(
      llm=llm,
      model="model",
      config=config,
      prompt=[
          {"role": "system", "content": "Be terse."},
          {"role": "developer", "content": "Be kind."},
          {"role": "user", "content": "Improve it."},
      ],
  )

  assert _texts(llm.requests[0]) == [("user", ["Improve it."])]
  merged = llm.requests[0].config.system_instruction
  if isinstance(merged, genai_types.Content):
    assert [part.text for part in merged.parts] == [
        part.text
        for part in (
            existing.parts if isinstance(existing, genai_types.Content) else [existing]
        )
    ] + ["Be terse.\n\nBe kind."]
  else:
    assert merged == [existing, "Be terse.\n\nBe kind."]
  # Shared config unchanged (no accumulation across calls).
  assert config.system_instruction == existing
  if isinstance(existing, genai_types.Content):
    assert len(config.system_instruction.parts) == len(existing.parts)


@pytest.mark.asyncio
async def test_non_text_system_instruction_keeps_fallback_turn():
  llm = _FakeLlm()
  existing = genai_types.Content(
      parts=[
          genai_types.Part(
              inline_data=genai_types.Blob(data=b"x", mime_type="image/png")
          )
      ]
  )
  config = genai_types.GenerateContentConfig(system_instruction=existing)

  await generate_reflection_response(
      llm=llm,
      model="model",
      config=config,
      prompt=[
          {"role": "developer", "content": "Be terse."},
          {"role": "user", "content": "Improve it."},
      ],
  )

  assert _texts(llm.requests[0]) == [
      ("user", ["Be terse."]),
      ("user", ["Improve it."]),
  ]
  assert llm.requests[0].config.system_instruction == existing


@pytest.mark.asyncio
async def test_system_only_prompt_still_sends_a_turn():
  llm = _FakeLlm()

  await generate_reflection_response(
      llm=llm,
      model="model",
      config=genai_types.GenerateContentConfig(),
      prompt=[{"role": "developer", "content": "Be terse."}],
  )

  assert _texts(llm.requests[0]) == [("user", [""])]
  assert llm.requests[0].config.system_instruction == "Be terse."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prompt",
    [
        [],
        [{"role": "critic", "content": "Improve it."}],
        [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}],
        [{"role": "user"}],
    ],
)
async def test_unsupported_prompt_raises_value_error(prompt):
  with pytest.raises(ValueError, match="GEPA reflection"):
    await generate_reflection_response(
        llm=_FakeLlm(),
        model="model",
        config=genai_types.GenerateContentConfig(),
        prompt=prompt,
    )
