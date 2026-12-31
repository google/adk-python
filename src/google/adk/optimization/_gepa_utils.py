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

from typing import Any
from typing import TypeAlias

from google.genai import types as genai_types

from ..agents.llm_agent import Agent
from ..models.base_llm import BaseLlm
from ..models.llm_request import LlmRequest
from ..utils.context_utils import Aclosing

# This is GEPA's public LanguageModel input contract.
GEPAPrompt: TypeAlias = str | list[dict[str, Any]]


def require_static_instruction(agent: Agent) -> str:
  """Returns the instruction that can seed an offline GEPA optimization."""
  instruction = agent.instruction
  if not isinstance(instruction, str):
    raise ValueError(
        "GEPA optimization requires initial_agent.instruction to be a static"
        " string; request-scoped instruction providers cannot be resolved"
        " without an invocation context."
    )
  return instruction


def _message_text(content: Any) -> str:
  """Returns the text of a GEPA chat message content value."""
  if isinstance(content, str):
    return content
  if isinstance(content, list):
    texts = []
    for part in content:
      if (
          isinstance(part, dict)
          and part.get("type") in ("text", "input_text")
          and isinstance(part.get("text"), str)
      ):
        texts.append(part["text"])
      else:
        raise ValueError(
            "GEPA reflection messages must contain text content only;"
            f" got part {part!r}."
        )
    return "".join(texts)
  raise ValueError(
      "GEPA reflection messages must contain text content only;"
      f" got {content!r}."
  )


def _is_text_part(part: Any) -> bool:
  """Returns whether a Part carries text and nothing else."""
  return (
      isinstance(part, genai_types.Part)
      and part.text is not None
      and set(part.model_dump(exclude_none=True)) == {"text"}
  )


def _prompt_request(
    prompt: GEPAPrompt,
    config: genai_types.GenerateContentConfig,
) -> tuple[list[genai_types.Content], genai_types.GenerateContentConfig]:
  """Converts a GEPA prompt to request contents and config.

  GEPA may call its reflection language model with a plain string or with
  chat messages (``[{"role": ..., "content": ...}, ...]``). System and
  developer messages become the request system instruction, on a copy of
  ``config`` so a config shared across reflection calls never accumulates
  instructions from earlier calls.
  """
  if isinstance(prompt, str):
    return [
        genai_types.Content(parts=[genai_types.Part(text=prompt)], role="user")
    ], config
  if not prompt:
    raise ValueError("GEPA reflection prompt must not be empty.")

  system_texts: list[str] = []
  contents: list[genai_types.Content] = []
  for message in prompt:
    role = message.get("role")
    text = _message_text(message.get("content"))
    if role in ("system", "developer"):
      system_texts.append(text)
    elif role in ("assistant", "model"):
      contents.append(
          genai_types.Content(parts=[genai_types.Part(text=text)], role="model")
      )
    elif role in ("user", "tool", "function"):
      contents.append(
          genai_types.Content(parts=[genai_types.Part(text=text)], role="user")
      )
    else:
      raise ValueError(f"Unsupported GEPA reflection message role: {role!r}.")

  if system_texts:
    existing = config.system_instruction
    if existing is None or isinstance(existing, str):
      config = config.model_copy(deep=True)
      config.system_instruction = "\n\n".join(
          [existing, *system_texts] if existing else system_texts
      )
    elif isinstance(existing, list):
      config = config.model_copy(deep=True)
      config.system_instruction = [*existing, *system_texts]
    elif isinstance(existing, genai_types.Content) and existing.parts and all(
        _is_text_part(part) for part in existing.parts
    ):
      config = config.model_copy(deep=True)
      config.system_instruction.parts.append(
          genai_types.Part(text="\n\n".join(system_texts))
      )
    elif _is_text_part(existing):
      config = config.model_copy(deep=True)
      config.system_instruction = [
          config.system_instruction,
          "\n\n".join(system_texts),
      ]
    else:
      # A non-text Content, Part, or File system instruction cannot be
      # merged with text without losing it, so keep the GEPA system text
      # as a leading user turn instead.
      contents.insert(
          0,
          genai_types.Content(
              parts=[genai_types.Part(text="\n\n".join(system_texts))],
              role="user",
          ),
      )
  if not contents:
    contents.append(
        genai_types.Content(parts=[genai_types.Part(text="")], role="user")
    )
  return contents, config


async def generate_reflection_response(
    *,
    llm: BaseLlm,
    model: str,
    config: genai_types.GenerateContentConfig,
    prompt: GEPAPrompt,
) -> str:
  """Runs one GEPA reflection request and returns all non-thought text."""
  contents, config = _prompt_request(prompt, config)
  request = LlmRequest(
      model=model,
      config=config,
      contents=contents,
  )
  async with Aclosing(llm.generate_content_async(request)) as responses:
    # only one yield expected so no need to loop
    response = await responses.__anext__()
    content = response.content
    if not content or not content.parts:
      return ""
    return "".join(
        part.text for part in content.parts if part.text and not part.thought
    )
