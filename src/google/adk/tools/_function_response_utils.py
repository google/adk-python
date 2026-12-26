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

"""Helpers for locating function responses in an LLM request."""

from __future__ import annotations

from typing import TYPE_CHECKING

from google.genai import types

from ..models._transient_user_content import is_tool_appended_content
from ..models._transient_user_content import is_transient_user_content

if TYPE_CHECKING:
  from ..models.llm_request import LlmRequest


def find_function_responses(
    llm_request: LlmRequest, *, name: str
) -> list[types.FunctionResponse]:
  """Returns responses named ``name`` in the latest turn content.

  Calls the model made in parallel have their responses merged into a single
  content, so one tool can own several parts and cannot assume its response is
  first. Request-scoped ADK context (such as dynamic instructions or preloaded
  memory) and contents appended by earlier loader tools may sit behind the
  function response content; real user messages and model turns are not tracked
  as either and stop the walk, so an earlier turn's responses are never picked
  up even when no model reply separated the turns.
  """
  content = None
  for candidate in reversed(llm_request.contents or ()):
    if is_transient_user_content(
        llm_request, candidate
    ) or is_tool_appended_content(llm_request, candidate):
      continue
    content = candidate
    break
  if content is None or not content.parts:
    return []
  return [
      part.function_response
      for part in content.parts
      if part.function_response is not None
      and part.function_response.name == name
  ]
