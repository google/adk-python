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

"""Internal helpers for request-scoped transient and tool-appended contents."""

from __future__ import annotations

from typing import TYPE_CHECKING

from google.genai import types

if TYPE_CHECKING:
  from .llm_request import LlmRequest


def is_transient_user_content(
    llm_request: LlmRequest, content: types.Content
) -> bool:
  """Returns whether ADK inserted ``content`` rather than the user."""
  transient = getattr(llm_request, "_transient_user_contents", None)
  return type(transient) is list and any(
      content is added for added in transient
  )


def is_tool_appended_content(
    llm_request: LlmRequest, content: types.Content
) -> bool:
  """Returns whether a tool appended ``content`` for this request."""
  appended = getattr(llm_request, "_tool_appended_contents", None)
  return type(appended) is list and any(content is added for added in appended)


def last_non_transient_content(
    llm_request: LlmRequest,
) -> types.Content | None:
  """Returns the last content not inserted as transient ADK context."""
  for content in reversed(llm_request.contents or ()):
    if not is_transient_user_content(llm_request, content):
      return content
  return None


def last_conversation_content(
    llm_request: LlmRequest,
) -> types.Content | None:
  """Returns the last content that is neither transient nor tool-appended.

  This is the latest turn of the conversation itself, such as the function
  response content, even when loader tools appended contents after it.
  """
  for content in reversed(llm_request.contents or ()):
    if not is_transient_user_content(
        llm_request, content
    ) and not is_tool_appended_content(llm_request, content):
      return content
  return None


def append_tool_content(
    llm_request: LlmRequest, content: types.Content
) -> None:
  """Appends request-scoped user content from a tool and tracks it."""
  llm_request.contents.append(content)
  appended = getattr(llm_request, "_tool_appended_contents", None)
  if type(appended) is list:
    appended.append(content)
