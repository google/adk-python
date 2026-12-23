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

from abc import abstractmethod
from typing import AsyncGenerator
from typing import Optional

from google.genai import types

from .llm_response import LlmResponse

RealtimeInput = (
    types.Blob
    | types.ActivityStart
    | types.ActivityEnd
    | types.LiveClientRealtimeInput
)
"""Inputs the live flow passes to `BaseLlmConnection.send_realtime`."""


class BaseLlmConnection:
  """The base class for a live model connection."""

  @abstractmethod
  async def send_history(
      self, history: list[types.Content], *, turn_complete: bool | None = None
  ) -> None:
    """Sends the conversation history to the model.

    You call this method right after setting up the model connection.
    The model will respond if the last content is from user; otherwise, it will
    wait for new user input before responding.

    Args:
      history: The conversation history to send to the model.
      turn_complete: Whether the replayed history asks for an immediate model
        response. `None` keeps the connection's default inference from the last
        content's role. The live flow passes an explicit value only to
        connections that accept it, when cross-agent fencing has rewritten a
        completed model turn into user-role context, so the model does not
        answer a turn it already answered.
    """
    pass

  @abstractmethod
  async def send_content(self, content: types.Content) -> None:
    """Sends a user content to the model.

    The model will respond immediately upon receiving the content.
    If you send function responses, all parts in the content should be function
    responses.

    Args:
      content: The content to send to the model.
    """
    pass

  async def _send_content(
      self, content: types.Content, *, partial: bool = False
  ) -> None:
    """Sends content, optionally as a partial (non-turn-completing) update.

    The default implementation ignores ``partial`` and completes the turn.
    Connections that support turn-based partial updates override this.

    Args:
      content: The content to send to the model.
      partial: Whether this content is a partial turn update that does not
        complete the model turn.
    """
    await self.send_content(content)

  @abstractmethod
  async def send_realtime(self, blob: types.Blob) -> None:
    """Sends a chunk of audio or a frame of video to the model in realtime.

    The model may not respond immediately upon receiving the blob. It will do
    voice activity detection and decide when to respond.

    Args:
      blob: The blob to send to the model.
    """
    pass

  @abstractmethod
  async def send_context_update(
      self,
      *,
      system_instruction: Optional[str] = None,
      tools: Optional[types.ToolListUnion] = None,
  ) -> None:
    """Replaces the instruction or tools on the open connection.

    Args:
      system_instruction: The new instruction, or None to keep the current one.
      tools: The new tools, or None to keep the current ones.
    """
    pass

  @abstractmethod
  async def receive(self) -> AsyncGenerator[LlmResponse, None]:
    """Receives the model response using the llm server connection.

    Args: None.

    Yields:
      LlmResponse: The model response.
    """
    # A value-bearing yield keeps this abstract method an async generator.
    yield LlmResponse()

  @abstractmethod
  async def close(self) -> None:
    """Closes the llm server connection."""
    pass
