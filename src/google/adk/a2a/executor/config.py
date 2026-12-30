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

import dataclasses
from typing import Awaitable
from typing import Callable

from a2a.server.agent_execution.context import RequestContext
from a2a.server.events import Event as A2AEvent
from a2a.types import TaskStatusUpdateEvent
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import model_validator
from typing_extensions import Self

from ...events.event import Event
from ..converters._file_uri_policy import FileUriPolicy
from ..converters._user_parts import to_user_parts
from ..converters.event_converter import AdkEventToA2AEventsConverter
from ..converters.event_converter import convert_event_to_a2a_events as legacy_convert_event_to_a2a_events
from ..converters.from_adk_event import AdkEventToA2AEventsConverter as AdkEventToA2AEventsConverterImpl
from ..converters.from_adk_event import convert_event_to_a2a_events as convert_event_to_a2a_events_impl
from ..converters.part_converter import A2APartToGenAIPartConverter
from ..converters.part_converter import convert_a2a_part_to_genai_part
from ..converters.part_converter import convert_genai_part_to_a2a_part
from ..converters.part_converter import GenAIPartToA2APartConverter
from ..converters.part_converter import make_a2a_part_converter
from ..converters.request_converter import A2ARequestToAgentRunRequestConverter
from ..converters.request_converter import AgentRunRequest
from ..converters.request_converter import convert_a2a_request_to_agent_run_request
from .executor_context import ExecutorContext


@dataclasses.dataclass
class ExecuteInterceptor:
  """Interceptor for the A2aAgentExecutor."""

  before_agent: Callable[[RequestContext], Awaitable[RequestContext]] | None = (
      None
  )
  """Hook executed before the agent starts processing the request.

    Allows inspection or modification of the incoming request context.
    Must return a valid `RequestContext` to continue execution.
  """

  after_event: (
      Callable[
          [ExecutorContext, A2AEvent, Event],
          Awaitable[A2AEvent | list[A2AEvent] | None],
      ]
      | None
  ) = None
  """Hook executed after an ADK event is converted to an A2A event.

    Allows mutating the outgoing event before it is enqueued.
    Return `None` to filter out and drop the event entirely,
    which also halts any subsequent interceptors in the chain.
    """

  after_agent: (
      Callable[
          [ExecutorContext, TaskStatusUpdateEvent],
          Awaitable[TaskStatusUpdateEvent],
      ]
      | None
  ) = None
  """Hook executed after the agent finishes and the final event is prepared.

    Allows inspection or modification of the terminal status event (e.g.,
    completed or failed) before it is enqueued. Must return a valid
    `TaskStatusUpdateEvent`.
  """


class A2aAgentExecutorConfig(BaseModel):
  """Configuration for the A2aAgentExecutor."""

  model_config = ConfigDict(arbitrary_types_allowed=True)

  a2a_part_converter: A2APartToGenAIPartConverter = (
      convert_a2a_part_to_genai_part
  )
  file_uri_policy: FileUriPolicy | None = None
  """Controls which inbound A2A file URIs may reach the model.

  When unset, ``DEFAULT_POLICY`` applies and replaces file URIs with a text
  placeholder. Mutually exclusive with a custom ``a2a_part_converter``.
  """
  gen_ai_part_converter: GenAIPartToA2APartConverter = (
      convert_genai_part_to_a2a_part
  )
  request_converter: A2ARequestToAgentRunRequestConverter = (
      convert_a2a_request_to_agent_run_request
  )
  event_converter: AdkEventToA2AEventsConverter = (
      legacy_convert_event_to_a2a_events
  )
  """Set up the default event converter implementation to be used by the legacy agent executor implementation."""

  adk_event_converter: AdkEventToA2AEventsConverterImpl = (
      convert_event_to_a2a_events_impl
  )
  """Set up the imlp event converter implementation to be used by the new agent executor implementation."""

  execute_interceptors: list[ExecuteInterceptor] | None = None

  @model_validator(mode='after')
  def _validate_file_uri_policy(self) -> Self:
    if (
        self.file_uri_policy is not None
        and self.a2a_part_converter is not convert_a2a_part_to_genai_part
    ):
      raise ValueError(
          'Set file_uri_policy or a2a_part_converter, not both; a custom'
          ' converter can delegate to make_a2a_part_converter(policy).'
      )
    return self

  def _effective_a2a_part_converter(self) -> A2APartToGenAIPartConverter:
    if self.file_uri_policy is not None:
      return make_a2a_part_converter(self.file_uri_policy)
    return self.a2a_part_converter

  def _convert_request(self, context: RequestContext) -> AgentRunRequest:
    """Runs ``request_converter`` and keeps only parts a caller may send."""
    run_request = self.request_converter(
        context, self._effective_a2a_part_converter()
    )
    message = run_request.new_message
    if message is not None and message.parts:
      message.parts = to_user_parts(message.parts)
    return run_request
