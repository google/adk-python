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
from typing import TYPE_CHECKING

from google.adk.platform import time as platform_time
from google.adk.platform import uuid as platform_uuid
from pydantic import alias_generators
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import field_serializer
from pydantic import model_validator

from ..models.llm_response import LlmResponse
from ..utils import _model_copy
from ..utils._schema_utils import top_level_input_keys
from ._node_path_builder import NodePathBuilder
from .event_actions import EventActions

_CONVENIENCE_KWARGS = frozenset({'message', 'state', 'route', 'node_path'})

if TYPE_CHECKING:
  from google.genai import types

  from ..models.cache_metadata import CacheMetadata

TOOL_DISPLAY_NAMES_METADATA_KEY = 'adk:tool_display_names'
"""``Event.custom_metadata`` key mapping called tool names to display titles.

Populated on finalized model response events when one or more called tools
declare a non-empty ``BaseTool.title``. Its value is a ``dict[str, str]`` of
``{function_call_name: title}``. Read it via this constant rather than the
string literal.
"""


### BEGIN_GENERATED_CODE: NodeInfo
### Do not edit, code generation overwrites it.
class NodeInfo(BaseModel):
  """Workflow node metadata attached to an Event."""

  model_config = ConfigDict(
      alias_generator=alias_generators.to_camel,
      populate_by_name=True,
      ser_json_bytes='base64',
      val_json_bytes='base64',
  )

  path: str = ''
  """The path of the node in the workflow.
  In a workflow A, if node B is directly under A, and B emits an event, the
  path will be "A/B". Agent state event will have path as "A".
  """

  output_for: list[str] | None = None
  """Node paths whose output this event represents.

  Set on events that carry an output value. When set, the output field
  of this event is also considered the output for each listed node path
  in the same invocation. For example, ``["wf/A@1/B@1", "wf/A@1"]`` means
  this event's output counts as the output for both.
  """

  message_as_output: bool | None = None
  """When True, this event's content is the node's output.

  No separate output event is needed — the content event already
  carries the output value.
  """
  ### END_GENERATED_CODE: NodeInfo

  @property
  def run_id(self) -> str:
    """The run ID of the node that generated the event."""
    return NodePathBuilder.from_string(self.path).run_id or ''

  @property
  def parent_run_id(self) -> str | None:
    """The run ID of the parent node that dynamically scheduled
    this node. Used to reconstruct dynamic node state from session events."""
    builder = NodePathBuilder.from_string(self.path)
    if builder.parent:
      return builder.parent.run_id
    return None

  @property
  def name(self) -> str:
    """The clean name of the node (without @run_id)."""
    return NodePathBuilder.from_string(self.path).node_name


### BEGIN_GENERATED_CODE: Event
### Do not edit, code generation overwrites it.
class Event(LlmResponse):
  """Represents an event in a conversation between agents and users.

  It is used to store the content of the conversation, as well as the actions
  taken by the agents like function calls, etc.

  When a function-call event invokes tools that declare a non-empty
  ``BaseTool.title``, ``custom_metadata[TOOL_DISPLAY_NAMES_METADATA_KEY]``
  carries ``{function_call_name: title}``.
  """

  model_config = ConfigDict(
      alias_generator=alias_generators.to_camel,
      extra='ignore',
      populate_by_name=True,
      ser_json_bytes='base64',
      val_json_bytes='base64',
  )
  """The pydantic model config."""

  id: str = ''
  """The unique identifier of the event.

  Computed: do not assign the ID. It will be assigned by the session.
  """

  invocation_id: str = ''
  """The invocation ID of the event. Should be non-empty before appending to a session."""

  author: str = ''
  """'user' or the name of the agent, indicating who appended the event to the
  session.
  """

  actions: EventActions = Field(default_factory=EventActions)
  """The actions taken by the agent."""

  output: Any | None = None
  """Generic data output from a workflow node."""

  node_info: NodeInfo = Field(default_factory=NodeInfo)
  """Workflow node metadata (path, run_id, etc.)."""

  long_running_tool_ids: set[str] | None = None
  """Set of ids of the long running function calls.
  Agent client will know from this field about which function call is long running.
  only valid for function call event
  """

  branch: str | None = None
  """The branch of the event.

  The format is like agent_1.agent_2.agent_3, where agent_1 is the parent of
  agent_2, and agent_2 is the parent of agent_3.

  Branch is used when multiple sub-agent shouldn't see their peer agents'
  conversation history.
  """

  isolation_scope: str | None = None
  """Scope tag indicating which logical context this event belongs to.

  When set, the LLM content-builder restricts session events visible to
  an agent to those whose ``isolation_scope`` matches the agent's own
  scope.  One usage today is the Task API: a delegated task agent is
  scoped under the originating function-call id (``<fc_id>``) so it
  sees only its own task's events, isolated from the chat
  coordinator's broader conversation.

  ⚠️ DO NOT USE THIS FIELD DIRECTLY.  It is an internal mechanism that
  may change without notice.  External code should not read, write, or
  rely on its semantics.
  """

  timestamp: float = Field(default_factory=lambda: platform_time.get_time())
  """The timestamp of the event.

  Computed: set to the current time when the event is created.
  """
  ### END_GENERATED_CODE: Event

  __deepcopy__ = _model_copy.deep_copy_model

  @field_serializer('long_running_tool_ids')
  def _serialize_long_running_tool_ids(
      self, value: set[str] | None
  ) -> list[str] | None:
    # A set has no defined iteration order and string hashing is randomized per
    # process, so the default serialization emits these ids in a different
    # order every run. Clients that diff serialized events would then see an
    # unchanged event as changed on every fetch. Emit a sorted list so the same
    # event always serializes identically.
    return None if value is None else sorted(value)

  if TYPE_CHECKING:
    # Static-only signature so type checkers accept the convenience kwargs
    # routed by _accept_convenience_kwargs. Keep in sync with model_fields
    # (tests/unittests/events/test_event_init_signature.py checks this).

    def __init__(
        self,
        *,
        model_version: str | None = ...,
        content: types.Content | None = ...,
        grounding_metadata: types.GroundingMetadata | None = ...,
        partial: bool | None = ...,
        turn_complete: bool | None = ...,
        turn_complete_reason: types.TurnCompleteReason | None = ...,
        interaction_status: types.InteractionStatus | None = ...,
        finish_reason: types.FinishReason | None = ...,
        error_code: str | None = ...,
        error_message: str | None = ...,
        interrupted: bool | None = ...,
        custom_metadata: dict[str, Any] | None = ...,
        usage_metadata: types.GenerateContentResponseUsageMetadata | None = ...,
        cache_creation_token_count: int | None = ...,
        live_session_resumption_update: (
            types.LiveServerSessionResumptionUpdate | None
        ) = ...,
        live_session_id: str | None = ...,
        go_away: types.LiveServerGoAway | None = ...,
        voice_activity: types.VoiceActivity | None = ...,
        input_transcription: types.Transcription | None = ...,
        output_transcription: types.Transcription | None = ...,
        avg_logprobs: float | None = ...,
        logprobs_result: types.LogprobsResult | None = ...,
        cache_metadata: CacheMetadata | None = ...,
        citation_metadata: types.CitationMetadata | None = ...,
        interaction_id: str | None = ...,
        environment_id: str | None = ...,
        invocation_id: str = ...,
        author: str = ...,
        actions: EventActions = ...,
        output: Any | None = ...,
        node_info: NodeInfo = ...,
        long_running_tool_ids: set[str] | None = ...,
        branch: str | None = ...,
        isolation_scope: str | None = ...,
        id: str = ...,
        timestamp: float = ...,
        message: types.ContentUnion | None = None,
        state: dict[str, Any] | None = None,
        route: bool | int | str | list[bool | int | str] | None = None,
        node_path: str | None = None,
    ) -> None:
      ...

  @model_validator(mode='before')
  @classmethod
  def _accept_convenience_kwargs(cls, data: Any) -> Any:
    """Routes convenience kwargs to nested fields.

    Routed kwargs:
      message: ContentUnion -> content (converted via t_content)
      state: dict           -> actions.state_delta
      route: value          -> actions.route
      node_path: str        -> node_info.path

    Subclasses that declare any of these as real fields (or aliases of
    real fields) keep normal field validation behavior.
    """
    if not isinstance(data, dict):
      return data

    # Fast path: no convenience kwarg present, so there is nothing to route;
    # skip the field-table build and the dict copy.
    if _CONVENIENCE_KWARGS.isdisjoint(data):
      return data

    data = dict(data)
    field_names = top_level_input_keys(cls.model_fields)
    message = None if 'message' in field_names else data.pop('message', None)
    state = None if 'state' in field_names else data.pop('state', None)
    route = None if 'route' in field_names else data.pop('route', None)
    node_path = (
        None if 'node_path' in field_names else data.pop('node_path', None)
    )

    if message is not None:
      if data.get('content') is not None:
        raise ValueError(
            "'message' and 'content' are mutually exclusive."
            ' Use one or the other.'
        )
      from google.genai import _transformers

      data['content'] = _transformers.t_content(message)

    if state is not None or route is not None:
      actions = data.get('actions')
      actions_dict: dict[str, Any] | None = None
      if actions is None:
        actions_dict = {}
      elif isinstance(actions, EventActions):
        actions_dict = actions.model_dump()
      elif isinstance(actions, dict):
        actions_dict = dict(actions)
      # If actions is an unexpected type, skip the transformation and let
      # Pydantic's normal field validation report the error.
      if actions_dict is not None:
        if state is not None:
          actions_dict['state_delta'] = state
        if route is not None:
          actions_dict['route'] = route
        data['actions'] = actions_dict

    if node_path is not None:
      node_info = data.get('node_info')
      node_info_dict: dict[str, Any] | None = None
      if node_info is None:
        node_info_dict = {}
      elif isinstance(node_info, NodeInfo):
        node_info_dict = node_info.model_dump()
      elif isinstance(node_info, dict):
        node_info_dict = dict(node_info)
      # If node_info is an unexpected type, skip the transformation and let
      # Pydantic's normal field validation report the error.
      if node_info_dict is not None:
        node_info_dict['path'] = node_path
        data['node_info'] = node_info_dict

    return data

  @property
  def message(self) -> Any:
    """Alias for content. Returns the user-facing message of the event.

    Subclasses may declare ``message`` as a real field (see
    ``_accept_convenience_kwargs``, which already routes construction kwargs to
    such fields). When they do, return that field's value so reads stay
    consistent with construction and serialization instead of returning the
    ``content`` alias. The return type is ``Any`` because such a subclass field
    may be typed differently (e.g. ``str``); for a plain ``Event`` this returns
    ``Optional[types.Content]``.
    """
    if 'message' in type(self).model_fields:
      return self.__dict__.get('message')
    return self.content

  @message.setter
  def message(self, value: Any) -> None:
    """Sets the content of the event (or a subclass ``message`` field)."""
    if 'message' in type(self).model_fields:
      # Route through Pydantic so a subclass field's validators/type are
      # enforced. A direct __dict__ write would skip validation, and
      # object.__setattr__/self.message would recurse through this property.
      self.__pydantic_validator__.validate_assignment(self, 'message', value)
      return
    if value is not None:
      from google.genai import _transformers

      self.content = _transformers.t_content(value)
    else:
      self.content = None

  @property
  def node_name(self) -> str:
    """The name of the node that generated the event."""
    if self.actions.agent_state or self.actions.end_of_agent:
      return ''
    return self.node_info.name

  def model_post_init(self, __context: Any) -> None:
    """Post initialization logic for the event."""
    # Generates a random ID for the event.
    if not self.id:
      self.id = Event.new_id()

  def is_final_response(self) -> bool:
    """Returns whether the event is the final response of an agent.

    Application and UI layers can rely on this helper to detect a complete,
    user-facing response instead of replicating its logic.

    Note that when multiple agents participate in one invocation, there could be
    one event has `is_final_response()` as True for each participating agent.
    """
    if self.actions.skip_summarization or self.long_running_tool_ids:
      return True
    if (
        bool(self.error_code)
        and not self.partial
        and not self.get_function_calls()
    ):
      return True
    return (
        not self.get_function_calls()
        and not self.get_function_responses()
        and not self.partial
        and not self.has_trailing_code_execution_result()
    )

  def has_trailing_code_execution_result(
      self,
  ) -> bool:
    """Returns whether the event has a trailing code execution result."""
    if self.content:
      if self.content.parts:
        return self.content.parts[-1].code_execution_result is not None
    return False

  @staticmethod
  def new_id() -> str:
    return platform_uuid.new_uuid()
