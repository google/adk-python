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
from typing import cast

from pydantic import alias_generators
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import field_serializer
from pydantic import PrivateAttr
from pydantic import SerializerFunctionWrapHandler
from pydantic_core import PydanticSerializationError

from ..events.event import Event
from ..events.event_actions import _coerce_non_utf8_bytes
from ..utils import _model_copy


### BEGIN_GENERATED_CODE: Session
### Do not edit, code generation overwrites it.
class Session(BaseModel):
  """Represents a series of interactions between a user and agents."""

  model_config = ConfigDict(
      alias_generator=alias_generators.to_camel,
      arbitrary_types_allowed=True,
      extra='forbid',
      populate_by_name=True,
  )
  """The pydantic model config."""

  id: str = Field(
      description="""Unique identifier of the session.""",
      examples=['session-abc123'],
  )

  app_name: str = Field(
      description="""Application name that owns the session.""",
      examples=['hello_world'],
  )

  user_id: str = Field(
      description="""User ID that owns the session.""", examples=['user-123']
  )

  state: dict[str, Any] = Field(
      default_factory=dict,
      description="""Current persisted session state.""",
      examples=[{'locale': 'en-US'}],
  )

  events: list[Event] = Field(
      default_factory=list,
      description="""Ordered event history for the session, including user, model, and tool events (e.g. user
input, model response, function call/response).""",
  )

  last_update_time: float = Field(
      default=0.0,
      description="""Unix timestamp in seconds for the most recent session update.""",
      examples=[1742000000.0],
  )
  ### END_GENERATED_CODE: Session

  __deepcopy__ = _model_copy.deep_copy_model

  @field_serializer('state', mode='wrap')  # type: ignore[misc, untyped-decorator]
  def _serialize_state(
      self, value: dict[str, Any], handler: SerializerFunctionWrapHandler
  ) -> dict[str, Any]:
    try:
      return cast(dict[str, Any], handler(value))
    except (PydanticSerializationError, UnicodeDecodeError):
      return cast(dict[str, Any], handler(_coerce_non_utf8_bytes(value)))

  _storage_update_marker: str | None = PrivateAttr(default=None)
  """Internal storage revision marker used for stale-session detection."""

  _unstored_event_count: int = PrivateAttr(default=0)
  """Number of events in `events` that ADK added without storing them."""
