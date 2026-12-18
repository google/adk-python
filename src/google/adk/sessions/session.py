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

from . import _session_util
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

  _stored_event_ids: _session_util.StoredEventIds = PrivateAttr(
      default_factory=_session_util.StoredEventIds
  )
  """Internal cache of the ids in `events`, kept by InMemorySessionService."""

  def __getstate__(self) -> dict[Any, Any]:
    """Returns the pickle state without the event id cache.

    The cache can be read again from `events`. Without it, the pickle holds
    what it held before the cache existed, so code that has no
    `StoredEventIds` can load it.
    """
    state = super().__getstate__()
    private = state.get('__pydantic_private__')
    if private and '_stored_event_ids' in private:
      state['__pydantic_private__'] = {
          k: v for k, v in private.items() if k != '_stored_event_ids'
      }
    return state

  def __setstate__(self, state: dict[Any, Any]) -> None:
    """Restores the pickle state and gives the session an empty id cache."""
    super().__setstate__(state)
    private = self.__pydantic_private__
    if private is not None:
      object.__setattr__(
          self,
          '__pydantic_private__',
          {**private, '_stored_event_ids': _session_util.StoredEventIds()},
      )
