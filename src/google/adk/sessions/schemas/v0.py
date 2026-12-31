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
"""V0 database schema for ADK versions from 1.19.0 to 1.21.0.

This module defines SQLAlchemy models for storing session and event data
in a relational database with the EventActions object using pickle
serialization. To migrate from the schemas in earlier ADK versions to this
v0 schema, see
https://github.com/google/adk-python/blob/main/docs/upgrading_from_1_22_0.md.

The latest schema is defined in `v1.py`. That module uses JSON serialization
for the EventActions data as well as other fields in the `events` table.
"""

from __future__ import annotations

from datetime import datetime
from datetime import timezone
import json
import logging
import pickle
from typing import Any
from typing import cast

from google.adk.platform import uuid as platform_uuid
from google.genai import types
from sqlalchemy import Boolean
from sqlalchemy import desc
from sqlalchemy import Dialect
from sqlalchemy import ForeignKeyConstraint
from sqlalchemy import func
from sqlalchemy import Index
from sqlalchemy import Text
from sqlalchemy.dialects import mysql
from sqlalchemy.ext.mutable import MutableDict
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.orm import Mapped
from sqlalchemy.orm import mapped_column
from sqlalchemy.orm import relationship
from sqlalchemy.types import PickleType
from sqlalchemy.types import String
from sqlalchemy.types import TypeDecorator
from sqlalchemy.types import TypeEngine

from .. import _restricted_pickle
from .. import _session_util
from ...events.event import Event
from ...events.event_actions import EventActions
from ..session import Session
from .shared import DEFAULT_MAX_KEY_LENGTH
from .shared import DEFAULT_MAX_VARCHAR_LENGTH
from .shared import DynamicJSON
from .shared import PreciseTimestamp
from .shared import timestamp_to_utc_datetime
from .shared import utc_datetime_to_timestamp

logger = logging.getLogger("google_adk." + __name__)

_TRUNCATION_SUFFIX = "...[truncated]"


def _truncate_str(value: str | None, max_length: int) -> str | None:
  """Truncates a string to fit within *max_length* characters.

  Old databases may still carry ``VARCHAR(N)`` columns that were never
  ALTERed after ADK upgraded the schema definition to ``TEXT``.  Truncating
  before the INSERT prevents a ``StringDataRightTruncationError`` crash.
  """
  if value is not None and len(value) > max_length:
    truncated = value[: max_length - len(_TRUNCATION_SUFFIX)] + (
        _TRUNCATION_SUFFIX
    )
    logger.warning(
        "Truncated value from %d to %d characters to fit database"
        " column constraint. Run the appropriate ALTER TABLE command"
        " or migrate to the v1 schema to store full-length values.",
        len(value),
        max_length,
    )
    return truncated
  return value


class DynamicPickleType(TypeDecorator[object]):  # type: ignore[misc]
  """Represents a type that can be pickled.

  Values read back from the database are untrusted input, so they are always
  unpickled through the restricted unpickler.
  """

  impl = PickleType(pickler=_restricted_pickle)
  # Behavior depends only on the dialect, which the compiled cache already
  # keys on, so statements using this type are safe to cache.
  cache_ok = True

  def load_dialect_impl(self, dialect: Dialect) -> TypeEngine[Any]:
    if dialect.name in ("mysql", "mariadb"):
      return dialect.type_descriptor(mysql.LONGBLOB())
    if dialect.name == "spanner+spanner":
      from google.cloud.sqlalchemy_spanner.sqlalchemy_spanner import SpannerPickleType

      return dialect.type_descriptor(SpannerPickleType())
    return self.impl_instance

  def process_bind_param(
      self, value: object | None, dialect: Dialect
  ) -> object | None:
    """Ensures the pickled value is a bytes object before passing it to the database dialect."""
    if value is not None:
      if dialect.name in ("spanner+spanner", "mysql", "mariadb"):
        return pickle.dumps(value)
    return value

  def process_result_value(
      self, value: object | None, dialect: Dialect
  ) -> object | None:
    """Ensures the raw bytes from the database are unpickled back into a Python object."""
    if value is not None:
      if dialect.name in ("spanner+spanner", "mysql", "mariadb"):
        decoded: object = _restricted_pickle.loads(
            cast("bytes | bytearray", value)
        )
        return decoded
    return value


class Base(DeclarativeBase):
  """Base class for v0 database tables."""

  pass


class StorageSession(Base):
  """Represents a session stored in the database."""

  __tablename__ = "sessions"
  __table_args__ = (
      # Serves list_sessions: filter by app and user, page by update time.
      Index(
          "idx_sessions_app_user_update_time_id",
          "app_name",
          "user_id",
          "update_time",
          "id",
      ),
  )

  app_name: Mapped[str] = mapped_column(
      String(DEFAULT_MAX_KEY_LENGTH), primary_key=True
  )
  user_id: Mapped[str] = mapped_column(
      String(DEFAULT_MAX_KEY_LENGTH), primary_key=True
  )
  id: Mapped[str] = mapped_column(
      String(DEFAULT_MAX_KEY_LENGTH),
      primary_key=True,
      default=platform_uuid.new_uuid,
  )

  state: Mapped[MutableDict[str, Any]] = mapped_column(
      MutableDict.as_mutable(DynamicJSON), default=dict
  )

  create_time: Mapped[datetime] = mapped_column(
      PreciseTimestamp, default=func.now()
  )
  # No `onupdate=func.now()` here: `DatabaseSessionService.append_event`
  # always sets this column explicitly. An `onupdate` default would only
  # fire when SQLAlchemy considers the column unchanged (the new event's
  # timestamp equals the one already stored) but another column, such as
  # `state`, did change -- writing the database's own clock over the
  # explicit value and desynchronizing the in-memory revision marker read
  # before commit from what is actually in storage.
  update_time: Mapped[datetime] = mapped_column(
      PreciseTimestamp, default=func.now()
  )

  storage_events: Mapped[list[StorageEvent]] = relationship(
      "StorageEvent",
      back_populates="storage_session",
  )

  def __repr__(self) -> str:
    return f"<StorageSession(id={self.id}, update_time={self.update_time})>"

  @property
  def update_timestamp_tz(self) -> float:
    """Returns the update timestamp as a POSIX timestamp.

    This is a compatibility alias for callers that used the pre-`main` API.
    """
    return self.get_update_timestamp()

  def get_update_timestamp(self) -> float:
    """Returns the time zone aware update timestamp."""
    if self.update_time.tzinfo is None:
      # SQLite and PostgreSQL do not support timezone. SQLAlchemy returns a naive datetime
      # object without timezone information. We need to convert it to UTC
      # manually.
      return self.update_time.replace(tzinfo=timezone.utc).timestamp()
    return self.update_time.timestamp()

  def get_update_marker(self) -> str:
    """Returns a stable revision marker for optimistic concurrency checks."""
    update_time = self.update_time
    if update_time.tzinfo is not None:
      update_time = update_time.astimezone(timezone.utc)
    return update_time.isoformat(timespec="microseconds")

  def to_session(
      self,
      state: dict[str, Any] | None = None,
      events: list[Event] | None = None,
  ) -> Session:
    """Converts the storage session to a session object."""
    if state is None:
      state = {}
    if events is None:
      events = []

    session = Session(
        app_name=self.app_name,
        user_id=self.user_id,
        id=self.id,
        state=state,
        events=events,
        last_update_time=self.get_update_timestamp(),
    )
    session._storage_update_marker = self.get_update_marker()
    return session


class StorageEvent(Base):
  """Represents an event stored in the database."""

  __tablename__ = "events"

  id: Mapped[str] = mapped_column(
      String(DEFAULT_MAX_KEY_LENGTH), primary_key=True
  )
  app_name: Mapped[str] = mapped_column(
      String(DEFAULT_MAX_KEY_LENGTH), primary_key=True
  )
  user_id: Mapped[str] = mapped_column(
      String(DEFAULT_MAX_KEY_LENGTH), primary_key=True
  )
  session_id: Mapped[str] = mapped_column(
      String(DEFAULT_MAX_KEY_LENGTH), primary_key=True
  )

  invocation_id: Mapped[str] = mapped_column(String(DEFAULT_MAX_VARCHAR_LENGTH))
  author: Mapped[str] = mapped_column(String(DEFAULT_MAX_VARCHAR_LENGTH))
  actions: Mapped[EventActions] = mapped_column(DynamicPickleType)
  long_running_tool_ids_json: Mapped[str | None] = mapped_column(
      Text, nullable=True
  )
  branch: Mapped[str | None] = mapped_column(
      String(DEFAULT_MAX_VARCHAR_LENGTH), nullable=True
  )
  timestamp: Mapped[datetime] = mapped_column(
      PreciseTimestamp, default=func.now()
  )

  # === Fields from llm_response.py ===
  content: Mapped[dict[str, Any] | None] = mapped_column(
      DynamicJSON, nullable=True
  )
  grounding_metadata: Mapped[dict[str, Any] | None] = mapped_column(
      DynamicJSON, nullable=True
  )
  custom_metadata: Mapped[dict[str, Any] | None] = mapped_column(
      DynamicJSON, nullable=True
  )
  usage_metadata: Mapped[dict[str, Any] | None] = mapped_column(
      DynamicJSON, nullable=True
  )
  citation_metadata: Mapped[dict[str, Any] | None] = mapped_column(
      DynamicJSON, nullable=True
  )

  partial: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
  turn_complete: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
  error_code: Mapped[str | None] = mapped_column(
      String(DEFAULT_MAX_VARCHAR_LENGTH), nullable=True
  )
  error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
  interrupted: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
  input_transcription: Mapped[dict[str, Any] | None] = mapped_column(
      DynamicJSON, nullable=True
  )
  output_transcription: Mapped[dict[str, Any] | None] = mapped_column(
      DynamicJSON, nullable=True
  )

  storage_session: Mapped[StorageSession] = relationship(
      "StorageSession",
      back_populates="storage_events",
  )

  __table_args__ = (
      ForeignKeyConstraint(
          ["app_name", "user_id", "session_id"],
          ["sessions.app_name", "sessions.user_id", "sessions.id"],
          ondelete="CASCADE",
      ),
      Index(
          "idx_events_app_user_session_ts_id",
          "app_name",
          "user_id",
          "session_id",
          desc("timestamp"),
          desc("id"),
      ),
  )

  @classmethod
  def stored_event_fields(cls) -> frozenset[str]:
    """Returns the names of the event fields this table has a column for.

    Read off the columns rather than listed, so it cannot drift from them. The
    legacy layout is frozen, so any event field outside this set is one the
    table can never hold.
    """
    names = set(cls.__mapper__.columns.keys())
    names.discard("long_running_tool_ids_json")
    names.add("long_running_tool_ids")
    return frozenset(names)

  @property
  def long_running_tool_ids(self) -> set[str]:
    return (
        set(json.loads(self.long_running_tool_ids_json))
        if self.long_running_tool_ids_json
        else set()
    )

  @long_running_tool_ids.setter
  def long_running_tool_ids(self, value: set[str] | None) -> None:
    if value is None:
      self.long_running_tool_ids_json = None
    else:
      self.long_running_tool_ids_json = json.dumps(list(value))

  @classmethod
  def from_event(cls, session: Session, event: Event) -> StorageEvent:
    storage_event = StorageEvent(
        id=event.id,
        invocation_id=event.invocation_id,
        author=event.author,
        branch=event.branch,
        actions=event.actions,
        session_id=session.id,
        app_name=session.app_name,
        user_id=session.user_id,
        timestamp=timestamp_to_utc_datetime(event.timestamp),
        long_running_tool_ids=event.long_running_tool_ids,
        partial=event.partial,
        turn_complete=event.turn_complete,
        error_code=event.error_code,
        error_message=_truncate_str(
            event.error_message, DEFAULT_MAX_VARCHAR_LENGTH
        ),
        interrupted=event.interrupted,
    )
    if event.content:
      storage_event.content = event.content.model_dump(
          exclude_none=True, mode="json"
      )
    if event.grounding_metadata:
      storage_event.grounding_metadata = event.grounding_metadata.model_dump(
          exclude_none=True, mode="json"
      )
    if event.custom_metadata:
      storage_event.custom_metadata = event.custom_metadata
    if event.usage_metadata:
      storage_event.usage_metadata = event.usage_metadata.model_dump(
          exclude_none=True, mode="json"
      )
    if event.citation_metadata:
      storage_event.citation_metadata = event.citation_metadata.model_dump(
          exclude_none=True, mode="json"
      )
    if event.input_transcription:
      storage_event.input_transcription = event.input_transcription.model_dump(
          exclude_none=True, mode="json"
      )
    if event.output_transcription:
      storage_event.output_transcription = (
          event.output_transcription.model_dump(exclude_none=True, mode="json")
      )
    return storage_event

  def to_event(self) -> Event:
    return Event(
        id=self.id,
        invocation_id=self.invocation_id,
        author=self.author,
        branch=self.branch,
        # This is needed as previous ADK version pickled actions might not have
        # value defined in the current version of the EventActions model.
        actions=(
            EventActions.model_validate(self.actions.model_dump())
            if self.actions
            else EventActions()
        ),
        timestamp=utc_datetime_to_timestamp(self.timestamp),
        long_running_tool_ids=self.long_running_tool_ids,
        partial=self.partial,
        turn_complete=self.turn_complete,
        error_code=self.error_code,
        error_message=self.error_message,
        interrupted=self.interrupted,
        custom_metadata=self.custom_metadata,
        content=_session_util.decode_model(self.content, types.Content),
        grounding_metadata=_session_util.decode_model(
            self.grounding_metadata, types.GroundingMetadata
        ),
        usage_metadata=_session_util.decode_model(
            self.usage_metadata, types.GenerateContentResponseUsageMetadata
        ),
        citation_metadata=_session_util.decode_model(
            self.citation_metadata, types.CitationMetadata
        ),
        input_transcription=_session_util.decode_model(
            self.input_transcription, types.Transcription
        ),
        output_transcription=_session_util.decode_model(
            self.output_transcription, types.Transcription
        ),
    )


class StorageAppState(Base):
  """Represents an app state stored in the database."""

  __tablename__ = "app_states"

  app_name: Mapped[str] = mapped_column(
      String(DEFAULT_MAX_KEY_LENGTH), primary_key=True
  )
  state: Mapped[MutableDict[str, Any]] = mapped_column(
      MutableDict.as_mutable(DynamicJSON), default=dict
  )
  update_time: Mapped[datetime] = mapped_column(
      PreciseTimestamp, default=func.now(), onupdate=func.now()
  )


class StorageUserState(Base):
  """Represents a user state stored in the database."""

  __tablename__ = "user_states"

  app_name: Mapped[str] = mapped_column(
      String(DEFAULT_MAX_KEY_LENGTH), primary_key=True
  )
  user_id: Mapped[str] = mapped_column(
      String(DEFAULT_MAX_KEY_LENGTH), primary_key=True
  )
  state: Mapped[MutableDict[str, Any]] = mapped_column(
      MutableDict.as_mutable(DynamicJSON), default=dict
  )
  update_time: Mapped[datetime] = mapped_column(
      PreciseTimestamp, default=func.now(), onupdate=func.now()
  )
