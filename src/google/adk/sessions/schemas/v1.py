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

"""The v1 database schema for the DatabaseSessionService.

This module defines SQLAlchemy models for storing session and event data
in a relational database with the "events" table using JSON
serialization for Event data.
"""

from __future__ import annotations

from datetime import datetime
from datetime import timezone
from typing import Any
from typing import cast

from google.adk.platform import uuid as platform_uuid
from sqlalchemy import desc
from sqlalchemy import Dialect
from sqlalchemy import ForeignKeyConstraint
from sqlalchemy import func
from sqlalchemy import Index
from sqlalchemy.dialects import mysql
from sqlalchemy.ext.mutable import MutableDict
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy.orm import Mapped
from sqlalchemy.orm import mapped_column
from sqlalchemy.orm import relationship
from sqlalchemy.types import String
from sqlalchemy.types import TypeDecorator
from sqlalchemy.types import TypeEngine

from ...events.event import Event
from ..session import Session
from .shared import DEFAULT_MAX_KEY_LENGTH
from .shared import DEFAULT_MAX_VARCHAR_LENGTH
from .shared import DynamicJSON
from .shared import PreciseTimestamp
from .shared import timestamp_to_utc_datetime
from .shared import utc_datetime_to_timestamp


def _mysql_exact_collation(dialect: Dialect) -> str:
  """Returns a MySQL/MariaDB collation that compares strings byte for byte.

  The ``NO PAD`` collations also keep ``"bob"`` and ``"bob "`` apart, which the
  older ``utf8mb4_bin`` (``PAD SPACE``) does not.
  """
  if getattr(dialect, "is_mariadb", False):
    # Available since MariaDB 10.2.
    return "utf8mb4_nopad_bin"
  version = dialect.server_version_info
  if version is not None and tuple(version[:3]) >= (8, 0, 17):
    return "utf8mb4_0900_bin"
  return "utf8mb4_bin"


class _KeyString(TypeDecorator[str]):  # type: ignore[misc]
  """A string key column that compares exactly on MySQL and MariaDB.

  MySQL and MariaDB give a column the database's default collation, which is
  usually case- and accent-insensitive, so ``"alice"``, ``"Alice"`` and
  ``"ALICE"`` would be one key there. Key columns such as ``user_id`` separate
  users' sessions and state, so on those backends they use a binary collation.
  Other backends keep a plain ``VARCHAR``.

  Tables created before this type was used keep their old collation until
  they are altered.
  """

  impl = String
  # The collation depends only on the dialect (and its server version), which
  # the compiled cache already keys on.
  cache_ok = True

  def load_dialect_impl(self, dialect: Dialect) -> TypeEngine[Any]:
    if dialect.name in ("mysql", "mariadb"):
      return dialect.type_descriptor(
          mysql.VARCHAR(
              cast(String, self.impl_instance).length,
              charset="utf8mb4",
              collation=_mysql_exact_collation(dialect),
          )
      )
    return dialect.type_descriptor(self.impl_instance)


class Base(DeclarativeBase):
  """Base class for v1 database tables."""

  pass


class StorageMetadata(Base):
  """Represents ADK internal metadata stored in the database.

  This table is used to store internal information like the schema version.
  The DatabaseSessionService will populate and utilize this table to manage
  database compatibility and migrations.
  """

  __tablename__ = "adk_internal_metadata"
  key: Mapped[str] = mapped_column(
      String(DEFAULT_MAX_KEY_LENGTH), primary_key=True
  )
  value: Mapped[str] = mapped_column(String(DEFAULT_MAX_VARCHAR_LENGTH))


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
      _KeyString(DEFAULT_MAX_KEY_LENGTH), primary_key=True
  )
  user_id: Mapped[str] = mapped_column(
      _KeyString(DEFAULT_MAX_KEY_LENGTH), primary_key=True
  )
  id: Mapped[str] = mapped_column(
      _KeyString(DEFAULT_MAX_KEY_LENGTH),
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
      # Deleting a session will now automatically delete its associated events
      cascade="all, delete-orphan",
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
      _KeyString(DEFAULT_MAX_KEY_LENGTH), primary_key=True
  )
  app_name: Mapped[str] = mapped_column(
      _KeyString(DEFAULT_MAX_KEY_LENGTH), primary_key=True
  )
  user_id: Mapped[str] = mapped_column(
      _KeyString(DEFAULT_MAX_KEY_LENGTH), primary_key=True
  )
  session_id: Mapped[str] = mapped_column(
      _KeyString(DEFAULT_MAX_KEY_LENGTH), primary_key=True
  )

  invocation_id: Mapped[str] = mapped_column(String(DEFAULT_MAX_VARCHAR_LENGTH))
  timestamp: Mapped[datetime] = mapped_column(
      PreciseTimestamp, default=func.now()
  )
  # The event_data uses JSON serialization to store the Event data, replacing
  # various fields previously used.
  event_data: Mapped[dict[str, Any] | None] = mapped_column(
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
  def from_event(cls, session: Session, event: Event) -> StorageEvent:
    """Creates a StorageEvent from an Event."""
    return StorageEvent(
        id=event.id,
        invocation_id=event.invocation_id,
        session_id=session.id,
        app_name=session.app_name,
        user_id=session.user_id,
        timestamp=timestamp_to_utc_datetime(event.timestamp),
        event_data=event.model_dump(exclude_none=True, mode="json"),
    )

  def to_event(self) -> Event:
    """Converts the StorageEvent to an Event."""
    event_data = self.event_data or {}
    # The stored payload already carries the event's exact epoch. Prefer it
    # over the `timestamp` column: that column holds a naive local datetime, so
    # rebuilding an epoch from it silently resolves an ambiguous local time
    # (a daylight-saving fall-back repeats a whole hour) to the wrong instant,
    # which shifts the event and reorders the conversation on read back.
    timestamp = event_data.get("timestamp")
    if timestamp is None:
      timestamp = utc_datetime_to_timestamp(self.timestamp)
    return Event.model_validate({
        **event_data,
        "id": self.id,
        "invocation_id": self.invocation_id,
        "timestamp": timestamp,
    })


class StorageAppState(Base):
  """Represents an app state stored in the database."""

  __tablename__ = "app_states"

  app_name: Mapped[str] = mapped_column(
      _KeyString(DEFAULT_MAX_KEY_LENGTH), primary_key=True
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
      _KeyString(DEFAULT_MAX_KEY_LENGTH), primary_key=True
  )
  user_id: Mapped[str] = mapped_column(
      _KeyString(DEFAULT_MAX_KEY_LENGTH), primary_key=True
  )
  state: Mapped[MutableDict[str, Any]] = mapped_column(
      MutableDict.as_mutable(DynamicJSON), default=dict
  )
  update_time: Mapped[datetime] = mapped_column(
      PreciseTimestamp, default=func.now(), onupdate=func.now()
  )
