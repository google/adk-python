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

import abc
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel
from pydantic import Field
from pydantic import field_validator

from ..events.event import Event
from .session import Session
from .state import State


class GetSessionConfig(BaseModel):
  """The configuration of getting a session.

  Attributes:
    num_recent_events: The limit of recent events to get for the session.
      Optional: if None, the filter is not applied; if greater than 0, returns
        at most given number of recent events; if 0, no events are returned; if
        negative, a ValueError is raised.
    after_timestamp: The earliest timestamp of events to get for the session.
      Optional: if None, the filter is not applied; otherwise, returns events
        with timestamp >= the given time.
  """

  num_recent_events: int | None = None
  after_timestamp: float | None = None

  @field_validator('num_recent_events')
  @classmethod
  def _validate_num_recent_events(cls, value: int | None) -> int | None:
    if value is not None and value < 0:
      raise ValueError('num_recent_events must be greater than or equal to 0.')
    return value


class ListSessionsResponse(BaseModel):
  """The response of listing sessions.

  Events are not set within each Session object.
  State is set as selected by the ``include_state_keys`` argument to ``list_sessions``.

  Attributes:
    sessions: The sessions of this page, in the requested order.
    next_page_token: An opaque token to use for fetching the next page of results.
  """

  sessions: list[Session] = Field(default_factory=list)
  next_page_token: str | None = None


class BaseSessionService(abc.ABC):
  """Base class for session services.

  The service provides a set of methods for managing sessions and events.
  """

  @abc.abstractmethod
  async def create_session(
      self,
      *,
      app_name: str,
      user_id: str,
      state: dict[str, Any] | None = None,
      session_id: str | None = None,
  ) -> Session:
    """Creates a new session.

    Args:
      app_name: the name of the app.
      user_id: the id of the user.
      state: the initial state of the session.
      session_id: the client-provided id of the session. If not provided, a
        generated ID will be used.

    Returns:
      session: The newly created session instance.
    """

  @abc.abstractmethod
  async def get_session(
      self,
      *,
      app_name: str,
      user_id: str,
      session_id: str,
      config: GetSessionConfig | None = None,
  ) -> Session | None:
    """Gets a session."""

  @abc.abstractmethod
  async def list_sessions(
      self,
      *,
      app_name: str,
      user_id: str | None = None,
      page_size: int | None = None,
      page_token: str | None = None,
      descending: bool = False,
      include_state_keys: Sequence[str] | None = None,
  ) -> ListSessionsResponse:
    """Lists the sessions for a user, optionally one page at a time.

    Sessions are ordered by last update time, oldest first, so the last session
    is the most recently active one; ``descending=True`` reverses the order.
    Sessions with equal update times are ordered by user ID and then session ID,
    so the order is deterministic.

    Without ``page_size`` and ``page_token``, every session is returned.
    To page, pass ``page_size`` to limit the number of sessions returned,
    and pass the ``next_page_token`` from the previous response to get the next
    page. The token resumes after the last returned sort key; it does not
    represent a snapshot. Each page reflects the data when it is fetched.
    Sessions created after the cursor in the requested order may appear on
    later pages; sessions created before it will not. Deleted sessions are
    omitted. If a session's update time changes, it can move across the cursor
    and be returned again or skipped.

    Args:
      app_name: The name of the app.
      user_id: The ID of the user. If not provided, lists all sessions for all
        users.
      page_size: The maximum number of sessions to return per page.
      page_token: An opaque token to use for fetching the next page of results.
      descending: Order sessions by last update time in descending order.
      include_state_keys: The keys of the state to include in the response.

    Returns:
      A ListSessionsResponse containing the sessions, and the token of the next
      page if there are more sessions.

    Raises:
      ValueError: If ``page_size`` is not a positive integer, ``include_state_keys`` is
      a single string, or ``page_token`` is malformed or was issued for a
      different ``app_name``, ``user_id``, or ``descending``.
    """

  @abc.abstractmethod
  async def delete_session(
      self, *, app_name: str, user_id: str, session_id: str
  ) -> None:
    """Deletes a session."""

  async def get_user_state(
      self, *, app_name: str, user_id: str
  ) -> dict[str, Any]:
    """Returns the user-scoped state for the given app and user.

    User state is keyed by ``(app_name, user_id)`` and shared across all
    sessions of the same user within the same app.  The returned dictionary
    uses raw keys **without** the ``user:`` prefix (e.g. ``"my_key"`` rather
    than ``"user:my_key"``).

    This method exists so that callers can read user state without holding an
    active ``session_id``.  A common use case is bootstrapping context at the
    start of a new session before calling ``create_session``, which would
    otherwise require an expensive ``list_sessions`` call just to access
    user-scoped data.

    Returns an empty dict when no user state has been stored for this
    ``(app_name, user_id)`` combination.

    Args:
      app_name: The name of the app.
      user_id: The ID of the user.

    Returns:
      A dictionary of raw (un-prefixed) user-scoped key/value pairs, or an
      empty dict when no user state exists.

    Raises:
      NotImplementedError: When the concrete ``BaseSessionService``
        implementation does not support reading user state independently of a
        session.  Callers should catch this, then enumerate sessions via
        ``list_sessions`` and call ``get_session`` on each result to access
        the merged state, or accept that user state is unavailable.
    """
    raise NotImplementedError(
        f'{type(self).__name__} does not support get_user_state. '
        'To read user state, enumerate sessions via list_sessions and '
        'call get_session on each result to access the merged state.'
    )

  async def append_event(self, session: Session, event: Event) -> Event:
    """Appends an event to a session object.

    Raises:
      StaleSessionError: When a persistent implementation detects that the
        supplied session has been superseded by a newer stored revision.
    """
    if event.partial:
      return event
    # Apply temp-scoped state to the in-memory session BEFORE trimming the
    # event delta, so that subsequent agents within the same invocation can
    # read temp values (e.g. output_key='temp:my_key' in SequentialAgent).
    self._apply_temp_state(session, event)
    event = self._trim_temp_delta_state(event)
    return self._commit_event_to_session(session, event)

  async def append_events(
      self, session: Session, events: list[Event]
  ) -> list[Event]:
    """Appends events to a session object, in order.

    The default calls `append_event` for each event. A service that overrides
    this method must store all of the events or none of them, in order, with
    the same effect on `session` and the store as calling `append_event` for
    each event, so `BufferedSessionService` can send a session's queued events
    in one call.

    Args:
      session: The session to append events to.
      events: The events to append, in order.

    Returns:
      The processed events in order, matching what `append_event` returns for
      each event.

    Raises:
      StaleSessionError: When a persistent implementation detects that the
        supplied session has been superseded by a newer stored revision.
    """
    return [await self.append_event(session, event) for event in events]

  def _commit_event_to_session(self, session: Session, event: Event) -> Event:
    """Applies non-temp state delta and appends the event to the in-memory session."""
    self._update_session_state(session, event)
    session.events.append(event)
    return event

  async def flush(self) -> None:
    """Flushes any buffered events.

    For non-buffering implementations, this can be a no-op.
    """
    pass

  async def flush_session(
      self, *, app_name: str, user_id: str, session_id: str
  ) -> None:
    """Flushes any buffered events for one session.

    The default calls `flush()`. A buffering implementation can override this to
    wait only for the named session's writes.
    """
    await self.flush()

  def _apply_temp_state(self, session: Session, event: Event) -> None:
    """Applies temp-scoped state delta to the in-memory session state.

    Temp state is ephemeral: it lives in the session's in-memory state for
    the duration of the current invocation but is NOT persisted to storage
    (the event delta is trimmed separately by _trim_temp_delta_state).
    """
    if not event.actions or not event.actions.state_delta:
      return
    for key, value in event.actions.state_delta.items():
      if key.startswith(State.TEMP_PREFIX):
        session.state[key] = value

  def _trim_temp_delta_state(self, event: Event) -> Event:
    """Removes temporary state delta keys from the event.

    This prevents temp-scoped state from being persisted, while the
    in-memory session state (updated by _apply_temp_state) retains the
    values for the duration of the current invocation.
    """
    if not event.actions or not event.actions.state_delta:
      return event

    event.actions.state_delta = {
        key: value
        for key, value in event.actions.state_delta.items()
        if not key.startswith(State.TEMP_PREFIX)
    }
    return event

  def _update_session_state(self, session: Session, event: Event) -> None:
    """Updates the session state based on the event."""
    if not event.actions or not event.actions.state_delta:
      return
    for key, value in event.actions.state_delta.items():
      session.state.update({key: value})
