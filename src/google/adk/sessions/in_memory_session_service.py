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

from collections.abc import Sequence
import copy
import logging
from typing import Any

from google.adk.platform import time as platform_time
from google.adk.platform import uuid as platform_uuid
from typing_extensions import override

from . import _pagination
from . import _session_util
from ..errors.already_exists_error import AlreadyExistsError
from ..errors.session_not_found_error import SessionNotFoundError
from ..events.event import Event
from ..features import FeatureName
from ..features import is_feature_enabled
from .base_session_service import BaseSessionService
from .base_session_service import GetSessionConfig
from .base_session_service import ListSessionsResponse
from .session import Session
from .state import State

logger = logging.getLogger('google_adk.' + __name__)


def _light_copy(session: Session) -> Session:
  """Returns a light copy of the session.

  Main difference between this and true shallow-copy is that container fields
  (e.g., events and state) are also shallow-copied. What this means is appending
  to events/state of the copied session won't affect the original while avoiding
  the potentially expensive cost of a full/recursive deep-copy of all events and
  state.
  """
  copied_session = session.model_copy(deep=False)
  copied_session.events = copy.copy(session.events)
  copied_session.state = copy.copy(session.state)
  # A shallow copy shares the original's cache, which holds its event list.
  copied_session._stored_event_ids = _session_util.StoredEventIds()  # pylint: disable=protected-access
  return copied_session


def _copy_session(session: Session) -> Session:
  if is_feature_enabled(FeatureName.IN_MEMORY_SESSION_SERVICE_LIGHT_COPY):
    return _light_copy(session)
  else:
    return copy.deepcopy(session)


def _copy_state(state: dict[str, Any]) -> dict[str, Any]:
  """Copies state as deeply as _copy_session copies a session's own state.

  Scoped state is no more reachable through the result than session state
  is. Under IN_MEMORY_SESSION_SERVICE_LIGHT_COPY, values merged into a returned
  session stay aliased to the service's scoped state, by design.
  """
  if is_feature_enabled(FeatureName.IN_MEMORY_SESSION_SERVICE_LIGHT_COPY):
    return dict(state)
  return copy.deepcopy(state)


def _copy_event(event: Event) -> Event:
  """Copies an event as deeply as _copy_session copies a session's events.

  Under IN_MEMORY_SESSION_SERVICE_LIGHT_COPY, stored events stay aliased to
  the appended Event, by design.
  """
  if is_feature_enabled(FeatureName.IN_MEMORY_SESSION_SERVICE_LIGHT_COPY):
    return event
  return copy.deepcopy(event)


def _cached_event_ids(session: Session) -> _session_util.StoredEventIds | None:
  """Returns the id cache held on a session, or None when it holds none.

  `Session` gives every instance one, an unpickled instance too. A session
  whose private attributes other code removed or replaced holds none.

  Args:
    session: A session held in `InMemorySessionService.sessions`.
  """
  private = session.__pydantic_private__
  return private.get('_stored_event_ids') if private else None


def _stored_event_ids(session: Session) -> _session_util.StoredEventIds:
  """Returns the ids of a stored session's events.

  Used under IN_MEMORY_SESSION_SERVICE_EVENT_ID_INDEX. Cached on the session so
  that each `append_event` costs O(1) rather than a scan of every stored event,
  and so that the cache goes when the stored session does. Read again when
  `session.events` was replaced, or its length or its last event changed
  elsewhere. A change made elsewhere that keeps the list, its length and its
  last event but not its ids (an event before the last replaced in place, one
  removed and another inserted before the last, or a stored event given
  another id) is not noticed.

  Args:
    session: A session held in `InMemorySessionService.sessions`.

  Returns:
    The ids of `session.events`, with the list, length and last event they
    were read from.
  """
  stored_ids = _cached_event_ids(session)
  events = session.events
  if (
      stored_ids is None
      or stored_ids.events is not events
      or stored_ids.length != len(events)
      or (events and events[-1] is not stored_ids.last)
  ):
    # Replaced rather than updated: a shallow copy of `session` shares it.
    stored_ids = _session_util.StoredEventIds()
    stored_ids.events = events
    stored_ids.length = len(events)
    stored_ids.last = events[-1] if events else None
    stored_ids.ids = {e.id for e in events}
    session._stored_event_ids = stored_ids  # pylint: disable=protected-access
  return stored_ids


class InMemorySessionService(BaseSessionService):
  """An in-memory implementation of the session service.

  It is not suitable for multi-threaded production environments. Use it for
  testing and development only.
  """

  def __init__(self) -> None:
    # A map from app name to a map from user ID to a map from session ID to
    # session. Deleting the last session drops the empty user and app maps, so
    # read it with `.get(app_name, {}).get(user_id, {})`.
    self.sessions: dict[str, dict[str, dict[str, Session]]] = {}
    # A map from app name to a map from user ID to a map from key to the value.
    self.user_state: dict[str, dict[str, dict[str, Any]]] = {}
    # A map from app name to a map from key to the value.
    self.app_state: dict[str, dict[str, Any]] = {}

  @override
  async def create_session(
      self,
      *,
      app_name: str,
      user_id: str,
      state: dict[str, Any] | None = None,
      session_id: str | None = None,
  ) -> Session:
    return self._create_session_impl(
        app_name=app_name,
        user_id=user_id,
        state=state,
        session_id=session_id,
    )

  def create_session_sync(
      self,
      *,
      app_name: str,
      user_id: str,
      state: dict[str, Any] | None = None,
      session_id: str | None = None,
  ) -> Session:
    logger.warning('Deprecated. Please migrate to the async method.')
    return self._create_session_impl(
        app_name=app_name,
        user_id=user_id,
        state=state,
        session_id=session_id,
    )

  def _create_session_impl(
      self,
      *,
      app_name: str,
      user_id: str,
      state: dict[str, Any] | None = None,
      session_id: str | None = None,
  ) -> Session:
    session_id = session_id.strip() if session_id else None
    if session_id and session_id in self.sessions.get(app_name, {}).get(
        user_id, {}
    ):
      raise AlreadyExistsError(f'Session with id {session_id} already exists.')
    state_deltas = _session_util.extract_state_delta(state or {})
    app_state_delta = _copy_state(state_deltas['app'])
    user_state_delta = _copy_state(state_deltas['user'])
    session_state = _copy_state(state_deltas['session'])
    if app_state_delta:
      self.app_state.setdefault(app_name, {}).update(app_state_delta)
    if user_state_delta:
      self.user_state.setdefault(app_name, {}).setdefault(user_id, {}).update(
          user_state_delta
      )

    session_id = session_id or platform_uuid.new_uuid()
    session = Session(
        app_name=app_name,
        user_id=user_id,
        id=session_id,
        state=session_state or {},
        last_update_time=platform_time.get_time(),
    )

    if app_name not in self.sessions:
      self.sessions[app_name] = {}
    if user_id not in self.sessions[app_name]:
      self.sessions[app_name][user_id] = {}
    self.sessions[app_name][user_id][session_id] = session

    copied_session = _copy_session(session)
    return self._merge_state(app_name, user_id, copied_session)

  @override
  async def get_session(
      self,
      *,
      app_name: str,
      user_id: str,
      session_id: str,
      config: GetSessionConfig | None = None,
  ) -> Session | None:
    return self._get_session_impl(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id,
        config=config,
    )

  def get_session_sync(
      self,
      *,
      app_name: str,
      user_id: str,
      session_id: str,
      config: GetSessionConfig | None = None,
  ) -> Session | None:
    logger.warning('Deprecated. Please migrate to the async method.')
    return self._get_session_impl(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id,
        config=config,
    )

  def _get_session_impl(
      self,
      *,
      app_name: str,
      user_id: str,
      session_id: str,
      config: GetSessionConfig | None = None,
  ) -> Session | None:
    session_id = session_id.strip() if session_id else session_id
    if app_name not in self.sessions:
      return None
    if user_id not in self.sessions[app_name]:
      return None
    if session_id not in self.sessions[app_name][user_id]:
      return None

    session = self.sessions[app_name][user_id][session_id]
    events = session.events
    if config:
      if config.after_timestamp is not None:
        events = [
            event
            for event in events
            if event.timestamp >= config.after_timestamp
        ]
      if config.num_recent_events is not None:
        if config.num_recent_events == 0:
          events = []
        else:
          events = events[-config.num_recent_events :]
    if events is not session.events:
      # Copy only the events being returned.
      session = session.model_copy(update={'events': events})
    copied_session = _copy_session(session)

    # Return a copy of the session object with merged state.
    return self._merge_state(app_name, user_id, copied_session)

  def _merge_state(
      self, app_name: str, user_id: str, copied_session: Session
  ) -> Session:
    """Merges app and user state into session state."""
    # Merge app state
    if app_name in self.app_state:
      for key, value in _copy_state(self.app_state[app_name]).items():
        copied_session.state[State.APP_PREFIX + key] = value

    if (
        app_name not in self.user_state
        or user_id not in self.user_state[app_name]
    ):
      return copied_session

    # Merge session state with user state.
    for key, value in _copy_state(self.user_state[app_name][user_id]).items():
      copied_session.state[State.USER_PREFIX + key] = value
    return copied_session

  @override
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
    return self._list_sessions_impl(
        app_name=app_name,
        user_id=user_id,
        page_size=page_size,
        page_token=page_token,
        descending=descending,
        include_state_keys=include_state_keys,
    )

  def list_sessions_sync(
      self,
      *,
      app_name: str,
      user_id: str | None = None,
      page_size: int | None = None,
      page_token: str | None = None,
      descending: bool = False,
      include_state_keys: Sequence[str] | None = None,
  ) -> ListSessionsResponse:
    logger.warning('Deprecated. Please migrate to the async method.')
    return self._list_sessions_impl(
        app_name=app_name,
        user_id=user_id,
        page_size=page_size,
        page_token=page_token,
        descending=descending,
        include_state_keys=include_state_keys,
    )

  def _list_sessions_impl(
      self,
      *,
      app_name: str,
      user_id: str | None = None,
      page_size: int | None = None,
      page_token: str | None = None,
      descending: bool = False,
      include_state_keys: Sequence[str] | None = None,
  ) -> ListSessionsResponse:
    # Validate first so bad arguments fail the same way for an empty app.
    _pagination.validate_list_arguments(
        app_name=app_name,
        user_id=user_id,
        page_size=page_size,
        page_token=page_token,
        descending=descending,
        include_state_keys=include_state_keys,
    )

    empty_response = ListSessionsResponse()
    if app_name not in self.sessions:
      return empty_response
    if user_id is not None and user_id not in self.sessions[app_name]:
      return empty_response

    user_ids = (
        list(self.sessions[app_name].keys()) if user_id is None else [user_id]
    )
    stored_sessions: list[Session] = [
        session
        for user_id in user_ids
        for session in self.sessions[app_name][user_id].values()
    ]
    stored_sessions.sort(key=_pagination.session_sort_key)
    # Page before copying so only the returned sessions are copied.
    page, next_page_token = _pagination.paginate_sorted_sessions(
        stored_sessions,
        app_name=app_name,
        user_id=user_id,
        page_size=page_size,
        page_token=page_token,
        descending=descending,
    )

    sessions_without_events = []
    for session in page:
      update: dict[str, Any] = {'events': []}
      if include_state_keys is not None:
        # Copy only the returned keys of the session's own state.
        update['state'] = _pagination.project_state(
            session.state, include_state_keys
        )

      copied_session = _copy_session(session.model_copy(update=update))
      merged_session = self._merge_state(
          app_name, session.user_id, copied_session
      )
      merged_session.state = _pagination.project_state(
          merged_session.state, include_state_keys
      )
      sessions_without_events.append(merged_session)
    return ListSessionsResponse(
        sessions=sessions_without_events, next_page_token=next_page_token
    )

  @override
  async def delete_session(
      self, *, app_name: str, user_id: str, session_id: str
  ) -> None:
    self._delete_session_impl(
        app_name=app_name, user_id=user_id, session_id=session_id
    )

  def delete_session_sync(
      self, *, app_name: str, user_id: str, session_id: str
  ) -> None:
    logger.warning('Deprecated. Please migrate to the async method.')
    self._delete_session_impl(
        app_name=app_name, user_id=user_id, session_id=session_id
    )

  def _delete_session_impl(
      self, *, app_name: str, user_id: str, session_id: str
  ) -> None:
    session_id = session_id.strip() if session_id else session_id
    if session_id not in self.sessions.get(app_name, {}).get(user_id, {}):
      return

    self.sessions[app_name][user_id].pop(session_id)
    if not self.sessions[app_name][user_id]:
      self.sessions[app_name].pop(user_id)
    if not self.sessions[app_name]:
      self.sessions.pop(app_name)

  @override
  async def get_user_state(
      self, *, app_name: str, user_id: str
  ) -> dict[str, Any]:
    user_state = self.user_state.get(app_name, {}).get(user_id, {})
    return _copy_state(user_state)

  @override
  async def append_event(self, session: Session, event: Event) -> Event:
    """Appends an event to the session and updates stored state.

    Stored events and state deltas are deep-copied by default so later
    mutations on ``session`` or ``event`` do not alter saved history or
    state. Under ``IN_MEMORY_SESSION_SERVICE_LIGHT_COPY``, stored events stay
    aliased and state buckets are shallow-copied; subclasses that mutate
    ``session.events`` in place must either enable light copy or update
    ``self.sessions[app_name][user_id][session_id]`` as well.

    Under ``IN_MEMORY_SESSION_SERVICE_EVENT_ID_INDEX``, the check for an equal
    re-delivery reads the stored events only when one of them has the event's
    id, so appending does not get slower as the session grows. Two changes
    made outside this method are not noticed. One keeps the stored event
    list, its length and its last event but brings in an event with another
    id (an event before the last replaced in place, or one removed and
    another inserted before the last). The other gives a stored event
    another ``id``; under
    ``IN_MEMORY_SESSION_SERVICE_LIGHT_COPY`` the stored event is the object
    that was appended, so setting its ``id`` after the append does this. In
    both cases an equal re-delivery of the event that has the new id is
    stored, and its state delta applied, a second time.
    """
    if event.partial:
      return event

    app_name = session.app_name
    user_id = session.user_id
    session_id = session.id

    if session_id not in self.sessions.get(app_name, {}).get(user_id, {}):
      raise SessionNotFoundError(f'Session {session_id} not found.')

    # ``append_event`` is idempotent for an equal re-delivery of an event (the
    # same object, or a copy carrying the same id and fields), so a caller
    # that retries this call -- e.g. a service that buffers writes behind an
    # RPC -- neither double-applies the state delta nor duplicates the entry.
    # ADK itself never re-delivers an event: parallel branches of one
    # invocation share a single ``InvocationContext.session`` and serialize
    # their appends, and every produced event carries a fresh id. Dedupe on
    # equality gated on a matching id; distinct events that merely share an
    # id (e.g. tests that stamp a fixed uuid) are not equal and are kept.
    storage_session = self.sessions[app_name][user_id][session_id]
    stored_ids = None
    if is_feature_enabled(FeatureName.IN_MEMORY_SESSION_SERVICE_EVENT_ID_INDEX):
      stored_ids = _stored_event_ids(storage_session)
    else:
      cached_ids = _cached_event_ids(storage_session)
      if cached_ids is not None and cached_ids.events is not None:
        # Ids read while the feature was on: appends are not recorded now.
        # pylint: disable-next=protected-access
        storage_session._stored_event_ids = _session_util.StoredEventIds()
    if (stored_ids is None or event.id in stored_ids.ids) and any(
        e == event for e in storage_session.events if e.id == event.id
    ):
      return event

    # Update the in-memory session.
    event = await super().append_event(session=session, event=event)
    session.last_update_time = event.timestamp

    # Store a copy so mutating the caller's event or session afterwards cannot
    # alter saved history or state.
    stored_event = _copy_event(event)
    if storage_session is session:
      storage_session.events[-1] = stored_event
    else:
      storage_session.events.append(stored_event)
      storage_session.last_update_time = event.timestamp
    # Keep the ids current when this call stored exactly one more event than
    # they cover; anything else is read again by the next call.
    if (
        stored_ids is not None
        and stored_ids.events is storage_session.events
        and len(storage_session.events) == stored_ids.length + 1
    ):
      stored_ids.ids.add(stored_event.id)
      stored_ids.length += 1
      stored_ids.last = stored_event

    if event.actions and event.actions.state_delta:
      state_deltas = _session_util.extract_state_delta(
          event.actions.state_delta
      )
      app_state_delta = _copy_state(state_deltas['app'])
      user_state_delta = _copy_state(state_deltas['user'])
      session_state_delta = _copy_state(state_deltas['session'])
      if app_state_delta:
        self.app_state.setdefault(app_name, {}).update(app_state_delta)
      if user_state_delta:
        self.user_state.setdefault(app_name, {}).setdefault(user_id, {}).update(
            user_state_delta
        )
      if session_state_delta:
        storage_session.state.update(session_state_delta)

    return event
