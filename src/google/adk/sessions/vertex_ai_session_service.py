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

import asyncio
from collections.abc import Mapping
from collections.abc import Sequence
import copy
import datetime
import json
import logging
import re
from typing import Any
from typing import TYPE_CHECKING

from google.genai import types
from google.genai.errors import ClientError
import pydantic
from typing_extensions import override

if TYPE_CHECKING:
  import agentplatform

from . import _pagination
from . import _session_util
from ..events.event import Event
from ..events.event_actions import EventActions
from ..events.event_actions import EventCompaction
from ..utils._event_loop_cache import per_loop_value
from ..utils._google_client_headers import merge_tracking_http_options
from ..utils.vertex_ai_utils import get_express_mode_api_key
from .base_session_service import BaseSessionService
from .base_session_service import GetSessionConfig
from .base_session_service import ListSessionsResponse
from .session import Session
from .state import State

logger = logging.getLogger('google_adk.' + __name__)

_COMPACTION_CUSTOM_METADATA_KEY = '_compaction'
_USAGE_METADATA_CUSTOM_METADATA_KEY = '_usage_metadata'

# The event fields the API carries under names of its own, which is all an
# event keeps when raw_event is rejected. This mirrors the Event built by the
# fallback branch of _from_api_event; every other field is dropped on write.
_FIELD_BY_FIELD_EVENT_FIELDS = frozenset({
    'id',
    'invocation_id',
    'author',
    'actions',
    'content',
    'timestamp',
    'error_code',
    'error_message',
    'partial',
    'turn_complete',
    'interrupted',
    'branch',
    'custom_metadata',
    'grounding_metadata',
    'long_running_tool_ids',
    'usage_metadata',
})

_SESSION_ID_PATTERN = re.compile(r'^[A-Za-z0-9_-]+$')
_ALLOWED_CREATE_SESSION_CONFIG_KEYS = frozenset({
    'display_name',
    'displayName',
    'ttl',
    'expire_time',
    'expireTime',
    'labels',
})


def _extract_short_session_id(
    session_id: str, expected_engine_id: str | None = None
) -> str:
  """Extracts the short session ID if a full resource name is provided."""
  if isinstance(session_id, str) and '/' in session_id:
    parts = session_id.split('/')
    if len(parts) >= 2 and parts[-2] == 'sessions':
      if (
          len(parts) >= 4
          and parts[-4] == 'reasoningEngines'
          and expected_engine_id
      ):
        passed_engine_id = parts[-3]
        if passed_engine_id != expected_engine_id:
          raise ValueError(
              'Session resource name mismatch: session belongs to '
              f'reasoningEngine {passed_engine_id!r}, but service is '
              f'configured for {expected_engine_id!r}.'
          )
      return parts[-1]
  return session_id


def _validate_session_id(session_id: str) -> None:
  """Rejects session IDs that could escape the URL path segment."""
  if not isinstance(session_id, str) or not _SESSION_ID_PATTERN.fullmatch(
      session_id
  ):
    raise ValueError(
        f'Invalid session_id {session_id!r}: must match'
        f' {_SESSION_ID_PATTERN.pattern}.'
    )


def _quote_filter_literal(value: str) -> str:
  """Quotes filter values so embedded metacharacters stay inside the literal."""
  escaped_value = value.replace('\\', '\\\\').replace('"', '\\"')
  return f'"{escaped_value}"'


def _set_internal_custom_metadata(
    metadata_dict: dict[str, Any], *, key: str, value: dict[str, Any]
) -> None:
  """Stores internal metadata alongside user-provided custom metadata."""
  existing_custom_metadata = metadata_dict.get('custom_metadata') or {}
  metadata_dict['custom_metadata'] = {
      **existing_custom_metadata,
      key: value,
  }


def _drop_vertex_unsupported_part_fields(content_dict: dict[str, Any]) -> None:
  """Drops Part fields the Vertex AI Agent Engine Sessions API rejects.

  ``part_metadata`` is a Gemini Developer API-only field (the model path guards
  it in ``genai`` ``_Part_to_vertex``); the Agent Engine Sessions API does not
  accept it and fails ``appendEvent`` with ``400 INVALID_ARGUMENT`` ("Unknown
  name \"part_metadata\" at 'event.content.parts[0]'"). Mutates the serialized
  content dict in place; tolerant of either field-name or alias serialization.
  """
  # TODO: remove once the Agent Engine Sessions API accepts part_metadata.
  for part in content_dict.get('parts') or []:
    if isinstance(part, dict):
      part.pop('part_metadata', None)
      part.pop('partMetadata', None)


class VertexAiSessionService(BaseSessionService):
  """Connects to the Vertex AI Agent Engine Session Service using Agent Engine SDK.

  https://cloud.google.com/vertex-ai/generative-ai/docs/agent-engine/sessions/overview
  """

  def __init__(
      self,
      project: str | None = None,
      location: str | None = None,
      agent_engine_id: str | None = None,
      *,
      express_mode_api_key: str | None = None,
  ):
    """Initializes the VertexAiSessionService.

    Args:
      project: The project id of the project to use.
      location: The location of the project to use.
      agent_engine_id: The resource ID of the agent engine to use. When set,
        ``app_name`` is only stored on returned ``Session`` objects and does not
        isolate sessions or ``app:``/``user:`` state inside the engine.
      express_mode_api_key: The API key to use for Express Mode. If not
        provided, the API key from the GOOGLE_API_KEY environment variable will
        be used. It will only be used if GOOGLE_GENAI_USE_ENTERPRISE is true. Do
        not use Google AI Studio API key for this field. For more details, visit
        https://cloud.google.com/vertex-ai/generative-ai/docs/start/express-mode/overview
    """
    try:
      from ..dependencies._agentplatform import agentplatform  # noqa: F401
    except ImportError as e:
      from ..utils._dependency import missing_extra

      raise missing_extra('google-cloud-agentplatform', 'gcp') from e

    self._project = project
    self._location = location
    self._agent_engine_id = agent_engine_id
    self._seen_app_name: str | None = None
    self._warned_multiple_app_names = False
    self._express_mode_api_key = get_express_mode_api_key(
        project, location, express_mode_api_key
    )

  @override
  async def create_session(
      self,
      *,
      app_name: str,
      user_id: str,
      state: dict[str, Any] | None = None,
      session_id: str | None = None,
      **kwargs: Any,
  ) -> Session:
    """Creates a new session.

    Args:
      app_name: The name of the application.
      user_id: The ID of the user.
      state: The initial state of the session.
      session_id: The ID of the session.
      **kwargs: Optional session configuration fields forwarded to the Sessions
        API. Only ``display_name``, ``ttl``, ``expire_time``, and ``labels``
        (and the camelCase aliases ``displayName`` and ``expireTime``) are
        accepted, e.g. ``ttl='86400s'`` or
        ``expire_time='2027-10-01T00:00:00Z'``. The Sessions API requires
        ``ttl`` to be at least 24 hours (``86400s``) and ``expire_time`` to be
        at least 24 hours in the future.

    Returns:
      The created session.

    Raises:
      ValueError: If an unsupported keyword argument is passed, or if both
        ``ttl`` and ``expire_time`` (or ``expireTime``) are specified.
    """
    unexpected_keys = sorted(set(kwargs) - _ALLOWED_CREATE_SESSION_CONFIG_KEYS)
    if unexpected_keys:
      allowed = ', '.join(
          repr(key) for key in sorted(_ALLOWED_CREATE_SESSION_CONFIG_KEYS)
      )
      raise ValueError(
          'Unsupported create_session option(s): '
          f'{", ".join(repr(key) for key in unexpected_keys)}. '
          f'Supported options are: {allowed}.'
      )
    has_expire_time = (
        kwargs.get('expire_time') is not None
        or kwargs.get('expireTime') is not None
    )
    if kwargs.get('ttl') is not None and has_expire_time:
      raise ValueError(
          "Cannot specify both 'ttl' and 'expire_time' simultaneously."
      )
    reasoning_engine_id = self._get_reasoning_engine_id(app_name)

    # temp: keys live for one invocation and are never stored, so they are
    # dropped here just as append_event trims them from every state delta.
    if state:
      state = {
          key: value
          for key, value in state.items()
          if not key.startswith(State.TEMP_PREFIX)
      }
    config: dict[str, Any] = {'session_state': state} if state else {}
    if session_id:
      session_id = _extract_short_session_id(
          session_id, expected_engine_id=reasoning_engine_id
      )
      _validate_session_id(session_id)
      config['session_id'] = session_id
    config.update(kwargs)
    api_client = self._get_api_client()
    api_response = await _sessions_api(api_client).create(
        name=f'reasoningEngines/{reasoning_engine_id}',
        user_id=user_id,
        config=config,
    )
    logger.debug('Create session response: %s', api_response)
    get_session_response = api_response.response
    session_id = get_session_response.name.split('/')[-1]

    session = Session(
        app_name=app_name,
        user_id=user_id,
        id=session_id,
        state=getattr(get_session_response, 'session_state', None) or {},
        last_update_time=get_session_response.update_time.timestamp(),
    )
    return session

  @override
  async def get_session(
      self,
      *,
      app_name: str,
      user_id: str,
      session_id: str,
      config: GetSessionConfig | None = None,
  ) -> Session | None:
    reasoning_engine_id = self._get_reasoning_engine_id(app_name)
    session_id = _extract_short_session_id(
        session_id, expected_engine_id=reasoning_engine_id
    )
    _validate_session_id(session_id)
    session_resource_name = (
        f'reasoningEngines/{reasoning_engine_id}/sessions/{session_id}'
    )
    api_client = self._get_api_client()
    # Get session resource and events in parallel.
    list_events_kwargs = {}
    if config and config.after_timestamp is not None:
      # Filter events based on timestamp.
      list_events_kwargs['config'] = {
          'filter': 'timestamp>="{}"'.format(
              datetime.datetime.fromtimestamp(
                  config.after_timestamp, tz=datetime.timezone.utc
              ).isoformat()
          )
      }

    try:
      if config and config.num_recent_events == 0:
        get_session_response = await _sessions_api(api_client).get(
            name=session_resource_name
        )
        events_iterator = None
      else:
        get_session_response, events_iterator = await asyncio.gather(
            _sessions_api(api_client).get(name=session_resource_name),
            _sessions_api(api_client).events.list(
                name=session_resource_name,
                **list_events_kwargs,
            ),
        )
    except ClientError as e:
      if e.code == 404:
        logger.debug(
            'Session %s not found in Vertex AI Agent Engine.',
            session_resource_name,
        )
        return None
      raise
    if get_session_response.user_id != user_id:
      raise ValueError(
          f'Session {session_id} does not belong to user {user_id}.'
      )

    update_timestamp = get_session_response.update_time.timestamp()
    session = Session(
        app_name=app_name,
        user_id=user_id,
        id=session_id,
        state=getattr(get_session_response, 'session_state', None) or {},
        last_update_time=update_timestamp,
    )
    # Preserve the entire event stream that Vertex returns rather than trying
    # to discard events written milliseconds after the session resource was
    # updated. Clock skew between those writes can otherwise drop tool_result
    # events and permanently break the replayed conversation.
    if events_iterator is not None:
      async for event in events_iterator:
        session.events.append(_from_api_event(event))

    if config:
      # Filter events based on num_recent_events. Note `0` must return an empty
      # list (and `events[-0:]` would wrongly return everything).
      if config.num_recent_events is not None:
        session.events = (
            session.events[-config.num_recent_events :]
            if config.num_recent_events
            else []
        )

    return session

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
    """Lists sessions, oldest last update first unless ``descending``.

    The Agent Engine API cannot order sessions by update time, so every
    matching session is fetched and sorted here, and ``page_size`` and
    ``page_token`` only slice that sorted list. Paging keeps the order stable
    across pages but does not reduce the work of each call.
    """
    # Fail before any API call on bad arguments.
    _pagination.validate_list_arguments(
        app_name=app_name,
        user_id=user_id,
        page_size=page_size,
        page_token=page_token,
        descending=descending,
        include_state_keys=include_state_keys,
    )

    reasoning_engine_id = self._get_reasoning_engine_id(app_name)

    api_client = self._get_api_client()
    sessions = []
    config = {}
    if user_id is not None:
      config['filter'] = f'user_id={_quote_filter_literal(user_id)}'
    sessions_iterator = await _sessions_api(api_client).list(
        name=f'reasoningEngines/{reasoning_engine_id}',
        config=config,
    )

    async for api_session in sessions_iterator:
      sessions.append(
          Session(
              app_name=app_name,
              user_id=api_session.user_id,
              id=api_session.name.split('/')[-1],
              state=getattr(api_session, 'session_state', None) or {},
              last_update_time=api_session.update_time.timestamp(),
          )
      )

    sessions.sort(key=_pagination.session_sort_key)
    page, next_page_token = _pagination.paginate_sorted_sessions(
        sessions,
        app_name=app_name,
        user_id=user_id,
        page_size=page_size,
        page_token=page_token,
        descending=descending,
    )
    for session in page:
      session.state = _pagination.project_state(
          session.state, include_state_keys
      )
    return ListSessionsResponse(sessions=page, next_page_token=next_page_token)

  async def delete_session(
      self, *, app_name: str, user_id: str, session_id: str
  ) -> None:
    reasoning_engine_id = self._get_reasoning_engine_id(app_name)
    session_id = _extract_short_session_id(
        session_id, expected_engine_id=reasoning_engine_id
    )
    _validate_session_id(session_id)
    session_resource_name = (
        f'reasoningEngines/{reasoning_engine_id}/sessions/{session_id}'
    )

    api_client = self._get_api_client()
    # Enforce ownership: delete_session otherwise ignores user_id entirely.
    try:
      existing = await _sessions_api(api_client).get(name=session_resource_name)
    except ClientError as e:
      if e.code == 404:
        return
      raise
    if existing.user_id != user_id:
      raise ValueError(
          f'Session {session_id} does not belong to user {user_id}.'
      )

    try:
      await _sessions_api(api_client).delete(
          name=session_resource_name,
      )
    except Exception as e:
      logger.error('Error deleting session %s: %s', session_id, e)
      raise

  @override
  async def get_user_state(
      self, *, app_name: str, user_id: str
  ) -> dict[str, Any]:
    """Not supported by the Vertex AI Agent Engine backend.

    The Vertex AI Agent Engine API does not expose user state independently of
    a session.  To read user state, enumerate sessions via ``list_sessions``
    and call ``get_session`` on each result to access the merged state.

    Raises:
      NotImplementedError: Always, because the Vertex AI Agent Engine API does
        not provide a way to query user state without a session.
    """
    raise NotImplementedError(
        'VertexAiSessionService does not support get_user_state. '
        'The Vertex AI Agent Engine API does not expose user state '
        'independently of a session. To read user state, enumerate sessions '
        'via list_sessions and call get_session on each result.'
    )

  @override
  async def append_event(self, session: Session, event: Event) -> Event:
    # Partial events are streaming chunks: like every other backend, return
    # them untouched instead of storing them in Agent Engine.
    if event.partial:
      return event
    # Apply temp-scoped state to the in-memory session and strip it from the
    # event before the remote append succeeds. Normal state and the event
    # itself are only applied to the session once the remote append succeeds,
    # so a failed append leaves the session unchanged and a retry does not
    # re-apply state or duplicate the event.
    self._apply_temp_state(session, event)
    event = self._trim_temp_delta_state(event)

    _validate_session_id(session.id)
    reasoning_engine_id = self._get_reasoning_engine_id(session.app_name)

    # Build config (Monolithic approach)
    config: dict[str, Any] = {}
    if event.content:
      content_dict = event.content.model_dump(exclude_none=True, mode='json')
      _drop_vertex_unsupported_part_fields(content_dict)
      config['content'] = content_dict
    if event.actions:
      config['actions'] = {
          'skip_summarization': event.actions.skip_summarization,
          # Coerced like the database, sqlite and firestore backends do. Sent
          # raw, a value the JSON encoder rejects fails the whole append and
          # the event is lost.
          'state_delta': _session_util.make_json_safe_state(
              event.actions.state_delta
          ),
          'artifact_delta': event.actions.artifact_delta,
          'transfer_agent': event.actions.transfer_to_agent,
          'escalate': event.actions.escalate,
          'requested_auth_configs': {
              k: json.loads(v.model_dump_json(exclude_none=True, by_alias=True))
              for k, v in event.actions.requested_auth_configs.items()
          },
      }
    if event.error_code:
      config['error_code'] = event.error_code
    if event.error_message:
      config['error_message'] = event.error_message

    metadata_dict: dict[str, Any] = {
        'partial': event.partial,
        'turn_complete': event.turn_complete,
        'interrupted': event.interrupted,
        'branch': event.branch,
        'custom_metadata': event.custom_metadata,
        'long_running_tool_ids': (
            list(event.long_running_tool_ids)
            if event.long_running_tool_ids
            else None
        ),
    }
    if event.grounding_metadata:
      metadata_dict['grounding_metadata'] = event.grounding_metadata.model_dump(
          exclude_none=True, mode='json'
      )

    # ALWAYS write to custom_metadata
    if event.actions and event.actions.compaction:
      compaction_dict = event.actions.compaction.model_dump(
          exclude_none=True, mode='json'
      )
      _set_internal_custom_metadata(
          metadata_dict,
          key=_COMPACTION_CUSTOM_METADATA_KEY,
          value=compaction_dict,
      )
    if event.usage_metadata:
      usage_dict = event.usage_metadata.model_dump(
          exclude_none=True, mode='json'
      )
      _set_internal_custom_metadata(
          metadata_dict,
          key=_USAGE_METADATA_CUSTOM_METADATA_KEY,
          value=usage_dict,
      )

    config['event_metadata'] = metadata_dict

    # Persist the full event state using raw_event. If the client-side SDK
    # does not support this field, it will raise a ValidationError, and we
    # will fall back to legacy field-based storage.
    config['raw_event'] = event.model_dump(
        exclude_none=True,
        mode='json',
        by_alias=True,
    )
    if isinstance(config['raw_event'].get('content'), dict):
      _drop_vertex_unsupported_part_fields(config['raw_event']['content'])

    # Retry without raw_event if client side validation fails for older SDK
    # versions.
    api_client = self._get_api_client()

    async def _do_append(cfg: dict[str, Any]) -> None:
      for attempt in range(2):
        try:
          await _sessions_api(api_client).events.append(
              name=(
                  f'reasoningEngines/{reasoning_engine_id}/'
                  f'sessions/{session.id}'
              ),
              author=event.author,
              invocation_id=event.invocation_id,
              timestamp=datetime.datetime.fromtimestamp(
                  event.timestamp, tz=datetime.timezone.utc
              ),
              config=cfg,
          )
          return
        except ClientError as e:
          if e.code == 429 and attempt == 0:
            await asyncio.sleep(1.0)
            continue
          raise

    try:
      await _do_append(config)
    except pydantic.ValidationError:
      _session_util.warn_event_fields_not_stored(
          _FIELD_BY_FIELD_EVENT_FIELDS,
          cause=(
              'The installed Vertex AI SDK does not support raw_event, so an'
              ' event is stored under the named fields the API defines'
          ),
          remedy='Upgrade the Vertex AI SDK to keep them.',
      )
      if 'raw_event' in config:
        del config['raw_event']
      await _do_append(config)

    session.last_update_time = event.timestamp
    self._commit_event_to_session(session, event)
    return event

  def _get_reasoning_engine_id(self, app_name: str) -> str:
    if self._agent_engine_id:
      if not self._warned_multiple_app_names:
        first_app_name = self._seen_app_name
        if first_app_name is None:
          self._seen_app_name = app_name
        elif first_app_name != app_name:
          self._warned_multiple_app_names = True
          logger.warning(
              'VertexAiSessionService is configured with agent_engine_id=%s,'
              ' so app_name does not isolate sessions or app:/user: state in'
              ' Vertex AI Agent Engine (saw %r and %r). Use a separate agent'
              ' engine per app for isolation.',
              self._agent_engine_id,
              first_app_name,
              app_name,
          )
      return self._agent_engine_id

    if app_name.isdigit():
      return app_name

    pattern = r'^projects/([a-zA-Z0-9-_]+)/locations/([a-zA-Z0-9-_]+)/reasoningEngines/(\d+)$'
    match = re.fullmatch(pattern, app_name)

    if not match:
      raise ValueError(
          f'App name {app_name} is not valid. It should either be the full'
          ' ReasoningEngine resource name, or the reasoning engine id.'
      )

    return match.groups()[-1]

  def _api_client_http_options_override(
      self,
  ) -> types.HttpOptions | types.HttpOptionsDict | None:
    return None

  def _get_api_client(self) -> agentplatform.AsyncClient:
    """Returns the API client for the running event loop.

    The client is built once per event loop and reused. An async client belongs
    to the loop that opened it, so it cannot be shared across loops, and
    building one per call leaks the resources each new client allocates.

    Returns:
      An API client for the given project and location or express mode api key.
    """
    return per_loop_value(self, '_api_client_per_loop', self._build_api_client)

  def _build_api_client(self) -> agentplatform.AsyncClient:
    """Instantiates an API client for the given project and location.

    Subclasses that need custom credentials or an endpoint should override this
    method to get per-loop caching; override ``_get_api_client()`` only when the
    client must vary per call (e.g. per-tenant), in which case callers never
    close the returned client.
    """
    from ..dependencies._agentplatform import agentplatform

    http_options = merge_tracking_http_options(
        self._api_client_http_options_override()
    )
    if self._express_mode_api_key:
      return agentplatform.Client(
          http_options=http_options,
          api_key=self._express_mode_api_key,
      ).aio
    return agentplatform.Client(
        project=self._project,
        location=self._location,
        http_options=http_options,
    ).aio


def _get_raw_event(api_event_obj: object) -> dict[str, Any] | None:
  """Extracts raw_event dict from SessionEvent object safely."""
  for attribute_name in ('raw_event', 'rawEvent'):
    raw_event: object = getattr(api_event_obj, attribute_name, None)
    if raw_event is None:
      continue
    if not isinstance(raw_event, Mapping):
      return None

    normalized: dict[str, Any] = {}
    for key, value in raw_event.items():
      if not isinstance(key, str):
        return None
      normalized[key] = value
    return normalized
  return None


def _sessions_api(api_client: Any) -> Any:
  """Returns the sessions surface of whichever client a subclass supplies.

  The service builds an `agentplatform` client, where sessions hang off the
  client itself. A subclass may still override `_get_api_client` or
  `_build_api_client` to return a `vertexai` client, and in 2.x that client
  only has the legacy `agent_engines.sessions` path -- no client has both. The
  two paths take the same arguments and, from 2.2, return the same classes, so
  falling back keeps those subclasses working instead of raising
  AttributeError on their first call.
  """
  sessions = getattr(api_client, 'sessions', None)
  if sessions is not None:
    return sessions
  return api_client.agent_engines.sessions


def _from_api_event(api_event_obj: agentplatform.types.SessionEvent) -> Event:
  """Converts an API event object to an Event object."""
  # Prioritize reading from raw_event to restore full state. Fall back to
  # top-level fields for older data that lacks raw_event.
  raw_event_dict = _get_raw_event(api_event_obj)
  if raw_event_dict:
    event_dict = copy.deepcopy(raw_event_dict)
    timestamp_obj = getattr(api_event_obj, 'timestamp', None)
    event_dict.update({
        'invocation_id': getattr(api_event_obj, 'invocation_id', None),
        'author': getattr(api_event_obj, 'author', None),
    })
    # Callers correlate a streamed event with its reloaded form by id, so
    # keep the id the event was created with. The server-assigned resource
    # id is only a fallback for stored payloads that lack one.
    if not event_dict.get('id'):
      event_dict['id'] = api_event_obj.name.split('/')[-1]
    if timestamp_obj:
      event_dict['timestamp'] = timestamp_obj.timestamp()
    return Event.model_validate(event_dict)

  actions = getattr(api_event_obj, 'actions', None)
  event_metadata = getattr(api_event_obj, 'event_metadata', None)
  if event_metadata:
    long_running_tool_ids_list = getattr(
        event_metadata, 'long_running_tool_ids', None
    )
    long_running_tool_ids = (
        set(long_running_tool_ids_list) if long_running_tool_ids_list else None
    )
    partial = getattr(event_metadata, 'partial', None)
    turn_complete = getattr(event_metadata, 'turn_complete', None)
    interrupted = getattr(event_metadata, 'interrupted', None)
    branch = getattr(event_metadata, 'branch', None)
    custom_metadata = getattr(event_metadata, 'custom_metadata', None)
    # Extract compaction data stored in custom_metadata.
    # NOTE: This read path must be kept permanently because sessions
    # written before native compaction support store compaction data
    # in custom_metadata under the compaction metadata key.
    compaction_data = None
    usage_metadata_data = None
    if custom_metadata and (
        _COMPACTION_CUSTOM_METADATA_KEY in custom_metadata
        or _USAGE_METADATA_CUSTOM_METADATA_KEY in custom_metadata
    ):
      custom_metadata = dict(custom_metadata)  # avoid mutating the API response
      compaction_data = custom_metadata.pop(
          _COMPACTION_CUSTOM_METADATA_KEY, None
      )
      usage_metadata_data = custom_metadata.pop(
          _USAGE_METADATA_CUSTOM_METADATA_KEY, None
      )
      if not custom_metadata:
        custom_metadata = None
    grounding_metadata = _session_util.decode_model(
        getattr(event_metadata, 'grounding_metadata', None),
        types.GroundingMetadata,
    )
  else:
    long_running_tool_ids = None
    partial = None
    turn_complete = None
    interrupted = None
    branch = None
    custom_metadata = None
    compaction_data = None
    usage_metadata_data = None
    grounding_metadata = None

  if actions:
    actions_dict = actions.model_dump(exclude_none=True, mode='python')
    rename_map = {'transfer_agent': 'transfer_to_agent'}
    renamed_actions_dict = {
        rename_map.get(k, k): v for k, v in actions_dict.items()
    }
    if compaction_data:
      renamed_actions_dict['compaction'] = compaction_data
    event_actions = EventActions.model_validate(renamed_actions_dict)
  else:
    if compaction_data:
      event_actions = EventActions(
          compaction=EventCompaction.model_validate(compaction_data)
      )
    else:
      event_actions = EventActions()

  usage_metadata = None
  if usage_metadata_data:
    usage_metadata = types.GenerateContentResponseUsageMetadata.model_validate(
        usage_metadata_data
    )

  timestamp_obj = getattr(api_event_obj, 'timestamp', None)
  timestamp = (
      timestamp_obj.timestamp()
      if timestamp_obj
      else datetime.datetime.now(datetime.timezone.utc).timestamp()
  )

  return Event(
      id=api_event_obj.name.split('/')[-1],
      invocation_id=api_event_obj.invocation_id,
      author=api_event_obj.author,
      actions=event_actions,
      content=_session_util.decode_model(
          getattr(api_event_obj, 'content', None), types.Content
      ),
      timestamp=timestamp,
      error_code=getattr(api_event_obj, 'error_code', None),
      error_message=getattr(api_event_obj, 'error_message', None),
      partial=partial,
      turn_complete=turn_complete,
      interrupted=interrupted,
      branch=branch,
      custom_metadata=custom_metadata,
      grounding_metadata=grounding_metadata,
      long_running_tool_ids=long_running_tool_ids,
      usage_metadata=usage_metadata,
  )
