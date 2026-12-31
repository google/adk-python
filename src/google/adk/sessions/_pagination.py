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

"""Keyset pagination shared by the ``list_sessions`` implementations.

Sessions are listed in ``(last_update_time, user_id, id)`` order, ascending by
default or descending (newest first) on request. A page token is an opaque
cursor naming the last session of the previous page and the direction of the
walk; the next page holds the sessions that come strictly after it.
A page token resumes after the last returned sort key; it does not represent a
snapshot. Each page reflects the data when it is fetched. Newly created
sessions after the cursor in the requested order may appear on later pages;
sessions created before it will not. Deleted sessions are omitted. If a
session's update time changes, it can move across the cursor and be repeated or
skipped.
"""

from __future__ import annotations

import base64
import binascii
import bisect
import dataclasses
from datetime import datetime
from datetime import timezone
import json
import math
from typing import Any
from typing import Optional
from typing import Protocol
from typing import Sequence
from typing import TypeVar

from .state import State

_TOKEN_VERSION = 1


class _SessionLike(Protocol):
  """The attributes of a session that determine its position in a listing."""

  user_id: str
  id: str
  last_update_time: float


_S = TypeVar('_S', bound=_SessionLike)


@dataclasses.dataclass(frozen=True)
class PageCursor:
  """The sort key of the last session already returned."""

  last_update_time: float
  user_id: str
  session_id: str
  descending: bool = False

  @property
  def key(self) -> tuple[float, str, str]:
    return (self.last_update_time, self.user_id, self.session_id)


def session_sort_key(session: _SessionLike) -> tuple[float, str, str]:
  """Returns the key ``list_sessions`` orders sessions by."""
  return (session.last_update_time, session.user_id, session.id)


def validate_page_size(page_size: Optional[int]) -> None:
  """Raises ValueError unless ``page_size`` is None or a positive integer."""
  if page_size is None:
    return
  if (
      isinstance(page_size, bool)
      or not isinstance(page_size, int)
      or page_size < 1
  ):
    raise ValueError(
        f'page_size must be a positive integer or None, got {page_size!r}.'
    )


def validate_include_state_keys(
    include_state_keys: Optional[Sequence[str]],
) -> None:
  """Raises ValueError unless ``include_state_keys`` is None or a sequence of str."""
  if include_state_keys is None:
    return
  if isinstance(include_state_keys, (str, bytes)) or not all(
      isinstance(key, str) for key in include_state_keys
  ):
    raise ValueError(
        'include_state_keys must be None or a sequence of strings, not a single'
        ' string.'
    )


def wants_state_scope(
    include_state_keys: Optional[Sequence[str]], prefix: Optional[str]
) -> bool:
  """Returns whether ``include_state_keys`` selects any key of one state scope.

  Args:
    include_state_keys: The ``include_state_keys`` argument of ``list_sessions``.
    prefix: ``State.APP_PREFIX``, ``State.USER_PREFIX``, or None for the
      session's own keys.
  """
  if include_state_keys is None:
    return True
  if prefix is not None:
    return any(key.startswith(prefix) for key in include_state_keys)
  return any(
      not key.startswith((State.APP_PREFIX, State.USER_PREFIX))
      for key in include_state_keys
  )


def project_state(
    state: dict[str, Any], include_state_keys: Optional[Sequence[str]]
) -> dict[str, Any]:
  """Returns the entries of ``state`` named by ``include_state_keys`` (all if None)."""
  if include_state_keys is None:
    return state
  return {
      key: state[key]
      for key in dict.fromkeys(include_state_keys)
      if key in state
  }


def validate_list_arguments(
    *,
    app_name: str,
    user_id: Optional[str],
    page_size: Optional[int],
    page_token: Optional[str],
    descending: bool,
    include_state_keys: Optional[Sequence[str]],
) -> Optional[PageCursor]:
  """Validates every ``list_sessions`` argument; returns the decoded cursor."""
  validate_page_size(page_size)
  validate_include_state_keys(include_state_keys)
  return decode_page_token(
      page_token, app_name=app_name, user_id=user_id, descending=descending
  )


def encode_page_token(
    *,
    app_name: str,
    user_id: Optional[str],
    last_session: _SessionLike,
    descending: bool = False,
) -> str:
  """Builds the token that resumes a listing after ``last_session``."""
  payload = [
      _TOKEN_VERSION,
      app_name,
      user_id,
      last_session.last_update_time,
      last_session.user_id,
      last_session.id,
      descending,
  ]
  raw = json.dumps(payload, separators=(',', ':')).encode('utf-8')
  return base64.urlsafe_b64encode(raw).decode('ascii').rstrip('=')


def decode_page_token(
    page_token: Optional[str],
    *,
    app_name: str,
    user_id: Optional[str],
    descending: bool = False,
) -> Optional[PageCursor]:
  """Returns the cursor held by ``page_token``, or None if there is no token.

  Args:
    page_token: A token returned as ``next_page_token`` by a previous call.
    app_name: The ``app_name`` of the current call.
    user_id: The ``user_id`` filter of the current call.
    descending: The sort direction of the current call.

  Raises:
    ValueError: If the token is malformed, or was issued for a different
      ``app_name``, ``user_id`` or sort direction than the current call.
  """
  if page_token is None:
    return None
  invalid = ValueError(
      'Invalid page_token: pass the next_page_token of a previous'
      ' list_sessions response unchanged.'
  )
  if not isinstance(page_token, str) or not page_token:
    raise invalid

  try:
    padded = page_token + '=' * (-len(page_token) % 4)
    payload = json.loads(
        base64.b64decode(padded, altchars=b'-_', validate=True).decode('utf-8')
    )
  except (binascii.Error, UnicodeError, ValueError) as e:
    raise invalid from e

  if not (
      isinstance(payload, list)
      and len(payload) == 7
      and payload[0] == _TOKEN_VERSION
      and isinstance(payload[1], str)
      and (payload[2] is None or isinstance(payload[2], str))
      and isinstance(payload[3], (int, float))
      and not isinstance(payload[3], bool)
      and isinstance(payload[4], str)
      and isinstance(payload[5], str)
      and isinstance(payload[6], bool)
  ):
    raise invalid

  try:
    cursor_time = float(payload[3])
  except (OverflowError, ValueError) as e:
    raise invalid from e
  if not math.isfinite(cursor_time):
    raise invalid
  try:
    datetime.fromtimestamp(cursor_time, tz=timezone.utc)
  except (OverflowError, OSError, ValueError) as e:
    raise invalid from e

  if payload[1] != app_name or payload[2] != user_id:
    raise ValueError(
        'Invalid page_token: it was issued for a different app_name or user_id.'
    )
  if payload[6] != descending:
    raise ValueError(
        'Invalid page_token: it was issued for the other sort direction.'
    )
  return PageCursor(cursor_time, payload[4], payload[5], descending)


def paginate_sorted_sessions(
    sessions: list[_S],
    *,
    app_name: str,
    user_id: Optional[str],
    page_size: Optional[int],
    page_token: Optional[str],
    descending: bool = False,
) -> tuple[list[_S], Optional[str]]:
  """Slices one page out of fully loaded, sorted sessions.

  For backends that cannot page natively.

  Args:
    sessions: Every matching session, sorted ascending by ``session_sort_key``
      whatever ``descending`` is.
    app_name: The ``app_name`` of the call.
    user_id: The ``user_id`` filter of the call.
    page_size: Maximum sessions to return, or None for all remaining.
    page_token: The cursor of the previous page, or None for the first page.
    descending: Whether to page newest first.

  Returns:
    The page, and the token of the next page (None on the last page).

  Raises:
    ValueError: If ``page_size`` or ``page_token`` is invalid.
  """
  validate_page_size(page_size)
  cursor = decode_page_token(
      page_token, app_name=app_name, user_id=user_id, descending=descending
  )
  if descending:
    end = len(sessions)
    if cursor is not None:
      end = bisect.bisect_left(sessions, cursor.key, key=session_sort_key)
    remaining = sessions[:end][::-1]
  else:
    start = 0
    if cursor is not None:
      start = bisect.bisect_right(sessions, cursor.key, key=session_sort_key)
    remaining = sessions[start:]
  if page_size is None or len(remaining) <= page_size:
    return remaining, None
  page = remaining[:page_size]
  return page, encode_page_token(
      app_name=app_name,
      user_id=user_id,
      last_session=page[-1],
      descending=descending,
  )
