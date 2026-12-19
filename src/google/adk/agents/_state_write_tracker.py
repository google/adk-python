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

"""Tracks session state keys persisted during awaited child node runs."""

from __future__ import annotations

from collections.abc import Collection
from collections.abc import Iterator
import contextlib
import contextvars
from typing import Any

_STATE_WRITE_TRACKERS: contextvars.ContextVar[
    tuple[tuple[dict[str, Any], set[str]], ...]
] = contextvars.ContextVar('adk_state_write_trackers', default=())


@contextlib.contextmanager
def track_state_writes(session_state: dict[str, Any]) -> Iterator[set[str]]:
  """Collects state_delta keys of events appended to session_state."""
  written: set[str] = set()
  token = _STATE_WRITE_TRACKERS.set(
      _STATE_WRITE_TRACKERS.get() + ((session_state, written),)
  )
  try:
    yield written
  finally:
    _STATE_WRITE_TRACKERS.reset(token)


def record_state_writes(
    session_state: dict[str, Any], keys: Collection[str]
) -> None:
  """Records persisted state_delta keys for active trackers of session_state."""
  if not keys:
    return
  for state, tracked_keys in _STATE_WRITE_TRACKERS.get():
    if state is session_state:
      tracked_keys.update(keys)
