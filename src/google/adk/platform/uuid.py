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

"""Platform module for abstracting unique ID generation."""

from __future__ import annotations

from contextvars import ContextVar
import secrets
import threading
import time
from typing import Callable
import uuid

_uuid7_lock = threading.Lock()
_last_ms = -1
_last_seq = 0


def _uuid7() -> str:
  """Generates a process-monotonic RFC 9562 UUIDv7 string.

  Layout (128 bits):
    - 48 bits: Unix epoch timestamp in milliseconds
    -  4 bits: version (0b0111)
    - 12 bits: monotonic sequence counter within the same millisecond
    -  2 bits: RFC variant (0b10)
    - 62 bits: cryptographically random bits
  """
  global _last_ms, _last_seq
  now_ms = time.time_ns() // 1_000_000
  with _uuid7_lock:
    if now_ms > _last_ms:
      _last_ms = now_ms
      _last_seq = 0
    else:
      _last_seq += 1
      if _last_seq > 0xFFF:
        _last_ms += 1
        _last_seq = 0
    ts_ms = _last_ms & 0xFFFFFFFFFFFF
    seq = _last_seq

  rand_b = secrets.randbits(62)
  value = (
      (ts_ms << 80) | (0x7 << 76) | (seq << 64) | (0x2 << 62) | rand_b
  )
  return str(uuid.UUID(int=value))


_default_id_provider: Callable[[], str] = _uuid7
_id_provider_context_var: ContextVar[Callable[[], str]] = ContextVar(
    "id_provider", default=_default_id_provider
)


def set_id_provider(provider: Callable[[], str]) -> None:
  """Sets the provider for generating unique IDs.

  Args:
    provider: A callable that returns a unique ID string.
  """
  _id_provider_context_var.set(provider)


def reset_id_provider() -> None:
  """Resets the ID provider to its default implementation."""
  _id_provider_context_var.set(_default_id_provider)


def new_uuid() -> str:
  """Returns a new unique ID."""
  return _id_provider_context_var.get()()
