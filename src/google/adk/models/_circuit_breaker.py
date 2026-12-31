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

"""Per-entry circuit breaker state tracking for FallbackModel."""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
import enum
import logging
import threading
import time

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field

logger = logging.getLogger('google_adk.' + __name__)


class CircuitState(str, enum.Enum):
  """Lifecycle state of a single model entry's circuit breaker."""

  CLOSED = 'closed'
  OPEN = 'open'
  HALF_OPEN = 'half_open'


class CircuitBreakerConfig(BaseModel):
  """Configuration for per-model circuit-breaker cooldowns."""

  model_config = ConfigDict(extra='forbid')

  failure_threshold: int = Field(default=3, ge=1)
  """Consecutive retriable failures required to open a closed circuit."""

  recovery_timeout_seconds: float = Field(default=30.0, gt=0.0)
  """Seconds an open circuit stays on cooldown before allowing probes."""

  half_open_max_probes: int = Field(default=1, ge=1)
  """Maximum concurrent probe attempts allowed while half-open."""

  success_threshold: int = Field(default=1, ge=1)
  """Consecutive successes required in half-open state to close the circuit."""


class CircuitSnapshot(BaseModel):
  """Immutable point-in-time view of one model entry's circuit state."""

  model_config = ConfigDict(frozen=True, extra='forbid')

  index: int
  model: str
  state: CircuitState
  consecutive_failures: int
  consecutive_successes: int
  in_flight_probes: int
  open_until_monotonic: float | None


@dataclasses.dataclass
class _CircuitEntry:
  """Mutable per-index circuit-breaker state guarded by a tracker lock."""

  state: CircuitState = CircuitState.CLOSED
  consecutive_failures: int = 0
  consecutive_successes: int = 0
  in_flight_probes: int = 0
  open_until_monotonic: float | None = None
  generation: int = 0
  probes_by_generation: dict[int, int] = dataclasses.field(default_factory=dict)


class CircuitBreakerTracker:
  """Thread-safe per-index circuit-breaker state machine."""

  def __init__(self, config: CircuitBreakerConfig) -> None:
    self._config = config
    self._lock = threading.Lock()
    self._entries: dict[int, _CircuitEntry] = {}
    self._next_generation: int = 1

  def _entry(self, index: int) -> _CircuitEntry:
    entry = self._entries.get(index)
    if entry is None:
      entry = _CircuitEntry()
      self._entries[index] = entry
    return entry

  def _advance_generation(self, entry: _CircuitEntry) -> None:
    entry.generation = self._next_generation
    self._next_generation += 1

  def _release_probe_slot(
      self,
      entry: _CircuitEntry,
      *,
      is_probe: bool,
      probe_generation: int | None,
  ) -> bool:
    """Releases a probe slot and reports whether its outcome may mutate state.

    A probe is only issued in ``HALF_OPEN``; once the circuit leaves that
    window (for example after a sibling probe fails and re-opens the cooldown,
    another probe closes it, or ``reset()`` clears state), its late verdict is
    ignored while its slot is still released when it belongs to this entry.
    """
    if not is_probe:
      return True

    if probe_generation is not None:
      active = entry.probes_by_generation.get(probe_generation, 0)
      if active == 0:
        return False
      if active == 1:
        del entry.probes_by_generation[probe_generation]
      else:
        entry.probes_by_generation[probe_generation] = active - 1
      entry.in_flight_probes = max(0, entry.in_flight_probes - 1)
      return (
          entry.state == CircuitState.HALF_OPEN
          and probe_generation == entry.generation
      )

    entry.in_flight_probes = max(0, entry.in_flight_probes - 1)
    return entry.state == CircuitState.HALF_OPEN

  def _acquire_attempts(
      self, total: int, *, track_generation: bool
  ) -> list[tuple[int, bool, int | None]]:
    if total <= 0:
      return []

    with self._lock:
      now = time.monotonic()
      candidates: list[tuple[int, bool, int | None]] = []
      skipped: list[tuple[float, int]] = []

      for index in range(total):
        entry = self._entry(index)
        if entry.state == CircuitState.CLOSED:
          candidates.append((index, False, None))
          continue

        if entry.state == CircuitState.OPEN:
          open_until = entry.open_until_monotonic
          if open_until is not None and now < open_until:
            skipped.append((open_until, index))
            continue
          entry.state = CircuitState.HALF_OPEN
          entry.consecutive_successes = 0
          entry.open_until_monotonic = None
          self._advance_generation(entry)
          logger.debug(
              'Circuit breaker index %d transitioned from open to half_open.',
              index,
          )

        # HALF_OPEN (or newly transitioned from OPEN).
        if entry.in_flight_probes < self._config.half_open_max_probes:
          entry.in_flight_probes += 1
          if track_generation:
            generation: int | None = entry.generation
            entry.probes_by_generation[generation] = (
                entry.probes_by_generation.get(generation, 0) + 1
            )
          else:
            generation = None
          candidates.append((index, True, generation))
        else:
          deadline = (
              entry.open_until_monotonic
              if entry.open_until_monotonic is not None
              else float('inf')
          )
          skipped.append((deadline, index))

      if candidates:
        return candidates

      skipped.sort()
      return [(index, False, None) for _, index in skipped]

  def acquire_attempts(self, total: int) -> list[tuple[int, bool, int | None]]:
    """Returns candidate ``(index, is_probe, probe_generation)`` tuples.

    Closed entries and newly eligible half-open probes are returned first in
    their original order. When ``is_probe`` is True, ``probe_generation``
    identifies the half-open window that issued the probe so late outcomes
    from an earlier window or from before :meth:`reset` cannot affect newer
    state. If every entry is currently open or busy probing, all entries are
    returned ordered by earliest ``open_until_monotonic`` (with ``None``
    ordered after finite deadlines, tie-broken by original index) with
    ``is_probe=False`` and ``probe_generation=None`` so an outage never fails
    without trying any model.

    Args:
      total: Total number of configured model entries.

    Returns:
      Ordered list of ``(index, is_probe, probe_generation)`` tuples to try.
    """
    return self._acquire_attempts(total, track_generation=True)

  def acquire_candidates(self, total: int) -> list[tuple[int, bool]]:
    """Returns candidate ``(index, is_probe)`` pairs in priority order."""
    return [
        (index, is_probe)
        for index, is_probe, _ in self._acquire_attempts(
            total, track_generation=False
        )
    ]

  def record_success(
      self,
      index: int,
      *,
      is_probe: bool,
      probe_generation: int | None = None,
  ) -> None:
    """Records a successful call for ``index`` and releases any probe slot."""
    with self._lock:
      entry = self._entry(index)
      if not self._release_probe_slot(
          entry, is_probe=is_probe, probe_generation=probe_generation
      ):
        return

      if entry.state == CircuitState.CLOSED:
        entry.consecutive_failures = 0
        entry.consecutive_successes = 0
        return

      if entry.state == CircuitState.OPEN:
        # A non-probe fallback attempt succeeded despite being in cooldown.
        entry.consecutive_successes = 1
        entry.open_until_monotonic = None
        if entry.consecutive_successes >= self._config.success_threshold:
          entry.state = CircuitState.CLOSED
          entry.consecutive_failures = 0
          entry.consecutive_successes = 0
        else:
          entry.state = CircuitState.HALF_OPEN
        self._advance_generation(entry)
        return

      # HALF_OPEN.
      entry.consecutive_successes += 1
      if entry.consecutive_successes >= self._config.success_threshold:
        entry.state = CircuitState.CLOSED
        entry.consecutive_failures = 0
        entry.consecutive_successes = 0
        entry.open_until_monotonic = None
        self._advance_generation(entry)
        logger.info('Circuit breaker index %d closed after recovery.', index)

  def record_failure(
      self,
      index: int,
      *,
      is_probe: bool,
      probe_generation: int | None = None,
  ) -> None:
    """Records a retriable failure for ``index`` and opens if threshold met."""
    with self._lock:
      now = time.monotonic()
      entry = self._entry(index)
      if not self._release_probe_slot(
          entry, is_probe=is_probe, probe_generation=probe_generation
      ):
        return

      previous_state = entry.state
      entry.consecutive_failures += 1
      entry.consecutive_successes = 0

      if (
          entry.state in (CircuitState.HALF_OPEN, CircuitState.OPEN)
          or entry.consecutive_failures >= self._config.failure_threshold
      ):
        entry.state = CircuitState.OPEN
        entry.open_until_monotonic = now + self._config.recovery_timeout_seconds
        self._advance_generation(entry)
        if previous_state != CircuitState.OPEN:
          logger.warning(
              'Circuit breaker index %d opened for %.1fs after %d'
              ' consecutive failure(s).',
              index,
              self._config.recovery_timeout_seconds,
              entry.consecutive_failures,
          )

  def release_probe(
      self,
      index: int,
      *,
      is_probe: bool,
      probe_generation: int | None = None,
  ) -> None:
    """Releases an unsettled probe slot without altering failure state."""
    if not is_probe:
      return
    with self._lock:
      entry = self._entries.get(index)
      if entry is not None:
        self._release_probe_slot(
            entry, is_probe=True, probe_generation=probe_generation
        )

  def snapshots(self, model_names: Sequence[str]) -> list[CircuitSnapshot]:
    """Returns immutable circuit snapshots ordered by ``model_names``."""
    with self._lock:
      result: list[CircuitSnapshot] = []
      for index, model in enumerate(model_names):
        entry = self._entries.get(index)
        if entry is None:
          result.append(
              CircuitSnapshot(
                  index=index,
                  model=model,
                  state=CircuitState.CLOSED,
                  consecutive_failures=0,
                  consecutive_successes=0,
                  in_flight_probes=0,
                  open_until_monotonic=None,
              )
          )
        else:
          result.append(
              CircuitSnapshot(
                  index=index,
                  model=model,
                  state=entry.state,
                  consecutive_failures=entry.consecutive_failures,
                  consecutive_successes=entry.consecutive_successes,
                  in_flight_probes=entry.in_flight_probes,
                  open_until_monotonic=entry.open_until_monotonic,
              )
          )
      return result

  def reset(self) -> None:
    """Clears all tracked per-index states back to default closed state."""
    with self._lock:
      self._entries.clear()
