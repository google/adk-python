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

"""Local, developer-reviewed configuration lineage for optimizer experiments.

This module records externally evaluated, explicitly selected configuration
fields. It does not run an optimizer, modify an agent, or deploy changes.
Use a fresh, independently managed holdout dataset for validation and provide
only configuration values that are safe to store locally.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import closing
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import uuid


@dataclass(frozen=True)
class _Generation:
  id: str
  parent_id: str | None
  configuration_json: str
  fingerprint: str
  validation_dataset: str
  scores_json: str
  status: str
  rejection_reason: str | None

  @property
  def configuration(self) -> dict[str, str]:
    return json.loads(self.configuration_json)

  @property
  def scores(self) -> dict[str, float]:
    return json.loads(self.scores_json)


def _configuration_json(configuration: Mapping[str, str]) -> str:
  if not configuration or any(
      not isinstance(key, str) or not isinstance(value, str)
      for key, value in configuration.items()
  ):
    raise ValueError("Configuration must contain explicitly selected strings.")
  return json.dumps(dict(configuration), sort_keys=True, ensure_ascii=False)


def _scores_json(scores: Mapping[str, float]) -> str:
  if not scores or any(
      not isinstance(key, str)
      or not isinstance(value, (int, float))
      or isinstance(value, bool)
      or not math.isfinite(value)
      or not 0 <= value <= 1
      for key, value in scores.items()
  ):
    raise ValueError("Scores must be finite, normalized, higher-is-better metrics.")
  return json.dumps(dict(scores), sort_keys=True)


class _EvolutionHistory:
  """Records reviewed generations in a local SQLite file.

  Only the caller can supply configuration changes and approve a candidate.
  The transaction protects approval against concurrent changes to the baseline.
  Dataset identifiers are caller-provided fingerprints, not proof of disjoint
  data. The caller remains responsible for holdout isolation and evaluation.
  """

  def __init__(self, path: Path):
    self._path = path
    with self._transaction() as db:
      db.execute("""
        CREATE TABLE IF NOT EXISTS generations (
          id TEXT PRIMARY KEY, parent_id TEXT, configuration_json TEXT NOT NULL,
          fingerprint TEXT NOT NULL, validation_dataset TEXT NOT NULL,
          scores_json TEXT NOT NULL, status TEXT NOT NULL, rejection_reason TEXT
        )
      """)
      db.execute("""
        CREATE TABLE IF NOT EXISTS baseline (
          singleton INTEGER PRIMARY KEY CHECK (singleton=1),
          generation_id TEXT NOT NULL
        )
      """)

  @contextmanager
  def _transaction(self):
    with closing(sqlite3.connect(self._path)) as db, db:
      db.row_factory = sqlite3.Row
      db.execute("BEGIN IMMEDIATE")
      yield db

  def _get(self, db: sqlite3.Connection, generation_id: str) -> _Generation:
    row = db.execute(
        "SELECT * FROM generations WHERE id=?", (generation_id,)
    ).fetchone()
    if row is None:
      raise KeyError(generation_id)
    return _Generation(**dict(row))

  def _active(self, db: sqlite3.Connection) -> _Generation | None:
    row = db.execute(
        "SELECT generation_id FROM baseline WHERE singleton=1"
    ).fetchone()
    return self._get(db, row["generation_id"]) if row else None

  def active(self) -> _Generation | None:
    with self._transaction() as db:
      return self._active(db)

  def get(self, generation_id: str) -> _Generation:
    with self._transaction() as db:
      return self._get(db, generation_id)

  def _insert(
      self, db, *, parent_id, configuration, dataset, scores, status,
      reason=None,
  ) -> _Generation:
    payload = _configuration_json(configuration)
    generation = _Generation(
        id=uuid.uuid4().hex,
        parent_id=parent_id,
        configuration_json=payload,
        fingerprint=hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        validation_dataset=dataset,
        scores_json=_scores_json(scores),
        status=status,
        rejection_reason=reason,
    )
    db.execute(
        "INSERT INTO generations VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            generation.id, generation.parent_id, generation.configuration_json,
            generation.fingerprint, generation.validation_dataset,
            generation.scores_json, generation.status,
            generation.rejection_reason,
        ),
    )
    return generation

  def initialize(
      self, *, configuration: Mapping[str, str],
      validation_dataset: str, scores: Mapping[str, float],
  ) -> _Generation:
    """Explicitly selects the initial, already evaluated baseline."""
    if not validation_dataset:
      raise ValueError("A validation dataset fingerprint is required.")
    with self._transaction() as db:
      if self._active(db) is not None:
        raise ValueError("A baseline already exists.")
      generation = self._insert(
          db, parent_id=None, configuration=configuration,
          dataset=validation_dataset, scores=scores, status="approved",
      )
      db.execute("INSERT INTO baseline VALUES (1, ?)", (generation.id,))
      return generation

  def record_candidate(
      self, *, parent_id: str, configuration: Mapping[str, str],
      validation_dataset: str, training_dataset: str,
      scores: Mapping[str, float], primary_metric: str,
      minimum_improvement: float, maximum_regression: float,
  ) -> _Generation:
    """Records an externally evaluated candidate; never approves it."""
    if (
        not training_dataset or not validation_dataset
        or training_dataset == validation_dataset
    ):
      raise ValueError("Distinct training and validation IDs are required.")
    if not (
        0 <= minimum_improvement <= 1 and 0 <= maximum_regression <= 1
    ):
      raise ValueError("Thresholds must be in [0, 1].")
    validated = json.loads(_scores_json(scores))
    with self._transaction() as db:
      parent = self._active(db)
      if parent is None or parent.id != parent_id:
        raise ValueError("Candidate must reference the current baseline.")
      if validation_dataset != parent.validation_dataset:
        raise ValueError("Baseline and candidate must use the same holdout.")
      baseline = parent.scores
      if primary_metric not in baseline or set(validated) != set(baseline):
        raise ValueError("Candidate must provide all baseline metrics.")
      reason = None
      if validated[primary_metric] - baseline[primary_metric] < minimum_improvement:
        reason = "Minimum primary metric improvement not met."
      elif any(
          baseline[key] - validated[key] > maximum_regression
          for key in baseline
      ):
        reason = "Maximum metric regression exceeded."
      return self._insert(
          db, parent_id=parent_id, configuration=configuration,
          dataset=validation_dataset, scores=validated,
          status="rejected" if reason else "evaluated", reason=reason,
      )

  def approve(self, generation_id: str) -> _Generation:
    """Explicitly makes a passing candidate the next local baseline."""
    with self._transaction() as db:
      candidate = self._get(db, generation_id)
      active = self._active(db)
      if (
          candidate.status != "evaluated" or active is None
          or candidate.parent_id != active.id
      ):
        raise ValueError("Candidate is not eligible for approval.")
      db.execute(
          "UPDATE generations SET status='approved' WHERE id=?",
          (generation_id,),
      )
      db.execute(
          "UPDATE baseline SET generation_id=? WHERE singleton=1",
          (generation_id,),
      )
      return self._get(db, generation_id)

  def restore(self, generation_id: str) -> _Generation:
    """Explicitly selects a previously approved local configuration."""
    with self._transaction() as db:
      generation = self._get(db, generation_id)
      if generation.status != "approved":
        raise ValueError("Only approved configurations can be restored.")
      db.execute(
          "UPDATE baseline SET generation_id=? WHERE singleton=1",
          (generation_id,),
      )
      return generation
