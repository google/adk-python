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


from google.adk.optimization._evolution_history import _EvolutionHistory
import pytest


def _initialize(history):
  return history.initialize(
      configuration={"instruction": "baseline"},
      validation_dataset="holdout-v1",
      scores={"quality": 0.5, "grounding": 0.9},
  )


def _candidate(history, parent, quality=0.8, grounding=0.9, **kwargs):
  arguments = dict(
      parent_id=parent.id,
      configuration={"instruction": "candidate"},
      validation_dataset="holdout-v1",
      training_dataset="train-v1",
      scores={"quality": quality, "grounding": grounding},
      primary_metric="quality",
      minimum_improvement=0.1,
      maximum_regression=0.05,
  )
  arguments.update(kwargs)
  return history.record_candidate(**arguments)


def test_explicit_approval_and_restore_survive_reopen(tmp_path):
  path = tmp_path / "history.db"
  history = _EvolutionHistory(path)
  baseline = _initialize(history)
  candidate = _candidate(history, baseline)
  assert candidate.status == "evaluated"
  assert history.active().id == baseline.id
  approved = history.approve(candidate.id)
  assert approved.status == "approved"
  reopened = _EvolutionHistory(path)
  assert reopened.active().id == approved.id
  assert reopened.get(approved.id).parent_id == baseline.id
  assert reopened.get(baseline.id).configuration == {"instruction": "baseline"}
  reopened.restore(baseline.id)
  assert reopened.active().id == baseline.id


def test_regression_cannot_be_approved(tmp_path):
  history = _EvolutionHistory(tmp_path / "history.db")
  baseline = _initialize(history)
  candidate = _candidate(history, baseline, grounding=0.6)
  assert candidate.status == "rejected"
  assert candidate.rejection_reason
  with pytest.raises(ValueError):
    history.approve(candidate.id)
  assert history.active().id == baseline.id


def test_candidate_from_old_baseline_cannot_be_approved(tmp_path):
  path = tmp_path / "history.db"
  history = _EvolutionHistory(path)
  baseline = _initialize(history)
  first = _candidate(history, baseline)
  second = _candidate(history, baseline)
  _EvolutionHistory(path).approve(first.id)
  with pytest.raises(ValueError):
    history.approve(second.id)


@pytest.mark.parametrize("overrides", [
    {"training_dataset": "holdout-v1"},
    {"validation_dataset": "different-holdout"},
    {"scores": {"quality": 0.8}},
    {"scores": {"quality": float("nan"), "grounding": 0.9}},
])
def test_invalid_evaluation_evidence_is_rejected(tmp_path, overrides):
  history = _EvolutionHistory(tmp_path / "history.db")
  baseline = _initialize(history)
  with pytest.raises(ValueError):
    _candidate(history, baseline, **overrides)
  assert history.active().id == baseline.id


def test_configuration_is_copied_and_fingerprint_is_stable(tmp_path):
  history = _EvolutionHistory(tmp_path / "history.db")
  baseline = _initialize(history)
  config = {"instruction": "candidate", "description": "example"}
  one = _candidate(history, baseline, configuration=config)
  two = _candidate(history, baseline, configuration=dict(reversed(list(config.items()))))
  config["instruction"] = "changed externally"
  assert one.fingerprint == two.fingerprint
  assert history.get(one.id).configuration["instruction"] == "candidate"
