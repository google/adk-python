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

"""Session-state storage for session- and turn-scoped facts."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import Field
from pydantic import ValidationError

from ...sessions.state import State
from ...utils._serialized_base_model import SerializedBaseModel
from ._types import Fact
from ._types import FactChunk
from ._types import FactScope

# One state key per fact, so concurrent registrations do not overwrite each
# other and each event's state delta carries only the fact it changed. Keys
# containing ':' are exempt from an app's state_schema validation. Turn facts
# use temp: state, which ADK keeps only for the current invocation.
_PREFIXES = {
    FactScope.SESSION: 'grounding:session_fact:',
    FactScope.TURN: 'temp:grounding:turn_fact:',
}


class StoredFact(SerializedBaseModel):
  """Stored form of a fact: shared metadata once, then chunk texts."""

  id: str
  chunks: list[str]
  title: str | None = None
  link: str | None = None
  attributes: dict[str, str] = Field(default_factory=dict)
  seq: int = 0
  """Registration order within the scope, oldest first."""

  @classmethod
  def from_fact(cls, fact: Fact, chunks: Sequence[FactChunk]) -> StoredFact:
    return cls(
        id=fact.id,
        chunks=[c.text for c in chunks],
        title=fact.title,
        link=fact.link,
        attributes=dict(fact.attributes),
    )

  def to_chunks(self) -> list[FactChunk]:
    return [
        FactChunk(
            text=text,
            title=self.title,
            link=self.link,
            attributes=dict(self.attributes),
        )
        for text in self.chunks
    ]


def load_facts(state: State, scope: FactScope) -> list[StoredFact]:
  """Returns a scope's facts, oldest first, skipping malformed entries."""
  prefix = _PREFIXES[scope]
  facts = []
  for key, value in state.to_dict().items():
    # Deleted facts leave None, because session state cannot drop a key.
    if not key.startswith(prefix) or value is None:
      continue
    try:
      facts.append(StoredFact.model_validate(value))
    except ValidationError:
      continue
  return sorted(facts, key=lambda f: (f.seq, f.id))


def add_fact(
    state: State, scope: FactScope, fact: StoredFact, max_chunks: int
) -> None:
  """Stores a fact, deleting the scope's oldest facts past ``max_chunks``."""
  prefix = _PREFIXES[scope]
  others = [f for f in load_facts(state, scope) if f.id != fact.id]
  seq = max((f.seq for f in others), default=0) + 1
  # JSON-safe dict, so persistent session services can store it.
  state[prefix + fact.id] = fact.model_copy(update={'seq': seq}).model_dump(
      mode='json', by_alias=True, exclude_defaults=True
  )
  total = len(fact.chunks) + sum(len(f.chunks) for f in others)
  for oldest in others:
    if total <= max_chunks:
      break
    state[prefix + oldest.id] = None
    total -= len(oldest.chunks)


def remove_fact(state: State, scope: FactScope, fact_id: str) -> bool:
  """Deletes a fact; returns whether it was present."""
  key = _PREFIXES[scope] + fact_id
  value = state.get(key)
  if value is None:
    return False
  state[key] = None
  try:
    StoredFact.model_validate(value)
  except ValidationError:
    # Malformed entries were never facts; drop them without reporting one.
    return False
  return True


def clear_facts(state: State, scope: FactScope) -> None:
  for fact in load_facts(state, scope):
    state[_PREFIXES[scope] + fact.id] = None
