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

"""Clones an ADK agent hierarchy with dotted parameter overrides applied."""

from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Mapping
import copy
from typing import Any
from typing import Literal
from typing import NamedTuple
from typing import TypeAlias

from google.genai import types
from pydantic import BaseModel

from ..agents.base_agent import BaseAgent
from ..flows.llm_flows.core._utils import copy_http_options
from ..planners.built_in_planner import BuiltInPlanner
from ..tools.agent_tool import AgentTool


class _ParamEntry(NamedTuple):
  value: Any
  full_path: str


_ParamBucket: TypeAlias = dict[str, list[_ParamEntry]]
_Frontier: TypeAlias = dict[int, tuple[BaseAgent, _ParamBucket]]
_StructuralSeed: TypeAlias = dict[int, dict[str, list[list[Any]]]]
_StructuralSeedView: TypeAlias = Mapping[int, Mapping[str, list[list[Any]]]]
_StructuralCommit: TypeAlias = dict[int, dict[str, list[Any]]]
_StructuralCommitView: TypeAlias = Mapping[int, Mapping[str, list[Any]]]
_KeyTargets: TypeAlias = dict[str, dict[tuple[int, str], list[Any]]]
_KeyTargetsView: TypeAlias = Mapping[str, Mapping[tuple[int, str], list[Any]]]
_StructuralSig: TypeAlias = dict[int, dict[str, frozenset[tuple[int, ...]]]]


def _mode_tool_ids(agent: BaseAgent) -> set[int]:
  """Returns IDs of tools auto-built for single_turn or task modes."""
  return {id(tool) for tool in getattr(agent, "_constructed_mode_tools", ())}


def _copy_mapping(mapping: Mapping[str, Any]) -> dict[str, Any]:
  """Recursively copies dicts without touching non-mapping leaf objects."""
  return {
      k: _copy_mapping(v) if isinstance(v, Mapping) else v
      for k, v in mapping.items()
  }


def _index_children(
    children: Iterable[Any],
) -> dict[str, dict[int, BaseAgent]]:
  """Groups BaseAgent instances by name, deduplicated by object identity."""
  grouped: dict[str, dict[int, BaseAgent]] = {}
  for child in children:
    if isinstance(child, BaseAgent):
      grouped.setdefault(child.name, {})[id(child)] = child
  return grouped


def _record_scoped_param(
    target_agent: BaseAgent,
    bucket: _ParamBucket,
    rel_key: str,
    entry: _ParamEntry,
    *,
    strict: bool,
) -> None:
  """Adds a parameter for `target_agent`, rejecting duplicates when `strict`."""
  existing = bucket.get(rel_key)
  if existing:
    if strict:
      raise ValueError(
          f"Conflicting overrides for {rel_key!r} on shared agent"
          f" {target_agent.name!r}: set via both {existing[0].full_path!r}"
          f" and {entry.full_path!r}."
      )
    if any(prev.full_path == entry.full_path for prev in existing):
      return
    existing.append(entry)
    return
  bucket[rel_key] = [entry]


def _is_structural_key(key: str) -> bool:
  """Returns whether `key` replaces a `sub_agents` or `tools` collection."""
  parts = key.split(".")
  return len(parts) % 2 == 1 and all(
      parts[i] in ("sub_agents", "tools") for i in range(0, len(parts), 2)
  )


def _is_collection_iterable(value: Any) -> bool:
  """Returns whether `value` is a non-scalar collection iterable."""
  return isinstance(value, Iterable) and not isinstance(
      value, (str, bytes, bytearray, memoryview, Mapping, BaseModel)
  )


def _normalize_collection(
    field_name: str,
    value: Any,
    full_path: str,
    *,
    require_agents: bool,
    strict: bool,
) -> list[Any] | None:
  """Validates and copies a swept `sub_agents` or `tools` collection."""
  if not _is_collection_iterable(value):
    if not strict:
      return None
    raise ValueError(
        f"Parameter {full_path!r}: {field_name!r} override must be an"
        f" iterable, got {type(value).__name__}."
    )
  items = list(value)
  if require_agents:
    for item in items:
      if not isinstance(item, BaseAgent):
        if not strict:
          return None
        raise ValueError(
            f"Parameter {full_path!r}: all elements of 'sub_agents' must be"
            f" BaseAgent instances, got {type(item).__name__}."
        )
  return items


def _resolve_collection_candidates(
    field_name: str,
    agent: BaseAgent,
    fields: set[str],
    flat_params: Mapping[str, list[_ParamEntry]],
    existing_direct: Mapping[str, list[_ParamEntry]],
    structural_seed: Mapping[str, list[list[Any]]],
    locked_fields: Mapping[str, list[Any]] | None,
    *,
    require_agents: bool,
    strict: bool,
    include_defaults: bool = False,
) -> tuple[list[list[Any]], list[_ParamEntry]]:
  """Returns active collection candidates and valid normalized overrides."""
  if field_name not in fields:
    return [[]], []
  normalized_entries: list[_ParamEntry] = []
  if field_name in flat_params:
    for entry in flat_params[field_name]:
      normalized = _normalize_collection(
          field_name,
          entry.value,
          entry.full_path,
          require_agents=require_agents,
          strict=strict,
      )
      if normalized is not None:
        normalized_entries.append(_ParamEntry(normalized, entry.full_path))

  if strict and normalized_entries and field_name in existing_direct:
    _record_scoped_param(
        agent,
        {field_name: list(existing_direct[field_name])},
        field_name,
        normalized_entries[0],
        strict=True,
    )
  if locked_fields is not None and field_name in locked_fields:
    return [locked_fields[field_name]], normalized_entries

  active: list[list[Any]] = [entry.value for entry in normalized_entries]
  if field_name in existing_direct:
    active.extend(entry.value for entry in existing_direct[field_name])
  if not strict and field_name in structural_seed:
    active.extend(structural_seed[field_name])
  # During monotone closure, uncommitted slots retain default children alongside
  # discovered candidates so premature phantom clears cannot hide real edges.
  if include_defaults:
    default_val = getattr(agent, field_name, None)
    active.append(list(default_val) if default_val else [])
  if active:
    return active, normalized_entries
  if field_name in structural_seed:
    return structural_seed[field_name], normalized_entries
  default_val = getattr(agent, field_name, None)
  return ([list(default_val)] if default_val else [[]]), normalized_entries


def _route_child_param(
    agent: BaseAgent,
    kind: Literal["sub_agents", "tools"],
    key: str,
    entry: _ParamEntry,
    by_name: Mapping[str, Mapping[int, BaseAgent]],
    sub_by_name: Mapping[str, Mapping[int, BaseAgent]],
    children_next: _Frontier,
    *,
    strict: bool,
) -> None:
  """Routes a `sub_agents.<Name>.*` or `tools.<Name>.*` entry to its child."""
  child_name, _, rest = key.removeprefix(f"{kind}.").partition(".")
  matches = by_name.get(child_name)
  label = "sub-agent" if kind == "sub_agents" else "AgentTool agent"
  plural = "Sub-agents" if kind == "sub_agents" else "AgentTools"
  if not matches:
    if not strict:
      return
    prefix = entry.full_path.removesuffix(key)
    hint = (
        f" ({child_name!r} is in sub_agents; use"
        f" '{prefix}sub_agents.{child_name}.{rest}'.)"
        if kind == "tools"
        and len(sub_by_name.get(child_name, ())) == 1
        and rest
        else ""
    )
    raise ValueError(
        f"Parameter {entry.full_path!r}: agent {agent.name!r} has no {label}"
        f" named {child_name!r}.{hint} {plural}: {sorted(by_name) or 'none'}."
    )
  if not rest:
    if not strict:
      return
    short_label = "sub-agent" if kind == "sub_agents" else "AgentTool"
    raise ValueError(
        f"Parameter {entry.full_path!r} names {short_label} {child_name!r} but"
        " no field."
    )
  if len(matches) > 1:
    if strict:
      raise ValueError(
          f"Parameter {entry.full_path!r}: agent {agent.name!r} has multiple"
          f" {label}s named {child_name!r}; {label} names must be unique to"
          " target them by path."
      )
    for child in matches.values():
      _, child_bucket = children_next.setdefault(id(child), (child, {}))
      _record_scoped_param(child, child_bucket, rest, entry, strict=False)
    return
  child = next(iter(matches.values()))
  _, child_bucket = children_next.setdefault(id(child), (child, {}))
  _record_scoped_param(child, child_bucket, rest, entry, strict=strict)


def _dispatch_param(
    agent: BaseAgent,
    key: str,
    entry: _ParamEntry,
    fields: set[str],
    sub_by_name: Mapping[str, Mapping[int, BaseAgent]],
    tool_by_name: Mapping[str, Mapping[int, BaseAgent]],
    direct: _ParamBucket,
    children_next: _Frontier,
    *,
    strict: bool,
) -> None:
  """Dispatches a single scoped parameter entry on `agent`."""
  if key.startswith("sub_agents."):
    _route_child_param(
        agent,
        "sub_agents",
        key,
        entry,
        sub_by_name,
        sub_by_name,
        children_next,
        strict=strict,
    )
    return
  if key.startswith("tools."):
    _route_child_param(
        agent,
        "tools",
        key,
        entry,
        tool_by_name,
        sub_by_name,
        children_next,
        strict=strict,
    )
    return
  if key.startswith("generate_content_config."):
    if not strict:
      return
    if "generate_content_config" not in fields:
      raise ValueError(
          f"Parameter {entry.full_path!r}: {type(agent).__name__}"
          f" ({agent.name!r}) has no generate_content_config field."
      )
    if not key.removeprefix("generate_content_config."):
      raise ValueError(f"Parameter {entry.full_path!r} names no config field.")
    _record_scoped_param(agent, direct, key, entry, strict=strict)
    return
  if "." in key:
    if not strict:
      return
    head, _, _ = key.partition(".")
    if head in fields:
      raise ValueError(
          f"Parameter {entry.full_path!r} sets a field inside {head!r}; only"
          " 'generate_content_config.<field>', 'sub_agents.<Name>.<field>',"
          " and 'tools.<Name>.<field>' support dotted paths."
      )
    raise ValueError(
        f"Parameter {entry.full_path!r} is not valid on {agent.name!r}. Prefix"
        " child agents with 'sub_agents.' or 'tools.' and generation settings"
        " with 'generate_content_config.'."
    )
  if key not in fields:
    if not strict:
      return
    prefix = entry.full_path.removesuffix(key)
    raise ValueError(
        f"Parameter {entry.full_path!r} is not a field of"
        f" {type(agent).__name__} ({agent.name!r}); use"
        f" '{prefix}generate_content_config.{key}' for generation settings."
    )
  _record_scoped_param(agent, direct, key, entry, strict=strict)


def _partition_agent_params(
    agent: BaseAgent,
    flat_params: Mapping[str, list[_ParamEntry]],
    existing_direct: Mapping[str, list[_ParamEntry]],
    structural_seed: Mapping[str, list[list[Any]]],
    locked_fields: Mapping[str, list[Any]] | None,
    *,
    strict: bool,
    include_defaults: bool = False,
) -> tuple[_ParamBucket, _Frontier]:
  """Routes canonical parameter paths to `agent` or its child agents."""
  fields = set(type(agent).model_fields)
  constructed_ids = _mode_tool_ids(agent)
  sub_candidates, normalized_subs = _resolve_collection_candidates(
      "sub_agents",
      agent,
      fields,
      flat_params,
      existing_direct,
      structural_seed,
      locked_fields,
      require_agents=True,
      strict=strict,
      include_defaults=include_defaults,
  )
  sub_by_name = _index_children(
      child for subs in sub_candidates for child in subs
  )
  # Only exclude an agent from `tools.*` routing when every candidate
  # `sub_agents` list contains it; under `strict=True`, `sub_candidates` has
  # length 1 so this equals the exact set of `sub_agents` IDs.
  sub_ids = set.intersection(*(
      {id(child) for child in subs if isinstance(child, BaseAgent)}
      for subs in sub_candidates
  ))

  tool_candidates, normalized_tools = _resolve_collection_candidates(
      "tools",
      agent,
      fields,
      flat_params,
      existing_direct,
      structural_seed,
      locked_fields,
      require_agents=False,
      strict=strict,
      include_defaults=include_defaults,
  )
  tool_by_name = _index_children(
      tool.agent
      for tools in tool_candidates
      for tool in tools
      if isinstance(tool, AgentTool)
      and id(tool) not in constructed_ids
      and id(tool.agent) not in sub_ids
  )
  normalized_overrides = {
      "sub_agents": normalized_subs,
      "tools": normalized_tools,
  }

  direct: _ParamBucket = {}
  children_next: _Frontier = {}
  for key, entries in flat_params.items():
    if key in fields and key in normalized_overrides:
      for norm_entry in normalized_overrides[key]:
        _record_scoped_param(agent, direct, key, norm_entry, strict=strict)
      continue
    for entry in entries:
      _dispatch_param(
          agent,
          key,
          entry,
          fields,
          sub_by_name,
          tool_by_name,
          direct,
          children_next,
          strict=strict,
      )
  return direct, children_next


def _materialize_structural_values(
    flat_params: Mapping[str, Any],
) -> dict[str, Any]:
  """Materializes single-use structural iterables once across passes."""
  materialized: dict[str, Any] = {}
  for key, value in flat_params.items():
    if _is_structural_key(key) and _is_collection_iterable(value):
      materialized[key] = list(value)
    else:
      materialized[key] = value
  return materialized


def _merge_buckets(
    target_agent: BaseAgent,
    dst: _ParamBucket,
    src: Mapping[str, list[_ParamEntry]],
    *,
    strict: bool,
) -> None:
  """Merges scoped parameter entries into `dst`, checking conflicts if strict."""
  for key, entries in src.items():
    for entry in entries:
      _record_scoped_param(target_agent, dst, key, entry, strict=strict)


def _run_override_pass(
    root: BaseAgent,
    flat_params: Mapping[str, Any],
    structural_by_id: _StructuralSeedView,
    *,
    strict: bool,
    locked_by_id: _StructuralCommitView | None = None,
    include_defaults: bool = False,
) -> dict[int, _ParamBucket]:
  """Runs one BFS pass collecting direct overrides per original agent `id()`."""
  direct_by_id: dict[int, _ParamBucket] = {}
  frontier: _Frontier = {
      id(root): (
          root,
          {k: [_ParamEntry(v, k)] for k, v in flat_params.items()},
      )
  }
  while frontier:
    next_frontier: _Frontier = {}
    for agent_id, (agent, scoped_params) in frontier.items():
      existing_direct = direct_by_id.setdefault(agent_id, {})
      locked_fields = (
          None if locked_by_id is None else locked_by_id.get(agent_id, {})
      )
      direct, children_next = _partition_agent_params(
          agent,
          scoped_params,
          existing_direct,
          structural_by_id.get(agent_id, {}),
          locked_fields,
          strict=strict,
          include_defaults=include_defaults,
      )
      _merge_buckets(agent, existing_direct, direct, strict=strict)
      for child_id, (child, child_params) in children_next.items():
        _, bucket = next_frontier.setdefault(child_id, (child, {}))
        _merge_buckets(child, bucket, child_params, strict=strict)
    frontier = next_frontier
  return direct_by_id


def _structural_signature(
    structural_by_id: _StructuralSeedView,
) -> _StructuralSig:
  """Returns an element-identity signature for convergence checks."""
  return {
      agent_id: {
          key: frozenset(
              tuple(id(item) for item in items) for items in candidates
          )
          for key, candidates in updates.items()
      }
      for agent_id, updates in structural_by_id.items()
  }


def _extract_structural_candidates(
    direct_by_id: Mapping[int, _ParamBucket],
) -> _StructuralSeed:
  """Extracts `sub_agents`/`tools` candidate lists from a BFS pass result."""
  return {
      agent_id: {
          key: [entry.value for entry in entries]
          for key, entries in updates.items()
          if key in ("sub_agents", "tools")
      }
      for agent_id, updates in direct_by_id.items()
      if "sub_agents" in updates or "tools" in updates
  }


def _to_seed_map(committed: _StructuralCommitView) -> _StructuralSeed:
  """Wraps single-list structural commitments into candidate-list format."""
  return {
      agent_id: {key: [val] for key, val in updates.items()}
      for agent_id, updates in committed.items()
  }


def _is_strict_structural_fixed_point(
    root: BaseAgent,
    structural_params: Mapping[str, Any],
    seed: _StructuralSeedView,
) -> bool:
  """Returns whether `seed` is an exact, conflict-free strict fixed point."""
  try:
    checked = _run_override_pass(root, structural_params, seed, strict=True)
  except ValueError:
    return False
  return _structural_signature(
      _extract_structural_candidates(checked)
  ) == _structural_signature(seed)


def _monotone_commit_structural_overrides(
    root: BaseAgent,
    structural_params: Mapping[str, Any],
    initial_committed: _StructuralCommitView | None = None,
    initial_keys: Iterable[str] = (),
) -> tuple[_StructuralCommit, set[str], _KeyTargets]:
  """Commits unambiguous structural overrides via monotone closure rounds.

  Keeping default children active for uncommitted slots ensures any valid
  acyclic override reaches its true target; any key resolving to a single
  `(agent_id, field)` across the full closure cannot be a phantom and is
  safely locked before the next round.
  """
  committed: _StructuralCommit = {
      agent_id: dict(updates)
      for agent_id, updates in (initial_committed or {}).items()
  }
  committed_keys: set[str] = set(initial_keys)
  key_targets: _KeyTargets = {}
  for _ in range(len(structural_params) + 1):
    closure = _to_seed_map(committed)
    key_targets = {}
    for _ in range(len(structural_params) + 2):
      pass_direct = _run_override_pass(
          root,
          structural_params,
          closure,
          strict=False,
          locked_by_id=committed,
          include_defaults=True,
      )
      next_closure: _StructuralSeed = {
          agent_id: {key: list(cands) for key, cands in updates.items()}
          for agent_id, updates in closure.items()
      }
      seen_ids: dict[tuple[int, str], set[tuple[int, ...]]] = {
          (agent_id, key): {tuple(id(item) for item in c) for c in cands}
          for agent_id, updates in next_closure.items()
          for key, cands in updates.items()
      }
      key_targets = {}
      for agent_id, updates in pass_direct.items():
        for key, entries in updates.items():
          if key not in ("sub_agents", "tools"):
            continue
          bucket = next_closure.setdefault(agent_id, {}).setdefault(key, [])
          slot_seen = seen_ids.setdefault((agent_id, key), set())
          for entry in entries:
            key_targets.setdefault(entry.full_path, {})[
                (agent_id, key)
            ] = entry.value
            if key not in committed.get(agent_id, {}):
              cand_sig = tuple(id(item) for item in entry.value)
              if cand_sig not in slot_seen:
                slot_seen.add(cand_sig)
                bucket.append(entry.value)
      if _structural_signature(next_closure) == _structural_signature(closure):
        break
      closure = next_closure

    progressed = False
    for full_path, targets in key_targets.items():
      if full_path in committed_keys or len(targets) != 1:
        continue
      (agent_id, field_name), value = next(iter(targets.items()))
      if field_name in committed.get(agent_id, {}):
        continue
      committed.setdefault(agent_id, {})[field_name] = value
      committed_keys.add(full_path)
      progressed = True
    if not progressed:
      break
  return committed, committed_keys, key_targets


def _search_stalled_structural_fixed_point(
    root: BaseAgent,
    structural_params: Mapping[str, Any],
    committed: _StructuralCommitView,
    committed_keys: set[str],
    key_targets: _KeyTargetsView,
) -> _StructuralSeed | None:
  """Resolves mutual-phantom deadlocks via bounded deterministic search.

  When two or more overrides mutually shadow each other's paths with
  same-named replacements, each key sees >1 target in monotone closure. A
  bounded DFS branches on the narrowest stalled key and only accepts a
  solution when the full search proves it is the unique strict fixed point.
  """
  solutions: list[_StructuralSeed] = []
  seen_sigs: list[_StructuralSig] = []
  remaining_budget = 64
  budget_exhausted = False

  def _dfs(
      cur_committed: _StructuralCommitView,
      cur_keys: set[str],
      cur_targets: _KeyTargetsView,
  ) -> None:
    nonlocal remaining_budget, budget_exhausted
    if len(solutions) > 1:
      return
    if remaining_budget <= 0:
      budget_exhausted = True
      return
    remaining_budget -= 1
    stalled = [
        (full_path, targets)
        for full_path, targets in sorted(cur_targets.items())
        if full_path not in cur_keys and len(targets) > 1
    ]
    if not stalled:
      seed = _to_seed_map(cur_committed)
      if _is_strict_structural_fixed_point(root, structural_params, seed):
        sig = _structural_signature(seed)
        if sig not in seen_sigs:
          seen_sigs.append(sig)
          solutions.append(seed)
      return
    branch_key, targets = min(stalled, key=lambda item: (len(item[1]), item[0]))
    for (agent_id, field_name), value in targets.items():
      if len(solutions) > 1:
        break
      if remaining_budget <= 0:
        budget_exhausted = True
        break
      if field_name in cur_committed.get(agent_id, {}):
        continue
      next_committed = {aid: dict(upd) for aid, upd in cur_committed.items()}
      next_committed.setdefault(agent_id, {})[field_name] = value
      sub_committed, sub_keys, sub_targets = (
          _monotone_commit_structural_overrides(
              root, structural_params, next_committed, cur_keys | {branch_key}
          )
      )
      _dfs(sub_committed, sub_keys, sub_targets)

  _dfs(committed, committed_keys, key_targets)
  if len(solutions) > 1:
    raise ValueError(
        "Ambiguous circular sub_agents/tools override dependency detected while"
        " resolving parameter paths."
    )
  if budget_exhausted:
    raise ValueError(
        "Circular or ambiguous sub_agents/tools override dependency exceeded"
        " search budget while resolving parameter paths."
    )
  if len(solutions) == 1:
    return solutions[0]
  return None


def _converge_structural_seed(
    root: BaseAgent,
    structural_params: Mapping[str, Any],
) -> _StructuralSeed:
  """Resolves structural overrides to a candidate fixed-point seed."""
  committed, committed_keys, key_targets = (
      _monotone_commit_structural_overrides(root, structural_params)
  )
  seed = _to_seed_map(committed)
  if _is_strict_structural_fixed_point(root, structural_params, seed):
    return seed
  if any(
      k not in committed_keys and len(t) > 1 for k, t in key_targets.items()
  ):
    searched = _search_stalled_structural_fixed_point(
        root, structural_params, committed, committed_keys, key_targets
    )
    if searched is not None:
      return searched

  # Fall back to non-default fixed-point iteration to prune unreachable
  # commitments cleanly (for exact missing-child diagnostics) or detect cycles.
  structural_by_id = seed
  max_passes = 2 * len(structural_params) + 2
  for _ in range(max_passes):
    pass_direct = _run_override_pass(
        root, structural_params, structural_by_id, strict=False
    )
    next_structural = _extract_structural_candidates(pass_direct)
    if _structural_signature(next_structural) == _structural_signature(
        structural_by_id
    ):
      structural_by_id = next_structural
      break
    structural_by_id = next_structural
  else:
    raise ValueError(
        "Circular sub_agents/tools override dependency detected while resolving"
        " parameter paths."
    )
  return {
      agent_id: {key: [candidates[0]] for key, candidates in updates.items()}
      for agent_id, updates in structural_by_id.items()
  }


def _collect_agent_overrides(
    root: BaseAgent,
    flat_params: Mapping[str, Any],
) -> dict[int, dict[str, Any]]:
  """Validates and collects direct overrides per original agent `id()`."""
  resolved_params = _materialize_structural_values(flat_params)
  structural_params = {
      k: v for k, v in resolved_params.items() if _is_structural_key(k)
  }
  converged_seed = (
      _converge_structural_seed(root, structural_params)
      if structural_params
      else {}
  )
  final_scoped = _run_override_pass(
      root, resolved_params, converged_seed, strict=True
  )
  # Re-verify strict fixed-point invariance: if a multi-candidate fallback seed
  # shifted under `strict=True`, re-run against the actual structural result so
  # conflicts or dangling targets are never silently dropped.
  final_structural = _extract_structural_candidates(final_scoped)
  if _structural_signature(final_structural) != _structural_signature(
      converged_seed
  ):
    final_scoped = _run_override_pass(
        root, resolved_params, final_structural, strict=True
    )
    recheck_structural = _extract_structural_candidates(final_scoped)
    if _structural_signature(recheck_structural) != _structural_signature(
        final_structural
    ):
      raise ValueError(
          "Conflicting or circular sub_agents/tools overrides detected while"
          " resolving parameter paths."
      )
  return {
      agent_id: {key: entries[0].value for key, entries in updates.items()}
      for agent_id, updates in final_scoped.items()
  }


def _expand_dotted_mapping(flat_params: Mapping[str, Any]) -> dict[str, Any]:
  """Expands dotted `GenerateContentConfig` sub-paths into nested dicts."""
  nested: dict[str, Any] = {}
  leaf_paths: set[str] = set()
  for key in sorted(flat_params, key=lambda path: path.count(".")):
    cursor = nested
    parts = key.split(".")
    for depth, part in enumerate(parts[:-1]):
      prefix = ".".join(parts[: depth + 1])
      if prefix in leaf_paths:
        raise ValueError(
            f"Parameter 'generate_content_config.{key}' sets a field inside"
            f" 'generate_content_config.{prefix}', which the grid also sets"
            " as a whole."
        )
      cursor = cursor.setdefault(part, {})
    value = flat_params[key]
    cursor[parts[-1]] = (
        _copy_mapping(value) if isinstance(value, Mapping) else value
    )
    leaf_paths.add(key)
  return nested


def _resolve_field_name(model_cls: type[BaseModel], key: str) -> str:
  """Maps a Pydantic field alias (such as camelCase) to its field name."""
  if key in model_cls.model_fields:
    return key
  for name, field_info in model_cls.model_fields.items():
    if field_info.alias == key:
      return name
  return key


def _merge_nested_value(current: Any, override: Any, prefix: str) -> Any:
  """Recursively merges a mapping override onto a BaseModel or Mapping."""
  if not isinstance(override, Mapping):
    return override
  if isinstance(current, BaseModel):
    model_cls = type(current)
    merged = {name: getattr(current, name) for name in current.model_fields_set}
    seen: set[str] = set()
    for raw_key, sub_value in override.items():
      key = _resolve_field_name(model_cls, raw_key)
      if key in seen:
        raise ValueError(
            f"Duplicate override for 'generate_content_config.{prefix}{key}'"
            " via both field name and alias."
        )
      seen.add(key)
      merged[key] = _merge_nested_value(
          merged.get(key), sub_value, f"{prefix}{key}."
      )
    return merged
  if isinstance(current, Mapping):
    merged = dict(current)
    for key, sub_value in override.items():
      merged[key] = _merge_nested_value(
          merged.get(key), sub_value, f"{prefix}{key}."
      )
    return merged
  return _copy_mapping(override)


def _merge_http_options(
    current: Any, override: Any
) -> types.HttpOptions | None:
  """Merges an HttpOptions override while keeping live client objects."""
  if override is None or isinstance(override, types.HttpOptions):
    return override
  if not isinstance(override, Mapping):
    return types.GenerateContentConfig.model_validate(
        {"http_options": override}
    ).http_options
  if not isinstance(current, types.HttpOptions):
    return types.HttpOptions.model_validate(_copy_mapping(override))
  merged: dict[str, Any] = {}
  for raw_key, sub_value in override.items():
    key = _resolve_field_name(types.HttpOptions, raw_key)
    if key in merged:
      raise ValueError(
          "Duplicate override for"
          f" 'generate_content_config.http_options.{key}' via both field name"
          " and alias."
      )
    merged[key] = _merge_nested_value(
        getattr(current, key, None), sub_value, f"http_options.{key}."
    )
  validated = types.HttpOptions.model_validate(merged)
  http_updates = {
      name: getattr(validated, name) for name in validated.model_fields_set
  }
  return copy_http_options(current).model_copy(update=http_updates)


def _copy_generate_content_config(
    config: types.GenerateContentConfig,
    update: Mapping[str, Any] | None = None,
) -> types.GenerateContentConfig:
  """Deep-copies config while keeping live clients on http_options."""
  updates = dict(update) if update else {}
  has_http_update = "http_options" in updates
  raw_http = updates.pop("http_options", config.http_options)
  had_http_field = has_http_update or "http_options" in config.model_fields_set
  updates["http_options"] = None
  copied = config.model_copy(update=updates).model_copy(deep=True)
  if isinstance(raw_http, types.HttpOptions):
    copied.http_options = copy_http_options(raw_http)
  elif has_http_update:
    copied.http_options = raw_http
  elif not had_http_field:
    copied.model_fields_set.discard("http_options")
  return copied


def _validate_agent_config(
    agent: BaseAgent,
    config: types.GenerateContentConfig | None,
) -> None:
  """Runs the agent class's generate_content_config validator when present."""
  if config is None:
    return
  validator = getattr(type(agent), "validate_generate_content_config", None)
  if callable(validator):
    validator(config)


def _copy_builtin_planner(
    planner: BuiltInPlanner,
    thinking_config: types.ThinkingConfig | None = None,
) -> BuiltInPlanner:
  """Copies a BuiltInPlanner subclass with an isolated thinking_config."""
  copied = copy.copy(planner)
  target = (
      planner.thinking_config if thinking_config is None else thinking_config
  )
  if target is not None:
    copied.thinking_config = target.model_copy(deep=True)
  return copied


def _sync_builtin_planner(
    agent: BaseAgent,
    update_dict: dict[str, Any],
    final_config: types.GenerateContentConfig | None,
) -> None:
  """Keeps BuiltInPlanner.thinking_config aligned with a swept config."""
  if "planner" not in type(agent).model_fields:
    return
  planner = getattr(agent, "planner", None)
  if "planner" in update_dict or not isinstance(planner, BuiltInPlanner):
    return
  thinking = None if final_config is None else final_config.thinking_config
  update_dict["planner"] = (
      None if thinking is None else _copy_builtin_planner(planner, thinking)
  )


def _apply_generate_content_config(
    agent: BaseAgent,
    update_dict: dict[str, Any],
) -> None:
  """Applies whole or dotted `generate_content_config` updates on `agent`."""
  if "generate_content_config" not in type(agent).model_fields:
    return
  dotted = {
      key.removeprefix("generate_content_config."): update_dict.pop(key)
      for key in list(update_dict)
      if key.startswith("generate_content_config.")
  }
  has_whole = "generate_content_config" in update_dict
  if has_whole and dotted:
    raise ValueError(
        "Cannot set both 'generate_content_config' as a whole and"
        f" 'generate_content_config.{next(iter(dotted))}' in the same grid."
    )

  base = getattr(agent, "generate_content_config", None)
  config_cls = (
      type(base)
      if isinstance(base, types.GenerateContentConfig)
      else types.GenerateContentConfig
  )
  if has_whole:
    swept = update_dict["generate_content_config"]
    if swept is None:
      final_config = None
    elif isinstance(swept, types.GenerateContentConfig):
      final_config = _copy_generate_content_config(swept)
    else:
      payload = _copy_mapping(swept) if isinstance(swept, Mapping) else swept
      final_config = _copy_generate_content_config(
          config_cls.model_validate(payload)
      )
    _validate_agent_config(agent, final_config)
    update_dict["generate_content_config"] = final_config
    _sync_builtin_planner(agent, update_dict, final_config)
    return

  if not dotted:
    update_dict["generate_content_config"] = (
        None if base is None else _copy_generate_content_config(base)
    )
    return

  planner = (
      getattr(agent, "planner", None)
      if "planner" in type(agent).model_fields
      else None
  )
  planner_tc = (
      planner.thinking_config if isinstance(planner, BuiltInPlanner) else None
  )
  updates = _expand_dotted_mapping(dotted)
  merged: dict[str, Any] = {}
  has_http_update = False
  merged_http: types.HttpOptions | None = None
  for raw_key, value in updates.items():
    key = _resolve_field_name(config_cls, raw_key)
    if key == "http_options":
      if has_http_update:
        raise ValueError(
            "Duplicate override for 'generate_content_config.http_options' via"
            " both field name and alias."
        )
      has_http_update = True
      merged_http = _merge_http_options(
          getattr(base, "http_options", None), value
      )
      continue
    if key in merged:
      raise ValueError(
          f"Duplicate override for 'generate_content_config.{key}' via both"
          " field name and alias."
      )
    current = getattr(base, key, None)
    if (
        key == "thinking_config"
        and planner_tc is not None
        and "planner" not in update_dict
    ):
      current = planner_tc
    merged[key] = _merge_nested_value(current, value, f"{key}.")

  seed = (
      {
          name: getattr(base, name)
          for name in base.model_fields_set
          if name != "http_options"
      }
      if isinstance(base, types.GenerateContentConfig)
      else {}
  )
  validated = config_cls.model_validate({**seed, **merged})
  config_updates: dict[str, Any] = {
      name: getattr(validated, name) for name in validated.model_fields_set
  }
  if has_http_update:
    config_updates["http_options"] = merged_http
  final_config = (
      _copy_generate_content_config(
          validated,
          update={"http_options": merged_http} if has_http_update else None,
      )
      if base is None
      else _copy_generate_content_config(base, update=config_updates)
  )
  _validate_agent_config(agent, final_config)
  update_dict["generate_content_config"] = final_config
  if "thinking_config" in merged:
    _sync_builtin_planner(agent, update_dict, final_config)


def _copy_agent_tool(tool: AgentTool, cloned_agent: BaseAgent) -> AgentTool:
  """Copies an AgentTool around `cloned_agent` and keeps metadata in sync."""
  orig_agent = tool.agent
  cloned_tool = copy.copy(tool)
  cloned_tool.agent = cloned_agent
  if cloned_tool.name == orig_agent.name:
    cloned_tool.name = cloned_agent.name
  if cloned_tool.description == orig_agent.description:
    cloned_tool.description = cloned_agent.description
  return cloned_tool


def _clone_sub_agents(
    agent: BaseAgent,
    update_dict: dict[str, Any],
    direct_by_id: Mapping[int, dict[str, Any]],
    memo: dict[int, BaseAgent],
    in_progress: set[int],
    sub_agent_owners: dict[int, BaseAgent],
) -> None:
  """Clones `sub_agents` for `agent` and enforces single-parent ownership."""
  # Clone children even when `sub_agents` itself is swept: cloning re-parents
  # them, which must never touch the caller's agents or another candidate's.
  has_override = "sub_agents" in update_dict
  sub_agents = update_dict["sub_agents"] if has_override else agent.sub_agents
  if not sub_agents:
    if has_override:
      update_dict["sub_agents"] = []
    return
  cloned_subs: list[BaseAgent] = []
  for child in sub_agents:
    child_id = id(child)
    prev_owner = sub_agent_owners.get(child_id)
    if prev_owner is not None:
      if prev_owner is agent:
        raise ValueError(
            f"Agent {child.name!r} appears multiple times in sub_agents of"
            f" {agent.name!r}; each sub-agent must appear only once."
        )
      raise ValueError(
          f"Agent {child.name!r} appears in sub_agents of both"
          f" {prev_owner.name!r} and {agent.name!r}; each sub-agent must have"
          " a single parent. Use AgentTool to share an agent across branches."
      )
    sub_agent_owners[child_id] = agent
    cloned_subs.append(
        _clone_agent_with_memo(
            child, direct_by_id, memo, in_progress, sub_agent_owners
        )
    )
  update_dict["sub_agents"] = cloned_subs


def _clone_agent_tools(
    agent: BaseAgent,
    update_dict: dict[str, Any],
    direct_by_id: Mapping[int, dict[str, Any]],
    memo: dict[int, BaseAgent],
    in_progress: set[int],
    sub_agent_owners: dict[int, BaseAgent],
) -> None:
  """Clones user-configured `AgentTool` entries inside `agent.tools`."""
  if "tools" not in type(agent).model_fields:
    return
  has_override = "tools" in update_dict
  tools = (
      update_dict["tools"] if has_override else getattr(agent, "tools", None)
  ) or []
  constructed_ids = _mode_tool_ids(agent)
  if not any(
      isinstance(tool, AgentTool) and id(tool) not in constructed_ids
      for tool in tools
  ):
    if has_override:
      update_dict["tools"] = list(tools)
    return
  new_tools: list[Any] = []
  for tool in tools:
    if (
        not isinstance(tool, AgentTool)
        or id(tool) in constructed_ids
        or not isinstance(tool.agent, BaseAgent)
    ):
      new_tools.append(tool)
    else:
      cloned_child = _clone_agent_with_memo(
          tool.agent, direct_by_id, memo, in_progress, sub_agent_owners
      )
      new_tools.append(_copy_agent_tool(tool, cloned_child))
  update_dict["tools"] = new_tools


def _clone_agent_with_memo(
    agent: BaseAgent,
    direct_by_id: Mapping[int, dict[str, Any]],
    memo: dict[int, BaseAgent],
    in_progress: set[int],
    sub_agent_owners: dict[int, BaseAgent],
) -> BaseAgent:
  """Clones `agent` and its descendants once per original agent `id()`."""
  agent_id = id(agent)
  if agent_id in memo:
    return memo[agent_id]
  if agent_id in in_progress:
    raise ValueError(
        f"Cycle detected while cloning agent {agent.name!r}; circular"
        " sub_agents/AgentTool references cannot be cloned."
    )
  in_progress.add(agent_id)
  try:
    update_dict = dict(direct_by_id.get(agent_id, ()))
    fields = type(agent).model_fields

    if "model" in fields:
      raw_model = update_dict.get("model", getattr(agent, "model", None))
      if isinstance(raw_model, BaseModel):
        cloned_llm = raw_model.model_copy()
        if hasattr(cloned_llm, "_additional_args"):
          cloned_llm._additional_args = dict(cloned_llm._additional_args)
        update_dict["model"] = cloned_llm

    _clone_sub_agents(
        agent, update_dict, direct_by_id, memo, in_progress, sub_agent_owners
    )
    _clone_agent_tools(
        agent, update_dict, direct_by_id, memo, in_progress, sub_agent_owners
    )
    _apply_generate_content_config(agent, update_dict)

    if "planner" in fields:
      planner = update_dict.get("planner", getattr(agent, "planner", None))
      if isinstance(planner, BuiltInPlanner):
        update_dict["planner"] = _copy_builtin_planner(planner)

    cloned = agent.clone(update=update_dict)
    memo[agent_id] = cloned
    return cloned
  finally:
    in_progress.discard(agent_id)


def clone_agent_with_params(
    agent: BaseAgent,
    flat_params: Mapping[str, Any],
) -> BaseAgent:
  """Clones `agent` and its descendants with `flat_params` applied."""
  direct_by_id = _collect_agent_overrides(agent, flat_params)
  return _clone_agent_with_memo(agent, direct_by_id, {}, set(), {})
