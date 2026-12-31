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

"""Utilities for ADK workflow rehydration."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from dataclasses import field
import itertools
import json
import logging
from types import UnionType
import typing
from typing import Any
from typing import TYPE_CHECKING

from google.genai import types
from pydantic import TypeAdapter
from pydantic import ValidationError

from ...events._branch_path import _BranchPath
from ...events._interrupts import extract_event_interrupt_ids
from ...events._node_path_builder import NodePathBuilder
from ...events.event import Event
from ...flows.llm_flows.tools._functions import collect_function_call_ids
from ...utils._function_call_names import CLIENT_FUNCTION_CALL_NAMES
from ...utils._function_call_names import REQUEST_INPUT_FUNCTION_CALL_NAME
from ...utils._function_call_names import WORKFLOW_AUTH_INTERRUPT_PREFIX
from ...utils._schema_utils import _strip_json_code_fence
from ...utils._schema_utils import is_type_schema
from ...utils._schema_utils import schema_to_json_schema
from .._errors import WorkflowDataError

if TYPE_CHECKING:
  from .._base_node import BaseNode
  from .._graph import RouteValue

logger = logging.getLogger('google_adk.' + __name__)

_RESULT_KEY = 'result'


@dataclass
class ChildScanState:
  """State accumulated for a child node during event scanning.

  Every field starts empty and is filled in as the scan walks the event list,
  so a field still at its default means no event carried that piece of state.
  """

  run_id: str | None = None
  """The child's run id, or None when the scan only knows its owner key."""

  output: Any = None
  """The last output the child emitted, or None if it emitted none.

  None is also written when a later event shows the child paused mid-run, so
  "emitted nothing" and "emitted None" are the same state here.
  """

  error_code: str | None = None
  """The child's last error code, or None once it produced a result."""

  route: RouteValue | list[RouteValue] | None = None
  """The route the child picked, or None if it picked none."""

  branch: str | None = None
  """The branch seen on the child's own non-claimed events, if any."""

  isolation_scope: str | None = None
  """The isolation scope seen on the child's events, if any."""

  transfer_to_agent: str | None = None
  """The agent the child asked to transfer to, or None if it asked for none."""

  interrupt_ids: set[str] = field(default_factory=set)
  """Every unsealed interrupt the child raised."""

  resolved_ids: set[str] = field(default_factory=set)
  """The subset of ``interrupt_ids`` a user response has come back for."""

  resolved_responses: dict[str, Any] = field(default_factory=dict)
  """Responses keyed by interrupt id, for the ids in ``resolved_ids``."""

  finished_after_resume: bool = False
  """Whether the child emitted a direct completion event since its last answer (or start)."""

  delegated_output_path: str | None = None
  """Node path that emitted the current delegated ``output``, if any.

  A use_as_output child's output event is stamped ``output_for`` its parent
  before the child's outcome is known. Recording which delegate produced
  the current output lets a later error from that delegate void it: a
  failed child's partial output must not replay as the parent's result.
  Cleared whenever a direct output replaces the delegated one.
  """

  def clear_output(self) -> None:
    """Drops the recorded output and its provenance."""
    self.output = None
    self.delegated_output_path = None


# Temporary backward-compatibility alias; remove once callers migrate.
_ChildScanState = ChildScanState


def _wrap_response(value: Any) -> dict[str, Any]:
  """Wraps a value into a dict suitable for FunctionResponse.response.

  If the value is already a dict, returns it as-is.
  Otherwise wraps as ``{"result": value}``.
  """
  if isinstance(value, dict):
    return value
  return {_RESULT_KEY: value}


def _unwrap_response(data: Any, *, parse_json: bool = True) -> Any:
  """Unwraps a FunctionResponse dict to the original value.

  If ``data`` is a dict with exactly one key ``"result"``, extracts the
  value.  String values are JSON-parsed when possible (the web frontend
  wraps user text as ``{"result": text}`` without parsing), unless
  ``parse_json`` is False.

  Otherwise returns ``data`` unchanged.

  When a ``RequestInput`` object schema declares its own ``result`` field,
  resume (``_reconstruct_node_states``) keeps ``{"result": value}`` as the
  answer itself, with one exception: a text value that parses to an object is
  taken as the whole answer. When ``result`` is a string field, that object
  must also be non-empty with only schema fields as keys. So when the only
  property is a string ``result``, the text
  ``'{"result": "x"}'`` resolves to ``{"result": "x"}``, while ``'{"a": 1}'``,
  ``'{}'``, ``'[1, 2]'`` or ``'plain'`` stay the literal value of ``result``.
  This precedence is intended: the CLI and web clients wrap typed text as
  ``{"result": text}``, and unwrapping is how a structured answer typed by a
  user reaches the node. Text that is itself a valid answer is therefore
  always unwrapped.
  """
  if isinstance(data, dict) and len(data) == 1 and _RESULT_KEY in data:
    value = data[_RESULT_KEY]
    if isinstance(value, str) and parse_json:
      try:
        value = json.loads(value)
      except (json.JSONDecodeError, ValueError):
        pass
      return value
    return value
  return data


def _schema_type_names(node: object) -> set[str] | None:
  """Returns lowercased JSON Schema type names from ``node``, or None."""
  if not isinstance(node, dict):
    return None
  raw = node.get('type')
  if isinstance(raw, str):
    return {raw.lower()}
  if isinstance(raw, list) and raw and all(isinstance(t, str) for t in raw):
    return {t.lower() for t in raw}
  return None


def _schema_expects_text(schema: Any) -> bool:
  """Whether a JSON schema accepts only strings (or null).

  Text answers for such a schema are kept as typed: JSON-parsing them would
  turn "94103" into an int and "true" into a bool, which the schema rejects.
  """
  if not isinstance(schema, dict):
    return False
  direct_types = _schema_type_names(schema)
  if direct_types is not None:
    return 'string' in direct_types and direct_types <= {'string', 'null'}
  options = schema.get('anyOf') or schema.get('oneOf')
  if isinstance(options, list) and options:
    option_types: set[str] = set()
    for option in options:
      names = _schema_type_names(option)
      if not names:
        return False
      option_types.update(names)
    return 'string' in option_types and option_types <= {'string', 'null'}
  return False


def _is_object_answer(value: Any, schema: dict[str, Any]) -> bool:
  """Whether text parsed to ``value`` is the whole answer for ``schema``."""
  if not isinstance(value, dict):
    return False
  if not _schema_expects_text(schema['properties'][_RESULT_KEY]):
    return True
  return bool(value) and value.keys() <= schema['properties'].keys()


def _extract_schema_from_event(event: Event, interrupt_id: str) -> Any | None:
  """Extracts the response schema from an event if it's a RequestInput call."""
  if not event.content or not event.content.parts:
    return None

  for part in event.content.parts:
    fc = part.function_call
    if (
        fc
        and fc.name == REQUEST_INPUT_FUNCTION_CALL_NAME
        and fc.id == interrupt_id
        and fc.args is not None
    ):
      return fc.args.get('response_schema')

  return None


def _is_bytes_hint(hint: object) -> bool:
  """Returns whether the hint is ``bytes`` or ``Optional[bytes]``."""
  if typing.get_origin(hint) in (typing.Union, UnionType):
    non_none = [a for a in typing.get_args(hint) if a is not type(None)]
    hint = non_none[0] if len(non_none) == 1 else None
  return hint is bytes


def _declares_bytes_output(node: BaseNode) -> bool:
  """Returns whether the node declares its output as ``bytes``."""
  from .._function_node import _GENERATOR_ORIGINS
  from .._function_node import FunctionNode

  if _is_bytes_hint(node.output_schema):
    return True
  if not isinstance(node, FunctionNode):
    return False
  return_hint = node._type_hints.get('return')
  if typing.get_origin(return_hint) in _GENERATOR_ORIGINS:
    return_hint = next(iter(typing.get_args(return_hint)), None)
  return _is_bytes_hint(return_hint)


def _process_rehydrated_output(node: BaseNode, output: object) -> object:
  """Process rehydrated output from event.content using the node's output schema.

  Protects type consistency between fresh runs and rehydrated runs by
  properly respecting output schemas, handling model reasoning thought
  blocks, and ensuring raw strings are returned when no output schema is
  configured.
  """
  if not isinstance(output, types.Content):
    # Persisted sessions store bytes in Event.output as URL-safe base64 text.
    if isinstance(output, str) and _declares_bytes_output(node):
      try:
        return base64.b64decode(output, altchars=b'-_', validate=True)
      except ValueError:
        return output
    return output

  from google.adk.utils.content_utils import extract_text_from_content

  text = extract_text_from_content(output).strip()

  if not text:
    return None

  schema = node.output_schema
  if schema:
    if schema is str:
      return text
    if not is_type_schema(schema):
      if _schema_expects_text(schema_to_json_schema(schema)):
        return text
      # Match LlmAgent's validate_schema, which JSON-parses dict/Schema outputs.
      text = _strip_json_code_fence(text)
      try:
        return json.loads(text)
      except ValueError:
        return text
    # The live path strips the fence in validate_schema; replay must match.
    text = _strip_json_code_fence(text)
    try:
      validated = TypeAdapter(schema).validate_json(text)
      return node._to_serializable(validated)
    except ValidationError as e:
      # Fallback to unvalidated JSON parsing on validation failure
      # to prevent blocking resumption on schema drift.
      try:
        parsed = json.loads(text)
        logger.warning(
            'Validation failed for rehydrated output against schema: %s. '
            'Falling back to unvalidated JSON output to allow resumption.',
            e,
        )
        return parsed
      except ValueError:
        raise WorkflowDataError(
            f'Validation failed for rehydrated output against schema: {e}'
        ) from e
  else:
    return text


def _validate_resume_response(response_data: object, schema: object) -> object:
  """Validates and coerces resume response data against a schema.

  Args:
    response_data: The data to validate.
    schema: The JSON Schema recorded on the stored request_input call. Anything
      else is skipped: the stored schema is JSON, never a Python type.

  Returns:
    The validated and coerced data.
  """
  if schema is None:
    return response_data

  # If it's a JSON Schema dict, map type to Python type for TypeAdapter
  if isinstance(schema, dict):
    type_str = schema.get('type')

    type_mapping: dict[str, type[Any]] = {
        'integer': int,
        'number': float,
        'string': str,
        'boolean': bool,
        'array': list,
        'object': dict,
    }

    # Special handling for object schemas with properties
    if type_str == 'object' and 'properties' in schema:
      from pydantic import create_model

      properties = schema['properties']
      required = schema.get('required', [])

      fields: dict[str, Any] = {}
      no_default: set[str] = set()
      for prop_name, prop_schema in properties.items():
        prop_type_str = prop_schema.get('type')
        prop_type = (
            type_mapping.get(prop_type_str, Any)
            if isinstance(prop_type_str, str)
            else Any
        )

        if 'default' not in prop_schema:
          no_default.add(prop_name)

        if prop_name in required:
          fields[prop_name] = (prop_type, ...)
        else:
          fields[prop_name] = (
              prop_type | None,
              prop_schema.get('default'),
          )

      try:
        DynamicModel = create_model(  # pylint: disable=invalid-name
            'DynamicModel', **fields
        )
        # Validate and return as dict
        model_instance = TypeAdapter(DynamicModel).validate_python(
            response_data
        )
        # An omitted field with no schema default (e.g. a default_factory) is
        # left out so the next node's model fills it in instead of seeing None.
        return model_instance.model_dump(
            exclude=no_default - model_instance.model_fields_set
        )
      except ValidationError as e:
        raise WorkflowDataError(
            f'Validation failed for object schema: {e}'
        ) from e

    mapped_type = (
        type_mapping.get(type_str) if isinstance(type_str, str) else None
    )
    if mapped_type:
      try:
        return TypeAdapter(mapped_type).validate_python(response_data)
      except ValidationError as e:
        raise WorkflowDataError(
            f'Failed to coerce data to {type_str}: {e}'
        ) from e

    # Fallback: skip validation for complex schemas (similar to base node)
    return response_data

  logger.warning(
      'Skipping validation of resume response: %r is not a JSON Schema.',
      schema,
  )
  return response_data


def is_user_reply(event: Event) -> bool:
  """A synthetic error response is a seal even when authored by the user."""
  return event.author == 'user' and event.error_code is None


_PATH_PREFIXES = (WORKFLOW_AUTH_INTERRUPT_PREFIX, 'wf_tool_confirmation:')


def _owned_interrupt_ids(event: Event) -> set[str]:
  """Only the path encoded in a workflow auth or confirmation ID may emit it."""
  path = event.node_info.path if event.node_info else None
  return {
      fid
      for fid in extract_event_interrupt_ids(event)
      if not fid.startswith(_PATH_PREFIXES)
      or (path and fid.partition(':')[2] == path)
  }


@dataclass
class _Interrupt:
  # A scan may group several emitters under a single direct child. Keep each
  # source until sealed, so that its schema cannot outlive the emitter.
  sources: dict[str, dict[str, Event]] = field(default_factory=dict)
  answered_by: typing.Literal['direct', 'branch'] | None = None


@dataclass
class InterruptReply:
  interrupt_id: str
  owner: str
  source: Event
  response: types.FunctionResponse


class InterruptTracker:
  """Matches replies and seals in event order for one view of the history.

  The index uses full node paths as owners; scoped scans use child keys.
  Answering retires a wait for branch matching, but direct updates still belong
  to the same call until a new emission replaces it.
  """

  def __init__(self) -> None:
    self._calls: dict[tuple[str, str], _Interrupt] = {}
    self._latest: dict[str, _Interrupt] = {}

  def _lookup(self, event: Event, fid: str) -> _Interrupt | None:
    return self._calls.get((event.invocation_id, fid)) or self._latest.get(fid)

  def record(
      self, event: Event, owner: str | None
  ) -> tuple[set[str], list[str]]:
    """Returns owned IDs and previous owners whose answers they supersede."""
    ids = _owned_interrupt_ids(event)
    replaced: list[str] = []
    for fid in ids:
      key = (event.invocation_id, fid)
      call = self._calls.get(key)
      if call and call.answered_by:
        replaced.extend(call.sources)
        del self._calls[key]
      # An out-of-scope ID still suppresses fallback to an enclosing branch.
      call = self._calls.setdefault(key, _Interrupt())
      self._latest[fid] = call
      if owner is not None:
        path = (event.node_info.path if event.node_info else None) or ''
        call.sources.setdefault(owner, {})[path] = event
    return ids, replaced

  def replies(
      self, event: Event, *, history_only: bool = False
  ) -> list[InterruptReply] | None:
    """Returns None for a general prompt, [] for a stale branch reply."""
    if not event.content or not event.content.parts:
      return None
    replies = []
    matched = False
    for part in event.content.parts:
      fr = part.function_response
      if not fr or not fr.id:
        continue
      # Match each part separately. A duplicate direct response must not
      # fall through to an enclosing interrupt named in its branch.
      ids: tuple[str, ...] = (fr.id,)
      if not self._lookup(event, fr.id):
        ids = _BranchPath.from_string(event.branch).ordered_run_ids
      for fid in ids:
        call = self._lookup(event, fid)
        if not call:
          continue
        matched = True
        if not call.sources or (
            fid != fr.id
            and (call.answered_by or fid.startswith(_PATH_PREFIXES))
        ):
          continue
        owner, sources = next(iter(call.sources.items()))
        # Track prior turns for routing without validating unrelated history.
        if not history_only and (len(call.sources) > 1 or len(sources) > 1):
          paths = itertools.chain.from_iterable(call.sources.values())
          raise WorkflowDataError(
              f'Ambiguous interrupt id {fid!r}: multiple active nodes'
              f' {sorted(paths)} are waiting on it.'
          )
        call.answered_by = 'direct' if fid == fr.id else 'branch'
        if history_only:
          continue
        source = next(iter(sources.values()))
        replies.append(InterruptReply(fid, owner, source, fr))
    return replies if matched else None

  def seal(self, event: Event, path: str) -> list[tuple[str, str]]:
    """Returns (interrupt ID, owner) pairs whose last emitter was sealed."""
    if not self._calls or not event.content or not event.content.parts:
      return []
    closed = []
    for part in event.content.parts:
      fr = part.function_response
      if not fr or not fr.id:
        continue
      call = self._calls.get((event.invocation_id, fr.id))
      if not call:
        continue
      # The outer call can still be aborted after a sub-branch answered,
      # but only until it receives its own direct response.
      if call.answered_by and (path or call.answered_by == 'direct'):
        continue
      scope = NodePathBuilder.from_string(path) if path else None
      for owner, sources in list(call.sources.items()):
        if scope:
          for emitter in list(sources):
            if emitter and scope.includes_node_path(emitter):
              del sources[emitter]
          if sources:
            continue
        del call.sources[owner]
        closed.append((fr.id, owner))
      # Keep the ID until reuse: a late reply is not a general prompt.
    return closed


def _reconstruct_node_states(
    events: list[Event],
    base_path: str,
    invocation_id: str,
    group_by_direct_child: bool = False,
) -> dict[str, ChildScanState]:
  """Scans session events to reconstruct node states for resume."""
  scan_states: dict[str, ChildScanState] = {}
  interrupts = InterruptTracker()
  settled: dict[str, set[str]] = {}

  base_path_builder = NodePathBuilder.from_string(base_path)

  def get_owner_key(event_path_builder: NodePathBuilder) -> str | None:
    if group_by_direct_child:
      if not event_path_builder.is_descendant_of(base_path_builder):
        return None
      child_path = base_path_builder.get_direct_child(event_path_builder)
      return child_path.leaf_segment
    else:
      if (
          event_path_builder == base_path_builder
          or event_path_builder.is_descendant_of(base_path_builder)
      ):
        return base_path
      return None

  tool_call_ids = collect_function_call_ids(events)
  for event in events:
    if invocation_id and event.invocation_id != invocation_id:
      continue

    # 1. Match user function responses and seals.
    if is_user_reply(event):
      for reply in interrupts.replies(event) or ():
        fr = reply.response
        state = scan_states[reply.owner]
        # Delegated, route, and transfer results may skip finished_after_resume.
        if reply.interrupt_id in settled.get(reply.owner, ()) and (
            reply.interrupt_id.startswith(_PATH_PREFIXES)
            or any(
                fc.id == fr.id and fc.name in CLIENT_FUNCTION_CALL_NAMES
                for fc in reply.source.get_function_calls()
            )
        ):
          continue
        if fr.id == reply.interrupt_id:
          schema = _extract_schema_from_event(reply.source, reply.interrupt_id)
          response_data = _unwrap_response(
              fr.response, parse_json=not _schema_expects_text(schema)
          )
          if (
              isinstance(schema, dict)
              and schema.get('type') == 'object'
              and isinstance(schema.get('properties'), dict)
              and _RESULT_KEY in schema['properties']
              and isinstance(fr.response, dict)
              and not (
                  isinstance(fr.response.get(_RESULT_KEY), str)
                  and _is_object_answer(response_data, schema)
              )
          ):
            # The schema has its own "result" field, so {"result": value} is
            # the answer itself. A text reply wrapped as {"result": "<json>"}
            # is still unwrapped when it parses to an object, which for a
            # string "result" field must be made only of schema fields. Any
            # other text, including JSON such as '{"a": 1}', stays the literal
            # value of a string "result".
            response_data = fr.response
          if schema:
            try:
              response_data = _validate_resume_response(response_data, schema)
            except ValueError as e:
              raise WorkflowDataError(
                  f'Validation failed for interrupt {fr.id}: {e}'
              ) from e
        else:
          # A branch match carries the nested call's response, not a direct
          # answer to the enclosing request.
          response_data = _unwrap_response(fr.response)

        state.resolved_ids.add(reply.interrupt_id)
        state.resolved_responses[reply.interrupt_id] = response_data
        # The node paused mid-run, so its previous output isn't its result.
        # Keep its route: a node that doesn't rerun can't pick an edge again.
        state.clear_output()
        state.finished_after_resume = False
      continue

    event_node_path = (event.node_info.path if event.node_info else None) or ''
    event_path_builder = NodePathBuilder.from_string(event_node_path)
    owner_key = get_owner_key(event_path_builder)
    if event.error_code is not None:
      for fid, owner in interrupts.seal(event, event_node_path):
        state = scan_states[owner]
        state.interrupt_ids.discard(fid)
        # Pathless and ancestor seals skip step 5. A descendant's error
        # must not invalidate its parent's result.
        if not owner_key:
          state.clear_output()
          state.route = None
          state.transfer_to_agent = None
          state.finished_after_resume = False
          state.error_code = event.error_code

    # 2. Match events under base_path
    interrupt_ids_to_process, _ = interrupts.record(event, owner_key or None)

    if not owner_key:
      continue

    # 3. Initialize state for the owner if needed
    owner_path_builder = NodePathBuilder.from_string(owner_key)
    if owner_key not in scan_states:
      scan_states[owner_key] = ChildScanState(run_id=owner_path_builder.run_id)

    # 4. Determine if event is direct child or delegated output
    is_direct = False
    if group_by_direct_child:
      is_direct = event_path_builder.is_direct_child_of(base_path_builder)
    else:
      is_direct = event_path_builder == base_path_builder

    child = scan_states[owner_key]
    if is_direct and event.isolation_scope:
      child.isolation_scope = event.isolation_scope
    has_claimed_branch = (
        event.output is not None
        and len(event.node_info.output_for or ()) > 1
        and not event.get_function_responses()
    )
    is_tool_branch = bool(
        event.branch
        and _BranchPath.is_tool_branch(
            event.branch, owner_path_builder.node_name, tool_call_ids
        )
    )
    # Like NodeRunner._is_native_event: only the node's own events move its
    # branch. A stored native event carries the node's name or one it inherits
    # from an ancestor; a relayed one keeps its sub-agent's name.
    is_native = not event.author or event.author in (
        event_path_builder.static_path.split('/')
    )
    if (
        is_direct
        and is_native
        and event.branch
        and not has_claimed_branch
        and not is_tool_branch
    ):
      child.branch = event.branch

    has_output = event.output is not None
    use_message_as_output = False
    if (
        not has_output
        and event.node_info
        and event.node_info.message_as_output
        and event.content is not None
    ):
      has_output = True
      use_message_as_output = True

    is_delegated = False
    if has_output and event.node_info.output_for:
      if not group_by_direct_child:
        is_delegated = base_path in event.node_info.output_for
      else:
        owner_full_path = str(base_path_builder.append(owner_key))
        is_delegated = owner_full_path in event.node_info.output_for

    # 5. Extract output and route
    if is_direct or is_delegated:
      # Remember whether the current output came from a delegate, and which
      # one, so a later error from that delegate can void it (below). A
      # direct output replaces any delegated provenance.
      delegated_only = is_delegated and not is_direct
      if event.output is not None:
        child.output = event.output
        child.delegated_output_path = (
            event_node_path if delegated_only else None
        )
        if (
            is_direct
            and is_native
            and not has_claimed_branch
            and not is_tool_branch
        ):
          child.branch = event.branch
      elif use_message_as_output:
        child.output = event.content
        child.delegated_output_path = (
            event_node_path if delegated_only else None
        )
      if event.actions and event.actions.route is not None:
        child.route = event.actions.route
      if event.actions and event.actions.transfer_to_agent is not None:
        child.transfer_to_agent = event.actions.transfer_to_agent

      # The node's outcome is whatever its latest attempt recorded, so a
      # later non-error event or result clears the error left by an earlier
      # failed attempt. An error without a result clears prior output, route,
      # and transfer so a retry cannot inherit them. A result wins on the
      # same event too: an LlmAgent node's output rides on the response
      # event, which carries an error code for any finish reason other than
      # STOP, and that node did produce a result.
      if _event_has_result(event) or (
          event.error_code is None and not event.partial
      ):
        child.error_code = None
      elif event.error_code is not None:
        child.error_code = event.error_code
        child.clear_output()
        child.route = None
        child.transfer_to_agent = None
        settled.pop(owner_key, None)

    # A delegate that errors after yielding voids its delegated output: the
    # partial value was stamped output_for the parent before the failure was
    # known, and a failed child passes nothing. The error event carries no
    # output, so it reaches neither is_direct nor is_delegated above; match
    # it to the delegate that produced the recorded output by node path
    # (the delegate itself, an ancestor wrapping it, or its descendant).
    # This also covers sessions persisted before this fix. A fallback the
    # parent emits after catching the failure is a later direct output and
    # is recorded normally.
    if (
        event.error_code is not None
        and not _event_has_result(event)
        and child.delegated_output_path
    ):
      delegated_path = NodePathBuilder.from_string(child.delegated_output_path)
      if (
          event_path_builder == delegated_path
          or event_path_builder.is_descendant_of(delegated_path)
          or delegated_path.is_descendant_of(event_path_builder)
      ):
        child.clear_output()

    # 6. Re-emitting a previously answered ID starts a new wait.
    for interrupt_id in interrupt_ids_to_process:
      child.interrupt_ids.add(interrupt_id)
      child.resolved_ids.discard(interrupt_id)
      child.resolved_responses.pop(interrupt_id, None)
      settled.get(owner_key, set()).discard(interrupt_id)

    if is_direct:
      child.finished_after_resume = (
          not interrupt_ids_to_process
          and child.error_code is None
          and not event.partial
          and not event.get_function_calls()
          and not event.get_function_responses()
      )
    if child.resolved_ids and (
        child.finished_after_resume
        or ((is_direct or is_delegated) and _event_has_result(event))
    ):
      settled.setdefault(owner_key, set()).update(child.resolved_ids)

  return scan_states


def _event_has_result(event: Event) -> bool:
  """Returns whether ``event`` carries a node output, route, or transfer."""
  return (
      event.output is not None
      or bool(
          event.node_info
          and event.node_info.message_as_output
          and event.content is not None
      )
      or bool(
          event.actions
          and (
              event.actions.route is not None
              or event.actions.transfer_to_agent is not None
          )
      )
  )


def is_terminal_event(event: Event) -> bool:
  """Determines if an event represents a terminal execution outcome (output, route, error, or interrupt)."""
  if event.output is not None:
    return True
  if (
      event.node_info
      and event.node_info.message_as_output
      and event.content is not None
  ):
    return True
  if event.actions and event.actions.route is not None:
    return True
  if event.error_code is not None:
    return True
  if _owned_interrupt_ids(event):
    return True

  return False
