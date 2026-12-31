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

"""Tests for Workflow state_schema runtime enforcement."""

from __future__ import annotations

from typing import Annotated

from fastapi.openapi.models import OAuth2
from fastapi.openapi.models import OAuthFlowAuthorizationCode
from fastapi.openapi.models import OAuthFlows
from google.adk.agents.context import Context
from google.adk.apps.app import App
from google.adk.auth.auth_credential import AuthCredential
from google.adk.auth.auth_credential import AuthCredentialTypes
from google.adk.auth.auth_credential import OAuth2Auth
from google.adk.auth.auth_tool import AuthConfig
from google.adk.events.event import Event
from google.adk.sessions.state import State
from google.adk.sessions.state import StateSchemaError
from google.adk.workflow import FunctionNode
from google.adk.workflow import node
from google.adk.workflow import START
from google.adk.workflow._workflow import Workflow
from pydantic import BaseModel
from pydantic import Field
from pydantic import WithJsonSchema
import pytest

from .. import testing_utils
from .workflow_testing_utils import create_parent_invocation_context
from .workflow_testing_utils import get_auth_request_events

# ── Schema models for testing ────────────────────────────────────────


class _PipelineSchema(BaseModel):
  counter: int
  name: str
  optional_field: str | None = None


class _NodeSchema(BaseModel):
  x: int
  y: int


# ── Unit tests: State validation ─────────────────────────────────────


def test_state_rejects_unknown_key() -> None:
  """State with schema raises on unknown key."""
  state = State(value={}, delta={}, schema=_PipelineSchema)
  with pytest.raises(StateSchemaError, match='bad_key'):
    state['bad_key'] = 'value'


def test_state_accepts_declared_key() -> None:
  """State with schema accepts keys that exist in the schema."""
  state = State(value={}, delta={}, schema=_PipelineSchema)
  state['counter'] = 5
  state['name'] = 'hello'
  assert state['counter'] == 5
  assert state['name'] == 'hello'


def test_state_rejects_wrong_type() -> None:
  """State with schema raises when value type doesn't match annotation."""
  state = State(value={}, delta={}, schema=_PipelineSchema)
  with pytest.raises(StateSchemaError, match='counter'):
    state['counter'] = 'not_an_int'


def test_state_accepts_optional_none() -> None:
  """Optional fields accept None."""
  state = State(value={}, delta={}, schema=_PipelineSchema)
  state['optional_field'] = None
  assert state['optional_field'] is None


def test_state_allows_prefixed_keys() -> None:
  """Prefixed keys (app:, user:, temp:) bypass schema validation."""
  state = State(value={}, delta={}, schema=_PipelineSchema)
  state['app:anything'] = 'value'
  state['user:pref'] = 42
  state['temp:cache'] = [1, 2, 3]
  assert state['app:anything'] == 'value'


def test_state_allows_owner_prefixed_keys() -> None:
  """ADK's own <owner>:<key> state keys bypass schema validation."""
  state = State(value={}, delta={}, schema=_PipelineSchema)
  state['adk_oauth_state:wf@1/node@1'] = 'generated-state'
  state['save_files_as_artifacts_plugin:pending_delta'] = {'f.txt': 'art@1'}
  assert state['adk_oauth_state:wf@1/node@1'] == 'generated-state'
  assert state['save_files_as_artifacts_plugin:pending_delta'] == {
      'f.txt': 'art@1'
  }


def test_state_update_validates_all_keys() -> None:
  """State.update validates each key-value pair."""
  state = State(value={}, delta={}, schema=_PipelineSchema)
  with pytest.raises(StateSchemaError, match='unknown'):
    state.update({'counter': 1, 'unknown': 'x'})


def test_state_no_schema_allows_all() -> None:
  """Without schema, any key/value is accepted (backward compat)."""
  state = State(value={}, delta={})
  state['anything'] = 'goes'
  state['whatever'] = 42
  assert state['anything'] == 'goes'


class _ConstrainedSchema(BaseModel):
  counter: int = Field(ge=1, le=10)
  name: Annotated[str, Field(min_length=3)]
  strict_counter: int = Field(strict=True)


@pytest.mark.parametrize('operation', ['setitem', 'update', 'setdefault'])
@pytest.mark.parametrize(
    ('key', 'value'),
    [('counter', 0), ('counter', 11), ('name', 'ab'), ('strict_counter', '1')],
)
def test_state_rejects_field_constraint_violations(operation, key, value):
  """Values violating constraints raise and leave value/delta untouched."""
  values = {'name': 'existing'} if key != 'name' else {'counter': 5}
  delta = {}
  original_values = values.copy()
  state = State(value=values, delta=delta, schema=_ConstrainedSchema)

  with pytest.raises(
      StateSchemaError,
      match=rf"Value for '{key}' does not satisfy field '{key}'",
  ):
    if operation == 'setitem':
      state[key] = value
    elif operation == 'update':
      # A valid entry before the invalid one must not be partially committed.
      state.update({'temp:pending': True, key: value})
    else:
      state.setdefault(key, value)

  assert values == original_values
  assert delta == {}


def test_state_accepts_field_constraint_boundaries():
  """Values at Field and Annotated constraint boundaries are accepted."""
  state = State(value={}, delta={}, schema=_ConstrainedSchema)
  state['counter'] = 1
  state.update({'counter': 10, 'name': 'abc'})
  assert state.setdefault('strict_counter', 1) == 1
  # Existing keys do not validate an unused default.
  assert state.setdefault('counter', 0) == 10
  assert state.to_dict() == {'counter': 10, 'name': 'abc', 'strict_counter': 1}


def test_state_constraints_are_scoped_per_schema_field():
  """Fields with the same bare type enforce their own constraints."""

  class PositiveSchema(BaseModel):
    counter: int = Field(gt=0)
    negative: int = Field(lt=0)

  class NegativeSchema(BaseModel):
    counter: int = Field(lt=0)

  positive = State(value={}, delta={}, schema=PositiveSchema)
  negative = State(value={}, delta={}, schema=NegativeSchema)
  positive['counter'] = 1
  positive['negative'] = -1
  negative['counter'] = -1
  with pytest.raises(StateSchemaError, match='counter'):
    negative['counter'] = 1
  with pytest.raises(StateSchemaError, match='negative'):
    positive['negative'] = 1


def test_state_accepts_unhashable_field_metadata():
  """Fields with unhashable metadata like WithJsonSchema are validated."""

  class Schema(BaseModel):
    counter: Annotated[
        int, Field(ge=1), WithJsonSchema({'type': 'integer', 'minimum': 1})
    ]

  state = State(value={}, delta={}, schema=Schema)
  state['counter'] = 1
  state['counter'] = 2
  with pytest.raises(StateSchemaError, match='counter'):
    state['counter'] = 0
  assert state['counter'] == 2


@pytest.mark.parametrize(
    'key, expected',
    [('in_value', True), ('in_delta', True), ('missing', False)],
)
def test_state_contains_checks_both_value_and_delta(key, expected) -> None:
  """A key is in the state when it is in either value or delta."""
  state = State(value={'in_value': 1}, delta={'in_delta': 2})
  assert (key in state) is expected


@pytest.mark.parametrize(
    'value, delta, args, expected',
    [
        ({'a': 1}, {}, ('a',), 1),
        ({}, {}, ('missing', 'fallback'), 'fallback'),
        ({'b': 2}, {'b': 20}, ('b',), 20),
    ],
)
def test_state_get_reads_delta_over_value(value, delta, args, expected) -> None:
  assert State(value=value, delta=delta).get(*args) == expected


def test_state_to_dict_merges_delta_over_value() -> None:
  state = State(value={'a': 1, 'b': 2}, delta={'b': 20, 'c': 3})
  assert state.to_dict() == {'a': 1, 'b': 20, 'c': 3}


def test_state_update_writes_every_key() -> None:
  state = State(value={'a': 1, 'b': 2}, delta={})
  state.update({'a': 10})
  assert state['a'] == 10
  assert state.to_dict() == {'a': 10, 'b': 2}


@pytest.mark.parametrize(
    'value, key, default, expected, wrote',
    [
        ({'counter': 10}, 'counter', 99, 10, False),
        ({}, 'name', 'default_name', 'default_name', True),
    ],
)
def test_state_setdefault_only_writes_a_missing_key(
    value, key, default, expected, wrote
) -> None:
  state = State(value=value, delta={}, schema=_PipelineSchema)
  assert state.setdefault(key, default) == expected
  assert state[key] == expected
  assert state.has_delta() is wrote


def test_state_setdefault_validates_key_against_schema() -> None:
  state = State(value={}, delta={}, schema=_PipelineSchema)
  with pytest.raises(StateSchemaError, match='unknown_key'):
    state.setdefault('unknown_key', 'val')


# ── Startup validation tests ─────────────────────────────────────────


def test_startup_rejects_mismatched_param() -> None:
  """FunctionNode param not in state_schema raises at construction."""

  def node_with_bad_param(ctx: Context, unknown_param: str) -> str:
    return 'done'

  with pytest.raises(StateSchemaError, match='unknown_param'):
    Workflow(
        name='wf',
        edges=[(START, node_with_bad_param)],
        state_schema=_PipelineSchema,
    )


def test_startup_accepts_matching_params() -> None:
  """FunctionNode params matching schema fields pass construction."""

  def node_with_good_params(ctx: Context, counter: int, name: str) -> str:
    return 'done'

  wf = Workflow(
      name='wf',
      edges=[(START, node_with_good_params)],
      state_schema=_PipelineSchema,
  )
  assert wf.state_schema is _PipelineSchema


def test_startup_skips_ctx_and_node_input() -> None:
  """Framework params (ctx, node_input) are not checked against schema."""

  def node_with_framework_params(ctx: Context, node_input: str) -> str:
    return 'done'

  Workflow(
      name='wf',
      edges=[(START, node_with_framework_params)],
      state_schema=_PipelineSchema,
  )


def test_startup_skips_parameters_bound_from_node_input() -> None:
  @node(parameter_binding='node_input')
  def add(x: int, y: int, ctx: Context) -> int:
    return x + y

  Workflow(name='wf', edges=[(START, add)], state_schema=_PipelineSchema)


def test_startup_skips_injected_context_and_variadic_parameters() -> None:
  def read(context: Context, counter: int, *args, **kwargs) -> int:
    return counter

  Workflow(name='wf', edges=[(START, read)], state_schema=_PipelineSchema)


def test_startup_no_validation_when_schema_none() -> None:
  """No startup validation when state_schema is not set."""

  def node_with_any_param(ctx: Context, anything: str) -> str:
    return 'done'

  Workflow(
      name='wf',
      edges=[(START, node_with_any_param)],
  )


def test_workflow_state_schema_field_exists() -> None:
  """Workflow accepts a state_schema parameter."""

  def produce_done():
    return Event(output='done')

  wf = Workflow(
      name='wf',
      edges=[(START, produce_done)],
      state_schema=_PipelineSchema,
  )
  assert wf.state_schema is _PipelineSchema


def test_workflow_state_schema_defaults_to_none() -> None:
  """state_schema defaults to None when not provided."""

  def produce_done():
    return Event(output='done')

  wf = Workflow(
      name='wf',
      edges=[(START, produce_done)],
  )
  assert wf.state_schema is None


# ── Runtime enforcement tests (workflow execution) ───────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize('counter', [0, 1, 10, 11])
async def test_workflow_enforces_state_field_constraints(request, counter):
  """Workflow execution enforces state_schema field constraints."""

  def write_state(ctx: Context) -> str:
    ctx.state['counter'] = counter
    return 'done'

  wf = Workflow(
      name='wf',
      edges=[(START, write_state)],
      state_schema=_ConstrainedSchema,
  )
  runner = testing_utils.InMemoryRunner(
      app=App(name=request.function.__name__, root_agent=wf)
  )
  if counter in (0, 11):
    with pytest.raises(StateSchemaError, match='counter'):
      await runner.run_async(testing_utils.get_user_content('start'))
  else:
    events = await runner.run_async(testing_utils.get_user_content('start'))
    assert any(isinstance(e, Event) and e.output == 'done' for e in events)


@pytest.mark.asyncio
async def test_workflow_valid_state_writes_succeed(
    request: pytest.FixtureRequest,
) -> None:
  """A workflow with valid state writes runs without errors."""

  def write_state(ctx: Context) -> str:
    ctx.state['counter'] = 5
    ctx.state['name'] = 'hello'
    return 'done'

  wf = Workflow(
      name='wf',
      edges=[(START, write_state)],
      state_schema=_PipelineSchema,
  )
  app = App(name=request.function.__name__, root_agent=wf)
  runner = testing_utils.InMemoryRunner(app=app)
  events = await runner.run_async(testing_utils.get_user_content('start'))
  data_events = [e for e in events if isinstance(e, Event) and e.output]
  assert any(e.output == 'done' for e in data_events)


@pytest.mark.asyncio
async def test_workflow_rejects_unknown_key_via_ctx_state(
    request: pytest.FixtureRequest,
) -> None:
  """ctx.state write with unknown key raises StateSchemaError."""

  def write_bad_key(ctx: Context) -> str:
    ctx.state['unknown_key'] = 'value'
    return 'done'

  wf = Workflow(
      name='wf',
      edges=[(START, write_bad_key)],
      state_schema=_PipelineSchema,
  )
  app = App(name=request.function.__name__, root_agent=wf)
  runner = testing_utils.InMemoryRunner(app=app)
  with pytest.raises(StateSchemaError, match='unknown_key'):
    await runner.run_async(testing_utils.get_user_content('start'))


@pytest.mark.asyncio
async def test_workflow_rejects_unknown_key_via_event_state(
    request: pytest.FixtureRequest,
) -> None:
  """Event(state={...}) with unknown key raises StateSchemaError."""

  def emit_bad_state() -> Event:
    return Event(state={'arbitrary_key': 'value'}, output='done')

  wf = Workflow(
      name='wf',
      edges=[(START, emit_bad_state)],
      state_schema=_PipelineSchema,
  )
  app = App(name=request.function.__name__, root_agent=wf)
  runner = testing_utils.InMemoryRunner(app=app)
  with pytest.raises(StateSchemaError, match='arbitrary_key'):
    await runner.run_async(testing_utils.get_user_content('start'))


@pytest.mark.asyncio
async def test_workflow_accepts_valid_event_state(
    request: pytest.FixtureRequest,
) -> None:
  """Event(state={...}) with valid keys succeeds."""

  def emit_valid_state() -> Event:
    return Event(state={'counter': 10, 'name': 'ok'}, output='done')

  wf = Workflow(
      name='wf',
      edges=[(START, emit_valid_state)],
      state_schema=_PipelineSchema,
  )
  app = App(name=request.function.__name__, root_agent=wf)
  runner = testing_utils.InMemoryRunner(app=app)
  events = await runner.run_async(testing_utils.get_user_content('start'))
  data_events = [e for e in events if isinstance(e, Event) and e.output]
  assert any(e.output == 'done' for e in data_events)


@pytest.mark.asyncio
async def test_workflow_allows_prefixed_keys_at_runtime(
    request: pytest.FixtureRequest,
) -> None:
  """Prefixed keys bypass schema validation during workflow execution."""

  def write_prefixed(ctx: Context) -> str:
    ctx.state['temp:debug'] = True
    ctx.state['app:config'] = 'val'
    return 'done'

  wf = Workflow(
      name='wf',
      edges=[(START, write_prefixed)],
      state_schema=_PipelineSchema,
  )
  app = App(name=request.function.__name__, root_agent=wf)
  runner = testing_utils.InMemoryRunner(app=app)
  events = await runner.run_async(testing_utils.get_user_content('start'))
  data_events = [e for e in events if isinstance(e, Event) and e.output]
  assert any(e.output == 'done' for e in data_events)


@pytest.mark.asyncio
async def test_workflow_schema_allows_oauth_auth_node(
    request: pytest.FixtureRequest,
) -> None:
  """A node with an OAuth2 auth_config pauses for credentials under a schema."""
  auth_config = AuthConfig(
      auth_scheme=OAuth2(
          flows=OAuthFlows(
              authorizationCode=OAuthFlowAuthorizationCode(
                  authorizationUrl='https://example.com/auth',
                  tokenUrl='https://example.com/token',
                  scopes={},
              )
          )
      ),
      raw_auth_credential=AuthCredential(
          auth_type=AuthCredentialTypes.OAUTH2,
          oauth2=OAuth2Auth(client_id='id', client_secret='secret'),
      ),
      credential_key='oauth_key',
  )

  def do_work(ctx: Context) -> str:
    return 'done'

  wf = Workflow(
      name='wf',
      edges=[(
          START,
          FunctionNode(
              func=do_work, auth_config=auth_config, rerun_on_resume=True
          ),
      )],
      state_schema=_PipelineSchema,
  )
  app = App(name=request.function.__name__, root_agent=wf)
  runner = testing_utils.InMemoryRunner(app=app)
  events = await runner.run_async(testing_utils.get_user_content('start'))

  assert get_auth_request_events(events)


@pytest.mark.asyncio
async def test_workflow_without_schema_allows_anything(
    request: pytest.FixtureRequest,
) -> None:
  """When state_schema=None, any key/value is accepted (backward compat)."""

  def write_anything(ctx: Context) -> str:
    ctx.state['any_key'] = 'any_value'
    ctx.state['another'] = 42
    return 'done'

  wf = Workflow(
      name='wf',
      edges=[(START, write_anything)],
  )
  app = App(name=request.function.__name__, root_agent=wf)
  runner = testing_utils.InMemoryRunner(app=app)
  events = await runner.run_async(testing_utils.get_user_content('start'))
  data_events = [e for e in events if isinstance(e, Event) and e.output]
  assert any(e.output == 'done' for e in data_events)


# ── Per-node state_schema tests ────────────────────────────────────


@pytest.mark.asyncio
async def test_node_level_schema_validates_writes(
    request: pytest.FixtureRequest,
) -> None:
  """A FunctionNode with its own state_schema validates state writes."""

  def write_bad_key(ctx: Context) -> str:
    ctx.state['bad_key'] = 'value'
    return 'done'

  node = FunctionNode(
      name='guarded',
      func=write_bad_key,
      state_schema=_NodeSchema,
  )
  wf = Workflow(
      name='wf',
      edges=[(START, node)],
  )
  app = App(name=request.function.__name__, root_agent=wf)
  runner = testing_utils.InMemoryRunner(app=app)
  with pytest.raises(StateSchemaError, match='bad_key'):
    await runner.run_async(testing_utils.get_user_content('start'))


@pytest.mark.asyncio
async def test_node_level_schema_accepts_valid_writes(
    request: pytest.FixtureRequest,
) -> None:
  """A FunctionNode with its own state_schema accepts declared keys."""

  def write_good_keys(ctx: Context) -> str:
    ctx.state['x'] = 1
    ctx.state['y'] = 2
    return 'done'

  node = FunctionNode(
      name='guarded',
      func=write_good_keys,
      state_schema=_NodeSchema,
  )
  wf = Workflow(
      name='wf',
      edges=[(START, node)],
  )
  app = App(name=request.function.__name__, root_agent=wf)
  runner = testing_utils.InMemoryRunner(app=app)
  events = await runner.run_async(testing_utils.get_user_content('start'))
  data_events = [e for e in events if isinstance(e, Event) and e.output]
  assert any(e.output == 'done' for e in data_events)


@pytest.mark.asyncio
async def test_node_schema_overrides_workflow_schema(
    request: pytest.FixtureRequest,
) -> None:
  """Node-level state_schema takes precedence over workflow-level schema."""

  def write_node_key(ctx: Context) -> str:
    ctx.state['x'] = 10
    return 'done'

  node = FunctionNode(
      name='guarded',
      func=write_node_key,
      state_schema=_NodeSchema,
  )
  wf = Workflow(
      name='wf',
      edges=[(START, node)],
      state_schema=_PipelineSchema,
  )
  app = App(name=request.function.__name__, root_agent=wf)
  runner = testing_utils.InMemoryRunner(app=app)
  # 'x' is in _NodeSchema but NOT in _PipelineSchema — should succeed
  # because node schema overrides workflow schema
  events = await runner.run_async(testing_utils.get_user_content('start'))
  data_events = [e for e in events if isinstance(e, Event) and e.output]
  assert any(e.output == 'done' for e in data_events)


@pytest.mark.asyncio
async def test_node_without_schema_inherits_workflow_schema(
    request: pytest.FixtureRequest,
) -> None:
  """Node without state_schema inherits validation from parent workflow."""

  def write_bad_key(ctx: Context) -> str:
    ctx.state['unknown'] = 'value'
    return 'done'

  wf = Workflow(
      name='wf',
      edges=[(START, write_bad_key)],
      state_schema=_PipelineSchema,
  )
  app = App(name=request.function.__name__, root_agent=wf)
  runner = testing_utils.InMemoryRunner(app=app)
  with pytest.raises(StateSchemaError, match='unknown'):
    await runner.run_async(testing_utils.get_user_content('start'))


def test_state_iteration() -> None:
  """State supports key iteration while preserving truthiness when empty."""
  empty_state = State(value={}, delta={})
  assert bool(empty_state) is True

  state = State(value={'a': 1, 'b': 2}, delta={'b': 20, 'c': 3})
  assert list(state) == ['a', 'b', 'c']
