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

"""Runtime invariants and copy helpers shared by LLM-flow processors."""

from __future__ import annotations

from typing import cast
from typing import TYPE_CHECKING
from typing import TypeVar

from google.genai import types
from pydantic import BaseModel

from ....agents.base_agent import BaseAgent
from ....agents.invocation_context import InvocationContext
from ....agents.readonly_context import ReadonlyContext
from ....agents.run_config import RunConfig
from ....models.llm_request import LlmRequest

if TYPE_CHECKING:
  from ....agents.llm_agent import LlmAgent
  from ....models.base_llm import BaseLlm

_ModelT = TypeVar('_ModelT', bound=BaseModel)


def copy_or_none(model: _ModelT | None) -> _ModelT | None:
  """Returns a deep copy of a sub-model that request assembly then mutates."""
  return None if model is None else model.model_copy(deep=True)


def copy_http_options(
    http_options: types.HttpOptions,
) -> types.HttpOptions:
  """Copies http_options far enough that nothing can write through it.

  Deliberately not a deep copy: the field can carry a live httpx or aiohttp
  client and an SSL context, which raise ``TypeError: cannot pickle`` on a deep
  copy. Those clients are shared on purpose -- a caller supplies one so that
  the SDK uses that exact object.

  Every mutable container is copied instead. Assembly itself only touches
  ``headers``, but a before-model callback is handed the request config and can
  write into any of them, and the source may be the caller's own ``RunConfig``,
  which must not pick up per-request edits.
  """
  updates: dict[str, object] = {}
  for name in ('headers', 'extra_body', 'client_args', 'async_client_args'):
    value = getattr(http_options, name)
    if value is not None:
      updates[name] = dict(value)
  if http_options.retry_options is not None:
    updates['retry_options'] = http_options.retry_options.model_copy()
  return http_options.model_copy(update=updates)


def copy_request_scoped_fields(
    config: types.GenerateContentConfig,
) -> types.GenerateContentConfig:
  """Copies the agent config fields that request assembly goes on to mutate.

  ``model_copy`` is shallow, so every container the agent configured would still
  be the agent's own object, and a write during assembly would outlive the
  invocation and be seen by every later run of that agent.

  Every list and dict is copied, not just the fields assembly happens to touch
  today: a before-model callback receives the request config and can append to
  any of them. The elements themselves are shared, because assembly replaces
  entries rather than mutating them.

  ``http_options`` needs its own copy because it is a model rather than a
  container. It can hold a live httpx or aiohttp client and an SSL context,
  none of which survive a deep copy, so only its ``headers`` dict is copied.
  """
  updates: dict[str, object] = {}
  for name, value in config:
    if isinstance(value, list):
      updates[name] = list(value)
    elif isinstance(value, dict):
      updates[name] = dict(value)
  if config.http_options is not None:
    updates['http_options'] = copy_http_options(config.http_options)
  return config.model_copy(update=updates)


def require_agent(invocation_context: InvocationContext) -> BaseAgent:
  """Returns the agent required by processors that walk the agent tree."""
  agent = invocation_context.agent
  if not isinstance(agent, BaseAgent):
    raise TypeError('LLM flow requires a BaseAgent in InvocationContext.')
  return agent


def as_llm_agent(invocation_context: InvocationContext) -> LlmAgent:
  """Returns the invocation's agent, narrowed to what LLM flows read from it.

  Flows also drive agents defined outside this package that provide the
  LlmAgent surface without subclassing it, so this narrows statically; call
  sites that read an attribute those agents may not define still guard it.
  """
  agent = invocation_context.agent
  if agent is None:
    raise TypeError('LLM flow requires an agent in InvocationContext.')
  return cast('LlmAgent', agent)


def supplies_model(agent: object, *, live: bool = False) -> bool:
  """Whether an agent offers a model at all.

  The async accessor is tested first. An `LlmAgent` always has it, so the
  synchronous property is only ever reached for an agent that does not define
  the async one. The order is what makes this a presence check rather than a
  read: ``hasattr`` reports absence only for `AttributeError`, so a property
  that raises anything else propagates out of it.

  Args:
    agent: The agent to test.
    live: Whether to test for the live-mode model.

  Returns:
    Whether the agent supplies the model asked about.
  """
  if live:
    return hasattr(agent, 'canonical_live_model_async') or hasattr(
        agent, 'canonical_live_model'
    )
  return hasattr(agent, 'canonical_model_async') or hasattr(
      agent, 'canonical_model'
  )


async def resolve_model_async(
    agent: LlmAgent,
    invocation_context: InvocationContext,
    *,
    live: bool = False,
    llm_request: LlmRequest | None = None,
) -> BaseLlm:
  """Returns the model an agent calls for this invocation.

  Resolution goes through the agent's async accessor, so that it can depend on
  the invocation and can await. An agent that supplies only the synchronous
  property, a shape :func:`as_llm_agent` documents, is read through that
  instead.

  When ``llm_request`` is passed, the resolved model is cached on it for the
  same ``agent`` object and ``live`` flag, keeping every read within one step
  consistent and avoiding repeated async lookups.

  Args:
    agent: The agent whose model to resolve.
    invocation_context: The invocation being served.
    live: Whether to resolve the live-mode model.
    llm_request: Optional request carrying the per-step cache.

  Returns:
    The model to call.
  """
  cache = LlmRequest._get_model_cache(llm_request)  # pylint: disable=protected-access
  if cache is not None:
    cached = cache.get(agent, live=live)
    if cached is not None:
      return cached
  ctx = ReadonlyContext(invocation_context)
  if live:
    if hasattr(agent, 'canonical_live_model_async'):
      model = await agent.canonical_live_model_async(ctx)
    else:
      model = agent.canonical_live_model
  elif hasattr(agent, 'canonical_model_async'):
    model = await agent.canonical_model_async(ctx)
  else:
    model = agent.canonical_model
  if cache is not None:
    cache.put(agent, live=live, model=model)
  return model


def require_agent_name(invocation_context: InvocationContext) -> str:
  """Returns the name shared by agent and workflow-node invocations."""
  agent = invocation_context.agent
  if agent is None:
    raise TypeError('LLM flow requires an agent in InvocationContext.')
  return agent.name


def require_run_config(invocation_context: InvocationContext) -> RunConfig:
  """Returns the run configuration required by model execution."""
  run_config = invocation_context.run_config
  if run_config is None:
    raise ValueError('LLM flow requires a RunConfig in InvocationContext.')
  return run_config
