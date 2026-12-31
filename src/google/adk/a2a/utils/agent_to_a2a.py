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

from __future__ import annotations

from contextlib import AbstractAsyncContextManager
from contextlib import asynccontextmanager
import logging
from typing import AsyncIterator
from typing import Callable

from a2a.server.tasks import InMemoryPushNotificationConfigStore
from a2a.server.tasks import InMemoryTaskStore
from a2a.server.tasks import PushNotificationConfigStore
from a2a.server.tasks import TaskStore
from a2a.types import AgentCard
from a2a.types import SecurityScheme
from starlette.applications import Starlette

from .. import _compat
from ...agents.base_agent import BaseAgent
from ...artifacts.in_memory_artifact_service import InMemoryArtifactService
from ...auth.credential_service.in_memory_credential_service import InMemoryCredentialService
from ...memory.in_memory_memory_service import InMemoryMemoryService
from ...runners import Runner
from ...sessions.in_memory_session_service import InMemorySessionService
from ...workflow import Workflow
from ..executor.a2a_agent_executor import A2aAgentExecutor
from ._bounded_task_store import _BoundedTaskStore
from .agent_card_builder import AgentCardBuilder


def _load_agent_card(
    agent_card: AgentCard | str | None,
) -> AgentCard | None:
  """Load agent card from various sources.

  Args:
      agent_card: AgentCard object, path to JSON file, or None

  Returns:
      AgentCard object or None if no agent card provided

  Raises:
      ValueError: If loading agent card from file fails
  """
  if agent_card is None:
    return None

  if isinstance(agent_card, str):
    # Load agent card from file path
    import json
    from pathlib import Path

    try:
      path = Path(agent_card)
      with path.open("r", encoding="utf-8") as f:
        agent_card_data = json.load(f)
        return _compat.parse_agent_card(agent_card_data)
    except Exception as e:
      raise ValueError(
          f"Failed to load agent card from {agent_card}: {e}"
      ) from e
  else:
    return agent_card


def to_a2a(
    agent: BaseAgent | Workflow,
    *,
    host: str = "localhost",
    port: int = 8000,
    protocol: str = "http",
    rpc_path: str = "",
    agent_card: AgentCard | str | None = None,
    push_config_store: PushNotificationConfigStore | None = None,
    task_store: TaskStore | None = None,
    runner: Runner | None = None,
    lifespan: (
        Callable[[Starlette], AbstractAsyncContextManager[None]] | None
    ) = None,
    agent_executor_factory: Callable[[Runner], A2aAgentExecutor] | None = None,
    security_schemes: dict[str, SecurityScheme] | None = None,
    default_skill_security: list[dict[str, list[str]]] | None = None,
) -> Starlette:
  """Convert an ADK BaseAgent or Workflow to an A2A Starlette application.

  The app serves the A2A JSON-RPC binding. With a2a-sdk 1.x it also serves the
  HTTP+JSON binding when the agent card lists it, as the generated card does.

  Args:
      agent: The ADK BaseAgent (e.g. LlmAgent) or Workflow to convert.
      host: The host for the A2A RPC URL (default: "localhost")
      port: The port for the A2A RPC URL (default: 8000)
      protocol: The protocol for the A2A RPC URL (default: "http")
      rpc_path: Optional path prefix to serve the agent under, e.g.
        "analysis-agent". Leading/trailing slashes are ignored. When set, both
        the A2A routes and the well-known agent-card route are mounted under
        this prefix instead of at the root. Defaults to "" (mount at root). A
        caller-provided agent_card's advertised url is not rewritten; a warning
        is logged if both agent_card and a non-empty rpc_path are supplied.
      agent_card: Optional pre-built AgentCard object or path to agent card
        JSON. If not provided, will be built automatically from the agent.
        A provided card is served as-is, so HTTP+JSON is available only if one
        of its ``supported_interfaces`` lists it.
      push_config_store: Optional A2A push notification config store. If not
        provided, an in-memory store will be created so push-notification config
        RPC methods are supported.
      task_store: Optional A2A task store for persisting task state. If not
        provided, an in-memory store is created that returns a task only to
        the user who created it, drops a finished task an hour after it
        finishes, and holds at most 10,000 tasks.
      runner: Optional pre-built Runner object. If not provided, a default
        runner will be created using in-memory services.
      lifespan: Optional async context manager for Starlette lifespan events.
        Use this to run startup/shutdown logic (e.g. initializing database
        connections or loading resources). The context manager receives the
        Starlette app instance and can set state on ``app.state``.
      agent_executor_factory: Optional factory function that creates an instance
        of A2aAgentExecutor. If not provided, a default A2aAgentExecutor will be
        created.
      security_schemes: Optional dictionary of security scheme definitions to
        include in the generated agent card. Populates metadata on the card only
        and is not enforced at runtime by the Starlette application; ignored
        with a warning when ``agent_card`` is supplied.
      default_skill_security: Optional default security requirements to apply
        to all generated skills (unless overridden per tool via
        ``BaseTool.custom_metadata['security']``). Each element is a dict
        mapping a security scheme name to a list of required scopes. Populates
        metadata on the card only and is not enforced at runtime by the
        Starlette application; ignored with a warning when ``agent_card`` is
        supplied.

  Returns:
      A Starlette application that can be run with uvicorn

  Example:
      agent = MyAgent()
      app = to_a2a(agent, host="localhost", port=8000, protocol="http")
      # Then run with: uvicorn module:app --host localhost --port 8000

      # Or with custom agent card:
      app = to_a2a(agent, agent_card=my_custom_agent_card)

      # Or with lifespan:
      @asynccontextmanager
      async def lifespan(app):
          app.state.db = await init_db()
          yield
          await app.state.db.close()

      app = to_a2a(agent, lifespan=lifespan)

      # Or with security:
      from a2a.types import SecurityScheme
      app = to_a2a(
          agent,
          security_schemes={"oauth2": SecurityScheme(...)},
          default_skill_security=[{"oauth2": ["agent.read"]}],
      )

      # Or with a persistent task store (the caller owns engine disposal):
      from a2a.server.tasks import DatabaseTaskStore
      from sqlalchemy.ext.asyncio import create_async_engine

      engine = create_async_engine("postgresql+asyncpg://...")
      task_store = DatabaseTaskStore(engine=engine)

      @asynccontextmanager
      async def lifespan(app):
          yield
          await engine.dispose()

      app = to_a2a(agent, task_store=task_store, lifespan=lifespan)
  """
  adk_logger = logging.getLogger("google_adk")

  def create_runner() -> Runner:
    """Create a runner for the agent or workflow."""
    # Use minimal services - in a real implementation these could be configured
    artifact_service = InMemoryArtifactService()
    session_service = InMemorySessionService()
    memory_service = InMemoryMemoryService()
    credential_service = InMemoryCredentialService()
    if isinstance(agent, Workflow):
      return Runner(
          app_name=agent.name or "adk_agent",
          node=agent,
          artifact_service=artifact_service,
          session_service=session_service,
          memory_service=memory_service,
          credential_service=credential_service,
      )
    return Runner(
        app_name=agent.name or "adk_agent",
        agent=agent,
        artifact_service=artifact_service,
        session_service=session_service,
        memory_service=memory_service,
        credential_service=credential_service,
    )

  # Create A2A components
  resolved_task_store = (
      task_store
      if task_store is not None
      else _BoundedTaskStore(InMemoryTaskStore())
  )

  if agent_executor_factory is not None:
    executor_runner = runner if runner is not None else create_runner()
    agent_executor = agent_executor_factory(executor_runner)
  else:
    runner_or_factory = runner if runner is not None else create_runner
    agent_executor = A2aAgentExecutor(runner=runner_or_factory)

  resolved_push_config_store = (
      push_config_store
      if push_config_store is not None
      else InMemoryPushNotificationConfigStore()
  )

  # Use provided agent card or build one from the agent
  normalized_path = rpc_path.strip("/")
  prefix = f"/{normalized_path}" if normalized_path else ""
  rpc_url = f"{protocol}://{host}:{port}{prefix}/"
  provided_agent_card = _load_agent_card(agent_card)

  if provided_agent_card is not None and normalized_path:
    adk_logger.warning(
        "Both agent_card and rpc_path were provided; routes are mounted under"
        " %r but the provided agent_card's advertised url is left unchanged, so"
        " clients reading the card may not reach the served location.",
        prefix,
    )

  if provided_agent_card is not None and (
      security_schemes is not None or default_skill_security is not None
  ):
    adk_logger.warning(
        "Both agent_card and security_schemes/default_skill_security were"
        " provided; the provided agent_card is used as-is, so"
        " security_schemes and default_skill_security are ignored."
    )
    security_schemes = None
    default_skill_security = None

  card_builder = AgentCardBuilder(
      agent=agent,
      rpc_url=rpc_url,
      security_schemes=security_schemes,
      default_skill_security=default_skill_security,
  )

  # Build the agent card and configure A2A routes
  async def setup_a2a(app: Starlette) -> None:
    # Use provided agent card or build one asynchronously
    if provided_agent_card is not None:
      final_agent_card = provided_agent_card
    else:
      final_agent_card = await card_builder.build()
      _compat.advertise_http_json(final_agent_card)

    _compat.attach_a2a_routes_to_app(
        app,
        agent_card=final_agent_card,
        agent_executor=agent_executor,
        task_store=resolved_task_store,
        push_config_store=resolved_push_config_store,
        prefix=prefix,
    )

  # Compose a lifespan that runs A2A setup and the user's lifespan
  @asynccontextmanager
  async def _combined_lifespan(
      app: Starlette,
  ) -> AsyncIterator[None]:
    await setup_a2a(app)
    if lifespan:
      async with lifespan(app):
        yield
    else:
      yield

  # Create a Starlette app with the composed lifespan
  app = Starlette(lifespan=_combined_lifespan)

  return app
