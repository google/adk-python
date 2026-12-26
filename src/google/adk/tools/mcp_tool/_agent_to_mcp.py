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

"""Expose an ADK agent as an MCP server."""

from __future__ import annotations

import asyncio
import base64
import logging
from typing import Any
from typing import MutableMapping
import weakref

from google.genai import types

from ...agents.base_agent import BaseAgent
from ...apps.app import App
from ...artifacts.in_memory_artifact_service import InMemoryArtifactService
from ...auth.credential_service.in_memory_credential_service import InMemoryCredentialService
from ...dependencies._mcp import Context
from ...dependencies._mcp import FastMCP
from ...dependencies._mcp import ServerSession
from ...dependencies._mcp import types as mcp_types
from ...events._error_recovery import ErrorRecoveryTracker
from ...memory.in_memory_memory_service import InMemoryMemoryService
from ...runners import Runner
from ...sessions.in_memory_session_service import InMemorySessionService

logger = logging.getLogger("google_adk." + __name__)

_MCP_USER_ID = "mcp_user"
_INLINE_RESOURCE_URI = "resource://adk-agent/inline-data"
_MAX_REAP_ATTEMPTS = 3


def _build_runner(agent: BaseAgent | App) -> Runner:
  """Builds a Runner for the agent or app using in-memory services."""
  app: App | None = None
  root_agent: BaseAgent | None = None
  app_name: str | None = None
  if isinstance(agent, App):
    app = agent
  else:
    root_agent = agent
    app_name = agent.name or "adk_agent"
  return Runner(
      app=app,
      app_name=app_name,
      agent=root_agent,
      artifact_service=InMemoryArtifactService(),
      session_service=InMemorySessionService(),
      memory_service=InMemoryMemoryService(),
      credential_service=InMemoryCredentialService(),
  )


def _part_to_content(part: types.Part) -> mcp_types.ContentBlock | None:
  """Maps one ADK content part to an MCP content block.

  Args:
    part: An ADK content part from the agent's response.

  Returns:
    The matching MCP content block (text, image, audio, or embedded resource),
    or None for a part with no renderable content (e.g. a function call) and
    for the model's thoughts, which are not part of its answer.
  """
  if part.thought:
    return None
  if part.text:
    return mcp_types.TextContent(type="text", text=part.text)
  blob = part.inline_data
  if blob is not None and blob.data is not None:
    data = base64.b64encode(blob.data).decode("ascii")
    mime = blob.mime_type or "application/octet-stream"
    if mime.startswith("image/"):
      return mcp_types.ImageContent(type="image", data=data, mimeType=mime)
    if mime.startswith("audio/"):
      return mcp_types.AudioContent(type="audio", data=data, mimeType=mime)
    return mcp_types.EmbeddedResource(
        type="resource",
        resource=mcp_types.BlobResourceContents(
            uri=_INLINE_RESOURCE_URI, blob=data, mimeType=mime
        ),
    )
  return None


def _connection_key(ctx: Context[ServerSession, Any]) -> object:
  """Returns the object that identifies the MCP connection behind ``ctx``.

  The MCP SDK exposes no public per-connection handle. In SDK 1.x
  ``ctx.session`` is itself one object per connection. In 2.x the server
  builds a fresh ``ServerSession`` for every inbound message and keeps the
  connection on its private ``_connection``, so ``ctx.session`` changes on
  every call. Reading ``_connection`` when it is there gives one key per
  connection on both versions.

  TODO: Use a public accessor once the SDK adds one. SDK 2.x already defines
  ``mcp.server.context.Context.connection``, but the server does not hand that
  class to tool functions yet.

  Args:
    ctx: The MCP tool call context.

  Returns:
    The per-connection object, or the per-request session when the SDK gives
    no connection. That fallback degrades to one agent session per request.
    It must never fall back to an object shared by all connections, because
    separate clients would then share one conversation.
  """
  session = ctx.session
  return getattr(session, "_connection", session)


async def _reap_orphaned_sessions(
    runner: Runner,
    sessions: MutableMapping[object, str],
    created: set[str],
    reap_failures: MutableMapping[str, int] | None = None,
) -> None:
  """Deletes ADK sessions whose MCP connection is gone.

  ``sessions`` holds its connections weakly, so an entry vanishes when its
  connection is garbage-collected; the ADK session it pointed to would stay
  in the session service forever. Under a stateless streamable HTTP transport
  the connection lives for a single request, which turns that into one leaked
  session per tool call. Reaping runs lazily from the next tool call because
  a GC callback may fire without a running event loop.

  Args:
    runner: The Runner whose session service owns the sessions.
    sessions: Per-connection map from MCP connection to ADK session id.
    created: Ids of every session ever entered into ``sessions``. Ids no
      longer reachable through ``sessions`` are deleted and removed from it.
    reap_failures: Optional map tracking failure counts for failed session
      deletions, bounding retries to at most `_MAX_REAP_ATTEMPTS`.
  """
  live = set(sessions.values())
  if not isinstance(runner.session_service, InMemorySessionService):
    return
  for session_id in created - live:
    if session_id not in created:
      # A concurrent reap already took this one; the discard below and this
      # check share one synchronous stretch, so each id is deleted once.
      continue
    created.discard(session_id)
    try:
      await runner.session_service.delete_session(
          app_name=runner.app_name,
          user_id=_MCP_USER_ID,
          session_id=session_id,
      )
      if reap_failures is not None:
        reap_failures.pop(session_id, None)
    except Exception:  # pylint: disable=broad-exception-caught
      # Reaping is housekeeping; it must not fail the tool call that
      # triggered it. Put the id back so a later call retries the delete,
      # up to _MAX_REAP_ATTEMPTS times.
      attempts = (
          reap_failures.get(session_id, 0) + 1
          if reap_failures is not None
          else 1
      )
      if reap_failures is None or attempts < _MAX_REAP_ATTEMPTS:
        if reap_failures is not None:
          reap_failures[session_id] = attempts
        created.add(session_id)
        logger.warning(
            "Failed to delete orphaned MCP agent session %s; will retry on a"
            " later tool call.",
            session_id,
            exc_info=True,
        )
      else:
        reap_failures.pop(session_id, None)
        logger.warning(
            "Failed to delete orphaned MCP agent session %s after %d attempts;"
            " dropping.",
            session_id,
            _MAX_REAP_ATTEMPTS,
            exc_info=True,
        )
    except BaseException:
      created.add(session_id)
      raise


async def _run_agent(
    runner: Runner,
    request: str,
    ctx: Context[ServerSession, Any] | None = None,
    sessions: MutableMapping[object, str] | None = None,
    created: set[str] | None = None,
    locks: MutableMapping[object, asyncio.Lock] | None = None,
) -> list[mcp_types.ContentBlock] | mcp_types.CallToolResult:
  """Runs the agent for one request and returns its final response content.

  When ``ctx`` and ``sessions`` are supplied, one ADK session is reused per MCP
  connection, so successive calls form a single conversation; otherwise a fresh
  session is created. Intermediate (non-final) text events are forwarded as MCP
  progress notifications when ``ctx`` is supplied; progress is a no-op unless
  the host requested it.

  Args:
    runner: The Runner that executes the agent.
    request: The user request text for this call.
    ctx: The MCP tool call context, used for progress and session reuse.
    sessions: Per-connection map from MCP connection to ADK session id.
    created: Set recording the id of every session entered into ``sessions``,
      so `_reap_orphaned_sessions` can delete the ones whose connection dies.
    locks: Per-connection locks preventing concurrent session creation on the
      same connection.

  Returns:
    The agent's final response as a list of MCP content blocks (text plus any
    images, audio, or other data the agent produced). If the run reported an
    error and did not recover from it, a failed tool result holding any response
    content produced so far, followed by the error.
  """
  session_id: str | None = None
  connection: object | None = None
  if ctx is not None and sessions is not None:
    connection = _connection_key(ctx)
    session_id = sessions.get(connection)
  if session_id is None:
    if locks is not None and connection is not None and sessions is not None:
      lock = locks.get(connection)
      if lock is None:
        lock = asyncio.Lock()
        locks[connection] = lock
      async with lock:
        session_id = sessions.get(connection)
        if session_id is None:
          session = await runner.session_service.create_session(
              app_name=runner.app_name, user_id=_MCP_USER_ID
          )
          session_id = session.id
          # No await between the two writes: an id is either absent from both or
          # present in both, so the reaper never sees a session it cannot delete.
          sessions[connection] = session_id
          if created is not None:
            created.add(session_id)
    else:
      session = await runner.session_service.create_session(
          app_name=runner.app_name, user_id=_MCP_USER_ID
      )
      session_id = session.id
      if sessions is not None and connection is not None:
        # No await between the two writes: an id is either absent from both or
        # present in both, so the reaper never sees a session it cannot delete.
        sessions[connection] = session_id
        if created is not None:
          created.add(session_id)
  new_message = types.Content(role="user", parts=[types.Part(text=request)])
  final_content: list[mcp_types.ContentBlock] = []
  error_tracker = ErrorRecoveryTracker()
  async for event in runner.run_async(
      user_id=_MCP_USER_ID,
      session_id=session_id,
      new_message=new_message,
  ):
    error_tracker.observe(event)
    if not (event.content and event.content.parts):
      continue
    if event.is_final_response():
      for part in event.content.parts:
        block = _part_to_content(part)
        if block is not None:
          final_content.append(block)
    elif ctx is not None:
      text = "".join(
          part.text or "" for part in event.content.parts if not part.thought
      )
      if text:
        await ctx.report_progress(progress=0.0, message=text)
  if error := error_tracker.unresolved_error:
    # Error events usually carry no content, so without this the host would see
    # a successful result that is empty or holds only an earlier step's answer.
    # The code always comes first, so a client can read it from the text.
    code = error.error_code or "UNKNOWN_ERROR"
    details = f"{code}: {error.error_message}" if error.error_message else code
    final_content.append(
        mcp_types.TextContent(type="text", text=f"Agent run failed: {details}")
    )
    return mcp_types.CallToolResult(content=final_content, isError=True)
  return final_content


def to_mcp_server(
    agent: BaseAgent | App,
    *,
    name: str | None = None,
    instructions: str | None = None,
    runner: Runner | None = None,
) -> FastMCP:
  """Exposes an ADK agent or app as an MCP server.

  The returned server registers a single MCP tool that runs the agent: an MCP
  host (e.g. Claude Code, OpenAI Codex, an IDE, or any MCP client) sends a
  request string and receives the agent's final response, including any images
  or audio the agent produced. This is the MCP counterpart of ``to_a2a``; it
  lets harnesses that speak MCP drive an ADK agent.

  One ADK session is kept per MCP connection, so successive tool calls on the
  same connection form a single multi-turn conversation. When using an
  in-memory session service (such as the default), orphaned ADK sessions whose
  connection has closed are deleted on subsequent tool calls so a long-running
  server does not accumulate dead conversations. Caller-supplied persistent
  session services retain their sessions.

  The caller chooses the transport, e.g. ``server.run(transport="stdio")`` for
  a local host or ``server.run(transport="streamable-http")`` for a networked
  one. A stateless streamable HTTP deployment (``stateless_http=True``, e.g.
  behind an autoscaler) gets a fresh connection per request, so every tool
  call is its own single-turn conversation whose session is likewise
  reclaimed when using an in-memory session service.

  Args:
    agent: The ADK agent or App to serve. With the default runner, an App
      retains its application-level plugins and configuration.
    name: The MCP server and tool name. Defaults to the agent or app name.
    instructions: Optional instructions the MCP host may show to its model.
    runner: A pre-built Runner. If omitted, one is created with in-memory
      services.

  Returns:
    A ``FastMCP`` server exposing the agent as a single tool.

  Example::

      agent = LlmAgent(name="assistant", model="gemini-3.5-flash", ...)
      server = to_mcp_server(agent)
      server.run(transport="stdio")
  """
  tool_name = name or agent.name or "adk_agent"
  root = agent.root_agent if isinstance(agent, App) else agent
  description = root.description if root is not None else ""
  server = FastMCP(name=tool_name, instructions=instructions)
  agent_runner = runner if runner is not None else _build_runner(agent)
  reap_sessions = isinstance(
      agent_runner.session_service, InMemorySessionService
  )
  # Maps each MCP connection to its ADK session; WeakKeyDictionary drops the
  # entry when the connection is garbage-collected. pylint wrongly flags the
  # WeakKeyDictionary() instantiation below as abstract-class-instantiated.
  # pylint: disable-next=abstract-class-instantiated
  sessions: MutableMapping[object, str] = weakref.WeakKeyDictionary()
  # Ids of every session in `sessions`, kept strongly so the sessions of
  # collected connections can still be found and deleted.
  created_session_ids: set[str] = set()
  # Failure count per session id to bound retries on service outages.
  reap_failures: dict[str, int] = {}
  # Per-connection lock ensuring concurrent first calls on one connection do
  # not both create and overwrite an ADK session.
  # pylint: disable-next=abstract-class-instantiated
  locks: MutableMapping[object, asyncio.Lock] = weakref.WeakKeyDictionary()

  async def call_agent(
      request: str, ctx: Context[ServerSession, Any]
  ) -> list[mcp_types.ContentBlock] | mcp_types.CallToolResult:
    if reap_sessions:
      await _reap_orphaned_sessions(
          agent_runner, sessions, created_session_ids, reap_failures
      )
    return await _run_agent(
        agent_runner,
        request,
        ctx,
        sessions,
        created_session_ids if reap_sessions else None,
        locks,
    )

  server.add_tool(
      call_agent,
      name=tool_name,
      description=description or f"Run the {tool_name} agent.",
      structured_output=False,
  )
  return server
