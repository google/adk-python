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

"""Trigger endpoints for batch and event-driven agent invocations.

Provides /trigger/pubsub and /trigger/eventarc endpoints
that enable ADK agents to process Pub/Sub push messages and Eventarc events
without requiring
pre-created sessions.

Features include:
  - Semaphore-based concurrency control to stay within LLM model quota
  - Automatic retry with exponential backoff on 429 / RESOURCE_EXHAUSTED
  - Transient error detection to signal upstream services to retry
  - Delivery identity in session state so tools can recognize redeliveries
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import json
import logging
import os
import random
from typing import Any
from typing import Awaitable
from typing import Callable
from typing import Literal
from typing import TYPE_CHECKING
import uuid

from fastapi import Depends
from fastapi import FastAPI
from fastapi import HTTPException
from fastapi import Request
from google.auth.transport import requests as google_auth_requests
from google.genai import types
from google.oauth2 import id_token as google_id_token
from pydantic import BaseModel
from pydantic import Field

from ..agents.run_config import RunConfig
from ..events._branch_path import BranchPath
from ..events.event import Event
from ..flows.llm_flows.core._finalizer import has_meaningful_content
from ..flows.llm_flows.core._model_call import NO_CONTENT_ERROR_CODE
from ..utils._error_reporting import report_error
from ..utils.context_utils import Aclosing

if TYPE_CHECKING:
  from collections.abc import Sequence

  from .api_server import ApiServer

logger = logging.getLogger("google_adk." + __name__)

TAG_TRIGGERS = "Triggers"

# ---------------------------------------------------------------------------
# Concurrency & retry defaults
# ---------------------------------------------------------------------------

DEFAULT_MAX_CONCURRENT = int(os.environ.get("ADK_TRIGGER_MAX_CONCURRENT", "10"))
"""Maximum concurrent agent invocations across all trigger requests."""

DEFAULT_MAX_RETRIES = int(os.environ.get("ADK_TRIGGER_MAX_RETRIES", "3"))
"""Maximum retry attempts for transient (429) errors per row."""

DEFAULT_RETRY_BASE_DELAY = float(
    os.environ.get("ADK_TRIGGER_RETRY_BASE_DELAY", "1.0")
)
"""Base delay in seconds for exponential backoff."""

DEFAULT_RETRY_MAX_DELAY = float(
    os.environ.get("ADK_TRIGGER_RETRY_MAX_DELAY", "30.0")
)
"""Maximum delay in seconds for exponential backoff."""

TRIGGER_DELIVERY_STATE_KEY = "trigger_delivery"
"""Session state key holding the identity of the delivery that started a run.

Pub/Sub and Eventarc redeliver a message whenever the endpoint does not
acknowledge it, and every delivery runs the agent in a new session with fresh
state, so nothing an earlier attempt wrote to session state is visible to the
redelivery. A tool with side effects should instead derive an idempotency key
from this value and deduplicate where the side effect happens: pass the key to
the provider (for example a payment API's idempotency key) or check it against
an external store.

The value is a dict with:

  - ``source``: ``"pubsub"`` or ``"eventarc"``.
  - ``id``: the Pub/Sub ``messageId`` or the CloudEvents ``id``, which stay
    the same across redeliveries of one message. ``None`` if the request did
    not carry one.
  - ``subscription`` and ``publish_time`` for Pub/Sub, or ``event_source``
    and ``type`` for Eventarc.

``id`` alone is not globally unique: a Pub/Sub ``messageId`` is unique only
within its topic, and every subscription on the topic receives the message,
while a CloudEvents ``id`` is unique only within its source. Build the key
from ``subscription`` and ``id`` for Pub/Sub, and from ``event_source`` and
``id`` for Eventarc.
"""


# ---------------------------------------------------------------------------
# Transient error detection
# ---------------------------------------------------------------------------


class TransientError(Exception):
  """A transient or retryable error (e.g., a 429 status code)."""


def _is_transient_error(error: Exception) -> bool:
  """Check if an exception represents a transient rate-limit error.

  Checks both the exception type (for google-api-core exceptions) and
  the error message string as a fallback for wrapped or generic errors.
  """
  # Check google.api_core exception types when available.
  try:
    from google.api_core import exceptions as api_exceptions

    if isinstance(error, api_exceptions.ResourceExhausted):
      return True
    if isinstance(error, api_exceptions.TooManyRequests):
      return True
  except ImportError:
    pass

  err_msg = str(error).lower()
  return (
      "429" in err_msg
      or "resource_exhausted" in err_msg
      or "rate limit" in err_msg
      or "quota" in err_msg
  )


# ---------------------------------------------------------------------------
# Runs that end in an error event
# ---------------------------------------------------------------------------


def _are_parallel(event: Event, other: Event) -> bool:
  """Returns whether the events are on branches that run side by side."""
  branches = [BranchPath.from_string(e.branch) for e in (event, other)]
  return BranchPath.common_prefix(branches) not in branches


def _unrecovered_error(events: list[Event]) -> Event | None:
  """Returns the error event that the run ended with, or None if it ended well.

  An agent reports a blocked, malformed or empty model response, or a failed
  remote agent, in an event instead of raising. The run recovered from the error
  if it went on afterwards. A parallel branch that goes on does not count.
  """
  errors: list[Event] = []
  active_agents: set[str] = set()
  for event in events:
    if event._is_node_exception:
      # If the run went on, the node was retried or its caller handled the
      # exception. If not, the run raises it.
      continue
    if event.error_code == NO_CONTENT_ERROR_CODE and (
        event.author in active_agents
    ):
      # An agent that has answered or called a tool may have nothing to add.
      continue
    has_result = event.output is not None or has_meaningful_content(event)
    # An answer that was cut off is still an answer.
    is_cut_off = has_result and (
        event.error_code == types.FinishReason.MAX_TOKENS
    )
    if (event.error_code or event.error_message) and not is_cut_off:
      errors.append(event)
    elif has_result:
      active_agents.add(event.author)
      errors = [error for error in errors if _are_parallel(error, event)]
  return errors[-1] if errors else None


# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------


class PubSubMessage(BaseModel):
  """Inner message payload from a Pub/Sub push subscription."""

  data: str | None = Field(
      default=None, description="Base64-encoded message data."
  )
  attributes: dict[str, str] | None = Field(
      default=None, description="Message attributes."
  )
  messageId: str | None = Field(default=None, description="Pub/Sub message ID.")
  publishTime: str | None = Field(
      default=None, description="Publish timestamp."
  )


class PubSubTriggerRequest(BaseModel):
  """Pub/Sub push subscription request format.

  See: https://cloud.google.com/pubsub/docs/push#receive_push
  """

  message: PubSubMessage
  subscription: str | None = Field(
      default=None,
      description="Full subscription name (e.g. projects/p/subscriptions/s).",
  )


class EventarcTriggerRequest(BaseModel):
  """Eventarc / CloudEvents request format.

  Eventarc delivers events as CloudEvents over HTTP in two modes:

  1. **Structured content mode** (JSON body): All CloudEvents attributes
     and the event data are in the JSON body.  Used by direct HTTP callers.
  2. **Binary content mode** (Eventarc default): CloudEvents attributes are
     sent as ``ce-*`` HTTP headers, and the body contains only the event
     data — typically a Pub/Sub message wrapper for Pub/Sub-sourced events:
     ``{"message": {"data": "<base64>", ...}, "subscription": "..."}``.

  See: https://cloud.google.com/eventarc/docs/cloudevents
  """

  # In structured mode, ``data`` is always present.
  # In binary mode, the entire body is the data (often a Pub/Sub wrapper).
  data: dict[str, Any] | None = Field(
      default=None, description="Event payload data (structured mode)."
  )
  source: str | None = Field(
      default=None, description="CloudEvents source attribute."
  )
  type: str | None = Field(
      default=None, description="CloudEvents type attribute."
  )
  id: str | None = Field(default=None, description="CloudEvents id attribute.")
  time: str | None = Field(
      default=None, description="CloudEvents time attribute."
  )
  specversion: str | None = Field(
      default=None, description="CloudEvents specversion attribute."
  )

  # Binary mode: Pub/Sub message wrapper fields.
  message: PubSubMessage | None = Field(
      default=None,
      description=(
          "Pub/Sub message wrapper (binary content mode from Eventarc)."
      ),
  )
  subscription: str | None = Field(
      default=None,
      description=(
          "Pub/Sub subscription name (binary content mode from Eventarc)."
      ),
  )

  model_config = {"extra": "allow"}


class TriggerResponse(BaseModel):
  """Standard response for Pub/Sub and Eventarc triggers."""

  status: Literal["success", "error"] = Field(
      description="Processing status: 'success' or error."
  )


def _make_trigger_user_id(
    raw_value: str | None,
    *,
    default: str,
) -> str:
  """Normalize trigger metadata into a session-safe user_id."""
  if not raw_value:
    return default

  normalized = raw_value.strip().strip("/")
  if not normalized:
    return default

  return normalized.replace("/", "--")


class GoogleOidcVerifier:
  """Verifies the request's OIDC bearer token."""

  def __init__(self, audience: str, allowed_emails: list[str] | None = None):
    self._audience = audience
    self._allowed_emails = allowed_emails
    self._http_request = google_auth_requests.Request()

  async def __call__(self, request: Request) -> None:
    auth_header = request.headers.get("Authorization", "")
    scheme, _, token = auth_header.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
      raise HTTPException(
          status_code=401,
          detail="Missing or malformed Authorization bearer token.",
      )

    try:
      claims = await asyncio.to_thread(
          google_id_token.verify_oauth2_token,
          token.strip(),
          self._http_request,
          self._audience,
      )
      if self._allowed_emails:
        if (
            claims.get("email_verified") is not True
            or claims.get("email") not in self._allowed_emails
        ):
          raise HTTPException(
              status_code=403,
              detail="Untrusted token principal.",
          )
    except HTTPException:
      raise
    except Exception as e:
      logger.warning("OIDC token verification failed: %s", e)
      raise HTTPException(
          status_code=401,
          detail="OIDC token verification failed.",
      ) from e


# ---------------------------------------------------------------------------
# Trigger Router
# ---------------------------------------------------------------------------


class TriggerRouter:
  """A router that registers /trigger/* routes on a FastAPI application.

  Each trigger endpoint auto-creates an ephemeral session, runs the agent,
  and returns the result in the format expected by the calling service.

  Features include:
    - Semaphore limits concurrent agent calls (default: 10)
    - Transient errors (429 / RESOURCE_EXHAUSTED) are retried with
      exponential backoff + jitter
  """

  DEFAULT_TRIGGER_SOURCES: list[str] = []
  """Trigger sources registered when ``trigger_sources`` is not specified.
  By default, no triggers are registered to require explicit opt-in via CLI.
  """
  VALID_TRIGGER_SOURCES = ["pubsub", "eventarc"]
  """All trigger sources supported by this router."""

  def __init__(
      self,
      adk_web_server: ApiServer,
      *,
      trigger_sources: Sequence[str] | None = None,
      max_concurrent: int = DEFAULT_MAX_CONCURRENT,
      max_retries: int = DEFAULT_MAX_RETRIES,
      retry_base_delay: float = DEFAULT_RETRY_BASE_DELAY,
      retry_max_delay: float = DEFAULT_RETRY_MAX_DELAY,
      verifier: Callable[[Request], None | Awaitable[None]] | None = None,
  ):
    self._server = adk_web_server
    # When set, every /trigger/* request must be verified by this callable
    # (e.g. GoogleOidcVerifier). When None (the default), the endpoints
    # stay unauthenticated and rely on the deployment platform for access
    # control, preserving existing behavior.
    self._verifier = verifier
    resolved_sources = (
        trigger_sources
        if trigger_sources is not None
        else self.DEFAULT_TRIGGER_SOURCES
    )
    unknown = set(resolved_sources) - set(self.VALID_TRIGGER_SOURCES)
    if unknown:
      logger.warning(
          "Unknown trigger source(s) ignored: %s. Valid sources: %s",
          ", ".join(sorted(unknown)),
          ", ".join(self.VALID_TRIGGER_SOURCES),
      )
    self._trigger_sources = [
        s for s in resolved_sources if s in self.VALID_TRIGGER_SOURCES
    ]
    self._semaphore = asyncio.Semaphore(max_concurrent)
    self._max_retries = max_retries
    self._retry_base_delay = retry_base_delay
    self._retry_max_delay = retry_max_delay

  async def _run_agent(
      self,
      *,
      app_name: str,
      user_id: str,
      message_text: str,
      session_id: str,
      session_state: dict[str, Any] | None = None,
  ) -> list[Event]:
    """Run the agent with an auto-created ephemeral session.

    Acquires the concurrency semaphore before execution to prevent
    overwhelming the LLM model quota.

    Args:
      app_name: The target application / agent name.
      user_id: Identifier for observability (derived from trigger metadata).
      message_text: The text input to send to the agent.
      session_id: The session ID to use.
      session_state: Initial state for the session if it has to be created.

    Returns:
      List of events produced by the agent invocation.
    """
    async with self._semaphore:

      runner = await self._server.get_runner_async(app_name)

      session = await self._server.session_service.get_session(
          app_name=app_name,
          user_id=user_id,
          session_id=session_id,
      )
      if not session:
        session = await self._server.session_service.create_session(
            app_name=app_name,
            user_id=user_id,
            state=session_state,
            session_id=session_id,
        )

      new_message = types.Content(
          role="user",
          parts=[types.Part(text=message_text)],
      )

      max_llm_calls = getattr(self._server, "max_llm_calls", None)
      run_config = (
          RunConfig(max_llm_calls=max_llm_calls)
          if max_llm_calls is not None
          else None
      )

      events: list[Event] = []
      async with Aclosing(
          runner.run_async(
              user_id=user_id,
              session_id=session.id,
              new_message=new_message,
              run_config=run_config,
          )
      ) as agen:
        async for event in agen:
          events.append(event)

      return events

  async def _run_agent_with_retry(
      self,
      *,
      app_name: str,
      user_id: str,
      message_text: str,
      delivery: dict[str, Any] | None = None,
  ) -> list[Event]:
    """Run the agent with retry on transient errors.

    Uses exponential backoff with jitter to handle 429 rate-limit errors.
    After max_retries exhausted, raises TransientError to signal the
    upstream service (Pub/Sub, Eventarc) to retry at a higher level.

    Args:
      app_name: The target application / agent name.
      user_id: Identifier for observability.
      message_text: The text input to send to the agent.
      delivery: Identity of the upstream delivery, stored in session state
        under ``TRIGGER_DELIVERY_STATE_KEY``.

    Returns:
      List of events produced by the agent invocation.

    Raises:
      TransientError: When retries are exhausted on a transient error.
      RuntimeError: When the run ended in an error that the agent reported in an
        event instead of raising it.
      Exception: For non-transient errors, re-raised immediately.
    """
    last_error: Exception | None = None
    session_id = str(uuid.uuid4())
    session_state = (
        {TRIGGER_DELIVERY_STATE_KEY: delivery} if delivery is not None else None
    )

    for attempt in range(self._max_retries + 1):
      try:
        events = await self._run_agent(
            app_name=app_name,
            user_id=user_id,
            message_text=message_text,
            session_id=session_id,
            session_state=session_state,
        )
      except Exception as e:
        if not _is_transient_error(e):
          raise

        last_error = e
        if attempt < self._max_retries:
          # Exponential backoff with jitter
          delay = min(
              self._retry_base_delay * (2**attempt),
              self._retry_max_delay,
          )
          jitter = random.uniform(0, delay * 0.5)
          total_delay = delay + jitter
          logger.warning(
              "Transient error (attempt %d/%d), retrying in %.1fs: %s",
              attempt + 1,
              self._max_retries + 1,
              total_delay,
              e,
          )
          await asyncio.sleep(total_delay)
        else:
          logger.exception(
              "Transient error persisted after %d attempts: %s",
              self._max_retries + 1,
              e,
          )
      else:
        # The upstream service only sees the status code, so the request has to
        # fail or the message is acknowledged and lost. This is outside the
        # `try` because a run that has finished must not be repeated here.
        if error := _unrecovered_error(events):
          reason = ": ".join(
              filter(None, (error.error_code, error.error_message))
          )
          raise RuntimeError(f"Agent run ended in an error: {reason}")
        return events

    # The cause carries the provider's error text, which is for the log only --
    # chain it rather than formatting it into a message that reaches the caller.
    raise TransientError(
        f"Rate limit exceeded after {self._max_retries + 1} attempts."
    ) from last_error

  def register(self, app: FastAPI) -> None:
    """Register /trigger/* routes on the FastAPI app.

    Only endpoints whose source name appears in ``self._trigger_sources``
    are registered.
    """

    async def _verify_auth(request: Request) -> None:
      if self._verifier:
        res = self._verifier(request)
        if inspect.isawaitable(res):
          await res

    auth_dependencies = [Depends(_verify_auth)] if self._verifier else []

    if "pubsub" in self._trigger_sources:

      @app.post(
          "/apps/{app_name}/trigger/pubsub",
          response_model=TriggerResponse,
          tags=[TAG_TRIGGERS],
          summary="Pub/Sub push subscription trigger",
          description=(
              "Processes a message from a Pub/Sub push subscription."
              " Returns 200 on success; errors trigger Pub/Sub retry."
              " Includes automatic retry with backoff on 429 errors."
              " The messageId is stored in session state under"
              f" '{TRIGGER_DELIVERY_STATE_KEY}' so tools can detect"
              " redeliveries."
          ),
          dependencies=auth_dependencies,
      )
      async def trigger_pubsub(
          app_name: str, req: PubSubTriggerRequest, request: Request
      ) -> TriggerResponse:
        user_id = _make_trigger_user_id(
            req.subscription, default="pubsub-caller"
        )

        decoded_data = None
        data_payload = None
        if req.message.data:
          try:
            decoded_data = base64.b64decode(req.message.data).decode("utf-8")
            try:
              data_payload = json.loads(decoded_data)
            except json.JSONDecodeError:
              data_payload = decoded_data
          except Exception as e:
            raise HTTPException(
                status_code=400,
                detail=report_error(
                    logger,
                    e,
                    summary="Invalid base64 message data.",
                    log_message="Failed to decode Pub/Sub message data",
                ),
            ) from e

        message_text = json.dumps(
            {"data": data_payload, "attributes": req.message.attributes or {}}
        )

        logger.info(
            "Pub/Sub trigger: subscription=%s, messageId=%s",
            req.subscription,
            req.message.messageId,
        )

        try:
          await self._run_agent_with_retry(
              app_name=app_name,
              user_id=user_id,
              message_text=message_text,
              delivery={
                  "source": "pubsub",
                  "id": req.message.messageId,
                  "subscription": req.subscription,
                  "publish_time": req.message.publishTime,
              },
          )
        except TransientError as te:
          raise HTTPException(
              status_code=500,
              detail=report_error(
                  logger,
                  te,
                  summary="Rate limit exceeded (429). Retryable.",
                  log_message="Pub/Sub: transient error after retries",
              ),
          ) from te
        except Exception as e:
          raise HTTPException(
              status_code=500,
              detail=report_error(
                  logger,
                  e,
                  summary="Agent processing failed.",
                  log_message="Error processing Pub/Sub message",
              ),
          ) from e

        return TriggerResponse(status="success")

    if "eventarc" in self._trigger_sources:

      @app.post(
          "/apps/{app_name}/trigger/eventarc",
          response_model=TriggerResponse,
          tags=[TAG_TRIGGERS],
          summary="Eventarc / CloudEvents trigger",
          description=(
              "Processes a CloudEvent delivered by Eventarc."
              " Returns 200 on success; errors trigger Eventarc retry."
              " Includes automatic retry with backoff on 429 errors."
              " The event id is stored in session state under"
              f" '{TRIGGER_DELIVERY_STATE_KEY}' so tools can detect"
              " redeliveries."
          ),
          dependencies=auth_dependencies,
      )
      async def trigger_eventarc(
          app_name: str, req: EventarcTriggerRequest, request: Request
      ) -> TriggerResponse:
        user_id = _make_trigger_user_id(
            req.source or request.headers.get("ce-source"),
            default="eventarc-caller",
        )

        event_type = req.type or request.headers.get("ce-type")
        event_id = req.id or request.headers.get("ce-id")
        if not event_id and req.message:
          # A Pub/Sub-wrapped event may arrive without a CloudEvents id; its
          # messageId is just as stable across redeliveries.
          event_id = req.message.messageId

        logger.info(
            "Eventarc trigger: source=%s, type=%s, id=%s",
            user_id,
            event_type,
            event_id,
        )

        # Extract message text — support both structured and binary modes.
        if req.message:
          # Binary content mode (Eventarc default): body is a Pub/Sub
          # message wrapper with base64-encoded data.
          data_payload = None
          if req.message.data:
            try:
              decoded_data = base64.b64decode(req.message.data).decode("utf-8")
              try:
                data_payload = json.loads(decoded_data)
              except json.JSONDecodeError:
                data_payload = decoded_data
            except Exception:
              data_payload = req.message.data

          message_text = json.dumps(
              {"data": data_payload, "attributes": req.message.attributes or {}}
          )
        elif req.data is not None:
          # Structured content mode: ``data`` dict in body.
          if (
              isinstance(req.data, dict)
              and "message" in req.data
              and isinstance(req.data["message"], dict)
              and "data" in req.data["message"]
          ):
            try:
              decoded_data = base64.b64decode(
                  req.data["message"]["data"]
              ).decode("utf-8")
              try:
                data_payload = json.loads(decoded_data)
              except json.JSONDecodeError:
                data_payload = decoded_data
            except Exception:
              data_payload = req.data["message"]["data"]

            message_text = json.dumps({
                "data": data_payload,
                "attributes": req.data["message"].get("attributes") or {},
            })
          else:
            # Direct CloudEvent
            message_text = json.dumps({
                "data": req.data,
                "attributes": {
                    "ce-id": req.id or request.headers.get("ce-id"),
                    "ce-type": req.type or request.headers.get("ce-type"),
                    "ce-source": req.source or request.headers.get("ce-source"),
                    "ce-specversion": (
                        req.specversion or request.headers.get("ce-specversion")
                    ),
                },
            })
        else:
          # Fallback: serialize whatever we got.
          message_text = json.dumps({
              "data": req.model_dump(exclude_unset=True),
              "attributes": {
                  "ce-id": req.id or request.headers.get("ce-id"),
                  "ce-type": req.type or request.headers.get("ce-type"),
                  "ce-source": req.source or request.headers.get("ce-source"),
                  "ce-specversion": (
                      req.specversion or request.headers.get("ce-specversion")
                  ),
              },
          })

        try:
          await self._run_agent_with_retry(
              app_name=app_name,
              user_id=user_id,
              message_text=message_text,
              delivery={
                  "source": "eventarc",
                  "id": event_id,
                  "event_source": (
                      req.source or request.headers.get("ce-source")
                  ),
                  "type": event_type,
              },
          )
        except TransientError as te:
          raise HTTPException(
              status_code=500,
              detail=report_error(
                  logger,
                  te,
                  summary="Rate limit exceeded (429). Retryable.",
                  log_message="Eventarc: transient error after retries",
              ),
          ) from te
        except Exception as e:
          raise HTTPException(
              status_code=500,
              detail=report_error(
                  logger,
                  e,
                  summary="Agent processing failed.",
                  log_message="Error processing Eventarc event",
              ),
          ) from e

        return TriggerResponse(status="success")
