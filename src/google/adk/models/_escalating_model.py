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

"""A model wrapper that escalates across model tiers on validation failures."""

from __future__ import annotations

from collections.abc import Awaitable
from collections.abc import Callable
from collections.abc import Sequence
from contextlib import asynccontextmanager
import copy
import inspect
import json
import logging
import sys
from typing import Any
from typing import AsyncGenerator
from typing import AsyncIterator
from typing import ClassVar
from typing import NamedTuple
from typing import TYPE_CHECKING

from google.genai import types
from pydantic import BaseModel
from pydantic import Field
from pydantic import model_validator
from pydantic import PrivateAttr
from pydantic import PydanticSchemaGenerationError
from pydantic import TypeAdapter
from pydantic import ValidationError
from typing_extensions import override

from ..features import experimental
from ..features import FeatureName
from ..utils.content_utils import extract_text_from_content
from ..utils.context_utils import Aclosing
from ._capabilities import LlmCapabilities
from .base_llm import BaseLlm
from .llm_request import LlmRequest
from .llm_response import LlmResponse
from .registry import LLMRegistry

if TYPE_CHECKING:
  from .base_llm_connection import BaseLlmConnection

logger = logging.getLogger('google_adk.' + __name__)

EscalationValidator = Callable[
    [LlmRequest, LlmResponse],
    bool | str | None | Awaitable[bool | str | None],
]
"""Deterministic response validator used by :class:`EscalatingModel`.

Returning ``True`` or ``None`` accepts the candidate response. Returning
``False`` or a non-empty reason string rejects it and triggers escalation to the
next tier when one is available.
"""


def _model_name(entry: str | BaseLlm) -> str:
  """Returns the model name for an entry of :attr:`EscalatingModel.models`."""
  return entry if isinstance(entry, str) else entry.model


_SNAPSHOT_PRIVATE = (
    '_dynamic_instructions',
    '_is_managed_agent',
    '_has_static_instruction',
    '_static_instruction_prefix_end_index',
    '_transient_user_contents',
    '_tool_appended_contents',
)
"""The private attributes of ``LlmRequest`` a rollback restores."""

_UNSNAPSHOTTED_PRIVATE: tuple[str, ...] = (
    # Set by tools before the model runs; models only read it.
    '_fenced_tool_names',
    # Immutable str | None set by the flow before the call; models only read it.
    '_session_id',
    # Per-step cache of resolved BaseLlm instances; models never edit it, and a
    # BaseLlm holds transport clients that cannot be deep-copied.
    '_resolved_models',
)
"""The private attributes of ``LlmRequest`` a rollback deliberately leaves."""


class _RequestSnapshot(NamedTuple):
  """The parts of a request that a model edits, kept for rollback."""

  contents: list[types.Content]
  config: types.GenerateContentConfig
  live_connect_config: types.LiveConnectConfig
  private: dict[str, Any]

  @classmethod
  def of(cls, llm_request: LlmRequest) -> _RequestSnapshot:
    """Captures `llm_request`, copying only what a model can change."""
    memo: dict[int, Any] = {}
    return cls(
        contents=copy.deepcopy(llm_request.contents, memo),
        config=llm_request.config.model_copy(deep=True),
        live_connect_config=(
            llm_request.live_connect_config.model_copy(deep=True)
            if llm_request.live_connect_config
            else types.LiveConnectConfig()
        ),
        private=copy.deepcopy(
            {name: getattr(llm_request, name) for name in _SNAPSHOT_PRIVATE},
            memo,
        ),
    )

  def restore(self, llm_request: LlmRequest) -> None:
    """Rolls `llm_request` back to this snapshot, in place."""
    llm_request.contents = self.contents
    llm_request.config = self.config
    llm_request.live_connect_config = self.live_connect_config
    for name, value in self.private.items():
      setattr(llm_request, name, value)


_LITELLM_MISREPORTED_500S = (
    'APIConnectionError',
    'APIResponseValidationError',
)


def _is_litellm_misreported_500(error: BaseException) -> bool:
  """Whether `error` is a litellm error whose status 500 describes nothing."""
  exceptions = getattr(sys.modules.get('litellm'), 'exceptions', None)
  if exceptions is None:
    return False
  misreported = tuple(
      candidate
      for name in _LITELLM_MISREPORTED_500S
      if isinstance(candidate := getattr(exceptions, name, None), type)
  )
  return isinstance(error, misreported)


def _status_code(error: BaseException) -> int | None:
  """Extracts the HTTP status code from a provider error, if it carries one."""
  from google.genai.errors import APIError

  if isinstance(error, APIError):
    return error.code
  if _is_litellm_misreported_500(error):
    return None
  status_code = getattr(error, 'status_code', None)
  if isinstance(status_code, int):
    return status_code
  status_code = getattr(getattr(error, 'response', None), 'status_code', None)
  return status_code if isinstance(status_code, int) else None


def _validate_response_output_schema(
    llm_request: LlmRequest,
    responses: Sequence[LlmResponse],
) -> str | None:
  """Validates `responses` text against any configured response schema.

  Args:
    llm_request: The request whose config may specify a response schema.
    responses: Completed candidate responses for the turn.

  Returns:
    A non-empty escalation reason if validation fails, or None when valid or
    when no schema check applies.
  """
  config = llm_request.config
  if config is None:
    return None
  response_schema = config.response_schema
  response_json_schema = config.response_json_schema
  if response_schema is None and response_json_schema is None:
    return None
  if any(resp.get_function_calls() for resp in responses):
    return None

  text = ''.join(
      extract_text_from_content(resp.content) for resp in responses
  )
  if isinstance(response_schema, type) and issubclass(
      response_schema, BaseModel
  ):
    try:
      response_schema.model_validate_json(text)
    except (ValidationError, ValueError) as exc:
      return (
          f'output schema validation failed for {response_schema.__name__}:'
          f' {exc}'
      )
    return None

  if response_schema is not None and not isinstance(
      response_schema, (dict, types.Schema)
  ):
    try:
      TypeAdapter(response_schema).validate_json(text)
    except PydanticSchemaGenerationError:
      pass
    except (ValidationError, ValueError) as exc:
      return f'output schema validation failed: {exc}'
    else:
      return None

  try:
    json.loads(text)
  except (json.JSONDecodeError, TypeError, ValueError) as exc:
    return f'invalid JSON output: {exc}'
  return None


@experimental(FeatureName.ESCALATING_MODEL)
class EscalatingModel(BaseLlm):
  """Tries a cascade of models from cheapest to strongest until output passes.

  Each tier in :attr:`models` is tried in order. Non-final tiers buffer their
  turn so partial streaming chunks never reach the caller before deterministic
  checks pass. When a candidate response carries an error code, a disallowed
  finish reason, invalid structured output, or fails :attr:`validator`, or
  when the tier raises a pre-yield retriable HTTP error, the request is rolled
  back to its pre-call snapshot and escalated to the next model.

  The final tier streams directly with the caller's ``stream`` flag because no
  higher tier remains to escalate to; if a trigger would still fire on its
  final response, a warning is logged and the response is yielded untouched.
  """

  DEFAULT_STATUS_CODES: ClassVar[frozenset[int]] = frozenset({
      429,
      500,
      502,
      503,
      504,
      529,
  })
  """HTTP status codes that escalate to the next model tier by default."""

  models: list[str | BaseLlm] = Field(min_length=1)
  """Ordered list of models to try, from cheapest/fastest to strongest."""

  model: str = ''
  """The first-tier model's name. Derived from :attr:`models`; do not set it."""

  escalate_on_finish_reasons: frozenset[types.FinishReason] = frozenset(
      {types.FinishReason.MALFORMED_FUNCTION_CALL}
  )
  """Finish reasons on a completed response that trigger escalation."""

  escalate_on_error_codes: bool = True
  """Whether a non-None ``error_code`` on a response triggers escalation."""

  validate_output_schema: bool = True
  """Whether invalid JSON or schema output triggers escalation."""

  retriable_status_codes: frozenset[int] = DEFAULT_STATUS_CODES
  """Pre-yield HTTP status codes that escalate to the next tier."""

  validator: EscalationValidator | None = Field(default=None, exclude=True)
  """Optional sync or async validator returning True/None or False/reason."""

  _resolved: dict[str, BaseLlm] = PrivateAttr(default_factory=dict)

  @model_validator(mode='after')
  def _derive_model_name_from_primary(self) -> EscalatingModel:
    primary_name = _model_name(self.models[0])
    if self.model and self.model != primary_name:
      raise ValueError(
          'EscalatingModel.model is derived from the first entry of `models`'
          f' and cannot be set directly: got {self.model!r}, expected'
          f' {primary_name!r}. List the models to try in `models`.'
      )
    self.model = primary_name
    return self

  def _delegate(self, entry: str | BaseLlm) -> BaseLlm:
    """Resolves an entry of :attr:`models` to a model instance."""
    if isinstance(entry, BaseLlm):
      return entry
    if entry not in self._resolved:
      self._resolved[entry] = LLMRegistry.new_llm(entry)
    return self._resolved[entry]

  def _should_escalate_on_error(self, error: BaseException) -> bool:
    """Whether `error` is a retriable status error worth escalating."""
    status_code = _status_code(error)
    return (
        status_code is not None and status_code in self.retriable_status_codes
    )

  async def _escalation_reason(
      self,
      llm_request: LlmRequest,
      responses: Sequence[LlmResponse],
  ) -> str | None:
    """Returns an escalation reason if `responses` fail, else None."""
    if self.escalate_on_error_codes:
      for resp in responses:
        if resp.error_code is not None:
          return f'error_code={resp.error_code}'

    for resp in responses:
      if (
          resp.finish_reason is not None
          and resp.finish_reason in self.escalate_on_finish_reasons
      ):
        return f'finish_reason={resp.finish_reason}'

    if self.validate_output_schema:
      schema_reason = _validate_response_output_schema(llm_request, responses)
      if schema_reason is not None:
        return schema_reason

    if self.validator is not None:
      candidate = responses[-1]
      raw_verdict = self.validator(llm_request, candidate)
      verdict: bool | str | None
      if inspect.isawaitable(raw_verdict):
        verdict = await raw_verdict
      else:
        verdict = raw_verdict
      if verdict is False:
        return 'custom validator returned False'
      if isinstance(verdict, str) and verdict:
        return verdict

    return None

  @property
  @override
  def capabilities(self) -> LlmCapabilities:
    """The first-tier model's capabilities."""
    return self._delegate(self.models[0]).capabilities

  @override
  async def generate_content_async(
      self, llm_request: LlmRequest, stream: bool = False
  ) -> AsyncGenerator[LlmResponse, None]:
    """Generates content, escalating across tiers when validation fails.

    Args:
      llm_request: The request to send.
      stream: Whether to stream the response. Non-final tiers buffer their turn
        before validation so partial chunks never leak across an escalation; the
        final tier streams directly.

    Yields:
      The accepted model responses.

    Raises:
      Exception: Any non-retriable error, any error raised by the final tier,
        or any error raised after the final tier starts yielding chunks.
    """
    last_index = len(self.models) - 1

    for index, entry in enumerate(self.models):
      delegate = self._delegate(entry)
      is_last = index == last_index
      pristine = _RequestSnapshot.of(llm_request) if not is_last else None
      llm_request.model = delegate.model
      response_yielded = False

      try:
        if is_last:
          async with Aclosing(
              delegate.generate_content_async(llm_request, stream=stream)
          ) as agen:
            async for llm_response in agen:
              response_yielded = True
              if not llm_response.partial:
                reason = await self._escalation_reason(
                    llm_request, [llm_response]
                )
                if reason is not None:
                  logger.warning(
                      'Final tier model %s triggered escalation (%s), but no'
                      ' higher tier remains; returning response untouched.',
                      delegate.model,
                      reason,
                  )
              yield llm_response
          return

        buffered: list[LlmResponse] = []
        async with Aclosing(
            delegate.generate_content_async(llm_request, stream=stream)
        ) as agen:
          async for llm_response in agen:
            buffered.append(llm_response)

        if not buffered:
          logger.warning(
              'Model %s yielded no responses; escalating to the next model.',
              delegate.model,
          )
          if pristine is not None:
            pristine.restore(llm_request)
          continue

        non_partial = [r for r in buffered if not r.partial]
        check_responses = non_partial if non_partial else buffered
        reason = await self._escalation_reason(llm_request, check_responses)
        if reason is not None:
          logger.warning(
              'Model %s response triggered escalation (%s); escalating to the'
              ' next model.',
              delegate.model,
              reason,
          )
          if pristine is not None:
            pristine.restore(llm_request)
          continue

        response_yielded = True
        for item in buffered:
          yield item
        return
      except Exception as error:  # pylint: disable=broad-except
        if (
            response_yielded
            or is_last
            or not self._should_escalate_on_error(error)
        ):
          raise
        logger.warning(
            'Model %s failed with status %s; escalating to the next model.',
            delegate.model,
            _status_code(error),
        )
        if pristine is not None:
          pristine.restore(llm_request)

  @override
  @asynccontextmanager
  async def connect(
      self, llm_request: LlmRequest
  ) -> AsyncIterator[BaseLlmConnection]:
    """Opens a live connection using the first model tier.

    Bidirectional live sessions stream continuously and cannot be buffered or
    replayed for quality escalation, so live connections delegate directly to
    ``models[0]``.

    Args:
      llm_request: The request to open the connection with.

    Yields:
      The live connection from ``models[0]``.
    """
    delegate = self._delegate(self.models[0])
    llm_request.model = delegate.model
    async with delegate.connect(llm_request) as connection:
      yield connection

  @override
  def _supports_dynamic_instruction_routing(self) -> bool:
    unresolved: list[str] = []
    for entry in self.models:
      if isinstance(entry, BaseLlm):
        if not entry._supports_dynamic_instruction_routing():  # pylint: disable=protected-access
          return False
      elif (built := self._resolved.get(entry)) is not None:
        if not built._supports_dynamic_instruction_routing():  # pylint: disable=protected-access
          return False
      else:
        unresolved.append(entry)
    return all(
        _model_name_supports_dynamic_instruction_routing(entry)
        for entry in unresolved
    )


def _model_name_supports_dynamic_instruction_routing(model: str) -> bool:
  try:
    prefix, actual_model = LLMRegistry._parse_model(model)  # pylint: disable=protected-access
    cls = LLMRegistry.resolve(model)
  except (ImportError, ValueError):
    return False
  resolved_model = (
      actual_model
      if prefix and LLMRegistry._match_prefix(prefix, cls.__name__)  # pylint: disable=protected-access
      else model
  )
  supported = cls._supports_dynamic_instruction_routing_for_model(  # pylint: disable=protected-access
      resolved_model
  )
  if supported is not None:
    return supported
  try:
    return cls(model=resolved_model)._supports_dynamic_instruction_routing()  # pylint: disable=protected-access
  except Exception:  # pylint: disable=broad-except
    logger.debug(
        'Assuming model %r does not support dynamic instruction routing after'
        ' instantiation failed.',
        resolved_model,
        exc_info=True,
    )
    return False
