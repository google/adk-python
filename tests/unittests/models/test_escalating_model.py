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

"""Tests for EscalatingModel."""

from __future__ import annotations

import contextlib
import logging
import sys
import threading
from typing import AsyncGenerator
from unittest import mock

from google.adk.agents.llm_agent import LlmAgent
from google.adk.features import FeatureName
from google.adk.features._feature_registry import temporary_feature_override
from google.adk.models import EscalatingModel
from google.adk.models import registry as llm_registry
from google.adk.models._capabilities import LlmCapabilities
from google.adk.models._escalating_model import _SNAPSHOT_PRIVATE
from google.adk.models._escalating_model import _status_code
from google.adk.models._escalating_model import _UNSNAPSHOTTED_PRIVATE
from google.adk.models._transient_user_content import append_tool_content
from google.adk.models._transient_user_content import is_tool_appended_content
from google.adk.models.base_llm import BaseLlm
from google.adk.models.base_llm_connection import BaseLlmConnection
from google.adk.models.google_llm import Gemini
from google.adk.models.lite_llm import LiteLlm
from google.adk.models.llm_request import _is_transient_user_content
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.models.registry import LLMRegistry
from google.adk.tools.base_tool import BaseTool
from google.genai import errors as genai_errors
from google.genai import types
import httpx
import litellm
import pydantic
import pytest

from .. import testing_utils


class _FakeLlm(BaseLlm):
  """A fake model yielding configured responses or raising an error."""

  responses: list[LlmResponse] = pydantic.Field(default_factory=list)
  error: Exception | None = None
  error_after: int = 0
  seen_request_models: list[str | None] = pydantic.Field(default_factory=list)
  seen_contents: list[str | None] = pydantic.Field(default_factory=list)
  seen_stream_flags: list[bool] = pydantic.Field(default_factory=list)

  @property
  def capabilities(self) -> LlmCapabilities:
    return LlmCapabilities(output_schema_and_tools=True)

  async def generate_content_async(
      self, llm_request: LlmRequest, stream: bool = False
  ) -> AsyncGenerator[LlmResponse, None]:
    self.seen_request_models.append(llm_request.model)
    self.seen_stream_flags.append(stream)
    self.seen_contents = [
        part.text
        for content in llm_request.contents
        for part in (content.parts or [])
    ]
    for index in range(self.error_after):
      yield (
          self.responses[index]
          if index < len(self.responses)
          else self._default_response(partial=stream)
      )
    if self.error is not None:
      raise self.error
    if self.responses:
      for response in self.responses:
        yield response
    else:
      yield self._default_response()

  def _default_response(self, *, partial: bool | None = None) -> LlmResponse:
    return LlmResponse(
        content=types.Content(
            role='model', parts=[types.Part(text=self.model)]
        ),
        partial=partial,
    )


def _text_response(
    text: str,
    *,
    partial: bool | None = None,
    finish_reason: types.FinishReason | None = None,
    error_code: str | None = None,
) -> LlmResponse:
  return LlmResponse(
      content=types.Content(role='model', parts=[types.Part(text=text)]),
      partial=partial,
      finish_reason=finish_reason,
      error_code=error_code,
  )


def _rate_limited() -> genai_errors.ClientError:
  return genai_errors.ClientError(429, {'error': {'message': 'slow down'}})


def _request() -> LlmRequest:
  return LlmRequest(
      model='unset',
      contents=[types.Content(role='user', parts=[types.Part(text='hi')])],
      config=types.GenerateContentConfig(),
  )


async def _collect(
    model: BaseLlm, request: LlmRequest, *, stream: bool = False
) -> list[LlmResponse]:
  return [
      response
      async for response in model.generate_content_async(request, stream=stream)
  ]


# --- Construction, validation, and feature gating ---


def test_model_name_defaults_to_primary():
  escalating = EscalatingModel(models=['gemini-2.5-flash', 'gemini-2.5-pro'])

  assert escalating.model == 'gemini-2.5-flash'


def test_model_name_defaults_to_primary_instance():
  escalating = EscalatingModel(
      models=[_FakeLlm(model='fast-tier'), 'gemini-2.5-pro']
  )

  assert escalating.model == 'fast-tier'


def test_setting_model_directly_is_rejected():
  with pytest.raises(pydantic.ValidationError, match='derived from'):
    EscalatingModel(models=['gemini-2.5-flash'], model='custom-name')


def test_model_dump_round_trips():
  escalating = EscalatingModel(
      models=['gemini-2.5-flash', 'gemini-2.5-pro'],
      validator=lambda req, resp: True,
  )

  restored = EscalatingModel.model_validate(escalating.model_dump())

  assert restored.model == 'gemini-2.5-flash'
  assert restored.models == ['gemini-2.5-flash', 'gemini-2.5-pro']
  assert restored.validator is None


def test_empty_models_is_rejected():
  with pytest.raises(pydantic.ValidationError):
    EscalatingModel(models=[])


def test_names_are_not_resolved_at_construction():
  escalating = EscalatingModel(models=['gemini-2.5-flash', 'nonexistent-model'])

  assert escalating.model == 'gemini-2.5-flash'


def test_disabled_feature_flag_raises_runtime_error():
  with temporary_feature_override(FeatureName.ESCALATING_MODEL, False):
    with pytest.raises(RuntimeError, match='ESCALATING_MODEL'):
      EscalatingModel(models=['gemini-2.5-flash'])


async def test_string_entries_are_resolved_once(
    monkeypatch: pytest.MonkeyPatch,
):
  created: list[str] = []

  def _new_llm(model: str) -> BaseLlm:
    created.append(model)
    return _FakeLlm(model=model)

  monkeypatch.setattr(LLMRegistry, 'new_llm', staticmethod(_new_llm))
  escalating = EscalatingModel(models=['named-tier'])

  responses = await _collect(escalating, _request())
  await _collect(escalating, _request())

  assert [r.content.parts[0].text for r in responses] == ['named-tier']
  assert created == ['named-tier']


# --- Escalation triggers ---


async def test_primary_success_does_not_touch_higher_tier():
  strong = _FakeLlm(model='strong')
  escalating = EscalatingModel(models=[_FakeLlm(model='fast'), strong])

  responses = await _collect(escalating, _request())

  assert [r.content.parts[0].text for r in responses] == ['fast']
  assert not strong.seen_request_models


async def test_escalates_on_malformed_function_call_finish_reason():
  fast = _FakeLlm(
      model='fast',
      responses=[
          LlmResponse(
              content=types.Content(role='model', parts=[]),
              finish_reason=types.FinishReason.MALFORMED_FUNCTION_CALL,
          )
      ],
  )
  strong = _FakeLlm(model='strong', responses=[_text_response('fixed')])
  escalating = EscalatingModel(models=[fast, strong])

  responses = await _collect(escalating, _request())

  assert [r.content.parts[0].text for r in responses] == ['fixed']
  assert fast.seen_request_models == ['fast']
  assert strong.seen_request_models == ['strong']


async def test_custom_escalate_on_finish_reasons():
  fast = _FakeLlm(
      model='fast',
      responses=[
          _text_response(
              'truncated', finish_reason=types.FinishReason.MAX_TOKENS
          )
      ],
  )
  strong = _FakeLlm(model='strong', responses=[_text_response('complete')])
  escalating = EscalatingModel(
      models=[fast, strong],
      escalate_on_finish_reasons=frozenset({types.FinishReason.MAX_TOKENS}),
  )

  responses = await _collect(escalating, _request())

  assert [r.content.parts[0].text for r in responses] == ['complete']


async def test_escalates_on_error_code_when_enabled():
  fast = _FakeLlm(
      model='fast',
      responses=[LlmResponse(error_code='SAFETY', error_message='blocked')],
  )
  strong = _FakeLlm(model='strong', responses=[_text_response('ok')])
  escalating = EscalatingModel(models=[fast, strong])

  responses = await _collect(escalating, _request())

  assert [r.content.parts[0].text for r in responses] == ['ok']


async def test_does_not_escalate_on_error_code_when_disabled():
  fast = _FakeLlm(
      model='fast',
      responses=[LlmResponse(error_code='SAFETY', error_message='blocked')],
  )
  strong = _FakeLlm(model='strong', responses=[_text_response('ok')])
  escalating = EscalatingModel(
      models=[fast, strong], escalate_on_error_codes=False
  )

  responses = await _collect(escalating, _request())

  assert len(responses) == 1
  assert responses[0].error_code == 'SAFETY'
  assert not strong.seen_request_models


class _AnswerSchema(pydantic.BaseModel):
  answer: str
  confidence: int = pydantic.Field(ge=0, le=100)


async def test_escalates_on_invalid_json_for_pydantic_output_schema():
  fast = _FakeLlm(model='fast', responses=[_text_response('not json at all')])
  strong = _FakeLlm(
      model='strong',
      responses=[_text_response('{"answer": "ok", "confidence": 95}')],
  )
  escalating = EscalatingModel(models=[fast, strong])
  request = _request()
  request.set_output_schema(_AnswerSchema)

  responses = await _collect(escalating, request)

  assert [r.content.parts[0].text for r in responses] == [
      '{"answer": "ok", "confidence": 95}'
  ]


async def test_escalates_on_pydantic_schema_validation_failure():
  fast = _FakeLlm(
      model='fast',
      responses=[_text_response('{"answer": "ok", "confidence": 999}')],
  )
  strong = _FakeLlm(
      model='strong',
      responses=[_text_response('{"answer": "ok", "confidence": 80}')],
  )
  escalating = EscalatingModel(models=[fast, strong])
  request = _request()
  request.set_output_schema(_AnswerSchema)

  responses = await _collect(escalating, request)

  assert [r.content.parts[0].text for r in responses] == [
      '{"answer": "ok", "confidence": 80}'
  ]


async def test_valid_pydantic_schema_with_thought_part_does_not_escalate():
  fast = _FakeLlm(
      model='fast',
      responses=[
          LlmResponse(
              content=types.Content(
                  role='model',
                  parts=[
                      types.Part(text='thinking about json...', thought=True),
                      types.Part(text='{"answer": "done", "confidence": 90}'),
                  ],
              )
          )
      ],
  )
  strong = _FakeLlm(model='strong')
  escalating = EscalatingModel(models=[fast, strong])
  request = _request()
  request.set_output_schema(_AnswerSchema)

  responses = await _collect(escalating, request)

  assert len(responses) == 1
  assert not strong.seen_request_models


async def test_escalates_on_invalid_json_for_response_json_schema():
  fast = _FakeLlm(model='fast', responses=[_text_response('{broken json')])
  strong = _FakeLlm(model='strong', responses=[_text_response('{"ok": true}')])
  escalating = EscalatingModel(models=[fast, strong])
  request = _request()
  request.config = types.GenerateContentConfig(
      response_json_schema={
          'type': 'object',
          'properties': {'ok': {'type': 'boolean'}},
      }
  )

  responses = await _collect(escalating, request)

  assert [r.content.parts[0].text for r in responses] == ['{"ok": true}']


async def test_escalates_on_generic_alias_list_output_schema():
  fast = _FakeLlm(
      model='fast',
      responses=[_text_response('[{"answer": "ok", "confidence": 999}]')],
  )
  strong = _FakeLlm(
      model='strong',
      responses=[_text_response('[{"answer": "ok", "confidence": 95}]')],
  )
  escalating = EscalatingModel(models=[fast, strong])
  request = _request()
  request.set_output_schema(list[_AnswerSchema])

  responses = await _collect(escalating, request)

  assert [r.content.parts[0].text for r in responses] == [
      '[{"answer": "ok", "confidence": 95}]'
  ]


async def test_skips_output_schema_check_when_response_has_function_call():
  fc_response = LlmResponse(
      content=types.Content(
          role='model',
          parts=[
              types.Part(
                  function_call=types.FunctionCall(
                      name='lookup', args={'q': 'x'}
                  )
              )
          ],
      )
  )
  fast = _FakeLlm(model='fast', responses=[fc_response])
  strong = _FakeLlm(model='strong')
  escalating = EscalatingModel(models=[fast, strong])
  request = _request()
  request.set_output_schema(_AnswerSchema)

  responses = await _collect(escalating, request)

  assert responses[0].get_function_calls()[0].name == 'lookup'
  assert not strong.seen_request_models


async def test_validate_output_schema_can_be_disabled():
  fast = _FakeLlm(model='fast', responses=[_text_response('not json')])
  strong = _FakeLlm(model='strong', responses=[_text_response('{"ok": true}')])
  escalating = EscalatingModel(
      models=[fast, strong], validate_output_schema=False
  )
  request = _request()
  request.set_output_schema(_AnswerSchema)

  responses = await _collect(escalating, request)

  assert [r.content.parts[0].text for r in responses] == ['not json']
  assert not strong.seen_request_models


@pytest.mark.parametrize(
    ('verdict', 'should_escalate'),
    [
        (True, False),
        (None, False),
        ('', False),
        (False, True),
        ('answer too short', True),
    ],
)
async def test_sync_validator_verdicts(
    verdict: bool | str | None, should_escalate: bool
):
  fast = _FakeLlm(model='fast', responses=[_text_response('tier1')])
  strong = _FakeLlm(model='strong', responses=[_text_response('tier2')])
  escalating = EscalatingModel(
      models=[fast, strong],
      validator=lambda req, resp: verdict,
  )

  responses = await _collect(escalating, _request())

  expected = 'tier2' if should_escalate else 'tier1'
  assert [r.content.parts[0].text for r in responses] == [expected]


async def test_async_validator_escalates_on_reason_string():
  calls: list[str | None] = []

  async def _check(req: LlmRequest, resp: LlmResponse) -> bool | str:
    calls.append(req.model)
    text = resp.content.parts[0].text if resp.content else ''
    return True if 'verified' in text else 'missing verification'

  fast = _FakeLlm(model='fast', responses=[_text_response('draft')])
  strong = _FakeLlm(model='strong', responses=[_text_response('verified')])
  escalating = EscalatingModel(models=[fast, strong], validator=_check)

  responses = await _collect(escalating, _request())

  assert [r.content.parts[0].text for r in responses] == ['verified']
  assert calls == ['fast', 'strong']


# --- HTTP status & error handling ---


async def test_escalates_on_retriable_http_errors():
  fast = _FakeLlm(model='fast', error=_rate_limited())
  mid = _FakeLlm(
      model='mid',
      error=httpx.HTTPStatusError(
          'unavailable',
          request=httpx.Request('POST', 'https://example.test'),
          response=httpx.Response(503),
      ),
  )
  strong = _FakeLlm(model='strong', responses=[_text_response('tier3')])
  escalating = EscalatingModel(models=[fast, mid, strong])

  responses = await _collect(escalating, _request())

  assert [r.content.parts[0].text for r in responses] == ['tier3']


async def test_escalates_on_litellm_rate_limit_error():
  error = litellm.exceptions.RateLimitError(
      message='slow down', llm_provider='openai', model='gpt-4o-mini'
  )
  strong = _FakeLlm(model='strong', responses=[_text_response('ok')])
  escalating = EscalatingModel(
      models=[_FakeLlm(model='fast', error=error), strong]
  )

  responses = await _collect(escalating, _request())

  assert [r.content.parts[0].text for r in responses] == ['ok']


@pytest.mark.parametrize(
    'error_name', ['APIConnectionError', 'APIResponseValidationError']
)
async def test_litellm_misreported_500_does_not_escalate(error_name: str):
  error = getattr(litellm.exceptions, error_name)(
      message='not a server error', llm_provider='openai', model='gpt-4o'
  )
  strong = _FakeLlm(model='strong')
  escalating = EscalatingModel(
      models=[_FakeLlm(model='fast', error=error), strong]
  )

  with pytest.raises(type(error)):
    await _collect(escalating, _request())
  assert not strong.seen_request_models


def test_misreported_500_check_is_inert_without_litellm(
    monkeypatch: pytest.MonkeyPatch,
):
  error = litellm.exceptions.APIConnectionError(
      message='connection refused', llm_provider='openai', model='gpt-4o'
  )
  monkeypatch.delitem(sys.modules, 'litellm', raising=False)

  assert _status_code(error) == 500


async def test_non_retriable_status_and_plain_errors_propagate():
  strong = _FakeLlm(model='strong')
  escalating = EscalatingModel(
      models=[
          _FakeLlm(model='fast', error=genai_errors.ClientError(400, {})),
          strong,
      ]
  )
  with pytest.raises(genai_errors.ClientError):
    await _collect(escalating, _request())
  assert not strong.seen_request_models

  escalating_value_err = EscalatingModel(
      models=[_FakeLlm(model='fast', error=ValueError('bad input')), strong]
  )
  with pytest.raises(ValueError, match='bad input'):
    await _collect(escalating_value_err, _request())
  assert not strong.seen_request_models


async def test_timeout_408_does_not_escalate_by_default():
  strong = _FakeLlm(model='strong')
  escalating = EscalatingModel(
      models=[
          _FakeLlm(model='fast', error=genai_errors.ClientError(408, {})),
          strong,
      ]
  )

  with pytest.raises(genai_errors.ClientError):
    await _collect(escalating, _request())
  assert not strong.seen_request_models


# --- Streaming integrity ---


async def test_streaming_non_final_tier_accepted_delivers_buffered_chunks():
  fast = _FakeLlm(
      model='fast',
      responses=[
          _text_response('hel', partial=True),
          _text_response('lo', partial=True),
          _text_response('hello', partial=False),
      ],
  )
  strong = _FakeLlm(model='strong')
  escalating = EscalatingModel(models=[fast, strong])

  responses = await _collect(escalating, _request(), stream=True)

  assert [
      (r.partial, r.content.parts[0].text) for r in responses
  ] == [
      (True, 'hel'),
      (True, 'lo'),
      (False, 'hello'),
  ]
  assert not strong.seen_request_models


async def test_non_final_tier_multi_response_turn_preserves_all():
  text_part = _text_response('Let me look that up.', partial=False)
  fc_part = LlmResponse(
      content=types.Content(
          role='model',
          parts=[
              types.Part(
                  function_call=types.FunctionCall(
                      name='lookup', args={'q': 'x'}
                  )
              )
          ],
      ),
      partial=False,
  )
  fast = _FakeLlm(model='fast', responses=[text_part, fc_part])
  strong = _FakeLlm(model='strong')
  escalating = EscalatingModel(models=[fast, strong])
  request = _request()
  request.set_output_schema(_AnswerSchema)

  responses = await _collect(escalating, request, stream=True)

  assert len(responses) == 2
  assert responses[0].content.parts[0].text == 'Let me look that up.'
  assert responses[1].get_function_calls()[0].name == 'lookup'
  assert not strong.seen_request_models


async def test_streaming_non_final_tier_rejected_never_leaks_partial_chunks():
  fast = _FakeLlm(
      model='fast',
      responses=[
          _text_response('bad ', partial=True),
          _text_response('chunk', partial=True),
          _text_response('bad chunk', partial=False),
      ],
  )
  strong = _FakeLlm(
      model='strong',
      responses=[
          _text_response('good ', partial=True),
          _text_response('answer', partial=True),
          _text_response('good answer', partial=False),
      ],
  )
  escalating = EscalatingModel(
      models=[fast, strong],
      validator=lambda req, resp: resp.content.parts[0].text == 'good answer',
  )

  responses = await _collect(escalating, _request(), stream=True)

  assert [
      (r.partial, r.content.parts[0].text) for r in responses
  ] == [
      (True, 'good '),
      (True, 'answer'),
      (False, 'good answer'),
  ]
  assert strong.seen_stream_flags == [True]


async def test_streaming_mid_stream_retriable_error_escalates():
  fast = _FakeLlm(
      model='fast',
      responses=[_text_response('partial before crash', partial=True)],
      error=_rate_limited(),
      error_after=1,
  )
  strong = _FakeLlm(
      model='strong',
      responses=[
          _text_response('recovered ', partial=True),
          _text_response('recovered ok', partial=False),
      ],
  )
  escalating = EscalatingModel(models=[fast, strong])

  responses = await _collect(escalating, _request(), stream=True)

  assert [
      (r.partial, r.content.parts[0].text) for r in responses
  ] == [
      (True, 'recovered '),
      (False, 'recovered ok'),
  ]


async def test_final_tier_streams_and_logs_warning_when_validation_still_fails(
    caplog: pytest.LogCaptureFixture,
):
  fast = _FakeLlm(model='fast', responses=[_text_response('bad1')])
  strong = _FakeLlm(
      model='strong',
      responses=[
          _text_response('still ', partial=True),
          _text_response('bad2', partial=False),
      ],
  )
  escalating = EscalatingModel(
      models=[fast, strong],
      validator=lambda req, resp: 'still rejected',
  )

  with caplog.at_level(
      logging.WARNING,
      logger='google_adk.google.adk.models._escalating_model',
  ):
    responses = await _collect(escalating, _request(), stream=True)

  assert [
      (r.partial, r.content.parts[0].text) for r in responses
  ] == [
      (True, 'still '),
      (False, 'bad2'),
  ]
  assert any('still rejected' in record.message for record in caplog.records)


async def test_abandoning_final_tier_stream_closes_delegate():
  closed: list[str] = []

  class _ClosingLlm(_FakeLlm):

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
      del llm_request, stream
      try:
        for index in range(10):
          yield _text_response(f'chunk-{index}', partial=True)
      finally:
        closed.append(self.model)

  escalating = EscalatingModel(models=[_ClosingLlm(model='only-tier')])

  async with contextlib.aclosing(
      escalating.generate_content_async(_request(), stream=True)
  ) as agen:
    async for _ in agen:
      break

  assert closed == ['only-tier']


# --- Snapshot & rollback isolation ---


class _MutatingLlm(_FakeLlm):
  """A model that mutates the request in place."""

  note: str = 'edited'

  async def generate_content_async(
      self, llm_request: LlmRequest, stream: bool = False
  ) -> AsyncGenerator[LlmResponse, None]:
    llm_request.contents.append(
        types.Content(role='user', parts=[types.Part(text=self.note)])
    )
    llm_request.config.temperature = 0.99
    async for response in super().generate_content_async(llm_request, stream):
      yield response


async def test_escalated_tier_does_not_inherit_failed_tier_request_edits():
  fast = _MutatingLlm(
      model='fast',
      note='injected-by-fast',
      responses=[_text_response('bad')],
  )
  strong = _FakeLlm(model='strong', responses=[_text_response('good')])
  escalating = EscalatingModel(
      models=[fast, strong],
      validator=lambda req, resp: resp.content.parts[0].text == 'good',
  )
  request = _request()

  await _collect(escalating, request)

  assert strong.seen_contents == ['hi']
  assert len(request.contents) == 1
  assert request.config.temperature is None
  assert request.model == 'strong'


async def test_winning_tier_keeps_its_request_edits():
  escalating = EscalatingModel(
      models=[
          _MutatingLlm(
              model='fast', note='kept', responses=[_text_response('ok')]
          ),
          _FakeLlm(model='strong'),
      ]
  )
  request = _request()

  await _collect(escalating, request)

  assert request.contents[-1].parts[0].text == 'kept'
  assert request.config.temperature == 0.99
  assert request.model == 'fast'


class _LockHoldingTool(BaseTool):
  """A tool carrying an uncopyable threading.Lock, like an MCP tool."""

  def __init__(self) -> None:
    super().__init__(name='locked', description='holds a lock')
    self._lock = threading.Lock()


async def test_escalates_with_uncopyable_tool_in_tools_dict():
  fast = _FakeLlm(model='fast', error=_rate_limited())
  strong = _FakeLlm(model='strong', responses=[_text_response('ok')])
  escalating = EscalatingModel(models=[fast, strong])
  request = _request()
  tool = _LockHoldingTool()
  request.tools_dict['locked'] = tool

  responses = await _collect(escalating, request)

  assert [r.content.parts[0].text for r in responses] == ['ok']
  assert request.tools_dict['locked'] is tool


async def test_rollback_preserves_transient_and_tool_content_identity():
  transient_matches: list[list[bool]] = []
  appended_matches: list[list[bool]] = []

  class _CheckingLlm(_MutatingLlm):

    async def generate_content_async(self, llm_request, stream=False):
      transient_matches.append([
          _is_transient_user_content(llm_request, c)
          for c in llm_request.contents
      ])
      appended_matches.append([
          is_tool_appended_content(llm_request, c) for c in llm_request.contents
      ])
      async for resp in super().generate_content_async(llm_request, stream):
        yield resp

  escalating = EscalatingModel(
      models=[
          _CheckingLlm(
              model='fast',
              responses=[_text_response('bad')],
          ),
          _CheckingLlm(
              model='strong',
              responses=[_text_response('good')],
          ),
      ],
      validator=lambda req, resp: resp.content.parts[0].text == 'good',
  )
  request = LlmRequest(
      contents=[types.Content(role='user', parts=[types.Part(text='hello')])]
  )
  request._insert_transient_user_content(
      [types.Content(role='user', parts=[types.Part(text='transient')])]
  )
  append_tool_content(
      request,
      types.Content(role='user', parts=[types.Part(text='tool-note')]),
  )

  responses = await _collect(escalating, request)

  assert [r.content.parts[0].text for r in responses] == ['good']
  assert transient_matches == [
      [True, False, False],
      [True, False, False],
  ]
  assert appended_matches == [
      [False, False, True],
      [False, False, True],
  ]


def test_every_private_attribute_is_accounted_for():
  snapshotted = set(_SNAPSHOT_PRIVATE)
  skipped = set(_UNSNAPSHOTTED_PRIVATE)

  assert not snapshotted & skipped, (
      'A private attribute is in both _SNAPSHOT_PRIVATE and'
      ' _UNSNAPSHOTTED_PRIVATE; put it in exactly one.'
  )
  assert snapshotted | skipped == set(LlmRequest.__private_attributes__), (
      'LlmRequest has a private attribute not accounted for in'
      ' _escalating_model.py.'
  )


def test_every_public_field_is_accounted_for():
  restored = {'contents', 'config', 'live_connect_config'}
  left = {
      'model',
      'tools_dict',
      'cache_config',
      'cache_metadata',
      'cacheable_contents_token_count',
      'previous_interaction_id',
      'service_tier',
  }

  assert not restored & left
  assert restored | left == set(LlmRequest.model_fields)


# --- Live connect, capabilities, and dynamic instruction routing ---


class _FakeConnection(BaseLlmConnection):

  def __init__(self, model: str, log: list[str]) -> None:
    self.model = model
    self._log = log

  async def send_history(self, history):
    raise NotImplementedError()

  async def send_content(self, content):
    raise NotImplementedError()

  async def send_realtime(self, blob):
    raise NotImplementedError()

  async def send_context_update(self, *, system_instruction=None, tools=None):
    raise NotImplementedError()

  async def receive(self):
    raise NotImplementedError()
    yield

  async def close(self):
    self._log.append(f'closed {self.model}')


class _LiveLlm(_FakeLlm):

  log: list[str] = pydantic.Field(default_factory=list)

  @contextlib.asynccontextmanager
  async def connect(self, llm_request: LlmRequest):
    self.log.append(f'connecting {self.model} as {llm_request.model}')
    connection = _FakeConnection(self.model, self.log)
    try:
      yield connection
    finally:
      await connection.close()


async def test_connect_delegates_to_first_model():
  first = _LiveLlm(model='first')
  second = _LiveLlm(model='second')
  escalating = EscalatingModel(models=[first, second])
  request = _request()

  async with escalating.connect(request) as connection:
    assert connection.model == 'first'

  assert first.log == ['connecting first as first', 'closed first']
  assert not second.log


def test_capabilities_come_from_first_tier():
  escalating = EscalatingModel(
      models=[_FakeLlm(model='fast'), 'gemini-2.5-pro']
  )

  assert escalating.capabilities.output_schema_and_tools


def test_supports_dynamic_instruction_routing_requires_all_delegates():
  supported = EscalatingModel(
      models=[Gemini(model='gemini-2.5-flash'), LiteLlm(model='openai/gpt-4o')]
  )
  unsupported = EscalatingModel(
      models=[
          Gemini(model='gemini-2.5-flash'),
          LiteLlm(model='mistral/mistral-large-latest'),
      ]
  )
  assert supported._supports_dynamic_instruction_routing()
  assert not unsupported._supports_dynamic_instruction_routing()

  class _DefaultRoutingLlm(_FakeLlm):

    def __init__(self, **kwargs):
      del kwargs
      raise AssertionError('must not instantiate default-routing BaseLlm')

  extra_registry = {r'default-routing-.*': _DefaultRoutingLlm}
  with mock.patch.dict(llm_registry._llm_registry_dict, extra_registry):
    LLMRegistry.resolve.cache_clear()
    try:
      with (
          mock.patch.object(
              Gemini, '__init__', side_effect=AssertionError('no Gemini init')
          ),
          mock.patch.object(
              LiteLlm, '__init__', side_effect=AssertionError('no LiteLlm init')
          ),
      ):
        string_supported = EscalatingModel(
            models=[
                'gemini-2.5-flash',
                'openai/gpt-4o',
                'default-routing-1',
            ]
        )
        assert string_supported._supports_dynamic_instruction_routing()
        assert not string_supported._resolved
    finally:
      LLMRegistry.resolve.cache_clear()


# --- Runner integration tests ---


async def test_runner_escalates_on_malformed_function_call_to_valid_tool_call():
  def get_weather(city: str) -> str:
    """Returns weather for a city."""
    return f'sunny in {city}'

  fast_tier = testing_utils.MockModel.create(
      responses=[
          LlmResponse(
              content=types.Content(role='model', parts=[]),
              finish_reason=types.FinishReason.MALFORMED_FUNCTION_CALL,
          ),
          _text_response('The weather in Tokyo is sunny.'),
      ]
  )
  fast_tier.model = 'fast-tier'

  strong_tier = testing_utils.MockModel.create(
      responses=[
          [
              types.Part.from_function_call(
                  name='get_weather', args={'city': 'Tokyo'}
              )
          ],
      ]
  )
  strong_tier.model = 'strong-tier'

  agent = LlmAgent(
      name='weather_agent',
      model=EscalatingModel(models=[fast_tier, strong_tier]),
      tools=[get_weather],
  )
  runner = testing_utils.TestInMemoryRunner(agent)

  events = await runner.run_async_with_new_session('Weather in Tokyo?')

  assert testing_utils.simplify_events(events) == [
      (
          'weather_agent',
          types.Part.from_function_call(
              name='get_weather', args={'city': 'Tokyo'}
          ),
      ),
      (
          'weather_agent',
          types.Part.from_function_response(
              name='get_weather', response={'result': 'sunny in Tokyo'}
          ),
      ),
      ('weather_agent', 'The weather in Tokyo is sunny.'),
  ]
  assert len(fast_tier.requests) == 2
  assert len(strong_tier.requests) == 1


async def test_runner_escalates_on_invalid_output_schema():
  fast_tier = testing_utils.MockModel.create(
      responses=['invalid json from fast tier']
  )
  fast_tier.model = 'fast-tier'
  strong_tier = testing_utils.MockModel.create(
      responses=['{"answer": "42", "confidence": 100}']
  )
  strong_tier.model = 'strong-tier'

  agent = LlmAgent(
      name='structured_agent',
      model=EscalatingModel(models=[fast_tier, strong_tier]),
      output_schema=_AnswerSchema,
  )
  runner = testing_utils.TestInMemoryRunner(agent)

  events = await runner.run_async_with_new_session('Compute answer')

  assert testing_utils.simplify_events(events) == [
      ('structured_agent', '{"answer": "42", "confidence": 100}'),
  ]
  assert len(fast_tier.requests) == 1
  assert len(strong_tier.requests) == 1
