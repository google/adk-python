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

"""Tests for FallbackModel."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import sys
import threading
from typing import AsyncGenerator
from unittest import mock

from google.adk.models import CircuitBreakerConfig
from google.adk.models import CircuitSnapshot
from google.adk.models import CircuitState
from google.adk.models import FallbackModel
from google.adk.models import registry as llm_registry
from google.adk.models._capabilities import LlmCapabilities
from google.adk.models._circuit_breaker import CircuitBreakerTracker
from google.adk.models._fallback_model import _SNAPSHOT_PRIVATE
from google.adk.models._fallback_model import _status_code
from google.adk.models._fallback_model import _UNSNAPSHOTTED_PRIVATE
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


class _FakeLlm(BaseLlm):
  """A model that yields canned text, and optionally fails."""

  error: Exception | None = None
  """The error to raise, if any."""

  error_after: int = 0
  """How many responses to yield before raising :attr:`error`."""

  seen_request_models: list[str] = pydantic.Field(default_factory=list)
  """The model name carried by each request this model was called with."""

  seen_contents: list[str] = pydantic.Field(default_factory=list)
  """The text of every part in the last request this model was called with."""

  @property
  def capabilities(self) -> LlmCapabilities:
    return LlmCapabilities(output_schema_and_tools=True)

  async def generate_content_async(
      self, llm_request: LlmRequest, stream: bool = False
  ) -> AsyncGenerator[LlmResponse, None]:
    self.seen_request_models.append(llm_request.model)
    self.seen_contents = [
        part.text for content in llm_request.contents for part in content.parts
    ]
    for _ in range(self.error_after):
      yield self._response()
    if self.error is not None:
      raise self.error
    yield self._response()

  def _response(self) -> LlmResponse:
    return LlmResponse(
        content=types.Content(role='model', parts=[types.Part(text=self.model)])
    )


def _failing(model: str, error: Exception, error_after: int = 0) -> _FakeLlm:
  return _FakeLlm(model=model, error=error, error_after=error_after)


def _rate_limited() -> genai_errors.ClientError:
  return genai_errors.ClientError(429, {'error': {'message': 'slow down'}})


def _request() -> LlmRequest:
  return LlmRequest(
      model='unset',
      contents=[types.Content(role='user', parts=[types.Part(text='hi')])],
      config=types.GenerateContentConfig(),
  )


async def _collect(model: BaseLlm, request: LlmRequest) -> list[LlmResponse]:
  return [response async for response in model.generate_content_async(request)]


def test_model_name_defaults_to_primary():
  fallback = FallbackModel(
      models=['gemini-3.1-pro-preview', 'gemini-3.5-flash']
  )

  assert fallback.model == 'gemini-3.1-pro-preview'


def test_model_name_defaults_to_primary_instance():
  fallback = FallbackModel(
      models=[_FakeLlm(model='primary'), 'gemini-3.5-flash']
  )

  assert fallback.model == 'primary'


def test_setting_model_directly_is_rejected():
  with pytest.raises(pydantic.ValidationError, match='derived from'):
    FallbackModel(models=['gemini-3.1-pro-preview'], model='my-fallback')


def test_model_dump_round_trips():
  fallback = FallbackModel(
      models=['gemini-3.1-pro-preview', 'gemini-3.5-flash']
  )

  restored = FallbackModel.model_validate(fallback.model_dump())

  assert restored.model == 'gemini-3.1-pro-preview'
  assert restored.models == ['gemini-3.1-pro-preview', 'gemini-3.5-flash']


def test_empty_models_is_rejected():
  with pytest.raises(pydantic.ValidationError):
    FallbackModel(models=[])


def test_names_are_not_resolved_at_construction():
  # Names stay lazy, as they are on LlmAgent.model: constructing must not
  # import a provider, so an unknown name surfaces when it is first used.
  fallback = FallbackModel(models=['gemini-3.1-pro-preview', 'gemni-2.5-flash'])

  assert fallback.model == 'gemini-3.1-pro-preview'


@pytest.mark.asyncio
async def test_primary_success_does_not_touch_backup():
  backup = _FakeLlm(model='backup')
  fallback = FallbackModel(models=[_FakeLlm(model='primary'), backup])

  responses = await _collect(fallback, _request())

  assert [r.content.parts[0].text for r in responses] == ['primary']
  assert not backup.seen_request_models


@pytest.mark.asyncio
async def test_falls_back_on_retriable_status():
  backup = _FakeLlm(model='backup')
  fallback = FallbackModel(
      models=[_failing('primary', _rate_limited()), backup]
  )

  responses = await _collect(fallback, _request())

  assert [r.content.parts[0].text for r in responses] == ['backup']
  assert backup.seen_request_models == ['backup']


@pytest.mark.asyncio
async def test_falls_back_through_several_models():
  fallback = FallbackModel(
      models=[
          _failing('first', _rate_limited()),
          _failing('second', genai_errors.ServerError(503, {})),
          _FakeLlm(model='third'),
      ]
  )

  responses = await _collect(fallback, _request())

  assert [r.content.parts[0].text for r in responses] == ['third']


@pytest.mark.asyncio
async def test_non_retriable_status_propagates():
  backup = _FakeLlm(model='backup')
  invalid_argument = genai_errors.ClientError(400, {})
  fallback = FallbackModel(
      models=[_failing('primary', invalid_argument), backup]
  )

  with pytest.raises(genai_errors.ClientError) as caught:
    await _collect(fallback, _request())

  assert caught.value.code == 400
  assert not backup.seen_request_models


@pytest.mark.asyncio
async def test_error_without_status_propagates():
  backup = _FakeLlm(model='backup')
  fallback = FallbackModel(
      models=[_failing('primary', ValueError('bad request')), backup]
  )

  with pytest.raises(ValueError):
    await _collect(fallback, _request())

  assert not backup.seen_request_models


@pytest.mark.asyncio
async def test_streaming_failure_after_first_chunk_does_not_fall_back():
  backup = _FakeLlm(model='backup')
  fallback = FallbackModel(
      models=[_failing('primary', _rate_limited(), error_after=2), backup]
  )

  collected = []
  with pytest.raises(genai_errors.ClientError):
    async for response in fallback.generate_content_async(
        _request(), stream=True
    ):
      collected.append(response)

  # The chunks the primary already emitted stay with the caller, and the
  # backup is never asked to finish a turn the primary began.
  assert [r.content.parts[0].text for r in collected] == ['primary', 'primary']
  assert not backup.seen_request_models


@pytest.mark.asyncio
async def test_all_models_failing_raises_last_error():
  fallback = FallbackModel(
      models=[
          _failing('first', _rate_limited()),
          _failing('second', genai_errors.ServerError(503, {})),
      ]
  )

  with pytest.raises(genai_errors.ServerError) as caught:
    await _collect(fallback, _request())

  assert caught.value.code == 503


@pytest.mark.asyncio
async def test_request_model_points_at_the_delegate():
  backup = _FakeLlm(model='backup')
  primary = _failing('primary', _rate_limited())
  fallback = FallbackModel(models=[primary, backup])
  request = _request()

  await _collect(fallback, request)

  assert primary.seen_request_models == ['primary']
  assert backup.seen_request_models == ['backup']
  # The request is left naming the model that actually served it.
  assert request.model == 'backup'


@pytest.mark.asyncio
async def test_retriable_status_codes_are_configurable():
  backup = _FakeLlm(model='backup')
  fallback = FallbackModel(
      models=[_failing('primary', genai_errors.ClientError(400, {})), backup],
      retriable_status_codes=frozenset({400}),
  )

  responses = await _collect(fallback, _request())

  assert [r.content.parts[0].text for r in responses] == ['backup']


@pytest.mark.asyncio
async def test_falls_back_on_httpx_status_error():
  backup = _FakeLlm(model='backup')
  httpx_error = httpx.HTTPStatusError(
      'unavailable',
      request=httpx.Request('POST', 'https://example.test'),
      response=httpx.Response(503),
  )
  fallback = FallbackModel(models=[_failing('primary', httpx_error), backup])

  responses = await _collect(fallback, _request())

  assert [r.content.parts[0].text for r in responses] == ['backup']


@pytest.mark.asyncio
async def test_falls_back_on_status_code_attribute():
  class _RateLimitError(Exception):
    status_code = 429

  backup = _FakeLlm(model='backup')
  fallback = FallbackModel(
      models=[_failing('primary', _RateLimitError()), backup]
  )

  responses = await _collect(fallback, _request())

  assert [r.content.parts[0].text for r in responses] == ['backup']


def test_capabilities_come_from_the_primary():
  fallback = FallbackModel(
      models=[_FakeLlm(model='primary'), 'gemini-3.5-flash']
  )

  assert fallback.capabilities.output_schema_and_tools


@pytest.mark.asyncio
async def test_string_entries_are_resolved_once(
    monkeypatch: pytest.MonkeyPatch,
):
  created: list[str] = []

  def _new_llm(model: str) -> BaseLlm:
    created.append(model)
    return _FakeLlm(model=model)

  monkeypatch.setattr(LLMRegistry, 'new_llm', staticmethod(_new_llm))
  fallback = FallbackModel(models=['named-model'])

  responses = await _collect(fallback, _request())
  await _collect(fallback, _request())

  assert [r.content.parts[0].text for r in responses] == ['named-model']
  assert created == ['named-model']


def test_default_status_codes_is_reachable_from_the_class():
  # The guide tells users to widen the defaults, so they need a public handle
  # on them without reaching into the private module.
  widened = FallbackModel.DEFAULT_STATUS_CODES | {408}
  fallback = FallbackModel(
      models=['gemini-3.5-flash'], retriable_status_codes=widened
  )

  assert 408 in fallback.retriable_status_codes
  assert 429 in fallback.retriable_status_codes
  assert 529 in fallback.retriable_status_codes


def test_status_code_returns_none_without_one():
  assert _status_code(ValueError('nope')) is None


class _FakeConnection(BaseLlmConnection):
  """A live connection that only records that it was opened and closed."""

  def __init__(self, model: str, log: list[str]):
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
  """A model whose live connection can be made to fail on connect."""

  connect_error: Exception | None = None
  log: list[str] = pydantic.Field(default_factory=list)

  @contextlib.asynccontextmanager
  async def connect(self, llm_request: LlmRequest):
    self.log.append(f'connecting {self.model} as {llm_request.model}')
    if self.connect_error is not None:
      raise self.connect_error
    connection = _FakeConnection(self.model, self.log)
    try:
      yield connection
    finally:
      await connection.close()


@pytest.mark.asyncio
async def test_connect_falls_back_when_the_primary_cannot_connect():
  primary = _LiveLlm(model='primary', connect_error=_rate_limited())
  backup = _LiveLlm(model='backup')
  fallback = FallbackModel(models=[primary, backup])
  request = _request()

  async with fallback.connect(request) as connection:
    assert connection.model == 'backup'

  assert primary.log == ['connecting primary as primary']
  assert backup.log == ['connecting backup as backup', 'closed backup']


@pytest.mark.asyncio
async def test_connect_does_not_fall_back_on_a_non_retriable_error():
  primary = _LiveLlm(
      model='primary', connect_error=genai_errors.ClientError(400, {})
  )
  backup = _LiveLlm(model='backup')
  fallback = FallbackModel(models=[primary, backup])

  with pytest.raises(genai_errors.ClientError):
    async with fallback.connect(_request()):
      pass

  assert not backup.log


@pytest.mark.asyncio
async def test_connect_raises_the_last_error_when_none_connect():
  fallback = FallbackModel(
      models=[
          _LiveLlm(model='first', connect_error=_rate_limited()),
          _LiveLlm(
              model='second', connect_error=genai_errors.ServerError(503, {})
          ),
      ]
  )

  with pytest.raises(genai_errors.ServerError) as caught:
    async with fallback.connect(_request()):
      pass

  assert caught.value.code == 503


@pytest.mark.asyncio
async def test_connect_closes_the_connection_when_the_body_raises():
  backup = _LiveLlm(model='backup')
  fallback = FallbackModel(
      models=[_LiveLlm(model='primary', connect_error=_rate_limited()), backup]
  )

  with pytest.raises(RuntimeError):
    async with fallback.connect(_request()):
      raise RuntimeError('caller blew up')

  # The fallback connection is still torn down on the exception path.
  assert backup.log[-1] == 'closed backup'


def _resuming_request(model: str, handle: str) -> LlmRequest:
  request = _request()
  request.model = model
  request.live_connect_config = types.LiveConnectConfig(
      session_resumption=types.SessionResumptionConfig(handle=handle)
  )
  return request


@pytest.mark.asyncio
async def test_a_cross_run_handle_pins_by_name():
  # The primary was down when the session opened, so the backup holds it. The
  # live flow reconnects with the backup's handle; retrying the primary would
  # replay a handle it never issued.
  primary = _LiveLlm(model='primary')
  backup = _LiveLlm(model='backup')
  fallback = FallbackModel(models=[primary, backup])

  async with fallback.connect(_resuming_request('backup', 'h-1')) as conn:
    assert conn.model == 'backup'

  assert not primary.log


@pytest.mark.asyncio
async def test_reconnect_does_not_fall_back_to_another_model():
  primary = _LiveLlm(model='primary')
  backup = _LiveLlm(model='backup', connect_error=_rate_limited())
  fallback = FallbackModel(models=[primary, backup])

  # A retriable failure would normally move on; while resuming it must not,
  # because no other model can honour this handle.
  with pytest.raises(genai_errors.ClientError):
    async with fallback.connect(_resuming_request('backup', 'h-1')):
      pass

  assert not primary.log


@pytest.mark.asyncio
async def test_fresh_connection_still_falls_back_with_no_handle():
  primary = _LiveLlm(model='primary', connect_error=_rate_limited())
  backup = _LiveLlm(model='backup')
  fallback = FallbackModel(models=[primary, backup])

  async with fallback.connect(_request()) as conn:
    assert conn.model == 'backup'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'error_name', ['APIConnectionError', 'APIResponseValidationError']
)
async def test_litellm_misreported_500_does_not_fall_back(error_name: str):
  # litellm hard-codes status 500 on these even though neither is a server
  # error, so the status must not be taken at face value.
  error = getattr(litellm.exceptions, error_name)(
      message='not a server error', llm_provider='openai', model='gpt-4o'
  )
  backup = _FakeLlm(model='backup')
  fallback = FallbackModel(models=[_failing('primary', error), backup])

  assert error.status_code == 500
  with pytest.raises(type(error)):
    await _collect(fallback, _request())
  assert not backup.seen_request_models


@pytest.mark.asyncio
async def test_litellm_rate_limit_error_still_falls_back():
  error = litellm.exceptions.RateLimitError(
      message='slow down', llm_provider='openai', model='gpt-4o'
  )
  backup = _FakeLlm(model='backup')
  fallback = FallbackModel(models=[_failing('primary', error), backup])

  responses = await _collect(fallback, _request())

  assert [r.content.parts[0].text for r in responses] == ['backup']


def test_misreported_500_check_is_inert_without_litellm(
    monkeypatch: pytest.MonkeyPatch,
):
  # The guard consults litellm only if the process already imported it, so
  # with litellm unloaded the status is read at face value again. Pinning that
  # is what shows the guard, not something else, is doing the suppressing.
  error = litellm.exceptions.APIConnectionError(
      message='connection refused', llm_provider='openai', model='gpt-4o'
  )
  monkeypatch.delitem(sys.modules, 'litellm', raising=False)

  assert _status_code(error) == 500


def test_reconnect_pins_a_prefixed_entry_to_its_delegate():
  # 'gemini:...' loses its prefix when the registry builds it, so the entry
  # string and the delegate's name differ. Matching on the entry string alone
  # would find no owner and offer the handle to every model.
  primary = _LiveLlm(model='primary')
  fallback = FallbackModel(models=[primary, 'gemini:gemini-3.5-flash'])
  built = fallback._delegate('gemini:gemini-3.5-flash')

  assert built.model == 'gemini-3.5-flash'
  assert fallback._candidate_indexes(
      _resuming_request('gemini-3.5-flash', 'h-1')
  ) == [1]
  assert not primary.log


@pytest.mark.asyncio
async def test_reconnect_without_an_identifiable_owner_is_rejected():
  # Offering one model's handle to the others is the outcome the pin exists
  # to prevent, so an unidentifiable owner fails loudly instead. Going through
  # `connect` pins the error the caller actually sees: an empty candidate list
  # would surface as "generator didn't yield" from the context manager.
  primary = _LiveLlm(model='a')
  fallback = FallbackModel(models=[primary, _LiveLlm(model='b')])

  with pytest.raises(ValueError, match='Cannot resume a live session'):
    async with fallback.connect(_resuming_request('someone-else', 'h-1')):
      pass

  assert not primary.log


def test_reconnect_with_no_model_named_is_rejected():
  fallback = FallbackModel(models=[_FakeLlm(model='a'), _FakeLlm(model='b')])
  request = _resuming_request('a', 'h-1')
  request.model = None

  with pytest.raises(ValueError, match='Cannot resume a live session'):
    fallback._candidate_indexes(request)


def test_duplicate_names_are_rejected_only_without_a_remembered_session():
  # Within a run the session is remembered, so same-named entries are fine
  # (see test_reconnect_works_for_two_entries_with_the_same_name). This is the
  # cross-run case, where the name is all there is and it identifies neither.
  fallback = FallbackModel(
      models=[_FakeLlm(model='same'), _FakeLlm(model='same')]
  )

  with pytest.raises(ValueError, match='matches 2'):
    fallback._candidate_indexes(_resuming_request('same', 'h-1'))


@pytest.mark.asyncio
async def test_first_connection_with_resumption_enabled_still_falls_back():
  # A live run that asks for session resumption carries the config from the
  # start, with the handle still empty. That is a fresh connection, not a
  # reconnect, so it must keep its failover.
  backup = _LiveLlm(model='backup')
  fallback = FallbackModel(
      models=[_LiveLlm(model='primary', connect_error=_rate_limited()), backup]
  )
  request = _request()
  request.live_connect_config = types.LiveConnectConfig(
      session_resumption=types.SessionResumptionConfig()
  )

  async with fallback.connect(request) as connection:
    assert connection.model == 'backup'


class _MutatingLlm(_FakeLlm):
  """A model that edits the request in place, as the real ones do."""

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


@pytest.mark.asyncio
async def test_a_failed_model_does_not_leak_its_edits_to_the_next():
  # Real models append a user turn and preprocess tools before sending. A
  # model that then fails must not hand those edits to the backup as if the
  # caller had written them.
  backup = _FakeLlm(model='backup')
  primary = _MutatingLlm(
      model='primary', note='injected by primary', error=_rate_limited()
  )
  fallback = FallbackModel(models=[primary, backup])
  request = _request()
  original_turns = len(request.contents)

  await _collect(fallback, request)

  assert backup.seen_contents == [c.text for c in _request().contents[0].parts]
  assert len(request.contents) == original_turns
  assert request.config.temperature is None


@pytest.mark.asyncio
async def test_the_model_that_succeeds_keeps_its_edits():
  # Only failed attempts are rolled back; what the winner actually sent is
  # what traces should show.
  fallback = FallbackModel(models=[_MutatingLlm(model='primary')])
  request = _request()

  await _collect(fallback, request)

  assert request.contents[-1].parts[0].text == 'edited'
  assert request.config.temperature == 0.99


class _LockHoldingTool(BaseTool):
  """A tool carrying an uncopyable handle, as an MCP tool does."""

  def __init__(self):
    super().__init__(name='locked', description='holds a lock')
    self._lock = threading.Lock()


@pytest.mark.asyncio
async def test_falls_back_with_a_tool_that_cannot_be_copied():
  # tools_dict holds live tool objects, and an MCP tool reaches a
  # threading.Lock that deep copy refuses. Rolling the request back must not
  # try to copy them, or every call would fail once a backup is configured.
  backup = _FakeLlm(model='backup')
  fallback = FallbackModel(
      models=[_failing('primary', _rate_limited()), backup]
  )
  request = _request()
  tool = _LockHoldingTool()
  request.tools_dict['locked'] = tool

  responses = await _collect(fallback, request)

  assert [r.content.parts[0].text for r in responses] == ['backup']
  # The registry is shared, not copied: the delegates see the same instance.
  assert request.tools_dict['locked'] is tool


class _VoiceLlm(_LiveLlm):
  """A live model that configures a voice, as Gemini.connect does."""

  voice: str | None = None

  @contextlib.asynccontextmanager
  async def connect(self, llm_request: LlmRequest):
    if self.voice is not None:
      llm_request.live_connect_config.speech_config = types.SpeechConfig(
          voice_config=types.VoiceConfig(
              prebuilt_voice_config=types.PrebuiltVoiceConfig(
                  voice_name=self.voice
              )
          )
      )
    async with super().connect(llm_request) as connection:
      yield connection


@pytest.mark.asyncio
async def test_a_failed_connect_does_not_leak_its_edits_to_the_next():
  # Gemini.connect writes speech_config only when the model has one, so
  # without a rollback a backup with no voice would speak in the primary's.
  primary = _VoiceLlm(
      model='primary', voice='Charon', connect_error=_rate_limited()
  )
  backup = _VoiceLlm(model='backup')
  fallback = FallbackModel(models=[primary, backup])
  request = _request()

  async with fallback.connect(request) as connection:
    assert connection.model == 'backup'

  assert request.live_connect_config.speech_config is None


@pytest.mark.asyncio
async def test_a_handle_carried_into_a_new_run_pins_to_the_primary():
  # base_llm_flow sets llm_request.model from the agent at the start of every
  # run, so a handle passed in through RunConfig.session_resumption arrives
  # naming the primary whichever model actually opened the session. Pinning
  # can only follow the name, so it lands on the primary.
  primary = _LiveLlm(model='primary')
  backup = _LiveLlm(model='backup')
  fallback = FallbackModel(models=[primary, backup])

  # What the flow hands us at the top of a fresh run.
  request = _resuming_request(fallback.model, 'handle-from-a-previous-run')

  async with fallback.connect(request) as connection:
    assert connection.model == 'primary'

  assert not backup.log


@pytest.mark.asyncio
async def test_reconnect_works_for_two_entries_with_the_same_name():
  # One model behind two keys or regions is a reason to reach for this class,
  # and both entries report the same name. Reconnecting has to follow the
  # session, which the name cannot identify.
  region_a = _LiveLlm(model='gemini-3.5-flash', connect_error=_rate_limited())
  region_b = _LiveLlm(model='gemini-3.5-flash')
  fallback = FallbackModel(models=[region_a, region_b])
  request = _request()

  async with fallback.connect(request) as connection:
    assert connection is not None
  # Region A was down, so region B owns the session.
  assert len(region_b.log) == 2  # connected, then closed

  request.live_connect_config = types.LiveConnectConfig(
      session_resumption=types.SessionResumptionConfig(handle='h-1')
  )
  region_a.connect_error = None
  async with fallback.connect(request) as connection:
    assert connection is not None

  # The reconnect went back to B, not to the now-healthy A.
  assert len(region_a.log) == 1  # only the failed first attempt
  assert len(region_b.log) == 4


@pytest.mark.asyncio
async def test_reconnect_follows_the_session_not_the_name():
  # Even with distinct names, the remembered owner is what decides.
  primary = _LiveLlm(model='primary', connect_error=_rate_limited())
  backup = _LiveLlm(model='backup')
  fallback = FallbackModel(models=[primary, backup])
  request = _request()

  async with fallback.connect(request):
    pass

  # Point the name at the primary, as a stale reader might; the session still
  # belongs to the backup.
  request.model = 'primary'
  assert fallback._candidate_indexes(_resuming_request('primary', 'h-1')) == [0]
  request.live_connect_config = types.LiveConnectConfig(
      session_resumption=types.SessionResumptionConfig(handle='h-1')
  )
  assert fallback._candidate_indexes(request) == [1]


def test_a_finished_session_is_forgotten():
  fallback = FallbackModel(models=[_LiveLlm(model='a'), _LiveLlm(model='b')])
  request = _request()
  fallback._remember_live_owner(request, 1)

  assert fallback._recall_live_owner(request) == 1

  del request
  gc.collect()
  fallback._remember_live_owner(_request(), 0)

  # The dead entry is pruned rather than accumulating per session.
  assert len(fallback._live_owner) == 1


def test_two_sessions_with_equal_requests_keep_separate_owners():
  # LlmRequest compares by value, so two concurrent live sessions can hold
  # requests that are equal without being the same session. Matching them by
  # equality would hand one session's server the other's handle.
  fallback = FallbackModel(models=[_LiveLlm(model='a'), _LiveLlm(model='b')])
  first, second = _request(), _request()

  assert first == second and first is not second

  fallback._remember_live_owner(first, 0)
  fallback._remember_live_owner(second, 1)

  assert fallback._recall_live_owner(first) == 0
  assert fallback._recall_live_owner(second) == 1


class _ClosingLlm(_FakeLlm):
  """A model whose stream records that it was closed."""

  closed: list[str] = pydantic.Field(default_factory=list)

  async def generate_content_async(
      self, llm_request: LlmRequest, stream: bool = False
  ) -> AsyncGenerator[LlmResponse, None]:
    try:
      for index in range(100):
        yield LlmResponse(
            content=types.Content(
                role='model', parts=[types.Part(text=f'chunk{index}')]
            )
        )
    finally:
      self.closed.append(self.model)


@pytest.mark.asyncio
async def test_abandoning_the_stream_closes_the_delegate():
  # The flow consumes a model through Aclosing and can stop early, when a
  # callback raises or the client goes away. Wrapping has to pass that on, or
  # the delegate's stream — and the provider connection under it — is left
  # open until the loop finalises it.
  primary = _ClosingLlm(model='primary')
  fallback = FallbackModel(models=[primary, _FakeLlm(model='backup')])

  async with contextlib.aclosing(
      fallback.generate_content_async(_request(), stream=True)
  ) as agen:
    async for _ in agen:
      break

  assert primary.closed == ['primary']


def test_default_status_codes_membership():
  # 408 is left out on purpose: a timeout does not say whether the request was
  # processed, and litellm reports client-side timeouts as 408. Pinning the
  # set so that reasoning cannot be undone by an unrelated edit.
  assert FallbackModel.DEFAULT_STATUS_CODES == frozenset(
      {429, 500, 502, 503, 504, 529}
  )


@pytest.mark.asyncio
async def test_a_timeout_does_not_fall_back_by_default():
  backup = _FakeLlm(model='backup')
  timed_out = genai_errors.ClientError(408, {})
  fallback = FallbackModel(models=[_failing('primary', timed_out), backup])

  with pytest.raises(genai_errors.ClientError):
    await _collect(fallback, _request())

  assert not backup.seen_request_models


def test_remembering_a_session_twice_keeps_one_entry():
  # A long live session reconnects many times; each one records the owner
  # again. Without the de-duplication the table would grow per reconnect.
  fallback = FallbackModel(models=[_LiveLlm(model='a'), _LiveLlm(model='b')])
  request = _request()

  for _ in range(50):
    fallback._remember_live_owner(request, 1)

  assert len(fallback._live_owner) == 1
  assert fallback._recall_live_owner(request) == 1


def test_remembering_a_session_again_replaces_the_owner():
  fallback = FallbackModel(models=[_LiveLlm(model='a'), _LiveLlm(model='b')])
  request = _request()

  fallback._remember_live_owner(request, 0)
  fallback._remember_live_owner(request, 1)

  assert fallback._recall_live_owner(request) == 1


def test_every_private_attribute_is_accounted_for():
  # Copying whatever LlmRequest happens to hold is what made tools_dict crash
  # the wrapper, so the snapshot names what it restores. An attribute added
  # later has to be sorted into one tuple or the other — restored, or
  # deliberately left alone because it cannot be copied or is never edited.
  snapshotted = set(_SNAPSHOT_PRIVATE)
  skipped = set(_UNSNAPSHOTTED_PRIVATE)

  assert not snapshotted & skipped, (
      'A private attribute is in both _SNAPSHOT_PRIVATE and'
      ' _UNSNAPSHOTTED_PRIVATE; put it in exactly one.'
  )
  assert snapshotted | skipped == set(LlmRequest.__private_attributes__), (
      'LlmRequest has a private attribute not accounted for here. A rollback'
      ' between fallback attempts has to decide what happens to it: add it to'
      ' _SNAPSHOT_PRIVATE to restore it (it must be deep-copyable), or to'
      ' _UNSNAPSHOTTED_PRIVATE to leave it (say why). Both are in'
      ' _fallback_model.py.'
  )


def test_every_public_field_is_accounted_for():
  # A model edits the request in place, so a new public field a model touches
  # would leak across fallback attempts, the trap tools_dict was. This fails
  # until a field added to LlmRequest is sorted: restored by _RequestSnapshot,
  # or deliberately left. The lists live here, not in the module, because the
  # snapshot copies these fields by hand and reads neither at runtime;
  # test_a_failed_model_does_not_leak_its_edits_to_the_next is what proves a
  # restored field is actually restored.
  restored = {'contents', 'config', 'live_connect_config'}
  left = {
      'model',  # Reset to the delegate on every attempt.
      'tools_dict',  # Live tool objects, shared not copied.
      'cache_config',  # Written by a request processor before the call.
      'cache_metadata',  # Written onto the response.
      'cacheable_contents_token_count',  # Response-side too.
      'previous_interaction_id',  # Set by the interactions processor pre-call.
      'service_tier',  # Set by the interactions processor pre-call too.
  }

  assert (
      not restored & left
  ), 'A field is in both `restored` and `left`; put it in exactly one.'
  assert restored | left == set(LlmRequest.model_fields), (
      'LlmRequest has a public field not accounted for here. If a model edits'
      ' it mid-call, add it to `restored` AND to _RequestSnapshot (the'
      ' NamedTuple field, of(), and restore()), plus a leak test like'
      ' test_a_failed_model_does_not_leak_its_edits_to_the_next. If a model'
      ' never edits it, add it to `left`.'
  )


@pytest.mark.asyncio
async def test_rollback_preserves_transient_user_content_identity():
  transient_matches: list[list[bool]] = []

  class _CheckingLlm(_MutatingLlm):

    async def generate_content_async(self, llm_request, stream=False):
      transient_matches.append([
          _is_transient_user_content(llm_request, c)
          for c in llm_request.contents
      ])
      async for resp in super().generate_content_async(llm_request, stream):
        yield resp

  fallback = FallbackModel(
      models=[
          _CheckingLlm(model='primary', error=_rate_limited()),
          _CheckingLlm(model='backup'),
      ]
  )
  request = LlmRequest(
      contents=[types.Content(role='user', parts=[types.Part(text='hello')])]
  )
  request._insert_transient_user_content(
      [types.Content(role='user', parts=[types.Part(text='hello')])]
  )

  responses = await _collect(fallback, request)

  assert len(responses) == 1
  assert transient_matches == [[True, False], [True, False]]


@pytest.mark.asyncio
async def test_rollback_preserves_tool_appended_content_identity():
  appended_matches: list[list[bool]] = []

  class _CheckingLlm(_MutatingLlm):

    async def generate_content_async(self, llm_request, stream=False):
      appended_matches.append([
          is_tool_appended_content(llm_request, c) for c in llm_request.contents
      ])
      async for resp in super().generate_content_async(llm_request, stream):
        yield resp

  fallback = FallbackModel(
      models=[
          _CheckingLlm(model='primary', error=_rate_limited()),
          _CheckingLlm(model='backup'),
      ]
  )
  request = LlmRequest(
      contents=[types.Content(role='user', parts=[types.Part(text='hello')])]
  )
  append_tool_content(
      request,
      types.Content(role='user', parts=[types.Part(text='hello')]),
  )

  responses = await _collect(fallback, request)

  assert len(responses) == 1
  assert appended_matches == [[False, True], [False, True]]


def test_supports_dynamic_instruction_routing_requires_all_delegates():
  supported = FallbackModel(
      models=[Gemini(model='gemini-2.5-flash'), LiteLlm(model='openai/gpt-4o')]
  )
  unsupported = FallbackModel(
      models=[
          Gemini(model='gemini-2.5-flash'),
          LiteLlm(model='mistral/mistral-large-latest'),
      ]
  )
  assert supported._supports_dynamic_instruction_routing()
  assert not unsupported._supports_dynamic_instruction_routing()

  resolved_override = FallbackModel(models=['gemini-2.5-flash'])
  resolved_override._resolved['gemini-2.5-flash'] = Gemini(
      model='gemini-2.5-flash', use_interactions_api=True
  )
  assert not resolved_override._supports_dynamic_instruction_routing()

  class _DefaultRoutingLlm(_FakeLlm):

    def __init__(self, **kwargs):
      del kwargs
      raise AssertionError('must not instantiate default-routing BaseLlm')

  class _CustomRoutingLlm(_FakeLlm):

    def _supports_dynamic_instruction_routing(self) -> bool:
      return self.model.endswith('-ok')

  class _BrokenRoutingLlm(_FakeLlm):

    def __init__(self, **kwargs):
      del kwargs
      raise RuntimeError('missing env')

    def _supports_dynamic_instruction_routing(self) -> bool:
      return True

  extra_registry = {
      r'default-routing-.*': _DefaultRoutingLlm,
      r'custom-routing-.*': _CustomRoutingLlm,
      r'broken-routing-.*': _BrokenRoutingLlm,
  }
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
        string_supported = FallbackModel(
            models=[
                'gemini-2.5-flash',
                'openai/gpt-4o',
                'litellm:openai/gpt-4o',
                'default-routing-1',
            ]
        )
        string_unsupported = FallbackModel(
            models=['gemini-2.5-flash', 'mistral/mistral-large-latest']
        )
        typo_backup = FallbackModel(
            models=['gemini-2.5-flash', 'gemni-2.5-flash']
        )
        assert string_supported._supports_dynamic_instruction_routing()
        assert not string_unsupported._supports_dynamic_instruction_routing()
        assert not typo_backup._supports_dynamic_instruction_routing()
        assert not string_supported._resolved
        assert not string_unsupported._resolved
        assert not typo_backup._resolved

      assert FallbackModel(
          models=['custom-routing-ok']
      )._supports_dynamic_instruction_routing()
      assert not FallbackModel(
          models=['custom-routing-no']
      )._supports_dynamic_instruction_routing()
      assert not FallbackModel(
          models=['broken-routing-1']
      )._supports_dynamic_instruction_routing()
    finally:
      LLMRegistry.resolve.cache_clear()


def test_circuit_breaker_config_defaults_and_validation():
  """CircuitBreakerConfig enforces positive bounds and forbids extras."""
  default = CircuitBreakerConfig()
  assert default.failure_threshold == 3
  assert default.recovery_timeout_seconds == 30.0
  assert default.half_open_max_probes == 1
  assert default.success_threshold == 1

  with pytest.raises(pydantic.ValidationError):
    CircuitBreakerConfig(failure_threshold=0)
  with pytest.raises(pydantic.ValidationError):
    CircuitBreakerConfig(recovery_timeout_seconds=0.0)
  with pytest.raises(pydantic.ValidationError):
    CircuitBreakerConfig(half_open_max_probes=0)
  with pytest.raises(pydantic.ValidationError):
    CircuitBreakerConfig(success_threshold=0)
  with pytest.raises(pydantic.ValidationError):
    CircuitBreakerConfig(unknown_option=1)


def test_circuit_snapshot_is_frozen_and_forbids_extra():
  """CircuitSnapshot is immutable and rejects unknown fields."""
  snap = CircuitSnapshot(
      index=0,
      model='primary',
      state=CircuitState.CLOSED,
      consecutive_failures=0,
      consecutive_successes=0,
      in_flight_probes=0,
      open_until_monotonic=None,
  )
  with pytest.raises(pydantic.ValidationError):
    snap.state = CircuitState.OPEN
  with pytest.raises(pydantic.ValidationError):
    CircuitSnapshot(
        index=0,
        model='primary',
        state=CircuitState.CLOSED,
        consecutive_failures=0,
        consecutive_successes=0,
        in_flight_probes=0,
        open_until_monotonic=None,
        extra_field=True,
    )


def test_circuit_breaker_model_dump_round_trips():
  """FallbackModel serializes and restores its circuit_breaker config."""
  fallback = FallbackModel(
      models=['gemini-3.1-pro-preview', 'gemini-3.5-flash'],
      circuit_breaker=CircuitBreakerConfig(
          failure_threshold=2,
          recovery_timeout_seconds=15.0,
          half_open_max_probes=2,
          success_threshold=3,
      ),
  )

  restored = FallbackModel.model_validate(fallback.model_dump())

  assert restored.circuit_breaker == fallback.circuit_breaker
  assert len(restored.circuit_states()) == 2
  assert restored.circuit_states()[0].state == CircuitState.CLOSED


def test_circuit_states_and_reset_when_circuit_breaker_disabled():
  """Inspecting and resetting circuits is safe when circuit_breaker is None."""
  fallback = FallbackModel(models=[_FakeLlm(model='a'), _FakeLlm(model='b')])

  states = fallback.circuit_states()
  fallback.reset_circuits()

  assert [s.state for s in states] == [CircuitState.CLOSED, CircuitState.CLOSED]
  assert [s.model for s in states] == ['a', 'b']


async def test_circuit_opens_after_threshold_and_skips_primary(
    monkeypatch: pytest.MonkeyPatch,
):
  """Consecutive retriable failures open the circuit and route to backup."""
  now = 100.0
  monkeypatch.setattr(
      'google.adk.models._circuit_breaker.time.monotonic', lambda: now
  )
  primary = _failing('primary', _rate_limited())
  backup = _FakeLlm(model='backup')
  fallback = FallbackModel(
      models=[primary, backup],
      circuit_breaker=CircuitBreakerConfig(
          failure_threshold=2, recovery_timeout_seconds=30.0
      ),
  )

  # First two calls try primary, fail, and fall back to backup.
  await _collect(fallback, _request())
  assert fallback.circuit_states()[0].state == CircuitState.CLOSED
  assert fallback.circuit_states()[0].consecutive_failures == 1

  await _collect(fallback, _request())
  snap = fallback.circuit_states()[0]
  assert snap.state == CircuitState.OPEN
  assert snap.consecutive_failures == 2
  assert snap.open_until_monotonic == 130.0

  # Third call during cooldown skips primary completely.
  responses = await _collect(fallback, _request())
  assert [r.content.parts[0].text for r in responses] == ['backup']
  assert len(primary.seen_request_models) == 2
  assert len(backup.seen_request_models) == 3


async def test_non_retriable_error_does_not_count_toward_circuit_opening():
  """Non-retriable errors and errors without status leave circuits closed."""
  primary = _failing('primary', genai_errors.ClientError(400, {}))
  backup = _FakeLlm(model='backup')
  fallback = FallbackModel(
      models=[primary, backup],
      circuit_breaker=CircuitBreakerConfig(failure_threshold=1),
  )

  with pytest.raises(genai_errors.ClientError):
    await _collect(fallback, _request())

  primary.error = ValueError('boom')
  with pytest.raises(ValueError):
    await _collect(fallback, _request())

  snap = fallback.circuit_states()[0]
  assert snap.state == CircuitState.CLOSED
  assert snap.consecutive_failures == 0


async def test_success_resets_consecutive_failure_count():
  """A successful call resets consecutive_failures before the threshold."""
  primary = _failing('primary', _rate_limited())
  backup = _FakeLlm(model='backup')
  fallback = FallbackModel(
      models=[primary, backup],
      circuit_breaker=CircuitBreakerConfig(failure_threshold=2),
  )

  await _collect(fallback, _request())
  assert fallback.circuit_states()[0].consecutive_failures == 1

  primary.error = None
  await _collect(fallback, _request())
  assert fallback.circuit_states()[0].consecutive_failures == 0

  primary.error = _rate_limited()
  await _collect(fallback, _request())
  assert fallback.circuit_states()[0].state == CircuitState.CLOSED
  assert fallback.circuit_states()[0].consecutive_failures == 1


async def test_circuit_transitions_to_half_open_and_closes_on_probe_success(
    monkeypatch: pytest.MonkeyPatch,
):
  """After cooldown expires, a probe recovers the circuit back to closed."""
  now = 100.0
  monkeypatch.setattr(
      'google.adk.models._circuit_breaker.time.monotonic', lambda: now
  )
  primary = _failing('primary', _rate_limited())
  backup = _FakeLlm(model='backup')
  fallback = FallbackModel(
      models=[primary, backup],
      circuit_breaker=CircuitBreakerConfig(
          failure_threshold=1, recovery_timeout_seconds=10.0
      ),
  )

  await _collect(fallback, _request())
  assert fallback.circuit_states()[0].state == CircuitState.OPEN

  # Advance past cooldown and restore primary health.
  now = 110.0
  primary.error = None
  responses = await _collect(fallback, _request())

  assert [r.content.parts[0].text for r in responses] == ['primary']
  snap = fallback.circuit_states()[0]
  assert snap.state == CircuitState.CLOSED
  assert snap.consecutive_failures == 0
  assert snap.consecutive_successes == 0
  assert snap.in_flight_probes == 0
  assert snap.open_until_monotonic is None


async def test_half_open_requires_success_threshold_to_close(
    monkeypatch: pytest.MonkeyPatch,
):
  """Circuit stays half-open until success_threshold probes succeed."""
  now = 50.0
  monkeypatch.setattr(
      'google.adk.models._circuit_breaker.time.monotonic', lambda: now
  )
  primary = _failing('primary', _rate_limited())
  backup = _FakeLlm(model='backup')
  fallback = FallbackModel(
      models=[primary, backup],
      circuit_breaker=CircuitBreakerConfig(
          failure_threshold=1,
          recovery_timeout_seconds=10.0,
          success_threshold=2,
      ),
  )

  await _collect(fallback, _request())
  assert fallback.circuit_states()[0].state == CircuitState.OPEN

  now = 60.0
  primary.error = None

  await _collect(fallback, _request())
  mid = fallback.circuit_states()[0]
  assert mid.state == CircuitState.HALF_OPEN
  assert mid.consecutive_successes == 1
  assert mid.in_flight_probes == 0

  await _collect(fallback, _request())
  done = fallback.circuit_states()[0]
  assert done.state == CircuitState.CLOSED
  assert done.consecutive_failures == 0
  assert done.consecutive_successes == 0


async def test_half_open_probe_failure_reopens_circuit(
    monkeypatch: pytest.MonkeyPatch,
):
  """A failing probe in half-open immediately re-opens the circuit."""
  now = 10.0
  monkeypatch.setattr(
      'google.adk.models._circuit_breaker.time.monotonic', lambda: now
  )
  primary = _failing('primary', _rate_limited())
  backup = _FakeLlm(model='backup')
  fallback = FallbackModel(
      models=[primary, backup],
      circuit_breaker=CircuitBreakerConfig(
          failure_threshold=1, recovery_timeout_seconds=20.0
      ),
  )

  await _collect(fallback, _request())
  assert fallback.circuit_states()[0].open_until_monotonic == 30.0

  now = 30.0
  responses = await _collect(fallback, _request())
  assert [r.content.parts[0].text for r in responses] == ['backup']

  snap = fallback.circuit_states()[0]
  assert snap.state == CircuitState.OPEN
  assert snap.open_until_monotonic == 50.0
  assert snap.in_flight_probes == 0


async def test_half_open_limits_concurrent_probes_and_routes_others_to_backup(
    monkeypatch: pytest.MonkeyPatch,
):
  """Concurrent callers skip a busy half-open entry past max probes."""
  now = 100.0
  monkeypatch.setattr(
      'google.adk.models._circuit_breaker.time.monotonic', lambda: now
  )
  probe_started = asyncio.Event()
  allow_probe_finish = asyncio.Event()

  class _SlowProbeLlm(_FakeLlm):

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
      self.seen_request_models.append(llm_request.model)
      if self.error is not None:
        raise self.error
      probe_started.set()
      await allow_probe_finish.wait()
      yield self._response()

  primary = _SlowProbeLlm(model='primary', error=_rate_limited())
  backup = _FakeLlm(model='backup')
  fallback = FallbackModel(
      models=[primary, backup],
      circuit_breaker=CircuitBreakerConfig(
          failure_threshold=1,
          recovery_timeout_seconds=10.0,
          half_open_max_probes=1,
      ),
  )

  await _collect(fallback, _request())
  assert fallback.circuit_states()[0].state == CircuitState.OPEN

  now = 110.0
  primary.error = None
  probe_task = asyncio.create_task(_collect(fallback, _request()))
  await probe_started.wait()

  mid = fallback.circuit_states()[0]
  assert mid.state == CircuitState.HALF_OPEN
  assert mid.in_flight_probes == 1

  # While the single probe is in flight, another caller bypasses primary.
  second_responses = await _collect(fallback, _request())
  assert [r.content.parts[0].text for r in second_responses] == ['backup']
  assert len(primary.seen_request_models) == 2

  allow_probe_finish.set()
  probe_responses = await probe_task
  assert [r.content.parts[0].text for r in probe_responses] == ['primary']
  assert fallback.circuit_states()[0].state == CircuitState.CLOSED
  assert fallback.circuit_states()[0].in_flight_probes == 0


@pytest.mark.parametrize(
    'outcome',
    ['cancel', 'abandon', 'non_retriable'],
)
async def test_half_open_probe_is_released_without_leak(
    monkeypatch: pytest.MonkeyPatch, outcome: str
):
  """Unsettled probe slots are released on cancellation, close, or 4xx."""
  now = 100.0
  monkeypatch.setattr(
      'google.adk.models._circuit_breaker.time.monotonic', lambda: now
  )
  started = asyncio.Event()
  gate = asyncio.Event()

  class _ProbeLlm(_FakeLlm):

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
      self.seen_request_models.append(llm_request.model)
      if self.error is not None:
        raise self.error
      if outcome == 'abandon':
        yield self._response()
        yield self._response()
        return
      started.set()
      await gate.wait()
      yield self._response()

  primary = _ProbeLlm(model='primary', error=_rate_limited())
  backup = _FakeLlm(model='backup')
  fallback = FallbackModel(
      models=[primary, backup],
      circuit_breaker=CircuitBreakerConfig(
          failure_threshold=1, recovery_timeout_seconds=10.0
      ),
  )

  await _collect(fallback, _request())
  now = 110.0

  if outcome == 'non_retriable':
    primary.error = genai_errors.ClientError(400, {})
    with pytest.raises(genai_errors.ClientError):
      await _collect(fallback, _request())
  elif outcome == 'abandon':
    primary.error = None
    async with contextlib.aclosing(
        fallback.generate_content_async(_request(), stream=True)
    ) as agen:
      async for _ in agen:
        break
  else:
    primary.error = None
    task = asyncio.create_task(_collect(fallback, _request()))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
      await task

  snap = fallback.circuit_states()[0]
  assert snap.state == CircuitState.HALF_OPEN
  assert snap.in_flight_probes == 0


async def test_mid_stream_retriable_error_handling_for_probe_and_closed(
    monkeypatch: pytest.MonkeyPatch,
):
  """Mid-stream retriable errors re-open probes and release closed calls."""
  now = 10.0
  monkeypatch.setattr(
      'google.adk.models._circuit_breaker.time.monotonic', lambda: now
  )
  primary = _failing('primary', _rate_limited(), error_after=1)
  backup = _FakeLlm(model='backup')
  fallback = FallbackModel(
      models=[primary, backup],
      circuit_breaker=CircuitBreakerConfig(
          failure_threshold=1, recovery_timeout_seconds=15.0
      ),
  )

  # When CLOSED (not a probe), mid-stream retriable error does not open circuit.
  with pytest.raises(genai_errors.ClientError):
    await _collect(fallback, _request())
  assert fallback.circuit_states()[0].state == CircuitState.CLOSED
  assert not backup.seen_request_models

  # Open primary via pre-yield error, enter HALF_OPEN, then fail mid-stream.
  primary.error_after = 0
  await _collect(fallback, _request())
  assert fallback.circuit_states()[0].state == CircuitState.OPEN

  now = 25.0
  primary.error_after = 1
  with pytest.raises(genai_errors.ClientError):
    await _collect(fallback, _request())

  snap = fallback.circuit_states()[0]
  assert snap.state == CircuitState.OPEN
  assert snap.open_until_monotonic == 40.0
  assert snap.in_flight_probes == 0


async def test_multiple_half_open_probes_release_unused_backup_probe(
    monkeypatch: pytest.MonkeyPatch,
):
  """When multiple models are half-open and primary passes, backup releases."""
  now = 0.0
  monkeypatch.setattr(
      'google.adk.models._circuit_breaker.time.monotonic', lambda: now
  )
  first = _failing('first', _rate_limited())
  second = _failing('second', _rate_limited())
  fallback = FallbackModel(
      models=[first, second],
      circuit_breaker=CircuitBreakerConfig(
          failure_threshold=1, recovery_timeout_seconds=10.0
      ),
  )

  with pytest.raises(genai_errors.ClientError):
    await _collect(fallback, _request())

  assert [s.state for s in fallback.circuit_states()] == [
      CircuitState.OPEN,
      CircuitState.OPEN,
  ]

  now = 10.0
  first.error = None
  responses = await _collect(fallback, _request())
  assert [r.content.parts[0].text for r in responses] == ['first']

  states = fallback.circuit_states()
  assert states[0].state == CircuitState.CLOSED
  assert states[0].in_flight_probes == 0
  assert states[1].state == CircuitState.HALF_OPEN
  assert states[1].in_flight_probes == 0


async def test_all_circuits_open_falls_back_gracefully_ordered_by_cooldown(
    monkeypatch: pytest.MonkeyPatch,
):
  """When all models are open or busy, models try by earliest expiry."""
  now = 100.0
  monkeypatch.setattr(
      'google.adk.models._circuit_breaker.time.monotonic', lambda: now
  )
  tracker = CircuitBreakerTracker(
      CircuitBreakerConfig(failure_threshold=1, recovery_timeout_seconds=10.0)
  )
  # Put index 2 into busy HALF_OPEN (in_flight_probes == 1, deadline=None),
  # index 0 open until 120, and index 1 open until 112.
  tracker.record_failure(2, is_probe=False)
  now = 110.0
  acquired = tracker.acquire_candidates(3)
  # 0 and 1 are CLOSED, 2 transitions to HALF_OPEN and acquires a probe.
  assert acquired == [(0, False), (1, False), (2, True)]

  tracker.record_failure(0, is_probe=False)  # open until 120.0
  now = 102.0
  tracker.record_failure(1, is_probe=False)  # open until 112.0

  # At now=111.0, index 1 expires earliest (112), index 0 next (120), index 2 is
  # busy probing (None -> after finite deadlines).
  now = 111.0
  candidates = tracker.acquire_candidates(3)
  assert candidates == [(1, False), (0, False), (2, False)]


async def test_all_circuits_open_still_tries_and_recovers_in_fallback_model(
    monkeypatch: pytest.MonkeyPatch,
):
  """An all-open FallbackModel still tries models rather than failing."""
  now = 100.0
  monkeypatch.setattr(
      'google.adk.models._circuit_breaker.time.monotonic', lambda: now
  )
  primary = _failing('primary', _rate_limited())
  backup = _failing('backup', genai_errors.ServerError(503, {}))
  fallback = FallbackModel(
      models=[primary, backup],
      circuit_breaker=CircuitBreakerConfig(
          failure_threshold=1, recovery_timeout_seconds=30.0
      ),
  )

  with pytest.raises(genai_errors.ServerError):
    await _collect(fallback, _request())

  assert [s.state for s in fallback.circuit_states()] == [
      CircuitState.OPEN,
      CircuitState.OPEN,
  ]

  # Both are in cooldown, yet a succeeding backup still serves and recovers.
  now = 105.0
  backup.error = None
  responses = await _collect(fallback, _request())
  assert [r.content.parts[0].text for r in responses] == ['backup']
  assert fallback.circuit_states()[1].state == CircuitState.CLOSED


async def test_duplicate_model_names_track_circuits_independently(
    monkeypatch: pytest.MonkeyPatch,
):
  """Duplicate model names keep independent per-index circuits."""
  now = 10.0
  monkeypatch.setattr(
      'google.adk.models._circuit_breaker.time.monotonic', lambda: now
  )
  region_a = _failing('gemini-3.5-flash', _rate_limited())
  region_b = _FakeLlm(model='gemini-3.5-flash')
  fallback = FallbackModel(
      models=[region_a, region_b],
      circuit_breaker=CircuitBreakerConfig(
          failure_threshold=1, recovery_timeout_seconds=30.0
      ),
  )

  await _collect(fallback, _request())
  await _collect(fallback, _request())

  states = fallback.circuit_states()
  assert states[0].state == CircuitState.OPEN
  assert states[1].state == CircuitState.CLOSED
  assert len(region_a.seen_request_models) == 1
  assert len(region_b.seen_request_models) == 2

  fallback.reset_circuits()
  assert [s.state for s in fallback.circuit_states()] == [
      CircuitState.CLOSED,
      CircuitState.CLOSED,
  ]


async def test_connect_uses_circuit_breaker_and_recovers(
    monkeypatch: pytest.MonkeyPatch,
):
  """Fresh connect() calls open circuits on error and probe after cooldown."""
  now = 100.0
  monkeypatch.setattr(
      'google.adk.models._circuit_breaker.time.monotonic', lambda: now
  )
  primary = _LiveLlm(model='primary', connect_error=_rate_limited())
  backup = _LiveLlm(model='backup')
  fallback = FallbackModel(
      models=[primary, backup],
      circuit_breaker=CircuitBreakerConfig(
          failure_threshold=1, recovery_timeout_seconds=20.0
      ),
  )

  async with fallback.connect(_request()) as conn:
    assert conn.model == 'backup'
  assert fallback.circuit_states()[0].state == CircuitState.OPEN

  # During cooldown, primary is skipped.
  async with fallback.connect(_request()) as conn:
    assert conn.model == 'backup'
  assert len(primary.log) == 1

  # After cooldown, primary is probed and closes on connect.
  now = 120.0
  primary.connect_error = None
  async with fallback.connect(_request()) as conn:
    assert conn.model == 'primary'
  assert fallback.circuit_states()[0].state == CircuitState.CLOSED
  assert fallback.circuit_states()[0].in_flight_probes == 0


async def test_connect_releases_probe_on_non_retriable_error(
    monkeypatch: pytest.MonkeyPatch,
):
  """Non-retriable connect errors release any acquired half-open probe."""
  now = 100.0
  monkeypatch.setattr(
      'google.adk.models._circuit_breaker.time.monotonic', lambda: now
  )
  primary = _LiveLlm(model='primary', connect_error=_rate_limited())
  backup = _LiveLlm(model='backup')
  fallback = FallbackModel(
      models=[primary, backup],
      circuit_breaker=CircuitBreakerConfig(
          failure_threshold=1, recovery_timeout_seconds=10.0
      ),
  )

  async with fallback.connect(_request()):
    pass

  now = 110.0
  primary.connect_error = genai_errors.ClientError(400, {})
  with pytest.raises(genai_errors.ClientError):
    async with fallback.connect(_request()):
      pass

  snap = fallback.circuit_states()[0]
  assert snap.state == CircuitState.HALF_OPEN
  assert snap.in_flight_probes == 0


async def test_connect_resumption_never_skips_pinned_owner(
    monkeypatch: pytest.MonkeyPatch,
):
  """A live reconnect with a resumption handle bypasses circuit skipping."""
  now = 100.0
  monkeypatch.setattr(
      'google.adk.models._circuit_breaker.time.monotonic', lambda: now
  )
  primary = _LiveLlm(model='primary')
  backup = _LiveLlm(model='backup')
  fallback = FallbackModel(
      models=[primary, backup],
      circuit_breaker=CircuitBreakerConfig(
          failure_threshold=1, recovery_timeout_seconds=30.0
      ),
  )

  # Force backup's circuit OPEN via a failed fresh connect attempt.
  primary.connect_error = _rate_limited()
  backup.connect_error = genai_errors.ServerError(503, {})
  with pytest.raises(genai_errors.ServerError):
    async with fallback.connect(_request()):
      pass
  assert fallback.circuit_states()[1].state == CircuitState.OPEN

  # Now reconnect with backup's resumption handle while backup is healthy again
  # and still within cooldown: it must still connect to backup, not skip it.
  backup.connect_error = None
  async with fallback.connect(_resuming_request('backup', 'h-1')) as conn:
    assert conn.model == 'backup'


def test_circuit_breaker_tracker_thread_safety():
  """Concurrent tracker operations keep probe counts non-negative and valid."""
  tracker = CircuitBreakerTracker(
      CircuitBreakerConfig(
          failure_threshold=2,
          recovery_timeout_seconds=0.001,
          half_open_max_probes=2,
          success_threshold=1,
      )
  )
  errors: list[Exception] = []

  def _worker(worker_id: int) -> None:
    try:
      for step in range(50):
        candidates = tracker.acquire_candidates(3)
        for index, is_probe in candidates:
          if (worker_id + step + index) % 5 == 0:
            tracker.record_failure(index, is_probe=is_probe)
          elif (worker_id + step + index) % 5 == 1:
            tracker.release_probe(index, is_probe=is_probe)
          else:
            tracker.record_success(index, is_probe=is_probe)
    except Exception as exc:  # pylint: disable=broad-except
      errors.append(exc)

  threads = [threading.Thread(target=_worker, args=(i,)) for i in range(6)]
  for thread in threads:
    thread.start()
  for thread in threads:
    thread.join()

  assert not errors
  snaps = tracker.snapshots(['m0', 'm1', 'm2'])
  assert all(snap.in_flight_probes == 0 for snap in snaps)


def test_late_probe_success_does_not_cancel_newer_cooldown(
    monkeypatch: pytest.MonkeyPatch,
):
  """A late half-open probe success while OPEN releases slot without closing."""
  now = 0.0
  monkeypatch.setattr(
      'google.adk.models._circuit_breaker.time.monotonic', lambda: now
  )
  tracker = CircuitBreakerTracker(
      CircuitBreakerConfig(
          failure_threshold=1,
          recovery_timeout_seconds=30.0,
          half_open_max_probes=2,
      )
  )
  tracker.record_failure(0, is_probe=False)

  now = 31.0
  assert tracker.acquire_candidates(2) == [(0, True), (1, False)]
  assert tracker.acquire_candidates(2) == [(0, True), (1, False)]

  now = 32.0
  tracker.record_failure(0, is_probe=True)
  assert (
      tracker.snapshots(['primary', 'backup'])[0].open_until_monotonic == 62.0
  )

  now = 33.0
  tracker.record_success(0, is_probe=True)

  primary = tracker.snapshots(['primary', 'backup'])[0]
  assert primary.state == CircuitState.OPEN
  assert primary.open_until_monotonic == 62.0
  assert primary.in_flight_probes == 0
  assert tracker.acquire_candidates(2) == [(1, False)]


def test_late_probe_failure_does_not_extend_newer_cooldown(
    monkeypatch: pytest.MonkeyPatch,
):
  """A late half-open probe failure while OPEN does not bump failures/expiry."""
  now = 0.0
  monkeypatch.setattr(
      'google.adk.models._circuit_breaker.time.monotonic', lambda: now
  )
  tracker = CircuitBreakerTracker(
      CircuitBreakerConfig(
          failure_threshold=1,
          recovery_timeout_seconds=30.0,
          half_open_max_probes=2,
      )
  )
  tracker.record_failure(0, is_probe=False)

  now = 31.0
  assert tracker.acquire_candidates(2) == [(0, True), (1, False)]
  assert tracker.acquire_candidates(2) == [(0, True), (1, False)]

  now = 32.0
  tracker.record_failure(0, is_probe=True)

  now = 35.0
  tracker.record_failure(0, is_probe=True)

  primary = tracker.snapshots(['primary', 'backup'])[0]
  assert primary.state == CircuitState.OPEN
  assert primary.open_until_monotonic == 62.0
  assert primary.consecutive_failures == 2
  assert primary.in_flight_probes == 0


def test_late_probe_success_after_close_preserves_new_failure_count(
    monkeypatch: pytest.MonkeyPatch,
):
  """A late probe success after circuit closed does not reset new failures."""
  now = 0.0
  monkeypatch.setattr(
      'google.adk.models._circuit_breaker.time.monotonic', lambda: now
  )
  tracker = CircuitBreakerTracker(
      CircuitBreakerConfig(
          failure_threshold=2,
          recovery_timeout_seconds=10.0,
          half_open_max_probes=2,
      )
  )
  tracker.record_failure(0, is_probe=False)
  tracker.record_failure(0, is_probe=False)

  now = 10.0
  assert tracker.acquire_candidates(2) == [(0, True), (1, False)]
  assert tracker.acquire_candidates(2) == [(0, True), (1, False)]

  tracker.record_success(0, is_probe=True)
  tracker.record_failure(0, is_probe=False)
  tracker.record_success(0, is_probe=True)

  primary = tracker.snapshots(['primary', 'backup'])[0]
  assert primary.state == CircuitState.CLOSED
  assert primary.consecutive_failures == 1
  assert primary.in_flight_probes == 0


@pytest.mark.parametrize('stale_outcome', ['success', 'failure'])
def test_stale_probe_from_prior_half_open_window_ignored(
    monkeypatch: pytest.MonkeyPatch, stale_outcome: str
):
  """A probe from an older HALF_OPEN window cannot mutate a newer window."""
  now = 0.0
  monkeypatch.setattr(
      'google.adk.models._circuit_breaker.time.monotonic', lambda: now
  )
  tracker = CircuitBreakerTracker(
      CircuitBreakerConfig(
          failure_threshold=1,
          recovery_timeout_seconds=30.0,
          half_open_max_probes=2,
      )
  )
  tracker.record_failure(0, is_probe=False)

  # Window 1 at t=31: acquire probe1 and probe2.
  now = 31.0
  _, _, gen1 = tracker.acquire_attempts(2)[0]
  _, _, gen2 = tracker.acquire_attempts(2)[0]
  assert gen1 == gen2

  # Probe 1 fails at t=32 -> OPEN until t=62.
  now = 32.0
  tracker.record_failure(0, is_probe=True, probe_generation=gen1)

  # Window 2 at t=63: acquire probe3 while stale probe2 is still in flight.
  now = 63.0
  _, _, gen3 = tracker.acquire_attempts(2)[0]
  assert gen3 != gen2
  assert tracker.snapshots(['primary', 'backup'])[0].in_flight_probes == 2

  # Stale probe2 returns during window 2: releases slot, leaves window 2 alone.
  now = 64.0
  if stale_outcome == 'success':
    tracker.record_success(0, is_probe=True, probe_generation=gen2)
  else:
    tracker.record_failure(0, is_probe=True, probe_generation=gen2)

  snap = tracker.snapshots(['primary', 'backup'])[0]
  assert snap.state == CircuitState.HALF_OPEN
  assert snap.consecutive_successes == 0
  assert snap.in_flight_probes == 1

  # Window 2's own probe still closes the circuit cleanly.
  tracker.record_success(0, is_probe=True, probe_generation=gen3)
  snap = tracker.snapshots(['primary', 'backup'])[0]
  assert snap.state == CircuitState.CLOSED
  assert snap.in_flight_probes == 0


async def test_fallback_model_late_probe_after_reset_does_not_affect_new_probe(
    monkeypatch: pytest.MonkeyPatch,
):
  """A probe in flight across reset_circuits() does not corrupt a new probe."""
  now = 0.0
  monkeypatch.setattr(
      'google.adk.models._circuit_breaker.time.monotonic', lambda: now
  )
  stale_started = asyncio.Event()
  release_stale = asyncio.Event()
  fresh_started = asyncio.Event()
  release_fresh = asyncio.Event()
  call_count = 0

  class _GatedLlm(_FakeLlm):

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
      nonlocal call_count
      self.seen_request_models.append(llm_request.model)
      call_count += 1
      if call_count == 1:
        raise _rate_limited()
      if call_count == 2:
        stale_started.set()
        await release_stale.wait()
        raise _rate_limited()
      fresh_started.set()
      await release_fresh.wait()
      yield self._response()

  primary = _GatedLlm(model='primary')
  backup = _FakeLlm(model='backup')
  fallback = FallbackModel(
      models=[primary, backup],
      circuit_breaker=CircuitBreakerConfig(
          failure_threshold=1, recovery_timeout_seconds=10.0
      ),
  )

  # Call 1 opens primary.
  await _collect(fallback, _request())
  assert fallback.circuit_states()[0].state == CircuitState.OPEN

  # Call 2 starts a HALF_OPEN probe and pauses.
  now = 10.0
  stale_task = asyncio.create_task(_collect(fallback, _request()))
  await stale_started.wait()
  assert fallback.circuit_states()[0].in_flight_probes == 1

  # Reset circuits, open again, and start a fresh probe.
  fallback.reset_circuits()
  assert fallback.circuit_states()[0].state == CircuitState.CLOSED
  call_count = 0
  await _collect(fallback, _request())
  now = 20.0
  call_count = 2
  fresh_task = asyncio.create_task(_collect(fallback, _request()))
  await fresh_started.wait()
  assert fallback.circuit_states()[0].in_flight_probes == 1

  # Stale probe fails while fresh probe is in flight: must leave fresh alone.
  release_stale.set()
  await stale_task
  mid = fallback.circuit_states()[0]
  assert mid.state == CircuitState.HALF_OPEN
  assert mid.in_flight_probes == 1

  # Fresh probe finishes and closes the circuit cleanly.
  release_fresh.set()
  await fresh_task
  end = fallback.circuit_states()[0]
  assert end.state == CircuitState.CLOSED
  assert end.in_flight_probes == 0


async def test_fallback_model_late_probe_success_keeps_newer_cooldown(
    monkeypatch: pytest.MonkeyPatch,
):
  """Two concurrent HALF_OPEN probes: failure keeps cooldown on late success."""
  now = 0.0
  monkeypatch.setattr(
      'google.adk.models._circuit_breaker.time.monotonic', lambda: now
  )
  both_started = asyncio.Event()
  allow_fail = asyncio.Event()
  allow_succeed = asyncio.Event()
  attempts = 0

  class _ConcurrentProbeLlm(_FakeLlm):

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
      nonlocal attempts
      self.seen_request_models.append(llm_request.model)
      attempts += 1
      current = attempts
      if current == 1:
        raise _rate_limited()
      if current == 3:
        both_started.set()
      if current == 2:
        await allow_fail.wait()
        raise _rate_limited()
      await allow_succeed.wait()
      yield self._response()

  primary = _ConcurrentProbeLlm(model='primary')
  backup = _FakeLlm(model='backup')
  fallback = FallbackModel(
      models=[primary, backup],
      circuit_breaker=CircuitBreakerConfig(
          failure_threshold=1,
          recovery_timeout_seconds=30.0,
          half_open_max_probes=2,
      ),
  )

  # t=0: primary fails and opens until t=30.
  await _collect(fallback, _request())
  assert fallback.circuit_states()[0].open_until_monotonic == 30.0

  # t=31: launch two concurrent probes.
  now = 31.0
  probe1 = asyncio.create_task(_collect(fallback, _request()))
  probe2 = asyncio.create_task(_collect(fallback, _request()))
  await both_started.wait()

  # t=32: probe1 fails -> reopens until t=62.
  now = 32.0
  allow_fail.set()
  await probe1
  assert fallback.circuit_states()[0].state == CircuitState.OPEN
  assert fallback.circuit_states()[0].open_until_monotonic == 62.0

  # t=33: probe2 succeeds late -> must not clear cooldown until t=62.
  now = 33.0
  allow_succeed.set()
  await probe2
  snap = fallback.circuit_states()[0]
  assert snap.state == CircuitState.OPEN
  assert snap.open_until_monotonic == 62.0
  assert snap.in_flight_probes == 0

  # Next request skips primary and uses backup directly.
  backup_before = len(backup.seen_request_models)
  primary_before = len(primary.seen_request_models)
  responses = await _collect(fallback, _request())
  assert [r.content.parts[0].text for r in responses] == ['backup']
  assert len(primary.seen_request_models) == primary_before
  assert len(backup.seen_request_models) == backup_before + 1


