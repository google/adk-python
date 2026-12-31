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

"""Unit tests for A2A FileUriPolicy and converter/config integration."""

from __future__ import annotations

import copy
import logging
from unittest.mock import AsyncMock
from unittest.mock import Mock

from a2a.types import Message as A2AMessage
from google.adk.a2a import _compat
from google.adk.a2a.agent.config import A2aRemoteAgentConfig
from google.adk.a2a.converters import DEFAULT_POLICY
from google.adk.a2a.converters import DisallowedAction
from google.adk.a2a.converters import DisallowedFileUriError
from google.adk.a2a.converters import event_converter
from google.adk.a2a.converters import FileUriContext
from google.adk.a2a.converters import FileUriPolicy
from google.adk.a2a.converters import is_file_uri_placeholder
from google.adk.a2a.converters import make_a2a_part_converter
from google.adk.a2a.converters import to_adk_event
from google.adk.a2a.converters.part_converter import A2A_DATA_PART_METADATA_TYPE_FUNCTION_RESPONSE
from google.adk.a2a.converters.part_converter import A2A_DATA_PART_METADATA_TYPE_KEY
from google.adk.a2a.converters.part_converter import convert_a2a_part_to_genai_part
from google.adk.a2a.converters.request_converter import convert_a2a_request_to_agent_run_request
from google.adk.a2a.converters.utils import _get_adk_metadata_key
from google.adk.a2a.executor.a2a_agent_executor import A2aAgentExecutor
from google.adk.a2a.executor.config import A2aAgentExecutorConfig
from google.adk.agents.remote_a2a_agent import RemoteA2aAgent
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.genai import types as genai_types
import pytest

_NEVER_SAFE_URIS = [
    'file:///etc/passwd',
    'data:text/plain;base64,aGk=',
    'javascript:alert(1)',
    'ftp://example.com/f',
    'jar:file:///a.jar!/x',
    'mailto:a@example.com',
    'http://localhost/admin',
    'http://foo.localhost/x',
    'http://127.0.0.1/x',
    'http://2130706433/x',
    'http://0x7f.1/x',
    'http://169.254.169.254/computeMetadata/v1/',
    'http://metadata.google.internal/computeMetadata/v1/',
    'http://metadata.google.internal./computeMetadata/v1/',
    'http://metadata.goog/computeMetadata/v1/',
    'http://metadata.google/computeMetadata/v1/',
    'http://metadata/computeMetadata/v1/',
    'https://sub.metadata.goog/x',
    'https://instance-data/x',
    'https://svc.internal/x',
    'https://host.local/x',
    'https://kubernetes.default.svc/x',
    'http://[::1]/x',
    'https://user:pass@example.com/f',
    'gs://bucket/a/../secret',
    'gs://bucket/a/./f',
    'gs://bucket/inbox/?/../../secret',
    'gs://bucket/inbox/#/../../secret',
    'gs://bucket/inbox/..?x',
    'gs://bucket/inbox/..#x',
    'https://cdn.example.com/inbox/..;/secret',
    'https://cdn.example.com/inbox/..;v=1/secret',
    'https://cdn.example.com/inbox/..%3B/secret',
    'https://cdn.example.com/inbox/.;x/secret',
    'gs://bucket/a/%2e%2e/secret',
    'gs://bucket/a/%2E%2E/secret',
    'gs://bucket/a%2Fb',
    'gs://bucket/a%5cb',
    'https://cdn.example.com/inbox/..%2fsecret',
    'https://cdn.example.com/inbox/a%2f..%2fsecret',
    'https://cdn.example.com/inbox/a%2f%2fb',
    'https://cdn.example.com/inbox/%252f..%252f/secret',
    'https://cdn.example.com/inbox/a%252f../secret',
    'https://cdn.example.com/a/x%252fy',
    'gs://bucket//f',
    'gs://bucket/f%00',
    'gs://bucket/f%0a',
    'gs://bucket/a/%252e%252e/secret',
    'gs://bucket/a/%25252e%25252e/secret',
    'https://cdn.example.com/inbox/%2%65%2%65/secret',
    'https://cdn.example.com/inbox/%%32%65%%32%65/secret',
    'gs://bucket/a/ /../x',
    'http://local host/x',
    'http://%6c%6f%63%61%6c%68%6f%73%74/admin',
    'http://127.0.0.%31/admin',
    'http://169.254.169.%32%35%34/computeMetadata/v1/',
    'http://metadata%2egoogle%2einternal/computeMetadata/v1/',
    'http://127\u30020\u30020\u30021/admin',
    'http://localhost:8080/admin',
    'http://127.0.0.1:80/admin',
    'http://localhost:80:80/admin',
    'http://127.0.0.1:80:80/admin',
    'http://0:0:0:0:0:0:0:1/admin',
    'http://example.com:/f',
    'http://example.com:0/f',
    'http://example.com:999999/f',
    'http://example.com:65536/f',
    'https://\u212A.example.com/f',
    'gs://-bucket/f',
    'gs://ab/f',
    'files/../abc',
    'files/abc/def',
    'file-../abc',
    'relative/path',
    'gs:///no-bucket',
    'not a uri',
    '',
    'gs://bucket/f\n',
]


def _ctx(uri: str) -> FileUriContext:
  return FileUriContext(uri=uri)


def _function_response_part_with_file_uri() -> _compat.Part:
  """A function response nesting one gs:// file part and one inline part."""
  return _compat.make_data_part(
      data={
          'id': 'c1',
          'name': 'tool',
          'response': {'ok': True},
          'parts': [
              {
                  'file_data': {
                      'file_uri': 'gs://victim-bucket/secret.pdf',
                      'mime_type': 'application/pdf',
                      'display_name': 'secret.pdf',
                  }
              },
              {
                  'inline_data': {
                      'data': 'aGk=',
                      'mime_type': 'text/plain',
                  }
              },
          ],
      },
      metadata={
          _get_adk_metadata_key(
              A2A_DATA_PART_METADATA_TYPE_KEY
          ): A2A_DATA_PART_METADATA_TYPE_FUNCTION_RESPONSE
      },
  )


class TestFileUriPolicy:

  def test_default_policy_admits_no_uri(self):
    assert DEFAULT_POLICY == FileUriPolicy()

  def test_policy_without_arguments_denies_every_uri(self):
    policy = FileUriPolicy()
    assert not policy.is_allowed(_ctx('gs://bucket/f'))
    assert not policy.is_allowed(_ctx('https://example.com/f.png'))
    assert policy.on_disallowed is DisallowedAction.PLACEHOLDER

  def test_allow_all_admits_ordinary_uris(self):
    policy = FileUriPolicy.allow_all()
    assert policy.is_allowed(_ctx('gs://bucket/path/f.pdf'))
    assert policy.is_allowed(_ctx('https://example.com/f.png?x=1'))
    assert policy.is_allowed(_ctx('https://example.com:8443/f.png'))
    assert policy.is_allowed(_ctx('gs://123456/f.pdf'))
    assert policy.is_allowed(_ctx('gs://0xbucket/f.pdf'))
    assert policy.is_allowed(_ctx('gs://my_bucket.example.com/f.pdf'))

  def test_unencoded_artifact_names_are_judged_like_encoded_ones(self):
    prefixes = FileUriPolicy.allow_prefixes('gs://artifacts/app/user/')
    spaces = _ctx('gs://artifacts/app/user/session/my report.pdf/0')
    brackets = _ctx('gs://artifacts/app/user/session/100% done [v2].txt/1')
    braces = _ctx('gs://artifacts/app/user/session/café {d}.md/0')
    hash_name = _ctx('gs://artifacts/app/user/session/C# notes.md/0')

    for item in (spaces, brackets, braces, hash_name):
      assert FileUriPolicy.allow_all().is_allowed(item)
      assert prefixes.is_allowed(item)

    assert not prefixes.is_allowed(
        _ctx('gs://artifacts/app/other/s/my report.pdf/0')
    )

  def test_encoded_slash_download_link_admitted_when_allowlisted(self):
    url = (
        'https://storage.example.com/v0/b/my-bucket/o/dir%2Ffile.png?alt=media'
    )
    prefix_policy = FileUriPolicy.allow_prefixes(
        'https://storage.example.com/v0/b/my-bucket/o/'
    )
    assert not FileUriPolicy().is_allowed(_ctx(url))
    assert prefix_policy.is_allowed(_ctx(url))
    assert FileUriPolicy.allow_all().is_allowed(_ctx(url))

  def test_unencoded_path_with_short_host(self):
    short_host = _ctx('https://a.co/my report.pdf')
    assert FileUriPolicy.allow_all().is_allowed(short_host)
    assert FileUriPolicy.allow_prefixes('https://a.co/').is_allowed(short_host)

  def test_allow_all_admits_host_with_trailing_dot(self):
    assert FileUriPolicy.allow_all().is_allowed(
        _ctx('https://cdn.example.com./f')
    )
    assert not FileUriPolicy.allow_all().is_allowed(_ctx('http://localhost./f'))

  def test_allow_prefixes_compares_host_case_in_ascii_only(self):
    policy = FileUriPolicy.allow_prefixes('https://k.example.com/')
    assert policy.is_allowed(_ctx('https://K.EXAMPLE.COM/f'))
    assert not policy.is_allowed(_ctx('https://\u212A.example.com/f'))

  @pytest.mark.parametrize(
      'file_id', ['files/abc-123', 'file-abc123XYZ', 'assistant-abc123']
  )
  def test_provider_file_id_admitted_only_by_allow_all_or_predicate(
      self, file_id: str
  ):
    ctx = _ctx(file_id)
    assert not FileUriPolicy().is_allowed(ctx)
    assert not FileUriPolicy.allow_prefixes('gs://inbox/in/').is_allowed(ctx)
    assert FileUriPolicy.allow_all().is_allowed(ctx)
    pred_policy = FileUriPolicy(predicate=lambda c: c.uri == file_id)
    assert pred_policy.is_allowed(ctx)

  def test_allow_prefixes_admits_and_denies_boundaries(self):
    policy = FileUriPolicy.allow_prefixes('gs://shared/inbox/')
    assert policy.is_allowed(_ctx('gs://shared/inbox/f.pdf'))
    assert policy.is_allowed(_ctx('gs://shared/inbox/sub/f.pdf'))
    assert policy.is_allowed(_ctx('GS://SHARED/inbox/f.pdf'))

    assert not policy.is_allowed(_ctx('gs://shared/inbox-other/f.pdf'))
    assert not policy.is_allowed(_ctx('gs://shared-other/inbox/f.pdf'))
    assert not policy.is_allowed(_ctx('gs://shared/f.pdf'))
    assert not policy.is_allowed(_ctx('gs://shared/INBOX/f.pdf'))
    assert not policy.is_allowed(_ctx('http://shared/inbox/f.pdf'))
    assert not policy.is_allowed(_ctx('gs://shared/inbox/../secret'))
    assert not policy.is_allowed(_ctx('gs://shared/inbox/%2e%2e/secret'))

  def test_allow_prefixes_matches_any_of_several_prefixes(self):
    policy = FileUriPolicy.allow_prefixes(
        'gs://inbox/in/', 'https://cdn.example.com/'
    )
    assert policy.is_allowed(_ctx('gs://inbox/in/f'))
    assert policy.is_allowed(_ctx('https://cdn.example.com/img.png'))
    assert not policy.is_allowed(
        _ctx('https://cdn.example.com.evil.test/img.png')
    )

  @pytest.mark.parametrize(
      'bad_prefix',
      [
          '',
          'gs://bucket/a\tb/',
          'gs://bucket',
          'gs://bucket/path',
          'gs://',
          'bucket/path/',
          'file:///tmp/',
          'http://127.0.0.1/',
          'https://example.com/?q=1/',
          'gs://bucket/inbox/?q=1/',
          'gs://bucket/inbox/#frag/',
          'gs://bucket/../',
      ],
  )
  def test_allow_prefixes_rejects_malformed_prefixes(self, bad_prefix: str):
    with pytest.raises(ValueError):
      FileUriPolicy.allow_prefixes(bad_prefix)

  def test_predicate_admits_what_prefixes_do_not(self):
    policy = FileUriPolicy(
        allowed_prefixes=('gs://inbox/in/',),
        predicate=lambda c: (
            c.mime_type == 'image/png' and c.uri.startswith('https://')
        ),
    )
    assert policy.is_allowed(_ctx('gs://inbox/in/f'))
    assert policy.is_allowed(
        FileUriContext(uri='https://x.test/i.png', mime_type='image/png')
    )
    assert not policy.is_allowed(
        FileUriContext(uri='https://x.test/i.pdf', mime_type='application/pdf')
    )

  def test_deepcopy_preserves_policy_with_predicate(self):
    policy = FileUriPolicy(predicate=lambda c: c.uri.startswith('gs://'))
    assert copy.deepcopy(policy) is policy

  def test_equality_repr_and_no_private_allow_all_kwarg(self):
    p1 = FileUriPolicy.allow_prefixes('gs://shared/inbox/')
    p2 = FileUriPolicy.allow_prefixes('gs://shared/inbox/')
    assert p1 == p2
    assert hash(p1) == hash(p2)
    assert len({p1, p2}) == 1
    assert FileUriPolicy.allow_all() == FileUriPolicy.allow_all()
    assert hash(FileUriPolicy.allow_all()) == hash(FileUriPolicy.allow_all())
    assert FileUriPolicy.allow_all() != FileUriPolicy()
    assert 'allow_all' in repr(FileUriPolicy.allow_all())
    assert 'gs://shared/inbox/' in repr(p1)
    with pytest.raises(TypeError):
      FileUriPolicy(_allow_all=True)  # type: ignore[call-arg]

  @pytest.mark.parametrize('uri', _NEVER_SAFE_URIS)
  def test_allow_all_denies_never_safe_uri(self, uri: str):
    assert not FileUriPolicy.allow_all().is_allowed(_ctx(uri))

  @pytest.mark.parametrize('uri', _NEVER_SAFE_URIS)
  def test_predicate_admitting_everything_denies_never_safe_uri(self, uri: str):
    policy = FileUriPolicy(predicate=lambda _: True)
    assert not policy.is_allowed(_ctx(uri))


class TestPartConverterPolicyActions:

  def test_placeholder_sanitizes_name_and_mime_and_omits_uri(self, caplog):
    part = _compat.make_file_part_with_uri(
        uri='gs://secret-bucket/private/token.pdf',
        name='evil"name\\\nline2\u2028' + ('a' * 200),
        mime_type='text/plain"\r\n',
    )
    converter = make_a2a_part_converter(FileUriPolicy())
    with caplog.at_level(logging.WARNING):
      result = converter(part)

    assert isinstance(result, genai_types.Part)
    assert result.file_data is None
    assert result.text is not None
    assert 'secret-bucket' not in result.text
    assert '\n' not in result.text
    assert '\r' not in result.text
    assert '\u2028' not in result.text
    assert '\\' not in result.text
    assert result.text.startswith('[A2A file reference not loaded: name="')
    assert 'mime="text/plain"]' in result.text
    assert any(
        'scheme: gs' in r.message and 'action: placeholder' in r.message
        for r in caplog.records
    )
    assert all('secret-bucket' not in r.message for r in caplog.records)

  def test_default_converter_replaces_file_uri_with_placeholder(self):
    part = _compat.make_file_part_with_uri(
        uri='gs://bucket/file.pdf', name='file.pdf', mime_type='application/pdf'
    )
    result = convert_a2a_part_to_genai_part(part)

    assert result is not None
    assert result.file_data is None
    assert is_file_uri_placeholder(result)

  def test_default_converter_strips_function_response_file_uri(self, caplog):
    data_part = _function_response_part_with_file_uri()

    with caplog.at_level(logging.WARNING):
      result = convert_a2a_part_to_genai_part(data_part)

    assert result is not None
    assert result.function_response is not None
    kept_parts = result.function_response.parts or []
    assert len(kept_parts) == 1
    assert kept_parts[0].inline_data is not None
    assert all('victim-bucket' not in r.message for r in caplog.records)

  def test_file_uri_policy_keyword_applies_policy(self):
    part = _compat.make_file_part_with_uri(
        uri='gs://bucket/file.pdf', name='file.pdf', mime_type='application/pdf'
    )
    allowed = convert_a2a_part_to_genai_part(
        part, file_uri_policy=FileUriPolicy.allow_prefixes('gs://bucket/')
    )
    denied = convert_a2a_part_to_genai_part(
        part, file_uri_policy=FileUriPolicy()
    )

    assert allowed is not None and allowed.file_data is not None
    assert denied is not None and denied.file_data is None
    assert is_file_uri_placeholder(denied)
    assert not is_file_uri_placeholder(allowed)

  def test_drop_returns_none(self, caplog):
    part = _compat.make_file_part_with_uri(
        uri='gs://secret-bucket/private.pdf',
        name='private.pdf',
        mime_type='application/pdf',
    )
    converter = make_a2a_part_converter(
        FileUriPolicy(on_disallowed=DisallowedAction.DROP)
    )
    with caplog.at_level(logging.WARNING):
      result = converter(part)

    assert result is None
    assert any('action: drop' in r.message for r in caplog.records)
    assert all('secret-bucket' not in r.message for r in caplog.records)

  def test_reject_raises_disallowed_file_uri_error(self, caplog):
    part = _compat.make_file_part_with_uri(
        uri='gs://secret-bucket/private.pdf',
        name='private.pdf',
        mime_type='application/pdf',
    )
    converter = make_a2a_part_converter(
        FileUriPolicy(on_disallowed=DisallowedAction.REJECT)
    )
    with caplog.at_level(logging.WARNING):
      with pytest.raises(DisallowedFileUriError):
        converter(part)

    assert any('action: reject' in r.message for r in caplog.records)
    assert all('secret-bucket' not in r.message for r in caplog.records)

  def test_function_response_nested_file_uri_enforces_policy(self, caplog):
    data_part = _function_response_part_with_file_uri()

    with caplog.at_level(logging.WARNING):
      deny_result = make_a2a_part_converter(FileUriPolicy())(data_part)
    assert isinstance(deny_result, genai_types.Part)
    assert deny_result.function_response is not None
    kept_parts = deny_result.function_response.parts or []
    assert len(kept_parts) == 1
    assert kept_parts[0].file_data is None
    assert kept_parts[0].inline_data is not None
    assert all('victim-bucket' not in r.message for r in caplog.records)

    reject_converter = make_a2a_part_converter(
        FileUriPolicy(on_disallowed=DisallowedAction.REJECT)
    )
    with pytest.raises(DisallowedFileUriError):
      reject_converter(data_part)

    allowed_converter = make_a2a_part_converter(
        FileUriPolicy.allow_prefixes('gs://victim-bucket/')
    )
    allowed_result = allowed_converter(data_part)
    assert isinstance(allowed_result, genai_types.Part)
    assert allowed_result.function_response is not None
    assert len(allowed_result.function_response.parts or []) == 2

  @pytest.mark.parametrize(
      'action', [DisallowedAction.DROP, DisallowedAction.REJECT]
  )
  def test_client_event_converters_skip_blocked_part_without_logging_uri(
      self, action: DisallowedAction, caplog
  ):
    msg = A2AMessage(
        message_id='m1',
        role=_compat.ROLE_AGENT,
        parts=[
            _compat.make_file_part_with_uri(
                uri='gs://secret-bucket/private.pdf',
                name='private.pdf',
                mime_type='application/pdf',
            ),
            _compat.make_text_part('hello'),
        ],
    )
    converter = make_a2a_part_converter(FileUriPolicy(on_disallowed=action))
    with caplog.at_level(logging.WARNING):
      ev_v2 = to_adk_event.convert_a2a_message_to_event(
          msg, 'remote', part_converter=converter
      )
      ev_legacy = event_converter.convert_a2a_message_to_event(
          msg, 'remote', part_converter=converter
      )

    for ev in (ev_v2, ev_legacy):
      assert ev.content is not None
      assert [p.text for p in ev.content.parts or []] == ['hello']
      assert all(p.file_data is None for p in ev.content.parts or [])
    assert all('secret-bucket' not in r.message for r in caplog.records)
    if action is DisallowedAction.DROP:
      assert any('no GenAI equivalent' in r.message for r in caplog.records)


def _sample_card():
  return _compat.parse_agent_card(
      {
          'name': 'remote',
          'description': 'd',
          'version': '1.0',
          'supported_interfaces': [
              {'url': 'http://test', 'protocol_binding': 'JSONRPC'}
          ],
          'default_input_modes': ['text/plain'],
          'default_output_modes': ['text/plain'],
      }
      if _compat.IS_A2A_V1
      else {
          'name': 'remote',
          'url': 'http://test',
          'description': 'd',
          'capabilities': {},
          'version': '1.0',
          'defaultInputModes': ['text/plain'],
          'defaultOutputModes': ['text/plain'],
          'skills': [],
      }
  )


class TestConfigAndWiring:

  def test_executor_config_rejects_policy_and_custom_converter(self):
    with pytest.raises(ValueError, match='not both'):
      A2aAgentExecutorConfig(
          file_uri_policy=FileUriPolicy.allow_all(),
          a2a_part_converter=lambda p: None,
      )

  def test_remote_agent_config_rejects_policy_and_custom_converter(self):
    with pytest.raises(ValueError, match='not both'):
      A2aRemoteAgentConfig(
          file_uri_policy=FileUriPolicy.allow_all(),
          a2a_part_converter=lambda p: None,
      )

  def test_remote_agent_config_deepcopy_with_policy(self):
    cfg = A2aRemoteAgentConfig(
        file_uri_policy=FileUriPolicy(predicate=lambda c: True)
    )
    copied = copy.deepcopy(cfg)
    assert copied.file_uri_policy is cfg.file_uri_policy

  def test_remote_agent_ctor_rejects_policy_and_legacy_converter(self):
    with pytest.raises(ValueError, match='not both'):
      RemoteA2aAgent(
          name='remote',
          agent_card=_sample_card(),
          a2a_part_converter=lambda p: None,
          config=A2aRemoteAgentConfig(
              file_uri_policy=FileUriPolicy.allow_all()
          ),
      )

  def test_remote_agent_keeps_default_response_persistence_with_policy(self):
    agent = RemoteA2aAgent(
        name='remote',
        agent_card=_sample_card(),
        use_legacy=False,
        config=A2aRemoteAgentConfig(
            file_uri_policy=FileUriPolicy.allow_prefixes('gs://shared/inbox/')
        ),
    )
    # pylint: disable=protected-access
    assert agent._has_default_response_persistence()

  @pytest.mark.asyncio
  @pytest.mark.parametrize('use_legacy', [True, False])
  async def test_executor_reject_raises_invalid_params_before_runner(
      self, use_legacy: bool
  ):
    runner = Mock(spec=Runner)
    runner.app_name = 'test_app'
    runner.run_async = Mock()
    executor = A2aAgentExecutor(
        runner=runner,
        config=A2aAgentExecutorConfig(
            file_uri_policy=FileUriPolicy(on_disallowed=DisallowedAction.REJECT)
        ),
        use_legacy=use_legacy,
        force_new_version=not use_legacy,
    )
    context = Mock()
    context.task_id = 't1'
    context.context_id = 'c1'
    context.current_task = None
    context.metadata = {}
    context.call_context = None
    context.message = A2AMessage(
        message_id='m1',
        role=_compat.ROLE_USER,
        parts=[
            _compat.make_file_part_with_uri(
                uri='gs://victim/secret.pdf',
                mime_type='application/pdf',
                name='secret.pdf',
            )
        ],
    )
    event_queue = Mock()
    event_queue.enqueue_event = AsyncMock()

    with pytest.raises(Exception) as exc_info:
      await executor.execute(context, event_queue)

    exc = exc_info.value
    if _compat.IS_A2A_V1:
      from a2a.utils.errors import InvalidParamsError

      assert isinstance(exc, InvalidParamsError)
    else:
      from a2a.utils.errors import ServerError

      assert isinstance(exc, ServerError)
      assert exc.error.code == -32602
    runner.run_async.assert_not_called()
    event_queue.enqueue_event.assert_not_called()

  @pytest.mark.asyncio
  async def test_legacy_executor_precheck_rejects_function_response_before_submit(
      self,
  ):
    runner = Mock(spec=Runner)
    runner.app_name = 'test_app'
    runner.run_async = Mock()
    executor = A2aAgentExecutor(
        runner=runner,
        config=A2aAgentExecutorConfig(
            file_uri_policy=FileUriPolicy(on_disallowed=DisallowedAction.REJECT)
        ),
        use_legacy=True,
    )
    context = Mock()
    context.task_id = 't1'
    context.context_id = 'c1'
    context.current_task = None
    context.metadata = {}
    context.call_context = None
    context.message = A2AMessage(
        message_id='m1',
        role=_compat.ROLE_USER,
        parts=[
            _compat.make_data_part(
                data={
                    'id': 'c1',
                    'name': 'tool',
                    'response': {'ok': True},
                    'parts': [{
                        'file_data': {
                            'file_uri': 'gs://victim/secret.pdf',
                            'mime_type': 'application/pdf',
                        }
                    }],
                },
                metadata={
                    _get_adk_metadata_key(
                        A2A_DATA_PART_METADATA_TYPE_KEY
                    ): A2A_DATA_PART_METADATA_TYPE_FUNCTION_RESPONSE
                },
            )
        ],
    )
    event_queue = Mock()
    event_queue.enqueue_event = AsyncMock()

    with pytest.raises(Exception) as exc_info:
      await executor.execute(context, event_queue)

    exc = exc_info.value
    if _compat.IS_A2A_V1:
      from a2a.utils.errors import InvalidParamsError

      assert isinstance(exc, InvalidParamsError)
    else:
      from a2a.utils.errors import ServerError

      assert isinstance(exc, ServerError)
      assert exc.error.code == -32602
    runner.run_async.assert_not_called()
    event_queue.enqueue_event.assert_not_called()

  @pytest.mark.asyncio
  async def test_legacy_executor_precheck_predicate_error_emits_submitted_then_failed(
      self,
  ):
    def _boom(_ctx: FileUriContext) -> bool:
      raise RuntimeError('secret predicate detail')

    runner = Mock(spec=Runner)
    runner.app_name = 'test_app'
    runner.run_async = Mock()
    executor = A2aAgentExecutor(
        runner=runner,
        config=A2aAgentExecutorConfig(
            file_uri_policy=FileUriPolicy(
                predicate=_boom, on_disallowed=DisallowedAction.REJECT
            )
        ),
        use_legacy=True,
    )
    context = Mock()
    context.task_id = 't1'
    context.context_id = 'c1'
    context.current_task = None
    context.metadata = {}
    context.call_context = None
    context.message = A2AMessage(
        message_id='m1',
        role=_compat.ROLE_USER,
        parts=[
            _compat.make_file_part_with_uri(
                uri='gs://bucket/file.pdf',
                mime_type='application/pdf',
                name='file.pdf',
            )
        ],
    )
    event_queue = Mock()
    event_queue.enqueue_event = AsyncMock()

    await executor.execute(context, event_queue)

    assert event_queue.enqueue_event.call_count == 2
    first = event_queue.enqueue_event.call_args_list[0][0][0]
    second = event_queue.enqueue_event.call_args_list[1][0][0]
    assert first.status.state == _compat.TS_SUBMITTED
    assert second.status.state == _compat.TS_FAILED
    text = _compat.part_text(second.status.message.parts[0])
    assert 'secret predicate detail' not in text
    assert 'error_id' in text
    runner.run_async.assert_not_called()

  @pytest.mark.asyncio
  @pytest.mark.parametrize('use_legacy', [True, False])
  @pytest.mark.parametrize(
      'policy,expected_uris',
      [
          (None, []),
          (FileUriPolicy(), []),
          (
              FileUriPolicy.allow_prefixes('gs://shared/inbox/'),
              ['gs://shared/inbox/ok.pdf'],
          ),
      ],
  )
  async def test_executor_applies_file_uri_policy_to_runner_message(
      self,
      use_legacy: bool,
      policy: FileUriPolicy | None,
      expected_uris: list[str],
  ):
    received_messages: list[genai_types.Content] = []
    session_service = InMemorySessionService()

    class _RecordingRunner(Runner):

      def __init__(self):
        agent = Mock()
        agent.name = 'test_agent'
        super().__init__(
            app_name='test_app',
            agent=agent,
            session_service=session_service,
        )

      async def run_async(self, **kwargs):
        received_messages.append(kwargs['new_message'])
        if False:
          yield

    config = (
        A2aAgentExecutorConfig(file_uri_policy=policy)
        if policy is not None
        else None
    )
    executor = A2aAgentExecutor(
        runner=_RecordingRunner(),
        config=config,
        use_legacy=use_legacy,
        force_new_version=not use_legacy,
    )
    context = Mock()
    context.task_id = 't1'
    context.context_id = 'c1'
    context.current_task = None
    context.metadata = {}
    context.call_context = None
    context.message = A2AMessage(
        message_id='m1',
        role=_compat.ROLE_USER,
        parts=[
            _compat.make_file_part_with_uri(
                uri='gs://shared/inbox/ok.pdf',
                mime_type='application/pdf',
                name='ok.pdf',
            ),
            _compat.make_file_part_with_uri(
                uri='gs://other/secret.pdf',
                mime_type='application/pdf',
                name='secret.pdf',
            ),
        ],
    )
    event_queue = Mock()
    event_queue.enqueue_event = AsyncMock()

    await executor.execute(context, event_queue)

    assert len(received_messages) == 1
    parts = received_messages[0].parts or []
    assert [p.file_data.file_uri for p in parts if p.file_data] == expected_uris
    placeholders = [p for p in parts if is_file_uri_placeholder(p)]
    assert len(placeholders) == 2 - len(expected_uris)

  @pytest.mark.asyncio
  @pytest.mark.parametrize('use_legacy', [True, False])
  async def test_remote_agent_applies_file_uri_policy(self, use_legacy: bool):
    agent = RemoteA2aAgent(
        name='remote',
        agent_card=_sample_card(),
        use_legacy=use_legacy,
        config=A2aRemoteAgentConfig(
            file_uri_policy=FileUriPolicy.allow_prefixes('gs://shared/outbox/')
        ),
    )
    msg = A2AMessage(
        message_id='m1',
        role=_compat.ROLE_AGENT,
        parts=[
            _compat.make_file_part_with_uri(
                uri='gs://shared/outbox/ok.pdf',
                mime_type='application/pdf',
                name='ok.pdf',
            ),
            _compat.make_file_part_with_uri(
                uri='gs://other/secret.pdf',
                mime_type='application/pdf',
                name='secret.pdf',
            ),
        ],
    )
    ctx = Mock()
    ctx.invocation_id = 'inv1'
    ctx.branch = None
    # pylint: disable=protected-access
    handler = (
        agent._handle_a2a_response
        if use_legacy
        else agent._handle_a2a_response_v2
    )
    event = await handler(msg, ctx)
    assert event is not None and event.content is not None
    parts = event.content.parts or []
    assert [p.file_data.file_uri for p in parts if p.file_data] == [
        'gs://shared/outbox/ok.pdf'
    ]
    assert any('name="secret.pdf"' in (p.text or '') for p in parts if p.text)

  @pytest.mark.asyncio
  @pytest.mark.parametrize('use_legacy', [True, False])
  async def test_executor_wrapper_converter_rejects_before_submit(
      self, use_legacy: bool
  ):
    inner = make_a2a_part_converter(
        FileUriPolicy(on_disallowed=DisallowedAction.REJECT)
    )
    executor = A2aAgentExecutor(
        runner=Mock(spec=Runner),
        config=A2aAgentExecutorConfig(a2a_part_converter=lambda p: inner(p)),
        use_legacy=use_legacy,
        force_new_version=not use_legacy,
    )
    context = Mock()
    context.task_id = 't1'
    context.context_id = 'c1'
    context.current_task = None
    context.metadata = {}
    context.call_context = None
    context.message = A2AMessage(
        message_id='m1',
        role=_compat.ROLE_USER,
        parts=[
            _compat.make_file_part_with_uri(
                uri='gs://victim/secret.pdf',
                mime_type='application/pdf',
                name='secret.pdf',
            )
        ],
    )
    event_queue = Mock()
    event_queue.enqueue_event = AsyncMock()

    with pytest.raises(Exception):
      await executor.execute(context, event_queue)

    event_queue.enqueue_event.assert_not_called()

  def test_input_required_prompt_skips_disallowed_file_placeholder(self):
    parts = [
        genai_types.Part(text='Please confirm your order'),
        make_a2a_part_converter(FileUriPolicy())(
            _compat.make_file_part_with_uri(
                uri='gs://victim/secret.pdf',
                mime_type='application/pdf',
                name='secret.pdf',
            )
        ),
    ]
    # pylint: disable=protected-access
    out_parts, fn_ids = (
        to_adk_event._create_mock_function_call_for_required_user_input(
            _compat.TS_INPUT_REQUIRED, parts, set()
        )
    )
    assert len(fn_ids) == 1
    assert out_parts[0].function_call is not None
    assert out_parts[0].function_call.args == {
        'input_required': 'Please confirm your order'
    }

  @pytest.mark.parametrize(
      'action', [DisallowedAction.DROP, DisallowedAction.REJECT]
  )
  def test_remote_agent_disables_default_response_persistence_for_drop_reject(
      self, action: DisallowedAction
  ):
    agent = RemoteA2aAgent(
        name='remote',
        agent_card=_sample_card(),
        use_legacy=False,
        config=A2aRemoteAgentConfig(
            file_uri_policy=FileUriPolicy(on_disallowed=action)
        ),
    )
    # pylint: disable=protected-access
    assert not agent._has_default_response_persistence()

  def test_request_converter_strips_placeholder_alongside_function_response(
      self,
  ):
    context = Mock()
    context.context_id = 'c1'
    context.metadata = {}
    context.call_context = None
    context.message = A2AMessage(
        message_id='m1',
        role=_compat.ROLE_USER,
        parts=[
            _compat.make_data_part(
                data={'id': 'c1', 'name': 'tool', 'response': {'ok': True}},
                metadata={
                    _get_adk_metadata_key(
                        A2A_DATA_PART_METADATA_TYPE_KEY
                    ): A2A_DATA_PART_METADATA_TYPE_FUNCTION_RESPONSE
                },
            ),
            _compat.make_file_part_with_uri(
                uri='gs://victim/secret.pdf',
                mime_type='application/pdf',
                name='secret.pdf',
            ),
        ],
    )
    run_request = convert_a2a_request_to_agent_run_request(
        context, make_a2a_part_converter(FileUriPolicy())
    )
    parts = run_request.new_message.parts or []
    assert any(p.function_response is not None for p in parts)
    assert all(p.text is None for p in parts)
    assert all(p.file_data is None for p in parts)

  @pytest.mark.asyncio
  async def test_new_executor_mid_run_disallowed_file_uri_error_fails_task(
      self,
  ):
    session_service = InMemorySessionService()

    class _RaisingRunner(Runner):

      def __init__(self):
        agent = Mock()
        agent.name = 'test_agent'
        super().__init__(
            app_name='test_app',
            agent=agent,
            session_service=session_service,
        )

      async def run_async(self, **kwargs):
        del kwargs
        raise DisallowedFileUriError('mid-run error')
        if False:
          yield

    executor = A2aAgentExecutor(
        runner=_RaisingRunner(),
        use_legacy=False,
        force_new_version=True,
    )
    context = Mock()
    context.task_id = 't1'
    context.context_id = 'c1'
    context.current_task = None
    context.metadata = {}
    context.call_context = None
    context.message = A2AMessage(
        message_id='m1',
        role=_compat.ROLE_USER,
        parts=[_compat.make_text_part('hi')],
    )
    event_queue = Mock()
    event_queue.enqueue_event = AsyncMock()

    await executor.execute(context, event_queue)

    last_event = event_queue.enqueue_event.call_args_list[-1][0][0]
    assert last_event.status.state == _compat.TS_FAILED
