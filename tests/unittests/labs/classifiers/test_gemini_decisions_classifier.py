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


"""Tests for GeminiDecisionsClassifier."""

from __future__ import annotations

import asyncio
import datetime
import json
import ssl
from typing import Any

from google.adk.labs.classifiers import _gemini_decisions_classifier
from google.adk.labs.classifiers import Binary
from google.adk.labs.classifiers import BinaryAnswer
from google.adk.labs.classifiers import Choice
from google.adk.labs.classifiers import ChoiceAnswer
from google.adk.labs.classifiers import GeminiDecisionsClassifier
from google.adk.labs.classifiers import RefusalAnswer
from google.adk.labs.classifiers import Score
from google.adk.labs.classifiers import ScoreAnswer
from google.adk.utils import _gcp_metadata
from google.adk.utils import _mtls_utils
from google.adk.utils._client_labels_utils import classifier_client_label
from google.auth import credentials as auth_credentials
from google.genai import types
import httpx
import pydantic
import pytest

_ROUTE = Choice(
    instructions='Which team should handle this?',
    criteria={'billing': 'Invoices and refunds', 'technical': None},
)
_URGENT = Binary(instructions='Is this urgent?', criteria='Time-sensitive')
_FRUSTRATION = Score(
    instructions='How frustrated is the customer?',
    criteria=['Calm', 'Frustrated', 'Very angry'],
)
_CHOICE_ANSWER = {
    'type': 'choice',
    'choice': 'billing',
    'probabilities': {'billing': 0.9, 'technical': 0.1},
    'confidence': 0.9,
}
_NOUL_ANSWER = {'type': 'noul', 'noul': 0.95, 'confidence': 0.95}
_GEMINI_URL = 'https://generativelanguage.googleapis.com/v1beta/decisions'


class _Server:
  """Records requests and replies with queued responses."""

  def __init__(self, *responses: httpx.Response):
    self.responses = list(responses)
    self.requests: list[httpx.Request] = []

  def __call__(self, request: httpx.Request) -> httpx.Response:
    self.requests.append(request)
    return self.responses.pop(0)

  def body(self, index: int = 0) -> dict[str, Any]:
    return json.loads(self.requests[index].content)


def _ok(body: dict[str, Any]) -> httpx.Response:
  return httpx.Response(200, json=body)


def _bad_request(code: str) -> httpx.Response:
  return httpx.Response(
      400, json={'error': {'code': code, 'message': 'Request blocked.'}}
  )


def _classifier(server: _Server, **kwargs: Any) -> GeminiDecisionsClassifier:
  return GeminiDecisionsClassifier(
      api_key='test-key',
      http_client=httpx.AsyncClient(transport=httpx.MockTransport(server)),
      **kwargs,
  )


async def test_sends_every_question_type_in_one_request():
  server = _Server(
      _ok({
          'answers': {
              'route': _CHOICE_ANSWER,
              'urgent': _NOUL_ANSWER,
              'frustration': {
                  'type': 'score',
                  'score': 1.05,
                  'legend': {'0': 'Calm', '1': 'Frustrated', '2': 'Very angry'},
                  'probabilities': {'0': 0.0, '1': 0.95, '2': 0.05},
                  'confidence': 0.95,
              },
          },
          'usage': {'total_input_tokens': 100, 'total_output_tokens': 0},
      })
  )

  response = await _classifier(server).classify(
      input='I was charged twice!',
      questions={
          'route': _ROUTE,
          'urgent': _URGENT,
          'frustration': _FRUSTRATION,
      },
  )

  assert len(server.requests) == 1
  request = server.requests[0]
  assert str(request.url) == _GEMINI_URL
  assert request.headers['x-goog-api-key'] == 'test-key'
  assert classifier_client_label('gemini') in request.headers[
      'x-goog-api-client'
  ].split(' ')
  body = server.body()
  assert body['model'] == 'gemini-decision-2'
  assert body['input'] == 'I was charged twice!'
  assert body['questions'] == {
      'route': {
          'type': 'choice',
          'instructions': 'Which team should handle this?',
          'criteria': {'billing': 'Invoices and refunds', 'technical': ''},
      },
      'urgent': {
          'type': 'noul',
          'instructions': 'Is this urgent?',
          'criteria': {'true_description': 'Time-sensitive'},
      },
      'frustration': {
          'type': 'score',
          'instructions': 'How frustrated is the customer?',
          'criteria': ['Calm', 'Frustrated', 'Very angry'],
      },
  }
  assert response.answers == {
      'route': ChoiceAnswer(
          choice='billing',
          probabilities={'billing': 0.9, 'technical': 0.1},
          confidence=0.9,
      ),
      'urgent': BinaryAnswer(probability=0.95, confidence=0.95),
      'frustration': ScoreAnswer(
          score=1.05,
          probabilities={0: 0.0, 1: 0.95, 2: 0.05},
          confidence=0.95,
      ),
  }


async def test_sends_json_input_and_criteria_as_json_text():
  server = _Server(_ok({'answers': {'urgent': _NOUL_ANSWER}}))

  await _classifier(server).classify(
      input={'message': 'Héllo', 'priority': 2},
      questions={
          'urgent': Binary(
              instructions={'ask': 'Is this urgent?'}, criteria=['p0', 'p1']
          )
      },
  )

  body = server.body()
  assert body['input'] == '{"message": "Héllo", "priority": 2}'
  assert body['questions']['urgent'] == {
      'type': 'noul',
      'instructions': '{"ask": "Is this urgent?"}',
      'criteria': {'true_description': '["p0", "p1"]'},
  }


async def test_sends_multimodal_content_as_typed_parts():
  server = _Server(_ok({'answers': {'urgent': _NOUL_ANSWER}}))

  await _classifier(server).classify(
      input=types.Content(
          role='user',
          parts=[
              types.Part.from_text(text='What is in this photo?'),
              types.Part.from_bytes(data=b'png-bytes', mime_type='image/png'),
              types.Part.from_uri(
                  file_uri='https://example.com/clip.mp4',
                  mime_type='video/mp4',
              ),
              types.Part.from_bytes(data=b'%PDF', mime_type='application/pdf'),
          ],
      ),
      questions={'urgent': Binary(instructions='Is this urgent?')},
  )

  assert server.body()['input'] == [
      {'type': 'text', 'text': 'What is in this photo?'},
      {'type': 'image', 'data': 'cG5nLWJ5dGVz', 'mime_type': 'image/png'},
      {
          'type': 'video',
          'uri': 'https://example.com/clip.mp4',
          'mime_type': 'video/mp4',
      },
      {'type': 'document', 'data': 'JVBERg==', 'mime_type': 'application/pdf'},
  ]


async def test_skips_thought_parts():
  server = _Server(_ok({'answers': {'urgent': _NOUL_ANSWER}}))

  await _classifier(server).classify(
      input=types.Content(
          role='model',
          parts=[
              types.Part(text='Let me think.', thought=True),
              types.Part.from_text(text='Answer'),
          ],
      ),
      questions={'urgent': _URGENT},
  )

  assert server.body()['input'] == [{'type': 'text', 'text': 'Answer'}]


async def test_lowercases_the_mime_type():
  server = _Server(_ok({'answers': {'urgent': _NOUL_ANSWER}}))

  await _classifier(server).classify(
      input=types.Content(
          role='user',
          parts=[types.Part.from_bytes(data=b'png', mime_type='IMAGE/PNG')],
      ),
      questions={'urgent': _URGENT},
  )

  assert server.body()['input'] == [
      {'type': 'image', 'mime_type': 'image/png', 'data': 'cG5n'}
  ]


async def test_rejects_a_media_part_without_a_mime_type():
  server = _Server()
  content = types.Content(
      role='user',
      parts=[types.Part(inline_data=types.Blob(data=b'x'))],
  )

  with pytest.raises(ValueError, match='MIME type'):
    await _classifier(server).classify(
        input=content, questions={'urgent': _URGENT}
    )

  assert not server.requests


@pytest.mark.parametrize(
    'reply',
    [
        _ok({'prompt_feedback': {'block_reason': 'safety'}}),
        _ok({'answers': None, 'prompt_feedback': {'block_reason': 'other'}}),
        _ok({'promptFeedback': {'blockReason': 'SAFETY'}}),
        _bad_request('safety'),
        _bad_request('content_blocked'),
        _bad_request('jailbreak'),
        _bad_request('model_armor'),
    ],
)
async def test_blocked_input_refuses_every_question(reply):
  server = _Server(reply)

  response = await _classifier(server).classify(
      input='bad input', questions={'route': _ROUTE, 'urgent': _URGENT}
  )

  assert response.answers == {
      'route': RefusalAnswer(),
      'urgent': RefusalAnswer(),
  }


@pytest.mark.parametrize(
    'reply',
    [_bad_request('invalid_argument'), httpx.Response(500, text='boom')],
)
async def test_raises_other_errors(reply):
  server = _Server(reply)

  with pytest.raises(RuntimeError, match=str(reply.status_code)):
    await _classifier(server).classify(input='x', questions={'urgent': _URGENT})


async def test_reads_api_key_from_the_environment(monkeypatch):
  monkeypatch.delenv('GOOGLE_API_KEY', raising=False)
  monkeypatch.setenv('GEMINI_API_KEY', 'env-key')
  server = _Server(_ok({'answers': {'urgent': _NOUL_ANSWER}}))
  classifier = GeminiDecisionsClassifier(
      http_client=httpx.AsyncClient(transport=httpx.MockTransport(server))
  )

  await classifier.classify(input='x', questions={'urgent': _URGENT})

  assert server.requests[0].headers['x-goog-api-key'] == 'env-key'


async def test_requires_an_api_key(monkeypatch):
  monkeypatch.delenv('GOOGLE_API_KEY', raising=False)
  monkeypatch.delenv('GEMINI_API_KEY', raising=False)

  def fail(*args, **kwargs):
    raise AssertionError('built a client without an API key')

  monkeypatch.setattr(
      _gemini_decisions_classifier, 'client_cert_httpx_kwargs', fail
  )

  with pytest.raises(ValueError, match='GOOGLE_API_KEY'):
    await GeminiDecisionsClassifier().classify(
        input='x', questions={'urgent': _URGENT}
    )


async def test_uses_the_base_url_of_the_http_client():
  server = _Server(_ok({'answers': {'urgent': _NOUL_ANSWER}}))
  classifier = GeminiDecisionsClassifier(
      api_key='k',
      http_client=httpx.AsyncClient(
          base_url='https://proxy.example/gemini',
          transport=httpx.MockTransport(server),
      ),
  )

  await classifier.classify(input='x', questions={'urgent': _URGENT})

  assert (
      str(server.requests[0].url)
      == 'https://proxy.example/gemini/v1beta/decisions'
  )


async def test_base_url_overrides_the_http_client():
  server = _Server(_ok({'answers': {'urgent': _NOUL_ANSWER}}))
  classifier = GeminiDecisionsClassifier(
      api_key='k',
      base_url='https://other.example/',
      http_client=httpx.AsyncClient(
          base_url='https://proxy.example/gemini',
          transport=httpx.MockTransport(server),
      ),
  )

  await classifier.classify(input='x', questions={'urgent': _URGENT})

  assert str(server.requests[0].url) == 'https://other.example/v1beta/decisions'


@pytest.mark.parametrize(
    ('timeout', 'expected'),
    [(None, 12.0), (3.0, 3.0)],
)
async def test_timeout_defaults_to_the_http_client(timeout, expected):
  server = _Server(_ok({'answers': {'urgent': _NOUL_ANSWER}}))
  classifier = _classifier(server, timeout=timeout)
  classifier.http_client.timeout = httpx.Timeout(12.0)

  await classifier.classify(input='x', questions={'urgent': _URGENT})

  assert server.requests[0].extensions['timeout']['read'] == expected


async def test_default_client_presents_the_client_cert(monkeypatch):
  server = _Server(_ok({'answers': {'urgent': _NOUL_ANSWER}}))
  seen: dict[str, Any] = {}

  def fake_kwargs(verify=True, *, url=None):
    seen['url'] = url
    return {'transport': httpx.MockTransport(server)}

  monkeypatch.setattr(
      _gemini_decisions_classifier, 'client_cert_httpx_kwargs', fake_kwargs
  )

  await GeminiDecisionsClassifier(api_key='k').classify(
      input='x', questions={'urgent': _URGENT}
  )

  assert seen['url'] == 'https://generativelanguage.googleapis.com'
  assert len(server.requests) == 1


def _count_clients(monkeypatch) -> list[httpx.AsyncClient]:
  clients = []

  class CountingClient(httpx.AsyncClient):

    def __init__(self, **kwargs):
      super().__init__(**kwargs)
      clients.append(self)

  monkeypatch.setattr(
      _gemini_decisions_classifier.httpx, 'AsyncClient', CountingClient
  )
  return clients


def test_default_client_is_reused_per_event_loop(monkeypatch):
  server = _Server(
      *[_ok({'answers': {'urgent': _NOUL_ANSWER}}) for _ in range(3)]
  )
  transport = httpx.MockTransport(server)
  monkeypatch.setattr(
      _gemini_decisions_classifier,
      'client_cert_httpx_kwargs',
      lambda verify=True, *, url=None: {'transport': transport},
  )
  clients = _count_clients(monkeypatch)
  classifier = GeminiDecisionsClassifier(api_key='k')

  async def classify_twice():
    for _ in range(2):
      await classifier.classify(input='x', questions={'urgent': _URGENT})

  async def classify_once():
    await classifier.classify(input='x', questions={'urgent': _URGENT})

  asyncio.run(classify_twice())
  asyncio.run(classify_once())

  assert len(server.requests) == 3
  assert len(clients) == 2


async def test_default_client_is_rebuilt_when_the_cert_reloads(monkeypatch):
  server = _Server(
      *[_ok({'answers': {'urgent': _NOUL_ANSWER}}) for _ in range(3)]
  )
  transport = httpx.MockTransport(server)
  first = ssl.create_default_context()
  second = ssl.create_default_context()
  contexts = iter([first, first, second])
  monkeypatch.setattr(
      _gemini_decisions_classifier,
      'client_cert_httpx_kwargs',
      lambda verify=True, *, url=None: {
          'transport': transport,
          'verify': next(contexts),
      },
  )
  clients = _count_clients(monkeypatch)
  classifier = GeminiDecisionsClassifier(api_key='k')

  for _ in range(3):
    await classifier.classify(input='x', questions={'urgent': _URGENT})

  assert len(server.requests) == 3
  assert len(clients) == 2


async def test_rejects_empty_questions():
  server = _Server()

  with pytest.raises(ValueError, match='at least one question'):
    await _classifier(server).classify(input='x', questions={})

  assert not server.requests


async def test_rejects_a_question_without_instructions():
  server = _Server()

  with pytest.raises(ValueError, match='needs instructions'):
    await _classifier(server).classify(
        input='x', questions={'urgent': Binary()}
    )

  assert not server.requests


async def test_rejects_unsupported_parts_before_the_request():
  server = _Server()
  content = types.Content(
      role='user',
      parts=[types.Part.from_function_call(name='f', args={})],
  )

  with pytest.raises(ValueError, match='another kind of part'):
    await _classifier(server).classify(
        input=content, questions={'urgent': _URGENT}
    )

  assert not server.requests


_SCORE_ANSWER = {
    'type': 'score',
    'score': 1.0,
    'probabilities': {'0': 0.0, '1': 1.0, '2': 0.0},
    'confidence': 1.0,
}


@pytest.mark.parametrize(
    ('answers', 'message'),
    [
        ({}, "NoneType for 'route'"),
        ({'route': _NOUL_ANSWER}, "_NoulAnswer for 'route'"),
        ({'route': {**_CHOICE_ANSWER, 'choice': 'sales'}}, "chose 'sales'"),
        (
            {
                'route': {
                    **_CHOICE_ANSWER,
                    'probabilities': {'billing': 0.9, 'sales': 0.1},
                }
            },
            'not for its options',
        ),
        (
            {'route': {**_CHOICE_ANSWER, 'confidence': 1.1}},
            'confidence 1.1',
        ),
        ({'frustration': {**_SCORE_ANSWER, 'score': 2.5}}, 'score 2.5'),
        (
            {
                'frustration': {
                    **_SCORE_ANSWER,
                    'probabilities': {'0': 0.5, '1': 0.5},
                }
            },
            'not for its options',
        ),
    ],
)
async def test_rejects_answers_that_do_not_match_the_question(answers, message):
  server = _Server(_ok({'answers': answers}))
  name = next(iter(answers), 'route')
  question = _FRUSTRATION if name == 'frustration' else _ROUTE

  with pytest.raises(ValueError, match=message):
    await _classifier(server).classify(input='x', questions={name: question})


async def test_clamps_rounding_errors():
  server = _Server(
      _ok({
          'answers': {
              'urgent': {'type': 'noul', 'noul': 1.0000004, 'confidence': 1.0},
              'frustration': {
                  **_SCORE_ANSWER,
                  'score': -0.0000002,
                  'probabilities': {'0': 1.0000003, '1': -0.0000001, '2': 0.0},
              },
          }
      })
  )

  response = await _classifier(server).classify(
      input='x', questions={'urgent': _URGENT, 'frustration': _FRUSTRATION}
  )

  assert response.answers == {
      'urgent': BinaryAnswer(probability=1.0, confidence=1.0),
      'frustration': ScoreAnswer(
          score=0.0, probabilities={0: 1.0, 1: 0.0, 2: 0.0}, confidence=1.0
      ),
  }


@pytest.mark.parametrize(
    ('noul', 'confidence'),
    [
        (0.0, 1.0),
        (0.004, 0.996),
        (0.997, 0.997),
        (1.0, 1.0),
    ],
)
async def test_accepts_full_range_noul_probabilities(noul, confidence):
  """Decision 2 noul probabilities across the full [0, 1] range are kept."""
  server = _Server(
      _ok({
          'answers': {
              'urgent': {
                  'type': 'noul',
                  'noul': noul,
                  'confidence': confidence,
              },
          },
      })
  )

  response = await _classifier(server).classify(
      input='x', questions={'urgent': _URGENT}
  )

  assert response.answers == {
      'urgent': BinaryAnswer(probability=noul, confidence=confidence),
  }


@pytest.mark.parametrize(
    ('score', 'probabilities', 'confidence'),
    [
        (1.12, {'0': 0.03, '1': 0.82, '2': 0.15}, 0.73),
        (1.0, {'0': 0.5, '1': 0.0, '2': 0.5}, 0.0),
    ],
)
async def test_accepts_spread_aware_score_confidence(
    score, probabilities, confidence
):
  """Decision 2 score confidence is preserved even when not max(probs)."""
  server = _Server(
      _ok({
          'answers': {
              'frustration': {
                  'type': 'score',
                  'score': score,
                  'legend': {'0': 'Calm', '1': 'Frustrated', '2': 'Very angry'},
                  'probabilities': probabilities,
                  'confidence': confidence,
              },
          },
          'service_tier': 'standard',
      })
  )

  response = await _classifier(server).classify(
      input='x', questions={'frustration': _FRUSTRATION}
  )

  assert response.answers == {
      'frustration': ScoreAnswer(
          score=score,
          probabilities={int(k): v for k, v in probabilities.items()},
          confidence=confidence,
      ),
  }


class _FakeCredentials(auth_credentials.Credentials):
  """Credentials that hand out a fixed token and count their refreshes."""

  def __init__(self, *, quota_project_id: str | None = None):
    super().__init__()
    self._quota_project_id = quota_project_id
    self.refreshes = 0

  def refresh(self, request: Any) -> None:
    del request
    self.refreshes += 1
    self.token = f'token-{self.refreshes}'
    self.expiry = None


_VERTEX_URL = (
    'https://aiplatform.googleapis.com/v1beta1/projects/my-project'
    '/locations/global/decisions'
)


def _vertex_classifier(
    server: _Server, **kwargs: Any
) -> GeminiDecisionsClassifier:
  kwargs.setdefault('project', 'my-project')
  kwargs.setdefault('credentials', _FakeCredentials())
  return GeminiDecisionsClassifier(
      vertexai=True,
      http_client=httpx.AsyncClient(transport=httpx.MockTransport(server)),
      **kwargs,
  )


async def test_vertexai_calls_the_global_location_with_a_bearer_token():
  """Vertex AI requests go to the project's global location with OAuth."""
  server = _Server(_ok({'answers': {'urgent': _NOUL_ANSWER}}))
  classifier = _vertex_classifier(
      server,
      credentials=_FakeCredentials(quota_project_id='quota-project'),
  )

  response = await classifier.classify(input='x', questions={'urgent': _URGENT})

  request = server.requests[0]
  assert str(request.url) == _VERTEX_URL
  assert request.headers['authorization'] == 'Bearer token-1'
  assert request.headers['x-goog-user-project'] == 'quota-project'
  assert 'x-goog-api-key' not in request.headers
  assert server.body()['model'] == 'gemini-decision-2'
  assert response.answers == {
      'urgent': BinaryAnswer(probability=0.95, confidence=0.95)
  }


@pytest.mark.parametrize('model', ['custom-model', 'gemini-decision-1'])
async def test_vertexai_allows_explicit_model_override(model: str):
  """Explicit model overrides the Vertex AI default."""
  server = _Server(_ok({'answers': {'urgent': _NOUL_ANSWER}}))
  classifier = _vertex_classifier(server, model=model)

  await classifier.classify(input='x', questions={'urgent': _URGENT})

  assert server.body()['model'] == model


@pytest.mark.parametrize(
    ('location', 'url'),
    [
        (
            'us',
            (
                'https://aiplatform.us.rep.googleapis.com/v1beta1/projects'
                '/my-project/locations/us/decisions'
            ),
        ),
        (
            'eu',
            (
                'https://aiplatform.eu.rep.googleapis.com/v1beta1/projects'
                '/my-project/locations/eu/decisions'
            ),
        ),
        (
            'europe-west1',
            (
                'https://europe-west1-aiplatform.googleapis.com/v1beta1/projects'
                '/my-project/locations/europe-west1/decisions'
            ),
        ),
    ],
)
async def test_vertexai_location_picks_the_host(location, url):
  """Multi-regions use their rep host; regions use {location}-aiplatform."""
  server = _Server(_ok({'answers': {'urgent': _NOUL_ANSWER}}))

  await _vertex_classifier(server, location=location).classify(
      input='x', questions={'urgent': _URGENT}
  )

  assert str(server.requests[0].url) == url


async def test_vertexai_ignores_google_cloud_location(monkeypatch):
  """GOOGLE_CLOUD_LOCATION does not move the classifier off global."""
  monkeypatch.setenv('GOOGLE_CLOUD_LOCATION', 'us-central1')
  server = _Server(_ok({'answers': {'urgent': _NOUL_ANSWER}}))

  await _vertex_classifier(server).classify(
      input='x', questions={'urgent': _URGENT}
  )

  assert str(server.requests[0].url) == _VERTEX_URL


@pytest.mark.parametrize(
    ('api_version', 'vertexai', 'url'),
    [
        ('v1alpha', False, _GEMINI_URL.replace('/v1beta/', '/v1alpha/')),
        ('v1', True, _VERTEX_URL.replace('/v1beta1/', '/v1/')),
    ],
)
async def test_api_version_overrides_the_default(api_version, vertexai, url):
  """api_version replaces the default version of either API."""
  server = _Server(_ok({'answers': {'urgent': _NOUL_ANSWER}}))
  if vertexai:
    classifier = _vertex_classifier(server, api_version=api_version)
  else:
    classifier = _classifier(server, api_version=api_version)

  await classifier.classify(input='x', questions={'urgent': _URGENT})

  assert str(server.requests[0].url) == url


async def test_vertexai_is_read_from_the_environment(monkeypatch):
  """Without an API key, GOOGLE_GENAI_USE_ENTERPRISE selects Vertex AI."""
  monkeypatch.setenv('GOOGLE_GENAI_USE_ENTERPRISE', 'true')
  monkeypatch.delenv('GOOGLE_API_KEY', raising=False)
  monkeypatch.delenv('GEMINI_API_KEY', raising=False)
  monkeypatch.setenv('GOOGLE_CLOUD_PROJECT', 'my-project')
  server = _Server(_ok({'answers': {'urgent': _NOUL_ANSWER}}))
  classifier = GeminiDecisionsClassifier(
      credentials=_FakeCredentials(),
      http_client=httpx.AsyncClient(transport=httpx.MockTransport(server)),
  )

  await classifier.classify(input='x', questions={'urgent': _URGENT})

  assert str(server.requests[0].url) == _VERTEX_URL
  assert 'x-goog-api-key' not in server.requests[0].headers


@pytest.mark.parametrize('key_env', ['GOOGLE_API_KEY', 'GEMINI_API_KEY'])
@pytest.mark.parametrize(
    'vertex_env', ['GOOGLE_GENAI_USE_ENTERPRISE', 'GOOGLE_GENAI_USE_VERTEXAI']
)
async def test_api_key_env_keeps_the_gemini_api(
    monkeypatch, key_env, vertex_env
):
  """A setup with an API key env var still calls the Gemini API."""
  monkeypatch.delenv('GOOGLE_API_KEY', raising=False)
  monkeypatch.delenv('GEMINI_API_KEY', raising=False)
  monkeypatch.delenv('GOOGLE_GENAI_USE_ENTERPRISE', raising=False)
  monkeypatch.setenv(key_env, 'env-key')
  monkeypatch.setenv(vertex_env, 'true')
  server = _Server(_ok({'answers': {'urgent': _NOUL_ANSWER}}))
  classifier = GeminiDecisionsClassifier(
      http_client=httpx.AsyncClient(transport=httpx.MockTransport(server))
  )

  await classifier.classify(input='x', questions={'urgent': _URGENT})

  assert str(server.requests[0].url) == _GEMINI_URL
  assert server.requests[0].headers['x-goog-api-key'] == 'env-key'


async def test_explicit_api_key_keeps_the_gemini_api(monkeypatch):
  """An explicit api_key ignores a Vertex AI environment."""
  monkeypatch.setenv('GOOGLE_GENAI_USE_ENTERPRISE', 'true')
  server = _Server(_ok({'answers': {'urgent': _NOUL_ANSWER}}))

  await _classifier(server).classify(input='x', questions={'urgent': _URGENT})

  assert str(server.requests[0].url) == _GEMINI_URL
  assert server.requests[0].headers['x-goog-api-key'] == 'test-key'


async def test_vertexai_loads_default_credentials_once(monkeypatch):
  """ADC and its project are loaded once and reused across requests."""
  monkeypatch.delenv('GOOGLE_CLOUD_PROJECT', raising=False)
  credentials = _FakeCredentials()
  loads = []

  def load():
    loads.append(1)
    return credentials, 'my-project'

  monkeypatch.setattr(
      _gemini_decisions_classifier, '_load_default_credentials', load
  )
  server = _Server(
      *[_ok({'answers': {'urgent': _NOUL_ANSWER}}) for _ in range(2)]
  )
  classifier = GeminiDecisionsClassifier(
      vertexai=True,
      http_client=httpx.AsyncClient(transport=httpx.MockTransport(server)),
  )

  for _ in range(2):
    await classifier.classify(input='x', questions={'urgent': _URGENT})

  assert len(loads) == 1
  assert credentials.refreshes == 1
  assert [str(r.url) for r in server.requests] == [_VERTEX_URL] * 2


async def test_vertexai_refreshes_expired_credentials():
  """Expired credentials are refreshed before the request."""
  credentials = _FakeCredentials()
  credentials.token = 'stale'
  credentials.expiry = datetime.datetime(2000, 1, 1)
  server = _Server(_ok({'answers': {'urgent': _NOUL_ANSWER}}))

  await _vertex_classifier(server, credentials=credentials).classify(
      input='x', questions={'urgent': _URGENT}
  )

  assert credentials.refreshes == 1
  assert server.requests[0].headers['authorization'] == 'Bearer token-1'


async def test_vertexai_concurrent_requests_refresh_once():
  """Concurrent first requests share one credential refresh."""
  credentials = _FakeCredentials()
  server = _Server(
      *[_ok({'answers': {'urgent': _NOUL_ANSWER}}) for _ in range(3)]
  )
  classifier = _vertex_classifier(server, credentials=credentials)

  await asyncio.gather(*[
      classifier.classify(input='x', questions={'urgent': _URGENT})
      for _ in range(3)
  ])

  assert credentials.refreshes == 1
  assert len(server.requests) == 3


async def test_vertexai_falls_back_to_the_metadata_project(monkeypatch):
  """Without any other project, the metadata server's project is used."""
  monkeypatch.delenv('GOOGLE_CLOUD_PROJECT', raising=False)
  monkeypatch.setattr(
      _gcp_metadata, 'get_project_id_from_metadata', lambda: 'my-project'
  )
  server = _Server(_ok({'answers': {'urgent': _NOUL_ANSWER}}))

  await _vertex_classifier(server, project=None).classify(
      input='x', questions={'urgent': _URGENT}
  )

  assert str(server.requests[0].url) == _VERTEX_URL


async def test_vertexai_requires_a_project(monkeypatch):
  """Vertex AI without a resolvable project fails before any request."""
  monkeypatch.delenv('GOOGLE_CLOUD_PROJECT', raising=False)
  monkeypatch.setattr(
      _gcp_metadata, 'get_project_id_from_metadata', lambda: None
  )
  server = _Server()

  with pytest.raises(ValueError, match='GOOGLE_CLOUD_PROJECT'):
    await _vertex_classifier(server, project=None).classify(
        input='x', questions={'urgent': _URGENT}
    )

  assert not server.requests


async def test_vertexai_uses_the_mtls_host_with_a_client_cert(monkeypatch):
  """With a client cert, Vertex AI requests go to the mTLS host."""
  server = _Server(_ok({'answers': {'urgent': _NOUL_ANSWER}}))
  monkeypatch.setattr(
      _mtls_utils,
      '_client_cert_ssl_context',
      lambda verify=True: ssl.create_default_context(),
  )

  class MockedClient(httpx.AsyncClient):

    def __init__(self, **kwargs):
      super().__init__(transport=httpx.MockTransport(server), **kwargs)

  monkeypatch.setattr(
      _gemini_decisions_classifier.httpx, 'AsyncClient', MockedClient
  )

  await GeminiDecisionsClassifier(
      vertexai=True, project='my-project', credentials=_FakeCredentials()
  ).classify(input='x', questions={'urgent': _URGENT})

  assert str(server.requests[0].url) == _VERTEX_URL.replace(
      'aiplatform.googleapis.com', 'aiplatform.mtls.googleapis.com'
  )


def test_rejects_an_api_key_on_vertexai():
  """api_key and vertexai=True are mutually exclusive."""
  with pytest.raises(
      pydantic.ValidationError,
      match='Pass api_key for the Gemini Developer API or vertexai=True',
  ):
    GeminiDecisionsClassifier(vertexai=True, api_key='k')


@pytest.mark.parametrize(
    'option',
    [
        {'project': 'my-project'},
        {'location': 'global'},
        {'credentials': _FakeCredentials()},
    ],
)
def test_rejects_vertexai_options_on_the_gemini_api(option):
  """Vertex AI options with vertexai=False fail at construction."""
  with pytest.raises(
      pydantic.ValidationError,
      match='Set vertexai=True to use Vertex AI, or remove them',
  ):
    GeminiDecisionsClassifier(vertexai=False, **option)


async def test_rejects_vertexai_options_when_the_env_picks_gemini_api():
  """Vertex AI options without Vertex AI enabled fail before any request."""
  server = _Server()
  classifier = GeminiDecisionsClassifier(
      project='my-project',
      http_client=httpx.AsyncClient(transport=httpx.MockTransport(server)),
  )

  with pytest.raises(
      ValueError, match='Set vertexai=True to use Vertex AI, or remove them'
  ):
    await classifier.classify(input='x', questions={'urgent': _URGENT})

  assert not server.requests


@pytest.mark.parametrize(
    ('option', 'match'),
    [
        ({'location': 'attacker.example#'}, 'location can only contain'),
        ({'location': 'us/central1'}, 'location can only contain'),
        ({'location': ''}, 'location can only contain'),
        ({'api_version': '/v1'}, 'api_version can only contain'),
        ({'api_version': 'v1?x=1'}, 'api_version can only contain'),
        ({'project': 'my/project'}, 'not a Google Cloud project ID'),
        ({'project': 'me@example.com'}, 'not a Google Cloud project ID'),
        ({'project': '..'}, 'not a Google Cloud project ID'),
        ({'project': 'my project'}, 'not a Google Cloud project ID'),
    ],
)
def test_rejects_values_that_change_the_url(option, match):
  """location, api_version and project cannot reshape the request URL."""
  with pytest.raises(pydantic.ValidationError, match=match):
    GeminiDecisionsClassifier(
        vertexai=True, credentials=_FakeCredentials(), **option
    )


async def test_accepts_a_domain_scoped_project():
  """A domain-scoped project ID goes into the request path."""
  server = _Server(_ok({'answers': {'urgent': _NOUL_ANSWER}}))

  await _vertex_classifier(server, project='example.com:my-project').classify(
      input='x', questions={'urgent': _URGENT}
  )

  assert str(server.requests[0].url) == _VERTEX_URL.replace(
      'my-project', 'example.com:my-project'
  )


async def test_rejects_an_invalid_project_from_the_environment(monkeypatch):
  """A project from GOOGLE_CLOUD_PROJECT is checked before any request."""
  monkeypatch.setenv('GOOGLE_CLOUD_PROJECT', 'my/project')
  server = _Server()

  with pytest.raises(ValueError, match='not a Google Cloud project ID'):
    await _vertex_classifier(server, project=None).classify(
        input='x', questions={'urgent': _URGENT}
    )

  assert not server.requests


@pytest.mark.parametrize(
    ('base_url', 'client_base_url'),
    [
        ('https://proxy.example', None),
        (None, 'https://proxy.example/vertex'),
        ('http://aiplatform.googleapis.com', None),
    ],
)
async def test_default_credentials_only_go_to_google_api_hosts(
    monkeypatch, base_url, client_base_url
):
  """ADC is neither loaded nor sent for a non-https-googleapis base URL."""

  def load():
    raise AssertionError('loaded default credentials')

  monkeypatch.setattr(
      _gemini_decisions_classifier, '_load_default_credentials', load
  )
  server = _Server()
  client_kwargs = (
      {} if client_base_url is None else {'base_url': client_base_url}
  )
  classifier = GeminiDecisionsClassifier(
      vertexai=True,
      project='my-project',
      base_url=base_url,
      http_client=httpx.AsyncClient(
          transport=httpx.MockTransport(server), **client_kwargs
      ),
  )

  with pytest.raises(ValueError, match='Pass credentials to call another host'):
    await classifier.classify(input='x', questions={'urgent': _URGENT})

  assert not server.requests


async def test_explicit_credentials_can_call_another_host():
  """Explicit credentials are sent to a custom base_url, such as a proxy."""
  server = _Server(_ok({'answers': {'urgent': _NOUL_ANSWER}}))

  await _vertex_classifier(server, base_url='https://proxy.example').classify(
      input='x', questions={'urgent': _URGENT}
  )

  request = server.requests[0]
  assert str(request.url) == (
      'https://proxy.example/v1beta1/projects/my-project/locations/global'
      '/decisions'
  )
  assert request.headers['authorization'] == 'Bearer token-1'


async def test_rejects_credentials_without_a_token():
  """Credentials that refresh to an empty token fail before the request."""

  class _EmptyTokenCredentials(_FakeCredentials):

    def refresh(self, request: Any) -> None:
      del request
      self.token = ''

  server = _Server()

  with pytest.raises(RuntimeError, match='no access token'):
    await _vertex_classifier(
        server, credentials=_EmptyTokenCredentials()
    ).classify(input='x', questions={'urgent': _URGENT})

  assert not server.requests


@pytest.mark.parametrize(
    ('base_url', 'has_runtime_tag'),
    [(None, True), ('https://proxy.example', False)],
)
async def test_runtime_tag_only_goes_to_google_api_hosts(
    monkeypatch, base_url, has_runtime_tag
):
  """The hosting runtime tag is left out for non-Google hosts."""
  monkeypatch.setenv('K_SERVICE', 'my-service')
  server = _Server(_ok({'answers': {'urgent': _NOUL_ANSWER}}))

  await _classifier(server, base_url=base_url).classify(
      input='x', questions={'urgent': _URGENT}
  )

  api_client = server.requests[0].headers['x-goog-api-client']
  assert ('cloud_run' in api_client) == has_runtime_tag


async def test_does_not_follow_redirects():
  """A redirect fails the call instead of forwarding the API key."""
  server = _Server(
      httpx.Response(307, headers={'location': 'https://other.example/x'})
  )
  classifier = GeminiDecisionsClassifier(
      api_key='test-key',
      http_client=httpx.AsyncClient(
          transport=httpx.MockTransport(server), follow_redirects=True
      ),
  )

  with pytest.raises(RuntimeError, match='307'):
    await classifier.classify(input='x', questions={'urgent': _URGENT})

  assert len(server.requests) == 1
