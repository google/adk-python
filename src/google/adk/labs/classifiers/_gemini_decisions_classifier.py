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


"""A classifier backed by the Gemini Decisions API."""

from __future__ import annotations

import asyncio
import base64
from collections.abc import Collection
from collections.abc import Mapping
import json
import os
import re
from typing import Annotated
from typing import Any
from typing import ClassVar
from typing import Literal
from typing import TypeVar

from google.auth import credentials as auth_credentials
from google.genai import types
import httpx
import pydantic
from pydantic import Field
from typing_extensions import override

from ...utils import _gcp_metadata
from ...utils._event_loop_cache import PerLoopCachedProperty
from ...utils._google_client_headers import get_tracking_headers
from ...utils._mtls_utils import client_cert_httpx_kwargs
from ...utils._mtls_utils import is_googleapis_url
from ...utils.env_utils import is_enterprise_mode_enabled
from ._base_classifier import BaseClassifier
from ._types import Answer
from ._types import Binary
from ._types import BinaryAnswer
from ._types import Choice
from ._types import ChoiceAnswer
from ._types import ClassifierInput
from ._types import ClassifierResponse
from ._types import JSONContent
from ._types import Question
from ._types import RefusalAnswer
from ._types import ScoreAnswer

_DEFAULT_BASE_URL = 'https://generativelanguage.googleapis.com'
_GEMINI_DEFAULT_MODEL = 'gemini-decision-1'
_VERTEX_DEFAULT_MODEL = 'gemini-decision-exp'
_API_KEY_ENVS = ('GOOGLE_API_KEY', 'GEMINI_API_KEY')
_GEMINI_API_VERSION = 'v1beta'
_VERTEX_API_VERSION = 'v1beta1'
_PROJECT_ENV = 'GOOGLE_CLOUD_PROJECT'
# Vertex AI serves the Decisions API from the global location only for now.
# GOOGLE_CLOUD_LOCATION is not read: it usually names the region other Vertex AI
# calls use, where the Decisions API is not served.
_VERTEX_DEFAULT_LOCATION = 'global'
# Multi-region locations have their own hosts rather than {location}-aiplatform.
_VERTEX_MULTI_REGIONS = frozenset({'us', 'eu'})
_VERTEX_SCOPES = ('https://www.googleapis.com/auth/cloud-platform',)
# location and api_version become part of the request host or path, so they
# are limited to the characters real values use.
_URL_SEGMENT = re.compile(r'[A-Za-z0-9_-]+')
# Project IDs, project numbers and domain-scoped IDs (example.com:my-project).
_PROJECT_ID = re.compile(r'[A-Za-z0-9._:-]+')
# A classifier usually runs in the path of a turn, so it gives up sooner than
# httpx's default would suggest.
_DEFAULT_TIMEOUT = 30.0
# The Gemini Developer API reports blocked input as an HTTP 400 with one of
# these error codes. Vertex AI reports it as `prompt_feedback` instead.
_BLOCKED_CODES = frozenset({
    'safety',
    'prohibited_content',
    'blocklist',
    'image_safety',
    'jailbreak',
    'model_armor',
    'content_blocked',
})
# Lets rounding in the API put a probability a hair outside [0, 1].
_TOLERANCE = 1e-6

_K = TypeVar('_K', str, int)


class _WireAnswer(pydantic.BaseModel):
  """Common fields of every answer the API returns."""

  model_config = pydantic.ConfigDict(extra='ignore')

  confidence: float


class _NoulAnswer(_WireAnswer):
  type: Literal['noul']
  noul: float


class _ChoiceAnswer(_WireAnswer):
  type: Literal['choice']
  choice: str
  probabilities: dict[str, float]


class _ScoreAnswer(_WireAnswer):
  type: Literal['score']
  score: float
  probabilities: dict[int, float]


class _Response(pydantic.BaseModel):
  model_config = pydantic.ConfigDict(extra='ignore')

  answers: dict[
      str,
      Annotated[
          _NoulAnswer | _ChoiceAnswer | _ScoreAnswer,
          Field(discriminator='type'),
      ],
  ] = {}
  prompt_feedback: dict[str, Any] | None = Field(
      default=None,
      validation_alias=pydantic.AliasChoices(
          'prompt_feedback', 'promptFeedback'
      ),
  )

  def is_blocked(self) -> bool:
    feedback = self.prompt_feedback or {}
    return bool(feedback.get('block_reason') or feedback.get('blockReason'))


def _render(content: JSONContent) -> str:
  if isinstance(content, str):
    return content
  return json.dumps(content, ensure_ascii=False)


def _media_block(mime_type: str | None) -> dict[str, Any]:
  if not mime_type:
    raise ValueError(
        'GeminiDecisionsClassifier needs a MIME type on every inline data and'
        ' file part.'
    )
  mime_type = mime_type.lower()
  prefix = mime_type.split('/', 1)[0]
  return {
      'type': prefix if prefix in ('image', 'audio', 'video') else 'document',
      'mime_type': mime_type,
  }


def _part_to_json(part: types.Part) -> dict[str, Any]:
  if part.text is not None:
    return {'type': 'text', 'text': part.text}
  blob = part.inline_data
  if blob is not None and blob.data is not None:
    return {
        **_media_block(blob.mime_type),
        'data': base64.b64encode(blob.data).decode('ascii'),
    }
  file = part.file_data
  if file is not None and file.file_uri is not None:
    return {**_media_block(file.mime_type), 'uri': file.file_uri}
  raise ValueError(
      'GeminiDecisionsClassifier accepts text, inline data and file parts'
      ' only; the input has another kind of part.'
  )


def _input_to_json(input: ClassifierInput) -> str | list[dict[str, Any]]:
  if not isinstance(input, types.Content):
    return _render(input)
  return [_part_to_json(part) for part in input.parts or [] if not part.thought]


def _question_to_json(name: str, question: Question) -> dict[str, Any]:
  if question.instructions is None:
    raise ValueError(
        f'GeminiDecisionsClassifier needs instructions for question {name!r}.'
    )
  body: dict[str, Any] = {'instructions': _render(question.instructions)}
  if isinstance(question, Choice):
    body['type'] = 'choice'
    body['criteria'] = {
        label: '' if description is None else _render(description)
        for label, description in question.criteria.items()
    }
  elif isinstance(question, Binary):
    body['type'] = 'noul'
    if question.criteria is not None:
      body['criteria'] = {'true_description': _render(question.criteria)}
  else:
    body['type'] = 'score'
    body['criteria'] = [_render(level) for level in question.criteria]
  return body


def _is_blocked(response: httpx.Response) -> bool:
  if response.status_code != 400:
    return False
  try:
    error = response.json().get('error')
  except (ValueError, AttributeError):
    return False
  return isinstance(error, Mapping) and error.get('code') in _BLOCKED_CODES


def _in_range(name: str, field: str, value: float, high: float) -> float:
  if not -_TOLERANCE <= value <= high + _TOLERANCE:
    raise ValueError(
        f'Gemini returned {field} {value} for {name!r}, outside [0, {high}].'
    )
  return min(max(value, 0.0), high)


def _probabilities(
    name: str, raw: Mapping[_K, float], keys: Collection[_K]
) -> dict[_K, float]:
  if set(raw) != set(keys):
    raise ValueError(
        f'Gemini returned probabilities for {sorted(raw)} in {name!r}, not for'
        f' its options {sorted(keys)}.'
    )
  return {key: _in_range(name, 'probability', raw[key], 1.0) for key in keys}


def _to_answer(name: str, question: Question, raw: Any) -> Answer:
  if isinstance(question, Binary) and isinstance(raw, _NoulAnswer):
    return BinaryAnswer(
        probability=_in_range(name, 'probability', raw.noul, 1.0),
        confidence=_in_range(name, 'confidence', raw.confidence, 1.0),
    )
  if isinstance(question, Choice) and isinstance(raw, _ChoiceAnswer):
    if raw.choice not in question.criteria:
      raise ValueError(
          f'Gemini chose {raw.choice!r} for {name!r}, which is not one of its'
          ' labels.'
      )
    return ChoiceAnswer(
        choice=raw.choice,
        probabilities=_probabilities(
            name, raw.probabilities, list(question.criteria)
        ),
        confidence=_in_range(name, 'confidence', raw.confidence, 1.0),
    )
  if isinstance(question, (Binary, Choice)) or not isinstance(
      raw, _ScoreAnswer
  ):
    raise ValueError(
        f'Gemini returned {type(raw).__name__} for {name!r}, which is a'
        f' {question.type!r} question.'
    )
  top = len(question.criteria) - 1
  return ScoreAnswer(
      score=_in_range(name, 'score', raw.score, top),
      probabilities=_probabilities(
          name, raw.probabilities, range(len(question.criteria))
      ),
      confidence=_in_range(name, 'confidence', raw.confidence, 1.0),
  )


def _vertex_base_url(location: str) -> str:
  if location == 'global':
    return 'https://aiplatform.googleapis.com'
  if location in _VERTEX_MULTI_REGIONS:
    return f'https://aiplatform.{location}.rep.googleapis.com'
  return f'https://{location}-aiplatform.googleapis.com'


def _check_project(project: str) -> str:
  if not _PROJECT_ID.fullmatch(project) or project in ('.', '..'):
    raise ValueError(f'{project!r} is not a Google Cloud project ID.')
  return project


def _load_default_credentials() -> (
    tuple[auth_credentials.Credentials, str | None]
):
  # Imported here: loading Application Default Credentials is only needed on
  # Vertex AI, and google.auth.default pulls in the requests transport.
  import google.auth

  credentials, project = google.auth.default(scopes=_VERTEX_SCOPES)
  return credentials, project


def _refresh(credentials: auth_credentials.Credentials) -> None:
  from google.auth.transport import requests as auth_requests

  credentials.refresh(auth_requests.Request())


class _ClientSlot:
  """One event loop's default client and default credentials.

  Application Default Credentials are loaded per loop like the client, so a
  copy of the classifier never shares them and refreshing them never waits on
  another loop.
  """

  client: httpx.AsyncClient | None = None
  verify: Any = None
  credentials: auth_credentials.Credentials | None = None
  credentials_project: str | None = None
  auth_lock: asyncio.Lock | None = None


class GeminiDecisionsClassifier(BaseClassifier):
  """Answers typed questions with the Gemini Decisions API.

  The Decisions API scores every question about an input in one request and
  returns calibrated probabilities instead of generated text. ``Binary``
  questions are sent as ``noul`` questions, and every question needs
  ``instructions``. Input can be text, JSON, or a ``types.Content`` with text,
  image, audio, video or document parts. If Gemini blocks the input, every
  answer is a ``RefusalAnswer``.

  By default the classifier calls the Gemini Developer API with an API key. On
  Vertex AI (``vertexai=True``, or ``GOOGLE_GENAI_USE_ENTERPRISE=true`` in an
  environment without an API key) it authenticates with ``credentials`` or
  Application Default Credentials instead, and calls the ``global`` location of
  the project.

  Usage::

      from google.adk.labs.classifiers import Choice
      from google.adk.labs.classifiers import GeminiDecisionsClassifier

      classifier = GeminiDecisionsClassifier()  # reads GOOGLE_API_KEY
      response = await classifier.classify(
          input='My invoice was charged twice.',
          questions={
              'department': Choice(
                  instructions='Which team should handle this ticket?',
                  criteria={'billing': None, 'technical': None},
              ),
          },
      )
      response.answers['department'].choice  # 'billing'

  On Vertex AI::

      classifier = GeminiDecisionsClassifier(
          vertexai=True, project='my-project'
      )
  """

  # Pydantic exempts functools.cached_property by module name rather than by
  # type, so the per-loop descriptor has to be named here.
  model_config = pydantic.ConfigDict(ignored_types=(PerLoopCachedProperty,))

  _CLIENT_LABEL_KIND: ClassVar[str] = 'gemini'

  model: str = 'gemini-decision-1'
  """The Decisions model. Defaults to ``gemini-decision-1`` on the Gemini
  Developer API and ``gemini-decision-exp`` on Vertex AI."""

  vertexai: bool | None = None
  """Whether to call the Decisions API on Vertex AI instead of the Gemini
  Developer API.

  When unset, the classifier uses Vertex AI only if no API key is configured,
  through ``api_key`` or the ``GOOGLE_API_KEY`` or ``GEMINI_API_KEY``
  environment variable, and the ``GOOGLE_GENAI_USE_ENTERPRISE`` environment
  variable, or the deprecated ``GOOGLE_GENAI_USE_VERTEXAI``, is true. A setup
  with an API key keeps calling the Gemini Developer API.
  """

  api_key: str | None = Field(default=None, exclude=True, repr=False)
  """The API key. Defaults to the ``GOOGLE_API_KEY`` environment variable,
  then ``GEMINI_API_KEY``. Gemini Developer API only."""

  project: str | None = None
  """The Google Cloud project to call Vertex AI in. Defaults to the
  ``GOOGLE_CLOUD_PROJECT`` environment variable, then the project of the
  Application Default Credentials, then the project of the Google Cloud
  environment the classifier runs in. Vertex AI only."""

  location: str | None = None
  """The Vertex AI location, such as ``global``, ``us`` or ``eu``. Defaults to
  ``global``. ``GOOGLE_CLOUD_LOCATION`` is not read, because it usually names a
  region that does not serve the Decisions API. Vertex AI only."""

  credentials: auth_credentials.Credentials | None = Field(
      default=None, exclude=True, repr=False
  )
  """The credentials to call Vertex AI with. Defaults to Application Default
  Credentials with the ``cloud-platform`` scope, loaded on the first request,
  which the classifier only sends to ``https://*.googleapis.com`` hosts; pass
  credentials to call another ``base_url``. Vertex AI only."""

  api_version: str | None = None
  """The API version. Defaults to ``v1beta`` on the Gemini Developer API and
  ``v1beta1`` on Vertex AI."""

  base_url: str | None = None
  """The API base URL. Defaults to the base URL of ``http_client``, then
  ``https://generativelanguage.googleapis.com`` on the Gemini Developer API,
  or the Vertex AI host of ``location``."""

  timeout: float | None = None
  """Seconds to wait for each request. Defaults to the timeout of
  ``http_client``, or 30 seconds without one."""

  http_client: httpx.AsyncClient | None = Field(
      default=None, exclude=True, repr=False
  )
  """A client to send requests with, such as one configured with a proxy.

  When unset, the classifier reuses one client per event loop, which presents
  the default client certificate and uses the ``.mtls.googleapis.com`` host
  when one is configured. The client is rebuilt when the certificate is
  reloaded.
  """

  @pydantic.field_validator('location', 'api_version')
  @classmethod
  def _check_url_segment(
      cls, value: str | None, info: pydantic.ValidationInfo
  ) -> str | None:
    if value is not None and not _URL_SEGMENT.fullmatch(value):
      raise ValueError(
          f'{info.field_name} can only contain letters, digits, - and _,'
          f' not {value!r}.'
      )
    return value

  @pydantic.field_validator('project')
  @classmethod
  def _check_project_field(cls, value: str | None) -> str | None:
    return None if value is None else _check_project(value)

  @pydantic.model_validator(mode='after')
  def _check_explicit_backend(self) -> GeminiDecisionsClassifier:
    if self.vertexai is not None:
      self._check_backend_options(vertexai=self.vertexai)
    return self

  def _check_backend_options(self, *, vertexai: bool) -> None:
    if vertexai and self.api_key:
      raise ValueError(
          'Pass api_key for the Gemini Developer API or vertexai=True for'
          ' Vertex AI, not both. On Vertex AI, GeminiDecisionsClassifier'
          ' authenticates with credentials or Application Default'
          ' Credentials.'
      )
    if not vertexai and (
        self.project or self.location or self.credentials is not None
    ):
      raise ValueError(
          'project, location and credentials only apply to Vertex AI. Set'
          ' vertexai=True to use Vertex AI, or remove them to use the Gemini'
          ' Developer API.'
      )

  def _api_key(self) -> str | None:
    return self.api_key or next(
        (os.environ[name] for name in _API_KEY_ENVS if os.environ.get(name)),
        None,
    )

  def _use_vertexai(self) -> bool:
    if self.vertexai is not None:
      return self.vertexai
    # The classifier called only the Gemini Developer API before it supported
    # Vertex AI, and that needs an API key. Reading the environment only when
    # there is no key keeps every such setup on the Gemini Developer API, even
    # where the environment also turns on Vertex AI for other models.
    vertexai = self._api_key() is None and is_enterprise_mode_enabled()
    self._check_backend_options(vertexai=vertexai)
    return vertexai

  @PerLoopCachedProperty
  def _client_slot(self) -> _ClientSlot:
    return _ClientSlot()

  def _base_url(self, *, vertexai: bool) -> str:
    if self.base_url is not None:
      return self.base_url
    if vertexai:
      return _vertex_base_url(self.location or _VERTEX_DEFAULT_LOCATION)
    return _DEFAULT_BASE_URL

  async def _client(self, *, vertexai: bool) -> httpx.AsyncClient:
    if self.http_client is not None:
      return self.http_client
    # Loading the certificate can run a cert provider, so keep it off the
    # event loop. The loaded context is reused for a few minutes, and a new
    # one means the certificate rotated.
    kwargs = await asyncio.to_thread(
        client_cert_httpx_kwargs, url=self._base_url(vertexai=vertexai)
    )
    slot = self._client_slot
    if slot.client is None or slot.verify is not kwargs.get('verify'):
      slot.client = httpx.AsyncClient(timeout=_DEFAULT_TIMEOUT, **kwargs)
      slot.verify = kwargs.get('verify')
    return slot.client

  def _resolved_model(self, *, vertexai: bool) -> str:
    if 'model' in self.model_fields_set or self.model != _GEMINI_DEFAULT_MODEL:
      return self.model
    return _VERTEX_DEFAULT_MODEL if vertexai else self.model

  def _url(self, *, base_url: str, project: str | None) -> str:
    """Returns the request URL. ``project`` is set only on Vertex AI."""
    if project is None:
      path = f'/{self.api_version or _GEMINI_API_VERSION}/decisions'
    else:
      path = (
          f'/{self.api_version or _VERTEX_API_VERSION}/projects/{project}'
          f'/locations/{self.location or _VERTEX_DEFAULT_LOCATION}/decisions'
      )
    return base_url.rstrip('/') + path

  def _effective_base_url(
      self, client: httpx.AsyncClient, *, vertexai: bool
  ) -> str:
    """Returns the base URL requests go to, which _url resolves against."""
    if self.base_url is None and str(client.base_url):
      return str(client.base_url)
    return self._base_url(vertexai=vertexai)

  async def _vertex_credentials(
      self,
  ) -> tuple[auth_credentials.Credentials, str | None]:
    """Returns valid credentials, and the project ADC was loaded with."""
    slot = self._client_slot
    credentials = self.credentials or slot.credentials
    if credentials is not None and credentials.valid:
      return credentials, slot.credentials_project
    if slot.auth_lock is None:
      slot.auth_lock = asyncio.Lock()
    # Loading and refreshing block on I/O, so they run in a thread, and the
    # lock makes concurrent requests in this loop wait for one of them rather
    # than each start their own.
    async with slot.auth_lock:
      credentials = self.credentials or slot.credentials
      if credentials is None:
        credentials, slot.credentials_project = await asyncio.to_thread(
            _load_default_credentials
        )
        slot.credentials = credentials
      if not credentials.valid:
        await asyncio.to_thread(_refresh, credentials)
    return credentials, slot.credentials_project

  async def _vertex_project(self, credentials_project: str | None) -> str:
    project = (
        self.project or os.environ.get(_PROJECT_ENV) or credentials_project
    )
    if not project:
      # The metadata server probe can block for a second off Google Cloud.
      project = await asyncio.to_thread(
          _gcp_metadata.get_project_id_from_metadata
      )
    if not project:
      raise ValueError(
          'GeminiDecisionsClassifier needs a Google Cloud project on Vertex'
          ' AI. Set GOOGLE_CLOUD_PROJECT or pass project.'
      )
    return _check_project(project)

  async def _vertex_headers(
      self, *, base_url: str, to_google: bool
  ) -> tuple[dict[str, str], str]:
    """Returns the headers of a Vertex AI request and the project to call."""
    if self.credentials is None and not to_google:
      # Ambient credentials with the cloud-platform scope can do almost
      # anything in the project, so only Google API hosts get them.
      raise ValueError(
          'GeminiDecisionsClassifier only sends Application Default'
          f' Credentials to https://*.googleapis.com hosts, not to {base_url}.'
          ' Pass credentials to call another host.'
      )
    credentials, credentials_project = await self._vertex_credentials()
    if not credentials.token:
      raise RuntimeError(
          'The Vertex AI credentials of GeminiDecisionsClassifier have no'
          ' access token after a refresh.'
      )
    project = await self._vertex_project(credentials_project)
    headers = {
        'authorization': f'Bearer {credentials.token}',
        **get_tracking_headers(exclude_runtime_tag=not to_google),
    }
    quota_project = getattr(credentials, 'quota_project_id', None)
    if quota_project:
      headers['x-goog-user-project'] = quota_project
    return headers, project

  def _required_api_key(self) -> str:
    api_key = self._api_key()
    if not api_key:
      raise ValueError(
          'GeminiDecisionsClassifier needs an API key. Set GOOGLE_API_KEY or'
          ' pass api_key.'
      )
    return api_key

  async def _post(
      self,
      client: httpx.AsyncClient,
      url: str,
      body: dict[str, Any],
      headers: dict[str, str],
  ) -> httpx.Response:
    return await client.post(
        url,
        json=body,
        headers=headers,
        timeout=(
            httpx.USE_CLIENT_DEFAULT if self.timeout is None else self.timeout
        ),
        # A redirect would forward the API key or quota project header, which
        # httpx strips only for Authorization, to wherever it points.
        follow_redirects=False,
    )

  @override
  async def classify(
      self,
      *,
      input: ClassifierInput,
      questions: Mapping[str, Question],
  ) -> ClassifierResponse:
    """Asks Gemini every question in one Decisions request.

    Args:
      input: What the questions are about: text, JSON, or a ``types.Content``
        whose parts are text, inline data or file URIs. Thought parts are
        skipped.
      questions: Maps a name to each question. Every question needs
        ``instructions``.

    Returns:
      One answer per question, keyed by the question's name. If Gemini blocked
      the input, every answer is a ``RefusalAnswer``.

    Raises:
      ValueError: If `questions` is empty, no API key is set on the Gemini
        Developer API, no valid project is found on Vertex AI, Application
        Default Credentials would go to a host other than
        ``https://*.googleapis.com``, an option of the other API is set, a
        question has no instructions, the input has an unsupported part or a
        media part without a MIME type, or an answer does not match its
        question.
      google.auth.exceptions.GoogleAuthError: On Vertex AI, if Application
        Default Credentials are not set up or credentials cannot be refreshed.
      RuntimeError: If the request fails or is redirected, including a request
        over the API's limits, or the credentials give no access token.
    """
    if not questions:
      raise ValueError('classify() needs at least one question.')
    vertexai = self._use_vertexai()
    body = {
        'model': self._resolved_model(vertexai=vertexai),
        'input': _input_to_json(input),
        'questions': {
            name: _question_to_json(name, question)
            for name, question in questions.items()
        },
    }
    # The API key is checked before the client is built, so a missing key
    # fails without any network setup.
    api_key = '' if vertexai else self._required_api_key()
    client = await self._client(vertexai=vertexai)
    base_url = self._effective_base_url(client, vertexai=vertexai)
    to_google = is_googleapis_url(base_url)
    project: str | None = None
    if vertexai:
      headers, project = await self._vertex_headers(
          base_url=base_url, to_google=to_google
      )
    else:
      headers = {
          'x-goog-api-key': api_key,
          **get_tracking_headers(exclude_runtime_tag=not to_google),
      }
    response = await self._post(
        client, self._url(base_url=base_url, project=project), body, headers
    )

    if _is_blocked(response):
      return ClassifierResponse(
          answers={name: RefusalAnswer() for name in questions}
      )
    if not response.is_success:
      raise RuntimeError(
          f'Gemini Decisions request failed with {response.status_code}:'
          f' {response.text[:500]}'
      )
    data = _Response.model_validate(response.json())
    if data.is_blocked():
      return ClassifierResponse(
          answers={name: RefusalAnswer() for name in questions}
      )
    return ClassifierResponse(
        answers={
            name: _to_answer(name, question, data.answers.get(name))
            for name, question in questions.items()
        },
    )
