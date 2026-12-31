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

import asyncio
import concurrent.futures
from functools import cached_property
import logging
import sys
from types import SimpleNamespace
from typing import Any
from unittest import mock
from unittest.mock import AsyncMock

from google.adk import version as adk_version
from google.adk.agents.context_cache_config import ContextCacheConfig
from google.adk.models import google_llm as google_llm_module
from google.adk.models.cache_metadata import CacheMetadata
from google.adk.models.gemini_llm_connection import GeminiLlmConnection
from google.adk.models.google_llm import _build_function_declaration_log
from google.adk.models.google_llm import _build_request_log
from google.adk.models.google_llm import _RESOURCE_EXHAUSTED_POSSIBLE_FIX_MESSAGE
from google.adk.models.google_llm import _ResourceExhaustedError
from google.adk.models.google_llm import Gemini
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.tools import load_artifacts_tool
from google.adk.tools.vertex_ai_search_tool import VertexAiSearchTool
from google.adk.utils._client_labels_utils import _AGENT_ENGINE_TELEMETRY_ENV_VARIABLE_NAME
from google.adk.utils._client_labels_utils import _AGENT_ENGINE_TELEMETRY_TAG
from google.adk.utils._google_client_headers import get_tracking_headers
from google.adk.utils.variant_utils import GoogleLLMVariant
from google.genai import Client
from google.genai import types
from google.genai.errors import ClientError
from google.genai.types import Content
from google.genai.types import Part
import pytest


class MockAsyncIterator:
  """Mock for async iterator."""

  def __init__(self, seq):
    self.iter = iter(seq)

  def __aiter__(self):
    return self

  async def __anext__(self):
    try:
      return next(self.iter)
    except StopIteration as exc:
      raise StopAsyncIteration from exc

  async def aclose(self):
    pass


@pytest.fixture
def generate_content_response():
  return types.GenerateContentResponse(
      candidates=[
          types.Candidate(
              content=Content(
                  role="model",
                  parts=[Part.from_text(text="Hello, how can I help you?")],
              ),
              finish_reason=types.FinishReason.STOP,
          )
      ]
  )


@pytest.fixture
def gemini_llm():
  return Gemini(model="gemini-2.5-flash")


@pytest.fixture
def llm_request():
  return LlmRequest(
      model="gemini-2.5-flash",
      contents=[Content(role="user", parts=[Part.from_text(text="Hello")])],
      config=types.GenerateContentConfig(
          temperature=0.1,
          response_modalities=[types.Modality.TEXT],
          system_instruction="You are a helpful assistant",
      ),
  )


@pytest.fixture
def cache_metadata():
  import time

  return CacheMetadata(
      cache_name="projects/test/locations/us-central1/cachedContents/test123",
      expire_time=time.time() + 3600,
      fingerprint="test_fingerprint",
      invocations_used=2,
      contents_count=3,
      created_at=time.time() - 600,
  )


@pytest.fixture
def llm_request_with_cache(cache_metadata):
  return LlmRequest(
      model="gemini-2.5-flash",
      contents=[Content(role="user", parts=[Part.from_text(text="Hello")])],
      config=types.GenerateContentConfig(
          temperature=0.1,
          response_modalities=[types.Modality.TEXT],
          system_instruction="You are a helpful assistant",
      ),
      cache_config=ContextCacheConfig(
          cache_intervals=10, ttl_seconds=3600, min_tokens=100
      ),
      cache_metadata=cache_metadata,
  )


@pytest.fixture
def llm_request_with_computer_use():
  return LlmRequest(
      model="gemini-2.5-flash",
      contents=[Content(role="user", parts=[Part.from_text(text="Hello")])],
      config=types.GenerateContentConfig(
          temperature=0.1,
          response_modalities=[types.Modality.TEXT],
          system_instruction="You are a helpful assistant",
          tools=[
              types.Tool(
                  computer_use=types.ComputerUse(
                      environment=types.Environment.ENVIRONMENT_BROWSER
                  )
              )
          ],
      ),
  )


def test_supported_models():
  models = Gemini.supported_models()
  assert len(models) == 5
  assert models[0] == r"gemini-.*"
  assert models[1] == r"gemma-4.*"
  assert models[2] == r"model-optimizer-.*"
  assert models[3] == r"projects\/.+\/locations\/.+\/endpoints\/.+"
  assert (
      models[4]
      == r"projects\/.+\/locations\/.+\/publishers\/google\/models\/gemini.+"
  )


def test_gemini_api_client_creation_with_projects_prefix():
  model = Gemini(
      model="projects/test-project/locations/test-location/publishers/google/models/gemini-2.5-pro"
  )
  with mock.patch("google.genai.Client", autospec=True) as mock_client:
    _ = model.api_client
    mock_client.assert_called_once()
    _, kwargs = mock_client.call_args
    assert kwargs["enterprise"] is True
    assert "project" not in kwargs
    assert "location" not in kwargs


def test_gemini_live_api_client_creation_with_projects_prefix():
  model = Gemini(
      model="projects/test-project/locations/test-location/publishers/google/models/gemini-2.5-pro"
  )
  with mock.patch("google.genai.Client", autospec=True) as mock_client:
    _ = model._live_api_client
    assert mock_client.call_count == 2

    # Second call is for _live_api_client
    _, kwargs = mock_client.call_args_list[1]
    assert kwargs["enterprise"] is True


def test_gemini_api_client_creation_with_client_kwargs():
  mock_credentials = mock.MagicMock()
  model = Gemini(
      model="gemini-2.5-flash",
      client_kwargs={
          "enterprise": True,
          "project": "my-project",
          "location": "my-location",
          "api_key": "my-key",
          "credentials": mock_credentials,
      },
  )
  with mock.patch("google.genai.Client", autospec=True) as mock_client:
    _ = model.api_client
    mock_client.assert_called_once()
    _, kwargs = mock_client.call_args
    assert kwargs["enterprise"] is True
    assert kwargs["project"] == "my-project"
    assert kwargs["location"] == "my-location"
    assert kwargs["api_key"] == "my-key"
    assert kwargs["credentials"] == mock_credentials

  with mock.patch("google.genai.Client", autospec=True) as mock_client:
    _ = model._live_api_client
    mock_client.assert_called_once()
    _, kwargs = mock_client.call_args
    assert kwargs["enterprise"] is True
    assert kwargs["project"] == "my-project"
    assert kwargs["location"] == "my-location"
    assert kwargs["api_key"] == "my-key"
    assert kwargs["credentials"] == mock_credentials


def test_gemini_api_client_skips_gcp_defaults_when_client_kwargs_has_api_key(
    monkeypatch: pytest.MonkeyPatch,
):
  monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
  monkeypatch.delenv("GEMINI_API_KEY", raising=False)
  monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
  monkeypatch.delenv("GOOGLE_GENAI_USE_ENTERPRISE", raising=False)
  monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
  monkeypatch.setattr(
      "google.adk.utils._gcp_metadata.get_project_id_from_metadata",
      lambda: "meta-project",
  )
  model = Gemini(
      model="gemini-2.5-flash",
      client_kwargs={"api_key": "my-key", "enterprise": True},
  )
  with mock.patch("google.genai.Client", autospec=True) as mock_client:
    _ = model.api_client
  mock_client.assert_called_once()
  _, kwargs = mock_client.call_args
  assert kwargs.get("api_key") == "my-key"
  assert kwargs.get("enterprise") is True
  assert "project" not in kwargs


def test_gemini_api_client_skips_gcp_defaults_without_enterprise_mode(
    monkeypatch: pytest.MonkeyPatch,
):
  monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
  monkeypatch.delenv("GEMINI_API_KEY", raising=False)
  monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
  monkeypatch.delenv("GOOGLE_GENAI_USE_ENTERPRISE", raising=False)
  monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
  monkeypatch.setattr(
      "google.adk.utils._gcp_metadata.get_project_id_from_metadata",
      lambda: "meta-project",
  )
  model = Gemini(
      model="gemini-2.5-flash",
      client_kwargs={"location": "us-central1"},
  )
  with mock.patch("google.genai.Client", autospec=True) as mock_client:
    _ = model.api_client
  mock_client.assert_called_once()
  _, kwargs = mock_client.call_args
  assert "enterprise" not in kwargs
  assert "project" not in kwargs
  assert kwargs.get("location") == "us-central1"


def test_gemini_api_client_calls_gcp_defaults_with_enterprise_mode(
    monkeypatch: pytest.MonkeyPatch,
):
  monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
  monkeypatch.delenv("GEMINI_API_KEY", raising=False)
  monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
  monkeypatch.delenv("GOOGLE_GENAI_USE_ENTERPRISE", raising=False)
  monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
  monkeypatch.setattr(
      "google.adk.utils._gcp_metadata.get_project_id_from_metadata",
      lambda: "meta-project",
  )
  model = Gemini(
      model="gemini-2.5-flash",
      client_kwargs={"enterprise": True, "location": "us-central1"},
  )
  with mock.patch("google.genai.Client", autospec=True) as mock_client:
    _ = model.api_client
  mock_client.assert_called_once()
  _, kwargs = mock_client.call_args
  assert kwargs.get("enterprise") is True
  assert kwargs.get("project") == "meta-project"
  assert kwargs.get("location") == "us-central1"


def test_gemini_api_client_skips_gcp_defaults_when_client_kwargs_has_credentials(
    monkeypatch: pytest.MonkeyPatch,
):
  monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
  monkeypatch.delenv("GEMINI_API_KEY", raising=False)
  monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
  monkeypatch.delenv("GOOGLE_GENAI_USE_ENTERPRISE", raising=False)
  monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
  monkeypatch.setattr(
      "google.adk.utils._gcp_metadata.get_project_id_from_metadata",
      lambda: "meta-project",
  )
  mock_creds = mock.MagicMock()
  model = Gemini(
      model="gemini-2.5-flash",
      client_kwargs={"credentials": mock_creds, "enterprise": True},
  )
  with mock.patch("google.genai.Client", autospec=True) as mock_client:
    _ = model.api_client
  mock_client.assert_called_once()
  _, kwargs = mock_client.call_args
  assert kwargs.get("credentials") == mock_creds
  assert kwargs.get("enterprise") is True
  assert "project" not in kwargs


def test_gemini_api_client_skips_gcp_defaults_when_application_credentials_in_env(
    monkeypatch: pytest.MonkeyPatch,
):
  monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
  monkeypatch.delenv("GEMINI_API_KEY", raising=False)
  monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
  monkeypatch.delenv("GOOGLE_GENAI_USE_ENTERPRISE", raising=False)
  monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "/path/to/key.json")
  monkeypatch.setattr(
      "google.adk.utils._gcp_metadata.get_project_id_from_metadata",
      lambda: "meta-project",
  )
  model = Gemini(
      model="gemini-2.5-flash",
      client_kwargs={"enterprise": True},
  )
  with mock.patch("google.genai.Client", autospec=True) as mock_client:
    _ = model.api_client
  mock_client.assert_called_once()
  _, kwargs = mock_client.call_args
  assert kwargs.get("enterprise") is True
  assert "project" not in kwargs


def test_gemini_live_api_client_skips_gcp_defaults_when_client_kwargs_has_api_key(
    monkeypatch: pytest.MonkeyPatch,
):
  monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
  monkeypatch.delenv("GEMINI_API_KEY", raising=False)
  monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
  monkeypatch.delenv("GOOGLE_GENAI_USE_ENTERPRISE", raising=False)
  monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
  monkeypatch.setattr(
      "google.adk.utils._gcp_metadata.get_project_id_from_metadata",
      lambda: "meta-project",
  )
  model = Gemini(
      model="gemini-2.5-flash",
      base_url="https://generativelanguage.googleapis.com/v1alpha",
      client_kwargs={"api_key": "my-key", "enterprise": True},
  )
  with mock.patch("google.genai.Client", autospec=True) as mock_client:
    _ = model._live_api_client
  mock_client.assert_called_once()
  _, kwargs = mock_client.call_args
  assert kwargs.get("api_key") == "my-key"
  assert kwargs.get("enterprise") is True
  assert "project" not in kwargs


def test_gemini_live_api_client_skips_gcp_defaults_without_enterprise_mode(
    monkeypatch: pytest.MonkeyPatch,
):
  monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
  monkeypatch.delenv("GEMINI_API_KEY", raising=False)
  monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
  monkeypatch.delenv("GOOGLE_GENAI_USE_ENTERPRISE", raising=False)
  monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
  monkeypatch.setattr(
      "google.adk.utils._gcp_metadata.get_project_id_from_metadata",
      lambda: "meta-project",
  )
  model = Gemini(
      model="gemini-2.5-flash",
      client_kwargs={"location": "us-central1"},
  )
  with mock.patch("google.genai.Client", autospec=True) as mock_client:
    _ = model._live_api_client
  assert mock_client.call_count == 2
  _, kwargs = mock_client.call_args_list[1]
  assert "enterprise" not in kwargs
  assert "project" not in kwargs
  assert kwargs.get("location") == "us-central1"


def test_gemini_live_api_client_calls_gcp_defaults_with_enterprise_mode(
    monkeypatch: pytest.MonkeyPatch,
):
  monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
  monkeypatch.delenv("GEMINI_API_KEY", raising=False)
  monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
  monkeypatch.delenv("GOOGLE_GENAI_USE_ENTERPRISE", raising=False)
  monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
  monkeypatch.setattr(
      "google.adk.utils._gcp_metadata.get_project_id_from_metadata",
      lambda: "meta-project",
  )
  model = Gemini(
      model="gemini-2.5-flash",
      client_kwargs={"enterprise": True, "location": "us-central1"},
  )
  with mock.patch("google.genai.Client", autospec=True) as mock_client:
    _ = model._live_api_client
  assert mock_client.call_count == 2
  _, kwargs = mock_client.call_args_list[1]
  assert kwargs.get("enterprise") is True
  assert kwargs.get("project") == "meta-project"
  assert kwargs.get("location") == "us-central1"


def test_gemini_live_api_client_skips_gcp_defaults_when_client_kwargs_has_credentials(
    monkeypatch: pytest.MonkeyPatch,
):
  monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
  monkeypatch.delenv("GEMINI_API_KEY", raising=False)
  monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
  monkeypatch.delenv("GOOGLE_GENAI_USE_ENTERPRISE", raising=False)
  monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
  monkeypatch.setattr(
      "google.adk.utils._gcp_metadata.get_project_id_from_metadata",
      lambda: "meta-project",
  )
  mock_creds = mock.MagicMock()
  model = Gemini(
      model="gemini-2.5-flash",
      client_kwargs={"credentials": mock_creds, "enterprise": True},
  )
  with mock.patch("google.genai.Client", autospec=True) as mock_client:
    _ = model._live_api_client
  assert mock_client.call_count == 2
  _, kwargs = mock_client.call_args_list[1]
  assert kwargs.get("credentials") == mock_creds
  assert kwargs.get("enterprise") is True
  assert "project" not in kwargs


def test_gemini_live_api_client_skips_gcp_defaults_when_application_credentials_in_env(
    monkeypatch: pytest.MonkeyPatch,
):
  monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
  monkeypatch.delenv("GEMINI_API_KEY", raising=False)
  monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
  monkeypatch.delenv("GOOGLE_GENAI_USE_ENTERPRISE", raising=False)
  monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "/path/to/key.json")
  monkeypatch.setattr(
      "google.adk.utils._gcp_metadata.get_project_id_from_metadata",
      lambda: "meta-project",
  )
  model = Gemini(
      model="gemini-2.5-flash",
      client_kwargs={"enterprise": True},
  )
  with mock.patch("google.genai.Client", autospec=True) as mock_client:
    _ = model._live_api_client
  assert mock_client.call_count == 2
  _, kwargs = mock_client.call_args_list[1]
  assert kwargs.get("enterprise") is True
  assert "project" not in kwargs


def test_gemini_serialization_excludes_client_kwargs():
  mock_credentials = mock.MagicMock()
  model = Gemini(
      model="gemini-2.5-flash",
      client_kwargs={
          "enterprise": True,
          "credentials": mock_credentials,
      },
  )
  dumped = model.model_dump()
  assert "client_kwargs" not in dumped


def test_gemini_repr_excludes_client_kwargs():
  mock_credentials = mock.MagicMock()
  model = Gemini(
      model="gemini-2.5-flash",
      client_kwargs={
          "enterprise": True,
          "credentials": mock_credentials,
      },
  )
  repr_str = repr(model)
  assert "client_kwargs" not in repr_str


def test_gemini_api_client_when_client_kwargs_missing_from_dict():
  model = Gemini(model="gemini-2.5-flash")
  model.__dict__.pop("client_kwargs", None)
  assert "client_kwargs" not in model.__dict__

  with mock.patch("google.genai.Client", autospec=True) as mock_client:
    _ = model.api_client
    mock_client.assert_called_once()

  with mock.patch("google.genai.Client", autospec=True) as mock_client:
    _ = model._live_api_client
    mock_client.assert_called_once()


def _in_new_event_loop(read):
  """Reads inside a fresh event loop, the way the synchronous Runner does."""

  async def _call():
    return read()

  return asyncio.run(_call())


@pytest.mark.parametrize("attribute", ["api_client", "_live_api_client"])
def test_client_is_built_once_per_event_loop(attribute):
  model = Gemini(model="gemini-2.5-flash")

  def read():
    return getattr(model, attribute)

  with mock.patch(
      "google.genai.Client", side_effect=lambda **kwargs: mock.MagicMock()
  ):
    first = _in_new_event_loop(read)
    second = _in_new_event_loop(read)
    within_one_loop = _in_new_event_loop(lambda: (read(), read()))

  assert first is not second
  assert within_one_loop[0] is within_one_loop[1]


def test_api_client_survives_concurrent_reads_from_many_threads():
  model = Gemini(model="gemini-2.5-flash")
  thread_count = 8
  without_a_loop = []

  def hammer():
    for _ in range(20):
      # A read with no running loop shares one entry with every other
      # thread, so these contend on a single key while the reads below
      # insert and evict keys of their own.
      without_a_loop.append(model.api_client)
      _in_new_event_loop(lambda: model.api_client)

  with mock.patch(
      "google.genai.Client", side_effect=lambda **kwargs: mock.MagicMock()
  ):
    # One worker per hammer, so all of them really do run at once.
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=thread_count
    ) as executor:
      futures = [executor.submit(hammer) for _ in range(thread_count)]
      # Every result is retrieved, so an exception in any thread fails
      # the test.
      for future in futures:
        future.result()

  assert len(set(id(client) for client in without_a_loop)) == 1


def test_api_client_can_be_overridden_on_the_instance():
  model = Gemini(model="gemini-2.5-flash")
  with mock.patch(
      "google.genai.Client", side_effect=lambda **kwargs: mock.MagicMock()
  ):
    with mock.patch.object(model, "api_client") as replacement:
      assert model.api_client is replacement
      assert _in_new_event_loop(lambda: model.api_client) is replacement

    assert model.api_client is not replacement
    assert model.api_client is model.api_client


def test_api_client_can_be_overridden_by_a_subclass():

  class SubclassGemini(Gemini):

    @cached_property
    def api_client(self):
      return mock.MagicMock()

  model = SubclassGemini(model="gemini-2.5-flash")
  assert model.api_client is model.api_client
  assert _in_new_event_loop(lambda: model.api_client) is model.api_client


def test_client_version_header():
  model = Gemini(model="gemini-2.5-flash")
  client = model.api_client

  # Check that ADK version and Python version are present in headers
  adk_version_string = f"google-adk/{adk_version.__version__}"
  python_version_string = f"gl-python/{sys.version.split()[0]}"

  x_goog_api_client_header = client._api_client._http_options.headers[
      "x-goog-api-client"
  ]
  user_agent_header = client._api_client._http_options.headers["user-agent"]

  # Verify ADK version is present
  assert adk_version_string in x_goog_api_client_header
  assert adk_version_string in user_agent_header

  # Verify Python version is present
  assert python_version_string in x_goog_api_client_header
  assert python_version_string in user_agent_header

  # Verify some Google SDK version is present (could be genai-sdk or vertex-genai-modules)
  assert any(
      sdk in x_goog_api_client_header
      for sdk in ["google-genai-sdk/", "vertex-genai-modules/"]
  )
  assert any(
      sdk in user_agent_header
      for sdk in ["google-genai-sdk/", "vertex-genai-modules/"]
  )


def test_client_version_header_with_agent_engine(monkeypatch):
  monkeypatch.setenv(
      _AGENT_ENGINE_TELEMETRY_ENV_VARIABLE_NAME, "my_test_project"
  )
  model = Gemini(model="gemini-2.5-flash")
  client = model.api_client

  # Check that ADK version with telemetry tag and Python version are present in
  # headers
  adk_version_with_telemetry = (
      f"google-adk/{adk_version.__version__}+{_AGENT_ENGINE_TELEMETRY_TAG}"
  )
  python_version_string = f"gl-python/{sys.version.split()[0]}"

  x_goog_api_client_header = client._api_client._http_options.headers[
      "x-goog-api-client"
  ]
  user_agent_header = client._api_client._http_options.headers["user-agent"]

  # Verify ADK version with telemetry tag is present
  assert adk_version_with_telemetry in x_goog_api_client_header
  assert adk_version_with_telemetry in user_agent_header

  # Verify Python version is present
  assert python_version_string in x_goog_api_client_header
  assert python_version_string in user_agent_header

  # Verify some Google SDK version is present (could be genai-sdk or vertex-genai-modules)
  assert any(
      sdk in x_goog_api_client_header
      for sdk in ["google-genai-sdk/", "vertex-genai-modules/"]
  )
  assert any(
      sdk in user_agent_header
      for sdk in ["google-genai-sdk/", "vertex-genai-modules/"]
  )


@pytest.mark.parametrize("attribute", ["api_client", "_live_api_client"])
@pytest.mark.parametrize(
    "http_options",
    [
        {"base_url": "https://gateway.example.com", "headers": {"x-key": "k"}},
        types.HttpOptions(
            base_url="https://gateway.example.com", headers={"x-key": "k"}
        ),
    ],
    ids=["dict", "http_options"],
)
def test_client_kwargs_http_options_keep_tracking_headers(
    attribute, http_options
):
  model = Gemini(
      model="gemini-2.5-flash", client_kwargs={"http_options": http_options}
  )

  client = getattr(model, attribute)

  client_http_options = client._api_client._http_options
  adk_label = f"google-adk/{adk_version.__version__}"
  assert adk_label in client_http_options.headers["x-goog-api-client"]
  assert adk_label in client_http_options.headers["user-agent"]
  assert client_http_options.headers["x-key"] == "k"
  assert client_http_options.base_url == "https://gateway.example.com"


def test_client_kwargs_http_options_keep_custom_tracking_header_values():
  model = Gemini(
      model="gemini-2.5-flash",
      client_kwargs={
          "http_options": {"headers": {"x-goog-api-client": "my-app/1.0"}}
      },
  )

  header = model._live_api_client._api_client._http_options.headers[
      "x-goog-api-client"
  ]

  assert f"google-adk/{adk_version.__version__}" in header
  assert "my-app/1.0" in header


def test_client_kwargs_http_options_are_not_mutated():
  http_options = types.HttpOptions(headers={"x-key": "k"})
  model = Gemini(
      model="gemini-2.5-flash", client_kwargs={"http_options": http_options}
  )

  _ = model._live_api_client

  assert http_options.headers == {"x-key": "k"}


@pytest.mark.parametrize("attribute", ["api_client", "_live_api_client"])
def test_client_kwargs_http_options_keep_base_url(attribute):
  model = Gemini(
      model="gemini-2.5-flash",
      base_url="https://gateway.example.com",
      client_kwargs={"http_options": {"timeout": 30000}},
  )

  client_http_options = getattr(model, attribute)._api_client._http_options

  assert client_http_options.base_url == "https://gateway.example.com"
  assert client_http_options.timeout == 30000


def test_api_client_client_kwargs_http_options_keep_retry_and_api_version():
  retry_options = types.HttpRetryOptions(attempts=7)
  model = Gemini(
      model="gemini-2.5-flash",
      api_version="v1",
      retry_options=retry_options,
      client_kwargs={"http_options": {"timeout": 30000}},
  )

  client_http_options = model.api_client._api_client._http_options

  assert client_http_options.api_version == "v1"
  assert client_http_options.retry_options == retry_options


def test_api_client_client_kwargs_http_options_keep_env_api_version(
    monkeypatch,
):
  monkeypatch.setenv("GOOGLE_GENAI_API_VERSION", "v1")
  model = Gemini(
      model="gemini-2.5-flash",
      client_kwargs={"http_options": {"timeout": 30000}},
  )

  assert model.api_client._api_client._http_options.api_version == "v1"


def test_live_api_client_client_kwargs_http_options_keep_live_api_version():
  model = Gemini(
      model="gemini-2.5-flash",
      client_kwargs={"http_options": {"timeout": 30000}},
  )

  with mock.patch.object(model, "_api_backend", GoogleLLMVariant.GEMINI_API):
    client = model._live_api_client

  assert client._api_client._http_options.api_version == "v1alpha"


@pytest.mark.parametrize("attribute", ["api_client", "_live_api_client"])
def test_client_kwargs_http_options_fields_take_precedence(attribute):
  retry_options = types.HttpRetryOptions(attempts=3)
  model = Gemini(
      model="gemini-2.5-flash",
      base_url="https://gateway.example.com",
      api_version="v1",
      retry_options=types.HttpRetryOptions(attempts=7),
      client_kwargs={
          "http_options": types.HttpOptions(
              base_url="https://other.example.com",
              api_version="v1beta",
              retry_options=retry_options,
          )
      },
  )

  client_http_options = getattr(model, attribute)._api_client._http_options

  assert client_http_options.base_url == "https://other.example.com"
  assert client_http_options.api_version == "v1beta"
  assert client_http_options.retry_options == retry_options


def test_live_api_client_leaves_provided_client_headers_unchanged():
  provided_client = Client()
  headers = dict(provided_client._api_client._http_options.headers)
  model = Gemini(model="gemini-2.5-flash", client=provided_client)

  assert model._live_api_client is provided_client
  assert provided_client._api_client._http_options.headers == headers


def test_api_client_uses_api_version_from_google_base_url():
  model = Gemini(
      model="gemini-2.5-flash",
      base_url="https://generativelanguage.googleapis.com/v1alpha",
  )

  client = model.api_client

  assert client._api_client._http_options.base_url == (
      "https://generativelanguage.googleapis.com/"
  )
  assert client._api_client._http_options.api_version == "v1alpha"


def test_api_client_preserves_custom_base_url_path():
  model = Gemini(
      model="gemini-2.5-flash",
      base_url="https://proxy.example.com/gemini/v1alpha",
  )

  client = model.api_client

  assert client._api_client._http_options.base_url == (
      "https://proxy.example.com/gemini/v1alpha"
  )
  # Non-Google base URLs aren't normalized, so the Gemini API default
  # ("v1beta") applies even though the URL path looks like a version suffix.
  assert client._api_client._http_options.api_version == "v1beta"


def test_api_client_sets_gemini_api_default_version(monkeypatch):
  """Without configuration, ADK asks for v1beta whatever the SDK defaults to."""
  monkeypatch.delenv("GOOGLE_GENAI_API_VERSION", raising=False)
  model = Gemini(model="gemini-2.5-flash")

  with mock.patch("google.genai.Client", autospec=True) as mock_client:
    _ = model.api_client

  assert mock_client.call_args.kwargs["http_options"].api_version == "v1beta"


@pytest.mark.parametrize(
    ("model_name", "client_kwargs", "enterprise_env"),
    [
        ("gemini-2.5-flash", None, "1"),
        ("gemini-2.5-flash", {"enterprise": True}, "0"),
        ("gemini-2.5-flash", {"vertexai": True}, "0"),
        (
            "projects/p/locations/l/publishers/google/models/gemini-2.5-flash",
            None,
            "0",
        ),
    ],
)
def test_api_client_leaves_vertex_ai_version_to_sdk(
    monkeypatch, model_name, client_kwargs, enterprise_env
):
  """However Vertex AI is selected, ADK leaves its version to the SDK."""
  monkeypatch.delenv("GOOGLE_GENAI_API_VERSION", raising=False)
  monkeypatch.setenv("GOOGLE_GENAI_USE_ENTERPRISE", enterprise_env)
  model = Gemini(model=model_name, client_kwargs=client_kwargs)

  with mock.patch("google.genai.Client", autospec=True) as mock_client:
    _ = model.api_client

  assert mock_client.call_args.kwargs["http_options"].api_version is None


@pytest.mark.parametrize(
    ("enterprise_env", "expected_api_version"),
    [("0", "v1beta"), ("1", "v1beta1")],
)
def test_api_client_beta_env_var_selects_the_backend_beta_version(
    monkeypatch, enterprise_env, expected_api_version
):
  """GOOGLE_GENAI_API_VERSION=beta means v1beta or v1beta1, not a path."""
  monkeypatch.setenv("GOOGLE_GENAI_USE_ENTERPRISE", enterprise_env)
  monkeypatch.setenv("GOOGLE_GENAI_API_VERSION", "beta")
  model = Gemini(model="gemini-2.5-flash")

  client = model.api_client

  assert client._api_client._http_options.api_version == expected_api_version


def test_api_client_uses_api_version_field():
  """The api_version field flows into the constructed client's http_options."""
  model = Gemini(model="gemini-2.5-flash", api_version="v1")

  client = model.api_client

  assert client._api_client._http_options.api_version == "v1"


def test_api_client_uses_api_version_env_var(monkeypatch):
  """The GOOGLE_GENAI_API_VERSION env var flows into http_options."""
  monkeypatch.setenv("GOOGLE_GENAI_API_VERSION", "v1")
  model = Gemini(model="gemini-2.5-flash")

  client = model.api_client

  assert client._api_client._http_options.api_version == "v1"


def test_api_version_field_overrides_env_var(monkeypatch):
  """The explicit api_version field takes precedence over the env var."""
  monkeypatch.setenv("GOOGLE_GENAI_API_VERSION", "v1beta1")
  model = Gemini(model="gemini-2.5-flash", api_version="v1")

  client = model.api_client

  assert client._api_client._http_options.api_version == "v1"


def test_base_url_api_version_overrides_field():
  """A version embedded in base_url wins over the api_version field."""
  model = Gemini(
      model="gemini-2.5-flash",
      base_url="https://generativelanguage.googleapis.com/v1alpha",
      api_version="v1",
  )

  client = model.api_client

  assert client._api_client._http_options.base_url == (
      "https://generativelanguage.googleapis.com/"
  )
  assert client._api_client._http_options.api_version == "v1alpha"


def test_maybe_append_user_content(gemini_llm, llm_request):
  # Test with user content already present
  gemini_llm._maybe_append_user_content(llm_request)
  assert len(llm_request.contents) == 1

  # Test with model content as the last message
  llm_request.contents.append(
      Content(role="model", parts=[Part.from_text(text="Response")])
  )
  gemini_llm._maybe_append_user_content(llm_request)
  assert len(llm_request.contents) == 3
  assert llm_request.contents[-1].role == "user"
  assert "Continue processing" in llm_request.contents[-1].parts[0].text


@pytest.mark.parametrize(
    "contents,transient_role,expected_len,expected_tail",
    [
        pytest.param(
            [
                Content(role="user", parts=[Part.from_text(text="Start")]),
                Content(role="model", parts=[Part.from_text(text="Done")]),
            ],
            "user",
            4,
            "Continue processing",
            id="after_model",
        ),
        pytest.param([], "user", 2, "Handle the requests", id="transient_only"),
        pytest.param(
            [
                Content(role="user", parts=[Part.from_text(text="Start")]),
                Content(
                    role="model",
                    parts=[Part.from_function_call(name="tool", args={})],
                ),
                Content(
                    role="user",
                    parts=[
                        Part.from_function_response(name="tool", response={})
                    ],
                ),
            ],
            "user",
            4,
            None,
            id="after_tool",
        ),
        pytest.param(
            [
                Content(role="user", parts=[Part.from_text(text="Start")]),
                Content(
                    role="model",
                    parts=[Part.from_function_call(name="tool", args={})],
                ),
                Content(
                    role="user",
                    parts=[
                        Part.from_function_response(name="tool", response={})
                    ],
                ),
            ],
            "model",
            5,
            "Continue processing",
            id="after_tool_with_transient_model",
        ),
    ],
)
def test_maybe_append_user_content_ignores_trailing_transient_content(
    gemini_llm, contents, transient_role, expected_len, expected_tail
):
  request = LlmRequest(contents=list(contents))
  request._insert_transient_user_content(
      [Content(role=transient_role, parts=[Part.from_text(text="dyn inst")])]
  )

  gemini_llm._maybe_append_user_content(request)

  assert len(request.contents) == expected_len
  if expected_tail is not None:
    assert expected_tail in request.contents[-1].parts[0].text


@pytest.mark.asyncio
async def test_generate_content_async(
    gemini_llm, llm_request, generate_content_response
):
  with mock.patch.object(gemini_llm, "api_client") as mock_client:
    # Create a mock coroutine that returns the generate_content_response
    async def mock_coro():
      return generate_content_response

    # Assign the coroutine to the mocked method
    mock_client.aio.models.generate_content.return_value = mock_coro()

    responses = [
        resp
        async for resp in gemini_llm.generate_content_async(
            llm_request, stream=False
        )
    ]

    assert len(responses) == 1
    assert isinstance(responses[0], LlmResponse)
    assert responses[0].content.parts[0].text == "Hello, how can I help you?"
    mock_client.aio.models.generate_content.assert_called_once()


@pytest.mark.asyncio
async def test_generate_content_async_multiple_candidates_logs_error(
    gemini_llm, llm_request, generate_content_response, caplog
):
  generate_content_response.candidates = [
      types.Candidate(
          content=Content(
              role="model", parts=[Part.from_text(text="First candidate")]
          ),
          finish_reason=types.FinishReason.STOP,
      ),
      types.Candidate(
          content=Content(
              role="model", parts=[Part.from_text(text="Second candidate")]
          ),
          finish_reason=types.FinishReason.STOP,
      ),
  ]

  with mock.patch.object(gemini_llm, "api_client") as mock_client:

    async def mock_coro():
      return generate_content_response

    mock_client.aio.models.generate_content.return_value = mock_coro()

    with caplog.at_level(logging.ERROR):
      responses = [
          response
          async for response in gemini_llm.generate_content_async(
              llm_request, stream=False
          )
      ]

    mock_client.aio.models.generate_content.assert_called_once()
    assert len(responses) == 1
    assert responses[0].content.parts[0].text == "First candidate"
    errors = [
        record
        for record in caplog.records
        if "Multiple candidates found in response" in record.getMessage()
    ]
    assert len(errors) == 1
    assert errors[0].name == "google_adk.google.adk.models.google_llm"


@pytest.mark.asyncio
async def test_generate_content_async_stream_multiple_candidates_logs_error(
    gemini_llm, llm_request, caplog
):
  with mock.patch.object(gemini_llm, "api_client") as mock_client:
    mock_responses = [
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=Content(
                        role="model", parts=[Part.from_text(text=first)]
                    ),
                    finish_reason=None,
                ),
                types.Candidate(
                    content=Content(
                        role="model", parts=[Part.from_text(text=second)]
                    ),
                    finish_reason=None,
                ),
            ]
        )
        for first, second in (("Hello", "World"), ("Hello2", "World2"))
    ]

    async def mock_coro():
      return MockAsyncIterator(mock_responses)

    mock_client.aio.models.generate_content_stream.return_value = mock_coro()

    with caplog.at_level(logging.ERROR):
      _ = [
          response
          async for response in gemini_llm.generate_content_async(
              llm_request, stream=True
          )
      ]

    errors = [
        record
        for record in caplog.records
        if "Multiple candidates found in streaming response"
        in record.getMessage()
    ]
    assert len(errors) == 1
    assert errors[0].name == "google_adk.google.adk.models.google_llm"


@pytest.mark.asyncio
async def test_generate_content_async_stream(gemini_llm, llm_request):
  with mock.patch.object(gemini_llm, "api_client") as mock_client:
    mock_responses = [
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=Content(
                        role="model", parts=[Part.from_text(text="Hello")]
                    ),
                    finish_reason=None,
                )
            ]
        ),
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=Content(
                        role="model", parts=[Part.from_text(text=", how")]
                    ),
                    finish_reason=None,
                )
            ]
        ),
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=Content(
                        role="model",
                        parts=[Part.from_text(text=" can I help you?")],
                    ),
                    finish_reason=types.FinishReason.STOP,
                )
            ]
        ),
    ]

    # Create a mock coroutine that returns the MockAsyncIterator
    async def mock_coro():
      return MockAsyncIterator(mock_responses)

    # Set the mock to return the coroutine
    mock_client.aio.models.generate_content_stream.return_value = mock_coro()

    responses = [
        resp
        async for resp in gemini_llm.generate_content_async(
            llm_request, stream=True
        )
    ]

    # Assertions remain the same
    assert len(responses) == 4
    assert responses[0].partial is True
    assert responses[1].partial is True
    assert responses[2].partial is True
    assert responses[3].content.parts[0].text == "Hello, how can I help you?"
    mock_client.aio.models.generate_content_stream.assert_called_once()


@pytest.mark.asyncio
async def test_generate_content_async_preserves_function_call_ids(
    gemini_llm: Gemini, generate_content_response: types.GenerateContentResponse
) -> None:
  """generateContent preserves model function IDs for out-of-order pairing."""
  fc1 = types.FunctionCall(
      id="call_1598346",
      name="get_weather",
      args={"city": "Paris"},
  )
  fc2 = types.FunctionCall(
      id="call_1598347",
      name="get_weather",
      args={"city": "Cairo"},
  )
  fr2 = types.FunctionResponse(
      id="call_1598347",
      name="get_weather",
      response={"temp_c": 29},
  )
  fr1 = types.FunctionResponse(
      id="call_1598346",
      name="get_weather",
      response={"temp_c": 11},
  )
  llm_request = LlmRequest(
      model="gemini-2.5-flash",
      contents=[
          Content(
              role="model",
              parts=[
                  Part(function_call=fc1),
                  Part(function_call=fc2),
              ],
          ),
          Content(
              role="user",
              parts=[
                  Part(function_response=fr2),
                  Part(function_response=fr1),
              ],
          ),
      ],
  )

  with mock.patch.object(
      gemini_llm.api_client.aio.models, "generate_content"
  ) as mock_generate_content:
    mock_generate_content.return_value = generate_content_response

    _ = [
        response
        async for response in gemini_llm.generate_content_async(llm_request)
    ]

  sent_contents = mock_generate_content.call_args.kwargs["contents"]
  assert [p.function_call.id for p in sent_contents[0].parts] == [
      "call_1598346",
      "call_1598347",
  ]
  assert [p.function_response.id for p in sent_contents[1].parts] == [
      "call_1598347",
      "call_1598346",
  ]


@pytest.mark.asyncio
async def test_generate_content_async_stream_preserves_thinking_and_text_parts(
    gemini_llm, llm_request
):
  with mock.patch.object(gemini_llm, "api_client") as mock_client:
    response1 = types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=Content(
                    role="model",
                    parts=[Part(text="Think1", thought=True)],
                ),
                finish_reason=None,
            )
        ]
    )
    response2 = types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=Content(
                    role="model",
                    parts=[Part(text="Think2", thought=True)],
                ),
                finish_reason=None,
            )
        ]
    )
    response3 = types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=Content(
                    role="model",
                    parts=[Part.from_text(text="Answer.")],
                ),
                finish_reason=types.FinishReason.STOP,
            )
        ]
    )

    async def mock_coro():
      return MockAsyncIterator([response1, response2, response3])

    mock_client.aio.models.generate_content_stream.return_value = mock_coro()

    responses = [
        resp
        async for resp in gemini_llm.generate_content_async(
            llm_request, stream=True
        )
    ]

    assert len(responses) == 4
    assert responses[0].partial is True
    assert responses[1].partial is True
    assert responses[2].partial is True
    assert responses[3].content.parts[0].text == "Think1Think2"
    assert responses[3].content.parts[0].thought is True
    assert responses[3].content.parts[1].text == "Answer."
    mock_client.aio.models.generate_content_stream.assert_called_once()


@pytest.mark.parametrize("automatic_continuation", [None, False])
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.asyncio
async def test_generate_content_async_leaves_continuation_to_sdk(
    stream, automatic_continuation, gemini_llm, llm_request
):
  llm_request.config.automatic_continuation = automatic_continuation
  paused = types.GenerateContentResponse(
      candidates=[
          types.Candidate(
              content=Content(
                  role="model", parts=[Part.from_text(text="The answer is")]
              ),
              finish_reason=types.FinishReason.CONTINUATION,
              continuation_token=b"state",
          )
      ]
  )
  with mock.patch.object(gemini_llm, "api_client") as mock_client:
    mock_client.aio.models.generate_content = AsyncMock(return_value=paused)
    mock_client.aio.models.generate_content_stream = AsyncMock(
        return_value=MockAsyncIterator([paused])
    )

    responses = [
        resp
        async for resp in gemini_llm.generate_content_async(
            llm_request, stream=stream
        )
    ]

  sdk_call = (
      mock_client.aio.models.generate_content_stream
      if stream
      else mock_client.aio.models.generate_content
  )
  sdk_call.assert_called_once()
  assert (
      sdk_call.call_args.kwargs["config"].automatic_continuation
      is automatic_continuation
  )
  assert responses[-1].content.parts[0].text == "The answer is"
  assert responses[-1].finish_reason == types.FinishReason.CONTINUATION


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.asyncio
async def test_generate_content_async_resource_exhausted_error(
    stream, gemini_llm, llm_request
):
  with mock.patch.object(gemini_llm, "api_client") as mock_client:
    err = ClientError(code=429, response_json={})
    err.code = 429
    if stream:
      mock_client.aio.models.generate_content_stream.side_effect = err
    else:
      mock_client.aio.models.generate_content.side_effect = err

    with pytest.raises(_ResourceExhaustedError) as excinfo:
      responses = []
      async for resp in gemini_llm.generate_content_async(
          llm_request, stream=stream
      ):
        responses.append(resp)
    assert _RESOURCE_EXHAUSTED_POSSIBLE_FIX_MESSAGE in str(excinfo.value)
    assert excinfo.value.code == 429
    if stream:
      mock_client.aio.models.generate_content_stream.assert_called_once()
    else:
      mock_client.aio.models.generate_content.assert_called_once()


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.asyncio
async def test_generate_content_async_other_client_error(
    stream, gemini_llm, llm_request
):
  with mock.patch.object(gemini_llm, "api_client") as mock_client:
    err = ClientError(code=500, response_json={})
    err.code = 500
    if stream:
      mock_client.aio.models.generate_content_stream.side_effect = err
    else:
      mock_client.aio.models.generate_content.side_effect = err

    with pytest.raises(ClientError) as excinfo:
      responses = []
      async for resp in gemini_llm.generate_content_async(
          llm_request, stream=stream
      ):
        responses.append(resp)
    assert excinfo.value.code == 500
    assert not isinstance(excinfo.value, _ResourceExhaustedError)
    if stream:
      mock_client.aio.models.generate_content_stream.assert_called_once()
    else:
      mock_client.aio.models.generate_content.assert_called_once()


@pytest.mark.asyncio
async def test_connect(gemini_llm, llm_request):
  """Test that connect yields a GeminiLlmConnection wrapping the live session."""
  mock_live_session = mock.AsyncMock()

  # Patch the live API client boundary so the real connect() body runs.
  with mock.patch.object(gemini_llm, "_live_api_client") as mock_live_client:

    class MockLiveConnect:

      async def __aenter__(self):
        return mock_live_session

      async def __aexit__(self, *args):
        pass

    mock_live_client.aio.live.connect.return_value = MockLiveConnect()

    async with gemini_llm.connect(llm_request) as connection:
      mock_live_client.aio.live.connect.assert_called_once()
      call_args = mock_live_client.aio.live.connect.call_args
      assert call_args.kwargs["model"] == llm_request.model
      assert call_args.kwargs["config"] is llm_request.live_connect_config

      assert isinstance(connection, GeminiLlmConnection)
      assert connection._gemini_session is mock_live_session
      assert connection._api_backend == gemini_llm._api_backend
      assert connection._model_version == llm_request.model


@pytest.mark.asyncio
async def test_generate_content_async_with_custom_headers(
    gemini_llm, llm_request, generate_content_response
):
  """Test that tracking headers are updated when custom headers are provided."""
  # Add custom headers to the request config
  custom_headers = {"custom-header": "custom-value"}
  tracking_headers = get_tracking_headers()
  for key in tracking_headers:
    custom_headers[key] = "custom " + tracking_headers[key]
  llm_request.config.http_options = types.HttpOptions(headers=custom_headers)

  with mock.patch.object(gemini_llm, "api_client") as mock_client:
    # Create a mock coroutine that returns the generate_content_response
    async def mock_coro():
      return generate_content_response

    mock_client.aio.models.generate_content.return_value = mock_coro()

    responses = [
        resp
        async for resp in gemini_llm.generate_content_async(
            llm_request, stream=False
        )
    ]

    # Verify that the config passed to generate_content contains merged headers
    mock_client.aio.models.generate_content.assert_called_once()
    call_args = mock_client.aio.models.generate_content.call_args
    config_arg = call_args.kwargs["config"]

    for key, value in config_arg.http_options.headers.items():
      tracking_headers = get_tracking_headers()
      if key in tracking_headers:
        assert value == tracking_headers[key] + " custom"
      else:
        assert value == custom_headers[key]

    assert len(responses) == 1
    assert isinstance(responses[0], LlmResponse)


@pytest.mark.asyncio
async def test_generate_content_async_stream_with_custom_headers(
    gemini_llm, llm_request
):
  """Test that tracking headers are updated when custom headers are provided in streaming mode."""
  # Add custom headers to the request config
  custom_headers = {"custom-header": "custom-value"}
  llm_request.config.http_options = types.HttpOptions(headers=custom_headers)

  with mock.patch.object(gemini_llm, "api_client") as mock_client:
    mock_responses = [
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=Content(
                        role="model", parts=[Part.from_text(text="Hello")]
                    ),
                    finish_reason=types.FinishReason.STOP,
                )
            ]
        )
    ]

    async def mock_coro():
      return MockAsyncIterator(mock_responses)

    mock_client.aio.models.generate_content_stream.return_value = mock_coro()

    responses = [
        resp
        async for resp in gemini_llm.generate_content_async(
            llm_request, stream=True
        )
    ]

    # Verify that the config passed to generate_content_stream contains merged headers
    mock_client.aio.models.generate_content_stream.assert_called_once()
    call_args = mock_client.aio.models.generate_content_stream.call_args
    config_arg = call_args.kwargs["config"]

    expected_headers = custom_headers.copy()
    expected_headers.update(get_tracking_headers())
    assert config_arg.http_options.headers == expected_headers

    assert len(responses) == 2


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.asyncio
async def test_generate_content_async_patches_tracking_headers(
    stream, gemini_llm, llm_request, generate_content_response
):
  """Tests that tracking headers are added to the request config."""
  # Set the request's config.http_options to None.
  llm_request.config.http_options = None

  with mock.patch.object(gemini_llm, "api_client") as mock_client:
    if stream:
      # Create a mock coroutine that returns the mock_responses.
      async def mock_coro():
        return MockAsyncIterator([generate_content_response])

      # Mock for streaming response.
      mock_client.aio.models.generate_content_stream.return_value = mock_coro()
    else:
      # Create a mock coroutine that returns the generate_content_response.
      async def mock_coro():
        return generate_content_response

      # Mock for non-streaming response.
      mock_client.aio.models.generate_content.return_value = mock_coro()

    # Call the generate_content_async method.
    responses = [
        resp
        async for resp in gemini_llm.generate_content_async(
            llm_request, stream=stream
        )
    ]

    # Assert that the config passed to the generate_content or
    # generate_content_stream method contains the tracking headers.
    if stream:
      mock_client.aio.models.generate_content_stream.assert_called_once()
      call_args = mock_client.aio.models.generate_content_stream.call_args
    else:
      mock_client.aio.models.generate_content.assert_called_once()
      call_args = mock_client.aio.models.generate_content.call_args

    final_config = call_args.kwargs["config"]

    assert final_config is not None
    assert final_config.http_options is not None
    assert (
        final_config.http_options.headers["x-goog-api-client"]
        == get_tracking_headers()["x-goog-api-client"]
    )

    assert len(responses) == 2 if stream else 1


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.asyncio
async def test_generate_content_async_patches_api_version(
    stream, llm_request, generate_content_response
):
  gemini_llm = Gemini(
      model="gemini-2.5-flash",
      base_url="https://generativelanguage.googleapis.com/v1alpha",
  )
  llm_request.config.http_options = types.HttpOptions(
      headers={"custom-header": "custom-value"}
  )

  with mock.patch.object(gemini_llm, "api_client") as mock_client:
    if stream:

      async def mock_coro():
        return MockAsyncIterator([generate_content_response])

      mock_client.aio.models.generate_content_stream.return_value = mock_coro()
    else:

      async def mock_coro():
        return generate_content_response

      mock_client.aio.models.generate_content.return_value = mock_coro()

    responses = [
        resp
        async for resp in gemini_llm.generate_content_async(
            llm_request, stream=stream
        )
    ]

    if stream:
      call_args = mock_client.aio.models.generate_content_stream.call_args
    else:
      call_args = mock_client.aio.models.generate_content.call_args

    final_config = call_args.kwargs["config"]
    assert final_config.http_options.api_version == "v1alpha"
    assert len(responses) == 2 if stream else 1


@pytest.mark.asyncio
async def test_generate_content_async_patches_api_version_from_field(
    llm_request, generate_content_response
):
  """The configured api_version field is patched onto the request config."""
  gemini_llm = Gemini(model="gemini-2.5-flash", api_version="v1")
  llm_request.config.http_options = types.HttpOptions(
      headers={"custom-header": "custom-value"}
  )

  with mock.patch.object(gemini_llm, "api_client") as mock_client:

    async def mock_coro():
      return generate_content_response

    mock_client.aio.models.generate_content.return_value = mock_coro()

    _ = [
        resp
        async for resp in gemini_llm.generate_content_async(
            llm_request, stream=False
        )
    ]

    call_args = mock_client.aio.models.generate_content.call_args
    final_config = call_args.kwargs["config"]
    assert final_config.http_options.api_version == "v1"


@pytest.mark.asyncio
async def test_generate_content_async_does_not_override_request_api_version(
    llm_request, generate_content_response
):
  """Request-level api_version takes precedence over model-level configuration."""
  gemini_llm = Gemini(model="gemini-2.5-flash", api_version="v1")
  llm_request.config.http_options = types.HttpOptions(api_version="v2")

  with mock.patch.object(gemini_llm, "api_client") as mock_client:

    async def mock_coro():
      return generate_content_response

    mock_client.aio.models.generate_content.return_value = mock_coro()

    _ = [
        resp
        async for resp in gemini_llm.generate_content_async(
            llm_request, stream=False
        )
    ]

    call_args = mock_client.aio.models.generate_content.call_args
    final_config = call_args.kwargs["config"]
    assert final_config.http_options.api_version == "v2"


@pytest.mark.asyncio
async def test_generate_content_async_env_var_does_not_override_custom_client_api_version(
    llm_request, generate_content_response, monkeypatch
):
  """The GOOGLE_GENAI_API_VERSION env var does not override client-level custom configuration."""
  monkeypatch.setenv("GOOGLE_GENAI_API_VERSION", "env-version")
  gemini_llm = Gemini(model="gemini-2.5-flash")
  llm_request.config.http_options = types.HttpOptions()

  with mock.patch.object(gemini_llm, "api_client") as mock_client:

    async def mock_coro():
      return generate_content_response

    mock_client.aio.models.generate_content.return_value = mock_coro()

    _ = [
        resp
        async for resp in gemini_llm.generate_content_async(
            llm_request, stream=False
        )
    ]

    call_args = mock_client.aio.models.generate_content.call_args
    final_config = call_args.kwargs["config"]
    assert final_config.http_options.api_version is None


def test_live_api_version_vertex_ai(gemini_llm):
  """Test that _live_api_version returns 'v1beta1' for Vertex AI backend."""
  with mock.patch.object(
      gemini_llm, "_api_backend", GoogleLLMVariant.VERTEX_AI
  ):
    assert gemini_llm._live_api_version == "v1beta1"


def test_live_api_version_ignores_configured_field():
  """Test that _live_api_version ignores the configured api_version field."""
  gemini_llm = Gemini(model="gemini-2.5-flash", api_version="v1")

  with mock.patch.object(
      gemini_llm, "_api_backend", GoogleLLMVariant.VERTEX_AI
  ):
    assert gemini_llm._live_api_version == "v1beta1"


def test_live_api_client_ignores_configured_field():
  """Test that _live_api_client http_options ignores the api_version field."""
  gemini_llm = Gemini(model="gemini-2.5-flash", api_version="v1")

  with mock.patch.object(
      gemini_llm, "_api_backend", GoogleLLMVariant.VERTEX_AI
  ):
    client = gemini_llm._live_api_client

    assert client._api_client._http_options.api_version == "v1beta1"


def test_live_api_version_uses_google_base_url_version():
  gemini_llm = Gemini(
      model="gemini-2.5-flash",
      base_url="https://generativelanguage.googleapis.com/v1alpha",
  )

  assert gemini_llm._live_api_version == "v1alpha"


def test_live_api_version_gemini_api(gemini_llm):
  """Test that _live_api_version returns 'v1alpha' for Gemini API backend."""
  with mock.patch.object(
      gemini_llm, "_api_backend", GoogleLLMVariant.GEMINI_API
  ):
    assert gemini_llm._live_api_version == "v1alpha"


@pytest.mark.parametrize(
    "base_url, expected_base_url",
    [
        (
            "https://generativelanguage.googleapis.com/v1alpha",
            "https://generativelanguage.googleapis.com/",
        ),
        (
            "https://generativelanguage.mtls.googleapis.com/v1alpha",
            "https://generativelanguage.mtls.googleapis.com/",
        ),
    ],
)
def test_live_api_client_uses_api_version_from_google_base_url(
    base_url, expected_base_url
):
  gemini_llm = Gemini(
      model="gemini-2.5-flash",
      base_url=base_url,
  )

  client = gemini_llm._live_api_client
  http_options = client._api_client._http_options

  assert http_options.base_url == expected_base_url
  assert http_options.api_version == "v1alpha"


def test_live_api_client_properties(gemini_llm):
  """Test that _live_api_client is properly configured with tracking headers and API version."""
  with mock.patch.object(
      gemini_llm, "_api_backend", GoogleLLMVariant.VERTEX_AI
  ):
    client = gemini_llm._live_api_client

    # Verify that the client has the correct headers and API version
    http_options = client._api_client._http_options
    assert http_options.api_version == "v1beta1"

    # Check that tracking headers are included
    tracking_headers = get_tracking_headers()
    for key, value in tracking_headers.items():
      assert key in http_options.headers
      assert value in http_options.headers[key]


class _NoRuntimeTagGemini(Gemini):
  """A Gemini subclass that sends to a non-Google endpoint."""

  def _exclude_runtime_tag(self) -> bool:
    return True


_UNTAGGED_TOKEN = f"google-adk/{adk_version.__version__}"


def _assert_untagged(headers):
  assert headers["user-agent"].split()[0] == _UNTAGGED_TOKEN
  assert headers["x-goog-api-client"].split()[0] == _UNTAGGED_TOKEN


def test_exclude_runtime_tag_hook_covers_client_headers(monkeypatch):
  """_tracking_headers and _with_adk_http_options honor the hook."""
  monkeypatch.setenv(_AGENT_ENGINE_TELEMETRY_ENV_VARIABLE_NAME, "engine-id")
  gemini = _NoRuntimeTagGemini(model="gemini-2.5-flash")

  _assert_untagged(gemini._tracking_headers())
  merged = gemini._with_adk_http_options(
      types.HttpOptions(headers={"x-custom": "v"}),
      types.HttpOptions(headers=gemini._tracking_headers()),
  )
  _assert_untagged(merged.headers)


class _MockLiveConnect:

  async def __aenter__(self):
    return mock.AsyncMock()

  async def __aexit__(self, *args):
    pass


@pytest.mark.asyncio
async def test_connect_caller_client_sends_tracking_headers(llm_request):
  """A client ADK did not build gets ADK's tracking headers per session."""
  mock_client = mock.MagicMock(spec=Client)
  mock_client.aio.live.connect.return_value = _MockLiveConnect()
  gemini = Gemini(model="gemini-2.5-flash", client=mock_client)
  llm_request.live_connect_config = types.LiveConnectConfig()

  async with gemini.connect(llm_request):
    config = mock_client.aio.live.connect.call_args.kwargs["config"]
  mock_client.aio.live.connect.return_value = _MockLiveConnect()
  async with gemini.connect(llm_request):
    reconnect_config = mock_client.aio.live.connect.call_args.kwargs["config"]

  assert config.http_options.headers == get_tracking_headers()
  assert reconnect_config.http_options.headers == get_tracking_headers()
  assert llm_request.live_connect_config.http_options is None


@pytest.mark.asyncio
async def test_connect_merges_tracking_headers_into_live_http_options(
    gemini_llm, llm_request
):
  """Caller http_options are sent with ADK's tracking tags put first."""
  caller_http_options = types.HttpOptions(
      api_version="v1alpha",
      headers={"x-custom": "v", "X-Goog-Api-Client": "my-app/1.0"},
  )
  llm_request.live_connect_config = types.LiveConnectConfig(
      http_options=caller_http_options
  )

  with mock.patch.object(gemini_llm, "_live_api_client") as mock_live_client:
    mock_live_client.aio.live.connect.return_value = _MockLiveConnect()
    async with gemini_llm.connect(llm_request):
      config = mock_live_client.aio.live.connect.call_args.kwargs["config"]

  adk_value = get_tracking_headers()["x-goog-api-client"]
  assert config.http_options.api_version == "v1alpha"
  assert config.http_options.headers == {
      "x-custom": "v",
      "x-goog-api-client": f"{adk_value} my-app/1.0",
      "user-agent": adk_value,
  }
  assert caller_http_options.headers == {
      "x-custom": "v",
      "X-Goog-Api-Client": "my-app/1.0",
  }


@pytest.mark.asyncio
async def test_connect_debug_log_omits_live_http_options(
    gemini_llm, llm_request, caplog
):
  """Caller http_options headers can hold credentials, so they are not logged."""
  llm_request.live_connect_config = types.LiveConnectConfig(
      http_options=types.HttpOptions(
          headers={"Authorization": "Bearer secret-token"}
      )
  )

  with mock.patch.object(gemini_llm, "_live_api_client") as mock_live_client:
    mock_live_client.aio.live.connect.return_value = _MockLiveConnect()
    with caplog.at_level(logging.DEBUG, logger="google_adk"):
      async with gemini_llm.connect(llm_request):
        pass

  assert "Live connect config" in caplog.text
  assert "secret-token" not in caplog.text


@pytest.mark.asyncio
async def test_connect_caller_client_handshake_carries_tracking_headers(
    llm_request,
):
  """The live WebSocket handshake of a caller-built client is tagged once."""
  client = Client(
      api_key="test-api-key",
      http_options=types.HttpOptions(headers={"user-agent": "my-app/1.0"}),
  )
  gemini = Gemini(model="gemini-2.5-flash", client=client)
  llm_request.live_connect_config = types.LiveConnectConfig()
  handshake_headers = {}

  def record_handshake(uri, additional_headers=None, **kwargs):
    del uri, kwargs  # Unused.
    handshake_headers.update(additional_headers)
    raise ConnectionError("live handshake recorded")

  with mock.patch("google.genai.live.ws_connect", record_handshake):
    with pytest.raises(ConnectionError):
      async with gemini.connect(llm_request):
        pass

  adk_label = f"google-adk/{adk_version.__version__}"
  for name in ("x-goog-api-client", "user-agent"):
    tags = handshake_headers[name].split(" ")
    assert tags.count(adk_label) == 1, handshake_headers[name]
    assert tags[0].startswith("google-genai-sdk/"), handshake_headers[name]


@pytest.mark.asyncio
async def test_connect_without_custom_headers(gemini_llm, llm_request):
  """Test that connect method works properly when no custom headers are provided."""
  # Setup request with live connect config but no custom headers
  llm_request.live_connect_config = types.LiveConnectConfig()

  mock_live_session = mock.AsyncMock()

  with mock.patch.object(gemini_llm, "_live_api_client") as mock_live_client:

    class MockLiveConnect:

      async def __aenter__(self):
        return mock_live_session

      async def __aexit__(self, *args):
        pass

    mock_live_client.aio.live.connect.return_value = MockLiveConnect()

    with mock.patch(
        "google.adk.models.google_llm.GeminiLlmConnection"
    ) as MockGeminiLlmConnection:
      async with gemini_llm.connect(llm_request):
        # Verify that the connect method was called with the right config
        mock_live_client.aio.live.connect.assert_called_once()
        call_args = mock_live_client.aio.live.connect.call_args
        config_arg = call_args.kwargs["config"]

        # Verify that http_options remains None since no custom headers were provided
        assert config_arg.http_options is None

        # Verify that system instruction and tools were still set
        assert config_arg.system_instruction is not None
        assert config_arg.tools == llm_request.config.tools

        MockGeminiLlmConnection.assert_called_once_with(
            mock_live_session,
            api_backend=gemini_llm._api_backend,
            model_version=llm_request.model,
        )


@pytest.mark.asyncio
async def test_connect_forwards_thinking_config(gemini_llm, llm_request):
  """Test that live sessions keep the request thinking_config."""
  thinking_config = types.ThinkingConfig(thinking_budget=128)
  llm_request.config.thinking_config = thinking_config
  llm_request.live_connect_config = types.LiveConnectConfig()

  mock_live_session = mock.AsyncMock()

  with mock.patch.object(gemini_llm, "_live_api_client") as mock_live_client:

    class MockLiveConnect:

      async def __aenter__(self):
        return mock_live_session

      async def __aexit__(self, *args):
        pass

    mock_live_client.aio.live.connect.return_value = MockLiveConnect()

    async with gemini_llm.connect(llm_request) as connection:
      mock_live_client.aio.live.connect.assert_called_once()
      call_args = mock_live_client.aio.live.connect.call_args
      config_arg = call_args.kwargs["config"]

      assert config_arg.thinking_config == thinking_config
      assert isinstance(connection, GeminiLlmConnection)


@pytest.mark.asyncio
async def test_connect_forwards_safety_settings(gemini_llm, llm_request):
  """Live sessions receive safety_settings from generate_content_config."""
  safety_settings = [
      types.SafetySetting(
          category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
          threshold=types.HarmBlockThreshold.BLOCK_LOW_AND_ABOVE,
      ),
      types.SafetySetting(
          category=types.HarmCategory.HARM_CATEGORY_HARASSMENT,
          threshold=types.HarmBlockThreshold.BLOCK_ONLY_HIGH,
      ),
  ]
  llm_request.config.safety_settings = safety_settings
  llm_request.live_connect_config = types.LiveConnectConfig()

  mock_live_session = mock.AsyncMock()

  with mock.patch.object(gemini_llm, "_live_api_client") as mock_live_client:

    class MockLiveConnect:

      async def __aenter__(self):
        return mock_live_session

      async def __aexit__(self, *args):
        pass

    mock_live_client.aio.live.connect.return_value = MockLiveConnect()

    async with gemini_llm.connect(llm_request) as connection:
      mock_live_client.aio.live.connect.assert_called_once()
      config_arg = mock_live_client.aio.live.connect.call_args.kwargs["config"]

      assert config_arg.safety_settings == safety_settings
      assert isinstance(connection, GeminiLlmConnection)


@pytest.mark.asyncio
async def test_connect_keeps_existing_live_safety_settings(
    gemini_llm, llm_request
):
  """An explicit live_connect_config.safety_settings is not overwritten."""
  live_safety_settings = [
      types.SafetySetting(
          category=types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
          threshold=types.HarmBlockThreshold.BLOCK_NONE,
      ),
  ]
  llm_request.config.safety_settings = [
      types.SafetySetting(
          category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
          threshold=types.HarmBlockThreshold.BLOCK_LOW_AND_ABOVE,
      ),
  ]
  llm_request.live_connect_config = types.LiveConnectConfig(
      safety_settings=live_safety_settings
  )

  mock_live_session = mock.AsyncMock()

  with mock.patch.object(gemini_llm, "_live_api_client") as mock_live_client:

    class MockLiveConnect:

      async def __aenter__(self):
        return mock_live_session

      async def __aexit__(self, *args):
        pass

    mock_live_client.aio.live.connect.return_value = MockLiveConnect()

    async with gemini_llm.connect(llm_request):
      config_arg = mock_live_client.aio.live.connect.call_args.kwargs["config"]

      assert config_arg.safety_settings == live_safety_settings


@pytest.mark.asyncio
async def test_connect_keeps_empty_live_safety_settings(
    gemini_llm, llm_request
):
  """An explicit empty live_connect_config.safety_settings is not overwritten.

  An empty list means "send no safety settings" and is distinct from None,
  which means "not configured here".
  """
  llm_request.config.safety_settings = [
      types.SafetySetting(
          category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
          threshold=types.HarmBlockThreshold.BLOCK_LOW_AND_ABOVE,
      ),
  ]
  llm_request.live_connect_config = types.LiveConnectConfig(safety_settings=[])

  mock_live_session = mock.AsyncMock()

  with mock.patch.object(gemini_llm, "_live_api_client") as mock_live_client:

    class MockLiveConnect:

      async def __aenter__(self):
        return mock_live_session

      async def __aexit__(self, *args):
        pass

    mock_live_client.aio.live.connect.return_value = MockLiveConnect()

    async with gemini_llm.connect(llm_request):
      config_arg = mock_live_client.aio.live.connect.call_args.kwargs["config"]

      assert config_arg.safety_settings is not None
      assert len(config_arg.safety_settings) == 0


@pytest.mark.asyncio
async def test_connect_safety_settings_remain_none_when_unset(
    gemini_llm, llm_request
):
  """No safety_settings anywhere leaves the live config untouched."""
  llm_request.live_connect_config = types.LiveConnectConfig()

  mock_live_session = mock.AsyncMock()

  with mock.patch.object(gemini_llm, "_live_api_client") as mock_live_client:

    class MockLiveConnect:

      async def __aenter__(self):
        return mock_live_session

      async def __aexit__(self, *args):
        pass

    mock_live_client.aio.live.connect.return_value = MockLiveConnect()

    async with gemini_llm.connect(llm_request):
      config_arg = mock_live_client.aio.live.connect.call_args.kwargs["config"]

      assert config_arg.safety_settings is None


@pytest.mark.parametrize(
    (
        "api_backend, "
        "expected_file_display_name, "
        "expected_inline_display_name, "
        "expected_labels"
    ),
    [
        (
            GoogleLLMVariant.GEMINI_API,
            None,
            None,
            None,
        ),
        (
            GoogleLLMVariant.VERTEX_AI,
            "My Test PDF",
            "My Test Image",
            {"key": "value"},
        ),
    ],
)
@pytest.mark.asyncio
async def test_preprocess_request_handles_backend_specific_fields(
    gemini_llm: Gemini,
    api_backend: GoogleLLMVariant,
    expected_file_display_name: str | None,
    expected_inline_display_name: str | None,
    expected_labels: str | None,
):
  """Tests that _preprocess_request correctly sanitizes fields based on the API backend.

  - For GEMINI_API, it should remove 'display_name' from file/inline data
    and remove 'labels' from the config.
  - For VERTEX_AI, it should leave these fields untouched.
  """
  # Arrange: Create a request with fields that need to be preprocessed.
  llm_request_with_files = LlmRequest(
      model="gemini-2.5-flash",
      contents=[
          Content(
              role="user",
              parts=[
                  Part(
                      file_data=types.FileData(
                          file_uri="gs://bucket/file.pdf",
                          mime_type="application/pdf",
                          display_name="My Test PDF",
                      )
                  ),
                  Part(
                      inline_data=types.Blob(
                          data=b"some_bytes",
                          mime_type="image/png",
                          display_name="My Test Image",
                      )
                  ),
              ],
          )
      ],
      config=types.GenerateContentConfig(labels={"key": "value"}),
  )

  # Mock the _api_backend property to control the test scenario
  with mock.patch.object(
      Gemini, "_api_backend", new_callable=mock.PropertyMock
  ) as mock_backend:
    mock_backend.return_value = api_backend

    # Act: Run the preprocessing method
    await gemini_llm._preprocess_request(llm_request_with_files)

    # Assert: Check if the fields were correctly processed
    file_part = llm_request_with_files.contents[0].parts[0]
    inline_part = llm_request_with_files.contents[0].parts[1]

    assert file_part.file_data.display_name == expected_file_display_name
    assert inline_part.inline_data.display_name == expected_inline_display_name
    assert llm_request_with_files.config.labels == expected_labels


@pytest.mark.asyncio
async def test_preprocess_request_converts_inline_data_safely():
  """Tests that _preprocess_request uses as_safe_part_for_llm to sanitize inline data."""
  with mock.patch.object(
      load_artifacts_tool, "as_safe_part_for_llm", autospec=True
  ) as mock_safe_part:
    # Arrange
    mock_safe_part.return_value = Part.from_text(text="safe_text")
    my_gemini_llm = Gemini(model="gemini-2.5-flash")

    my_llm_request = LlmRequest(
        model="gemini-2.5-flash",
        contents=[
            Content(
                role="user",
                parts=[
                    Part(
                        inline_data=types.Blob(
                            data=b"some bytes",
                            mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        )
                    )
                ],
            )
        ],
    )

    # Act
    await my_gemini_llm._preprocess_request(my_llm_request)  # pylint: disable=protected-access

    # Assert
    mock_safe_part.assert_called_once()
    assert mock_safe_part.call_args[0][1] == "inline-file"
    assert my_llm_request.contents[0].parts[0].text == "safe_text"


_FUNCTION_TOOL = types.Tool(
    function_declarations=[types.FunctionDeclaration(name="get_weather")]
)
_GOOGLE_SEARCH_TOOL = types.Tool(google_search=types.GoogleSearch())


async def _config_sent_to_model(
    model: str,
    tools: list[types.Tool],
    *,
    vertexai: bool = False,
    tool_config: types.ToolConfig | dict[str, object] | None = None,
    use_interactions_api: bool = False,
) -> types.GenerateContentConfig:
  """Sends one request through Gemini and returns the config the SDK got."""
  gemini = Gemini(
      model=model,
      use_interactions_api=use_interactions_api,
      client=Client(vertexai=vertexai, api_key="test-key"),
  )
  llm_request = LlmRequest(
      model=model,
      contents=[Content(role="user", parts=[Part.from_text(text="Hello")])],
      config=types.GenerateContentConfig(tools=tools),
  )
  if tool_config is not None:
    llm_request.config.tool_config = tool_config  # type: ignore[assignment]
  if use_interactions_api:
    await gemini._preprocess_request(llm_request)
    return llm_request.config
  with mock.patch.object(
      gemini.api_client.aio.models, "generate_content", autospec=True
  ) as generate_content:
    generate_content.return_value = types.GenerateContentResponse()
    async for _ in gemini.generate_content_async(llm_request):
      pass
  return generate_content.call_args.kwargs["config"]


@pytest.mark.parametrize(
    ("model", "server_side_tool"),
    [
        pytest.param(
            "gemini-3-flash-preview", _GOOGLE_SEARCH_TOOL, id="google_search"
        ),
        pytest.param(
            "gemini-3-flash-preview",
            types.Tool(url_context=types.UrlContext()),
            id="url_context",
        ),
        pytest.param(
            "gemini-3-flash-preview",
            types.Tool(code_execution=types.ToolCodeExecution()),
            id="code_execution",
        ),
        pytest.param(
            "gemini-3-flash-preview",
            types.Tool(google_maps=types.GoogleMaps()),
            id="google_maps",
        ),
        pytest.param(
            "gemini-3-flash-preview",
            types.Tool(
                file_search=types.FileSearch(
                    file_search_store_names=["fileSearchStores/test"]
                )
            ),
            id="file_search",
        ),
        pytest.param("gemini-4-custom", _GOOGLE_SEARCH_TOOL, id="gemini_4"),
        pytest.param(
            "gemini-flash-latest", _GOOGLE_SEARCH_TOOL, id="latest_alias"
        ),
        pytest.param(
            "models/gemini-3.1-pro-preview",
            _GOOGLE_SEARCH_TOOL,
            id="models_prefix",
        ),
        pytest.param("gemma-4-31b-it", _GOOGLE_SEARCH_TOOL, id="gemma_4"),
    ],
)
@pytest.mark.asyncio
async def test_generate_content_async_enables_server_side_tool_invocations(
    model: str, server_side_tool: types.Tool
):
  """Enables server-side tool invocations for mixed tools on Gemini API."""
  config = await _config_sent_to_model(
      model, [server_side_tool, _FUNCTION_TOOL]
  )

  assert config.tool_config == types.ToolConfig(
      include_server_side_tool_invocations=True
  )


@pytest.mark.parametrize(
    ("model", "vertexai", "tools", "tool_config", "use_interactions_api"),
    [
        pytest.param(
            "gemini-3-flash-preview",
            True,
            [_GOOGLE_SEARCH_TOOL, _FUNCTION_TOOL],
            None,
            False,
            id="vertex_ai",
        ),
        pytest.param(
            "gemini-2.5-flash",
            False,
            [_GOOGLE_SEARCH_TOOL, _FUNCTION_TOOL],
            None,
            False,
            id="gemini_2",
        ),
        pytest.param(
            "models/gemini-2.5-flash",
            False,
            [_GOOGLE_SEARCH_TOOL, _FUNCTION_TOOL],
            None,
            False,
            id="gemini_2_models_prefix",
        ),
        pytest.param(
            "gemini-2.0rc1-flash",
            False,
            [_GOOGLE_SEARCH_TOOL, _FUNCTION_TOOL],
            None,
            False,
            id="gemini_2_prerelease",
        ),
        pytest.param(
            "gemini-live-2.5-flash-native-audio",
            False,
            [_GOOGLE_SEARCH_TOOL, _FUNCTION_TOOL],
            None,
            False,
            id="gemini_2_version_after_live",
        ),
        pytest.param(
            "gemini-3-flash-preview",
            False,
            [_GOOGLE_SEARCH_TOOL],
            None,
            False,
            id="built_in_tool_only",
        ),
        pytest.param(
            "gemini-3-flash-preview",
            False,
            [_FUNCTION_TOOL],
            None,
            False,
            id="function_tool_only",
        ),
        pytest.param(
            "gemini-3-flash-preview",
            False,
            [_GOOGLE_SEARCH_TOOL, _FUNCTION_TOOL],
            types.ToolConfig(include_server_side_tool_invocations=False),
            False,
            id="explicitly_disabled",
        ),
        pytest.param(
            "gemini-4-custom",
            False,
            [_GOOGLE_SEARCH_TOOL, _FUNCTION_TOOL],
            None,
            True,
            id="interactions_api",
        ),
    ],
)
@pytest.mark.asyncio
async def test_generate_content_async_leaves_tool_config_unchanged(
    model: str,
    vertexai: bool,
    tools: list[types.Tool],
    tool_config: types.ToolConfig | None,
    use_interactions_api: bool,
):
  """Leaves tool_config unchanged when auto-enabling does not apply."""
  config = await _config_sent_to_model(
      model,
      tools,
      vertexai=vertexai,
      tool_config=tool_config,
      use_interactions_api=use_interactions_api,
  )

  assert config.tool_config == tool_config


@pytest.mark.asyncio
async def test_generate_content_async_copies_tool_config_for_mixed_tools():
  """Copies caller ToolConfig before setting server-side tool invocations."""
  function_calling_config = types.FunctionCallingConfig(
      mode=types.FunctionCallingConfigMode.VALIDATED
  )
  tool_config = types.ToolConfig(
      function_calling_config=function_calling_config
  )

  config = await _config_sent_to_model(
      "gemini-3-flash-preview",
      [_GOOGLE_SEARCH_TOOL, _FUNCTION_TOOL],
      tool_config=tool_config,
  )

  assert config.tool_config == types.ToolConfig(
      function_calling_config=function_calling_config,
      include_server_side_tool_invocations=True,
  )
  assert tool_config.include_server_side_tool_invocations is None


@pytest.mark.asyncio
async def test_generate_content_async_handles_dict_tool_config():
  """Handles dict tool_config without mutating caller or explicit False."""
  caller_cfg = {"function_calling_config": {"mode": "VALIDATED"}}
  config = await _config_sent_to_model(
      "gemini-4-custom",
      [_GOOGLE_SEARCH_TOOL, _FUNCTION_TOOL],
      tool_config=caller_cfg,
  )
  assert config.tool_config == {
      "function_calling_config": {"mode": "VALIDATED"},
      "include_server_side_tool_invocations": True,
  }
  assert "include_server_side_tool_invocations" not in caller_cfg

  for key in (
      "includeServerSideToolInvocations",
      "include_server_side_tool_invocations",
  ):
    config_off = await _config_sent_to_model(
        "gemini-4-custom",
        [_GOOGLE_SEARCH_TOOL, _FUNCTION_TOOL],
        tool_config={key: False},
    )
    assert config_off.tool_config == {key: False}


@pytest.mark.asyncio
async def test_generate_content_async_stream_keeps_server_side_tool_parts():
  """Keeps server-side tool parts when streaming mixed-tool responses."""
  parts = [
      Part(
          tool_call=types.ToolCall(
              id="tc1",
              tool_type=types.ToolType.GOOGLE_SEARCH_WEB,
              args={"queries": ["weather in Paris"]},
          ),
          thought_signature=b"call-signature",
      ),
      Part(
          tool_response=types.ToolResponse(
              id="tc1",
              tool_type=types.ToolType.GOOGLE_SEARCH_WEB,
              response={"search_suggestions": "<div></div>"},
          ),
          thought_signature=b"response-signature",
      ),
      Part(
          function_call=types.FunctionCall(
              id="fc1", name="get_weather", args={"city": "Paris"}
          ),
          thought_signature=b"function-signature",
      ),
  ]
  gemini = Gemini(
      model="gemini-3-flash-preview",
      client=Client(api_key="test-key"),
  )
  llm_request = LlmRequest(
      model="gemini-3-flash-preview",
      contents=[Content(role="user", parts=[Part.from_text(text="Hello")])],
      config=types.GenerateContentConfig(
          tools=[_GOOGLE_SEARCH_TOOL, _FUNCTION_TOOL]
      ),
  )
  chunks = [
      types.GenerateContentResponse(
          candidates=[
              types.Candidate(
                  content=Content(role="model", parts=[part]),
                  finish_reason=(
                      types.FinishReason.STOP if part is parts[-1] else None
                  ),
              )
          ]
      )
      for part in parts
  ]

  with mock.patch.object(
      gemini.api_client.aio.models, "generate_content_stream", autospec=True
  ) as generate_content_stream:
    generate_content_stream.return_value = MockAsyncIterator(chunks)
    responses = [
        response
        async for response in gemini.generate_content_async(
            llm_request, stream=True
        )
    ]

  assert generate_content_stream.call_args.kwargs["config"].tool_config == (
      types.ToolConfig(include_server_side_tool_invocations=True)
  )
  assert responses[-1].partial is False
  assert responses[-1].content.parts == parts


@pytest.mark.asyncio
async def test_generate_content_async_stream_drops_empty_text_after_function_call(
    llm_request,
):
  """An empty closing text chunk adds no part to the final response."""
  gemini = Gemini(model="gemini-2.5-flash")
  call = Part(
      function_call=types.FunctionCall(
          name="get_weather", args={"city": "Paris"}, id="call-1"
      )
  )
  chunks = [
      types.GenerateContentResponse(
          candidates=[
              types.Candidate(content=Content(role="model", parts=[call]))
          ]
      ),
      types.GenerateContentResponse(
          candidates=[
              types.Candidate(
                  content=Content(role="model", parts=[Part(text="")]),
                  finish_reason=types.FinishReason.STOP,
              )
          ]
      ),
  ]

  with mock.patch.object(
      gemini.api_client.aio.models, "generate_content_stream", autospec=True
  ) as generate_content_stream:
    generate_content_stream.return_value = MockAsyncIterator(chunks)
    responses = [
        response
        async for response in gemini.generate_content_async(
            llm_request, stream=True
        )
    ]

  assert not responses[-1].partial
  assert responses[-1].finish_reason == types.FinishReason.STOP
  assert responses[-1].content.parts == [call]


@pytest.mark.asyncio
async def test_generate_content_async_stream_aggregated_content_regardless_of_finish_reason():
  """Test that aggregated content is generated regardless of finish_reason."""
  gemini_llm = Gemini(model="gemini-2.5-flash")
  llm_request = LlmRequest(
      model="gemini-2.5-flash",
      contents=[Content(role="user", parts=[Part.from_text(text="Hello")])],
      config=types.GenerateContentConfig(
          temperature=0.1,
          response_modalities=[types.Modality.TEXT],
          system_instruction="You are a helpful assistant",
      ),
  )

  with mock.patch.object(gemini_llm, "api_client") as mock_client:
    # Test with different finish reasons
    test_cases = [
        types.FinishReason.MAX_TOKENS,
        types.FinishReason.SAFETY,
        types.FinishReason.RECITATION,
        types.FinishReason.OTHER,
    ]

    for finish_reason in test_cases:
      mock_responses = [
          types.GenerateContentResponse(
              candidates=[
                  types.Candidate(
                      content=Content(
                          role="model", parts=[Part.from_text(text="Hello")]
                      ),
                      finish_reason=None,
                  )
              ]
          ),
          types.GenerateContentResponse(
              candidates=[
                  types.Candidate(
                      content=Content(
                          role="model", parts=[Part.from_text(text=" world")]
                      ),
                      finish_reason=finish_reason,
                      finish_message=f"Finished with {finish_reason}",
                  )
              ]
          ),
      ]

      async def mock_coro():
        return MockAsyncIterator(mock_responses)

      mock_client.aio.models.generate_content_stream.return_value = mock_coro()

      responses = [
          resp
          async for resp in gemini_llm.generate_content_async(
              llm_request, stream=True
          )
      ]

      # Should have 3 responses: 2 partial and 1 final aggregated
      assert len(responses) == 3
      assert responses[0].partial is True
      assert responses[1].partial is True

      # Final response should have aggregated content with error info
      final_response = responses[2]
      assert final_response.content.parts[0].text == "Hello world"
      # After the code changes, error_code and error_message are set for non-STOP finish reasons
      assert final_response.error_code == finish_reason
      assert final_response.error_message == f"Finished with {finish_reason}"


@pytest.mark.asyncio
async def test_generate_content_async_stream_with_thought_and_text_error_handling():
  """Test that aggregated content with thought and text preserves error information."""
  gemini_llm = Gemini(model="gemini-2.5-flash")
  llm_request = LlmRequest(
      model="gemini-2.5-flash",
      contents=[Content(role="user", parts=[Part.from_text(text="Hello")])],
      config=types.GenerateContentConfig(
          temperature=0.1,
          response_modalities=[types.Modality.TEXT],
          system_instruction="You are a helpful assistant",
      ),
  )

  with mock.patch.object(gemini_llm, "api_client") as mock_client:
    mock_responses = [
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=Content(
                        role="model", parts=[Part(text="Think1", thought=True)]
                    ),
                    finish_reason=None,
                )
            ]
        ),
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=Content(
                        role="model", parts=[Part.from_text(text="Answer")]
                    ),
                    finish_reason=types.FinishReason.MAX_TOKENS,
                    finish_message="Maximum tokens reached",
                )
            ]
        ),
    ]

    async def mock_coro():
      return MockAsyncIterator(mock_responses)

    mock_client.aio.models.generate_content_stream.return_value = mock_coro()

    responses = [
        resp
        async for resp in gemini_llm.generate_content_async(
            llm_request, stream=True
        )
    ]

    # Should have 3 responses: 2 partial and 1 final aggregated
    assert len(responses) == 3
    assert responses[0].partial is True
    assert responses[1].partial is True

    # Final response should have aggregated content with both thought and text
    final_response = responses[2]
    assert len(final_response.content.parts) == 2
    assert final_response.content.parts[0].text == "Think1"
    assert final_response.content.parts[0].thought is True
    assert final_response.content.parts[1].text == "Answer"
    # After the code changes, error_code and error_message are set for non-STOP finish reasons
    assert final_response.error_code == types.FinishReason.MAX_TOKENS
    assert final_response.error_message == "Maximum tokens reached"


@pytest.mark.asyncio
async def test_generate_content_async_stream_error_info_none_for_stop_finish_reason():
  """Test that error_code and error_message are None when finish_reason is STOP."""
  gemini_llm = Gemini(model="gemini-2.5-flash")
  llm_request = LlmRequest(
      model="gemini-2.5-flash",
      contents=[Content(role="user", parts=[Part.from_text(text="Hello")])],
      config=types.GenerateContentConfig(
          temperature=0.1,
          response_modalities=[types.Modality.TEXT],
          system_instruction="You are a helpful assistant",
      ),
  )

  with mock.patch.object(gemini_llm, "api_client") as mock_client:
    mock_responses = [
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=Content(
                        role="model", parts=[Part.from_text(text="Hello")]
                    ),
                    finish_reason=None,
                )
            ]
        ),
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=Content(
                        role="model", parts=[Part.from_text(text=" world")]
                    ),
                    finish_reason=types.FinishReason.STOP,
                    finish_message="Successfully completed",
                )
            ]
        ),
    ]

    async def mock_coro():
      return MockAsyncIterator(mock_responses)

    mock_client.aio.models.generate_content_stream.return_value = mock_coro()

    responses = [
        resp
        async for resp in gemini_llm.generate_content_async(
            llm_request, stream=True
        )
    ]

    # Should have 3 responses: 2 partial and 1 final aggregated
    assert len(responses) == 3
    assert responses[0].partial is True
    assert responses[1].partial is True

    # Final response should have aggregated content with error info None for STOP finish reason
    final_response = responses[2]
    assert final_response.content.parts[0].text == "Hello world"
    assert final_response.error_code is None
    assert final_response.error_message is None


@pytest.mark.asyncio
async def test_generate_content_async_stream_error_info_set_for_non_stop_finish_reason():
  """Test that error_code and error_message are set for non-STOP finish reasons."""
  gemini_llm = Gemini(model="gemini-2.5-flash")
  llm_request = LlmRequest(
      model="gemini-2.5-flash",
      contents=[Content(role="user", parts=[Part.from_text(text="Hello")])],
      config=types.GenerateContentConfig(
          temperature=0.1,
          response_modalities=[types.Modality.TEXT],
          system_instruction="You are a helpful assistant",
      ),
  )

  with mock.patch.object(gemini_llm, "api_client") as mock_client:
    mock_responses = [
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=Content(
                        role="model", parts=[Part.from_text(text="Hello")]
                    ),
                    finish_reason=None,
                )
            ]
        ),
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=Content(
                        role="model", parts=[Part.from_text(text=" world")]
                    ),
                    finish_reason=types.FinishReason.MAX_TOKENS,
                    finish_message="Maximum tokens reached",
                )
            ]
        ),
    ]

    async def mock_coro():
      return MockAsyncIterator(mock_responses)

    mock_client.aio.models.generate_content_stream.return_value = mock_coro()

    responses = [
        resp
        async for resp in gemini_llm.generate_content_async(
            llm_request, stream=True
        )
    ]

    # Should have 3 responses: 2 partial and 1 final aggregated
    assert len(responses) == 3
    assert responses[0].partial is True
    assert responses[1].partial is True

    # Final response should have aggregated content with error info set for non-STOP finish reason
    final_response = responses[2]
    assert final_response.content.parts[0].text == "Hello world"
    assert final_response.error_code == types.FinishReason.MAX_TOKENS
    assert final_response.error_message == "Maximum tokens reached"


@pytest.mark.asyncio
async def test_generate_content_async_stream_no_aggregated_content_without_text():
  """Test that no aggregated content is generated when there's no accumulated text."""
  gemini_llm = Gemini(model="gemini-2.5-flash")
  llm_request = LlmRequest(
      model="gemini-2.5-flash",
      contents=[Content(role="user", parts=[Part.from_text(text="Hello")])],
      config=types.GenerateContentConfig(
          temperature=0.1,
          response_modalities=[types.Modality.TEXT],
          system_instruction="You are a helpful assistant",
      ),
  )

  with mock.patch.object(gemini_llm, "api_client") as mock_client:
    # Mock response with no text content
    mock_responses = [
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=Content(
                        role="model",
                        parts=[
                            Part(
                                function_call=types.FunctionCall(
                                    name="test", args={}
                                )
                            )
                        ],
                    ),
                    finish_reason=types.FinishReason.STOP,
                )
            ]
        ),
    ]

    async def mock_coro():
      return MockAsyncIterator(mock_responses)

    mock_client.aio.models.generate_content_stream.return_value = mock_coro()

    responses = [
        resp
        async for resp in gemini_llm.generate_content_async(
            llm_request, stream=True
        )
    ]

    # With progressive SSE streaming enabled by default, we get 2 responses:
    # 1. Partial response with function call
    # 2. Final aggregated response with function call
    assert len(responses) == 2
    # First response is partial
    assert responses[0].partial is True
    assert responses[0].content.parts[0].function_call is not None
    # Second response is the final aggregated response
    assert responses[1].partial is False
    assert responses[1].content.parts[0].function_call is not None


@pytest.mark.asyncio
async def test_generate_content_async_stream_mixed_text_function_call_text():
  """Test streaming with pattern: [text, function_call, text] to verify proper aggregation."""
  gemini_llm = Gemini(model="gemini-2.5-flash")
  llm_request = LlmRequest(
      model="gemini-2.5-flash",
      contents=[Content(role="user", parts=[Part.from_text(text="Hello")])],
      config=types.GenerateContentConfig(
          temperature=0.1,
          response_modalities=[types.Modality.TEXT],
          system_instruction="You are a helpful assistant",
      ),
  )

  with mock.patch.object(gemini_llm, "api_client") as mock_client:
    # Create responses with pattern: text -> function_call -> text
    mock_responses = [
        # First text chunk
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=Content(
                        role="model", parts=[Part.from_text(text="First text")]
                    ),
                    finish_reason=None,
                )
            ]
        ),
        # Function call interrupts the text flow
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=Content(
                        role="model",
                        parts=[
                            Part(
                                function_call=types.FunctionCall(
                                    name="test_func", args={}
                                )
                            )
                        ],
                    ),
                    finish_reason=None,
                )
            ]
        ),
        # More text after function call
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=Content(
                        role="model",
                        parts=[Part.from_text(text=" second text")],
                    ),
                    finish_reason=types.FinishReason.STOP,
                )
            ]
        ),
    ]

    async def mock_coro():
      return MockAsyncIterator(mock_responses)

    mock_client.aio.models.generate_content_stream.return_value = mock_coro()

    responses = [
        resp
        async for resp in gemini_llm.generate_content_async(
            llm_request, stream=True
        )
    ]

    # With progressive SSE streaming enabled, we get 4 responses:
    # 1. Partial text "First text"
    # 2. Partial function call
    # 3. Partial text " second text"
    # 4. Final aggregated response with all parts (text + FC + text)
    assert len(responses) == 4

    # First partial text
    assert responses[0].partial is True
    assert responses[0].content.parts[0].text == "First text"

    # Partial function call
    assert responses[1].partial is True
    assert responses[1].content.parts[0].function_call is not None
    assert responses[1].content.parts[0].function_call.name == "test_func"

    # Partial second text
    assert responses[2].partial is True
    assert responses[2].content.parts[0].text == " second text"

    # Final aggregated response with all parts
    assert responses[3].partial is False
    assert len(responses[3].content.parts) == 3
    assert responses[3].content.parts[0].text == "First text"
    assert responses[3].content.parts[1].function_call.name == "test_func"
    assert responses[3].content.parts[2].text == " second text"
    assert responses[3].error_code is None  # STOP finish reason


@pytest.mark.asyncio
async def test_generate_content_async_stream_multiple_text_parts_in_single_response():
  """Test streaming with multiple text parts in a single response."""
  gemini_llm = Gemini(model="gemini-2.5-flash")
  llm_request = LlmRequest(
      model="gemini-2.5-flash",
      contents=[Content(role="user", parts=[Part.from_text(text="Hello")])],
      config=types.GenerateContentConfig(
          temperature=0.1,
          response_modalities=[types.Modality.TEXT],
          system_instruction="You are a helpful assistant",
      ),
  )

  with mock.patch.object(gemini_llm, "api_client") as mock_client:
    # Create a response with multiple text parts
    mock_responses = [
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=Content(
                        role="model",
                        parts=[
                            Part.from_text(text="First part"),
                            Part.from_text(text=" second part"),
                        ],
                    ),
                    finish_reason=types.FinishReason.STOP,
                )
            ]
        ),
    ]

    async def mock_coro():
      return MockAsyncIterator(mock_responses)

    mock_client.aio.models.generate_content_stream.return_value = mock_coro()

    responses = [
        resp
        async for resp in gemini_llm.generate_content_async(
            llm_request, stream=True
        )
    ]

    # Should handle only the first text part in current implementation
    # Note: This test documents current behavior - the implementation only
    # looks at parts[0].text, so it would only process "First part"
    assert len(responses) >= 1
    assert responses[0].content.parts[0].text == "First part"


@pytest.mark.asyncio
async def test_generate_content_async_stream_complex_mixed_thought_text_function():
  """Test complex streaming with thought, text, and function calls mixed."""
  gemini_llm = Gemini(model="gemini-2.5-flash")
  llm_request = LlmRequest(
      model="gemini-2.5-flash",
      contents=[Content(role="user", parts=[Part.from_text(text="Hello")])],
      config=types.GenerateContentConfig(
          temperature=0.1,
          response_modalities=[types.Modality.TEXT],
          system_instruction="You are a helpful assistant",
      ),
  )

  with mock.patch.object(gemini_llm, "api_client") as mock_client:
    # Complex pattern: thought -> text -> function_call -> thought -> text
    mock_responses = [
        # Thought
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=Content(
                        role="model",
                        parts=[Part(text="Thinking...", thought=True)],
                    ),
                    finish_reason=None,
                )
            ]
        ),
        # Regular text
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=Content(
                        role="model",
                        parts=[Part.from_text(text="Here's my answer")],
                    ),
                    finish_reason=None,
                )
            ]
        ),
        # Function call
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=Content(
                        role="model",
                        parts=[
                            Part(
                                function_call=types.FunctionCall(
                                    name="lookup", args={}
                                )
                            )
                        ],
                    ),
                    finish_reason=None,
                )
            ]
        ),
        # More thought
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=Content(
                        role="model",
                        parts=[Part(text="More thinking...", thought=True)],
                    ),
                    finish_reason=None,
                )
            ]
        ),
        # Final text
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=Content(
                        role="model",
                        parts=[Part.from_text(text=" and conclusion")],
                    ),
                    finish_reason=types.FinishReason.STOP,
                )
            ]
        ),
    ]

    async def mock_coro():
      return MockAsyncIterator(mock_responses)

    mock_client.aio.models.generate_content_stream.return_value = mock_coro()

    responses = [
        resp
        async for resp in gemini_llm.generate_content_async(
            llm_request, stream=True
        )
    ]

    # With progressive SSE streaming, we get 6 responses:
    # 5 partial responses + 1 final aggregated response
    assert len(responses) == 6

    # All but the last should be partial
    for i in range(5):
      assert responses[i].partial is True

    # Final aggregated response should have all parts
    final_response = responses[-1]
    assert final_response.partial is False
    assert final_response.error_code is None  # STOP finish reason
    # Final response aggregates: thought + text + FC + thought + text
    assert len(final_response.content.parts) == 5
    assert final_response.content.parts[0].thought is True
    assert "Thinking..." in final_response.content.parts[0].text
    assert final_response.content.parts[1].text == "Here's my answer"
    assert final_response.content.parts[2].function_call.name == "lookup"
    assert final_response.content.parts[3].thought is True
    assert "More thinking..." in final_response.content.parts[3].text
    assert final_response.content.parts[4].text == " and conclusion"


@pytest.mark.asyncio
async def test_generate_content_async_stream_two_separate_text_aggregations():
  """Test that [text, function_call, text] results in two separate text aggregations."""
  gemini_llm = Gemini(model="gemini-2.5-flash")
  llm_request = LlmRequest(
      model="gemini-2.5-flash",
      contents=[Content(role="user", parts=[Part.from_text(text="Hello")])],
      config=types.GenerateContentConfig(
          temperature=0.1,
          response_modalities=[types.Modality.TEXT],
          system_instruction="You are a helpful assistant",
      ),
  )

  with mock.patch.object(gemini_llm, "api_client") as mock_client:
    # Create responses: multiple text chunks -> function_call -> multiple text chunks
    mock_responses = [
        # First text accumulation (multiple chunks)
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=Content(
                        role="model", parts=[Part.from_text(text="First")]
                    ),
                    finish_reason=None,
                )
            ]
        ),
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=Content(
                        role="model", parts=[Part.from_text(text=" chunk")]
                    ),
                    finish_reason=None,
                )
            ]
        ),
        # Function call interrupts
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=Content(
                        role="model",
                        parts=[
                            Part(
                                function_call=types.FunctionCall(
                                    name="divide", args={}
                                )
                            )
                        ],
                    ),
                    finish_reason=None,
                )
            ]
        ),
        # Second text accumulation (multiple chunks)
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=Content(
                        role="model", parts=[Part.from_text(text="Second")]
                    ),
                    finish_reason=None,
                )
            ]
        ),
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    content=Content(
                        role="model", parts=[Part.from_text(text=" chunk")]
                    ),
                    finish_reason=types.FinishReason.STOP,
                )
            ]
        ),
    ]

    async def mock_coro():
      return MockAsyncIterator(mock_responses)

    mock_client.aio.models.generate_content_stream.return_value = mock_coro()

    responses = [
        resp
        async for resp in gemini_llm.generate_content_async(
            llm_request, stream=True
        )
    ]

    # With progressive SSE streaming, we get 6 responses:
    # 5 partial responses + 1 final aggregated response
    assert len(responses) == 6

    # All but the last should be partial
    for i in range(5):
      assert responses[i].partial is True

    # Final response should be aggregated with all parts
    final_response = responses[-1]
    assert final_response.partial is False
    assert final_response.error_code is None  # STOP finish reason
    # Final response aggregates: text1 + text2 + FC + text3 + text4
    assert len(final_response.content.parts) == 3
    assert final_response.content.parts[0].text == "First chunk"
    assert final_response.content.parts[1].function_call.name == "divide"
    assert final_response.content.parts[2].text == "Second chunk"


@pytest.mark.asyncio
async def test_computer_use_removes_system_instruction():
  """Test that system instruction is set to None when computer use is configured."""
  llm = Gemini()

  llm_request = LlmRequest(
      model="gemini-2.5-flash",
      contents=[
          types.Content(role="user", parts=[types.Part.from_text(text="Hello")])
      ],
      config=types.GenerateContentConfig(
          system_instruction="You are a helpful assistant",
          tools=[
              types.Tool(
                  computer_use=types.ComputerUse(
                      environment=types.Environment.ENVIRONMENT_BROWSER
                  )
              )
          ],
      ),
  )

  await llm._preprocess_request(llm_request)

  # System instruction should be set to None when computer use is configured
  assert llm_request.config.system_instruction is None


@pytest.mark.asyncio
async def test_computer_use_preserves_system_instruction_when_no_computer_use():
  """Test that system instruction is preserved when computer use is not configured."""
  llm = Gemini()

  original_instruction = "You are a helpful assistant"
  llm_request = LlmRequest(
      model="gemini-2.5-flash",
      contents=[
          types.Content(role="user", parts=[types.Part.from_text(text="Hello")])
      ],
      config=types.GenerateContentConfig(
          system_instruction=original_instruction,
          tools=[
              types.Tool(
                  function_declarations=[
                      types.FunctionDeclaration(name="test", description="test")
                  ]
              )
          ],
      ),
  )

  await llm._preprocess_request(llm_request)

  # System instruction should be preserved when no computer use
  assert llm_request.config.system_instruction == original_instruction


@pytest.mark.asyncio
async def test_computer_use_with_no_config():
  """Test that preprocessing works when config is None."""
  llm = Gemini()

  llm_request = LlmRequest(
      model="gemini-2.5-flash",
      contents=[
          types.Content(role="user", parts=[types.Part.from_text(text="Hello")])
      ],
  )

  # Should not raise an exception
  await llm._preprocess_request(llm_request)


@pytest.mark.asyncio
async def test_computer_use_with_no_tools():
  """Test that preprocessing works when config.tools is None."""
  llm = Gemini()

  original_instruction = "You are a helpful assistant"
  llm_request = LlmRequest(
      model="gemini-2.5-flash",
      contents=[
          types.Content(role="user", parts=[types.Part.from_text(text="Hello")])
      ],
      config=types.GenerateContentConfig(
          system_instruction=original_instruction,
          tools=None,
      ),
  )

  await llm._preprocess_request(llm_request)

  # System instruction should be preserved when no tools
  assert llm_request.config.system_instruction == original_instruction


@pytest.mark.asyncio
async def test_adapt_computer_use_tool_wait():
  """Test that _adapt_computer_use_tool correctly adapts wait to wait_5_seconds."""
  from google.adk.tools.computer_use.computer_use_tool import ComputerUseTool

  llm = Gemini()

  # Create a mock wait tool
  mock_wait_func = AsyncMock()
  mock_wait_func.return_value = "mock_result"

  original_wait_tool = ComputerUseTool(
      func=mock_wait_func,
      screen_size=(1920, 1080),
      virtual_screen_size=(1000, 1000),
  )

  llm_request = LlmRequest(
      model="gemini-2.5-flash",
      config=types.GenerateContentConfig(),
  )

  # Add wait to tools_dict
  llm_request.tools_dict["wait"] = original_wait_tool

  # Call the adaptation method (now async)
  await llm._adapt_computer_use_tool(llm_request)

  # Verify wait was preserved for Gemini 3.x and wait_5_seconds was added for Gemini 2.5
  assert "wait" in llm_request.tools_dict
  assert "wait_5_seconds" in llm_request.tools_dict

  # Verify the new tool has correct properties
  wait_5_seconds_tool = llm_request.tools_dict["wait_5_seconds"]
  assert isinstance(wait_5_seconds_tool, ComputerUseTool)
  assert wait_5_seconds_tool._screen_size == (1920, 1080)
  assert wait_5_seconds_tool._coordinate_space == (1000, 1000)

  # Verify calling the new tool calls the original with 5 seconds
  # The wrapper adds tool_context parameter
  result = await wait_5_seconds_tool.func()
  assert result == "mock_result"
  mock_wait_func.assert_awaited_once_with(5, tool_context=None)


@pytest.mark.asyncio
async def test_adapt_computer_use_tool_no_wait():
  """Test that _adapt_computer_use_tool does nothing when wait is not present."""
  llm = Gemini()

  llm_request = LlmRequest(
      model="gemini-2.5-flash",
      config=types.GenerateContentConfig(),
  )

  # Don't add any tools
  original_tools_dict = llm_request.tools_dict.copy()

  # Call the adaptation method (now async)
  await llm._adapt_computer_use_tool(llm_request)

  # Verify tools_dict is unchanged
  assert llm_request.tools_dict == original_tools_dict
  assert "wait_5_seconds" not in llm_request.tools_dict


@pytest.mark.asyncio
async def test_generate_content_async_with_cache_metadata_integration(
    gemini_llm, llm_request_with_cache, cache_metadata
):
  """Test integration between Google LLM and cache manager with proper parameter order.

  This test specifically validates that the cache manager's
  populate_cache_metadata_in_response
  method is called with the correct parameter order: (llm_response,
  cache_metadata).

  This test would have caught the parameter order bug where cache_metadata and
  llm_response
  were passed in the wrong order, causing 'CacheMetadata' object has no
  attribute 'usage_metadata' errors.
  """

  # Create a mock response with usage metadata including cached tokens
  generate_content_response = types.GenerateContentResponse(
      candidates=[
          types.Candidate(
              content=Content(
                  role="model",
                  parts=[Part.from_text(text="Hello, how can I help you?")],
              ),
              finish_reason=types.FinishReason.STOP,
          )
      ],
      usage_metadata=types.GenerateContentResponseUsageMetadata(
          prompt_token_count=1500,
          candidates_token_count=150,
          cached_content_token_count=800,  # This is the key field that was always 0 due to the bug
          total_token_count=1650,
      ),
  )

  with mock.patch.object(gemini_llm, "api_client") as mock_client:
    # Create a mock coroutine that returns the generate_content_response
    async def mock_coro():
      return generate_content_response

    mock_client.aio.models.generate_content.return_value = mock_coro()

    # Mock the cache manager module to verify correct method call
    with mock.patch(
        "google.adk.models.gemini_context_cache_manager.GeminiContextCacheManager"
    ) as MockCacheManagerClass:
      mock_cache_manager = MockCacheManagerClass.return_value
      # Configure cache manager to handle context caching
      mock_cache_manager.handle_context_caching = AsyncMock(
          return_value=cache_metadata
      )

      responses = [
          resp
          async for resp in gemini_llm.generate_content_async(
              llm_request_with_cache, stream=False
          )
      ]

      # Verify the response was processed
      assert len(responses) == 1
      response = responses[0]
      assert isinstance(response, LlmResponse)
      assert response.content.parts[0].text == "Hello, how can I help you?"

      # CRITICAL TEST: Verify populate_cache_metadata_in_response was called with correct parameter order
      mock_cache_manager.populate_cache_metadata_in_response.assert_called_once()
      call_args = (
          mock_cache_manager.populate_cache_metadata_in_response.call_args
      )

      # The first argument should be the LlmResponse (not CacheMetadata)
      first_arg = call_args[0][0]  # First positional argument
      second_arg = call_args[0][1]  # Second positional argument

      # Verify correct parameter order: (llm_response, cache_metadata)
      assert isinstance(first_arg, LlmResponse), (
          f"First parameter should be LlmResponse, got {type(first_arg)}. "
          "This indicates parameters are in wrong order."
      )
      assert isinstance(second_arg, CacheMetadata), (
          f"Second parameter should be CacheMetadata, got {type(second_arg)}. "
          "This indicates parameters are in wrong order."
      )

      # Verify the LlmResponse has the expected usage metadata
      assert first_arg.usage_metadata is not None
      assert first_arg.usage_metadata.cached_content_token_count == 800
      assert first_arg.usage_metadata.prompt_token_count == 1500
      assert first_arg.usage_metadata.candidates_token_count == 150

      # Verify cache metadata is preserved
      assert second_arg.cache_name == cache_metadata.cache_name
      assert second_arg.invocations_used == cache_metadata.invocations_used


@pytest.mark.asyncio
async def test_interactions_api_does_not_apply_explicit_cache(llm_request):
  """Interactions requests use implicit caching without mutating the prompt."""
  gemini = Gemini(model="gemini-2.5-flash", use_interactions_api=True)
  llm_request.cache_config = ContextCacheConfig()
  original_request = llm_request.model_copy(deep=True)

  async def generate_via_interactions(_llm_request, _stream):
    yield LlmResponse(
        content=Content(
            role="model", parts=[Part.from_text(text="interaction response")]
        )
    )

  with (
      mock.patch.object(gemini, "_preprocess_request", new=AsyncMock()),
      mock.patch.object(
          gemini,
          "_generate_content_via_interactions",
          new=generate_via_interactions,
      ),
      mock.patch(
          "google.adk.models.gemini_context_cache_manager.GeminiContextCacheManager"
      ) as cache_manager_class,
  ):
    responses = [
        response
        async for response in gemini.generate_content_async(llm_request)
    ]

  assert responses[0].content.parts[0].text == "interaction response"
  assert llm_request.contents == original_request.contents
  assert (
      llm_request.config.system_instruction
      == original_request.config.system_instruction
  )
  assert llm_request.config.cached_content is None
  cache_manager_class.assert_not_called()


def test_build_function_declaration_log():
  """Test that _build_function_declaration_log formats function declarations correctly."""
  # Test case 1: Function with parameters and response
  func_decl1 = types.FunctionDeclaration(
      name="test_func1",
      description="Test function 1",
      parameters=types.Schema(
          type=types.Type.OBJECT,
          properties={
              "param1": types.Schema(
                  type=types.Type.STRING, description="param1 desc"
              )
          },
      ),
      response=types.Schema(type=types.Type.BOOLEAN, description="return bool"),
  )
  log1 = _build_function_declaration_log(func_decl1)
  assert log1 == (
      "test_func1: {'param1': {'description': 'param1 desc', 'type':"
      " <Type.STRING: 'STRING'>}} -> {'description': 'return bool', 'type':"
      " <Type.BOOLEAN: 'BOOLEAN'>}"
  )

  # Test case 2: Function with JSON schema parameters and response
  func_decl2 = types.FunctionDeclaration(
      name="test_func2",
      description="Test function 2",
      parameters_json_schema={
          "type": "object",
          "properties": {"param2": {"type": "integer"}},
      },
      response_json_schema={"type": "string"},
  )
  log2 = _build_function_declaration_log(func_decl2)
  assert log2 == (
      "test_func2: {'type': 'object', 'properties': {'param2': {'type':"
      " 'integer'}}} -> {'type': 'string'}"
  )

  # Test case 3: Function with no parameters and no response
  func_decl3 = types.FunctionDeclaration(
      name="test_func3",
      description="Test function 3",
  )
  log3 = _build_function_declaration_log(func_decl3)
  assert log3 == "test_func3: {} "


def test_build_request_log_with_config_multiple_tool_types():
  """Test that _build_request_log includes config with multiple tool types."""
  func_decl = types.FunctionDeclaration(
      name="test_function",
      description="A test function",
      parameters={"type": "object", "properties": {}},
  )

  tool = types.Tool(
      function_declarations=[func_decl],
      google_search=types.GoogleSearch(),
      code_execution=types.ToolCodeExecution(),
  )

  llm_request = LlmRequest(
      model="gemini-2.5-flash",
      contents=[Content(role="user", parts=[Part.from_text(text="Hello")])],
      config=types.GenerateContentConfig(
          temperature=0.7,
          max_output_tokens=500,
          system_instruction="You are a helpful assistant",
          tools=[tool],
      ),
  )

  log_output = _build_request_log(llm_request)

  # Verify config section exists
  assert "Config:" in log_output

  # Verify config contains expected fields (using Python dict format with single quotes)
  assert "'temperature': 0.7" in log_output
  assert "'max_output_tokens': 500" in log_output

  # Verify config contains other tool types (not function_declarations)
  assert "'google_search'" in log_output
  assert "'code_execution'" in log_output

  # Verify function_declarations is NOT in config section
  # (it should only be in the Functions section)
  config_section = log_output.split("Functions:")[0]
  assert "'function_declarations'" not in config_section

  # Verify function is in Functions section
  assert "Functions:" in log_output
  assert "test_function" in log_output

  # Verify system instruction is NOT in config section
  assert (
      "'system_instruction'"
      not in log_output.split("Contents:")[0].split("Config:")[1]
  )


def test_build_request_log_function_declarations_in_second_tool():
  """Test that function_declarations in non-first tool are handled correctly."""
  func_decl = types.FunctionDeclaration(
      name="my_function",
      description="A test function",
      parameters={"type": "object", "properties": {}},
  )

  # First tool has only google_search
  tool1 = types.Tool(google_search=types.GoogleSearch())

  # Second tool has function_declarations
  tool2 = types.Tool(
      function_declarations=[func_decl],
      code_execution=types.ToolCodeExecution(),
  )

  llm_request = LlmRequest(
      model="gemini-2.5-flash",
      contents=[Content(role="user", parts=[Part.from_text(text="Hello")])],
      config=types.GenerateContentConfig(
          temperature=0.5,
          system_instruction="You are a helpful assistant",
          tools=[tool1, tool2],
      ),
  )

  log_output = _build_request_log(llm_request)

  # Verify function is in Functions section
  assert "Functions:" in log_output
  assert "my_function" in log_output

  # Verify function_declarations is NOT in config section
  config_section = log_output.split("Functions:")[0]
  assert "'function_declarations'" not in config_section

  # Verify both tools are in config but without function_declarations (Python dict format)
  assert "'google_search'" in log_output
  assert "'code_execution'" in log_output

  # Verify config has the expected structure without parsing
  config_section = log_output.split("Config:")[1].split("---")[0]
  # Should have 2 tools (two dict entries in the tools list)
  assert config_section.count("'google_search'") == 1
  assert config_section.count("'code_execution'") == 1
  # Function declarations should NOT be in config section
  assert "'function_declarations'" not in config_section


def test_build_request_log_fallback_to_repr_on_all_failures(monkeypatch):
  """Test that _build_request_log falls back to placeholder if model_dump fails."""

  llm_request = LlmRequest(
      model="gemini-2.5-flash",
      contents=[Content(role="user", parts=[Part.from_text(text="Hello")])],
      config=types.GenerateContentConfig(
          temperature=0.7,
          system_instruction="You are a helpful assistant",
      ),
  )

  # Mock model_dump at class level to raise exception
  def mock_model_dump(*args, **kwargs):
    raise Exception("dump failed")

  monkeypatch.setattr(
      types.GenerateContentConfig, "model_dump", mock_model_dump
  )

  log_output = _build_request_log(llm_request)

  # Should still succeed using the placeholder
  assert "Config:" in log_output
  assert "<error building config log>" in log_output


def test_build_request_log_omits_http_options():
  """Test that _build_request_log keeps all of http_options out of the log."""
  llm_request = LlmRequest(
      model="gemini-2.5-flash",
      contents=[Content(role="user", parts=[Part.from_text(text="Hello")])],
      config=types.GenerateContentConfig(
          temperature=0.7,
          http_options=types.HttpOptions(
              headers={"Authorization": "Bearer secret_token"},
              extra_body={"secret_key": "some_secret"},
              client_args={"token": "arg_secret"},
              async_client_args={"token": "async_secret"},
              base_url="https://signed.example.com/api?sig=url_secret",
          ),
      ),
  )

  log_output = _build_request_log(llm_request)

  assert "Config:" in log_output
  assert "'temperature': 0.7" in log_output
  # No field of http_options reaches the log, named or not. base_url is
  # included in that: it is where the credential sits when the caller points
  # at a signed endpoint or an authenticating proxy.
  assert "'http_options'" not in log_output
  assert "url_secret" not in log_output
  assert "signed.example.com" not in log_output
  assert "secret_token" not in log_output
  assert "secret_key" not in log_output
  assert "arg_secret" not in log_output
  assert "async_secret" not in log_output


def test_build_request_log_omits_http_options_fields_the_sdk_may_add():
  """No field name of http_options reaches the log, listed or not."""
  llm_request = LlmRequest(
      model="gemini-2.5-flash",
      contents=[Content(role="user", parts=[Part.from_text(text="Hello")])],
      config=types.GenerateContentConfig(
          http_options=types.HttpOptions(
              base_url="https://proxy.example.com",
              api_version="v1beta",
              timeout=1234,
          ),
      ),
  )

  log_output = _build_request_log(llm_request)

  config_section = log_output.split("Config:")[1].split("---")[0]
  for field_name in types.HttpOptions.model_fields:
    assert field_name not in config_section
  assert "1234" not in config_section


@pytest.mark.asyncio
async def test_connect_uses_gemini_speech_config_when_request_is_none(
    gemini_llm, llm_request
):
  """Tests that Gemini's speech_config is used when live_connect_config's is None."""
  # Arrange: Set a speech_config on the Gemini instance with the voice "Kore"
  gemini_llm.speech_config = types.SpeechConfig(
      voice_config=types.VoiceConfig(
          prebuilt_voice_config=types.PrebuiltVoiceConfig(
              voice_name="Kore",
          )
      )
  )
  llm_request.live_connect_config = (
      types.LiveConnectConfig()
  )  # speech_config is None

  mock_live_session = mock.AsyncMock()

  with mock.patch.object(gemini_llm, "_live_api_client") as mock_live_client:

    class MockLiveConnect:

      async def __aenter__(self):
        return mock_live_session

      async def __aexit__(self, *args):
        pass

    mock_live_client.aio.live.connect.return_value = MockLiveConnect()

    # Act
    async with gemini_llm.connect(llm_request) as connection:
      # Assert
      mock_live_client.aio.live.connect.assert_called_once()
      call_args = mock_live_client.aio.live.connect.call_args
      config_arg = call_args.kwargs["config"]

      # Verify the speech_config from the Gemini instance was used
      assert config_arg.speech_config is not None
      assert (
          config_arg.speech_config.voice_config.prebuilt_voice_config.voice_name
          == "Kore"
      )
      assert isinstance(connection, GeminiLlmConnection)


@pytest.mark.asyncio
async def test_connect_uses_request_speech_config_when_gemini_is_none(
    gemini_llm, llm_request
):
  """Tests that request's speech_config is used when Gemini's is None."""
  # Arrange: Set a speech_config on the request instance with the voice "Kore"
  gemini_llm.speech_config = None
  request_speech_config = types.SpeechConfig(
      voice_config=types.VoiceConfig(
          prebuilt_voice_config=types.PrebuiltVoiceConfig(
              voice_name="Kore",
          )
      )
  )
  llm_request.live_connect_config = types.LiveConnectConfig(
      speech_config=request_speech_config
  )

  mock_live_session = mock.AsyncMock()

  with mock.patch.object(gemini_llm, "_live_api_client") as mock_live_client:

    class MockLiveConnect:

      async def __aenter__(self):
        return mock_live_session

      async def __aexit__(self, *args):
        pass

    mock_live_client.aio.live.connect.return_value = MockLiveConnect()

    # Act
    async with gemini_llm.connect(llm_request) as connection:
      # Assert
      mock_live_client.aio.live.connect.assert_called_once()
      call_args = mock_live_client.aio.live.connect.call_args
      config_arg = call_args.kwargs["config"]

      # Verify the speech_config from the request instance was used
      assert config_arg.speech_config is not None
      assert (
          config_arg.speech_config.voice_config.prebuilt_voice_config.voice_name
          == "Kore"
      )
      assert isinstance(connection, GeminiLlmConnection)


@pytest.mark.asyncio
async def test_connect_request_gemini_config_overrides_speech_config(
    gemini_llm, llm_request
):
  """Tests that live_connect_config's speech_config is preserved even if Gemini has one."""
  # Arrange: Set different speech_configs on both the Gemini instance ("Puck") and the request ("Zephyr")
  gemini_llm.speech_config = types.SpeechConfig(
      voice_config=types.VoiceConfig(
          prebuilt_voice_config=types.PrebuiltVoiceConfig(
              voice_name="Puck",
          )
      )
  )
  request_speech_config = types.SpeechConfig(
      voice_config=types.VoiceConfig(
          prebuilt_voice_config=types.PrebuiltVoiceConfig(
              voice_name="Zephyr",
          )
      )
  )
  llm_request.live_connect_config = types.LiveConnectConfig(
      speech_config=request_speech_config
  )

  mock_live_session = mock.AsyncMock()

  with mock.patch.object(gemini_llm, "_live_api_client") as mock_live_client:

    class MockLiveConnect:

      async def __aenter__(self):
        return mock_live_session

      async def __aexit__(self, *args):
        pass

    mock_live_client.aio.live.connect.return_value = MockLiveConnect()

    # Act
    async with gemini_llm.connect(llm_request) as connection:
      # Assert
      mock_live_client.aio.live.connect.assert_called_once()
      call_args = mock_live_client.aio.live.connect.call_args
      config_arg = call_args.kwargs["config"]

      # Verify the speech_config from the request ("Zephyr") was overwritten by Gemini's speech_config ("Puck")
      assert config_arg.speech_config is not None
      assert (
          config_arg.speech_config.voice_config.prebuilt_voice_config.voice_name
          == "Puck"
      )
      assert isinstance(connection, GeminiLlmConnection)


@pytest.mark.asyncio
async def test_connect_speech_config_remains_none_when_both_are_none(
    gemini_llm, llm_request
):
  """Tests that speech_config is None when neither Gemini nor the request has it."""
  # Arrange: Ensure both Gemini instance and request have no speech_config
  gemini_llm.speech_config = None
  llm_request.live_connect_config = (
      types.LiveConnectConfig()
  )  # speech_config is None

  mock_live_session = mock.AsyncMock()

  with mock.patch.object(gemini_llm, "_live_api_client") as mock_live_client:

    class MockLiveConnect:

      async def __aenter__(self):
        return mock_live_session

      async def __aexit__(self, *args):
        pass

    mock_live_client.aio.live.connect.return_value = MockLiveConnect()

    # Act
    async with gemini_llm.connect(llm_request) as connection:
      # Assert
      mock_live_client.aio.live.connect.assert_called_once()
      call_args = mock_live_client.aio.live.connect.call_args
      config_arg = call_args.kwargs["config"]

      # Verify the final speech_config is still None
      assert config_arg.speech_config is None
      assert isinstance(connection, GeminiLlmConnection)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "log_level,should_call",
    [
        (logging.WARNING, False),
        (logging.INFO, False),
        (logging.DEBUG, True),
    ],
)
async def test_generate_content_async_skips_request_log_build_above_debug(
    gemini_llm,
    llm_request,
    generate_content_response,
    log_level,
    should_call,
):
  gemini_logger = logging.getLogger("google_adk.google.adk.models.google_llm")
  original_level = gemini_logger.level
  gemini_logger.setLevel(log_level)
  try:
    with mock.patch(
        "google.adk.models.google_llm._build_request_log",
        return_value="log",
    ) as mock_build:
      with mock.patch.object(gemini_llm, "api_client") as mock_client:

        async def mock_coro():
          return generate_content_response

        mock_client.aio.models.generate_content.return_value = mock_coro()

        async for _ in gemini_llm.generate_content_async(
            llm_request, stream=False
        ):
          pass

      assert mock_build.called is should_call
  finally:
    gemini_logger.setLevel(original_level)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "log_level,should_call",
    [
        (logging.WARNING, False),
        (logging.INFO, False),
        (logging.DEBUG, True),
    ],
)
async def test_generate_content_async_skips_response_log_build_above_debug(
    gemini_llm,
    llm_request,
    generate_content_response,
    log_level,
    should_call,
):
  gemini_logger = logging.getLogger("google_adk.google.adk.models.google_llm")
  original_level = gemini_logger.level
  gemini_logger.setLevel(log_level)
  try:
    with mock.patch(
        "google.adk.models.google_llm._build_response_log",
        return_value="log",
    ) as mock_build:
      with mock.patch.object(gemini_llm, "api_client") as mock_client:

        async def mock_coro():
          return generate_content_response

        mock_client.aio.models.generate_content.return_value = mock_coro()

        async for _ in gemini_llm.generate_content_async(
            llm_request, stream=False
        ):
          pass

      assert mock_build.called is should_call
  finally:
    gemini_logger.setLevel(original_level)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "log_level,should_call",
    [
        (logging.WARNING, False),
        (logging.INFO, False),
        (logging.DEBUG, True),
    ],
)
async def test_generate_content_async_stream_skips_response_log_build_above_debug(
    gemini_llm, llm_request, log_level, should_call
):
  mock_responses = [
      types.GenerateContentResponse(
          candidates=[
              types.Candidate(
                  content=Content(
                      role="model", parts=[Part.from_text(text="hi")]
                  ),
                  finish_reason=types.FinishReason.STOP,
              )
          ]
      ),
  ]

  gemini_logger = logging.getLogger("google_adk.google.adk.models.google_llm")
  original_level = gemini_logger.level
  gemini_logger.setLevel(log_level)
  try:
    with mock.patch(
        "google.adk.models.google_llm._build_response_log",
        return_value="log",
    ) as mock_build:
      with mock.patch.object(gemini_llm, "api_client") as mock_client:

        async def mock_coro():
          return MockAsyncIterator(mock_responses)

        mock_client.aio.models.generate_content_stream.return_value = (
            mock_coro()
        )

        async for _ in gemini_llm.generate_content_async(
            llm_request, stream=True
        ):
          pass

      assert mock_build.called is should_call
  finally:
    gemini_logger.setLevel(original_level)


@pytest.mark.asyncio
async def test_generate_content_async_does_not_log_request_headers(
    gemini_llm, llm_request, generate_content_response, caplog
):
  """Custom headers can carry credentials, so they must stay out of the log."""
  sentinel = "sentinel-request-credential"
  llm_request.config.http_options = types.HttpOptions(
      headers={"Authorization": f"Bearer {sentinel}"}
  )

  with caplog.at_level(logging.DEBUG, logger="google_adk"):
    with mock.patch.object(gemini_llm, "api_client") as mock_client:

      async def mock_coro():
        return generate_content_response

      mock_client.aio.models.generate_content.return_value = mock_coro()

      async for _ in gemini_llm.generate_content_async(
          llm_request, stream=False
      ):
        pass

  assert sentinel not in caplog.text
  # The header is still forwarded to the model API, only the log omits it.
  config_arg = mock_client.aio.models.generate_content.call_args.kwargs[
      "config"
  ]
  assert (
      config_arg.http_options.headers["Authorization"] == f"Bearer {sentinel}"
  )
  # The log is still emitted and still useful.
  assert "LLM Request:" in caplog.text
  assert "'temperature': 0.1" in caplog.text


@pytest.mark.asyncio
async def test_generate_content_async_stream_secondary_candidate_chunk(
    gemini_llm, llm_request, caplog
):
  """Test a candidate streamed in its own chunk is detected and skipped."""
  with mock.patch.object(gemini_llm, "api_client") as mock_client:
    mock_responses = [
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    index=0,
                    content=Content(
                        role="model", parts=[Part.from_text(text="Hello")]
                    ),
                    finish_reason=None,
                )
            ]
        ),
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    index=1,
                    content=Content(
                        role="model", parts=[Part.from_text(text="Other")]
                    ),
                    finish_reason=None,
                )
            ]
        ),
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    index=0,
                    content=Content(
                        role="model", parts=[Part.from_text(text=" world")]
                    ),
                    finish_reason=types.FinishReason.STOP,
                )
            ]
        ),
    ]

    async def mock_coro():
      return MockAsyncIterator(mock_responses)

    mock_client.aio.models.generate_content_stream.return_value = mock_coro()

    with caplog.at_level(logging.ERROR):
      responses = [
          response
          async for response in gemini_llm.generate_content_async(
              llm_request, stream=True
          )
      ]

    assert responses[-1].content.parts[0].text == "Hello world"
    errors = [
        record
        for record in caplog.records
        if "Multiple candidates found in streaming response"
        in record.getMessage()
    ]
    assert len(errors) == 1


@pytest.mark.asyncio
async def test_generate_content_async_stream_secondary_candidate_chunk_is_skipped(
    gemini_llm, llm_request
):
  """Test a chunk holding only secondary candidates yields no partial response."""
  with mock.patch.object(gemini_llm, "api_client") as mock_client:
    mock_responses = [
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    index=0,
                    content=Content(
                        role="model", parts=[Part.from_text(text="Hello")]
                    ),
                    finish_reason=None,
                )
            ]
        ),
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    index=1,
                    content=Content(
                        role="model", parts=[Part.from_text(text="Other")]
                    ),
                    finish_reason=None,
                )
            ]
        ),
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    index=0,
                    content=Content(
                        role="model", parts=[Part.from_text(text=" world")]
                    ),
                    finish_reason=types.FinishReason.STOP,
                )
            ]
        ),
    ]

    async def mock_coro():
      return MockAsyncIterator(mock_responses)

    mock_client.aio.models.generate_content_stream.return_value = mock_coro()

    responses = [
        response
        async for response in gemini_llm.generate_content_async(
            llm_request, stream=True
        )
    ]

    assert len(responses) == 3
    assert [r.content.parts[0].text for r in responses] == [
        "Hello",
        " world",
        "Hello world",
    ]


@pytest.mark.asyncio
async def test_generate_content_async_stream_secondary_candidate_chunk_preserves_usage_metadata(
    gemini_llm, llm_request
):
  """Test that usage metadata on a chunk holding only secondary candidates is preserved."""
  with mock.patch.object(gemini_llm, "api_client") as mock_client:
    mock_responses = [
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    index=0,
                    content=Content(
                        role="model", parts=[Part.from_text(text="Hello")]
                    ),
                    finish_reason=None,
                )
            ]
        ),
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    index=1,
                    content=Content(
                        role="model", parts=[Part.from_text(text="Other")]
                    ),
                    finish_reason=types.FinishReason.STOP,
                )
            ],
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=10,
                candidates_token_count=5,
                total_token_count=15,
            ),
        ),
    ]

    async def mock_coro():
      return MockAsyncIterator(mock_responses)

    mock_client.aio.models.generate_content_stream.return_value = mock_coro()

    responses = [
        response
        async for response in gemini_llm.generate_content_async(
            llm_request, stream=True
        )
    ]

    assert responses[-1].usage_metadata is not None
    assert responses[-1].usage_metadata.total_token_count == 15


@pytest.mark.asyncio
async def test_interactions_api_forwards_request_service_tier(llm_request):
  """The tier the run asked for reaches the interactions transport."""
  gemini = Gemini(model="gemini-2.5-flash", use_interactions_api=True)
  llm_request.service_tier = "deferred"
  captured = {}

  async def fake_generate(**kwargs):
    captured.update(kwargs)
    yield LlmResponse(
        content=Content(role="model", parts=[Part.from_text(text="ok")])
    )

  with (
      mock.patch.object(gemini, "_preprocess_request", new=AsyncMock()),
      mock.patch(
          "google.adk.models.interactions_utils.generate_content_via_interactions",
          new=fake_generate,
      ),
  ):
    responses = [
        response
        async for response in gemini.generate_content_async(llm_request)
    ]

  assert responses[0].content.parts[0].text == "ok"
  assert captured["service_tier"] == "deferred"


@pytest.mark.asyncio
async def test_exclude_runtime_tag_hook_covers_connect(
    monkeypatch, llm_request
):
  """Live sessions on a caller-supplied client honor the hook."""
  monkeypatch.setenv(_AGENT_ENGINE_TELEMETRY_ENV_VARIABLE_NAME, "engine-id")
  mock_client = mock.MagicMock(spec=Client)
  mock_client.aio.live.connect.return_value = _MockLiveConnect()
  gemini = _NoRuntimeTagGemini(model="gemini-2.5-flash", client=mock_client)
  llm_request.live_connect_config = types.LiveConnectConfig()

  async with gemini.connect(llm_request):
    config = mock_client.aio.live.connect.call_args.kwargs["config"]

  _assert_untagged(config.http_options.headers)


@pytest.mark.asyncio
async def test_exclude_runtime_tag_hook_covers_interactions(llm_request):
  """The interactions path is told to leave out the runtime tag."""
  gemini = _NoRuntimeTagGemini(
      model="gemini-2.5-flash", use_interactions_api=True
  )
  captured = {}

  async def fake_generate(**kwargs):
    captured.update(kwargs)
    yield LlmResponse(
        content=Content(role="model", parts=[Part.from_text(text="ok")])
    )

  with (
      mock.patch.object(gemini, "_preprocess_request", new=AsyncMock()),
      mock.patch(
          "google.adk.models.interactions_utils.generate_content_via_interactions",
          new=fake_generate,
      ),
  ):
    _ = [r async for r in gemini.generate_content_async(llm_request)]

  assert captured["exclude_runtime_tag"] is True


@pytest.mark.asyncio
async def test_interactions_api_forwards_no_tier_when_unset(llm_request):
  """An untiered run forwards None rather than inventing a tier."""
  gemini = Gemini(model="gemini-2.5-flash", use_interactions_api=True)
  captured = {}

  async def fake_generate(**kwargs):
    captured.update(kwargs)
    yield LlmResponse(
        content=Content(role="model", parts=[Part.from_text(text="ok")])
    )

  with (
      mock.patch.object(gemini, "_preprocess_request", new=AsyncMock()),
      mock.patch(
          "google.adk.models.interactions_utils.generate_content_via_interactions",
          new=fake_generate,
      ),
  ):
    _ = [
        response
        async for response in gemini.generate_content_async(llm_request)
    ]

  assert captured["service_tier"] is None


@pytest.mark.parametrize(
    "enterprise_env,client_kwargs",
    [
        ("true", None),
        (None, {"enterprise": True}),
    ],
)
def test_gemini_api_client_with_projects_prefix_does_not_inject_metadata_project(
    monkeypatch: pytest.MonkeyPatch,
    enterprise_env: str | None,
    client_kwargs: dict | None,
):
  monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
  monkeypatch.delenv("GEMINI_API_KEY", raising=False)
  monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
  if enterprise_env:
    monkeypatch.setenv("GOOGLE_GENAI_USE_ENTERPRISE", enterprise_env)
  else:
    monkeypatch.delenv("GOOGLE_GENAI_USE_ENTERPRISE", raising=False)
  monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
  monkeypatch.setattr(
      "google.adk.utils._gcp_metadata.get_project_id_from_metadata",
      lambda: "host-metadata-project",
  )
  model = Gemini(
      model="projects/test-project/locations/test-location/publishers/google/models/gemini-2.5-pro",
      client_kwargs=client_kwargs,
  )
  with mock.patch("google.genai.Client", autospec=True) as mock_client:
    _ = model.api_client
  mock_client.assert_called_once()
  _, kwargs = mock_client.call_args
  assert kwargs.get("enterprise") is True
  assert "project" not in kwargs


@pytest.mark.parametrize(
    "enterprise_env,client_kwargs",
    [
        ("true", None),
        (None, {"enterprise": True}),
    ],
)
def test_gemini_live_api_client_with_projects_prefix_does_not_inject_metadata_project(
    monkeypatch: pytest.MonkeyPatch,
    enterprise_env: str | None,
    client_kwargs: dict | None,
):
  monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
  monkeypatch.delenv("GEMINI_API_KEY", raising=False)
  monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
  if enterprise_env:
    monkeypatch.setenv("GOOGLE_GENAI_USE_ENTERPRISE", enterprise_env)
  else:
    monkeypatch.delenv("GOOGLE_GENAI_USE_ENTERPRISE", raising=False)
  monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
  monkeypatch.setattr(
      "google.adk.utils._gcp_metadata.get_project_id_from_metadata",
      lambda: "host-metadata-project",
  )
  model = Gemini(
      model="projects/test-project/locations/test-location/publishers/google/models/gemini-2.5-pro",
      client_kwargs=client_kwargs,
  )
  with mock.patch("google.genai.Client", autospec=True) as mock_client:
    _ = model._live_api_client
  assert mock_client.call_count == 2
  _, kwargs = mock_client.call_args_list[1]
  assert kwargs.get("enterprise") is True
  assert "project" not in kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_generate_content_default_dev_caller_client_uses_v1beta(
    llm_request,
    stream: bool,
):
  """Default Developer API caller clients write and send v1beta on request config."""
  client = mock.MagicMock(spec=Client)
  client.vertexai = False
  client.is_default_api_version = True
  response = types.GenerateContentResponse(
      candidates=[
          types.Candidate(
              content=types.Content(
                  role="model", parts=[types.Part.from_text(text="hi")]
              )
          )
      ]
  )
  if stream:

    async def _fake_stream(**kwargs):
      del kwargs

      async def _gen():
        yield response

      return _gen()

    mock_call = mock.AsyncMock(side_effect=_fake_stream)
    client.aio = SimpleNamespace(
        models=SimpleNamespace(generate_content_stream=mock_call)
    )
  else:
    mock_call = mock.AsyncMock(return_value=response)
    client.aio = SimpleNamespace(
        models=SimpleNamespace(generate_content=mock_call)
    )

  gemini = Gemini(model="gemini-2.5-flash", client=client)
  responses = [
      r async for r in gemini.generate_content_async(llm_request, stream=stream)
  ]
  assert responses

  sent_config = mock_call.call_args.kwargs["config"]
  assert sent_config is llm_request.config
  assert sent_config.http_options.api_version == "v1beta"
  assert llm_request.config.http_options.api_version == "v1beta"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "vertexai",
        "is_default",
        "model_api_version",
        "request_api_version",
        "expected",
    ),
    [
        (False, False, None, None, None),
        (False, False, "", None, None),
        (False, False, "v1alpha", "", ""),
        (True, True, None, None, None),
        (False, True, "", None, "v1beta"),
        (False, True, "v1", None, "v1"),
        (False, True, None, "v1alpha", "v1alpha"),
        (False, True, None, "", ""),
        (False, True, "v1alpha", "", ""),
    ],
)
async def test_generate_content_caller_client_respects_explicit_versions_and_vertex(
    llm_request,
    vertexai: bool,
    is_default: bool,
    model_api_version: str | None,
    request_api_version: str | None,
    expected: str | None,
):
  """Explicit model, request, and client versions and Vertex skip fallback."""
  client = mock.MagicMock(spec=Client)
  client.vertexai = vertexai
  client.is_default_api_version = is_default
  generate_content = mock.AsyncMock(
      return_value=types.GenerateContentResponse(candidates=[])
  )
  client.aio = SimpleNamespace(
      models=SimpleNamespace(generate_content=generate_content)
  )
  if request_api_version is not None:
    llm_request.config.http_options = types.HttpOptions(
        api_version=request_api_version
    )

  gemini = Gemini(
      model="gemini-2.5-flash",
      client=client,
      api_version=model_api_version,
  )
  _ = [r async for r in gemini.generate_content_async(llm_request)]

  sent_config = generate_content.call_args.kwargs["config"]
  assert sent_config.http_options.api_version == expected


@pytest.mark.asyncio
async def test_connect_caller_default_dev_client_uses_v1beta_in_handshake(
    llm_request,
):
  """Live handshake uses v1beta for a default Developer API caller client."""
  from google.genai import live as genai_live  # pylint: disable=g-import-not-at-top

  class _DefaultVersionClient(Client):

    @property
    def is_default_api_version(self) -> bool:
      return True

  client = _DefaultVersionClient(
      api_key="test-api-key",
      http_options=types.HttpOptions(api_version="v1"),
  )
  assert client._api_client._http_options.api_version == "v1"
  gemini = Gemini(model="gemini-2.5-flash", client=client)
  llm_request.live_connect_config = types.LiveConnectConfig()
  captured: dict[str, object] = {}

  def record_handshake(uri, additional_headers=None, **kwargs):
    del kwargs
    captured["uri"] = uri
    captured["headers"] = dict(additional_headers or {})
    raise ConnectionError("live handshake recorded")

  with mock.patch.object(
      genai_live, "ws_connect", side_effect=record_handshake, autospec=True
  ):
    with pytest.raises(ConnectionError):
      async with gemini.connect(llm_request):
        pass

  assert ".v1beta." in str(captured["uri"])
  assert llm_request.live_connect_config.http_options is None
  assert client._api_client._http_options.api_version == "v1"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    (
        "vertexai",
        "is_default",
        "model_api_version",
        "request_api_version",
        "expected",
    ),
    [
        (False, True, None, None, "v1beta"),
        (False, False, None, None, None),
        (False, False, "v1alpha", None, None),
        (True, True, None, None, None),
        (True, True, "v1beta1", None, None),
        (False, True, "v1alpha", None, "v1alpha"),
        (False, True, "v1alpha", "v1", "v1"),
        (False, True, None, "v1", "v1"),
    ],
)
async def test_connect_caller_client_api_version_precedence(
    llm_request,
    vertexai: bool,
    is_default: bool,
    model_api_version: str | None,
    request_api_version: str | None,
    expected: str | None,
):
  """Live connect honors explicit versions and Vertex over v1beta fallback."""
  client = mock.MagicMock(spec=Client)
  client.vertexai = vertexai
  client.is_default_api_version = is_default

  class _LiveConnectContext:

    async def __aenter__(self):
      return mock.AsyncMock()

    async def __aexit__(self, *args):
      pass

  connect = mock.Mock(return_value=_LiveConnectContext())
  client.aio = SimpleNamespace(live=SimpleNamespace(connect=connect))
  llm_request.live_connect_config = types.LiveConnectConfig(
      http_options=(
          types.HttpOptions(api_version=request_api_version)
          if request_api_version is not None
          else None
      )
  )
  gemini = Gemini(
      model="gemini-2.5-flash",
      client=client,
      api_version=model_api_version,
  )
  with mock.patch.object(
      google_llm_module, "GeminiLlmConnection", autospec=True
  ):
    async with gemini.connect(llm_request):
      pass

  sent_config = connect.call_args.kwargs["config"]
  actual = (
      sent_config.http_options.api_version if sent_config.http_options else None
  )
  assert actual == expected


@pytest.mark.asyncio
async def test_generate_content_with_cache_and_explicit_model_api_version():
  """Explicit Gemini.api_version reaches context cache creation for caller clients."""
  client = mock.MagicMock(spec=Client)
  client.vertexai = False
  client.is_default_api_version = True
  created_cache = SimpleNamespace(name="cachedContents/explicit-v1alpha")
  create_cache = mock.AsyncMock(return_value=created_cache)
  generate_content = mock.AsyncMock(
      return_value=types.GenerateContentResponse(
          candidates=[
              types.Candidate(
                  content=types.Content(
                      role="model", parts=[types.Part.from_text(text="ok")]
                  )
              )
          ]
      )
  )
  client.aio = SimpleNamespace(
      caches=SimpleNamespace(create=create_cache, delete=mock.AsyncMock()),
      models=SimpleNamespace(generate_content=generate_content),
  )
  gemini = Gemini(
      model="gemini-2.5-flash",
      client=client,
      api_version="v1alpha",
  )
  cache_config = ContextCacheConfig(min_tokens=100)
  system_instruction = "System instruction. " * 300
  base_contents = [
      types.Content(role="user", parts=[types.Part.from_text(text="Turn 1")]),
  ]
  turn_1_request = LlmRequest(
      model="gemini-2.5-flash",
      contents=list(base_contents),
      config=types.GenerateContentConfig(system_instruction=system_instruction),
      cache_config=cache_config,
  )
  turn_1_responses = [
      r async for r in gemini.generate_content_async(turn_1_request)
  ]
  turn_2_request = LlmRequest(
      model="gemini-2.5-flash",
      contents=[
          *base_contents,
          types.Content(role="model", parts=[types.Part.from_text(text="ok")]),
          types.Content(
              role="user", parts=[types.Part.from_text(text="Turn 2")]
          ),
      ],
      config=types.GenerateContentConfig(system_instruction=system_instruction),
      cache_config=cache_config,
      cache_metadata=turn_1_responses[0].cache_metadata,
      cacheable_contents_token_count=10_000,
  )
  _ = [r async for r in gemini.generate_content_async(turn_2_request)]

  sent_cache_config = create_cache.call_args.kwargs["config"]
  assert sent_cache_config.http_options.api_version == "v1alpha"
  sent_config = generate_content.call_args.kwargs["config"]
  assert sent_config.http_options.api_version == "v1alpha"


@pytest.mark.asyncio
async def test_adk_built_client_with_explicit_api_version_keeps_cache_scope_unchanged(
    monkeypatch,
):
  """ADK-built clients with api_version keep existing cache config and scope."""
  monkeypatch.setenv("GOOGLE_API_KEY", "test-api-key")
  monkeypatch.delenv("GOOGLE_GENAI_USE_VERTEXAI", raising=False)
  monkeypatch.delenv("GOOGLE_GENAI_USE_ENTERPRISE", raising=False)
  gemini = Gemini(model="gemini-2.5-flash", api_version="v1alpha")
  client = gemini.api_client
  created_cache = SimpleNamespace(name="cachedContents/adk-built")
  create_cache = mock.AsyncMock(return_value=created_cache)
  generate_content = mock.AsyncMock(
      return_value=types.GenerateContentResponse(
          candidates=[
              types.Candidate(
                  content=types.Content(
                      role="model", parts=[types.Part.from_text(text="ok")]
                  )
              )
          ]
      )
  )
  cache_config = ContextCacheConfig(min_tokens=100)
  system_instruction = "System instruction. " * 300
  base_contents = [
      types.Content(role="user", parts=[types.Part.from_text(text="Turn 1")]),
  ]
  with (
      mock.patch.object(client.aio.caches, "create", create_cache),
      mock.patch.object(
          client.aio.models, "generate_content", generate_content
      ),
  ):
    turn_1_request = LlmRequest(
        model="gemini-2.5-flash",
        contents=list(base_contents),
        config=types.GenerateContentConfig(
            system_instruction=system_instruction
        ),
        cache_config=cache_config,
    )
    turn_1_responses = [
        r async for r in gemini.generate_content_async(turn_1_request)
    ]
    turn_2_request = LlmRequest(
        model="gemini-2.5-flash",
        contents=[
            *base_contents,
            types.Content(
                role="model", parts=[types.Part.from_text(text="ok")]
            ),
            types.Content(
                role="user", parts=[types.Part.from_text(text="Turn 2")]
            ),
        ],
        config=types.GenerateContentConfig(
            system_instruction=system_instruction
        ),
        cache_config=cache_config,
        cache_metadata=turn_1_responses[0].cache_metadata,
        cacheable_contents_token_count=10_000,
    )
    _ = [r async for r in gemini.generate_content_async(turn_2_request)]

  sent_cache_config = create_cache.call_args.kwargs["config"]
  assert sent_cache_config.http_options is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("is_default", "request_api_version", "expected_cache_version"),
    [
        (True, None, "v1beta"),
        (True, "v1alpha", "v1alpha"),
        (False, "v1alpha", None),
    ],
)
async def test_generate_content_with_cache_forwards_resolved_api_version(
    is_default: bool,
    request_api_version: str | None,
    expected_cache_version: str | None,
):
  """Default dev clients forward resolved request api_version to cache manager."""
  client = mock.MagicMock(spec=Client)
  client.vertexai = False
  client.is_default_api_version = is_default
  created_cache = SimpleNamespace(name="cachedContents/resolved")
  create_cache = mock.AsyncMock(return_value=created_cache)
  generate_content = mock.AsyncMock(
      return_value=types.GenerateContentResponse(
          candidates=[
              types.Candidate(
                  content=types.Content(
                      role="model", parts=[types.Part.from_text(text="ok")]
                  )
              )
          ]
      )
  )
  client.aio = SimpleNamespace(
      caches=SimpleNamespace(create=create_cache, delete=mock.AsyncMock()),
      models=SimpleNamespace(generate_content=generate_content),
  )
  gemini = Gemini(model="gemini-2.5-flash", client=client)
  cache_config = ContextCacheConfig(min_tokens=100)
  system_instruction = "System instruction. " * 300
  base_contents = [
      types.Content(role="user", parts=[types.Part.from_text(text="Turn 1")]),
  ]

  def _make_config() -> types.GenerateContentConfig:
    return types.GenerateContentConfig(
        system_instruction=system_instruction,
        http_options=(
            types.HttpOptions(api_version=request_api_version)
            if request_api_version is not None
            else None
        ),
    )

  turn_1_request = LlmRequest(
      model="gemini-2.5-flash",
      contents=list(base_contents),
      config=_make_config(),
      cache_config=cache_config,
  )
  turn_1_responses = [
      r async for r in gemini.generate_content_async(turn_1_request)
  ]
  turn_2_request = LlmRequest(
      model="gemini-2.5-flash",
      contents=[
          *base_contents,
          types.Content(role="model", parts=[types.Part.from_text(text="ok")]),
          types.Content(
              role="user", parts=[types.Part.from_text(text="Turn 2")]
          ),
      ],
      config=_make_config(),
      cache_config=cache_config,
      cache_metadata=turn_1_responses[0].cache_metadata,
      cacheable_contents_token_count=10_000,
  )
  _ = [r async for r in gemini.generate_content_async(turn_2_request)]

  sent_cache_config = create_cache.call_args.kwargs["config"]
  actual_cache_version = (
      sent_cache_config.http_options.api_version
      if sent_cache_config.http_options is not None
      else None
  )
  assert actual_cache_version == expected_cache_version


@pytest.mark.parametrize(
    "tools",
    [
        pytest.param(
            [
                types.Tool(
                    retrieval=types.Retrieval(
                        vertex_ai_search=types.VertexAISearch(
                            datastore=(
                                "projects/p/locations/global/collections/"
                                "default_collection/dataStores/ds"
                            )
                        )
                    )
                )
            ],
            id="vertex_ai_search",
        ),
        pytest.param(
            [types.Tool(google_search=types.GoogleSearch())],
            id="google_search",
        ),
        pytest.param(
            [types.Tool(google_search_retrieval=types.GoogleSearchRetrieval())],
            id="google_search_retrieval",
        ),
        pytest.param(
            [types.Tool(enterprise_web_search=types.EnterpriseWebSearch())],
            id="enterprise_web_search",
        ),
        pytest.param(
            [types.Tool(google_maps=types.GoogleMaps())],
            id="google_maps",
        ),
        pytest.param(
            [types.Tool(url_context=types.UrlContext())],
            id="url_context",
        ),
        pytest.param(
            [types.Tool(file_search=types.FileSearch())],
            id="file_search",
        ),
        pytest.param(
            [types.Tool(parallel_ai_search=types.ToolParallelAiSearch())],
            id="parallel_ai_search",
        ),
        pytest.param(
            [types.Tool(exa_ai_search=types.ToolExaAiSearch())],
            id="exa_ai_search",
        ),
        pytest.param(
            [
                types.Tool(google_search=types.GoogleSearch()),
                types.Tool(url_context=types.UrlContext()),
            ],
            id="multiple_grounding_tools",
        ),
        pytest.param(
            [
                types.Tool(
                    retrieval=types.Retrieval(
                        vertex_ai_search=types.VertexAISearch(
                            datastore=(
                                "projects/p/locations/global/collections/"
                                "default_collection/dataStores/ds"
                            )
                        )
                    ),
                    function_declarations=[],
                )
            ],
            id="grounding_with_empty_function_declarations",
        ),
        pytest.param(
            [
                types.Tool(google_search=types.GoogleSearch()),
                types.Tool(),
            ],
            id="grounding_with_empty_sibling_tool",
        ),
        pytest.param(
            [
                types.Tool(
                    retrieval=types.Retrieval(
                        vertex_ai_search=types.VertexAISearch(
                            datastore=(
                                "projects/p/locations/global/collections/"
                                "default_collection/dataStores/ds"
                            )
                        )
                    )
                ),
                types.Tool(function_declarations=[]),
            ],
            id="grounding_with_empty_sibling_function_declarations",
        ),
    ],
)
async def test_warns_on_any_mode_with_grounding_only_tools(
    gemini_llm, llm_request, generate_content_response, caplog, tools
):
  """Logs a warning when ANY mode is used with only built-in grounding tools."""
  llm_request.config = types.GenerateContentConfig(
      tools=tools,
      tool_config=types.ToolConfig(
          function_calling_config=types.FunctionCallingConfig(
              mode=types.FunctionCallingConfigMode.ANY
          )
      ),
  )

  with mock.patch.object(gemini_llm, "api_client") as mock_client:

    async def mock_coro():
      return generate_content_response

    mock_client.aio.models.generate_content.return_value = mock_coro()

    with caplog.at_level(logging.WARNING, logger="google_adk"):
      async for _ in gemini_llm.generate_content_async(
          llm_request, stream=False
      ):
        pass

  warnings_logged = [
      record
      for record in caplog.records
      if record.levelno == logging.WARNING
      and "FunctionCallingConfigMode.ANY" in record.getMessage()
  ]
  assert len(warnings_logged) == 1
  assert warnings_logged[0].name == "google_adk.google.adk.models.google_llm"
  assert "FunctionCallingConfigMode.AUTO" in warnings_logged[0].getMessage()
  assert "allowed_function_names" in warnings_logged[0].getMessage()
  _, call_kwargs = mock_client.aio.models.generate_content.call_args
  assert (
      call_kwargs["config"].tool_config.function_calling_config.mode
      == types.FunctionCallingConfigMode.ANY
  )


@pytest.mark.parametrize(
    "mutator",
    [
        pytest.param(
            lambda cfg: setattr(
                cfg,
                "tool_config",
                types.ToolConfig(
                    function_calling_config=types.FunctionCallingConfig(
                        mode=types.FunctionCallingConfigMode.ANY,
                        allowed_function_names=["vertex_ai_search"],
                    )
                ),
            ),
            id="with_allowed_function_names",
        ),
        pytest.param(
            lambda cfg: setattr(
                cfg,
                "tool_config",
                {"function_calling_config": {"mode": "ANY"}},
            ),
            id="dict_tool_config_snake_case",
        ),
        pytest.param(
            lambda cfg: setattr(
                cfg,
                "tool_config",
                {"functionCallingConfig": {"mode": "any"}},
            ),
            id="dict_tool_config_camel_case_lowercase",
        ),
        pytest.param(
            lambda cfg: setattr(
                cfg.tool_config.function_calling_config, "mode", "any"
            ),
            id="post_construction_lowercase_mode",
        ),
    ],
)
async def test_warns_on_any_mode_tool_config_variants(
    gemini_llm, llm_request, generate_content_response, caplog, mutator
):
  """Logs a warning across typed, dict-mutated, and lowercase ANY configs."""
  llm_request.config = types.GenerateContentConfig(
      tools=[types.Tool(google_search=types.GoogleSearch())],
      tool_config=types.ToolConfig(
          function_calling_config=types.FunctionCallingConfig(
              mode=types.FunctionCallingConfigMode.AUTO
          )
      ),
  )
  mutator(llm_request.config)

  with mock.patch.object(gemini_llm, "api_client") as mock_client:

    async def mock_coro():
      return generate_content_response

    mock_client.aio.models.generate_content.return_value = mock_coro()

    with caplog.at_level(logging.WARNING, logger="google_adk"):
      async for _ in gemini_llm.generate_content_async(
          llm_request, stream=False
      ):
        pass

  warnings_logged = [
      record
      for record in caplog.records
      if record.levelno == logging.WARNING
      and "FunctionCallingConfigMode.ANY" in record.getMessage()
  ]
  assert len(warnings_logged) == 1
  assert warnings_logged[0].name == "google_adk.google.adk.models.google_llm"


async def test_vertex_ai_search_tool_with_any_mode_logs_warning(
    gemini_llm, llm_request, generate_content_response, caplog
):
  """Logs a warning when VertexAiSearchTool populates a request with ANY."""
  llm_request.model = "gemini-2.5-flash"
  llm_request.config = types.GenerateContentConfig(
      tool_config=types.ToolConfig(
          function_calling_config=types.FunctionCallingConfig(
              mode=types.FunctionCallingConfigMode.ANY
          )
      )
  )
  tool = VertexAiSearchTool(
      data_store_id=(
          "projects/p/locations/global/collections/"
          "default_collection/dataStores/ds"
      )
  )
  await tool.process_llm_request(
      tool_context=mock.MagicMock(),
      llm_request=llm_request,
  )

  with mock.patch.object(gemini_llm, "api_client") as mock_client:

    async def mock_coro():
      return generate_content_response

    mock_client.aio.models.generate_content.return_value = mock_coro()

    with caplog.at_level(logging.WARNING, logger="google_adk"):
      async for _ in gemini_llm.generate_content_async(
          llm_request, stream=False
      ):
        pass

  warnings_logged = [
      record
      for record in caplog.records
      if record.levelno == logging.WARNING
      and "FunctionCallingConfigMode.ANY" in record.getMessage()
  ]
  assert len(warnings_logged) == 1
  assert warnings_logged[0].name == "google_adk.google.adk.models.google_llm"
  _, call_kwargs = mock_client.aio.models.generate_content.call_args
  assert (
      call_kwargs["config"].tool_config.function_calling_config.mode
      == types.FunctionCallingConfigMode.ANY
  )


async def test_stream_warns_on_any_mode_with_grounding_only_tools(
    gemini_llm, llm_request, generate_content_response, caplog
):
  """Logs a warning on streaming calls when ANY mode has only grounding."""
  llm_request.config = types.GenerateContentConfig(
      tools=[types.Tool(google_search=types.GoogleSearch())],
      tool_config=types.ToolConfig(
          function_calling_config=types.FunctionCallingConfig(
              mode=types.FunctionCallingConfigMode.ANY
          )
      ),
  )

  with mock.patch.object(gemini_llm, "api_client") as mock_client:

    async def mock_coro():
      return MockAsyncIterator([generate_content_response])

    mock_client.aio.models.generate_content_stream.return_value = mock_coro()

    with caplog.at_level(logging.WARNING, logger="google_adk"):
      async for _ in gemini_llm.generate_content_async(
          llm_request, stream=True
      ):
        pass

  warnings_logged = [
      record
      for record in caplog.records
      if record.levelno == logging.WARNING
      and "FunctionCallingConfigMode.ANY" in record.getMessage()
  ]
  assert len(warnings_logged) == 1
  assert warnings_logged[0].name == "google_adk.google.adk.models.google_llm"
  assert "FunctionCallingConfigMode.AUTO" in warnings_logged[0].getMessage()
  _, call_kwargs = mock_client.aio.models.generate_content_stream.call_args
  assert (
      call_kwargs["config"].tool_config.function_calling_config.mode
      == types.FunctionCallingConfigMode.ANY
  )


def _sample_callable_tool() -> str:
  return "ok"


@pytest.mark.parametrize(
    "tools,mode",
    [
        pytest.param(
            [types.Tool(google_search=types.GoogleSearch())],
            types.FunctionCallingConfigMode.AUTO,
            id="auto_mode",
        ),
        pytest.param(
            [types.Tool(google_search=types.GoogleSearch())],
            types.FunctionCallingConfigMode.VALIDATED,
            id="validated_mode",
        ),
        pytest.param(
            [types.Tool(google_search=types.GoogleSearch())],
            types.FunctionCallingConfigMode.NONE,
            id="none_mode",
        ),
        pytest.param(
            [types.Tool(google_search=types.GoogleSearch())],
            None,
            id="unset_tool_config",
        ),
        pytest.param(
            [
                types.Tool(google_search=types.GoogleSearch()),
                types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(name="my_func")
                    ]
                ),
            ],
            types.FunctionCallingConfigMode.ANY,
            id="grounding_plus_function_declaration",
        ),
        pytest.param(
            [
                types.Tool(
                    google_search=types.GoogleSearch(),
                    function_declarations=[
                        types.FunctionDeclaration(name="my_func")
                    ],
                )
            ],
            types.FunctionCallingConfigMode.ANY,
            id="single_tool_with_grounding_and_function_declaration",
        ),
        pytest.param(
            [types.Tool(code_execution=types.ToolCodeExecution())],
            types.FunctionCallingConfigMode.ANY,
            id="code_execution_only",
        ),
        pytest.param(
            [
                types.Tool(google_search=types.GoogleSearch()),
                types.Tool(code_execution=types.ToolCodeExecution()),
            ],
            types.FunctionCallingConfigMode.ANY,
            id="grounding_plus_code_execution",
        ),
        pytest.param(
            [
                types.Tool(google_search=types.GoogleSearch()),
                types.Tool(computer_use=types.ComputerUse()),
            ],
            types.FunctionCallingConfigMode.ANY,
            id="grounding_plus_computer_use",
        ),
        pytest.param(
            [
                types.Tool(google_search=types.GoogleSearch()),
                types.Tool(mcp_servers=[types.McpServer(name="my_server")]),
            ],
            types.FunctionCallingConfigMode.ANY,
            id="grounding_plus_mcp_servers",
        ),
        pytest.param(
            [
                types.Tool(google_search=types.GoogleSearch()),
                _sample_callable_tool,
            ],
            types.FunctionCallingConfigMode.ANY,
            id="grounding_plus_callable_tool",
        ),
        pytest.param(
            [],
            types.FunctionCallingConfigMode.ANY,
            id="empty_tools",
        ),
        pytest.param(
            [types.Tool()],
            types.FunctionCallingConfigMode.ANY,
            id="empty_tool_object",
        ),
        pytest.param(
            [types.Tool(function_declarations=[])],
            types.FunctionCallingConfigMode.ANY,
            id="empty_function_declarations_only",
        ),
    ],
)
async def test_no_warning_for_valid_mode_or_non_grounding_tools(
    gemini_llm, llm_request, generate_content_response, caplog, tools, mode
):
  """Does not warn when mode is not ANY or non-grounding tools are present."""
  tool_config = (
      types.ToolConfig(
          function_calling_config=types.FunctionCallingConfig(mode=mode)
      )
      if mode is not None
      else None
  )
  llm_request.config = types.GenerateContentConfig(
      tools=tools,
      tool_config=tool_config,
  )

  with mock.patch.object(gemini_llm, "api_client") as mock_client:

    async def mock_coro():
      return generate_content_response

    mock_client.aio.models.generate_content.return_value = mock_coro()

    with caplog.at_level(logging.WARNING, logger="google_adk"):
      async for _ in gemini_llm.generate_content_async(
          llm_request, stream=False
      ):
        pass

  warnings_logged = [
      record
      for record in caplog.records
      if record.levelno == logging.WARNING
      and "FunctionCallingConfigMode.ANY" in record.getMessage()
  ]
  assert not warnings_logged


async def test_interactions_api_does_not_warn_on_any_mode_with_grounding_only(
    llm_request, caplog
):
  """Does not warn on Interactions API where tool_config is not forwarded."""
  gemini = Gemini(model="gemini-2.5-flash", use_interactions_api=True)
  llm_request.config = types.GenerateContentConfig(
      tools=[types.Tool(google_search=types.GoogleSearch())],
      tool_config=types.ToolConfig(
          function_calling_config=types.FunctionCallingConfig(
              mode=types.FunctionCallingConfigMode.ANY
          )
      ),
  )

  async def generate_via_interactions(_llm_request, _stream):
    yield LlmResponse(
        content=Content(
            role="model", parts=[Part.from_text(text="interaction response")]
        )
    )

  with mock.patch.object(
      gemini,
      "_generate_content_via_interactions",
      new=generate_via_interactions,
  ):
    with caplog.at_level(logging.WARNING, logger="google_adk"):
      async for _ in gemini.generate_content_async(llm_request, stream=False):
        pass

  warnings_logged = [
      record
      for record in caplog.records
      if record.levelno == logging.WARNING
      and "FunctionCallingConfigMode.ANY" in record.getMessage()
  ]
  assert not warnings_logged


class _FakeCacheBackend:
  """Serves generate_content and rejects requests that name a lost cache."""

  def __init__(self, error: ClientError):
    self.error = error
    self.caches: set[str] = set()
    self.created: list[str] = []
    self.requests: list[tuple[list[types.Content], Any]] = []
    self.client = mock.MagicMock(spec=Client)
    self.client.vertexai = False
    self.client.is_default_api_version = True
    self.client.aio = SimpleNamespace(
        caches=SimpleNamespace(
            create=self._create, delete=mock.AsyncMock(return_value=None)
        ),
        models=SimpleNamespace(
            generate_content=self._generate,
            generate_content_stream=self._generate_stream,
        ),
    )

  async def _create(self, *, model, config):
    name = f"cachedContents/{len(self.created)}"
    self.created.append(name)
    self.caches.add(name)
    return SimpleNamespace(name=name)

  async def _generate(self, *, model, contents, config):
    self.requests.append((list(contents), config.model_copy()))
    if config.cached_content and config.cached_content not in self.caches:
      raise self.error
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(
                    role="model", parts=[types.Part.from_text(text="ok")]
                ),
                finish_reason=types.FinishReason.STOP,
            )
        ]
    )

  async def _generate_stream(self, *, model, contents, config):
    async def responses():
      yield await self._generate(model=model, contents=contents, config=config)

    return responses()


def _missing_cache_error(
    code: int = 403,
    message: str = "CachedContent not found (or permission denied)",
) -> ClientError:
  return ClientError(code, {"error": {"code": code, "message": message}})


async def _run_cached_turn(
    backend: _FakeCacheBackend,
    turn: int,
    cache_metadata: CacheMetadata | None,
    *,
    stream: bool = False,
    seed: str | None = None,
) -> LlmResponse:
  contents = []
  for i in range(turn):
    contents.append(types.UserContent(f"question {i}"))
    contents.append(types.ModelContent(f"answer {i}"))
  contents.append(types.UserContent(f"question {turn}"))
  request = LlmRequest(
      model="gemini-2.5-flash",
      contents=contents,
      config=types.GenerateContentConfig(
          system_instruction="System instruction. " * 300,
          tools=[
              types.Tool(
                  function_declarations=[types.FunctionDeclaration(name="t")]
              )
          ],
          tool_config=types.ToolConfig(
              function_calling_config=types.FunctionCallingConfig(
                  mode=types.FunctionCallingConfigMode.AUTO
              )
          ),
          cached_content=seed,
      ),
      cache_config=ContextCacheConfig(min_tokens=100),
      cache_metadata=cache_metadata,
      cacheable_contents_token_count=10_000,
  )
  gemini = Gemini(model="gemini-2.5-flash", client=backend.client)
  responses = [
      r async for r in gemini.generate_content_async(request, stream=stream)
  ]
  return responses[-1]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "code, message",
    [
        (403, "CachedContent not found (or permission denied)"),
        (400, "Cache content 7016131366404227072 is expired."),
        (400, "Invalid resource state for cache content 7016131366404227072."),
        (404, "Cached content 7016131366404227072 is not found."),
    ],
)
@pytest.mark.asyncio
async def test_missing_context_cache_is_replaced(stream, code, message):
  """A lost cache costs one retry instead of failing until its TTL passes."""
  backend = _FakeCacheBackend(_missing_cache_error(code, message))
  first = await _run_cached_turn(backend, 0, None, stream=stream)
  second = await _run_cached_turn(
      backend, 1, first.cache_metadata, stream=stream
  )
  assert second.cache_metadata.cache_name == "cachedContents/0"

  backend.caches.clear()
  backend.requests.clear()
  third = await _run_cached_turn(
      backend, 2, second.cache_metadata, stream=stream
  )

  assert third.content.parts[0].text == "ok"
  assert third.cache_metadata.cache_name is None
  assert len(backend.requests) == 2
  contents, config = backend.requests[-1]
  assert [c.parts[0].text for c in contents] == [
      "question 0",
      "answer 0",
      "question 1",
      "answer 1",
      "question 2",
  ]
  assert config.cached_content is None
  assert config.system_instruction == "System instruction. " * 300
  assert config.tools[0].function_declarations[0].name == "t"
  assert config.tool_config is not None
  assert config.http_options.headers

  fourth = await _run_cached_turn(
      backend, 3, third.cache_metadata, stream=stream
  )
  assert fourth.cache_metadata.cache_name == "cachedContents/1"


@pytest.mark.parametrize(
    "error",
    [
        _missing_cache_error(403, "The caller does not have permission"),
        _missing_cache_error(400, "Cached content is too small."),
        _missing_cache_error(429, "Cached content quota not found"),
    ],
)
@pytest.mark.asyncio
async def test_other_errors_with_context_cache_are_not_retried(error):
  backend = _FakeCacheBackend(error)
  first = await _run_cached_turn(backend, 0, None)
  second = await _run_cached_turn(backend, 1, first.cache_metadata)
  backend.caches.clear()
  backend.requests.clear()

  with pytest.raises(ClientError):
    await _run_cached_turn(backend, 2, second.cache_metadata)

  assert len(backend.requests) == 1


@pytest.mark.asyncio
async def test_missing_user_created_context_cache_is_reported():
  """A user's cache may hold content that the request alone does not have."""
  backend = _FakeCacheBackend(_missing_cache_error())

  with pytest.raises(ClientError, match="CachedContent not found"):
    await _run_cached_turn(backend, 0, None, seed="cachedContents/seed")

  assert len(backend.requests) == 1
