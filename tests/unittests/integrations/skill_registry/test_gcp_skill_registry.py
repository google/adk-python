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

"""Tests for GCP Skill Registry."""

import io
import logging
import os
import ssl
from unittest import mock
import zipfile

from google.adk.integrations.skill_registry import gcp_skill_registry
from google.adk.utils._google_client_headers import merge_tracking_headers
import httpx
import pytest


@pytest.fixture(autouse=True)
def mock_env():
  """Fixture to mock environment variables."""
  with mock.patch.dict(
      os.environ,
      {
          "GOOGLE_CLOUD_PROJECT": "test-project",
          "GOOGLE_CLOUD_LOCATION": "us-central1",
      },
  ):
    yield


@pytest.fixture(autouse=True)
def mock_google_auth():
  """Fixture to mock google.auth.default."""
  mock_creds = mock.MagicMock()
  mock_creds.valid = True
  mock_creds.token = "fake-token"
  mock_creds.quota_project_id = None
  with mock.patch(
      "google.auth.default", return_value=(mock_creds, "test-project")
  ):
    yield mock_creds


@pytest.fixture(autouse=True)
def disable_mtls_by_default():
  """Fixture to disable mTLS by default for unit tests."""
  with (
      mock.patch(
          "google.adk.utils._mtls_utils.use_client_cert_effective",
          return_value=False,
      ),
      mock.patch(
          "google.auth.transport.mtls.has_default_client_cert_source",
          return_value=False,
      ),
  ):
    yield


def _create_fake_zip_bytes():
  """Creates a fake zip file in memory and returns its bytes."""
  zip_buffer = io.BytesIO()
  with zipfile.ZipFile(zip_buffer, "w") as z:
    z.writestr(
        "SKILL.md", "---\nname: my-skill\ndescription: test\n---\n# My Skill\n"
    )
  return zip_buffer.getvalue()


@pytest.mark.asyncio
async def test_get_skill_success():
  """Verifies that get_skill successfully fetches and loads a skill in memory."""
  registry = gcp_skill_registry.GCPSkillRegistry()

  fake_zip = _create_fake_zip_bytes()

  mock_response1 = mock.MagicMock()
  mock_response1.status_code = 200
  mock_response1.json.return_value = {
      "name": "projects/test-project/locations/us-central1/skills/my-skill",
      "defaultRevision": (
          "projects/test-project/locations/us-central1/skills/my-skill/revisions/rev-123"
      ),
  }

  mock_response2 = mock.MagicMock()
  mock_response2.status_code = 200
  mock_response2.content = fake_zip

  async def mock_get(url, *unused_args, **kwargs):
    if "alt=media" in str(url) or (
        kwargs.get("params") and kwargs.get("params").get("alt") == "media"
    ):
      return mock_response2
    return mock_response1

  with mock.patch(
      "httpx.AsyncClient.get", side_effect=mock_get
  ) as mock_get_called:
    skill = await registry.get_skill(name="my-skill")

  assert skill.frontmatter.name == "my-skill"
  assert skill.frontmatter.description == "test"
  assert skill.instructions == "# My Skill"
  assert skill._uri == (
      "https://agentregistry.googleapis.com/v1alpha/projects/test-project/"
      "locations/us-central1/skills/my-skill/revisions/rev-123"
  )

  mock_get_called.assert_has_calls([
      mock.call(
          "https://agentregistry.googleapis.com/v1alpha/projects/test-project/locations/us-central1/skills/my-skill",
          headers=merge_tracking_headers({
              "Authorization": "Bearer fake-token",
              "Content-Type": "application/json",
              "x-goog-user-project": "test-project",
          }),
          params=None,
      ),
      mock.call(
          "https://agentregistry.googleapis.com/v1alpha/projects/test-project/locations/us-central1/skills/my-skill/revisions/rev-123",
          headers=merge_tracking_headers({
              "Authorization": "Bearer fake-token",
              "Content-Type": "application/json",
              "x-goog-user-project": "test-project",
          }),
          params={"alt": "media"},
      ),
  ])


@pytest.mark.asyncio
async def test_search_skills_success():
  """Verifies that search_skills successfully returns frontmatter list."""
  registry = gcp_skill_registry.GCPSkillRegistry()

  mock_response = mock.MagicMock()
  mock_response.status_code = 200
  mock_response.json.return_value = {
      "skills": [
          {
              "name": (
                  "projects/test-project/locations/us-central1/skills/skill1"
              ),
              "description": "Description 1",
          },
          {
              "name": (
                  "projects/test-project/locations/us-central1/skills/skill2"
              ),
              "description": "Description 2",
          },
      ]
  }

  with mock.patch(
      "httpx.AsyncClient.post", return_value=mock_response
  ) as mock_post_called:
    results = await registry.search_skills(query="query")

  assert len(results) == 2
  assert results[0].name == "skill1"
  assert results[0].description == "Description 1"
  assert results[1].name == "skill2"
  assert results[1].description == "Description 2"

  mock_post_called.assert_called_once_with(
      "https://agentregistry.googleapis.com/v1alpha/projects/test-project/locations/us-central1/skills:search",
      headers=merge_tracking_headers({
          "Authorization": "Bearer fake-token",
          "Content-Type": "application/json",
          "x-goog-user-project": "test-project",
      }),
      params=None,
      json={"search_string": "query"},
  )


@pytest.mark.parametrize("status_code", [404, 405])
@pytest.mark.asyncio
async def test_search_skills_fallback_to_get_on_status_error(status_code):
  """Verifies that search_skills falls back to GET if POST returns 404 or 405."""
  registry = gcp_skill_registry.GCPSkillRegistry()

  mock_post_response = mock.MagicMock(spec=httpx.Response)
  mock_post_response.status_code = status_code
  mock_post_response.text = f"HTTP {status_code}"
  mock_post_error = httpx.HTTPStatusError(
      message=f"Error {status_code}",
      request=mock.MagicMock(),
      response=mock_post_response,
  )
  mock_post_response.raise_for_status.side_effect = mock_post_error

  mock_get_response = mock.MagicMock(spec=httpx.Response)
  mock_get_response.status_code = 200
  mock_get_response.raise_for_status.return_value = None
  mock_get_response.json.return_value = {
      "skills": [{
          "name": (
              "projects/test-project/locations/us-central1/skills/skill-fallback"
          ),
          "description": "Fallback Description",
      }]
  }

  with (
      mock.patch("httpx.AsyncClient.post", return_value=mock_post_response),
      mock.patch(
          "httpx.AsyncClient.get", return_value=mock_get_response
      ) as mock_get_called,
  ):
    results = await registry.search_skills(query="query")

  assert len(results) == 1
  assert results[0].name == "skill-fallback"
  assert results[0].description == "Fallback Description"
  mock_get_called.assert_called_once_with(
      "https://agentregistry.googleapis.com/v1alpha/projects/test-project/locations/us-central1/skills:search",
      headers=merge_tracking_headers({
          "Authorization": "Bearer fake-token",
          "Content-Type": "application/json",
          "x-goog-user-project": "test-project",
      }),
      params={"search_string": "query"},
  )


@pytest.mark.parametrize(
    "bad_name, bad_description",
    [
        # A bare traversal segment must still be rejected even though '.' is
        # otherwise an allowed registry-id character.
        ("..", "Description bad"),
        ("Skill-With-Caps", "Description bad"),
        ("a" * 257, "Description bad"),
        ("skill-no-description", ""),
    ],
)
@pytest.mark.asyncio
async def test_search_skills_skips_entry_failing_validation(
    caplog, bad_name, bad_description
):
  """A catalog entry the client cannot represent must not sink the search.

  The caller does not control what the catalog holds, so one entry that fails
  frontmatter validation has to be skipped, leaving every valid hit returned.
  Skipping loses data, so the warning is part of the contract: it is the only
  signal the caller gets that a hit was dropped.
  """
  registry = gcp_skill_registry.GCPSkillRegistry()

  mock_response = mock.MagicMock()
  mock_response.status_code = 200
  mock_response.json.return_value = {
      "skills": [
          {
              "name": (
                  f"projects/test-project/locations/us-central1/skills/{bad_name}"
              ),
              "description": bad_description,
          },
          {
              "name": (
                  "projects/test-project/locations/us-central1/skills/skill2"
              ),
              "description": "Description 2",
          },
      ]
  }

  with mock.patch("httpx.AsyncClient.post", return_value=mock_response):
    with caplog.at_level(logging.WARNING, logger="google_adk"):
      results = await registry.search_skills(query="query")

  assert [r.name for r in results] == ["skill2"]
  assert results[0].description == "Description 2"
  assert len(caplog.records) == 1
  assert bad_name in caplog.text or repr(bad_name) in caplog.text


@pytest.mark.asyncio
async def test_search_skills_accepts_dotted_registry_id():
  """A Google-published registry id with dots must not be dropped.

  Regression test: dotted registry ids were being dropped because ids like
  "cloud.google.com-<name>" are registry resource ids, not SKILL.md
  frontmatter names, so they must not be checked against the stricter
  kebab/snake-case frontmatter naming rule.
  """
  registry = gcp_skill_registry.GCPSkillRegistry()

  mock_response = mock.MagicMock()
  mock_response.status_code = 200
  mock_response.json.return_value = {
      "skills": [{
          "name": (
              "projects/test-project/locations/global/skills/"
              "cloud.google.com-agent-platform-eval-flywheel"
          ),
          "description": "A Google-published skill.",
      }]
  }

  with mock.patch("httpx.AsyncClient.post", return_value=mock_response):
    results = await registry.search_skills(query="query")

  assert len(results) == 1
  assert results[0].name == "cloud.google.com-agent-platform-eval-flywheel"
  assert results[0].description == "A Google-published skill."


@pytest.mark.parametrize("raw_name", [None, 7, ["a"]])
@pytest.mark.asyncio
async def test_search_skills_skips_entry_whose_name_is_not_a_string(
    caplog, raw_name
):
  """A name that is not a string must take the same skip path.

  `.split` on a non-string raises before validation is ever reached, which
  would take down the whole call again -- the exact failure this skip removes.
  """
  registry = gcp_skill_registry.GCPSkillRegistry()

  mock_response = mock.MagicMock()
  mock_response.status_code = 200
  mock_response.json.return_value = {
      "skills": [
          {"name": raw_name, "description": "Description 1"},
          {
              "name": (
                  "projects/test-project/locations/us-central1/skills/skill2"
              ),
              "description": "Description 2",
          },
      ]
  }

  with mock.patch("httpx.AsyncClient.post", return_value=mock_response):
    with caplog.at_level(logging.WARNING, logger="google_adk"):
      results = await registry.search_skills(query="query")

  assert [r.name for r in results] == ["skill2"]
  assert len(caplog.records) == 1


@pytest.mark.asyncio
async def test_registry_requests_identify_adk():
  """Registry calls carry the ADK client label.

  Without it, server-side usage data cannot separate ADK traffic from any
  other caller of the Skill Registry API.
  """
  registry = gcp_skill_registry.GCPSkillRegistry()

  headers = await registry._get_headers()

  assert "google-adk/" in headers["x-goog-api-client"]
  assert "google-adk/" in headers["user-agent"]


@pytest.mark.asyncio
async def test_get_skill_raises_on_missing_zip():
  """Verifies that get_skill raises error if zip filesystem is missing."""
  registry = gcp_skill_registry.GCPSkillRegistry()

  mock_response = mock.MagicMock()
  mock_response.status_code = 200
  mock_response.json.return_value = {
      "name": "projects/test-project/locations/us-central1/skills/my-skill",
  }

  with mock.patch("httpx.AsyncClient.get", return_value=mock_response):
    with pytest.raises(ValueError, match="does not contain default revision"):
      await registry.get_skill(name="my-skill")


@pytest.mark.asyncio
async def test_get_skill_raises_on_zip_slip():
  """Verifies that get_skill raises error if zip contains dangerous paths."""
  registry = gcp_skill_registry.GCPSkillRegistry()

  zip_buffer = io.BytesIO()
  with zipfile.ZipFile(zip_buffer, "w") as z:
    z.writestr("../evil.txt", "malicious content")
    z.writestr(
        "SKILL.md", "---\nname: my-skill\ndescription: test\n---\n# My Skill\n"
    )
  fake_zip = zip_buffer.getvalue()

  mock_response1 = mock.MagicMock()
  mock_response1.status_code = 200
  mock_response1.json.return_value = {
      "name": "projects/test-project/locations/us-central1/skills/my-skill",
      "defaultRevision": (
          "projects/test-project/locations/us-central1/skills/my-skill/revisions/rev-123"
      ),
  }

  mock_response2 = mock.MagicMock()
  mock_response2.status_code = 200
  mock_response2.content = fake_zip

  async def mock_get(url, *unused_args, **kwargs):
    if "alt=media" in str(url) or (
        kwargs.get("params") and kwargs.get("params").get("alt") == "media"
    ):
      return mock_response2
    return mock_response1

  with mock.patch("httpx.AsyncClient.get", side_effect=mock_get):
    with pytest.raises(ValueError, match="Dangerous zip entry ignored"):
      await registry.get_skill(name="my-skill")


@pytest.mark.asyncio
async def test_get_skill_raises_on_invalid_skill_name():
  """Verifies that get_skill raises error if skill name is invalid."""
  registry = gcp_skill_registry.GCPSkillRegistry()

  zip_buffer = io.BytesIO()
  with zipfile.ZipFile(zip_buffer, "w") as z:
    z.writestr(
        "SKILL.md", "---\nname: ../evil\ndescription: test\n---\n# My Skill\n"
    )
  fake_zip = zip_buffer.getvalue()

  mock_response1 = mock.MagicMock()
  mock_response1.status_code = 200
  mock_response1.json.return_value = {
      "name": "projects/test-project/locations/us-central1/skills/my-skill",
      "defaultRevision": (
          "projects/test-project/locations/us-central1/skills/my-skill/revisions/rev-123"
      ),
  }

  mock_response2 = mock.MagicMock()
  mock_response2.status_code = 200
  mock_response2.content = fake_zip

  async def mock_get(url, *unused_args, **kwargs):
    if "alt=media" in str(url) or (
        kwargs.get("params") and kwargs.get("params").get("alt") == "media"
    ):
      return mock_response2
    return mock_response1

  with mock.patch("httpx.AsyncClient.get", side_effect=mock_get):
    with pytest.raises(ValueError, match="Invalid skill name in SKILL.md"):
      await registry.get_skill(name="my-skill")


@pytest.mark.parametrize(
    "unsafe_name",
    [
        "../../../projects/victim/locations/us-central1/skills/secret",
        "my-skill/../other-skill",
        "..%2f..%2fsecret",
        "my-skill?alt=media",
        "my-skill#fragment",
        "my-skill/revisions/rev-123",
        "My-Skill",
        "",
        ".",
        "..",
        "a" * 257,
    ],
)
@pytest.mark.asyncio
async def test_get_skill_rejects_unsafe_name_before_any_request(unsafe_name):
  """Verifies that a name that is not a single safe path segment is rejected."""
  registry = gcp_skill_registry.GCPSkillRegistry()

  with mock.patch("httpx.AsyncClient.get") as mock_get_called:
    with pytest.raises(ValueError, match="Invalid skill name"):
      await registry.get_skill(name=unsafe_name)

  mock_get_called.assert_not_called()


@pytest.mark.parametrize(
    "valid_name",
    [
        "my-skill",
        "my_skill",
        "skill2",
        "cloud.google.com-agent-platform-eval-flywheel",
        # Real catalog ids longer than the old 64-char cap (80 and 65 chars).
        "cloud.google.com-google-cloud-solution-agentic-analytics-spark-knowledge-catalog",
        "cloud.google.com-gke-ai-troubleshooting-handle-disruption-gpu-tpu",
    ],
)
@pytest.mark.asyncio
async def test_get_skill_builds_expected_url_for_valid_name(valid_name):
  """Verifies that a valid name is still interpolated verbatim into the URL."""
  registry = gcp_skill_registry.GCPSkillRegistry()

  mock_response1 = mock.MagicMock()
  mock_response1.status_code = 200
  mock_response1.json.return_value = {
      "name": (
          f"projects/test-project/locations/us-central1/skills/{valid_name}"
      ),
      "defaultRevision": (
          f"projects/test-project/locations/us-central1/skills/{valid_name}"
          "/revisions/rev-123"
      ),
  }

  mock_response2 = mock.MagicMock()
  mock_response2.status_code = 200
  mock_response2.content = _create_fake_zip_bytes()

  async def mock_get(url, *unused_args, **kwargs):
    if kwargs.get("params") and kwargs.get("params").get("alt") == "media":
      return mock_response2
    return mock_response1

  with mock.patch(
      "httpx.AsyncClient.get", side_effect=mock_get
  ) as mock_get_called:
    await registry.get_skill(name=valid_name)

  assert mock_get_called.call_args_list[0].args[0] == (
      "https://agentregistry.googleapis.com/v1alpha/projects/test-project/"
      f"locations/us-central1/skills/{valid_name}"
  )


def test_constructor_configures_base_url():
  """Verifies that constructor configures base URL from environment."""
  # Case 1: Environment variable fallback
  with mock.patch.dict(
      os.environ, {"AGENT_REGISTRY_ENDPOINT": "https://staging.endpoint.com"}
  ):
    registry = gcp_skill_registry.GCPSkillRegistry()
    assert registry.base_url == "https://staging.endpoint.com"

  # Case 2: Default fallback
  registry = gcp_skill_registry.GCPSkillRegistry()
  assert registry.base_url == "https://agentregistry.googleapis.com/v1alpha"


# pylint: disable=protected-access
def test_lazy_load_credentials():
  """Verifies that google.auth.default is not called in constructor."""
  with mock.patch("google.auth.default") as mock_auth:
    registry = gcp_skill_registry.GCPSkillRegistry()
    mock_auth.assert_not_called()
    assert registry._credentials is None


def test_constructor_configures_mtls_base_url():
  """Verifies that constructor configures base URL when mTLS is enabled."""
  mock_cert_source = mock.MagicMock(return_value=(b"fake-cert", b"fake-key"))
  with (
      mock.patch(
          "google.adk.utils._mtls_utils.use_client_cert_effective",
          return_value=True,
      ),
      mock.patch(
          "google.auth.transport.mtls.has_default_client_cert_source",
          return_value=True,
      ),
      mock.patch(
          "google.auth.transport.mtls.default_client_cert_source",
          return_value=mock_cert_source,
      ),
      mock.patch("ssl.create_default_context") as mock_create_ssl_context,
  ):
    registry = gcp_skill_registry.GCPSkillRegistry()
    assert (
        registry.base_url == "https://agentregistry.mtls.googleapis.com/v1alpha"
    )
    assert registry._ssl_context is not None
    mock_create_ssl_context.assert_called_once()


@pytest.mark.asyncio
async def test_get_skill_with_mtls():
  """Verifies that get_skill works correctly and passes ssl context when mTLS is enabled."""
  mock_cert_source = mock.MagicMock(return_value=(b"fake-cert", b"fake-key"))
  fake_zip = _create_fake_zip_bytes()

  mock_response1 = mock.MagicMock()
  mock_response1.status_code = 200
  mock_response1.json.return_value = {
      "name": "projects/test-project/locations/us-central1/skills/my-skill",
      "defaultRevision": (
          "projects/test-project/locations/us-central1/skills/my-skill/revisions/rev-123"
      ),
  }

  mock_response2 = mock.MagicMock()
  mock_response2.status_code = 200
  mock_response2.content = fake_zip

  async def mock_get(url, *unused_args, **kwargs):
    if "alt=media" in str(url) or (
        kwargs.get("params") and kwargs.get("params").get("alt") == "media"
    ):
      return mock_response2
    return mock_response1

  with (
      mock.patch(
          "google.adk.utils._mtls_utils.use_client_cert_effective",
          return_value=True,
      ),
      mock.patch(
          "google.auth.transport.mtls.has_default_client_cert_source",
          return_value=True,
      ),
      mock.patch(
          "google.auth.transport.mtls.default_client_cert_source",
          return_value=mock_cert_source,
      ),
      mock.patch("ssl.create_default_context") as mock_create_ssl_context,
  ):
    # Set up mock SSL context
    mock_ssl_context = mock_create_ssl_context.return_value
    registry = gcp_skill_registry.GCPSkillRegistry()

    with mock.patch("httpx.AsyncClient", autospec=True) as mock_client_class:
      mock_client = mock_client_class.return_value
      mock_client.__aenter__.return_value = mock_client
      mock_client.get = mock.AsyncMock(side_effect=mock_get)

      skill = await registry.get_skill(name="my-skill")

      # Verify AsyncClient was instantiated with verify=mock_ssl_context
      mock_client_class.assert_called_with(
          verify=mock_ssl_context,
          follow_redirects=True,
          event_hooks=mock.ANY,
      )

  assert skill.frontmatter.name == "my-skill"


# pylint: enable=protected-access


@pytest.mark.asyncio
async def test_use_custom_credentials():
  """Verifies that custom credentials are used when provided."""
  mock_creds = mock.MagicMock()
  mock_creds.valid = True
  mock_creds.token = "custom-token"
  mock_creds.quota_project_id = "custom-quota-project"

  registry = gcp_skill_registry.GCPSkillRegistry(credentials=mock_creds)

  mock_response = mock.MagicMock()
  mock_response.status_code = 200
  mock_response.json.return_value = {"skills": []}

  with mock.patch(
      "httpx.AsyncClient.post", return_value=mock_response
  ) as mock_post_called:
    await registry.search_skills(query="query")

  mock_post_called.assert_called_once_with(
      "https://agentregistry.googleapis.com/v1alpha/projects/test-project/locations/us-central1/skills:search",
      headers=merge_tracking_headers({
          "Authorization": "Bearer custom-token",
          "Content-Type": "application/json",
          "x-goog-user-project": "custom-quota-project",
      }),
      params=None,
      json={"search_string": "query"},
  )


@pytest.mark.asyncio
async def test_search_skills_result_passes_frontmatter_validation():
  """Search results must be valid Frontmatter instances that the model accepts."""
  registry = gcp_skill_registry.GCPSkillRegistry()

  mock_response = mock.MagicMock()
  mock_response.status_code = 200
  mock_response.json.return_value = {
      "skills": [{
          "name": (
              "projects/test-project/locations/global/skills/"
              "cloud.google.com-agent-platform-eval-flywheel"
          ),
          "description": "A Google-published skill.",
      }]
  }

  with mock.patch("httpx.AsyncClient.post", return_value=mock_response):
    results = await registry.search_skills(query="query")

  assert len(results) == 1
  assert isinstance(results[0], gcp_skill_registry.models.Frontmatter)
  validated = gcp_skill_registry._RegistryFrontmatter.model_validate(
      results[0].model_dump()
  )
  assert validated.name == "cloud.google.com-agent-platform-eval-flywheel"


@pytest.mark.asyncio
async def test_create_httpx_client_follows_redirects():
  """Clients follow the 302 redirect issued by the media download endpoint."""
  registry = gcp_skill_registry.GCPSkillRegistry()

  client = registry._create_httpx_client()
  try:
    assert client.follow_redirects is True
    assert client.event_hooks["request"]
  finally:
    await client.aclose()

  registry._ssl_context = ssl.create_default_context()
  client = registry._create_httpx_client()
  try:
    assert client.follow_redirects is True
    assert client.event_hooks["request"]
  finally:
    await client.aclose()


@pytest.mark.asyncio
async def test_get_skill_drops_goog_headers_on_redirect():
  """Verifies that x-goog-* and auth headers are stripped on cross-origin redirects."""
  fake_zip = _create_fake_zip_bytes()

  def transport_handler(request: httpx.Request) -> httpx.Response:
    if "skills/my-skill" in str(request.url) and "revisions" not in str(
        request.url
    ):
      return httpx.Response(
          200,
          json={
              "name": (
                  "projects/test-project/locations/us-central1/skills/my-skill"
              ),
              "defaultRevision": (
                  "projects/test-project/locations/us-central1/skills/my-skill/revisions/rev-123"
              ),
          },
      )
    if "alt=media" in str(request.url) or (
        request.url.params and request.url.params.get("alt") == "media"
    ):
      if request.url.host == "agentregistry.googleapis.com":
        return httpx.Response(
            302,
            headers={
                "Location": (
                    "https://storage.googleapis.com/download/storage/v1/b/bucket/o/skill.zip?signature=123"
                )
            },
        )
    if request.url.host == "storage.googleapis.com":
      for header in request.headers:
        if header.lower().startswith("x-goog-"):
          return httpx.Response(
              403,
              text=f"SignatureDoesNotMatch: Header {header} not signed",
          )
        if header.lower() == "authorization":
          return httpx.Response(
              403,
              text="SignatureDoesNotMatch: Authorization not signed",
          )
      return httpx.Response(200, content=fake_zip)
    return httpx.Response(404, text=f"Not found: {request.url}")

  mock_creds = mock.MagicMock()
  mock_creds.valid = True
  mock_creds.token = "test-token"
  mock_creds.quota_project_id = "test-quota"

  registry = gcp_skill_registry.GCPSkillRegistry(
      project_id="test-project",
      location="us-central1",
      credentials=mock_creds,
  )

  orig_create = registry._create_httpx_client

  def custom_create():
    client = orig_create()
    return httpx.AsyncClient(
        transport=httpx.MockTransport(transport_handler),
        follow_redirects=client.follow_redirects,
        event_hooks=client.event_hooks,
    )

  registry._create_httpx_client = custom_create

  skill = await registry.get_skill(name="my-skill")
  assert skill.frontmatter.name == "my-skill"


@pytest.mark.parametrize(
    "unsafe_revision",
    [
        "../../../projects/victim/locations/us-central1/skills/secret/revisions/rev-1",
        "projects/test-project/locations/us-central1/skills/my-skill/revisions/../../other-skill/revisions/rev-1",
        "projects/test-project/locations/us-central1/skills/my-skill/revisions/..",
        "projects/test-project/locations/us-central1/skills/my-skill/revisions/.",
        "projects/test-project/locations/us-central1/skills/my-skill/revisions/rev..1",
        "projects/other-project/locations/us-central1/skills/my-skill/revisions/rev-123",
        "projects/test-project/locations/other-location/skills/my-skill/revisions/rev-123",
        "projects/test-project/locations/us-central1/skills/other-skill/revisions/rev-123",
        "projects/test-project/locations/us-central1/skills/my-skill/revisions/rev-123?alt=other",
        "projects/test-project/locations/us-central1/skills/my-skill/revisions/rev-123#fragment",
        "projects/test-project/locations/us-central1/skills/my-skill/revisions/rev-123/extra",
        "projects/test-project/locations/us-central1/skills/my-skill/revisions/rev-123:delete",
        "projects/test-project/locations/us-central1/skills/my-skill/revisions/rev%2f..",
        "projects/test-project/locations/us-central1/skills/my-skill/revisions/",
        "projects/test-project/locations/us-central1/skills/my-skill/revisions/rev-123\n",
        "projects/test-project/locations/us-central1/skills/my-skill/revisions/"
        + "a" * 257,
        "https://evil.example/steal",
        "//evil.example/steal",
        "user@evil.example/path",
        "not-a-resource-name",
        12345,
    ],
)
@pytest.mark.asyncio
async def test_get_skill_rejects_unsafe_default_revision_before_second_request(
    unsafe_revision,
):
  """Rejects malformed or mismatched defaultRevision before the media fetch."""
  registry = gcp_skill_registry.GCPSkillRegistry()

  mock_response1 = mock.MagicMock()
  mock_response1.status_code = 200
  mock_response1.json.return_value = {
      "name": "projects/test-project/locations/us-central1/skills/my-skill",
      "defaultRevision": unsafe_revision,
  }

  with mock.patch(
      "httpx.AsyncClient.get", return_value=mock_response1
  ) as mock_get_called:
    with pytest.raises(ValueError, match="Invalid default revision"):
      await registry.get_skill(name="my-skill")

  assert mock_get_called.call_count == 1


@pytest.mark.asyncio
async def test_get_skill_rejects_unsafe_snake_case_default_revision():
  """Rejects unsafe default_revision (snake_case) before the media fetch."""
  registry = gcp_skill_registry.GCPSkillRegistry()

  mock_response1 = mock.MagicMock()
  mock_response1.status_code = 200
  mock_response1.json.return_value = {
      "name": "projects/test-project/locations/us-central1/skills/my-skill",
      "default_revision": (
          "projects/test-project/locations/us-central1/skills/my-skill/"
          "revisions/../../other"
      ),
  }

  with mock.patch(
      "httpx.AsyncClient.get", return_value=mock_response1
  ) as mock_get_called:
    with pytest.raises(ValueError, match="Invalid default revision"):
      await registry.get_skill(name="my-skill")

  assert mock_get_called.call_count == 1


@pytest.mark.parametrize(
    "field_name, valid_revision",
    [
        (
            "defaultRevision",
            "projects/test-project/locations/us-central1/skills/my-skill/revisions/rev-123",
        ),
        (
            "default_revision",
            "projects/test-project/locations/us-central1/skills/my-skill/revisions/1",
        ),
        (
            "defaultRevision",
            "projects/test-project/locations/us-central1/skills/my-skill/revisions/v1.2.3",
        ),
        (
            "defaultRevision",
            "projects/test-project/locations/us-central1/skills/my-skill/revisions/rev_2026_01",
        ),
        (
            "defaultRevision",
            "projects/test-project/locations/us-central1/skills/my-skill/revisions/Rev-ABC.1_2",
        ),
    ],
)
@pytest.mark.asyncio
async def test_get_skill_accepts_valid_default_revision_formats(
    field_name, valid_revision
):
  """Accepts valid defaultRevision / default_revision resource names."""
  registry = gcp_skill_registry.GCPSkillRegistry()
  fake_zip = _create_fake_zip_bytes()

  mock_response1 = mock.MagicMock()
  mock_response1.status_code = 200
  mock_response1.json.return_value = {
      "name": "projects/test-project/locations/us-central1/skills/my-skill",
      field_name: valid_revision,
  }

  mock_response2 = mock.MagicMock()
  mock_response2.status_code = 200
  mock_response2.content = fake_zip

  async def mock_get(url, *unused_args, **kwargs):
    if kwargs.get("params") and kwargs.get("params").get("alt") == "media":
      return mock_response2
    return mock_response1

  with mock.patch(
      "httpx.AsyncClient.get", side_effect=mock_get
  ) as mock_get_called:
    skill = await registry.get_skill(name="my-skill")

  assert skill.frontmatter.name == "my-skill"
  assert mock_get_called.call_count == 2
  assert (
      mock_get_called.call_args_list[1].args[0]
      == f"{registry.base_url}/{valid_revision}"
  )


@pytest.mark.parametrize(
    "redirect_url, expect_goog_headers",
    [
        ("http://agentregistry.googleapis.com/download/skill.zip", False),
        (
            "https://agentregistry.googleapis.com:8080/download/skill.zip",
            False,
        ),
        (
            "https://agentregistry.googleapis.com:443/download/skill.zip",
            True,
        ),
        ("https://agentregistry.googleapis.com/download/skill.zip", True),
    ],
)
@pytest.mark.asyncio
async def test_drop_cross_origin_goog_headers_checks_scheme_host_and_port(
    redirect_url, expect_goog_headers
):
  """Strips x-goog-* headers on scheme downgrade or port change, keeps on same origin."""
  fake_zip = _create_fake_zip_bytes()
  captured_redirect_headers: dict[str, str] = {}

  def transport_handler(request: httpx.Request) -> httpx.Response:
    if request.url.path.endswith("/download/skill.zip"):
      captured_redirect_headers.update(
          {k.lower(): v for k, v in request.headers.items()}
      )
      return httpx.Response(200, content=fake_zip)
    if "revisions/rev-123" in str(request.url):
      return httpx.Response(302, headers={"Location": redirect_url})
    return httpx.Response(
        200,
        json={
            "name": (
                "projects/test-project/locations/us-central1/skills/my-skill"
            ),
            "defaultRevision": (
                "projects/test-project/locations/us-central1/skills/my-skill/"
                "revisions/rev-123"
            ),
        },
    )

  mock_creds = mock.MagicMock()
  mock_creds.valid = True
  mock_creds.token = "test-token"
  mock_creds.quota_project_id = "test-quota"

  registry = gcp_skill_registry.GCPSkillRegistry(
      project_id="test-project",
      location="us-central1",
      credentials=mock_creds,
  )
  orig_create = registry._create_httpx_client

  def custom_create():
    client = orig_create()
    return httpx.AsyncClient(
        transport=httpx.MockTransport(transport_handler),
        follow_redirects=client.follow_redirects,
        event_hooks=client.event_hooks,
    )

  registry._create_httpx_client = custom_create

  skill = await registry.get_skill(name="my-skill")
  assert skill.frontmatter.name == "my-skill"
  assert captured_redirect_headers

  goog_headers = {
      k: v for k, v in captured_redirect_headers.items() if k.startswith("x-goog-")
  }
  if expect_goog_headers:
    assert goog_headers.get("x-goog-user-project") == "test-quota"
    assert "x-goog-api-client" in goog_headers
  else:
    assert goog_headers == {}
    assert "authorization" not in captured_redirect_headers


@pytest.mark.asyncio
async def test_make_request_method_handling():
  """Verifies HTTP method handling and that json body is not dropped."""
  registry = gcp_skill_registry.GCPSkillRegistry()
  mock_client = mock.AsyncMock(spec=httpx.AsyncClient)
  mock_response = mock.MagicMock(spec=httpx.Response)
  mock_response.status_code = 200
  mock_response.raise_for_status.return_value = None
  mock_client.get.return_value = mock_response
  mock_client.post.return_value = mock_response
  mock_client.request.return_value = mock_response

  with mock.patch.object(registry, "_get_headers", return_value={}):
    # GET succeeds without json
    await registry._make_request(
        mock_client, "https://example.com/get", method="GET"
    )
    mock_client.get.assert_called_once_with(
        "https://example.com/get", headers={}, params=None
    )

    # GET raises ValueError if json body is provided
    with pytest.raises(
        ValueError, match="GET requests do not support a JSON body"
    ):
      await registry._make_request(
          mock_client,
          "https://example.com/get",
          method="GET",
          json={"key": "val"},
      )

    # POST routes to client.post with json body
    await registry._make_request(
        mock_client,
        "https://example.com/post",
        method="POST",
        json={"foo": "bar"},
    )
    mock_client.post.assert_called_once_with(
        "https://example.com/post",
        headers={},
        params=None,
        json={"foo": "bar"},
    )

    # Generic method (e.g. PUT) routes to client.request with json body
    await registry._make_request(
        mock_client,
        "https://example.com/put",
        method="PUT",
        json={"bar": "baz"},
    )
    mock_client.request.assert_called_once_with(
        "PUT",
        "https://example.com/put",
        headers={},
        params=None,
        json={"bar": "baz"},
    )
