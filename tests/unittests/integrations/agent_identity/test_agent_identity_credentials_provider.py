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
import threading
from unittest.mock import Mock
from unittest.mock import patch

import pytest

pytest.importorskip(
    "google.cloud.agentidentitycredentials_v1",
    reason="Requires google-cloud-agentidentitycredentials",
)

from google.adk.agents.callback_context import CallbackContext
from google.adk.auth._auth_headers import build_auth_headers
from google.adk.auth.auth_credential import AuthCredentialTypes
from google.adk.auth.auth_tool import AuthConfig
from google.adk.auth.auth_tool import AuthToolArguments
from google.adk.flows.llm_flows.functions import REQUEST_EUC_FUNCTION_CALL_NAME
from google.adk.integrations.agent_identity import _agent_identity_credentials_provider
from google.adk.integrations.agent_identity import GcpAuthProviderScheme
from google.adk.integrations.agent_identity._agent_identity_credentials_provider import _AgentIdentityCredentialsProvider
from google.adk.integrations.agent_identity._agent_identity_credentials_provider import Client
from google.adk.sessions.session import Session
from google.api_core.exceptions import ServiceUnavailable
from google.cloud.agentidentitycredentials_v1 import RetrieveCredentialsResponse


@pytest.fixture
def mock_client():
  return Mock(spec=Client)


@pytest.fixture
def provider(mock_client):
  with patch.object(
      _agent_identity_credentials_provider, "Client", return_value=mock_client
  ):
    yield _AgentIdentityCredentialsProvider()


@pytest.fixture
def auth_scheme():
  scheme = GcpAuthProviderScheme(
      name="projects/test-project/locations/global/authProviders/test-provider",
      scopes=["test-scope"],
      continue_uri="https://example.com/continue",
  )
  return scheme


@pytest.fixture
def mock_response(mock_client):
  resp = RetrieveCredentialsResponse()
  mock_client.retrieve_credentials.return_value = resp
  return resp


@pytest.fixture
def context():
  context = Mock(spec=CallbackContext)
  context.user_id = "user"
  context.function_call_id = "call_123"
  session = Mock(spec=Session)
  session.events = []
  context.session = session

  return context


@patch.dict(_agent_identity_credentials_provider.os.environ, clear=True)
@patch.object(_agent_identity_credentials_provider, "Client")
def test_get_client_uses_rest_transport(mock_client_class):
  provider = (
      _agent_identity_credentials_provider._AgentIdentityCredentialsProvider()
  )
  provider._get_client()

  mock_client_class.assert_called_once()
  _, kwargs = mock_client_class.call_args
  assert kwargs.get("transport") == "rest"


@patch.dict(_agent_identity_credentials_provider.os.environ, clear=True)
@patch.object(_agent_identity_credentials_provider, "Client")
async def test_get_auth_credential_reuses_client_on_same_thread(
    mock_client_class, auth_scheme, context
):
  """Test that sequential calls on the same worker thread reuse the cached Client."""
  mock_client_instance = mock_client_class.return_value
  mock_client_instance.retrieve_credentials.return_value = (
      _agent_identity_credentials_provider.RetrieveCredentialsResponse({
          "success": {"header": "Authorization: Bearer", "token": "test-token"}
      })
  )

  provider = (
      _agent_identity_credentials_provider._AgentIdentityCredentialsProvider()
  )

  # Sequential 'await' calls guarantee the first request finishes completely
  # before the second request starts. The idle worker thread is returned to
  # the pool and reused, ensuring the cached Client is reused (call_count == 1).
  await provider.get_auth_credential(auth_scheme, context)
  await provider.get_auth_credential(auth_scheme, context)

  assert mock_client_class.call_count == 1


@patch.dict(_agent_identity_credentials_provider.os.environ, clear=True)
@patch.object(_agent_identity_credentials_provider, "Client")
async def test_get_auth_credential_scales_clients_across_concurrent_threads(
    mock_client_class, auth_scheme, context
):
  """Test that concurrent calls instantiate 1 Client per worker thread."""
  mock_client_instance = mock_client_class.return_value

  def slow_retrieve(*args, **kwargs):
    import time

    # Artificially keep the worker thread busy for 10ms so ThreadPoolExecutor
    # is forced to spawn parallel worker threads instead of reusing an idle thread.
    time.sleep(0.01)
    return _agent_identity_credentials_provider.RetrieveCredentialsResponse(
        {"success": {"header": "Authorization: Bearer", "token": "test-token"}}
    )

  mock_client_instance.retrieve_credentials.side_effect = slow_retrieve

  provider = (
      _agent_identity_credentials_provider._AgentIdentityCredentialsProvider()
  )

  await asyncio.gather(
      *(provider.get_auth_credential(auth_scheme, context) for _ in range(5))
  )

  # Verify multiple worker threads were created (> 1) and capped at 5 requests (<= 5).
  # Uses <= 5 instead of == 5 to avoid test flakiness if an OS thread finishes fast.
  assert 1 < mock_client_class.call_count <= 5


@patch.dict(
    _agent_identity_credentials_provider.os.environ,
    {"AGENT_IDENTITY_CREDENTIALS_TARGET_HOST": "some-host"},
)
@patch.object(_agent_identity_credentials_provider, "Client")
@patch.object(_agent_identity_credentials_provider, "ClientOptions")
def test_get_client_with_env_var(mock_client_options_class, mock_client_class):
  provider = (
      _agent_identity_credentials_provider._AgentIdentityCredentialsProvider()
  )
  client = provider._get_client()

  assert client == mock_client_class.return_value
  mock_client_options_class.assert_called_once_with(api_endpoint="some-host")
  mock_client_class.assert_called_once_with(
      client_options=mock_client_options_class.return_value, transport="rest"
  )


# ==============================================================================
# Non-interactive auth flows (API key and 2-legged OAuth)
# ==============================================================================


async def test_get_auth_credential_raises_error_if_context_is_missing(
    provider, auth_scheme
):
  """Test get_auth_credential raises ValueError if context is missing."""
  with pytest.raises(
      ValueError,
      match="GcpAuthProvider requires a context with a valid user_id",
  ):
    await provider.get_auth_credential(auth_scheme, context=None)


async def test_get_auth_credential_raises_error_if_user_id_is_missing(
    provider, auth_scheme
):
  """Test get_auth_credential raises ValueError if user_id is missing."""
  context = Mock(spec=CallbackContext)
  context.user_id = None
  with pytest.raises(
      ValueError,
      match="GcpAuthProvider requires a context with a valid user_id",
  ):
    await provider.get_auth_credential(auth_scheme, context=context)


async def test_get_auth_credential_rejects_unsupported_response(
    provider, auth_scheme, context, mock_response
):
  """Test that an empty upstream state fails explicitly."""
  with pytest.raises(ValueError, match="returned an unsupported state"):
    await provider.get_auth_credential(auth_scheme, context=context)


async def test_get_auth_credential_returns_credential_if_available_immediately(
    mock_client,
    auth_scheme,
    context,
    provider,
):
  """Test get_auth_credential returns credential if available immediately."""
  mock_response = RetrieveCredentialsResponse(
      {"success": {"header": "Authorization: Bearer", "token": "test-token"}}
  )
  mock_client.retrieve_credentials.return_value = mock_response

  auth_credential = await provider.get_auth_credential(auth_scheme, context)

  assert auth_credential.auth_type == AuthCredentialTypes.HTTP
  assert auth_credential.http.scheme == "Bearer"
  assert auth_credential.http.credentials.token == "test-token"
  mock_client.retrieve_credentials.assert_called_once()


async def test_get_auth_credential_raises_error_if_upstream_returns_empty_header(
    mock_client,
    auth_scheme,
    context,
    provider,
):
  """Test get_auth_credential raises ValueError for empty header."""
  mock_response = RetrieveCredentialsResponse(
      {"success": {"header": "", "token": "test-token"}}
  )
  mock_client.retrieve_credentials.return_value = mock_response

  with pytest.raises(
      ValueError,
      match=(
          "Received either empty header or token from Agent Identity"
          " Credentials service."
      ),
  ):
    await provider.get_auth_credential(auth_scheme, context)


async def test_get_auth_credential_raises_error_if_upstream_returns_empty_token(
    mock_client,
    auth_scheme,
    context,
    provider,
):
  """Test get_auth_credential raises ValueError for empty token."""
  mock_response = RetrieveCredentialsResponse(
      {"success": {"header": "Authorization: Bearer", "token": ""}}
  )
  mock_client.retrieve_credentials.return_value = mock_response

  with pytest.raises(
      ValueError,
      match=(
          "Received either empty header or token from Agent Identity"
          " Credentials service."
      ),
  ):
    await provider.get_auth_credential(auth_scheme, context)


async def test_get_auth_credential_returns_credential_if_upstream_returns_custom_header(
    mock_client,
    auth_scheme,
    context,
    provider,
):
  """Test get_auth_credential returns valid credential for custom header and sets X-GOOG-API-KEY header."""
  mock_response = RetrieveCredentialsResponse(
      {"success": {"header": "some-x-api-key", "token": "test-token"}}
  )
  mock_client.retrieve_credentials.return_value = mock_response

  auth_credential = await provider.get_auth_credential(auth_scheme, context)

  assert auth_credential.auth_type == AuthCredentialTypes.HTTP
  assert not auth_credential.http.scheme
  assert auth_credential.http.credentials.token is None
  assert auth_credential.http.additional_headers == {
      "some-x-api-key": "test-token",
      "X-GOOG-API-KEY": "test-token",
  }


@pytest.mark.parametrize(
    ("upstream_header", "header_name", "token_prefix", "value", "pending"),
    [
        (
            "X-Upstream-Key",
            "Authorization",
            "Bearer",
            "Bearer test-token",
            False,
        ),
        ("Authorization: Bearer", "X-Service-Token", None, "test-token", True),
    ],
)
async def test_get_auth_credential_uses_one_configured_header(
    mock_client,
    auth_scheme,
    context,
    provider,
    upstream_header,
    header_name,
    token_prefix,
    value,
    pending,
):
  """The configured header replaces the upstream header and its aliases."""
  configured_scheme = GcpAuthProviderScheme(
      name=auth_scheme.name,
      header_name=header_name,
      token_prefix=token_prefix,
  )
  response = RetrieveCredentialsResponse({
      "success": {"header": upstream_header, "token": "test-token"},
  })
  if pending:
    mock_client.retrieve_credentials.side_effect = [
        RetrieveCredentialsResponse({"pending": {}}),
        response,
    ]
  else:
    mock_client.retrieve_credentials.return_value = response

  credential = await provider.get_auth_credential(configured_scheme, context)

  assert build_auth_headers(credential) == {header_name: value}


async def test_get_auth_credential_raises_error_if_upstream_operation_errors(
    mock_client, auth_scheme, context, provider
):
  """Test get_auth_credential raises RuntimeError for rejected operations."""
  mock_client.retrieve_credentials.return_value = RetrieveCredentialsResponse(
      {"consent_rejected": {}}
  )

  with pytest.raises(
      RuntimeError, match="Operation failed: User consent rejected."
  ):
    await provider.get_auth_credential(auth_scheme, context)


async def test_get_auth_credential_raises_error_if_upstream_call_fails(
    mock_client, auth_scheme, context, provider
):
  """Test get_auth_credential raises RuntimeError for failed calls."""
  mock_client.retrieve_credentials.side_effect = ServiceUnavailable(
      "API Quota Exhausted"
  )

  with pytest.raises(
      RuntimeError,
      match="Failed to retrieve credential for user 'user' on provider",
  ) as exc_info:
    await provider.get_auth_credential(auth_scheme, context)

  # Assert that the original exception is the chained cause!
  assert "API Quota Exhausted" in str(exc_info.value.__cause__)


@patch.object(_agent_identity_credentials_provider.time, "time")
async def test_get_auth_credential_raises_error_if_polling_times_out(
    mock_time,
    mock_client,
    auth_scheme,
    context,
    provider,
):
  """Test get_auth_credential raises RuntimeError if polling times out."""
  # First call sets start_time=0.0, second call checks time > timeout
  mock_time.side_effect = [0.0, 20.0]

  mock_client.retrieve_credentials.return_value = RetrieveCredentialsResponse(
      {"pending": {}}
  )

  with pytest.raises(
      RuntimeError,
      match="Failed to retrieve credential for user 'user' on provider",
  ) as exc_info:
    await provider.get_auth_credential(auth_scheme, context)

  assert "Timeout waiting for credentials." in str(exc_info.value.__cause__)


# ==============================================================================
# Interactive Auth Flows (3-legged OAuth for User Consents)
# ==============================================================================


async def test_get_auth_credential_initiates_user_consent(
    mock_client, auth_scheme, context, provider
):
  expected_uri = "https://example.com/auth"
  expected_nonce = "sample-nonce-123"
  mock_client.retrieve_credentials.return_value = RetrieveCredentialsResponse({
      "uri_consent_required": {
          "authorization_uri": expected_uri,
          "consent_nonce": expected_nonce,
      }
  })

  # Assert that there is no prior user consent completion event
  assert not context.session.events

  credential = await provider.get_auth_credential(auth_scheme, context)

  assert credential is not None
  assert credential.auth_type == AuthCredentialTypes.OAUTH2
  assert credential.oauth2.auth_uri == expected_uri
  assert credential.oauth2.nonce == expected_nonce


async def test_get_auth_credential_returns_fresh_auth_uri_for_repeated_requests(
    mock_client, auth_scheme, context, provider
):
  """Test that repeated calls fetch fresh auth URIs if consent is still pending."""
  # Arrange: Explicit initial URI
  initial_uri = "https://example.com/auth"
  initial_nonce = "initial-nonce-123"
  mock_client.retrieve_credentials.return_value = RetrieveCredentialsResponse({
      "uri_consent_required": {
          "authorization_uri": initial_uri,
          "consent_nonce": initial_nonce,
      }
  })

  credential1 = await provider.get_auth_credential(auth_scheme, context)
  assert credential1.oauth2.auth_uri == initial_uri
  assert credential1.oauth2.nonce == initial_nonce

  # Arrange: Explicit new URI for the second call
  fresh_auth_uri = "https://example.com/auth_new"
  fresh_nonce = "fresh-nonce-456"
  mock_client.retrieve_credentials.return_value = RetrieveCredentialsResponse({
      "uri_consent_required": {
          "authorization_uri": fresh_auth_uri,
          "consent_nonce": fresh_nonce,
      }
  })

  credential2 = await provider.get_auth_credential(auth_scheme, context)

  assert mock_client.retrieve_credentials.call_count == 2
  assert credential2.oauth2.auth_uri == fresh_auth_uri
  assert credential2.oauth2.nonce == fresh_nonce


async def test_get_auth_credential_returns_token_if_consent_was_completed(
    mock_client, auth_scheme, context, provider
):
  mock_client.retrieve_credentials.return_value = RetrieveCredentialsResponse(
      {"success": {"header": "Authorization: Bearer", "token": "test-token"}}
  )

  # Create mock events
  function_call = Mock()
  function_call.id = "auth-req-1"
  function_call.name = REQUEST_EUC_FUNCTION_CALL_NAME
  function_call.args = AuthToolArguments(
      function_call_id="call-123",
      auth_config=Mock(spec=AuthConfig, auth_scheme=auth_scheme),
  ).model_dump(by_alias=True, exclude_none=True)

  event1 = Mock()
  event1.get_function_calls.return_value = [function_call]
  event1.get_function_responses.return_value = []

  function_response = Mock()
  function_response.id = "auth-req-1"
  function_response.name = REQUEST_EUC_FUNCTION_CALL_NAME

  event2 = Mock()
  event2.get_function_calls.return_value = []
  event2.get_function_responses.return_value = [function_response]

  # Setup tool context and event history (order of events matters)
  context.session.events = [event1, event2]
  context.function_call_id = "call-123"

  # Execute
  auth_credential = await provider.get_auth_credential(auth_scheme, context)

  # Verify
  assert auth_credential is not None
  assert auth_credential.auth_type == AuthCredentialTypes.HTTP
  assert auth_credential.http.scheme == "Bearer"
  assert auth_credential.http.credentials.token == "test-token"


async def test_get_auth_credential_raises_error_if_consent_canceled(
    mock_client, auth_scheme, context, provider
):
  function_call = Mock()
  function_call.id = "auth-req-1"
  function_call.name = REQUEST_EUC_FUNCTION_CALL_NAME
  function_call.args = AuthToolArguments(
      function_call_id="call-123",
      auth_config=Mock(spec=AuthConfig, auth_scheme=auth_scheme),
  ).model_dump(by_alias=True, exclude_none=True)

  event1 = Mock()
  event1.get_function_calls.return_value = [function_call]
  event1.get_function_responses.return_value = []

  function_response = Mock()
  function_response.id = "auth-req-1"
  function_response.name = REQUEST_EUC_FUNCTION_CALL_NAME

  event2 = Mock()
  event2.get_function_calls.return_value = []
  event2.get_function_responses.return_value = [function_response]

  context.session.events = [event1, event2]
  context.function_call_id = "call-123"

  mock_client.retrieve_credentials.return_value = RetrieveCredentialsResponse({
      "uri_consent_required": {
          "authorization_uri": "https://example.com/auth",
          "consent_nonce": "sample-nonce",
      }
  })

  with pytest.raises(
      RuntimeError, match="Failed to retrieve consent based credential."
  ):
    await provider.get_auth_credential(auth_scheme, context)
