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
import copy
import threading
import time
from unittest.mock import Mock
from unittest.mock import patch

from authlib.oauth2.rfc6749 import OAuth2Token
from fastapi.openapi.models import APIKey
from fastapi.openapi.models import APIKeyIn
from fastapi.openapi.models import HTTPBase
from fastapi.openapi.models import OAuth2
from fastapi.openapi.models import OAuthFlowAuthorizationCode
from fastapi.openapi.models import OAuthFlowClientCredentials
from fastapi.openapi.models import OAuthFlows
from fastapi.openapi.models import OpenIdConnect
from google.adk.auth.auth_credential import _redact_credential_secrets
from google.adk.auth.auth_credential import AuthCredential
from google.adk.auth.auth_credential import AuthCredentialTypes
from google.adk.auth.auth_credential import HttpAuth
from google.adk.auth.auth_credential import HttpCredentials
from google.adk.auth.auth_credential import OAuth2Auth
from google.adk.auth.auth_credential import ServiceAccount
from google.adk.auth.auth_credential import ServiceAccountCredential
from google.adk.auth.auth_handler import AuthHandler
from google.adk.auth.auth_schemes import OpenIdConnectWithConfig
from google.adk.auth.auth_tool import AuthConfig
from google.adk.auth.exchanger.oauth2_credential_exchanger import OAuth2CredentialExchanger
import pytest


# Mock classes for testing
class MockState(dict):
  """Mock State class for testing."""

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)

  def get(self, key, default=None):
    return super().get(key, default)


class MockOAuth2Session:
  """Mock OAuth2Session for testing."""

  def __init__(
      self,
      client_id=None,
      client_secret=None,
      scope=None,
      redirect_uri=None,
      state=None,
      **kwargs,
  ):
    self.client_id = client_id
    self.client_secret = client_secret
    self.scope = scope
    self.redirect_uri = redirect_uri
    self.state = state
    self.extra_kwargs = kwargs

  def create_authorization_url(self, url, **kwargs):
    params = f"client_id={self.client_id}&scope={self.scope}"
    if kwargs.get("audience"):
      params += f"&audience={kwargs.get('audience')}"
    if kwargs.get("prompt"):
      params += f"&prompt={kwargs.get('prompt')}"
    return f"{url}?{params}", "mock_state"

  def fetch_token(
      self,
      token_endpoint,
      authorization_response=None,
      code=None,
      grant_type=None,
  ):
    return {
        "access_token": "mock_access_token",
        "token_type": "bearer",
        "expires_in": 3600,
        "refresh_token": "mock_refresh_token",
    }


# Fixtures for common test objects
@pytest.fixture
def oauth2_auth_scheme():
  """Create an OAuth2 auth scheme for testing."""
  # Create the OAuthFlows object first
  flows = OAuthFlows(
      authorizationCode=OAuthFlowAuthorizationCode(
          authorizationUrl="https://example.com/oauth2/authorize",
          tokenUrl="https://example.com/oauth2/token",
          scopes={"read": "Read access", "write": "Write access"},
      )
  )

  # Then create the OAuth2 object with the flows
  return OAuth2(flows=flows)


@pytest.fixture
def openid_auth_scheme():
  """Create an OpenID Connect auth scheme for testing."""
  return OpenIdConnectWithConfig(
      openIdConnectUrl="https://example.com/.well-known/openid-configuration",
      authorization_endpoint="https://example.com/oauth2/authorize",
      token_endpoint="https://example.com/oauth2/token",
      scopes=["openid", "profile", "email"],
  )


@pytest.fixture
def oauth2_credentials():
  """Create OAuth2 credentials for testing."""
  return AuthCredential(
      auth_type=AuthCredentialTypes.OAUTH2,
      oauth2=OAuth2Auth(
          client_id="mock_client_id",
          client_secret="mock_client_secret",
          redirect_uri="https://example.com/callback",
      ),
  )


@pytest.fixture
def oauth2_credentials_with_token():
  """Create OAuth2 credentials with a token for testing."""
  return AuthCredential(
      auth_type=AuthCredentialTypes.OAUTH2,
      oauth2=OAuth2Auth(
          client_id="mock_client_id",
          client_secret="mock_client_secret",
          redirect_uri="https://example.com/callback",
          access_token="mock_access_token",
          refresh_token="mock_refresh_token",
      ),
  )


@pytest.fixture
def oauth2_credentials_with_auth_uri():
  """Create OAuth2 credentials with an auth URI for testing."""
  return AuthCredential(
      auth_type=AuthCredentialTypes.OAUTH2,
      oauth2=OAuth2Auth(
          client_id="mock_client_id",
          client_secret="mock_client_secret",
          redirect_uri="https://example.com/callback",
          auth_uri="https://example.com/oauth2/authorize?client_id=mock_client_id&scope=read,write",
          state="mock_state",
      ),
  )


@pytest.fixture
def oauth2_credentials_with_auth_code():
  """Create OAuth2 credentials with an auth code for testing."""
  return AuthCredential(
      auth_type=AuthCredentialTypes.OAUTH2,
      oauth2=OAuth2Auth(
          client_id="mock_client_id",
          client_secret="mock_client_secret",
          redirect_uri="https://example.com/callback",
          auth_uri="https://example.com/oauth2/authorize?client_id=mock_client_id&scope=read,write",
          state="mock_state",
          auth_code="mock_auth_code",
          auth_response_uri="https://example.com/callback?code=mock_auth_code&state=mock_state",
      ),
  )


@pytest.fixture
def auth_config(oauth2_auth_scheme, oauth2_credentials):
  """Create an AuthConfig for testing."""
  # Create a copy of the credentials for the exchanged_auth_credential
  exchanged_credential = oauth2_credentials.model_copy(deep=True)

  return AuthConfig(
      auth_scheme=oauth2_auth_scheme,
      raw_auth_credential=oauth2_credentials,
      exchanged_auth_credential=exchanged_credential,
  )


@pytest.fixture
def auth_config_with_exchanged(
    oauth2_auth_scheme, oauth2_credentials, oauth2_credentials_with_auth_uri
):
  """Create an AuthConfig with exchanged credentials for testing."""
  return AuthConfig(
      auth_scheme=oauth2_auth_scheme,
      raw_auth_credential=oauth2_credentials,
      exchanged_auth_credential=oauth2_credentials_with_auth_uri,
  )


@pytest.fixture
def auth_config_with_auth_code(
    oauth2_auth_scheme, oauth2_credentials, oauth2_credentials_with_auth_code
):
  """Create an AuthConfig with auth code for testing."""
  return AuthConfig(
      auth_scheme=oauth2_auth_scheme,
      raw_auth_credential=oauth2_credentials,
      exchanged_auth_credential=oauth2_credentials_with_auth_code,
  )


class TestAuthHandlerInit:
  """Tests for the AuthHandler initialization."""

  def test_init(self, auth_config):
    """Test the initialization of AuthHandler."""
    handler = AuthHandler(auth_config)
    assert handler.auth_config == auth_config


class TestGenerateAuthUri:
  """Tests for the generate_auth_uri method."""

  @patch("google.adk.auth.auth_handler.OAuth2Session", MockOAuth2Session)
  def test_generate_auth_uri_oauth2(self, auth_config):
    """Test generating an auth URI for OAuth2."""
    handler = AuthHandler(auth_config)
    result = handler.generate_auth_uri()

    assert result.oauth2.auth_uri.startswith(
        "https://example.com/oauth2/authorize"
    )
    assert "client_id=mock_client_id" in result.oauth2.auth_uri
    assert "audience" not in result.oauth2.auth_uri
    assert result.oauth2.state == "mock_state"

  def test_generate_auth_uri_rejects_scheme_without_flows(
      self, oauth2_credentials
  ):
    """A scheme carrying no OAuth2 flows is reported, not an AttributeError."""
    config = AuthConfig(
        auth_scheme=OpenIdConnect(
            openIdConnectUrl=(
                "https://example.com/.well-known/openid-configuration"
            )
        ),
        raw_auth_credential=oauth2_credentials,
    )
    handler = AuthHandler(config)

    with pytest.raises(ValueError, match="no OAuth2 flows"):
      handler.generate_auth_uri()

  def test_generate_auth_uri_rejects_flows_without_endpoint(
      self, oauth2_credentials
  ):
    """Flows declaring no endpoint are reported, not a TypeError from authlib."""
    config = AuthConfig(
        auth_scheme=OAuth2(flows=OAuthFlows()),
        raw_auth_credential=oauth2_credentials,
    )
    handler = AuthHandler(config)

    with pytest.raises(ValueError, match="no flow declares an authorization"):
      handler.generate_auth_uri()

  @patch("google.adk.auth.auth_handler.OAuth2Session", MockOAuth2Session)
  def test_generate_auth_uri_with_audience_and_prompt(
      self, openid_auth_scheme, oauth2_credentials
  ):
    """Test generating an auth URI with audience and prompt."""
    oauth2_credentials.oauth2.audience = "test_audience"
    exchanged = oauth2_credentials.model_copy(deep=True)

    config = AuthConfig(
        auth_scheme=openid_auth_scheme,
        raw_auth_credential=oauth2_credentials,
        exchanged_auth_credential=exchanged,
    )
    handler = AuthHandler(config)
    result = handler.generate_auth_uri()

    assert "audience=test_audience" in result.oauth2.auth_uri
    assert "prompt=consent" in result.oauth2.auth_uri

  @patch("google.adk.auth.auth_handler.OAuth2Session", MockOAuth2Session)
  def test_generate_auth_uri_with_custom_prompt(
      self, openid_auth_scheme, oauth2_credentials
  ):
    """Test generating an auth URI with a custom prompt override."""
    oauth2_credentials.oauth2.prompt = "none"
    exchanged = oauth2_credentials.model_copy(deep=True)

    config = AuthConfig(
        auth_scheme=openid_auth_scheme,
        raw_auth_credential=oauth2_credentials,
        exchanged_auth_credential=exchanged,
    )
    handler = AuthHandler(config)
    result = handler.generate_auth_uri()

    assert "prompt=none" in result.oauth2.auth_uri

  @patch("google.adk.auth.auth_handler.OAuth2Session", MockOAuth2Session)
  def test_generate_auth_uri_openid(
      self, openid_auth_scheme, oauth2_credentials
  ):
    """Test generating an auth URI for OpenID Connect."""
    # Create a copy for the exchanged credential
    exchanged = oauth2_credentials.model_copy(deep=True)

    config = AuthConfig(
        auth_scheme=openid_auth_scheme,
        raw_auth_credential=oauth2_credentials,
        exchanged_auth_credential=exchanged,
    )
    handler = AuthHandler(config)
    result = handler.generate_auth_uri()

    assert result.oauth2.auth_uri.startswith(
        "https://example.com/oauth2/authorize"
    )
    assert "client_id=mock_client_id" in result.oauth2.auth_uri
    assert result.oauth2.state == "mock_state"

  @patch("google.adk.auth.auth_handler.OAuth2Session", MockOAuth2Session)
  def test_generate_auth_uri_client_credentials_with_missing_scopes(
      self, oauth2_credentials
  ):
    """Test client credentials flow tolerates missing scopes."""
    auth_scheme = OAuth2(
        flows=OAuthFlows(
            clientCredentials=OAuthFlowClientCredentials(
                tokenUrl="https://example.com/oauth2/token"
            )
        )
    )
    auth_scheme.flows.clientCredentials.scopes = None

    config = AuthConfig(
        auth_scheme=auth_scheme,
        raw_auth_credential=oauth2_credentials,
        exchanged_auth_credential=oauth2_credentials.model_copy(deep=True),
    )

    handler = AuthHandler(config)
    result = handler.generate_auth_uri()

    assert (
        result.oauth2.auth_uri
        == "https://example.com/oauth2/token?client_id=mock_client_id&scope=&prompt=consent"
    )
    assert result.oauth2.state == "mock_state"

  @patch("google.adk.auth.auth_handler.OAuth2Session")
  def test_generate_auth_uri_pkce(
      self, mock_oauth2_session, oauth2_auth_scheme, oauth2_credentials
  ):
    """Test generating an auth URI with PKCE."""
    oauth2_credentials.oauth2.code_challenge_method = "S256"
    exchanged = oauth2_credentials.model_copy(deep=True)

    config = AuthConfig(
        auth_scheme=oauth2_auth_scheme,
        raw_auth_credential=oauth2_credentials,
        exchanged_auth_credential=exchanged,
    )

    mock_client = Mock()
    mock_oauth2_session.return_value = mock_client
    mock_client.create_authorization_url.return_value = (
        "https://example.com/oauth2/authorize?code_challenge=...&code_challenge_method=S256",
        "mock_state",
    )

    handler = AuthHandler(config)
    result = handler.generate_auth_uri()

    assert result.oauth2.code_verifier is not None
    assert len(result.oauth2.code_verifier) == 48
    mock_client.create_authorization_url.assert_called_once()
    _, kwargs = mock_client.create_authorization_url.call_args
    assert "code_verifier" in kwargs
    assert kwargs["code_verifier"] == result.oauth2.code_verifier

  @patch("google.adk.auth.auth_handler.OAuth2Session")
  def test_generate_auth_uri_public_client_defaults_pkce_s256(
      self, mock_oauth2_session, oauth2_auth_scheme, caplog
  ):
    """Public clients default code_challenge_method to S256."""
    public_credential = AuthCredential(
        auth_type=AuthCredentialTypes.OAUTH2,
        oauth2=OAuth2Auth(
            client_id="public-client",
            redirect_uri="https://example.com/callback",
        ),
    )
    config = AuthConfig(
        auth_scheme=oauth2_auth_scheme,
        raw_auth_credential=public_credential,
        exchanged_auth_credential=public_credential.model_copy(deep=True),
    )
    mock_client = Mock()
    mock_oauth2_session.return_value = mock_client
    mock_client.create_authorization_url.return_value = (
        "https://example.com/oauth2/authorize?code_challenge=...&code_challenge_method=S256",
        "mock_state",
    )

    handler = AuthHandler(config)
    with caplog.at_level("WARNING", logger="google_adk"):
      result = handler.generate_auth_uri()
    auth_request = handler.generate_auth_request()

    assert (
        mock_oauth2_session.call_args.kwargs["code_challenge_method"] == "S256"
    )
    assert result.oauth2.code_challenge_method == "S256"
    assert result.oauth2.code_verifier is not None
    assert (
        auth_request.exchanged_auth_credential.oauth2.code_challenge_method
        == "S256"
    )
    assert (
        auth_request.exchanged_auth_credential.oauth2.code_verifier is not None
    )
    assert any(
        "client_secret is not set" in record.message
        and "public-client" in record.message
        for record in caplog.records
    )

    caplog.clear()
    public_credential.oauth2.code_challenge_method = "S256"
    with caplog.at_level("WARNING", logger="google_adk"):
      handler.generate_auth_uri()
    assert not caplog.records

  @patch("google.adk.auth.auth_handler.OAuth2Session")
  def test_generate_auth_uri_with_nonce(
      self, mock_oauth2_session, oauth2_auth_scheme, oauth2_credentials
  ):
    """Test that a nonce is forwarded to the authorization request."""
    oauth2_credentials.oauth2.nonce = "test_nonce"
    exchanged = oauth2_credentials.model_copy(deep=True)

    config = AuthConfig(
        auth_scheme=oauth2_auth_scheme,
        raw_auth_credential=oauth2_credentials,
        exchanged_auth_credential=exchanged,
    )

    mock_client = Mock()
    mock_oauth2_session.return_value = mock_client
    mock_client.create_authorization_url.return_value = (
        "https://example.com/oauth2/authorize?nonce=test_nonce",
        "mock_state",
    )

    handler = AuthHandler(config)
    handler.generate_auth_uri()

    _, kwargs = mock_client.create_authorization_url.call_args
    assert kwargs["nonce"] == "test_nonce"

  @patch("google.adk.auth.auth_handler.OAuth2Session")
  def test_generate_auth_uri_without_nonce(
      self, mock_oauth2_session, oauth2_auth_scheme, oauth2_credentials
  ):
    """Test that no nonce is sent when the credential has none."""
    exchanged = oauth2_credentials.model_copy(deep=True)

    config = AuthConfig(
        auth_scheme=oauth2_auth_scheme,
        raw_auth_credential=oauth2_credentials,
        exchanged_auth_credential=exchanged,
    )

    mock_client = Mock()
    mock_oauth2_session.return_value = mock_client
    mock_client.create_authorization_url.return_value = (
        "https://example.com/oauth2/authorize",
        "mock_state",
    )

    handler = AuthHandler(config)
    handler.generate_auth_uri()

    _, kwargs = mock_client.create_authorization_url.call_args
    assert "nonce" not in kwargs

  def test_generate_auth_uri_unsupported_pkce_method(
      self, oauth2_auth_scheme, oauth2_credentials
  ):
    """Test generating an auth URI with unsupported PKCE method."""
    oauth2_credentials.oauth2.code_challenge_method = "plain"
    exchanged = oauth2_credentials.model_copy(deep=True)

    config = AuthConfig(
        auth_scheme=oauth2_auth_scheme,
        raw_auth_credential=oauth2_credentials,
        exchanged_auth_credential=exchanged,
    )

    handler = AuthHandler(config)
    with pytest.raises(ValueError, match="Unsupported code_challenge_method"):
      handler.generate_auth_uri()


def _service_account_credential() -> AuthCredential:
  return AuthCredential(
      auth_type=AuthCredentialTypes.SERVICE_ACCOUNT,
      service_account=ServiceAccount(
          service_account_credential=ServiceAccountCredential(
              type="service_account",
              project_id="test_project",
              private_key_id="test_key_id",
              private_key="-----BEGIN PRIVATE KEY-----test",
              client_email="test@example.com",
              client_id="test_client_id",
              auth_uri="https://example.com/o/oauth2/auth",
              token_uri="https://example.com/token",
              auth_provider_x509_cert_url="https://example.com/certs",
              client_x509_cert_url="https://example.com/x509",
              universe_domain="example.com",
          ),
          scopes=["https://example.com/auth/cloud-platform"],
      ),
  )


class TestGenerateAuthRequest:
  """Tests for the generate_auth_request method."""

  def test_non_oauth_scheme(self):
    """Test that non-OAuth scheme secrets are redacted in the auth request."""
    # Use a SecurityBase instance without using APIKey which has validation issues
    api_key_scheme = APIKey(**{"name": "test_api_key", "in": APIKeyIn.header})

    credential = AuthCredential(
        auth_type=AuthCredentialTypes.API_KEY, api_key="test_api_key"
    )

    # Create a copy for the exchanged credential
    exchanged = credential.model_copy(deep=True)

    config = AuthConfig(
        auth_scheme=api_key_scheme,
        raw_auth_credential=credential,
        exchanged_auth_credential=exchanged,
    )

    handler = AuthHandler(config)
    result = handler.generate_auth_request()

    # api key is stripped from the client-facing request; everything else stays.
    assert result.auth_scheme == config.auth_scheme
    assert result.credential_key == config.credential_key
    assert result.raw_auth_credential.api_key is None
    assert result.exchanged_auth_credential.api_key is None

  def test_http_password_and_token_are_not_requested(self):
    """The configured HTTP password and token are not sent out either."""
    credential = AuthCredential(
        auth_type=AuthCredentialTypes.HTTP,
        http=HttpAuth(
            scheme="basic",
            credentials=HttpCredentials(
                username="test_user",
                password="test_password",
                token="test_token",
            ),
            additional_headers={"x-extra": "test_header_secret"},
        ),
    )
    config = AuthConfig(
        auth_scheme=APIKey(**{"name": "test_api_key", "in": APIKeyIn.header}),
        raw_auth_credential=credential,
    )

    result = AuthHandler(config).generate_auth_request()

    requested_http = result.raw_auth_credential.http
    assert requested_http.credentials.password is None
    assert requested_http.credentials.token is None
    assert requested_http.additional_headers is None
    assert requested_http.credentials.username == "test_user"

  def test_service_account_credential_is_not_requested(self):
    """The service account credential belongs to the agent, so it is dropped."""
    config = AuthConfig(
        auth_scheme=APIKey(**{"name": "test_api_key", "in": APIKeyIn.header}),
        raw_auth_credential=_service_account_credential(),
    )

    result = AuthHandler(config).generate_auth_request()

    assert result.raw_auth_credential.service_account is None
    configured = (
        config.raw_auth_credential.service_account.service_account_credential
    )
    assert configured.private_key == "-----BEGIN PRIVATE KEY-----test"

  def test_service_account_default_credential_is_not_requested(self):
    """An ADC service account config is dropped from the auth request too."""
    config = AuthConfig(
        auth_scheme=APIKey(**{"name": "test_api_key", "in": APIKeyIn.header}),
        raw_auth_credential=AuthCredential(
            auth_type=AuthCredentialTypes.SERVICE_ACCOUNT,
            service_account=ServiceAccount(use_default_credential=True),
        ),
    )

    result = AuthHandler(config).generate_auth_request()

    assert result.raw_auth_credential.service_account is None
    assert config.raw_auth_credential.service_account.use_default_credential

  def test_oauth2_tokens_and_codes_are_not_requested(self, oauth2_auth_scheme):
    """Pre-configured OAuth2 tokens and codes are not sent out in requests."""
    credential = AuthCredential(
        auth_type=AuthCredentialTypes.OAUTH2,
        oauth2=OAuth2Auth(
            client_id="mock_client_id",
            client_secret="mock_client_secret",
            redirect_uri="https://example.com/callback",
            access_token="mock_access_token",
            refresh_token="mock_refresh_token",
            id_token="mock_id_token",
            auth_code="mock_auth_code",
            auth_response_uri=(
                "https://example.com/callback?code=mock_auth_code"
            ),
        ),
    )
    config = AuthConfig(
        auth_scheme=oauth2_auth_scheme,
        raw_auth_credential=credential,
    )

    result = AuthHandler(config).generate_auth_request()

    assert result.exchanged_auth_credential.oauth2.auth_uri is not None
    for requested in (
        result.raw_auth_credential.oauth2,
        result.exchanged_auth_credential.oauth2,
    ):
      assert requested.access_token is None
      assert requested.refresh_token is None
      assert requested.id_token is None
      assert requested.auth_code is None
      assert requested.auth_response_uri is None
      assert requested.client_secret is None
      assert requested.client_id == "mock_client_id"
    assert config.raw_auth_credential.oauth2.access_token == "mock_access_token"
    assert config.raw_auth_credential.oauth2.auth_code == "mock_auth_code"

  def test_requested_config_round_trips_through_validation(self):
    """A redacted request validates directly and after API-server redaction."""
    config = AuthConfig(
        auth_scheme=APIKey(**{"name": "test_api_key", "in": APIKeyIn.header}),
        raw_auth_credential=_service_account_credential(),
    )

    result = AuthHandler(config).generate_auth_request()
    serialized = result.model_dump(
        mode="json", exclude_none=True, by_alias=True
    )
    for payload in (serialized, _redact_credential_secrets(serialized)):
      echoed = AuthConfig.model_validate(payload)
      assert echoed.credential_key == result.credential_key
      assert echoed.raw_auth_credential.service_account is None

  def test_with_existing_auth_uri(self, auth_config_with_exchanged):
    """Test when auth_uri already exists in exchanged credential."""
    handler = AuthHandler(auth_config_with_exchanged)
    result = handler.generate_auth_request()

    assert (
        result.exchanged_auth_credential.oauth2.auth_uri
        == auth_config_with_exchanged.exchanged_auth_credential.oauth2.auth_uri
    )

  def test_missing_raw_credential(self, oauth2_auth_scheme):
    """Test when raw_auth_credential is missing."""

    config = AuthConfig(
        auth_scheme=oauth2_auth_scheme,
    )
    handler = AuthHandler(config)

    with pytest.raises(ValueError, match="requires auth_credential"):
      handler.generate_auth_request()

  def test_missing_oauth2_in_raw_credential(self, oauth2_auth_scheme):
    """Test when oauth2 is missing in raw_auth_credential."""
    credential = AuthCredential(
        auth_type=AuthCredentialTypes.API_KEY, api_key="test_api_key"
    )

    # Create a copy for the exchanged credential
    exchanged = credential.model_copy(deep=True)

    config = AuthConfig(
        auth_scheme=oauth2_auth_scheme,
        raw_auth_credential=credential,
        exchanged_auth_credential=exchanged,
    )
    handler = AuthHandler(config)

    with pytest.raises(ValueError, match="requires oauth2 in auth_credential"):
      handler.generate_auth_request()

  def test_auth_uri_in_raw_credential(
      self, oauth2_auth_scheme, oauth2_credentials_with_auth_uri
  ):
    """Test when auth_uri exists in raw_credential."""
    config = AuthConfig(
        auth_scheme=oauth2_auth_scheme,
        raw_auth_credential=oauth2_credentials_with_auth_uri,
        exchanged_auth_credential=oauth2_credentials_with_auth_uri.model_copy(
            deep=True
        ),
        credential_key="my_tool_tokens",
    )
    handler = AuthHandler(config)
    result = handler.generate_auth_request()

    assert result.credential_key == "my_tool_tokens"
    assert (
        result.exchanged_auth_credential.oauth2.auth_uri
        == oauth2_credentials_with_auth_uri.oauth2.auth_uri
    )

  def test_missing_client_credentials(self, oauth2_auth_scheme):
    """Test when client_id is missing."""
    bad_credential = AuthCredential(
        auth_type=AuthCredentialTypes.OAUTH2,
        oauth2=OAuth2Auth(redirect_uri="https://example.com/callback"),
    )

    # Create a copy for the exchanged credential
    exchanged = bad_credential.model_copy(deep=True)

    config = AuthConfig(
        auth_scheme=oauth2_auth_scheme,
        raw_auth_credential=bad_credential,
        exchanged_auth_credential=exchanged,
    )
    handler = AuthHandler(config)

    with pytest.raises(ValueError, match="requires client_id"):
      handler.generate_auth_request()

  @patch("google.adk.auth.auth_handler.AuthHandler.generate_auth_uri")
  def test_public_client_without_client_secret(
      self, mock_generate_auth_uri, oauth2_auth_scheme
  ):
    """Public clients can start the auth request with client_id only."""
    public_credential = AuthCredential(
        auth_type=AuthCredentialTypes.OAUTH2,
        oauth2=OAuth2Auth(
            client_id="public-client",
            redirect_uri="https://example.com/callback",
        ),
    )
    mock_generate_auth_uri.return_value = public_credential.model_copy(
        deep=True
    )
    config = AuthConfig(
        auth_scheme=oauth2_auth_scheme,
        raw_auth_credential=public_credential,
        exchanged_auth_credential=public_credential.model_copy(deep=True),
    )
    handler = AuthHandler(config)

    result = handler.generate_auth_request()

    mock_generate_auth_uri.assert_called_once()
    assert result.raw_auth_credential.oauth2.client_id == "public-client"
    assert result.raw_auth_credential.oauth2.client_secret is None

  @patch("google.adk.auth.auth_handler.AuthHandler.generate_auth_uri")
  def test_generate_new_auth_uri(self, mock_generate_auth_uri, auth_config):
    """Test generating a new auth URI."""
    mock_credential = AuthCredential(
        auth_type=AuthCredentialTypes.OAUTH2,
        oauth2=OAuth2Auth(
            client_id="mock_client_id",
            client_secret="mock_client_secret",
            redirect_uri="https://example.com/callback",
            auth_uri="https://example.com/generated",
            state="generated_state",
        ),
    )
    mock_generate_auth_uri.return_value = mock_credential

    handler = AuthHandler(auth_config)
    result = handler.generate_auth_request()

    assert mock_generate_auth_uri.called
    expected = mock_credential.model_copy(deep=True)
    expected.oauth2.client_secret = None
    assert result.exchanged_auth_credential == expected
    assert result.raw_auth_credential.oauth2.client_secret is None
    assert result.raw_auth_credential.oauth2.client_id == "mock_client_id"

  @patch("google.adk.auth.auth_handler.AuthHandler.generate_auth_uri")
  def test_preserves_credential_key_on_generated_request(
      self, mock_generate_auth_uri, oauth2_auth_scheme, oauth2_credentials
  ):
    """Test that AuthHandler preserves an explicit credential_key."""
    mock_generate_auth_uri.return_value = AuthCredential(
        auth_type=AuthCredentialTypes.OAUTH2,
        oauth2=OAuth2Auth(
            client_id="mock_client_id",
            client_secret="mock_client_secret",
            auth_uri="https://example.com/generated",
            state="generated_state",
        ),
    )

    config = AuthConfig(
        auth_scheme=oauth2_auth_scheme,
        raw_auth_credential=oauth2_credentials,
        credential_key="my_tool_tokens",
    )
    handler = AuthHandler(config)
    result = handler.generate_auth_request()

    assert result.credential_key == "my_tool_tokens"


class TestGetAuthResponse:
  """Tests for the get_auth_response method."""

  def test_get_auth_response_exists(
      self, auth_config, oauth2_credentials_with_auth_uri
  ):
    """Test retrieving an existing auth response from state."""
    handler = AuthHandler(auth_config)
    state = MockState()

    # Store a credential in the state
    credential_key = auth_config.credential_key
    state["temp:" + credential_key] = oauth2_credentials_with_auth_uri

    result = handler.get_auth_response(state)
    assert result == oauth2_credentials_with_auth_uri

  def test_get_auth_response_not_exists(self, auth_config):
    """Test retrieving a nonexistent auth response from state."""
    handler = AuthHandler(auth_config)
    state = MockState()

    result = handler.get_auth_response(state)
    assert result is None

  def test_get_auth_response_temp_prefix_str_token(self, auth_config):
    """Test retrieving a string token stored under temp prefix in state."""
    handler = AuthHandler(auth_config)
    state = MockState()
    credential_key = auth_config.credential_key
    state["temp:" + credential_key] = "ya29.mock_token"

    result = handler.get_auth_response(state)

    assert result is not None
    assert result.auth_type == AuthCredentialTypes.OAUTH2
    assert result.oauth2.access_token == "ya29.mock_token"

  def test_get_auth_response_no_prefix_credential(
      self, auth_config, oauth2_credentials_with_auth_uri
  ):
    """Test retrieving a credential stored under the key without prefix."""
    handler = AuthHandler(auth_config)
    state = MockState()
    credential_key = auth_config.credential_key
    state[credential_key] = oauth2_credentials_with_auth_uri

    result = handler.get_auth_response(state)

    assert result == oauth2_credentials_with_auth_uri

  def test_get_auth_response_no_prefix_str_token(self, auth_config):
    """Test retrieving a string token stored under the key without prefix."""
    handler = AuthHandler(auth_config)
    state = MockState()
    credential_key = auth_config.credential_key
    state[credential_key] = "ya29.mock_token_no_prefix"

    result = handler.get_auth_response(state)

    assert result is not None
    assert result.auth_type == AuthCredentialTypes.OAUTH2
    assert result.oauth2.access_token == "ya29.mock_token_no_prefix"

  def test_get_auth_response_temp_prefix_dict(self, auth_config):
    """Test retrieving a credential dictionary stored under temp prefix."""
    handler = AuthHandler(auth_config)
    state = MockState()
    credential_key = auth_config.credential_key
    # Store dict in state representing an AuthCredential
    state["temp:" + credential_key] = {
        "auth_type": "oauth2",
        "oauth2": {"access_token": "ya29.mock_token_from_dict"},
    }

    result = handler.get_auth_response(state)

    assert result is not None
    assert result.auth_type == AuthCredentialTypes.OAUTH2
    assert result.oauth2.access_token == "ya29.mock_token_from_dict"

  def test_get_auth_response_no_prefix_dict(self, auth_config):
    """Test retrieving a credential dictionary stored under the key without prefix."""
    handler = AuthHandler(auth_config)
    state = MockState()
    credential_key = auth_config.credential_key
    state[credential_key] = {
        "auth_type": "oauth2",
        "oauth2": {"access_token": "ya29.mock_token_from_dict_no_prefix"},
    }

    result = handler.get_auth_response(state)

    assert result is not None
    assert result.auth_type == AuthCredentialTypes.OAUTH2
    assert result.oauth2.access_token == "ya29.mock_token_from_dict_no_prefix"

  def test_get_auth_response_api_key_str(self):
    """Test retrieving a string token under apiKey scheme wraps it as APIKey."""
    auth_scheme = APIKey(**{"name": "X-API-Key", "in": APIKeyIn.header})
    config = AuthConfig(auth_scheme=auth_scheme)
    handler = AuthHandler(config)
    state = MockState()
    credential_key = config.credential_key
    state["temp:" + credential_key] = "my_api_key_value"

    result = handler.get_auth_response(state)

    assert result is not None
    assert result.auth_type == AuthCredentialTypes.API_KEY
    assert result.api_key == "my_api_key_value"

  def test_get_auth_response_http_str(self):
    """Test retrieving a string token under http bearer scheme wraps it as HTTP Bearer."""
    from fastapi.openapi.models import HTTPBearer

    auth_scheme = HTTPBearer()
    config = AuthConfig(auth_scheme=auth_scheme)
    handler = AuthHandler(config)
    state = MockState()
    credential_key = config.credential_key
    state["temp:" + credential_key] = "my_http_bearer_token"

    result = handler.get_auth_response(state)

    assert result is not None
    assert result.auth_type == AuthCredentialTypes.HTTP
    assert result.http is not None
    assert result.http.scheme == "bearer"
    assert result.http.credentials.token == "my_http_bearer_token"

  def test_get_auth_response_http_basic_str_falls_back_and_returns_none(
      self, caplog
  ):
    """String under HTTP basic in temp key falls back instead of raising."""
    config = AuthConfig(
        auth_scheme=HTTPBase(scheme="basic"),
        credential_key="basic_cred",
    )
    handler = AuthHandler(config)
    state = MockState()
    state["temp:basic_cred"] = "invalid_bare_string"

    with caplog.at_level("WARNING", logger="google_adk"):
      assert handler.has_auth_response(state) is False
      assert handler.get_auth_response(state) is None
    assert any("temp:basic_cred" in r.message for r in caplog.records)
    assert not any("invalid_bare_string" in r.message for r in caplog.records)

    valid_cred = AuthCredential(
        auth_type=AuthCredentialTypes.HTTP,
        http=HttpAuth(
            scheme="basic",
            credentials=HttpCredentials(username="u", password="p"),
        ),
    )
    state["basic_cred"] = valid_cred

    assert handler.has_auth_response(state) is True
    assert handler.get_auth_response(state) == valid_cred

  @patch("google.adk.auth.oauth2_credential_util.OAuth2Session")
  def test_reattaches_configured_client_for_exchange(
      self, mock_oauth2_session, auth_config, oauth2_credentials_with_auth_code
  ):
    """Test exchanging a stored response that carries no client secret."""
    mock_client = Mock()
    mock_oauth2_session.return_value = mock_client
    mock_client.fetch_token.return_value = OAuth2Token(
        {"access_token": "mock_access_token"}
    )
    stored = oauth2_credentials_with_auth_code.model_copy(deep=True)
    stored.oauth2.client_id = None
    stored.oauth2.client_secret = None
    state = MockState()
    credential_key = "temp:" + auth_config.credential_key
    state[credential_key] = stored

    result = AuthHandler(auth_config).get_auth_response(state)

    assert result.oauth2.access_token == "mock_access_token"
    assert mock_oauth2_session.call_args[0][0] == "mock_client_id"
    assert mock_oauth2_session.call_args[0][1] == "mock_client_secret"
    # The exchanged token is kept, the secret that exchanged it is not.
    assert state[credential_key].oauth2.access_token == "mock_access_token"
    assert state[credential_key].oauth2.client_secret is None

  @patch("google.adk.auth.oauth2_credential_util.OAuth2Session")
  def test_exchanges_user_code_when_raw_config_had_preconfigured_token(
      self, mock_oauth2_session, oauth2_auth_scheme
  ):
    """Resume exchanges the user's code instead of reusing a stripped token."""
    raw_credential = AuthCredential(
        auth_type=AuthCredentialTypes.OAUTH2,
        oauth2=OAuth2Auth(
            client_id="mock_client_id",
            client_secret="mock_client_secret",
            redirect_uri="https://example.com/callback",
            access_token="preconfigured_access_token",
            refresh_token="preconfigured_refresh_token",
        ),
    )
    config = AuthConfig(
        auth_scheme=oauth2_auth_scheme,
        raw_auth_credential=raw_credential,
    )
    requested = AuthHandler(config).generate_auth_request()
    assert requested.exchanged_auth_credential.oauth2.access_token is None

    echoed = requested.exchanged_auth_credential.model_copy(deep=True)
    echoed.oauth2.auth_code = "user_auth_code"
    echoed.oauth2.auth_response_uri = (
        "https://example.com/callback?code=user_auth_code"
    )
    state = MockState()
    state["temp:" + config.credential_key] = echoed

    mock_client = Mock()
    mock_oauth2_session.return_value = mock_client
    mock_client.fetch_token.return_value = OAuth2Token(
        {"access_token": "exchanged_user_token"}
    )

    result = AuthHandler(config).get_auth_response(state)

    assert result.oauth2.access_token == "exchanged_user_token"
    assert mock_oauth2_session.call_args[0][0] == "mock_client_id"
    assert mock_oauth2_session.call_args[0][1] == "mock_client_secret"
    mock_client.fetch_token.assert_called_once()

  @patch("google.adk.auth.oauth2_credential_util.OAuth2Session")
  def test_get_auth_response_exchanges_public_client(
      self, mock_oauth2_session, oauth2_auth_scheme
  ):
    """Public clients exchange an auth code with client_id only."""
    public = AuthCredential(
        auth_type=AuthCredentialTypes.OAUTH2,
        oauth2=OAuth2Auth(
            client_id="public-client",
            redirect_uri="https://example.com/callback",
        ),
    )
    stored = public.model_copy(deep=True)
    stored.oauth2.auth_code = "public-auth-code"
    stored.oauth2.auth_response_uri = (
        "https://example.com/callback?code=public-auth-code"
    )
    stored.oauth2.code_verifier = "public-code-verifier"
    config = AuthConfig(
        auth_scheme=oauth2_auth_scheme,
        raw_auth_credential=public,
        exchanged_auth_credential=stored,
    )
    mock_client = Mock()
    mock_oauth2_session.return_value = mock_client
    mock_client.fetch_token.return_value = OAuth2Token(
        {"access_token": "public_access_token"}
    )
    state = MockState()
    state["temp:" + config.credential_key] = stored

    result = AuthHandler(config).get_auth_response(state)

    assert result.oauth2.access_token == "public_access_token"
    assert mock_oauth2_session.call_args[0][0] == "public-client"
    assert mock_oauth2_session.call_args[0][1] is None
    mock_client.fetch_token.assert_called_once()
    assert (
        mock_client.fetch_token.call_args.kwargs["code_verifier"]
        == "public-code-verifier"
    )

  @patch("google.adk.auth.oauth2_credential_util.OAuth2Session")
  def test_concurrent_callers_of_one_scope_redeem_the_code_once(
      self,
      mock_oauth2_session,
      auth_config,
      oauth2_credentials_with_auth_code,
  ):
    """Two threads sharing a credential must not both redeem the auth code."""
    stored = oauth2_credentials_with_auth_code.model_copy(deep=True)
    state = MockState()
    credential_key = "temp:" + auth_config.credential_key
    state[credential_key] = stored

    mock_client = Mock()
    mock_oauth2_session.return_value = mock_client
    token_calls = []
    exchanging = threading.Event()
    release = threading.Event()

    def fetch_token(*args, **kwargs):
      call_index = len(token_calls)
      token_calls.append(kwargs)
      if call_index:
        raise ValueError("invalid_grant: code already used")
      exchanging.set()
      assert release.wait(timeout=10)
      return OAuth2Token({"access_token": "concurrent_access_token"})

    mock_client.fetch_token.side_effect = fetch_token

    handler = AuthHandler(auth_config)
    scope = ("app", "user", "session")
    results, errors = [], []

    def call():
      try:
        results.append(handler._get_auth_response_sync(state, lock_scope=scope))
      except BaseException as e:  # pylint: disable=broad-exception-caught
        errors.append(e)

    first = threading.Thread(target=call)
    first.start()
    second = None
    try:
      assert exchanging.wait(timeout=10)
      second = threading.Thread(target=call)
      second.start()
      # Let the second caller reach the lock while the first still holds it.
      time.sleep(0.05)
      release.set()
      first.join(timeout=10)
      second.join(timeout=10)
    finally:
      release.set()

    assert not errors
    assert len(token_calls) == 1
    assert sorted(r.oauth2.access_token for r in results) == [
        "concurrent_access_token",
        "concurrent_access_token",
    ]
    assert (
        state[credential_key].oauth2.access_token == "concurrent_access_token"
    )

  @patch("google.adk.auth.oauth2_credential_util.OAuth2Session")
  def test_concurrent_callers_seeing_different_state_keys_redeem_once(
      self,
      mock_oauth2_session,
      auth_config,
      oauth2_credentials_with_auth_code,
  ):
    """A code moved to the fallback state key is still redeemed once."""
    state = MockState()
    temp_key = "temp:" + auth_config.credential_key
    fallback_key = auth_config.credential_key
    state[temp_key] = oauth2_credentials_with_auth_code.model_copy(deep=True)

    mock_client = Mock()
    mock_oauth2_session.return_value = mock_client
    token_calls = []
    exchanging = threading.Event()
    release = threading.Event()

    def fetch_token(*args, **kwargs):
      call_index = len(token_calls)
      token_calls.append(kwargs)
      if call_index:
        raise ValueError("invalid_grant: code already used")
      exchanging.set()
      assert release.wait(timeout=10)
      return OAuth2Token({"access_token": "first_access_token"})

    mock_client.fetch_token.side_effect = fetch_token

    handler = AuthHandler(auth_config)
    scope = ("app", "user", "session")
    results, errors = [], []

    def call():
      try:
        results.append(handler._get_auth_response_sync(state, lock_scope=scope))
      except BaseException as e:  # pylint: disable=broad-exception-caught
        errors.append(e)

    first = threading.Thread(target=call)
    first.start()
    second = None
    try:
      assert exchanging.wait(timeout=10)
      state[fallback_key] = state.pop(temp_key)
      second = threading.Thread(target=call)
      second.start()
      time.sleep(0.05)
      release.set()
      first.join(timeout=10)
      second.join(timeout=10)
    finally:
      release.set()

    assert not errors
    assert len(token_calls) == 1
    assert results[0].oauth2.access_token == "first_access_token"
    assert results[1].oauth2.access_token == "first_access_token"

  @patch("google.adk.auth.oauth2_credential_util.OAuth2Session")
  def test_concurrent_callers_of_different_scopes_exchange_concurrently(
      self,
      mock_oauth2_session,
      auth_config,
      oauth2_credentials_with_auth_code,
  ):
    """Credentials of different sessions must be exchanged independently.

    Each caller holds its own session in ``lock_scope``; a lock shared across
    sessions would serialize the two token requests and break the barrier.
    """
    mock_client = Mock()
    mock_oauth2_session.return_value = mock_client
    barrier = threading.Barrier(2, timeout=10)

    def fetch_token(*args, **kwargs):
      barrier.wait()
      return OAuth2Token({"access_token": "access_token"})

    mock_client.fetch_token.side_effect = fetch_token

    handler = AuthHandler(auth_config)
    results, errors = [], []

    def call(state, scope):
      try:
        results.append(handler._get_auth_response_sync(state, lock_scope=scope))
      except BaseException as e:  # pylint: disable=broad-exception-caught
        errors.append(e)

    for scope in (
        ("app", "user", "session-1"),
        ("app", "user", "session-2"),
    ):
      state = MockState()
      state["temp:" + auth_config.credential_key] = (
          oauth2_credentials_with_auth_code.model_copy(deep=True)
      )
      threading.Thread(target=call, args=(state, scope)).start()
    # Give both threads time to pass or fail the barrier.
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and len(results) + len(errors) < 2:
      time.sleep(0.05)
    assert not errors
    assert sorted(r.oauth2.access_token for r in results) == [
        "access_token",
        "access_token",
    ]

  @pytest.mark.asyncio
  @patch("google.adk.auth.oauth2_credential_util.OAuth2Session")
  async def test_async_exchange_does_not_use_the_sync_helper(
      self,
      mock_oauth2_session,
      auth_config,
      oauth2_credentials_with_auth_code,
      monkeypatch,
  ):
    """The async path exchanges without the worker thread and nested loop."""
    monkeypatch.setattr(
        OAuth2CredentialExchanger,
        "_exchange_sync",
        Mock(side_effect=AssertionError("_exchange_sync must not be used")),
    )
    mock_client = Mock()
    mock_oauth2_session.return_value = mock_client
    mock_client.fetch_token.return_value = OAuth2Token(
        {"access_token": "async_access_token"}
    )
    stored = oauth2_credentials_with_auth_code.model_copy(deep=True)
    stored.oauth2.client_id = "client_supplied_id"
    stored.oauth2.client_secret = None
    state = MockState()
    credential_key = "temp:" + auth_config.credential_key
    state[credential_key] = stored

    result = await AuthHandler(auth_config)._get_auth_response_async(state)

    assert result.oauth2.access_token == "async_access_token"
    # The stored response does not get to pick the OAuth2 client.
    assert mock_oauth2_session.call_args[0][0] == "mock_client_id"
    assert mock_oauth2_session.call_args[0][1] == "mock_client_secret"
    # The exchanged token is kept, the secret that exchanged it is not.
    assert state[credential_key].oauth2.access_token == "async_access_token"
    assert state[credential_key].oauth2.client_secret is None

  @pytest.mark.asyncio
  @patch("google.adk.auth.oauth2_credential_util.OAuth2Session")
  async def test_async_exchanges_public_client(
      self, mock_oauth2_session, oauth2_auth_scheme
  ):
    """Public clients exchange an auth code with client_id only."""
    public = AuthCredential(
        auth_type=AuthCredentialTypes.OAUTH2,
        oauth2=OAuth2Auth(
            client_id="public-client",
            redirect_uri="https://example.com/callback",
        ),
    )
    stored = public.model_copy(deep=True)
    stored.oauth2.auth_code = "public-auth-code"
    stored.oauth2.auth_response_uri = (
        "https://example.com/callback?code=public-auth-code"
    )
    config = AuthConfig(
        auth_scheme=oauth2_auth_scheme,
        raw_auth_credential=public,
        exchanged_auth_credential=stored,
    )
    mock_client = Mock()
    mock_oauth2_session.return_value = mock_client
    mock_client.fetch_token.return_value = OAuth2Token(
        {"access_token": "public_access_token"}
    )
    state = MockState()
    state["temp:" + config.credential_key] = stored

    result = await AuthHandler(config)._get_auth_response_async(state)

    assert result.oauth2.access_token == "public_access_token"
    assert mock_oauth2_session.call_args[0][0] == "public-client"
    assert mock_oauth2_session.call_args[0][1] is None
    mock_client.fetch_token.assert_called_once()

  @pytest.mark.asyncio
  @patch("google.adk.auth.oauth2_credential_util.OAuth2Session")
  async def test_async_skips_exchange_when_token_already_present(
      self, mock_oauth2_session, auth_config, oauth2_credentials_with_auth_code
  ):
    """A stored response that already holds a token is not exchanged again."""
    stored = oauth2_credentials_with_auth_code.model_copy(deep=True)
    stored.oauth2.access_token = "already_exchanged_token"
    state = MockState()
    state["temp:" + auth_config.credential_key] = stored

    result = await AuthHandler(auth_config)._get_auth_response_async(state)

    assert result.oauth2.access_token == "already_exchanged_token"
    mock_oauth2_session.assert_not_called()

  @pytest.mark.asyncio
  async def test_async_returns_none_when_no_response_stored(self, auth_config):
    """Nothing stored means no credential and no exchange."""
    result = await AuthHandler(auth_config)._get_auth_response_async(
        MockState()
    )

    assert result is None

  @pytest.mark.asyncio
  @patch("google.adk.auth.oauth2_credential_util.OAuth2Session")
  async def test_async_concurrent_callers_of_one_scope_redeem_the_code_once(
      self,
      mock_oauth2_session,
      auth_config,
      oauth2_credentials_with_auth_code,
  ):
    """Two callers of one session must not both redeem the same auth code."""
    stored = oauth2_credentials_with_auth_code.model_copy(deep=True)
    state = MockState()
    credential_key = "temp:" + auth_config.credential_key
    state[credential_key] = stored

    mock_client = Mock()
    mock_oauth2_session.return_value = mock_client
    token_calls = []

    def fetch_token(*args, **kwargs):
      call_index = len(token_calls)
      token_calls.append(kwargs)
      # Keeps the first exchange in flight while the second caller runs.
      time.sleep(0.05)
      if call_index:
        raise ValueError("invalid_grant: code already used")
      return OAuth2Token({"access_token": "concurrent_access_token"})

    mock_client.fetch_token.side_effect = fetch_token

    handler = AuthHandler(auth_config)
    scope = ("app", "user", "session")
    first, second = await asyncio.gather(
        handler._get_auth_response_async(state, lock_scope=scope),
        handler._get_auth_response_async(state, lock_scope=scope),
    )

    assert len(token_calls) == 1
    assert first.oauth2.access_token == "concurrent_access_token"
    assert second.oauth2.access_token == "concurrent_access_token"
    assert (
        state[credential_key].oauth2.access_token == "concurrent_access_token"
    )

  @pytest.mark.asyncio
  @patch("google.adk.auth.oauth2_credential_util.OAuth2Session")
  async def test_async_callers_seeing_different_state_keys_redeem_once(
      self,
      mock_oauth2_session,
      auth_config,
      oauth2_credentials_with_auth_code,
  ):
    """A code moved to the fallback state key is still redeemed once."""
    state = MockState()
    temp_key = "temp:" + auth_config.credential_key
    state[temp_key] = oauth2_credentials_with_auth_code.model_copy(deep=True)

    mock_client = Mock()
    mock_oauth2_session.return_value = mock_client
    token_calls = []
    exchanging = threading.Event()
    release = threading.Event()

    def fetch_token(*args, **kwargs):
      call_index = len(token_calls)
      token_calls.append(kwargs)
      if call_index:
        raise ValueError("invalid_grant: code already used")
      exchanging.set()
      release.wait(timeout=10)
      return OAuth2Token({"access_token": "first_access_token"})

    mock_client.fetch_token.side_effect = fetch_token

    handler = AuthHandler(auth_config)
    scope = ("app", "user", "session")
    first_task = asyncio.create_task(
        handler._get_auth_response_async(state, lock_scope=scope)
    )
    try:
      assert await asyncio.to_thread(exchanging.wait, 10)
      state[auth_config.credential_key] = state.pop(temp_key)
      second_task = asyncio.create_task(
          handler._get_auth_response_async(state, lock_scope=scope)
      )
      await asyncio.sleep(0.05)
    finally:
      release.set()
    first, second = await asyncio.gather(first_task, second_task)

    assert len(token_calls) == 1
    assert first.oauth2.access_token == "first_access_token"
    assert second.oauth2.access_token == "first_access_token"

  @pytest.mark.asyncio
  @patch("google.adk.auth.oauth2_credential_util.OAuth2Session")
  async def test_async_callers_of_different_scopes_exchange_concurrently(
      self,
      mock_oauth2_session,
      auth_config,
      oauth2_credentials_with_auth_code,
  ):
    """Credentials of different sessions must be exchanged independently.

    The lock is scoped to the session that owns the credential, so one user's
    token request does not delay another user's.
    """
    mock_client = Mock()
    mock_oauth2_session.return_value = mock_client
    # Both exchanges have to be in flight at the same time. A lock shared by
    # the two scopes would serialize them and break the barrier.
    barrier = threading.Barrier(2, timeout=10)

    def fetch_token(*args, **kwargs):
      barrier.wait()
      return OAuth2Token({"access_token": "access_token"})

    mock_client.fetch_token.side_effect = fetch_token

    handler = AuthHandler(auth_config)
    first_state = MockState()
    first_state["temp:" + auth_config.credential_key] = (
        oauth2_credentials_with_auth_code.model_copy(deep=True)
    )
    second_state = MockState()
    second_state["temp:" + auth_config.credential_key] = (
        oauth2_credentials_with_auth_code.model_copy(deep=True)
    )

    first, second = await asyncio.gather(
        handler._get_auth_response_async(
            first_state, lock_scope=("app", "user", "session-1")
        ),
        handler._get_auth_response_async(
            second_state, lock_scope=("app", "user", "session-2")
        ),
    )

    assert first.oauth2.access_token == "access_token"
    assert second.oauth2.access_token == "access_token"


class TestParseAndStoreAuthResponse:
  """Tests for the parse_and_store_auth_response method."""

  @pytest.mark.asyncio
  async def test_non_oauth_scheme(self, auth_config_with_exchanged):
    """Test with a non-OAuth auth scheme."""
    # Modify the auth scheme type to be non-OAuth
    auth_config = copy.deepcopy(auth_config_with_exchanged)
    auth_config.auth_scheme = APIKey(
        **{"name": "test_api_key", "in": APIKeyIn.header}
    )
    auth_config.exchanged_auth_credential.api_key = "user_supplied_api_key"

    handler = AuthHandler(auth_config)
    state = MockState()

    await handler.parse_and_store_auth_response(state)

    credential_key = auth_config.credential_key
    expected = auth_config.exchanged_auth_credential.model_copy(deep=True)
    expected.oauth2.client_secret = None
    stored = state["temp:" + credential_key]
    assert stored == expected
    assert stored.api_key == "user_supplied_api_key"

  @patch("google.adk.auth.auth_handler.AuthHandler.exchange_auth_token")
  @pytest.mark.asyncio
  async def test_oauth_scheme(
      self, mock_exchange_token, auth_config_with_exchanged
  ):
    """Test with an OAuth auth scheme."""
    mock_exchange_token.return_value = AuthCredential(
        auth_type=AuthCredentialTypes.OAUTH2,
        oauth2=OAuth2Auth(access_token="exchanged_token"),
    )

    handler = AuthHandler(auth_config_with_exchanged)
    state = MockState()

    await handler.parse_and_store_auth_response(state)

    credential_key = auth_config_with_exchanged.credential_key
    assert state["temp:" + credential_key] == mock_exchange_token.return_value
    assert mock_exchange_token.called

  @patch("google.adk.auth.auth_handler.AuthHandler.exchange_auth_token")
  @pytest.mark.asyncio
  async def test_oauth_scheme_public_client(
      self, mock_exchange_token, oauth2_auth_scheme
  ):
    """Public clients defer token exchange to get_auth_response."""
    public = AuthCredential(
        auth_type=AuthCredentialTypes.OAUTH2,
        oauth2=OAuth2Auth(
            client_id="public-client",
            redirect_uri="https://example.com/callback",
        ),
    )
    exchanged = public.model_copy(deep=True)
    exchanged.oauth2.auth_code = "public-auth-code"
    config = AuthConfig(
        auth_scheme=oauth2_auth_scheme,
        raw_auth_credential=public,
        exchanged_auth_credential=exchanged,
    )
    state = MockState()

    await AuthHandler(config).parse_and_store_auth_response(state)

    assert not mock_exchange_token.called
    assert state["temp:" + config.credential_key] == exchanged

  @pytest.mark.asyncio
  async def test_empty_credential_key_raises_error(self, oauth2_auth_scheme):
    """Test that ValueError is raised when credential_key is empty."""
    config = AuthConfig(
        auth_scheme=oauth2_auth_scheme,
    )
    config.credential_key = ""  # Bypass init logic that sets it
    handler = AuthHandler(config)
    state = MockState()

    with pytest.raises(ValueError, match="credential_key is empty."):
      await handler.parse_and_store_auth_response(state)


class TestExchangeAuthToken:
  """Tests for the exchange_auth_token method."""

  @pytest.mark.asyncio
  async def test_token_exchange_not_supported(
      self, auth_config_with_auth_code, monkeypatch
  ):
    """Test when token exchange is not supported."""
    monkeypatch.setattr(
        "google.adk.auth.exchanger.oauth2_credential_exchanger.AUTHLIB_AVAILABLE",
        False,
    )

    handler = AuthHandler(auth_config_with_auth_code)
    result = await handler.exchange_auth_token()

    assert result == auth_config_with_auth_code.exchanged_auth_credential

  @pytest.mark.asyncio
  async def test_missing_exchanged_credential_raises(
      self, oauth2_auth_scheme, oauth2_credentials
  ):
    handler = AuthHandler(
        AuthConfig(
            auth_scheme=oauth2_auth_scheme,
            raw_auth_credential=oauth2_credentials,
        )
    )

    with pytest.raises(ValueError, match="exchanged_auth_credential"):
      await handler.exchange_auth_token()

  @pytest.mark.asyncio
  async def test_openid_missing_token_endpoint(
      self, openid_auth_scheme, oauth2_credentials_with_auth_code
  ):
    """Test OpenID Connect without a token endpoint."""
    # Create a scheme without token_endpoint
    scheme_without_token = copy.deepcopy(openid_auth_scheme)
    delattr(scheme_without_token, "token_endpoint")

    config = AuthConfig(
        auth_scheme=scheme_without_token,
        raw_auth_credential=oauth2_credentials_with_auth_code,
        exchanged_auth_credential=oauth2_credentials_with_auth_code,
    )

    handler = AuthHandler(config)
    result = await handler.exchange_auth_token()

    assert result == oauth2_credentials_with_auth_code

  @pytest.mark.asyncio
  async def test_oauth2_missing_token_url(
      self, oauth2_auth_scheme, oauth2_credentials_with_auth_code
  ):
    """Test OAuth2 without a token URL."""
    # Create a scheme without tokenUrl
    scheme_without_token = copy.deepcopy(oauth2_auth_scheme)
    scheme_without_token.flows.authorizationCode.tokenUrl = None

    config = AuthConfig(
        auth_scheme=scheme_without_token,
        raw_auth_credential=oauth2_credentials_with_auth_code,
        exchanged_auth_credential=oauth2_credentials_with_auth_code,
    )

    handler = AuthHandler(config)
    result = await handler.exchange_auth_token()

    assert result == oauth2_credentials_with_auth_code

  @pytest.mark.asyncio
  async def test_non_oauth_scheme(self, auth_config_with_auth_code):
    """Test with a non-OAuth auth scheme."""
    # Modify the auth scheme type to be non-OAuth
    auth_config = copy.deepcopy(auth_config_with_auth_code)
    auth_config.auth_scheme = APIKey(
        **{"name": "test_api_key", "in": APIKeyIn.header}
    )

    handler = AuthHandler(auth_config)
    result = await handler.exchange_auth_token()

    assert result == auth_config.exchanged_auth_credential

  @pytest.mark.asyncio
  async def test_missing_credentials(self, oauth2_auth_scheme):
    """Test with missing credentials."""
    empty_credential = AuthCredential(auth_type=AuthCredentialTypes.OAUTH2)

    config = AuthConfig(
        auth_scheme=oauth2_auth_scheme,
        exchanged_auth_credential=empty_credential,
    )

    handler = AuthHandler(config)
    result = await handler.exchange_auth_token()

    assert result == empty_credential

  @pytest.mark.asyncio
  async def test_credentials_with_token(
      self, auth_config, oauth2_credentials_with_token
  ):
    """Test when credentials already have a token."""
    config = AuthConfig(
        auth_scheme=auth_config.auth_scheme,
        raw_auth_credential=auth_config.raw_auth_credential,
        exchanged_auth_credential=oauth2_credentials_with_token,
    )

    handler = AuthHandler(config)
    result = await handler.exchange_auth_token()

    assert result == oauth2_credentials_with_token

  @patch("google.adk.auth.oauth2_credential_util.OAuth2Session")
  @pytest.mark.asyncio
  async def test_successful_token_exchange(
      self, mock_oauth2_session, auth_config_with_auth_code
  ):
    """Test a successful token exchange."""
    # Setup mock OAuth2Session
    mock_client = Mock()
    mock_oauth2_session.return_value = mock_client
    mock_tokens = OAuth2Token({
        "access_token": "mock_access_token",
        "refresh_token": "mock_refresh_token",
        "expires_at": int(time.time()) + 3600,
        "expires_in": 3600,
    })
    mock_client.fetch_token.return_value = mock_tokens

    handler = AuthHandler(auth_config_with_auth_code)
    result = await handler.exchange_auth_token()

    assert result.oauth2.access_token == "mock_access_token"
    assert result.oauth2.refresh_token == "mock_refresh_token"
    assert result.auth_type == AuthCredentialTypes.OAUTH2
