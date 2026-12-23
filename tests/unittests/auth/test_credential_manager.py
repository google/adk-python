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
import time
from unittest.mock import ANY
from unittest.mock import AsyncMock
from unittest.mock import Mock
from unittest.mock import patch

from authlib.oauth2.rfc6749 import OAuth2Error
from fastapi.openapi.models import OAuth2
from fastapi.openapi.models import OAuthFlowAuthorizationCode
from fastapi.openapi.models import OAuthFlowClientCredentials
from fastapi.openapi.models import OAuthFlowImplicit
from fastapi.openapi.models import OAuthFlows
from fastapi.openapi.models import SecurityBase
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.llm_agent import Agent
from google.adk.auth import oauth2_credential_util
from google.adk.auth._auth_resume import store_auth_response
from google.adk.auth.auth_credential import AuthCredential
from google.adk.auth.auth_credential import AuthCredentialTypes
from google.adk.auth.auth_credential import OAuth2Auth
from google.adk.auth.auth_credential import ServiceAccount
from google.adk.auth.auth_credential import ServiceAccountCredential
from google.adk.auth.auth_handler import AuthHandler
from google.adk.auth.auth_schemes import AuthScheme
from google.adk.auth.auth_schemes import AuthSchemeType
from google.adk.auth.auth_schemes import CustomAuthScheme
from google.adk.auth.auth_schemes import ExtendedOAuth2
from google.adk.auth.auth_schemes import OpenIdConnectWithConfig
from google.adk.auth.auth_tool import AuthConfig
from google.adk.auth.base_auth_provider import BaseAuthProvider
from google.adk.auth.credential_manager import _rehydrate_custom_scheme
from google.adk.auth.credential_manager import CredentialManager
from google.adk.auth.credential_manager import ServiceAccountCredentialExchanger
from google.adk.auth.credential_service.in_memory_credential_service import InMemoryCredentialService
from google.adk.auth.exchanger.base_credential_exchanger import BaseCredentialExchanger
from google.adk.auth.exchanger.base_credential_exchanger import ExchangeResult
from google.adk.auth.oauth2_discovery import AuthorizationServerMetadata
from google.adk.auth.oauth2_discovery import ProtectedResourceMetadata
from google.adk.auth.refresher import base_credential_refresher
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.tools.tool_context import ToolContext
from pydantic import Field
import pytest

from .. import testing_utils


class DummyAuthScheme(CustomAuthScheme):
  """A custom auth scheme for testing pluggable auth providers."""

  type_: str = "dummy_auth_scheme"


class TestCredentialManager:
  """Test suite for CredentialManager."""

  @pytest.fixture(autouse=True)
  def _clear_registry(self):
    """Clear the global auth provider registry before each test."""
    CredentialManager._auth_provider_registry._providers.clear()

  def test_register_auth_provider(self, mocker):
    """Test register_auth_provider class method."""
    provider = mocker.Mock(
        spec=BaseAuthProvider, supported_auth_schemes=(DummyAuthScheme,)
    )

    CredentialManager.register_auth_provider(provider)

    assert (
        CredentialManager._auth_provider_registry._providers[DummyAuthScheme]
        == provider
    )

  @patch("google.adk.auth.credential_manager.logger")
  def test_register_auth_provider_collision(self, mock_logger, mocker):
    """Test register_auth_provider logs warning on scheme collision, but ignores exact duplicates."""
    provider1 = mocker.Mock(
        spec=BaseAuthProvider, supported_auth_schemes=(DummyAuthScheme,)
    )
    CredentialManager.register_auth_provider(provider1)

    # Identical provider does not warn
    CredentialManager.register_auth_provider(provider1)
    mock_logger.warning.assert_not_called()

    provider2 = mocker.Mock(
        spec=BaseAuthProvider, supported_auth_schemes=(DummyAuthScheme,)
    )

    CredentialManager.register_auth_provider(provider2)
    mock_logger.warning.assert_called_once()
    assert (
        CredentialManager._auth_provider_registry._providers[DummyAuthScheme]
        == provider1
    )

  def test_init(self):
    """Test CredentialManager initialization."""
    auth_config = Mock(spec=AuthConfig)
    manager = CredentialManager(auth_config)
    assert manager._auth_config == auth_config

  @pytest.mark.asyncio
  async def test_request_credential(self):
    """Test request_credential method."""
    auth_config = Mock(spec=AuthConfig)
    tool_context = Mock()
    tool_context.request_credential = Mock()

    manager = CredentialManager(auth_config)
    await manager.request_credential(tool_context)

    tool_context.request_credential.assert_called_once_with(auth_config)

  @pytest.mark.asyncio
  async def test_get_auth_credential_rehydrates_custom_scheme(self, mocker):
    """Test that get_auth_credential rehydrates generic CustomAuthScheme."""

    class SpecificCustomScheme(CustomAuthScheme):
      type_: str = "specific_custom_scheme"

    # Create a generic CustomAuthScheme instance that models SpecificCustomScheme data
    mock_scheme_data = {"type": "specific_custom_scheme"}
    raw_custom_scheme = CustomAuthScheme.model_validate(mock_scheme_data)

    # Verify it's exactly the base class currently
    assert type(raw_custom_scheme) is CustomAuthScheme

    auth_config = mocker.Mock(spec=AuthConfig)
    auth_config.auth_scheme = raw_custom_scheme

    mock_context = mocker.Mock(spec=CallbackContext)

    manager = CredentialManager(auth_config)

    # Supply a mock provider so we bypass the complex native token loading logic downstream
    mock_provider = mocker.AsyncMock(spec=BaseAuthProvider)
    mock_provider.get_auth_credential.return_value = AuthCredential(
        auth_type=AuthCredentialTypes.API_KEY, api_key="dummy"
    )
    mocker.patch.object(
        manager._auth_provider_registry,
        "get_provider",
        return_value=mock_provider,
    )

    await manager.get_auth_credential(mock_context)

    # Verify the auth_scheme mutated to the specific subclass
    assert isinstance(manager._auth_config.auth_scheme, SpecificCustomScheme)
    assert manager._auth_config.auth_scheme.type_ == "specific_custom_scheme"

  @pytest.mark.asyncio
  async def test_get_auth_credential_uses_registered_provider(self, mocker):
    """Test get_auth_credential uses registered provider if available."""
    credential = AuthCredential(
        auth_type=AuthCredentialTypes.API_KEY, api_key="test-key"
    )
    provider = mocker.AsyncMock(
        spec=BaseAuthProvider, supported_auth_schemes=(DummyAuthScheme,)
    )
    provider.get_auth_credential.return_value = credential
    manager = CredentialManager(
        mocker.Mock(spec=AuthConfig, auth_scheme=DummyAuthScheme())
    )
    CredentialManager.register_auth_provider(provider)
    mock_context = mocker.Mock(spec=CallbackContext)

    received_credential = await manager.get_auth_credential(mock_context)

    assert received_credential is credential

  @pytest.mark.asyncio
  async def test_get_auth_credential_fallback_when_no_provider(self, mocker):
    """Test fallback to standard flow when no provider is registered."""
    api_key_cred = AuthCredential(
        auth_type=AuthCredentialTypes.API_KEY,
        api_key="fallback-key-no-provider",
    )

    auth_scheme = mocker.Mock(spec=AuthScheme)
    auth_scheme.type_ = AuthSchemeType.apiKey

    auth_config = mocker.Mock(spec=AuthConfig)
    auth_config.auth_scheme = auth_scheme
    auth_config.raw_auth_credential = api_key_cred
    auth_config.exchanged_auth_credential = None
    auth_config.credential_key = "test_key"

    manager = CredentialManager(auth_config)

    # Setup registry to return None (no provider found)
    mocker.patch.object(
        CredentialManager._auth_provider_registry,
        "get_provider",
        return_value=None,
    )

    result = await manager.get_auth_credential(mocker.Mock())

    assert result == api_key_cred

  @pytest.mark.asyncio
  async def test_get_auth_credential_raises_error_when_provider_returns_none(
      self, mocker
  ):
    """Test that a ValueError is raised when registered provider returns None."""
    api_key_cred = AuthCredential(
        auth_type=AuthCredentialTypes.API_KEY, api_key="fallback-key"
    )

    provider = mocker.AsyncMock(
        spec=BaseAuthProvider, supported_auth_schemes=(DummyAuthScheme,)
    )
    provider.get_auth_credential.return_value = None

    auth_config = mocker.Mock(spec=AuthConfig)
    auth_config.auth_scheme = DummyAuthScheme()
    auth_config.raw_auth_credential = api_key_cred
    auth_config.exchanged_auth_credential = None

    manager = CredentialManager(auth_config)
    CredentialManager.register_auth_provider(provider)

    mock_context = mocker.Mock(spec=CallbackContext)

    with pytest.raises(
        ValueError, match="AuthProvider did not return a credential."
    ):
      await manager.get_auth_credential(mock_context)

  @pytest.mark.asyncio
  async def test_get_auth_credential_triggers_user_consent_when_provider_returns_auth_uri(
      self, mocker
  ):
    """Test get_auth_credential triggers user consent when provider returns oauth2 credential with auth_uri."""
    credential = mocker.Mock(spec=AuthCredential)
    credential.oauth2 = mocker.Mock(auth_uri="http://auth", access_token=None)

    provider = mocker.AsyncMock(
        spec=BaseAuthProvider, supported_auth_schemes=(DummyAuthScheme,)
    )
    provider.get_auth_credential.return_value = credential

    manager = CredentialManager(
        mocker.Mock(spec=AuthConfig, auth_scheme=DummyAuthScheme())
    )
    CredentialManager.register_auth_provider(provider)
    mock_context = mocker.Mock(spec=CallbackContext)

    assert await manager.get_auth_credential(mock_context) is None
    assert manager._auth_config.exchanged_auth_credential is credential

  @pytest.mark.asyncio
  async def test_load_auth_credentials_success(self):
    """Test load_auth_credential with successful flow."""
    # Create mocks
    auth_config = Mock(spec=AuthConfig)
    auth_config.raw_auth_credential = None
    auth_config.exchanged_auth_credential = None
    auth_config.auth_scheme = Mock(spec=AuthScheme)
    auth_config.credential_key = "test_key"

    # Mock the credential that will be returned
    mock_credential = Mock(spec=AuthCredential)
    mock_credential.auth_type = AuthCredentialTypes.API_KEY

    tool_context = Mock()

    manager = CredentialManager(auth_config)

    # Mock the private methods
    manager._validate_credential = AsyncMock()
    manager._is_credential_ready = Mock(return_value=False)
    manager._load_existing_credential = AsyncMock(return_value=None)
    manager._load_from_auth_response = AsyncMock(return_value=mock_credential)
    manager._exchange_credential = AsyncMock(
        return_value=(mock_credential, False)
    )
    manager._refresh_credential = AsyncMock(
        return_value=(mock_credential, False)
    )
    manager._save_credential = AsyncMock()

    result = await manager.get_auth_credential(tool_context)

    # Verify all methods were called
    manager._validate_credential.assert_called_once()
    manager._is_credential_ready.assert_called_once()
    manager._load_existing_credential.assert_called_once_with(tool_context)
    manager._load_from_auth_response.assert_called_once_with(tool_context)
    manager._exchange_credential.assert_called_once_with(mock_credential)
    manager._refresh_credential.assert_called_once_with(mock_credential)
    manager._save_credential.assert_called_once_with(
        tool_context, mock_credential
    )

    assert result == mock_credential

  @pytest.mark.asyncio
  async def test_load_auth_credentials_no_credential(self):
    """Test load_auth_credential when no credential is available."""
    auth_config = Mock(spec=AuthConfig)
    auth_config.raw_auth_credential = None
    auth_config.exchanged_auth_credential = None
    auth_config.credential_key = "test_key"
    # Add auth_scheme for the _is_client_credentials_flow method
    auth_config.auth_scheme = Mock()
    auth_config.auth_scheme.flows = None

    tool_context = Mock()

    manager = CredentialManager(auth_config)

    # Mock the private methods
    manager._validate_credential = AsyncMock()
    manager._is_credential_ready = Mock(return_value=False)
    manager._load_existing_credential = AsyncMock(return_value=None)
    manager._load_from_auth_response = AsyncMock(return_value=None)

    result = await manager.get_auth_credential(tool_context)

    # Verify methods were called but no credential returned
    manager._validate_credential.assert_called_once()
    manager._is_credential_ready.assert_called_once()
    manager._load_existing_credential.assert_called_once_with(tool_context)
    manager._load_from_auth_response.assert_called_once_with(tool_context)

    assert result is None

  @pytest.mark.asyncio
  async def test_get_auth_credential_service_account_skips_cache(
      self, mocker, service_account_credential
  ):
    """Test that Service Account credentials bypass the load/save cache."""
    from fastapi.openapi.models import OAuth2
    from fastapi.openapi.models import OAuthFlowClientCredentials
    from fastapi.openapi.models import OAuthFlows
    from google.adk.auth.auth_credential import HttpAuth
    from google.adk.auth.auth_credential import HttpCredentials

    auth_scheme = OAuth2(
        flows=OAuthFlows(
            clientCredentials=OAuthFlowClientCredentials(
                tokenUrl="https://example.com/token",
                scopes={},
            )
        )
    )

    auth_config = AuthConfig(
        auth_scheme=auth_scheme,
        raw_auth_credential=service_account_credential,
    )

    exchanged_credential = AuthCredential(
        auth_type=AuthCredentialTypes.HTTP,
        http=HttpAuth(
            scheme="bearer",
            credentials=HttpCredentials(token="sa-access-token"),
        ),
    )

    tool_context = mocker.Mock(spec=CallbackContext)

    manager = CredentialManager(auth_config)

    # Mock the private methods
    manager._validate_credential = mocker.AsyncMock()
    manager._is_credential_ready = mocker.Mock(return_value=False)
    manager._load_existing_credential = mocker.AsyncMock()
    manager._load_from_auth_response = mocker.AsyncMock(return_value=None)
    manager._exchange_credential = mocker.AsyncMock(
        return_value=(exchanged_credential, True)
    )
    manager._refresh_credential = mocker.AsyncMock(
        return_value=(exchanged_credential, False)
    )
    manager._save_credential = mocker.AsyncMock()
    manager._is_client_credentials_flow = mocker.Mock(return_value=True)

    result = await manager.get_auth_credential(tool_context)

    # Verify load and save were NOT called
    manager._load_existing_credential.assert_not_called()
    manager._save_credential.assert_not_called()

    # Verify exchange WAS called
    manager._exchange_credential.assert_called_once()
    called_arg = manager._exchange_credential.call_args[0][0]
    assert called_arg.auth_type == AuthCredentialTypes.SERVICE_ACCOUNT

    assert result == exchanged_credential

  @pytest.mark.asyncio
  async def test_get_auth_credential_serializes_same_credential_key(self):
    """Concurrent managers for the same user and key deduplicate via credential_service."""
    auth_scheme = OAuth2(
        flows=OAuthFlows(
            clientCredentials=OAuthFlowClientCredentials(
                tokenUrl="https://example.com/token",
                scopes={},
            )
        )
    )
    raw_credential = AuthCredential(
        auth_type=AuthCredentialTypes.OAUTH2,
        oauth2=OAuth2Auth(
            client_id="mock_client_id",
            client_secret="mock_client_secret",
        ),
    )
    processed_credential = AuthCredential(
        auth_type=AuthCredentialTypes.OAUTH2,
        oauth2=OAuth2Auth(
            client_id="mock_client_id",
            client_secret="mock_client_secret",
            access_token="exchanged_token",
        ),
    )
    auth_config = AuthConfig(
        auth_scheme=auth_scheme,
        raw_auth_credential=raw_credential,
        credential_key="shared-key",
    )
    managers = [
        CredentialManager(auth_config.model_copy(deep=True)),
        CredentialManager(auth_config.model_copy(deep=True)),
    ]
    session_service = InMemorySessionService()
    session = await session_service.create_session(
        app_name="test_app",
        user_id="user_a",
        session_id="session_a",
    )
    invocation_context = InvocationContext(
        session_service=session_service,
        invocation_id="invocation_a",
        session=session,
        credential_service=InMemoryCredentialService(),
    )
    context = CallbackContext(invocation_context)
    exchange_count = 0

    async def exchange_credential(credential):
      nonlocal exchange_count
      if credential.oauth2 and credential.oauth2.access_token:
        return credential, False
      exchange_count += 1
      await asyncio.sleep(0)
      return processed_credential.model_copy(deep=True), True

    for manager in managers:
      manager._exchange_credential = AsyncMock(side_effect=exchange_credential)

    results = await asyncio.gather(
        *(manager.get_auth_credential(context) for manager in managers)
    )

    assert results == [processed_credential, processed_credential]
    assert exchange_count == 1

  @pytest.mark.asyncio
  async def test_get_auth_credential_without_credential_service_reexchanges_serially(
      self,
  ):
    """Without a credential_service, waiters serialize but cannot reuse exchanged tokens."""
    auth_scheme = OAuth2(
        flows=OAuthFlows(
            clientCredentials=OAuthFlowClientCredentials(
                tokenUrl="https://example.com/token",
                scopes={},
            )
        )
    )
    raw_credential = AuthCredential(
        auth_type=AuthCredentialTypes.OAUTH2,
        oauth2=OAuth2Auth(
            client_id="mock_client_id",
            client_secret="mock_client_secret",
        ),
    )
    processed_credential = AuthCredential(
        auth_type=AuthCredentialTypes.OAUTH2,
        oauth2=OAuth2Auth(
            client_id="mock_client_id",
            client_secret="mock_client_secret",
            access_token="exchanged_token",
        ),
    )
    auth_config = AuthConfig(
        auth_scheme=auth_scheme,
        raw_auth_credential=raw_credential,
        credential_key="shared-key",
    )
    managers = [
        CredentialManager(auth_config.model_copy(deep=True)),
        CredentialManager(auth_config.model_copy(deep=True)),
    ]
    session_service = InMemorySessionService()
    session = await session_service.create_session(
        app_name="test_app",
        user_id="user_a",
        session_id="session_a",
    )
    invocation_context = InvocationContext(
        session_service=session_service,
        invocation_id="invocation_a",
        session=session,
        credential_service=None,
    )
    context = CallbackContext(invocation_context)
    exchange_count = 0
    active_count = 0
    max_active_count = 0

    async def exchange_credential(credential):
      nonlocal exchange_count, active_count, max_active_count
      if credential.oauth2 and credential.oauth2.access_token:
        return credential, False
      exchange_count += 1
      active_count += 1
      max_active_count = max(max_active_count, active_count)
      await asyncio.sleep(0)
      active_count -= 1
      return processed_credential.model_copy(deep=True), True

    for manager in managers:
      manager._exchange_credential = AsyncMock(side_effect=exchange_credential)

    results = await asyncio.gather(
        *(manager.get_auth_credential(context) for manager in managers)
    )

    assert results == [processed_credential, processed_credential]
    assert max_active_count == 1
    assert exchange_count == 2

  @pytest.mark.asyncio
  async def test_get_auth_credential_keeps_different_keys_concurrent(self):
    """Credential processing for different keys should not block."""
    auth_scheme = OAuth2(
        flows=OAuthFlows(
            clientCredentials=OAuthFlowClientCredentials(
                tokenUrl="https://example.com/token",
                scopes={},
            )
        )
    )
    raw_credential = AuthCredential(
        auth_type=AuthCredentialTypes.OAUTH2,
        oauth2=OAuth2Auth(
            client_id="mock_client_id",
            client_secret="mock_client_secret",
        ),
    )
    session_service = InMemorySessionService()
    session = await session_service.create_session(
        app_name="test_app",
        user_id="user_a",
        session_id="session_a",
    )
    invocation_context = InvocationContext(
        session_service=session_service,
        invocation_id="invocation_a",
        session=session,
        credential_service=InMemoryCredentialService(),
    )
    context = CallbackContext(invocation_context)
    both_started = asyncio.Event()
    active_count = 0
    max_active_count = 0

    async def exchange_credential(credential):
      nonlocal active_count, max_active_count
      active_count += 1
      max_active_count = max(max_active_count, active_count)
      if active_count == 2:
        both_started.set()
      await asyncio.wait_for(both_started.wait(), timeout=1)
      active_count -= 1
      return credential, True

    managers = []
    for credential_key in ("key-a", "key-b"):
      auth_config = AuthConfig(
          auth_scheme=auth_scheme,
          raw_auth_credential=raw_credential,
          credential_key=credential_key,
      )
      manager = CredentialManager(auth_config)
      manager._exchange_credential = AsyncMock(side_effect=exchange_credential)
      managers.append(manager)

    await asyncio.gather(
        *(manager.get_auth_credential(context) for manager in managers)
    )

    assert max_active_count == 2

  @pytest.mark.asyncio
  async def test_get_auth_credential_keeps_different_users_concurrent(self):
    """Credential processing for different users with the same key should not block."""
    auth_scheme = OAuth2(
        flows=OAuthFlows(
            clientCredentials=OAuthFlowClientCredentials(
                tokenUrl="https://example.com/token",
                scopes={},
            )
        )
    )
    raw_credential = AuthCredential(
        auth_type=AuthCredentialTypes.OAUTH2,
        oauth2=OAuth2Auth(
            client_id="mock_client_id",
            client_secret="mock_client_secret",
        ),
    )
    auth_config = AuthConfig(
        auth_scheme=auth_scheme,
        raw_auth_credential=raw_credential,
        credential_key="shared-key",
    )
    session_service = InMemorySessionService()
    credential_service = InMemoryCredentialService()
    both_started = asyncio.Event()
    active_count = 0
    max_active_count = 0

    calls = []
    for user_id in ("user_a", "user_b"):
      session = await session_service.create_session(
          app_name="test_app",
          user_id=user_id,
          session_id=f"session_{user_id}",
      )
      invocation_context = InvocationContext(
          session_service=session_service,
          invocation_id=f"invocation_{user_id}",
          session=session,
          credential_service=credential_service,
      )
      context = CallbackContext(invocation_context)
      manager = CredentialManager(auth_config.model_copy(deep=True))

      async def exchange_credential(credential, uid=user_id):
        nonlocal active_count, max_active_count
        active_count += 1
        max_active_count = max(max_active_count, active_count)
        if active_count == 2:
          both_started.set()
        await asyncio.wait_for(both_started.wait(), timeout=1)
        active_count -= 1
        exchanged = credential.model_copy(deep=True)
        exchanged.oauth2.access_token = f"token_{uid}"
        return exchanged, True

      manager._exchange_credential = AsyncMock(side_effect=exchange_credential)
      calls.append(manager.get_auth_credential(context))

    results = await asyncio.gather(*calls)

    assert max_active_count == 2
    assert [r.oauth2.access_token for r in results] == [
        "token_user_a",
        "token_user_b",
    ]

  @pytest.mark.asyncio
  @pytest.mark.parametrize(
      "auth_code, auth_response_uri",
      [
          ("a-code-the-server-already-consumed", None),
          (None, "https://example.com/callback?code=spent"),
      ],
  )
  async def test_get_auth_credential_discards_a_spent_authorization_code(
      self, mocker, auth_code, auth_response_uri
  ):
    """A code the exchange failed to redeem must not be kept or returned."""
    unexchanged = AuthCredential(
        auth_type=AuthCredentialTypes.OAUTH2,
        oauth2=OAuth2Auth(
            client_id="test_client_id",
            client_secret="test_client_secret",
            auth_code=auth_code,
            auth_response_uri=auth_response_uri,
        ),
    )
    auth_config = AuthConfig(auth_scheme=_authorization_code_scheme())
    manager = CredentialManager(auth_config)
    manager._validate_credential = mocker.AsyncMock()
    manager._is_credential_ready = mocker.Mock(return_value=False)
    manager._load_existing_credential = mocker.AsyncMock(return_value=None)
    manager._load_from_auth_response = mocker.AsyncMock(
        return_value=unexchanged
    )
    # The exchanger swallowed the token-endpoint error and returned its input.
    manager._exchange_credential = mocker.AsyncMock(
        return_value=(unexchanged, False)
    )
    manager._refresh_credential = mocker.AsyncMock(
        return_value=(unexchanged, False)
    )
    manager._save_credential = mocker.AsyncMock()

    result = await manager.get_auth_credential(
        mocker.Mock(spec=CallbackContext)
    )

    assert result is None
    manager._save_credential.assert_not_called()

  @pytest.mark.asyncio
  async def test_get_auth_credential_keeps_a_redeemed_authorization_code(
      self, mocker
  ):
    """The same path still saves and returns a credential that has a token."""
    redeemed = AuthCredential(
        auth_type=AuthCredentialTypes.OAUTH2,
        oauth2=OAuth2Auth(
            client_id="test_client_id",
            client_secret="test_client_secret",
            auth_code="a-code-the-server-already-consumed",
            access_token="an-access-token",
        ),
    )
    auth_config = AuthConfig(auth_scheme=_authorization_code_scheme())
    manager = CredentialManager(auth_config)
    manager._validate_credential = mocker.AsyncMock()
    manager._is_credential_ready = mocker.Mock(return_value=False)
    manager._load_existing_credential = mocker.AsyncMock(return_value=None)
    manager._load_from_auth_response = mocker.AsyncMock(return_value=redeemed)
    manager._exchange_credential = mocker.AsyncMock(
        return_value=(redeemed, True)
    )
    manager._refresh_credential = mocker.AsyncMock(
        return_value=(redeemed, False)
    )
    manager._save_credential = mocker.AsyncMock()

    result = await manager.get_auth_credential(
        mocker.Mock(spec=CallbackContext)
    )

    assert result == redeemed
    manager._save_credential.assert_called_once()

  @pytest.mark.asyncio
  async def test_get_auth_credential_returns_none_when_refresh_token_revoked(
      self, mocker
  ):
    """A revoked refresh token asks for re-authorization and is evicted."""
    stale = AuthCredential(
        auth_type=AuthCredentialTypes.OAUTH2,
        oauth2=OAuth2Auth(
            client_id="test_client_id",
            client_secret="test_client_secret",
            access_token="stale-access-token",
            refresh_token="revoked-refresh-token",
            expires_at=1,
        ),
    )
    manager = CredentialManager(
        AuthConfig(auth_scheme=_authorization_code_scheme())
    )
    manager._validate_credential = mocker.AsyncMock()
    manager._is_credential_ready = mocker.Mock(return_value=False)
    manager._load_existing_credential = mocker.AsyncMock(return_value=stale)
    manager._load_from_auth_response = mocker.AsyncMock(return_value=None)
    manager._exchange_credential = mocker.AsyncMock(return_value=(stale, False))
    manager._refresh_credential = mocker.AsyncMock(
        side_effect=base_credential_refresher._CredentialRevokedError(
            "invalid_grant"
        )
    )
    manager._save_credential = mocker.AsyncMock()
    context = mocker.Mock(spec=CallbackContext)

    result = await manager.get_auth_credential(context)

    assert result is None
    manager._save_credential.assert_called_once_with(context, None)

  @pytest.mark.asyncio
  async def test_get_auth_credential_evicts_revoked_from_credential_service(
      self, mocker
  ):
    """The in-memory service drops the revoked credential for the next turn."""
    auth_config = AuthConfig(auth_scheme=_authorization_code_scheme())
    stale = _oauth2_credential(
        access_token="stale-access-token",
        refresh_token="revoked-refresh-token",
        expires_at=1,
    )
    fresh = _oauth2_credential(
        access_token="fresh-access-token",
        refresh_token="fresh-refresh-token",
    )
    session_service = InMemorySessionService()
    session = await session_service.create_session(
        app_name="test_app", user_id="user_a", session_id="session_a"
    )
    credential_service = InMemoryCredentialService()
    context = CallbackContext(
        InvocationContext(
            session_service=session_service,
            invocation_id="invocation_a",
            session=session,
            credential_service=credential_service,
        )
    )
    seeded = auth_config.model_copy(deep=True)
    seeded.exchanged_auth_credential = stale
    await credential_service.save_credential(seeded, context)

    async def refresh(credential):
      if credential.oauth2.refresh_token == "revoked-refresh-token":
        raise base_credential_refresher._CredentialRevokedError("invalid_grant")
      return credential, False

    manager = CredentialManager(auth_config)
    manager._validate_credential = mocker.AsyncMock()
    manager._load_from_auth_response = mocker.AsyncMock(
        side_effect=[None, fresh]
    )
    manager._exchange_credential = mocker.AsyncMock(
        side_effect=lambda credential: (credential, False)
    )
    manager._refresh_credential = mocker.AsyncMock(side_effect=refresh)

    assert await manager.get_auth_credential(context) is None
    assert (
        await credential_service.load_credential(auth_config, context) is None
    )

    assert await manager.get_auth_credential(context) == fresh
    assert (
        await credential_service.load_credential(auth_config, context) == fresh
    )

  @pytest.mark.asyncio
  async def test_get_auth_credential_continues_when_eviction_fails(
      self, mocker
  ):
    """A credential service that rejects None does not fail the tool call."""
    manager = _revoke_test_manager(
        mocker,
        stored=_oauth2_credential(refresh_token="revoked", expires_at=1),
        auth_response=None,
    )
    manager._save_credential.side_effect = TypeError("None not supported")

    result = await manager.get_auth_credential(
        mocker.Mock(spec=CallbackContext)
    )

    assert result is None
    manager._save_credential.assert_awaited_once()

  @pytest.mark.asyncio
  async def test_get_auth_credential_prefers_new_auth_response_over_revoked(
      self, mocker
  ):
    """A stored revoked credential must not shadow a new authorization."""
    stale = AuthCredential(
        auth_type=AuthCredentialTypes.OAUTH2,
        oauth2=OAuth2Auth(
            client_id="test_client_id",
            client_secret="test_client_secret",
            access_token="stale-access-token",
            refresh_token="revoked-refresh-token",
            expires_at=1,
        ),
    )
    auth_response = AuthCredential(
        auth_type=AuthCredentialTypes.OAUTH2,
        oauth2=OAuth2Auth(
            client_id="test_client_id",
            client_secret="test_client_secret",
            auth_code="new-code",
        ),
    )
    fresh = AuthCredential(
        auth_type=AuthCredentialTypes.OAUTH2,
        oauth2=OAuth2Auth(
            client_id="test_client_id",
            client_secret="test_client_secret",
            access_token="fresh-access-token",
            refresh_token="fresh-refresh-token",
        ),
    )
    manager = CredentialManager(
        AuthConfig(auth_scheme=_authorization_code_scheme())
    )
    manager._validate_credential = mocker.AsyncMock()
    manager._is_credential_ready = mocker.Mock(return_value=False)
    manager._load_existing_credential = mocker.AsyncMock(return_value=stale)
    manager._load_from_auth_response = mocker.AsyncMock(
        return_value=auth_response
    )
    manager._exchange_credential = mocker.AsyncMock(
        side_effect=[(stale, False), (fresh, True)]
    )
    manager._refresh_credential = mocker.AsyncMock(
        side_effect=base_credential_refresher._CredentialRevokedError(
            "invalid_grant"
        )
    )
    manager._save_credential = mocker.AsyncMock()

    result = await manager.get_auth_credential(
        mocker.Mock(spec=CallbackContext)
    )

    assert result is fresh
    assert manager._save_credential.call_args_list[-1].args[1] is fresh

  @pytest.mark.asyncio
  async def test_get_auth_credential_returns_none_when_auth_response_revoked(
      self, mocker
  ):
    """A revoked credential from the auth response is not saved."""
    revoked = _oauth2_credential(refresh_token="revoked", expires_at=1)
    manager = _revoke_test_manager(mocker, stored=None, auth_response=revoked)

    result = await manager.get_auth_credential(
        mocker.Mock(spec=CallbackContext)
    )

    assert result is None
    manager._load_from_auth_response.assert_called_once()
    manager._save_credential.assert_not_called()

  @pytest.mark.asyncio
  async def test_get_auth_credential_rejects_unchanged_auth_response(
      self, mocker
  ):
    """An auth response equal to the revoked stored credential is rejected."""
    revoked = _oauth2_credential(refresh_token="revoked", expires_at=1)
    manager = _revoke_test_manager(
        mocker, stored=revoked, auth_response=revoked.model_copy(deep=True)
    )

    result = await manager.get_auth_credential(
        mocker.Mock(spec=CallbackContext)
    )

    assert result is None
    manager._refresh_credential.assert_called_once()
    manager._save_credential.assert_called_once()
    assert manager._save_credential.call_args.args[1] is None

  @pytest.mark.asyncio
  async def test_get_auth_credential_rejects_auth_response_with_same_token(
      self, mocker
  ):
    """An auth response carrying the revoked refresh token is rejected."""
    manager = _revoke_test_manager(
        mocker,
        stored=_oauth2_credential(
            access_token="refreshed", refresh_token="revoked", expires_at=1
        ),
        auth_response=_oauth2_credential(
            access_token="original", refresh_token="revoked", expires_at=1
        ),
    )

    result = await manager.get_auth_credential(
        mocker.Mock(spec=CallbackContext)
    )

    assert result is None
    manager._refresh_credential.assert_called_once()
    manager._save_credential.assert_called_once()
    assert manager._save_credential.call_args.args[1] is None

  @pytest.mark.asyncio
  async def test_get_auth_credential_returns_none_when_both_revoked(
      self, mocker
  ):
    """A distinct auth response that is revoked too yields None."""
    manager = _revoke_test_manager(
        mocker,
        stored=_oauth2_credential(refresh_token="revoked", expires_at=1),
        auth_response=_oauth2_credential(
            refresh_token="also-revoked", expires_at=1
        ),
    )
    manager._refresh_credential.side_effect = [
        base_credential_refresher._CredentialRevokedError("invalid_grant"),
        base_credential_refresher._CredentialRevokedError("invalid_grant"),
    ]

    result = await manager.get_auth_credential(
        mocker.Mock(spec=CallbackContext)
    )

    assert result is None
    assert manager._refresh_credential.call_count == 2
    manager._save_credential.assert_called_once()
    assert manager._save_credential.call_args.args[1] is None

  @pytest.mark.asyncio
  async def test_get_auth_credential_refreshes_auth_response_after_revoke(
      self, mocker
  ):
    """An unexchanged auth response is refreshed before it is returned."""
    auth_response = _oauth2_credential(refresh_token="new", expires_at=1)
    refreshed = _oauth2_credential(access_token="refreshed")
    manager = _revoke_test_manager(
        mocker,
        stored=_oauth2_credential(refresh_token="revoked", expires_at=1),
        auth_response=auth_response,
    )
    manager._refresh_credential.side_effect = [
        base_credential_refresher._CredentialRevokedError("invalid_grant"),
        (refreshed, True),
    ]

    result = await manager.get_auth_credential(
        mocker.Mock(spec=CallbackContext)
    )

    assert result is refreshed
    assert manager._refresh_credential.call_args.args[0] is auth_response
    assert manager._save_credential.call_args.args[1] is refreshed

  @pytest.mark.asyncio
  async def test_get_auth_credential_reexchanges_client_credentials(
      self, mocker
  ):
    """Client credentials flow exchanges the raw credential after a revoke."""
    raw = _oauth2_credential()
    fresh = _oauth2_credential(access_token="fresh")
    manager = _client_credentials_revoke_manager(mocker, raw=raw)
    manager._exchange_credential.side_effect = [
        (manager._load_existing_credential.return_value, False),
        (fresh, True),
    ]

    result = await manager.get_auth_credential(
        mocker.Mock(spec=CallbackContext)
    )

    assert result is fresh
    exchanged_input = manager._exchange_credential.call_args.args[0]
    assert exchanged_input == raw
    assert exchanged_input is not raw
    manager._save_credential.assert_called_once()
    assert manager._save_credential.call_args.args[1] is fresh

  @pytest.mark.asyncio
  async def test_get_auth_credential_failed_client_credentials_reexchange(
      self, mocker
  ):
    """A failed client credentials exchange after a revoke saves no token."""
    raw = _oauth2_credential()
    manager = _client_credentials_revoke_manager(mocker, raw=raw)

    result = await manager.get_auth_credential(
        mocker.Mock(spec=CallbackContext)
    )

    assert result is None
    assert manager._exchange_credential.call_count == 2
    assert manager._exchange_credential.call_args.args[0] == raw
    manager._save_credential.assert_called_once()
    assert manager._save_credential.call_args.args[1] is None

  @pytest.mark.asyncio
  async def test_refresh_credential_propagates_revoked_error(self, mocker):
    """_refresh_credential lets the refresher's revocation signal through."""
    credential = AuthCredential(
        auth_type=AuthCredentialTypes.OAUTH2,
        oauth2=OAuth2Auth(
            client_id="test_client_id",
            client_secret="test_client_secret",
            refresh_token="revoked-refresh-token",
            expires_at=1,
        ),
    )
    manager = CredentialManager(
        AuthConfig(auth_scheme=_authorization_code_scheme())
    )
    refresher = mocker.Mock()
    refresher.is_refresh_needed = mocker.AsyncMock(return_value=True)
    refresher.refresh = mocker.AsyncMock(
        side_effect=base_credential_refresher._CredentialRevokedError(
            "invalid_grant"
        )
    )
    mocker.patch.object(
        manager._refresher_registry, "get_refresher", return_value=refresher
    )

    with pytest.raises(base_credential_refresher._CredentialRevokedError):
      await manager._refresh_credential(credential)

  @pytest.mark.asyncio
  async def test_get_auth_credential_discards_a_spent_oidc_code(self, mocker):
    """OIDC shares the oauth2 payload and exchanger, so it spends codes too."""
    unexchanged = AuthCredential(
        auth_type=AuthCredentialTypes.OPEN_ID_CONNECT,
        oauth2=OAuth2Auth(
            client_id="test_client_id",
            client_secret="test_client_secret",
            auth_code="a-code-the-server-already-consumed",
        ),
    )
    auth_config = AuthConfig(
        auth_scheme=OpenIdConnectWithConfig(
            authorization_endpoint="https://example.com/auth",
            token_endpoint="https://example.com/token",
        )
    )
    manager = CredentialManager(auth_config)
    manager._validate_credential = mocker.AsyncMock()
    manager._is_credential_ready = mocker.Mock(return_value=False)
    manager._load_existing_credential = mocker.AsyncMock(return_value=None)
    manager._load_from_auth_response = mocker.AsyncMock(
        return_value=unexchanged
    )
    manager._exchange_credential = mocker.AsyncMock(
        return_value=(unexchanged, False)
    )
    manager._refresh_credential = mocker.AsyncMock(
        return_value=(unexchanged, False)
    )
    manager._save_credential = mocker.AsyncMock()

    result = await manager.get_auth_credential(
        mocker.Mock(spec=CallbackContext)
    )

    assert result is None
    manager._save_credential.assert_not_called()

  @pytest.mark.asyncio
  async def test_get_auth_credential_prefers_auth_response_over_spent_store(
      self, mocker
  ):
    """A stored dead code must not shadow a newly granted credential."""
    stored_spent = AuthCredential(
        auth_type=AuthCredentialTypes.OAUTH2,
        oauth2=OAuth2Auth(
            client_id="test_client_id",
            client_secret="test_client_secret",
            auth_code="a-code-the-server-already-consumed",
        ),
    )
    freshly_granted = AuthCredential(
        auth_type=AuthCredentialTypes.OAUTH2,
        oauth2=OAuth2Auth(
            client_id="test_client_id",
            client_secret="test_client_secret",
            auth_code="a-brand-new-code",
            access_token="an-access-token",
        ),
    )
    auth_config = AuthConfig(auth_scheme=_authorization_code_scheme())
    manager = CredentialManager(auth_config)
    manager._validate_credential = mocker.AsyncMock()
    manager._is_credential_ready = mocker.Mock(return_value=False)
    manager._load_existing_credential = mocker.AsyncMock(
        return_value=stored_spent
    )
    manager._load_from_auth_response = mocker.AsyncMock(
        return_value=freshly_granted
    )
    manager._exchange_credential = mocker.AsyncMock(
        return_value=(freshly_granted, True)
    )
    manager._refresh_credential = mocker.AsyncMock(
        return_value=(freshly_granted, False)
    )
    manager._save_credential = mocker.AsyncMock()

    result = await manager.get_auth_credential(
        mocker.Mock(spec=CallbackContext)
    )

    assert result == freshly_granted
    manager._load_from_auth_response.assert_awaited_once()

  @pytest.mark.asyncio
  async def test_get_auth_credential_discards_code_the_real_exchanger_rejected(
      self, mocker
  ):
    """The real exchanger runs here; only the token endpoint is stubbed out."""
    mock_oauth2_session = mocker.patch.object(
        oauth2_credential_util, "OAuth2Session", autospec=True
    )
    mock_client = mock_oauth2_session.return_value
    mock_client.fetch_token.side_effect = OAuth2Error(error="invalid_grant")
    unexchanged = AuthCredential(
        auth_type=AuthCredentialTypes.OAUTH2,
        oauth2=OAuth2Auth(
            client_id="test_client_id",
            client_secret="test_client_secret",
            auth_code="a-code-the-server-already-consumed",
        ),
    )
    auth_config = AuthConfig(auth_scheme=_authorization_code_scheme())
    manager = CredentialManager(auth_config)
    manager._validate_credential = mocker.AsyncMock()
    manager._is_credential_ready = mocker.Mock(return_value=False)
    manager._load_existing_credential = mocker.AsyncMock(return_value=None)
    manager._load_from_auth_response = mocker.AsyncMock(
        return_value=unexchanged
    )
    manager._save_credential = mocker.AsyncMock()

    result = await manager.get_auth_credential(
        mocker.Mock(spec=CallbackContext)
    )

    assert result is None
    mock_client.fetch_token.assert_called_once()
    manager._save_credential.assert_not_called()

  @pytest.mark.asyncio
  async def test_get_auth_credential_oauth_exchange_does_not_block_event_loop(
      self, mocker
  ):
    """Redeeming an OAuth code from session state keeps the event loop responsive."""
    auth_config = AuthConfig(
        auth_scheme=_authorization_code_scheme(),
        raw_auth_credential=AuthCredential(
            auth_type=AuthCredentialTypes.OAUTH2,
            oauth2=OAuth2Auth(
                client_id="test_client_id",
                client_secret="test_client_secret",
                redirect_uri="https://example.com/callback",
            ),
        ),
    )
    session_service = InMemorySessionService()
    session = await session_service.create_session(
        app_name="test_app", user_id="user_a"
    )
    invocation_context = InvocationContext(
        session_service=session_service,
        invocation_id="invocation_a",
        agent=Agent(
            name="root_agent",
            model=testing_utils.MockModel.create(responses=[]),
            tools=[],
        ),
        session=session,
        credential_service=None,
    )
    context = CallbackContext(invocation_context)

    requested = AuthHandler(auth_config).generate_auth_request()
    issued_oauth2 = requested.exchanged_auth_credential.oauth2
    response = requested.model_dump(by_alias=True)
    response["exchangedAuthCredential"]["oauth2"][
        "authResponseUri"
    ] = f"https://example.com/callback?code=auth-code&state={issued_oauth2.state}"
    await store_auth_response(
        requested=requested,
        response=response,
        state=session.state,
        interrupt_id="call_1",
    )

    exchange_entered = threading.Event()
    loop_progressed = threading.Event()
    loop_ran_during_exchange: list[bool] = []

    def slow_fetch_token(
        *_args: object, **_kwargs: object
    ) -> dict[str, object]:
      exchange_entered.set()
      loop_ran_during_exchange.append(loop_progressed.wait(timeout=5.0))
      return {
          "access_token": "exchanged-access-token",
          "token_type": "bearer",
          "expires_in": 3600,
      }

    mock_oauth2_session = mocker.patch.object(
        oauth2_credential_util, "OAuth2Session", autospec=True
    )
    mock_client = mock_oauth2_session.return_value
    mock_client.fetch_token.side_effect = slow_fetch_token

    credential_task = asyncio.create_task(
        CredentialManager(
            auth_config.model_copy(deep=True)
        ).get_auth_credential(context)
    )
    deadline = time.monotonic() + 2.0
    while not exchange_entered.is_set():
      assert time.monotonic() < deadline
      await asyncio.sleep(0.005)
    loop_progressed.set()

    result = await credential_task

    assert loop_ran_during_exchange == [True]
    assert result is not None
    assert result.oauth2 is not None
    assert result.oauth2.access_token == "exchanged-access-token"

    second_result = await CredentialManager(
        auth_config.model_copy(deep=True)
    ).get_auth_credential(context)
    assert second_result is not None
    assert second_result.oauth2.access_token == "exchanged-access-token"
    mock_client.fetch_token.assert_called_once()

  @pytest.mark.asyncio
  async def test_load_existing_credential_already_exchanged(self):
    """Test _load_existing_credential ignores shared config cache."""
    auth_config = Mock(spec=AuthConfig)
    mock_credential = Mock(spec=AuthCredential)
    auth_config.exchanged_auth_credential = mock_credential

    tool_context = Mock()

    manager = CredentialManager(auth_config)
    manager._load_from_credential_service = AsyncMock(return_value=None)

    result = await manager._load_existing_credential(tool_context)

    assert result is None

  @pytest.mark.asyncio
  async def test_load_existing_credential_with_credential_service(self):
    """Test _load_existing_credential with credential service."""
    auth_config = Mock(spec=AuthConfig)
    auth_config.exchanged_auth_credential = None

    mock_credential = Mock(spec=AuthCredential)

    tool_context = Mock()

    manager = CredentialManager(auth_config)
    manager._load_from_credential_service = AsyncMock(
        return_value=mock_credential
    )

    result = await manager._load_existing_credential(tool_context)

    manager._load_from_credential_service.assert_called_once_with(tool_context)
    assert result == mock_credential

  @pytest.mark.asyncio
  async def test_load_from_credential_service_with_service(self):
    """Test _load_from_credential_service from tool context when credential service is available."""
    auth_config = Mock(spec=AuthConfig)

    mock_credential = Mock(spec=AuthCredential)

    # Mock credential service
    credential_service = Mock()

    # Mock invocation context
    invocation_context = Mock()
    invocation_context.credential_service = credential_service

    tool_context = Mock()
    tool_context._invocation_context = invocation_context
    tool_context.load_credential = AsyncMock(return_value=mock_credential)

    manager = CredentialManager(auth_config)
    result = await manager._load_from_credential_service(tool_context)

    tool_context.load_credential.assert_called_once_with(auth_config)
    assert result == mock_credential

  @pytest.mark.asyncio
  async def test_load_from_credential_service_no_service(self):
    """Test _load_from_credential_service when no credential service is available."""
    auth_config = Mock(spec=AuthConfig)

    # Mock invocation context with no credential service
    invocation_context = Mock()
    invocation_context.credential_service = None

    tool_context = Mock()
    tool_context._invocation_context = invocation_context

    manager = CredentialManager(auth_config)
    result = await manager._load_from_credential_service(tool_context)

    assert result is None

  @pytest.mark.asyncio
  async def test_load_from_auth_response_scopes_lock_to_session(self):
    """The auth response exchange is locked per (app, user, session)."""
    auth_config = Mock(spec=AuthConfig)
    mock_credential = Mock(spec=AuthCredential)
    tool_context = Mock()
    tool_context.session.app_name = "test_app"
    tool_context.session.user_id = "user_a"
    tool_context.session.id = "session_a"

    manager = CredentialManager(auth_config)
    with patch.object(
        AuthHandler,
        "_get_auth_response_async",
        AsyncMock(return_value=mock_credential),
    ) as mock_get_auth_response:
      result = await manager._load_from_auth_response(tool_context)

    mock_get_auth_response.assert_awaited_once_with(
        tool_context.state, lock_scope=("test_app", "user_a", "session_a")
    )
    assert result == mock_credential

  @pytest.mark.asyncio
  async def test_save_credential_with_service(self):
    """Test _save_credential with credential service."""
    auth_scheme = OAuth2(
        flows=OAuthFlows(
            authorizationCode=OAuthFlowAuthorizationCode(
                authorizationUrl="https://example.com/oauth2/authorize",
                tokenUrl="https://example.com/oauth2/token",
                scopes={"read": "Read access"},
            )
        )
    )
    auth_config = AuthConfig(
        auth_scheme=auth_scheme,
        raw_auth_credential=AuthCredential(
            auth_type=AuthCredentialTypes.OAUTH2,
            oauth2=OAuth2Auth(
                client_id="mock_client_id",
                client_secret="mock_client_secret",
            ),
        ),
        credential_key="test_key",
    )
    mock_credential = AuthCredential(
        auth_type=AuthCredentialTypes.OAUTH2,
        oauth2=OAuth2Auth(access_token="mock_access_token"),
    )

    # Mock credential service
    credential_service = AsyncMock()

    # Mock invocation context
    invocation_context = Mock()
    invocation_context.credential_service = credential_service

    tool_context = Mock()
    tool_context._invocation_context = invocation_context
    tool_context.save_credential = AsyncMock()

    manager = CredentialManager(auth_config)
    await manager._save_credential(tool_context, mock_credential)

    tool_context.save_credential.assert_called_once()
    saved_auth_config = tool_context.save_credential.call_args.args[0]
    assert saved_auth_config.credential_key == "test_key"
    assert saved_auth_config.exchanged_auth_credential == mock_credential
    assert auth_config.exchanged_auth_credential is None

  @pytest.mark.asyncio
  async def test_save_credential_no_service(self):
    """Test _save_credential when no credential service is available."""
    auth_scheme = OAuth2(
        flows=OAuthFlows(
            authorizationCode=OAuthFlowAuthorizationCode(
                authorizationUrl="https://example.com/oauth2/authorize",
                tokenUrl="https://example.com/oauth2/token",
                scopes={"read": "Read access"},
            )
        )
    )
    auth_config = AuthConfig(
        auth_scheme=auth_scheme,
        raw_auth_credential=AuthCredential(
            auth_type=AuthCredentialTypes.OAUTH2,
            oauth2=OAuth2Auth(
                client_id="mock_client_id",
                client_secret="mock_client_secret",
            ),
        ),
        credential_key="test_key",
    )
    mock_credential = AuthCredential(
        auth_type=AuthCredentialTypes.OAUTH2,
        oauth2=OAuth2Auth(access_token="mock_access_token"),
    )

    # Mock invocation context with no credential service
    invocation_context = Mock()
    invocation_context.credential_service = None

    tool_context = Mock()
    tool_context._invocation_context = invocation_context

    manager = CredentialManager(auth_config)
    await manager._save_credential(tool_context, mock_credential)

    assert auth_config.exchanged_auth_credential is None

  @pytest.mark.asyncio
  async def test_request_credential_does_not_leak_across_users(self):
    """Test that user-specific tokens are not cached on shared tool configs."""
    auth_scheme = OAuth2(
        flows=OAuthFlows(
            authorizationCode=OAuthFlowAuthorizationCode(
                authorizationUrl="https://example.com/oauth2/authorize",
                tokenUrl="https://example.com/oauth2/token",
                scopes={"read": "Read access"},
            )
        )
    )
    auth_config = AuthConfig(
        auth_scheme=auth_scheme,
        raw_auth_credential=AuthCredential(
            auth_type=AuthCredentialTypes.OAUTH2,
            oauth2=OAuth2Auth(
                client_id="mock_client_id",
                client_secret="mock_client_secret",
            ),
        ),
        credential_key="shared_key",
    )
    manager = CredentialManager(auth_config)
    agent = Agent(
        name="root_agent",
        model=testing_utils.MockModel.create(responses=[]),
        tools=[],
    )

    session_service = InMemorySessionService()
    session_a = await session_service.create_session(
        app_name="test_app",
        user_id="user_a",
        session_id="session_a",
    )
    session_b = await session_service.create_session(
        app_name="test_app",
        user_id="user_b",
        session_id="session_b",
    )

    invocation_context_a = InvocationContext(
        session_service=session_service,
        invocation_id="invocation_a",
        agent=agent,
        session=session_a,
        credential_service=None,
    )
    invocation_context_b = InvocationContext(
        session_service=session_service,
        invocation_id="invocation_b",
        agent=agent,
        session=session_b,
        credential_service=None,
    )

    tool_context_a = ToolContext(
        invocation_context_a, function_call_id="call_a"
    )
    tool_context_b = ToolContext(
        invocation_context_b, function_call_id="call_b"
    )

    tool_context_a.state["temp:" + auth_config.credential_key] = AuthCredential(
        auth_type=AuthCredentialTypes.OAUTH2,
        oauth2=OAuth2Auth(
            auth_uri="https://example.com/oauth2/authorize?x=y",
            state="state_a",
            access_token="token_a",
            expires_at=9_999_999_999,
        ),
    )
    await manager.get_auth_credential(tool_context_a)
    await manager.request_credential(tool_context_b)

    requested = tool_context_b.actions.requested_auth_configs["call_b"]
    assert requested.exchanged_auth_credential.oauth2.access_token is None

  @pytest.mark.asyncio
  async def test_refresh_credential_oauth2(self):
    """Test _refresh_credential with OAuth2 credential."""
    mock_oauth2_auth = Mock(spec=OAuth2Auth)

    mock_credential = Mock(spec=AuthCredential)
    mock_credential.auth_type = AuthCredentialTypes.OAUTH2

    auth_config = Mock(spec=AuthConfig)
    auth_config.auth_scheme = Mock()

    # Mock refresher
    mock_refresher = Mock()
    mock_refresher.is_refresh_needed = AsyncMock(return_value=True)
    mock_refresher.refresh = AsyncMock(return_value=mock_credential)

    auth_config.raw_auth_credential = mock_credential

    manager = CredentialManager(auth_config)

    # Mock the refresher registry to return our mock refresher
    with patch.object(
        manager._refresher_registry,
        "get_refresher",
        return_value=mock_refresher,
    ):
      result, was_refreshed = await manager._refresh_credential(mock_credential)

    mock_refresher.is_refresh_needed.assert_called_once_with(
        mock_credential, auth_config.auth_scheme
    )
    mock_refresher.refresh.assert_called_once_with(
        mock_credential, auth_config.auth_scheme
    )
    assert result == mock_credential
    assert was_refreshed is True

  @pytest.mark.asyncio
  async def test_refresh_credential_no_refresher(self):
    """Test _refresh_credential with credential that has no refresher."""
    mock_credential = Mock(spec=AuthCredential)
    mock_credential.auth_type = AuthCredentialTypes.API_KEY

    auth_config = Mock(spec=AuthConfig)

    manager = CredentialManager(auth_config)

    # Mock the refresher registry to return None (no refresher available)
    with patch.object(
        manager._refresher_registry,
        "get_refresher",
        return_value=None,
    ):
      result, was_refreshed = await manager._refresh_credential(mock_credential)

    assert result == mock_credential
    assert was_refreshed is False

  @pytest.mark.asyncio
  @pytest.mark.parametrize(
      "auth_scheme, auth_type",
      [
          (
              OAuth2(
                  flows=OAuthFlows(
                      clientCredentials=OAuthFlowClientCredentials(
                          tokenUrl="https://example.com/token",
                          scopes={},
                      )
                  )
              ),
              AuthCredentialTypes.OAUTH2,
          ),
          (
              OpenIdConnectWithConfig(
                  authorization_endpoint="https://example.com/auth",
                  token_endpoint="https://example.com/token",
                  grant_types_supported=["client_credentials"],
              ),
              AuthCredentialTypes.OPEN_ID_CONNECT,
          ),
      ],
      ids=["oauth2", "oidc"],
  )
  async def test_get_auth_credential_refetches_expired_client_credentials_token(
      self, auth_scheme, auth_type
  ):
    """Client credentials tokens have no refresh token, so fetch a new one."""
    raw_credential = AuthCredential(
        auth_type=auth_type,
        oauth2=OAuth2Auth(
            client_id="mock_client_id",
            client_secret="mock_client_secret",
        ),
    )
    stored_credential = raw_credential.model_copy(deep=True)
    stored_credential.oauth2.access_token = "expired_token"
    stored_credential.oauth2.expires_at = int(time.time()) - 60
    manager = CredentialManager(
        AuthConfig(auth_scheme=auth_scheme, raw_auth_credential=raw_credential)
    )
    manager._load_existing_credential = AsyncMock(
        return_value=stored_credential
    )
    manager._save_credential = AsyncMock()
    context = Mock()

    with patch.object(
        oauth2_credential_util, "OAuth2Session", autospec=True
    ) as mock_oauth2_session:
      mock_client = mock_oauth2_session.return_value
      mock_client.fetch_token.return_value = {
          "access_token": "new_token",
          "expires_at": int(time.time()) + 3600,
      }
      # There is no refresh token to send.
      mock_client.refresh_token.side_effect = AssertionError(
          "refresh_token() called without a refresh token"
      )
      result = await manager.get_auth_credential(context)

    assert result.oauth2.access_token == "new_token"
    mock_client.fetch_token.assert_called_once()
    manager._save_credential.assert_awaited_once_with(context, result)
    # The shared tool config is not mutated.
    assert raw_credential.oauth2.access_token is None

  @pytest.mark.asyncio
  async def test_get_auth_credential_refreshes_token_that_has_refresh_token(
      self,
  ):
    """A client credentials token that has a refresh token is refreshed."""
    auth_scheme = OAuth2(
        flows=OAuthFlows(
            clientCredentials=OAuthFlowClientCredentials(
                tokenUrl="https://example.com/token",
                scopes={},
            )
        )
    )
    raw_credential = AuthCredential(
        auth_type=AuthCredentialTypes.OAUTH2,
        oauth2=OAuth2Auth(
            client_id="mock_client_id",
            client_secret="mock_client_secret",
        ),
    )
    stored_credential = raw_credential.model_copy(deep=True)
    stored_credential.oauth2.access_token = "expired_token"
    stored_credential.oauth2.refresh_token = "refresh_token"
    stored_credential.oauth2.expires_at = int(time.time()) - 60
    manager = CredentialManager(
        AuthConfig(auth_scheme=auth_scheme, raw_auth_credential=raw_credential)
    )
    manager._load_existing_credential = AsyncMock(
        return_value=stored_credential
    )
    manager._save_credential = AsyncMock()
    context = Mock()

    with patch.object(
        oauth2_credential_util, "OAuth2Session", autospec=True
    ) as mock_oauth2_session:
      mock_client = mock_oauth2_session.return_value
      mock_client.refresh_token.return_value = {
          "access_token": "refreshed_token",
          "refresh_token": "refresh_token",
          "expires_at": int(time.time()) + 3600,
      }
      result = await manager.get_auth_credential(context)

    assert result.oauth2.access_token == "refreshed_token"
    mock_client.refresh_token.assert_called_once()
    assert (
        mock_client.refresh_token.call_args.kwargs["refresh_token"]
        == "refresh_token"
    )
    mock_client.fetch_token.assert_not_called()

  @pytest.mark.asyncio
  async def test_get_auth_credential_keeps_stored_token_when_refetch_fails(
      self,
  ):
    """A failed client credentials refetch returns the stored token unsaved."""
    auth_scheme = OAuth2(
        flows=OAuthFlows(
            clientCredentials=OAuthFlowClientCredentials(
                tokenUrl="https://example.com/token",
                scopes={},
            )
        )
    )
    raw_credential = AuthCredential(
        auth_type=AuthCredentialTypes.OAUTH2,
        oauth2=OAuth2Auth(
            client_id="mock_client_id",
            client_secret="mock_client_secret",
        ),
    )
    stored_credential = raw_credential.model_copy(deep=True)
    stored_credential.oauth2.access_token = "expired_token"
    stored_credential.oauth2.expires_at = int(time.time()) - 60
    manager = CredentialManager(
        AuthConfig(auth_scheme=auth_scheme, raw_auth_credential=raw_credential)
    )
    manager._load_existing_credential = AsyncMock(
        return_value=stored_credential
    )
    manager._save_credential = AsyncMock()
    context = Mock()

    with patch.object(
        oauth2_credential_util, "OAuth2Session", autospec=True
    ) as mock_oauth2_session:
      mock_client = mock_oauth2_session.return_value
      mock_client.fetch_token.side_effect = OAuth2Error(error="invalid_client")
      mock_client.refresh_token.side_effect = AssertionError(
          "refresh_token() called without a refresh token"
      )
      result = await manager.get_auth_credential(context)

    assert result is stored_credential
    assert result.oauth2.access_token == "expired_token"
    mock_client.fetch_token.assert_called_once()
    manager._save_credential.assert_not_awaited()
    assert raw_credential.oauth2.access_token is None

  @pytest.mark.asyncio
  async def test_is_credential_ready_api_key(self):
    """Test _is_credential_ready with API key credential."""
    mock_raw_credential = Mock(spec=AuthCredential)
    mock_raw_credential.auth_type = AuthCredentialTypes.API_KEY

    auth_config = Mock(spec=AuthConfig)
    auth_config.raw_auth_credential = mock_raw_credential

    manager = CredentialManager(auth_config)
    result = manager._is_credential_ready()

    assert result is True

  @pytest.mark.asyncio
  async def test_is_credential_ready_oauth2(self):
    """Test _is_credential_ready with OAuth2 credential (needs processing)."""
    mock_raw_credential = Mock(spec=AuthCredential)
    mock_raw_credential.auth_type = AuthCredentialTypes.OAUTH2

    auth_config = Mock(spec=AuthConfig)
    auth_config.raw_auth_credential = mock_raw_credential

    manager = CredentialManager(auth_config)
    result = manager._is_credential_ready()

    assert result is False

  @pytest.mark.asyncio
  async def test_validate_credential_no_raw_credential_oauth2(self):
    """Test _validate_credential with no raw credential for OAuth2."""
    auth_scheme = Mock()
    auth_scheme.type_ = AuthSchemeType.oauth2

    auth_config = Mock(spec=AuthConfig)
    auth_config.raw_auth_credential = None
    auth_config.auth_scheme = auth_scheme

    manager = CredentialManager(auth_config)

    with pytest.raises(ValueError, match="raw_auth_credential is required"):
      await manager._validate_credential()

  @pytest.mark.asyncio
  async def test_validate_credential_no_raw_credential_openid(self):
    """Test _validate_credential with no raw credential for OpenID Connect."""
    auth_scheme = Mock()
    auth_scheme.type_ = AuthSchemeType.openIdConnect

    auth_config = Mock(spec=AuthConfig)
    auth_config.raw_auth_credential = None
    auth_config.auth_scheme = auth_scheme

    manager = CredentialManager(auth_config)

    with pytest.raises(ValueError, match="raw_auth_credential is required"):
      await manager._validate_credential()

  @pytest.mark.asyncio
  async def test_validate_credential_no_raw_credential_other_scheme(self):
    """Test _validate_credential with no raw credential for other schemes."""
    auth_scheme = Mock()
    auth_scheme.type_ = AuthSchemeType.apiKey

    auth_config = Mock(spec=AuthConfig)
    auth_config.raw_auth_credential = None
    auth_config.auth_scheme = auth_scheme

    manager = CredentialManager(auth_config)

    # Should not raise an error for non-OAuth schemes
    await manager._validate_credential()

  @pytest.mark.asyncio
  async def test_validate_credential_oauth2_missing_oauth2_field(self):
    """Test _validate_credential with OAuth2 credential missing oauth2 field."""
    mock_raw_credential = Mock(spec=AuthCredential)
    mock_raw_credential.auth_type = AuthCredentialTypes.OAUTH2
    mock_raw_credential.oauth2 = None

    auth_config = Mock(spec=AuthConfig)
    auth_config.raw_auth_credential = mock_raw_credential
    auth_config.auth_scheme = Mock()

    manager = CredentialManager(auth_config)

    with pytest.raises(ValueError, match="oauth2 required for credential type"):
      await manager._validate_credential()

  @pytest.mark.asyncio
  async def test_validate_credential_oauth2_missing_scheme_info(
      self, extended_oauth2_scheme
  ):
    """Test _validate_credential with OAuth2 missing scheme info."""
    mock_raw_credential = Mock(spec=AuthCredential)
    mock_raw_credential.auth_type = AuthCredentialTypes.OAUTH2
    mock_raw_credential.oauth2 = Mock(spec=OAuth2Auth)

    auth_config = Mock(spec=AuthConfig)
    auth_config.raw_auth_credential = mock_raw_credential
    auth_config.auth_scheme = extended_oauth2_scheme

    manager = CredentialManager(auth_config)

    with patch.object(
        manager,
        "_populate_auth_scheme",
        return_value=False,
    ) and pytest.raises(ValueError, match="OAuth scheme info is missing"):
      await manager._validate_credential()

  @pytest.mark.asyncio
  async def test_exchange_credentials_service_account(
      self, service_account_credential, oauth2_auth_scheme
  ):
    """Test _exchange_credential with service account credential."""
    auth_config = Mock(spec=AuthConfig)
    auth_config.auth_scheme = oauth2_auth_scheme

    exchanged_credential = Mock(spec=AuthCredential)

    manager = CredentialManager(auth_config)

    with patch.object(
        ServiceAccountCredentialExchanger,
        "exchange_credential",
        return_value=exchanged_credential,
        autospec=True,
    ) as mock_exchange_credential:
      result, was_exchanged = await manager._exchange_credential(
          service_account_credential
      )

      mock_exchange_credential.assert_called_once_with(
          ANY, oauth2_auth_scheme, service_account_credential
      )
      assert result == exchanged_credential
      assert was_exchanged is True

  @pytest.mark.asyncio
  async def test_exchange_credentials_service_account_keeps_loop_running(
      self, service_account_credential, oauth2_auth_scheme
  ):
    """The blocking service account exchange runs off the event loop."""
    auth_config = Mock(spec=AuthConfig)
    auth_config.auth_scheme = oauth2_auth_scheme
    manager = CredentialManager(auth_config)
    loop_ran = threading.Event()
    loop_ran_during_exchange = []
    exchanged_credential = Mock(spec=AuthCredential)

    def exchange_credential(*_):
      loop_ran_during_exchange.append(loop_ran.wait(timeout=5))
      return exchanged_credential

    asyncio.get_running_loop().call_soon(loop_ran.set)
    with patch.object(
        ServiceAccountCredentialExchanger,
        "exchange_credential",
        side_effect=exchange_credential,
        autospec=True,
    ):
      result, was_exchanged = await manager._exchange_credential(
          service_account_credential
      )

    assert loop_ran_during_exchange == [True]
    assert result == exchanged_credential
    assert was_exchanged

  @pytest.mark.asyncio
  async def test_exchange_credentials_service_account_registered_exchanger_wins(
      self, service_account_credential, oauth2_auth_scheme
  ):
    """A registered service account exchanger overrides the fallback."""
    auth_config = Mock(spec=AuthConfig)
    auth_config.auth_scheme = oauth2_auth_scheme
    exchanged_credential = Mock(spec=AuthCredential)
    custom_exchanger = AsyncMock(spec=BaseCredentialExchanger)
    custom_exchanger.exchange.return_value = ExchangeResult(
        credential=exchanged_credential,
        was_exchanged=True,
    )

    manager = CredentialManager(auth_config)
    manager.register_credential_exchanger(
        AuthCredentialTypes.SERVICE_ACCOUNT, custom_exchanger
    )

    with patch.object(
        ServiceAccountCredentialExchanger,
        "exchange_credential",
        autospec=True,
    ) as mock_fallback:
      result, was_exchanged = await manager._exchange_credential(
          service_account_credential
      )

    custom_exchanger.exchange.assert_awaited_once_with(
        service_account_credential, oauth2_auth_scheme
    )
    mock_fallback.assert_not_called()
    assert result == exchanged_credential
    assert was_exchanged

  @pytest.mark.asyncio
  async def test_exchange_credential_no_exchanger(self):
    """Test _exchange_credential with credential that has no exchanger."""
    mock_credential = Mock(spec=AuthCredential)
    mock_credential.auth_type = AuthCredentialTypes.API_KEY

    auth_config = Mock(spec=AuthConfig)

    manager = CredentialManager(auth_config)

    # Mock the exchanger registry to return None (no exchanger available)
    with patch.object(
        manager._exchanger_registry,
        "get_exchanger",
        return_value=None,
    ):
      result, was_exchanged = await manager._exchange_credential(
          mock_credential
      )

    assert result == mock_credential
    assert was_exchanged is False

  @pytest.fixture
  def auth_server_metadata(self):
    """Create AuthorizationServerMetadata object."""
    return AuthorizationServerMetadata(
        issuer="https://auth.example.com",
        authorization_endpoint="https://auth.example.com/authorize",
        token_endpoint="https://auth.example.com/token",
        scopes_supported=["read", "write"],
    )

  @pytest.fixture
  def extended_oauth2_scheme(self):
    """Create ExtendedOAuth2 object with empty endpoints."""
    return ExtendedOAuth2(
        issuer_url="https://auth.example.com",
        flows=OAuthFlows(
            authorizationCode=OAuthFlowAuthorizationCode(
                authorizationUrl="",
                tokenUrl="",
            )
        ),
    )

  @pytest.fixture
  def implicit_oauth2_scheme(self):
    """Create OAuth2 object with implicit flow."""
    return OAuth2(
        flows=OAuthFlows(
            implicit=OAuthFlowImplicit(
                authorizationUrl="https://auth.example.com/authorize"
            )
        )
    )

  @pytest.mark.asyncio
  async def test_populate_auth_scheme_success(
      self, auth_server_metadata, extended_oauth2_scheme
  ):
    """Test _populate_auth_scheme successfully populates missing info."""
    auth_config = Mock(spec=AuthConfig)
    auth_config.auth_scheme = extended_oauth2_scheme

    manager = CredentialManager(auth_config)
    with patch.object(
        manager._discovery_manager,
        "discover_auth_server_metadata",
        return_value=auth_server_metadata,
    ):
      assert await manager._populate_auth_scheme()

    assert (
        manager._auth_config.auth_scheme.flows.authorizationCode.authorizationUrl
        == "https://auth.example.com/authorize"
    )
    assert (
        manager._auth_config.auth_scheme.flows.authorizationCode.tokenUrl
        == "https://auth.example.com/token"
    )

  @pytest.mark.asyncio
  async def test_populate_auth_scheme_fail(self, extended_oauth2_scheme):
    """Test _populate_auth_scheme when auto-discovery fails."""
    auth_config = Mock(spec=AuthConfig)
    auth_config.auth_scheme = extended_oauth2_scheme

    manager = CredentialManager(auth_config)
    with patch.object(
        manager._discovery_manager,
        "discover_auth_server_metadata",
        return_value=None,
    ):
      assert not await manager._populate_auth_scheme()

    assert (
        not manager._auth_config.auth_scheme.flows.authorizationCode.authorizationUrl
    )
    assert not manager._auth_config.auth_scheme.flows.authorizationCode.tokenUrl

  @pytest.mark.asyncio
  async def test_populate_auth_scheme_noop(self, implicit_oauth2_scheme):
    """Test _populate_auth_scheme when auth scheme info not missing."""
    auth_config = Mock(spec=AuthConfig)
    auth_config.auth_scheme = implicit_oauth2_scheme

    manager = CredentialManager(auth_config)
    assert not await manager._populate_auth_scheme()  # no-op

    assert manager._auth_config.auth_scheme == implicit_oauth2_scheme

  @pytest.mark.asyncio
  async def test_populate_auth_scheme_from_resource_metadata(
      self, auth_server_metadata
  ):
    """RFC 9728 discovery populates scopes and chains to auth server URLs."""
    scheme = ExtendedOAuth2(
        resource_url="https://mcp.example.com",
        flows=OAuthFlows(
            authorizationCode=OAuthFlowAuthorizationCode(
                authorizationUrl="",
                tokenUrl="",
            )
        ),
    )
    resource_metadata = ProtectedResourceMetadata(
        resource="https://mcp.example.com",
        authorization_servers=["https://auth.example.com"],
        scopes_supported=["mcp:read", "mcp:write"],
    )
    auth_config = Mock(spec=AuthConfig)
    auth_config.auth_scheme = scheme

    manager = CredentialManager(auth_config)
    with (
        patch.object(
            manager._discovery_manager,
            "discover_resource_metadata",
            return_value=resource_metadata,
        ) as mock_resource_discover,
        patch.object(
            manager._discovery_manager,
            "discover_auth_server_metadata",
            return_value=auth_server_metadata,
        ) as mock_auth_discover,
    ):
      assert await manager._populate_auth_scheme()

    mock_resource_discover.assert_awaited_once_with("https://mcp.example.com")
    mock_auth_discover.assert_awaited_once_with("https://auth.example.com")
    flow = manager._auth_config.auth_scheme.flows.authorizationCode
    assert flow.authorizationUrl == "https://auth.example.com/authorize"
    assert flow.tokenUrl == "https://auth.example.com/token"
    assert flow.scopes == {"mcp:read": "", "mcp:write": ""}

  @pytest.mark.asyncio
  async def test_validate_credential_populates_scopes_when_urls_already_set(
      self,
  ):
    """Resource metadata scopes are still populated when URLs are present."""
    scheme = ExtendedOAuth2(
        resource_url="https://mcp.example.com",
        flows=OAuthFlows(
            authorizationCode=OAuthFlowAuthorizationCode(
                authorizationUrl="https://auth.example.com/authorize",
                tokenUrl="https://auth.example.com/token",
            )
        ),
    )
    resource_metadata = ProtectedResourceMetadata(
        resource="https://mcp.example.com",
        authorization_servers=["https://auth.example.com"],
        scopes_supported=["mcp:tools"],
    )
    mock_raw_credential = Mock(spec=AuthCredential)
    mock_raw_credential.auth_type = AuthCredentialTypes.OAUTH2
    mock_raw_credential.oauth2 = Mock(spec=OAuth2Auth)

    auth_config = Mock(spec=AuthConfig)
    auth_config.raw_auth_credential = mock_raw_credential
    auth_config.auth_scheme = scheme

    manager = CredentialManager(auth_config)
    with (
        patch.object(
            manager._discovery_manager,
            "discover_resource_metadata",
            return_value=resource_metadata,
        ) as mock_resource_discover,
        patch.object(
            manager._discovery_manager,
            "discover_auth_server_metadata",
        ) as mock_auth_discover,
    ):
      await manager._validate_credential()

    mock_resource_discover.assert_awaited_once_with("https://mcp.example.com")
    mock_auth_discover.assert_not_awaited()
    assert scheme.flows.authorizationCode.scopes == {"mcp:tools": ""}

  @pytest.mark.asyncio
  async def test_populate_auth_scheme_preserves_existing_scopes(self):
    """Explicit flow scopes are preserved during resource discovery."""
    scheme = ExtendedOAuth2(
        resource_url="https://mcp.example.com",
        flows=OAuthFlows(
            authorizationCode=OAuthFlowAuthorizationCode(
                authorizationUrl="https://auth.example.com/authorize",
                tokenUrl="https://auth.example.com/token",
                scopes={"custom": "Custom scope"},
            )
        ),
    )
    resource_metadata = ProtectedResourceMetadata(
        resource="https://mcp.example.com",
        scopes_supported=["mcp:read"],
    )
    auth_config = Mock(spec=AuthConfig)
    auth_config.auth_scheme = scheme

    manager = CredentialManager(auth_config)
    with patch.object(
        manager._discovery_manager,
        "discover_resource_metadata",
        return_value=resource_metadata,
    ):
      assert await manager._populate_auth_scheme()

    assert scheme.flows.authorizationCode.scopes == {"custom": "Custom scope"}

  @pytest.mark.asyncio
  async def test_populate_auth_scheme_issuer_only_does_not_copy_as_scopes(
      self, auth_server_metadata, extended_oauth2_scheme
  ):
    """RFC 8414 issuer-only discovery does not copy scopes_supported."""
    auth_config = Mock(spec=AuthConfig)
    auth_config.auth_scheme = extended_oauth2_scheme

    manager = CredentialManager(auth_config)
    with patch.object(
        manager._discovery_manager,
        "discover_auth_server_metadata",
        return_value=auth_server_metadata,
    ):
      assert await manager._populate_auth_scheme()

    assert manager._auth_config.auth_scheme.flows.authorizationCode.scopes == {}

  def test_is_client_credentials_flow_oauth2_with_client_credentials(self):
    """Test _is_client_credentials_flow returns True for OAuth2 with client credentials."""
    from fastapi.openapi.models import OAuth2
    from fastapi.openapi.models import OAuthFlowClientCredentials
    from fastapi.openapi.models import OAuthFlows

    # Create OAuth2 scheme with client credentials flow
    auth_scheme = OAuth2(
        flows=OAuthFlows(
            clientCredentials=OAuthFlowClientCredentials(
                tokenUrl="https://example.com/token"
            )
        )
    )

    auth_config = Mock(spec=AuthConfig)
    auth_config.auth_scheme = auth_scheme
    auth_config.raw_auth_credential = None
    auth_config.exchanged_auth_credential = None

    manager = CredentialManager(auth_config)

    assert manager._is_client_credentials_flow() is True

  def test_is_client_credentials_flow_oauth2_without_client_credentials(self):
    """Test _is_client_credentials_flow returns False for OAuth2 without client credentials."""
    from fastapi.openapi.models import OAuth2
    from fastapi.openapi.models import OAuthFlowAuthorizationCode
    from fastapi.openapi.models import OAuthFlows

    # Create OAuth2 scheme with authorization code flow only
    auth_scheme = OAuth2(
        flows=OAuthFlows(
            authorizationCode=OAuthFlowAuthorizationCode(
                authorizationUrl="https://example.com/auth",
                tokenUrl="https://example.com/token",
            )
        )
    )

    auth_config = Mock(spec=AuthConfig)
    auth_config.auth_scheme = auth_scheme
    auth_config.raw_auth_credential = None
    auth_config.exchanged_auth_credential = None

    manager = CredentialManager(auth_config)

    assert manager._is_client_credentials_flow() is False

  def test_is_client_credentials_flow_oidc_with_client_credentials(self):
    """Test _is_client_credentials_flow returns True for OIDC with client credentials."""
    from google.adk.auth.auth_schemes import OpenIdConnectWithConfig

    # Create OIDC scheme with client credentials support
    auth_scheme = OpenIdConnectWithConfig(
        authorization_endpoint="https://example.com/auth",
        token_endpoint="https://example.com/token",
        grant_types_supported=["authorization_code", "client_credentials"],
    )

    auth_config = Mock(spec=AuthConfig)
    auth_config.auth_scheme = auth_scheme
    auth_config.raw_auth_credential = None
    auth_config.exchanged_auth_credential = None

    manager = CredentialManager(auth_config)

    assert manager._is_client_credentials_flow() is True

  def test_is_client_credentials_flow_oidc_without_client_credentials(self):
    """Test _is_client_credentials_flow returns False for OIDC without client credentials."""
    from google.adk.auth.auth_schemes import OpenIdConnectWithConfig

    # Create OIDC scheme without client credentials support
    auth_scheme = OpenIdConnectWithConfig(
        authorization_endpoint="https://example.com/auth",
        token_endpoint="https://example.com/token",
        grant_types_supported=["authorization_code"],
    )

    auth_config = Mock(spec=AuthConfig)
    auth_config.auth_scheme = auth_scheme
    auth_config.raw_auth_credential = None
    auth_config.exchanged_auth_credential = None

    manager = CredentialManager(auth_config)

    assert manager._is_client_credentials_flow() is False

  def test_is_client_credentials_flow_other_scheme(self):
    """Test _is_client_credentials_flow returns False for other auth schemes."""
    # Create a non-OAuth2/OIDC scheme
    auth_scheme = Mock()

    auth_config = Mock(spec=AuthConfig)
    auth_config.auth_scheme = auth_scheme
    auth_config.raw_auth_credential = None
    auth_config.exchanged_auth_credential = None

    manager = CredentialManager(auth_config)

    assert manager._is_client_credentials_flow() is False


def _oauth2_credential(**oauth2_fields):
  """An OAuth2 credential with test client info and the given token fields."""
  return AuthCredential(
      auth_type=AuthCredentialTypes.OAUTH2,
      oauth2=OAuth2Auth(
          client_id="test_client_id",
          client_secret="test_client_secret",
          **oauth2_fields,
      ),
  )


def _revoke_test_manager(mocker, *, stored, auth_response):
  """A manager whose refresh raises a revocation error on every call."""
  manager = CredentialManager(
      AuthConfig(auth_scheme=_authorization_code_scheme())
  )
  manager._validate_credential = mocker.AsyncMock()
  manager._load_existing_credential = mocker.AsyncMock(return_value=stored)
  manager._load_from_auth_response = mocker.AsyncMock(
      return_value=auth_response
  )
  manager._exchange_credential = mocker.AsyncMock(
      side_effect=lambda credential: (credential, False)
  )
  manager._refresh_credential = mocker.AsyncMock(
      side_effect=base_credential_refresher._CredentialRevokedError(
          "invalid_grant"
      )
  )
  manager._save_credential = mocker.AsyncMock()
  return manager


def _client_credentials_revoke_manager(mocker, *, raw):
  """A client credentials manager whose refresher rejects the stored token."""
  manager = CredentialManager(
      AuthConfig(
          auth_scheme=OAuth2(
              flows=OAuthFlows(
                  clientCredentials=OAuthFlowClientCredentials(
                      tokenUrl="https://example.com/token", scopes={}
                  )
              )
          ),
          raw_auth_credential=raw,
      )
  )
  manager._validate_credential = mocker.AsyncMock()
  manager._load_existing_credential = mocker.AsyncMock(
      return_value=_oauth2_credential(refresh_token="revoked", expires_at=1)
  )
  manager._load_from_auth_response = mocker.AsyncMock(return_value=None)
  manager._exchange_credential = mocker.AsyncMock(
      side_effect=lambda credential: (credential, False)
  )
  refresher = mocker.Mock()
  refresher.is_refresh_needed = mocker.AsyncMock(return_value=True)
  refresher.refresh = mocker.AsyncMock(
      side_effect=base_credential_refresher._CredentialRevokedError(
          "invalid_grant"
      )
  )
  mocker.patch.object(
      manager._refresher_registry, "get_refresher", return_value=refresher
  )
  manager._save_credential = mocker.AsyncMock()
  return manager


def _authorization_code_scheme():
  """A real OAuth2 authorization-code scheme, which AuthConfig will validate."""
  return OAuth2(
      flows=OAuthFlows(
          authorizationCode=OAuthFlowAuthorizationCode(
              authorizationUrl="https://example.com/auth",
              tokenUrl="https://example.com/token",
              scopes={},
          )
      )
  )


@pytest.fixture
def oauth2_auth_scheme():
  """OAuth2 auth scheme for testing."""
  auth_scheme = Mock(spec=AuthScheme)
  auth_scheme.type_ = AuthSchemeType.oauth2
  return auth_scheme


@pytest.fixture
def openid_auth_scheme():
  """OpenID Connect auth scheme for testing."""
  auth_scheme = Mock(spec=AuthScheme)
  auth_scheme.type_ = AuthSchemeType.openIdConnect
  return auth_scheme


@pytest.fixture
def bearer_auth_scheme():
  """Bearer auth scheme for testing."""
  auth_scheme = Mock(spec=AuthScheme)
  auth_scheme.type_ = AuthSchemeType.http
  return auth_scheme


@pytest.fixture
def oauth2_credential():
  """OAuth2 credential for testing."""
  return AuthCredential(
      auth_type=AuthCredentialTypes.OAUTH2,
      oauth2=OAuth2Auth(
          client_id="test_client_id",
          client_secret="test_client_secret",
          redirect_uri="https://example.com/callback",
      ),
  )


@pytest.fixture
def service_account_credential():
  """Service account credential for testing."""
  return AuthCredential(
      auth_type=AuthCredentialTypes.SERVICE_ACCOUNT,
      service_account=ServiceAccount(
          service_account_credential=ServiceAccountCredential(
              type_="service_account",
              project_id="test_project",
              private_key_id="test_key_id",
              private_key=(
                  "-----BEGIN PRIVATE KEY-----\ntest_key\n-----END PRIVATE"
                  " KEY-----\n"
              ),
              client_email="test@test.iam.gserviceaccount.com",
              client_id="test_client_id",
              auth_uri="https://accounts.google.com/o/oauth2/auth",
              token_uri="https://oauth2.googleapis.com/token",
              auth_provider_x509_cert_url=(
                  "https://www.googleapis.com/oauth2/v1/certs"
              ),
              client_x509_cert_url="https://www.googleapis.com/robot/v1/metadata/x509/test%40test.iam.gserviceaccount.com",
              universe_domain="googleapis.com",
          ),
          scopes=["https://www.googleapis.com/auth/cloud-platform"],
      ),
  )


@pytest.fixture
def api_key_credential():
  """API key credential for testing."""
  return AuthCredential(
      auth_type=AuthCredentialTypes.API_KEY,
      api_key="test_api_key",
  )


@pytest.fixture
def http_bearer_credential():
  """HTTP bearer credential for testing."""
  return AuthCredential(
      auth_type=AuthCredentialTypes.HTTP,
      http=Mock(),
  )


class TestRehydrateCustomScheme:
  """Unit tests for the module-level _rehydrate_custom_scheme function."""

  def test_rehydrate_custom_scheme_success(self):
    mock_scheme_data = {"type": "dummy_auth_scheme"}
    custom_scheme = CustomAuthScheme.model_validate(mock_scheme_data)

    rehydrated = _rehydrate_custom_scheme(
        scheme=custom_scheme, supported_schemes=[DummyAuthScheme]
    )

    assert isinstance(rehydrated, DummyAuthScheme)
    assert rehydrated.type_ == "dummy_auth_scheme"

  def test_rehydrate_custom_scheme_with_model_extra(self):
    """Test that model_extras are preserved during rehydration."""

    class DummyAuthSchemeWithExtra(CustomAuthScheme):
      type_: str = Field(default="dummy_with_extra")
      some_extra_field: str | None = None

    mock_scheme_data = {
        "type": "dummy_with_extra",
        "some_extra_field": "extra_value",
    }
    # Because CustomAuthScheme doesn't know about `some_extra_field`, it goes'
    # into model_extra
    custom_scheme = CustomAuthScheme.model_validate(mock_scheme_data)
    assert custom_scheme.model_extra == {"some_extra_field": "extra_value"}

    rehydrated = _rehydrate_custom_scheme(
        scheme=custom_scheme, supported_schemes=[DummyAuthSchemeWithExtra]
    )

    assert isinstance(rehydrated, DummyAuthSchemeWithExtra)
    assert rehydrated.type_ == "dummy_with_extra"
    assert rehydrated.some_extra_field == "extra_value"

  def test_rehydrate_custom_scheme_failure(self):
    mock_scheme_data = {"type": "unknown_scheme"}
    custom_scheme = CustomAuthScheme.model_validate(mock_scheme_data)

    with pytest.raises(
        ValueError,
        match=(
            "Cannot rehydrate: no registered scheme matches type"
            " 'unknown_scheme'"
        ),
    ):
      _rehydrate_custom_scheme(
          scheme=custom_scheme, supported_schemes=[DummyAuthScheme]
      )

  @pytest.mark.asyncio
  async def test_get_auth_credential_raises_error_when_no_provider_registered(
      self, mocker
  ):
    """Test that a ValueError is raised when no provider is registered for a CustomAuthScheme."""

    class DummyCustomScheme(CustomAuthScheme):
      type_: str = "dummy_custom_auth_scheme"

    auth_config = mocker.Mock(spec=AuthConfig, instance=True)
    auth_config.auth_scheme = DummyCustomScheme()

    manager = CredentialManager(auth_config)

    with pytest.raises(
        ValueError,
        match=(
            r"No auth provider registered for custom auth scheme "
            r"'dummy_custom_auth_scheme'\. "
            r"Register it using `CredentialManager\.register_auth_provider\("
        ),
    ):
      await manager.get_auth_credential(
          mocker.Mock(spec=CallbackContext, instance=True)
      )
