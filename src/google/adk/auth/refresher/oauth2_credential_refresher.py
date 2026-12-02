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

"""OAuth2 credential refresher implementation."""

from __future__ import annotations

import asyncio
import logging

from google.adk.auth.auth_credential import AuthCredential
from google.adk.auth.auth_schemes import AuthScheme
from google.adk.auth.oauth2_credential_util import create_oauth2_session
from google.adk.auth.oauth2_credential_util import update_credential_with_tokens
import requests
from typing_extensions import override

from .base_credential_refresher import _CredentialRevokedError
from .base_credential_refresher import BaseCredentialRefresher

try:
  from authlib.common.errors import AuthlibBaseError
  from authlib.oauth2.rfc6749 import OAuth2Token

  AUTHLIB_AVAILABLE = True
except ImportError:
  AUTHLIB_AVAILABLE = False

logger = logging.getLogger("google_adk." + __name__)


class OAuth2CredentialRefresher(BaseCredentialRefresher):
  """Refreshes OAuth2 credentials including Google OAuth2 JSON credentials."""

  @override
  async def is_refresh_needed(
      self,
      auth_credential: AuthCredential,
      auth_scheme: AuthScheme | None = None,
  ) -> bool:
    """Check if the OAuth2 credential needs to be refreshed.

    Args:
        auth_credential: The OAuth2 credential to check.
        auth_scheme: The OAuth2 authentication scheme (optional for Google OAuth2 JSON).

    Returns:
        True if the credential needs to be refreshed, False otherwise.
    """

    # Handle regular OAuth2 credentials
    if auth_credential.oauth2:
      if not AUTHLIB_AVAILABLE:
        return False

      return bool(
          OAuth2Token({
              "expires_at": auth_credential.oauth2.expires_at,
              "expires_in": auth_credential.oauth2.expires_in,
          }).is_expired()
      )

    return False

  @override
  async def refresh(
      self,
      auth_credential: AuthCredential,
      auth_scheme: AuthScheme | None = None,
  ) -> AuthCredential:
    """Refresh the OAuth2 credential.

    If refresh failed transiently, return the original credential.

    Args:
        auth_credential: The OAuth2 credential to refresh.
        auth_scheme: The OAuth2 authentication scheme (optional for Google OAuth2 JSON).

    Returns:
        The refreshed credential.

    Raises:
        CredentialRefresherError: If the authorization server rejected the
            refresh token with `invalid_grant` (revoked or expired).
    """

    # Handle regular OAuth2 credentials
    if auth_credential.oauth2 and auth_scheme:
      if not AUTHLIB_AVAILABLE:
        return auth_credential

      if not auth_credential.oauth2:
        return auth_credential

      if OAuth2Token({
          "expires_at": auth_credential.oauth2.expires_at,
          "expires_in": auth_credential.oauth2.expires_in,
      }).is_expired():
        if not auth_credential.oauth2.refresh_token:
          # Client credentials tokens, and some providers' user tokens, come
          # without a refresh token. Keep the stale token, as for a failed
          # refresh below.
          logger.warning(
              "OAuth2 token expired and has no refresh token; cannot refresh"
          )
          return auth_credential
        client, token_endpoint = create_oauth2_session(
            auth_scheme, auth_credential
        )
        if not client:
          logger.warning("Could not create OAuth2 session for token refresh")
          return auth_credential

        try:
          old_refresh_token = auth_credential.oauth2.refresh_token
          # authlib's client is synchronous; run it off the event loop.
          tokens = await asyncio.to_thread(
              client.refresh_token,
              url=token_endpoint,
              refresh_token=old_refresh_token,
          )
          update_credential_with_tokens(auth_credential, tokens)
          # RFC 6749 section 6: issuing a new refresh_token is optional;
          # keep the existing one when the authorization server omits it.
          if not auth_credential.oauth2.refresh_token:
            auth_credential.oauth2.refresh_token = old_refresh_token
          logger.debug("Successfully refreshed OAuth2 tokens")
        except (AuthlibBaseError, requests.RequestException) as e:
          if getattr(e, "error", None) == "invalid_grant":
            # Permanent: the refresh token is dead, so a stale access token
            # would only fail later; the caller must ask for re-authorization.
            raise _CredentialRevokedError(
                f"OAuth2 refresh token was rejected: {e}"
            ) from e
          # Non-fatal: keep the stale token so its eventual 401
          # re-triggers auth.
          logger.error("Failed to refresh OAuth2 tokens: %s", e)
          return auth_credential

    return auth_credential
