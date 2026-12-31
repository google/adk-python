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

from __future__ import annotations

import asyncio
import json
import logging
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel
from pydantic import ValidationError

from ..utils import _mtls_utils

logger = logging.getLogger("google_adk." + __name__)


async def _new_client(url: str) -> httpx.AsyncClient:
  """Returns a client that presents the default client certificate, if any.

  The certificate is only presented when ``url`` is a Google API.
  """
  client_cert_kwargs = await asyncio.to_thread(
      _mtls_utils.client_cert_httpx_kwargs, url=url
  )
  return httpx.AsyncClient(**client_cert_kwargs)


class AuthorizationServerMetadata(BaseModel):
  """Represents the OAuth2 authorization server metadata per RFC8414."""

  issuer: str
  authorization_endpoint: str
  token_endpoint: str
  scopes_supported: list[str] | None = None
  registration_endpoint: str | None = None


class ProtectedResourceMetadata(BaseModel):
  """Represents the OAuth2 protected resource metadata per RFC9728."""

  resource: str
  authorization_servers: list[str] = []
  scopes_supported: list[str] | None = None


# Discovery may be routed to the mTLS host, which names itself in the metadata
# it returns. Callers get plain hosts: the authorization endpoint is opened by
# a browser without the client certificate, and token clients only switch to
# the mTLS host (and present the certificate) when given a plain host.
def _plain_auth_server_metadata(
    metadata: AuthorizationServerMetadata,
) -> AuthorizationServerMetadata:
  plain = _mtls_utils.plain_googleapis_url
  return metadata.model_copy(
      update={
          "issuer": plain(metadata.issuer),
          "authorization_endpoint": plain(metadata.authorization_endpoint),
          "token_endpoint": plain(metadata.token_endpoint),
          "registration_endpoint": (
              plain(metadata.registration_endpoint)
              if metadata.registration_endpoint
              else None
          ),
      }
  )


def _plain_resource_metadata(
    metadata: ProtectedResourceMetadata,
) -> ProtectedResourceMetadata:
  plain = _mtls_utils.plain_googleapis_url
  return metadata.model_copy(
      update={
          "resource": plain(metadata.resource),
          "authorization_servers": [
              plain(server) for server in metadata.authorization_servers
          ],
      }
  )


class OAuth2DiscoveryManager:
  """Implements Metadata discovery for OAuth2 following RFC8414 and RFC9728."""

  async def discover_auth_server_metadata(
      self, issuer_url: str
  ) -> AuthorizationServerMetadata | None:
    """Discovers the OAuth2 authorization server metadata."""
    try:
      parsed_url = urlparse(issuer_url)
      base_url = f"{parsed_url.scheme}://{parsed_url.netloc}"
      path = parsed_url.path.rstrip("/")
    except ValueError as e:
      logger.warning("Failed to parse issuer_url %s: %s", issuer_url, e)
      return None

    # Try the standard well-known endpoints in order.
    if path:
      endpoints_to_try = [
          # 1. OAuth 2.0 Authorization Server Metadata with path insertion
          f"{base_url}/.well-known/oauth-authorization-server{path}",
          # 2. OpenID Connect Discovery 1.0 with path insertion
          f"{base_url}/.well-known/openid-configuration{path}",
          # 3. OpenID Connect Discovery 1.0 with path appending
          f"{base_url}{path}/.well-known/openid-configuration",
      ]
    else:
      endpoints_to_try = [
          # 1. OAuth 2.0 Authorization Server Metadata
          f"{base_url}/.well-known/oauth-authorization-server",
          # 2. OpenID Connect Discovery 1.0
          f"{base_url}/.well-known/openid-configuration",
      ]

    async with await _new_client(issuer_url) as client:
      for endpoint in endpoints_to_try:
        try:
          response = await client.get(endpoint, timeout=5)
          response.raise_for_status()
          metadata = _plain_auth_server_metadata(
              AuthorizationServerMetadata.model_validate(response.json())
          )
          # Validate issuer to defend against MIX-UP attacks
          if metadata.issuer.rstrip("/") == _mtls_utils.plain_googleapis_url(
              issuer_url
          ).rstrip("/"):
            return metadata
          else:
            logger.warning(
                "Issuer in metadata %s does not match issuer_url %s",
                metadata.issuer,
                issuer_url,
            )
        except httpx.HTTPError as e:
          logger.debug("Failed to fetch metadata from %s: %s", endpoint, e)
        except (json.decoder.JSONDecodeError, ValidationError) as e:
          logger.debug("Failed to parse metadata from %s: %s", endpoint, e)
    return None

  async def discover_resource_metadata(
      self, resource_url: str
  ) -> ProtectedResourceMetadata | None:
    """Discovers the OAuth2 protected resource metadata."""
    try:
      parsed_url = urlparse(resource_url)
      base_url = f"{parsed_url.scheme}://{parsed_url.netloc}"
      path = parsed_url.path.rstrip("/")
    except ValueError as e:
      logger.warning("Failed to parse resource_url %s: %s", resource_url, e)
      return None

    if path:
      endpoints_to_try = [
          f"{base_url}/.well-known/oauth-protected-resource{path}"
      ]
      if parsed_url.path.endswith("/"):
        # RFC 9728 keeps a trailing slash on a non-root path, so try it first.
        endpoints_to_try.insert(
            0, f"{base_url}/.well-known/oauth-protected-resource{path}/"
        )
    else:
      endpoints_to_try = [f"{base_url}/.well-known/oauth-protected-resource"]

    async with await _new_client(resource_url) as client:
      for well_known_endpoint in endpoints_to_try:
        try:
          response = await client.get(well_known_endpoint, timeout=5)
          response.raise_for_status()
          metadata = _plain_resource_metadata(
              ProtectedResourceMetadata.model_validate(response.json())
          )
          # Validate resource to defend against MIX-UP attacks
          if metadata.resource.rstrip("/") == _mtls_utils.plain_googleapis_url(
              resource_url
          ).rstrip("/"):
            return metadata
          else:
            logger.warning(
                "Resource in metadata %s does not match resource_url %s",
                metadata.resource,
                resource_url,
            )
        except httpx.HTTPError as e:
          logger.debug(
              "Failed to fetch metadata from %s: %s", well_known_endpoint, e
          )
        except (json.decoder.JSONDecodeError, ValidationError) as e:
          logger.debug(
              "Failed to parse metadata from %s: %s", well_known_endpoint, e
          )

    return None
