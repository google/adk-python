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

"""Formats tokens returned by Agent Identity credentials services."""

from __future__ import annotations

from google.adk.auth.auth_credential import AuthCredential
from google.adk.auth.auth_credential import AuthCredentialTypes
from google.adk.auth.auth_credential import HttpAuth
from google.adk.auth.auth_credential import HttpCredentials

from .gcp_auth_provider_scheme import GcpAuthProviderScheme


def _credential_from_header_token(
    header: str, token: str, auth_scheme: GcpAuthProviderScheme
) -> AuthCredential:
  """Formats the token using the configured header or the service's defaults."""
  if auth_scheme.header_name is not None:
    value = (
        f"{auth_scheme.token_prefix} {token}"
        if auth_scheme.token_prefix is not None
        else token
    )
    return AuthCredential(
        auth_type=AuthCredentialTypes.HTTP,
        http=HttpAuth(
            scheme="",
            credentials=HttpCredentials(),
            additional_headers={auth_scheme.header_name: value},
        ),
    )

  header_name, _, header_value = header.partition(":")
  if (
      header_name.strip().lower() == "authorization"
      and header_value.strip().lower().startswith("bearer")
  ):
    return AuthCredential(
        auth_type=AuthCredentialTypes.HTTP,
        http=HttpAuth(
            scheme="Bearer",
            credentials=HttpCredentials(token=token),
        ),
    )

  return AuthCredential(
      auth_type=AuthCredentialTypes.HTTP,
      http=HttpAuth(
          scheme="",
          credentials=HttpCredentials(),
          additional_headers={header: token, "X-GOOG-API-KEY": token},
      ),
  )
