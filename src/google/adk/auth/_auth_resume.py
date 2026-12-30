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

"""Shared helpers for finding auth requests and storing auth responses."""

from __future__ import annotations

from collections.abc import Collection
from collections.abc import Mapping
from collections.abc import Sequence
import logging
import secrets
from typing import Any
from typing import TYPE_CHECKING
import urllib.parse

from pydantic import ValidationError

from ..utils._function_call_names import OAUTH_CREDENTIAL_STATE_PREFIX
from ..utils._function_call_names import REQUEST_EUC_FUNCTION_CALL_NAME
from .auth_credential import AuthCredential
from .auth_handler import _credential_from_string
from .auth_handler import AuthHandler
from .auth_schemes import AuthSchemeType
from .auth_tool import AuthConfig
from .auth_tool import AuthToolArguments

if TYPE_CHECKING:
  from ..events.event import Event
  from ..sessions.state import State

logger = logging.getLogger("google_adk." + __name__)

_OAUTH_STATE_KEY_PREFIX = "adk_oauth_state:"


def oauth_state_key(interrupt_id: str) -> str:
  """Returns the session state key holding the generated OAuth state."""
  return f"{_OAUTH_STATE_KEY_PREFIX}{interrupt_id}"


# Temporary backward-compatibility alias; remove once callers migrate.
_oauth_state_key = oauth_state_key


def oauth_credential_key(interrupt_id: str) -> str:
  """Returns the session state key holding the generated OAuth credential."""
  return f"{OAUTH_CREDENTIAL_STATE_PREFIX}{interrupt_id}"


def _merge_credential_oauth2_fields(
    target_cred: AuthCredential | None,
    source_cred: AuthCredential | None,
) -> AuthCredential | None:
  """Backfills unset OAuth2 fields on `target_cred` from `source_cred`.

  If target_cred is None, returns source_cred.
  Otherwise, merges fields and returns target_cred.
  """
  if not source_cred:
    return target_cred
  if not target_cred:
    return source_cred

  if target_cred.oauth2 is None and source_cred.oauth2 is not None:
    target_cred.oauth2 = source_cred.oauth2.model_copy(deep=True)
  elif target_cred.oauth2 and source_cred.oauth2:
    target = target_cred.oauth2
    source = source_cred.oauth2
    for field in [
        "client_id",
        "client_secret",
        "redirect_uri",
        "code_verifier",
        "code_challenge_method",
    ]:
      if getattr(target, field) is None:
        setattr(target, field, getattr(source, field))

    # token_endpoint_auth_method has a default value "client_secret_basic" in
    # OAuth2Auth model. Only merge it if it wasn't explicitly set in target.
    target_fields_set = getattr(target, "model_fields_set", None)
    if (
        target_fields_set is None
        or "token_endpoint_auth_method" not in target_fields_set
    ):
      target.token_endpoint_auth_method = source.token_endpoint_auth_method

  return target_cred


def _build_credential_from_value(
    auth_config: AuthConfig,
    value: Any,
) -> AuthCredential:
  """Builds an AuthCredential from a raw user-provided value.

  For API key and non-basic HTTP schemes, a bare string (or an int produced
  when _unwrap_response JSON-parses an all-digit string) is wrapped via
  _credential_from_string. For all other cases, the value is parsed as an
  AuthCredential.
  """
  if isinstance(value, int) and not isinstance(value, bool):
    value = str(value)
  auth_scheme = auth_config.auth_scheme
  if isinstance(value, str) and getattr(auth_scheme, "type_", None) in (
      AuthSchemeType.apiKey,
      AuthSchemeType.http,
  ):
    return _credential_from_string(value, auth_scheme)
  return AuthCredential.model_validate(value)


def find_requested_auth_configs(
    events: Sequence[Event],
    interrupt_ids: Collection[str],
) -> dict[str, AuthToolArguments]:
  """Scans events and returns server-issued AuthToolArguments by call ID."""
  if not interrupt_ids:
    return {}
  target_ids = set(interrupt_ids)
  requested_by_id: dict[str, AuthToolArguments] = {}
  for event in events:
    event_function_calls = event.get_function_calls()
    if not event_function_calls:
      continue
    for function_call in event_function_calls:
      if (
          function_call.id in target_ids
          and function_call.name == REQUEST_EUC_FUNCTION_CALL_NAME
      ):
        try:
          requested_by_id[function_call.id] = AuthToolArguments.model_validate(
              function_call.args
          )
        except (ValidationError, TypeError):
          continue
  return requested_by_id


def _states_match(actual: str | None, expected: str) -> bool:
  """Compares OAuth state strings in constant time over UTF-8 bytes."""
  if not isinstance(actual, str):
    return False
  try:
    actual_bytes = actual.encode("utf-8")
    expected_bytes = expected.encode("utf-8")
  except UnicodeEncodeError:
    return False
  return secrets.compare_digest(actual_bytes, expected_bytes)


def _validate_and_pin_oauth_state(
    exchanged_credential: AuthCredential,
    expected_state: str,
) -> bool:
  """Validates OAuth2 callback state and pins `expected_state` on success."""
  oauth2 = exchanged_credential.oauth2
  if oauth2 is None:
    return False

  if oauth2.auth_response_uri is not None:
    # Strip a trailing empty hash before choosing fragment vs. query parsing so
    # callbacks ending in '#' match OAuth2CredentialExchanger normalization.
    normalized_uri = (
        oauth2.auth_response_uri[:-1]
        if oauth2.auth_response_uri.endswith("#")
        else oauth2.auth_response_uri
    )
    try:
      parsed = urllib.parse.urlparse(normalized_uri)
    except ValueError:
      return False
    if "#" in normalized_uri:
      pairs = urllib.parse.parse_qsl(parsed.fragment, keep_blank_values=True)
    else:
      pairs = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)

    states = [val for key, val in pairs if key == "state"]
    if len(states) != 1 or not _states_match(states[0], expected_state):
      return False

    if oauth2.auth_code is not None:
      codes = [val for key, val in pairs if key == "code"]
      if len(codes) != 1 or codes[0] != oauth2.auth_code:
        return False

    if oauth2.state is not None and not _states_match(
        oauth2.state, expected_state
    ):
      return False
  elif not _states_match(oauth2.state, expected_state):
    return False

  oauth2.state = expected_state
  return True


async def store_auth_response(
    *,
    requested: AuthConfig,
    response: Any,
    state: State,
    interrupt_id: str,
    expected_oauth_state: str | None = None,
    skip_if_exchangeable: bool = False,
) -> AuthConfig | None:
  """Pins the client's auth response to `requested` and stores the credential.

  Accepts an `AuthConfig` dict/model, an `AuthCredential` dict/model, or a bare
  string or integer key/token for API key and non-basic HTTP schemes. When an
  OAuth state was issued for the request or recorded in `state` for
  `interrupt_id`, verifies the state round-trip, pins the expected state onto
  the credential, and restores any cached PKCE verifier before backfilling
  OAuth2 fields from `requested` and storing the credential via `AuthHandler`.

  Args:
    requested: The server-issued `AuthConfig` from the credential request or
      the node/tool's configured `AuthConfig` to pin against.
    response: The unwrapped auth response payload from the client.
    state: Session state where the credential is stored.
    interrupt_id: The interrupt / function call ID of the auth request.
    expected_oauth_state: Optional server-issued OAuth state from session
      events, taking precedence over `requested` and `state`.
    skip_if_exchangeable: When True, return without exchanging or mutating
      state if the credential still requires a one-time OAuth2 token exchange.

  Returns:
    The pinned `AuthConfig` if valid and stored, or `None` if the response is
    malformed, carries no credential, or fails OAuth state verification.
  """
  try:
    exchanged_credential = AuthConfig.model_validate(
        response
    ).exchanged_auth_credential
  except (ValidationError, TypeError):
    try:
      exchanged_credential = _build_credential_from_value(requested, response)
    except (ValidationError, TypeError, ValueError):
      logger.warning(
          "Ignoring malformed auth response for function call ID %r.",
          interrupt_id,
      )
      return None

  if exchanged_credential is None:
    logger.warning(
        "Ignoring auth response with no exchanged credential for function"
        " call ID %r.",
        interrupt_id,
    )
    return None

  state_key = oauth_state_key(interrupt_id)
  recorded_state = state.get(state_key)
  requested_oauth2 = (
      requested.exchanged_auth_credential.oauth2
      if requested.exchanged_auth_credential
      else None
  )
  if expected_oauth_state is not None:
    if not expected_oauth_state:
      logger.warning(
          "Ignoring auth response with invalid expected OAuth state for"
          " function call ID %r.",
          interrupt_id,
      )
      return None
    resolved_expected_state: str | None = expected_oauth_state
  elif requested_oauth2 is not None and requested_oauth2.state is not None:
    if not requested_oauth2.state:
      logger.warning(
          "Ignoring auth response with invalid requested OAuth state for"
          " function call ID %r.",
          interrupt_id,
      )
      return None
    resolved_expected_state = requested_oauth2.state
  elif isinstance(recorded_state, str) and recorded_state:
    resolved_expected_state = recorded_state
  elif recorded_state is not None:
    logger.warning(
        "Ignoring auth response with invalid recorded OAuth state for function"
        " call ID %r.",
        interrupt_id,
    )
    return None
  else:
    resolved_expected_state = None

  if resolved_expected_state is not None:
    if not _validate_and_pin_oauth_state(
        exchanged_credential, resolved_expected_state
    ):
      logger.warning(
          "Ignoring auth response with mismatched OAuth state for function"
          " call ID %r.",
          interrupt_id,
      )
      return None

  if skip_if_exchangeable:
    candidate_config = requested.model_copy(deep=True)
    candidate_config.exchanged_auth_credential = (
        _merge_credential_oauth2_fields(
            exchanged_credential.model_copy(deep=True),
            candidate_config.exchanged_auth_credential
            or candidate_config.raw_auth_credential,
        )
    )
    if AuthHandler(auth_config=candidate_config)._has_exchangeable_credential(
        allow_public=True
    ):
      return candidate_config

  if resolved_expected_state is not None and recorded_state is not None:
    state[state_key] = None

  credential_key = oauth_credential_key(interrupt_id)
  stored_credential = state.get(credential_key)
  if isinstance(stored_credential, Mapping):
    try:
      stored_credential = AuthCredential.model_validate(stored_credential)
    except (ValidationError, TypeError):
      stored_credential = None
  if (
      isinstance(stored_credential, AuthCredential)
      and stored_credential.oauth2
      and exchanged_credential.oauth2
  ):
    if exchanged_credential.oauth2.code_verifier is None:
      exchanged_credential.oauth2.code_verifier = (
          stored_credential.oauth2.code_verifier
      )
    if exchanged_credential.oauth2.code_challenge_method is None:
      exchanged_credential.oauth2.code_challenge_method = (
          stored_credential.oauth2.code_challenge_method
      )
    state[credential_key] = None

  auth_config = requested.model_copy(deep=True)
  auth_config.exchanged_auth_credential = _merge_credential_oauth2_fields(
      exchanged_credential,
      auth_config.exchanged_auth_credential or auth_config.raw_auth_credential,
  )

  await AuthHandler(auth_config=auth_config).parse_and_store_auth_response(
      state=state
  )
  return auth_config
