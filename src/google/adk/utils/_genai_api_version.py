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

"""Helpers for keeping default Gemini Developer API clients on v1beta."""

from __future__ import annotations

import re
from typing import overload
from typing import TYPE_CHECKING
from typing import TypeVar
from urllib.parse import urlparse
from urllib.parse import urlunparse

from google.genai import types

if TYPE_CHECKING:
  from google.genai import Client

GEMINI_API_VERSION = 'v1beta'
_GOOGLE_API_VERSION_SUFFIX_PATTERN = re.compile(r'/?(v[0-9][a-z0-9.-]*)/?')

_ConfigT = TypeVar(
    '_ConfigT',
    types.GenerateContentConfig,
    types.LiveConnectConfig,
)


def normalize_base_url_and_api_version(
    base_url: str | None,
) -> tuple[str | None, str | None]:
  """Extracts a Google API version suffix from a base URL when present."""
  if not base_url:
    return None, None

  parsed_base_url = urlparse(base_url)
  if (
      not parsed_base_url.netloc.endswith('.googleapis.com')
      or parsed_base_url.query
      or parsed_base_url.fragment
  ):
    return base_url, None

  path = parsed_base_url.path or ''
  if not path or path == '/':
    return base_url, None

  version_match = _GOOGLE_API_VERSION_SUFFIX_PATTERN.fullmatch(path)
  if not version_match:
    return base_url, None

  normalized_base_url = urlunparse(
      parsed_base_url._replace(path='/', params='', query='', fragment='')
  )
  return normalized_base_url, version_match.group(1)


def explicit_gemini_api_version(
    base_url: str | None,
    api_version: str | None,
) -> str | None:
  """Returns the explicit API version from a model's base_url or api_version."""
  _, base_url_api_version = normalize_base_url_and_api_version(base_url)
  return base_url_api_version or api_version or None


def default_gemini_api_version(
    client: Client,
    *,
    explicit_api_version: str | None = None,
) -> str | None:
  """Returns the per-request API version for a default Gemini Developer API client."""
  vertexai = getattr(client, 'vertexai', None)
  if not isinstance(vertexai, bool) or vertexai:
    return None
  is_default = getattr(client, 'is_default_api_version', None)
  if not isinstance(is_default, bool) or not is_default:
    return None
  if explicit_api_version is not None:
    return explicit_api_version
  return GEMINI_API_VERSION


@overload
def with_default_api_version(
    http_options: types.HttpOptions,
    api_version: str | None,
) -> types.HttpOptions:
  ...


@overload
def with_default_api_version(
    http_options: types.HttpOptions | None,
    api_version: str | None,
) -> types.HttpOptions | None:
  ...


def with_default_api_version(
    http_options: types.HttpOptions | None,
    api_version: str | None,
) -> types.HttpOptions | None:
  """Returns http_options with api_version filled in on a copy when unset."""
  if api_version is None or (
      http_options is not None and http_options.api_version is not None
  ):
    return http_options
  if http_options is None:
    return types.HttpOptions(api_version=api_version)
  return http_options.model_copy(update={'api_version': api_version})


def with_default_config_api_version(
    config: _ConfigT,
    api_version: str | None,
) -> _ConfigT:
  """Returns config with http_options.api_version filled in on a copy when unset."""
  if api_version is None or (
      config.http_options is not None
      and config.http_options.api_version is not None
  ):
    return config
  return config.model_copy(
      update={
          'http_options': with_default_api_version(
              config.http_options, api_version
          )
      }
  )
