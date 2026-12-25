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

"""Selects the request body media type that the OpenAPI tools use."""

from __future__ import annotations

from fastapi.openapi.models import MediaType


def _is_encodable_media_type(media_type: str) -> bool:
  """Returns whether RestApiTool can encode a request body of this type."""
  base = media_type.split(';', 1)[0].strip().lower()
  return base.endswith('+json') or base in (
      'application/json',
      'application/x-www-form-urlencoded',
      'multipart/form-data',
      'application/octet-stream',
      'text/plain',
  )


def select_request_media_type(
    content: dict[str, MediaType],
) -> tuple[str, MediaType] | None:
  """Returns the request body media type to use, or None if there is none.

  The first type that RestApiTool can encode is used, so that a type such as
  `application/xml` listed first does not hide a usable one. If none can be
  encoded, the first one is returned.
  """
  for media_type, media_type_object in content.items():
    if _is_encodable_media_type(media_type):
      return media_type, media_type_object
  return next(iter(content.items()), None)
