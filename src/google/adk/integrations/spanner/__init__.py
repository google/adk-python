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

"""Native Google Cloud Spanner integration."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...utils._dependency import missing_extra

if TYPE_CHECKING:
  from ._spanner_session_service import SpannerSessionService

__all__ = ["SpannerSessionService"]


def __getattr__(name: str) -> object:
  if name == "SpannerSessionService":
    try:
      from ._spanner_session_service import SpannerSessionService
    except ImportError as exc:
      if exc.name and exc.name.startswith("google.cloud.spanner"):
        raise missing_extra("google-cloud-spanner", "spanner") from exc
      raise
    return SpannerSessionService
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
