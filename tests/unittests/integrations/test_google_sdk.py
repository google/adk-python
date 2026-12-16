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

from unittest import mock

from google.adk.integrations import _google_sdk
from google.api_core.gapic_v1 import client_info as gapic_client_info


def test_create_gapic_client_info_omits_none_and_guards_protobuf_version() -> (
    None
):
  """Optional None args are omitted and protobuf_runtime_version is guarded."""
  received: list[dict[str, object]] = []

  class _LegacyClientInfo:

    def __init__(self, **kwargs: object) -> None:
      received.append(kwargs)

  with mock.patch.object(gapic_client_info, "ClientInfo", _LegacyClientInfo):
    plain = _google_sdk.create_gapic_client_info(user_agent="adk/1.0")
    versioned = _google_sdk.create_gapic_client_info(
        user_agent="adk/1.0",
        client_library_version="2.0.0",
        gapic_version="2.0.0",
        protobuf_runtime_version="5.0.0",
    )

  assert received == [
      {"user_agent": "adk/1.0"},
      {
          "user_agent": "adk/1.0",
          "client_library_version": "2.0.0",
          "gapic_version": "2.0.0",
      },
  ]
  assert not hasattr(plain, "protobuf_runtime_version")
  assert not hasattr(versioned, "protobuf_runtime_version")
