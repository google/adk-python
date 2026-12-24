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

"""Internal helpers for creating tracked Firestore clients."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

from ... import version
from ...utils._client_labels_utils import get_client_labels
from .._google_sdk import create_gapic_client_info

if TYPE_CHECKING:
  from google.cloud import firestore

_FIRESTORE_EMULATOR_HOST_ENV = "FIRESTORE_EMULATOR_HOST"

SESSION_SERVICE_COMPONENT = "google-adk-firestore-session"
MEMORY_SERVICE_COMPONENT = "google-adk-firestore-memory"


def _build_user_agent(component: str) -> str:
  """Builds the ADK user-agent prefix for Firestore GAPIC client info."""
  # Omit hosting runtime tags when targeting the local Firestore emulator,
  # since those requests do not go to a Google API endpoint.
  exclude_runtime_tag = bool(os.environ.get(_FIRESTORE_EMULATOR_HOST_ENV))
  # get_client_labels() returns [framework_token, gl-python/<version>, ...].
  # Keep only framework_token: ClientInfo.to_user_agent() appends gl-python/,
  # and any trailing client_label_context label is request-scoped and should
  # not be baked into the long-lived AsyncClient.
  framework_label = get_client_labels(exclude_runtime_tag=exclude_runtime_tag)[
      0
  ]
  return f"{framework_label} {component}/{version.__version__}"


def resolve_firestore_client(
    *,
    client: firestore.AsyncClient | None,
    component: str,
) -> firestore.AsyncClient:
  """Returns the caller's client or creates a tracked Firestore AsyncClient.

  Args:
    client: An optional pre-configured Firestore AsyncClient.
    component: ADK component identifier appended to the user-agent header (for
      example, ``google-adk-firestore-session``).

  Returns:
    The provided client, or a newly created Firestore AsyncClient configured
    with ADK client info.
  """
  if client is not None:
    return client

  # Deferred so firestore_session_service's top-level import guard still raises
  # its install hint when google-cloud-firestore is absent.
  from google.cloud import firestore  # pylint: disable=g-import-not-at-top
  import google.protobuf  # pylint: disable=g-import-not-at-top

  # Preserve Firestore's and protobuf's version tokens because BaseClient keeps
  # a caller-supplied ClientInfo verbatim without backfilling defaults.
  return firestore.AsyncClient(
      client_info=create_gapic_client_info(
          user_agent=_build_user_agent(component),
          client_library_version=firestore.__version__,
          gapic_version=firestore.__version__,
          protobuf_runtime_version=google.protobuf.__version__,
      )
  )
