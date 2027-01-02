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

from abc import ABC
from abc import abstractmethod
import logging
from typing import Any

from google.adk.platform import time as platform_time
from google.genai import types
from pydantic import alias_generators
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field

logger = logging.getLogger("google_adk." + __name__)


class ArtifactVersion(BaseModel):
  """Metadata describing a specific version of an artifact."""

  model_config = ConfigDict(
      alias_generator=alias_generators.to_camel,
      populate_by_name=True,
  )

  version: int = Field(
      description=(
          "Monotonically increasing identifier for the artifact version."
      )
  )
  canonical_uri: str = Field(
      description="Canonical URI referencing the persisted artifact payload."
  )
  custom_metadata: dict[str, Any] = Field(
      default_factory=dict,
      description="Optional user-supplied metadata stored with the artifact.",
  )
  create_time: float = Field(
      default_factory=lambda: platform_time.get_time(),
      description=(
          "Unix timestamp (seconds) when the version record was created."
      ),
  )
  mime_type: str | None = Field(
      default=None,
      description=(
          "MIME type when the artifact payload is stored as binary data."
      ),
  )


def ensure_part(artifact: types.Part | dict[str, Any]) -> types.Part:
  """Normalizes an artifact to a ``types.Part`` instance.

  External callers may provide artifacts as
  plain dictionaries with camelCase keys (``inlineData``) instead of properly
  deserialized ``types.Part`` objects.  ``model_validate`` handles both
  camelCase and snake_case dictionaries transparently via Pydantic aliases.

  Args:
    artifact: A ``types.Part`` instance or a dictionary representation.

  Returns:
    A validated ``types.Part`` instance.
  """
  if isinstance(artifact, dict):
    logger.debug("Normalizing artifact dict to types.Part: %s", list(artifact))
    return types.Part.model_validate(artifact)
  return artifact


class BaseArtifactService(ABC):
  """Abstract base class for artifact services.

  Implementations share one behavioral contract, exercised by the shared
  conformance suite:

  * Artifacts are scoped by app, user, and optionally session. The same
    filename in different scopes is independent. ``session_id=None`` addresses
    the user scope shared with the ``user:`` filename prefix.
  * Saving returns the new version, starting at 0 and incrementing by 1 for
    each save. Missing artifacts, missing or out-of-range versions, and
    negative version numbers are reported as ``None`` when loading metadata or
    payloads, and as an empty list when listing versions.
  * Deleting an artifact removes all of its versions and is a no-op when the
    artifact does not exist.
  * Payloads, ``custom_metadata``, MIME types, and display names survive a
    save/load round trip. A part with no payload, or a ``file_data`` without a
    ``file_uri``, raises ``InputValidationError``.
  * ``file_data`` URIs with the ``artifact://`` scheme reference another
    artifact. References are validated on save to stay within the caller's
    app, user, and session scope, and resolved on load up to a bounded depth.
    Self-references and chains past the depth limit raise
    ``InputValidationError``.
  * Flat-namespace backends reject a session ID whose first path segment is
    the reserved value ``user``; backends with separate session and user
    subtrees may accept it. Known divergences from this contract are recorded
    in the conformance registry with a written reason.
  """

  @abstractmethod
  async def save_artifact(
      self,
      *,
      app_name: str,
      user_id: str,
      filename: str,
      artifact: types.Part | dict[str, Any],
      session_id: str | None = None,
      custom_metadata: dict[str, Any] | None = None,
  ) -> int:
    """Saves an artifact to the artifact service storage.

    The artifact is a file identified by the app name, user ID, session ID, and
    filename. After saving the artifact, a revision ID is returned to identify
    the artifact version.

    Args:
      app_name: The app name.
      user_id: The user ID.
      filename: The filename of the artifact.
      artifact: The artifact to save. Accepts a ``types.Part`` instance or a
        plain dictionary (camelCase or snake_case keys) which will be normalized
        via ``ensure_part``. If the artifact consists of ``file_data``, the
        artifact service assumes its content has been uploaded separately, and
        this method will associate the ``file_data`` with the artifact if
        necessary.
      session_id: The session ID. If `None`, the artifact is user-scoped.
        Flat-namespace backends reject a session ID whose first path segment is
        the reserved value ``user``.
      custom_metadata: custom metadata to associate with the artifact.

    Returns:
      The revision ID. The first version of the artifact has a revision ID of 0.
      This is incremented by 1 after each successful save.

    Raises:
      InputValidationError: If the artifact has no payload, a ``file_data``
        part has no ``file_uri``, or an ``artifact://`` reference is malformed
        or escapes the caller's scope.
    """

  @abstractmethod
  async def load_artifact(
      self,
      *,
      app_name: str,
      user_id: str,
      filename: str,
      session_id: str | None = None,
      version: int | None = None,
  ) -> types.Part | None:
    """Gets an artifact from the artifact service storage.

    The artifact is a file identified by the app name, user ID, session ID, and
    filename.

    Args:
      app_name: The app name.
      user_id: The user ID.
      filename: The filename of the artifact.
      session_id: The session ID. If `None`, load the user-scoped artifact.
      version: The version of the artifact. If None, the latest version will be
        returned.

    Returns:
      The artifact or None if the artifact or requested version is not found,
      including when ``version`` is negative. An ``artifact://`` reference is
      resolved to its target.

    Raises:
      InputValidationError: If an ``artifact://`` reference is malformed,
        escapes the caller's scope, points at itself, or exceeds the maximum
        reference depth.
    """

  @abstractmethod
  async def list_artifact_keys(
      self, *, app_name: str, user_id: str, session_id: str | None = None
  ) -> list[str]:
    """Lists all the artifact filenames within a session.

    Args:
        app_name: The name of the application.
        user_id: The ID of the user.
        session_id: The ID of the session.

    Returns:
        A list of artifact filenames. If `session_id` is provided, returns
        both session-scoped and user-scoped artifact filenames. If `session_id`
        is `None`, returns
        user-scoped artifact filenames.

        The list must be complete: anything readable in this scope appears in
        it. Callers use it to decide what may be loaded, so a name it omits is
        treated as out of scope.

        A listed name is not guaranteed to load verbatim: an implementation may
        list a user-scoped artifact under its bare name, which resolves only
        once the `user:` prefix is added back.
    """

  @abstractmethod
  async def delete_artifact(
      self,
      *,
      app_name: str,
      user_id: str,
      filename: str,
      session_id: str | None = None,
  ) -> None:
    """Deletes every version of an artifact.

    Deleting an artifact that does not exist is a no-op.

    Args:
        app_name: The name of the application.
        user_id: The ID of the user.
        filename: The name of the artifact file.
        session_id: The ID of the session. If `None`, delete the user-scoped
          artifact.
    """

  @abstractmethod
  async def list_versions(
      self,
      *,
      app_name: str,
      user_id: str,
      filename: str,
      session_id: str | None = None,
  ) -> list[int]:
    """Lists all versions of an artifact.

    Args:
        app_name: The name of the application.
        user_id: The ID of the user.
        filename: The name of the artifact file.
        session_id: The ID of the session. If `None`, only list the user-scoped
          artifacts versions.

    Returns:
        All available versions of the artifact, in ascending order. Returns an
        empty list if the artifact does not exist.
    """

  @abstractmethod
  async def list_artifact_versions(
      self,
      *,
      app_name: str,
      user_id: str,
      filename: str,
      session_id: str | None = None,
  ) -> list[ArtifactVersion]:
    """Lists all versions and their metadata for a specific artifact.

    Args:
      app_name: The name of the application.
      user_id: The ID of the user.
      filename: The name of the artifact file.
      session_id: The ID of the session. If `None`, lists versions of the
        user-scoped artifact. Otherwise, lists versions of the artifact within
        the specified session.

    Returns:
      A list of ArtifactVersion objects in ascending version order, each
      representing a version of the artifact and its associated metadata.
      Returns an empty list if the artifact does not exist.
    """

  @abstractmethod
  async def get_artifact_version(
      self,
      *,
      app_name: str,
      user_id: str,
      filename: str,
      session_id: str | None = None,
      version: int | None = None,
  ) -> ArtifactVersion | None:
    """Gets the metadata for a specific version of an artifact.

    Args:
      app_name: The name of the application.
      user_id: The ID of the user.
      filename: The name of the artifact file.
      session_id: The ID of the session. If `None`, the artifact will be fetched
        from the user-scoped artifacts. Otherwise, it will be fetched from the
        specified session.
      version: The version number of the artifact to retrieve. If `None`, the
        latest version will be returned.

    Returns:
      An ArtifactVersion object containing the metadata of the specified
      artifact version, or `None` if the artifact or version is not found,
      including when ``version`` is negative.
    """
