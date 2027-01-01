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

import copy
import dataclasses
import logging
from typing import Any
from typing import cast

from google.genai import types
from pydantic import BaseModel
from pydantic import Field
from typing_extensions import override

from . import artifact_util
from ..errors.input_validation_error import InputValidationError
from .base_artifact_service import ArtifactVersion
from .base_artifact_service import BaseArtifactService
from .base_artifact_service import ensure_part

logger = logging.getLogger("google_adk." + __name__)


def _encode_segment(value: str) -> str:
  """Escapes ``%`` and ``/`` so a scope identifier is one storage-key segment.

  Identifiers may contain ``/`` by design, so joining them raw lets distinct
  scopes share a key. Only ``%`` and ``/`` are escaped, so the key of an
  identifier without either is unchanged.
  """
  return value.replace("%", "%25").replace("/", "%2F")


@dataclasses.dataclass
class _ArtifactEntry:
  """Represents a single version of an artifact stored in memory.

  Attributes:
    data: The actual data of the artifact.
    artifact_version: Metadata about this specific version of the artifact.
  """

  data: types.Part
  artifact_version: ArtifactVersion


class InMemoryArtifactService(BaseArtifactService, BaseModel):
  """An in-memory implementation of the artifact service.

  It is not suitable for multi-threaded production environments. Use it for
  testing and development only.
  """

  artifacts: dict[str, list[_ArtifactEntry]] = Field(default_factory=dict)

  def _file_has_user_namespace(self, filename: str) -> bool:
    """Checks if the filename has a user namespace.

    Args:
        filename: The filename to check.

    Returns:
        True if the filename has a user namespace (starts with "user:"),
        False otherwise.
    """
    return filename.startswith("user:")

  def _artifact_path(
      self,
      app_name: str,
      user_id: str,
      filename: str,
      session_id: str | None,
  ) -> str:
    """Constructs the artifact path.

    Args:
        app_name: The name of the application.
        user_id: The ID of the user.
        filename: The name of the artifact file.
        session_id: The ID of the session.

    Returns:
        The constructed artifact path.
    """
    artifact_util.validate_path_segment(app_name, "app_name")
    artifact_util.validate_path_segment(user_id, "user_id")
    scope = f"{_encode_segment(app_name)}/{_encode_segment(user_id)}"
    if self._file_has_user_namespace(filename) or session_id is None:
      if not self._file_has_user_namespace(filename):
        filename = f"user:{filename}"
      return f"{scope}/user/{filename}"

    artifact_util.validate_path_segment(session_id, "session_id")
    return f"{scope}/{_encode_segment(session_id)}/{filename}"

  @override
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
    if session_id is None:
      # No session means the user-scoped namespace.
      if not self._file_has_user_namespace(filename):
        filename = f"user:{filename}"
    elif not self._file_has_user_namespace(filename):
      artifact_util._validate_session_id_for_flat_storage(session_id)
    artifact = ensure_part(artifact).model_copy(deep=True)
    path = self._artifact_path(app_name, user_id, filename, session_id)
    version = len(self.artifacts.get(path, []))
    if self._file_has_user_namespace(filename):
      canonical_uri = f"memory://apps/{app_name}/users/{user_id}/artifacts/{filename}/versions/{version}"
    else:
      canonical_uri = f"memory://apps/{app_name}/users/{user_id}/sessions/{session_id}/artifacts/{filename}/versions/{version}"

    artifact_version = ArtifactVersion(
        version=version,
        canonical_uri=canonical_uri,
    )
    if custom_metadata:
      artifact_version.custom_metadata = copy.deepcopy(custom_metadata)

    if artifact.inline_data is not None:
      if artifact.inline_data.data is None:
        raise InputValidationError("Artifact inline_data must contain data.")
      artifact_version.mime_type = artifact.inline_data.mime_type
    elif artifact.text is not None:
      artifact_version.mime_type = "text/plain"
    elif (file_data := artifact.file_data) is not None:
      if not file_data.file_uri:
        raise InputValidationError("Artifact file_data must have a file_uri.")
      if artifact_util.is_artifact_ref(artifact):
        parsed_uri = artifact_util.parse_artifact_uri(
            cast(str, file_data.file_uri)
        )
        if not parsed_uri:
          raise InputValidationError(
              f"Invalid artifact reference URI: {file_data.file_uri}"
          )
        artifact_util.validate_artifact_reference_scope(
            app_name=app_name,
            user_id=user_id,
            session_id=session_id,
            parsed_uri=parsed_uri,
        )
        # If it's a valid artifact URI, we store the artifact part as-is.
        # And we don't know the mime type until we load it.
      else:
        artifact_version.mime_type = file_data.mime_type
    else:
      raise InputValidationError("Not supported artifact type.")

    self.artifacts.setdefault(path, []).append(
        _ArtifactEntry(data=artifact, artifact_version=artifact_version)
    )
    return version

  @override
  async def load_artifact(
      self,
      *,
      app_name: str,
      user_id: str,
      filename: str,
      session_id: str | None = None,
      version: int | None = None,
  ) -> types.Part | None:
    return await self._load_artifact(
        app_name=app_name,
        user_id=user_id,
        filename=filename,
        session_id=session_id,
        version=version,
        remaining_depth=artifact_util._MAX_ARTIFACT_REFERENCE_DEPTH,
    )

  async def _load_artifact(
      self,
      *,
      app_name: str,
      user_id: str,
      filename: str,
      session_id: str | None,
      version: int | None,
      remaining_depth: int,
  ) -> types.Part | None:
    """Loads an artifact, following at most `remaining_depth` references."""
    path = self._artifact_path(app_name, user_id, filename, session_id)
    versions = self.artifacts.get(path)
    if not versions:
      return None
    if version is None:
      artifact_entry = versions[-1]
    elif 0 <= version < len(versions):
      artifact_entry = versions[version]
    else:
      return None

    if artifact_entry is None:
      return None

    # Resolve artifact reference if needed.
    artifact_data = artifact_entry.data
    if artifact_util.is_artifact_ref(artifact_data):
      file_data = artifact_data.file_data
      assert file_data is not None
      parsed_uri = artifact_util.resolve_artifact_reference(
          file_uri=cast(str, file_data.file_uri),
          app_name=app_name,
          user_id=user_id,
          session_id=session_id,
          remaining_depth=remaining_depth,
      )
      return await self._load_artifact(
          app_name=parsed_uri.app_name,
          user_id=parsed_uri.user_id,
          filename=parsed_uri.filename,
          session_id=parsed_uri.session_id,
          version=parsed_uri.version,
          remaining_depth=remaining_depth - 1,
      )

    if artifact_data == types.Part() or artifact_util._is_rewind_tombstone(
        artifact_data
    ):
      return None
    return artifact_data.model_copy(deep=True)

  @override
  async def list_artifact_keys(
      self, *, app_name: str, user_id: str, session_id: str | None = None
  ) -> list[str]:
    artifact_util.validate_path_segment(app_name, "app_name")
    artifact_util.validate_path_segment(user_id, "user_id")
    if session_id is not None:
      artifact_util.validate_path_segment(session_id, "session_id")
    scope = f"{_encode_segment(app_name)}/{_encode_segment(user_id)}"
    usernamespace_prefix = f"{scope}/user/"
    session_prefix = (
        f"{scope}/{_encode_segment(session_id)}/" if session_id else None
    )
    filenames = []
    for path in self.artifacts:
      if session_prefix and path.startswith(session_prefix):
        filename = path.removeprefix(session_prefix)
        filenames.append(filename)
      elif path.startswith(usernamespace_prefix):
        filename = path.removeprefix(usernamespace_prefix)
        filenames.append(filename)
    return sorted(filenames)

  @override
  async def delete_artifact(
      self,
      *,
      app_name: str,
      user_id: str,
      filename: str,
      session_id: str | None = None,
  ) -> None:
    path = self._artifact_path(app_name, user_id, filename, session_id)
    if not self.artifacts.get(path):
      return None
    self.artifacts.pop(path, None)

  @override
  async def list_versions(
      self,
      *,
      app_name: str,
      user_id: str,
      filename: str,
      session_id: str | None = None,
  ) -> list[int]:
    path = self._artifact_path(app_name, user_id, filename, session_id)
    versions = self.artifacts.get(path)
    if not versions:
      return []
    return list(range(len(versions)))

  @override
  async def list_artifact_versions(
      self,
      *,
      app_name: str,
      user_id: str,
      filename: str,
      session_id: str | None = None,
  ) -> list[ArtifactVersion]:
    path = self._artifact_path(app_name, user_id, filename, session_id)
    entries = self.artifacts.get(path)
    if not entries:
      return []
    return [entry.artifact_version.model_copy(deep=True) for entry in entries]

  @override
  async def get_artifact_version(
      self,
      *,
      app_name: str,
      user_id: str,
      filename: str,
      session_id: str | None = None,
      version: int | None = None,
  ) -> ArtifactVersion | None:
    path = self._artifact_path(app_name, user_id, filename, session_id)
    entries = self.artifacts.get(path)
    if not entries:
      return None

    if version is None:
      return entries[-1].artifact_version.model_copy(deep=True)
    if 0 <= version < len(entries):
      return entries[version].artifact_version.model_copy(deep=True)
    return None
