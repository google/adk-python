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

"""Artifact service backed by an fsspec filesystem."""

from __future__ import annotations

import asyncio
import calendar
from collections.abc import Iterator
from collections.abc import Mapping
import datetime
import errno
import logging
import mimetypes
from typing import Any
from typing import Literal
from typing import TYPE_CHECKING
import urllib.parse

from google.genai import types
from typing_extensions import override

from ...artifacts import artifact_util
from ...artifacts.base_artifact_service import ArtifactVersion
from ...artifacts.base_artifact_service import BaseArtifactService
from ...artifacts.base_artifact_service import ensure_part
from ...errors.input_validation_error import InputValidationError
from ...features._feature_decorator import experimental
from ...features._feature_registry import FeatureName
from ...platform import time as platform_time
from ._backends import _ADK_DISPLAY_NAME_METADATA_KEY
from ._backends import _ADK_FILE_MIME_TYPE_METADATA_KEY
from ._backends import _ADK_FILE_URI_METADATA_KEY
from ._backends import _ADK_IS_TEXT_METADATA_KEY
from ._backends import _BackendAdapter
from ._backends import _DEFAULT_MIME_TYPE
from ._backends import _fs_protocols
from ._backends import _ObjectMetadata
from ._backends import _user_metadata

if TYPE_CHECKING:
  import fsspec

logger = logging.getLogger("google_adk." + __name__)

_USER_NAMESPACE_PREFIX = "user:"
_USER_NAMESPACE_SEGMENT = "user"
_MAX_SAVE_VERSION_ATTEMPTS = 10
# Backends with real directories, where a version file and a nested artifact's
# directory can share a path. Object stores are flat: "a/0" can be an object
# and a prefix at once.
_HIERARCHICAL_PROTOCOLS = frozenset({"file", "local", "memory"})
# GcsArtifactService.get_signed_url's default.
_DEFAULT_SIGNED_URL_EXPIRATION = datetime.timedelta(hours=1)


def _file_has_user_namespace(filename: str) -> bool:
  """Returns True when ``filename`` uses the ``user:`` cross-session scope."""
  return filename.startswith(_USER_NAMESPACE_PREFIX)


def _validate_filename(filename: str) -> None:
  """Rejects filenames that could escape their artifact prefix.

  Unlike ``artifact_util.validate_path_segment``, nested names may contain
  reserved words such as ``versions`` (``docs/versions/v2.md``), because
  GcsArtifactService accepts them and Fsspec must be able to read them back.

  Args:
    filename: The caller-supplied filename, optionally prefixed with ``user:``.

  Raises:
    InputValidationError: If the name (after any ``user:`` prefix) is empty,
      contains null bytes, is absolute or drive-qualified, or contains empty,
      ``.``, or ``..`` segments.
  """
  name = (
      filename[len(_USER_NAMESPACE_PREFIX) :]
      if _file_has_user_namespace(filename)
      else filename
  )
  if not name:
    raise InputValidationError("filename must not be empty.")
  if "\x00" in name:
    raise InputValidationError("filename must not contain null bytes.")
  if name.startswith(("/", "\\")) or artifact_util._is_drive_qualified(name):
    raise InputValidationError(
        f"filename {filename!r} must be a relative path."
    )
  if {"", ".", ".."} & set(name.replace("\\", "/").split("/")):
    raise InputValidationError(
        f"filename {filename!r} must not contain empty or traversal segments."
    )


def _parse_version(suffix: str) -> int | None:
  """Returns ``suffix`` as a version number, or None if it is not one.

  Like GcsArtifactService, only plain ASCII digits are accepted, so values
  ``int()`` would tolerate (``+1``, `` 1``, ``1_0``, non-ASCII digits) are
  skipped. Zero-padded values (``01``), which GcsArtifactService never writes,
  are also rejected so they cannot alias canonical versions.
  """
  if not (suffix.isascii() and suffix.isdigit()):
    return None
  if len(suffix) > 1 and suffix.startswith("0"):
    return None
  return int(suffix)


def _guess_mime(filename: str) -> str:
  """Best-effort MIME type from ``filename`` with octet-stream fallback."""
  if _file_has_user_namespace(filename):
    filename = filename[len(_USER_NAMESPACE_PREFIX) :]
  guessed, _ = mimetypes.guess_type(filename)
  return guessed or _DEFAULT_MIME_TYPE


def _expiration_seconds(
    expiration: datetime.datetime | datetime.timedelta | int | None,
    signing_version: str | None,
) -> int:
  """Returns how many seconds from now a signed URL stays valid.

  Reads ``expiration`` like ``Blob.generate_signed_url``, which
  ``GcsArtifactService.get_signed_url`` calls. A ``timedelta`` is a duration
  and a ``datetime`` is a point in time, in UTC when it has no time zone. An
  ``int`` is a Unix timestamp, or a duration in seconds with V4 signing.
  ``None`` means one hour.

  Raises:
    TypeError: If ``expiration`` has another type.
    ValueError: If the URL would already be expired, such as when an ``int``
      meant as seconds is read as a Unix timestamp.
  """
  if expiration is None:
    expiration = _DEFAULT_SIGNED_URL_EXPIRATION
  if isinstance(expiration, datetime.timedelta):
    seconds = int(expiration.total_seconds())
  elif isinstance(expiration, datetime.datetime):
    # ``utctimetuple`` keeps a naive datetime as is, so it is read as UTC.
    seconds = int(
        calendar.timegm(expiration.utctimetuple()) - platform_time.get_time()
    )
  elif not isinstance(expiration, int):
    raise TypeError(
        "expiration must be a datetime, timedelta or int, not"
        f" {type(expiration).__name__}."
    )
  elif signing_version == "v4":
    seconds = expiration
  else:
    seconds = int(expiration - platform_time.get_time())
  if seconds <= 0:
    raise ValueError(
        f"expiration {expiration!r} is not in the future. An int is a Unix"
        " timestamp unless signing_version is 'v4'. Pass a timedelta for a"
        " duration."
    )
  return seconds


@experimental(FeatureName.FSSPEC_ARTIFACT_SERVICE)
class FsspecArtifactService(BaseArtifactService):
  """Artifact service backed by any ``fsspec``-compatible filesystem.

  Uses the same object layout and custom metadata keys as
  ``GcsArtifactService``::

      {root}/{app_name}/{user_id}/{session_id}/{filename}/{version}
      {root}/{app_name}/{user_id}/user/{filename}/{version}

  On GCS (``gcsfs``, including standard, hierarchical-namespace, and Rapid
  buckets), object ``contentType`` and custom ``metadata`` are persisted on
  save and restored on read, maintaining full payload and metadata parity with
  ``GcsArtifactService``. Filesystems without custom object metadata
  (``file://``, ``memory://``) persist raw ``inline_data`` payload bytes and
  fall back to a MIME type guessed from the filename on read: ``text`` parts,
  ``file_data`` URI references, and non-empty ``custom_metadata`` are rejected
  with ``InputValidationError``, ``inline_data.display_name`` is not persisted,
  and empty (``0``-byte) payloads with no stored content type load as ``None``
  so session-rewind tombstones work without object metadata. On the ``file``,
  ``local`` and ``memory`` protocols, an artifact cannot share a prefix with a
  nested artifact whose next path segment is a numeric version (for example
  ``report`` and ``report/0``), because the version file and the nested
  directory map to the same path; conflicting saves raise
  ``InputValidationError``. Other hierarchical backends (such as ``sftp`` and
  ``hdfs``) skip this check and surface the raw filesystem error.

  S3 (``s3fs``) also stores content type and custom metadata. Its
  ``custom_metadata`` keys come back lowercased with ``_`` turned into ``-``.
  ``custom_metadata`` keys must be HTTP header names, and caller keys that S3
  would read back as ADK's own keys or as each other are rejected.

  Azure (``adlfs``) also stores content type and custom metadata. Its
  ``custom_metadata`` keys must be C# identifiers that stay distinct and do not
  match ADK's or adlfs's own keys when case is ignored. On both stores, values
  must be printable ASCII without spaces at either end.

  Like ``GcsArtifactService``, the service also offers ``get_authenticated_url``
  on GCS and ``get_signed_url`` on GCS, S3 and Azure. These are not part of
  ``BaseArtifactService``.

  Requires ``fsspec`` (``pip install "google-adk[fsspec]"``) and the backend
  implementation for the target storage protocol, such as ``gcsfs`` for
  ``gs://``, ``s3fs`` for ``s3://``, or ``adlfs`` for ``abfs://``, which the
  user installs separately. Neither is installed by default with
  ``google-adk``.

  Args:
    base_url: Root URL for artifacts, e.g. ``"gs://my-bucket/prefix"``,
      ``"memory://test-root"``, or ``"file:///tmp/artifacts"``.
    fs: Optional pre-configured, synchronous ``fsspec.AbstractFileSystem``. When
      supplied, ``base_url`` only determines the root path on ``fs`` and its
      protocol (if any) must be one ``fs`` handles.
    **storage_options: Keyword arguments forwarded to ``fsspec.core.url_to_fs``
      when ``fs`` is not provided. ``use_listings_cache`` defaults to ``False``
      so directory listings reflect external mutations immediately.

  Raises:
    ImportError: If the ``fsspec`` package is not installed.
    ValueError: If ``base_url`` is empty, ``fs`` is combined with
      ``storage_options``, ``fs`` does not handle the ``base_url`` protocol, or
      ``fs`` was created with ``asynchronous=True``.
  """

  def __init__(
      self,
      base_url: str,
      *,
      fs: fsspec.AbstractFileSystem | None = None,
      **storage_options: Any,
  ) -> None:
    try:
      import fsspec  # pylint: disable=g-import-not-at-top,redefined-outer-name
    except ImportError as e:
      raise ImportError(
          "The fsspec package is required to use FsspecArtifactService."
          ' Install it with `pip install "google-adk[fsspec]"` (plus the'
          " backend for your storage protocol, e.g. `pip install gcsfs` for"
          " `gs://`)."
      ) from e

    if not base_url or not isinstance(base_url, str):
      raise ValueError("base_url must be a non-empty string.")

    protocol, _ = fsspec.core.split_protocol(base_url)
    if fs is None:
      storage_options.setdefault("use_listings_cache", False)
      fs, root = fsspec.core.url_to_fs(base_url, **storage_options)
    else:
      if storage_options:
        raise ValueError("storage_options cannot be combined with fs.")
      if protocol is not None and protocol not in _fs_protocols(fs):
        raise ValueError(
            f"base_url protocol {protocol!r} is not handled by the provided fs"
            f" (protocols: {_fs_protocols(fs)})."
        )
      root = fs._strip_protocol(base_url)
    if fs.async_impl and getattr(fs, "asynchronous", False):
      raise ValueError(
          "fs must be synchronous; create it without asynchronous=True."
      )

    self._fs: fsspec.AbstractFileSystem = fs
    self._scheme: str | None = protocol
    # Keep the root exactly as the filesystem normalizes it: object stores
    # return "bucket/prefix" while POSIX-like filesystems (file, sftp, hdfs)
    # return an absolute "/path" whose leading slash is significant. A bare
    # "/" root becomes "" so that joined paths stay absolute ("/app/...").
    self._root: str = str(root).rstrip("/")
    self._backend_adapter: _BackendAdapter = _BackendAdapter.for_filesystem(fs)
    self._hierarchical: bool = not _HIERARCHICAL_PROTOCOLS.isdisjoint(
        _fs_protocols(fs)
    )

  def _canonical_uri(self, key: str) -> str:
    """Returns the canonical URI for ``key``, preserving ``base_url`` scheme."""
    uri = str(self._fs.unstrip_protocol(key))
    scheme, _, rest = uri.partition("://")
    effective_scheme = self._scheme or scheme
    if effective_scheme == "file" and artifact_util._is_drive_qualified(rest):
      rest = f"/{rest}"
    return f"{effective_scheme}://{rest}"

  def _path(self, *parts: str) -> str:
    """Joins ``parts`` under the root."""
    return "/".join((self._root, *parts))

  def _scope_path(
      self,
      app_name: str,
      user_id: str,
      session_id: str | None,
      filename: str,
  ) -> str:
    """Returns the session or user scope path that holds ``filename``."""
    if _file_has_user_namespace(filename):
      return self._path(app_name, user_id, _USER_NAMESPACE_SEGMENT)
    if session_id is None:
      raise InputValidationError(
          "Session ID must be provided for session-scoped artifacts."
      )
    artifact_util.validate_path_segment(session_id, "session_id")
    return self._path(app_name, user_id, session_id)

  def _artifact_path(
      self,
      app_name: str,
      user_id: str,
      session_id: str | None,
      filename: str,
  ) -> str:
    """Validates inputs and returns the path under which versions live."""
    artifact_util.validate_path_segment(app_name, "app_name")
    artifact_util.validate_path_segment(user_id, "user_id")
    _validate_filename(filename)
    scope = self._scope_path(app_name, user_id, session_id, filename)
    return f"{scope}/{filename}"

  def _path_type(self, path: str) -> str | None:
    """Returns the fsspec entry type for ``path``, or ``None`` if absent."""
    self._fs.invalidate_cache(path)
    try:
      info = self._fs.info(path)
    except (FileNotFoundError, NotADirectoryError):
      return None
    return str(info.get("type", "file"))

  def _artifact_ancestors(
      self, artifact_path: str, filename: str
  ) -> Iterator[str]:
    """Yields ``artifact_path`` and its filename ancestors, deepest first."""
    scope = artifact_path.removesuffix(f"/{filename}")
    scope_prefix = str(self._fs._strip_protocol(scope)).rstrip("/") + "/"
    path = str(self._fs._strip_protocol(artifact_path)).rstrip("/")
    while path.startswith(scope_prefix) and len(path) > len(scope_prefix):
      yield path
      path, _, _ = path.rpartition("/")

  def _has_file_ancestor(self, artifact_path: str, filename: str) -> bool:
    """Returns True if ``artifact_path`` or a filename ancestor is a file."""
    return any(
        self._path_type(path) == "file"
        for path in self._artifact_ancestors(artifact_path, filename)
    )

  def _find_detail(self, path: str) -> dict[str, Mapping[str, Any]]:
    """Returns file detail mappings under ``path``, keyed by relative path."""
    prefix = self._fs._strip_protocol(path) + "/"
    self._fs.invalidate_cache(path)
    try:
      detail = self._backend_adapter.find_detail(prefix)
    except (FileNotFoundError, NotADirectoryError):
      return {}
    return {
        stripped[len(prefix) :]: info
        for name, info in detail.items()
        if info.get("type", "file") == "file"
        and (stripped := self._fs._strip_protocol(name)).startswith(prefix)
    }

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
    return await asyncio.to_thread(
        self._save_artifact,
        app_name,
        user_id,
        session_id,
        filename,
        artifact,
        custom_metadata,
    )

  def _save_artifact(
      self,
      app_name: str,
      user_id: str,
      session_id: str | None,
      filename: str,
      artifact: types.Part | dict[str, Any],
      custom_metadata: dict[str, Any] | None,
  ) -> int:
    artifact_path = self._artifact_path(app_name, user_id, session_id, filename)
    if session_id is not None and not _file_has_user_namespace(filename):
      artifact_util._validate_session_id_for_flat_storage(session_id)

    part = ensure_part(artifact)
    blob_metadata = {
        k: str(v) for k, v in _user_metadata(custom_metadata).items()
    }

    data: bytes
    content_type: str | None
    if part.inline_data is not None:
      if part.inline_data.data is None:
        raise InputValidationError("Artifact inline_data must contain data.")
      if blob_metadata and not self._backend_adapter.stores_custom_metadata:
        raise InputValidationError(
            "Saving custom_metadata requires a filesystem backend that persists"
            " custom object metadata (such as gs://, s3:// or abfs://)."
        )
      data = part.inline_data.data
      content_type = part.inline_data.mime_type
      if part.inline_data.display_name:
        blob_metadata[_ADK_DISPLAY_NAME_METADATA_KEY] = (
            part.inline_data.display_name
        )
    elif part.text is not None:
      if not self._backend_adapter.stores_custom_metadata:
        raise InputValidationError(
            "Saving text artifacts requires a filesystem backend that persists"
            " custom object metadata (such as gs://, s3:// or abfs://)."
        )
      data = part.text.encode("utf-8")
      content_type = "text/plain"
      blob_metadata[_ADK_IS_TEXT_METADATA_KEY] = "true"
    elif part.file_data is not None:
      file_uri = part.file_data.file_uri
      if not file_uri:
        raise InputValidationError("Artifact file_data must have a file_uri.")
      if not self._backend_adapter.stores_custom_metadata:
        raise InputValidationError(
            "Saving file_data URI references requires a filesystem backend that"
            " persists custom object metadata (such as gs://, s3:// or"
            " abfs://)."
        )
      if artifact_util.is_artifact_ref(part):
        parsed_uri = artifact_util.parse_artifact_uri(file_uri)
        if not parsed_uri:
          raise InputValidationError(
              f"Invalid artifact reference URI: {file_uri}"
          )
        artifact_util.validate_artifact_reference_scope(
            app_name=app_name,
            user_id=user_id,
            session_id=session_id,
            parsed_uri=parsed_uri,
        )
      blob_metadata[_ADK_FILE_URI_METADATA_KEY] = file_uri
      if part.file_data.mime_type:
        blob_metadata[_ADK_FILE_MIME_TYPE_METADATA_KEY] = (
            part.file_data.mime_type
        )
      if part.file_data.display_name:
        blob_metadata[_ADK_DISPLAY_NAME_METADATA_KEY] = (
            part.file_data.display_name
        )
      data = b""
      content_type = part.file_data.mime_type or None
    else:
      raise InputValidationError(
          "Artifact must have either inline_data, text, or file_data."
      )

    versions = self._versions_under(artifact_path)
    version = 0 if not versions else max(versions) + 1

    # Listing versions does not reserve one, so a concurrent save can choose the
    # same number. ``create_object`` is exclusive, so on FileExistsError,
    # advance and retry.
    attempts_left = _MAX_SAVE_VERSION_ATTEMPTS
    while True:
      key = f"{artifact_path}/{version}"
      try:
        self._backend_adapter.create_object(
            key, data, content_type=content_type, metadata=blob_metadata
        )
      except (
          FileExistsError,
          IsADirectoryError,
          NotADirectoryError,
          PermissionError,
      ) as exc:
        if self._hierarchical:
          if self._path_type(key) == "directory":
            raise InputValidationError(
                f"Artifact name {filename!r} conflicts with an existing nested"
                " artifact on this filesystem."
            ) from exc
          if self._has_file_ancestor(artifact_path, filename):
            raise InputValidationError(
                f"Artifact name {filename!r} conflicts with an existing"
                " artifact on this filesystem."
            ) from exc
        if not isinstance(exc, FileExistsError):
          raise
        attempts_left -= 1
        if not attempts_left:
          raise
        version += 1
        continue
      except OSError as exc:
        # A concurrent delete_artifact may prune the empty artifact directory
        # between makedirs() and open(key, "xb") (raising FileNotFoundError on
        # Linux or EINVAL on macOS). Retry if the parent directory disappeared
        # (or was concurrently recreated as a directory). Windows also raises
        # FileNotFoundError when an ancestor is a file, so check that first.
        if not self._hierarchical or not (
            isinstance(exc, FileNotFoundError)
            or exc.errno in (errno.ENOENT, errno.EINVAL)
        ):
          raise
        if self._has_file_ancestor(artifact_path, filename):
          raise InputValidationError(
              f"Artifact name {filename!r} conflicts with an existing"
              " artifact on this filesystem."
          ) from exc
        if self._path_type(artifact_path) not in (None, "directory"):
          raise
        attempts_left -= 1
        if not attempts_left:
          raise
        continue
      self._fs.invalidate_cache(artifact_path)
      self._fs.invalidate_cache(key)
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
    return await asyncio.to_thread(
        self._load_artifact,
        app_name,
        user_id,
        session_id,
        filename,
        version,
    )

  def _load_artifact(
      self,
      app_name: str,
      user_id: str,
      session_id: str | None,
      filename: str,
      version: int | None,
      *,
      max_depth: int = artifact_util._MAX_ARTIFACT_REFERENCE_DEPTH,
  ) -> types.Part | None:
    artifact_path = self._artifact_path(app_name, user_id, session_id, filename)
    version_entry = self._read_version(artifact_path, version)
    if version_entry is None:
      return None
    _, key, metadata = version_entry

    file_uri = metadata.file_uri
    if file_uri:
      if file_uri.startswith("artifact://"):
        parsed_uri = artifact_util.resolve_artifact_reference(
            file_uri=file_uri,
            app_name=app_name,
            user_id=user_id,
            session_id=session_id,
            remaining_depth=max_depth,
        )
        return self._load_artifact(
            parsed_uri.app_name,
            parsed_uri.user_id,
            parsed_uri.session_id,
            parsed_uri.filename,
            parsed_uri.version,
            max_depth=max_depth - 1,
        )
      return types.Part(
          file_data=types.FileData(
              file_uri=file_uri,
              mime_type=metadata.file_mime_type or metadata.content_type,
              display_name=metadata.display_name,
          )
      )

    try:
      data = self._fs.cat_file(key)
    except (FileNotFoundError, NotADirectoryError):
      # Deleted between info() and cat_file().
      return None
    if metadata.is_text:
      return types.Part(text=data.decode("utf-8"))
    artifact = types.Part(
        inline_data=types.Blob(
            data=data,
            mime_type=metadata.content_type or _guess_mime(filename),
            display_name=metadata.display_name,
        )
    )
    # A session rewind removes an artifact by saving a marker part as its
    # newest version; like every other artifact service, load it as absent.
    # Backends without custom object metadata cannot persist the marker's
    # octet-stream content type, so an empty payload with no stored content
    # type is also treated as a tombstone there.
    if artifact_util._is_rewind_tombstone(artifact) or (
        not self._backend_adapter.stores_custom_metadata
        and not data
        and metadata.content_type is None
    ):
      return None
    return artifact

  @override
  async def list_artifact_keys(
      self,
      *,
      app_name: str,
      user_id: str,
      session_id: str | None = None,
  ) -> list[str]:
    return await asyncio.to_thread(
        self._list_artifact_keys, app_name, user_id, session_id
    )

  def _list_artifact_keys(
      self,
      app_name: str,
      user_id: str,
      session_id: str | None,
  ) -> list[str]:
    artifact_util.validate_path_segment(app_name, "app_name")
    artifact_util.validate_path_segment(user_id, "user_id")
    scopes = [self._path(app_name, user_id, _USER_NAMESPACE_SEGMENT)]
    if session_id is not None:
      artifact_util.validate_path_segment(session_id, "session_id")
      scopes.append(self._path(app_name, user_id, session_id))

    filenames: set[str] = set()
    for scope in scopes:
      for path in self._find_detail(scope):
        filename, _, suffix = path.rpartition("/")
        if filename and _parse_version(suffix) is not None:
          filenames.add(filename)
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
    await asyncio.to_thread(
        self._delete_artifact, app_name, user_id, session_id, filename
    )

  def _prune_empty_dirs(self, artifact_path: str, filename: str) -> None:
    """Removes empty directories a delete leaves on hierarchical filesystems."""
    for path in self._artifact_ancestors(artifact_path, filename):
      try:
        self._fs.rmdir(path)
      except (NotImplementedError, OSError):
        break
      self._fs.invalidate_cache(path)

  def _delete_artifact(
      self,
      app_name: str,
      user_id: str,
      session_id: str | None,
      filename: str,
  ) -> None:
    artifact_path = self._artifact_path(app_name, user_id, session_id, filename)
    for version in self._versions_under(artifact_path):
      key = f"{artifact_path}/{version}"
      try:
        self._fs.rm_file(key)
      except (FileNotFoundError, NotADirectoryError):
        pass
      self._fs.invalidate_cache(key)
    if self._hierarchical:
      self._prune_empty_dirs(artifact_path, filename)
    self._fs.invalidate_cache(artifact_path)

  @override
  async def list_versions(
      self,
      *,
      app_name: str,
      user_id: str,
      filename: str,
      session_id: str | None = None,
  ) -> list[int]:
    return await asyncio.to_thread(
        self._list_versions, app_name, user_id, session_id, filename
    )

  def _list_versions(
      self,
      app_name: str,
      user_id: str,
      session_id: str | None,
      filename: str,
  ) -> list[int]:
    return self._versions_under(
        self._artifact_path(app_name, user_id, session_id, filename)
    )

  def _versions_under(self, artifact_path: str) -> list[int]:
    """Returns the sorted versions stored directly under ``artifact_path``.

    Nested artifacts share the prefix (``a/3`` vs. ``a/b/3``), so only paths of
    the exact form ``{artifact_path}/{version}`` count.
    """
    versions = []
    for suffix in self._find_detail(artifact_path):
      version = None if "/" in suffix else _parse_version(suffix)
      if version is None:
        logger.debug("Skipping %s/%s: not a version.", artifact_path, suffix)
        continue
      versions.append(version)
    return sorted(versions)

  def _read_version(
      self, artifact_path: str, version: int | None
  ) -> tuple[int, str, _ObjectMetadata] | None:
    """Resolves ``version`` under ``artifact_path`` and reads its metadata.

    ``None`` picks the latest version. Returns ``(version, key, metadata)``, or
    None if there are no versions, ``version`` is negative, or the version
    object does not exist.
    """
    if version is None:
      versions = self._versions_under(artifact_path)
      if not versions:
        return None
      version = max(versions)
    elif version < 0:
      return None
    key = f"{artifact_path}/{version}"
    metadata = self._backend_adapter.read_metadata(key)
    if metadata is None:
      return None
    return version, key, metadata

  def _build_artifact_version(
      self,
      version: int,
      key: str,
      filename: str,
      metadata: _ObjectMetadata,
  ) -> ArtifactVersion:
    """Constructs an ``ArtifactVersion`` from normalized object metadata."""
    if metadata.file_uri:
      mime_type = metadata.file_mime_type or metadata.content_type
    else:
      mime_type = metadata.content_type or _guess_mime(filename)
    return ArtifactVersion(
        version=version,
        canonical_uri=self._canonical_uri(key),
        create_time=metadata.create_time,
        mime_type=mime_type,
        custom_metadata=metadata.user_metadata,
    )

  @override
  async def list_artifact_versions(
      self,
      *,
      app_name: str,
      user_id: str,
      filename: str,
      session_id: str | None = None,
  ) -> list[ArtifactVersion]:
    return await asyncio.to_thread(
        self._list_artifact_versions, app_name, user_id, session_id, filename
    )

  def _list_artifact_versions(
      self,
      app_name: str,
      user_id: str,
      session_id: str | None,
      filename: str,
  ) -> list[ArtifactVersion]:
    artifact_path = self._artifact_path(app_name, user_id, session_id, filename)
    entries: dict[str, Mapping[str, Any]] = {}
    versions: dict[str, int] = {}
    for suffix, info in self._find_detail(artifact_path).items():
      version = None if "/" in suffix else _parse_version(suffix)
      if version is not None:
        key = f"{artifact_path}/{version}"
        entries[key] = info
        versions[key] = version
    listed = self._backend_adapter.read_listing_metadata(entries)
    artifact_versions = [
        self._build_artifact_version(versions[key], key, filename, metadata)
        for key, metadata in listed.items()
    ]
    artifact_versions.sort(key=lambda av: av.version)
    return artifact_versions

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
    return await asyncio.to_thread(
        self._get_artifact_version,
        app_name,
        user_id,
        session_id,
        filename,
        version,
    )

  def _get_artifact_version(
      self,
      app_name: str,
      user_id: str,
      session_id: str | None,
      filename: str,
      version: int | None,
  ) -> ArtifactVersion | None:
    artifact_path = self._artifact_path(app_name, user_id, session_id, filename)
    version_entry = self._read_version(artifact_path, version)
    if version_entry is None:
      return None
    version, key, metadata = version_entry
    return self._build_artifact_version(version, key, filename, metadata)

  async def get_authenticated_url(
      self,
      *,
      app_name: str,
      user_id: str,
      filename: str,
      session_id: str | None = None,
      version: int | None = None,
  ) -> str | None:
    """Returns a browser URL for an artifact that needs the viewer's sign-in.

    Matches ``GcsArtifactService.get_authenticated_url``. The URL opens the
    object for a viewer signed in with a Google account that can read it.

    Args:
      app_name: The name of the application.
      user_id: The ID of the user who owns the artifact.
      filename: The name of the artifact file.
      session_id: The ID of the session (ignored for user-namespaced files).
      version: The version of the artifact. If None, the latest version is used.

    Returns:
      The URL (``https://storage.cloud.google.com/...``), or None if the
      artifact or version does not exist or the artifact refers to an
      external ``file_data`` URI.

    Raises:
      NotImplementedError: If the backend is not GCS. S3 and Azure have no
        object URL that the viewer's own sign-in authorizes. Use
        ``get_signed_url`` there.
    """
    url_base = self._backend_adapter.authenticated_url_base
    if url_base is None:
      raise NotImplementedError(
          "get_authenticated_url is only supported on gs://, not"
          f" {_fs_protocols(self._fs)[0]}://. Use get_signed_url instead."
      )
    key = await asyncio.to_thread(
        self._resolve_url_key,
        app_name,
        user_id,
        session_id,
        filename,
        version,
    )
    if key is None:
      return None
    return url_base + urllib.parse.quote(key, safe="/")

  async def get_signed_url(
      self,
      *,
      app_name: str,
      user_id: str,
      filename: str,
      session_id: str | None = None,
      version: int | None = None,
      expiration: datetime.datetime | datetime.timedelta | int | None = None,
      method: str = "GET",
      signing_version: Literal["v2", "v4"] | None = None,
      **kwargs: Any,
  ) -> str | None:
    """Returns a time-limited signed URL for an artifact.

    Uses the filesystem's ``sign()``. On GCS, gcsfs calls
    ``Blob.generate_signed_url`` like ``GcsArtifactService.get_signed_url``.
    S3 gives a presigned ``GetObject`` URL. Azure gives a read-only SAS URL,
    which needs an account key.

    Args:
      app_name: The name of the application.
      user_id: The ID of the user who owns the artifact.
      filename: The name of the artifact file.
      session_id: The ID of the session (ignored for user-namespaced files).
      version: The version of the artifact. If None, the latest version is used.
      expiration: When the URL expires, read like ``Blob.generate_signed_url``.
        A ``datetime`` is a point in time, a ``timedelta`` is a duration, and an
        ``int`` is a Unix timestamp, or a duration in seconds with V4 signing.
        Defaults to 1 hour.
      method: The HTTP method the URL allows. S3 and Azure only allow ``"GET"``.
      signing_version: ``"v2"`` or ``"v4"``, GCS only.
      **kwargs: Extra keyword arguments for the filesystem's ``sign()``. gcsfs
        passes them to ``Blob.generate_signed_url``.

    Returns:
      The signed URL, or None if the artifact or version does not exist or
      the artifact refers to an external ``file_data`` URI.

    Raises:
      NotImplementedError: If the backend is not GCS, S3 or Azure.
      ValueError: If S3 or Azure get a ``method`` other than ``"GET"`` or a
        ``signing_version``, or if the URL would already be expired (such as
        when an ``int`` meant as seconds is read as a Unix timestamp).
      TypeError: If ``expiration`` is not a ``datetime``, ``timedelta``,
        ``int`` or None.
    """
    if not self._backend_adapter.signs_urls:
      raise NotImplementedError(
          "get_signed_url is only supported on gs://, s3:// and abfs://, not"
          f" {_fs_protocols(self._fs)[0]}://."
      )
    self._backend_adapter.check_signed_url_options(method, signing_version)
    expiration_seconds = _expiration_seconds(expiration, signing_version)
    key = await asyncio.to_thread(
        self._resolve_url_key,
        app_name,
        user_id,
        session_id,
        filename,
        version,
    )
    if key is None:
      return None
    return await asyncio.to_thread(
        self._backend_adapter.sign_url,
        key,
        expiration_seconds=expiration_seconds,
        method=method,
        signing_version=signing_version,
        options=kwargs,
    )

  def _is_rewind_tombstone_metadata(
      self, filename: str, metadata: _ObjectMetadata
  ) -> bool:
    """Returns whether object metadata describes a rewind tombstone."""
    if metadata.size != 0 or metadata.is_text:
      return False
    if (
        not self._backend_adapter.stores_custom_metadata
        and metadata.content_type is None
    ):
      return True
    return artifact_util._is_rewind_tombstone(
        types.Part(
            inline_data=types.Blob(
                data=b"",
                mime_type=metadata.content_type or _guess_mime(filename),
                display_name=metadata.display_name,
            )
        )
    )

  def _resolve_url_key(
      self,
      app_name: str,
      user_id: str,
      session_id: str | None,
      filename: str,
      version: int | None,
      *,
      max_depth: int = artifact_util._MAX_ARTIFACT_REFERENCE_DEPTH,
  ) -> str | None:
    """Returns the object a URL for the artifact should point to.

    Follows ``artifact://`` references like ``GcsArtifactService``.

    Returns:
      The object key, or None if the artifact or version does not exist, holds
      a rewind tombstone, or refers to an external ``file_data`` URI.
    """
    artifact_path = self._artifact_path(app_name, user_id, session_id, filename)
    version_entry = self._read_version(artifact_path, version)
    if version_entry is None:
      return None
    _, key, metadata = version_entry
    file_uri = metadata.file_uri
    if not file_uri:
      if self._is_rewind_tombstone_metadata(filename, metadata):
        return None
      return key
    if not file_uri.startswith("artifact://"):
      return None
    parsed_uri = artifact_util.resolve_artifact_reference(
        file_uri=file_uri,
        app_name=app_name,
        user_id=user_id,
        session_id=session_id,
        remaining_depth=max_depth,
    )
    return self._resolve_url_key(
        parsed_uri.app_name,
        parsed_uri.user_id,
        parsed_uri.session_id,
        parsed_uri.filename,
        parsed_uri.version,
        max_depth=max_depth - 1,
    )
