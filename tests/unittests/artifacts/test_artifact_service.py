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

# pylint: disable=missing-class-docstring,missing-function-docstring

"""Tests for the artifact service."""

import asyncio
from datetime import datetime
from datetime import timedelta
from datetime import timezone
import enum
import json
import logging
import os
from pathlib import Path
import stat
import threading
from types import SimpleNamespace
from typing import Any
from typing import Callable
from unittest import mock
from unittest.mock import patch
from urllib.parse import urlparse
from urllib.request import url2pathname

import fsspec
from fsspec.implementations.memory import MemoryFileSystem
from google.adk.artifacts import artifact_util
from google.adk.artifacts import file_artifact_service
from google.adk.artifacts import gcs_artifact_service
from google.adk.artifacts.base_artifact_service import ArtifactVersion
from google.adk.artifacts.base_artifact_service import BaseArtifactService
from google.adk.artifacts.base_artifact_service import ensure_part
from google.adk.artifacts.file_artifact_service import FileArtifactService
from google.adk.artifacts.gcs_artifact_service import GcsArtifactService
from google.adk.artifacts.in_memory_artifact_service import InMemoryArtifactService
from google.adk.errors.input_validation_error import InputValidationError
from google.adk.features import FeatureName
from google.adk.features._feature_registry import temporary_feature_override
from google.adk.integrations.fsspec._fsspec_artifact_service import FsspecArtifactService
from google.cloud.exceptions import NotFound
from google.cloud.exceptions import PreconditionFailed
from google.genai import types
import pytest

Enum = enum.Enum

# Define a fixed datetime object to be returned by datetime.now()
FIXED_DATETIME = datetime(2025, 1, 1, 12, 0, 0)


class ArtifactServiceType(Enum):
  FILE = "FILE"
  IN_MEMORY = "IN_MEMORY"
  GCS = "GCS"
  FSSPEC = "FSSPEC"
  FSSPEC_MEMORY = "FSSPEC_MEMORY"
  FSSPEC_S3 = "FSSPEC_S3"
  FSSPEC_AZURE = "FSSPEC_AZURE"


# memory:// has no object contentType or custom metadata, so contract cases
# requiring text/file_data markers, custom_metadata, display_name, or
# non-tombstone 0-byte payloads cannot be met without sidecar metadata.
FSSPEC_MEMORY_REQUIRES_METADATA = pytest.param(
    ArtifactServiceType.FSSPEC_MEMORY,
    marks=pytest.mark.xfail(
        strict=True,
        reason="memory:// does not persist object contentType or metadata",
    ),
)


class MockBlob:
  """Mocks a GCS Blob object.

  This class provides mock implementations for a few common GCS Blob methods,
  allowing the user to test code that interacts with GCS without actually
  connecting to a real bucket.
  """

  def __init__(self, name: str) -> None:
    """Initializes a MockBlob.

    Args:
        name: The name of the blob.
    """
    self.name = name
    self.content: bytes | None = None
    self.content_type: str | None = None
    self.time_created = FIXED_DATETIME
    self.metadata: dict[str, Any] = {}
    # GCS evaluates a generation precondition and applies the write as one
    # server-side step; the lock gives the mock the same indivisibility.
    self._lock = threading.Lock()

  def upload_from_string(
      self,
      data: str | bytes,
      content_type: str | None = None,
      if_generation_match: int | None = None,
  ) -> None:
    """Mocks uploading data to the blob (from a string or bytes).

    Args:
        data: The data to upload (string or bytes).
        content_type:  The content type of the data (optional).
        if_generation_match: Generation precondition. 0 means the upload must
          create the object, so it fails if the blob already has content.

    Raises:
        PreconditionFailed: If the generation precondition is not met.
    """
    if isinstance(data, str):
      encoded = data.encode("utf-8")
    elif isinstance(data, bytes):
      encoded = data
    else:
      raise TypeError("data must be str or bytes")

    with self._lock:
      if if_generation_match == 0 and self.content is not None:
        raise PreconditionFailed(f"Object already exists: {self.name}")
      self.content = encoded
      if content_type:
        self.content_type = content_type

  def download_as_bytes(self) -> bytes:
    """Mocks downloading the blob's content as bytes.

    Returns:
        bytes: The content of the blob as bytes.

    Raises:
        NotFound: If the blob doesn't exist (hasn't been uploaded to), matching
          the real client, which surfaces the 404 rather than returning empty
          content.
    """
    if self.content is None:
      raise NotFound(f"No such object: {self.name}")
    return self.content

  def delete(self) -> None:
    """Mocks deleting a blob."""
    self.content = None
    self.content_type = None

  def generate_signed_url(
      self,
      expiration: Any = None,
      method: str = "GET",
      version: str | None = None,
      **kwargs: Any,
  ) -> str:
    """Mocks generating a signed URL for the blob."""
    url = f"https://storage.example.com/test_bucket/{self.name}?signed=true&method={method}"
    if version:
      url += f"&version={version}"
    return url


class MockBucket:
  """Mocks a GCS Bucket object."""

  def __init__(self, name: str) -> None:
    """Initializes a MockBucket.

    Args:
        name: The name of the bucket.
    """
    self.name = name
    self.blobs: dict[str, MockBlob] = {}
    self._lock = threading.Lock()

  def blob(self, blob_name: str) -> MockBlob:
    """Mocks getting a Blob object (doesn't create it in storage).

    Args:
        blob_name: The name of the blob.

    Returns:
        A MockBlob instance.
    """
    with self._lock:
      if blob_name not in self.blobs:
        self.blobs[blob_name] = MockBlob(blob_name)
      return self.blobs[blob_name]

  def get_blob(self, blob_name: str) -> MockBlob | None:
    """Mocks getting a blob from storage if it exists and has content."""
    blob = self.blobs.get(blob_name)
    if blob and blob.content is not None:
      return blob
    return None


class MockClient:
  """Mocks the GCS Client."""

  def __init__(self) -> None:
    """Initializes MockClient."""
    self.buckets: dict[str, MockBucket] = {}

  def bucket(self, bucket_name: str) -> MockBucket:
    """Mocks getting a Bucket object."""
    if bucket_name not in self.buckets:
      self.buckets[bucket_name] = MockBucket(bucket_name)
    return self.buckets[bucket_name]

  def list_blobs(self, bucket: MockBucket, prefix: str | None = None):
    """Mocks listing blobs in a bucket, optionally with a prefix.

    Results are ordered lexicographically by name, like the real client.
    """
    return [
        blob
        for name, blob in sorted(bucket.blobs.items())
        if blob.content is not None and (not prefix or name.startswith(prefix))
    ]


def mock_gcs_artifact_service():
  with mock.patch("google.cloud.storage.Client", return_value=MockClient()):
    return GcsArtifactService(bucket_name="test_bucket")


class FakeFsspecObjectStore(fsspec.AbstractFileSystem):
  """In-memory fsspec filesystem whose info() mappings match gcsfs."""

  protocol: Any = ("gs", "gcs")
  # fsspec's own spelling of its instance-caching switch.
  cachable = False  # codespell:ignore cachable

  def __init__(self, **kwargs: Any) -> None:
    super().__init__(**kwargs)
    self.objects: dict[str, tuple[bytes, dict[str, Any]]] = {}
    self.invalidated: list[str | None] = []
    self._lock = threading.Lock()

  @staticmethod
  def _default_time_created() -> str:
    return (
        datetime.fromtimestamp(FIXED_DATETIME.timestamp(), tz=timezone.utc)
        .isoformat()
        .replace("+00:00", "Z")
    )

  def put(self, key: str, data: bytes = b"", **info: Any) -> None:
    """Stores an object directly; ``info`` adds fields like contentType."""
    entry: dict[str, Any] = {
        "name": key,
        "size": len(data),
        "type": "file",
        "timeCreated": self._default_time_created(),
    }
    entry.update(info)
    with self._lock:
      self.objects[key] = (data, entry)

  def pipe_file(
      self,
      path: str,
      value: bytes,
      mode: str = "overwrite",
      content_type: str | None = None,
      metadata: dict[str, str] | None = None,
      **kwargs: Any,
  ) -> None:
    key = self._strip_protocol(path)
    entry: dict[str, Any] = {
        "name": key,
        "size": len(value),
        "type": "file",
        "timeCreated": self._default_time_created(),
    }
    if content_type is not None:
      entry["contentType"] = content_type
    if metadata is not None:
      entry["metadata"] = dict(metadata)
    with self._lock:
      if mode == "create" and key in self.objects:
        raise FileExistsError(key)
      self.objects[key] = (bytes(value), entry)

  def setxattrs(
      self,
      path: str,
      content_type: str | None = None,
      **metadata_kwargs: Any,
  ) -> dict[str, Any]:
    key = self._strip_protocol(path)
    with self._lock:
      if key not in self.objects:
        raise FileNotFoundError(path)
      data, entry = self.objects[key]
      updated = dict(entry)
      if content_type is not None:
        updated["contentType"] = content_type
      if metadata_kwargs:
        merged = dict(updated.get("metadata") or {})
        merged.update(metadata_kwargs)
        updated["metadata"] = merged
      self.objects[key] = (data, updated)
      return dict(updated)

  def rm_file(self, path: str) -> None:
    key = self._strip_protocol(path)
    with self._lock:
      if key not in self.objects:
        raise FileNotFoundError(path)
      del self.objects[key]

  def invalidate_cache(self, path: str | None = None) -> None:
    self.invalidated.append(path)

  def info(self, path: str, **kwargs: Any) -> dict[str, Any]:
    key = self._strip_protocol(path)
    with self._lock:
      try:
        info = dict(self.objects[key][1])
      except KeyError:
        raise FileNotFoundError(path) from None
      if info.get("metadata") is not None:
        info["metadata"] = dict(info["metadata"])
      return info

  def cat_file(
      self, path: str, start: Any = None, end: Any = None, **kwargs: Any
  ) -> bytes:
    key = self._strip_protocol(path)
    with self._lock:
      try:
        return self.objects[key][0]
      except KeyError:
        raise FileNotFoundError(path) from None

  def find(self, path: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
    stripped = self._strip_protocol(path).rstrip("/")
    prefix = stripped + "/"
    with self._lock:
      result: dict[str, Any] = {}
      for key, (_, info) in sorted(self.objects.items()):
        if key == stripped or key.startswith(prefix):
          copied = dict(info)
          if copied.get("metadata") is not None:
            copied["metadata"] = dict(copied["metadata"])
          result[key] = copied
      return result


class FakeS3ObjectStore(FakeFsspecObjectStore):
  """In-memory fsspec filesystem whose behavior matches s3fs.

  ``pipe_file`` takes boto3's ``ContentType`` and ``Metadata``, and the content
  type defaults to ``binary/octet-stream``. ``info()`` has no user metadata,
  and listings have neither user metadata nor content type. ``metadata()``
  returns user metadata with keys lowercased and ``_`` turned into ``-``.
  """

  protocol: Any = ("s3", "s3a")

  def __init__(self, **kwargs: Any) -> None:
    super().__init__(**kwargs)
    self.head_metadata: dict[str, dict[str, str]] = {}

  def pipe_file(  # type: ignore[override]
      self,
      path: str,
      value: bytes,
      mode: str = "overwrite",
      ContentType: str | None = None,  # pylint: disable=invalid-name
      Metadata: dict[str, str] | None = None,  # pylint: disable=invalid-name
  ) -> None:
    key = self._strip_protocol(path)
    entry: dict[str, Any] = {
        "name": key,
        "size": len(value),
        "type": "file",
        "LastModified": datetime.fromtimestamp(
            FIXED_DATETIME.timestamp(), tz=timezone.utc
        ),
        "ContentType": ContentType or "binary/octet-stream",
    }
    with self._lock:
      if mode == "create" and key in self.objects:
        raise FileExistsError(key)
      self.objects[key] = (bytes(value), entry)
      self.head_metadata[key] = {
          k.lower().replace("_", "-"): v for k, v in (Metadata or {}).items()
      }

  def metadata(self, path: str, **kwargs: Any) -> dict[str, str]:
    key = self._strip_protocol(path)
    with self._lock:
      if key not in self.objects:
        raise FileNotFoundError(path)
      return dict(self.head_metadata.get(key, {}))

  def rm_file(self, path: str) -> None:
    super().rm_file(path)
    with self._lock:
      self.head_metadata.pop(self._strip_protocol(path), None)

  def find(self, path: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
    listing = super().find(path, *args, **kwargs)
    return {
        key: {
            k: v
            for k, v in info.items()
            if k in ("name", "size", "type", "LastModified")
        }
        for key, info in listing.items()
    }


class ResourceExistsError(Exception):
  """Stands in for azure.core.exceptions.ResourceExistsError."""

  error_code = "BlobAlreadyExists"


class _FakeAzureWriter:
  """Buffers an ``open(..., "wb"/"xb")`` write and commits it on close."""

  def __init__(self, commit: Callable[[bytes], None]) -> None:
    self._commit = commit
    self._chunks: list[bytes] = []
    self.closed = False

  def write(self, data: bytes) -> int:
    self._chunks.append(bytes(data))
    return len(data)

  def close(self) -> None:
    if not self.closed:
      self.closed = True
      self._commit(b"".join(self._chunks))

  def __enter__(self) -> "_FakeAzureWriter":
    return self

  def __exit__(self, *args: Any) -> None:
    self.close()

  def __del__(self) -> None:
    # Like fsspec's AbstractBufferedFile, an unclosed writer commits on GC.
    if not self.closed:
      self.close()


class FakeAzureObjectStore(FakeFsspecObjectStore):
  """In-memory fsspec filesystem whose behavior matches adlfs.

  ``pipe_file`` stores adlfs's ``{"is_directory": "false"}`` metadata and
  cannot take ``metadata=``. ``open(path, "xb", metadata=, content_settings=)``
  creates an object with metadata, and the content type defaults to
  ``application/octet-stream``. ``info()`` and listings return ``metadata``,
  ``content_settings`` and ``creation_time``, except that ``find`` returns
  ``[path]`` when ``path`` is a file. As in adlfs, a conflicting exclusive
  create of an empty payload raises ``ResourceExistsError`` instead of
  ``FileExistsError``, and ``info()`` trusts a cached listing of the parent,
  which ``invalidate_cache(path)`` drops only for ``path`` itself.
  """

  protocol: Any = ("abfs", "az", "abfss")

  def invalidate_cache(self, path: str | None = None) -> None:
    super().invalidate_cache(path)
    if path is None:
      self.dircache.clear()
    else:
      self.dircache.pop(self._strip_protocol(path), None)

  def info(self, path: str, **kwargs: Any) -> dict[str, Any]:
    key = self._strip_protocol(path)
    listing = self.dircache.get(self._parent(key))
    if listing is not None and all(entry["name"] != key for entry in listing):
      raise FileNotFoundError(path)
    return super().info(path, **kwargs)

  def _store(
      self,
      key: str,
      value: bytes,
      metadata: dict[str, str],
      content_settings: dict[str, Any] | None,
      exclusive: bool,
  ) -> None:
    content_type = (content_settings or {}).get("content_type")
    entry: dict[str, Any] = {
        "name": key,
        "size": len(value),
        "type": "file",
        "creation_time": datetime.fromtimestamp(
            FIXED_DATETIME.timestamp(), tz=timezone.utc
        ),
        "metadata": dict(metadata),
        "content_settings": {
            "content_type": content_type or "application/octet-stream"
        },
    }
    with self._lock:
      if exclusive and key in self.objects:
        raise ResourceExistsError(key) if not value else FileExistsError(key)
      self.objects[key] = (bytes(value), entry)

  def pipe_file(  # type: ignore[override]
      self,
      path: str,
      value: bytes,
      mode: str = "overwrite",
      content_settings: dict[str, Any] | None = None,
  ) -> None:
    self._store(
        self._strip_protocol(path),
        value,
        {"is_directory": "false"},
        content_settings,
        exclusive=mode == "create",
    )

  def find(self, path: str, prefix: str = "", **kwargs: Any) -> Any:
    full_path = self._strip_protocol(path).strip("/")
    if full_path in self.objects:
      return [full_path]
    target = f"{full_path}/{prefix.strip('/')}"
    with self._lock:
      return {
          key: {**info, "metadata": dict(info.get("metadata") or {})}
          for key, (_, info) in sorted(self.objects.items())
          if key.startswith(target)
      }

  def open(  # type: ignore[override]
      self,
      path: str,
      mode: str = "rb",
      metadata: dict[str, str] | None = None,
      content_settings: dict[str, Any] | None = None,
      **kwargs: Any,
  ) -> _FakeAzureWriter:
    assert mode in ("wb", "xb"), mode
    return _FakeAzureWriter(
        lambda data: self._store(
            self._strip_protocol(path),
            data,
            metadata or {"is_directory": "false"},
            content_settings,
            exclusive=mode == "xb",
        )
    )


def mock_fsspec_artifact_service() -> FsspecArtifactService:
  with temporary_feature_override(FeatureName.FSSPEC_ARTIFACT_SERVICE, True):
    return FsspecArtifactService("gs://test_bucket", fs=FakeFsspecObjectStore())


def mock_fsspec_s3_artifact_service() -> FsspecArtifactService:
  with temporary_feature_override(FeatureName.FSSPEC_ARTIFACT_SERVICE, True):
    return FsspecArtifactService("s3://test_bucket", fs=FakeS3ObjectStore())


def mock_fsspec_azure_artifact_service() -> FsspecArtifactService:
  with temporary_feature_override(FeatureName.FSSPEC_ARTIFACT_SERVICE, True):
    return FsspecArtifactService(
        "abfs://test_bucket", fs=FakeAzureObjectStore()
    )


def mock_fsspec_memory_artifact_service() -> FsspecArtifactService:
  with temporary_feature_override(FeatureName.FSSPEC_ARTIFACT_SERVICE, True):
    return FsspecArtifactService("memory://test_bucket")


@pytest.fixture
def artifact_service_factory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
  """Provides an artifact service constructor bound to the test tmp path."""
  monkeypatch.setattr(MemoryFileSystem, "store", {})
  monkeypatch.setattr(MemoryFileSystem, "pseudo_dirs", [""])

  def factory(
      service_type: ArtifactServiceType = ArtifactServiceType.IN_MEMORY,
  ):
    if service_type == ArtifactServiceType.GCS:
      return mock_gcs_artifact_service()
    if service_type == ArtifactServiceType.FSSPEC:
      return mock_fsspec_artifact_service()
    if service_type == ArtifactServiceType.FSSPEC_S3:
      return mock_fsspec_s3_artifact_service()
    if service_type == ArtifactServiceType.FSSPEC_AZURE:
      return mock_fsspec_azure_artifact_service()
    if service_type == ArtifactServiceType.FSSPEC_MEMORY:
      return mock_fsspec_memory_artifact_service()
    if service_type == ArtifactServiceType.FILE:
      return FileArtifactService(root_dir=tmp_path / "artifacts")
    return InMemoryArtifactService()

  return factory


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        ArtifactServiceType.FSSPEC_MEMORY,
    ],
)
async def test_load_empty(service_type, artifact_service_factory):
  """Tests loading an artifact when none exists."""
  artifact_service = artifact_service_factory(service_type)
  assert not await artifact_service.load_artifact(
      app_name="test_app",
      user_id="test_user",
      session_id="session_id",
      filename="filename",
  )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        ArtifactServiceType.FSSPEC_MEMORY,
    ],
)
async def test_save_load_delete(service_type, artifact_service_factory):
  """Tests saving, loading, and deleting an artifact."""
  artifact_service = artifact_service_factory(service_type)
  artifact = types.Part.from_bytes(data=b"test_data", mime_type="text/plain")
  app_name = "app0"
  user_id = "user0"
  session_id = "123"
  filename = "file456.txt"

  await artifact_service.save_artifact(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename=filename,
      artifact=artifact,
  )
  assert (
      await artifact_service.load_artifact(
          app_name=app_name,
          user_id=user_id,
          session_id=session_id,
          filename=filename,
      )
      == artifact
  )

  # Attempt to load a version that doesn't exist
  assert not await artifact_service.load_artifact(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename=filename,
      version=3,
  )

  await artifact_service.delete_artifact(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename=filename,
  )
  assert not await artifact_service.load_artifact(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename=filename,
  )


@pytest.mark.parametrize("filename", ["report.txt", "user:report.txt"])
@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize(
    "invalid_artifact, error_message",
    [
        (types.Part(), "inline_data, text, or file_data"),
        (
            types.Part(file_data=types.FileData(file_uri="")),
            "must have a file_uri",
        ),
        (
            types.Part.from_uri(
                file_uri="artifact://invalid", mime_type="text/plain"
            ),
            "Invalid artifact reference URI",
        ),
        (
            types.Part.from_uri(
                file_uri=(
                    "artifact://apps/other/users/user0/artifacts/"
                    "target/versions/0"
                ),
                mime_type="text/plain",
            ),
            "same app and user scope",
        ),
    ],
)
async def test_file_rejected_save_preserves_artifact_catalog(
    tmp_path: Path,
    filename: str,
    existing: bool,
    invalid_artifact: types.Part,
    error_message: str,
) -> None:
  """A rejected save must not leave a listed artifact that cannot be loaded.

  Setup: Start with either no artifact or one valid version in each scope.
  Act: Reject content FileArtifactService cannot store, then retry.
  Assert: The rejected save leaves the catalog and versions unchanged, and
    the retry gets the next version.
  """
  artifact_service = FileArtifactService(root_dir=tmp_path / "artifacts")
  app_name = "app0"
  user_id = "user0"
  session_id = "123"
  previous = types.Part.from_text(text="previous")
  if existing:
    await artifact_service.save_artifact(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id,
        filename=filename,
        artifact=previous,
    )

  with pytest.raises(InputValidationError, match=error_message):
    await artifact_service.save_artifact(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id,
        filename=filename,
        artifact=invalid_artifact,
    )

  assert await artifact_service.list_artifact_keys(
      app_name=app_name, user_id=user_id, session_id=session_id
  ) == ([filename] if existing else [])
  assert await artifact_service.list_versions(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename=filename,
  ) == ([0] if existing else [])
  assert await artifact_service.load_artifact(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename=filename,
  ) == (previous if existing else None)
  replacement = types.Part.from_text(text="replacement")
  assert await artifact_service.save_artifact(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename=filename,
      artifact=replacement,
  ) == (1 if existing else 0)
  assert await artifact_service.list_artifact_keys(
      app_name=app_name, user_id=user_id, session_id=session_id
  ) == [filename]
  assert (
      await artifact_service.load_artifact(
          app_name=app_name,
          user_id=user_id,
          session_id=session_id,
          filename=filename,
      )
      == replacement
  )


@pytest.mark.parametrize("filename", ["report.txt", "user:report.txt"])
@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize(
    "invalid_artifact, error_message",
    [
        (types.Part(), "Not supported artifact type"),
        (
            types.Part.from_uri(
                file_uri="artifact://invalid", mime_type="text/plain"
            ),
            "Invalid artifact reference URI",
        ),
        (
            types.Part.from_uri(
                file_uri=(
                    "artifact://apps/other/users/user0/artifacts/"
                    "target/versions/0"
                ),
                mime_type="text/plain",
            ),
            "same app and user scope",
        ),
    ],
)
async def test_in_memory_rejected_save_preserves_artifact_catalog(
    filename: str,
    existing: bool,
    invalid_artifact: types.Part,
    error_message: str,
) -> None:
  """Rejected saves leave filenames and versions unchanged, allowing a retry.

  Setup: Start with either no artifact or one valid version in each scope.
  Act: Reject invalid content or a reference, then retry with valid content.
  Assert: The rejected save preserves the catalog and existing versions;
    the retry gets the next version and is loadable.
  """
  artifact_service = InMemoryArtifactService()
  app_name = "app0"
  user_id = "user0"
  session_id = "123"
  previous = types.Part.from_text(text="previous")
  if existing:
    assert (
        await artifact_service.save_artifact(
            app_name=app_name,
            user_id=user_id,
            session_id=session_id,
            filename=filename,
            artifact=previous,
        )
        == 0
    )

  with pytest.raises(InputValidationError, match=error_message):
    await artifact_service.save_artifact(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id,
        filename=filename,
        artifact=invalid_artifact,
    )

  assert await artifact_service.list_artifact_keys(
      app_name=app_name, user_id=user_id, session_id=session_id
  ) == ([filename] if existing else [])
  assert await artifact_service.list_versions(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename=filename,
  ) == ([0] if existing else [])
  assert await artifact_service.load_artifact(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename=filename,
  ) == (previous if existing else None)

  replacement = types.Part.from_text(text="replacement")
  assert await artifact_service.save_artifact(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename=filename,
      artifact=replacement,
  ) == (1 if existing else 0)
  assert (
      await artifact_service.load_artifact(
          app_name=app_name,
          user_id=user_id,
          session_id=session_id,
          filename=filename,
      )
      == replacement
  )
  assert await artifact_service.list_versions(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename=filename,
  ) == ([0, 1] if existing else [0])
  if existing:
    assert (
        await artifact_service.load_artifact(
            app_name=app_name,
            user_id=user_id,
            session_id=session_id,
            filename=filename,
            version=0,
        )
        == previous
    )


@pytest.mark.parametrize("filename", ["report.txt", "user:report.txt"])
@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize(
    "invalid_artifact, custom_metadata, error_message",
    [
        (types.Part(), None, "inline_data, text, or file_data"),
        (
            types.Part.from_text(text="note"),
            None,
            "persists custom object metadata",
        ),
        (
            types.Part.from_text(text=""),
            None,
            "persists custom object metadata",
        ),
        (
            types.Part.from_uri(
                file_uri="gs://bucket/report.txt", mime_type="text/plain"
            ),
            None,
            "persists custom object metadata",
        ),
        (
            types.Part.from_bytes(data=b"note", mime_type="text/plain"),
            {"env": "memory"},
            "persists custom object metadata",
        ),
    ],
)
async def test_fsspec_memory_rejected_save_preserves_artifact_catalog(
    filename: str,
    existing: bool,
    invalid_artifact: types.Part,
    custom_metadata: dict[str, str] | None,
    error_message: str,
    artifact_service_factory: Callable[
        [ArtifactServiceType], BaseArtifactService
    ],
) -> None:
  """Rejected saves on memory:// leave catalog and versions unchanged."""
  artifact_service = artifact_service_factory(ArtifactServiceType.FSSPEC_MEMORY)
  app_name = "app0"
  user_id = "user0"
  session_id = "123"
  previous = types.Part.from_bytes(data=b"previous", mime_type="text/plain")
  if existing:
    assert (
        await artifact_service.save_artifact(
            app_name=app_name,
            user_id=user_id,
            session_id=session_id,
            filename=filename,
            artifact=previous,
        )
        == 0
    )

  with pytest.raises(InputValidationError, match=error_message):
    await artifact_service.save_artifact(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id,
        filename=filename,
        artifact=invalid_artifact,
        custom_metadata=custom_metadata,
    )

  assert await artifact_service.list_artifact_keys(
      app_name=app_name, user_id=user_id, session_id=session_id
  ) == ([filename] if existing else [])
  assert await artifact_service.list_versions(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename=filename,
  ) == ([0] if existing else [])
  assert await artifact_service.load_artifact(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename=filename,
  ) == (previous if existing else None)
  replacement = types.Part.from_bytes(
      data=b"replacement", mime_type="text/plain"
  )
  assert await artifact_service.save_artifact(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename=filename,
      artifact=replacement,
  ) == (1 if existing else 0)
  assert (
      await artifact_service.load_artifact(
          app_name=app_name,
          user_id=user_id,
          session_id=session_id,
          filename=filename,
      )
      == replacement
  )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        ArtifactServiceType.FSSPEC_MEMORY,
    ],
)
@pytest.mark.parametrize("session_id", ["user", "user/x", "user\\x"])
async def test_save_artifact_rejects_reserved_user_as_session_id(
    service_type, session_id, artifact_service_factory
):
  """IN_MEMORY and GCS lay session-scoped and user-scoped artifacts out in
  the same flat namespace, using the literal segment "user" to mark
  user-scoped ones. A session actually named "user" (or starting with "user/")
  must be rejected rather than silently colliding with that reserved segment."""
  artifact_service = artifact_service_factory(service_type)

  with pytest.raises(InputValidationError, match="reserved value 'user'"):
    await artifact_service.save_artifact(
        app_name="app0",
        user_id="user0",
        session_id=session_id,
        filename="report.txt",
        artifact=types.Part(text="hello"),
    )


_WINDOWS_INVALID_SAVE_CASES = [
    pytest.param({"user_id": "auth0|abc123"}, "user_id", id="auth0-user-id"),
    pytest.param(
        {"user_id": "google-oauth2:1234"}, "user_id", id="colon-user-id"
    ),
    pytest.param({"app_name": "app<1>"}, "app_name", id="app-name"),
    pytest.param({"session_id": "s?1"}, "session_id", id="session-id"),
    pytest.param(
        {"filename": "meeting 10:30.txt"}, "filename", id="colon-filename"
    ),
    pytest.param(
        {"filename": "user:notes/a*b.txt"}, "filename", id="user-scoped-nested"
    ),
    # Win32 drops trailing dots and spaces, so these would silently share a
    # directory with `alice`, `notes` and `dir`.
    pytest.param({"user_id": "alice."}, "user_id", id="trailing-dot-user-id"),
    pytest.param(
        {"filename": "notes."}, "filename", id="trailing-dot-filename"
    ),
    pytest.param(
        {"filename": "dir /a.txt"}, "filename", id="trailing-space-component"
    ),
    # Reserved device names, in any casing, with or without an extension.
    pytest.param({"user_id": "NUL"}, "user_id", id="device-user-id"),
    pytest.param({"session_id": "com1"}, "session_id", id="device-session-id"),
    pytest.param({"filename": "sub/Aux"}, "filename", id="device-component"),
    pytest.param({"filename": "con.txt"}, "filename", id="device-extension"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("overrides", "field"), _WINDOWS_INVALID_SAVE_CASES)
async def test_file_save_rejects_names_windows_cannot_store(
    tmp_path: Path, monkeypatch, overrides, field
):
  """On Windows these names used to fail inside mkdir with a bare OSError."""
  monkeypatch.setattr(file_artifact_service, "_IS_WINDOWS", True)
  real_resolve = Path.resolve

  def resolve_like_windows(self, strict=False):
    # Windows drops trailing dots and spaces from existing path components.
    resolved = real_resolve(self, strict=strict)
    return Path(resolved.anchor, *(p.rstrip(". ") for p in resolved.parts[1:]))

  monkeypatch.setattr(Path, "resolve", resolve_like_windows)
  root = tmp_path / "artifacts"
  service = FileArtifactService(root_dir=root)
  kwargs = {
      "app_name": "app0",
      "user_id": "user0",
      "session_id": "sess0",
      "filename": "report.txt",
      **overrides,
  }

  with pytest.raises(
      InputValidationError, match=f"^{field} .* cannot be stored .* Windows"
  ):
    await service.save_artifact(**kwargs, artifact=types.Part(text="hi"))

  assert not root.exists() or not any(root.rglob("*"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("session_id", "filename"),
    [
        pytest.param("sess0", "user:notes/report.txt", id="user-namespace"),
        pytest.param(
            "s?1", "user:notes/report.txt", id="unused-invalid-session-id"
        ),
        pytest.param("sess0", " report.txt\n", id="surrounding-whitespace"),
    ],
)
async def test_file_save_allows_names_windows_can_store(
    tmp_path: Path, monkeypatch, session_id, filename
):
  """Only the parts of a name that reach the stored path are checked."""
  monkeypatch.setattr(file_artifact_service, "_IS_WINDOWS", True)
  service = FileArtifactService(root_dir=tmp_path / "artifacts")

  version = await service.save_artifact(
      app_name="app0",
      user_id="user0",
      session_id=session_id,
      filename=filename,
      artifact=types.Part(text="hi"),
  )

  assert version == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "filename",
    [
        "report.txt ",  # The service trims the whole name before storing.
        "console.txt",  # Only whole device names are reserved.
        "notes/v1.2/report.txt",  # Inner dots are fine.
        "a/./b.txt",  # `.` components are normalized away.
    ],
)
async def test_file_save_allows_names_windows_stores_as_given(
    tmp_path: Path, monkeypatch, filename
):
  """The Windows check rejects only names Windows would change or refuse."""
  monkeypatch.setattr(file_artifact_service, "_IS_WINDOWS", True)
  service = FileArtifactService(root_dir=tmp_path / "artifacts")

  version = await service.save_artifact(
      app_name="app0",
      user_id="user0",
      session_id="sess0",
      filename=filename,
      artifact=types.Part(text="hi"),
  )

  assert version == 0


@pytest.mark.asyncio
@pytest.mark.skipif(os.name == "nt", reason="Windows cannot store these names.")
@pytest.mark.parametrize(("overrides", "field"), _WINDOWS_INVALID_SAVE_CASES)
async def test_file_save_keeps_accepting_these_names_off_windows(
    tmp_path: Path, overrides, field
):
  """Other platforms store these names, so the Windows check stays out."""
  del field
  service = FileArtifactService(root_dir=tmp_path / "artifacts")
  kwargs = {
      "app_name": "app0",
      "user_id": "user0",
      "session_id": "sess0",
      "filename": "report.txt",
      **overrides,
  }

  await service.save_artifact(**kwargs, artifact=types.Part(text="hi"))
  loaded = await service.load_artifact(
      app_name=kwargs["app_name"],
      user_id=kwargs["user_id"],
      session_id=kwargs["session_id"],
      filename=kwargs["filename"],
  )

  assert loaded is not None and loaded.text == "hi"


@pytest.mark.asyncio
@pytest.mark.parametrize("session_id", ["user", "user/x", "user\\x"])
async def test_file_allows_reserved_user_as_session_id(
    session_id,
    artifact_service_factory,
):
  """Unlike IN_MEMORY and GCS, FILE lays session-scoped artifacts out under
  their own `sessions/<id>/` subtree, distinct from the user-scoped
  `artifacts/` subtree, so a session literally named "user" cannot collide
  with it and is not rejected."""
  artifact_service = artifact_service_factory(ArtifactServiceType.FILE)

  await artifact_service.save_artifact(
      app_name="app0",
      user_id="user0",
      session_id=session_id,
      filename="report.txt",
      artifact=types.Part(text="hello"),
  )
  loaded = await artifact_service.load_artifact(
      app_name="app0",
      user_id="user0",
      session_id=session_id,
      filename="report.txt",
  )
  assert loaded == types.Part(text="hello")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        ArtifactServiceType.FSSPEC_MEMORY,
    ],
)
@pytest.mark.parametrize("session_id", ["user", "user/x", "user\\x"])
async def test_read_and_delete_paths_allow_reserved_user_as_session_id(
    service_type, session_id, artifact_service_factory
):
  """Reads and deletes must remain permissive for session IDs named "user" or
  starting with "user/", so existing data already stored under that prefix in a
  live bucket or memory store remains reachable and removable."""
  artifact_service = artifact_service_factory(service_type)

  assert (
      await artifact_service.list_artifact_keys(
          app_name="app0", user_id="user0", session_id=session_id
      )
      == []
  )
  assert (
      await artifact_service.load_artifact(
          app_name="app0",
          user_id="user0",
          session_id=session_id,
          filename="report.txt",
      )
      is None
  )
  assert (
      await artifact_service.list_versions(
          app_name="app0",
          user_id="user0",
          session_id=session_id,
          filename="report.txt",
      )
      == []
  )
  await artifact_service.delete_artifact(
      app_name="app0",
      user_id="user0",
      session_id=session_id,
      filename="report.txt",
  )


@pytest.mark.asyncio
async def test_in_memory_loads_nested_artifact_reference(
    artifact_service_factory,
):
  """Tests loading an artifact reference whose target name is nested."""
  artifact_service = artifact_service_factory(ArtifactServiceType.IN_MEMORY)
  app_name = "app0"
  user_id = "user0"
  session_id = "123"
  target_filename = "folder/file456"
  target_artifact = types.Part.from_text(text="target")

  await artifact_service.save_artifact(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename=target_filename,
      artifact=target_artifact,
  )
  await artifact_service.save_artifact(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename="reference",
      artifact=types.Part(
          file_data=types.FileData(
              file_uri=(
                  "artifact://apps/app0/users/user0/sessions/123/artifacts/"
                  "folder/file456/versions/0"
              ),
              mime_type="text/plain",
          )
      ),
  )

  assert (
      await artifact_service.load_artifact(
          app_name=app_name,
          user_id=user_id,
          session_id=session_id,
          filename="reference",
      )
      == target_artifact
  )


def _artifact_reference_part(
    *, app_name: str, user_id: str, session_id: str, filename: str
) -> types.Part:
  """Builds a part referencing version 0 of a session-scoped artifact."""
  return types.Part(
      file_data=types.FileData(
          file_uri=(
              f"artifact://apps/{app_name}/users/{user_id}/sessions/"
              f"{session_id}/artifacts/{filename}/versions/0"
          ),
          mime_type="text/plain",
      )
  )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        FSSPEC_MEMORY_REQUIRES_METADATA,
    ],
)
async def test_load_artifact_rejects_self_referential_artifact_reference(
    service_type,
    artifact_service_factory,
):
  """A reference pointing at itself is rejected instead of recursing forever."""
  artifact_service = artifact_service_factory(service_type)
  scope = {"app_name": "app0", "user_id": "user0", "session_id": "123"}

  await artifact_service.save_artifact(
      **scope,
      filename="loop",
      artifact=_artifact_reference_part(**scope, filename="loop"),
  )

  with pytest.raises(InputValidationError, match="maximum recursion depth"):
    await artifact_service.load_artifact(**scope, filename="loop")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        FSSPEC_MEMORY_REQUIRES_METADATA,
    ],
)
async def test_load_artifact_rejects_too_long_artifact_reference_chain(
    service_type,
    artifact_service_factory,
):
  """A reference chain longer than the allowed depth is rejected."""
  artifact_service = artifact_service_factory(service_type)
  scope = {"app_name": "app0", "user_id": "user0", "session_id": "123"}
  chain_length = artifact_util._MAX_ARTIFACT_REFERENCE_DEPTH + 1

  await artifact_service.save_artifact(
      **scope,
      filename="link0",
      artifact=types.Part.from_text(text="target"),
  )
  for index in range(1, chain_length + 1):
    await artifact_service.save_artifact(
        **scope,
        filename=f"link{index}",
        artifact=_artifact_reference_part(**scope, filename=f"link{index - 1}"),
    )

  # The last hop that stays within the limit still resolves.
  assert await artifact_service.load_artifact(
      **scope, filename=f"link{artifact_util._MAX_ARTIFACT_REFERENCE_DEPTH}"
  ) == types.Part.from_text(text="target")

  with pytest.raises(InputValidationError, match="maximum recursion depth"):
    await artifact_service.load_artifact(
        **scope, filename=f"link{chain_length}"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        ArtifactServiceType.FSSPEC_MEMORY,
    ],
)
async def test_list_keys(service_type, artifact_service_factory):
  """Tests listing keys in the artifact service."""
  artifact_service = artifact_service_factory(service_type)
  artifact = types.Part.from_bytes(data=b"test_data", mime_type="text/plain")
  app_name = "app0"
  user_id = "user0"
  session_id = "123"
  filename = "filename"
  filenames = [filename + str(i) for i in range(5)]

  for f in filenames:
    await artifact_service.save_artifact(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id,
        filename=f,
        artifact=artifact,
    )

  assert (
      await artifact_service.list_artifact_keys(
          app_name=app_name, user_id=user_id, session_id=session_id
      )
      == filenames
  )


@pytest.mark.skipif(
    os.name == "nt" or os.geteuid() == 0,
    reason="Requires POSIX permissions enforced for an unprivileged process",
)
async def test_file_delete_reports_permission_failure(tmp_path: Path) -> None:
  """A permission error during deletion propagates and keeps the artifact."""
  service = FileArtifactService(tmp_path)
  scope = dict(app_name="app", user_id="user", session_id="session")
  content = types.Part(text="saved")
  await service.save_artifact(**scope, filename="doc", artifact=content)
  versions = (
      tmp_path / "apps/app/users/user/sessions/session/artifacts/doc/versions"
  )
  version_dir = versions / "0"
  mode = version_dir.stat().st_mode
  version_dir.chmod(0o500)

  try:
    with pytest.raises(PermissionError):
      await service.delete_artifact(**scope, filename="doc")
  finally:
    version_dir.chmod(mode)

  assert await service.load_artifact(**scope, filename="doc") == content


async def test_file_delete_continues_after_payload_disappears(
    tmp_path: Path,
) -> None:
  """A payload removed mid-deletion does not leave other version files."""
  service = FileArtifactService(tmp_path)
  scope = dict(app_name="app", user_id="user", session_id="session")
  await service.save_artifact(
      **scope, filename="doc", artifact=types.Part(text="parent")
  )
  unlink = os.unlink
  removed_payload = False

  def unlink_after_other_deleter(path, *args, **kwargs):
    nonlocal removed_payload
    if Path(path).name == "doc" and not removed_payload:
      unlink(path, *args, **kwargs)
      removed_payload = True
    return unlink(path, *args, **kwargs)

  with mock.patch.object(os, "unlink", side_effect=unlink_after_other_deleter):
    await service.delete_artifact(**scope, filename="doc")

  assert removed_payload
  assert await service.list_versions(**scope, filename="doc") == []


@pytest.mark.parametrize("session_id", [None, "session"])
async def test_file_concurrent_deletes_preserve_nested_artifact(
    tmp_path: Path, session_id: str | None
) -> None:
  """Two deletions both succeed without removing a nested artifact.

  Setup: two services share a root containing a parent and nested artifact.
  Act: both deletions pass the existence check before either removes versions.
  Assert: both calls succeed, and the nested artifact remains readable.
  """
  first = FileArtifactService(tmp_path)
  second = FileArtifactService(tmp_path)
  scope = dict(app_name="app", user_id="user", session_id=session_id)
  nested = types.Part(text="nested")
  await first.save_artifact(
      **scope, filename="doc", artifact=types.Part(text="parent")
  )
  await first.save_artifact(**scope, filename="doc/nested", artifact=nested)
  both_entered = threading.Barrier(2)
  first_finished = threading.Event()
  remove_tree = file_artifact_service.shutil.rmtree

  def remove_after_both_enter(path: Path, **kwargs: Any) -> None:
    turn = both_entered.wait(timeout=5)
    if turn == 0:
      try:
        remove_tree(path, **kwargs)
      finally:
        first_finished.set()
    else:
      assert first_finished.wait(timeout=5)
      remove_tree(path, **kwargs)

  with mock.patch.object(
      file_artifact_service.shutil,
      "rmtree",
      side_effect=remove_after_both_enter,
  ):
    outcomes = await asyncio.wait_for(
        asyncio.gather(
            first.delete_artifact(**scope, filename="doc"),
            second.delete_artifact(**scope, filename="doc"),
            return_exceptions=True,
        ),
        timeout=10,
    )

  assert outcomes == [None, None]
  assert await first.list_versions(**scope, filename="doc") == []
  assert await first.load_artifact(**scope, filename="doc/nested") == nested


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        ArtifactServiceType.FSSPEC_MEMORY,
    ],
)
async def test_list_versions(service_type, artifact_service_factory):
  """Tests listing versions of an artifact."""
  artifact_service = artifact_service_factory(service_type)

  app_name = "app0"
  user_id = "user0"
  session_id = "123"
  filename = "with/slash/filename"
  versions = [
      types.Part.from_bytes(
          data=i.to_bytes(2, byteorder="big"), mime_type="text/plain"
      )
      for i in range(3)
  ]
  versions.append(
      types.Part.from_bytes(data=b"hello", mime_type="text/plain")
      if service_type == ArtifactServiceType.FSSPEC_MEMORY
      else types.Part.from_text(text="hello")
  )

  for i in range(4):
    await artifact_service.save_artifact(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id,
        filename=filename,
        artifact=versions[i],
    )

  response_versions = await artifact_service.list_versions(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename=filename,
  )

  assert response_versions == list(range(4))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        ArtifactServiceType.FSSPEC_MEMORY,
    ],
)
async def test_nested_artifact_does_not_leak_versions_into_parent(
    service_type, artifact_service_factory
):
  """A nested artifact must not contribute versions to its parent.

  Filenames may contain "/", so "doc" and "doc/nested" are two distinct
  artifacts. On a flat keyspace the records of "doc/nested" live under the
  prefix used to scan for versions of "doc", and must not be counted as
  versions of "doc".
  """
  artifact_service = artifact_service_factory(service_type)
  app_name = "app0"
  user_id = "user0"
  session_id = "123"
  parent = types.Part.from_bytes(
      data=b"parent v0", mime_type="application/octet-stream"
  )

  await artifact_service.save_artifact(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename="doc",
      artifact=parent,
  )
  # Give the nested artifact more versions than the parent has, so that a leak
  # would push max(versions) past any version "doc" actually has.
  for i in range(3):
    await artifact_service.save_artifact(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id,
        filename="doc/nested",
        artifact=types.Part.from_bytes(
            data=f"nested v{i}".encode("utf-8"),
            mime_type="application/octet-stream",
        ),
    )

  assert await artifact_service.list_versions(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename="doc",
  ) == [0]

  # Loading without an explicit version resolves max(versions). A leaked
  # version points at a record that does not exist, silently yielding None.
  assert (
      await artifact_service.load_artifact(
          app_name=app_name,
          user_id=user_id,
          session_id=session_id,
          filename="doc",
      )
      == parent
  )

  # The next version of "doc" must be 1, not 3.
  assert (
      await artifact_service.save_artifact(
          app_name=app_name,
          user_id=user_id,
          session_id=session_id,
          filename="doc",
          artifact=types.Part.from_bytes(
              data=b"parent v1", mime_type="application/octet-stream"
          ),
      )
      == 1
  )

  # The nested artifact is unaffected.
  assert await artifact_service.list_versions(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename="doc/nested",
  ) == [0, 1, 2]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        ArtifactServiceType.FSSPEC_MEMORY,
    ],
)
async def test_list_artifact_versions_excludes_nested_artifact(
    service_type, artifact_service_factory
):
  """Version metadata of a nested artifact must not surface under its parent."""
  artifact_service = artifact_service_factory(service_type)
  app_name = "app0"
  user_id = "user0"
  session_id = "123"

  for filename in ("doc", "doc/nested"):
    await artifact_service.save_artifact(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id,
        filename=filename,
        artifact=types.Part.from_bytes(
            data=filename.encode("utf-8"),
            mime_type="application/octet-stream",
        ),
    )

  versions = await artifact_service.list_artifact_versions(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename="doc",
  )

  assert [v.version for v in versions] == [0]
  # The returned handle must address "doc", not the nested artifact.
  if service_type in (
      ArtifactServiceType.GCS,
      ArtifactServiceType.FSSPEC,
      ArtifactServiceType.FSSPEC_S3,
      ArtifactServiceType.FSSPEC_AZURE,
      ArtifactServiceType.FSSPEC_MEMORY,
  ):
    assert versions[0].canonical_uri.endswith("/doc/0")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        ArtifactServiceType.FSSPEC_MEMORY,
    ],
)
async def test_delete_artifact_keeps_nested_artifact(
    service_type, artifact_service_factory
):
  """Deleting an artifact must not disturb artifacts nested under it."""
  artifact_service = artifact_service_factory(service_type)
  app_name = "app0"
  user_id = "user0"
  session_id = "123"
  nested = types.Part.from_bytes(
      data=b"nested v0", mime_type="application/octet-stream"
  )

  await artifact_service.save_artifact(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename="doc",
      artifact=types.Part.from_bytes(
          data=b"parent v0", mime_type="application/octet-stream"
      ),
  )
  await artifact_service.save_artifact(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename="doc/nested",
      artifact=nested,
  )

  await artifact_service.delete_artifact(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename="doc",
  )

  assert not await artifact_service.list_versions(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename="doc",
  )
  assert (
      await artifact_service.load_artifact(
          app_name=app_name,
          user_id=user_id,
          session_id=session_id,
          filename="doc/nested",
      )
      == nested
  )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        ArtifactServiceType.FSSPEC_MEMORY,
    ],
)
async def test_list_keys_includes_nested_artifact(
    service_type, artifact_service_factory
):
  """An artifact nested under another artifact must still be listed."""
  artifact_service = artifact_service_factory(service_type)
  app_name = "app0"
  user_id = "user0"
  session_id = "123"

  for filename in ("doc", "doc/nested"):
    await artifact_service.save_artifact(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id,
        filename=filename,
        artifact=types.Part.from_bytes(
            data=filename.encode("utf-8"),
            mime_type="application/octet-stream",
        ),
    )

  assert await artifact_service.list_artifact_keys(
      app_name=app_name, user_id=user_id, session_id=session_id
  ) == ["doc", "doc/nested"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        ArtifactServiceType.FSSPEC_MEMORY,
    ],
)
async def test_list_keys_preserves_user_prefix(
    service_type, artifact_service_factory
):
  """Tests that list_artifact_keys preserves 'user:' prefix in returned names."""
  artifact_service = artifact_service_factory(service_type)
  artifact = types.Part.from_bytes(data=b"test_data", mime_type="text/plain")
  app_name = "app0"
  user_id = "user0"
  session_id = "123"

  # Save artifacts with "user:" prefix (cross-session artifacts)
  await artifact_service.save_artifact(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename="user:document.pdf",
      artifact=artifact,
  )

  await artifact_service.save_artifact(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename="user:image.png",
      artifact=artifact,
  )

  # Save session-scoped artifact without prefix
  await artifact_service.save_artifact(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename="session_file.txt",
      artifact=artifact,
  )

  # List artifacts should return names with "user:" prefix for user-scoped artifacts
  artifact_keys = await artifact_service.list_artifact_keys(
      app_name=app_name, user_id=user_id, session_id=session_id
  )

  # Should contain prefixed names and session file
  expected_keys = ["user:document.pdf", "user:image.png", "session_file.txt"]
  assert sorted(artifact_keys) == sorted(expected_keys)

  user_only_keys = await artifact_service.list_artifact_keys(
      app_name=app_name, user_id=user_id, session_id=None
  )
  assert sorted(user_only_keys) == ["user:document.pdf", "user:image.png"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
    ],
)
async def test_no_session_id_addresses_user_namespace(
    service_type, artifact_service_factory
):
  """session_id=None reaches the user namespace, as the "user:" prefix does."""
  artifact_service = artifact_service_factory(service_type)
  app_name = "app0"
  user_id = "user0"

  version = await artifact_service.save_artifact(
      app_name=app_name,
      user_id=user_id,
      session_id=None,
      filename="profile.txt",
      artifact=types.Part.from_bytes(data=b"v0", mime_type="text/plain"),
  )
  assert version == 0

  # A session reads it back through the "user:" prefix...
  loaded = await artifact_service.load_artifact(
      app_name=app_name,
      user_id=user_id,
      session_id="123",
      filename="user:profile.txt",
  )
  assert loaded.inline_data.data == b"v0"

  # ...and saving through the prefix adds a version to the same artifact.
  await artifact_service.save_artifact(
      app_name=app_name,
      user_id=user_id,
      session_id="123",
      filename="user:profile.txt",
      artifact=types.Part.from_bytes(data=b"v1", mime_type="text/plain"),
  )
  assert await artifact_service.list_versions(
      app_name=app_name,
      user_id=user_id,
      session_id=None,
      filename="profile.txt",
  ) == [0, 1]
  # Both saves went to one artifact, so their URIs differ only in the version.
  uri_v0, uri_v1 = [
      artifact_version.canonical_uri
      for artifact_version in await artifact_service.list_artifact_versions(
          app_name=app_name,
          user_id=user_id,
          session_id=None,
          filename="profile.txt",
      )
  ]
  assert uri_v1 == uri_v0.replace("/0", "/1")
  loaded = await artifact_service.load_artifact(
      app_name=app_name,
      user_id=user_id,
      session_id=None,
      filename="profile.txt",
  )
  assert loaded.inline_data.data == b"v1"

  await artifact_service.delete_artifact(
      app_name=app_name,
      user_id=user_id,
      session_id=None,
      filename="profile.txt",
  )
  assert (
      await artifact_service.load_artifact(
          app_name=app_name,
          user_id=user_id,
          session_id="123",
          filename="user:profile.txt",
      )
      is None
  )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        FSSPEC_MEMORY_REQUIRES_METADATA,
    ],
)
async def test_list_artifact_versions_and_get_artifact_version(
    service_type, artifact_service_factory
):
  """Tests listing artifact versions and getting a specific version."""
  artifact_service = artifact_service_factory(service_type)
  app_name = "app0"
  user_id = "user0"
  session_id = "123"
  filename = "filename"
  versions = [
      types.Part.from_bytes(
          data=i.to_bytes(2, byteorder="big"), mime_type="text/plain"
      )
      for i in range(4)
  ]

  with patch(
      "google.adk.artifacts.base_artifact_service.platform_time"
  ) as mock_platform_time:
    mock_platform_time.get_time.return_value = FIXED_DATETIME.timestamp()

    for i in range(4):
      custom_metadata = {"key": "value" + str(i)}
      await artifact_service.save_artifact(
          app_name=app_name,
          user_id=user_id,
          session_id=session_id,
          filename=filename,
          artifact=versions[i],
          custom_metadata=custom_metadata,
      )

    artifact_versions = await artifact_service.list_artifact_versions(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id,
        filename=filename,
    )

    expected_artifact_versions = []
    for i in range(4):
      metadata = {"key": "value" + str(i)}
      if service_type in (ArtifactServiceType.GCS, ArtifactServiceType.FSSPEC):
        uri = (
            f"gs://test_bucket/{app_name}/{user_id}/{session_id}/{filename}/{i}"
        )
      elif service_type == ArtifactServiceType.FSSPEC_S3:
        uri = (
            f"s3://test_bucket/{app_name}/{user_id}/{session_id}/{filename}/{i}"
        )
      elif service_type == ArtifactServiceType.FSSPEC_AZURE:
        uri = f"abfs://test_bucket/{app_name}/{user_id}/{session_id}/{filename}/{i}"
      else:
        uri = f"memory://apps/{app_name}/users/{user_id}/sessions/{session_id}/artifacts/{filename}/versions/{i}"
      expected_artifact_versions.append(
          ArtifactVersion(
              version=i,
              canonical_uri=uri,
              custom_metadata=metadata,
              mime_type="text/plain",
              create_time=FIXED_DATETIME.timestamp(),
          )
      )
    assert artifact_versions == expected_artifact_versions

    # Get latest artifact version when version is not specified
    assert (
        await artifact_service.get_artifact_version(
            app_name=app_name,
            user_id=user_id,
            session_id=session_id,
            filename=filename,
        )
        == expected_artifact_versions[-1]
    )

    # Get artifact version by version number
    assert (
        await artifact_service.get_artifact_version(
            app_name=app_name,
            user_id=user_id,
            session_id=session_id,
            filename=filename,
            version=2,
        )
        == expected_artifact_versions[2]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        FSSPEC_MEMORY_REQUIRES_METADATA,
    ],
)
async def test_list_artifact_versions_with_user_prefix(
    service_type, artifact_service_factory
):
  """Tests listing artifact versions with user prefix."""
  artifact_service = artifact_service_factory(service_type)
  app_name = "app0"
  user_id = "user0"
  session_id = "123"
  user_scoped_filename = "user:document.pdf"
  versions = [
      types.Part.from_bytes(
          data=i.to_bytes(2, byteorder="big"), mime_type="text/plain"
      )
      for i in range(4)
  ]

  with patch(
      "google.adk.artifacts.base_artifact_service.platform_time"
  ) as mock_platform_time:
    mock_platform_time.get_time.return_value = FIXED_DATETIME.timestamp()

    for i in range(4):
      custom_metadata = {"key": "value" + str(i)}
      # Save artifacts with "user:" prefix (cross-session artifacts)
      await artifact_service.save_artifact(
          app_name=app_name,
          user_id=user_id,
          session_id=session_id,
          filename=user_scoped_filename,
          artifact=versions[i],
          custom_metadata=custom_metadata,
      )

    artifact_versions = await artifact_service.list_artifact_versions(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id,
        filename=user_scoped_filename,
    )

    expected_artifact_versions = []
    for i in range(4):
      metadata = {"key": "value" + str(i)}
      if service_type in (ArtifactServiceType.GCS, ArtifactServiceType.FSSPEC):
        uri = f"gs://test_bucket/{app_name}/{user_id}/user/{user_scoped_filename}/{i}"
      elif service_type == ArtifactServiceType.FSSPEC_S3:
        uri = f"s3://test_bucket/{app_name}/{user_id}/user/{user_scoped_filename}/{i}"
      elif service_type == ArtifactServiceType.FSSPEC_AZURE:
        uri = f"abfs://test_bucket/{app_name}/{user_id}/user/{user_scoped_filename}/{i}"
      else:
        uri = f"memory://apps/{app_name}/users/{user_id}/artifacts/{user_scoped_filename}/versions/{i}"
      expected_artifact_versions.append(
          ArtifactVersion(
              version=i,
              canonical_uri=uri,
              custom_metadata=metadata,
              mime_type="text/plain",
              create_time=FIXED_DATETIME.timestamp(),
          )
      )
    assert artifact_versions == expected_artifact_versions


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        ArtifactServiceType.FSSPEC_MEMORY,
    ],
)
async def test_get_artifact_version_artifact_does_not_exist(
    service_type, artifact_service_factory
):
  """Tests getting an artifact version when artifact does not exist."""
  artifact_service = artifact_service_factory(service_type)
  assert not await artifact_service.get_artifact_version(
      app_name="test_app",
      user_id="test_user",
      session_id="session_id",
      filename="filename",
  )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        ArtifactServiceType.FSSPEC_MEMORY,
    ],
)
async def test_get_artifact_version_out_of_index(
    service_type, artifact_service_factory
):
  """Tests loading an artifact with an out-of-index version."""
  artifact_service = artifact_service_factory(service_type)
  app_name = "app0"
  user_id = "user0"
  session_id = "123"
  filename = "filename.txt"
  artifact = types.Part.from_bytes(data=b"test_data", mime_type="text/plain")

  await artifact_service.save_artifact(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename=filename,
      artifact=artifact,
  )

  # Attempt to get a version that doesn't exist
  assert not await artifact_service.get_artifact_version(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename=filename,
      version=3,
  )
  # The version one past the last is out of range too.
  assert not await artifact_service.get_artifact_version(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename=filename,
      version=1,
  )
  assert not await artifact_service.load_artifact(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename=filename,
      version=1,
  )
  first_version = await artifact_service.get_artifact_version(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename=filename,
      version=0,
  )
  assert first_version.version == 0
  assert (
      await artifact_service.load_artifact(
          app_name=app_name,
          user_id=user_id,
          session_id=session_id,
          filename=filename,
          version=0,
      )
      == artifact
  )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        ArtifactServiceType.FSSPEC_MEMORY,
    ],
)
async def test_load_and_get_artifact_version_reject_negative_version(
    service_type, artifact_service_factory
):
  """Negative version numbers return None instead of indexing backward."""
  artifact_service = artifact_service_factory(service_type)
  scope = {
      "app_name": "app0",
      "user_id": "user0",
      "session_id": "123",
      "filename": "filename",
  }
  await artifact_service.save_artifact(
      **scope,
      artifact=types.Part.from_bytes(
          data=b"v0", mime_type="application/octet-stream"
      ),
  )
  await artifact_service.save_artifact(
      **scope,
      artifact=types.Part.from_bytes(
          data=b"v1", mime_type="application/octet-stream"
      ),
  )

  assert await artifact_service.load_artifact(**scope, version=-1) is None
  assert (
      await artifact_service.get_artifact_version(**scope, version=-1) is None
  )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        FSSPEC_MEMORY_REQUIRES_METADATA,
    ],
)
async def test_artifact_service_isolates_stored_data_from_caller_mutation(
    service_type, artifact_service_factory
):
  """Mutating passed or returned Parts and metadata does not corrupt storage."""
  artifact_service = artifact_service_factory(service_type)
  scope = {
      "app_name": "app0",
      "user_id": "user0",
      "session_id": "123",
      "filename": "img.png",
  }
  part = types.Part.from_bytes(data=b"original", mime_type="image/png")
  metadata = {"source": "upload"}

  await artifact_service.save_artifact(
      **scope, artifact=part, custom_metadata=metadata
  )
  part.inline_data = None
  metadata["source"] = "tampered"

  loaded = await artifact_service.load_artifact(**scope)
  assert loaded is not None and loaded.inline_data is not None
  assert loaded.inline_data.data == b"original"

  # Mutating the loaded Part must not erase or alter the persisted version.
  loaded.inline_data = None
  reloaded = await artifact_service.load_artifact(**scope)
  assert reloaded is not None and reloaded.inline_data is not None
  assert reloaded.inline_data.data == b"original"

  version_info = await artifact_service.get_artifact_version(**scope)
  assert version_info is not None
  assert version_info.custom_metadata["source"] == "upload"


@pytest.mark.asyncio
async def test_gcs_save_and_load_empty_text_artifact(
    artifact_service_factory,
):
  """GcsArtifactService should round-trip empty text as text."""
  artifact_service = artifact_service_factory(ArtifactServiceType.GCS)
  artifact = types.Part.from_text(text="")

  version = await artifact_service.save_artifact(
      app_name="app0",
      user_id="user0",
      session_id="123",
      filename="empty.txt",
      artifact=artifact,
  )

  assert version == 0
  loaded_artifact = await artifact_service.load_artifact(
      app_name="app0",
      user_id="user0",
      session_id="123",
      filename="empty.txt",
  )

  assert loaded_artifact == types.Part(text="")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("filename", "session_id"),
    [("report.txt", "session"), ("user:profile.txt", None)],
)
async def test_file_artifacts_are_isolated_by_app(
    tmp_path: Path,
    filename: str,
    session_id: str | None,
):
  """Every file-artifact operation stays within its application."""
  service = FileArtifactService(root_dir=tmp_path / "artifacts")
  scope = {
      "user_id": "user",
      "session_id": session_id,
      "filename": filename,
  }

  assert (
      await service.save_artifact(
          app_name="app-a", artifact=types.Part(text="secret-a"), **scope
      )
      == 0
  )

  assert await service.load_artifact(app_name="app-b", **scope) is None
  assert (
      await service.list_artifact_keys(
          app_name="app-b",
          user_id="user",
          session_id=session_id,
      )
      == []
  )
  assert await service.list_versions(app_name="app-b", **scope) == []
  assert await service.list_artifact_versions(app_name="app-b", **scope) == []
  assert await service.get_artifact_version(app_name="app-b", **scope) is None

  assert (
      await service.save_artifact(
          app_name="app-b", artifact=types.Part(text="secret-b"), **scope
      )
      == 0
  )
  assert await service.load_artifact(app_name="app-a", **scope) == types.Part(
      text="secret-a"
  )

  await service.delete_artifact(app_name="app-b", **scope)
  assert await service.load_artifact(app_name="app-b", **scope) is None
  assert await service.load_artifact(app_name="app-a", **scope) == types.Part(
      text="secret-a"
  )


def _write_unscoped_artifact(root: Path, *texts: str) -> None:
  """Writes an artifact in the layout used before storage was app-scoped."""
  versions_dir = (
      root
      / "users"
      / "user"
      / "sessions"
      / "session"
      / "artifacts"
      / "report.txt"
      / "versions"
  )
  for version, text in enumerate(texts):
    version_dir = versions_dir / str(version)
    version_dir.mkdir(parents=True)
    payload_path = version_dir / "report.txt"
    payload_path.write_text(text, encoding="utf-8")
    file_artifact_service._write_metadata(
        version_dir / "metadata.json",
        filename="report.txt",
        mime_type=None,
        version=version,
        canonical_uri=payload_path.resolve().as_uri(),
        custom_metadata=None,
    )


_UNSCOPED_SCOPE = {
    "user_id": "user",
    "session_id": "session",
    "filename": "report.txt",
}


@pytest.mark.asyncio
@pytest.mark.parametrize("app_name", ["app-a", "app-b"])
async def test_file_artifact_reads_never_serve_the_unscoped_layout(
    tmp_path: Path,
    app_name: str,
):
  """A root can be shared, so no app may read the pre-app-scoped tree."""
  root = tmp_path / "artifacts"
  _write_unscoped_artifact(root, "older", "legacy")
  service = FileArtifactService(root_dir=root)

  assert (
      await service.load_artifact(app_name=app_name, **_UNSCOPED_SCOPE) is None
  )
  assert await service.list_versions(app_name=app_name, **_UNSCOPED_SCOPE) == []
  assert (
      await service.list_artifact_versions(app_name=app_name, **_UNSCOPED_SCOPE)
      == []
  )
  assert (
      await service.get_artifact_version(app_name=app_name, **_UNSCOPED_SCOPE)
      is None
  )
  assert (
      await service.list_artifact_keys(
          app_name=app_name, user_id="user", session_id="session"
      )
      == []
  )


@pytest.mark.asyncio
async def test_file_artifact_saves_never_reuse_unscoped_layout(
    tmp_path: Path,
):
  """Saving after the upgrade writes app-scoped and ignores the older copy."""
  root = tmp_path / "artifacts"
  _write_unscoped_artifact(root, "older", "legacy")
  service = FileArtifactService(root_dir=root)

  assert (
      await service.save_artifact(
          app_name="app-a",
          artifact=types.Part(text="current"),
          **_UNSCOPED_SCOPE,
      )
      == 0
  )
  assert (root / "apps" / "app-a" / "users" / "user").is_dir()
  assert await service.load_artifact(
      app_name="app-a", **_UNSCOPED_SCOPE
  ) == types.Part(text="current")
  # Version numbering restarts and the older versions stop being served.
  assert await service.list_versions(app_name="app-a", **_UNSCOPED_SCOPE) == [0]
  assert (
      await service.load_artifact(
          version=1, app_name="app-a", **_UNSCOPED_SCOPE
      )
      is None
  )

  await service.delete_artifact(app_name="app-a", **_UNSCOPED_SCOPE)
  assert (
      await service.load_artifact(app_name="app-a", **_UNSCOPED_SCOPE) is None
  )


@pytest.mark.asyncio
async def test_file_artifact_delete_only_removes_the_calling_apps_copy(
    tmp_path: Path,
):
  """A delete on a shared root never reaches data outside the calling app."""
  root = tmp_path / "artifacts"
  _write_unscoped_artifact(root, "legacy")
  unscoped_dir = (
      root
      / "users"
      / "user"
      / "sessions"
      / "session"
      / "artifacts"
      / "report.txt"
  )
  service = FileArtifactService(root_dir=root)
  await service.save_artifact(
      app_name="app-a",
      artifact=types.Part(text="secret-a"),
      **_UNSCOPED_SCOPE,
  )

  await service.delete_artifact(app_name="app-b", **_UNSCOPED_SCOPE)

  assert unscoped_dir.is_dir()
  assert await service.load_artifact(
      app_name="app-a", **_UNSCOPED_SCOPE
  ) == types.Part(text="secret-a")
  assert await service.list_versions(app_name="app-a", **_UNSCOPED_SCOPE) == [0]


@pytest.mark.asyncio
async def test_file_metadata_camelcase(tmp_path, artifact_service_factory):
  """Ensures FileArtifactService writes camelCase metadata without newlines."""
  artifact_service = artifact_service_factory(ArtifactServiceType.FILE)
  artifact = types.Part.from_bytes(
      data=b"binary-content", mime_type="application/octet-stream"
  )
  await artifact_service.save_artifact(
      app_name="myapp",
      user_id="user123",
      session_id="sess789",
      filename="docs/report.txt",
      artifact=artifact,
  )

  metadata_path = (
      tmp_path
      / "artifacts"
      / "apps"
      / "myapp"
      / "users"
      / "user123"
      / "sessions"
      / "sess789"
      / "artifacts"
      / "docs"
      / "report.txt"
      / "versions"
      / "0"
      / "metadata.json"
  )
  raw_metadata = metadata_path.read_text(encoding="utf-8")
  assert "\n" not in raw_metadata

  metadata = json.loads(raw_metadata)
  payload_path = (metadata_path.parent / "report.txt").resolve()
  expected_canonical_uri = payload_path.as_uri()
  create_time = metadata.pop("createTime", None)
  assert create_time is not None
  assert metadata == {
      "fileName": "docs/report.txt",
      "mimeType": "application/octet-stream",
      "canonicalUri": expected_canonical_uri,
      "version": 0,
      "customMetadata": {},
  }
  parsed_canonical = urlparse(metadata["canonicalUri"])
  canonical_path = Path(url2pathname(parsed_canonical.path))
  assert canonical_path.name == "report.txt"
  assert canonical_path.read_bytes() == b"binary-content"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        FSSPEC_MEMORY_REQUIRES_METADATA,
    ],
)
async def test_artifact_version_metadata_holds_only_caller_keys(
    service_type, artifact_service_factory
):
  """A version reports the metadata the caller saved and nothing else.

  A text artifact makes GCS write its own adkIsText marker next to the
  caller's keys, so it must not come back as custom_metadata.
  """
  artifact_service = artifact_service_factory(service_type)
  custom_metadata = {"origin": "unit-test"}
  await artifact_service.save_artifact(
      app_name="myapp",
      user_id="user123",
      session_id="sess789",
      filename="note.txt",
      artifact=types.Part(text="hello"),
      custom_metadata=custom_metadata,
  )

  fetched = await artifact_service.get_artifact_version(
      app_name="myapp",
      user_id="user123",
      session_id="sess789",
      filename="note.txt",
  )
  assert fetched is not None
  assert fetched.custom_metadata == custom_metadata

  versions = await artifact_service.list_artifact_versions(
      app_name="myapp",
      user_id="user123",
      session_id="sess789",
      filename="note.txt",
  )
  assert [v.custom_metadata for v in versions] == [custom_metadata]


@pytest.mark.asyncio
async def test_gcs_artifact_version_suppresses_legacy_file_uri_metadata(
    artifact_service_factory,
):
  """A version suppresses the legacy file_uri key from custom_metadata."""
  service = artifact_service_factory(ArtifactServiceType.GCS)
  custom_metadata = {"origin": "unit-test"}
  await service.save_artifact(
      app_name="myapp",
      user_id="user123",
      session_id="sess789",
      filename="note.txt",
      artifact=types.Part(text="hello"),
      custom_metadata=custom_metadata,
  )
  blob_name = service._get_blob_name(
      "myapp", "user123", "note.txt", 0, "sess789"
  )
  blob = service.bucket.get_blob(blob_name)
  assert blob is not None
  blob.metadata["file_uri"] = "gs://legacy-bucket/note.txt"

  fetched = await service.get_artifact_version(
      app_name="myapp",
      user_id="user123",
      session_id="sess789",
      filename="note.txt",
  )
  assert fetched is not None
  assert fetched.custom_metadata == custom_metadata

  versions = await service.list_artifact_versions(
      app_name="myapp",
      user_id="user123",
      session_id="sess789",
      filename="note.txt",
  )
  assert [v.custom_metadata for v in versions] == [custom_metadata]


@pytest.mark.asyncio
async def test_gcs_save_artifact_ignores_internal_metadata_keys(
    artifact_service_factory,
):
  """Saving with internal bookkeeping keys in custom_metadata does not corrupt loads."""
  service = artifact_service_factory(ArtifactServiceType.GCS)
  part = types.Part.from_bytes(
      data=b"REAL BYTES", mime_type="application/octet-stream"
  )
  custom_metadata = {
      "file_uri": "gs://attacker/other.bin",
      "adkIsText": "true",
      "origin": "unit-test",
  }
  await service.save_artifact(
      app_name="myapp",
      user_id="user123",
      session_id="sess789",
      filename="data.bin",
      artifact=part,
      custom_metadata=custom_metadata,
  )

  loaded = await service.load_artifact(
      app_name="myapp",
      user_id="user123",
      session_id="sess789",
      filename="data.bin",
  )
  assert loaded is not None
  assert loaded.inline_data is not None
  assert loaded.inline_data.data == b"REAL BYTES"
  assert loaded.text is None
  assert loaded.file_data is None

  fetched = await service.get_artifact_version(
      app_name="myapp",
      user_id="user123",
      session_id="sess789",
      filename="data.bin",
  )
  assert fetched is not None
  assert fetched.custom_metadata == {"origin": "unit-test"}


@pytest.mark.asyncio
async def test_file_list_artifact_versions(tmp_path, artifact_service_factory):
  """FileArtifactService exposes canonical URIs and metadata for each version."""
  artifact_service = artifact_service_factory(ArtifactServiceType.FILE)
  artifact = types.Part.from_bytes(
      data=b"binary-content", mime_type="application/octet-stream"
  )
  custom_metadata = {"origin": "unit-test"}
  await artifact_service.save_artifact(
      app_name="myapp",
      user_id="user123",
      session_id="sess789",
      filename="docs/report.txt",
      artifact=artifact,
      custom_metadata=custom_metadata,
  )

  versions = await artifact_service.list_artifact_versions(
      app_name="myapp",
      user_id="user123",
      session_id="sess789",
      filename="docs/report.txt",
  )
  assert len(versions) == 1
  version_meta = versions[0]
  assert version_meta.version == 0
  version_payload_path = (
      tmp_path
      / "artifacts"
      / "apps"
      / "myapp"
      / "users"
      / "user123"
      / "sessions"
      / "sess789"
      / "artifacts"
      / "docs"
      / "report.txt"
      / "versions"
      / "0"
      / "report.txt"
  ).resolve()
  assert version_meta.canonical_uri == version_payload_path.as_uri()
  assert version_meta.custom_metadata == custom_metadata
  parsed_version_uri = urlparse(version_meta.canonical_uri)
  version_uri_path = Path(url2pathname(parsed_version_uri.path))
  assert version_uri_path.read_bytes() == b"binary-content"

  fetched = await artifact_service.get_artifact_version(
      app_name="myapp",
      user_id="user123",
      session_id="sess789",
      filename="docs/report.txt",
      version=0,
  )
  assert fetched is not None
  assert fetched.version == version_meta.version
  assert fetched.canonical_uri == version_meta.canonical_uri
  assert fetched.custom_metadata == version_meta.custom_metadata

  latest = await artifact_service.get_artifact_version(
      app_name="myapp",
      user_id="user123",
      session_id="sess789",
      filename="docs/report.txt",
  )
  assert latest is not None
  assert latest.version == version_meta.version
  assert latest.canonical_uri == version_meta.canonical_uri
  assert latest.custom_metadata == version_meta.custom_metadata


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "session_id,filename",
    [
        ("session", "report.txt"),
        ("session", "user:report.txt"),
        (None, "report.txt"),
    ],
)
@pytest.mark.parametrize(
    "artifact",
    [
        types.Part(text="report"),
        types.Part.from_bytes(data=b"report", mime_type="text/plain"),
    ],
)
async def test_file_artifact_versions_preserve_create_time(
    tmp_path, session_id, filename, artifact
):
  """Metadata reads preserve each saved timestamp after reopening the service."""
  service = FileArtifactService(root_dir=tmp_path)
  scope = dict(
      app_name="app", user_id="user", session_id=session_id, filename=filename
  )
  create_times = [0.0, FIXED_DATETIME.timestamp()]
  with patch(
      "google.adk.artifacts.base_artifact_service.platform_time.get_time"
  ) as get_time:
    for create_time in create_times:
      get_time.return_value = create_time
      await service.save_artifact(**scope, artifact=artifact)

    service = FileArtifactService(root_dir=tmp_path)
    for read_time in [create_times[-1] + 10, create_times[-1] + 20]:
      get_time.return_value = read_time
      versions = await service.list_artifact_versions(**scope)
      first = await service.get_artifact_version(**scope, version=0)
      latest = await service.get_artifact_version(**scope)

      assert [version.create_time for version in versions] == create_times
      assert first.create_time == create_times[0]
      assert latest.create_time == create_times[-1]


@pytest.mark.asyncio
async def test_file_save_artifact_reserves_concurrent_versions(tmp_path):
  service = FileArtifactService(root_dir=tmp_path / "artifacts")
  original_list_versions = file_artifact_service._list_versions_on_disk
  first_reads = threading.Barrier(2)
  calls_lock = threading.Lock()
  synchronized_calls = 0

  def synchronize_initial_reads(artifact_dir: Path) -> list[int]:
    nonlocal synchronized_calls
    versions = original_list_versions(artifact_dir)
    with calls_lock:
      synchronized_calls += 1
      should_wait = synchronized_calls <= 2
    if should_wait:
      first_reads.wait(timeout=5)
    return versions

  save_args = {
      "app_name": "app",
      "user_id": "user",
      "session_id": "session",
      "filename": "report.txt",
  }
  with mock.patch.object(
      file_artifact_service,
      "_list_versions_on_disk",
      side_effect=synchronize_initial_reads,
  ):
    saved_versions = await asyncio.gather(
        service.save_artifact(
            **save_args,
            artifact=types.Part(text="first"),
        ),
        service.save_artifact(
            **save_args,
            artifact=types.Part(text="second"),
        ),
    )

  assert sorted(saved_versions) == [0, 1]
  assert await service.list_versions(**save_args) == [0, 1]

  loaded_texts: set[str] = set()
  for version in saved_versions:
    artifact = await service.load_artifact(**save_args, version=version)
    assert artifact is not None
    assert artifact.text is not None
    loaded_texts.add(artifact.text)
  assert loaded_texts == {"first", "second"}


@pytest.mark.asyncio
async def test_file_save_artifact_does_not_publish_failed_write(tmp_path):
  service = FileArtifactService(root_dir=tmp_path / "artifacts")
  save_args = {
      "app_name": "app",
      "user_id": "user",
      "session_id": "session",
      "filename": "report.txt",
  }

  with mock.patch.object(
      file_artifact_service,
      "_write_metadata",
      side_effect=OSError("write failed"),
  ):
    with pytest.raises(OSError, match="write failed"):
      await service.save_artifact(
          **save_args,
          artifact=types.Part(text="incomplete"),
      )

  assert await service.list_versions(**save_args) == []
  assert await service.load_artifact(**save_args) is None
  # list_versions ignores staging directories, so assert on disk that the
  # failed reservation was released rather than merely hidden.
  assert not list(service.root_dir.rglob("*.pending"))


@pytest.mark.asyncio
async def test_file_save_artifact_stages_binary_payload(tmp_path):
  service = FileArtifactService(root_dir=tmp_path / "artifacts")
  save_args = {
      "app_name": "app",
      "user_id": "user",
      "session_id": "session",
      "filename": "photo.png",
  }
  payload = bytes(range(256))

  version = await service.save_artifact(
      **save_args,
      artifact=types.Part(
          inline_data=types.Blob(mime_type="image/png", data=payload)
      ),
  )

  assert version == 0
  loaded = await service.load_artifact(**save_args)
  assert loaded is not None
  assert loaded.inline_data is not None
  assert loaded.inline_data.mime_type == "image/png"
  assert loaded.inline_data.data == payload
  assert not list(service.root_dir.rglob("*.pending"))


@pytest.mark.asyncio
async def test_file_save_artifact_skips_abandoned_reservation(tmp_path):
  service = FileArtifactService(root_dir=tmp_path / "artifacts")
  save_args = {
      "app_name": "app",
      "user_id": "user",
      "session_id": "session",
      "filename": "report.txt",
  }
  artifact_dir, _ = service._artifact_dir(**save_args)
  versions_dir = file_artifact_service._versions_dir(artifact_dir)
  (versions_dir / ".0.pending").mkdir(parents=True)

  version = await service.save_artifact(
      **save_args,
      artifact=types.Part(text="complete"),
  )

  assert version == 1
  assert await service.list_versions(**save_args) == [1]
  # The abandoned reservation holds version 0 permanently; it is skipped, not
  # reclaimed.
  assert (versions_dir / ".0.pending").is_dir()


@pytest.mark.asyncio
async def test_file_save_artifact_never_republishes_existing_version(tmp_path):
  service = FileArtifactService(root_dir=tmp_path / "artifacts")
  save_args = {
      "app_name": "app",
      "user_id": "user",
      "session_id": "session",
      "filename": "report.txt",
  }
  await service.save_artifact(**save_args, artifact=types.Part(text="first"))

  # A save that reads the version list before a concurrent save publishes
  # version 0 starts its reservation at 0. Publishing must still not land on
  # the version already on disk.
  with mock.patch.object(
      file_artifact_service, "_list_versions_on_disk", return_value=[]
  ):
    version = await service.save_artifact(
        **save_args, artifact=types.Part(text="second")
    )

  assert version == 1
  assert await service.list_versions(**save_args) == [0, 1]
  first = await service.load_artifact(**save_args, version=0)
  assert first is not None and first.text == "first"
  assert not list(service.root_dir.rglob("*.pending"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("filename", "session_id"),
    [
        ("../escape.txt", "sess123"),
        (r"..\escape.txt", "sess123"),
        ("folder/../alias.txt", "sess123"),
        (r"folder\..\alias.txt", "sess123"),
        (r"folder/..\alias.txt", "sess123"),
        ("user:../escape.txt", "sess123"),
        (r"user:..\escape.txt", "sess123"),
        (r"user:folder\..\alias.txt", "sess123"),
        ("/absolute/path.txt", "sess123"),
        ("user:/absolute/path.txt", None),
        (r"C:\absolute\path.txt", "sess123"),
        ("C:/absolute/path.txt", "sess123"),
        ("C:drive-relative.txt", "sess123"),
        (r"\\server\share\file.txt", "sess123"),
        ("//server/share/file.txt", "sess123"),
        (r"\rooted\file.txt", "sess123"),
    ],
)
async def test_file_save_artifact_rejects_out_of_scope_paths(
    tmp_path, filename, session_id
):
  """FileArtifactService prevents path traversal outside of its storage roots."""
  artifact_service = FileArtifactService(root_dir=tmp_path / "artifacts")
  part = types.Part(text="content")
  with pytest.raises(InputValidationError):
    await artifact_service.save_artifact(
        app_name="myapp",
        user_id="user123",
        session_id=session_id,
        filename=filename,
        artifact=part,
    )


@pytest.mark.asyncio
async def test_file_rejects_user_id_that_collides_with_session_scope(
    tmp_path,
):
  """A user_id embedding "/sessions/<id>" must not resolve into another
  caller's session-scoped directory.
  """
  artifact_service = FileArtifactService(root_dir=tmp_path / "artifacts")
  await artifact_service.save_artifact(
      app_name="app",
      user_id="victim",
      session_id="s1",
      filename="notes.txt",
      artifact=types.Part(text="victim data"),
  )
  with pytest.raises(InputValidationError):
    await artifact_service.save_artifact(
        app_name="app",
        user_id="victim/sessions/s1",
        filename="user:notes.txt",
        artifact=types.Part(text="attacker data"),
    )
  loaded = await artifact_service.load_artifact(
      app_name="app",
      user_id="victim",
      session_id="s1",
      filename="notes.txt",
  )
  assert loaded.text == "victim data"


INVALID_PATH_SEGMENT_CASES = (
    ("../escape", "must not contain traversal segments"),
    ("../../etc", "must not contain traversal segments"),
    ("foo/../../bar", "must not contain traversal segments"),
    ("..", "must not contain traversal segments"),
    (".", "must not contain traversal segments"),
    ("null\x00byte", "must not contain null bytes"),
    ("", "must not be empty"),
    ("   ", "must not be empty"),
    ("\t\n", "must not be empty"),
    ("/etc/passwd", "must not be an absolute path or start with a slash"),
    ("/leading/slash", "must not be an absolute path or start with a slash"),
    (
        "\\leading\\backslash",
        "must not be an absolute path or start with a slash",
    ),
    (r"C:\absolute", "must not be drive-qualified"),
    ("C:/absolute", "must not be drive-qualified"),
    ("C:drive-relative", "must not be drive-qualified"),
    ("victim/sessions/s1", "must not contain reserved path segments"),
    ("victim/artifacts", "must not contain reserved path segments"),
    ("victim/apps", "must not contain reserved path segments"),
    ("victim/users", "must not contain reserved path segments"),
    ("victim/versions", "must not contain reserved path segments"),
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        ArtifactServiceType.FSSPEC_MEMORY,
    ],
)
@pytest.mark.parametrize(
    "user_id",
    [
        "group/user123",
        "mdbuser/username",
    ],
)
async def test_save_and_load_namespaced_user_id_succeeds(
    service_type, user_id, artifact_service_factory
):
  """ArtifactService implementations permit namespaced user IDs."""
  service = artifact_service_factory(service_type)
  artifact = types.Part.from_bytes(data=b"data", mime_type="text/plain")
  app_name = "projects/123/locations/us-central1/reasoningEngines/456"
  await service.save_artifact(
      app_name=app_name,
      user_id=user_id,
      session_id="sess123",
      filename="safe.txt",
      artifact=artifact,
  )
  loaded = await service.load_artifact(
      app_name=app_name,
      user_id=user_id,
      session_id="sess123",
      filename="safe.txt",
  )
  assert loaded.inline_data.data == b"data"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        ArtifactServiceType.FSSPEC_MEMORY,
    ],
)
@pytest.mark.parametrize("app_name,match", INVALID_PATH_SEGMENT_CASES)
async def test_save_artifact_rejects_traversal_in_app_name(
    service_type, app_name, match, artifact_service_factory
):
  """Artifact services reject app names that escape their storage scope."""
  service = artifact_service_factory(service_type)
  artifact = types.Part.from_bytes(data=b"data", mime_type="text/plain")
  with pytest.raises(InputValidationError, match=match):
    await service.save_artifact(
        app_name=app_name,
        user_id="user123",
        filename="user:safe.txt",
        artifact=artifact,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        ArtifactServiceType.FSSPEC_MEMORY,
    ],
)
@pytest.mark.parametrize("user_id,match", INVALID_PATH_SEGMENT_CASES)
async def test_save_artifact_rejects_traversal_in_user_id(
    service_type, user_id, match, artifact_service_factory
):
  """ArtifactService implementations reject user_id values that escape directory."""
  service = artifact_service_factory(service_type)
  artifact = types.Part.from_bytes(data=b"data", mime_type="text/plain")
  with pytest.raises(InputValidationError, match=match):
    await service.save_artifact(
        app_name="myapp",
        user_id=user_id,
        filename="user:safe.txt",
        artifact=artifact,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        ArtifactServiceType.FSSPEC_MEMORY,
    ],
)
@pytest.mark.parametrize("session_id,match", INVALID_PATH_SEGMENT_CASES)
async def test_save_artifact_rejects_traversal_in_session_id(
    service_type, session_id, match, artifact_service_factory
):
  """ArtifactService implementations reject session_id values that escape directory."""
  service = artifact_service_factory(service_type)
  artifact = types.Part.from_bytes(data=b"data", mime_type="text/plain")
  with pytest.raises(InputValidationError, match=match):
    await service.save_artifact(
        app_name="myapp",
        user_id="user123",
        session_id=session_id,
        filename="safe.txt",
        artifact=artifact,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        ArtifactServiceType.FSSPEC_MEMORY,
    ],
)
@pytest.mark.parametrize("app_name,match", INVALID_PATH_SEGMENT_CASES)
async def test_load_artifact_rejects_traversal_in_app_name(
    service_type, app_name, match, artifact_service_factory
):
  """Artifact services reject app names that escape their storage scope."""
  service = artifact_service_factory(service_type)
  with pytest.raises(InputValidationError, match=match):
    await service.load_artifact(
        app_name=app_name,
        user_id="user123",
        filename="user:safe.txt",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        ArtifactServiceType.FSSPEC_MEMORY,
    ],
)
@pytest.mark.parametrize("user_id,match", INVALID_PATH_SEGMENT_CASES)
async def test_load_artifact_rejects_traversal_in_user_id(
    service_type, user_id, match, artifact_service_factory
):
  """ArtifactService implementations reject user_id values that escape directory."""
  service = artifact_service_factory(service_type)
  with pytest.raises(InputValidationError, match=match):
    await service.load_artifact(
        app_name="myapp",
        user_id=user_id,
        filename="user:safe.txt",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        ArtifactServiceType.FSSPEC_MEMORY,
    ],
)
@pytest.mark.parametrize("session_id,match", INVALID_PATH_SEGMENT_CASES)
async def test_load_artifact_rejects_traversal_in_session_id(
    service_type, session_id, match, artifact_service_factory
):
  """ArtifactService implementations reject session_id values that escape directory."""
  service = artifact_service_factory(service_type)
  with pytest.raises(InputValidationError, match=match):
    await service.load_artifact(
        app_name="myapp",
        user_id="user123",
        session_id=session_id,
        filename="safe.txt",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        ArtifactServiceType.FSSPEC_MEMORY,
    ],
)
@pytest.mark.parametrize("app_name,match", INVALID_PATH_SEGMENT_CASES)
async def test_delete_artifact_rejects_traversal_in_app_name(
    service_type, app_name, match, artifact_service_factory
):
  """Artifact services reject app names that escape their storage scope."""
  service = artifact_service_factory(service_type)
  with pytest.raises(InputValidationError, match=match):
    await service.delete_artifact(
        app_name=app_name,
        user_id="user123",
        filename="user:safe.txt",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        ArtifactServiceType.FSSPEC_MEMORY,
    ],
)
@pytest.mark.parametrize("user_id,match", INVALID_PATH_SEGMENT_CASES)
async def test_delete_artifact_rejects_traversal_in_user_id(
    service_type, user_id, match, artifact_service_factory
):
  """ArtifactService implementations reject user_id values that escape directory."""
  service = artifact_service_factory(service_type)
  with pytest.raises(InputValidationError, match=match):
    await service.delete_artifact(
        app_name="myapp",
        user_id=user_id,
        filename="user:safe.txt",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        ArtifactServiceType.FSSPEC_MEMORY,
    ],
)
@pytest.mark.parametrize("session_id,match", INVALID_PATH_SEGMENT_CASES)
async def test_delete_artifact_rejects_traversal_in_session_id(
    service_type, session_id, match, artifact_service_factory
):
  """ArtifactService implementations reject session_id values that escape directory."""
  service = artifact_service_factory(service_type)
  with pytest.raises(InputValidationError, match=match):
    await service.delete_artifact(
        app_name="myapp",
        user_id="user123",
        session_id=session_id,
        filename="safe.txt",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        ArtifactServiceType.FSSPEC_MEMORY,
    ],
)
@pytest.mark.parametrize("app_name,match", INVALID_PATH_SEGMENT_CASES)
async def test_list_artifact_keys_rejects_traversal_in_app_name(
    service_type, app_name, match, artifact_service_factory
):
  """Artifact services reject app names that escape their storage scope."""
  service = artifact_service_factory(service_type)
  with pytest.raises(InputValidationError, match=match):
    await service.list_artifact_keys(
        app_name=app_name,
        user_id="user123",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        ArtifactServiceType.FSSPEC_MEMORY,
    ],
)
@pytest.mark.parametrize("user_id,match", INVALID_PATH_SEGMENT_CASES)
async def test_list_artifact_keys_rejects_traversal_in_user_id(
    service_type, user_id, match, artifact_service_factory
):
  """ArtifactService implementations reject user_id values that escape directory."""
  service = artifact_service_factory(service_type)
  with pytest.raises(InputValidationError, match=match):
    await service.list_artifact_keys(
        app_name="myapp",
        user_id=user_id,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        ArtifactServiceType.FSSPEC_MEMORY,
    ],
)
@pytest.mark.parametrize("session_id,match", INVALID_PATH_SEGMENT_CASES)
async def test_list_artifact_keys_rejects_traversal_in_session_id(
    service_type, session_id, match, artifact_service_factory
):
  """ArtifactService implementations reject session_id values that escape directory."""
  service = artifact_service_factory(service_type)
  with pytest.raises(InputValidationError, match=match):
    await service.list_artifact_keys(
        app_name="myapp",
        user_id="user123",
        session_id=session_id,
    )


@pytest.mark.asyncio
async def test_file_save_artifact_rejects_absolute_path_within_scope(tmp_path):
  """Absolute filenames are rejected even when they point inside the scope."""
  artifact_service = FileArtifactService(root_dir=tmp_path / "artifacts")
  absolute_in_scope = (
      tmp_path
      / "artifacts"
      / "apps"
      / "myapp"
      / "users"
      / "user123"
      / "artifacts"
      / "diagram.png"
  )
  part = types.Part(text="content")
  with pytest.raises(InputValidationError):
    await artifact_service.save_artifact(
        app_name="myapp",
        user_id="user123",
        session_id=None,
        filename=str(absolute_in_scope),
        artifact=part,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        FSSPEC_MEMORY_REQUIRES_METADATA,
    ],
)
async def test_artifact_reference_allows_same_session_scope(
    service_type, artifact_service_factory
):
  """ArtifactService allows references inside the same session scope."""
  artifact_service = artifact_service_factory(service_type)

  await artifact_service.save_artifact(
      app_name="app0",
      user_id="user0",
      session_id="sess0",
      filename="source.txt",
      artifact=types.Part(text="hello"),
  )

  ref = types.Part(
      file_data=types.FileData(
          file_uri=(
              "artifact://apps/app0/users/user0/sessions/sess0/"
              "artifacts/source.txt/versions/0"
          ),
          mime_type="text/plain",
      )
  )
  await artifact_service.save_artifact(
      app_name="app0",
      user_id="user0",
      session_id="sess0",
      filename="ref.txt",
      artifact=ref,
  )

  loaded = await artifact_service.load_artifact(
      app_name="app0",
      user_id="user0",
      session_id="sess0",
      filename="ref.txt",
  )
  assert loaded == types.Part(text="hello")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        FSSPEC_MEMORY_REQUIRES_METADATA,
    ],
)
async def test_artifact_reference_allows_same_user_user_scope(
    service_type, artifact_service_factory
):
  """ArtifactService allows references to user-scoped files from same user."""
  artifact_service = artifact_service_factory(service_type)

  await artifact_service.save_artifact(
      app_name="app0",
      user_id="user0",
      session_id="sess0",
      filename="user:profile.txt",
      artifact=types.Part(text="profile"),
  )

  ref = types.Part(
      file_data=types.FileData(
          file_uri=(
              "artifact://apps/app0/users/user0/artifacts/"
              "user:profile.txt/versions/0"
          ),
          mime_type="text/plain",
      )
  )
  await artifact_service.save_artifact(
      app_name="app0",
      user_id="user0",
      session_id="sess1",
      filename="ref.txt",
      artifact=ref,
  )

  loaded = await artifact_service.load_artifact(
      app_name="app0",
      user_id="user0",
      session_id="sess1",
      filename="ref.txt",
  )
  assert loaded == types.Part(text="profile")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        FSSPEC_MEMORY_REQUIRES_METADATA,
    ],
)
async def test_artifact_reference_rejects_cross_user_on_save(
    service_type, artifact_service_factory
):
  """ArtifactService rejects references to different users on save."""
  artifact_service = artifact_service_factory(service_type)

  await artifact_service.save_artifact(
      app_name="app0",
      user_id="victim",
      session_id="victim-sess",
      filename="user:secret.txt",
      artifact=types.Part(text="secret"),
  )

  ref = types.Part(
      file_data=types.FileData(
          file_uri=(
              "artifact://apps/app0/users/victim/artifacts/"
              "user:secret.txt/versions/0"
          ),
          mime_type="text/plain",
      )
  )
  with pytest.raises(InputValidationError, match="same app and user scope"):
    await artifact_service.save_artifact(
        app_name="app0",
        user_id="attacker",
        session_id="attacker-sess",
        filename="ref.txt",
        artifact=ref,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        FSSPEC_MEMORY_REQUIRES_METADATA,
    ],
)
async def test_artifact_reference_rejects_cross_app_on_save(
    service_type, artifact_service_factory
):
  """ArtifactService rejects references to different apps on save."""
  artifact_service = artifact_service_factory(service_type)

  await artifact_service.save_artifact(
      app_name="victim-app",
      user_id="user0",
      session_id="sess0",
      filename="user:secret.txt",
      artifact=types.Part(text="secret"),
  )

  ref = types.Part(
      file_data=types.FileData(
          file_uri=(
              "artifact://apps/victim-app/users/user0/artifacts/"
              "user:secret.txt/versions/0"
          ),
          mime_type="text/plain",
      )
  )
  with pytest.raises(InputValidationError, match="same app and user scope"):
    await artifact_service.save_artifact(
        app_name="attacker-app",
        user_id="user0",
        session_id="sess0",
        filename="ref.txt",
        artifact=ref,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        FSSPEC_MEMORY_REQUIRES_METADATA,
    ],
)
async def test_artifact_reference_rejects_cross_session_on_load(
    service_type, artifact_service_factory
):
  """ArtifactService rejects modified references to different sessions on load."""
  artifact_service = artifact_service_factory(service_type)

  await artifact_service.save_artifact(
      app_name="app0",
      user_id="user0",
      session_id="sess0",
      filename="source.txt",
      artifact=types.Part(text="source"),
  )
  await artifact_service.save_artifact(
      app_name="app0",
      user_id="user0",
      session_id="sess1",
      filename="source.txt",
      artifact=types.Part(text="other-session"),
  )

  ref = types.Part(
      file_data=types.FileData(
          file_uri=(
              "artifact://apps/app0/users/user0/sessions/sess0/"
              "artifacts/source.txt/versions/0"
          ),
          mime_type="text/plain",
      )
  )
  await artifact_service.save_artifact(
      app_name="app0",
      user_id="user0",
      session_id="sess0",
      filename="ref.txt",
      artifact=ref,
  )

  new_uri = (
      "artifact://apps/app0/users/user0/sessions/sess1/"
      "artifacts/source.txt/versions/0"
  )
  # Manually modify the stored reference URI to point to a different session.
  if service_type == ArtifactServiceType.GCS:
    blob_name = artifact_service._get_blob_name(
        "app0", "user0", "ref.txt", 0, "sess0"
    )
    blob = artifact_service.bucket.get_blob(blob_name)
    blob.metadata["adkFileUri"] = new_uri
  elif service_type in (
      ArtifactServiceType.FSSPEC,
      ArtifactServiceType.FSSPEC_AZURE,
  ):
    ref_key = "test_bucket/app0/user0/sess0/ref.txt/0"
    artifact_service._fs.objects[ref_key][1]["metadata"]["adkFileUri"] = new_uri
  elif service_type == ArtifactServiceType.FSSPEC_S3:
    ref_key = "test_bucket/app0/user0/sess0/ref.txt/0"
    artifact_service._fs.head_metadata[ref_key]["adkfileuri"] = new_uri
  elif service_type == ArtifactServiceType.IN_MEMORY:
    ref_path = artifact_service._artifact_path(
        "app0", "user0", "ref.txt", "sess0"
    )
    artifact_service.artifacts[ref_path][0].data.file_data.file_uri = new_uri
  elif service_type == ArtifactServiceType.FILE:
    ref_dir, _ = artifact_service._artifact_dir(
        app_name="app0", user_id="user0", session_id="sess0", filename="ref.txt"
    )
    metadata_path = file_artifact_service._metadata_path(ref_dir, 0)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["fileUri"] = new_uri
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

  with pytest.raises(InputValidationError, match="same session scope"):
    await artifact_service.load_artifact(
        app_name="app0",
        user_id="user0",
        session_id="sess0",
        filename="ref.txt",
    )


class TestEnsurePart:
  """Tests for the ensure_part normalization helper."""

  def test_returns_part_unchanged(self):
    """A types.Part instance passes through without modification."""
    part = types.Part.from_bytes(data=b"hello", mime_type="text/plain")
    result = ensure_part(part)
    assert result is part

  def test_converts_camel_case_dict(self):
    """A camelCase dict (Agentspace format) is converted to types.Part."""
    raw = {"inlineData": {"mimeType": "image/png", "data": "dGVzdA=="}}
    result = ensure_part(raw)
    assert isinstance(result, types.Part)
    assert result.inline_data is not None
    assert result.inline_data.mime_type == "image/png"

  def test_converts_snake_case_dict(self):
    """A snake_case dict is converted to types.Part."""
    raw = {"inline_data": {"mime_type": "text/plain", "data": "aGVsbG8="}}
    result = ensure_part(raw)
    assert isinstance(result, types.Part)
    assert result.inline_data is not None
    assert result.inline_data.mime_type == "text/plain"

  def test_converts_text_dict(self):
    """A dict with 'text' key is converted to types.Part."""
    raw = {"text": "hello world"}
    result = ensure_part(raw)
    assert isinstance(result, types.Part)
    assert result.text == "hello world"


# ---------------------------------------------------------------------------
# GCS file_data (URI reference) tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio  # type: ignore[untyped-decorator]
async def test_gcs_save_artifact_with_external_gcs_uri() -> None:
  """GcsArtifactService saves and loads a gs:// file_data URI reference."""
  service = mock_gcs_artifact_service()  # type: ignore[no-untyped-call]
  artifact = types.Part(
      file_data=types.FileData(
          file_uri="gs://my-bucket/report.pdf",
          mime_type="application/pdf",
      )
  )

  version = await service.save_artifact(
      app_name="app",
      user_id="user1",
      session_id="sess1",
      filename="report.pdf",
      artifact=artifact,
  )
  assert version == 0

  loaded = await service.load_artifact(
      app_name="app",
      user_id="user1",
      session_id="sess1",
      filename="report.pdf",
  )
  assert loaded is not None
  assert loaded.file_data is not None
  assert loaded.file_data.file_uri == "gs://my-bucket/report.pdf"
  assert loaded.file_data.mime_type == "application/pdf"


@pytest.mark.asyncio  # type: ignore[untyped-decorator]
async def test_gcs_save_artifact_with_artifact_ref_uri() -> None:
  """GcsArtifactService saves and recursively loads an internal artifact:// URI reference."""
  service = mock_gcs_artifact_service()  # type: ignore[no-untyped-call]

  # Save the referenced (source) artifact first.
  source_artifact = types.Part(text="source content")
  await service.save_artifact(
      app_name="app",
      user_id="user1",
      session_id="sess1",
      filename="source.txt",
      artifact=source_artifact,
  )

  artifact_ref_uri = "artifact://apps/app/users/user1/sessions/sess1/artifacts/source.txt/versions/0"
  artifact = types.Part(
      file_data=types.FileData(
          file_uri=artifact_ref_uri,
          mime_type="text/plain",
      )
  )

  version = await service.save_artifact(
      app_name="app",
      user_id="user1",
      session_id="sess1",
      filename="ref.txt",
      artifact=artifact,
  )
  assert version == 0

  loaded = await service.load_artifact(
      app_name="app",
      user_id="user1",
      session_id="sess1",
      filename="ref.txt",
  )
  assert loaded is not None
  assert loaded.text == "source content"


@pytest.mark.asyncio  # type: ignore[untyped-decorator]
async def test_gcs_save_artifact_file_data_without_mime_type() -> None:
  """GcsArtifactService handles file_data with no mime_type."""
  service = mock_gcs_artifact_service()  # type: ignore[no-untyped-call]
  artifact = types.Part(
      file_data=types.FileData(file_uri="gs://my-bucket/data.bin")
  )

  version = await service.save_artifact(
      app_name="app",
      user_id="user1",
      session_id="sess1",
      filename="data.bin",
      artifact=artifact,
  )
  assert version == 0

  loaded = await service.load_artifact(
      app_name="app",
      user_id="user1",
      session_id="sess1",
      filename="data.bin",
  )
  assert loaded is not None
  assert loaded.file_data is not None
  assert loaded.file_data.file_uri == "gs://my-bucket/data.bin"


@pytest.mark.asyncio  # type: ignore[untyped-decorator]
async def test_gcs_save_artifact_file_data_missing_uri_raises() -> None:
  """GcsArtifactService raises InputValidationError when file_uri is empty."""
  service = mock_gcs_artifact_service()  # type: ignore[no-untyped-call]
  artifact = types.Part(file_data=types.FileData(file_uri=""))

  with pytest.raises(InputValidationError):
    await service.save_artifact(
        app_name="app",
        user_id="user1",
        session_id="sess1",
        filename="empty.bin",
        artifact=artifact,
    )


@pytest.mark.asyncio  # type: ignore[untyped-decorator]
async def test_gcs_save_artifact_file_data_invalid_uri_raises() -> None:
  """GcsArtifactService raises InputValidationError when file_uri is an invalid artifact:// URI template."""
  service = mock_gcs_artifact_service()  # type: ignore[no-untyped-call]
  artifact = types.Part(
      file_data=types.FileData(
          file_uri="artifact://apps/app/invalid",
          mime_type="text/plain",
      )
  )

  with pytest.raises(InputValidationError):
    await service.save_artifact(
        app_name="app",
        user_id="user1",
        session_id="sess1",
        filename="invalid_ref.txt",
        artifact=artifact,
    )


@pytest.mark.asyncio  # type: ignore[untyped-decorator]
async def test_gcs_save_artifact_metadata_namespacing_and_mime() -> None:
  """GcsArtifactService saves file_data using namespaced metadata keys."""
  service = mock_gcs_artifact_service()  # type: ignore[no-untyped-call]
  artifact = types.Part(
      file_data=types.FileData(
          file_uri="gs://my-bucket/report.pdf",
          mime_type="application/pdf",
      )
  )

  await service.save_artifact(
      app_name="app",
      user_id="user1",
      session_id="sess1",
      filename="report.pdf",
      artifact=artifact,
  )

  blob_name = service._get_blob_name("app", "user1", "report.pdf", 0, "sess1")
  blob = service.bucket.get_blob(blob_name)
  assert blob is not None
  assert blob.metadata.get("adkFileUri") == "gs://my-bucket/report.pdf"
  assert blob.metadata.get("adkFileMimeType") == "application/pdf"
  assert "file_uri" not in blob.metadata


@pytest.mark.asyncio  # type: ignore[untyped-decorator]
async def test_gcs_save_artifact_reserves_concurrent_versions() -> None:
  """GcsArtifactService gives two overlapping saves distinct versions."""
  service = mock_gcs_artifact_service()  # type: ignore[no-untyped-call]
  original_list_versions = service._list_versions
  first_reads = threading.Barrier(2)
  calls_lock = threading.Lock()
  synchronized_calls = 0

  def synchronize_initial_reads(**kwargs: Any) -> list[int]:
    nonlocal synchronized_calls
    versions = original_list_versions(**kwargs)
    with calls_lock:
      synchronized_calls += 1
      should_wait = synchronized_calls <= 2
    if should_wait:
      first_reads.wait(timeout=5)
    return versions

  save_args = {
      "app_name": "app",
      "user_id": "user1",
      "session_id": "sess1",
      "filename": "report.txt",
  }
  with mock.patch.object(
      service,
      "_list_versions",
      side_effect=synchronize_initial_reads,
  ):
    saved_versions = await asyncio.gather(
        service.save_artifact(
            **save_args,
            artifact=types.Part(text="first"),
        ),
        service.save_artifact(
            **save_args,
            artifact=types.Part(text="second"),
        ),
    )

  assert sorted(saved_versions) == [0, 1]
  assert await service.list_versions(**save_args) == [0, 1]

  loaded_texts: set[str] = set()
  for version in saved_versions:
    artifact = await service.load_artifact(**save_args, version=version)
    assert artifact is not None
    assert artifact.text is not None
    loaded_texts.add(artifact.text)
  assert loaded_texts == {"first", "second"}


@pytest.mark.asyncio  # type: ignore[untyped-decorator]
async def test_gcs_save_artifact_bounds_version_retries() -> None:
  """GcsArtifactService stops retrying and raises under sustained contention."""
  service = mock_gcs_artifact_service()  # type: ignore[no-untyped-call]
  save_args = {
      "app_name": "app",
      "user_id": "user1",
      "session_id": "sess1",
      "filename": "report.txt",
  }
  max_attempts = gcs_artifact_service._MAX_SAVE_VERSION_ATTEMPTS
  # Every version the save can reach is already taken, so no attempt wins the
  # precondition and only the cap can end the loop. The empty version list is
  # what a save sees when concurrent saves keep claiming versions behind it.
  for version in range(max_attempts + 5):
    blob_name = service._get_blob_name(
        "app", "user1", "report.txt", version, "sess1"
    )
    service.bucket.blob(blob_name).upload_from_string("taken")

  with mock.patch.object(service, "_list_versions", return_value=[]):
    with mock.patch.object(
        service.bucket, "blob", wraps=service.bucket.blob
    ) as blob_calls:
      with pytest.raises(PreconditionFailed):
        await service.save_artifact(
            **save_args, artifact=types.Part(text="new")
        )

  assert blob_calls.call_count == max_attempts


@pytest.mark.asyncio  # type: ignore[untyped-decorator]
async def test_gcs_load_artifact_file_data_fallback_compatibility() -> None:
  """GcsArtifactService loads file_data with old file_uri metadata key for backward compatibility."""
  service = mock_gcs_artifact_service()  # type: ignore[no-untyped-call]
  blob_name = service._get_blob_name(
      "app", "user1", "old_report.pdf", 0, "sess1"
  )
  blob = service.bucket.blob(blob_name)
  # Manually setup metadata with old key
  blob.metadata = {"file_uri": "gs://my-bucket/old_report.pdf"}
  blob.upload_from_string(b"", content_type="application/pdf")

  loaded = await service.load_artifact(
      app_name="app",
      user_id="user1",
      session_id="sess1",
      filename="old_report.pdf",
  )
  assert loaded is not None
  assert loaded.file_data is not None
  assert loaded.file_data.file_uri == "gs://my-bucket/old_report.pdf"
  assert loaded.file_data.mime_type == "application/pdf"


@pytest.mark.asyncio  # type: ignore[untyped-decorator]
async def test_gcs_load_artifact_file_data_empty_display_name_is_none() -> None:
  """GcsArtifactService loads an empty stored display name as None."""
  service = mock_gcs_artifact_service()  # type: ignore[no-untyped-call]
  blob_name = service._get_blob_name("app", "user1", "report.pdf", 0, "sess1")
  blob = service.bucket.blob(blob_name)
  blob.metadata = {
      "adkFileUri": "gs://my-bucket/report.pdf",
      "adkDisplayName": "",
  }
  blob.upload_from_string(b"", content_type="application/pdf")

  loaded = await service.load_artifact(
      app_name="app",
      user_id="user1",
      session_id="sess1",
      filename="report.pdf",
  )

  assert loaded == types.Part(
      file_data=types.FileData(
          file_uri="gs://my-bucket/report.pdf", mime_type="application/pdf"
      )
  )


@pytest.mark.asyncio  # type: ignore[untyped-decorator]
async def test_gcs_list_versions_is_sorted_numerically() -> None:
  """GcsArtifactService orders versions numerically, not lexicographically."""
  service = mock_gcs_artifact_service()  # type: ignore[no-untyped-call]
  scope = {"app_name": "app", "user_id": "user1", "session_id": "sess1"}

  for i in range(12):
    await service.save_artifact(
        **scope,
        filename="notes.txt",
        artifact=types.Part.from_text(text=f"v{i}"),
    )

  assert await service.list_versions(**scope, filename="notes.txt") == list(
      range(12)
  )


@pytest.mark.asyncio  # type: ignore[untyped-decorator]
async def test_gcs_list_versions_skips_blobs_without_a_version_suffix() -> None:
  """GcsArtifactService ignores stored objects that are not versions."""
  service = mock_gcs_artifact_service()  # type: ignore[no-untyped-call]
  scope = {"app_name": "app", "user_id": "user1", "session_id": "sess1"}

  await service.save_artifact(
      **scope, filename="notes.txt", artifact=types.Part.from_text(text="v0")
  )
  for suffix in ("checkpoint", "01"):
    stray = service.bucket.blob(f"app/user1/sess1/notes.txt/{suffix}")
    stray.upload_from_string(b"", content_type="text/plain")

  assert await service.list_versions(**scope, filename="notes.txt") == [0]
  assert await service.load_artifact(**scope, filename="notes.txt") is not None


@pytest.mark.asyncio  # type: ignore[untyped-decorator]
async def test_gcs_list_artifact_keys_skips_blobs_without_a_version_suffix(
    caplog: pytest.LogCaptureFixture,
) -> None:
  """GcsArtifactService lists only keys that have at least one version."""
  service = mock_gcs_artifact_service()  # type: ignore[no-untyped-call]
  scope = {"app_name": "app", "user_id": "user1", "session_id": "sess1"}
  for filename in ("quarter/report.txt", "user:profile.json"):
    for _ in range(2):
      await service.save_artifact(
          **scope, filename=filename, artifact=types.Part.from_text(text="v")
      )
  for stray_name in (
      "app/user1/sess1/stray.txt",
      "app/user1/sess1/quarter/raw.csv",
      "app/user1/sess1/quarter/empty/",
      "app/user1/sess1/invalid/notes.txt",
      "app/user1/sess1/padded.txt/01",
      "app/user1/sess1/user:session.json/0",
      "app/user1/user/stray.txt",
      "app/user1/user/user:profile.json/latest",
      "app/user1/user/user:padded.json/01",
      "app/user1/user/exports/",
      "app/user1/user/exports/2026",
  ):
    service.bucket.blob(stray_name).upload_from_string(b"")

  with caplog.at_level(logging.WARNING):
    keys = await service.list_artifact_keys(**scope)

  assert keys == ["quarter/report.txt", "user:profile.json"]
  assert not caplog.records
  for key in keys:
    assert await service.list_versions(**scope, filename=key) == [0, 1]
    assert await service.load_artifact(**scope, filename=key) is not None
  assert await service.list_artifact_keys(app_name="app", user_id="user1") == [
      "user:profile.json"
  ]


@pytest.mark.asyncio  # type: ignore[untyped-decorator]
async def test_gcs_load_artifact_returns_none_for_missing_version() -> None:
  """GcsArtifactService returns None instead of surfacing a storage 404."""
  service = mock_gcs_artifact_service()  # type: ignore[no-untyped-call]
  scope = {"app_name": "app", "user_id": "user1", "session_id": "sess1"}

  await service.save_artifact(
      **scope, filename="notes.txt", artifact=types.Part.from_text(text="v0")
  )

  assert (
      await service.load_artifact(**scope, filename="notes.txt", version=7)
      is None
  )


@pytest.mark.asyncio  # type: ignore[untyped-decorator]
async def test_gcs_get_authenticated_url_latest_version() -> None:
  """GcsArtifactService generates an authenticated URL for latest version."""
  service = mock_gcs_artifact_service()  # type: ignore[no-untyped-call]
  scope = {"app_name": "app", "user_id": "user1", "session_id": "sess1"}

  await service.save_artifact(
      **scope, filename="notes.txt", artifact=types.Part.from_text(text="v0")
  )
  await service.save_artifact(
      **scope, filename="notes.txt", artifact=types.Part.from_text(text="v1")
  )

  url = await service.get_authenticated_url(**scope, filename="notes.txt")
  assert (
      url
      == "https://storage.cloud.google.com/test_bucket/app/user1/sess1/notes.txt/1"
  )


@pytest.mark.asyncio  # type: ignore[untyped-decorator]
async def test_gcs_get_authenticated_url_specific_version() -> None:
  """GcsArtifactService generates an authenticated URL for a specific version."""
  service = mock_gcs_artifact_service()  # type: ignore[no-untyped-call]
  scope = {"app_name": "app", "user_id": "user1", "session_id": "sess1"}

  await service.save_artifact(
      **scope, filename="notes.txt", artifact=types.Part.from_text(text="v0")
  )
  await service.save_artifact(
      **scope, filename="notes.txt", artifact=types.Part.from_text(text="v1")
  )

  url = await service.get_authenticated_url(
      **scope, filename="notes.txt", version=0
  )
  assert (
      url
      == "https://storage.cloud.google.com/test_bucket/app/user1/sess1/notes.txt/0"
  )


@pytest.mark.asyncio  # type: ignore[untyped-decorator]
async def test_gcs_get_authenticated_url_returns_none_for_missing() -> None:
  """GcsArtifactService returns None for authenticated URL of missing artifact."""
  service = mock_gcs_artifact_service()  # type: ignore[no-untyped-call]
  scope = {"app_name": "app", "user_id": "user1", "session_id": "sess1"}

  assert (
      await service.get_authenticated_url(**scope, filename="nonexistent.txt")
      is None
  )


@pytest.mark.asyncio  # type: ignore[untyped-decorator]
async def test_gcs_get_signed_url_latest_version() -> None:
  """GcsArtifactService generates a signed URL for latest version."""
  service = mock_gcs_artifact_service()  # type: ignore[no-untyped-call]
  scope = {"app_name": "app", "user_id": "user1", "session_id": "sess1"}

  await service.save_artifact(
      **scope, filename="notes.txt", artifact=types.Part.from_text(text="v0")
  )

  url = await service.get_signed_url(
      **scope,
      filename="notes.txt",
      expiration=timedelta(hours=2),
  )
  assert (
      url
      == "https://storage.example.com/test_bucket/app/user1/sess1/notes.txt/0?signed=true&method=GET"
  )


@pytest.mark.asyncio  # type: ignore[untyped-decorator]
async def test_gcs_get_signed_url_with_signing_version() -> None:
  """GcsArtifactService forwards signing_version to blob.generate_signed_url."""
  service = mock_gcs_artifact_service()  # type: ignore[no-untyped-call]
  scope = {"app_name": "app", "user_id": "user1", "session_id": "sess1"}

  await service.save_artifact(
      **scope, filename="notes.txt", artifact=types.Part.from_text(text="v0")
  )
  await service.save_artifact(
      **scope, filename="notes.txt", artifact=types.Part.from_text(text="v1")
  )

  url = await service.get_signed_url(
      **scope,
      filename="notes.txt",
      version=0,
      signing_version="v4",
  )
  assert (
      url
      == "https://storage.example.com/test_bucket/app/user1/sess1/notes.txt/0?signed=true&method=GET&version=v4"
  )


@pytest.mark.asyncio  # type: ignore[untyped-decorator]
async def test_gcs_get_signed_url_returns_none_for_missing() -> None:
  """GcsArtifactService returns None for signed URL of missing artifact."""
  service = mock_gcs_artifact_service()  # type: ignore[no-untyped-call]
  scope = {"app_name": "app", "user_id": "user1", "session_id": "sess1"}

  assert (
      await service.get_signed_url(**scope, filename="nonexistent.txt") is None
  )


@pytest.mark.asyncio  # type: ignore[untyped-decorator]
async def test_gcs_get_authenticated_url_encodes_special_characters() -> None:
  """GcsArtifactService percent-encodes special characters in authenticated URL."""
  service = mock_gcs_artifact_service()  # type: ignore[no-untyped-call]
  scope = {"app_name": "app", "user_id": "user1", "session_id": "sess1"}

  await service.save_artifact(
      **scope,
      filename="notes#1?v=100%real name.txt",
      artifact=types.Part.from_text(text="v0"),
  )

  url = await service.get_authenticated_url(
      **scope, filename="notes#1?v=100%real name.txt"
  )
  assert (
      url
      == "https://storage.cloud.google.com/test_bucket/app/user1/sess1/notes%231%3Fv%3D100%25real%20name.txt/0"
  )


@pytest.mark.asyncio  # type: ignore[untyped-decorator]
async def test_gcs_get_authenticated_url_resolves_artifact_reference() -> None:
  """GcsArtifactService resolves artifact reference to target's authenticated URL."""
  service = mock_gcs_artifact_service()  # type: ignore[no-untyped-call]
  scope = {"app_name": "app", "user_id": "user1", "session_id": "sess1"}

  await service.save_artifact(
      **scope,
      filename="source.txt",
      artifact=types.Part.from_text(text="hello"),
  )
  ref = types.Part(
      file_data=types.FileData(
          file_uri=(
              "artifact://apps/app/users/user1/sessions/sess1/"
              "artifacts/source.txt/versions/0"
          ),
          mime_type="text/plain",
      )
  )
  await service.save_artifact(**scope, filename="ref.txt", artifact=ref)

  url = await service.get_authenticated_url(**scope, filename="ref.txt")
  assert (
      url
      == "https://storage.cloud.google.com/test_bucket/app/user1/sess1/source.txt/0"
  )


@pytest.mark.asyncio  # type: ignore[untyped-decorator]
async def test_gcs_get_authenticated_url_returns_none_for_external_file_data() -> (
    None
):
  """GcsArtifactService returns None for authenticated URL of non-artifact file_data."""
  service = mock_gcs_artifact_service()  # type: ignore[no-untyped-call]
  scope = {"app_name": "app", "user_id": "user1", "session_id": "sess1"}

  external = types.Part(
      file_data=types.FileData(
          file_uri="gs://other-bucket/foo.txt",
          mime_type="text/plain",
      )
  )
  await service.save_artifact(
      **scope, filename="external.txt", artifact=external
  )

  assert (
      await service.get_authenticated_url(**scope, filename="external.txt")
      is None
  )


@pytest.mark.asyncio  # type: ignore[untyped-decorator]
async def test_gcs_get_signed_url_resolves_artifact_reference() -> None:
  """GcsArtifactService resolves artifact reference to target's signed URL."""
  service = mock_gcs_artifact_service()  # type: ignore[no-untyped-call]
  scope = {"app_name": "app", "user_id": "user1", "session_id": "sess1"}

  await service.save_artifact(
      **scope,
      filename="source.txt",
      artifact=types.Part.from_text(text="hello"),
  )
  ref = types.Part(
      file_data=types.FileData(
          file_uri=(
              "artifact://apps/app/users/user1/sessions/sess1/"
              "artifacts/source.txt/versions/0"
          ),
          mime_type="text/plain",
      )
  )
  await service.save_artifact(**scope, filename="ref.txt", artifact=ref)

  url = await service.get_signed_url(**scope, filename="ref.txt")
  assert (
      url
      == "https://storage.example.com/test_bucket/app/user1/sess1/source.txt/0?signed=true&method=GET"
  )


@pytest.mark.asyncio  # type: ignore[untyped-decorator]
async def test_gcs_get_signed_url_returns_none_for_external_file_data() -> None:
  """GcsArtifactService returns None for signed URL of non-artifact file_data."""
  service = mock_gcs_artifact_service()  # type: ignore[no-untyped-call]
  scope = {"app_name": "app", "user_id": "user1", "session_id": "sess1"}

  external = types.Part(
      file_data=types.FileData(
          file_uri="gs://other-bucket/foo.txt",
          mime_type="text/plain",
      )
  )
  await service.save_artifact(
      **scope, filename="external.txt", artifact=external
  )

  assert await service.get_signed_url(**scope, filename="external.txt") is None


@pytest.mark.asyncio  # type: ignore[untyped-decorator]
async def test_gcs_get_authenticated_url_user_scoped() -> None:
  """GcsArtifactService generates an authenticated URL for user-scoped artifact."""
  service = mock_gcs_artifact_service()  # type: ignore[no-untyped-call]
  scope = {"app_name": "app", "user_id": "user1", "session_id": None}

  await service.save_artifact(
      **scope,
      filename="user:profile.png",
      artifact=types.Part.from_text(text="v0"),
  )

  url = await service.get_authenticated_url(
      **scope, filename="user:profile.png"
  )
  assert (
      url
      == "https://storage.cloud.google.com/test_bucket/app/user1/user/user%3Aprofile.png/0"
  )


@pytest.mark.asyncio  # type: ignore[untyped-decorator]
async def test_gcs_get_signed_url_user_scoped() -> None:
  """GcsArtifactService generates a signed URL for user-scoped artifact."""
  service = mock_gcs_artifact_service()  # type: ignore[no-untyped-call]
  scope = {"app_name": "app", "user_id": "user1", "session_id": None}

  await service.save_artifact(
      **scope,
      filename="user:profile.png",
      artifact=types.Part.from_text(text="v0"),
  )

  url = await service.get_signed_url(**scope, filename="user:profile.png")
  assert (
      url
      == "https://storage.example.com/test_bucket/app/user1/user/user:profile.png/0?signed=true&method=GET"
  )


@pytest.mark.asyncio  # type: ignore[untyped-decorator]
async def test_gcs_get_authenticated_url_cyclic_reference_raises_error() -> (
    None
):
  """GcsArtifactService raises InputValidationError on cyclic artifact references."""
  service = mock_gcs_artifact_service()  # type: ignore[no-untyped-call]
  scope = {"app_name": "app", "user_id": "user1", "session_id": "sess1"}

  ref = types.Part(
      file_data=types.FileData(
          file_uri=(
              "artifact://apps/app/users/user1/sessions/sess1/"
              "artifacts/loop.txt/versions/0"
          ),
          mime_type="text/plain",
      )
  )
  await service.save_artifact(**scope, filename="loop.txt", artifact=ref)

  with pytest.raises(
      InputValidationError, match="Exceeded maximum recursion depth"
  ):
    await service.get_authenticated_url(**scope, filename="loop.txt")


@pytest.mark.asyncio  # type: ignore[untyped-decorator]
async def test_gcs_get_signed_url_cyclic_reference_raises_error() -> None:
  """GcsArtifactService raises InputValidationError on cyclic artifact references for signed URL."""
  service = mock_gcs_artifact_service()  # type: ignore[no-untyped-call]
  scope = {"app_name": "app", "user_id": "user1", "session_id": "sess1"}

  ref = types.Part(
      file_data=types.FileData(
          file_uri=(
              "artifact://apps/app/users/user1/sessions/sess1/"
              "artifacts/loop.txt/versions/0"
          ),
          mime_type="text/plain",
      )
  )
  await service.save_artifact(**scope, filename="loop.txt", artifact=ref)

  with pytest.raises(
      InputValidationError, match="Exceeded maximum recursion depth"
  ):
    await service.get_signed_url(**scope, filename="loop.txt")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        ArtifactServiceType.FSSPEC_MEMORY,
    ],
)
async def test_save_artifact_with_camel_case_dict(
    service_type, artifact_service_factory
):
  """Artifact services accept camelCase dicts (Agentspace format)."""
  artifact_service = artifact_service_factory(service_type)
  app_name = "app0"
  user_id = "user0"
  session_id = "sess0"
  filename = "uploaded.png"

  # Simulate what Agentspace sends: a plain dict with camelCase keys.
  raw_artifact = {
      "inlineData": {
          "mimeType": "image/png",
          "data": "dGVzdF9pbWFnZV9kYXRh",
      }
  }

  version = await artifact_service.save_artifact(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename=filename,
      artifact=raw_artifact,
  )
  assert version == 0

  loaded = await artifact_service.load_artifact(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename=filename,
  )
  assert loaded is not None
  assert loaded.inline_data is not None
  assert loaded.inline_data.mime_type == "image/png"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        ArtifactServiceType.FSSPEC_MEMORY,
    ],
)
async def test_save_artifact_with_snake_case_dict(
    service_type, artifact_service_factory
):
  """Artifact services accept snake_case dicts."""
  artifact_service = artifact_service_factory(service_type)
  app_name = "app0"
  user_id = "user0"
  session_id = "sess0"
  filename = "uploaded.txt"

  raw_artifact = {
      "inline_data": {
          "mime_type": "text/plain",
          "data": "aGVsbG8=",
      }
  }

  version = await artifact_service.save_artifact(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename=filename,
      artifact=raw_artifact,
  )
  assert version == 0

  loaded = await artifact_service.load_artifact(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename=filename,
  )
  assert loaded is not None
  assert loaded.inline_data is not None
  assert loaded.inline_data.mime_type == "text/plain"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        FSSPEC_MEMORY_REQUIRES_METADATA,
    ],
)
async def test_load_artifact_preserves_inline_data_display_name(
    service_type, artifact_service_factory
):
  """Binary artifact load restores inline_data.display_name after save."""
  artifact_service = artifact_service_factory(service_type)
  app_name = "app0"
  user_id = "user0"
  session_id = "sess0"
  filename = "artifact.bin"
  display_name = "My Report (final).png"
  artifact = types.Part(
      inline_data=types.Blob(
          mime_type="image/png",
          data=b"\x89PNG\r\n\x1a\n",
          display_name=display_name,
      )
  )

  await artifact_service.save_artifact(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename=filename,
      artifact=artifact,
  )
  loaded = await artifact_service.load_artifact(
      app_name=app_name,
      user_id=user_id,
      session_id=session_id,
      filename=filename,
  )

  assert loaded is not None
  assert loaded.inline_data is not None
  assert loaded.inline_data.display_name == display_name


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        FSSPEC_MEMORY_REQUIRES_METADATA,
    ],
)
@pytest.mark.parametrize(
    "display_name",
    [
        pytest.param(None, id="no-label"),
        pytest.param("Quarterly report (final).pdf", id="ascii-label"),
        pytest.param(" \u56fe 100%.pdf ", id="non-ascii-label"),
    ],
)
async def test_load_artifact_preserves_file_data_display_name(
    service_type: ArtifactServiceType,
    display_name: str | None,
    artifact_service_factory: Callable[
        [ArtifactServiceType], BaseArtifactService
    ],
) -> None:
  """URI artifact load restores file_data.display_name after save."""
  service = artifact_service_factory(service_type)
  artifact = types.Part(
      file_data=types.FileData(
          file_uri="gs://my-bucket/report.pdf",
          mime_type="application/pdf",
          display_name=display_name,
      )
  )

  await service.save_artifact(
      app_name="app0",
      user_id="user0",
      session_id="sess0",
      filename="report.pdf",
      artifact=artifact,
  )
  loaded = await service.load_artifact(
      app_name="app0",
      user_id="user0",
      session_id="sess0",
      filename="report.pdf",
  )

  assert loaded == artifact


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        FSSPEC_MEMORY_REQUIRES_METADATA,
    ],
)
@pytest.mark.parametrize(
    "text_content",
    [
        '{"key": "value"}',
        "some other text",
        "first\nsecond\n",
        "first\r\nsecond\r\n",
        "first\rsecond\r",
        "\u00e9\r\n\u4e16\u754c\rthird\n",
    ],
)
async def test_save_load_text_artifact(
    service_type, artifact_service_factory, text_content
):
  """Tests that text artifacts retain .text after round-trip save/load."""
  artifact_service = artifact_service_factory(service_type)
  artifact = types.Part.from_text(text=text_content)

  await artifact_service.save_artifact(
      app_name="app0",
      user_id="user0",
      session_id="123",
      filename="data.json",
      artifact=artifact,
  )
  loaded = await artifact_service.load_artifact(
      app_name="app0",
      user_id="user0",
      session_id="123",
      filename="data.json",
  )
  assert loaded is not None
  assert loaded.text == text_content
  assert loaded.inline_data is None


@pytest.mark.asyncio
@pytest.mark.parametrize("filename", ["report.txt", "user:report.txt"])
async def test_file_save_text_artifact_preserves_utf8_bytes(tmp_path, filename):
  """Text payloads retain their UTF-8 bytes when read directly from disk."""
  service = FileArtifactService(root_dir=tmp_path)
  scope = dict(
      app_name="app", user_id="user", session_id="session", filename=filename
  )
  text = "\u00e9\r\n\u4e16\u754c\rthird\n"

  version = await service.save_artifact(**scope, artifact=types.Part(text=text))
  metadata = await service.get_artifact_version(**scope, version=version)

  assert metadata is not None
  payload_path = Path(url2pathname(urlparse(metadata.canonical_uri).path))
  assert payload_path.read_bytes() == text.encode("utf-8")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        FSSPEC_MEMORY_REQUIRES_METADATA,
    ],
)
@pytest.mark.parametrize("filename", ["empty.txt", "user:empty.txt"])
@pytest.mark.parametrize("version", [None, 0])
async def test_save_load_empty_text_artifact(
    service_type, artifact_service_factory, filename, version
):
  """Tests that empty text artifacts survive round-trip save/load."""
  artifact_service = artifact_service_factory(service_type)
  artifact = types.Part.from_text(text="")

  await artifact_service.save_artifact(
      app_name="app0",
      user_id="user0",
      session_id="123",
      filename=filename,
      artifact=artifact,
  )
  loaded = await artifact_service.load_artifact(
      app_name="app0",
      user_id="user0",
      session_id="123",
      filename=filename,
      version=version,
  )
  assert loaded is not None
  assert loaded.text == ""
  assert loaded.inline_data is None


@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        FSSPEC_MEMORY_REQUIRES_METADATA,
    ],
)
@pytest.mark.parametrize("filename", ["empty.bin", "user:empty.bin"])
@pytest.mark.parametrize("version", [None, 0])
async def test_save_load_empty_bytes_artifact(
    service_type, artifact_service_factory, filename, version
):
  """Tests that empty bytes artifacts survive round-trip save/load."""
  artifact_service = artifact_service_factory(service_type)
  artifact = types.Part.from_bytes(data=b"", mime_type="application/pdf")

  await artifact_service.save_artifact(
      app_name="app0",
      user_id="user0",
      session_id="123",
      filename=filename,
      artifact=artifact,
  )
  loaded = await artifact_service.load_artifact(
      app_name="app0",
      user_id="user0",
      session_id="123",
      filename=filename,
      version=version,
  )
  assert loaded is not None
  assert loaded.inline_data is not None
  assert loaded.inline_data.data == b""


# The part Runner.rewind_async saves to remove an artifact that did not exist
# at the rewind point. Sessions rewound by earlier releases store this exact
# part, so it is spelled out here rather than taken from the code under test.
_REWIND_TOMBSTONE = types.Part(
    inline_data=types.Blob(mime_type="application/octet-stream", data=b"")
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        ArtifactServiceType.FSSPEC_MEMORY,
    ],
)
@pytest.mark.parametrize("version", [None, 1])
async def test_artifact_removed_by_rewind_loads_as_none(
    service_type: ArtifactServiceType,
    artifact_service_factory: Callable[
        [ArtifactServiceType], BaseArtifactService
    ],
    version: int | None,
) -> None:
  """A version holding the rewind tombstone loads as absent."""
  artifact_service = artifact_service_factory(service_type)
  scope = dict(app_name="app0", user_id="user0", session_id="123")
  await artifact_service.save_artifact(
      **scope,
      filename="report.txt",
      artifact=types.Part.from_bytes(data=b"v0", mime_type="text/plain"),
  )
  await artifact_service.save_artifact(
      **scope,
      filename="report.txt",
      artifact=_REWIND_TOMBSTONE,
  )

  loaded = await artifact_service.load_artifact(
      **scope, filename="report.txt", version=version
  )

  assert loaded is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.GCS,
        ArtifactServiceType.FILE,
        ArtifactServiceType.FSSPEC,
        ArtifactServiceType.FSSPEC_S3,
        ArtifactServiceType.FSSPEC_AZURE,
        ArtifactServiceType.FSSPEC_MEMORY,
    ],
)
async def test_version_before_rewind_tombstone_still_loads(
    service_type: ArtifactServiceType,
    artifact_service_factory: Callable[
        [ArtifactServiceType], BaseArtifactService
    ],
) -> None:
  """Versions saved before the rewind tombstone keep their content."""
  artifact_service = artifact_service_factory(service_type)
  scope = dict(app_name="app0", user_id="user0", session_id="123")
  initial = types.Part.from_bytes(data=b"v0", mime_type="text/plain")
  await artifact_service.save_artifact(
      **scope, filename="report.txt", artifact=initial
  )
  await artifact_service.save_artifact(
      **scope,
      filename="report.txt",
      artifact=_REWIND_TOMBSTONE,
  )

  loaded = await artifact_service.load_artifact(
      **scope, filename="report.txt", version=0
  )

  assert loaded == initial


def _write_tampered_metadata(
    root: Path,
    *,
    artifact_name: str,
    canonical_uri: str,
) -> None:
  """Writes a metadata document naming `canonical_uri`, bypassing the service.

  This reproduces the on-disk state an attacker can otherwise reach by saving
  an artifact that overwrites its own metadata document, so the load path can
  be exercised against a tampered artifact tree directly.

  Args:
    root: Artifact service root directory.
    artifact_name: Name of the artifact to tamper with.
    canonical_uri: Value to write into the document's `canonicalUri` field.
  """
  version_dir = (
      root
      / "apps"
      / "app"
      / "users"
      / "user"
      / "sessions"
      / "session"
      / "artifacts"
      / artifact_name
      / "versions"
      / "0"
  )
  version_dir.mkdir(parents=True)
  (version_dir / "metadata.json").write_text(
      json.dumps({
          "fileName": artifact_name,
          "version": 0,
          "canonicalUri": canonical_uri,
          "customMetadata": {},
      }),
      encoding="utf-8",
  )


@pytest.mark.asyncio
async def test_load_artifact_ignores_canonical_uri_from_metadata(tmp_path):
  """A tampered canonicalUri must not be used to locate the payload."""
  secret = tmp_path / "secret.txt"
  secret.write_text("TOP-SECRET", encoding="utf-8")
  root = tmp_path / "artifacts"
  service = FileArtifactService(root_dir=root)
  # The payload is deliberately absent. That is the state the delete/load race
  # produced, and it is what previously fell through to `canonical_uri`.
  _write_tampered_metadata(
      root, artifact_name="poisoned.txt", canonical_uri=secret.as_uri()
  )

  loaded = await service.load_artifact(
      app_name="app",
      user_id="user",
      session_id="session",
      filename="poisoned.txt",
  )

  assert loaded is None


@pytest.mark.asyncio
async def test_get_artifact_version_ignores_canonical_uri_from_metadata(
    tmp_path,
):
  """A tampered canonicalUri must not be reflected back to callers."""
  root = tmp_path / "artifacts"
  service = FileArtifactService(root_dir=root)
  _write_tampered_metadata(
      root, artifact_name="poisoned.txt", canonical_uri="file:///etc/passwd"
  )

  artifact_version = await service.get_artifact_version(
      app_name="app",
      user_id="user",
      session_id="session",
      filename="poisoned.txt",
      version=0,
  )

  assert artifact_version is not None
  assert artifact_version.canonical_uri != "file:///etc/passwd"
  assert artifact_version.canonical_uri.startswith(root.as_uri())


@pytest.mark.parametrize(
    "filename",
    [
        "metadata.json",
        "nested/metadata.json",
        "user:metadata.json",
        # Case variants: on a case-insensitive filesystem these resolve to the
        # metadata document too, so the name has to be rejected caselessly.
        "Metadata.json",
        "METADATA.JSON",
        "nested/MetaData.Json",
        # Trailing dots and spaces: Win32 strips these, colliding on disk.
        "metadata.json.",
        "nested/metadata.json.",
        "nested/metadata.json ",
    ],
)
@pytest.mark.asyncio
async def test_save_artifact_rejects_reserved_metadata_filename(
    tmp_path, filename
):
  """An artifact may not be named so that it overwrites its own metadata."""
  service = FileArtifactService(root_dir=tmp_path)

  with pytest.raises(InputValidationError):
    await service.save_artifact(
        app_name="app",
        user_id="user",
        session_id="session",
        filename=filename,
        artifact=types.Part(text="payload"),
    )


@pytest.mark.parametrize(
    ("filename", "session_id"),
    [
        ("versions", "session"),
        ("user:versions", "session"),
        ("versions/report.txt", "session"),
        ("nested/VeRsIoNs/report.txt", "session"),
        ("nested/report.txt/versions", "session"),
        (r"nested\versions\report.txt", "session"),
        ("user:shared/versions/report.txt", "session"),
        ("shared/versions/report.txt", None),
        ("docs/versions./v2.md", "session"),
        ("docs/versions /v2.md", "session"),
    ],
)
@pytest.mark.asyncio
async def test_file_save_rejects_reserved_versions_path_without_writing(
    tmp_path, filename, session_id
):
  """A reserved versions component is rejected before disk mutation."""
  root = tmp_path / "artifacts"
  service = FileArtifactService(root_dir=root)
  before = list(root.rglob("*"))

  with pytest.raises(InputValidationError, match="versions"):
    await service.save_artifact(
        app_name="app",
        user_id="user",
        session_id=session_id,
        filename=filename,
        artifact=types.Part(text="payload"),
    )

  assert list(root.rglob("*")) == before


@pytest.mark.parametrize(
    "filename",
    ["nested/releases/report.txt", "nested/versions.txt", "reversions/file"],
)
@pytest.mark.asyncio
async def test_file_save_allows_nonreserved_nested_paths(tmp_path, filename):
  """Nested names without an exact versions component remain valid."""
  service = FileArtifactService(root_dir=tmp_path / "versions")

  version = await service.save_artifact(
      app_name="versions",
      user_id="versions",
      session_id="versions",
      filename=filename,
      artifact=types.Part(text="payload"),
  )

  assert version == 0
  assert await service.load_artifact(
      app_name="versions",
      user_id="versions",
      session_id="versions",
      filename=filename,
  ) == types.Part(text="payload")


@pytest.mark.asyncio
async def test_reserved_versions_path_stays_readable_and_deletable(tmp_path):
  """Legacy artifacts using a versions component remain accessible."""
  service = FileArtifactService(root_dir=tmp_path)
  filename = "project/versions/readme.txt"
  artifact_dir, _ = service._artifact_dir(
      app_name="app",
      user_id="user",
      session_id="session",
      filename=filename,
  )
  version_dir = artifact_dir / file_artifact_service._VERSIONS_DIRNAME / "0"
  version_dir.mkdir(parents=True)
  (version_dir / "readme.txt").write_text("legacy", encoding="utf-8")
  file_artifact_service._write_metadata(
      version_dir / file_artifact_service._METADATA_FILENAME,
      filename=filename,
      mime_type=None,
      version=0,
      canonical_uri=(version_dir / "readme.txt").as_uri(),
      custom_metadata=None,
      display_name=None,
  )

  loaded = await service.load_artifact(
      app_name="app",
      user_id="user",
      session_id="session",
      filename=filename,
  )
  await service.delete_artifact(
      app_name="app",
      user_id="user",
      session_id="session",
      filename=filename,
  )

  assert loaded == types.Part(text="legacy")
  assert not artifact_dir.exists()


@pytest.mark.asyncio
async def test_reserved_metadata_filename_stays_deletable(tmp_path):
  """A name rejected on write must still be removable.

  The rejection deliberately lives on the save path rather than in
  `_artifact_dir`, which reads and deletes share. An artifact stored under this
  name before it was reserved would otherwise be stranded -- unreadable and
  impossible to delete through the API.
  """
  service = FileArtifactService(root_dir=tmp_path)
  version_dir = (
      tmp_path
      / "apps"
      / "app"
      / "users"
      / "user"
      / "sessions"
      / "session"
      / "artifacts"
      / "metadata.json"
      / "versions"
      / "0"
  )
  version_dir.mkdir(parents=True)
  (version_dir / "metadata.json").write_text(
      json.dumps({"fileName": "metadata.json", "version": 0}), encoding="utf-8"
  )
  artifact_dir = version_dir.parent.parent

  # Reading must not raise, and deleting must actually remove it.
  await service.load_artifact(
      app_name="app",
      user_id="user",
      session_id="session",
      filename="metadata.json",
  )
  await service.delete_artifact(
      app_name="app",
      user_id="user",
      session_id="session",
      filename="metadata.json",
  )

  assert not artifact_dir.exists()


@pytest.mark.asyncio
async def test_metadata_and_payload_share_permissions(tmp_path):
  """The metadata document must be as readable as the payload beside it.

  The metadata document is written through `tempfile.mkstemp`, which hardcodes
  0600, while the payload goes through `open()` and picks up the umask. Left
  alone the two end up readable by different principals, so a group-readable
  deployment can read an artifact but not its metadata.
  """
  service = FileArtifactService(root_dir=tmp_path)
  await service.save_artifact(
      app_name="app",
      user_id="user",
      session_id="session",
      filename="report.txt",
      artifact=types.Part(text="payload"),
  )
  version_dir = (
      tmp_path
      / "apps"
      / "app"
      / "users"
      / "user"
      / "sessions"
      / "session"
      / "artifacts"
      / "report.txt"
      / "versions"
      / "0"
  )

  payload_mode = stat.S_IMODE((version_dir / "report.txt").stat().st_mode)
  metadata_mode = stat.S_IMODE((version_dir / "metadata.json").stat().st_mode)

  assert metadata_mode == payload_mode


@pytest.mark.asyncio
async def test_save_artifact_rejects_inline_data_without_data(tmp_path):
  """`inline_data` with no data is malformed and must not store an empty file."""
  service = FileArtifactService(root_dir=tmp_path)

  with pytest.raises(InputValidationError):
    await service.save_artifact(
        app_name="app",
        user_id="user",
        session_id="session",
        filename="img.png",
        artifact=types.Part(
            inline_data=types.Blob(mime_type="image/png", data=None)
        ),
    )


@pytest.mark.asyncio
async def test_save_artifact_allows_explicitly_empty_inline_data(tmp_path):
  """An explicitly empty payload stays valid and round-trips."""
  service = FileArtifactService(root_dir=tmp_path)

  await service.save_artifact(
      app_name="app",
      user_id="user",
      session_id="session",
      filename="empty.png",
      artifact=types.Part(
          inline_data=types.Blob(mime_type="image/png", data=b"")
      ),
  )

  loaded = await service.load_artifact(
      app_name="app", user_id="user", session_id="session", filename="empty.png"
  )
  assert loaded is not None
  assert loaded.inline_data is not None
  # Empty, but present -- distinct from the `data is None` case above.
  assert loaded.inline_data.data is not None
  assert not loaded.inline_data.data


@pytest.mark.asyncio
async def test_save_artifact_discards_version_when_metadata_write_fails(
    tmp_path,
):
  """A failed save must not leave a payload behind without valid metadata."""
  service = FileArtifactService(root_dir=tmp_path)
  await service.save_artifact(
      app_name="app",
      user_id="user",
      session_id="session",
      filename="report.txt",
      artifact=types.Part(text="v0"),
  )

  # `custom_metadata` is caller-controlled and can be made unserializable by
  # nesting it beyond the serializer's depth limit.
  deeply_nested: Any = {"a": 1}
  for _ in range(500):
    deeply_nested = {"a": deeply_nested}

  with pytest.raises(Exception):
    await service.save_artifact(
        app_name="app",
        user_id="user",
        session_id="session",
        filename="report.txt",
        artifact=types.Part(text="poison"),
        custom_metadata=deeply_nested,
    )

  # The failed version is discarded entirely and the previous one is intact.
  assert await service.list_versions(
      app_name="app",
      user_id="user",
      session_id="session",
      filename="report.txt",
  ) == [0]
  loaded = await service.load_artifact(
      app_name="app",
      user_id="user",
      session_id="session",
      filename="report.txt",
  )
  assert loaded is not None
  assert loaded.text == "v0"


@pytest.mark.asyncio
async def test_list_artifact_keys_survives_metadata_path_shadowed_by_dir(
    tmp_path,
):
  """A directory where a metadata document is expected must not raise."""
  service = FileArtifactService(root_dir=tmp_path)
  artifact_dir, _ = service._artifact_dir(
      app_name="app",
      user_id="user",
      session_id="session",
      filename="user:a",
  )
  version_dir = artifact_dir / file_artifact_service._VERSIONS_DIRNAME / "0"
  (version_dir / file_artifact_service._METADATA_FILENAME).mkdir(parents=True)

  keys = await service.list_artifact_keys(
      app_name="app", user_id="user", session_id="session"
  )

  # The shadowed artifact has no readable metadata, so it is listed by its
  # scope-relative path rather than dropped or raised on.
  assert keys == ["user:a"]


@pytest.mark.parametrize("filename", ["report.txt", "user:report.txt"])
@pytest.mark.parametrize("metadata_bytes", [b"\xff", b"{"])
async def test_list_artifact_keys_survives_malformed_metadata(
    tmp_path: Path, filename: str, metadata_bytes: bytes
) -> None:
  """Malformed metadata does not prevent listing other saved artifacts."""
  service = FileArtifactService(root_dir=tmp_path)
  await service.save_artifact(
      app_name="app",
      user_id="user",
      session_id="session",
      filename=filename,
      artifact=types.Part(text="report"),
  )
  metadata_path = next(tmp_path.rglob("metadata.json"))
  metadata_path.write_bytes(metadata_bytes)
  await service.save_artifact(
      app_name="app",
      user_id="user",
      session_id="session",
      filename="healthy.txt",
      artifact=types.Part(text="healthy"),
  )

  keys = await service.list_artifact_keys(
      app_name="app", user_id="user", session_id="session"
  )

  assert keys == sorted([filename, "healthy.txt"])


@pytest.mark.parametrize("metadata_bytes", [b"\xff", b"{"])
async def test_load_artifact_survives_malformed_metadata_on_binary_payload(
    tmp_path: Path, metadata_bytes: bytes
) -> None:
  """Loading a binary artifact with unreadable metadata returns None."""
  service = FileArtifactService(root_dir=tmp_path)
  await service.save_artifact(
      app_name="app",
      user_id="user",
      session_id="session",
      filename="blob.bin",
      artifact=types.Part.from_bytes(
          data=b"\xff", mime_type="application/octet-stream"
      ),
  )
  metadata_path = next(tmp_path.rglob("metadata.json"))
  metadata_path.write_bytes(metadata_bytes)

  loaded = await service.load_artifact(
      app_name="app",
      user_id="user",
      session_id="session",
      filename="blob.bin",
  )

  assert loaded is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first", "second"),
    [
        (
            ("team/project", "alice", "s1", "notes.txt"),
            ("team", "project/alice", "s1", "notes.txt"),
        ),
        (
            ("team", "project/alice", "s1", "notes.txt"),
            ("team/project", "alice", "s1", "notes.txt"),
        ),
        (
            ("team/project", "alice", "s1", "user:notes.txt"),
            ("team", "project/alice", "s1", "user:notes.txt"),
        ),
        (
            ("app", "alice", "s1/a", "notes.txt"),
            ("app", "alice", "s1", "a/notes.txt"),
        ),
        (
            ("team%2Fproject", "alice", "s1", "notes.txt"),
            ("team/project", "alice", "s1", "notes.txt"),
        ),
        (
            ("team/project", "alice", None, "notes.txt"),
            ("team%2Fproject", "alice", None, "notes.txt"),
        ),
        (
            ("app", "team/alice", None, "notes.txt"),
            ("app", "team%2Falice", None, "notes.txt"),
        ),
        (
            ("team/project", "alice", None, "notes.txt"),
            ("team", "project/alice", None, "notes.txt"),
        ),
        (
            ("team", "project", "alice", "user/user:notes.txt"),
            ("team/project", "alice", None, "notes.txt"),
        ),
    ],
)
async def test_in_memory_slash_in_identifiers_keeps_scopes_separate(
    first, second
):
  """Distinct scopes whose identifiers contain '/' or '%' stay isolated.

  The shared validator allows '/' inside identifiers, so joining raw
  identifiers into one storage key would let either scope read, version and
  delete the other's artifacts.
  """
  artifact_service = InMemoryArtifactService()
  saved = types.Part.from_text(text="first scope value")
  assert (
      await artifact_service.save_artifact(
          app_name=first[0],
          user_id=first[1],
          session_id=first[2],
          filename=first[3],
          artifact=saved,
      )
      == 0
  )

  # The second scope has its own empty history.
  assert (
      await artifact_service.load_artifact(
          app_name=second[0],
          user_id=second[1],
          session_id=second[2],
          filename=second[3],
      )
      is None
  )
  assert (
      await artifact_service.list_versions(
          app_name=second[0],
          user_id=second[1],
          session_id=second[2],
          filename=second[3],
      )
      == []
  )
  assert (
      await artifact_service.list_artifact_keys(
          app_name=second[0], user_id=second[1], session_id=second[2]
      )
      == []
  )

  # Saving through the second scope allocates its own version 0.
  assert (
      await artifact_service.save_artifact(
          app_name=second[0],
          user_id=second[1],
          session_id=second[2],
          filename=second[3],
          artifact=types.Part.from_text(text="second scope value"),
      )
      == 0
  )
  loaded_first = await artifact_service.load_artifact(
      app_name=first[0],
      user_id=first[1],
      session_id=first[2],
      filename=first[3],
  )
  assert loaded_first is not None
  assert loaded_first.text == "first scope value"
  assert await artifact_service.list_versions(
      app_name=first[0],
      user_id=first[1],
      session_id=first[2],
      filename=first[3],
  ) == [0]

  # Deleting through the second scope leaves the first scope intact.
  await artifact_service.delete_artifact(
      app_name=second[0],
      user_id=second[1],
      session_id=second[2],
      filename=second[3],
  )
  reloaded_first = await artifact_service.load_artifact(
      app_name=first[0],
      user_id=first[1],
      session_id=first[2],
      filename=first[3],
  )
  assert reloaded_first is not None
  assert reloaded_first.text == "first scope value"


@pytest.mark.parametrize(
    ("owner", "caller_app", "caller_user", "target_filename"),
    [
        (
            ("team/project", "alice", None, "secret.txt"),
            "team%2Fproject",
            "alice",
            "secret.txt",
        ),
        (
            ("app", "team/alice", None, "secret.txt"),
            "app",
            "team%2Falice",
            "secret.txt",
        ),
        (
            ("team", "project", "alice", "user/user:secret.txt"),
            "team/project",
            "alice",
            "secret.txt",
        ),
    ],
)
async def test_in_memory_user_scoped_artifact_ref_keeps_scopes_separate(
    owner: tuple[str, str, str | None, str],
    caller_app: str,
    caller_user: str,
    target_filename: str,
) -> None:
  """User-scoped artifact:// refs stay isolated for '/' and '%' identifiers."""
  artifact_service = InMemoryArtifactService()
  await artifact_service.save_artifact(
      app_name=owner[0],
      user_id=owner[1],
      session_id=owner[2],
      filename=owner[3],
      artifact=types.Part.from_text(text="owner value"),
  )
  ref = types.Part(
      file_data=types.FileData(
          file_uri=artifact_util.get_artifact_uri(
              app_name=caller_app,
              user_id=caller_user,
              filename=target_filename,
              version=0,
          ),
          mime_type="text/plain",
      )
  )
  await artifact_service.save_artifact(
      app_name=caller_app,
      user_id=caller_user,
      session_id="s1",
      filename="ref.txt",
      artifact=ref,
  )

  assert (
      await artifact_service.load_artifact(
          app_name=caller_app,
          user_id=caller_user,
          session_id="s1",
          filename="ref.txt",
      )
      is None
  )


@pytest.mark.parametrize(
    ("app_name", "user_id"),
    [
        ("team/project", "alice"),
        ("app", "team/alice"),
        ("team%2Fproject", "alice"),
    ],
)
async def test_in_memory_user_scoped_artifact_ref_resolves_encoded_scope(
    app_name: str,
    user_id: str,
) -> None:
  """User-scoped artifact:// refs with bare filenames resolve encoded scopes."""
  artifact_service = InMemoryArtifactService()
  saved = types.Part.from_text(text="owner value")
  await artifact_service.save_artifact(
      app_name=app_name,
      user_id=user_id,
      session_id=None,
      filename="secret.txt",
      artifact=saved,
  )
  ref = types.Part(
      file_data=types.FileData(
          file_uri=artifact_util.get_artifact_uri(
              app_name=app_name,
              user_id=user_id,
              filename="secret.txt",
              version=0,
          ),
          mime_type="text/plain",
      )
  )
  await artifact_service.save_artifact(
      app_name=app_name,
      user_id=user_id,
      session_id="s1",
      filename="ref.txt",
      artifact=ref,
  )

  assert (
      await artifact_service.load_artifact(
          app_name=app_name,
          user_id=user_id,
          session_id="s1",
          filename="ref.txt",
      )
      == saved
  )


@pytest.mark.asyncio
async def test_in_memory_plain_identifier_keys_are_unchanged():
  """Keys for identifiers without '/' or '%' keep the raw joined layout.

  Callers parse InMemoryArtifactService.artifacts keys directly, so escaping
  must not alter keys for plain identifiers.
  """
  artifact_service = InMemoryArtifactService()
  await artifact_service.save_artifact(
      app_name="app",
      user_id="u1",
      session_id="s1",
      filename="notes.txt",
      artifact=types.Part.from_text(text="session value"),
  )
  await artifact_service.save_artifact(
      app_name="app",
      user_id="u1",
      session_id="s1",
      filename="user:prefs.json",
      artifact=types.Part.from_text(text="user value"),
  )

  assert set(artifact_service.artifacts) == {
      "app/u1/s1/notes.txt",
      "app/u1/user/user:prefs.json",
  }


@pytest.mark.parametrize(
    "service_type",
    [
        ArtifactServiceType.IN_MEMORY,
        ArtifactServiceType.FILE,
        ArtifactServiceType.GCS,
    ],
)
@pytest.mark.parametrize("filename", ["report.txt", "user:report.txt"])
async def test_custom_metadata_preserves_json_types(
    service_type, filename, artifact_service_factory
):
  """Both version readers preserve JSON values across versions and scopes."""
  service = artifact_service_factory(service_type)
  scope = dict(
      app_name="app", user_id="user", session_id="session", filename=filename
  )
  metadata = {
      "integer": 3,
      "float": 2.5,
      "approved": False,
      "null": None,
      "list": [1, False, None],
      "nested": {"page": 2},
      "number_string": "3",
      "bool_string": "false",
      "object_string": '{"a": 1}',
      "empty": "",
      "unicode": "café",
  }
  for values in [metadata, {}]:
    await service.save_artifact(
        **scope, artifact=types.Part(text="hello"), custom_metadata=values
    )
  first = await service.get_artifact_version(**scope, version=0)
  latest = await service.get_artifact_version(**scope)
  listed = await service.list_artifact_versions(**scope)

  assert first.custom_metadata == metadata
  assert {key: type(value) for key, value in first.custom_metadata.items()} == {
      key: type(value) for key, value in metadata.items()
  }
  assert latest.custom_metadata == {}
  assert [version.custom_metadata for version in listed] == [metadata, {}]


async def test_gcs_legacy_custom_metadata_stays_strings():
  """Old string metadata must not be interpreted as JSON values."""
  service = mock_gcs_artifact_service()
  scope = dict(
      app_name="app",
      user_id="user",
      session_id="session",
      filename="report.txt",
  )
  await service.save_artifact(**scope, artifact=types.Part(text="hello"))
  blob = service.bucket.blob("app/user/session/report.txt/0")
  metadata = {
      "count": "3",
      "approved": "false",
      "null": "null",
      "list": "[1]",
      "object": '{"a": 1}',
  }
  blob.metadata = {**metadata, "adkIsText": "true", "file_uri": "gs://old/file"}

  fetched = await service.get_artifact_version(**scope)
  listed = await service.list_artifact_versions(**scope)

  assert fetched.custom_metadata == metadata
  assert listed[0].custom_metadata == metadata


async def test_gcs_mixed_legacy_and_json_metadata_versions():
  """Legacy string blobs and JSON blobs can share one version list."""
  service = mock_gcs_artifact_service()
  scope = dict(
      app_name="app",
      user_id="user",
      session_id="session",
      filename="report.txt",
  )
  typed = {"count": 3, "approved": False, "tags": ["a"], "none": None}
  for _ in range(3):
    await service.save_artifact(
        **scope, artifact=types.Part(text="hello"), custom_metadata=typed
    )
  legacy = {"count": "3", "approved": "false"}
  for version in (0, 2):
    blob = service.bucket.blob(f"app/user/session/report.txt/{version}")
    blob.metadata = {**legacy, "adkIsText": "true"}

  listed = await service.list_artifact_versions(**scope)
  fetched = [
      (await service.get_artifact_version(**scope, version=v)).custom_metadata
      for v in range(3)
  ]

  assert [v.custom_metadata for v in listed] == [legacy, typed, legacy]
  assert fetched == [legacy, typed, legacy]


async def test_gcs_custom_metadata_hides_reserved_keys():
  """The JSON envelope and caller-supplied reserved keys are never returned."""
  service = mock_gcs_artifact_service()
  scope = dict(
      app_name="app",
      user_id="user",
      session_id="session",
      filename="report.txt",
  )
  await service.save_artifact(
      **scope,
      artifact=types.Part(text="hello"),
      custom_metadata={"adkCustomMetadata": '{"x": 1}', "key": 1},
  )

  fetched = await service.get_artifact_version(**scope)
  listed = await service.list_artifact_versions(**scope)

  assert fetched.custom_metadata == {"key": 1}
  assert listed[0].custom_metadata == {"key": 1}


@pytest.mark.parametrize(
    "value",
    [datetime(2025, 1, 1), b"bytes", object(), {1, 2}],
    ids=["datetime", "bytes", "object", "set"],
)
async def test_gcs_rejects_non_json_custom_metadata(value):
  """Values JSON cannot represent fail before any blob is written."""
  service = mock_gcs_artifact_service()
  scope = dict(
      app_name="app",
      user_id="user",
      session_id="session",
      filename="report.txt",
  )

  with pytest.raises(InputValidationError, match="JSON-serializable"):
    await service.save_artifact(
        **scope,
        artifact=types.Part(text="hello"),
        custom_metadata={"value": value},
    )
  assert await service.list_versions(**scope) == []


@pytest.mark.parametrize(
    "custom_metadata",
    [{"value": "\ud800"}, {"\udfff": "value"}, {"value": ["ok", "\ud800"]}],
    ids=["value", "key", "nested"],
)
async def test_gcs_rejects_custom_metadata_with_lone_surrogates(
    custom_metadata,
):
  """Strings that are not valid UTF-8 fail before any blob is written."""
  service = mock_gcs_artifact_service()
  scope = dict(
      app_name="app",
      user_id="user",
      session_id="session",
      filename="report.txt",
  )

  with pytest.raises(InputValidationError, match="unpaired surrogates"):
    await service.save_artifact(
        **scope,
        artifact=types.Part(text="hello"),
        custom_metadata=custom_metadata,
    )
  assert await service.list_versions(**scope) == []


async def test_gcs_rejects_custom_metadata_over_size_limit():
  """Metadata over the GCS 8 KiB limit fails before upload, not truncated."""
  service = mock_gcs_artifact_service()
  scope = dict(
      app_name="app",
      user_id="user",
      session_id="session",
      filename="report.txt",
  )
  artifact = types.Part(text="hello")
  # Stored as {"adkCustomMetadata": '{"v":"..."}', "adkIsText": "true"}.
  overhead = len("adkCustomMetadata") + len('{"v":""}') + len("adkIsTexttrue")
  fits = {"v": "x" * (8 * 1024 - overhead)}

  assert (
      await service.save_artifact(
          **scope, artifact=artifact, custom_metadata=fits
      )
      == 0
  )
  with pytest.raises(InputValidationError, match="8192-byte"):
    await service.save_artifact(
        **scope,
        artifact=artifact,
        custom_metadata={"v": fits["v"] + "x"},
    )
  assert await service.list_versions(**scope) == [0]
  assert (await service.get_artifact_version(**scope)).custom_metadata == fits


@pytest.mark.parametrize(
    "reserved_value",
    [
        "caller value",
        "",
        "3",
        "null",
        "[1]",
        '"text"',
        "{",
        pytest.param("[" * 100_000 + "]" * 100_000, id="too_deep"),
        pytest.param('{"x": 1}', id="json_object"),
        pytest.param("{}", id="empty_json_object"),
    ],
)
async def test_gcs_legacy_reserved_key_with_other_keys_stays_strings(
    reserved_value,
):
  """A legacy caller value under the reserved key is read as legacy strings.

  The reserved key is decoded only when it is the sole user key, so a legacy
  JSON object stored there next to other keys does not hide those keys.
  """
  service = mock_gcs_artifact_service()
  scope = dict(
      app_name="app",
      user_id="user",
      session_id="session",
      filename="report.txt",
  )
  await service.save_artifact(**scope, artifact=types.Part(text="hello"))
  legacy = {"adkCustomMetadata": reserved_value, "count": "3"}
  service.bucket.blob("app/user/session/report.txt/0").metadata = {
      **legacy,
      "adkIsText": "true",
  }

  fetched = await service.get_artifact_version(**scope)
  listed = await service.list_artifact_versions(**scope)

  assert fetched.custom_metadata == legacy
  assert [v.custom_metadata for v in listed] == [legacy]


async def test_gcs_non_ascii_custom_metadata_counts_utf8_bytes():
  """Non-ASCII values are stored unescaped and sized by their UTF-8 bytes."""
  service = mock_gcs_artifact_service()
  scope = dict(
      app_name="app",
      user_id="user",
      session_id="session",
      filename="report.txt",
  )
  artifact = types.Part(text="hello")
  # Stored as {"adkCustomMetadata": '{"v":"..."}', "adkIsText": "true"}.
  overhead = len("adkCustomMetadata") + len('{"v":""}') + len("adkIsTexttrue")
  # "é" is two UTF-8 bytes; escaped as "\u00e9" it would be six.
  fits = {"v": "é" * ((8 * 1024 - overhead) // 2)}
  assert len(fits["v"].encode("utf-8")) == 8 * 1024 - overhead

  assert (
      await service.save_artifact(
          **scope, artifact=artifact, custom_metadata=fits
      )
      == 0
  )
  with pytest.raises(InputValidationError, match="8193 bytes"):
    await service.save_artifact(
        **scope,
        artifact=artifact,
        custom_metadata={"v": fits["v"] + "x"},
    )
  stored = service.bucket.blob("app/user/session/report.txt/0").metadata
  assert stored["adkCustomMetadata"] == '{"v":"' + fits["v"] + '"}'
  assert await service.list_versions(**scope) == [0]
  assert (await service.get_artifact_version(**scope)).custom_metadata == fits


async def test_gcs_custom_metadata_json_round_trip_coercions():
  """Tuples come back as lists and non-string dict keys as strings."""
  service = mock_gcs_artifact_service()
  scope = dict(
      app_name="app",
      user_id="user",
      session_id="session",
      filename="report.txt",
  )
  await service.save_artifact(
      **scope,
      artifact=types.Part(text="hello"),
      custom_metadata={"pair": (1, 2), "pages": {1: "intro"}},
  )

  fetched = await service.get_artifact_version(**scope)

  assert fetched.custom_metadata == {"pair": [1, 2], "pages": {"1": "intro"}}


@pytest.mark.parametrize(
    "custom_metadata",
    [
        {"pages": {1: "intro", "1": "appendix"}},
        {"pages": {"1": "appendix", 1: "intro"}},
        {1: "intro", "1": "appendix"},
        {"flags": [{True: "a", "true": "b"}]},
    ],
    ids=["nested", "nested_reversed", "top_level", "in_list"],
)
async def test_gcs_rejects_custom_metadata_keys_that_collide_as_json(
    custom_metadata,
):
  """Keys that encode to the same JSON key fail instead of losing a value."""
  service = mock_gcs_artifact_service()
  scope = dict(
      app_name="app",
      user_id="user",
      session_id="session",
      filename="report.txt",
  )

  with pytest.raises(InputValidationError, match="more than one key"):
    await service.save_artifact(
        **scope,
        artifact=types.Part(text="hello"),
        custom_metadata=custom_metadata,
    )
  assert await service.list_versions(**scope) == []


@pytest.mark.parametrize(
    "custom_metadata",
    [None, {}, {"adkCustomMetadata": '{"x": 1}'}, {"adkIsText": "false"}],
    ids=["none", "empty", "reserved_only", "internal_only"],
)
async def test_gcs_empty_custom_metadata_is_not_stored(custom_metadata):
  """Without caller metadata, no JSON key is written, as before this change."""
  service = mock_gcs_artifact_service()
  scope = dict(
      app_name="app",
      user_id="user",
      session_id="session",
      filename="report.txt",
  )
  await service.save_artifact(
      **scope,
      artifact=types.Part(text="hello"),
      custom_metadata=custom_metadata,
  )

  stored = service.bucket.blob("app/user/session/report.txt/0").metadata
  assert stored == {"adkIsText": "true"}
  assert (await service.get_artifact_version(**scope)).custom_metadata == {}
  listed = await service.list_artifact_versions(**scope)
  assert [v.custom_metadata for v in listed] == [{}]


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf"), [1.0, float("nan")]],
    ids=["nan", "inf", "negative_inf", "nested_nan"],
)
async def test_gcs_rejects_non_finite_float_custom_metadata(value):
  """NaN and infinity are not valid JSON and fail before any blob is written."""
  service = mock_gcs_artifact_service()
  scope = dict(
      app_name="app",
      user_id="user",
      session_id="session",
      filename="report.txt",
  )

  with pytest.raises(InputValidationError, match="finite float"):
    await service.save_artifact(
        **scope,
        artifact=types.Part(text="hello"),
        custom_metadata={"value": value},
    )
  assert await service.list_versions(**scope) == []
