# Copyright 2027 Google LLC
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

"""Stateful in-memory fakes for the artifact service backends.

Shared by the per-backend tests in ``test_artifact_service.py`` and the
contract tests in ``test_artifact_service_conformance.py``.
"""

from __future__ import annotations

from datetime import datetime
from datetime import timezone
import threading
from typing import Any
from typing import Callable
from unittest import mock

import fsspec
from google.adk.artifacts.gcs_artifact_service import GcsArtifactService
from google.adk.features import FeatureName
from google.adk.features._feature_registry import temporary_feature_override
from google.adk.integrations.fsspec._fsspec_artifact_service import FsspecArtifactService
from google.cloud.exceptions import NotFound
from google.cloud.exceptions import PreconditionFailed

# Define a fixed datetime object to be returned by datetime.now()
FIXED_DATETIME = datetime(2025, 1, 1, 12, 0, 0)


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


def mock_gcs_artifact_service() -> GcsArtifactService:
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
