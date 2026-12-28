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

"""Unit tests for FsspecArtifactService fsspec-specific behaviors.

Generic BaseArtifactService contract coverage runs through
ArtifactServiceType.FSSPEC and ArtifactServiceType.FSSPEC_MEMORY in
tests/unittests/artifacts/test_artifact_service.py. This module covers package
lazy exports, feature-flag gating, filesystem/URL normalization, GCS write
kwargs, backend-specific metadata/timestamp parsing, real memory:// and file://
backends, and bidirectional GcsArtifactService compatibility.
"""

import asyncio
from collections.abc import Iterator
import contextlib
from datetime import datetime
from datetime import timedelta
from datetime import timezone
import io
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
from typing import Any
from unittest import mock
import uuid

from fsspec.implementations.local import LocalFileSystem
from google.adk.artifacts import artifact_util
from google.adk.errors.input_validation_error import InputValidationError
from google.adk.features import FeatureName
from google.adk.features._feature_registry import temporary_feature_override
from google.adk.integrations import fsspec as fsspec_pkg
from google.adk.integrations.fsspec import _backends
from google.adk.integrations.fsspec._fsspec_artifact_service import FsspecArtifactService
from google.adk.platform import time as platform_time
from google.genai import types
import pytest

from ...artifacts.test_artifact_service import FakeAzureObjectStore
from ...artifacts.test_artifact_service import FakeFsspecObjectStore
from ...artifacts.test_artifact_service import FakeS3ObjectStore
from ...artifacts.test_artifact_service import FIXED_DATETIME
from ...artifacts.test_artifact_service import mock_gcs_artifact_service

SCOPE = {"app_name": "app", "user_id": "u", "session_id": "s"}


class _FakePosixStore(FakeFsspecObjectStore):
  """POSIX-like filesystem whose absolute paths keep a leading slash."""

  protocol = "sftp"
  root_marker = "/"


class _FakeWindowsFileStore(FakeFsspecObjectStore):
  """LocalFileSystem stand-in on Windows (drive-qualified stripped paths)."""

  protocol = ("file", "local")

  @classmethod
  def _strip_protocol(cls, path: Any) -> str:
    stripped = super()._strip_protocol(path)
    if stripped.startswith("/") and artifact_util._is_drive_qualified(
        stripped[1:]
    ):
      stripped = stripped[1:]
    return stripped

  @contextlib.contextmanager
  def open(
      self, path: str, mode: str = "rb", **kwargs: Any
  ) -> Iterator[io.BytesIO]:
    assert mode == "xb"
    stream = io.BytesIO()
    yield stream
    self.pipe_file(path, stream.getvalue(), mode="create")


@pytest.fixture(autouse=True)
def _enable_feature() -> Iterator[None]:
  with temporary_feature_override(FeatureName.FSSPEC_ARTIFACT_SERVICE, True):
    yield


@pytest.fixture
def store(request: pytest.FixtureRequest) -> FakeFsspecObjectStore:
  return getattr(request, "param", FakeFsspecObjectStore)()


@pytest.fixture
def svc(store: FakeFsspecObjectStore) -> FsspecArtifactService:
  return FsspecArtifactService(f"{store.protocol[0]}://b", fs=store)


# ---------------------------------------------------------------------------
# Package export, feature flag, and constructor
# ---------------------------------------------------------------------------


def test_lazy_package_export_resolves_artifact_service() -> None:
  """Accessing FsspecArtifactService on the package resolves the class."""
  assert fsspec_pkg.FsspecArtifactService is FsspecArtifactService
  assert fsspec_pkg.__all__ == ["FsspecArtifactService"]
  assert "FsspecArtifactService" in dir(fsspec_pkg)


def test_lazy_package_export_rejects_unknown_attribute() -> None:
  """Accessing an undefined symbol on the package raises AttributeError."""
  with pytest.raises(AttributeError, match="has no attribute"):
    _ = fsspec_pkg.NonExistentSymbol  # type: ignore[attr-defined]


def test_instantiation_is_blocked_when_feature_disabled() -> None:
  """Constructing FsspecArtifactService fails when its feature flag is off."""
  with temporary_feature_override(FeatureName.FSSPEC_ARTIFACT_SERVICE, False):
    with pytest.raises(RuntimeError, match="is not enabled"):
      FsspecArtifactService("memory://root")


def test_init_explains_how_to_install_missing_fsspec() -> None:
  """Constructing without fsspec installed points to google-adk[fsspec]."""
  with mock.patch.dict("sys.modules", {"fsspec": None}):
    with pytest.raises(
        ImportError, match=r'pip install "google-adk\[fsspec\]"'
    ):
      FsspecArtifactService("memory://root")


@pytest.mark.parametrize("bad_url", ["", None, 123])
def test_init_rejects_empty_or_non_string_base_url(bad_url: Any) -> None:
  """Constructing with an empty or non-string base_url raises ValueError."""
  with pytest.raises(ValueError, match="base_url"):
    FsspecArtifactService(bad_url)


@pytest.mark.parametrize(
    ("options", "expected_options"),
    [
        ({"token": "anon"}, {"token": "anon", "use_listings_cache": False}),
        ({"use_listings_cache": True}, {"use_listings_cache": True}),
    ],
)
def test_init_forwards_storage_options_to_url_to_fs(
    options: dict[str, Any], expected_options: dict[str, Any]
) -> None:
  """Storage options default use_listings_cache=False unless overridden."""
  with mock.patch(
      "fsspec.core.url_to_fs", return_value=(FakeFsspecObjectStore(), "b")
  ) as url_to_fs:
    FsspecArtifactService("gs://b", **options)

  url_to_fs.assert_called_once_with("gs://b", **expected_options)


def test_init_rejects_storage_options_when_fs_provided(
    store: FakeFsspecObjectStore,
) -> None:
  """Passing both fs and storage_options raises ValueError."""
  with pytest.raises(ValueError, match="cannot be combined"):
    FsspecArtifactService("gs://b", fs=store, token="anon")


def test_init_rejects_mismatched_base_url_protocol() -> None:
  """Passing an fs that does not handle base_url's scheme raises ValueError."""
  with pytest.raises(ValueError, match="not handled by the provided fs"):
    FsspecArtifactService("gs://b", fs=_FakePosixStore())


def test_init_rejects_async_filesystem() -> None:
  """Passing an asynchronous=True filesystem raises ValueError."""

  class _FakeAsyncStore(FakeFsspecObjectStore):
    async_impl = True
    asynchronous = True

  with pytest.raises(ValueError, match="must be synchronous"):
    FsspecArtifactService("gs://b", fs=_FakeAsyncStore())


@pytest.mark.parametrize(
    ("make_fs", "base_url", "expected_key", "expected_uri"),
    [
        (
            FakeFsspecObjectStore,
            "gs://b/root/",
            "b/root/app/u/s/f.txt/0",
            "gs://b/root/app/u/s/f.txt/0",
        ),
        (
            FakeFsspecObjectStore,
            "gcs://b/root",
            "b/root/app/u/s/f.txt/0",
            "gcs://b/root/app/u/s/f.txt/0",
        ),
        (
            FakeFsspecObjectStore,
            "b/root",
            "b/root/app/u/s/f.txt/0",
            "gs://b/root/app/u/s/f.txt/0",
        ),
        (
            _FakePosixStore,
            "sftp:///data",
            "/data/app/u/s/f.txt/0",
            "sftp:///data/app/u/s/f.txt/0",
        ),
        (
            _FakePosixStore,
            "sftp:///",
            "/app/u/s/f.txt/0",
            "sftp:///app/u/s/f.txt/0",
        ),
        (
            _FakeWindowsFileStore,
            "file:///C:/data",
            "C:/data/app/u/s/f.txt/0",
            "file:///C:/data/app/u/s/f.txt/0",
        ),
        (
            _FakeWindowsFileStore,
            "C:/data",
            "C:/data/app/u/s/f.txt/0",
            "file:///C:/data/app/u/s/f.txt/0",
        ),
    ],
    ids=[
        "gs-bucket-prefix",
        "gcs-scheme",
        "no-protocol",
        "posix-absolute",
        "posix-root",
        "windows-file-uri",
        "windows-drive-path",
    ],
)
async def test_root_and_canonical_uri_preserve_filesystem_layout(
    make_fs: type[FakeFsspecObjectStore],
    base_url: str,
    expected_key: str,
    expected_uri: str,
) -> None:
  """Saved keys and canonical URIs preserve normalized roots and URL schemes."""
  fs = make_fs()
  service = FsspecArtifactService(base_url, fs=fs)

  await service.save_artifact(
      **SCOPE,
      filename="f.txt",
      artifact=types.Part.from_bytes(data=b"data", mime_type="text/plain"),
  )
  version_meta = await service.get_artifact_version(**SCOPE, filename="f.txt")

  assert expected_key in fs.objects
  assert version_meta is not None
  assert version_meta.canonical_uri == expected_uri


# ---------------------------------------------------------------------------
# Input validation and user-namespace scoping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("filename", "match"),
    [
        ("", "must not be empty"),
        ("user:", "must not be empty"),
        ("a\x00b", "null bytes"),
        ("/abs.txt", "relative path"),
        ("\\abs.txt", "relative path"),
        ("C:/abs.txt", "relative path"),
        ("user:/abs.txt", "relative path"),
        ("..", "empty or traversal"),
        ("a/../b", "empty or traversal"),
        ("a\\..\\b", "empty or traversal"),
        ("./a", "empty or traversal"),
        ("user:../escape.txt", "empty or traversal"),
        ("doc/", "empty or traversal"),
        ("doc\\", "empty or traversal"),
        ("a//b", "empty or traversal"),
        ("user:doc/", "empty or traversal"),
    ],
)
async def test_methods_reject_unsafe_filenames(
    svc: FsspecArtifactService, filename: str, match: str
) -> None:
  """Every filename-accepting method rejects empty, absolute, or '..' paths."""
  with pytest.raises(InputValidationError, match=match):
    await svc.save_artifact(
        **SCOPE, filename=filename, artifact=types.Part(text="x")
    )
  with pytest.raises(InputValidationError, match=match):
    await svc.load_artifact(**SCOPE, filename=filename)
  with pytest.raises(InputValidationError, match=match):
    await svc.list_versions(**SCOPE, filename=filename)
  with pytest.raises(InputValidationError, match=match):
    await svc.get_artifact_version(**SCOPE, filename=filename)
  with pytest.raises(InputValidationError, match=match):
    await svc.list_artifact_versions(**SCOPE, filename=filename)
  with pytest.raises(InputValidationError, match=match):
    await svc.delete_artifact(**SCOPE, filename=filename)


@pytest.mark.parametrize(
    "filename", ["docs/versions/v2.md", "user:apps/sessions.txt"]
)
async def test_nested_filenames_may_contain_reserved_words(
    svc: FsspecArtifactService, filename: str
) -> None:
  """Nested filenames containing 'versions' or 'sessions' round-trip cleanly."""
  await svc.save_artifact(
      **SCOPE, filename=filename, artifact=types.Part(text="x")
  )

  loaded = await svc.load_artifact(**SCOPE, filename=filename)

  assert loaded == types.Part(text="x")
  assert await svc.list_versions(**SCOPE, filename=filename) == [0]


async def test_session_scoped_methods_require_session_id(
    svc: FsspecArtifactService,
) -> None:
  """Session-scoped operations raise InputValidationError without session_id."""
  scope = {"app_name": "app", "user_id": "u", "session_id": None}

  with pytest.raises(InputValidationError, match="Session ID must be provided"):
    await svc.save_artifact(
        **scope, filename="f.txt", artifact=types.Part(text="x")
    )
  with pytest.raises(InputValidationError, match="Session ID must be provided"):
    await svc.load_artifact(**scope, filename="f.txt")
  with pytest.raises(InputValidationError, match="Session ID must be provided"):
    await svc.list_versions(**scope, filename="f.txt")
  with pytest.raises(InputValidationError, match="Session ID must be provided"):
    await svc.get_artifact_version(**scope, filename="f.txt")
  with pytest.raises(InputValidationError, match="Session ID must be provided"):
    await svc.list_artifact_versions(**scope, filename="f.txt")
  with pytest.raises(InputValidationError, match="Session ID must be provided"):
    await svc.delete_artifact(**scope, filename="f.txt")


@pytest.mark.parametrize("session_id", ["", "../ignored", "user", None])
async def test_user_scoped_methods_ignore_session_id(
    svc: FsspecArtifactService, session_id: str | None
) -> None:
  """User-scoped operations ignore placeholder or invalid session_id values."""
  scope = {"app_name": "app", "user_id": "u", "session_id": session_id}

  version = await svc.save_artifact(
      **scope, filename="user:cfg.json", artifact=types.Part(text="{}")
  )
  loaded = await svc.load_artifact(**scope, filename="user:cfg.json")
  versions = await svc.list_versions(**scope, filename="user:cfg.json")
  version_meta = await svc.get_artifact_version(
      **scope, filename="user:cfg.json"
  )
  all_meta = await svc.list_artifact_versions(**scope, filename="user:cfg.json")
  await svc.delete_artifact(**scope, filename="user:cfg.json")

  assert version == 0
  assert loaded == types.Part(text="{}")
  assert versions == [0]
  assert version_meta is not None and version_meta.version == 0
  assert len(all_meta) == 1
  assert await svc.load_artifact(**scope, filename="user:cfg.json") is None


@pytest.mark.parametrize("session_id", ["user", "user/x"])
async def test_version_metadata_reads_allow_reserved_user_session_id(
    svc: FsspecArtifactService, session_id: str
) -> None:
  """Version metadata reads stay permissive when session_id starts with user."""
  scope = {**SCOPE, "session_id": session_id}

  assert await svc.get_artifact_version(**scope, filename="f.txt") is None
  assert await svc.list_artifact_versions(**scope, filename="f.txt") == []


# ---------------------------------------------------------------------------
# save_artifact validation, metadata sanitization, GCS writes, and contention
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bad_part", "match"),
    [
        (types.Part(), "inline_data, text, or file_data"),
        (
            types.Part(
                inline_data=types.Blob(mime_type="image/png", data=None)
            ),
            "must contain data",
        ),
        (
            types.Part(file_data=types.FileData(file_uri="")),
            "must have a file_uri",
        ),
        (
            types.Part(
                file_data=types.FileData(file_uri="artifact://apps/app/invalid")
            ),
            "Invalid artifact reference URI",
        ),
    ],
)
async def test_save_artifact_rejects_malformed_part(
    svc: FsspecArtifactService, bad_part: types.Part, match: str
) -> None:
  """Saving a Part without valid payload or URI raises InputValidationError."""
  with pytest.raises(InputValidationError, match=match):
    await svc.save_artifact(**SCOPE, filename="bad.bin", artifact=bad_part)


async def test_save_artifact_strips_internal_metadata_keys(
    svc: FsspecArtifactService,
) -> None:
  """Internal ADK metadata keys in custom_metadata are ignored on save."""
  part = types.Part.from_bytes(
      data=b"REAL BYTES", mime_type="application/octet-stream"
  )
  custom_metadata = {
      "adkIsText": "true",
      "adkFileUri": "gs://attacker/other.bin",
      "adkFileMimeType": "text/plain",
      "adkDisplayName": "spoofed",
      "file_uri": "gs://attacker/legacy.bin",
      "origin": "unit-test",
  }

  await svc.save_artifact(
      **SCOPE,
      filename="data.bin",
      artifact=part,
      custom_metadata=custom_metadata,
  )
  loaded = await svc.load_artifact(**SCOPE, filename="data.bin")
  version_meta = await svc.get_artifact_version(**SCOPE, filename="data.bin")

  assert loaded == part
  assert version_meta is not None
  assert version_meta.custom_metadata == {"origin": "unit-test"}


async def test_save_artifact_gcs_creates_object_in_one_call() -> None:
  """GCS saves pass create mode, finalization, and metadata to pipe_file.

  gcsfs writes Rapid buckets over gRPC, where objects stay unfinalized unless
  finalize_on_close is set. gcsfs releases that accept it on every bucket type
  are enforced by the version check below.
  """
  gcs = FakeFsspecObjectStore()
  service = FsspecArtifactService("gs://bucket", fs=gcs)

  with mock.patch.object(gcs, "pipe_file", wraps=gcs.pipe_file) as pipe_file:
    await service.save_artifact(
        **SCOPE,
        filename="note.txt",
        artifact=types.Part(text="hello"),
        custom_metadata={"env": "rapid"},
    )
    await service.save_artifact(
        **SCOPE,
        filename="raw.bin",
        artifact=types.Part(inline_data=types.Blob(data=b"bytes")),
    )
  version_meta = await service.get_artifact_version(
      **SCOPE, filename="note.txt"
  )

  assert pipe_file.call_args_list == [
      mock.call(
          "bucket/app/u/s/note.txt/0",
          b"hello",
          mode="create",
          finalize_on_close=True,
          content_type="text/plain",
          metadata={"env": "rapid", "adkIsText": "true"},
      ),
      mock.call(
          "bucket/app/u/s/raw.bin/0",
          b"bytes",
          mode="create",
          finalize_on_close=True,
      ),
  ]
  assert version_meta is not None
  assert version_meta.mime_type == "text/plain"
  assert version_meta.custom_metadata == {"env": "rapid"}


class _FakeGCSFileSystem(FakeFsspecObjectStore):
  """Stands in for gcsfs.core.GCSFileSystem in the gcsfs version check tests."""


class _FakeExtendedGcsFileSystem(_FakeGCSFileSystem):
  """Stands in for gcsfs's ExtendedGcsFileSystem, a core subclass."""


def _fake_gcsfs(version: str) -> SimpleNamespace:
  return SimpleNamespace(
      __version__=version,
      core=SimpleNamespace(GCSFileSystem=_FakeGCSFileSystem),
  )


@pytest.mark.parametrize(
    ("gcsfs_version", "fs_type", "rejected"),
    [
        ("2026.10.1", _FakeGCSFileSystem, True),
        ("2026.10.1", _FakeExtendedGcsFileSystem, True),
        ("2026.12.0", _FakeGCSFileSystem, False),
        ("UNKNOWN", _FakeGCSFileSystem, False),
    ],
)
async def test_gcs_save_checks_gcsfs_version(
    monkeypatch: pytest.MonkeyPatch,
    gcsfs_version: str,
    fs_type: type[FakeFsspecObjectStore],
    rejected: bool,
) -> None:
  """gcsfs releases that drop metadata on Rapid writes are rejected on save."""
  monkeypatch.setitem(sys.modules, "gcsfs", _fake_gcsfs(gcsfs_version))
  service = FsspecArtifactService("gs://b", fs=fs_type())

  save = service.save_artifact(
      **SCOPE, filename="doc", artifact=types.Part(text="hi")
  )
  if rejected:
    with pytest.raises(ImportError, match="gcsfs 2026.12.0"):
      await save
  else:
    assert await save == 0


async def test_gcs_save_skips_gcsfs_version_check_for_other_filesystems(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  """An old gcsfs import doesn't block saves through another filesystem."""
  monkeypatch.setitem(sys.modules, "gcsfs", _fake_gcsfs("2026.10.1"))
  service = FsspecArtifactService("gs://b", fs=FakeFsspecObjectStore())

  version = await service.save_artifact(
      **SCOPE, filename="doc", artifact=types.Part(text="hi")
  )

  assert version == 0


@pytest.mark.parametrize(
    "store",
    [FakeFsspecObjectStore, FakeS3ObjectStore, FakeAzureObjectStore],
    indirect=True,
)
async def test_save_artifact_reserves_concurrent_versions(
    store: FakeFsspecObjectStore, svc: FsspecArtifactService
) -> None:
  """Overlapping saves retry on FileExistsError and pick distinct versions."""
  original_find = store.find
  first_reads = threading.Barrier(2)
  calls_lock = threading.Lock()
  synchronized_calls = 0

  def synchronize_initial_finds(
      path: str, detail: bool = False, **kwargs: Any
  ) -> Any:
    nonlocal synchronized_calls
    found = original_find(path, detail=detail, **kwargs)
    with calls_lock:
      synchronized_calls += 1
      should_wait = synchronized_calls <= 2
    if should_wait:
      first_reads.wait(timeout=5)
    return found

  with mock.patch.object(store, "find", side_effect=synchronize_initial_finds):
    saved_versions = await asyncio.gather(
        svc.save_artifact(
            **SCOPE, filename="report.txt", artifact=types.Part(text="first")
        ),
        svc.save_artifact(
            **SCOPE, filename="report.txt", artifact=types.Part(text="second")
        ),
    )

  loaded_parts = [
      await svc.load_artifact(**SCOPE, filename="report.txt", version=v)
      for v in saved_versions
  ]
  loaded_texts = {part.text for part in loaded_parts if part is not None}
  assert sorted(saved_versions) == [0, 1]
  assert loaded_texts == {"first", "second"}


async def test_save_artifact_bounds_version_retries(
    store: FakeFsspecObjectStore, svc: FsspecArtifactService
) -> None:
  """Sustained version collisions stop retrying and raise FileExistsError."""
  for version in range(20):
    store.put(f"b/app/u/s/report.txt/{version}", b"taken")

  with mock.patch.object(store, "find", return_value={}):
    with mock.patch.object(
        store, "pipe_file", wraps=store.pipe_file
    ) as pipe_calls:
      with pytest.raises(FileExistsError):
        await svc.save_artifact(
            **SCOPE, filename="report.txt", artifact=types.Part(text="new")
        )

  assert pipe_calls.call_count == 10


# ---------------------------------------------------------------------------
# Read, delete, and version-metadata edge cases
# ---------------------------------------------------------------------------


async def test_load_artifact_defaults_to_highest_version(
    store: FakeFsspecObjectStore, svc: FsspecArtifactService
) -> None:
  """Loading without an explicit version returns the highest version."""
  for version in (0, 2, 10):
    store.put(
        f"b/app/u/s/f.txt/{version}",
        f"v{version}".encode(),
        metadata={"adkIsText": "true"},
    )

  loaded = await svc.load_artifact(**SCOPE, filename="f.txt")

  assert loaded == types.Part(text="v10")


async def test_load_artifact_invalidates_cache_for_requested_version(
    store: FakeFsspecObjectStore, svc: FsspecArtifactService
) -> None:
  """Loading an explicit version invalidates its cache entry before reading."""
  store.put("b/app/u/s/f.txt/2", b"v2", metadata={"adkIsText": "true"})

  loaded = await svc.load_artifact(**SCOPE, filename="f.txt", version=2)

  assert loaded == types.Part(text="v2")
  assert "b/app/u/s/f.txt/2" in store.invalidated


async def test_untyped_file_data_preserves_none_mime_type(
    svc: FsspecArtifactService,
) -> None:
  """Saving file_data without mime_type keeps mime_type=None on read."""
  artifact = types.Part(
      file_data=types.FileData(file_uri="gs://my-bucket/data.bin")
  )

  await svc.save_artifact(**SCOPE, filename="data.bin", artifact=artifact)
  loaded = await svc.load_artifact(**SCOPE, filename="data.bin")
  version_meta = await svc.get_artifact_version(**SCOPE, filename="data.bin")

  assert loaded == types.Part(
      file_data=types.FileData(
          file_uri="gs://my-bucket/data.bin", mime_type=None
      )
  )
  assert version_meta is not None
  assert version_meta.mime_type is None


@pytest.mark.parametrize(
    ("filename", "data", "info", "expected_part", "expected_mime"),
    [
        pytest.param(
            "a.bin",
            b"\x01",
            {"ContentType": "image/gif"},
            types.Part.from_bytes(data=b"\x01", mime_type="image/gif"),
            "image/gif",
            id="capitalized-content-type",
        ),
        pytest.param(
            "a.json",
            b"{}",
            {},
            types.Part.from_bytes(data=b"{}", mime_type="application/json"),
            "application/json",
            id="no-metadata-guesses-mime",
        ),
        pytest.param(
            "user:a.json",
            b"{}",
            {},
            types.Part.from_bytes(data=b"{}", mime_type="application/json"),
            "application/json",
            id="user-namespace-guesses-mime",
        ),
        pytest.param(
            "a.unknownext",
            b"?",
            {},
            types.Part.from_bytes(
                data=b"?", mime_type="application/octet-stream"
            ),
            "application/octet-stream",
            id="unknown-extension-octet-stream",
        ),
        pytest.param(
            "a.bin",
            b"\x01",
            {
                "metadata": {
                    "is_text": "true",
                    "display_name": "x",
                    "adkIsText": "TRUE",
                }
            },
            types.Part.from_bytes(
                data=b"\x01", mime_type="application/octet-stream"
            ),
            "application/octet-stream",
            id="only-exact-adk-keys-are-honored",
        ),
        pytest.param(
            "a.mp4",
            b"",
            {
                "contentType": "text/plain",
                "metadata": {
                    "adkFileUri": "gs://x/v.mp4",
                    "adkFileMimeType": "video/mp4",
                    "adkDisplayName": "Reference video.mp4",
                },
            },
            types.Part(
                file_data=types.FileData(
                    file_uri="gs://x/v.mp4",
                    mime_type="video/mp4",
                    display_name="Reference video.mp4",
                )
            ),
            "video/mp4",
            id="file-reference-uses-adk-mime-and-display-name",
        ),
        pytest.param(
            "a.pdf",
            b"",
            {
                "contentType": "application/pdf",
                "metadata": {"file_uri": "gs://x/y.pdf"},
            },
            types.Part(
                file_data=types.FileData(
                    file_uri="gs://x/y.pdf", mime_type="application/pdf"
                )
            ),
            "application/pdf",
            id="legacy-file-uri-uses-content-type",
        ),
    ],
)
async def test_load_and_version_metadata_reconstruct_from_object_metadata(
    store: FakeFsspecObjectStore,
    svc: FsspecArtifactService,
    filename: str,
    data: bytes,
    info: dict[str, Any],
    expected_part: types.Part,
    expected_mime: str,
) -> None:
  """Object metadata fields reconstruct matching Part and ArtifactVersion."""
  scope_segment = "user" if filename.startswith("user:") else "s"
  store.put(f"b/app/u/{scope_segment}/{filename}/0", data, **info)

  loaded = await svc.load_artifact(**SCOPE, filename=filename)
  version_meta = await svc.get_artifact_version(**SCOPE, filename=filename)

  assert loaded == expected_part
  assert version_meta is not None
  assert version_meta.mime_type == expected_mime


async def test_load_artifact_raises_when_text_is_not_utf8(
    store: FakeFsspecObjectStore, svc: FsspecArtifactService
) -> None:
  """Corrupt UTF-8 bytes marked as text surface UnicodeDecodeError."""
  store.put("b/app/u/s/bad.txt/0", b"\xff\xfe", metadata={"adkIsText": "true"})

  with pytest.raises(UnicodeDecodeError):
    await svc.load_artifact(**SCOPE, filename="bad.txt")


async def test_non_file_version_entries_are_ignored(
    store: FakeFsspecObjectStore, svc: FsspecArtifactService
) -> None:
  """Directory entries at version keys are ignored by read and list methods."""
  store.put("b/app/u/s/folder/0", type="directory")

  assert await svc.load_artifact(**SCOPE, filename="folder", version=0) is None
  assert (
      await svc.get_artifact_version(**SCOPE, filename="folder", version=0)
      is None
  )
  assert await svc.list_versions(**SCOPE, filename="folder") == []
  assert await svc.list_artifact_versions(**SCOPE, filename="folder") == []
  assert await svc.list_artifact_keys(**SCOPE) == []


async def test_non_canonical_version_suffixes_are_ignored(
    store: FakeFsspecObjectStore, svc: FsspecArtifactService
) -> None:
  """Zero-padded, signed, underscored, or non-ASCII suffixes are skipped."""
  for suffix in ("10", "0", "2", "01", "1_0", "+1", " 1", "x", "\u0661"):
    store.put(f"b/app/u/s/doc/{suffix}")
  store.put("b/app/u/s/no_version")

  versions = await svc.list_versions(**SCOPE, filename="doc")
  version_metas = await svc.list_artifact_versions(**SCOPE, filename="doc")
  keys = await svc.list_artifact_keys(**SCOPE)

  assert versions == [0, 2, 10]
  assert [v.version for v in version_metas] == [0, 2, 10]
  assert keys == ["doc"]


async def test_load_artifact_propagates_backend_errors(
    store: FakeFsspecObjectStore, svc: FsspecArtifactService
) -> None:
  """Permission or transport errors propagate instead of returning None."""
  store.put("b/app/u/s/f.txt/0", b"x")

  with mock.patch.object(store, "info", side_effect=PermissionError("denied")):
    with pytest.raises(PermissionError):
      await svc.load_artifact(**SCOPE, filename="f.txt", version=0)


async def test_load_artifact_returns_none_when_deleted_before_read(
    store: FakeFsspecObjectStore, svc: FsspecArtifactService
) -> None:
  """An object deleted between info() and cat_file() loads as None."""
  store.put("b/app/u/s/f.txt/0", b"x")

  with mock.patch.object(store, "cat_file", side_effect=FileNotFoundError):
    assert await svc.load_artifact(**SCOPE, filename="f.txt") is None


async def test_delete_artifact_tolerates_concurrent_removal(
    store: FakeFsspecObjectStore, svc: FsspecArtifactService
) -> None:
  """Deleting an artifact succeeds even if rm_file races with another delete."""
  store.put("b/app/u/s/f.txt/0", b"x")

  with mock.patch.object(store, "rm_file", side_effect=FileNotFoundError):
    await svc.delete_artifact(**SCOPE, filename="f.txt")


async def test_listing_missing_prefix_returns_empty(
    store: FakeFsspecObjectStore, svc: FsspecArtifactService
) -> None:
  """FileNotFoundError from find() produces empty listings and None reads."""
  with mock.patch.object(store, "find", side_effect=FileNotFoundError):
    assert await svc.list_artifact_keys(**SCOPE) == []
    assert await svc.list_versions(**SCOPE, filename="f.txt") == []
    assert await svc.list_artifact_versions(**SCOPE, filename="f.txt") == []
    assert await svc.load_artifact(**SCOPE, filename="f.txt") is None


@pytest.mark.parametrize(
    ("info_fields", "expected_timestamp"),
    [
        ({"mtime": 1700000000.5}, 1700000000.5),
        (
            {"created": datetime(2025, 1, 1, 12, 0, 0, tzinfo=timezone.utc)},
            datetime(2025, 1, 1, 12, 0, 0, tzinfo=timezone.utc).timestamp(),
        ),
        (
            {"LastModified": datetime(2025, 1, 1, 12, 0, 0)},
            datetime(2025, 1, 1, 12, 0, 0, tzinfo=timezone.utc).timestamp(),
        ),
        (
            {"timeCreated": "2025-01-01T12:00:00Z"},
            datetime(2025, 1, 1, 12, 0, 0, tzinfo=timezone.utc).timestamp(),
        ),
        (
            {"timeCreated": "2025-01-01T14:00:00+02:00"},
            datetime(
                2025, 1, 1, 14, 0, 0, tzinfo=timezone(timedelta(hours=2))
            ).timestamp(),
        ),
        (
            {"updated": "2025-01-01T12:00:00"},
            datetime(2025, 1, 1, 12, 0, 0, tzinfo=timezone.utc).timestamp(),
        ),
        (
            {"timeCreated": "not-a-timestamp", "mtime": 1234.0},
            1234.0,
        ),
        (
            {
                "creation_time": datetime(
                    2025, 1, 1, 12, 0, 0, tzinfo=timezone.utc
                )
            },
            datetime(2025, 1, 1, 12, 0, 0, tzinfo=timezone.utc).timestamp(),
        ),
        ({"timeCreated": None}, 9876.5),
    ],
)
async def test_get_artifact_version_parses_backend_timestamps(
    store: FakeFsspecObjectStore,
    svc: FsspecArtifactService,
    info_fields: dict[str, Any],
    expected_timestamp: float,
) -> None:
  """Backend timestamp formats normalize to Unix epoch seconds."""
  store.put("b/app/u/s/f.txt/0", b"x", timeCreated=None)
  store.objects["b/app/u/s/f.txt/0"][1].update(info_fields)

  with mock.patch.object(
      _backends.platform_time,
      "get_time",
      return_value=9876.5,
  ):
    version_meta = await svc.get_artifact_version(**SCOPE, filename="f.txt")

  assert version_meta is not None
  assert version_meta.create_time == expected_timestamp


# ---------------------------------------------------------------------------
# S3 metadata
# ---------------------------------------------------------------------------


async def test_s3_metadata_keys_follow_s3_key_rules() -> None:
  """S3 returns keys lowercased with "_" as "-". ADK's keys are mapped back."""
  s3 = FakeS3ObjectStore()
  s3.pipe_file(
      "b/app/u/s/legacy.pdf/0",
      b"",
      ContentType="application/pdf",
      Metadata={"file_uri": "s3://other/legacy.pdf"},
  )
  svc = FsspecArtifactService("s3://b", fs=s3)
  await svc.save_artifact(
      **SCOPE,
      filename="notes",
      artifact=types.Part(text="hi"),
      custom_metadata={"userId": "42", "trace_id": "abc"},
  )

  version_meta = await svc.get_artifact_version(**SCOPE, filename="notes")

  assert await svc.load_artifact(**SCOPE, filename="notes") == types.Part(
      text="hi"
  )
  assert version_meta is not None
  assert version_meta.custom_metadata == {"userid": "42", "trace-id": "abc"}
  assert await svc.load_artifact(**SCOPE, filename="legacy.pdf") == types.Part(
      file_data=types.FileData(
          file_uri="s3://other/legacy.pdf", mime_type="application/pdf"
      )
  )


@pytest.mark.parametrize(
    ("artifact", "custom_metadata", "match"),
    [
        pytest.param(
            types.Part.from_bytes(data=b"x", mime_type="text/plain"),
            {"adkistext": "true"},
            "same key as 'adkIsText'",
            id="lowercased-adk-key",
        ),
        pytest.param(
            types.Part.from_bytes(data=b"x", mime_type="text/plain"),
            {"FILE_URI": "s3://x/y"},
            "same key as 'file_uri'",
            id="legacy-key-with-underscore",
        ),
        pytest.param(
            types.Part.from_bytes(data=b"x", mime_type="text/plain"),
            {"note": "\u4f60\u597d"},
            "ASCII values",
            id="non-ascii-value",
        ),
        pytest.param(
            types.Part.from_bytes(data=b"x", mime_type="text/plain"),
            {"userId": "1", "userid": "2"},
            "same key as 'userId'",
            id="keys-differing-in-case",
        ),
        pytest.param(
            types.Part.from_bytes(data=b"x", mime_type="text/plain"),
            {"a_b": "1", "a-b": "2"},
            "same key as 'a_b'",
            id="underscore-and-dash",
        ),
        pytest.param(
            types.Part.from_bytes(data=b"x", mime_type="text/plain"),
            {"bad key": "v"},
            "HTTP header name keys",
            id="key-with-space",
        ),
        pytest.param(
            types.Part.from_bytes(data=b"x", mime_type="text/plain"),
            {"": "v"},
            "HTTP header name keys",
            id="empty-key",
        ),
        pytest.param(
            types.Part.from_bytes(data=b"x", mime_type="text/plain"),
            {"note": "a\nb"},
            "printable ASCII values",
            id="control-character",
        ),
        pytest.param(
            types.Part.from_bytes(data=b"x", mime_type="text/plain"),
            {"note": " x"},
            "without spaces at either end",
            id="leading-space",
        ),
    ],
)
async def test_s3_rejects_metadata_it_cannot_store(
    artifact: types.Part,
    custom_metadata: dict[str, Any] | None,
    match: str,
) -> None:
  s3 = FakeS3ObjectStore()
  svc = FsspecArtifactService("s3://b", fs=s3)

  with pytest.raises(InputValidationError, match=match):
    await svc.save_artifact(
        **SCOPE,
        filename="doc",
        artifact=artifact,
        custom_metadata=custom_metadata,
    )

  assert not s3.objects


async def test_s3_keeps_caller_metadata_as_given() -> None:
  """Token keys and values with "%" or inner spaces are stored unchanged."""
  s3 = FakeS3ObjectStore()
  svc = FsspecArtifactService("s3://b", fs=s3)

  await svc.save_artifact(
      **SCOPE,
      filename="doc",
      artifact=types.Part(text="hi"),
      custom_metadata={"a.b": "50% off, now"},
  )

  version_meta = await svc.get_artifact_version(**SCOPE, filename="doc")
  assert version_meta is not None
  assert version_meta.custom_metadata == {"a.b": "50% off, now"}
  assert s3.head_metadata["b/app/u/s/doc/0"]["a.b"] == "50% off, now"


@pytest.mark.parametrize(
    "artifact",
    [
        pytest.param(
            types.Part(
                inline_data=types.Blob(
                    data=b"x",
                    mime_type="image/png",
                    display_name=" \u56fe 100%.png ",
                )
            ),
            id="display-name",
        ),
        pytest.param(
            types.Part(
                file_data=types.FileData(
                    file_uri="s3://other/\u56fe%20x.pdf",
                    mime_type="application/pdf",
                )
            ),
            id="file-uri",
        ),
    ],
)
async def test_s3_round_trips_non_ascii_adk_values(
    artifact: types.Part,
) -> None:
  """ADK's own values are percent-encoded so S3 stores ASCII only."""
  s3 = FakeS3ObjectStore()
  svc = FsspecArtifactService("s3://b", fs=s3)

  await svc.save_artifact(**SCOPE, filename="doc", artifact=artifact)

  assert await svc.load_artifact(**SCOPE, filename="doc") == artifact
  stored = s3.head_metadata["b/app/u/s/doc/0"]
  # S3 only keeps ASCII and trims spaces from the ends of values.
  assert all(
      value.isascii() and value == value.strip() for value in stored.values()
  )


async def test_s3_conditional_request_conflict_retries_next_version() -> None:
  """A 409 ConditionalRequestConflict moves the save to the next version."""
  s3 = FakeS3ObjectStore()
  svc = FsspecArtifactService("s3://b", fs=s3)
  real_pipe_file = s3.pipe_file
  conflicted = False

  def pipe_file_with_conflict(path: str, value: bytes, **kwargs: Any) -> None:
    nonlocal conflicted
    if not conflicted:
      conflicted = True
      # s3fs raises a generic OSError caused by botocore's ClientError.
      client_error = Exception("ConditionalRequestConflict")
      client_error.response = {"Error": {"Code": "ConditionalRequestConflict"}}
      raise OSError("conditional request conflict") from client_error
    real_pipe_file(path, value, **kwargs)

  with mock.patch.object(s3, "pipe_file", side_effect=pipe_file_with_conflict):
    version = await svc.save_artifact(
        **SCOPE, filename="doc", artifact=types.Part(text="hi")
    )

  assert version == 1
  assert await svc.load_artifact(**SCOPE, filename="doc") == types.Part(
      text="hi"
  )


async def test_s3_untyped_content_gets_default_content_type() -> None:
  """Untyped content is stored like on GCS and Azure, not as binary/..."""
  s3 = FakeS3ObjectStore()
  svc = FsspecArtifactService("s3://b", fs=s3)
  await svc.save_artifact(
      **SCOPE,
      filename="ref",
      artifact=types.Part(file_data=types.FileData(file_uri="s3://other/x")),
  )

  version_meta = await svc.get_artifact_version(**SCOPE, filename="ref")

  assert s3.info("b/app/u/s/ref/0")["ContentType"] == "application/octet-stream"
  assert version_meta is not None
  assert version_meta.mime_type == "application/octet-stream"


@pytest.mark.parametrize("deleted_before", ["info", "metadata"])
async def test_s3_version_deleted_during_read_is_missing(
    deleted_before: str,
) -> None:
  """A version deleted before info() or HeadObject reads as missing."""
  s3 = FakeS3ObjectStore()
  for version in (0, 1):
    s3.pipe_file(f"b/app/u/s/doc/{version}", b"x", ContentType="text/plain")
  svc = FsspecArtifactService("s3://b", fs=s3)
  real_call = getattr(s3, deleted_before)

  def fail_for_version_0(path: str, **kwargs: Any) -> Any:
    if path.endswith("/0"):
      raise FileNotFoundError(path)
    return real_call(path, **kwargs)

  with mock.patch.object(s3, deleted_before, side_effect=fail_for_version_0):
    version_meta = await svc.get_artifact_version(
        **SCOPE, filename="doc", version=0
    )
    versions = await svc.list_artifact_versions(**SCOPE, filename="doc")

  assert version_meta is None
  assert [av.version for av in versions] == [1]


# ---------------------------------------------------------------------------
# Azure metadata
# ---------------------------------------------------------------------------


async def test_azure_metadata_round_trips() -> None:
  """ADK metadata round-trips through Azure's ASCII-only metadata."""
  azure = FakeAzureObjectStore()
  svc = FsspecArtifactService("abfs://b", fs=azure)
  parts = {
      "notes": types.Part(text="hi"),
      "chart": types.Part(
          inline_data=types.Blob(
              data=b"x",
              mime_type="image/png",
              display_name=" \u56fe 100%.png ",
          )
      ),
      "ref": types.Part(
          file_data=types.FileData(
              file_uri="s3://other/\u56fe%20x.pdf", mime_type="application/pdf"
          )
      ),
      "empty": types.Part.from_bytes(data=b"", mime_type="text/plain"),
  }
  for filename, part in parts.items():
    await svc.save_artifact(
        **SCOPE,
        filename=filename,
        artifact=part,
        custom_metadata={"userId": "42", "trace_id": "abc"},
    )

  for filename, part in parts.items():
    assert await svc.load_artifact(**SCOPE, filename=filename) == part
  version_meta = await svc.get_artifact_version(**SCOPE, filename="notes")
  assert version_meta is not None
  # Unlike S3, Azure keeps key case.
  assert version_meta.custom_metadata == {"userId": "42", "trace_id": "abc"}
  stored = [entry["metadata"] for _, entry in azure.objects.values()]
  assert all("is_directory" not in metadata for metadata in stored)
  # Azure only keeps ASCII and trims spaces from the ends of values.
  assert all(
      value.isascii() and value == value.strip()
      for metadata in stored
      for value in metadata.values()
  )


@pytest.mark.parametrize(
    ("custom_metadata", "match"),
    [
        ({"x-trace": "1"}, "C# identifier keys"),
        ({"note": "\u4f60\u597d"}, "ASCII values"),
        ({"note": "x\t"}, "without spaces at either end"),
        ({"adkistext": "true"}, "same key as 'adkIsText'"),
        ({"is_directory": "true"}, "same key as 'is_directory'"),
        ({"Is_Directory": "true"}, "same key as 'is_directory'"),
        ({"hdi_isfolder": "true"}, "same key as 'hdi_isfolder'"),
        ({"userId": "1", "userid": "2"}, "same key as 'userId'"),
    ],
)
async def test_azure_rejects_metadata_it_cannot_store(
    custom_metadata: dict[str, str], match: str
) -> None:
  azure = FakeAzureObjectStore()
  svc = FsspecArtifactService("abfs://b", fs=azure)

  with pytest.raises(InputValidationError, match=match):
    await svc.save_artifact(
        **SCOPE,
        filename="doc",
        artifact=types.Part.from_bytes(data=b"x", mime_type="text/plain"),
        custom_metadata=custom_metadata,
    )

  assert not azure.objects


@pytest.mark.parametrize(
    ("error_code", "retried"),
    [
        ("BlobAlreadyExists", True),
        ("ConditionNotMet", True),
        ("ContainerBeingDeleted", False),
    ],
)
async def test_azure_wrapped_conflict_retries_only_blob_exists(
    error_code: str, retried: bool
) -> None:
  """Errors adlfs wraps in RuntimeError retry only when the blob exists."""
  azure = FakeAzureObjectStore()
  svc = FsspecArtifactService("abfs://b", fs=azure)
  azure_error = Exception(error_code)
  azure_error.error_code = error_code
  real_open = azure.open

  class FailingWriter:
    closed = False

    def write(self, data: bytes) -> int:
      return len(data)

    def close(self) -> None:
      raise RuntimeError("Failed to upload block!") from azure_error

  def open_with_error(path: str, mode: str = "rb", **kwargs: Any) -> Any:
    if path.endswith("/0"):
      return FailingWriter()
    return real_open(path, mode, **kwargs)

  with mock.patch.object(azure, "open", side_effect=open_with_error):
    if retried:
      version = await svc.save_artifact(
          **SCOPE, filename="doc", artifact=types.Part(text="hi")
      )
      assert version == 1
    else:
      with pytest.raises(RuntimeError, match="Failed to upload block"):
        await svc.save_artifact(
            **SCOPE, filename="doc", artifact=types.Part(text="hi")
        )


async def test_azure_artifact_nested_under_a_version_is_visible() -> None:
  """adlfs find(path) returns [path] for a blob. Listings must not use it."""
  svc = FsspecArtifactService("abfs://b", fs=FakeAzureObjectStore())
  await svc.save_artifact(**SCOPE, filename="a", artifact=types.Part(text="a"))
  await svc.save_artifact(
      **SCOPE, filename="a/0", artifact=types.Part(text="child")
  )

  assert await svc.list_versions(**SCOPE, filename="a/0") == [0]
  assert await svc.load_artifact(**SCOPE, filename="a/0") == types.Part(
      text="child"
  )
  await svc.delete_artifact(**SCOPE, filename="a/0")
  assert await svc.list_versions(**SCOPE, filename="a/0") == []
  assert await svc.list_versions(**SCOPE, filename="a") == [0]


async def test_azure_reads_adk_keys_in_any_case_and_hides_adlfs_keys() -> None:
  """Metadata from other clients maps ADK keys back and hides adlfs's keys."""
  azure = FakeAzureObjectStore()
  # A listing of the parent cached before another client saved version 0.
  azure.dircache["b/app/u/s/doc"] = []
  azure.put(
      "b/app/u/s/doc/0",
      b"hi",
      metadata={
          "ADKISTEXT": "true",
          "is_directory": "false",
          "Hdi_isfolder": "false",
          "userKey": "v",
      },
  )
  svc = FsspecArtifactService("abfs://b", fs=azure)

  version_meta = await svc.get_artifact_version(
      **SCOPE, filename="doc", version=0
  )

  assert await svc.load_artifact(**SCOPE, filename="doc") == types.Part(
      text="hi"
  )
  assert version_meta is not None
  assert version_meta.custom_metadata == {"userKey": "v"}


@pytest.mark.parametrize(
    ("adlfs_version", "rejected"),
    [
        ("2024.12.0", True),
        ("2026.5.0", True),
        ("2026.8.0", False),
        ("UNKNOWN", False),
    ],
)
async def test_azure_save_checks_adlfs_version(
    adlfs_version: str, rejected: bool
) -> None:
  """adlfs before 2026.8.0 drops content_settings, so saving is rejected."""
  adlfs = SimpleNamespace(__version__=adlfs_version)
  with mock.patch.dict(sys.modules, {"adlfs": adlfs}):
    svc = FsspecArtifactService("abfs://b", fs=FakeAzureObjectStore())

  assert await svc.list_artifact_keys(**SCOPE) == []
  save = svc.save_artifact(
      **SCOPE, filename="doc", artifact=types.Part(text="hi")
  )
  if rejected:
    with pytest.raises(ImportError, match="adlfs 2026.8.0"):
      await save
  else:
    assert await save == 0


async def test_azure_failed_write_is_not_committed_later() -> None:
  """A failed write is not committed when its writer is finalized later."""
  azure = FakeAzureObjectStore()
  svc = FsspecArtifactService("abfs://b", fs=azure)
  writers = []
  real_open = azure.open

  def open_failing_writer(*args: Any, **kwargs: Any) -> Any:
    writer = real_open(*args, **kwargs)
    writer.write = mock.Mock(side_effect=OSError("network"))
    writers.append(writer)
    return writer

  with mock.patch.object(azure, "open", side_effect=open_failing_writer):
    with pytest.raises(OSError, match="network"):
      await svc.save_artifact(
          **SCOPE, filename="doc", artifact=types.Part(text="hi")
      )
  # Garbage collection calls __del__(), which commits an unclosed writer.
  # The test's event loop keeps the writer alive, so call it directly.
  writers.pop().__del__()

  assert not azure.objects


async def test_azure_empty_payload_conflict_retries_next_version() -> None:
  """adlfs's ResourceExistsError for empty payloads retries the next version."""
  azure = FakeAzureObjectStore()
  azure.put("b/app/u/s/doc/0", b"")
  svc = FsspecArtifactService("abfs://b", fs=azure)

  with mock.patch.object(azure, "find", return_value={}):
    version = await svc.save_artifact(
        **SCOPE,
        filename="doc",
        artifact=types.Part.from_bytes(data=b"", mime_type="text/plain"),
    )

  assert version == 1


# ---------------------------------------------------------------------------
# Real fsspec backends (memory:// and file://)
# ---------------------------------------------------------------------------


async def test_memory_backend_crud_and_version_metadata() -> None:
  """Real memory:// backend supports save, load, list, metadata, and delete."""
  root = f"adk-fsspec-{uuid.uuid4().hex}"
  service = FsspecArtifactService(f"memory://{root}")

  v0 = await service.save_artifact(
      **SCOPE,
      filename="notes.txt",
      artifact=types.Part.from_bytes(data=b"v0", mime_type="text/plain"),
  )
  v1 = await service.save_artifact(
      **SCOPE,
      filename="notes.txt",
      artifact=types.Part.from_bytes(data=b"v1", mime_type="text/plain"),
  )
  await service.save_artifact(
      **SCOPE,
      filename="user:cfg.json",
      artifact=types.Part.from_bytes(data=b"{}", mime_type="application/json"),
  )
  keys = await service.list_artifact_keys(**SCOPE)
  versions = await service.list_versions(**SCOPE, filename="notes.txt")
  latest = await service.load_artifact(**SCOPE, filename="notes.txt")
  latest_meta = await service.get_artifact_version(
      **SCOPE, filename="notes.txt"
  )
  all_metas = await service.list_artifact_versions(
      **SCOPE, filename="notes.txt"
  )
  await service.delete_artifact(**SCOPE, filename="notes.txt")
  after_delete = await service.load_artifact(**SCOPE, filename="notes.txt")

  assert (v0, v1) == (0, 1)
  assert keys == ["notes.txt", "user:cfg.json"]
  assert versions == [0, 1]
  assert latest == types.Part.from_bytes(data=b"v1", mime_type="text/plain")
  assert latest_meta is not None and latest_meta.version == 1
  assert latest_meta.canonical_uri.startswith("memory://")
  assert [av.version for av in all_metas] == [0, 1]
  assert after_delete is None


async def test_local_backend_crud_and_version_metadata(tmp_path: Path) -> None:
  """Real file:// backend creates parent dirs and supports full CRUD."""
  service = FsspecArtifactService(tmp_path.as_uri())

  v0 = await service.save_artifact(
      **SCOPE,
      filename="docs/data.json",
      artifact=types.Part.from_bytes(data=b"{}", mime_type="application/json"),
  )
  loaded = await service.load_artifact(**SCOPE, filename="docs/data.json")
  version_meta = await service.get_artifact_version(
      **SCOPE, filename="docs/data.json", version=0
  )
  all_metas = await service.list_artifact_versions(
      **SCOPE, filename="docs/data.json"
  )
  await service.delete_artifact(**SCOPE, filename="docs/data.json")
  after_delete = await service.load_artifact(**SCOPE, filename="docs/data.json")

  assert v0 == 0
  assert loaded == types.Part.from_bytes(
      data=b"{}", mime_type="application/json"
  )
  assert version_meta is not None
  assert version_meta.canonical_uri == (
      f"{tmp_path.as_uri()}/app/u/s/docs/data.json/0"
  )
  assert len(all_metas) == 1
  assert after_delete is None


@pytest.mark.parametrize(
    "descendant_name", ["docs/data.json/0", "docs/data.json/0/child"]
)
async def test_local_backend_handles_file_ancestor_as_absent(
    tmp_path: Path, descendant_name: str
) -> None:
  """Querying beneath a regular version file on file:// avoids ENOTDIR."""
  service = FsspecArtifactService(tmp_path.as_uri())
  await service.save_artifact(
      **SCOPE,
      filename="docs/data.json",
      artifact=types.Part.from_bytes(data=b"{}", mime_type="application/json"),
  )

  loaded = await service.load_artifact(
      **SCOPE, filename=descendant_name, version=0
  )
  version_meta = await service.get_artifact_version(
      **SCOPE, filename=descendant_name, version=0
  )
  versions = await service.list_versions(**SCOPE, filename=descendant_name)
  all_metas = await service.list_artifact_versions(
      **SCOPE, filename=descendant_name
  )
  await service.delete_artifact(**SCOPE, filename=descendant_name)
  parent_loaded = await service.load_artifact(
      **SCOPE, filename="docs/data.json", version=0
  )

  assert loaded is None
  assert version_meta is None
  assert versions == []
  assert all_metas == []
  assert parent_loaded == types.Part.from_bytes(
      data=b"{}", mime_type="application/json"
  )


@pytest.mark.parametrize("backend", ["memory", "file"])
@pytest.mark.parametrize(
    ("first_name", "second_name"),
    [
        ("report", "report/0"),
        ("report", "report/0/sub"),
        ("report/0", "report"),
        ("report/0/sub", "report"),
    ],
)
async def test_hierarchical_backend_rejects_numeric_nested_collision(
    tmp_path: Path,
    backend: str,
    first_name: str,
    second_name: str,
) -> None:
  """A name colliding with '<name>/<version>' raises InputValidationError."""
  base_url = (
      f"memory://adk-fsspec-{uuid.uuid4().hex}"
      if backend == "memory"
      else tmp_path.as_uri()
  )
  service = FsspecArtifactService(base_url)
  payload = types.Part.from_bytes(data=b"data", mime_type="application/pdf")

  v0 = await service.save_artifact(
      **SCOPE, filename=first_name, artifact=payload
  )
  assert v0 == 0

  with pytest.raises(InputValidationError, match="conflicts"):
    await service.save_artifact(**SCOPE, filename=second_name, artifact=payload)

  assert await service.list_versions(**SCOPE, filename=first_name) == [0]
  assert await service.list_versions(**SCOPE, filename=second_name) == []
  loaded = await service.load_artifact(**SCOPE, filename=first_name, version=0)
  assert loaded is not None and loaded.inline_data is not None
  assert loaded.inline_data.data == b"data"
  assert (
      await service.load_artifact(**SCOPE, filename=second_name, version=0)
      is None
  )


@pytest.mark.parametrize("backend", ["memory", "file"])
async def test_hierarchical_backend_rejects_later_version_collision(
    tmp_path: Path, backend: str
) -> None:
  """Saving 'report' again fails cleanly when 'report/1' exists."""
  base_url = (
      f"memory://adk-fsspec-{uuid.uuid4().hex}"
      if backend == "memory"
      else tmp_path.as_uri()
  )
  service = FsspecArtifactService(base_url)
  payload = types.Part.from_bytes(
      data=b"data", mime_type="application/octet-stream"
  )

  assert (
      await service.save_artifact(**SCOPE, filename="report", artifact=payload)
      == 0
  )
  assert (
      await service.save_artifact(
          **SCOPE, filename="report/1", artifact=payload
      )
      == 0
  )

  with pytest.raises(InputValidationError, match="conflicts"):
    await service.save_artifact(**SCOPE, filename="report", artifact=payload)

  assert await service.list_versions(**SCOPE, filename="report") == [0]


async def test_gcs_backend_allows_numeric_nested_artifact(
    store: FakeFsspecObjectStore, svc: FsspecArtifactService
) -> None:
  """Flat object stores like gs:// allow both 'report' and 'report/0'."""
  del store
  payload = types.Part.from_bytes(data=b"data", mime_type="application/pdf")
  assert (
      await svc.save_artifact(**SCOPE, filename="report/0", artifact=payload)
      == 0
  )
  assert (
      await svc.save_artifact(**SCOPE, filename="report", artifact=payload) == 0
  )
  assert await svc.list_versions(**SCOPE, filename="report") == [0]
  assert await svc.list_versions(**SCOPE, filename="report/0") == [0]


async def test_gcs_backend_retries_conflict_below_version_object(
    svc: FsspecArtifactService,
) -> None:
  """On gs://, a conflict under the 'report/0' object advances the version."""
  payload = types.Part.from_bytes(data=b"data", mime_type="application/pdf")
  await svc.save_artifact(**SCOPE, filename="report", artifact=payload)
  real_create = svc._backend_adapter.create_object
  keys: list[str] = []

  def conflict_once(key: str, data: bytes, **kwargs: Any) -> None:
    keys.append(key)
    if len(keys) == 1:
      raise FileExistsError(key)
    real_create(key, data, **kwargs)

  with mock.patch.object(
      svc._backend_adapter, "create_object", side_effect=conflict_once
  ):
    version = await svc.save_artifact(
        **SCOPE, filename="report/0/sub", artifact=payload
    )

  assert version == 1
  assert await svc.list_versions(**SCOPE, filename="report/0/sub") == [1]


async def test_gcs_backend_skips_directory_handling(
    store: FakeFsspecObjectStore, svc: FsspecArtifactService
) -> None:
  """On gs://, a missing-object error is not retried and delete skips rmdir."""
  payload = types.Part.from_bytes(data=b"data", mime_type="application/pdf")
  with mock.patch.object(
      svc._backend_adapter,
      "create_object",
      side_effect=FileNotFoundError("b"),
  ) as create:
    with pytest.raises(FileNotFoundError):
      await svc.save_artifact(**SCOPE, filename="report/x", artifact=payload)
  assert create.call_count == 1

  await svc.save_artifact(**SCOPE, filename="report/x", artifact=payload)
  with mock.patch.object(store, "rmdir") as rmdir:
    await svc.delete_artifact(**SCOPE, filename="report/x")
  rmdir.assert_not_called()


async def test_memory_backend_rejects_metadata_and_honors_tombstone() -> None:
  """Real memory:// rejects metadata inputs and honors rewind tombstones."""
  root = f"adk-fsspec-{uuid.uuid4().hex}"
  service = FsspecArtifactService(f"memory://{root}")
  external_ref = types.Part(
      file_data=types.FileData(file_uri="gs://other/doc.pdf")
  )
  artifact_ref = types.Part(
      file_data=types.FileData(
          file_uri=(
              "artifact://apps/app/users/u/sessions/s/artifacts/"
              "notes.txt/versions/0"
          )
      )
  )

  for unsupported_name, unsupported_part, metadata in (
      ("notes.txt", types.Part(text="hello"), None),
      ("notes", types.Part(text=""), None),
      ("external.pdf", external_ref, None),
      ("ref.txt", artifact_ref, None),
      (
          "notes.txt",
          types.Part.from_bytes(data=b"before", mime_type="text/plain"),
          {"env": "memory"},
      ),
  ):
    with pytest.raises(
        InputValidationError, match="persists custom object metadata"
    ):
      await service.save_artifact(
          **SCOPE,
          filename=unsupported_name,
          artifact=unsupported_part,
          custom_metadata=metadata,
      )
  assert await service.list_artifact_keys(**SCOPE) == []

  await service.save_artifact(
      **SCOPE,
      filename="notes.txt",
      artifact=types.Part(
          inline_data=types.Blob(
              data=b"before",
              mime_type="text/plain",
              display_name="notes.txt",
          )
      ),
      custom_metadata={},
  )
  tombstone_version = await service.save_artifact(
      **SCOPE,
      filename="notes.txt",
      artifact=artifact_util._new_rewind_tombstone(),
  )
  latest = await service.load_artifact(**SCOPE, filename="notes.txt")
  prior = await service.load_artifact(**SCOPE, filename="notes.txt", version=0)
  version_meta = await service.get_artifact_version(
      **SCOPE, filename="notes.txt", version=0
  )

  assert tombstone_version == 1
  assert latest is None
  assert prior == types.Part.from_bytes(data=b"before", mime_type="text/plain")
  assert version_meta is not None
  assert version_meta.custom_metadata == {}


async def test_local_backend_rejects_metadata_and_honors_tombstone(
    tmp_path: Path,
) -> None:
  """Real file:// rejects metadata inputs and honors rewind tombstones."""
  service = FsspecArtifactService(tmp_path.as_uri())

  for unsupported_name, unsupported_part, metadata in (
      ("notes.txt", types.Part(text="hello"), None),
      ("notes", types.Part(text=""), None),
      (
          "external.pdf",
          types.Part(file_data=types.FileData(file_uri="gs://other/doc.pdf")),
          None,
      ),
      (
          "notes.txt",
          types.Part.from_bytes(data=b"before", mime_type="text/plain"),
          {"env": "local"},
      ),
  ):
    with pytest.raises(
        InputValidationError, match="persists custom object metadata"
    ):
      await service.save_artifact(
          **SCOPE,
          filename=unsupported_name,
          artifact=unsupported_part,
          custom_metadata=metadata,
      )
  assert await service.list_artifact_keys(**SCOPE) == []

  await service.save_artifact(
      **SCOPE,
      filename="notes.txt",
      artifact=types.Part(
          inline_data=types.Blob(
              data=b"before",
              mime_type="text/plain",
              display_name="notes.txt",
          )
      ),
      custom_metadata={},
  )
  tombstone_version = await service.save_artifact(
      **SCOPE,
      filename="notes.txt",
      artifact=artifact_util._new_rewind_tombstone(),
  )
  latest = await service.load_artifact(**SCOPE, filename="notes.txt")
  prior = await service.load_artifact(**SCOPE, filename="notes.txt", version=0)

  assert tombstone_version == 1
  assert latest is None
  assert prior == types.Part.from_bytes(data=b"before", mime_type="text/plain")


async def test_non_gcs_empty_object_with_stored_content_type_is_preserved() -> (
    None
):
  """Empty non-GCS object carrying an explicit non-tombstone MIME loads back."""
  posix = _FakePosixStore()
  posix.put("/data/app/u/s/empty.txt/0", b"", ContentType="text/plain")
  service = FsspecArtifactService("sftp:///data", fs=posix)

  loaded = await service.load_artifact(**SCOPE, filename="empty.txt")

  assert loaded == types.Part.from_bytes(data=b"", mime_type="text/plain")


async def test_local_backend_reserves_concurrent_versions_atomically(
    tmp_path: Path,
) -> None:
  """Overlapping file:// saves use O_EXCL open('xb') without overwriting."""
  service = FsspecArtifactService(tmp_path.as_uri())
  original_find = service._fs.find
  first_reads = threading.Barrier(2)
  calls_lock = threading.Lock()
  synchronized_calls = 0

  def synchronize_initial_finds(
      path: str, detail: bool = False, **kwargs: Any
  ) -> Any:
    nonlocal synchronized_calls
    found = original_find(path, detail=detail, **kwargs)
    with calls_lock:
      synchronized_calls += 1
      should_wait = synchronized_calls <= 2
    if should_wait:
      first_reads.wait(timeout=5)
    return found

  with mock.patch.object(
      service._fs, "find", side_effect=synchronize_initial_finds
  ):
    saved_versions = await asyncio.gather(
        service.save_artifact(
            **SCOPE,
            filename="report.txt",
            artifact=types.Part.from_bytes(
                data=b"first", mime_type="text/plain"
            ),
        ),
        service.save_artifact(
            **SCOPE,
            filename="report.txt",
            artifact=types.Part.from_bytes(
                data=b"second", mime_type="text/plain"
            ),
        ),
    )

  loaded_parts = [
      await service.load_artifact(**SCOPE, filename="report.txt", version=v)
      for v in saved_versions
  ]
  loaded_bytes = {
      part.inline_data.data
      for part in loaded_parts
      if part is not None and part.inline_data is not None
  }
  assert sorted(saved_versions) == [0, 1]
  assert loaded_bytes == {b"first", b"second"}


# ---------------------------------------------------------------------------
# get_authenticated_url and get_signed_url
# ---------------------------------------------------------------------------

_NOW = 1_800_000_000.0
_SIGNED = "https://signed.example/url"


@contextlib.contextmanager
def _fixed_time(now: float) -> Iterator[None]:
  platform_time.set_time_provider(lambda: now)
  try:
    yield
  finally:
    platform_time.reset_time_provider()


def _url_artifacts() -> dict[str, types.Part]:
  return {
      "notes.txt": types.Part(text="hello"),
      "my file#1 [x]?.txt": types.Part(text="special"),
      "user:shared doc.txt": types.Part(text="shared"),
      "docs/versions/v2.md": types.Part(text="nested"),
      "ref.txt": types.Part(
          file_data=types.FileData(
              file_uri=(
                  "artifact://apps/app/users/u/sessions/s/artifacts/"
                  "notes.txt/versions/0"
              )
          )
      ),
      "external.pdf": types.Part(
          file_data=types.FileData(
              file_uri="gs://other/x.pdf", mime_type="application/pdf"
          )
      ),
  }


async def test_authenticated_url_matches_gcs_artifact_service(
    store: FakeFsspecObjectStore,
) -> None:
  """gs:// URLs match GcsArtifactService for every version and reference."""
  gcs = mock_gcs_artifact_service()
  artifacts = _url_artifacts()
  for filename, part in artifacts.items():
    for _ in range(2):
      await gcs.save_artifact(**SCOPE, filename=filename, artifact=part)
  for name, blob in gcs.bucket.blobs.items():
    info: dict[str, Any] = {}
    if blob.metadata:
      info["metadata"] = dict(blob.metadata)
    store.put(f"test_bucket/{name}", blob.content or b"", **info)
  service = FsspecArtifactService("gs://test_bucket", fs=store)

  for filename in [*artifacts, "missing.txt"]:
    for version in (None, 0, 1, 2, -1):
      url = await service.get_authenticated_url(
          **SCOPE, filename=filename, version=version
      )
      assert url == await gcs.get_authenticated_url(
          **SCOPE, filename=filename, version=version
      ), (filename, version)
  assert await service.get_authenticated_url(
      **SCOPE, filename="my file#1 [x]?.txt"
  ) == (
      "https://storage.cloud.google.com/test_bucket/app/u/s/"
      "my%20file%231%20%5Bx%5D%3F.txt/1"
  )


@pytest.mark.parametrize(
    "store",
    [FakeS3ObjectStore, FakeAzureObjectStore, _FakePosixStore],
    indirect=True,
)
async def test_authenticated_url_is_gcs_only(
    svc: FsspecArtifactService, store: FakeFsspecObjectStore
) -> None:
  """Other backends raise even for a missing artifact, without any reads."""
  store.find = mock.Mock(side_effect=AssertionError("listed"))
  scheme = _backends._fs_protocols(store)[0]

  with pytest.raises(
      NotImplementedError, match=f"only supported on gs://, not {scheme}://"
  ):
    await svc.get_authenticated_url(**SCOPE, filename="notes.txt")


async def test_signed_url_on_gcs_passes_options_to_gcsfs(
    store: FakeFsspecObjectStore, svc: FsspecArtifactService
) -> None:
  """gs:// forwards method, signing_version and extra options to sign()."""
  for text in ("first", "second"):
    await svc.save_artifact(
        **SCOPE, filename="notes.txt", artifact=types.Part(text=text)
    )
  store.sign = mock.Mock(return_value=_SIGNED)

  latest = await svc.get_signed_url(**SCOPE, filename="notes.txt")
  first = await svc.get_signed_url(
      **SCOPE,
      filename="notes.txt",
      version=0,
      expiration=timedelta(minutes=5),
      method="PUT",
      signing_version="v4",
      content_type="text/plain",
  )

  assert latest == first == _SIGNED
  assert store.sign.call_args_list == [
      mock.call("b/app/u/s/notes.txt/1", expiration=3600, method="GET"),
      mock.call(
          "b/app/u/s/notes.txt/0",
          expiration=300,
          method="PUT",
          version="v4",
          content_type="text/plain",
      ),
  ]


@pytest.mark.parametrize(
    ("expiration", "signing_version", "expected_seconds"),
    [
        (None, None, 3600),
        (timedelta(seconds=90), None, 90),
        (datetime.fromtimestamp(_NOW + 120, tz=timezone.utc), None, 120),
        (datetime(2027, 1, 15, 8, 2, 30), None, 150),  # Naive, read as UTC.
        (int(_NOW) + 600, None, 600),
        (int(_NOW) + 700, "v2", 700),
        (800, "v4", 800),
    ],
)
async def test_signed_url_reads_expiration_like_generate_signed_url(
    store: FakeFsspecObjectStore,
    svc: FsspecArtifactService,
    expiration: Any,
    signing_version: str | None,
    expected_seconds: int,
) -> None:
  """An int is a timestamp, or a duration with v4. Naive datetimes are UTC."""
  await svc.save_artifact(
      **SCOPE, filename="notes.txt", artifact=types.Part(text="x")
  )
  store.sign = mock.Mock(return_value=_SIGNED)

  with _fixed_time(_NOW):
    await svc.get_signed_url(
        **SCOPE,
        filename="notes.txt",
        expiration=expiration,
        signing_version=signing_version,
    )

  assert store.sign.call_args.kwargs["expiration"] == expected_seconds


@pytest.mark.parametrize("expiration", ["60", 1.5])
async def test_signed_url_rejects_other_expiration_types(
    svc: FsspecArtifactService, expiration: Any
) -> None:
  """Unsupported expiration types raise TypeError."""
  with pytest.raises(TypeError, match="datetime, timedelta or int"):
    await svc.get_signed_url(
        **SCOPE, filename="notes.txt", expiration=expiration
    )


@pytest.mark.parametrize(
    "expiration",
    [
        3600,
        datetime.fromtimestamp(_NOW - 60, tz=timezone.utc),
        datetime(2027, 1, 15, 7, 59, 0),  # Naive, read as UTC.
        timedelta(0),
    ],
)
async def test_signed_url_rejects_non_positive_expiration(
    store: FakeFsspecObjectStore,
    svc: FsspecArtifactService,
    expiration: Any,
) -> None:
  """Expirations not in the future raise ValueError before calling sign()."""
  store.sign = mock.Mock(return_value=_SIGNED)

  with _fixed_time(_NOW):
    with pytest.raises(ValueError, match="not in the future"):
      await svc.get_signed_url(
          **SCOPE, filename="notes.txt", expiration=expiration
      )

  store.sign.assert_not_called()


@pytest.mark.parametrize(
    "store", [FakeS3ObjectStore, FakeAzureObjectStore], indirect=True
)
async def test_signed_url_on_s3_and_azure_signs_read_urls(
    store: FakeFsspecObjectStore, svc: FsspecArtifactService
) -> None:
  """S3 and Azure sign GET URLs and forward extra options to sign()."""
  await svc.save_artifact(
      **SCOPE,
      filename="photo.png",
      artifact=types.Part(
          inline_data=types.Blob(data=b"\x89PNG", mime_type="image/png")
      ),
  )
  store.sign = mock.Mock(return_value=_SIGNED)

  url = await svc.get_signed_url(
      **SCOPE,
      filename="photo.png",
      expiration=timedelta(minutes=10),
      method="get",
      content_disposition="attachment",
  )

  assert url == _SIGNED
  store.sign.assert_called_once_with(
      "b/app/u/s/photo.png/0", expiration=600, content_disposition="attachment"
  )


@pytest.mark.parametrize(
    "store", [FakeS3ObjectStore, FakeAzureObjectStore], indirect=True
)
@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"method": "PUT"}, "only allow method 'GET', not 'PUT'"),
        ({"signing_version": "v4"}, "do not take a signing_version"),
    ],
)
async def test_signed_url_on_s3_and_azure_rejects_gcs_only_options(
    store: FakeFsspecObjectStore,
    svc: FsspecArtifactService,
    options: dict[str, str],
    match: str,
) -> None:
  """S3 and Azure reject non-GET methods and signing_version before sign()."""
  store.sign = mock.Mock(return_value=_SIGNED)

  with pytest.raises(ValueError, match=match):
    await svc.get_signed_url(**SCOPE, filename="notes.txt", **options)

  store.sign.assert_not_called()


async def test_signed_url_is_not_supported_without_signing() -> None:
  """Backends other than GCS, S3 and Azure raise before any reads."""
  service = FsspecArtifactService("memory://url-root")

  with pytest.raises(
      NotImplementedError, match="gs://, s3:// and abfs://, not memory://"
  ):
    await service.get_signed_url(**SCOPE, filename="notes.txt")
  with pytest.raises(NotImplementedError, match="not memory://"):
    await service.get_authenticated_url(**SCOPE, filename="notes.txt")


async def test_url_helpers_follow_references(
    store: FakeFsspecObjectStore, svc: FsspecArtifactService
) -> None:
  """URL helpers resolve artifact references to their target object."""
  for filename, part in _url_artifacts().items():
    await svc.save_artifact(**SCOPE, filename=filename, artifact=part)
  store.sign = mock.Mock(return_value=_SIGNED)

  signed = await svc.get_signed_url(**SCOPE, filename="ref.txt")
  authenticated = await svc.get_authenticated_url(**SCOPE, filename="ref.txt")

  assert signed == _SIGNED
  store.sign.assert_called_once_with(
      "b/app/u/s/notes.txt/0", expiration=3600, method="GET"
  )
  assert (
      authenticated == "https://storage.cloud.google.com/b/app/u/s/notes.txt/0"
  )


@pytest.mark.parametrize(
    ("filename", "version"),
    [
        ("external.pdf", None),
        ("missing.txt", None),
        ("notes.txt", 1),
        ("notes.txt", -1),
    ],
)
async def test_url_helpers_return_none_for_missing_or_external_artifacts(
    store: FakeFsspecObjectStore,
    svc: FsspecArtifactService,
    filename: str,
    version: int | None,
) -> None:
  """Missing, out-of-range, or external artifacts return None."""
  for artifact_name, part in _url_artifacts().items():
    await svc.save_artifact(**SCOPE, filename=artifact_name, artifact=part)
  store.sign = mock.Mock(return_value=_SIGNED)

  signed = await svc.get_signed_url(**SCOPE, filename=filename, version=version)
  authenticated = await svc.get_authenticated_url(
      **SCOPE, filename=filename, version=version
  )

  assert signed is None
  assert authenticated is None
  store.sign.assert_not_called()


@pytest.mark.parametrize(
    "store_cls",
    [FakeFsspecObjectStore, FakeS3ObjectStore, FakeAzureObjectStore],
    ids=["gcs", "s3", "azure"],
)
async def test_url_helpers_return_none_for_rewind_tombstone(
    store_cls: type[FakeFsspecObjectStore],
) -> None:
  """URL helpers return None for rewind tombstones on GCS, S3, and Azure."""
  store = store_cls()
  svc = FsspecArtifactService(f"{store.protocol[0]}://b", fs=store)

  v0 = await svc.save_artifact(
      **SCOPE,
      filename="report.txt",
      artifact=types.Part.from_bytes(data=b"hello", mime_type="text/plain"),
  )
  v1 = await svc.save_artifact(
      **SCOPE,
      filename="report.txt",
      artifact=artifact_util._new_rewind_tombstone(),
  )
  ref = types.Part(
      file_data=types.FileData(
          file_uri=artifact_util.get_artifact_uri(
              **SCOPE, filename="report.txt", version=v1
          ),
          mime_type="application/octet-stream",
      )
  )
  await svc.save_artifact(**SCOPE, filename="ref.txt", artifact=ref)
  store.sign = mock.Mock(return_value=_SIGNED)

  for filename, version in [
      ("report.txt", None),
      ("report.txt", v1),
      ("ref.txt", None),
  ]:
    assert (
        await svc.get_signed_url(**SCOPE, filename=filename, version=version)
        is None
    )
    if store_cls is FakeFsspecObjectStore:
      assert (
          await svc.get_authenticated_url(
              **SCOPE, filename=filename, version=version
          )
          is None
      )
  store.sign.assert_not_called()

  # Earlier non-tombstone versions remain addressable.
  assert (
      await svc.get_signed_url(**SCOPE, filename="report.txt", version=v0)
      == _SIGNED
  )
  if store_cls is FakeFsspecObjectStore:
    assert (
        await svc.get_authenticated_url(
            **SCOPE, filename="report.txt", version=v0
        )
        == "https://storage.cloud.google.com/b/app/u/s/report.txt/0"
    )


async def test_url_helpers_keep_empty_non_tombstone_artifacts(
    store: FakeFsspecObjectStore,
    svc: FsspecArtifactService,
) -> None:
  """Empty artifacts that are not rewind tombstones still produce URLs."""
  store.sign = mock.Mock(return_value=_SIGNED)
  parts = {
      "empty_text.txt": types.Part(text=""),
      "empty_plain.txt": types.Part.from_bytes(
          data=b"", mime_type="text/plain"
      ),
      "named_empty.bin": types.Part(
          inline_data=types.Blob(
              data=b"",
              mime_type="application/octet-stream",
              display_name="named_empty.bin",
          )
      ),
  }
  for filename, part in parts.items():
    await svc.save_artifact(**SCOPE, filename=filename, artifact=part)
    assert (
        await svc.get_authenticated_url(**SCOPE, filename=filename) is not None
    )
    assert await svc.get_signed_url(**SCOPE, filename=filename) == _SIGNED


async def test_url_helpers_raise_on_cyclic_references(
    svc: FsspecArtifactService,
) -> None:
  """Cyclic artifact references raise InputValidationError."""
  loop = types.Part(
      file_data=types.FileData(
          file_uri=(
              "artifact://apps/app/users/u/sessions/s/artifacts/"
              "loop.txt/versions/0"
          )
      )
  )
  await svc.save_artifact(**SCOPE, filename="loop.txt", artifact=loop)

  with pytest.raises(InputValidationError, match="maximum recursion depth"):
    await svc.get_authenticated_url(**SCOPE, filename="loop.txt")
  with pytest.raises(InputValidationError, match="maximum recursion depth"):
    await svc.get_signed_url(**SCOPE, filename="loop.txt")


# ---------------------------------------------------------------------------
# Bidirectional compatibility with GcsArtifactService
# ---------------------------------------------------------------------------


def _compatibility_artifacts() -> dict[str, types.Part]:
  return {
      "notes.txt": types.Part(text="hello"),
      "photo.png": types.Part(
          inline_data=types.Blob(
              data=b"\x89PNG", mime_type="image/png", display_name="Diagram"
          )
      ),
      "user:shared.txt": types.Part(text="shared"),
      "docs/versions/v2.md": types.Part(text="nested"),
      "external.pdf": types.Part(
          file_data=types.FileData(
              file_uri="gs://other/x.pdf",
              mime_type="application/pdf",
              display_name="External report",
          )
      ),
      "untyped.bin": types.Part(
          file_data=types.FileData(file_uri="gs://other/raw.bin")
      ),
      "ref.txt": types.Part(
          file_data=types.FileData(
              file_uri=(
                  "artifact://apps/app/users/u/sessions/s/artifacts/"
                  "notes.txt/versions/0"
              )
          )
      ),
  }


async def test_reads_and_versions_match_artifacts_written_by_gcs_service(
    store: FakeFsspecObjectStore,
) -> None:
  """Objects saved by GcsArtifactService load identically through fsspec."""
  gcs = mock_gcs_artifact_service()
  artifacts = _compatibility_artifacts()
  for filename, part in artifacts.items():
    for index in range(2):
      await gcs.save_artifact(
          **SCOPE,
          filename=filename,
          artifact=part,
          custom_metadata={"step": str(index)},
      )
  await gcs.save_artifact(
      **SCOPE, filename="rewound.txt", artifact=types.Part(text="before")
  )
  await gcs.save_artifact(
      **SCOPE,
      filename="rewound.txt",
      artifact=artifact_util._new_rewind_tombstone(),
  )
  for name, blob in gcs.bucket.blobs.items():
    info: dict[str, Any] = {}
    if blob.content_type is not None:
      info["contentType"] = blob.content_type
    if blob.metadata:
      info["metadata"] = dict(blob.metadata)
    store.put(f"test_bucket/{name}", blob.content or b"", **info)
  service = FsspecArtifactService("gs://test_bucket", fs=store)

  assert await service.list_artifact_keys(
      **SCOPE
  ) == await gcs.list_artifact_keys(**SCOPE)
  for filename in [*artifacts, "rewound.txt"]:
    assert await service.list_versions(
        **SCOPE, filename=filename
    ) == await gcs.list_versions(**SCOPE, filename=filename)
    assert await service.list_artifact_versions(
        **SCOPE, filename=filename
    ) == await gcs.list_artifact_versions(**SCOPE, filename=filename)
    for version in (None, 0):
      assert await service.load_artifact(
          **SCOPE, filename=filename, version=version
      ) == await gcs.load_artifact(**SCOPE, filename=filename, version=version)
      assert await service.get_artifact_version(
          **SCOPE, filename=filename, version=version
      ) == await gcs.get_artifact_version(
          **SCOPE, filename=filename, version=version
      )


async def test_gcs_service_reads_and_versions_match_artifacts_written_by_fsspec(
    store: FakeFsspecObjectStore,
) -> None:
  """Objects saved by FsspecArtifactService load identically through GCS."""
  service = FsspecArtifactService("gs://test_bucket", fs=store)
  artifacts = _compatibility_artifacts()
  for filename, part in artifacts.items():
    for index in range(2):
      await service.save_artifact(
          **SCOPE,
          filename=filename,
          artifact=part,
          custom_metadata={"step": str(index)},
      )
  gcs = mock_gcs_artifact_service()
  for key, (data, info) in store.objects.items():
    _, _, blob_name = key.partition("/")
    blob = gcs.bucket.blob(blob_name)
    blob.time_created = FIXED_DATETIME
    if info.get("metadata"):
      blob.metadata = dict(info["metadata"])
    blob.upload_from_string(data, content_type=info.get("contentType"))

  assert await gcs.list_artifact_keys(
      **SCOPE
  ) == await service.list_artifact_keys(**SCOPE)
  for filename in artifacts:
    assert await gcs.list_versions(
        **SCOPE, filename=filename
    ) == await service.list_versions(**SCOPE, filename=filename)
    assert await gcs.list_artifact_versions(
        **SCOPE, filename=filename
    ) == await service.list_artifact_versions(**SCOPE, filename=filename)
    for version in (None, 0):
      assert await gcs.load_artifact(
          **SCOPE, filename=filename, version=version
      ) == await service.load_artifact(
          **SCOPE, filename=filename, version=version
      )
      assert await gcs.get_artifact_version(
          **SCOPE, filename=filename, version=version
      ) == await service.get_artifact_version(
          **SCOPE, filename=filename, version=version
      )


@pytest.mark.parametrize("backend", ["memory", "file"])
@pytest.mark.parametrize("nested_name", ["report/0", "report/0/sub"])
async def test_delete_nested_artifact_cleans_empty_dirs(
    tmp_path: Path, backend: str, nested_name: str
) -> None:
  """Deleting an artifact under ``report/0`` leaves ``report`` saveable."""
  base_url = (
      f"memory://adk-fsspec-{uuid.uuid4().hex}"
      if backend == "memory"
      else tmp_path.as_uri()
  )
  service = FsspecArtifactService(base_url)
  await service.save_artifact(
      **SCOPE,
      filename=nested_name,
      artifact=types.Part.from_bytes(data=b"nested", mime_type="text/plain"),
  )
  await service.delete_artifact(**SCOPE, filename=nested_name)

  version = await service.save_artifact(
      **SCOPE,
      filename="report",
      artifact=types.Part.from_bytes(data=b"parent", mime_type="text/plain"),
  )
  assert version == 0
  loaded = await service.load_artifact(**SCOPE, filename="report")
  assert loaded is not None
  assert loaded.inline_data is not None
  assert loaded.inline_data.data == b"parent"


async def test_save_retries_when_concurrent_delete_prunes_artifact_dir(
    tmp_path: Path,
) -> None:
  """A save retries when a concurrent delete prunes its artifact directory."""
  service = FsspecArtifactService(f"file://{tmp_path / 'artifacts'}")
  fs = service._fs
  real_open = fs.open
  pruned: list[str] = []

  def open_after_prune(path: str, mode: str = "rb", **kwargs: Any) -> Any:
    if mode == "xb" and not pruned:
      parent = path.rsplit("/", 1)[0]
      fs.rmdir(parent)
      pruned.append(parent)
    return real_open(path, mode, **kwargs)

  with mock.patch.object(fs, "open", side_effect=open_after_prune):
    version = await service.save_artifact(
        **SCOPE,
        filename="report/x",
        artifact=types.Part.from_bytes(data=b"data", mime_type="text/plain"),
    )

  assert pruned
  assert version == 0
  loaded = await service.load_artifact(**SCOPE, filename="report/x")
  assert loaded is not None
  assert loaded.inline_data is not None
  assert loaded.inline_data.data == b"data"


async def test_save_rejects_file_ancestor_reported_as_not_found(
    tmp_path: Path,
) -> None:
  """A FileNotFoundError from a file ancestor, as on Windows, is rejected."""
  service = FsspecArtifactService(f"file://{tmp_path / 'artifacts'}")
  payload = types.Part.from_bytes(data=b"data", mime_type="text/plain")
  await service.save_artifact(**SCOPE, filename="report", artifact=payload)

  with mock.patch.object(
      service._backend_adapter,
      "create_object",
      side_effect=FileNotFoundError("path not found"),
  ) as create:
    with pytest.raises(InputValidationError, match="conflicts"):
      await service.save_artifact(
          **SCOPE, filename="report/0/sub", artifact=payload
      )
  assert create.call_count == 1


async def test_save_rejects_directory_collision_reported_as_permission_error(
    tmp_path: Path,
) -> None:
  """A PermissionError on a directory key, as on Windows, is rejected."""
  service = FsspecArtifactService(f"file://{tmp_path / 'artifacts'}")
  payload = types.Part.from_bytes(data=b"data", mime_type="text/plain")
  await service.save_artifact(**SCOPE, filename="report/0", artifact=payload)

  with mock.patch.object(
      service._backend_adapter,
      "create_object",
      side_effect=PermissionError("access denied"),
  ) as create:
    with pytest.raises(InputValidationError, match="conflicts"):
      await service.save_artifact(**SCOPE, filename="report", artifact=payload)
    with pytest.raises(PermissionError):
      await service.save_artifact(**SCOPE, filename="other", artifact=payload)
  assert create.call_count == 2


class _WindowsBackslashLocalFileSystem(LocalFileSystem):
  """LocalFileSystem that normalizes backslashes like Windows does."""

  # fsspec's own spelling of its instance-caching switch.
  cachable = False  # codespell:ignore cachable

  @classmethod
  def _strip_protocol(cls, path: Any) -> str:
    return str(super()._strip_protocol(path)).replace("\\", "/")


async def test_windows_backslash_collision_and_delete_cleanup(
    tmp_path: Path,
) -> None:
  """Windows-normalized backslashes detect collisions and prune empty dirs."""
  root = tmp_path / "artifacts"
  service = FsspecArtifactService(
      root.as_uri(), fs=_WindowsBackslashLocalFileSystem()
  )
  payload = types.Part.from_bytes(data=b"data", mime_type="text/plain")
  scope_dir = root / "app" / "u" / "s"

  assert (
      await service.save_artifact(**SCOPE, filename="report", artifact=payload)
      == 0
  )
  with pytest.raises(InputValidationError, match="conflicts"):
    await service.save_artifact(
        **SCOPE, filename=r"report\0\sub", artifact=payload
    )

  await service.delete_artifact(**SCOPE, filename="report")
  assert (
      await service.save_artifact(
          **SCOPE, filename=r"report\0", artifact=payload
      )
      == 0
  )
  await service.delete_artifact(**SCOPE, filename=r"report\0")
  assert not (scope_dir / "report").exists()
  assert scope_dir.is_dir()

  assert (
      await service.save_artifact(
          **SCOPE, filename=r"report\0\sub", artifact=payload
      )
      == 0
  )
  await service.delete_artifact(**SCOPE, filename=r"report\0\sub")
  assert not (scope_dir / "report").exists()
  assert (
      await service.save_artifact(**SCOPE, filename="report", artifact=payload)
      == 0
  )


@pytest.mark.skipif(os.sep != "/", reason="POSIX literal backslash")
async def test_posix_literal_backslash_filenames_stay_intact(
    tmp_path: Path,
) -> None:
  """On POSIX, literal backslashes in filenames are not split as separators."""
  root = tmp_path / "artifacts"
  service = FsspecArtifactService(root.as_uri())
  payload = types.Part.from_bytes(data=b"data", mime_type="text/plain")
  scope_dir = root / "app" / "u" / "s"

  assert (
      await service.save_artifact(**SCOPE, filename="report", artifact=payload)
      == 0
  )
  assert (
      await service.save_artifact(
          **SCOPE, filename=r"report\0", artifact=payload
      )
      == 0
  )
  with pytest.raises(InputValidationError, match="conflicts"):
    await service.save_artifact(
        **SCOPE, filename=r"report\0/0/sub", artifact=payload
    )

  assert (
      await service.save_artifact(
          **SCOPE, filename=r"report\0/sub", artifact=payload
      )
      == 0
  )
  await service.delete_artifact(**SCOPE, filename=r"report\0")
  assert await service.list_versions(**SCOPE, filename=r"report\0/sub") == [0]

  await service.delete_artifact(**SCOPE, filename=r"report\0/sub")
  assert not (scope_dir / r"report\0").exists()
  assert (scope_dir / "report" / "0").is_file()
  assert scope_dir.is_dir()
