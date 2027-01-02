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

"""Backend registry behind the shared artifact service contract tests.

Every test that takes the ``artifact_service`` fixture states a behavior all
``BaseArtifactService`` implementations owe their callers. A backend is only
held to those behaviors once it is registered here, so one left out of this
list can drift from the contract with no test disagreeing.

A backend that fails a contract test has to record it in ``divergences`` with
a written reason. The test is then marked ``xfail(strict=True)``, so the entry
becomes a defect anyone can pick up, and whoever fixes the backend has to
delete the entry in the same change.

``ForwardingArtifactService`` is deliberately not registered: it delegates to
``ToolContext`` and is not a storage backend.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from collections.abc import Callable
from collections.abc import Mapping
import contextlib
import dataclasses
import pathlib

from fsspec.implementations.memory import MemoryFileSystem
from google.adk.artifacts.base_artifact_service import BaseArtifactService
from google.adk.artifacts.file_artifact_service import FileArtifactService
from google.adk.artifacts.in_memory_artifact_service import InMemoryArtifactService
from google.adk.cli.utils.local_storage import PerAgentFileArtifactService
import pytest

from ._fakes import mock_fsspec_artifact_service
from ._fakes import mock_fsspec_azure_artifact_service
from ._fakes import mock_fsspec_memory_artifact_service
from ._fakes import mock_fsspec_s3_artifact_service
from ._fakes import mock_gcs_artifact_service

_MakeService = Callable[
    [pathlib.Path], contextlib.AbstractAsyncContextManager[BaseArtifactService]
]


@dataclasses.dataclass(frozen=True)
class _Backend:
  """An artifact service implementation held to the shared contract."""

  name: str
  make: _MakeService
  divergences: Mapping[str, str] = dataclasses.field(default_factory=dict)
  """Contract test name -> the written reason this backend fails it today."""


@contextlib.asynccontextmanager
async def _make_in_memory(
    tmp_path: pathlib.Path,
) -> AsyncIterator[BaseArtifactService]:
  del tmp_path
  yield InMemoryArtifactService()


@contextlib.asynccontextmanager
async def _make_file(
    tmp_path: pathlib.Path,
) -> AsyncIterator[BaseArtifactService]:
  yield FileArtifactService(root_dir=tmp_path / "artifacts")


@contextlib.asynccontextmanager
async def _make_gcs(
    tmp_path: pathlib.Path,
) -> AsyncIterator[BaseArtifactService]:
  del tmp_path
  yield mock_gcs_artifact_service()


@contextlib.asynccontextmanager
async def _make_fsspec(
    tmp_path: pathlib.Path,
) -> AsyncIterator[BaseArtifactService]:
  del tmp_path
  yield mock_fsspec_artifact_service()


@contextlib.asynccontextmanager
async def _make_fsspec_s3(
    tmp_path: pathlib.Path,
) -> AsyncIterator[BaseArtifactService]:
  del tmp_path
  yield mock_fsspec_s3_artifact_service()


@contextlib.asynccontextmanager
async def _make_fsspec_azure(
    tmp_path: pathlib.Path,
) -> AsyncIterator[BaseArtifactService]:
  del tmp_path
  yield mock_fsspec_azure_artifact_service()


@contextlib.asynccontextmanager
async def _make_fsspec_memory(
    tmp_path: pathlib.Path,
) -> AsyncIterator[BaseArtifactService]:
  del tmp_path
  yield mock_fsspec_memory_artifact_service()


@contextlib.asynccontextmanager
async def _make_per_agent_file(
    tmp_path: pathlib.Path,
) -> AsyncIterator[BaseArtifactService]:
  yield PerAgentFileArtifactService(agents_root=tmp_path / "agents")


_FSSPEC_MEMORY_NO_METADATA = (
    "memory:// has no custom object metadata: FsspecArtifactService rejects"
    " text artifacts, custom_metadata, and file_data URI references on"
    " memory://, and does not persist display names."
)
_IN_MEMORY_FILE_DATA_WITHOUT_URI = (
    "InMemoryArtifactService stores a file_data Part with an empty file_uri"
    " instead of rejecting it."
)
_FSSPEC_REQUIRES_USER_PREFIX = (
    "FsspecArtifactService requires the 'user:' filename prefix for"
    " user-scoped artifacts and rejects a bare filename with session_id=None."
)
_FILE_RESERVED_USER_SESSION = (
    "FileArtifactService and PerAgentFileArtifactService lay session-scoped"
    " artifacts out under their own sessions/<id>/ subtree, distinct from"
    " user-scoped artifacts/, so a session named 'user' cannot collide and is"
    " accepted."
)


CONTRACT_TEST_MODULES = (
    "test_artifact_service_conformance",
    "test_artifact_service",
)

_FSSPEC_USER_SCOPE_DIVERGENCES = {
    "test_user_scoped_artifact_with_session_id_none": (
        _FSSPEC_REQUIRES_USER_PREFIX
    ),
}

BACKENDS = [
    _Backend(
        "in_memory",
        _make_in_memory,
        divergences={
            "test_save_artifact_rejects_file_data_without_uri": (
                _IN_MEMORY_FILE_DATA_WITHOUT_URI
            ),
        },
    ),
    _Backend(
        "file",
        _make_file,
        divergences={
            "test_save_artifact_rejects_reserved_user_as_session_id": (
                _FILE_RESERVED_USER_SESSION
            ),
        },
    ),
    _Backend("gcs", _make_gcs),
    _Backend(
        "fsspec",
        _make_fsspec,
        divergences=_FSSPEC_USER_SCOPE_DIVERGENCES,
    ),
    _Backend(
        "fsspec_s3",
        _make_fsspec_s3,
        divergences=_FSSPEC_USER_SCOPE_DIVERGENCES,
    ),
    _Backend(
        "fsspec_azure",
        _make_fsspec_azure,
        divergences=_FSSPEC_USER_SCOPE_DIVERGENCES,
    ),
    _Backend(
        "fsspec_memory",
        _make_fsspec_memory,
        divergences={
            **_FSSPEC_USER_SCOPE_DIVERGENCES,
            "test_custom_metadata_round_trip": _FSSPEC_MEMORY_NO_METADATA,
            "test_inline_data_display_name_round_trip": (
                _FSSPEC_MEMORY_NO_METADATA
            ),
            "test_text_artifact_round_trip": _FSSPEC_MEMORY_NO_METADATA,
            "test_file_data_uri_round_trip": _FSSPEC_MEMORY_NO_METADATA,
            "test_artifact_reference_allows_same_scope": (
                _FSSPEC_MEMORY_NO_METADATA
            ),
            "test_artifact_reference_rejects_out_of_scope": (
                _FSSPEC_MEMORY_NO_METADATA
            ),
            "test_artifact_reference_rejects_self_reference": (
                _FSSPEC_MEMORY_NO_METADATA
            ),
            "test_artifact_reference_rejects_chain_beyond_depth_limit": (
                _FSSPEC_MEMORY_NO_METADATA
            ),
        },
    ),
    _Backend(
        "per_agent_file",
        _make_per_agent_file,
        divergences={
            "test_save_artifact_rejects_reserved_user_as_session_id": (
                _FILE_RESERVED_USER_SESSION
            ),
        },
    ),
]


@pytest.fixture(params=BACKENDS, ids=lambda backend: backend.name)
async def artifact_service(
    request: pytest.FixtureRequest,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[BaseArtifactService]:
  """Yields each registered backend in turn, xfailing its known divergences."""
  backend: _Backend = request.param
  divergence = backend.divergences.get(request.node.originalname)
  if divergence is not None:
    request.node.add_marker(pytest.mark.xfail(strict=True, reason=divergence))
  monkeypatch.setattr(MemoryFileSystem, "store", {})
  monkeypatch.setattr(MemoryFileSystem, "pseudo_dirs", [""])
  async with backend.make(tmp_path) as service:
    yield service
