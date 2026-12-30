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

"""End-to-end tests for FsspecArtifactService against real GCS buckets.

Each bucket type is set by its own environment variable, as gs://<bucket>:

  ADK_FSSPEC_GCS_URI: a Standard bucket
  ADK_FSSPEC_GCS_HNS_URI: a hierarchical namespace bucket
  ADK_FSSPEC_GCS_RAPID_URI: a Rapid (zonal) bucket

Unset buckets are skipped, or fail when ADK_FSSPEC_GCS_REQUIRED is set (for
example to 1), so a CI run with a missing bucket doesn't pass on skips.
Needs gcsfs and credentials that can read, write and delete objects and read
bucket metadata. Each test writes under gs://<bucket>/adk-e2e-<UTC time>-<id>
and deletes it afterwards. Each test also deletes such prefixes older than
three hours, which killed runs left behind (including HNS folders, which
bucket lifecycle rules never delete).

Run with, for example:
  ADK_FSSPEC_GCS_URI=gs://my-bucket \\
      pytest tests/integration/integrations/fsspec_artifacts
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
import datetime
import importlib.util
import logging
import os
from typing import Any
import uuid

from google.adk.agents.llm_agent import LlmAgent
from google.adk.apps.app import App
from google.adk.artifacts.gcs_artifact_service import GcsArtifactService
from google.adk.features import FeatureName
from google.adk.features._feature_registry import temporary_feature_override
from google.adk.integrations.fsspec import FsspecArtifactService
from google.adk.plugins.save_files_as_artifacts_plugin import SaveFilesAsArtifactsPlugin
from google.adk.runners import Runner
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.tools.load_artifacts_tool import LoadArtifactsTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types
import pytest

from tests.unittests import testing_utils

logger = logging.getLogger("google_adk." + __name__)

_BUCKET_ENV_VARS = {
    "standard": "ADK_FSSPEC_GCS_URI",
    "hns": "ADK_FSSPEC_GCS_HNS_URI",
    "rapid": "ADK_FSSPEC_GCS_RAPID_URI",
}
_REQUIRED_ENV_VAR = "ADK_FSSPEC_GCS_REQUIRED"
_RUN_PREFIX = "adk-e2e-"
_TIME_FORMAT = "%Y%m%dT%H%M%SZ"
# Well past how long a full run takes, so live runs are never swept.
_STALE_AFTER = datetime.timedelta(hours=3)

_APP_NAME = "fsspec_e2e"
_USER_ID = "e2e_user"
_SESSION_ID = "e2e_session"


# The integration conftest runs every test once per LLM backend. These tests
# call no live model, so override its fixture and pin it to a single run.
@pytest.fixture(autouse=True)
def llm_backend():
  yield


_SINGLE_RUN = pytest.mark.parametrize(
    "llm_backend", [None], indirect=True, ids=[""]
)


def _skip_or_fail(reason: str) -> None:
  if os.environ.get(_REQUIRED_ENV_VAR):
    pytest.fail(f"{reason} ({_REQUIRED_ENV_VAR} is set).")
  pytest.skip(reason)


@pytest.fixture(params=list(_BUCKET_ENV_VARS))
def bucket_kind(request: pytest.FixtureRequest) -> str:
  if importlib.util.find_spec("gcsfs") is None:
    _skip_or_fail("gcsfs is not installed")
  env_var = _BUCKET_ENV_VARS[request.param]
  uri = os.environ.get(env_var, "")
  if not uri:
    _skip_or_fail(f"{env_var} is not set")
  bucket = uri.removeprefix("gs://").rstrip("/")
  if not uri.startswith("gs://") or not bucket or "/" in bucket:
    pytest.fail(f"{env_var} must be gs://<bucket>, got {uri!r}.")
  return request.param


def _remove(uri: str) -> None:
  """Best-effort recursive delete of objects and HNS folders under ``uri``."""
  import fsspec  # pylint: disable=g-import-not-at-top

  try:
    fsspec.filesystem("gs").rm(uri, recursive=True)
  except FileNotFoundError:
    pass
  except Exception:  # pylint: disable=broad-exception-caught
    logger.warning("Could not delete %s.", uri, exc_info=True)


def _remove_stale_runs(bucket_uri: str) -> None:
  """Deletes run prefixes older than ``_STALE_AFTER``."""
  import fsspec  # pylint: disable=g-import-not-at-top

  cutoff = datetime.datetime.now(datetime.timezone.utc) - _STALE_AFTER
  for path in fsspec.filesystem("gs").ls(
      bucket_uri, detail=False, refresh=True
  ):
    name = path.rstrip("/").rsplit("/", 1)[-1]
    try:
      created = datetime.datetime.strptime(
          name.removeprefix(_RUN_PREFIX)[:16], _TIME_FORMAT
      ).replace(tzinfo=datetime.timezone.utc)
    except ValueError:
      continue
    if name.startswith(_RUN_PREFIX) and created < cutoff:
      _remove(f"gs://{path.rstrip('/')}")


@pytest.fixture
def run_root(bucket_kind: str) -> Iterator[str]:
  """Yields a fresh gs://<bucket>/adk-e2e-... root and deletes it afterwards."""
  bucket_uri = os.environ[_BUCKET_ENV_VARS[bucket_kind]].rstrip("/")
  _remove_stale_runs(bucket_uri)
  now = datetime.datetime.now(datetime.timezone.utc).strftime(_TIME_FORMAT)
  root = f"{bucket_uri}/{_RUN_PREFIX}{now}-{uuid.uuid4().hex[:12]}"
  yield root
  _remove(root)


def _new_service(base_url: str) -> FsspecArtifactService:
  with temporary_feature_override(FeatureName.FSSPEC_ARTIFACT_SERVICE, True):
    return FsspecArtifactService(base_url)


@pytest.fixture
def service(run_root: str) -> FsspecArtifactService:
  return _new_service(run_root)


def _scope(filename: str, session_id: str = _SESSION_ID) -> dict[str, Any]:
  return dict(
      app_name=_APP_NAME,
      user_id=_USER_ID,
      session_id=session_id,
      filename=filename,
  )


def _version_uri(
    root: str, filename: str, version: int, session_id: str = _SESSION_ID
) -> str:
  scope = "user" if filename.startswith("user:") else session_id
  return f"{root}/{_APP_NAME}/{_USER_ID}/{scope}/{filename}/{version}"


@_SINGLE_RUN
async def test_parts_load_back_with_stored_type_and_metadata(
    service: FsspecArtifactService, run_root: str, bucket_kind: str
) -> None:
  """Each part kind loads back as saved, with its type and metadata in GCS."""
  import fsspec  # pylint: disable=g-import-not-at-top

  saved = {
      "image.png": (
          types.Part(
              inline_data=types.Blob(
                  data=b"\x89PNG" + bytes(range(256)),
                  mime_type="image/png",
                  display_name="\u56fe\u8868.png",
              )
          ),
          {"traceId": "trace-123"},
      ),
      "note.txt": (types.Part(text="\u4f60\u597d"), {}),
      "ref.pdf": (
          types.Part(
              file_data=types.FileData(
                  file_uri="gs://other-bucket/report.pdf",
                  mime_type="application/pdf",
              )
          ),
          {},
      ),
  }
  for filename, (part, custom_metadata) in saved.items():
    await service.save_artifact(
        **_scope(filename), artifact=part, custom_metadata=custom_metadata
    )

  for filename, (part, custom_metadata) in saved.items():
    assert await service.load_artifact(**_scope(filename)) == part
    version = await service.get_artifact_version(**_scope(filename))
    assert version.custom_metadata == custom_metadata

  # A new filesystem instance has no cache, so this reads what GCS stored.
  stored = fsspec.filesystem("gs", skip_instance_cache=True).info(
      _version_uri(run_root, "image.png", 0)
  )
  assert stored["contentType"] == "image/png"
  assert stored["metadata"] == {
      "adkDisplayName": "\u56fe\u8868.png",
      "traceId": "trace-123",
  }
  if bucket_kind == "rapid":
    # An unfinalized Rapid object still reads back, so check it here.
    assert stored.get("timeFinalized")


@_SINGLE_RUN
async def test_scopes_list_version_and_delete_independently(
    service: FsspecArtifactService, run_root: str
) -> None:
  """Session and user scopes list, version and delete independently."""
  for text in ("v0", "v1"):
    await service.save_artifact(
        **_scope("notes.txt"), artifact=types.Part(text=text)
    )
  await service.save_artifact(
      **_scope("user:profile.txt"), artifact=types.Part(text="profile")
  )

  async def keys(session_id: str) -> list[str]:
    return await service.list_artifact_keys(
        app_name=_APP_NAME, user_id=_USER_ID, session_id=session_id
    )

  assert await keys(_SESSION_ID) == ["notes.txt", "user:profile.txt"]
  assert await keys("other_session") == ["user:profile.txt"]

  notes = _scope("notes.txt")
  assert await service.load_artifact(**notes, version=0) == types.Part(
      text="v0"
  )
  assert await service.load_artifact(**notes) == types.Part(text="v1")
  versions = await service.list_artifact_versions(**notes)
  assert [v.canonical_uri for v in versions] == [
      _version_uri(run_root, "notes.txt", 0),
      _version_uri(run_root, "notes.txt", 1),
  ]

  await service.delete_artifact(**notes)
  assert await service.list_versions(**notes) == []
  assert await keys(_SESSION_ID) == ["user:profile.txt"]


@_SINGLE_RUN
async def test_concurrent_saves_get_distinct_versions(
    service: FsspecArtifactService,
) -> None:
  """Racing saves all succeed, so create-only writes retry on conflict."""
  texts = [f"writer {i}" for i in range(8)]
  versions = await asyncio.gather(*(
      service.save_artifact(**_scope("shared.txt"), artifact=types.Part(text=t))
      for t in texts
  ))

  assert sorted(versions) == list(range(8))
  loaded = await asyncio.gather(*(
      service.load_artifact(**_scope("shared.txt"), version=v) for v in versions
  ))
  assert {part.text for part in loaded} == set(texts)


@_SINGLE_RUN
async def test_large_payload_loads_back_intact(
    service: FsspecArtifactService,
) -> None:
  """A 51 MiB payload, past gcsfs's resumable upload size, loads back intact."""
  data = os.urandom(51 * 1024 * 1024)
  part = types.Part(
      inline_data=types.Blob(data=data, mime_type="application/x-tar")
  )
  await service.save_artifact(**_scope("large.tar"), artifact=part)
  assert await service.load_artifact(**_scope("large.tar")) == part


@_SINGLE_RUN
async def test_gcs_artifact_service_shares_artifacts_both_ways(
    bucket_kind: str, run_root: str
) -> None:
  """Each service reads the other's objects and continues its versions."""
  if bucket_kind != "standard":
    pytest.skip("GcsArtifactService interop runs on the Standard bucket only.")
  # GcsArtifactService has no prefix option, so use the run root as app name.
  bucket, _, app_name = run_root.removeprefix("gs://").partition("/")
  services = [
      GcsArtifactService(bucket_name=bucket),
      _new_service(f"gs://{bucket}"),
  ]
  scope = dict(
      app_name=app_name,
      user_id=_USER_ID,
      session_id=_SESSION_ID,
      filename="data.csv",
  )
  parts = [
      types.Part(inline_data=types.Blob(data=b"a,b\n", mime_type="text/csv")),
      types.Part(text="from fsspec"),
  ]
  for writer, part, name in zip(services, parts, ("gcs", "fsspec")):
    await writer.save_artifact(
        **scope, artifact=part, custom_metadata={"writer": name}
    )

  for reader in services:
    assert await reader.list_versions(**scope) == [0, 1]
    for version, part in enumerate(parts):
      assert await reader.load_artifact(**scope, version=version) == part
  for version in (0, 1):
    gcs, fsspec_version = [
        await s.get_artifact_version(**scope, version=version) for s in services
    ]
    assert fsspec_version.canonical_uri == gcs.canonical_uri
    assert fsspec_version.mime_type == gcs.mime_type
    assert fsspec_version.custom_metadata == gcs.custom_metadata


async def write_note(
    filename: str, text: str, tool_context: ToolContext
) -> dict[str, Any]:
  """Saves text as an artifact.

  Args:
    filename: The artifact name. A "user:" prefix makes it user-scoped.
    text: The text to save.
    tool_context: The tool context.

  Returns:
    The saved version.
  """
  return {
      "version": await tool_context.save_artifact(
          filename, types.Part(text=text)
      )
  }


@_SINGLE_RUN
async def test_runner_saves_loads_and_rewinds_artifacts(
    service: FsspecArtifactService, run_root: str
) -> None:
  """Runner artifact features read and write real GCS objects.

  Setup: an agent with a note-writing tool and LoadArtifactsTool, a scripted
    model, and SaveFilesAsArtifactsPlugin.
  Act:
    - Turn 1: upload a CSV. The model saves a session note and a user note.
    - Turn 2: the model loads the CSV and the user note by its bare name.
    - Turn 3: the model edits the session note and adds another one.
    - Rewind to before turn 3.
  Assert:
    - The upload is stored, and the model sees its gs:// URI.
    - The model request in turn 2 carries both loaded artifacts.
    - After the rewind, the edited note is back to its first text, the new
      note loads as absent, and the user note is untouched.
  """

  def call(name: str, **args: Any) -> types.Part:
    return types.Part.from_function_call(name=name, args=args)

  csv = types.Part(
      inline_data=types.Blob(
          data=b"id\n1\n", mime_type="text/csv", display_name="report.csv"
      )
  )
  model = testing_utils.MockModel.create(
      responses=[
          [
              call("write_note", filename="summary.txt", text="summary v0"),
              call("write_note", filename="user:profile.txt", text="profile"),
          ],
          "Saved.",
          [
              call(
                  "load_artifacts", artifact_names=["report.csv", "profile.txt"]
              )
          ],
          "Loaded.",
          [
              call("write_note", filename="summary.txt", text="summary v1"),
              call("write_note", filename="scratch.txt", text="scratch"),
          ],
          "Edited.",
      ]
  )
  session_service = InMemorySessionService()
  # Not testing_utils.InMemoryRunner: it always uses an in-memory artifact
  # service, and this test needs the GCS-backed one.
  runner = Runner(
      app=App(
          name=_APP_NAME,
          root_agent=LlmAgent(
              name="agent", model=model, tools=[write_note, LoadArtifactsTool()]
          ),
          plugins=[SaveFilesAsArtifactsPlugin()],
      ),
      artifact_service=service,
      session_service=session_service,
  )
  session = await session_service.create_session(
      app_name=_APP_NAME, user_id=_USER_ID
  )

  async def run_turn(*parts: types.Part) -> str:
    """Runs one user turn and returns its invocation ID."""
    events = [
        event
        async for event in runner.run_async(
            user_id=_USER_ID,
            session_id=session.id,
            new_message=types.Content(role="user", parts=list(parts)),
        )
    ]
    return events[0].invocation_id

  def scope(filename: str) -> dict[str, Any]:
    return _scope(filename, session_id=session.id)

  # Turn 1: the plugin saves the upload and points the model at its GCS URI.
  await run_turn(types.Part(text="Here is a report."), csv)
  assert await service.load_artifact(**scope("report.csv")) == csv
  session = await session_service.get_session(
      app_name=_APP_NAME, user_id=_USER_ID, session_id=session.id
  )
  assert [
      part.file_data.file_uri
      for part in session.events[0].content.parts
      if part.file_data
  ] == [_version_uri(run_root, "report.csv", 0, session_id=session.id)]

  # Turn 2: the model gets the upload and the user-scoped note by bare name.
  await run_turn(types.Part(text="Read them."))
  texts = [p.text for c in model.requests[3].contents for p in c.parts or []]
  assert "id\n1\n" in texts and "profile" in texts

  # Turn 3 edits one note and adds another. Rewinding it restores the first,
  # hides the second behind a tombstone, and leaves user scope alone.
  turn3 = await run_turn(types.Part(text="Edit them."))
  await runner.rewind_async(
      user_id=_USER_ID,
      session_id=session.id,
      rewind_before_invocation_id=turn3,
  )
  assert await service.load_artifact(**scope("summary.txt")) == types.Part(
      text="summary v0"
  )
  assert await service.list_versions(**scope("summary.txt")) == [0, 1, 2]
  assert await service.load_artifact(**scope("scratch.txt")) is None
  assert await service.list_versions(**scope("scratch.txt")) == [0, 1]
  assert await service.list_versions(**scope("user:profile.txt")) == [0]
