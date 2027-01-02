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

"""Shared contract tests for every registered artifact service backend.

Each test that takes ``artifact_service`` runs once per backend registered in
``_conformance`` and states a behavior every ``BaseArtifactService`` owes its
callers. Known backend divergences are recorded there with a written reason
and run as strict xfails.
"""

from __future__ import annotations

import importlib
import inspect

from google.adk.artifacts import artifact_util
from google.adk.errors.input_validation_error import InputValidationError
from google.genai import types
import pytest

from . import _conformance
from ._conformance import artifact_service  # noqa: F401


def test_recorded_divergences_name_a_contract_test():
  """A divergence keyed on anything else silently excuses no backend."""
  contract_tests = {}
  for module_name in _conformance.CONTRACT_TEST_MODULES:
    module = importlib.import_module(f".{module_name}", __package__)
    contract_tests.update(vars(module))
  for backend in _conformance.BACKENDS:
    for test_name in backend.divergences:
      test_function = contract_tests.get(test_name)
      assert test_function is not None, (
          f"{backend.name} records a divergence for {test_name}, which is not"
          " a contract test"
      )
      parameters = inspect.signature(test_function).parameters
      assert "artifact_service" in parameters, (
          f"{backend.name} records a divergence for {test_name}, which does"
          " not take the shared contract fixture"
      )


def _artifact_bytes(data: bytes) -> types.Part:
  """Builds a binary artifact whose MIME type is stable across backends."""
  return types.Part.from_bytes(data=data, mime_type="application/octet-stream")


def _reference_part(
    *,
    app_name: str,
    user_id: str,
    session_id: str,
    filename: str,
    version: int = 0,
) -> types.Part:
  """Builds a session-scoped artifact reference."""
  return types.Part(
      file_data=types.FileData(
          file_uri=(
              f"artifact://apps/{app_name}/users/{user_id}/sessions/"
              f"{session_id}/artifacts/{filename}/versions/{version}"
          ),
          mime_type="application/octet-stream",
      )
  )


async def test_empty_service_returns_not_found(artifact_service):
  """A fresh service reports missing artifacts without raising."""
  scope = dict(app_name="app0", user_id="user0", session_id="sess0")

  assert await artifact_service.list_artifact_keys(**scope) == []
  assert (
      await artifact_service.list_artifact_keys(
          app_name="app0", user_id="user0", session_id=None
      )
      == []
  )
  assert (
      await artifact_service.load_artifact(**scope, filename="missing.bin")
      is None
  )
  assert (
      await artifact_service.list_versions(**scope, filename="missing.bin")
      == []
  )
  assert (
      await artifact_service.list_artifact_versions(
          **scope, filename="missing.bin"
      )
      == []
  )
  assert (
      await artifact_service.get_artifact_version(
          **scope, filename="missing.bin"
      )
      is None
  )
  await artifact_service.delete_artifact(**scope, filename="missing.bin")
  assert await artifact_service.list_artifact_keys(**scope) == []


async def test_save_load_delete_round_trip(artifact_service):
  """Saving versions round-trips each payload and delete removes them all."""
  scope = dict(app_name="app0", user_id="user0", session_id="sess0")
  filename = "artifact.bin"
  first = _artifact_bytes(b"first")
  second = _artifact_bytes(b"second")

  assert (
      await artifact_service.save_artifact(
          **scope, filename=filename, artifact=first
      )
      == 0
  )
  assert (
      await artifact_service.load_artifact(**scope, filename=filename) == first
  )
  assert (
      await artifact_service.save_artifact(
          **scope, filename=filename, artifact=second
      )
      == 1
  )
  assert (
      await artifact_service.load_artifact(**scope, filename=filename) == second
  )
  assert (
      await artifact_service.load_artifact(
          **scope, filename=filename, version=0
      )
      == first
  )
  assert await artifact_service.list_versions(**scope, filename=filename) == [
      0,
      1,
  ]
  assert await artifact_service.list_artifact_keys(**scope) == [filename]

  await artifact_service.delete_artifact(**scope, filename=filename)

  assert (
      await artifact_service.load_artifact(**scope, filename=filename) is None
  )
  assert await artifact_service.list_versions(**scope, filename=filename) == []
  assert (
      await artifact_service.list_artifact_versions(**scope, filename=filename)
      == []
  )
  assert (
      await artifact_service.get_artifact_version(**scope, filename=filename)
      is None
  )
  assert await artifact_service.list_artifact_keys(**scope) == []


async def test_version_listing_and_lookup(artifact_service):
  """Versions are listed in order and looked up by number or latest."""
  scope = dict(app_name="app0", user_id="user0", session_id="sess0")
  filename = "artifact.bin"
  artifacts = [_artifact_bytes(f"v{i}".encode()) for i in range(3)]
  for artifact in artifacts:
    await artifact_service.save_artifact(
        **scope, filename=filename, artifact=artifact
    )

  assert await artifact_service.list_versions(**scope, filename=filename) == [
      0,
      1,
      2,
  ]
  entries = await artifact_service.list_artifact_versions(
      **scope, filename=filename
  )
  assert [entry.version for entry in entries] == [0, 1, 2]
  assert all(entry.mime_type == "application/octet-stream" for entry in entries)
  assert len({entry.canonical_uri for entry in entries}) == 3

  latest = await artifact_service.get_artifact_version(
      **scope, filename=filename
  )
  assert latest is not None and latest.version == 2
  middle = await artifact_service.get_artifact_version(
      **scope, filename=filename, version=1
  )
  assert middle is not None and middle.version == 1
  assert (
      await artifact_service.get_artifact_version(
          **scope, filename=filename, version=3
      )
      is None
  )
  assert (
      await artifact_service.get_artifact_version(
          **scope, filename=filename, version=-1
      )
      is None
  )
  assert (
      await artifact_service.load_artifact(
          **scope, filename=filename, version=1
      )
      == artifacts[1]
  )
  assert (
      await artifact_service.load_artifact(
          **scope, filename=filename, version=3
      )
      is None
  )


async def test_custom_metadata_round_trip(artifact_service):
  """Saved custom metadata is returned with each artifact version."""
  scope = dict(app_name="app0", user_id="user0", session_id="sess0")
  filename = "artifact.bin"
  await artifact_service.save_artifact(
      **scope,
      filename=filename,
      artifact=_artifact_bytes(b"v0"),
      custom_metadata={"env": "prod"},
  )
  await artifact_service.save_artifact(
      **scope,
      filename=filename,
      artifact=_artifact_bytes(b"v1"),
      custom_metadata={"env": "staging"},
  )

  entries = await artifact_service.list_artifact_versions(
      **scope, filename=filename
  )
  assert [entry.custom_metadata for entry in entries] == [
      {"env": "prod"},
      {"env": "staging"},
  ]
  latest = await artifact_service.get_artifact_version(
      **scope, filename=filename
  )
  assert latest is not None
  assert latest.custom_metadata == {"env": "staging"}


async def test_inline_data_display_name_round_trip(artifact_service):
  """inline_data.display_name survives a save and load."""
  scope = dict(app_name="app0", user_id="user0", session_id="sess0")
  filename = "artifact.bin"
  artifact = types.Part(
      inline_data=types.Blob(
          data=b"\x00\x01",
          mime_type="application/octet-stream",
          display_name="Report (final).bin",
      )
  )

  await artifact_service.save_artifact(
      **scope, filename=filename, artifact=artifact
  )
  assert (
      await artifact_service.load_artifact(**scope, filename=filename)
      == artifact
  )


async def test_text_artifact_round_trip(artifact_service):
  """Text artifacts keep their .text payload across a save and load."""
  scope = dict(app_name="app0", user_id="user0", session_id="sess0")
  filename = "notes.txt"
  artifact = types.Part(text="first\nsecond\n")

  await artifact_service.save_artifact(
      **scope, filename=filename, artifact=artifact
  )
  assert (
      await artifact_service.load_artifact(**scope, filename=filename)
      == artifact
  )


async def test_file_data_uri_round_trip(artifact_service):
  """External file_data URIs round-trip with MIME type and display name."""
  scope = dict(app_name="app0", user_id="user0", session_id="sess0")
  filename = "report.pdf"
  artifact = types.Part(
      file_data=types.FileData(
          file_uri="gs://bucket/report.pdf",
          mime_type="application/pdf",
          display_name="Quarterly report.pdf",
      )
  )

  await artifact_service.save_artifact(
      **scope, filename=filename, artifact=artifact
  )
  assert (
      await artifact_service.load_artifact(**scope, filename=filename)
      == artifact
  )


async def test_list_artifact_keys_includes_user_and_session_scopes(
    artifact_service,
):
  """Session listings include user-scoped keys; user listings omit session."""
  scope = dict(app_name="app0", user_id="user0")
  artifact = _artifact_bytes(b"data")
  await artifact_service.save_artifact(
      **scope,
      session_id="sess0",
      filename="docs/report.bin",
      artifact=artifact,
  )
  await artifact_service.save_artifact(
      **scope,
      session_id="sess0",
      filename="user:shared.bin",
      artifact=artifact,
  )
  await artifact_service.save_artifact(
      **scope,
      session_id="sess1",
      filename="other.bin",
      artifact=artifact,
  )

  assert sorted(
      await artifact_service.list_artifact_keys(**scope, session_id="sess0")
  ) == ["docs/report.bin", "user:shared.bin"]
  assert sorted(
      await artifact_service.list_artifact_keys(**scope, session_id="sess1")
  ) == ["other.bin", "user:shared.bin"]
  assert sorted(
      await artifact_service.list_artifact_keys(**scope, session_id=None)
  ) == ["user:shared.bin"]


async def test_namespaces_are_isolated_across_apps_users_sessions(
    artifact_service,
):
  """Same filename in different scopes never aliases or deletes another."""
  filename = "report.bin"
  entries = {
      ("app1", "user1", "sess1"): _artifact_bytes(b"a"),
      ("app1", "user2", "sess1"): _artifact_bytes(b"b"),
      ("app1", "user1", "sess2"): _artifact_bytes(b"c"),
      ("app2", "user1", "sess1"): _artifact_bytes(b"d"),
  }
  for (app_name, user_id, session_id), artifact in entries.items():
    await artifact_service.save_artifact(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id,
        filename=filename,
        artifact=artifact,
    )

  for (app_name, user_id, session_id), artifact in entries.items():
    assert (
        await artifact_service.load_artifact(
            app_name=app_name,
            user_id=user_id,
            session_id=session_id,
            filename=filename,
        )
        == artifact
    )

  await artifact_service.delete_artifact(
      app_name="app1",
      user_id="user1",
      session_id="sess1",
      filename=filename,
  )
  assert (
      await artifact_service.load_artifact(
          app_name="app1",
          user_id="user1",
          session_id="sess1",
          filename=filename,
      )
      is None
  )
  for key, artifact in entries.items():
    if key == ("app1", "user1", "sess1"):
      continue
    app_name, user_id, session_id = key
    assert (
        await artifact_service.load_artifact(
            app_name=app_name,
            user_id=user_id,
            session_id=session_id,
            filename=filename,
        )
        == artifact
    )


async def test_user_scoped_artifact_with_session_id_none(artifact_service):
  """session_id=None writes the user scope shared with the user: prefix."""
  app_name, user_id, session_id = "app0", "user0", "sess0"
  filename = "profile.bin"
  first = _artifact_bytes(b"v0")
  second = _artifact_bytes(b"v1")

  assert (
      await artifact_service.save_artifact(
          app_name=app_name,
          user_id=user_id,
          session_id=None,
          filename=filename,
          artifact=first,
      )
      == 0
  )
  assert (
      await artifact_service.load_artifact(
          app_name=app_name,
          user_id=user_id,
          session_id=None,
          filename=filename,
      )
      == first
  )
  assert (
      await artifact_service.load_artifact(
          app_name=app_name,
          user_id=user_id,
          session_id=session_id,
          filename=f"user:{filename}",
      )
      == first
  )
  assert (
      await artifact_service.save_artifact(
          app_name=app_name,
          user_id=user_id,
          session_id=session_id,
          filename=f"user:{filename}",
          artifact=second,
      )
      == 1
  )
  assert await artifact_service.list_versions(
      app_name=app_name,
      user_id=user_id,
      session_id=None,
      filename=filename,
  ) == [0, 1]
  assert (
      await artifact_service.load_artifact(
          app_name=app_name,
          user_id=user_id,
          session_id=None,
          filename=filename,
      )
      == second
  )

  await artifact_service.delete_artifact(
      app_name=app_name,
      user_id=user_id,
      session_id=None,
      filename=filename,
  )
  assert (
      await artifact_service.load_artifact(
          app_name=app_name,
          user_id=user_id,
          session_id=session_id,
          filename=f"user:{filename}",
      )
      is None
  )


async def test_save_artifact_rejects_empty_part(artifact_service):
  """A Part with no inline_data, text or file_data is rejected."""
  scope = dict(app_name="app0", user_id="user0", session_id="sess0")
  with pytest.raises(InputValidationError):
    await artifact_service.save_artifact(
        **scope, filename="empty.bin", artifact=types.Part()
    )


async def test_save_artifact_rejects_file_data_without_uri(artifact_service):
  """file_data without a file_uri is rejected."""
  scope = dict(app_name="app0", user_id="user0", session_id="sess0")
  with pytest.raises(InputValidationError):
    await artifact_service.save_artifact(
        **scope,
        filename="missing-uri.bin",
        artifact=types.Part(file_data=types.FileData(file_uri="")),
    )


async def test_save_artifact_rejects_invalid_artifact_reference_uri(
    artifact_service,
):
  """A malformed artifact:// reference is rejected on save."""
  scope = dict(app_name="app0", user_id="user0", session_id="sess0")
  with pytest.raises(InputValidationError):
    await artifact_service.save_artifact(
        **scope,
        filename="invalid-ref.bin",
        artifact=types.Part.from_uri(
            file_uri="artifact://invalid", mime_type="text/plain"
        ),
    )


async def test_negative_version_returns_not_found(artifact_service):
  """Negative versions return not found instead of indexing backward."""
  scope = dict(app_name="app0", user_id="user0", session_id="sess0")
  filename = "artifact.bin"
  await artifact_service.save_artifact(
      **scope, filename=filename, artifact=_artifact_bytes(b"v0")
  )
  await artifact_service.save_artifact(
      **scope, filename=filename, artifact=_artifact_bytes(b"v1")
  )

  assert (
      await artifact_service.load_artifact(
          **scope, filename=filename, version=-1
      )
      is None
  )
  assert (
      await artifact_service.get_artifact_version(
          **scope, filename=filename, version=-1
      )
      is None
  )


async def test_artifact_reference_allows_same_scope(artifact_service):
  """References inside the caller's app, user, and session scope resolve."""
  app_name, user_id, session_id = "app0", "user0", "sess0"
  scope = dict(app_name=app_name, user_id=user_id, session_id=session_id)
  target = _artifact_bytes(b"target")
  await artifact_service.save_artifact(
      **scope,
      filename="folder/source.bin",
      artifact=target,
  )
  await artifact_service.save_artifact(
      **scope,
      filename="reference.bin",
      artifact=_reference_part(**scope, filename="folder/source.bin"),
  )
  assert (
      await artifact_service.load_artifact(**scope, filename="reference.bin")
      == target
  )

  user_artifact = _artifact_bytes(b"user-target")
  await artifact_service.save_artifact(
      **scope, filename="user:shared.bin", artifact=user_artifact
  )
  await artifact_service.save_artifact(
      **scope,
      filename="user-reference.bin",
      artifact=types.Part(
          file_data=types.FileData(
              file_uri=(
                  f"artifact://apps/{app_name}/users/{user_id}/artifacts/"
                  "user:shared.bin/versions/0"
              ),
              mime_type="application/octet-stream",
          )
      ),
  )
  assert (
      await artifact_service.load_artifact(
          **scope, filename="user-reference.bin"
      )
      == user_artifact
  )


async def test_artifact_reference_rejects_out_of_scope(artifact_service):
  """References to another app, user, or session are rejected on save."""
  scope = dict(app_name="app0", user_id="user0", session_id="sess0")

  async def save_ref(filename: str, file_uri: str) -> None:
    await artifact_service.save_artifact(
        **scope,
        filename=filename,
        artifact=types.Part(
            file_data=types.FileData(
                file_uri=file_uri, mime_type="application/octet-stream"
            )
        ),
    )

  with pytest.raises(InputValidationError, match="same app and user scope"):
    await save_ref(
        "cross-app.bin",
        "artifact://apps/other-app/users/user0/sessions/sess0/artifacts/"
        "source.bin/versions/0",
    )
  with pytest.raises(InputValidationError, match="same app and user scope"):
    await save_ref(
        "cross-user.bin",
        "artifact://apps/app0/users/other-user/sessions/sess0/artifacts/"
        "source.bin/versions/0",
    )
  with pytest.raises(InputValidationError, match="same session scope"):
    await save_ref(
        "cross-session.bin",
        "artifact://apps/app0/users/user0/sessions/other-session/artifacts/"
        "source.bin/versions/0",
    )


async def test_artifact_reference_rejects_self_reference(artifact_service):
  """A reference pointing at itself fails instead of recursing forever."""
  scope = dict(app_name="app0", user_id="user0", session_id="sess0")
  await artifact_service.save_artifact(
      **scope,
      filename="loop.bin",
      artifact=_reference_part(**scope, filename="loop.bin"),
  )

  with pytest.raises(InputValidationError, match="maximum recursion depth"):
    await artifact_service.load_artifact(**scope, filename="loop.bin")


async def test_artifact_reference_rejects_chain_beyond_depth_limit(
    artifact_service,
):
  """A reference chain longer than the allowed depth is rejected."""
  scope = dict(app_name="app0", user_id="user0", session_id="sess0")
  depth = artifact_util._MAX_ARTIFACT_REFERENCE_DEPTH
  target = _artifact_bytes(b"target")
  await artifact_service.save_artifact(
      **scope, filename="link0.bin", artifact=target
  )
  for index in range(1, depth + 2):
    await artifact_service.save_artifact(
        **scope,
        filename=f"link{index}.bin",
        artifact=_reference_part(**scope, filename=f"link{index - 1}.bin"),
    )

  assert (
      await artifact_service.load_artifact(**scope, filename=f"link{depth}.bin")
      == target
  )
  with pytest.raises(InputValidationError, match="maximum recursion depth"):
    await artifact_service.load_artifact(
        **scope, filename=f"link{depth + 1}.bin"
    )
