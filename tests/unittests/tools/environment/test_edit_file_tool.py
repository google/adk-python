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

"""Tests for EditFileTool.

Verifies that EditFileTool correctly handles line break differences.
"""

import asyncio
from pathlib import Path
from unittest import mock

from google.adk.environment._local_environment import LocalEnvironment
from google.adk.tools.environment._edit_file_tool import EditFileTool
from google.adk.tools.environment._write_file_tool import WriteFileTool
import pytest
import pytest_asyncio


@pytest_asyncio.fixture(name="env")
async def _env(tmp_path: Path):
  """Create and initialize a LocalEnvironment backed by a temp directory."""
  environment = LocalEnvironment(working_dir=tmp_path)
  await environment.initialize()
  yield environment
  await environment.close()


class TestEditFileTool:
  """Tests for EditFileTool behavior."""

  @pytest.mark.asyncio
  async def test_edit_file_handles_line_breaks_linux_file_windows_search(
      self, env: LocalEnvironment
  ):
    """File has \\n, search string has \\r\\n."""
    # Arrange
    tool = EditFileTool(env)
    await env.write_file("test.txt", "line1\nline2\nline3")

    args = {
        "path": "test.txt",
        "old_string": "line1\r\nline2",
        "new_string": "line1_replaced\nline2_replaced",
    }

    # Act
    result = await tool.run_async(args=args, tool_context=None)

    # Assert
    assert result["status"] == "ok"
    data = await env.read_file("test.txt")
    assert data == b"line1_replaced\nline2_replaced\nline3"

  @pytest.mark.asyncio
  async def test_edit_file_handles_line_breaks_windows_file_linux_search(
      self, env: LocalEnvironment
  ):
    """File has \\r\\n, search string has \\n."""
    # Arrange
    tool = EditFileTool(env)
    await env.write_file("test.txt", "line1\r\nline2\r\nline3")

    args = {
        "path": "test.txt",
        "old_string": "line1\nline2",
        "new_string": "line1_replaced\r\nline2_replaced",
    }

    # Act
    result = await tool.run_async(args=args, tool_context=None)

    # Assert
    assert result["status"] == "ok"
    data = await env.read_file("test.txt")
    assert data == b"line1_replaced\r\nline2_replaced\r\nline3"

  @pytest.mark.asyncio
  async def test_edit_file_fails_on_multiple_matches(
      self, env: LocalEnvironment
  ):
    """Tool fails if old_string appears multiple times."""
    # Arrange
    tool = EditFileTool(env)
    await env.write_file("test.txt", "line1\nline2\nline1\nline2")

    args = {
        "path": "test.txt",
        "old_string": "line1\nline2",
        "new_string": "replaced",
    }

    # Act
    result = await tool.run_async(args=args, tool_context=None)

    # Assert
    assert result["status"] == "error"
    assert "appears 2 times" in result["error"]

  @pytest.mark.asyncio
  async def test_edit_file_exact_match_works(self, env: LocalEnvironment):
    """Exact match works as before."""
    # Arrange
    tool = EditFileTool(env)
    await env.write_file("test.txt", "line1\nline2\nline3")

    args = {
        "path": "test.txt",
        "old_string": "line1\nline2",
        "new_string": "replaced",
    }

    # Act
    result = await tool.run_async(args=args, tool_context=None)

    # Assert
    assert result["status"] == "ok"
    data = await env.read_file("test.txt")
    assert data == b"replaced\nline3"

  @pytest.mark.asyncio
  async def test_edit_file_handles_special_regex_chars(
      self, env: LocalEnvironment
  ):
    """Special regex characters in old_string are escaped."""
    # Arrange
    tool = EditFileTool(env)
    await env.write_file("test.txt", "line1.content\nline2")

    args = {
        "path": "test.txt",
        "old_string": "line1.content",
        "new_string": "replaced",
    }

    # Act
    result = await tool.run_async(args=args, tool_context=None)

    # Assert
    assert result["status"] == "ok"
    data = await env.read_file("test.txt")
    assert data == b"replaced\nline2"

  @pytest.mark.asyncio
  async def test_edit_file_preserves_non_utf8_bytes(
      self, env: LocalEnvironment
  ):
    """Bytes outside the edited region survive the write-back."""
    # Arrange
    tool = EditFileTool(env)
    await env.write_file("notes.py", b"# header \xe9\nOLD\n")

    args = {
        "path": "notes.py",
        "old_string": "OLD",
        "new_string": "NEW",
    }

    # Act
    result = await tool.run_async(args=args, tool_context=None)

    # Assert
    assert result["status"] == "ok"
    data = await env.read_file("notes.py")
    assert data == b"# header \xe9\nNEW\n"

  @pytest.mark.asyncio
  @pytest.mark.parametrize(
      ("old_string", "expected_error"),
      [
          ("# header \ufffd\nOLD", "not valid UTF-8"),
          ("# missing \ufffd\nOLD", "not found in file"),
      ],
  )
  async def test_edit_file_explains_replacement_char_miss(
      self, env: LocalEnvironment, old_string: str, expected_error: str
  ):
    """A miss with U+FFFD in `old_string` names invalid bytes only if present.

    Over invalid UTF-8 bytes it gets the invalid-bytes error; otherwise it
    gets the generic not-found error. The file is left alone either way.
    """
    # Arrange
    tool = EditFileTool(env)
    original = b"# header \xe9\nOLD\n"
    await env.write_file("notes.py", original)

    args = {
        "path": "notes.py",
        "old_string": old_string,
        "new_string": "# header\nNEW",
    }

    # Act
    result = await tool.run_async(args=args, tool_context=None)

    # Assert
    assert result["status"] == "error"
    assert expected_error in result["error"]
    assert await env.read_file("notes.py") == original

  @pytest.mark.asyncio
  @pytest.mark.parametrize("new_string", ["\ud800", "\udce9"])
  async def test_edit_file_reports_unencodable_new_string(
      self, env: LocalEnvironment, new_string: str
  ):
    """An unencodable `new_string` is refused and the file is left alone."""
    # Arrange
    tool = EditFileTool(env)
    original = b"# header \xe9\nOLD\n"
    await env.write_file("notes.py", original)

    args = {
        "path": "notes.py",
        "old_string": "OLD",
        "new_string": new_string,
    }

    # Act
    result = await tool.run_async(args=args, tool_context=None)

    # Assert
    assert result["status"] == "error"
    assert "cannot be encoded" in result["error"]
    assert await env.read_file("notes.py") == original

  @pytest.mark.asyncio
  async def test_edit_file_returns_error_on_path_escape(
      self, env: LocalEnvironment
  ):
    """A path the environment rejects returns an error instead of raising."""
    tool = EditFileTool(env)

    args = {
        "path": "../outside.txt",
        "old_string": "line1",
        "new_string": "replaced",
    }

    result = await tool.run_async(args=args, tool_context=None)

    assert result["status"] == "error"
    assert "escapes working directory" in result["error"]

  @pytest.mark.asyncio
  async def test_edit_file_returns_error_on_absolute_traversal(
      self, env: LocalEnvironment
  ):
    """An absolute path under the workdir that normalizes outside errors."""
    tool = EditFileTool(env)
    working_dir = str(env.working_dir)

    args = {
        "path": f"{working_dir}/../outside.txt",
        "old_string": "line1",
        "new_string": "replaced",
    }

    result = await tool.run_async(args=args, tool_context=None)

    assert result["status"] == "error"
    assert "escapes working directory" in result["error"]

  @pytest.mark.asyncio
  async def test_edit_file_returns_error_when_write_is_rejected(
      self, env: LocalEnvironment
  ):
    """A write the environment rejects returns an error instead of raising."""
    tool = EditFileTool(env)
    await env.write_file("test.txt", "line1\nline2")

    args = {
        "path": "test.txt",
        "old_string": "line1",
        "new_string": "replaced",
    }

    with mock.patch.object(
        env, "write_file", side_effect=ValueError("Content too large")
    ):
      result = await tool.run_async(args=args, tool_context=None)

    assert result == {"status": "error", "error": "Content too large"}

  @pytest.mark.asyncio
  async def test_edits_of_one_file_in_one_model_response_are_all_kept(
      self, env: LocalEnvironment
  ):
    """The calls of one model response run at the same time."""
    tool = EditFileTool(env)
    await env.write_file("test.txt", "one\ntwo\nthree")
    edits = {
        "one": "test.txt",
        "two": "./test.txt",
        "three": str(env.working_dir / "test.txt"),
    }

    results = await asyncio.gather(*(
        tool.run_async(
            args={
                "path": path,
                "old_string": word,
                "new_string": word.upper(),
            },
            tool_context=None,
        )
        for word, path in edits.items()
    ))

    assert [result["status"] for result in results] == ["ok"] * 3
    assert await env.read_file("test.txt") == b"ONE\nTWO\nTHREE"

  @pytest.mark.asyncio
  async def test_edit_does_not_undo_a_write_in_the_same_model_response(
      self, env: LocalEnvironment
  ):
    """A file written while an edit is between its read and its write is kept."""
    await env.write_file("test.txt", "one")
    read_file = env.read_file
    has_read = asyncio.Event()

    async def slow_read_file(path, *, ctx=None):
      data = await read_file(path, ctx=ctx)
      has_read.set()
      await asyncio.sleep(0.05)
      return data

    async def write():
      await has_read.wait()
      await WriteFileTool(env).run_async(
          args={"path": "test.txt", "content": "one\ntwo"}, tool_context=None
      )

    args = {"path": "test.txt", "old_string": "one", "new_string": "ONE"}
    with mock.patch.object(env, "read_file", slow_read_file):
      await asyncio.gather(
          EditFileTool(env).run_async(args=args, tool_context=None), write()
      )

    assert await env.read_file("test.txt") == b"one\ntwo"
