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

from pathlib import Path
from unittest import mock

from google.adk.environment._local_environment import LocalEnvironment
from google.adk.tools.environment._edit_file_tool import EditFileTool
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
  async def test_edit_file_crlf_file_lf_replacement_stays_crlf(
      self, env: LocalEnvironment
  ):
    """CRLF file edited with an LF replacement keeps CRLF everywhere."""
    # Arrange
    tool = EditFileTool(env)
    await env.write_file("test.txt", b"line1\r\nline2\r\nline3\r\n")

    args = {
        "path": "test.txt",
        "old_string": "line1\nline2",
        "new_string": "a\nb\nc",
    }

    # Act
    result = await tool.run_async(args=args, tool_context=None)

    # Assert
    assert result["status"] == "ok"
    data = await env.read_file("test.txt")
    assert data == b"a\r\nb\r\nc\r\nline3\r\n"

  @pytest.mark.asyncio
  async def test_edit_file_lf_file_crlf_replacement_stays_lf(
      self, env: LocalEnvironment
  ):
    """LF file edited with a CRLF replacement keeps LF everywhere."""
    # Arrange
    tool = EditFileTool(env)
    await env.write_file("test.txt", b"line1\nline2\nline3\n")

    args = {
        "path": "test.txt",
        "old_string": "line1\nline2",
        "new_string": "a\r\nb",
    }

    # Act
    result = await tool.run_async(args=args, tool_context=None)

    # Assert
    assert result["status"] == "ok"
    data = await env.read_file("test.txt")
    assert data == b"a\nb\nline3\n"

  @pytest.mark.asyncio
  async def test_edit_file_single_line_match_uses_file_line_ending(
      self, env: LocalEnvironment
  ):
    """A one-line match in a CRLF file still gets CRLF in the replacement."""
    # Arrange
    tool = EditFileTool(env)
    await env.write_file("test.txt", b"line1\r\nline2\r\nline3\r\n")

    args = {
        "path": "test.txt",
        "old_string": "line2",
        "new_string": "x\ny",
    }

    # Act
    result = await tool.run_async(args=args, tool_context=None)

    # Assert
    assert result["status"] == "ok"
    data = await env.read_file("test.txt")
    assert data == b"line1\r\nx\r\ny\r\nline3\r\n"

  @pytest.mark.asyncio
  async def test_edit_file_mixed_file_follows_matched_text(
      self, env: LocalEnvironment
  ):
    """In a mixed file, the replacement follows the matched region."""
    # Arrange
    tool = EditFileTool(env)
    await env.write_file("test.txt", b"a\nb\nc\r\nd\r\ne\r\n")

    args = {
        "path": "test.txt",
        "old_string": "c\nd",
        "new_string": "X\nY",
    }

    # Act
    result = await tool.run_async(args=args, tool_context=None)

    # Assert
    assert result["status"] == "ok"
    data = await env.read_file("test.txt")
    assert data == b"a\nb\nX\r\nY\r\ne\r\n"

  @pytest.mark.asyncio
  async def test_edit_file_no_newlines_in_file_leaves_replacement_alone(
      self, env: LocalEnvironment
  ):
    """With no line breaks in the file, the replacement is written as given."""
    # Arrange
    tool = EditFileTool(env)
    await env.write_file("test.txt", b"hello world")

    args = {
        "path": "test.txt",
        "old_string": "world",
        "new_string": "a\r\nb",
    }

    # Act
    result = await tool.run_async(args=args, tool_context=None)

    # Assert
    assert result["status"] == "ok"
    data = await env.read_file("test.txt")
    assert data == b"hello a\r\nb"

  @pytest.mark.asyncio
  @pytest.mark.parametrize(
      ("content", "old", "new", "expected"),
      [
          # A no-op edit on a mixed-ending file must not change any bytes.
          (b"a\r\nb\nc", "a\r\nb\nc", "a\r\nb\nc", b"a\r\nb\nc"),
          # Changing one letter must keep the first CRLF.
          (b"a\r\nb\nc", "a\r\nb\nc", "a\r\nB\nc", b"a\r\nB\nc"),
          # LF replacement in a CRLF file is converted.
          (b"x\r\ny\r\n", "x\r\ny", "x\ny", b"x\r\ny\r\n"),
          # CRLF replacement in an LF file is converted.
          (b"x\ny\n", "x\ny", "x\r\ny", b"x\ny\n"),
          # Single-line match gains a line: use the file's style.
          (b"p\r\nold\r\nq", "old", "new\nline", b"p\r\nnew\r\nline\r\nq"),
          # No line breaks anywhere: nothing to convert.
          (b"old", "old", "new", b"new"),
      ],
  )
  async def test_edit_file_preserves_line_endings(
      self,
      env: LocalEnvironment,
      content: bytes,
      old: str,
      new: str,
      expected: bytes,
  ):
    """Line endings are converted only when the replacement doesn't match."""
    # Arrange
    tool = EditFileTool(env)
    await env.write_file("test.txt", content)

    args = {
        "path": "test.txt",
        "old_string": old,
        "new_string": new,
    }

    # Act
    result = await tool.run_async(args=args, tool_context=None)

    # Assert
    assert result["status"] == "ok"
    data = await env.read_file("test.txt")
    assert data == expected
