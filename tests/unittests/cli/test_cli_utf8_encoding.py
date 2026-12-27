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

"""Tests that the CLI reads and writes text files as UTF-8.

`open()` without an explicit `encoding` uses the platform's locale encoding,
which is not UTF-8 on a large share of Windows installs (`cp936` for zh-CN,
`cp932` for ja-JP, `cp1252` for much of the West). The CLI's JSON and Markdown
files carry agent prompts, model responses and display names, so they routinely
hold non-ASCII text -- and JSON is defined as UTF-8 for interchange (RFC 8259
§8.1). Reading those files under a non-UTF-8 locale either raises
`UnicodeDecodeError` or, when the UTF-8 bytes happen to form a valid sequence in
the locale codec, silently yields mojibake.

CI runs on a UTF-8 default, so a test that merely reads a UTF-8 file cannot
catch a missing `encoding=`. `_non_utf8_default_locale` therefore simulates the
locale by forcing a non-UTF-8 codec onto every `open()` call that omits
`encoding`, which makes these tests fail on any platform if the argument is
dropped again.
"""

from __future__ import annotations

import ast
import builtins
import contextlib
import io
import pathlib
import sys
from typing import Iterator

from google.adk.cli import cli_tools_click
import google.adk.cli as adk_cli
from google.adk.cli.cli_deploy import _get_ignore_patterns_func
import pytest

_NON_ASCII = "北京天气-café-🌤"


@contextlib.contextmanager
def _non_utf8_default_locale(codec: str = "ascii") -> Iterator[None]:
  """Forces `codec` onto text-mode `open()` calls that omit `encoding`.

  Patching `locale.getpreferredencoding` does not work: CPython resolves the
  default text encoding internally, so `open()` ignores it. Wrapping
  `builtins.open` is what actually reproduces a non-UTF-8 locale on a UTF-8 CI
  machine.

  `ascii` is the default because it rejects every non-ASCII byte, so a missing
  `encoding=` fails deterministically. A real locale codec is laxer: cp936
  accepts most UTF-8 byte pairs and yields mojibake instead of raising, which
  `test_locale_codec_can_corrupt_silently` covers separately.
  """
  real_open = builtins.open

  def patched_open(  # pylint: disable=redefined-builtin
      file, mode="r", buffering=-1, encoding=None, *args, **kwargs
  ):
    if "b" not in mode and encoding is None:
      encoding = codec
    return real_open(file, mode, buffering, encoding, *args, **kwargs)

  builtins.open = patched_open
  try:
    yield
  finally:
    builtins.open = real_open


def test_non_utf8_default_locale_helper_actually_bites(tmp_path):
  """Guards the guard: the helper must really change `open()`'s behavior."""
  path = tmp_path / "probe.txt"
  path.write_text(_NON_ASCII, encoding="utf-8")

  with _non_utf8_default_locale():
    with pytest.raises(UnicodeDecodeError):
      with open(path) as f:  # no encoding= -> forced cp936
        f.read()

    # An explicit encoding still wins over the simulated locale.
    with open(path, encoding="utf-8") as f:
      assert f.read() == _NON_ASCII


def test_locale_codec_can_corrupt_silently(tmp_path):
  """Documents the quieter failure mode: no exception, wrong text.

  cp936 decodes most UTF-8 byte pairs without complaint, so a missing
  `encoding=` on a zh-CN Windows box can persist mojibake into an eval set
  instead of raising.
  """
  path = tmp_path / "probe.txt"
  path.write_text(_NON_ASCII, encoding="utf-8")

  with _non_utf8_default_locale("cp936"):
    with open(path) as f:
      decoded = f.read()

  assert decoded != _NON_ASCII  # silently wrong, and no error was raised


def test_get_ignore_patterns_reads_utf8_ignore_file(tmp_path):
  """`.gitignore` entries with non-ASCII names survive a non-UTF-8 locale."""
  (tmp_path / ".gitignore").write_text(
      f"# comment\n{_NON_ASCII}/\n__pycache__\n", encoding="utf-8"
  )

  with _non_utf8_default_locale():
    ignore_func = _get_ignore_patterns_func(str(tmp_path))

  patterns = ignore_func(str(tmp_path), [f"{_NON_ASCII}", "__pycache__"])
  assert _NON_ASCII in patterns
  assert "__pycache__" in patterns


def _text_mode_open_calls_without_encoding(root: pathlib.Path) -> list[str]:
  """Returns `file:line` for each text-mode `open()` that omits `encoding`."""
  offenders = []
  for path in sorted(root.rglob("*.py")):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
      # Bare `open(...)` only: `ZipFile.open`/`z.open` are binary and take no
      # `encoding`, and `os.fdopen` sites here are binary too.
      if (
          not isinstance(node, ast.Call)
          or getattr(node.func, "id", None) != "open"
      ):
        continue
      if any(kw.arg == "encoding" for kw in node.keywords):
        continue
      mode = "r"
      if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
        mode = node.args[1].value
      for kw in node.keywords:
        if kw.arg == "mode" and isinstance(kw.value, ast.Constant):
          mode = kw.value.value
      if isinstance(mode, str) and "b" not in mode:
        offenders.append(f"{path}:{node.lineno}")
  return offenders


def test_cli_package_has_no_implicit_encoding_open():
  """Every text-mode `open()` under `cli/` must pass `encoding` explicitly.

  Ensures all text file operations across the CLI package use an explicit
  encoding rather than relying on the host platform's default locale.
  """
  root = pathlib.Path(adk_cli.__file__).parent
  offenders = _text_mode_open_calls_without_encoding(root)
  assert not offenders, (
      "text-mode open() without encoding= (locale-dependent, breaks on"
      f" non-UTF-8 locales): {offenders}"
  )


_NON_ASCII_AGENT = f"""
from google.adk.agents import BaseAgent
from google.adk.events import Event
from google.genai import types


class _Agent(BaseAgent):

  async def _run_async_impl(self, ctx):
    for text in ("{_NON_ASCII}", "last reply"):
      yield Event(
          author=self.name,
          invocation_id=ctx.invocation_id,
          content=types.Content(role="model", parts=[types.Part(text=text)]),
      )


root_agent = _Agent(name="non_ascii_agent")
"""


def _redirect_output_as_on_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[io.BytesIO, io.BytesIO]:
  """Replaces stdout and stderr with streams as Windows opens them for a file.

  Not a fixture, because pytest puts its own streams back after the setup phase.
  """
  buffers = io.BytesIO(), io.BytesIO()
  for name, buffer, errors in zip(
      ("stdout", "stderr"), buffers, ("strict", "backslashreplace")
  ):
    stream = io.TextIOWrapper(
        buffer, encoding="cp1252", errors=errors, write_through=True
    )
    monkeypatch.setattr(sys, name, stream)
  monkeypatch.setattr(cli_tools_click, "_IS_WINDOWS", True, raising=False)
  monkeypatch.delenv("PYTHONIOENCODING", raising=False)
  return buffers


@pytest.mark.parametrize("options", [[], ["--jsonl"]])
def test_run_writes_redirected_output_as_utf8(tmp_path, monkeypatch, options):
  """A reply the code page cannot represent does not end the run."""
  agent_dir = tmp_path / "non_ascii_agent"
  agent_dir.mkdir()
  (agent_dir / "agent.py").write_text(_NON_ASCII_AGENT, encoding="utf-8")
  # Keeps the test from replacing the root logger's handlers.
  monkeypatch.setattr(
      cli_tools_click.logs, "log_to_tmp_folder", lambda **_: None
  )
  stdout, _ = _redirect_output_as_on_windows(monkeypatch)

  with pytest.raises(SystemExit) as exc_info:
    cli_tools_click.main.main(
        ["run", "--in_memory", *options, str(agent_dir), "hi"]
    )

  assert exc_info.value.code == 0
  output = stdout.getvalue().decode("utf-8")
  assert _NON_ASCII in output
  assert "last reply" in output


def test_redirected_stderr_keeps_its_error_handler(monkeypatch):
  """An error message that UTF-8 cannot encode is still reported."""
  _, stderr = _redirect_output_as_on_windows(monkeypatch)

  cli_tools_click.main.main(["telemetry", "status"], standalone_mode=False)

  sys.stderr.write("lone surrogate: \udc80")

  assert stderr.getvalue() == b"lone surrogate: \\udc80"


def test_redirected_output_honors_pythonioencoding(monkeypatch):
  """An encoding the user chose is left alone."""
  _redirect_output_as_on_windows(monkeypatch)
  monkeypatch.setenv("PYTHONIOENCODING", "cp1252")

  cli_tools_click.main.main(["telemetry", "status"], standalone_mode=False)

  assert sys.stdout.encoding == "cp1252"
