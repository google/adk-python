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

"""Unit tests for the CLI logging utilities."""

from __future__ import annotations

from collections.abc import Iterator
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from google.adk.cli.utils import logs
import pytest


@pytest.fixture(autouse=True)
def _restore_root_logger() -> Iterator[None]:
  root_logger = logging.getLogger()
  handlers = root_logger.handlers[:]
  level = root_logger.level
  yield
  for handler in root_logger.handlers:
    if handler not in handlers:
      handler.close()
  root_logger.handlers = handlers
  root_logger.setLevel(level)


def test_log_to_tmp_folder_keeps_non_ascii_messages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """A record is written whatever the locale's default encoding is."""
  monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
  message = 'user said: नमस्ते 你好 👋'

  log_filepath = logs.log_to_tmp_folder()
  logging.getLogger('test_logs').info(message)

  assert message in Path(log_filepath).read_text(encoding='utf-8')


def test_log_to_tmp_folder_does_not_use_the_default_encoding(
    tmp_path: Path,
) -> None:
  """Catches a missing encoding on hosts whose default is already UTF-8.

  Python only reports the default encoding when started with
  `-X warn_default_encoding`, so this needs its own interpreter.
  """
  result = subprocess.run(
      [
          sys.executable,
          '-X',
          'warn_default_encoding',
          '-W',
          'error::EncodingWarning:google.adk.cli.utils.logs',
          '-c',
          'from google.adk.cli.utils import logs; logs.log_to_tmp_folder()',
      ],
      env={
          **os.environ,
          'PYTHONPATH': os.pathsep.join(p for p in sys.path if p),
          'TMPDIR': str(tmp_path),
      },
      capture_output=True,
      encoding='utf-8',
      errors='replace',
      check=False,
  )

  assert result.returncode == 0, result.stderr
  assert list(tmp_path.glob('agents_log/agent.*.log'))
