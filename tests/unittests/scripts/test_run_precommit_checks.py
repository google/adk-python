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

"""Tests for the pre-commit hook runner."""

from __future__ import annotations

import pathlib
import re
import sys
import threading
import time
from unittest import mock

import pytest

precommit = pytest.importorskip(
    'scripts.run_precommit_checks',
    reason='scripts/run_precommit_checks.py is not present in this checkout',
)


def _hook(hook_id: str) -> precommit.Hook:
  return precommit.Hook(hook_id=hook_id, files=None, exclude=None, args=[])


def _main(hooks: list[precommit.Hook], *, installed: bool) -> int:
  """Runs main() over `hooks` with every tool present or absent."""
  which = (
      (lambda tool: f'/usr/bin/{tool}') if installed else (lambda tool: None)
  )
  with (
      mock.patch.object(precommit, 'load_config', return_value=(hooks, None)),
      mock.patch.object(precommit, 'collect_files', return_value=['a.py']),
      mock.patch.object(precommit.shutil, 'which', side_effect=which),
      mock.patch.object(sys, 'argv', ['run_precommit_checks.py', '--check']),
  ):
    return precommit.main()


def test_missing_tool_does_not_report_a_pass(
    capsys: pytest.CaptureFixture[str],
) -> None:
  exit_code = _main([_hook('pyink')], installed=False)

  out = capsys.readouterr().out
  assert exit_code == 1
  assert 'All checks passed.' not in out
  assert 'NOT INSTALLED: pyink' in out


def test_missing_tool_does_not_run_the_hook() -> None:
  with mock.patch.object(precommit, 'run_standard_hook') as runner:
    _main([_hook('pyink')], installed=False)

  runner.assert_not_called()


def test_passing_hook_exits_zero(
    capsys: pytest.CaptureFixture[str],
) -> None:
  with mock.patch.object(precommit, 'run_standard_hook', return_value=True):
    exit_code = _main([_hook('pyink')], installed=True)

  assert exit_code == 0
  assert 'All checks passed.' in capsys.readouterr().out


def test_failing_hook_exits_one(
    capsys: pytest.CaptureFixture[str],
) -> None:
  with mock.patch.object(precommit, 'run_standard_hook', return_value=False):
    exit_code = _main([_hook('pyink')], installed=True)

  assert exit_code == 1
  assert 'FAILED: pyink' in capsys.readouterr().out


@pytest.mark.parametrize(
    'status, expected',
    [(0, True), (1, False), (2, False)],
)
def test_check_new_py_prefix_forwards_pass_and_fail(
    status: int, expected: bool
) -> None:
  with mock.patch.object(precommit, '_exec_status', return_value=status):
    assert (
        precommit.run_check_new_py_prefix(
            _hook('check-new-py-prefix'), [], False
        )
        is expected
    )


def test_check_new_py_prefix_skips_when_indeterminate(
    capsys: pytest.CaptureFixture[str],
) -> None:
  """Exit 3 means nothing was checked, which must not read as a failure.

  CI runs this hook against an exported tree with no VCS to diff against, so
  reporting a failure there would fail every change.
  """
  with mock.patch.object(precommit, '_exec_status', return_value=3):
    result = precommit.run_check_new_py_prefix(
        _hook('check-new-py-prefix'), [], False
    )

  assert result is None
  assert 'SKIPPED' in capsys.readouterr().out


@pytest.mark.parametrize(
    'hook_id, expected',
    [
        ('pyink', 'pyink'),
        ('trailing-whitespace', 'trailing-whitespace-fixer'),
        ('addlicense', 'addlicense'),
        ('compliance-checks', None),
    ],
)
def test_required_tool(hook_id: str, expected: str | None) -> None:
  assert precommit.required_tool(_hook(hook_id)) == expected


def test_default_targets_includes_docs() -> None:
  assert 'docs' in precommit._DEFAULT_TARGETS


def test_missing_tool_ignored_when_no_files_match(
    capsys: pytest.CaptureFixture[str],
) -> None:
  hook = precommit.Hook(
      hook_id='addlicense',
      files=re.compile(r'\.(py|sh)$'),
      exclude=None,
      args=[],
  )
  with (
      mock.patch.object(precommit, 'load_config', return_value=([hook], None)),
      mock.patch.object(precommit, 'collect_files', return_value=['README.md']),
      mock.patch.object(precommit.shutil, 'which', return_value=None),
      mock.patch.object(sys, 'argv', ['run_precommit_checks.py', '--check']),
  ):
    exit_code = precommit.main()

  out = capsys.readouterr().out
  assert exit_code == 0
  assert 'no matching files' in out
  assert 'NOT INSTALLED' not in out


def test_files_from_empty_does_not_fall_back_to_default_targets(
    tmp_path: pathlib.Path,
) -> None:
  files_list = tmp_path / 'files.txt'
  files_list.write_text('\n', encoding='utf-8')
  with (
      mock.patch.object(precommit, 'load_config', return_value=([], None)),
      mock.patch.object(
          precommit, 'collect_files', return_value=[]
      ) as collect_mock,
      mock.patch.object(
          sys,
          'argv',
          [
              'run_precommit_checks.py',
              '--check',
              '--files-from',
              str(files_list),
          ],
      ),
  ):
    exit_code = precommit.main()

  assert exit_code == 0
  collect_mock.assert_called_once_with([], None)


def test_files_from_reads_paths_and_merges_cli_paths(
    tmp_path: pathlib.Path,
) -> None:
  files_list = tmp_path / 'files.txt'
  files_list.write_text('a.py\n\n  b.py  \n', encoding='utf-8')
  with (
      mock.patch.object(precommit, 'load_config', return_value=([], None)),
      mock.patch.object(
          precommit, 'collect_files', return_value=[]
      ) as collect_mock,
      mock.patch.object(
          sys,
          'argv',
          [
              'run_precommit_checks.py',
              '--check',
              '--files-from',
              str(files_list),
              'c.py',
          ],
      ),
  ):
    exit_code = precommit.main()

  assert exit_code == 0
  collect_mock.assert_called_once_with(['a.py', 'b.py', 'c.py'], None)


def test_check_mode_preserves_hook_order_in_parallel(
    capsys: pytest.CaptureFixture[str],
) -> None:
  barrier = threading.Barrier(2, timeout=5)
  later_done = threading.Event()
  completion_order: list[str] = []

  def fake_run(hook: precommit.Hook, candidates: list[str], fix: bool) -> bool:
    del candidates, fix
    barrier.wait()
    if hook.hook_id == 'ruff':
      precommit._emit('ruff line 1')
      assert later_done.wait(timeout=5)
      precommit._emit('ruff line 2')
      completion_order.append('ruff')
    else:
      precommit._emit('pyink line 1')
      completion_order.append('pyink')
      later_done.set()
    return True

  with (
      mock.patch.object(precommit.os, 'cpu_count', return_value=4),
      mock.patch.object(precommit, 'run_standard_hook', side_effect=fake_run),
  ):
    exit_code = _main([_hook('ruff'), _hook('pyink')], installed=True)

  out = capsys.readouterr().out
  assert exit_code == 0
  assert completion_order == ['pyink', 'ruff']
  assert (
      '\n=== ruff ===\nruff line 1\nruff line 2\nOK\n'
      '\n=== pyink ===\npyink line 1\nOK\n'
  ) in out


def test_fix_mode_runs_hooks_sequentially() -> None:
  lock = threading.Lock()
  active = 0
  max_active = 0
  call_order: list[str] = []
  threads: set[int] = set()

  def fake_run(hook: precommit.Hook, candidates: list[str], fix: bool) -> bool:
    nonlocal active, max_active
    del candidates
    assert fix is True
    threads.add(threading.get_ident())
    with lock:
      active += 1
      max_active = max(max_active, active)
    try:
      call_order.append(hook.hook_id)
      time.sleep(0.02)
    finally:
      with lock:
        active -= 1
    return True

  with (
      mock.patch.object(
          precommit,
          'load_config',
          return_value=([_hook('ruff'), _hook('pyink')], None),
      ),
      mock.patch.object(precommit, 'collect_files', return_value=['a.py']),
      mock.patch.object(
          precommit.shutil, 'which', side_effect=lambda t: f'/usr/bin/{t}'
      ),
      mock.patch.object(precommit.os, 'cpu_count', return_value=4),
      mock.patch.object(precommit, 'run_standard_hook', side_effect=fake_run),
      mock.patch.object(sys, 'argv', ['run_precommit_checks.py']),
  ):
    exit_code = precommit.main()

  assert exit_code == 0
  assert max_active == 1
  assert call_order == ['ruff', 'pyink']
  assert threads == {threading.get_ident()}
