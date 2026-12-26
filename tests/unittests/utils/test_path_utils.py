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

"""Tests for path utilities."""

from __future__ import annotations

from google.adk.utils import _path_utils
import pytest


@pytest.mark.parametrize(
    ('original', 'resolved', 'expected'),
    [
        pytest.param(
            r'C:\root\a', r'\\?\C:\root\a', r'C:\root\a', id='drive_path'
        ),
        pytest.param(
            r'\\host\share\a',
            r'\\?\UNC\host\share\a',
            r'\\host\share\a',
            id='unc_path',
        ),
        pytest.param(
            r'\\?\C:\root\a',
            r'\\?\C:\root\a',
            r'\\?\C:\root\a',
            id='prefix_supplied_by_caller',
        ),
        pytest.param(
            r'C:\mount\a',
            r'\\?\Volume{0a1b}\a',
            r'\\?\Volume{0a1b}\a',
            id='volume_without_drive_letter',
        ),
        pytest.param(r'C:\root\a', r'D:\b', r'D:\b', id='no_prefix'),
    ],
)
def test_strip_added_extended_prefix(original, resolved, expected):
  """Only a prefix that resolving added to a drive or UNC path is removed."""
  assert (
      _path_utils._strip_added_extended_prefix(original, resolved) == expected
  )


def test_resolve_path_normalizes_missing_path(tmp_path):
  """A path that does not exist yet is still made absolute and normalized."""
  path = tmp_path / 'missing' / '..' / 'new' / 'file.txt'

  assert _path_utils.resolve_path(path) == tmp_path.resolve() / 'new/file.txt'
