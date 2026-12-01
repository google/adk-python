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

"""Tests for the remote sandbox path resolver in BaseEnvironment."""

from pathlib import Path

from google.adk.environment._base_environment import resolve_sandbox_path
import pytest


@pytest.mark.parametrize(
    ('path', 'expected'),
    [
        ('notes.txt', '/workspace/notes.txt'),
        ('sub/nested/file.txt', '/workspace/sub/nested/file.txt'),
        ('./notes.txt', '/workspace/notes.txt'),
        # '..' segments that stay inside the workspace are normalized away.
        ('sub/../notes.txt', '/workspace/notes.txt'),
        ('.', '/workspace'),
        # Absolute paths under the workspace root are validated and
        # normalized, like relative ones.
        ('/workspace/notes.txt', '/workspace/notes.txt'),
        ('/workspace/sub/../notes.txt', '/workspace/notes.txt'),
    ],
)
def test_resolve_sandbox_path_anchors_relative_paths(path, expected):
  assert resolve_sandbox_path(path, '/workspace') == expected


@pytest.mark.parametrize(
    'path',
    [
        '..',
        '../outside.txt',
        'subdir/../../etc/passwd',
        'a/../../b',
    ],
)
def test_resolve_sandbox_path_rejects_relative_escape(path):
  with pytest.raises(ValueError, match='escapes working directory'):
    resolve_sandbox_path(path, '/workspace')


@pytest.mark.parametrize(
    'path', ['/etc/passwd', '/tmp/notes.txt', '/workspacex/../../etc']
)
def test_resolve_sandbox_path_passes_outer_absolute_paths_through(path):
  """Absolute paths outside the workspace follow the documented contract."""
  assert resolve_sandbox_path(path, '/workspace') == path


@pytest.mark.parametrize(
    'path',
    [
        # The same `..` escape as the relative rule refuses, spelled with the
        # workspace prefix; the kernel collapses it to /etc/passwd.
        '/workspace/../../etc/passwd',
        '/workspace/sub/../../etc/passwd',
        '/workspace/../outside.txt',
        # PurePosixPath preserves exactly two leading slashes and the kernel
        # collapses them, so the same traversal with a '//' prefix must be
        # refused too.
        '//workspace/../../etc/passwd',
        '//workspace/sub/../../etc/passwd',
    ],
)
def test_resolve_sandbox_path_rejects_absolute_traversal_under_root(path):
  with pytest.raises(ValueError, match='escapes working directory'):
    resolve_sandbox_path(path, '/workspace')


def test_resolve_sandbox_path_canonicalizes_leading_double_slash():
  # Exactly two leading slashes survive PurePosixPath, so they are collapsed
  # before the prefix check; outer absolute paths come back canonicalized.
  assert resolve_sandbox_path('//etc/passwd', '/workspace') == '/etc/passwd'
  assert resolve_sandbox_path('//workspaces/../../etc', '/workspace') == (
      '/workspaces/../../etc'
  )


def test_resolve_sandbox_path_accepts_pathlike():
  assert resolve_sandbox_path(Path('notes.txt'), '/workspace') == (
      '/workspace/notes.txt'
  )
