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

"""Utilities for resolving local filesystem paths."""

from __future__ import annotations

import os
from pathlib import Path

_IS_WINDOWS = os.name == 'nt'

# Prefixes of the extended-length form of a Windows path.
_EXTENDED_PREFIX = '\\\\?\\'
_EXTENDED_UNC_PREFIX = '\\\\?\\UNC\\'


def _strip_added_extended_prefix(original: str, resolved: str) -> str:
  r"""Removes a `\\?\` prefix that resolving added to a Windows path.

  Args:
    original: The path before it was resolved.
    resolved: The path after it was resolved.

  Returns:
    `resolved` in its usual form, or unchanged if `original` already had the
    prefix or if `resolved` has no usual form.
  """
  if original.startswith(_EXTENDED_PREFIX):
    return resolved
  if resolved.startswith(_EXTENDED_UNC_PREFIX):
    return '\\\\' + resolved[len(_EXTENDED_UNC_PREFIX) :]
  if resolved.startswith(_EXTENDED_PREFIX):
    stripped = resolved[len(_EXTENDED_PREFIX) :]
    # Other forms, such as `Volume{guid}`, only exist with the prefix.
    if stripped[1:2] == ':':
      return stripped
  return resolved


def resolve_path(path: Path) -> Path:
  r"""Resolves `path` to a form that can be compared with other paths.

  On Windows, `Path.resolve` can return a path with the `\\?\` prefix if
  another thread or process creates a directory on that path while it runs. A
  containment check then rejects a path that is inside the root, because the
  root was resolved without the prefix.

  Args:
    path: The path to resolve. It does not have to exist.

  Returns:
    The resolved path, without a `\\?\` prefix that `path` did not have.
  """
  resolved = path.resolve()
  if not _IS_WINDOWS:
    return resolved
  return Path(_strip_added_extended_prefix(str(path), str(resolved)))
