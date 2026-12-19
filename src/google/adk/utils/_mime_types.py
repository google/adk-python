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

"""MIME type and file extension lookups that do not depend on the host.

The module-level `mimetypes` functions read the host's own tables: the Windows
registry, or the `mime.types` files on other systems. What they return then
depends on the software installed on the machine. With Microsoft Excel
installed, for example, `mimetypes.guess_type('data.csv')` returns
`application/vnd.ms-excel` on Windows instead of `text/csv`. They also see any
`mimetypes.add_type()` call made elsewhere in the process.

A private `MimeTypes` instance uses only the standard library's built-in table,
so the same file name gets the same answer on every host.
"""

from __future__ import annotations

import mimetypes

# Common types the built-in table lacks on older Python versions, which hosts
# used to supply through their own tables. Without these, a `.webp` or `.docx`
# file would fall back to `application/octet-stream`. The values match Python
# 3.14's table, except `.flv`, which no version's table has, and `.wav`, which
# 3.14 maps to `audio/vnd.wave` and older versions to `audio/x-wav`.
_EXTRA_TYPES = {
    '.docx': (
        'application/vnd.openxmlformats-officedocument.wordprocessingml'
        '.document'
    ),
    '.xlsx': (
        'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
    ),
    '.pptx': (
        'application/vnd.openxmlformats-officedocument.presentationml'
        '.presentation'
    ),
    '.md': 'text/markdown',
    '.webp': 'image/webp',
    '.flac': 'audio/flac',
    '.ogg': 'audio/ogg',
    '.m4a': 'audio/mp4',
    '.wav': 'audio/wav',
    '.yaml': 'application/yaml',
    '.yml': 'application/yaml',
    '.epub': 'application/epub+zip',
    '.odt': 'application/vnd.oasis.opendocument.text',
    '.7z': 'application/x-7z-compressed',
    '.mkv': 'video/matroska',
    '.wmv': 'video/x-ms-wmv',
    '.flv': 'video/x-flv',
}

_MIME_TYPES = mimetypes.MimeTypes()
for _extension, _mime_type in _EXTRA_TYPES.items():
  _MIME_TYPES.add_type(_mime_type, _extension)


def guess_mime_type(file_name: str) -> str | None:
  """Returns the MIME type for a file name or URL, or None if unknown."""
  mime_type, _ = _MIME_TYPES.guess_type(file_name)
  return mime_type


def guess_file_extension(mime_type: str) -> str | None:
  """Returns a file extension, dot included, for a MIME type, or None."""
  return _MIME_TYPES.guess_extension(mime_type)
