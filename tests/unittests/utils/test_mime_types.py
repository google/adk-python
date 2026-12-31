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

"""Tests for _mime_types."""

import mimetypes

from google.adk.utils import _mime_types
import pytest


@pytest.mark.parametrize(
    ("file_name", "expected"),
    [
        ("data.csv", "text/csv"),
        ("report.pdf", "application/pdf"),
        ("photo.PNG", "image/png"),
        ("notes.txt", "text/plain"),
        ("gs://bucket/dir/data.csv", "text/csv"),
        # Supplied by the module on Python versions whose table lacks them.
        ("image.webp", "image/webp"),
        ("README.md", "text/markdown"),
        (
            "letter.docx",
            (
                "application/vnd.openxmlformats-officedocument"
                ".wordprocessingml.document"
            ),
        ),
        (
            "sheet.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        ),
        ("song.flac", "audio/flac"),
        ("clip.wav", "audio/wav"),
        ("config.yaml", "application/yaml"),
        ("config.yml", "application/yaml"),
        ("book.epub", "application/epub+zip"),
        ("doc.odt", "application/vnd.oasis.opendocument.text"),
        ("archive.7z", "application/x-7z-compressed"),
        ("clip.mkv", "video/matroska"),
        ("clip.wmv", "video/x-ms-wmv"),
        ("gs://bucket/clip.flv", "video/x-flv"),
        ("no_extension", None),
        ("archive.unknown-ext", None),
    ],
)
def test_guess_mime_type(file_name, expected):
  assert _mime_types.guess_mime_type(file_name) == expected


@pytest.mark.parametrize(
    ("mime_type", "expected"),
    [
        ("application/pdf", ".pdf"),
        ("image/png", ".png"),
        ("image/webp", ".webp"),
        ("text/markdown", ".md"),
        ("audio/wav", ".wav"),
        ("video/x-flv", ".flv"),
        ("application/x-unknown-type", None),
    ],
)
def test_guess_file_extension(mime_type, expected):
  assert _mime_types.guess_file_extension(mime_type) == expected


def test_lookups_ignore_the_host_mime_table(monkeypatch):
  """Host overrides, such as a Windows registry entry, are not used.

  On Windows the module-level `mimetypes` table is filled from the registry,
  where Microsoft Excel maps `.csv` to `application/vnd.ms-excel`. Overriding
  the module-level table the same way must not change what ADK reports.
  """
  host_table = mimetypes.MimeTypes()
  host_table.add_type("application/vnd.ms-excel", ".csv")
  host_table.add_type("application/x-host-pdf", ".pdf")
  monkeypatch.setattr(mimetypes, "_db", host_table)
  monkeypatch.setattr(mimetypes, "inited", True)
  assert mimetypes.guess_type("data.csv")[0] == "application/vnd.ms-excel"

  assert _mime_types.guess_mime_type("data.csv") == "text/csv"
  assert _mime_types.guess_mime_type("report.pdf") == "application/pdf"
  assert _mime_types.guess_file_extension("application/x-host-pdf") is None


def test_lookups_ignore_add_type_elsewhere_in_the_process(monkeypatch):
  """A `mimetypes.add_type()` call made by other code does not leak in."""
  monkeypatch.setattr(mimetypes, "_db", mimetypes.MimeTypes())
  monkeypatch.setattr(mimetypes, "inited", True)
  mimetypes.add_type("application/x-custom-csv", ".csv")

  assert _mime_types.guess_mime_type("data.csv") == "text/csv"
  assert _mime_types.guess_file_extension("application/x-custom-csv") is None
