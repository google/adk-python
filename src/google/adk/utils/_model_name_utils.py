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

"""Internal Gemini model-name version helpers shared across ADK modules."""

from __future__ import annotations

from packaging.version import InvalidVersion
from packaging.version import Version


def parse_gemini_major_version(model_name: str) -> int | None:
  """Returns the numeric major version of an extracted Gemini model name."""
  if not model_name.startswith('gemini-'):
    return None

  version_string = model_name[len('gemini-') :].split('-', 1)[0]
  try:
    return int(Version(version_string).major)
  except InvalidVersion:
    return None
