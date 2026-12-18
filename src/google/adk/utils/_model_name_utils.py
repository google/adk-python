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

import re

from packaging.version import InvalidVersion
from packaging.version import Version

_PRE_GEMINI_3_UNNUMBERED_NAME = re.compile(
    r'gemini-(?:(?:pro|ultra)(?:-vision)?|exp-\d+|live-2\.5-.+'
    r'|robotics-er-1\.5-.+)'
)


def parse_gemini_major_version(model_name: str) -> int | None:
  """Returns the numeric major version of an extracted Gemini model name."""
  if not model_name.startswith('gemini-'):
    return None

  version_string = model_name[len('gemini-') :].split('-', 1)[0]
  try:
    return int(Version(version_string).major)
  except InvalidVersion:
    return None


def is_gemini_major_or_newer(model_name: str, major: int) -> bool:
  """Whether an extracted model name is Gemini version `major` or later.

  A Gemini name with no version number, such as `gemini-flash-latest`, names a
  current model and counts as later than every numbered version. The
  unnumbered names that predate Gemini 3 do not.

  Args:
    model_name: The model name, without a path or provider prefix.
    major: The lowest Gemini major version that counts.

  Returns:
    True if the model is that Gemini version or later, False otherwise.
  """
  version = parse_gemini_major_version(model_name)
  if version is not None:
    return version >= major
  return (
      re.match(r'gemini-[a-z]', model_name) is not None
      and _PRE_GEMINI_3_UNNUMBERED_NAME.fullmatch(model_name) is None
  )
