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

"""Deprecated A2A-specific experimental decorator."""

from __future__ import annotations

from google.adk.utils.feature_decorator import _make_feature_decorator
from typing_extensions import deprecated

a2a_experimental = deprecated(
    "a2a_experimental is deprecated and will be removed in a future release."
    " Remove it, or gate an ADK feature with experimental(FeatureName.X)"
    " from google.adk.features."
)(
    _make_feature_decorator(
        label="EXPERIMENTAL",
        default_message=(
            "This A2A feature is experimental and may change or be removed in"
            " future versions without notice."
        ),
        bypass_env_var="ADK_SUPPRESS_A2A_EXPERIMENTAL_FEATURE_WARNINGS",
    )
)
"""Mark a class or function as an experimental A2A feature.

.. deprecated::
  `a2a_experimental` is deprecated and will be removed in a future release.
  Applying it emits a `DeprecationWarning`. Remove it, or gate an ADK feature
  with `experimental(FeatureName.X)` from `google.adk.features`.

Instantiating a decorated class or calling a decorated function warns once
with `[EXPERIMENTAL] <name>: <message>` (a `UserWarning`). Set
`ADK_SUPPRESS_A2A_EXPERIMENTAL_FEATURE_WARNINGS=true` or
`ADK_SUPPRESS_EXPERIMENTAL_FEATURE_WARNINGS=true` to silence that warning; the
deprecation warning is not affected.

Sample usage:

```
# Use with default A2A experimental message
@a2a_experimental
class A2AExperimentalClass:
  pass

# Use with custom message (overrides default A2A message)
@a2a_experimental("Custom A2A experimental message.")
def a2a_experimental_function():
  pass

# Use with empty parentheses (same as default A2A message)
@a2a_experimental()
class AnotherA2AClass:
  pass
```
"""
