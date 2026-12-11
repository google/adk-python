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
"""Tests for a2a_experimental decorator and warning suppression."""

import importlib
import warnings

from google.adk.a2a import experimental
from google.adk.a2a.experimental import a2a_experimental
import pytest

# Applying the deprecated decorator warns. Only
# test_a2a_experimental_warns_deprecation_when_applied looks at that warning.
pytestmark = pytest.mark.filterwarnings(
    "ignore:a2a_experimental is deprecated:DeprecationWarning"
)


@pytest.fixture(autouse=True)
def clear_suppression_env_vars(monkeypatch):
  monkeypatch.delenv(
      "ADK_SUPPRESS_EXPERIMENTAL_FEATURE_WARNINGS", raising=False
  )
  monkeypatch.delenv(
      "ADK_SUPPRESS_A2A_EXPERIMENTAL_FEATURE_WARNINGS", raising=False
  )


def test_a2a_experimental_class_warns_by_default():
  """Classes decorated with @a2a_experimental warn when instantiated."""

  @a2a_experimental
  class A2aExperimentalClass:

    def run(self):
      return "running"

  with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    feature = A2aExperimentalClass()
    assert feature.run() == "running"
    assert len(w) == 1
    assert "[EXPERIMENTAL] A2aExperimentalClass:" in str(w[0].message)


def test_a2a_experimental_function_warns_by_default():
  """Functions decorated with @a2a_experimental warn when called."""

  @a2a_experimental
  def a2a_experimental_function():
    return "running fn"

  with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    assert a2a_experimental_function() == "running fn"
    assert len(w) == 1
    assert "[EXPERIMENTAL] a2a_experimental_function:" in str(w[0].message)


def test_a2a_experimental_warning_suppressed_by_general_env_var(monkeypatch):
  """General suppression env var silences @a2a_experimental warnings."""

  @a2a_experimental
  class GeneralSuppressedA2aClass:

    def run(self):
      return "running"

  @a2a_experimental
  def general_suppressed_a2a_function():
    return "running fn"

  monkeypatch.setenv("ADK_SUPPRESS_EXPERIMENTAL_FEATURE_WARNINGS", "yes")

  with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    feature = GeneralSuppressedA2aClass()
    assert feature.run() == "running"
    assert general_suppressed_a2a_function() == "running fn"
    assert not w


def test_a2a_experimental_warning_suppressed_by_a2a_env_var(monkeypatch):
  """A2A-specific suppression env var silences @a2a_experimental warnings."""

  @a2a_experimental
  class A2aSuppressedClass:

    def run(self):
      return "running"

  @a2a_experimental
  def a2a_suppressed_function():
    return "running fn"

  monkeypatch.setenv("ADK_SUPPRESS_A2A_EXPERIMENTAL_FEATURE_WARNINGS", "on")

  with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    feature = A2aSuppressedClass()
    assert feature.run() == "running"
    assert a2a_suppressed_function() == "running fn"
    assert not w


def test_a2a_experimental_default_message():
  """Without a message, the warning uses the generic A2A default."""

  @a2a_experimental
  class DefaultMessageA2aClass:
    pass

  with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    DefaultMessageA2aClass()
    assert len(w) == 1
    assert w[0].category is UserWarning
    assert str(w[0].message) == (
        "[EXPERIMENTAL] DefaultMessageA2aClass: This A2A feature is"
        " experimental and may change or be removed in future versions"
        " without notice."
    )


def test_a2a_experimental_empty_parens_uses_default_message():
  """`@a2a_experimental()` warns with the same default as the bare form."""

  @a2a_experimental()
  def empty_parens_default_a2a_function():
    return "running fn"

  with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    assert empty_parens_default_a2a_function() == "running fn"
    assert len(w) == 1
    assert str(w[0].message) == (
        "[EXPERIMENTAL] empty_parens_default_a2a_function: This A2A feature"
        " is experimental and may change or be removed in future versions"
        " without notice."
    )


def test_a2a_experimental_custom_message():
  """A message passed to the decorator replaces the default one."""

  @a2a_experimental("Custom A2A experimental message.")
  def custom_message_used_a2a_function():
    return "running fn"

  with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    assert custom_message_used_a2a_function() == "running fn"
    assert len(w) == 1
    assert str(w[0].message) == (
        "[EXPERIMENTAL] custom_message_used_a2a_function: Custom A2A"
        " experimental message."
    )


def test_a2a_experimental_warns_deprecation_when_applied(monkeypatch):
  """Each application warns at the caller; suppression vars do not hide it."""
  monkeypatch.setenv("ADK_SUPPRESS_EXPERIMENTAL_FEATURE_WARNINGS", "true")
  monkeypatch.setenv("ADK_SUPPRESS_A2A_EXPERIMENTAL_FEATURE_WARNINGS", "true")

  with pytest.warns(DeprecationWarning) as record:

    @a2a_experimental
    class BareA2aClass:
      pass

    @a2a_experimental()
    def empty_parens_a2a_function():
      pass

    @a2a_experimental("Custom A2A experimental message.")
    def custom_message_a2a_function():
      pass

  assert [str(w.message) for w in record] == [
      "a2a_experimental is deprecated and will be removed in a future"
      " release. Remove it, or gate an ADK feature with"
      " experimental(FeatureName.X) from google.adk.features."
  ] * 3
  assert all(w.category is DeprecationWarning for w in record)
  assert all(w.filename == __file__ for w in record)


def test_importing_the_module_does_not_warn():
  """Importing the module does not warn; only applying the decorator does."""

  with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    importlib.reload(experimental)
  assert not w
