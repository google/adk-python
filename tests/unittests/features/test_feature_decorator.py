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

import os
import pickle
from typing import Generic
from typing import TypeVar
import warnings

from google.adk.features import _feature_decorator
from google.adk.features import _feature_registry
from google.adk.features._feature_decorator import experimental
from google.adk.features._feature_decorator import stable
from google.adk.features._feature_decorator import working_in_progress
from google.adk.features._feature_registry import _FEATURE_REGISTRY
from google.adk.features._feature_registry import _get_feature_config
from google.adk.features._feature_registry import _register_feature
from google.adk.features._feature_registry import _WARNED_FEATURES
from google.adk.features._feature_registry import FeatureConfig
from google.adk.features._feature_registry import FeatureName
from google.adk.features._feature_registry import FeatureStage
from google.adk.features._feature_registry import temporary_feature_override
import pydantic
import pytest


@working_in_progress("WIP_CLASS")
class IncompleteFeature:

  def run(self):
    return "running"


@working_in_progress("WIP_FUNCTION")
def wip_function():
  return "executing"


@experimental("EXPERIMENTAL_CLASS")
class ExperimentalClass:

  def run(self):
    return "running"


@experimental("EXPERIMENTAL_FUNCTION")
def experimental_function():
  return "executing"


@stable("STABLE_CLASS")
class StableClass:

  def run(self):
    return "running"


@stable("STABLE_FUNCTION")
def stable_function():
  return "executing"


@pytest.fixture(autouse=True)
def reset_env_and_registry(monkeypatch):
  """Reset environment variables and registry before each test."""
  # Clean up environment variables
  for key in list(os.environ.keys()):
    if (
        key.startswith("ADK_ENABLE_")
        or key.startswith("ADK_DISABLE_")
        or key == "ADK_SUPPRESS_EXPERIMENTAL_FEATURE_WARNINGS"
    ):
      monkeypatch.delenv(key, raising=False)

  # Add an existing feature to the registry
  _register_feature(
      "ENABLED_EXPERIMENTAL_FEATURE",
      FeatureConfig(FeatureStage.EXPERIMENTAL, default_on=True),
  )

  _register_feature(
      "EXPERIMENTAL_FUNCTION",
      FeatureConfig(FeatureStage.EXPERIMENTAL, default_on=True),
  )


def test_working_in_progress_stage_mismatch():
  """Test that working_in_progress is used with a non-WIP stage."""
  try:

    @working_in_progress("ENABLED_EXPERIMENTAL_FEATURE")
    def unused_function():  # pylint: disable=unused-variable
      return "unused"

    assert False, "Expected ValueError to be raised."
  except ValueError as e:
    assert (
        "Feature 'ENABLED_EXPERIMENTAL_FEATURE' is being defined with stage"
        " 'FeatureStage.WIP', but it was previously registered with stage"
        " 'FeatureStage.EXPERIMENTAL'."
        in str(e)
    )


def test_working_in_progress_class_raises_error():
  """Test that WIP class raises RuntimeError by default."""

  try:
    IncompleteFeature()
    assert False, "Expected RuntimeError to be raised."
  except RuntimeError as e:
    assert "Feature WIP_CLASS is not enabled." in str(e)


def test_working_in_progress_class_bypass_with_env_var(monkeypatch):
  """Test that WIP class can be bypassed with env var."""

  monkeypatch.setenv("ADK_ENABLE_WIP_CLASS", "true")

  with warnings.catch_warnings(record=True) as w:
    feature = IncompleteFeature()
    feature.run()
    assert len(w) == 1
    assert "[WIP] feature WIP_CLASS is enabled." in str(w[0].message)


def test_working_in_progress_function_raises_error():
  """Test that WIP function raises RuntimeError by default."""

  try:
    wip_function()
    assert False, "Expected RuntimeError to be raised."
  except RuntimeError as e:
    assert "Feature WIP_FUNCTION is not enabled." in str(e)


def test_working_in_progress_function_bypass_with_env_var(monkeypatch):
  """Test that WIP function can be bypassed with env var."""

  monkeypatch.setenv("ADK_ENABLE_WIP_FUNCTION", "true")

  with warnings.catch_warnings(record=True) as w:
    wip_function()
    assert len(w) == 1
    assert "[WIP] feature WIP_FUNCTION is enabled." in str(w[0].message)


def test_disabled_experimental_class_raises_error():
  """Test that disabled experimental class raises RuntimeError by default."""

  try:
    ExperimentalClass()
    assert False, "Expected RuntimeError to be raised."
  except RuntimeError as e:
    assert "Feature EXPERIMENTAL_CLASS is not enabled." in str(e)


def test_disabled_experimental_class_bypass_with_env_var(monkeypatch):
  """Test that disabled experimental class can be bypassed with env var."""

  monkeypatch.setenv("ADK_ENABLE_EXPERIMENTAL_CLASS", "true")

  with warnings.catch_warnings(record=True) as w:
    feature = ExperimentalClass()
    feature.run()
    assert len(w) == 1
    assert "[EXPERIMENTAL] feature EXPERIMENTAL_CLASS is enabled." in str(
        w[0].message
    )


def test_enabled_experimental_function_does_not_raise_error():
  """Test that enabled experimental function does not raise error."""

  with warnings.catch_warnings(record=True) as w:
    experimental_function()
    assert len(w) == 1
    assert "[EXPERIMENTAL] feature EXPERIMENTAL_FUNCTION is enabled." in str(
        w[0].message
    )


def test_enabled_experimental_function_disabled_by_env_var(monkeypatch):
  """Test that enabled experimental function can be disabled by env var."""

  monkeypatch.setenv("ADK_DISABLE_EXPERIMENTAL_FUNCTION", "true")

  try:
    experimental_function()
    assert False, "Expected RuntimeError to be raised."
  except RuntimeError as e:
    assert "Feature EXPERIMENTAL_FUNCTION is not enabled." in str(e)


def test_stable_class_does_not_raise_error_or_warn():
  """Test that stable class does not raise error or warn."""

  with warnings.catch_warnings(record=True) as w:
    StableClass().run()
    assert not w


def test_stable_function_does_not_raise_error_or_warn():
  """Test that stable function does not raise error or warn."""

  with warnings.catch_warnings(record=True) as w:
    stable_function()
    assert not w


@pytest.mark.parametrize(
    "decorator", [experimental, working_in_progress, stable]
)
def test_bare_decorator_on_class_raises_type_error(decorator):
  """Applying the decorator without a FeatureName must fail at decoration."""
  registry_before = dict(_FEATURE_REGISTRY)

  with pytest.raises(TypeError, match="Did you apply it without arguments"):

    @decorator
    class Unused:  # pylint: disable=unused-variable
      pass

  assert _FEATURE_REGISTRY == registry_before


@pytest.mark.parametrize(
    "decorator", [experimental, working_in_progress, stable]
)
def test_bare_decorator_on_function_raises_type_error(decorator):
  """Applying the decorator without a FeatureName must fail at decoration."""
  with pytest.raises(TypeError, match="takes a FeatureName"):

    @decorator
    def unused():  # pylint: disable=unused-variable
      pass


def test_bare_decorator_error_names_the_decorator_that_was_misused():
  with pytest.raises(
      TypeError, match="@working_in_progress from google.adk.features takes a"
  ):

    @working_in_progress
    def unused():  # pylint: disable=unused-variable
      pass


@pytest.fixture
def real_experimental_feature():
  """A public FeatureName currently at the experimental stage.

  Picked at test time so that graduating any one feature does not break this
  file, and its warned-once state is restored afterwards.
  """
  feature = next(
      (
          name
          for name in FeatureName
          if _get_feature_config(name).stage == FeatureStage.EXPERIMENTAL
      ),
      None,
  )
  if feature is None:
    pytest.skip("No FeatureName is at the experimental stage.")
  already_warned = feature in _WARNED_FEATURES
  _WARNED_FEATURES.discard(feature)
  yield feature
  if already_warned:
    _WARNED_FEATURES.add(feature)
  else:
    _WARNED_FEATURES.discard(feature)


def test_disabled_real_feature_error_names_the_bare_flag(
    real_experimental_feature,
):
  """Messages name a FeatureName as in ADK_ENABLE_<NAME>, not FeatureName.X."""

  @experimental(real_experimental_feature)
  def gated():
    return "executing"

  with temporary_feature_override(real_experimental_feature, False):
    with pytest.raises(RuntimeError) as excinfo:
      gated()

  assert (
      str(excinfo.value)
      == f"Feature {real_experimental_feature.value} is not enabled."
  )


def test_enabled_real_feature_warning_names_the_bare_flag(
    real_experimental_feature,
):
  """Messages name a FeatureName as in ADK_ENABLE_<NAME>, not FeatureName.X."""

  @experimental(real_experimental_feature)
  def gated():
    return "executing"

  with temporary_feature_override(real_experimental_feature, True):
    with warnings.catch_warnings(record=True) as w:
      warnings.simplefilter("always")
      gated()

  assert [str(warning.message) for warning in w] == [
      f"[EXPERIMENTAL] feature {real_experimental_feature.value} is enabled."
  ]


# Pydantic models: model_validate and nested validation never call __init__,
# so the gate has to hold on every construction route, not just the
# constructor.


@pytest.fixture
def fresh_warned_features(monkeypatch):
  """Gives the test its own warn-once state, so warnings do not leak."""
  monkeypatch.setattr(_feature_registry, "_WARNED_FEATURES", set())


@pytest.fixture
def wip_flag(monkeypatch, fresh_warned_features):
  """Registers default-off WIP flags for one test only."""

  def register(name):
    monkeypatch.setitem(
        _FEATURE_REGISTRY,
        name,
        FeatureConfig(FeatureStage.WIP, default_on=False),
    )
    return name

  return register


_CONSTRUCTION_ROUTES = {
    "constructor": lambda model: model(x=1),
    "model_validate": lambda model: model.model_validate({"x": 1}),
    "model_validate_json": lambda model: model.model_validate_json('{"x": 1}'),
    "model_validate_strings": lambda model: model.model_validate_strings(
        {"x": "1"}
    ),
    "model_construct": lambda model: model.model_construct(x=1),
}


@pytest.mark.parametrize(
    "build", _CONSTRUCTION_ROUTES.values(), ids=_CONSTRUCTION_ROUTES.keys()
)
def test_disabled_pydantic_model_is_gated_on_every_route(build, wip_flag):

  @working_in_progress(wip_flag("PYDANTIC_ROUTES"))
  class Gated(pydantic.BaseModel):
    x: int = 0

  with pytest.raises(RuntimeError, match="Feature PYDANTIC_ROUTES is not"):
    build(Gated)


def test_disabled_pydantic_model_is_gated_as_a_nested_field(wip_flag):

  @working_in_progress(wip_flag("PYDANTIC_NESTED"))
  class Gated(pydantic.BaseModel):
    x: int = 0

  class Parent(pydantic.BaseModel):
    child: Gated

  with pytest.raises(RuntimeError, match="Feature PYDANTIC_NESTED is not"):
    Parent.model_validate({"child": {"x": 1}})


def test_enabled_pydantic_model_validates_and_warns_once(wip_flag, monkeypatch):
  monkeypatch.setenv("ADK_ENABLE_PYDANTIC_ENABLED", "true")

  @working_in_progress(wip_flag("PYDANTIC_ENABLED"))
  class Gated(pydantic.BaseModel):
    x: int = 0

  with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    first = Gated.model_validate({"x": 1})
    second = Gated(x=2)

  assert (first.x, second.x) == (1, 2)
  assert [str(warning.message) for warning in w] == [
      "[WIP] feature PYDANTIC_ENABLED is enabled."
  ]


def test_pydantic_model_checks_the_flag_once_per_construction(
    wip_flag, monkeypatch
):
  checked = []

  def fake_is_feature_enabled(name):
    checked.append(name)
    return True

  monkeypatch.setattr(
      _feature_decorator, "is_feature_enabled", fake_is_feature_enabled
  )

  @working_in_progress(wip_flag("PYDANTIC_ONCE"))
  class Gated(pydantic.BaseModel):
    x: int = 0

  Gated(x=1)
  Gated.model_validate({"x": 1})

  assert checked == ["PYDANTIC_ONCE", "PYDANTIC_ONCE"]


def test_pydantic_model_keeps_its_own_post_init_and_private_attributes(
    wip_flag, monkeypatch
):

  @working_in_progress(wip_flag("PYDANTIC_OWN_POST_INIT"))
  class Gated(pydantic.BaseModel):
    x: int = 0
    _seen: list[str] = pydantic.PrivateAttr(default_factory=list)

    def model_post_init(self, context, /):
      self._seen.append("post_init")

  with pytest.raises(RuntimeError, match="PYDANTIC_OWN_POST_INIT"):
    Gated.model_validate({"x": 1})

  monkeypatch.setenv("ADK_ENABLE_PYDANTIC_OWN_POST_INIT", "true")
  with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    assert Gated.model_validate({"x": 1})._seen == ["post_init"]


def test_pydantic_model_with_deferred_schema_is_gated(wip_flag):

  @working_in_progress(wip_flag("PYDANTIC_DEFERRED"))
  class Gated(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(defer_build=True)
    x: int = 0

  with pytest.raises(RuntimeError, match="PYDANTIC_DEFERRED"):
    Gated.model_validate({"x": 1})


def test_disabled_pydantic_root_model_is_gated(wip_flag):

  @working_in_progress(wip_flag("PYDANTIC_ROOT"))
  class Gated(pydantic.RootModel[int]):
    pass

  with pytest.raises(RuntimeError, match="PYDANTIC_ROOT"):
    Gated.model_validate(1)


def test_subclass_of_gated_pydantic_model_is_gated(wip_flag):

  @working_in_progress(wip_flag("PYDANTIC_SUBCLASS"))
  class Gated(pydantic.BaseModel):
    x: int = 0

  class Child(Gated):
    y: int = 0

  with pytest.raises(RuntimeError, match="PYDANTIC_SUBCLASS"):
    Child.model_validate({"x": 1})


def test_parametrized_generic_gated_pydantic_model_is_gated(wip_flag):
  ItemT = TypeVar("ItemT")

  @working_in_progress(wip_flag("PYDANTIC_GENERIC"))
  class Gated(pydantic.BaseModel, Generic[ItemT]):
    x: ItemT

  with pytest.raises(RuntimeError, match="PYDANTIC_GENERIC"):
    Gated[int].model_validate({"x": 1})


def test_subclass_overriding_post_init_without_super_is_still_gated(
    wip_flag, monkeypatch
):

  @working_in_progress(wip_flag("PYDANTIC_OVERRIDE"))
  class Gated(pydantic.BaseModel):
    x: int = 0

  class Child(Gated):
    seen: bool = False

    def model_post_init(self, context, /):
      self.seen = True

  with pytest.raises(RuntimeError, match="PYDANTIC_OVERRIDE"):
    Child.model_validate({"x": 1})

  monkeypatch.setenv("ADK_ENABLE_PYDANTIC_OVERRIDE", "true")
  with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    assert Child.model_validate({"x": 1}).seen


def test_gated_pydantic_model_still_runs_its_own_init_subclass_hook(wip_flag):
  hooked = []

  @working_in_progress(wip_flag("PYDANTIC_HOOK"))
  class Gated(pydantic.BaseModel):
    x: int = 0

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs):
      super().__pydantic_init_subclass__(**kwargs)
      hooked.append(cls.__name__)

  class Child(Gated):
    pass

  assert hooked == ["Child"]
  with pytest.raises(RuntimeError, match="PYDANTIC_HOOK"):
    Child.model_validate({"x": 1})


def test_gates_stacked_on_one_pydantic_model_all_hold_for_a_subclass(
    wip_flag, monkeypatch
):
  monkeypatch.setenv("ADK_ENABLE_PYDANTIC_OUTER", "true")

  @working_in_progress(wip_flag("PYDANTIC_OUTER"))
  @working_in_progress(wip_flag("PYDANTIC_INNER"))
  class Gated(pydantic.BaseModel):
    x: int = 0

  class Child(Gated):

    def model_post_init(self, context, /):
      pass

  with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    with pytest.raises(RuntimeError, match="PYDANTIC_INNER"):
      Child.model_validate({"x": 1})


def test_gated_pydantic_model_accepts_a_staticmethod_init_subclass_hook(
    wip_flag,
):
  hooked = []

  @working_in_progress(wip_flag("PYDANTIC_STATIC_HOOK"))
  class Gated(pydantic.BaseModel):
    x: int = 0

    @staticmethod
    def __pydantic_init_subclass__(**kwargs):
      hooked.append(kwargs)

  class Child(Gated):
    pass

  assert hooked == [{}]
  with pytest.raises(RuntimeError, match="PYDANTIC_STATIC_HOOK"):
    Child.model_validate({"x": 1})


def test_gated_pydantic_model_keeps_init_subclass_hooks_of_other_bases(
    wip_flag,
):
  hooked = []

  class Mixin(pydantic.BaseModel):

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs):
      super().__pydantic_init_subclass__(**kwargs)
      hooked.append(cls.__name__)

  @working_in_progress(wip_flag("PYDANTIC_MRO_HOOK"))
  class Gated(pydantic.BaseModel):
    x: int = 0

  class Child(Gated, Mixin):
    pass

  assert hooked == ["Child"]


def test_mixin_listed_before_gated_model_cannot_drop_the_gate(wip_flag):

  class Mixin(pydantic.BaseModel):

    def model_post_init(self, context, /):
      pass

  @working_in_progress(wip_flag("PYDANTIC_MIXIN_FIRST"))
  class Gated(pydantic.BaseModel):
    x: int = 0

  class Child(Mixin, Gated):
    pass

  with pytest.raises(RuntimeError, match="PYDANTIC_MIXIN_FIRST"):
    Child.model_validate({"x": 1})


def test_subclass_of_two_gated_models_checks_both(wip_flag, monkeypatch):
  monkeypatch.setenv("ADK_ENABLE_PYDANTIC_FIRST_BASE", "true")

  @working_in_progress(wip_flag("PYDANTIC_FIRST_BASE"))
  class First(pydantic.BaseModel):
    x: int = 0

  @working_in_progress(wip_flag("PYDANTIC_SECOND_BASE"))
  class Second(pydantic.BaseModel):
    y: int = 0

  class Child(First, Second):

    def model_post_init(self, context, /):
      pass

  with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    with pytest.raises(RuntimeError, match="PYDANTIC_SECOND_BASE"):
      Child.model_validate({})


@working_in_progress("PYDANTIC_CONSTRUCT")
class _PicklableGatedModel(pydantic.BaseModel):
  """Module-level, because pickle finds the class by its qualified name."""

  x: int = 0


def test_enabled_pydantic_model_built_by_model_construct_pickles(monkeypatch):
  monkeypatch.setenv("ADK_ENABLE_PYDANTIC_CONSTRUCT", "true")

  with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    built = _PicklableGatedModel.model_construct(x=1)
    restored = pickle.loads(pickle.dumps(built))

  assert restored == built


def test_loading_saved_data_that_holds_a_disabled_gated_model_raises(
    wip_flag, monkeypatch
):
  """Data saved while a feature was on fails to load once it is turned off."""
  monkeypatch.setenv("ADK_ENABLE_PYDANTIC_SAVED", "true")

  @working_in_progress(wip_flag("PYDANTIC_SAVED"))
  class Gated(pydantic.BaseModel):
    x: int = 0

  class Record(pydantic.BaseModel):
    items: dict[str, Gated]

  with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    saved = Record(items={"a": Gated(x=1)}).model_dump_json()

  monkeypatch.delenv("ADK_ENABLE_PYDANTIC_SAVED")
  with pytest.raises(RuntimeError, match="Feature PYDANTIC_SAVED is not"):
    Record.model_validate_json(saved)


def test_gated_pydantic_model_keeps_post_init_of_bases_listed_after_it(
    wip_flag, monkeypatch
):
  monkeypatch.setenv("ADK_ENABLE_PYDANTIC_LATER_BASE", "true")

  @working_in_progress(wip_flag("PYDANTIC_LATER_BASE"))
  class Gated(pydantic.BaseModel):
    x: int = 0

  class Stamped(pydantic.BaseModel):
    stamped: bool = False

    def model_post_init(self, context, /):
      self.stamped = True

  class Child(Gated, Stamped):
    pass

  class Grandchild(Child):
    pass

  with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    assert Child(x=1).stamped
    assert Child.model_validate({"x": 1}).stamped
    assert Grandchild.model_validate({"x": 1}).stamped

  monkeypatch.delenv("ADK_ENABLE_PYDANTIC_LATER_BASE")
  with pytest.raises(RuntimeError, match="PYDANTIC_LATER_BASE"):
    Child.model_validate({"x": 1})
