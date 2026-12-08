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

from __future__ import annotations

import functools
from typing import Any
from typing import Callable
from typing import cast
from typing import TypeVar

import pydantic

from ._feature_registry import _feature_display_name
from ._feature_registry import _get_feature_config
from ._feature_registry import _register_feature
from ._feature_registry import FeatureConfig
from ._feature_registry import FeatureName
from ._feature_registry import FeatureStage
from ._feature_registry import is_feature_enabled

T = TypeVar("T", bound=Callable[..., object])

# The public decorator for each stage, as callers spell it.
_DECORATOR_NAMES: dict[FeatureStage, str] = {
    FeatureStage.WIP: "working_in_progress",
    FeatureStage.EXPERIMENTAL: "experimental",
    FeatureStage.STABLE: "stable",
}

# Set on every model_post_init wrapper this module installs, holding the
# feature check it runs, so that one decorator never wraps the same
# model_post_init twice (e.g. a subclass that inherits the wrapper).
_GATE_ATTR = "_adk_feature_gate"


def _is_gated_by(func: object, check: Callable[[], None]) -> bool:
  """Reports whether `func`, or a function it wraps, already runs `check`."""
  while func is not None:
    if getattr(func, _GATE_ATTR, None) is check:
      return True
    func = getattr(func, "__wrapped__", None)
  return False


def _wrap_model_post_init(
    model: type[pydantic.BaseModel], check: Callable[[], None]
) -> None:
  """Runs `check` at the start of `model.model_post_init`."""
  original = model.model_post_init
  if _is_gated_by(original, check):
    return
  # When `model` only inherits model_post_init, the wrapper must not pin the
  # inherited one: in `class C(model, Mixin)` that would skip Mixin's. Defer
  # to the instance's MRO past `model` instead, as the missing method would.
  defined_here = "model_post_init" in model.__dict__

  @functools.wraps(original)
  def model_post_init(
      self: pydantic.BaseModel, *args: Any, **kwargs: Any
  ) -> None:
    check()
    if defined_here:
      original(self, *args, **kwargs)
    else:
      cast(Any, super(model, self)).model_post_init(*args, **kwargs)
    # `model_construct` leaves `__pydantic_private__` unset for a class that
    # has a post-init hook, expecting the hook to set it the way pydantic's
    # private-attribute initializer does. Without this, an instance built by
    # `model_construct` on a gated model that has no private attributes cannot
    # be pickled.
    if not hasattr(self, "__pydantic_private__"):
      object.__setattr__(self, "__pydantic_private__", None)

  setattr(model_post_init, _GATE_ATTR, check)
  model.model_post_init = model_post_init  # type: ignore[method-assign]


def _gate_pydantic_model(
    model: type[pydantic.BaseModel], check: Callable[[], None]
) -> None:
  """Gates building `model` from data, not only calling its constructor.

  `model_validate`, `model_validate_json` and validating a parent model with
  this one as a field allocate the instance inside pydantic-core and never
  call `__init__`, so wrapping `__init__` would leave them ungated. Every
  route that builds an instance, `__init__` and `model_construct` included,
  ends in `model_post_init`, so the check goes there instead. Copies made with
  `model_copy`, `copy` or pickle are not checked again.

  Because the check runs once the instance is validated, field and model
  validators, default factories and any code in a custom `__init__` before
  `super().__init__()` run first, and invalid input reports a
  `ValidationError` before the flag is consulted. A disabled model that is one
  member of a `Union` field raises even when the input matches another member,
  because smart-mode unions validate every member. Decorate a model where it
  is defined: subclasses and generic parametrizations that already exist when
  the decorator runs are not gated.

  Args:
    model: The decorated model class.
    check: Raises `RuntimeError` when the feature is disabled.
  """
  _wrap_model_post_init(model, check)
  # Pydantic decides when the class is created whether its validator calls
  # model_post_init at all, and skips it for a class that does not override
  # the method. Replacing the method afterwards is not enough on its own: the
  # validator has to be rebuilt to start calling it. A class whose schema is
  # not built yet (deferred, or waiting on a forward reference) reads this
  # attribute when it is built.
  if model.__pydantic_post_init__ is None:
    model.__pydantic_post_init__ = "model_post_init"
    if model.__pydantic_complete__:
      model.model_rebuild(force=True)

  # A subclass can replace the gated model_post_init, by overriding it without
  # calling super() or by inheriting it from a mixin listed first, so wrap
  # each subclass's effective model_post_init as the subclass is created; an
  # already gated one is left alone. Like any `__pydantic_init_subclass__`,
  # this relies on subclasses that define their own hook calling super(). Each
  # override that calls super() adds one more check, which is harmless.
  own_hook = model.__dict__.get("__pydantic_init_subclass__")

  def __pydantic_init_subclass__(
      subclass: type[pydantic.BaseModel], /, **kwargs: Any
  ) -> None:
    if own_hook is not None:
      # Bound to the subclass the way pydantic would bind it, so that a
      # classmethod and a staticmethod hook both work.
      own_hook.__get__(None, subclass)(**kwargs)
    else:
      # Continue along the subclass's MRO, not `model`'s, so that hooks on
      # other bases of the subclass still run.
      cast(Any, super(model, subclass)).__pydantic_init_subclass__(**kwargs)
    _wrap_model_post_init(subclass, check)

  setattr(
      model,
      "__pydantic_init_subclass__",
      classmethod(__pydantic_init_subclass__),
  )


def _make_feature_decorator(
    *,
    feature_name: FeatureName,
    feature_stage: FeatureStage,
    default_on: bool = False,
) -> Callable[[T], T]:
  """Decorator for experimental features.

  Args:
    feature_name: The name of the feature to decorate.
    feature_stage: The stage of the feature.
    default_on: Whether the feature is enabled by default.

  Returns:
    A decorator that checks if the feature is enabled and raises an error if
    not.

  Raises:
    TypeError: If `feature_name` is not a string. This catches the decorator
      being applied bare (`@experimental` instead of
      `@experimental(FeatureName.X)`), which would otherwise register the
      decorated class or function itself as a feature name and silently
      replace it with the inner decorator.
  """
  if not isinstance(feature_name, str):
    decorator_name = _DECORATOR_NAMES[feature_stage]
    raise TypeError(
        f"@{decorator_name} from google.adk.features takes a FeatureName, e.g."
        f" @{decorator_name}(FeatureName.MY_FEATURE); got"
        f" {type(feature_name).__name__} {feature_name!r}. Did you apply it"
        " without arguments?"
    )
  config = _get_feature_config(feature_name)
  if config is None:
    config = FeatureConfig(feature_stage, default_on=default_on)
    _register_feature(feature_name, config)

  display_name = _feature_display_name(feature_name)
  if config.stage != feature_stage:
    raise ValueError(
        f"Feature '{display_name}' is being defined with stage"
        f" '{feature_stage}', but it was previously registered with stage"
        f" '{config.stage}'. Please ensure the feature is consistently defined."
    )

  def decorator(obj: T) -> T:
    def check_feature_enabled() -> None:
      if not is_feature_enabled(feature_name):
        raise RuntimeError(f"Feature {display_name} is not enabled.")

    if isinstance(obj, type) and issubclass(obj, pydantic.BaseModel):
      _gate_pydantic_model(obj, check_feature_enabled)
      return obj
    if isinstance(obj, type):  # decorating a class
      original_init = cast(Callable[..., None], getattr(obj, "__init__"))

      @functools.wraps(original_init)
      def new_init(*args: object, **kwargs: object) -> None:
        check_feature_enabled()
        original_init(*args, **kwargs)

      setattr(obj, "__init__", new_init)
      return obj
    if callable(obj):  # decorating a function

      @functools.wraps(obj)
      def wrapper(*args: object, **kwargs: object) -> object:
        check_feature_enabled()
        return obj(*args, **kwargs)

      return cast(T, wrapper)

    raise TypeError(
        f"@{_DECORATOR_NAMES[feature_stage]} can only be applied to classes or"
        " callable objects"
    )

  return decorator


def working_in_progress(feature_name: FeatureName) -> Callable[[T], T]:
  """Decorator for working in progress features."""
  return _make_feature_decorator(
      feature_name=feature_name,
      feature_stage=FeatureStage.WIP,
      default_on=False,
  )


def experimental(feature_name: FeatureName) -> Callable[[T], T]:
  """Decorator for experimental features."""
  return _make_feature_decorator(
      feature_name=feature_name,
      feature_stage=FeatureStage.EXPERIMENTAL,
      default_on=False,
  )


def stable(feature_name: FeatureName) -> Callable[[T], T]:
  """Decorator for stable features."""
  return _make_feature_decorator(
      feature_name=feature_name,
      feature_stage=FeatureStage.STABLE,
      default_on=True,
  )
