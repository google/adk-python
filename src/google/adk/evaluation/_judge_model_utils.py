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

"""Internal helpers for judge-model resolution and criterion coercion."""

from __future__ import annotations

from typing import TypeVar

from ..models.base_llm import BaseLlm
from .eval_metrics import BaseCriterion

_CriterionT = TypeVar("_CriterionT", bound=BaseCriterion)


def coerce_criterion(
    criterion: BaseCriterion,
    criterion_type: type[_CriterionT],
) -> _CriterionT:
  """Returns an isolated `criterion_type` copy while preserving live `BaseLlm`s.

  Calling `criterion.model_dump()` before `criterion_type.model_validate(...)`
  serializes pre-configured `BaseLlm` instances in
  `judge_model_options.judge_model` down to their string model name. Validating
  live fields directly and deep-copying the validated result (where
  `JudgeModelOptions` keeps a live `BaseLlm` shared) preserves evaluator
  isolation and Python `BaseLlm` instances while validating JSON-loaded
  `BaseCriterion` payloads as before.

  Args:
    criterion: The criterion instance attached to an `EvalMetric`.
    criterion_type: The concrete `BaseCriterion` subclass required by the
      evaluator.

  Returns:
    A validated, isolated copy of `criterion` as `criterion_type`.
  """
  if isinstance(criterion, criterion_type):
    return criterion.model_copy(deep=True)
  data: dict[str, object] = (
      dict(criterion.model_extra) if criterion.model_extra else {}
  )
  for field_name, field_info in type(criterion).model_fields.items():
    for info in (field_info, criterion_type.model_fields.get(field_name)):
      if info is None:
        continue
      if info.alias:
        data.pop(info.alias, None)
      if isinstance(info.validation_alias, str):
        data.pop(info.validation_alias, None)
    data[field_name] = getattr(criterion, field_name)
  return criterion_type.model_validate(data).model_copy(deep=True)


def get_judge_model_name(judge_model: str | BaseLlm) -> str:
  """Returns the string model name for a judge model ID or BaseLlm instance."""
  if isinstance(judge_model, BaseLlm):
    return judge_model.model
  return judge_model
