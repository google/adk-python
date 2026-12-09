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
  """Validates `criterion` as `criterion_type` while preserving live objects.

  Calling `criterion.model_dump()` before `criterion_type.model_validate(...)`
  serializes pre-configured `BaseLlm` instances in
  `judge_model_options.judge_model` down to their string model name. Reading
  live fields directly keeps Python-constructed `BaseLlm` instances intact
  while validating JSON-loaded `BaseCriterion` payloads as before.

  Args:
    criterion: The criterion instance attached to an `EvalMetric`.
    criterion_type: The concrete `BaseCriterion` subclass required by the
      evaluator.

  Returns:
    A validated instance of `criterion_type`.
  """
  if isinstance(criterion, criterion_type):
    return criterion
  data: dict[str, object] = {
      field_name: getattr(criterion, field_name)
      for field_name in type(criterion).model_fields
  }
  if criterion.model_extra:
    data.update(criterion.model_extra)
  return criterion_type.model_validate(data)


def get_judge_model_name(judge_model: str | BaseLlm) -> str:
  """Returns the string model name for a judge model ID or BaseLlm instance."""
  if isinstance(judge_model, BaseLlm):
    return judge_model.model
  return judge_model
