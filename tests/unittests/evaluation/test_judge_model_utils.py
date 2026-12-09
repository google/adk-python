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

"""Unit tests for internal judge-model and criterion-coercion helpers."""

from __future__ import annotations

from collections.abc import AsyncGenerator

from google.adk.evaluation._judge_model_utils import coerce_criterion
from google.adk.evaluation._judge_model_utils import get_judge_model_name
from google.adk.evaluation.eval_metrics import BaseCriterion
from google.adk.evaluation.eval_metrics import HallucinationsCriterion
from google.adk.evaluation.eval_metrics import JudgeModelOptions
from google.adk.evaluation.eval_metrics import LlmAsAJudgeCriterion
from google.adk.evaluation.eval_metrics import LlmBackedUserSimulatorCriterion
from google.adk.evaluation.eval_metrics import RubricsBasedCriterion
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from pydantic import ValidationError
import pytest


class _StubJudgeLlm(BaseLlm):
  """Minimal BaseLlm stub for judge-model helper unit tests."""

  async def generate_content_async(
      self, llm_request: LlmRequest, stream: bool = False
  ) -> AsyncGenerator[LlmResponse, None]:
    del llm_request, stream
    yield LlmResponse()


def test_coerce_criterion_returns_already_typed_instance_unchanged():
  """An instance already of criterion_type is returned without re-validation."""
  custom_llm = _StubJudgeLlm(model="custom/judge-v1")
  criterion = LlmAsAJudgeCriterion(
      threshold=0.8,
      judge_model_options=JudgeModelOptions(judge_model=custom_llm),
  )

  coerced = coerce_criterion(criterion, LlmAsAJudgeCriterion)

  assert coerced is criterion
  assert coerced.judge_model_options.judge_model is custom_llm


def test_coerce_criterion_handles_camel_case_json_base_criterion():
  """JSON-loaded camelCase BaseCriterion validates into concrete subclasses."""
  raw = BaseCriterion.model_validate_json(
      '{"threshold": 0.75, "includeIntermediateResponsesInFinal": true,'
      ' "judgeModelOptions": {"judgeModel": "gemini-2.5-pro", "numSamples": 2}}'
  )

  coerced = coerce_criterion(raw, LlmAsAJudgeCriterion)

  assert isinstance(coerced, LlmAsAJudgeCriterion)
  assert coerced.threshold == 0.75
  assert coerced.include_intermediate_responses_in_final
  assert coerced.judge_model_options.judge_model == "gemini-2.5-pro"
  assert coerced.judge_model_options.num_samples == 2


@pytest.mark.parametrize(
    ("options_key", "model_key"),
    [
        ("judge_model_options", "judge_model"),
        ("judgeModelOptions", "judgeModel"),
    ],
)
@pytest.mark.parametrize(
    "criterion_type",
    [
        LlmAsAJudgeCriterion,
        RubricsBasedCriterion,
        HallucinationsCriterion,
        LlmBackedUserSimulatorCriterion,
    ],
)
def test_coerce_criterion_preserves_live_base_llm_from_raw_dict(
    options_key, model_key, criterion_type
):
  """Raw-dict judge options on BaseCriterion keep a live BaseLlm intact."""
  custom_llm = _StubJudgeLlm(model="custom/judge-v1")
  raw = BaseCriterion(
      threshold=0.6,
      **{options_key: {model_key: custom_llm, "num_samples": 2}},
  )

  coerced = coerce_criterion(raw, criterion_type)

  assert isinstance(coerced, criterion_type)
  assert coerced.judge_model_options.judge_model is custom_llm
  assert coerced.judge_model_options.num_samples == 2


def test_coerce_criterion_raises_validation_error_on_invalid_payload():
  """Invalid extra fields or wrong-typed payloads raise ValidationError."""
  invalid_options = BaseCriterion(
      threshold=0.5,
      judge_model_options={"judge_model": "gemini-2.5-flash", "num_samples": 0},
  )
  with pytest.raises(ValidationError):
    coerce_criterion(invalid_options, LlmAsAJudgeCriterion)

  wrong_type_rubrics = BaseCriterion(threshold=0.5, rubrics="not-a-list")
  with pytest.raises(ValidationError):
    coerce_criterion(wrong_type_rubrics, RubricsBasedCriterion)


def test_get_judge_model_name():
  """get_judge_model_name returns model IDs for both strings and BaseLlms."""
  assert get_judge_model_name("gemini-2.5-flash") == "gemini-2.5-flash"
  custom_llm = _StubJudgeLlm(model="custom/judge-v1")
  assert get_judge_model_name(custom_llm) == "custom/judge-v1"
