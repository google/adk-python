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
import json
import threading
from typing import Any

from google.adk.evaluation._judge_model_utils import coerce_criterion
from google.adk.evaluation._judge_model_utils import get_judge_model_name
from google.adk.evaluation.eval_metrics import BaseCriterion
from google.adk.evaluation.eval_metrics import HallucinationsCriterion
from google.adk.evaluation.eval_metrics import JudgeModelOptions
from google.adk.evaluation.eval_metrics import LlmAsAJudgeCriterion
from google.adk.evaluation.eval_metrics import LlmBackedUserSimulatorCriterion
from google.adk.evaluation.eval_metrics import RubricsBasedCriterion
from google.adk.evaluation.eval_rubrics import Rubric
from google.adk.evaluation.eval_rubrics import RubricContent
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types as genai_types
from pydantic import PrivateAttr
from pydantic import ValidationError
import pytest


class _StubJudgeLlm(BaseLlm):
  """Minimal unpicklable BaseLlm stub for judge-model helper unit tests."""

  _lock: Any = PrivateAttr(default_factory=threading.Lock)

  async def generate_content_async(
      self, llm_request: LlmRequest, stream: bool = False
  ) -> AsyncGenerator[LlmResponse, None]:
    del llm_request, stream
    yield LlmResponse()


def test_coerce_criterion_isolates_already_typed_instance_and_shares_base_llm():
  """An already-typed criterion is deep-copied while sharing its BaseLlm."""
  custom_llm = _StubJudgeLlm(model="custom/judge-v1")
  original_config = genai_types.GenerateContentConfig(temperature=0.2)
  criterion = LlmAsAJudgeCriterion(
      threshold=0.8,
      judge_model_options=JudgeModelOptions(
          judge_model=custom_llm,
          judge_model_config=original_config,
      ),
  )

  coerced = coerce_criterion(criterion, LlmAsAJudgeCriterion)

  assert coerced is not criterion
  assert coerced.judge_model_options is not criterion.judge_model_options
  coerced_config = coerced.judge_model_options.judge_model_config
  assert coerced_config is not None
  assert coerced_config is not original_config
  assert coerced.judge_model_options.judge_model is custom_llm

  coerced_config.response_mime_type = "application/json"
  coerced_config.response_schema = BaseCriterion
  coerced.judge_model_options.num_samples = 9

  assert original_config.response_mime_type is None
  assert original_config.response_schema is None
  assert criterion.judge_model_options.num_samples == 5

  rubric_criterion = RubricsBasedCriterion(
      threshold=0.7,
      judge_model_options=JudgeModelOptions(judge_model=custom_llm),
      rubrics=[
          Rubric(
              rubric_id="r1",
              rubric_content=RubricContent(text_property="original"),
          )
      ],
  )
  coerced_rubrics = coerce_criterion(rubric_criterion, RubricsBasedCriterion)
  assert coerced_rubrics is not rubric_criterion
  assert coerced_rubrics.rubrics is not rubric_criterion.rubrics
  assert coerced_rubrics.judge_model_options.judge_model is custom_llm
  coerced_rubrics.rubrics[0].rubric_content.text_property = "mutated"
  coerced_rubrics.rubrics.append(
      Rubric(rubric_id="r2", rubric_content=RubricContent(text_property="new"))
  )
  assert len(rubric_criterion.rubrics) == 1
  assert rubric_criterion.rubrics[0].rubric_content.text_property == "original"


def test_coerce_criterion_isolates_raw_base_criterion_judge_model_options():
  """Raw BaseCriterion coercion isolates JudgeModelOptions and configs."""
  custom_llm = _StubJudgeLlm(model="custom/judge-v1")
  original_config = genai_types.GenerateContentConfig(temperature=0.2)
  original_options = JudgeModelOptions(
      judge_model=custom_llm,
      judge_model_config=original_config,
  )
  raw_with_options = BaseCriterion(
      threshold=0.6,
      judge_model_options=original_options,
  )

  coerced_from_options = coerce_criterion(
      raw_with_options, LlmAsAJudgeCriterion
  )

  assert coerced_from_options.judge_model_options is not original_options
  coerced_options_config = (
      coerced_from_options.judge_model_options.judge_model_config
  )
  assert coerced_options_config is not None
  assert coerced_options_config is not original_config
  assert coerced_from_options.judge_model_options.judge_model is custom_llm
  coerced_options_config.response_mime_type = "application/json"
  assert original_config.response_mime_type is None

  raw_base_llm_config = genai_types.GenerateContentConfig(temperature=0.25)
  raw_with_base_llm_dict = BaseCriterion(
      threshold=0.6,
      judge_model_options={
          "judge_model": custom_llm,
          "judge_model_config": raw_base_llm_config,
      },
  )

  coerced_from_base_llm_dict = coerce_criterion(
      raw_with_base_llm_dict, LlmAsAJudgeCriterion
  )

  coerced_base_llm_config = (
      coerced_from_base_llm_dict.judge_model_options.judge_model_config
  )
  assert coerced_base_llm_config is not None
  assert coerced_base_llm_config is not raw_base_llm_config
  assert (
      coerced_from_base_llm_dict.judge_model_options.judge_model is custom_llm
  )
  coerced_base_llm_config.response_mime_type = "application/json"
  assert raw_base_llm_config.response_mime_type is None

  raw_string_config = genai_types.GenerateContentConfig(temperature=0.3)
  raw_with_dict = BaseCriterion(
      threshold=0.6,
      judge_model_options={
          "judge_model": "gemini-2.5-pro",
          "judge_model_config": raw_string_config,
      },
  )

  coerced_from_dict = coerce_criterion(raw_with_dict, LlmAsAJudgeCriterion)

  coerced_dict_config = coerced_from_dict.judge_model_options.judge_model_config
  assert coerced_dict_config is not None
  assert coerced_dict_config is not raw_string_config
  coerced_dict_config.response_mime_type = "application/json"
  assert raw_string_config.response_mime_type is None


@pytest.mark.parametrize(
    ("options_key", "model_key"),
    [
        ("judge_model_options", "judge_model"),
        ("judgeModelOptions", "judgeModel"),
    ],
)
def test_coerce_criterion_handles_post_init_mutated_raw_dict_with_base_llm(
    options_key, model_key
):
  """Mutating a JSON-loaded dict to inject BaseLlm stays safe and isolated."""
  custom_llm = _StubJudgeLlm(model="custom/judge-v1")
  raw = BaseCriterion.model_validate_json(
      json.dumps(
          {"threshold": 0.7, options_key: {model_key: "gemini-2.5-flash"}}
      )
  )
  mutated_config = genai_types.GenerateContentConfig(temperature=0.4)
  raw_options = getattr(raw, options_key)
  assert isinstance(raw_options, dict)
  raw_options[model_key] = custom_llm
  raw_options["judge_model_config"] = mutated_config

  coerced = coerce_criterion(raw, LlmAsAJudgeCriterion)

  assert coerced.judge_model_options.judge_model is custom_llm
  coerced_config = coerced.judge_model_options.judge_model_config
  assert coerced_config is not None
  assert coerced_config is not mutated_config
  coerced_config.response_mime_type = "application/json"
  assert mutated_config.response_mime_type is None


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


def test_coerce_criterion_prefers_declared_fields_over_colliding_extras():
  """Declared fields win over both snake_case and camelCase colliding extras."""
  custom_llm = _StubJudgeLlm(model="custom/judge-v1")
  criterion = LlmAsAJudgeCriterion.model_validate({
      "threshold": 0.8,
      "judgeModelOptions": {"judgeModel": custom_llm},
      "judge_model_options": {"judge_model": "stale-model"},
  })

  coerced = coerce_criterion(criterion, HallucinationsCriterion)

  assert isinstance(coerced, HallucinationsCriterion)
  assert coerced.judge_model_options.judge_model is custom_llm

  # Post-init camelCase alias extra must not hijack the declared field either.
  camel_hijack = LlmAsAJudgeCriterion(
      threshold=0.8,
      judge_model_options=JudgeModelOptions(judge_model=custom_llm),
  )
  camel_hijack.judgeModelOptions = {"judge_model": "stale-hijack-model"}
  coerced_camel = coerce_criterion(camel_hijack, HallucinationsCriterion)
  assert isinstance(coerced_camel, HallucinationsCriterion)
  assert coerced_camel.judge_model_options.judge_model is custom_llm
  assert not coerced_camel.model_extra

  # Declared BaseCriterion field wins over camelCase extra, while non-declared
  # camelCase extras (like judgeModelOptions) still pass through.
  base_criterion = BaseCriterion(
      threshold=0.8,
      include_intermediate_responses_in_final=False,
      judgeModelOptions={"judgeModel": custom_llm},
  )
  base_criterion.includeIntermediateResponsesInFinal = True
  coerced_base = coerce_criterion(base_criterion, LlmAsAJudgeCriterion)
  assert isinstance(coerced_base, LlmAsAJudgeCriterion)
  assert not coerced_base.include_intermediate_responses_in_final
  assert coerced_base.judge_model_options.judge_model is custom_llm


def test_get_judge_model_name():
  """get_judge_model_name returns model IDs for both strings and BaseLlms."""
  assert get_judge_model_name("gemini-2.5-flash") == "gemini-2.5-flash"
  custom_llm = _StubJudgeLlm(model="custom/judge-v1")
  assert get_judge_model_name(custom_llm) == "custom/judge-v1"
