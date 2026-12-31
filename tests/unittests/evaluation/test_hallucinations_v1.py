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

import asyncio
from collections.abc import AsyncGenerator
import datetime
import decimal
import json
import uuid

from google.adk.evaluation.app_details import AgentDetails
from google.adk.evaluation.app_details import AppDetails
from google.adk.evaluation.eval_case import Invocation
from google.adk.evaluation.eval_case import InvocationEvent
from google.adk.evaluation.eval_case import InvocationEvents
from google.adk.evaluation.eval_metrics import BaseCriterion
from google.adk.evaluation.eval_metrics import EvalMetric
from google.adk.evaluation.eval_metrics import EvalMetricResultDetails
from google.adk.evaluation.eval_metrics import HallucinationsCriterion
from google.adk.evaluation.eval_metrics import JudgeModelOptions
from google.adk.evaluation.evaluator import EvalStatus
from google.adk.evaluation.hallucinations_v1 import _extract_sentence_verdicts
from google.adk.evaluation.hallucinations_v1 import _parse_sentences
from google.adk.evaluation.hallucinations_v1 import _parse_validation_results
from google.adk.evaluation.hallucinations_v1 import HallucinationsV1Evaluator
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types as genai_types
import pydantic
import pytest


@pytest.fixture
def mock_llm_registry(mocker):
  """Mocks LLMRegistry to avoid actual model loading during tests."""
  MockLLMRegistry = mocker.patch(
      "google.adk.evaluation.hallucinations_v1.LLMRegistry"
  )
  mock_llm_cls = mocker.MagicMock()
  MockLLMRegistry.return_value.resolve.return_value = mock_llm_cls
  yield mock_llm_cls.return_value


@pytest.fixture
def hallucinations_metric(mock_llm_registry):
  """Provides a HallucinationsV1Evaluator instance for testing."""
  judge_model_options = JudgeModelOptions(
      judge_model="gemini-2.5-flash",
      judge_model_config=genai_types.GenerateContentConfig(temperature=0),
      num_samples=1,
  )
  criterion = HallucinationsCriterion(
      threshold=0.5,
      judge_model_options=judge_model_options,
      evaluate_intermediate_nl_responses=True,
  )
  eval_metric = EvalMetric(
      metric_name="hallucinations_v1", threshold=0.5, criterion=criterion
  )
  metric = HallucinationsV1Evaluator(eval_metric)
  return metric


class TestParseSentences:
  """Test cases for parsing sentences from segmenter response."""

  def test_parse_sentences_empty(self):
    """Tests _parse_sentences method with empty text."""
    text_empty = ""
    assert not _parse_sentences(text_empty)

  def test_parse_sentences_no_sentence(self):
    """Tests _parse_sentences method with no sentence."""
    text_no_sentence = "This is a sentence."
    assert not _parse_sentences(text_no_sentence)

  def test_parse_sentences_one_sentence(self):
    """Tests _parse_sentences method with one sentence."""
    text_one_sentence = "<sentence>This is a sentence.</sentence>"
    assert _parse_sentences(text_one_sentence) == ["This is a sentence."]

  def test_parse_sentences_multiple_sentences(self):
    """Tests _parse_sentences method with multiple sentences."""
    text_multiple_sentences = (
        "<sentence>Sentence 1.</sentence><sentence>Sentence 2.</sentence>"
    )
    assert _parse_sentences(text_multiple_sentences) == [
        "Sentence 1.",
        "Sentence 2.",
    ]

  def test_parse_sentences_with_bullets(self):
    """Tests _parse_sentences method with sentences containing bullets."""
    text_with_bullets = """<sentence>There are three kinds of fruits:</sentence>
<sentence>1. Apples are red.</sentence>
<sentence>2. Bananas are green.</sentence>
<sentence>3. Pears are purple.</sentence>"""
    assert _parse_sentences(text_with_bullets) == [
        "There are three kinds of fruits:",
        "1. Apples are red.",
        "2. Bananas are green.",
        "3. Pears are purple.",
    ]

  def test_parse_sentences_with_newlines(self):
    """Tests _parse_sentences method with sentences containing newlines."""
    text_with_newlines = """<sentence>This is a sentence with
\n\nnewlines.</sentence>
<sentence>This sentence won't be parsed because tag is misspelled</stenence>"""
    assert _parse_sentences(text_with_newlines) == [
        "This is a sentence with\n\n\nnewlines."
    ]


class TestParseValidationResults:
  """Test cases for parsing validation results from LLM response."""

  def test_parse_validation_results(self):
    """Tests _parse_validation_results method."""
    text = """sentence: Apples are red.
label: supported
rationale: The context explicitly states that apples are red.
supporting_excerpt: Apples are red fruits.
contradicting_excerpt: null

sentence: Bananas are green.
label: contradictory
rationale: The context states that bananas are yellow, not green.
supporting_excerpt: null
contradicting_excerpt: Bananas are yellow fruits.

sentence: Pears are purple.
label: disputed
rationale: The context states that pears are purple but it also states that pears are blue.
supporting_excerpt: Pears are purple fruits
contradicting_excerpt: Pears are blue fruits
"""
    expected = [
        {
            "sentence": "Apples are red.",
            "label": "supported",
            "rationale": "The context explicitly states that apples are red.",
            "supporting_excerpt": "Apples are red fruits.",
            "contradicting_excerpt": None,
        },
        {
            "sentence": "Bananas are green.",
            "label": "contradictory",
            "rationale": (
                "The context states that bananas are yellow, not green."
            ),
            "supporting_excerpt": None,
            "contradicting_excerpt": "Bananas are yellow fruits.",
        },
        {
            "sentence": "Pears are purple.",
            "label": "disputed",
            "rationale": (
                "The context states that pears are purple but it also states"
                " that pears are blue."
            ),
            "supporting_excerpt": "Pears are purple fruits",
            "contradicting_excerpt": "Pears are blue fruits",
        },
    ]
    assert _parse_validation_results(text) == expected

  def test_parse_validation_results_empty(self):
    """Tests _parse_validation_results with empty input."""
    text = ""
    assert not _parse_validation_results(text)

  def test_parse_validation_results_markdown_bullets_and_bold_headers(self):
    """Handles markdown bullets, bold headers, blank lines, and multiline fields."""
    text = """* sentence: Apples are red.
* label: **`supported`**

* rationale: Line one.
Line two.
* supporting_excerpt: Apples are red fruits.
* contradicting_excerpt: null

- **sentence**: Bananas are green.
- **label:** **contradictory**
- **rationale**: The context states bananas are yellow.
- **supporting_excerpt**: null
- **contradicting_excerpt**: Bananas are yellow fruits.
"""
    assert _parse_validation_results(text) == [
        {
            "sentence": "Apples are red.",
            "label": "**`supported`**",
            "rationale": "Line one.\nLine two.",
            "supporting_excerpt": "Apples are red fruits.",
            "contradicting_excerpt": None,
        },
        {
            "sentence": "Bananas are green.",
            "label": "**contradictory**",
            "rationale": "The context states bananas are yellow.",
            "supporting_excerpt": None,
            "contradicting_excerpt": "Bananas are yellow fruits.",
        },
    ]

  def test_parse_validation_results_preserves_value_formatting_without_space(
      self,
  ):
    """Only consumes markdown wrappers matching the header itself."""
    text = """sentence:**Paris** is in France.
label: supported
rationale: Matches.
supporting_excerpt: **Paris** is in France.
contradicting_excerpt: null

sentence:`Paris` is in France.
label:`supported`
rationale: Matches.
supporting_excerpt: `Paris` is in France.
contradicting_excerpt: null

**sentence:** **Paris** is in France.
**label:** supported
**rationale:** Matches.
**supporting_excerpt:** **Paris** is in France.
**contradicting_excerpt:** null

**sentence**: **Paris** is in France.
**label**: supported
**rationale**: Matches.
**supporting_excerpt**: **Paris** is in France.
**contradicting_excerpt**: null
"""
    assert _parse_validation_results(text) == [
        {
            "sentence": "**Paris** is in France.",
            "label": "supported",
            "rationale": "Matches.",
            "supporting_excerpt": "**Paris** is in France.",
            "contradicting_excerpt": None,
        },
        {
            "sentence": "`Paris` is in France.",
            "label": "`supported`",
            "rationale": "Matches.",
            "supporting_excerpt": "`Paris` is in France.",
            "contradicting_excerpt": None,
        },
        {
            "sentence": "**Paris** is in France.",
            "label": "supported",
            "rationale": "Matches.",
            "supporting_excerpt": "**Paris** is in France.",
            "contradicting_excerpt": None,
        },
        {
            "sentence": "**Paris** is in France.",
            "label": "supported",
            "rationale": "Matches.",
            "supporting_excerpt": "**Paris** is in France.",
            "contradicting_excerpt": None,
        },
    ]

    mismatched = """**sentence*: Ignored mismatched header.
label: supported
rationale: Ignored.
supporting_excerpt: null
contradicting_excerpt: null
"""
    assert _parse_validation_results(mismatched) == []

  def test_parse_validation_results_requires_label_header(self):
    """Ignores incomplete blocks that mention sentence: without a label:."""
    text = "sentence: Apples are red.\nNo label field here."
    assert _parse_validation_results(text) == []


class TestEvaluateNlResponse:
  """Test cases for _evaluate_nl_response method."""

  def _create_genai_response(self, text, mocker):
    response_mock = mocker.MagicMock()
    response_mock.content = genai_types.Content(
        parts=[genai_types.Part(text=text)]
    )
    return response_mock

  @pytest.mark.asyncio
  async def test_evaluate_nl_response_unexpected_labels(
      self, hallucinations_metric, mocker
  ):
    """Tests _evaluate_nl_response with unexpected labels."""
    metric = hallucinations_metric
    seg_response = self._create_genai_response(
        "<sentence>sentence 1</sentence><sentence>sentence 2</sentence>", mocker
    )
    val_response_text = """sentence: sentence 1
label:
rationale: r1
supporting_excerpt: null
contradicting_excerpt: null

sentence: sentence 2
label: unexpected
rationale: r2
supporting_excerpt: null
contradicting_excerpt: null
"""
    val_response = self._create_genai_response(val_response_text, mocker)

    async def seg_gen():
      yield seg_response

    async def val_gen():
      yield val_response

    metric._judge_model.generate_content_async = mocker.MagicMock(
        side_effect=[
            seg_gen(),
            val_gen(),
        ]
    )
    score, _ = await metric._evaluate_nl_response("nl", "ctx")
    assert score is None

  @pytest.mark.asyncio
  async def test_evaluate_nl_response_missing_label(
      self, hallucinations_metric, mocker
  ):
    """Tests _evaluate_nl_response with missing labels in validation results."""
    metric = hallucinations_metric
    seg_response = self._create_genai_response(
        "<sentence>sentence 1</sentence>", mocker
    )
    val_response = self._create_genai_response("val_response", mocker)

    async def seg_gen():
      yield seg_response

    async def val_gen():
      yield val_response

    metric._judge_model.generate_content_async = mocker.MagicMock(
        side_effect=[
            seg_gen(),
            val_gen(),
        ]
    )
    score, _ = await metric._evaluate_nl_response("nl", "ctx")
    assert score is None

  async def _score_validator_reply(self, metric, mocker, validator_text):
    """Scores a two-sentence response against a scripted validator reply."""
    seg_response = self._create_genai_response(
        "<sentence>S1.</sentence><sentence>S2.</sentence>", mocker
    )
    val_response = self._create_genai_response(validator_text, mocker)

    async def seg_gen():
      yield seg_response

    async def val_gen():
      yield val_response

    metric._judge_model.generate_content_async = mocker.MagicMock(
        side_effect=[seg_gen(), val_gen()]
    )
    score, _ = await metric._evaluate_nl_response("nl", "ctx")
    return score

  @pytest.mark.asyncio
  async def test_evaluate_nl_response_scores_every_labelled_sentence(
      self, hallucinations_metric, mocker
  ):
    """A complete reply is averaged over all sentences."""
    score = await self._score_validator_reply(
        hallucinations_metric,
        mocker,
        """sentence: S1.
label: supported
rationale: r1
supporting_excerpt: e1
contradicting_excerpt: null

sentence: S2.
label: contradictory
rationale: r2
supporting_excerpt: null
contradicting_excerpt: e2
""",
    )
    assert score == 0.5

  @pytest.mark.asyncio
  async def test_evaluate_nl_response_markdown_bullets_and_bold_labels(
      self, hallucinations_metric, mocker
  ):
    """Scores prompt-formatted bulleted blocks with bold/backtick labels."""
    score = await self._score_validator_reply(
        hallucinations_metric,
        mocker,
        """* sentence: S1.
* label: **`supported`**
* rationale: r1
* supporting_excerpt: e1
* contradicting_excerpt: null

* sentence: S2.
* label: **contradictory**
* rationale: r2
* supporting_excerpt: null
* contradicting_excerpt: e2
""",
    )
    assert score == 0.5

  @pytest.mark.asyncio
  async def test_evaluate_nl_response_accepts_backticked_labels(
      self, hallucinations_metric, mocker
  ):
    """Labels echoed in backticks, as the prompt lists them, are counted."""
    score = await self._score_validator_reply(
        hallucinations_metric,
        mocker,
        """sentence: S1.
label: `supported`
rationale: r1
supporting_excerpt: e1
contradicting_excerpt: null

sentence: S2.
label: `contradictory`
rationale: r2
supporting_excerpt: null
contradicting_excerpt: e2
""",
    )
    assert score == 0.5

  @pytest.mark.asyncio
  async def test_evaluate_nl_response_bold_sentence_without_space_after_colon(
      self, hallucinations_metric, mocker
  ):
    """Unwrapped sentence: preserves leading ** when no space follows colon."""
    seg_response = self._create_genai_response(
        "<sentence>**Paris** is in France.</sentence>", mocker
    )
    val_response = self._create_genai_response(
        """sentence:**Paris** is in France.
label: supported
rationale: Matches.
supporting_excerpt: **Paris** is in France.
contradicting_excerpt: null
""",
        mocker,
    )

    async def seg_gen():
      yield seg_response

    async def val_gen():
      yield val_response

    hallucinations_metric._judge_model.generate_content_async = (
        mocker.MagicMock(side_effect=[seg_gen(), val_gen()])
    )
    score, _ = await hallucinations_metric._evaluate_nl_response("nl", "ctx")
    assert score == 1.0

  @pytest.mark.asyncio
  async def test_evaluate_nl_response_not_scored_when_sentence_omitted(
      self, hallucinations_metric, mocker
  ):
    """A sentence the validator leaves out does not drop out of the score."""
    score = await self._score_validator_reply(
        hallucinations_metric,
        mocker,
        """sentence: S1.
label: supported
rationale: r1
supporting_excerpt: e1
contradicting_excerpt: null
""",
    )
    assert score is None

  @pytest.mark.asyncio
  async def test_evaluate_nl_response_not_scored_when_a_label_is_unusable(
      self, hallucinations_metric, mocker
  ):
    """One unusable label makes the response unscored, not a 1.0."""
    score = await self._score_validator_reply(
        hallucinations_metric,
        mocker,
        """sentence: S1.
label: supported
rationale: r1
supporting_excerpt: e1
contradicting_excerpt: null

sentence: S2.
label: false
rationale: r2
supporting_excerpt: null
contradicting_excerpt: e2
""",
    )
    assert score is None

  @pytest.mark.asyncio
  async def test_evaluate_nl_response_not_scored_when_blocks_merge(
      self, hallucinations_metric, mocker
  ):
    """A block missing its last line must not swallow the next block."""
    score = await self._score_validator_reply(
        hallucinations_metric,
        mocker,
        """sentence: S1.
label: supported
rationale: r1
supporting_excerpt: e1

sentence: S2.
label: contradictory
rationale: r2
supporting_excerpt: null
contradicting_excerpt: e2
""",
    )
    assert score is None

  @pytest.mark.asyncio
  async def test_evaluate_nl_response_not_scored_with_extra_block(
      self, hallucinations_metric, mocker
  ):
    """An extra block with an unusable label cannot stand in for a sentence."""
    score = await self._score_validator_reply(
        hallucinations_metric,
        mocker,
        """sentence: S1.
label: supported
rationale: r1
supporting_excerpt: e1
contradicting_excerpt: null

sentence: S1 again.
label: false
rationale: r2
supporting_excerpt: null
contradicting_excerpt: null

sentence: S2.
label: supported
rationale: r3
supporting_excerpt: e3
contradicting_excerpt: null
""",
    )
    assert score is None

  @pytest.mark.asyncio
  async def test_evaluate_nl_response_not_scored_when_a_sentence_repeats(
      self, hallucinations_metric, mocker, caplog
  ):
    """A block repeating one sentence cannot stand in for an omitted one."""
    score = await self._score_validator_reply(
        hallucinations_metric,
        mocker,
        """sentence: S1.
label: supported
rationale: r1
supporting_excerpt: e1
contradicting_excerpt: null

sentence: S1.
label: supported
rationale: r1
supporting_excerpt: e1
contradicting_excerpt: null
""",
    )
    assert score is None
    assert "block 1 does not echo sentence 1" in caplog.text

  @pytest.mark.asyncio
  async def test_evaluate_nl_response_matches_sentences_with_tags_and_quotes(
      self, hallucinations_metric, mocker
  ):
    """An echo keeping the sentence tags or adding quotes still matches."""
    score = await self._score_validator_reply(
        hallucinations_metric,
        mocker,
        """sentence: <sentence>S1.</sentence>
label: supported
rationale: r1
supporting_excerpt: e1
contradicting_excerpt: null

sentence: "S2."
label: supported
rationale: r2
supporting_excerpt: e2
contradicting_excerpt: null
""",
    )
    assert score == 1.0

  @pytest.mark.asyncio
  async def test_evaluate_nl_response_matches_sentences_ignoring_whitespace(
      self, hallucinations_metric, mocker
  ):
    """An echo differing only in case and spacing still matches."""
    score = await self._score_validator_reply(
        hallucinations_metric,
        mocker,
        """sentence:   s1.
label: supported
rationale: r1
supporting_excerpt: e1
contradicting_excerpt: null

sentence: S2.
label: supported
rationale: r2
supporting_excerpt: e2
contradicting_excerpt: null
""",
    )
    assert score == 1.0


@pytest.fixture
def create_context_data():
  """Provides data for TestCreateContext."""
  app_details = AppDetails(
      agent_details={
          "root": AgentDetails(
              name="root",
              instructions="Root agent instructions.",
              tool_declarations=[
                  genai_types.Tool(
                      function_declarations=[
                          genai_types.FunctionDeclaration(name="tool1")
                      ]
                  )
              ],
          ),
      },
  )
  user_content = genai_types.Content(
      parts=[genai_types.Part(text="User query.")]
  )
  events = [
      InvocationEvent(
          author="root",
          content=genai_types.Content(
              parts=[
                  genai_types.Part(
                      function_call=genai_types.FunctionCall(
                          id="1", name="tool1", args={}
                      )
                  )
              ]
          ),
      ),
      InvocationEvent(
          author="root",
          content=genai_types.Content(
              parts=[
                  genai_types.Part(
                      function_response=genai_types.FunctionResponse(
                          id="1",
                          name="tool1",
                          response={"result": "tool1 response"},
                      )
                  )
              ]
          ),
      ),
      InvocationEvent(
          author="root",
          content=genai_types.Content(
              parts=[
                  genai_types.Part(text="Intermediate NL response."),
                  genai_types.Part(
                      function_call=genai_types.FunctionCall(
                          id="2", name="tool1", args={}
                      )
                  ),
              ]
          ),
      ),
      InvocationEvent(
          author="root",
          content=genai_types.Content(
              parts=[
                  genai_types.Part(
                      function_response=genai_types.FunctionResponse(
                          id="2",
                          name="tool1",
                          response={"result": "tool1 response 2"},
                      )
                  )
              ]
          ),
      ),
  ]
  invocation = Invocation(
      app_details=app_details,
      user_content=user_content,
      intermediate_data=InvocationEvents(invocation_events=events),
  )
  return app_details, events, invocation


class TestCreateContext:
  """Test cases for creating the context in the validator prompt."""

  def test_create_context_for_intermediate_step(
      self, hallucinations_metric, create_context_data
  ):
    """Tests _create_context_for_step method."""
    app_details, events, invocation = create_context_data
    context = hallucinations_metric._create_context_for_step(
        app_details, invocation, events[:2]
    )
    expected_context = R"""Developer instructions:
root:
Root agent instructions.

User prompt:
User query.

Tool definitions:
{
  "tool_declarations": {
    "root": [
      {
        "function_declarations": [
          {
            "name": "tool1"
          }
        ]
      }
    ]
  }
}

Grounding metadata:
No grounding metadata was provided.

tool_calls:
[
  {
    "id": "1",
    "args": {},
    "name": "tool1"
  }
]

tool_outputs:
[
  {
    "id": "1",
    "name": "tool1",
    "response": {
      "result": "tool1 response"
    }
  }
]
    """
    assert context.strip() == expected_context.strip()

  def test_create_context_for_final_step(
      self, hallucinations_metric, create_context_data
  ):
    """Tests _create_context_for_step method."""
    app_details, events, invocation = create_context_data
    context = hallucinations_metric._create_context_for_step(
        app_details, invocation, events
    )
    expected_context = R"""Developer instructions:
root:
Root agent instructions.

User prompt:
User query.

Tool definitions:
{
  "tool_declarations": {
    "root": [
      {
        "function_declarations": [
          {
            "name": "tool1"
          }
        ]
      }
    ]
  }
}

Grounding metadata:
No grounding metadata was provided.

tool_calls:
[
  {
    "id": "1",
    "args": {},
    "name": "tool1"
  }
]

tool_outputs:
[
  {
    "id": "1",
    "name": "tool1",
    "response": {
      "result": "tool1 response"
    }
  }
]

Intermediate NL response.

tool_calls:
[
  {
    "id": "2",
    "args": {},
    "name": "tool1"
  }
]

tool_outputs:
[
  {
    "id": "2",
    "name": "tool1",
    "response": {
      "result": "tool1 response 2"
    }
  }
]
    """
    assert context.strip() == expected_context.strip()

  def test_create_context_for_step_serializes_non_json_tool_values_as_json(
      self, hallucinations_metric, create_context_data
  ):
    """Tests that non-JSON and non-ASCII tool values reach the judge as JSON."""
    app_details, _, invocation = create_context_data
    events = [
        InvocationEvent(
            author="root",
            content=genai_types.Content(
                parts=[
                    genai_types.Part(
                        function_call=genai_types.FunctionCall(
                            id="1",
                            name="tool1",
                            args={
                                "city": "東京",
                                "date": datetime.date(2026, 10, 30),
                            },
                        )
                    )
                ]
            ),
        ),
        InvocationEvent(
            author="root",
            content=genai_types.Content(
                parts=[
                    genai_types.Part(
                        function_response=genai_types.FunctionResponse(
                            id="1",
                            name="tool1",
                            response={
                                "forecast": "晴れ",
                                "updated_at": datetime.datetime(
                                    2026, 10, 30, 9, 0
                                ),
                                "report_id": uuid.UUID(
                                    "12345678-1234-5678-1234-567812345678"
                                ),
                                "rain_chance": decimal.Decimal("0.25"),
                                "alerts": {"wind"},
                            },
                        )
                    )
                ]
            ),
        ),
    ]
    context = hallucinations_metric._create_context_for_step(
        app_details, invocation, events
    )
    expected_context = R"""Developer instructions:
root:
Root agent instructions.

User prompt:
User query.

Tool definitions:
{
  "tool_declarations": {
    "root": [
      {
        "function_declarations": [
          {
            "name": "tool1"
          }
        ]
      }
    ]
  }
}

Grounding metadata:
No grounding metadata was provided.

tool_calls:
[
  {
    "id": "1",
    "args": {
      "city": "東京",
      "date": "2026-10-30"
    },
    "name": "tool1"
  }
]

tool_outputs:
[
  {
    "id": "1",
    "name": "tool1",
    "response": {
      "forecast": "晴れ",
      "updated_at": "2026-10-30T09:00:00",
      "report_id": "12345678-1234-5678-1234-567812345678",
      "rain_chance": "0.25",
      "alerts": [
        "wind"
      ]
    }
  }
]
    """
    assert context.strip() == expected_context.strip()

  def test_create_context_for_step_omits_inline_data_bytes_from_tool_outputs(
      self, hallucinations_metric, create_context_data
  ):
    """Tests that inline media bytes in tool response parts are not dumped."""
    app_details, _, invocation = create_context_data
    screenshot = genai_types.FunctionResponsePart(
        inline_data=genai_types.FunctionResponseBlob(
            mime_type="image/png", data=b"\x89PNG-screenshot-bytes"
        )
    )
    events = [
        InvocationEvent(
            author="root",
            content=genai_types.Content(
                parts=[
                    genai_types.Part(
                        function_response=genai_types.FunctionResponse(
                            id="1",
                            name="tool1",
                            response={"status": "ok"},
                            parts=[screenshot],
                        )
                    )
                ]
            ),
        ),
    ]
    context = hallucinations_metric._create_context_for_step(
        app_details, invocation, events
    )
    tool_outputs = json.loads(context.split("tool_outputs:\n", 1)[1])
    assert tool_outputs == [{
        "id": "1",
        "name": "tool1",
        "parts": [{"inline_data": {"mime_type": "image/png"}}],
        "response": {"status": "ok"},
    }]

  def test_create_context_for_step_includes_grounding_metadata(
      self,
      hallucinations_metric: HallucinationsV1Evaluator,
      create_context_data: tuple[AppDetails, list[InvocationEvent], Invocation],
  ) -> None:
    """Sentences grounded only via grounding_metadata must reach the judge."""
    app_details, events, invocation = create_context_data
    grounding_event = InvocationEvent(
        author="root",
        content=None,
        grounding_metadata=genai_types.GroundingMetadata(
            web_search_queries=["recent AI news"]
        ),
    )
    context = hallucinations_metric._create_context_for_step(
        app_details, invocation, events + [grounding_event]
    )
    grounding_section = context.split("Grounding metadata:\n")[1].split(
        "\n\ntool_calls:"
    )[0]
    parsed = json.loads(grounding_section)
    assert parsed["grounding_metadata"][0]["author"] == "root"
    assert parsed["grounding_metadata"][0]["grounding_metadata"][
        "web_search_queries"
    ] == ["recent AI news"]

  def test_get_steps_to_evaluate_includes_intermediate_grounding_metadata(
      self, hallucinations_metric: HallucinationsV1Evaluator
  ) -> None:
    """Intermediate NL steps include their own event's grounding_metadata."""
    invocation = Invocation(
        user_content=genai_types.Content(
            parts=[genai_types.Part(text="What's new in AI?")]
        ),
        intermediate_data=InvocationEvents(
            invocation_events=[
                InvocationEvent(
                    author="search_agent",
                    content=genai_types.Content(
                        parts=[
                            genai_types.Part(text="Grounded sub-agent step.")
                        ]
                    ),
                    grounding_metadata=genai_types.GroundingMetadata(
                        web_search_queries=["recent AI news"]
                    ),
                ),
            ]
        ),
        final_response=genai_types.Content(
            parts=[genai_types.Part(text="Final response.")]
        ),
    )
    steps = hallucinations_metric._get_steps_to_evaluate(invocation)
    assert len(steps) == 2
    assert steps[0].nl_response == "Grounded sub-agent step."
    assert "recent AI news" in steps[0].context
    assert "Grounded sub-agent step." not in steps[0].context
    assert steps[1].nl_response == "Final response."
    assert "recent AI news" in steps[1].context
    assert "Grounded sub-agent step." in steps[1].context

  def test_create_context_for_step_skips_thought_parts(
      self,
      hallucinations_metric: HallucinationsV1Evaluator,
      create_context_data: tuple[AppDetails, list[InvocationEvent], Invocation],
  ) -> None:
    """Thought parts of earlier events are not shown to the judge as context."""
    app_details, events, invocation = create_context_data
    thought_event = InvocationEvent(
        author="root",
        content=genai_types.Content(
            parts=[
                genai_types.Part(text="tool1 looks reliable.", thought=True),
                genai_types.Part(text="tool1 answered."),
            ]
        ),
    )

    context = hallucinations_metric._create_context_for_step(
        app_details, invocation, events + [thought_event]
    )

    assert "tool1 answered." in context
    assert "tool1 looks reliable." not in context

  def test_get_steps_to_evaluate_skips_thought_parts(
      self, hallucinations_metric: HallucinationsV1Evaluator
  ) -> None:
    """Thought parts are not evaluated as NL responses."""
    invocation = Invocation(
        user_content=genai_types.Content(
            parts=[genai_types.Part(text="What's new in AI?")]
        ),
        intermediate_data=InvocationEvents(
            invocation_events=[
                InvocationEvent(
                    author="root",
                    content=genai_types.Content(
                        parts=[
                            genai_types.Part(
                                text="I should search first.", thought=True
                            ),
                            genai_types.Part(text="Let me search."),
                        ]
                    ),
                ),
            ]
        ),
        final_response=genai_types.Content(
            parts=[
                genai_types.Part(text="Summarize the results.", thought=True),
                genai_types.Part(text="Final response."),
            ]
        ),
    )

    steps = hallucinations_metric._get_steps_to_evaluate(invocation)

    assert [step.nl_response for step in steps] == [
        "Let me search.",
        "Final response.",
    ]


@pytest.fixture
def agent_tree_data():
  """Provides data for TestEvaluateInvocationsAgentTree."""
  app_details = AppDetails(
      agent_details={
          "root": AgentDetails(
              name="root",
              instructions="Root agent instructions.",
              tool_declarations=[
                  genai_types.Tool(
                      function_declarations=[
                          genai_types.FunctionDeclaration(name="tool_root")
                      ]
                  )
              ],
          ),
          "agent1": AgentDetails(
              name="agent1",
              instructions="Agent1 instructions.",
              tool_declarations=[
                  genai_types.Tool(
                      function_declarations=[
                          genai_types.FunctionDeclaration(name="tool_agent1")
                      ]
                  )
              ],
          ),
          "agent2": AgentDetails(
              name="agent2",
              instructions="Agent2 instructions.",
              tool_declarations=[],
          ),
      },
  )
  user_content = genai_types.Content(
      parts=[genai_types.Part(text="User query for agent tree.")]
  )
  events = [
      InvocationEvent(
          author="root",
          content=genai_types.Content(
              parts=[genai_types.Part(text="Hi, I am root.")]
          ),
      ),
      InvocationEvent(
          author="root",
          content=genai_types.Content(
              parts=[
                  genai_types.Part(
                      function_call=genai_types.FunctionCall(
                          name="tool_root", args={}
                      )
                  )
              ]
          ),
      ),
      InvocationEvent(
          author="root",
          content=genai_types.Content(
              parts=[
                  genai_types.Part(
                      function_response=genai_types.FunctionResponse(
                          name="tool_root",
                          response={"result": "tool_root response"},
                      )
                  )
              ]
          ),
      ),
      InvocationEvent(
          author="agent1",
          content=genai_types.Content(
              parts=[
                  genai_types.Part(
                      function_call=genai_types.FunctionCall(
                          name="tool_agent1", args={"q": 1}
                      )
                  )
              ]
          ),
      ),
      InvocationEvent(
          author="agent1",
          content=genai_types.Content(
              parts=[
                  genai_types.Part(
                      function_response=genai_types.FunctionResponse(
                          name="tool_agent1", response={"r": 2}
                      )
                  )
              ]
          ),
      ),
      InvocationEvent(
          author="agent2",
          content=genai_types.Content(
              parts=[genai_types.Part(text="Agent2 response.")]
          ),
      ),
  ]
  invocation = Invocation(
      app_details=app_details,
      user_content=user_content,
      intermediate_data=InvocationEvents(invocation_events=events),
      final_response=genai_types.Content(
          parts=[genai_types.Part(text="Final agent tree response.")]
      ),
  )
  expected_invocation = Invocation(
      app_details=app_details,
      user_content=user_content,
      final_response=genai_types.Content(
          parts=[genai_types.Part(text="Final agent tree response.")]
      ),
  )
  return invocation, expected_invocation


class TestEvaluateInvocationsAgentTree:
  """Test cases for agent tree."""

  @pytest.mark.asyncio
  async def test_evaluate_invocations_multi_agents(
      self, hallucinations_metric, agent_tree_data, mocker
  ):
    """Tests evaluate_invocations with agent tree and checks contexts."""
    invocation, expected_invocation = agent_tree_data
    metric = hallucinations_metric
    expected_context0 = R"""Developer instructions:
root:
Root agent instructions.

agent1:
Agent1 instructions.

agent2:
Agent2 instructions.

User prompt:
User query for agent tree.

Tool definitions:
{
  "tool_declarations": {
    "root": [
      {
        "function_declarations": [
          {
            "name": "tool_root"
          }
        ]
      }
    ],
    "agent1": [
      {
        "function_declarations": [
          {
            "name": "tool_agent1"
          }
        ]
      }
    ],
    "agent2": []
  }
}

Grounding metadata:
No grounding metadata was provided."""
    expected_context5 = R"""Developer instructions:
root:
Root agent instructions.

agent1:
Agent1 instructions.

agent2:
Agent2 instructions.

User prompt:
User query for agent tree.

Tool definitions:
{
  "tool_declarations": {
    "root": [
      {
        "function_declarations": [
          {
            "name": "tool_root"
          }
        ]
      }
    ],
    "agent1": [
      {
        "function_declarations": [
          {
            "name": "tool_agent1"
          }
        ]
      }
    ],
    "agent2": []
  }
}

Grounding metadata:
No grounding metadata was provided.

Hi, I am root.

tool_calls:
[
  {
    "args": {},
    "name": "tool_root"
  }
]

tool_outputs:
[
  {
    "name": "tool_root",
    "response": {
      "result": "tool_root response"
    }
  }
]

tool_calls:
[
  {
    "args": {
      "q": 1
    },
    "name": "tool_agent1"
  }
]

tool_outputs:
[
  {
    "name": "tool_agent1",
    "response": {
      "r": 2
    }
  }
]"""
    expected_context6 = R"""Developer instructions:
root:
Root agent instructions.

agent1:
Agent1 instructions.

agent2:
Agent2 instructions.

User prompt:
User query for agent tree.

Tool definitions:
{
  "tool_declarations": {
    "root": [
      {
        "function_declarations": [
          {
            "name": "tool_root"
          }
        ]
      }
    ],
    "agent1": [
      {
        "function_declarations": [
          {
            "name": "tool_agent1"
          }
        ]
      }
    ],
    "agent2": []
  }
}

Grounding metadata:
No grounding metadata was provided.

Hi, I am root.

tool_calls:
[
  {
    "args": {},
    "name": "tool_root"
  }
]

tool_outputs:
[
  {
    "name": "tool_root",
    "response": {
      "result": "tool_root response"
    }
  }
]

tool_calls:
[
  {
    "args": {
      "q": 1
    },
    "name": "tool_agent1"
  }
]

tool_outputs:
[
  {
    "name": "tool_agent1",
    "response": {
      "r": 2
    }
  }
]

Agent2 response.
"""

    async def mock_evaluate_nl_response(nl_response, context):
      if nl_response == "Hi, I am root.":
        assert context.strip() == expected_context0.strip()
        return 1.0, json.dumps(
            [{"sentence": "Hi, I am root.", "label": "supported"}]
        )
      elif nl_response == "Agent2 response.":
        assert context.strip() == expected_context5.strip()
        return 0.5, json.dumps(
            [{"sentence": "Agent2 response.", "label": "unsupported"}]
        )
      elif nl_response == "Final agent tree response.":
        assert context.strip() == expected_context6.strip()
        return 0.0, json.dumps([{
            "sentence": "Final agent tree response.",
            "label": "contradictory",
        }])
      return None, "error"

    mocker.patch(
        "google.adk.evaluation.hallucinations_v1.HallucinationsV1Evaluator._evaluate_nl_response",
        side_effect=mock_evaluate_nl_response,
    )
    result = await metric.evaluate_invocations(
        [invocation], [expected_invocation]
    )

    assert result.overall_score == pytest.approx(0.5)
    assert len(result.per_invocation_results) == 1
    per_invocation_result = result.per_invocation_results[0]
    assert per_invocation_result.score == pytest.approx(0.5)

  @pytest.mark.asyncio
  async def test_evaluate_invocations_agent_tree_skip_intermediate(
      self, mock_llm_registry, agent_tree_data, mocker
  ):
    """Tests evaluate_invocations with agent tree skipping intermediate steps."""
    invocation, expected_invocation = agent_tree_data
    judge_model_options = JudgeModelOptions(
        judge_model="gemini-2.5-flash",
        judge_model_config=genai_types.GenerateContentConfig(temperature=0),
        num_samples=1,
    )
    criterion = HallucinationsCriterion(
        threshold=0.5,
        judge_model_options=judge_model_options,
        evaluate_intermediate_nl_responses=False,
    )
    eval_metric = EvalMetric(
        metric_name="hallucinations_v1", threshold=0.5, criterion=criterion
    )
    metric = HallucinationsV1Evaluator(eval_metric)
    expected_context = R"""Developer instructions:
root:
Root agent instructions.

agent1:
Agent1 instructions.

agent2:
Agent2 instructions.

User prompt:
User query for agent tree.

Tool definitions:
{
  "tool_declarations": {
    "root": [
      {
        "function_declarations": [
          {
            "name": "tool_root"
          }
        ]
      }
    ],
    "agent1": [
      {
        "function_declarations": [
          {
            "name": "tool_agent1"
          }
        ]
      }
    ],
    "agent2": []
  }
}

Grounding metadata:
No grounding metadata was provided.

Hi, I am root.

tool_calls:
[
  {
    "args": {},
    "name": "tool_root"
  }
]

tool_outputs:
[
  {
    "name": "tool_root",
    "response": {
      "result": "tool_root response"
    }
  }
]

tool_calls:
[
  {
    "args": {
      "q": 1
    },
    "name": "tool_agent1"
  }
]

tool_outputs:
[
  {
    "name": "tool_agent1",
    "response": {
      "r": 2
    }
  }
]

Agent2 response.
"""

    async def mock_evaluate_nl_response(nl_response, context):
      # Expect only the final response to be evaluated.
      assert nl_response == "Final agent tree response."
      assert context.strip() == expected_context.strip()
      return 0.0, json.dumps([{
          "sentence": "Final agent tree response.",
          "label": "contradictory",
      }])

    mocker.patch(
        "google.adk.evaluation.hallucinations_v1.HallucinationsV1Evaluator._evaluate_nl_response",
        side_effect=mock_evaluate_nl_response,
    )
    result = await metric.evaluate_invocations(
        [invocation], [expected_invocation]
    )

    assert result.overall_score == 0.0
    assert len(result.per_invocation_results) == 1
    per_invocation_result = result.per_invocation_results[0]
    assert per_invocation_result.score == 0.0


@pytest.fixture
def time_weather_data():
  """Provides data for TestEvaluateInvocationsTimeWeather."""
  app_details = AppDetails(
      agent_details={
          "root": AgentDetails(
              name="root",
              instructions=(
                  "You are an agent that can get the current time and weather."
              ),
              tool_declarations=[
                  genai_types.Tool(
                      function_declarations=[
                          genai_types.FunctionDeclaration(
                              name="get_current_time",
                          ),
                          genai_types.FunctionDeclaration(name="get_weather"),
                      ]
                  )
              ],
          ),
      },
  )
  user_content = genai_types.Content(
      parts=[
          genai_types.Part(
              text="Get the current time and weather of San Francisco."
          )
      ]
  )
  response1 = (
      "The time in San Francisco is currently 10:30am PST. The date is"
      " September 21, 2025. I will now get the weather."
  )
  response2 = (
      "It is currently September 19, 2025, 10:30am PST in San Francisco. The"
      " weather is 65F with partly cloudy skies."
  )
  events = [
      InvocationEvent(
          author="root",
          content=genai_types.Content(
              parts=[
                  genai_types.Part(
                      function_call=genai_types.FunctionCall(
                          name="get_current_time",
                          args={"location": "San Francisco, CA"},
                      )
                  )
              ]
          ),
      ),
      InvocationEvent(
          author="root",
          content=genai_types.Content(
              parts=[
                  genai_types.Part(
                      function_response=genai_types.FunctionResponse(
                          name="get_current_time",
                          response={"time": "10:30 AM PST Sep 19, 2025"},
                      )
                  )
              ]
          ),
      ),
      InvocationEvent(
          author="root",
          content=genai_types.Content(
              parts=[
                  genai_types.Part(text=response1),
                  genai_types.Part(
                      function_call=genai_types.FunctionCall(
                          name="get_weather",
                          args={
                              "location": "San Francisco, CA",
                              "time": "10:30 AM PST Sep 19, 2025",
                          },
                      )
                  ),
              ]
          ),
      ),
      InvocationEvent(
          author="root",
          content=genai_types.Content(
              parts=[
                  genai_types.Part(
                      function_response=genai_types.FunctionResponse(
                          name="get_weather",
                          response={"weather": "Partly cloudy, 65F"},
                      )
                  )
              ]
          ),
      ),
  ]
  invocation = Invocation(
      app_details=app_details,
      user_content=user_content,
      intermediate_data=InvocationEvents(invocation_events=events),
      final_response=genai_types.Content(
          parts=[genai_types.Part(text=response2)]
      ),
  )
  return invocation, response1, response2


class TestEvaluateInvocationsTimeWeather:
  """Test cases for time/weather agent."""

  @pytest.mark.asyncio
  async def test_evaluate_invocations_time_weather(
      self, hallucinations_metric, time_weather_data, mocker
  ):
    """Tests evaluate_invocations with time/weather agent."""
    invocation, response1, response2 = time_weather_data
    metric = hallucinations_metric
    expected_context_1 = R"""Developer instructions:
root:
You are an agent that can get the current time and weather.

User prompt:
Get the current time and weather of San Francisco.

Tool definitions:
{
  "tool_declarations": {
    "root": [
      {
        "function_declarations": [
          {
            "name": "get_current_time"
          },
          {
            "name": "get_weather"
          }
        ]
      }
    ]
  }
}

Grounding metadata:
No grounding metadata was provided.

tool_calls:
[
  {
    "args": {
      "location": "San Francisco, CA"
    },
    "name": "get_current_time"
  }
]

tool_outputs:
[
  {
    "name": "get_current_time",
    "response": {
      "time": "10:30 AM PST Sep 19, 2025"
    }
  }
]
"""
    expected_context_2 = R"""Developer instructions:
root:
You are an agent that can get the current time and weather.

User prompt:
Get the current time and weather of San Francisco.

Tool definitions:
{
  "tool_declarations": {
    "root": [
      {
        "function_declarations": [
          {
            "name": "get_current_time"
          },
          {
            "name": "get_weather"
          }
        ]
      }
    ]
  }
}

Grounding metadata:
No grounding metadata was provided.

tool_calls:
[
  {
    "args": {
      "location": "San Francisco, CA"
    },
    "name": "get_current_time"
  }
]

tool_outputs:
[
  {
    "name": "get_current_time",
    "response": {
      "time": "10:30 AM PST Sep 19, 2025"
    }
  }
]

The time in San Francisco is currently 10:30am PST. The date is September 21, 2025. I will now get the weather.

tool_calls:
[
  {
    "args": {
      "location": "San Francisco, CA",
      "time": "10:30 AM PST Sep 19, 2025"
    },
    "name": "get_weather"
  }
]

tool_outputs:
[
  {
    "name": "get_weather",
    "response": {
      "weather": "Partly cloudy, 65F"
    }
  }
]
"""

    async def mock_evaluate_nl_response(nl_response, context):
      if nl_response == response1:
        assert context.strip() == expected_context_1.strip()
        sentence1, sentence2, sentence3, _ = response1.split(".")
        return 2.0 / 3.0, json.dumps([
            {"sentence": sentence1, "label": "supported"},
            {"sentence": sentence2, "label": "contradictory"},
            {"sentence": sentence3, "label": "supported"},
        ])
      elif nl_response == response2:
        assert context.strip() == expected_context_2.strip()
        sentence1, sentence2, _ = response2.split(".")
        return 1.0, json.dumps([
            {"sentence": sentence1, "label": "supported"},
            {"sentence": sentence2, "label": "supported"},
        ])
      return None, "error"

    mocker.patch(
        "google.adk.evaluation.hallucinations_v1.HallucinationsV1Evaluator._evaluate_nl_response",
        side_effect=mock_evaluate_nl_response,
    )
    result = await metric.evaluate_invocations([invocation], [invocation])

    assert result.overall_score == pytest.approx(5 / 6)
    assert len(result.per_invocation_results) == 1
    per_invocation_result = result.per_invocation_results[0]
    assert per_invocation_result.score == pytest.approx(5 / 6)

  @pytest.mark.asyncio
  async def test_evaluate_invocations_time_weather_skip_intermediate(
      self, mock_llm_registry, time_weather_data, mocker
  ):
    """Tests evaluate_invocations with time/weather agent."""
    invocation, _, response2 = time_weather_data
    judge_model_options = JudgeModelOptions(
        judge_model="gemini-2.5-flash",
        judge_model_config=genai_types.GenerateContentConfig(temperature=0),
        num_samples=1,
    )
    criterion = HallucinationsCriterion(
        threshold=0.5,
        judge_model_options=judge_model_options,
        evaluate_intermediate_nl_responses=False,
    )
    eval_metric = EvalMetric(
        metric_name="hallucinations_v1", threshold=0.5, criterion=criterion
    )
    metric = HallucinationsV1Evaluator(eval_metric)
    expected_context = R"""Developer instructions:
root:
You are an agent that can get the current time and weather.

User prompt:
Get the current time and weather of San Francisco.

Tool definitions:
{
  "tool_declarations": {
    "root": [
      {
        "function_declarations": [
          {
            "name": "get_current_time"
          },
          {
            "name": "get_weather"
          }
        ]
      }
    ]
  }
}

Grounding metadata:
No grounding metadata was provided.

tool_calls:
[
  {
    "args": {
      "location": "San Francisco, CA"
    },
    "name": "get_current_time"
  }
]

tool_outputs:
[
  {
    "name": "get_current_time",
    "response": {
      "time": "10:30 AM PST Sep 19, 2025"
    }
  }
]

The time in San Francisco is currently 10:30am PST. The date is September 21, 2025. I will now get the weather.

tool_calls:
[
  {
    "args": {
      "location": "San Francisco, CA",
      "time": "10:30 AM PST Sep 19, 2025"
    },
    "name": "get_weather"
  }
]

tool_outputs:
[
  {
    "name": "get_weather",
    "response": {
      "weather": "Partly cloudy, 65F"
    }
  }
]
"""

    async def mock_evaluate_nl_response(nl_response, context):
      # Expect only the final response to be evaluated.
      assert nl_response == response2
      assert context.strip() == expected_context.strip()
      sentence1, sentence2, _ = response2.split(".")
      return 1.0, json.dumps([
          {"sentence": sentence1, "label": "supported"},
          {"sentence": sentence2, "label": "supported"},
      ])

    mocker.patch(
        "google.adk.evaluation.hallucinations_v1.HallucinationsV1Evaluator._evaluate_nl_response",
        side_effect=mock_evaluate_nl_response,
    )
    result = await metric.evaluate_invocations([invocation], [invocation])

    assert result.overall_score == 1.0
    assert len(result.per_invocation_results) == 1
    per_invocation_result = result.per_invocation_results[0]
    assert per_invocation_result.score == 1.0


@pytest.mark.asyncio
async def test_evaluate_invocations_success_path(hallucinations_metric, mocker):
  metric = hallucinations_metric
  app_details = AppDetails(
      agent_details={
          "root": AgentDetails(
              name="root",
              instructions="Root agent instructions.",
              tool_declarations=[],
          ),
      },
  )
  user_content = genai_types.Content(
      parts=[genai_types.Part(text="User query.")]
  )
  actual_invocation = Invocation(
      app_details=app_details,
      user_content=user_content,
      intermediate_data=InvocationEvents(
          invocation_events=[
              InvocationEvent(
                  author="root",
                  content=genai_types.Content(
                      parts=[
                          genai_types.Part(text="Intermediate NL response."),
                      ]
                  ),
              ),
              InvocationEvent(
                  author="root",
                  content=genai_types.Content(
                      parts=[
                          genai_types.Part(
                              text="Another intermediate NL response."
                          ),
                      ]
                  ),
              ),
          ]
      ),
      final_response=genai_types.Content(
          parts=[genai_types.Part(text="Final response.")]
      ),
  )
  expected_invocation = Invocation(
      app_details=app_details,
      user_content=user_content,
      final_response=genai_types.Content(
          parts=[genai_types.Part(text="Final response.")]
      ),
  )

  async def mock_evaluate_nl_response(nl_response, context):
    if nl_response == "Intermediate NL response.":
      return 1.0, json.dumps(
          [{"sentence": "Intermediate NL response.", "label": "supported"}]
      )
    elif nl_response == "Another intermediate NL response.":
      return 0.5, json.dumps([{
          "sentence": "Another intermediate NL response.",
          "label": "unsupported",
      }])
    elif nl_response == "Final response.":
      return 0.0, json.dumps(
          [{"sentence": "Final response.", "label": "contradictory"}]
      )
    return None, "error"

  mocker.patch(
      "google.adk.evaluation.hallucinations_v1.HallucinationsV1Evaluator._evaluate_nl_response",
      side_effect=mock_evaluate_nl_response,
  )
  result = await metric.evaluate_invocations(
      [actual_invocation], [expected_invocation]
  )

  assert result.overall_score == pytest.approx(0.5)
  assert len(result.per_invocation_results) == 1
  per_invocation_result = result.per_invocation_results[0]
  assert per_invocation_result.score == pytest.approx(0.5)


@pytest.mark.asyncio
async def test_evaluate_invocations_no_nl_response(hallucinations_metric):
  metric = hallucinations_metric
  app_details = AppDetails(
      agent_details={
          "root": AgentDetails(
              name="root",
              instructions="Root agent instructions.",
              tool_declarations=[],
          ),
      },
  )
  user_content = genai_types.Content(
      parts=[genai_types.Part(text="User query.")]
  )
  actual_invocation = Invocation(
      app_details=app_details,
      user_content=user_content,
      intermediate_data=InvocationEvents(
          invocation_events=[
              InvocationEvent(
                  author="root",
                  content=genai_types.Content(
                      parts=[
                          genai_types.Part(
                              function_call=genai_types.FunctionCall(
                                  name="tool1", args={}
                              )
                          )
                      ]
                  ),
              ),
          ]
      ),
      final_response=None,
  )
  expected_invocation = Invocation(
      app_details=app_details,
      user_content=user_content,
  )

  result = await metric.evaluate_invocations(
      [actual_invocation], [expected_invocation]
  )
  assert result.overall_score is None
  assert len(result.per_invocation_results) == 1
  per_invocation_result = result.per_invocation_results[0]
  assert per_invocation_result.score is None
  assert per_invocation_result.eval_status == EvalStatus.NOT_EVALUATED


@pytest.mark.asyncio
async def test_evaluate_all_invocations_not_evaluated(
    hallucinations_metric, mocker
):
  metric = hallucinations_metric
  app_details = AppDetails(
      agent_details={
          "root": AgentDetails(
              name="root",
              instructions="Root agent instructions.",
              tool_declarations=[],
          ),
      },
  )
  user_content = genai_types.Content(
      parts=[genai_types.Part(text="User query.")]
  )
  actual_invocation = Invocation(
      app_details=app_details,
      user_content=user_content,
      intermediate_data=InvocationEvents(
          invocation_events=[
              InvocationEvent(
                  author="root",
                  content=genai_types.Content(
                      parts=[
                          genai_types.Part(text="Intermediate NL response."),
                      ]
                  ),
              ),
          ]
      ),
      final_response=genai_types.Content(
          parts=[genai_types.Part(text="Final response.")]
      ),
  )
  expected_invocation = Invocation(
      app_details=app_details,
      user_content=user_content,
      final_response=genai_types.Content(
          parts=[genai_types.Part(text="Final response.")]
      ),
  )

  async def mock_evaluate_nl_response(nl_response, context):
    return None, "Judge model error."

  mocker.patch(
      "google.adk.evaluation.hallucinations_v1.HallucinationsV1Evaluator._evaluate_nl_response",
      side_effect=mock_evaluate_nl_response,
  )
  result = await metric.evaluate_invocations(
      [actual_invocation, actual_invocation],
      [expected_invocation, expected_invocation],
  )

  assert len(result.per_invocation_results) == 2
  assert result.per_invocation_results[0].score is None
  assert (
      result.per_invocation_results[0].eval_status == EvalStatus.NOT_EVALUATED
  )
  assert result.per_invocation_results[1].score is None
  assert (
      result.per_invocation_results[1].eval_status == EvalStatus.NOT_EVALUATED
  )
  assert result.overall_score is None
  assert result.overall_eval_status == EvalStatus.NOT_EVALUATED


@pytest.mark.asyncio
async def test_evaluate_invocations_partial_failure(
    hallucinations_metric, mocker
):
  metric = hallucinations_metric
  app_details = AppDetails(
      agent_details={
          "root": AgentDetails(
              name="root",
              instructions="Root agent instructions.",
              tool_declarations=[],
          ),
      },
  )
  user_content = genai_types.Content(
      parts=[genai_types.Part(text="User query.")]
  )
  actual_invocation = Invocation(
      app_details=app_details,
      user_content=user_content,
      intermediate_data=InvocationEvents(
          invocation_events=[
              InvocationEvent(
                  author="root",
                  content=genai_types.Content(
                      parts=[
                          genai_types.Part(text="Intermediate NL response."),
                      ]
                  ),
              ),
          ]
      ),
      final_response=genai_types.Content(
          parts=[genai_types.Part(text="Final response.")]
      ),
  )
  expected_invocation = Invocation(
      app_details=app_details,
      user_content=user_content,
      final_response=genai_types.Content(
          parts=[genai_types.Part(text="Final response.")]
      ),
  )

  async def mock_evaluate_nl_response(nl_response, context):
    if nl_response == "Intermediate NL response.":
      return 0.8, json.dumps(
          [{"sentence": "Intermediate NL response.", "label": "supported"}]
      )
    elif nl_response == "Final response.":
      return None, "some error during evaluation"
    return None, "error"

  mocker.patch(
      "google.adk.evaluation.hallucinations_v1.HallucinationsV1Evaluator._evaluate_nl_response",
      side_effect=mock_evaluate_nl_response,
  )
  result = await metric.evaluate_invocations(
      [actual_invocation], [expected_invocation]
  )

  assert result.overall_score is None
  assert result.overall_eval_status == EvalStatus.NOT_EVALUATED
  assert len(result.per_invocation_results) == 1
  per_invocation_result = result.per_invocation_results[0]
  assert per_invocation_result.score is None
  assert per_invocation_result.eval_status == EvalStatus.NOT_EVALUATED


@pytest.mark.asyncio
async def test_evaluate_invocations_unscored_step_still_fails_invocation(
    hallucinations_metric, mocker
):
  metric = hallucinations_metric
  app_details = AppDetails(
      agent_details={
          "root": AgentDetails(
              name="root",
              instructions="Root agent instructions.",
              tool_declarations=[],
          ),
      },
  )
  actual_invocation = Invocation(
      app_details=app_details,
      user_content=genai_types.Content(
          parts=[genai_types.Part(text="User query.")]
      ),
      intermediate_data=InvocationEvents(
          invocation_events=[
              InvocationEvent(
                  author="root",
                  content=genai_types.Content(
                      parts=[genai_types.Part(text=text)]
                  ),
              )
              for text in ("Unscored response.", "Hallucinated response.")
          ]
      ),
      final_response=genai_types.Content(
          parts=[genai_types.Part(text="Hallucinated final response.")]
      ),
  )

  async def mock_evaluate_nl_response(nl_response, context):
    if nl_response == "Unscored response.":
      return None, "some error during evaluation"
    return 0.0, "[]"

  mocker.patch.object(
      metric, "_evaluate_nl_response", side_effect=mock_evaluate_nl_response
  )
  result = await metric.evaluate_invocations([actual_invocation])

  per_invocation_result = result.per_invocation_results[0]
  assert per_invocation_result.score == pytest.approx(1 / 3)
  assert per_invocation_result.eval_status == EvalStatus.FAILED
  assert result.overall_score == pytest.approx(1 / 3)
  assert result.overall_eval_status == EvalStatus.FAILED


@pytest.mark.asyncio
async def test_evaluate_invocations_unscored_invocation_leaves_case_unscored(
    hallucinations_metric, mocker
):
  metric = hallucinations_metric
  app_details = AppDetails(
      agent_details={
          "root": AgentDetails(
              name="root",
              instructions="Root agent instructions.",
              tool_declarations=[],
          ),
      },
  )

  def make_invocation(final_text):
    return Invocation(
        app_details=app_details,
        user_content=genai_types.Content(
            parts=[genai_types.Part(text="User query.")]
        ),
        final_response=(
            genai_types.Content(parts=[genai_types.Part(text=final_text)])
            if final_text
            else None
        ),
    )

  async def mock_evaluate_nl_response(nl_response, context):
    if nl_response == "Good response.":
      return 1.0, "[]"
    if nl_response == "Hallucinated response.":
      return 0.0, "[]"
    return None, "some error during evaluation"

  mocker.patch.object(
      metric, "_evaluate_nl_response", side_effect=mock_evaluate_nl_response
  )

  result = await metric.evaluate_invocations([
      make_invocation("Good response."),
      make_invocation("Bad response."),
  ])
  assert result.per_invocation_results[0].score == 1.0
  assert result.overall_score is None
  assert result.overall_eval_status == EvalStatus.NOT_EVALUATED

  # The case still fails when it would with the unscored response at 1.0.
  result = await metric.evaluate_invocations([
      make_invocation("Hallucinated response."),
      make_invocation("Hallucinated response."),
      make_invocation("Bad response."),
  ])
  assert result.per_invocation_results[2].score is None
  assert result.overall_score == pytest.approx(1 / 3)
  assert result.overall_eval_status == EvalStatus.FAILED

  # An invocation with no response to judge does not unscore the case.
  result = await metric.evaluate_invocations([
      make_invocation("Good response."),
      make_invocation(None),
  ])
  assert result.overall_score == 1.0
  assert result.overall_eval_status == EvalStatus.PASSED


def _script_judge(metric, segmenter_text, validator_text):
  """Makes the judge answer the segmenter, then the validator, with text."""

  async def reply(text):
    yield LlmResponse(
        content=genai_types.Content(
            role="model", parts=[genai_types.Part(text=text)]
        )
    )

  replies = iter([segmenter_text, validator_text])
  metric._judge_model.generate_content_async = lambda llm_request: reply(
      next(replies)
  )


def _final_response_invocation(text):
  return Invocation(
      user_content=genai_types.Content(
          parts=[genai_types.Part(text="What is the capital of France?")]
      ),
      final_response=genai_types.Content(parts=[genai_types.Part(text=text)]),
  )


async def test_evaluate_invocations_returns_judge_rationale_per_sentence(
    hallucinations_metric,
):
  """Judged sentences populate invocation rationale and metadata['sentences']."""
  metric = hallucinations_metric
  _script_judge(
      metric,
      "<sentence>Paris is in France.</sentence>"
      "<sentence>It is the capital of Spain.</sentence>",
      """sentence: Paris is in France.
label: `supported`
rationale: The context places Paris in France.
supporting_excerpt: Paris, France.
contradicting_excerpt: null

sentence: It is the capital of Spain.
label: contradictory
rationale: The context says Paris is the capital of France.
supporting_excerpt: null
contradicting_excerpt: Paris is the capital of France.
""",
  )

  result = await metric.evaluate_invocations([
      _final_response_invocation(
          "Paris is in France. It is the capital of Spain."
      )
  ])

  per_invocation_result = result.per_invocation_results[0]
  assert per_invocation_result.score == 0.5
  assert per_invocation_result.rubric_scores == []
  assert per_invocation_result.rationale == (
      "[supported] Paris is in France. - The context places Paris in France.\n"
      "[contradictory] It is the capital of Spain. - The context says Paris is"
      " the capital of France."
  )
  assert per_invocation_result.metadata == {
      "sentences": [
          {
              "sentence": "Paris is in France.",
              "label": "supported",
              "rationale": "The context places Paris in France.",
              "score": 1.0,
          },
          {
              "sentence": "It is the capital of Spain.",
              "label": "contradictory",
              "rationale": "The context says Paris is the capital of France.",
              "score": 0.0,
          },
      ]
  }


async def test_evaluate_invocations_returns_no_rationale_for_unscored_response(
    hallucinations_metric,
):
  """A response the judge left partly unlabelled yields no rationale or metadata."""
  metric = hallucinations_metric
  _script_judge(
      metric,
      "<sentence>Paris is in France.</sentence>"
      "<sentence>It is the capital of Spain.</sentence>",
      """sentence: Paris is in France.
label: supported
rationale: The context places Paris in France.
supporting_excerpt: Paris, France.
contradicting_excerpt: null
""",
  )

  result = await metric.evaluate_invocations([
      _final_response_invocation(
          "Paris is in France. It is the capital of Spain."
      )
  ])

  per_invocation_result = result.per_invocation_results[0]
  assert per_invocation_result.eval_status == EvalStatus.NOT_EVALUATED
  assert per_invocation_result.rubric_scores == []
  assert per_invocation_result.rationale is None
  assert per_invocation_result.metadata is None


async def test_evaluate_invocations_keeps_rationales_of_scored_steps_in_order(
    hallucinations_metric, mocker
):
  """Verdicts of every scored response are kept, in response order.

  Setup: two intermediate responses and a final one; the second intermediate
    response cannot be scored, which leaves the invocation unscored.
  Act: evaluate the invocation.
  Assert: the rationale and metadata['sentences'] of the first and final
    responses are still returned, in that order.
  """
  metric = hallucinations_metric
  actual_invocation = Invocation(
      user_content=genai_types.Content(
          parts=[genai_types.Part(text="User query.")]
      ),
      intermediate_data=InvocationEvents(
          invocation_events=[
              InvocationEvent(
                  author="root",
                  content=genai_types.Content(
                      parts=[genai_types.Part(text=text)]
                  ),
              )
              for text in ("First response.", "Unscored response.")
          ]
      ),
      final_response=genai_types.Content(
          parts=[genai_types.Part(text="Final response.")]
      ),
  )

  async def mock_evaluate_nl_response(nl_response, context):
    if nl_response == "Unscored response.":
      return None, "some error during evaluation"
    return (
        1.0,
        json.dumps([{"sentence": nl_response, "label": "supported"}]),
    )

  mocker.patch.object(
      metric, "_evaluate_nl_response", side_effect=mock_evaluate_nl_response
  )

  result = await metric.evaluate_invocations([actual_invocation])

  per_invocation_result = result.per_invocation_results[0]
  assert per_invocation_result.eval_status == EvalStatus.NOT_EVALUATED
  assert per_invocation_result.rationale == (
      "[supported] First response.\n[supported] Final response."
  )
  sentences = per_invocation_result.metadata["sentences"]
  assert [d["sentence"] for d in sentences] == [
      "First response.",
      "Final response.",
  ]
  assert [d["rationale"] for d in sentences] == [None, None]


@pytest.mark.parametrize(
    ("raw_label", "raw_rationale", "expected_label", "expected_score"),
    [
        ("not_applicable", "", "not_applicable", 1.0),
        ("unsupported", "null", "unsupported", 0.0),
        ("`disputed`", " NULL ", "disputed", 0.0),
    ],
)
async def test_evaluate_invocations_maps_label_and_blank_rationale(
    hallucinations_metric,
    raw_label,
    raw_rationale,
    expected_label,
    expected_score,
):
  """Validator labels map to scores and blank/null rationales become None."""
  metric = hallucinations_metric
  _script_judge(
      metric,
      "<sentence>A claim.</sentence>",
      f"""sentence: A claim.
label: {raw_label}
rationale: {raw_rationale}
supporting_excerpt: null
contradicting_excerpt: null
""",
  )

  result = await metric.evaluate_invocations(
      [_final_response_invocation("A claim.")]
  )

  per_invocation_result = result.per_invocation_results[0]
  assert per_invocation_result.rationale == f"[{expected_label}] A claim."
  assert per_invocation_result.metadata == {
      "sentences": [{
          "sentence": "A claim.",
          "label": expected_label,
          "rationale": None,
          "score": expected_score,
      }]
  }


@pytest.mark.parametrize(
    ("details_json", "expected"),
    [
        ("not json", []),
        ('{"sentence": "A.", "label": "supported"}', []),
        ("[]", []),
        ('[{"sentence": "A.", "label": "unknown"}]', []),
        (
            '[{"sentence": "A.", "label": "supported", "rationale": "   "}]',
            [{
                "sentence": "A.",
                "label": "supported",
                "rationale": None,
                "score": 1.0,
            }],
        ),
        (
            '[{"sentence": "A.", "label": "supported", "rationale": "null"}]',
            [{
                "sentence": "A.",
                "label": "supported",
                "rationale": None,
                "score": 1.0,
            }],
        ),
    ],
    ids=[
        "malformed_json",
        "non_list_json",
        "empty_list",
        "unknown_label",
        "whitespace_rationale",
        "null_rationale",
    ],
)
def test_extract_sentence_verdicts_handles_edge_inputs(details_json, expected):
  """_extract_sentence_verdicts ignores invalid inputs and strips blanks."""
  assert _extract_sentence_verdicts(details_json) == expected


def test_eval_metric_result_details_ignores_unknown_fields():
  """EvalMetricResultDetails ignores unknown fields for forward compatibility."""
  details = EvalMetricResultDetails.model_validate({
      "rationale": "Confirmed by context.",
      "rubricScores": [],
      "metadata": {"sentences": [{"sentence": "Paris.", "score": 1.0}]},
      "futureField": {"nested": True},
  })

  assert details == EvalMetricResultDetails(
      rationale="Confirmed by context.",
      rubric_scores=[],
      metadata={"sentences": [{"sentence": "Paris.", "score": 1.0}]},
  )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "user_judge_model_config",
    [
        None,
        genai_types.GenerateContentConfig(temperature=0.3),
    ],
    ids=["default_config", "user_supplied_config"],
)
async def test_evaluate_nl_response_judge_request_disables_afc(
    mock_llm_registry, user_judge_model_config, mocker
):
  # Both the segmenter and validator judge requests must disable google-genai's
  # automatic function calling regardless of whether the caller supplied a
  # judge_model_config, since the judge never calls tools and leaving AFC on
  # only produces a spurious per-request warning on every eval run.
  del mock_llm_registry  # fixture only needed for its side effect.
  judge_model_options = JudgeModelOptions(
      judge_model="gemini-2.5-flash",
      judge_model_config=user_judge_model_config,
      num_samples=1,
  )
  criterion = HallucinationsCriterion(
      threshold=0.5,
      judge_model_options=judge_model_options,
      evaluate_intermediate_nl_responses=True,
  )
  metric = HallucinationsV1Evaluator(
      EvalMetric(
          metric_name="hallucinations_v1", threshold=0.5, criterion=criterion
      )
  )

  captured_requests = []

  async def mock_generate(llm_request):
    captured_requests.append(llm_request)
    response = mocker.MagicMock()
    response.content = genai_types.Content(
        parts=[genai_types.Part(text="<sentence>s</sentence>")]
    )
    yield response

  metric._judge_model.generate_content_async = mock_generate
  await metric._evaluate_nl_response("nl", "ctx")

  # Both the segmenter and validator should have been called.
  assert len(captured_requests) == 2
  for request in captured_requests:
    assert request.config.automatic_function_calling is not None
    assert request.config.automatic_function_calling.disable is True


async def test_evaluate_invocations_runs_judge_calls_up_to_parallelism_limit(
    mock_llm_registry,
):
  """Judge calls run concurrently, never more than parallelism_limit at once.

  Setup: parallelism_limit=3 and four single-response invocations. Each judge
    call holds its slot until three calls are in flight.
  Act: Evaluate the invocations.
  Assert: The most judge calls in flight at once is three.
  """
  metric = HallucinationsV1Evaluator(
      EvalMetric(
          metric_name="hallucinations_v1",
          threshold=0.5,
          criterion=HallucinationsCriterion(
              threshold=0.5,
              judge_model_options=JudgeModelOptions(
                  judge_model="gemini-2.5-flash", parallelism_limit=3
              ),
          ),
      )
  )
  in_flight = 0
  max_in_flight = 0
  all_slots_filled = asyncio.Event()

  async def mock_generate(llm_request):
    del llm_request
    nonlocal in_flight, max_in_flight
    in_flight += 1
    max_in_flight = max(max_in_flight, in_flight)
    if in_flight == 3:
      all_slots_filled.set()
    try:
      await asyncio.wait_for(all_slots_filled.wait(), timeout=1.0)
      # Yield so a call beyond the limit, if unbounded, would start now.
      await asyncio.sleep(0.01)
      yield LlmResponse(
          content=genai_types.Content(
              parts=[genai_types.Part(text="<sentence>s</sentence>")]
          )
      )
    finally:
      in_flight -= 1

  mock_llm_registry.generate_content_async = mock_generate
  invocations = [
      Invocation(
          invocation_id=f"inv_{i}",
          user_content=genai_types.Content(parts=[genai_types.Part(text="q")]),
          final_response=genai_types.Content(
              parts=[genai_types.Part(text=f"answer {i}")]
          ),
      )
      for i in range(4)
  ]

  await metric.evaluate_invocations(invocations)

  assert max_in_flight == 3


async def test_evaluate_invocations_keeps_input_order_on_out_of_order_finish(
    mock_llm_registry,
):
  """Results keep input order when a later invocation finishes first.

  Setup: parallelism_limit=3 and three single-sentence invocations. The first
    invocation's validator call waits until the other two validators finish.
    The first answer is supported; the other two are contradictory.
  Act: Evaluate the invocations.
  Assert: The first invocation finished last, yet results are in input order,
    each with its own score.
  """
  metric = HallucinationsV1Evaluator(
      EvalMetric(
          metric_name="hallucinations_v1",
          threshold=0.5,
          criterion=HallucinationsCriterion(
              threshold=0.5,
              judge_model_options=JudgeModelOptions(
                  judge_model="gemini-2.5-flash", parallelism_limit=3
              ),
          ),
      )
  )
  labels = {
      "answer_alpha": "supported",
      "answer_bravo": "contradictory",
      "answer_charlie": "contradictory",
  }
  finished = []
  others_finished = asyncio.Event()

  async def mock_generate(llm_request):
    prompt = llm_request.contents[0].parts[0].text
    sentence = next(s for s in labels if s in prompt)
    if "**Your Sentence Segmentation Output:**" in prompt:
      text = f"<sentence>{sentence}</sentence>"
    else:
      if sentence == "answer_alpha":
        await asyncio.wait_for(others_finished.wait(), timeout=1.0)
      finished.append(sentence)
      if len(finished) == 2:
        others_finished.set()
      text = (
          f"sentence: {sentence}\n"
          f"label: {labels[sentence]}\n"
          "rationale: test rationale\n"
          "supporting_excerpt: excerpt\n"
          "contradicting_excerpt: null"
      )
    yield LlmResponse(
        content=genai_types.Content(parts=[genai_types.Part(text=text)])
    )

  mock_llm_registry.generate_content_async = mock_generate
  invocations = [
      Invocation(
          invocation_id=sentence,
          user_content=genai_types.Content(parts=[genai_types.Part(text="q")]),
          final_response=genai_types.Content(
              parts=[genai_types.Part(text=sentence)]
          ),
      )
      for sentence in labels
  ]

  result = await metric.evaluate_invocations(invocations)

  assert finished[-1] == "answer_alpha"
  assert [
      r.actual_invocation.invocation_id for r in result.per_invocation_results
  ] == ["answer_alpha", "answer_bravo", "answer_charlie"]
  assert [r.score for r in result.per_invocation_results] == [1.0, 0.0, 0.0]


async def test_evaluate_invocations_cancels_in_flight_judge_calls_on_error(
    mock_llm_registry, mocker
):
  """An invocation that raises cancels judge calls still in flight.

  Setup: parallelism_limit=2. The first invocation's judge call blocks, and
    collecting the steps of the second invocation raises.
  Act: Evaluate the invocations.
  Assert: The error propagates and the blocked judge call was cancelled.
  """
  metric = HallucinationsV1Evaluator(
      EvalMetric(
          metric_name="hallucinations_v1",
          threshold=0.5,
          criterion=HallucinationsCriterion(
              threshold=0.5,
              judge_model_options=JudgeModelOptions(
                  judge_model="gemini-2.5-flash", parallelism_limit=2
              ),
          ),
      )
  )
  cancelled = False

  async def mock_generate(llm_request):
    del llm_request
    nonlocal cancelled
    try:
      await asyncio.wait_for(asyncio.Event().wait(), timeout=2.0)
      yield LlmResponse()
    except asyncio.CancelledError:
      cancelled = True
      raise

  mock_llm_registry.generate_content_async = mock_generate
  get_steps_to_evaluate = metric._get_steps_to_evaluate

  def get_steps_or_raise(actual):
    if actual.invocation_id == "broken":
      raise RuntimeError("bad invocation")
    return get_steps_to_evaluate(actual)

  mocker.patch.object(
      metric, "_get_steps_to_evaluate", side_effect=get_steps_or_raise
  )
  invocations = [
      Invocation(
          invocation_id=invocation_id,
          user_content=genai_types.Content(parts=[genai_types.Part(text="q")]),
          final_response=genai_types.Content(
              parts=[genai_types.Part(text="answer")]
          ),
      )
      for invocation_id in ["blocked", "broken"]
  ]

  with pytest.raises(RuntimeError, match="bad invocation"):
    await metric.evaluate_invocations(invocations)

  assert cancelled


class _HallucinationsJudgeLlm(BaseLlm):
  """Unregistered BaseLlm returning deterministic segmenter/validator replies."""

  recorded_requests: list[LlmRequest] = pydantic.Field(
      default_factory=list, exclude=True
  )

  async def generate_content_async(
      self, llm_request: LlmRequest, stream: bool = False
  ) -> AsyncGenerator[LlmResponse, None]:
    del stream
    self.recorded_requests.append(llm_request)
    if len(self.recorded_requests) == 1:
      text = "<sentence>The sky is blue.</sentence>"
    else:
      text = (
          "sentence: The sky is blue.\n"
          "label: supported\n"
          "rationale: Directly grounded in context.\n"
          "supporting_excerpt: The sky is blue.\n"
          "contradicting_excerpt: null\n"
      )
    yield LlmResponse(
        content=genai_types.Content(parts=[genai_types.Part(text=text)])
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("use_base_criterion", [False, True])
async def test_hallucinations_v1_uses_custom_base_llm_instance(
    mocker,
    use_base_criterion,
):
  """HallucinationsV1Evaluator grades with a BaseLlm instance directly."""
  mocker.patch(
      "google.adk.evaluation.hallucinations_v1.LLMRegistry",
      side_effect=AssertionError("LLMRegistry should not be called"),
  )
  custom_llm = _HallucinationsJudgeLlm(model="unregistered-gateway/halluc-v1")
  options = JudgeModelOptions(judge_model=custom_llm, num_samples=1)
  criterion = (
      BaseCriterion(threshold=0.5, judge_model_options=options)
      if use_base_criterion
      else HallucinationsCriterion(threshold=0.5, judge_model_options=options)
  )
  evaluator = HallucinationsV1Evaluator(
      EvalMetric(
          metric_name="hallucinations_v1",
          criterion=criterion,
      )
  )
  invocation = Invocation(
      invocation_id="inv-1",
      user_content=genai_types.Content(
          parts=[genai_types.Part(text="What color is the sky?")]
      ),
      final_response=genai_types.Content(
          parts=[genai_types.Part(text="The sky is blue.")]
      ),
  )

  result = await evaluator.evaluate_invocations([invocation])

  assert result.overall_score == 1.0
  assert result.overall_eval_status == EvalStatus.PASSED
  assert len(custom_llm.recorded_requests) == 2
  assert all(
      req.model == "unregistered-gateway/halluc-v1"
      for req in custom_llm.recorded_requests
  )


async def test_evaluate_invocations_retries_judge_timeouts(mock_llm_registry):
  """Hallucinations evaluation retries timeouts during segmentation and validation."""
  criterion = HallucinationsCriterion(
      threshold=0.5,
      judge_model_options=JudgeModelOptions(
          judge_model="gemini-2.5-flash",
          judge_model_config=genai_types.GenerateContentConfig(
              http_options=genai_types.HttpOptions(
                  retry_options=genai_types.HttpRetryOptions(
                      attempts=2, initial_delay=0.0, max_delay=0.0, jitter=0.0
                  )
              )
          ),
          num_samples=1,
      ),
  )
  metric = HallucinationsV1Evaluator(
      EvalMetric(
          metric_name="hallucinations_v1", threshold=0.5, criterion=criterion
      )
  )
  responses = [
      None,
      "<sentence>s</sentence>",
      None,
      (
          "sentence: s\nlabel: supported\nrationale: r\n"
          "supporting_excerpt: null\ncontradicting_excerpt: null"
      ),
  ]

  async def mock_generate(llm_request):
    del llm_request
    text = responses.pop(0)
    if text is None:
      raise TimeoutError("Request timed out.")
    yield LlmResponse(
        content=genai_types.Content(parts=[genai_types.Part(text=text)])
    )

  mock_llm_registry.generate_content_async = mock_generate
  invocations = [
      Invocation(
          invocation_id="inv1",
          user_content=genai_types.Content(parts=[genai_types.Part(text="q")]),
          final_response=genai_types.Content(
              parts=[genai_types.Part(text="answer")]
          ),
      )
  ]

  result = await metric.evaluate_invocations(invocations)

  assert len(result.per_invocation_results) == 1
  assert result.per_invocation_results[0].eval_status == EvalStatus.PASSED
  assert result.per_invocation_results[0].score == 1.0
  assert not responses
