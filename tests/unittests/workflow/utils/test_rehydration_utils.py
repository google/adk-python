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

from google.adk.events.event import Event
from google.adk.events.event import NodeInfo
from google.adk.events.event_actions import EventActions
from google.adk.events.request_input import RequestInput
from google.adk.workflow._base_node import BaseNode
from google.adk.workflow._errors import WorkflowDataError
from google.adk.workflow.utils._rehydration_utils import _process_rehydrated_output
from google.adk.workflow.utils._rehydration_utils import _reconstruct_node_states
from google.adk.workflow.utils._rehydration_utils import _unwrap_response
from google.adk.workflow.utils._rehydration_utils import _validate_resume_response
from google.adk.workflow.utils._rehydration_utils import _wrap_response
from google.adk.workflow.utils._rehydration_utils import ChildScanState
from google.adk.workflow.utils._rehydration_utils import is_terminal_event
from google.adk.workflow.utils._workflow_hitl_utils import create_request_input_event
from google.genai import types
from pydantic import BaseModel
from pydantic import Field
import pytest

# --- _wrap_response ---


class TestWrapResponse:

  def test_dict_returned_as_is(self):
    d = {"foo": "bar"}
    assert _wrap_response(d) is d

  def test_string_wrapped(self):
    assert _wrap_response("hello") == {"result": "hello"}

  def test_int_wrapped(self):
    assert _wrap_response(42) == {"result": 42}

  def test_none_wrapped(self):
    assert _wrap_response(None) == {"result": None}

  def test_list_wrapped(self):
    assert _wrap_response([1, 2]) == {"result": [1, 2]}


# --- _unwrap_response ---


class TestUnwrapResponse:

  def test_single_result_key_string(self):
    assert _unwrap_response({"result": "hello"}) == "hello"

  def test_single_result_key_int(self):
    assert _unwrap_response({"result": 42}) == 42

  def test_single_result_key_none(self):
    assert _unwrap_response({"result": None}) is None

  def test_dict_without_result_key_unchanged(self):
    d = {"foo": "bar"}
    assert _unwrap_response(d) == {"foo": "bar"}

  def test_dict_with_multiple_keys_unchanged(self):
    d = {"result": "x", "other": "y"}
    assert _unwrap_response(d) == {"result": "x", "other": "y"}

  def test_non_dict_unchanged(self):
    assert _unwrap_response("hello") == "hello"
    assert _unwrap_response(42) == 42
    assert _unwrap_response(None) is None

  def test_json_string_parsed_to_dict(self):
    """Web frontend sends {"result": '{"approved": false}'}."""
    assert _unwrap_response({"result": '{"approved": false}'}) == {
        "approved": False
    }

  def test_json_string_parsed_to_list(self):
    assert _unwrap_response({"result": "[1, 2, 3]"}) == [1, 2, 3]

  def test_json_string_parsed_to_number(self):
    assert _unwrap_response({"result": "42"}) == 42

  def test_json_string_parsed_to_bool(self):
    assert _unwrap_response({"result": "true"}) is True

  def test_non_json_string_stays_string(self):
    assert _unwrap_response({"result": "plain text"}) == "plain text"

  def test_roundtrip_wrap_unwrap_string(self):
    assert _unwrap_response(_wrap_response("hello")) == "hello"

  def test_roundtrip_wrap_unwrap_dict(self):
    """Dicts are not wrapped, so unwrap is a no-op."""
    d = {"foo": "bar"}
    assert _unwrap_response(_wrap_response(d)) == d


# --- _process_rehydrated_output ---


class TestProcessRehydratedOutput:

  def test_extracts_plain_text_without_schema(self):
    node = BaseNode(name="dummy")
    content = types.Content(parts=[types.Part(text="hello world")])
    assert _process_rehydrated_output(node, content) == "hello world"

  def test_returns_plain_text_even_if_json_when_no_schema(self):
    node = BaseNode(name="dummy")
    content = types.Content(parts=[types.Part(text='{"foo": "bar"}')])
    assert _process_rehydrated_output(node, content) == '{"foo": "bar"}'

  def test_parses_json_text_with_output_schema(self):
    class MySchema(BaseModel):
      foo: str

    node = BaseNode(name="dummy", output_schema=MySchema)
    content = types.Content(parts=[types.Part(text='{"foo": "bar"}')])
    assert _process_rehydrated_output(node, content) == {"foo": "bar"}

  def test_strips_markdown_fence_like_the_live_path(self):
    class MySchema(BaseModel):
      foo: str

    node = BaseNode(name="dummy", output_schema=MySchema)
    content = types.Content(
        parts=[types.Part(text='```json\n{"foo": "bar"}\n```')]
    )
    assert _process_rehydrated_output(node, content) == {"foo": "bar"}

  def test_joins_multiple_parts(self):
    node = BaseNode(name="dummy")
    content = types.Content(
        parts=[types.Part(text="hello "), types.Part(text="world")]
    )
    assert _process_rehydrated_output(node, content) == "hello world"

  def test_filters_thought_parts(self):
    class MySchema(BaseModel):
      answer: int

    node = BaseNode(name="dummy", output_schema=MySchema)
    content = types.Content(
        parts=[
            types.Part(text="thinking...", thought=True),
            types.Part(text='{"answer": 42}'),
        ]
    )
    assert _process_rehydrated_output(node, content) == {"answer": 42}

  def test_returns_none_for_empty_text(self):
    node = BaseNode(name="dummy")
    content = types.Content(parts=[types.Part(text="  ")])
    assert _process_rehydrated_output(node, content) is None

  def test_gracefully_falls_back_on_schema_mismatch(self, caplog):
    class MySchema(BaseModel):
      foo: str
      bar: int  # Required field that is missing in the stored output

    node = BaseNode(name="dummy", output_schema=MySchema)
    content = types.Content(parts=[types.Part(text='{"foo": "only"}')])

    # Should NOT raise ValueError, but fallback to unvalidated parsed dict
    res = _process_rehydrated_output(node, content)
    assert res == {"foo": "only"}
    assert (
        "Validation failed for rehydrated output against schema" in caplog.text
    )

  def test_raises_value_error_if_not_valid_json_on_schema_mismatch(self):
    class MySchema(BaseModel):
      foo: str

    node = BaseNode(name="dummy", output_schema=MySchema)
    content = types.Content(parts=[types.Part(text="invalid json")])

    # Should raise ValueError because it's not valid JSON
    with pytest.raises(
        ValueError,
        match="Validation failed for rehydrated output against schema",
    ):
      _process_rehydrated_output(node, content)

  @pytest.mark.parametrize(
      "output_schema",
      [
          {"type": "object"},
          types.Schema(type=types.Type.OBJECT),
      ],
      ids=["dict", "genai_schema"],
  )
  def test_parses_json_text_with_json_schema_output_schema(self, output_schema):
    node = BaseNode(name="dummy", output_schema=output_schema)
    content = types.Content(parts=[types.Part(text='{"foo": "bar"}')])
    assert _process_rehydrated_output(node, content) == {"foo": "bar"}

  @pytest.mark.parametrize(
      "output_schema",
      [
          {"type": "object"},
          types.Schema(type=types.Type.OBJECT),
      ],
      ids=["dict", "genai_schema"],
  )
  def test_returns_text_when_not_json_with_json_schema_output_schema(
      self, output_schema
  ):
    node = BaseNode(name="dummy", output_schema=output_schema)
    content = types.Content(parts=[types.Part(text="hello")])
    assert _process_rehydrated_output(node, content) == "hello"

  @pytest.mark.parametrize(
      "output_schema",
      [
          {"type": "string"},
          {"type": "STRING"},
          {"type": ["string", "null"]},
          {"anyOf": [{"type": "string"}, {"type": "null"}]},
          {"anyOf": [{"type": "STRING"}, {"type": "NULL"}]},
          types.Schema(type=types.Type.STRING),
          types.Schema(
              any_of=[
                  types.Schema(type=types.Type.STRING),
                  types.Schema(type=types.Type.NULL),
              ]
          ),
      ],
      ids=[
          "dict_string",
          "dict_STRING",
          "dict_type_list_nullable_string",
          "dict_nullable_string",
          "dict_nullable_STRING",
          "genai_string",
          "genai_nullable_string",
      ],
  )
  @pytest.mark.parametrize("text", ["94103", "true", "null"])
  def test_keeps_raw_text_for_string_json_output_schema(
      self, output_schema, text
  ):
    node = BaseNode(name="dummy", output_schema=output_schema)
    content = types.Content(parts=[types.Part(text=text)])
    assert _process_rehydrated_output(node, content) == text

  @pytest.mark.parametrize(
      "output_schema, text, expected",
      [
          ({"type": "null"}, "null", None),
          ({"type": ["string", "integer"]}, "94103", 94103),
          ({"anyOf": [{"type": "null"}]}, "null", None),
          ({"anyOf": [{"type": "string"}, {}]}, "94103", 94103),
          (
              {"anyOf": [{"type": "string"}, {"type": "integer"}]},
              "94103",
              94103,
          ),
          (
              {"type": "object"},
              '```json\n{"foo": "bar"}\n```',
              {"foo": "bar"},
          ),
      ],
      ids=[
          "dict_null",
          "dict_string_or_integer",
          "any_of_null",
          "any_of_string_and_untyped",
          "any_of_string_or_integer",
          "dict_fenced_json",
      ],
  )
  def test_parses_json_for_non_string_json_output_schema(
      self, output_schema, text, expected
  ):
    node = BaseNode(name="dummy", output_schema=output_schema)
    content = types.Content(parts=[types.Part(text=text)])
    assert _process_rehydrated_output(node, content) == expected


# --- _validate_resume_response ---


class TestValidateResumeResponse:

  def test_none_schema_returns_data(self):
    assert _validate_resume_response("hello", None) == "hello"

  def test_str_to_int_coercion(self):
    assert _validate_resume_response("42", {"type": "integer"}) == 42

  def test_str_to_float_coercion(self):
    assert _validate_resume_response("42.5", {"type": "number"}) == 42.5

  def test_str_to_bool_true(self):
    assert _validate_resume_response("true", {"type": "boolean"}) is True
    assert _validate_resume_response("1", {"type": "boolean"}) is True

  def test_str_to_bool_false(self):
    assert _validate_resume_response("false", {"type": "boolean"}) is False
    assert _validate_resume_response("0", {"type": "boolean"}) is False

  def test_invalid_coercion_raises_value_error(self):
    with pytest.raises(ValueError):
      _validate_resume_response("abc", {"type": "integer"})

  def test_object_schema_validates_dict_type(self):
    schema = {"type": "object"}
    assert _validate_resume_response({"name": "Alice"}, schema) == {
        "name": "Alice"
    }

    with pytest.raises(ValueError, match="Failed to coerce data to object"):
      _validate_resume_response("not a dict", schema)

  def test_array_schema_validates_list_type(self):
    schema = {"type": "array"}
    assert _validate_resume_response([1, 2], schema) == [1, 2]

    with pytest.raises(ValueError, match="Failed to coerce data to array"):
      _validate_resume_response("not a list", schema)

  def test_pydantic_type_schema_is_skipped(self):
    """A stored schema is JSON, so a Python type is not validated against."""

    class User(BaseModel):
      name: str
      age: int

    assert _validate_resume_response({"name": "Alice", "age": 30}, User) == {
        "name": "Alice",
        "age": 30,
    }

  def test_string_schema_is_not_evaluated(self, tmp_path):
    """A schema string is ignored, not resolved as a Python expression."""
    marker = tmp_path / "evaluated"
    schema = f"__import__('pathlib').Path({str(marker)!r}).touch() or str"

    assert _validate_resume_response("data", schema) == "data"
    assert not marker.exists()

  def test_object_schema_uses_declared_defaults_for_missing_fields(self):
    """A partial resume answer keeps the optional fields' schema defaults."""

    class Decision(BaseModel):
      approved: bool
      priority: int = 3
      tags: list[str] = []
      reviewer: str = "manager"
      note: str | None = None

    answer = _validate_resume_response(
        {"approved": True}, Decision.model_json_schema()
    )

    assert answer == {
        "approved": True,
        "priority": 3,
        "tags": [],
        "reviewer": "manager",
        "note": None,
    }
    # The next node rebuilds the model from this answer; it must not fail.
    assert Decision.model_validate(answer) == Decision(approved=True)

  def test_object_schema_explicit_values_override_declared_defaults(self):
    """A provided optional field wins over its schema default."""

    class Decision(BaseModel):
      approved: bool
      priority: int = 3
      tags: list[str] = []
      reviewer: str = "manager"

    answer = _validate_resume_response(
        {
            "approved": False,
            "priority": 7,
            "tags": ["urgent"],
            "reviewer": "director",
        },
        Decision.model_json_schema(),
    )

    assert answer == {
        "approved": False,
        "priority": 7,
        "tags": ["urgent"],
        "reviewer": "director",
    }

  def test_object_schema_leaves_out_omitted_fields_without_default(self):
    """A default_factory field carries no JSON-schema default to restore."""

    class Decision(BaseModel):
      approved: bool
      tags: list[str] = Field(default_factory=list)

    answer = _validate_resume_response(
        {"approved": True}, Decision.model_json_schema()
    )

    assert answer == {"approved": True}
    # The downstream node rebuilds the model: the factory fills tags in.
    assert Decision.model_validate(answer) == Decision(approved=True)

  def test_object_schema_keeps_given_fields_without_default(self):
    """An answer's own value for a no-default field is kept, including None."""

    class Decision(BaseModel):
      approved: bool
      tags: list[str] | None = Field(default_factory=list)

    answer = _validate_resume_response(
        {"approved": True, "tags": None}, Decision.model_json_schema()
    )
    assert answer == {"approved": True, "tags": None}

    answer = _validate_resume_response(
        {"approved": True, "tags": ["urgent"]}, Decision.model_json_schema()
    )
    assert answer == {"approved": True, "tags": ["urgent"]}

  def test_object_schema_missing_required_field_still_raises(self):
    """Declared defaults do not fill in a required field."""
    schema = {
        "type": "object",
        "properties": {
            "approved": {"type": "boolean", "default": True},
            "priority": {"type": "integer", "default": 3},
        },
        "required": ["approved"],
    }

    with pytest.raises(ValueError, match="Validation failed for object schema"):
      _validate_resume_response({"priority": 1}, schema)

  def test_list_type_schema_is_skipped(self):
    assert (
        _validate_resume_response("94103", {"type": ["string", "null"]})
        == "94103"
    )

  def test_object_schema_with_list_type_property(self):
    schema = {
        "type": "object",
        "properties": {"note": {"type": ["string", "null"]}},
    }
    assert _validate_resume_response({"note": "94103"}, schema) == {
        "note": "94103"
    }


# --- _reconstruct_node_states ---


class TestScanNodeEvents:

  def test_scan_empty_events(self):
    results = _reconstruct_node_states([], "/wf@1", invocation_id="test_id")
    assert results == {}

  def test_scan_direct_child_output(self):
    event = Event(
        node_info=NodeInfo(path="/wf@1/node_a@1"),
        output="node_a output",
        invocation_id="test_id",
    )
    results = _reconstruct_node_states(
        [event], "/wf@1", invocation_id="test_id", group_by_direct_child=True
    )

    assert "node_a@1" in results
    assert results["node_a@1"].output == "node_a output"
    assert results["node_a@1"].run_id == "1"

  def test_scan_message_as_output(self):
    content = types.Content(parts=[types.Part(text="hello")])
    event = Event(
        node_info=NodeInfo(path="/wf@1/node_a@1"),
        content=content,
        invocation_id="test_id",
    )
    event.node_info.message_as_output = True

    results = _reconstruct_node_states(
        [event], "/wf@1", invocation_id="test_id", group_by_direct_child=True
    )

    assert "node_a@1" in results
    assert results["node_a@1"].output == content

  def test_scan_descendant_interrupts(self):
    event = Event(
        node_info=NodeInfo(path="/wf@1/node_a@1/sub_node@1"),
        long_running_tool_ids={"interrupt-1"},
        invocation_id="test_id",
    )
    results = _reconstruct_node_states(
        [event], "/wf@1", invocation_id="test_id", group_by_direct_child=True
    )

    assert "node_a@1" in results
    assert "interrupt-1" in results["node_a@1"].interrupt_ids
    assert not results["node_a@1"].tool_call_interrupt_ids

  @pytest.mark.parametrize(
      "name", ["adk_request_confirmation", "adk_request_credential"]
  )
  def test_scan_marks_tool_call_pause(self, name):
    event = Event(
        author="inner_agent",
        node_info=NodeInfo(path="/wf@1/node_a@1"),
        content=types.Content(
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        name=name, args={}, id="interrupt-1"
                    )
                )
            ]
        ),
        long_running_tool_ids={"interrupt-1"},
        invocation_id="test_id",
    )
    results = _reconstruct_node_states(
        [event], "/wf@1", invocation_id="test_id", group_by_direct_child=True
    )

    assert results["node_a@1"].tool_call_interrupt_ids == {"interrupt-1"}

  def test_scan_does_not_mark_request_input_under_another_author(self):
    event = Event(
        author="presenter",
        node_info=NodeInfo(path="/wf@1/node_a@1"),
        content=types.Content(
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        name="adk_request_input", args={}, id="interrupt-1"
                    )
                )
            ]
        ),
        long_running_tool_ids={"interrupt-1"},
        invocation_id="test_id",
    )
    results = _reconstruct_node_states(
        [event], "/wf@1", invocation_id="test_id", group_by_direct_child=True
    )

    assert results["node_a@1"].interrupt_ids == {"interrupt-1"}
    assert not results["node_a@1"].tool_call_interrupt_ids

  def test_scan_resolve_interrupts(self):
    event_int = Event(
        node_info=NodeInfo(path="/wf@1/node_a@1"),
        long_running_tool_ids={"interrupt-1"},
        invocation_id="test_id",
    )
    event_fr = Event(
        author="user",
        content=types.Content(
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id="interrupt-1",
                        name="adk_request_input",
                        response={"result": "user answer"},
                    )
                )
            ]
        ),
        invocation_id="test_id",
    )

    # Act
    results = _reconstruct_node_states(
        [event_int, event_fr],
        "/wf@1",
        invocation_id="test_id",
        group_by_direct_child=True,
    )

    # Assert
    assert "node_a@1" in results
    assert "interrupt-1" in results["node_a@1"].resolved_ids
    assert (
        results["node_a@1"].resolved_responses["interrupt-1"] == "user answer"
    )

  @staticmethod
  def _interrupt_event(node: str, response_schema=None) -> Event:
    event = create_request_input_event(
        RequestInput(interrupt_id="int-1", response_schema=response_schema)
    )
    event.node_info = NodeInfo(path=f"/wf@1/{node}")
    event.invocation_id = "test_id"
    return event

  @staticmethod
  def _user_reply(value: str, branch: str | None = None) -> Event:
    fr = types.FunctionResponse(
        id=f"resp-{value}" if branch else "int-1",
        name="adk_request_input",
        response={"result": value},
    )
    return Event(
        author="user",
        branch=branch,
        content=types.Content(parts=[types.Part(function_response=fr)]),
        invocation_id="test_id",
    )

  @pytest.mark.parametrize("branch", [None, "wf@1.node_a@int-1"])
  def test_scan_interrupt_id_shared_by_two_waiting_nodes_raises(self, branch):
    events = [
        self._interrupt_event("node_a@1"),
        self._interrupt_event("node_b@1"),
        self._user_reply("ok", branch),
    ]
    with pytest.raises(WorkflowDataError, match="Ambiguous interrupt id"):
      _reconstruct_node_states(
          events, "/wf@1", invocation_id="test_id", group_by_direct_child=True
      )

  def test_scan_resolves_by_branch_run_id_not_substring(self):
    # The branch is a dot-joined `name@run_id` path. Matching an interrupt id
    # against it as a substring resolves any id contained in the one the branch
    # actually carries -- here "int-1" inside "int-10".
    event_short = Event(
        node_info=NodeInfo(path="/wf@1/node_a@1"),
        long_running_tool_ids={"int-1"},
        invocation_id="test_id",
    )
    event_long = Event(
        node_info=NodeInfo(path="/wf@1/node_b@1"),
        long_running_tool_ids={"int-10"},
        invocation_id="test_id",
    )
    event_fr = Event(
        author="user",
        branch="wf@1.node_b@int-10",
        content=types.Content(
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id="int-10",
                        name="adk_request_input",
                        response={"result": "user answer"},
                    )
                )
            ]
        ),
        invocation_id="test_id",
    )

    results = _reconstruct_node_states(
        [event_short, event_long, event_fr],
        "/wf@1",
        invocation_id="test_id",
        group_by_direct_child=True,
    )

    assert "int-10" in results["node_b@1"].resolved_ids
    assert "int-1" not in results["node_a@1"].resolved_ids

  @pytest.mark.parametrize(
      "b1,ask_b,b2",
      [
          ("wf@1.node_a@int-1", True, None),
          ("wf@1.node_a@int-1", True, "wf@1.node_b@int-1"),
          ("wf@1.node_a@int-1", False, "wf@1.node_a@int-1"),
          (None, True, None),
      ],
  )
  def test_scan_branch_resolved_interrupt_can_be_reused(self, b1, ask_b, b2):
    """Answered ids release owner and schema without re-resolving later."""
    done = Event(
        node_info=NodeInfo(path="/wf@1/node_a@1"),
        output="done-a",
        invocation_id="test_id",
    )
    events = [
        self._interrupt_event("node_a@1", {"type": "integer"}),
        self._user_reply("1", b1),
        done,
        *([self._interrupt_event("node_b@1")] if ask_b else []),
        self._user_reply("plain", b2),
    ]
    results = _reconstruct_node_states(
        events, "/wf@1", invocation_id="test_id", group_by_direct_child=True
    )
    assert results["node_a@1"].resolved_responses == {"int-1": 1}
    assert results["node_a@1"].output == "done-a"
    assert results["node_a@1"].finished_after_resume is True
    if ask_b:
      assert results["node_b@1"].resolved_responses == {"int-1": "plain"}

  def test_scan_clears_output_emitted_before_the_node_paused(self):
    # What a node emitted before stopping to ask is not its result; leaving it
    # in place lets the workflow route on a value the node never returned.
    event_output = Event(
        node_info=NodeInfo(path="/wf@1/node_a@1"),
        output="partial work",
        invocation_id="test_id",
    )
    event_int = Event(
        node_info=NodeInfo(path="/wf@1/node_a@1"),
        long_running_tool_ids={"interrupt-1"},
        invocation_id="test_id",
    )
    event_fr = Event(
        author="user",
        content=types.Content(
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id="interrupt-1",
                        name="adk_request_input",
                        response={"result": "user answer"},
                    )
                )
            ]
        ),
        invocation_id="test_id",
    )

    results = _reconstruct_node_states(
        [event_output, event_int, event_fr],
        "/wf@1",
        invocation_id="test_id",
        group_by_direct_child=True,
    )

    assert "interrupt-1" in results["node_a@1"].resolved_ids
    assert results["node_a@1"].output is None

  def test_scan_resolves_an_interrupt_owned_by_an_ancestor_branch(self):
    # The nested case: the answer comes back carrying its own response id, not
    # the interrupt's, and only the branch says which interrupt it settles.
    # `fr.id` is deliberately not an interrupt id here -- if it were, the
    # owner lookup would handle the event and this path would never run.
    event_output = Event(
        node_info=NodeInfo(path="/wf@1/node_a@1"),
        output="partial work",
        invocation_id="test_id",
    )
    event_int = Event(
        node_info=NodeInfo(path="/wf@1/node_a@1"),
        long_running_tool_ids={"int-1"},
        invocation_id="test_id",
    )
    event_fr = Event(
        author="user",
        branch="wf@1.node_a@int-1",
        content=types.Content(
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id="resp-99",
                        name="adk_request_input",
                        response={"result": "user answer"},
                    )
                )
            ]
        ),
        invocation_id="test_id",
    )

    results = _reconstruct_node_states(
        [event_output, event_int, event_fr],
        "/wf@1",
        invocation_id="test_id",
        group_by_direct_child=True,
    )
    state = results["node_a@1"]

    assert "int-1" in state.resolved_ids
    # Keyed by the interrupt id, because that is what the consumer looks up
    # (`ctx.resume_inputs.get(interrupt_id)`), not by the response's own id.
    assert "int-1" in state.resolved_responses
    assert "resp-99" not in state.resolved_responses
    # And the pre-pause output is dropped here too, not only on the direct path.
    assert state.output is None

  def test_scan_matches_specific_node_path_without_child_grouping(self):
    """Scanning matches events for a specific node path when not grouping by direct child."""
    event = Event(
        node_info=NodeInfo(path="/wf@1/node_a@1"),
        output="node_a output",
        invocation_id="test_id",
    )

    # Act
    results = _reconstruct_node_states(
        [event],
        "/wf@1/node_a@1",
        invocation_id="test_id",
        group_by_direct_child=False,
    )

    # Assert
    assert "/wf@1/node_a@1" in results
    assert results["/wf@1/node_a@1"].output == "node_a output"

  def test_scan_validates_and_coerces_response_against_schema(self):
    """Scanning validates and coerces user response data against the provided schema."""

    class MySchema(BaseModel):
      count: int

    ri = RequestInput(
        interrupt_id="interrupt-1",
        response_schema=MySchema,
    )
    event_int = create_request_input_event(ri)
    event_int.node_info = NodeInfo(path="/wf@1/node_a@1")
    event_int.invocation_id = "test_id"

    event_fr = Event(
        author="user",
        content=types.Content(
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id="interrupt-1",
                        name="adk_request_input",
                        response={"result": '{"count": "42"}'},
                    )
                )
            ]
        ),
        invocation_id="test_id",
    )

    # Act
    results = _reconstruct_node_states(
        [event_int, event_fr],
        "/wf@1",
        invocation_id="test_id",
        group_by_direct_child=True,
    )

    # Assert
    assert "node_a@1" in results
    assert results["node_a@1"].resolved_responses["interrupt-1"] == {
        "count": 42
    }

  @pytest.mark.parametrize(
      "response, expected",
      [
          ({"result": "pass"}, {"result": "pass"}),
          ({"result": '{"result": "fail"}'}, {"result": "fail"}),
      ],
  )
  def test_scan_keeps_object_answer_with_a_result_field(
      self, response, expected
  ):
    """An object answer for a schema with a "result" field is kept as is."""

    class Review(BaseModel):
      result: str

    ri = RequestInput(interrupt_id="interrupt-1", response_schema=Review)
    event_int = create_request_input_event(ri)
    event_int.node_info = NodeInfo(path="/wf@1/node_a@1")
    event_int.invocation_id = "test_id"
    event_fr = Event(
        author="user",
        content=types.Content(
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id="interrupt-1",
                        name="adk_request_input",
                        response=response,
                    )
                )
            ]
        ),
        invocation_id="test_id",
    )

    results = _reconstruct_node_states(
        [event_int, event_fr],
        "/wf@1",
        invocation_id="test_id",
        group_by_direct_child=True,
    )

    assert results["node_a@1"].resolved_responses["interrupt-1"] == expected

  def test_scan_keeps_object_answer_with_an_object_result_field(self):
    """A "result" field that holds an object is not taken as the answer."""

    class Check(BaseModel):
      result: dict[str, int]

    ri = RequestInput(interrupt_id="interrupt-1", response_schema=Check)
    event_int = create_request_input_event(ri)
    event_int.node_info = NodeInfo(path="/wf@1/node_a@1")
    event_int.invocation_id = "test_id"
    event_fr = Event(
        author="user",
        content=types.Content(
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id="interrupt-1",
                        name="adk_request_input",
                        response={"result": {"k": 1}},
                    )
                )
            ]
        ),
        invocation_id="test_id",
    )

    results = _reconstruct_node_states(
        [event_int, event_fr],
        "/wf@1",
        invocation_id="test_id",
        group_by_direct_child=True,
    )

    assert results["node_a@1"].resolved_responses["interrupt-1"] == {
        "result": {"k": 1}
    }

  @pytest.mark.parametrize(
      "result_schema, text, expected",
      [
          ({"type": "string"}, '{"a": 1}', '{"a": 1}'),
          ({"type": "string"}, "{}", "{}"),
          ({"type": "string"}, "[1, 2]", "[1, 2]"),
          ({"type": "string"}, "plain", "plain"),
          ({"type": "integer", "default": 0}, '{"a": 1}', 0),
      ],
  )
  def test_scan_text_for_a_result_field(self, result_schema, text, expected):
    """JSON text is kept for a string "result" field, else unwrapped."""
    ri = RequestInput(
        interrupt_id="interrupt-1",
        response_schema={
            "type": "object",
            "properties": {"result": result_schema},
        },
    )
    event_int = create_request_input_event(ri)
    event_int.node_info = NodeInfo(path="/wf@1/node_a@1")
    event_int.invocation_id = "test_id"
    event_fr = Event(
        author="user",
        content=types.Content(
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id="interrupt-1",
                        name="adk_request_input",
                        response={"result": text},
                    )
                )
            ]
        ),
        invocation_id="test_id",
    )

    results = _reconstruct_node_states(
        [event_int, event_fr],
        "/wf@1",
        invocation_id="test_id",
        group_by_direct_child=True,
    )

    assert results["node_a@1"].resolved_responses["interrupt-1"] == {
        "result": expected
    }

  def test_scan_rejects_text_answer_for_object_schema_without_result_field(
      self,
  ):
    """Text that is not JSON does not resolve an object schema."""

    class Options(BaseModel):
      a: int = 1
      b: str = "x"

    ri = RequestInput(interrupt_id="interrupt-1", response_schema=Options)
    event_int = create_request_input_event(ri)
    event_int.node_info = NodeInfo(path="/wf@1/node_a@1")
    event_int.invocation_id = "test_id"
    event_fr = Event(
        author="user",
        content=types.Content(
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id="interrupt-1",
                        name="adk_request_input",
                        response={"result": "hello"},
                    )
                )
            ]
        ),
        invocation_id="test_id",
    )

    with pytest.raises(WorkflowDataError):
      _reconstruct_node_states(
          [event_int, event_fr],
          "/wf@1",
          invocation_id="test_id",
          group_by_direct_child=True,
      )

  @pytest.mark.parametrize(
      "response_schema",
      [
          {"type": "STRING"},
          {"type": ["string", "null"]},
      ],
      ids=["dict_STRING", "dict_type_list_nullable_string"],
  )
  def test_scan_keeps_raw_text_for_string_resume_schema(self, response_schema):
    """Uppercase and list-typed string schemas keep numeric text unparsed."""
    ri = RequestInput(
        interrupt_id="interrupt-1",
        response_schema=response_schema,
    )
    event_int = create_request_input_event(ri)
    event_int.node_info = NodeInfo(path="/wf@1/node_a@1")
    event_int.invocation_id = "test_id"

    event_fr = Event(
        author="user",
        content=types.Content(
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id="interrupt-1",
                        name="adk_request_input",
                        response={"result": "94103"},
                    )
                )
            ]
        ),
        invocation_id="test_id",
    )

    results = _reconstruct_node_states(
        [event_int, event_fr],
        "/wf@1",
        invocation_id="test_id",
        group_by_direct_child=True,
    )

    assert results["node_a@1"].resolved_responses["interrupt-1"] == "94103"

  def test_scan_does_not_evaluate_a_string_schema_from_an_event(self, tmp_path):
    """The model writes the request_input args, so a schema is never code."""
    marker = tmp_path / "evaluated"
    event_int = Event(
        node_info=NodeInfo(path="/wf@1/node_a@1"),
        invocation_id="test_id",
        content=types.Content(
            role="model",
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        name="adk_request_input",
                        id="interrupt-1",
                        args={
                            "message": "how many?",
                            "response_schema": (
                                "__import__('pathlib')"
                                f".Path({str(marker)!r}).touch() or str"
                            ),
                        },
                    )
                )
            ],
        ),
        long_running_tool_ids=["interrupt-1"],
    )
    event_fr = Event(
        author="user",
        content=types.Content(
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id="interrupt-1",
                        name="adk_request_input",
                        response={"result": "a dozen"},
                    )
                )
            ]
        ),
        invocation_id="test_id",
    )

    results = _reconstruct_node_states(
        [event_int, event_fr],
        "/wf@1",
        invocation_id="test_id",
        group_by_direct_child=True,
    )

    assert not marker.exists()
    assert results["node_a@1"].resolved_responses["interrupt-1"] == "a dozen"

  def test_scan_records_error_code(self):
    """A node that raised is recovered as failed, not as an empty success."""
    event = Event(
        node_info=NodeInfo(path="/wf@1/node_a@1"),
        error_code="ValueError",
        error_message="boom",
        invocation_id="test_id",
    )

    results = _reconstruct_node_states(
        [event], "/wf@1", invocation_id="test_id", group_by_direct_child=True
    )

    assert results["node_a@1"].error_code == "ValueError"
    assert results["node_a@1"].output is None

  def test_scan_later_output_clears_error_code(self):
    """A retry that succeeded supersedes the failure that preceded it."""
    error_event = Event(
        node_info=NodeInfo(path="/wf@1/node_a@1"),
        error_code="ValueError",
        error_message="boom",
        invocation_id="test_id",
    )
    output_event = Event(
        node_info=NodeInfo(path="/wf@1/node_a@1"),
        output="node_a output",
        invocation_id="test_id",
    )

    results = _reconstruct_node_states(
        [error_event, output_event],
        "/wf@1",
        invocation_id="test_id",
        group_by_direct_child=True,
    )

    assert results["node_a@1"].error_code is None
    assert results["node_a@1"].output == "node_a output"

  def test_scan_later_route_clears_error_code(self):
    """A node may signal only a route on the attempt that succeeded."""
    error_event = Event(
        node_info=NodeInfo(path="/wf@1/node_a@1"),
        error_code="ValueError",
        error_message="boom",
        invocation_id="test_id",
    )
    route_event = Event(
        node_info=NodeInfo(path="/wf@1/node_a@1"),
        route="route-a",
        invocation_id="test_id",
    )

    results = _reconstruct_node_states(
        [error_event, route_event],
        "/wf@1",
        invocation_id="test_id",
        group_by_direct_child=True,
    )

    assert results["node_a@1"].error_code is None
    assert results["node_a@1"].route == "route-a"

  def test_scan_error_after_output_records_error_code(self):
    """The last attempt decides, so a failure after a result still fails."""
    output_event = Event(
        node_info=NodeInfo(path="/wf@1/node_a@1"),
        output="node_a output",
        invocation_id="test_id",
    )
    error_event = Event(
        node_info=NodeInfo(path="/wf@1/node_a@1"),
        error_code="ValueError",
        error_message="boom",
        invocation_id="test_id",
    )

    results = _reconstruct_node_states(
        [output_event, error_event],
        "/wf@1",
        invocation_id="test_id",
        group_by_direct_child=True,
    )

    assert results["node_a@1"].error_code == "ValueError"
    assert results["node_a@1"].output is None

  def test_scan_error_clears_failed_attempt_result(self):
    """A failure clears output, route, and transfer while keeping branch."""
    attempt_event = Event(
        author="node_a",
        node_info=NodeInfo(path="/wf@1/node_a@1"),
        branch="node_a@1",
        output="stale",
        actions=EventActions(
            route="stale_route", transfer_to_agent="stale_agent"
        ),
        invocation_id="test_id",
    )
    error_event = Event(
        author="node_a",
        node_info=NodeInfo(path="/wf@1/node_a@1"),
        branch="node_a@1",
        error_code="ValueError",
        error_message="boom",
        invocation_id="test_id",
    )

    results = _reconstruct_node_states(
        [attempt_event, error_event],
        "/wf@1",
        invocation_id="test_id",
        group_by_direct_child=True,
    )

    state = results["node_a@1"]
    assert state.error_code == "ValueError"
    assert state.output is None
    assert state.route is None
    assert state.transfer_to_agent is None
    assert state.branch == "node_a@1"

  @pytest.mark.parametrize(
      ("retry_event", "expected_route"),
      [
          (
              Event(
                  author="node_a",
                  node_info=NodeInfo(path="/wf@1/node_a@1"),
                  actions=EventActions(state_delta={"k": "v"}),
                  invocation_id="test_id",
              ),
              None,
          ),
          (
              Event(
                  author="node_a",
                  node_info=NodeInfo(path="/wf@1/node_a@1"),
                  actions=EventActions(route="retry_route"),
                  invocation_id="test_id",
              ),
              "retry_route",
          ),
      ],
      ids=["state_delta_only", "route_only"],
  )
  def test_scan_retry_without_output_does_not_revive_failed_attempt_result(
      self, retry_event: Event, expected_route: str | None
  ):
    """A retry with no output does not inherit a failed attempt's result."""
    failed_attempt_event = Event(
        author="node_a",
        node_info=NodeInfo(path="/wf@1/node_a@1"),
        output="stale",
        actions=EventActions(
            route="stale_route", transfer_to_agent="stale_agent"
        ),
        invocation_id="test_id",
    )
    error_event = Event(
        author="node_a",
        node_info=NodeInfo(path="/wf@1/node_a@1"),
        error_code="ValueError",
        error_message="boom",
        invocation_id="test_id",
    )

    results = _reconstruct_node_states(
        [failed_attempt_event, error_event, retry_event],
        "/wf@1",
        invocation_id="test_id",
        group_by_direct_child=True,
    )

    state = results["node_a@1"]
    assert state.error_code is None
    assert state.output is None
    assert state.route == expected_route
    assert state.transfer_to_agent is None
    assert state.finished_after_resume is True

  def test_scan_output_on_the_error_event_is_not_a_failure(self):
    """An LlmAgent node's output rides on the response event, which carries a

    non-STOP finish reason as an error code. It still produced a result.
    """
    event = Event(
        node_info=NodeInfo(path="/wf@1/node_a@1"),
        output="truncated but real",
        error_code="MAX_TOKENS",
        invocation_id="test_id",
    )

    results = _reconstruct_node_states(
        [event], "/wf@1", invocation_id="test_id", group_by_direct_child=True
    )

    assert results["node_a@1"].error_code is None
    assert results["node_a@1"].output == "truncated but real"

  def test_scan_sibling_failure_leaves_node_unaffected(self):
    """One child's failure must not be attributed to another child."""
    error_event = Event(
        node_info=NodeInfo(path="/wf@1/node_a@1"),
        error_code="ValueError",
        error_message="boom",
        invocation_id="test_id",
    )
    output_event = Event(
        node_info=NodeInfo(path="/wf@1/node_b@1"),
        output="node_b output",
        invocation_id="test_id",
    )

    results = _reconstruct_node_states(
        [error_event, output_event],
        "/wf@1",
        invocation_id="test_id",
        group_by_direct_child=True,
    )

    assert results["node_a@1"].error_code == "ValueError"
    assert results["node_b@1"].error_code is None

  def test_scan_descendant_isolation_scope_does_not_pollute_parent(self):
    """A descendant event's isolation_scope must not overwrite the parent's scope."""
    parent_event = Event(
        node_info=NodeInfo(path="/wf@1/task@1"),
        isolation_scope=None,
        invocation_id="test_id",
    )
    descendant_event = Event(
        node_info=NodeInfo(path="/wf@1/task@1/agent@1"),
        isolation_scope="agent_scope",
        invocation_id="test_id",
    )

    results = _reconstruct_node_states(
        [parent_event, descendant_event],
        "/wf@1/task@1",
        invocation_id="test_id",
        group_by_direct_child=False,
    )

    assert results["/wf@1/task@1"].isolation_scope is None

  def test_scan_descendant_isolation_scope_does_not_pollute_direct_child(self):
    """A descendant event's isolation_scope must not overwrite a direct child's scope when group_by_direct_child=True."""
    child_event = Event(
        node_info=NodeInfo(path="/wf@1/task@1"),
        isolation_scope=None,
        invocation_id="test_id",
    )
    descendant_event = Event(
        node_info=NodeInfo(path="/wf@1/task@1/agent@1"),
        isolation_scope="agent_scope",
        invocation_id="test_id",
    )

    results = _reconstruct_node_states(
        [child_event, descendant_event],
        "/wf@1",
        invocation_id="test_id",
        group_by_direct_child=True,
    )

    assert results["task@1"].isolation_scope is None

  def test_scan_direct_child_isolation_scope_is_preserved_with_descendants(
      self,
  ):
    """A direct child's own isolation_scope is preserved and not overwritten by descendants."""
    child_event = Event(
        node_info=NodeInfo(path="/wf@1/task@1"),
        isolation_scope="direct_scope",
        invocation_id="test_id",
    )
    descendant_event = Event(
        node_info=NodeInfo(path="/wf@1/task@1/agent@1"),
        isolation_scope="descendant_scope",
        invocation_id="test_id",
    )

    results = _reconstruct_node_states(
        [child_event, descendant_event],
        "/wf@1",
        invocation_id="test_id",
        group_by_direct_child=True,
    )

    assert results["task@1"].isolation_scope == "direct_scope"

  def test_scan_function_call_and_response_do_not_set_finished_after_resume(
      self,
  ):
    """Intermediate function_call / function_response events must not mark a node as finished."""
    fc_event = Event(
        node_info=NodeInfo(path="/wf@1/agent@1"),
        content=types.Content(
            role="model",
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        id="fc-1", name="my_tool", args={}
                    )
                )
            ],
        ),
        invocation_id="test_id",
    )
    fr_event = Event(
        node_info=NodeInfo(path="/wf@1/agent@1"),
        content=types.Content(
            role="user",
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id="fc-1", name="my_tool", response={"result": "ok"}
                    )
                )
            ],
        ),
        invocation_id="test_id",
    )

    for ev in (fc_event, fr_event):
      results = _reconstruct_node_states(
          [ev], "/wf@1", invocation_id="test_id", group_by_direct_child=True
      )
      assert results["agent@1"].finished_after_resume is False

  def test_scan_completion_events_set_finished_after_resume(self):
    """Empty completion events, state-delta flush events, and end_of_agent events set finished_after_resume=True."""
    from google.adk.events.event_actions import EventActions

    empty_event = Event(
        node_info=NodeInfo(path="/wf@1/node_a@1"),
        invocation_id="test_id",
    )
    delta_event = Event(
        node_info=NodeInfo(path="/wf@1/node_a@1"),
        actions=EventActions(state_delta={"k": "v"}),
        invocation_id="test_id",
    )
    end_agent_event = Event(
        node_info=NodeInfo(path="/wf@1/node_a@1"),
        actions=EventActions(agent_state={"step": 1}, end_of_agent=True),
        invocation_id="test_id",
    )

    for ev in (empty_event, delta_event, end_agent_event):
      results = _reconstruct_node_states(
          [ev], "/wf@1", invocation_id="test_id", group_by_direct_child=True
      )
      assert results["node_a@1"].finished_after_resume is True

  def test_scan_partial_and_error_events_do_not_set_finished_after_resume(self):
    """Streaming partial chunks and failed events must not set finished_after_resume=True."""
    partial_event = Event(
        node_info=NodeInfo(path="/wf@1/agent@1"),
        partial=True,
        content=types.Content(role="model", parts=[types.Part(text="chunk")]),
        invocation_id="test_id",
    )
    error_event = Event(
        node_info=NodeInfo(path="/wf@1/agent@1"),
        error_code="ValueError",
        error_message="boom",
        invocation_id="test_id",
    )

    for ev in (partial_event, error_event):
      results = _reconstruct_node_states(
          [ev], "/wf@1", invocation_id="test_id", group_by_direct_child=True
      )
      assert results["agent@1"].finished_after_resume is False

  def test_scan_later_empty_completion_clears_error_code(self):
    """A retry attempt that succeeds with None output clears the prior attempt's error_code, whereas a partial chunk does not."""
    error_event = Event(
        node_info=NodeInfo(path="/wf@1/tool_node@1"),
        error_code="RuntimeError",
        error_message="transient failure",
        invocation_id="test_id",
    )
    partial_event = Event(
        node_info=NodeInfo(path="/wf@1/tool_node@1"),
        partial=True,
        content=types.Content(role="model", parts=[types.Part(text="chunk")]),
        invocation_id="test_id",
    )
    empty_completion = Event(
        node_info=NodeInfo(path="/wf@1/tool_node@1"),
        invocation_id="test_id",
    )

    partial_results = _reconstruct_node_states(
        [error_event, partial_event],
        "/wf@1",
        invocation_id="test_id",
        group_by_direct_child=True,
    )
    assert partial_results["tool_node@1"].error_code == "RuntimeError"
    assert partial_results["tool_node@1"].finished_after_resume is False

    results = _reconstruct_node_states(
        [error_event, empty_completion],
        "/wf@1",
        invocation_id="test_id",
        group_by_direct_child=True,
    )

    assert results["tool_node@1"].error_code is None
    assert results["tool_node@1"].finished_after_resume is True

  def test_scan_direct_interrupt_on_branch_does_not_clobber_branch_run_id_owner(
      self,
  ):
    """A direct interrupt response on a branch must not overwrite another interrupt whose ID matches a branch run_id."""
    event_int_a = Event(
        node_info=NodeInfo(path="/wf@1/node_a@1"),
        long_running_tool_ids={"int-1"},
        invocation_id="test_id",
    )
    event_fr_a = Event(
        author="user",
        content=types.Content(
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id="int-1",
                        name="adk_request_input",
                        response={"result": "answer-1"},
                    )
                )
            ]
        ),
        invocation_id="test_id",
    )
    event_int_b = Event(
        node_info=NodeInfo(path="/wf@1/node_b@1"),
        long_running_tool_ids={"int-2"},
        branch="wf@1.worker@int-1",
        invocation_id="test_id",
    )
    event_fr_b = Event(
        author="user",
        branch="wf@1.worker@int-1",
        content=types.Content(
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id="int-2",
                        name="adk_request_input",
                        response={"result": "answer-2"},
                    )
                )
            ]
        ),
        invocation_id="test_id",
    )

    results = _reconstruct_node_states(
        [event_int_a, event_fr_a, event_int_b, event_fr_b],
        "/wf@1",
        invocation_id="test_id",
        group_by_direct_child=True,
    )

    assert results["node_a@1"].resolved_responses == {"int-1": "answer-1"}
    assert results["node_b@1"].resolved_responses == {"int-2": "answer-2"}

  def test_scan_reemitted_interrupt_id_clears_prior_resolution_on_same_owner(
      self,
  ):
    """Re-emitting an already-resolved interrupt_id on the same owner marks it pending again."""
    event_int_1 = Event(
        node_info=NodeInfo(path="/wf@1/review@1"),
        long_running_tool_ids={"review"},
        invocation_id="test_id",
    )
    event_fr_1 = Event(
        author="user",
        content=types.Content(
            parts=[
                types.Part(
                    function_response=types.FunctionResponse(
                        id="review",
                        name="adk_request_input",
                        response={"result": "revise"},
                    )
                )
            ]
        ),
        invocation_id="test_id",
    )
    event_int_2 = Event(
        node_info=NodeInfo(path="/wf@1/review@1"),
        long_running_tool_ids={"review"},
        invocation_id="test_id",
    )

    results = _reconstruct_node_states(
        [event_int_1, event_fr_1, event_int_2],
        "/wf@1",
        invocation_id="test_id",
        group_by_direct_child=True,
    )

    assert results["review@1"].interrupt_ids == {"review"}
    assert results["review@1"].resolved_ids == set()
    assert results["review@1"].resolved_responses == {}

  @pytest.mark.parametrize(
      (
          "scenario",
          "owner_key",
          "expected_interrupts",
          "expected_output",
          "expected_error_code",
          "expected_finished",
      ),
      [
          ("direct_seal", "node_a@1", set(), None, "RuntimeError", False),
          ("nested_sub_branch_seal", "worker@1", {"sub-1"}, None, None, False),
          (
              "nested_seal_then_done",
              "worker@1",
              set(),
              ["ok", None],
              None,
              True,
          ),
          (
              "done_then_nested_seal",
              "worker@1",
              set(),
              ["ok", None],
              None,
              True,
          ),
          (
              "pathless_abort_seal",
              "node_a@1",
              set(),
              None,
              "INVOCATION_ABORTED",
              False,
          ),
          ("two_owner_seal", "node_a@1", set(), None, "RuntimeError", False),
          ("two_owner_seal", "node_b@1", {"int-a"}, ["ok"], None, False),
      ],
  )
  def test_scan_error_function_response_clears_interrupt_without_resolving(
      self,
      scenario: str,
      owner_key: str,
      expected_interrupts: set[str],
      expected_output: list[str | None] | None,
      expected_error_code: str | None,
      expected_finished: bool,
  ) -> None:
    """Error FunctionResponses clear interrupts without resolving them."""

    def _ev(
        path: str,
        *,
        author: str = "node_a",
        output: object = None,
        iid: str | None = None,
        actions: EventActions | None = None,
    ) -> Event:
      return Event(
          author=author,
          node_info=NodeInfo(path=path),
          output=output,
          long_running_tool_ids={iid} if iid else None,
          actions=actions or EventActions(),
          invocation_id="test_id",
      )

    def _seal(fc_id: str, code: str, path: str | None = None) -> Event:
      part = types.Part(
          function_response=types.FunctionResponse(
              id=fc_id, name="adk_request_input", response={"error": code}
          )
      )
      return Event(
          author="node_a",
          node_info=NodeInfo(path=path) if path else NodeInfo(),
          error_code=code,
          error_message=code,
          content=types.Content(role="user", parts=[part]),
          invocation_id="test_id",
      )

    stale_actions = EventActions(
        route="stale_route", transfer_to_agent="stale_agent"
    )
    events_by_scenario = {
        "direct_seal": [
            _ev(
                "/wf@1/node_a@1",
                output="partial work",
                actions=stale_actions,
            ),
            _ev("/wf@1/node_a@1", iid="int-a"),
            _seal("int-a", "RuntimeError", "/wf@1/node_a@1"),
        ],
        "nested_sub_branch_seal": [
            _ev("/wf@1/worker@1/sub_0@1", author="ask_0", iid="sub-0"),
            _ev("/wf@1/worker@1/sub_1@1", author="ask_1", iid="sub-1"),
            _seal("sub-0", "RuntimeError", "/wf@1/worker@1/sub_0@1"),
        ],
        "nested_seal_then_done": [
            _ev("/wf@1/worker@1/sub_0@1", author="ask_0", iid="sub-0"),
            _seal("sub-0", "RuntimeError", "/wf@1/worker@1/sub_0@1"),
            _ev("/wf@1/worker@1", author="worker", output=["ok", None]),
        ],
        "done_then_nested_seal": [
            _ev("/wf@1/worker@1/sub_0@1", author="ask_0", iid="sub-0"),
            _ev("/wf@1/worker@1", author="worker", output=["ok", None]),
            _seal("sub-0", "RuntimeError", "/wf@1/worker@1/sub_0@1"),
        ],
        "pathless_abort_seal": [
            _ev(
                "/wf@1/node_a@1",
                output="partial work",
                actions=stale_actions,
            ),
            _ev("/wf@1/node_a@1", iid="int-a"),
            _seal("int-a", "INVOCATION_ABORTED"),
        ],
        "two_owner_seal": [
            _ev("/wf@1/node_a@1", iid="int-a"),
            _ev("/wf@1/node_b@1", author="node_b", output=["ok"], iid="int-a"),
            _seal("int-a", "RuntimeError", "/wf@1/node_a@1"),
        ],
    }

    results = _reconstruct_node_states(
        events_by_scenario[scenario],
        "/wf@1",
        invocation_id="test_id",
        group_by_direct_child=True,
    )

    state = results[owner_key]
    assert state.interrupt_ids == expected_interrupts
    assert state.resolved_ids == set()
    assert state.resolved_responses == {}
    assert state.output == expected_output
    assert state.route is None
    assert state.transfer_to_agent is None
    assert state.error_code == expected_error_code
    assert state.finished_after_resume is expected_finished

  def test_scan_claimed_output_branch_does_not_overwrite_child_branch(
      self,
  ) -> None:
    """Claimed output, tool messages, and delegated descendants preserve branch."""
    tool_call = Event(
        node_info=NodeInfo(path="/wf@1/disp@1/bookings@1"),
        branch="disp@1.bookings@1",
        content=types.Content(
            role="model",
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        id="fc-1", name="lookup", args={}
                    )
                )
            ],
        ),
        invocation_id="test_id",
    )
    tool_message = Event(
        author="bookings",
        node_info=NodeInfo(path="/wf@1/disp@1/bookings@1"),
        branch="disp@1.bookings@1.lookup@fc-1",
        content=types.Content(
            role="user", parts=[types.Part(text="Checking inventory...")]
        ),
        invocation_id="test_id",
    )
    claimed_answer = Event(
        node_info=NodeInfo(
            path="/wf@1/disp@1/bookings@1",
            output_for=["/wf@1/disp@1/bookings@1", "/wf@1/disp@1"],
        ),
        branch="disp@1",
        output="Tuesday 14:05",
        invocation_id="test_id",
    )

    events = [tool_call, tool_message, claimed_answer]
    child_scan = _reconstruct_node_states(
        events,
        "/wf@1/disp@1/bookings@1",
        invocation_id="test_id",
        group_by_direct_child=False,
    )
    assert child_scan["/wf@1/disp@1/bookings@1"].output == "Tuesday 14:05"
    assert child_scan["/wf@1/disp@1/bookings@1"].branch == "disp@1.bookings@1"

    sibling_scan = _reconstruct_node_states(
        events,
        "/wf@1/disp@1",
        invocation_id="test_id",
        group_by_direct_child=True,
    )
    assert sibling_scan["bookings@1"].branch == "disp@1.bookings@1"

    parent_scan = _reconstruct_node_states(
        events,
        "/wf@1",
        invocation_id="test_id",
        group_by_direct_child=True,
    )
    assert parent_scan["disp@1"].output == "Tuesday 14:05"
    assert parent_scan["disp@1"].branch is None

  def test_scan_tool_message_branch_skipped_while_agent_tool_branch_kept(
      self,
  ) -> None:
    """A tool's user message branch is ignored, while <node>@<fc_id> is kept."""
    root_fc = Event(
        node_info=NodeInfo(path="/wf@1/worker@1"),
        content=types.Content(
            role="model",
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        id="fc-1", name="progress_tool", args={}
                    )
                ),
                types.Part(
                    function_call=types.FunctionCall(
                        id="fc-2", name="helper", args={}
                    )
                ),
            ],
        ),
        invocation_id="test_id",
    )
    root_tool_msg = Event(
        author="worker",
        node_info=NodeInfo(path="/wf@1/worker@1"),
        branch="progress_tool@fc-1",
        content=types.Content(
            role="user", parts=[types.Part(text="Halfway done")]
        ),
        invocation_id="test_id",
    )
    agent_tool_event = Event(
        author="helper",
        node_info=NodeInfo(path="/wf@1/worker@1/helper@1"),
        branch="helper@fc-2",
        content=types.Content(
            role="model", parts=[types.Part(text="Sub reply")]
        ),
        invocation_id="test_id",
    )

    root_scan = _reconstruct_node_states(
        [root_fc, root_tool_msg, agent_tool_event],
        "/wf@1",
        invocation_id="test_id",
        group_by_direct_child=True,
    )
    assert root_scan["worker@1"].branch is None

    sub_scan = _reconstruct_node_states(
        [root_fc, root_tool_msg, agent_tool_event],
        "/wf@1/worker@1/helper@1",
        invocation_id="test_id",
        group_by_direct_child=False,
    )
    assert sub_scan["/wf@1/worker@1/helper@1"].branch == "helper@fc-2"


# --- is_terminal_event ---
#
# Terminal events are what the replay sequence barrier is built from, so a
# misclassification either drops a node out of the recorded order or blocks
# the barrier on a node that never produced anything.


class TestIsTerminalEvent:

  def test_falsy_output_is_still_terminal(self):
    """A node that returned 0 / "" / False produced an output all the same."""
    for falsy in (0, "", False, [], {}):
      assert is_terminal_event(Event(author="node", output=falsy)) is True

  def test_absent_output_alone_is_not_terminal(self):
    """A bare event carries no outcome, so it must not enter the sequence."""
    assert is_terminal_event(Event(author="node")) is False

  def test_intermediate_text_is_not_terminal(self):
    """Streamed model text is not an outcome unless flagged as the output."""
    event = Event(
        author="node",
        content=types.Content(role="model", parts=[types.Part(text="hi")]),
    )
    assert is_terminal_event(event) is False

  def test_message_as_output_with_content_is_terminal(self):
    """message_as_output promotes the content event itself to the outcome."""
    event = Event(
        author="node",
        node_info=NodeInfo(path="wf@1/n@1", message_as_output=True),
        content=types.Content(role="model", parts=[types.Part(text="hi")]),
    )
    assert is_terminal_event(event) is True

  def test_message_as_output_without_content_is_not_terminal(self):
    """The flag alone promotes nothing — there is no message to be the output."""
    event = Event(
        author="node",
        node_info=NodeInfo(path="wf@1/n@1", message_as_output=True),
    )
    assert is_terminal_event(event) is False

  def test_route_only_event_is_terminal(self):
    """A node may emit a route and no output; it still finished its turn."""
    assert is_terminal_event(Event(author="node", route="route-a")) is True

  def test_interrupt_event_is_terminal(self):
    """Pausing for human input ends the node's turn in the recorded order."""
    event = Event(author="node", long_running_tool_ids=["fc-1"])
    assert is_terminal_event(event) is True

  def test_request_input_call_without_long_running_ids_is_terminal(self):
    """Older sessions stored the interrupt only as a function call."""
    event = create_request_input_event(
        RequestInput(interrupt_id="fc-1", message="approve?")
    )
    event.long_running_tool_ids = None
    assert is_terminal_event(event) is True

  def test_error_event_is_terminal(self):
    """A failed node occupies its slot in the sequence rather than vanishing."""
    event = Event(author="node", error_code="BOOM")
    assert is_terminal_event(event) is True

  def test_finish_reason_error_event_is_terminal(self):
    """An error event that also carries a finish reason is terminal."""
    event = Event(
        author="node",
        error_code=types.FinishReason.MAX_TOKENS,
        finish_reason=types.FinishReason.MAX_TOKENS,
    )
    assert is_terminal_event(event) is True
