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

"""Unit tests for ToolOutputClippingPlugin."""

from __future__ import annotations

import json
from unittest import mock

from google.adk.agents import LlmAgent
from google.adk.apps import App
from google.adk.flows.llm_flows.tools._caller import _extract_multimodal_parts
from google.adk.plugins import ToolOutputClippingPlugin
from google.adk.runners import InMemoryRunner
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.computer_use.computer_use_tool import ComputerUseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types
import pytest

from .. import testing_utils


def _make_tool(name: str = "fetch_logs") -> BaseTool:
  tool = mock.create_autospec(BaseTool, instance=True)
  tool.name = name
  return tool


def _make_tool_context(
    function_call_id: str | None = "call_123",
    save_artifact_side_effect: Exception | None = None,
) -> ToolContext:
  ctx = mock.create_autospec(ToolContext, instance=True)
  ctx.function_call_id = function_call_id
  if save_artifact_side_effect is not None:
    ctx.save_artifact = mock.AsyncMock(side_effect=save_artifact_side_effect)
  else:
    ctx.save_artifact = mock.AsyncMock(return_value=0)
  return ctx


class TestValidation:
  """Tests constructor parameter validation."""

  def test_invalid_max_chars_raises(self):
    with pytest.raises(ValueError, match="max_chars"):
      ToolOutputClippingPlugin(max_chars=0)
    with pytest.raises(ValueError, match="max_chars"):
      ToolOutputClippingPlugin(max_chars=-10)

  def test_invalid_strategy_raises(self):
    with pytest.raises(ValueError, match="strategy"):
      ToolOutputClippingPlugin(strategy="middle")  # type: ignore[arg-type]

  def test_invalid_head_ratio_raises(self):
    with pytest.raises(ValueError, match="head_ratio"):
      ToolOutputClippingPlugin(head_ratio=0.0)
    with pytest.raises(ValueError, match="head_ratio"):
      ToolOutputClippingPlugin(head_ratio=1.0)

  def test_invalid_types_raise_type_error(self):
    with pytest.raises(TypeError, match="max_chars"):
      ToolOutputClippingPlugin(max_chars=True)
    with pytest.raises(TypeError, match="max_chars"):
      ToolOutputClippingPlugin(max_chars=100.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="tool_names"):
      ToolOutputClippingPlugin(tool_names="fetch_logs")
    with pytest.raises(TypeError, match="excluded_tool_names"):
      ToolOutputClippingPlugin(excluded_tool_names=b"fetch_logs")  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_passthrough_returns_none_when_under_limit():
  """Returns None when the serialized tool result fits within max_chars."""
  plugin = ToolOutputClippingPlugin(max_chars=500)
  result = {"status": "ok", "message": "short response"}

  clipped = await plugin.after_tool_callback(
      tool=_make_tool(),
      tool_args={},
      tool_context=_make_tool_context(),
      result=result,
  )

  assert clipped is None


@pytest.mark.asyncio
async def test_head_tail_clips_middle_and_preserves_metadata():
  """Clips middle of oversized strings while preserving small metadata keys."""
  plugin = ToolOutputClippingPlugin(max_chars=300, strategy="head_tail")
  original = {
      "status": "ok",
      "service": "payments",
      "logs": "START_" + ("x" * 2000) + "_END_ERROR",
  }

  clipped = await plugin.after_tool_callback(
      tool=_make_tool(),
      tool_args={},
      tool_context=_make_tool_context(),
      result=original,
  )

  assert clipped is not None
  assert clipped["status"] == "ok"
  assert clipped["service"] == "payments"
  assert clipped["logs"].startswith("START_")
  assert clipped["logs"].endswith("_END_ERROR")
  assert "[clipped " in clipped["logs"]
  assert len(json.dumps(clipped)) <= 300
  # Original dict must not be mutated.
  assert len(original["logs"]) == 2016


@pytest.mark.asyncio
async def test_head_strategy_keeps_prefix():
  """Keeps only the beginning when strategy='head'."""
  plugin = ToolOutputClippingPlugin(max_chars=200, strategy="head")
  result = {"output": "HEAD_MARKER_" + ("a" * 1000) + "_TAIL_MARKER"}

  clipped = await plugin.after_tool_callback(
      tool=_make_tool(),
      tool_args={},
      tool_context=_make_tool_context(),
      result=result,
  )

  assert clipped is not None
  assert clipped["output"].startswith("HEAD_MARKER_")
  assert "_TAIL_MARKER" not in clipped["output"]
  assert "[clipped " in clipped["output"]


@pytest.mark.asyncio
async def test_tail_strategy_keeps_suffix():
  """Keeps only the end when strategy='tail'."""
  plugin = ToolOutputClippingPlugin(max_chars=200, strategy="tail")
  result = {"output": "HEAD_MARKER_" + ("a" * 1000) + "_TAIL_MARKER"}

  clipped = await plugin.after_tool_callback(
      tool=_make_tool(),
      tool_args={},
      tool_context=_make_tool_context(),
      result=result,
  )

  assert clipped is not None
  assert clipped["output"].endswith("_TAIL_MARKER")
  assert "HEAD_MARKER_" not in clipped["output"]
  assert "[clipped " in clipped["output"]


@pytest.mark.asyncio
async def test_clips_large_list_preserving_head_and_tail_items():
  """Clips oversized lists while keeping leading/trailing items and a marker."""
  plugin = ToolOutputClippingPlugin(max_chars=300, strategy="head_tail")
  result = {"rows": [f"row_{i:04d}" for i in range(10_000)]}

  clipped = await plugin.after_tool_callback(
      tool=_make_tool(),
      tool_args={},
      tool_context=_make_tool_context(),
      result=result,
  )

  assert clipped is not None
  rows = clipped["rows"]
  assert rows[0] == "row_0000"
  assert rows[-1] == "row_9999"
  assert any("clipped " in str(item) and "items" in str(item) for item in rows)
  assert len(json.dumps(clipped)) <= 300


@pytest.mark.asyncio
async def test_escaped_string_stays_in_field_without_triggering_fallback():
  """Bounds strings by JSON-serialized length so escapes stay within budget."""
  plugin = ToolOutputClippingPlugin(max_chars=300, strategy="head_tail")
  result = {
      "status": "ok",
      "logs": 'line "quoted"\n' * 100,
  }

  clipped = await plugin.after_tool_callback(
      tool=_make_tool(),
      tool_args={},
      tool_context=_make_tool_context(),
      result=result,
  )

  assert clipped is not None
  assert "clipped" not in clipped
  assert clipped["status"] == "ok"
  assert "[clipped " in clipped["logs"]
  assert len(json.dumps(clipped)) <= 300


@pytest.mark.asyncio
async def test_non_dict_str_and_list_results_are_normalized_and_clipped():
  """Normalizes bare str and list FunctionTool results before clipping."""
  plugin = ToolOutputClippingPlugin(max_chars=250, strategy="head_tail")

  clipped_str = await plugin.after_tool_callback(
      tool=_make_tool(),
      tool_args={},
      tool_context=_make_tool_context(),
      result="START_" + ("z" * 1000) + "_END",  # type: ignore[arg-type]
  )
  assert clipped_str is not None
  assert clipped_str["result"].startswith("START_")
  assert clipped_str["result"].endswith("_END")
  assert len(json.dumps(clipped_str)) <= 250

  clipped_list = await plugin.after_tool_callback(
      tool=_make_tool(),
      tool_args={},
      tool_context=_make_tool_context(),
      result=[f"item_{i}" for i in range(500)],  # type: ignore[arg-type]
  )
  assert clipped_list is not None
  assert clipped_list["result"][0] == "item_0"
  assert clipped_list["result"][-1] == "item_499"
  assert len(json.dumps(clipped_list)) <= 250


@pytest.mark.asyncio
async def test_preserves_media_parts_outside_text_budget():
  """Preserves types.Part objects without counting raw media bytes as text."""
  plugin = ToolOutputClippingPlugin(max_chars=300, strategy="head_tail")
  media_part = types.Part.from_bytes(
      data=b"\x89PNG" + (b"0" * 5000), mime_type="image/png"
  )

  # A bare media Part or a dict with only small text + media passes through.
  assert (
      await plugin.after_tool_callback(
          tool=_make_tool(),
          tool_args={},
          tool_context=_make_tool_context(),
          result=media_part,  # type: ignore[arg-type]
      )
      is None
  )
  assert (
      await plugin.after_tool_callback(
          tool=_make_tool(),
          tool_args={},
          tool_context=_make_tool_context(),
          result={"status": "ok", "image": media_part},
      )
      is None
  )

  # When text is oversized alongside a media Part, media is preserved intact.
  clipped = await plugin.after_tool_callback(
      tool=_make_tool(),
      tool_args={},
      tool_context=_make_tool_context(),
      result={"image": media_part, "logs": "x" * 2000},
  )
  assert clipped is not None
  assert clipped["image"] is media_part
  assert "[clipped " in clipped["logs"]


@pytest.mark.asyncio
async def test_fallback_preview_for_dict_with_many_keys():
  """Falls back to a bounded preview dict and preserves colliding/nested media."""
  plugin = ToolOutputClippingPlugin(max_chars=300, strategy="head_tail")
  top_part = types.Part.from_bytes(data=b"img1", mime_type="image/png")
  nested_part = types.Part.from_bytes(data=b"img2", mime_type="image/png")
  result = {
      "status": "error",
      "output": top_part,
      "images": [nested_part],
      **{f"key_{i}": f"val_{i}" for i in range(200)},
  }

  clipped = await plugin.after_tool_callback(
      tool=_make_tool(),
      tool_args={},
      tool_context=_make_tool_context(),
      result=result,
  )

  assert clipped is not None
  assert clipped["clipped"]
  assert clipped["status"] == "error"
  assert clipped["_preserved_media"] == [top_part, nested_part]
  assert clipped["original_chars"] > 300
  assert isinstance(clipped["output"], str)
  # Non-media JSON size must strictly fit within max_chars.
  text_only = {k: v for k, v in clipped.items() if k != "_preserved_media"}
  assert len(json.dumps(text_only, ensure_ascii=False)) <= 300


@pytest.mark.asyncio
async def test_tool_names_allowlist_and_excluded_denylist():
  """Respects tool_names allowlist and excluded_tool_names denylist."""
  allow_plugin = ToolOutputClippingPlugin(
      max_chars=100, tool_names={"fetch_logs"}
  )
  big_result = {"data": "x" * 500}

  assert (
      await allow_plugin.after_tool_callback(
          tool=_make_tool("other_tool"),
          tool_args={},
          tool_context=_make_tool_context(),
          result=big_result,
      )
      is None
  )
  assert (
      await allow_plugin.after_tool_callback(
          tool=_make_tool("fetch_logs"),
          tool_args={},
          tool_context=_make_tool_context(),
          result=big_result,
      )
      is not None
  )

  exclude_plugin = ToolOutputClippingPlugin(
      max_chars=100, excluded_tool_names={"critical_tool"}
  )
  assert (
      await exclude_plugin.after_tool_callback(
          tool=_make_tool("critical_tool"),
          tool_args={},
          tool_context=_make_tool_context(),
          result=big_result,
      )
      is None
  )


@pytest.mark.asyncio
async def test_save_to_artifact_persists_full_json_and_respects_max_chars():
  """Saves full JSON to artifacts, accounts for metadata in max_chars."""
  plugin = ToolOutputClippingPlugin(max_chars=400, save_to_artifact=True)
  ctx = _make_tool_context(function_call_id="fc_42")
  result = {"status": "ok", "logs": "A" * 1000}

  clipped = await plugin.after_tool_callback(
      tool=_make_tool("fetch_logs"),
      tool_args={},
      tool_context=ctx,
      result=result,
  )

  assert clipped is not None
  assert clipped["_clipped_artifact"] == "clipped_fetch_logs_fc_42.json"
  assert "clipped_fetch_logs_fc_42.json" in clipped["_clipped_hint"]
  assert "artifact" in clipped["_clipped_hint"]
  assert len(json.dumps(clipped)) <= 400
  ctx.save_artifact.assert_awaited_once()
  call_kwargs = ctx.save_artifact.call_args.kwargs
  assert call_kwargs["filename"] == "clipped_fetch_logs_fc_42.json"
  saved_part = call_kwargs["artifact"]
  assert saved_part.inline_data.mime_type == "application/json"
  assert json.loads(saved_part.inline_data.data.decode("utf-8")) == result

  # load_artifacts must be auto-excluded to avoid clipping read-backs.
  assert (
      await plugin.after_tool_callback(
          tool=_make_tool("load_artifacts"),
          tool_args={},
          tool_context=_make_tool_context(),
          result=result,
      )
      is None
  )


@pytest.mark.asyncio
async def test_save_to_artifact_fails_open_when_service_unavailable():
  """Still returns clipped output if ArtifactService is not configured."""
  plugin = ToolOutputClippingPlugin(max_chars=250, save_to_artifact=True)
  ctx = _make_tool_context(
      save_artifact_side_effect=ValueError(
          "Artifact service is not initialized."
      )
  )
  result = {"logs": "B" * 1000}

  clipped = await plugin.after_tool_callback(
      tool=_make_tool("fetch_logs"),
      tool_args={},
      tool_context=ctx,
      result=result,
  )

  assert clipped is not None
  assert "_clipped_artifact" not in clipped
  assert "[clipped " in clipped["logs"]


@pytest.mark.asyncio
async def test_skips_computer_use_tool_base64_screenshots():
  """Leaves ComputerUseTool base64 screenshot payloads untouched."""
  plugin = ToolOutputClippingPlugin(max_chars=200)
  tool = mock.create_autospec(ComputerUseTool, instance=True)
  tool.name = "click_at"
  screenshot_result = {
      "image": {"mimetype": "image/png", "data": "A" * 50_000},
      "url": "https://example.com",
  }

  clipped = await plugin.after_tool_callback(
      tool=tool,
      tool_args={},
      tool_context=_make_tool_context(),
      result=screenshot_result,
  )

  assert clipped is None


@pytest.mark.asyncio
async def test_clips_oversized_text_part_while_preserving_media_part():
  """Clips text-only types.Part objects instead of bypassing them as media."""
  plugin = ToolOutputClippingPlugin(max_chars=250, strategy="head_tail")
  huge_text_part = types.Part.from_text(
      text="START_" + ("t" * 2000) + "_END_TEXT"
  )
  media_part = types.Part.from_bytes(
      data=b"\x89PNG" + (b"0" * 5000), mime_type="image/png"
  )

  # Dict-embedded text Part is clipped to a new text Part; media Part stays.
  clipped = await plugin.after_tool_callback(
      tool=_make_tool(),
      tool_args={},
      tool_context=_make_tool_context(),
      result={"doc": huge_text_part, "image": media_part},
  )
  assert clipped is not None
  assert clipped["image"] is media_part
  assert isinstance(clipped["doc"], types.Part)
  assert clipped["doc"].text.startswith("START_")
  assert clipped["doc"].text.endswith("_END_TEXT")
  assert "[clipped " in clipped["doc"].text

  # Bare text Part is also normalized and clipped.
  clipped_bare = await plugin.after_tool_callback(
      tool=_make_tool(),
      tool_args={},
      tool_context=_make_tool_context(),
      result=huge_text_part,  # type: ignore[arg-type]
  )
  assert clipped_bare is not None
  assert isinstance(clipped_bare["result"], types.Part)
  assert "[clipped " in clipped_bare["result"].text


@pytest.mark.asyncio
async def test_save_to_artifact_preserves_part_metadata_and_text():
  """Saved artifact JSON preserves Part MIME/URI/size and full text."""
  plugin = ToolOutputClippingPlugin(max_chars=400, save_to_artifact=True)
  ctx = _make_tool_context(function_call_id="fc_parts")
  inline_part = types.Part.from_bytes(data=b"12345", mime_type="image/png")
  file_part = types.Part.from_uri(
      file_uri="gs://bucket/report.pdf", mime_type="application/pdf"
  )
  text_part = types.Part.from_text(text="FULL_TEXT_" + ("z" * 1000))

  clipped = await plugin.after_tool_callback(
      tool=_make_tool("inspect"),
      tool_args={},
      tool_context=ctx,
      result={
          "inline": inline_part,
          "file": file_part,
          "doc": text_part,
      },
  )

  assert clipped is not None
  ctx.save_artifact.assert_awaited_once()
  saved_bytes = ctx.save_artifact.call_args.kwargs["artifact"].inline_data.data
  saved_json = json.loads(saved_bytes.decode("utf-8"))
  assert saved_json["inline"] == {
      "_part_type": "inline_data",
      "mime_type": "image/png",
      "size_bytes": 5,
  }
  assert saved_json["file"] == {
      "_part_type": "file_data",
      "file_uri": "gs://bucket/report.pdf",
      "mime_type": "application/pdf",
  }
  assert saved_json["doc"] == "FULL_TEXT_" + ("z" * 1000)


@pytest.mark.asyncio
async def test_multiple_media_parts_do_not_trigger_fallback_or_consume_budget():
  """Multiple media Parts stay intact in structured dicts and lists."""
  plugin = ToolOutputClippingPlugin(max_chars=300, strategy="head_tail")
  p0 = types.Part.from_bytes(data=b"img0" * 500, mime_type="image/png")
  p1 = types.Part.from_bytes(data=b"img1" * 500, mime_type="image/png")
  p2 = types.Part.from_bytes(data=b"img2" * 500, mime_type="image/png")

  clipped = await plugin.after_tool_callback(
      tool=_make_tool(),
      tool_args={},
      tool_context=_make_tool_context(),
      result={"img0": p0, "img1": p1, "img2": p2, "logs": "x" * 50_000},
  )

  assert clipped is not None
  assert "clipped" not in clipped
  assert clipped["img0"] is p0
  assert clipped["img1"] is p1
  assert clipped["img2"] is p2
  assert "[clipped " in clipped["logs"]

  # A list of 10 media Parts alone consumes 0 text budget and passes through.
  assert (
      await plugin.after_tool_callback(
          tool=_make_tool(),
          tool_args={},
          tool_context=_make_tool_context(),
          result={"images": [p0] * 10},
      )
      is None
  )


@pytest.mark.asyncio
async def test_clip_list_head_tail_symmetry_and_single_item_mcp_budget():
  """Tests symmetric fallback in head_tail and full budget on 1-item lists."""
  # Asymmetric list: huge tail item should not stop small head items fitting.
  plugin = ToolOutputClippingPlugin(max_chars=120, strategy="head_tail")
  clipped = await plugin.after_tool_callback(
      tool=_make_tool(),
      tool_args={},
      tool_context=_make_tool_context(),
      result={"rows": ["h0", "h1", "h2", "h3", "t" * 500]},
  )
  assert clipped is not None
  assert clipped["rows"][:4] == ["h0", "h1", "h2", "h3"]
  assert len(json.dumps(clipped)) <= 120

  # Single-element MCP-style list should use > 75% of budget (not capped at 50%).
  mcp_plugin = ToolOutputClippingPlugin(max_chars=400, strategy="head_tail")
  mcp_clipped = await mcp_plugin.after_tool_callback(
      tool=_make_tool(),
      tool_args={},
      tool_context=_make_tool_context(),
      result={
          "content": [{"type": "text", "text": "x" * 5000}],
          "isError": False,
      },
  )
  assert mcp_clipped is not None
  assert "clipped" not in mcp_clipped
  assert len(json.dumps(mcp_clipped)) <= 400
  assert len(mcp_clipped["content"][0]["text"]) > 250


@pytest.mark.asyncio
async def test_clip_list_head_and_tail_strategies():
  """Tests strategy='head' and strategy='tail' on oversized lists."""
  rows = [f"row_{i:04d}" for i in range(500)]

  head_plugin = ToolOutputClippingPlugin(max_chars=250, strategy="head")
  clipped_head = await head_plugin.after_tool_callback(
      tool=_make_tool(),
      tool_args={},
      tool_context=_make_tool_context(),
      result={"rows": rows},
  )
  assert clipped_head is not None
  assert clipped_head["rows"][0] == "row_0000"
  assert "clipped " in clipped_head["rows"][-1]
  assert len(json.dumps(clipped_head)) <= 250

  tail_plugin = ToolOutputClippingPlugin(max_chars=250, strategy="tail")
  clipped_tail = await tail_plugin.after_tool_callback(
      tool=_make_tool(),
      tool_args={},
      tool_context=_make_tool_context(),
      result={"rows": rows},
  )
  assert clipped_tail is not None
  assert "clipped " in clipped_tail["rows"][0]
  assert clipped_tail["rows"][-1] == "row_0499"
  assert len(json.dumps(clipped_tail)) <= 250


@pytest.mark.asyncio
async def test_tiny_budget_respects_strategy_and_quote_heavy_keeps_marker():
  """Respects tail/head_tail when marker cannot fit and preserves marker on quotes."""
  # Tiny budget where marker doesn't fit: tail must still keep the suffix.
  tail_plugin = ToolOutputClippingPlugin(max_chars=18, strategy="tail")
  clipped_tail = await tail_plugin.after_tool_callback(
      tool=_make_tool(),
      tool_args={},
      tool_context=_make_tool_context(),
      result={"k": "HELLO_WORLD"},
  )
  assert clipped_tail is not None
  assert clipped_tail["k"].endswith("WORLD")
  assert "HELLO" not in clipped_tail["k"]
  assert len(json.dumps(clipped_tail)) <= 18

  # Quote-heavy string: marker must be preserved instead of returning raw quotes.
  quote_plugin = ToolOutputClippingPlugin(max_chars=80, strategy="head_tail")
  clipped_quotes = await quote_plugin.after_tool_callback(
      tool=_make_tool(),
      tool_args={},
      tool_context=_make_tool_context(),
      result={"q": '"' * 1000},
  )
  assert clipped_quotes is not None
  assert "[clipped " in clipped_quotes["q"]
  assert len(json.dumps(clipped_quotes)) <= 80


@pytest.mark.asyncio
async def test_non_default_head_ratio_and_utf8_text():
  """Respects custom head_ratio and handles multi-byte UTF-8 text cleanly."""
  plugin = ToolOutputClippingPlugin(
      max_chars=250, strategy="head_tail", head_ratio=0.8
  )
  head_prefix = "日本語ヘッド_" * 20
  tail_suffix = "_末尾🚀" * 10
  clipped = await plugin.after_tool_callback(
      tool=_make_tool(),
      tool_args={},
      tool_context=_make_tool_context(),
      result={"text": head_prefix + ("中" * 1000) + tail_suffix},
  )

  assert clipped is not None
  marker_idx = clipped["text"].index("... [clipped ")
  after_marker = clipped["text"].split("] ...", 1)[1]
  assert marker_idx > len(after_marker)
  assert clipped["text"].startswith("日本語ヘッド_")
  assert clipped["text"].endswith("_末尾🚀")
  assert len(json.dumps(clipped, ensure_ascii=False)) <= 250


@pytest.mark.asyncio
async def test_artifact_filename_uuid_fallback_and_length_cap():
  """Uses UUID suffix when function_call_id is None and caps filename length."""
  plugin = ToolOutputClippingPlugin(max_chars=400, save_to_artifact=True)
  ctx_no_id = _make_tool_context(function_call_id=None)
  clipped = await plugin.after_tool_callback(
      tool=_make_tool("fetch_logs"),
      tool_args={},
      tool_context=ctx_no_id,
      result={"logs": "x" * 2000},
  )
  assert clipped is not None
  filename = clipped["_clipped_artifact"]
  assert filename.startswith("clipped_fetch_logs_")
  assert filename.endswith(".json")

  # Unusually long MCP tool name and call ID stay well under POSIX 255 bytes.
  ctx_long = _make_tool_context(function_call_id="call_" + ("9" * 300))
  clipped_long = await plugin.after_tool_callback(
      tool=_make_tool("mcp_server__" + ("a" * 300)),
      tool_args={},
      tool_context=ctx_long,
      result={"logs": "x" * 2000},
  )
  assert clipped_long is not None
  assert len(clipped_long["_clipped_artifact"].encode("utf-8")) <= 255


@pytest.mark.asyncio
async def test_explicit_load_artifacts_allowlist_and_max_artifact_bytes():
  """Supports explicit load_artifacts allowlist and enforces artifact cap."""
  # Explicit tool_names={"load_artifacts"} overrides auto-exclusion.
  plugin = ToolOutputClippingPlugin(
      max_chars=400,
      tool_names={"load_artifacts"},
      save_to_artifact=True,
  )
  ctx = _make_tool_context(function_call_id="fc_1")
  clipped = await plugin.after_tool_callback(
      tool=_make_tool("load_artifacts"),
      tool_args={},
      tool_context=ctx,
      result={"logs": "x" * 1000},
  )
  assert clipped is not None
  assert "[clipped " in clipped["logs"]

  # Payload exceeding max_artifact_bytes skips save_artifact but still clips.
  capped_plugin = ToolOutputClippingPlugin(
      max_chars=250, save_to_artifact=True, max_artifact_bytes=100
  )
  ctx_cap = _make_tool_context(function_call_id="fc_2")
  clipped_cap = await capped_plugin.after_tool_callback(
      tool=_make_tool("fetch_logs"),
      tool_args={},
      tool_context=ctx_cap,
      result={"logs": "x" * 1000},
  )
  assert clipped_cap is not None
  assert "_clipped_artifact" not in clipped_cap
  assert "[clipped " in clipped_cap["logs"]
  ctx_cap.save_artifact.assert_not_awaited()

  with pytest.raises(TypeError, match="max_artifact_bytes"):
    ToolOutputClippingPlugin(max_artifact_bytes=True)
  with pytest.raises(ValueError, match="max_artifact_bytes"):
    ToolOutputClippingPlugin(max_artifact_bytes=0)


@pytest.mark.asyncio
async def test_non_string_dict_keys_preserved_without_fallback():
  """Accounts for quoted non-string keys so structured dict stays intact."""
  plugin = ToolOutputClippingPlugin(max_chars=120, strategy="head_tail")
  clipped = await plugin.after_tool_callback(
      tool=_make_tool(),
      tool_args={},
      tool_context=_make_tool_context(),
      result={1: "a", 2: "x" * 500},  # type: ignore[dict-item]
  )
  assert clipped is not None
  assert "clipped" not in clipped
  assert clipped[1] == "a"
  assert "[clipped " in clipped[2]
  assert len(json.dumps(clipped)) <= 120


@pytest.mark.asyncio
async def test_in_memory_runner_integration_clips_and_saves_artifact():
  """End-to-end test with InMemoryRunner and InMemoryArtifactService."""
  full_logs = "BEGIN_" + ("L" * 2000) + "_END"

  def fetch_logs() -> dict[str, str]:
    """Returns oversized logs."""
    return {"status": "ok", "logs": full_logs}

  mock_model = testing_utils.MockModel.create(
      responses=[
          types.Part(
              function_call=types.FunctionCall(
                  id="call_e2e", name="fetch_logs", args={}
              )
          ),
          "Done.",
      ]
  )

  agent = LlmAgent(
      name="test_agent",
      model=mock_model,
      tools=[fetch_logs],
  )
  app = App(
      name="clip_test_app",
      root_agent=agent,
      plugins=[
          ToolOutputClippingPlugin(
              max_chars=400, strategy="head_tail", save_to_artifact=True
          )
      ],
  )
  runner = InMemoryRunner(app=app)
  session = await runner.session_service.create_session(
      app_name="clip_test_app", user_id="u1"
  )

  tool_response_payload = None
  async for event in runner.run_async(
      user_id="u1",
      session_id=session.id,
      new_message=types.Content(
          role="user", parts=[types.Part(text="check logs")]
      ),
  ):
    for fr in event.get_function_responses():
      if fr.name == "fetch_logs":
        tool_response_payload = fr.response

  assert tool_response_payload is not None
  assert tool_response_payload["status"] == "ok"
  assert "[clipped " in tool_response_payload["logs"]
  assert len(json.dumps(tool_response_payload)) <= 400
  artifact_name = tool_response_payload["_clipped_artifact"]

  # Verify the second LLM turn actually received the clipped function response.
  assert len(mock_model.requests) == 2
  second_req_responses = [
      p.function_response.response
      for c in mock_model.requests[1].contents
      for p in c.parts or []
      if p.function_response is not None
      and p.function_response.name == "fetch_logs"
  ]
  assert second_req_responses == [tool_response_payload]

  saved = await runner.artifact_service.load_artifact(
      app_name="clip_test_app",
      user_id="u1",
      session_id=session.id,
      filename=artifact_name,
  )
  assert saved is not None
  saved_json = json.loads(saved.inline_data.data.decode("utf-8"))
  assert saved_json == {"status": "ok", "logs": full_logs}


@pytest.mark.asyncio
async def test_tuple_media_containers_preserved_in_clipping_and_fallback():
  """Tuple media containers are preserved in normal clipping and fallback."""
  img1 = types.Part.from_bytes(data=b"img1", mime_type="image/png")
  img2 = types.Part.from_bytes(data=b"img2", mime_type="image/png")
  plugin = ToolOutputClippingPlugin(max_chars=250)

  out_tuple = await plugin.after_tool_callback(
      tool=_make_tool(),
      tool_args={},
      tool_context=_make_tool_context(),
      result={"images": (img1, img2), "body": "X" * 1000},
  )
  assert out_tuple is not None
  assert img1 in out_tuple["images"] and img2 in out_tuple["images"]

  many_keys_tuple = {f"k{i}": f"v{i}" for i in range(60)}
  many_keys_tuple["images"] = (img1,)
  out_fb_tuple = await plugin.after_tool_callback(
      tool=_make_tool(),
      tool_args={},
      tool_context=_make_tool_context(),
      result=many_keys_tuple,
  )
  assert out_fb_tuple is not None
  assert out_fb_tuple["_preserved_media"] == [img1]


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy", ["head", "tail", "head_tail"])
async def test_list_clipping_rescues_media_parts_across_all_strategies(
    strategy: str,
):
  """Interleaved lists rescue all media Parts across head, tail, head_tail."""
  img1 = types.Part.from_bytes(data=b"img1", mime_type="image/png")
  img2 = types.Part.from_bytes(data=b"img2", mime_type="image/png")
  img3 = types.Part.from_bytes(data=b"img3", mime_type="image/png")
  plugin = ToolOutputClippingPlugin(max_chars=250, strategy=strategy)

  interleaved = [
      "text-0 " + "A" * 80,
      img1,
      "text-1 " + "B" * 80,
      img2,
      "text-2 " + "C" * 80,
      img3,
      "text-3 " + "D" * 80,
  ]
  out_list = await plugin.after_tool_callback(
      tool=_make_tool(),
      tool_args={},
      tool_context=_make_tool_context(),
      result={"pages": interleaved},
  )
  assert out_list is not None
  preserved = [p for p in out_list["pages"] if p in (img1, img2, img3)]
  assert preserved == [img1, img2, img3]


@pytest.mark.asyncio
async def test_head_and_tail_do_not_drop_text_for_trailing_or_leading_media():
  """Trailing/leading media must not reserve a clip marker that drops text."""
  img1 = types.Part.from_bytes(data=b"img1", mime_type="image/png")

  head_plugin = ToolOutputClippingPlugin(max_chars=300, strategy="head")
  out_head = await head_plugin.after_tool_callback(
      tool=_make_tool(),
      tool_args={},
      tool_context=_make_tool_context(),
      result={"pages": ["A" * 120, "B" * 200, img1]},
  )
  assert out_head is not None
  assert len(out_head["pages"]) == 3
  assert any("B" in p for p in out_head["pages"] if isinstance(p, str))
  assert img1 in out_head["pages"]

  tail_plugin = ToolOutputClippingPlugin(max_chars=300, strategy="tail")
  out_tail = await tail_plugin.after_tool_callback(
      tool=_make_tool(),
      tool_args={},
      tool_context=_make_tool_context(),
      result={"pages": [img1, "A" * 200, "B" * 120]},
  )
  assert out_tail is not None
  assert len(out_tail["pages"]) == 3
  assert any("A" in p for p in out_tail["pages"] if isinstance(p, str))
  assert img1 in out_tail["pages"]

  # Single text item paired with media gets the full budget, not half.
  default_plugin = ToolOutputClippingPlugin(max_chars=300)
  out_single = await default_plugin.after_tool_callback(
      tool=_make_tool(),
      tool_args={},
      tool_context=_make_tool_context(),
      result={"pages": ["A" * 1000, img1]},
  )
  assert out_single is not None
  assert img1 in out_single["pages"]
  text_item = next(p for p in out_single["pages"] if isinstance(p, str))
  assert len(text_item) > 200


@pytest.mark.asyncio
async def test_fallback_skips_media_bearing_status_keys_without_duplication():
  """Media-bearing status key is kept once in _preserved_media on fallback."""
  img1 = types.Part.from_bytes(data=b"img1", mime_type="image/png")
  plugin = ToolOutputClippingPlugin(max_chars=250)
  many_keys_status_media = {f"k{i}": f"v{i}" for i in range(60)}
  many_keys_status_media["status"] = img1
  out_fb_status = await plugin.after_tool_callback(
      tool=_make_tool(),
      tool_args={},
      tool_context=_make_tool_context(),
      result=many_keys_status_media,
  )
  assert out_fb_status is not None
  assert "status" not in out_fb_status
  assert out_fb_status["_preserved_media"] == [img1]


@pytest.mark.asyncio
async def test_artifact_post_encode_utf8_byte_cap_skips_save():
  """Multi-byte UTF-8 payloads exceeding max_artifact_bytes skip artifact save."""
  # 60 4-byte emoji chars -> ~62 JSON chars (<= 100 char cap) but >240 UTF-8
  # bytes (> 100 byte cap), exercising the post-encode byte-cap branch.
  ctx = _make_tool_context()
  plugin = ToolOutputClippingPlugin(
      max_chars=40, save_to_artifact=True, max_artifact_bytes=100
  )
  out_utf8 = await plugin.after_tool_callback(
      tool=_make_tool(),
      tool_args={},
      tool_context=ctx,
      result={"text": "😀" * 60},
  )
  assert out_utf8 is not None
  assert "_clipped_artifact" not in out_utf8
  ctx.save_artifact.assert_not_awaited()


@pytest.mark.asyncio
async def test_artifact_lone_surrogate_fails_open():
  """Lone UTF-16 surrogates in artifact encoding fail open instead of raising."""
  ctx = _make_tool_context()
  plugin = ToolOutputClippingPlugin(
      max_chars=100, save_to_artifact=True, max_artifact_bytes=10_000
  )
  out_surrogate = await plugin.after_tool_callback(
      tool=_make_tool(),
      tool_args={},
      tool_context=ctx,
      result={"text": "A" * 200 + "\ud800" + "B" * 200},
  )
  assert out_surrogate is not None
  assert "_clipped_artifact" not in out_surrogate
  ctx.save_artifact.assert_not_awaited()


@pytest.mark.asyncio
async def test_bare_tuple_depth1_media_hoists_in_order_and_saves_artifact():
  """Bare tuple hoists nested + direct media in order and saves full artifact."""
  img1 = types.Part.from_bytes(data=b"img1", mime_type="image/png")
  img2 = types.Part.from_bytes(data=b"img2", mime_type="image/png")
  plugin = ToolOutputClippingPlugin(max_chars=250, save_to_artifact=True)
  ctx = _make_tool_context()
  bare_tuple = (
      {"image": img1, "text": "A" * 1000},
      img2,
  )

  clipped = await plugin.after_tool_callback(
      tool=_make_tool(),
      tool_args={},
      tool_context=ctx,
      result=bare_tuple,  # type: ignore[arg-type]
  )
  assert clipped is not None
  assert isinstance(clipped["result"], list)
  assert "_clipped_artifact" in clipped
  _, extracted = _extract_multimodal_parts(clipped)
  assert extracted is not None
  assert [p.inline_data.data for p in extracted] == [b"img1", b"img2"]

  ctx.save_artifact.assert_awaited_once()
  saved_part = ctx.save_artifact.call_args.kwargs["artifact"]
  saved_payload = json.loads(saved_part.inline_data.data.decode("utf-8"))
  assert saved_payload["result"][0]["image"] == {
      "_part_type": "inline_data",
      "mime_type": "image/png",
      "size_bytes": 4,
  }
  assert saved_payload["result"][1] == {
      "_part_type": "inline_data",
      "mime_type": "image/png",
      "size_bytes": 4,
  }


@pytest.mark.asyncio
async def test_bare_list_fallback_preserves_hoisted_media():
  """Fallback preview path on a bare list preserves hoisted depth-1 media."""
  img1 = types.Part.from_bytes(data=b"img1", mime_type="image/png")
  tight_plugin = ToolOutputClippingPlugin(max_chars=50)
  many_key_item = {f"k{i}": f"v{i}" for i in range(40)}
  many_key_item["image"] = img1

  clipped_fb = await tight_plugin.after_tool_callback(
      tool=_make_tool(),
      tool_args={},
      tool_context=_make_tool_context(),
      result=[many_key_item],  # type: ignore[arg-type]
  )
  assert clipped_fb is not None
  assert clipped_fb.get("clipped") is True
  _, extracted_fb = _extract_multimodal_parts(clipped_fb)
  assert extracted_fb is not None
  assert [p.inline_data.data for p in extracted_fb] == [b"img1"]


@pytest.mark.asyncio
async def test_excluded_and_within_budget_sequences_skip_hoisting():
  """Excluded tools and within-budget lists do not walk/hoist sequences."""
  img1 = types.Part.from_bytes(data=b"img1", mime_type="image/png")
  bare_tuple = ({"image": img1, "text": "A" * 1000},)
  plugin = ToolOutputClippingPlugin(max_chars=250)

  with mock.patch(
      "google.adk.plugins._tool_output_clipping_plugin."
      "_hoist_nested_media_from_sequence"
  ) as hoist_mock:
    excluded_plugin = ToolOutputClippingPlugin(
        max_chars=200, excluded_tool_names=["skip_me"]
    )
    assert (
        await excluded_plugin.after_tool_callback(
            tool=_make_tool("skip_me"),
            tool_args={},
            tool_context=_make_tool_context(),
            result=bare_tuple,  # type: ignore[arg-type]
        )
        is None
    )
    assert (
        await plugin.after_tool_callback(
            tool=_make_tool(),
            tool_args={},
            tool_context=_make_tool_context(),
            result=["small"],  # type: ignore[arg-type]
        )
        is None
    )
    hoist_mock.assert_not_called()


@pytest.mark.asyncio
async def test_oversized_plain_bare_list_clips_without_preserved_media():
  """Oversized plain bare list of dicts clips cleanly via early-return path."""
  plain_rows = [{"id": i, "text": "x" * 80} for i in range(20)]
  clipped_plain = await ToolOutputClippingPlugin(
      max_chars=250
  ).after_tool_callback(
      tool=_make_tool(),
      tool_args={},
      tool_context=_make_tool_context(),
      result=plain_rows,  # type: ignore[arg-type]
  )
  assert clipped_plain is not None
  assert "_preserved_media" not in clipped_plain
  assert isinstance(clipped_plain["result"], list)
  assert len(json.dumps(clipped_plain)) <= 250


class TestPerToolMaxChars:
  """Tests per-tool character budget overrides."""

  def test_invalid_per_tool_max_chars_raises(self):
    with pytest.raises(TypeError, match="per_tool_max_chars"):
      ToolOutputClippingPlugin(per_tool_max_chars=[("a", 100)])  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="per_tool_max_chars keys"):
      ToolOutputClippingPlugin(per_tool_max_chars={1: 100})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="non-empty"):
      ToolOutputClippingPlugin(per_tool_max_chars={"": 100})
    with pytest.raises(TypeError, match="per_tool_max_chars\\['a'\\]"):
      ToolOutputClippingPlugin(per_tool_max_chars={"a": True})
    with pytest.raises(TypeError, match="per_tool_max_chars\\['a'\\]"):
      ToolOutputClippingPlugin(per_tool_max_chars={"a": 12.5})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="per_tool_max_chars\\['a'\\]"):
      ToolOutputClippingPlugin(per_tool_max_chars={"a": 0})
    with pytest.raises(ValueError, match="per_tool_max_chars\\['a'\\]"):
      ToolOutputClippingPlugin(per_tool_max_chars={"a": -5})

  @pytest.mark.asyncio
  async def test_per_tool_tighter_and_looser_budgets(self):
    plugin = ToolOutputClippingPlugin(
        max_chars=300,
        per_tool_max_chars={"noisy_search": 120, "read_source": 1000},
    )
    payload = {"text": "x" * 500}

    noisy_clipped = await plugin.after_tool_callback(
        tool=_make_tool("noisy_search"),
        tool_args={},
        tool_context=_make_tool_context(),
        result=dict(payload),
    )
    assert noisy_clipped is not None
    assert len(json.dumps(noisy_clipped)) <= 120

    generous_result = await plugin.after_tool_callback(
        tool=_make_tool("read_source"),
        tool_args={},
        tool_context=_make_tool_context(),
        result=dict(payload),
    )
    assert generous_result is None

    default_clipped = await plugin.after_tool_callback(
        tool=_make_tool("other_tool"),
        tool_args={},
        tool_context=_make_tool_context(),
        result=dict(payload),
    )
    assert default_clipped is not None
    assert len(json.dumps(default_clipped)) <= 300

  @pytest.mark.asyncio
  async def test_per_tool_precedence_with_allowlist_and_denylist(self):
    plugin = ToolOutputClippingPlugin(
        max_chars=500,
        tool_names=["listed_only"],
        excluded_tool_names=["blocked_tool"],
        per_tool_max_chars={"opted_in": 120, "blocked_tool": 120},
    )
    payload = {"text": "x" * 600}

    assert (
        await plugin.after_tool_callback(
            tool=_make_tool("opted_in"),
            tool_args={},
            tool_context=_make_tool_context(),
            result=dict(payload),
        )
        is not None
    )
    assert (
        await plugin.after_tool_callback(
            tool=_make_tool("blocked_tool"),
            tool_args={},
            tool_context=_make_tool_context(),
            result=dict(payload),
        )
        is None
    )
    assert (
        await plugin.after_tool_callback(
            tool=_make_tool("unlisted_tool"),
            tool_args={},
            tool_context=_make_tool_context(),
            result=dict(payload),
        )
        is None
    )

  @pytest.mark.asyncio
  async def test_per_tool_explicit_load_artifacts_override(self):
    plugin = ToolOutputClippingPlugin(
        max_chars=500,
        save_to_artifact=True,
        per_tool_max_chars={"load_artifacts": 350},
    )
    clipped = await plugin.after_tool_callback(
        tool=_make_tool("load_artifacts"),
        tool_args={},
        tool_context=_make_tool_context(),
        result={"text": "x" * 600},
    )
    assert clipped is not None
    assert len(json.dumps(clipped)) <= 350
