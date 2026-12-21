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

import base64
import json
import logging
from typing import Any
from typing import TYPE_CHECKING

from google.genai import types
from typing_extensions import override

from . import _confirmation_utils
from ..features import FeatureName
from ..features import is_feature_enabled
from ..models.llm_request import _last_non_transient_content
from ..models.llm_request import LlmRequest
from .base_tool import BaseTool

if TYPE_CHECKING:
  from mcp_toolset import McpToolset

  from .tool_context import ToolContext

logger = logging.getLogger("google_adk." + __name__)


class LoadMcpResourceTool(BaseTool):
  """A tool that loads the MCP resources and adds them to the session."""

  def __init__(self, mcp_toolset: McpToolset):
    super().__init__(
        name="load_mcp_resource",
        description="""Loads resources from the MCP server.

NOTE: Call when you need access to resources.""",
    )
    self._mcp_toolset = mcp_toolset

  @override
  async def check_require_confirmation(
      self, args: dict[str, Any], tool_context: ToolContext
  ) -> bool:
    return await _confirmation_utils.check_require_confirmation(
        self._mcp_toolset.require_confirmation,
        args=args,
        tool_context=tool_context,
    )

  def _get_declaration(self) -> types.FunctionDeclaration | None:
    if is_feature_enabled(FeatureName.JSON_SCHEMA_FOR_FUNC_DECL):
      return types.FunctionDeclaration(
          name=self.name,
          description=self.description,
          parameters_json_schema={
              "type": "object",
              "properties": {
                  "resource_names": {
                      "type": "array",
                      "items": {"type": "string"},
                  },
              },
          },
      )
    return types.FunctionDeclaration(
        name=self.name,
        description=self.description,
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "resource_names": types.Schema(
                    type=types.Type.ARRAY,
                    items=types.Schema(
                        type=types.Type.STRING,
                    ),
                )
            },
        ),
    )

  @override
  async def run_async(
      self, *, args: dict[str, Any], tool_context: ToolContext
  ) -> Any:
    resource_names: list[str] = args.get("resource_names", [])
    return {
        "resource_names": resource_names,
        "status": (
            "resource contents temporarily inserted and removed. to access"
            " these resources, call load_mcp_resource tool again."
        ),
    }

  @override
  async def process_llm_request(
      self, *, tool_context: ToolContext, llm_request: LlmRequest
  ) -> None:
    await super().process_llm_request(
        tool_context=tool_context,
        llm_request=llm_request,
    )
    await self._append_resources_to_llm_request(
        tool_context=tool_context, llm_request=llm_request
    )

  async def _append_resources_to_llm_request(
      self, *, tool_context: ToolContext, llm_request: LlmRequest
  ) -> None:
    try:
      resource_names = await self._mcp_toolset.list_resources(
          readonly_context=tool_context
      )
      if resource_names:
        llm_request._append_dynamic_instructions(
            [f"""You have a list of MCP resources:
{json.dumps(resource_names)}

When the user asks questions about any of the resources, you should call the
`load_mcp_resource` function to load the resource. Always call load_mcp_resource
before answering questions related to the resources.
"""]
        )
    except Exception as e:
      logger.warning("Failed to list MCP resources: %s", e)

    # Attach content. The function response is in the last content that ADK did
    # not insert itself: another resource tool or a memory tool may already
    # have added request-scoped content after it.
    last_content = _last_non_transient_content(llm_request)
    transient = getattr(llm_request, "_transient_user_contents", None)
    if last_content and last_content.parts:
      for part in last_content.parts:
        function_response = part.function_response
        if function_response and function_response.name == self.name:
          response = function_response.response or {}
          resource_names = response.get("resource_names", [])
          for resource_name in resource_names:
            try:
              contents = await self._mcp_toolset.read_resource(
                  resource_name, readonly_context=tool_context
              )

              for content in contents:
                part = self._mcp_content_to_part(content, resource_name)
                resource_content = types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(
                            text=f"Resource {resource_name} is:"
                        ),
                        part,
                    ],
                )
                llm_request.contents.append(resource_content)
                if type(transient) is list:
                  transient.append(resource_content)
            except Exception as e:
              logger.warning(
                  "Failed to read MCP resource '%s': %s", resource_name, e
              )
              continue

  def _mcp_content_to_part(
      self, content: Any, resource_name: str
  ) -> types.Part:
    if hasattr(content, "text") and content.text is not None:
      return types.Part.from_text(text=content.text)
    elif hasattr(content, "blob") and content.blob is not None:
      try:
        data = base64.b64decode(content.blob)
        # MCP SDK 1.x spells this `mimeType`, 2.x `mime_type`. Reading only one
        # raises an AttributeError that the except below turns into the
        # placeholder text, so every binary resource would look undecodable.
        mime_type = (
            getattr(content, "mimeType", None)
            or getattr(content, "mime_type", None)
            or "application/octet-stream"
        )
        return types.Part.from_bytes(data=data, mime_type=mime_type)
      except Exception:
        return types.Part.from_text(
            text=f"[Binary content for {resource_name} could not be decoded]"
        )
    else:
      return types.Part.from_text(
          text=f"[Unknown content type for {resource_name}]"
      )
