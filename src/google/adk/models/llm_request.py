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

import logging
from typing import Annotated
from typing import Any
from typing import get_origin
from typing import Literal
from typing import TYPE_CHECKING

from google.genai import types
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import PrivateAttr
from typing_extensions import Self

from . import _transient_user_content
from ..agents.context_cache_config import ContextCacheConfig
from ..tools.base_tool import BaseTool
from ..utils._schema_utils import schema_to_json_schema
from ..utils._schema_utils import SchemaType
from ._service_tier import ServiceTier
from .cache_metadata import CacheMetadata

if TYPE_CHECKING:
  from google.genai import Client
  from google.genai._api_client import BaseApiClient

  from .base_llm import BaseLlm


class _StepModelCache:
  """Models resolved for one ``LlmRequest``, separated by ``live`` mode.

  Each entry records the agent identity it was resolved for, so reusing a
  request object with another agent misses instead of returning the wrong
  model. ``live=False`` and ``live=True`` hold distinct slots because request
  assembly queries both on the same request.
  """

  def __init__(self) -> None:
    self._entries: dict[bool, tuple[object, BaseLlm]] = {}

  def get(self, agent: object, *, live: bool) -> BaseLlm | None:
    entry = self._entries.get(live)
    if entry is not None and entry[0] is agent:
      return entry[1]
    return None

  def put(self, agent: object, *, live: bool, model: BaseLlm) -> None:
    self._entries[live] = (agent, model)

  def __eq__(self, other: object) -> bool:
    # Pydantic compares private attrs; cached models must not affect equality.
    return True if isinstance(other, _StepModelCache) else NotImplemented

  def __deepcopy__(self, memo: dict[int, Any]) -> _StepModelCache:
    del memo
    # A BaseLlm holds transport clients that cannot be deep-copied.
    return _StepModelCache()

  def __reduce__(self) -> tuple[type[_StepModelCache], tuple[()]]:
    return (_StepModelCache, ())


_is_transient_user_content = _transient_user_content.is_transient_user_content
_last_non_transient_content = _transient_user_content.last_non_transient_content


def _find_tool_with_function_declarations(
    llm_request: LlmRequest,
) -> types.Tool | None:
  """Find an existing Tool with function_declarations in the LlmRequest."""
  # TODO: add individual tool with declaration and merge in google_llm.py
  if not llm_request.config or not llm_request.config.tools:
    return None

  return next(
      (
          tool
          for tool in llm_request.config.tools
          if isinstance(tool, types.Tool) and tool.function_declarations
      ),
      None,
  )


class LlmRequest(BaseModel):
  """LLM request class that allows passing in tools, output schema and system

  instructions to the model.

  Attributes:
    model: The model name.
    contents: The contents to send to the model.
    config: Additional config for the generate content request.
    tools_dict: The tools dictionary.
    cache_config: Context cache configuration for this request.
    cache_metadata: Cache metadata from previous requests, used for cache management.
  """

  model_config = ConfigDict(arbitrary_types_allowed=True)
  """The pydantic model config."""

  model: str | None = None
  """The model name."""

  contents: list[types.Content] = Field(default_factory=list)
  """The contents to send to the model."""

  config: types.GenerateContentConfig = Field(
      default_factory=types.GenerateContentConfig
  )
  live_connect_config: types.LiveConnectConfig = Field(
      default_factory=types.LiveConnectConfig
  )
  """Additional config for the generate content request.

  tools in generate_content_config should not be set.
  """
  tools_dict: dict[str, BaseTool] = Field(default_factory=dict, exclude=True)
  """The tools dictionary."""

  cache_config: ContextCacheConfig | None = None
  """Context cache configuration for this request."""

  cache_metadata: CacheMetadata | None = None
  """Cache metadata from previous requests, used for cache management."""

  cacheable_contents_token_count: int | None = None
  """Token count from previous request's prompt, used for cache size validation."""

  previous_interaction_id: str | None = None
  """The ID of the previous interaction for stateful conversations.

  When using the interactions API, this ID is used to chain interactions
  together, allowing the API to maintain conversation state without sending
  the full history.
  """

  service_tier: ServiceTier | str | None = None
  """Serving tier for this request, copied from `RunConfig.service_tier`.

  Set only for models on the interactions API, which is the only path with a
  serving tier. `None` means the run asked for no tier, so the default applies.
  """

  _session_id: str | None = PrivateAttr(default=None)
  """Internal ADK session ID populated by the LLM flow before model callbacks.

  Used by adapters that forward conversation grouping metadata (such as
  ``LiteLlm`` proxy requests). Excluded from serialization and the public
  ``LlmRequest`` schema; ``None`` for requests built outside an LLM flow or on
  live paths.
  """

  _dynamic_instructions: list[str] = PrivateAttr(default_factory=list)
  """Dynamic instructions generated by tools that should be resolved in finalized contents/system instructions."""

  _is_managed_agent: bool = PrivateAttr(default=False)
  """Internal flag: whether this request was built by a ManagedAgent.

  This is an internal implementation detail (not part of the serialized request
  schema). It is set by ``ManagedAgent`` and read only through the
  ``_is_managed_agent`` helper in ``model_name_utils`` so built-in tools resolve
  server-side without a Gemini model.
  """

  _has_static_instruction: bool = PrivateAttr(default=False)
  """Whether the request has non-text static_instruction content.

  These must stay a stable request prefix across turns so that provider-side
  context caching can key off of them, so the contents processor tracks them
  separately from other instruction-related contents.
  """

  _static_instruction_prefix_end_index: int | None = PrivateAttr(default=None)
  """Index in ``contents`` immediately after the static-instruction prefix,
  once it has been placed at the front of the request.

  ``_add_instructions_to_user_content`` (contents.py) is called once per
  turn for the main instruction/dynamic-instruction bundle, and again by
  ``_finalize_dynamic_instructions`` (base_llm_flow.py) whenever a tool
  contributes a dynamic instruction. Only the first call should insert at
  index 0; later calls must insert right after the tracked prefix instead,
  or they would push tool-triggered content in front of it and break the
  stable-prefix guarantee.
  """

  _transient_user_contents: list[types.Content] = PrivateAttr(
      default_factory=list
  )
  """Non-static transient user contents inserted by ``_insert_transient_user_content``."""

  _fenced_tool_names: set[str] = PrivateAttr(default_factory=set)
  """Names of tools whose declarations are fenced as untrusted (e.g. MCP tools).

  Set through ``_mark_tool_fenced`` and read through
  ``_schema_utils.fenced_tool_names()`` by adapters that render a tool's output
  schema into its description, so the schema stays fenced even when the
  description is empty.
  """

  _resolved_models: _StepModelCache = PrivateAttr(
      default_factory=_StepModelCache
  )
  """Per-step cache of models resolved while assembling and sending this request."""

  _tool_appended_contents: list[types.Content] = PrivateAttr(
      default_factory=list
  )
  """Request-scoped user contents appended by tools during request assembly."""

  def __deepcopy__(self, memo: dict[int, Any] | None = None) -> Self:
    # Share one memo dict so model_copy(deep=True) keeps content identities.
    return super().__deepcopy__({} if memo is None else memo)

  @staticmethod
  def _get_model_cache(
      llm_request: LlmRequest | None,
  ) -> _StepModelCache | None:
    if llm_request is None:
      return None
    cache = getattr(llm_request, "_resolved_models", None)
    return cache if isinstance(cache, _StepModelCache) else None

  def _append_dynamic_instructions(self, instructions: list[str]) -> None:
    """Appends dynamic instructions to the request."""
    self._dynamic_instructions.extend(instructions)

  def _mark_tool_fenced(self, name: str) -> None:
    """Records that the named tool's declaration is fenced as untrusted."""
    self._fenced_tool_names.add(name)

  def append_instructions(
      self, instructions: list[str] | types.Content
  ) -> list[types.Content]:
    """Appends instructions to the system instruction.

    Args:
      instructions: The instructions to append. Can be:
        - list[str]: Strings to append/concatenate to system instruction
        - types.Content: Content object to append to system instruction

    Returns:
      List of user contents from non-text parts (when instructions is types.Content
      with non-text parts). Empty list otherwise.

    Note: Model API requires system_instruction to be a string. Non-text parts
    in Content are processed with references in system_instruction and returned
    as user contents.

    Behavior:
      - list[str]: concatenates with existing system_instruction using \\n\\n
      - types.Content: extracts text parts with references to non-text parts,
        returns non-text parts as user contents
    """

    # Handle Content object
    if isinstance(instructions, types.Content):
      text_parts = []
      user_contents = []

      # Process all parts, creating references for non-text parts
      non_text_count = 0
      for part in instructions.parts or []:
        if part.text:
          # Text part - add to system instruction
          text_parts.append(part.text)
        elif part.inline_data:
          # Inline data part - create reference and user content
          reference_id = f"inline_data_{non_text_count}"
          non_text_count += 1

          # Create descriptive reference based on mime_type and display_name
          display_info = []
          if part.inline_data.display_name:
            display_info.append(f"'{part.inline_data.display_name}'")
          if part.inline_data.mime_type:
            display_info.append(f"type: {part.inline_data.mime_type}")

          display_text = f" ({', '.join(display_info)})" if display_info else ""
          reference_text = (
              f"[Reference to inline binary data: {reference_id}{display_text}]"
          )
          text_parts.append(reference_text)

          # Create user content with reference and data
          user_content = types.Content(
              role="user",
              parts=[
                  types.Part.from_text(
                      text=f"Referenced inline data: {reference_id}"
                  ),
                  types.Part(inline_data=part.inline_data),
              ],
          )
          user_contents.append(user_content)

        elif part.file_data:
          # File data part - create reference and user content
          reference_id = f"file_data_{non_text_count}"
          non_text_count += 1

          # Create descriptive reference based on file_uri and display_name
          display_info = []
          if part.file_data.display_name:
            display_info.append(f"'{part.file_data.display_name}'")
          if part.file_data.file_uri:
            display_info.append(f"URI: {part.file_data.file_uri}")
          if part.file_data.mime_type:
            display_info.append(f"type: {part.file_data.mime_type}")

          display_text = f" ({', '.join(display_info)})" if display_info else ""
          reference_text = (
              f"[Reference to file data: {reference_id}{display_text}]"
          )
          text_parts.append(reference_text)

          # Create user content with reference and file data
          user_content = types.Content(
              role="user",
              parts=[
                  types.Part.from_text(
                      text=f"Referenced file data: {reference_id}"
                  ),
                  types.Part(file_data=part.file_data),
              ],
          )
          user_contents.append(user_content)

      # Handle text parts for system instruction
      if text_parts:
        new_text = "\n\n".join(text_parts)
        if not self.config.system_instruction:
          self.config.system_instruction = new_text
        elif isinstance(self.config.system_instruction, str):
          self.config.system_instruction += "\n\n" + new_text
        else:
          # Log warning for unsupported system_instruction types
          logging.warning(
              "Cannot append to system_instruction of unsupported type: %s. "
              "Only string system_instruction is supported.",
              type(self.config.system_instruction),
          )

      # Add user contents directly to llm_request.contents
      if user_contents:
        self.contents.extend(user_contents)
        self._has_static_instruction = True

      return user_contents

    # Handle list of strings
    if isinstance(instructions, list) and all(
        isinstance(inst, str) for inst in instructions
    ):
      if not instructions:  # Handle empty list
        return []

      new_text = "\n\n".join(instructions)
      if not self.config.system_instruction:
        self.config.system_instruction = new_text
      elif isinstance(self.config.system_instruction, str):
        self.config.system_instruction += "\n\n" + new_text
      else:
        # Log warning for unsupported system_instruction types
        logging.warning(
            "Cannot append to system_instruction of unsupported type: %s. "
            "Only string system_instruction is supported.",
            type(self.config.system_instruction),
        )
      return []

    # Invalid input
    raise TypeError(
        "instructions must be list[str] or types.Content, got"
        f" {type(instructions).__name__}."
    )

  def append_tools(self, tools: list[BaseTool]) -> None:
    """Appends tools to the request.

    Args:
      tools: The tools to append.
    """

    if not tools:
      return
    declarations = []
    for tool in tools:
      declaration = tool._get_declaration()
      if declaration:
        declarations.append(declaration)
        if tool.name in self.tools_dict:
          # Both declarations are still advertised to the model, but only one
          # tool can hold the name, so calls land on the survivor.
          logging.warning(
              "Duplicate tool name %r: the previously registered tool is"
              " shadowed and can no longer be called.",
              tool.name,
          )
        self.tools_dict[tool.name] = tool
    if declarations:
      if self.config.tools is None:
        self.config.tools = []

      # Find existing tool with function_declarations and append to it
      if tool_with_function_declarations := _find_tool_with_function_declarations(
          self
      ):
        if tool_with_function_declarations.function_declarations is None:
          tool_with_function_declarations.function_declarations = []
        tool_with_function_declarations.function_declarations.extend(
            declarations
        )
      else:
        # No existing tool with function_declarations, create new one
        self.config.tools.append(types.Tool(function_declarations=declarations))

  def _insert_transient_user_content(
      self, contents: list[types.Content]
  ) -> None:
    """Insert request-scoped user context at the current-turn boundary.

    Transient retrieval or dynamic instruction content belongs before the
    latest ordinary user batch, but after a function response when the model
    is continuing a tool-call turn. Keeping it at this boundary prevents the
    request-scoped content from entering a reusable system/history prefix.
    """
    if not contents:
      return

    if (
        self._has_static_instruction
        and self._static_instruction_prefix_end_index is None
    ):
      # Non-text static_instruction content must remain a stable request
      # prefix across turns (for provider-side context caching). The first
      # call for this request places it at the very beginning, followed by
      # the rest of the instruction contents (e.g. the dynamic instruction),
      # ahead of conversation history rather than just ahead of the latest
      # user turn.
      insert_index = 0
      self.contents[insert_index:insert_index] = contents
      self._static_instruction_prefix_end_index = len(contents)
      return

    self._transient_user_contents.extend(contents)

    insert_index = len(self.contents)
    for i in range(len(self.contents) - 1, -1, -1):
      content = self.contents[i]
      if content.role != "user":
        insert_index = i + 1
        break
      if any(part.function_response for part in content.parts or []):
        insert_index = i + 1
        break
      insert_index = i

    # Clamp if we have a static prefix
    if self._has_static_instruction:
      assert self._static_instruction_prefix_end_index is not None
      insert_index = max(
          insert_index, self._static_instruction_prefix_end_index
      )

    self.contents[insert_index:insert_index] = contents

  def set_output_schema(
      self,
      output_schema: SchemaType | None = None,
      *,
      base_model: SchemaType | None = None,
  ) -> None:
    """Sets the output schema for the request.

    Args:
      output_schema: The output schema to set. Supports all types from
        SchemaUnion:
        - type[BaseModel]: A pydantic model class (e.g., MySchema)
        - list[type[BaseModel]]: A generic list type (e.g., list[MySchema])
        - list[primitive]: e.g., list[str], list[int]
        - dict: Raw dict schemas
        - Schema: Google's Schema type
      base_model: Deprecated alias for output_schema. Use output_schema instead.
    """
    schema = output_schema or base_model
    if schema is None:
      raise ValueError(
          "Either output_schema or base_model must be provided."
          " Pass output_schema=<your_schema> (base_model is deprecated)."
      )

    if get_origin(schema) in (Literal, Annotated):
      self.config.response_schema = None
      self.config.response_json_schema = schema_to_json_schema(schema)
    else:
      self.config.response_json_schema = None
      self.config.response_schema = schema
    self.config.response_mime_type = "application/json"

  def to_generate_content_body(
      self,
      *,
      vertexai: bool | None = None,
      api_client: Client | BaseApiClient | None = None,
  ) -> dict[str, Any]:
    """Returns this request as a ``generateContent`` request body.

    ``config`` is one flat namespace, but its fields go to three different
    places on the wire. Some sit at the top level, most belong inside
    ``generationConfig``, and a few are consumed by the client library and
    rejected by the endpoint. Getting that split wrong does not raise: bury
    ``tools`` in ``generationConfig`` and the call returns 200 with no function
    call in it, because none was ever offered.

    Custom ``BaseLlm`` implementations that build their own request body should
    use this rather than flattening ``config`` by hand.

    Args:
      vertexai: Whether the body is bound for Vertex AI rather than the Gemini
        Developer API. Defaults to the backend ADK is configured for, which is
        the Gemini Developer API unless ``GOOGLE_GENAI_USE_ENTERPRISE`` (or the
        deprecated ``GOOGLE_GENAI_USE_VERTEXAI``) is enabled. Ignored when
        ``api_client`` is given.
      api_client: A genai ``Client`` or ``BaseApiClient``, if the caller has
        one. Needed on Vertex AI to expand a short ``cached_content`` name.

    Returns:
      A JSON-serializable dict ready to send as the request body.

    Raises:
      ValueError: If a config field is not valid for the target API, or if
        ``cached_content`` is a short name on Vertex AI and no ``api_client``
        is given.
    """
    # Imported here rather than at module scope: this pulls in google.genai's
    # model converters, which nothing else in this module needs.
    from ._generate_content_body import to_generate_content_body

    return to_generate_content_body(
        self, vertexai=vertexai, api_client=api_client
    )
