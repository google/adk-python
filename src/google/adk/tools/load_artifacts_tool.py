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
import binascii
from collections.abc import Sequence
import inspect
import io
import json
import logging
import re
import struct
from types import MappingProxyType
from typing import Any
from typing import Awaitable
from typing import Callable
from typing import TYPE_CHECKING
import zipfile

from google.genai import types
from typing_extensions import override
from typing_extensions import TypeAlias

from ..features import FeatureName
from ..features import is_feature_enabled
from .base_tool import BaseTool

# Marks an artifact as scoped to the user rather than to a single session.
_USER_NAMESPACE_PREFIX = 'user:'
# MIME types Gemini accepts for inline data in requests.
_GEMINI_SUPPORTED_INLINE_MIME_PREFIXES = (
    'image/',
    'audio/',
    'video/',
)
_GEMINI_SUPPORTED_INLINE_MIME_TYPES = frozenset({'application/pdf'})
# MIME subtypes that match a supported prefix above but that Gemini
# rejects with 400 INVALID_ARGUMENT when sent as inline data. These
# must fall through to the text-conversion path in
# `as_safe_part_for_llm` instead of being forwarded as inline image
# data. Verified empirically against gemini-2.5-flash via
# google-genai 1.69.0 on 2026-05-13.
_GEMINI_UNSUPPORTED_INLINE_SUBTYPES = frozenset({
    'image/svg',
    'image/svg+xml',
    'image/xml',
})
_TEXT_LIKE_MIME_TYPES = frozenset({
    'application/csv',
    'application/json',
    'application/svg+xml',
    'application/xml',
    # SVG/XML image variants are XML-based and Gemini rejects them as
    # inline image data (see _GEMINI_UNSUPPORTED_INLINE_SUBTYPES above), so
    # they fall through here and are delivered to the model as text.
    'image/svg',
    'image/svg+xml',
    'image/xml',
})
_SPREADSHEET_MIME_TYPES = frozenset({
    'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
    'application/vnd.ms-excel',
})
_XML_PREDEFINED_ENTITIES = MappingProxyType({
    'amp': '&',
    'lt': '<',
    'gt': '>',
    'quot': '"',
    'apos': "'",
})
_XML_REFERENCE_PATTERN = re.compile(
    r'&(#x[0-9a-fA-F]+|#[0-9]+|' + '|'.join(_XML_PREDEFINED_ENTITIES) + r');'
)

if TYPE_CHECKING:
  from ..models.llm_request import LlmRequest
  from .tool_context import ToolContext

logger = logging.getLogger('google_adk.' + __name__)


def _normalize_mime_type(mime_type: str | None) -> str | None:
  """Returns the normalized MIME type, without parameters like charset."""
  if not mime_type:
    return None
  return mime_type.split(';', 1)[0].strip().lower()


def _is_inline_mime_type_supported(mime_type: str | None) -> bool:
  """Returns True if Gemini accepts this MIME type as inline data."""
  normalized = _normalize_mime_type(mime_type)
  if not normalized:
    return False
  if normalized in _GEMINI_UNSUPPORTED_INLINE_SUBTYPES:
    return False
  return normalized.startswith(_GEMINI_SUPPORTED_INLINE_MIME_PREFIXES) or (
      normalized in _GEMINI_SUPPORTED_INLINE_MIME_TYPES
  )


def _maybe_base64_to_bytes(data: str) -> bytes | None:
  """Best-effort base64 decode for both std and urlsafe formats."""
  try:
    return base64.b64decode(data, validate=True)
  except (binascii.Error, ValueError):
    try:
      return base64.b64decode(data, altchars=b'-_', validate=True)
    except (binascii.Error, ValueError):
      return None


def _decode_xml_reference(match: re.Match[str]) -> str:
  """Decodes one predefined XML entity or numeric character reference."""
  # Not html.unescape: it applies HTML5 rules, e.g. '&#x80;' becomes U+20AC.
  reference = match.group(1)
  if not reference.startswith('#'):
    return _XML_PREDEFINED_ENTITIES[reference]
  is_hex = reference.startswith('#x')
  digits = (reference[2:] if is_hex else reference[1:]).lstrip('0') or '0'
  # Bounded so a huge decimal string never reaches int(), whatever its limit.
  if len(digits) > 7:  # Longer than U+10FFFF in either base.
    return match.group(0)
  codepoint = int(digits, 16 if is_hex else 10)
  # Preserve invalid XML character references instead of aborting extraction.
  if codepoint in (9, 10, 13) or (
      0x20 <= codepoint <= 0xD7FF
      or 0xE000 <= codepoint <= 0xFFFD
      or 0x10000 <= codepoint <= 0x10FFFF
  ):
    return chr(codepoint)
  return match.group(0)


def _try_extract_docx_text(data: bytes) -> str | None:
  """Extracts raw text from a DOCX binary."""
  # We use regex instead of standard XML parser to avoid XML bomb vulnerabilities,
  # and cap the zip extraction at 10 MB to prevent zip bombs.
  try:
    with zipfile.ZipFile(io.BytesIO(data)) as docx_zip:
      if 'word/document.xml' not in docx_zip.namelist():
        return None
      with docx_zip.open('word/document.xml') as xml_file:
        xml_content = xml_file.read(10 * 1024 * 1024).decode(
            'utf-8', errors='ignore'
        )

      # Find the prefix for the WordprocessingML namespace
      # xmlns:w="..." or xmlns:something="..."
      ns_match = re.search(
          r'xmlns:(\w+)="http://schemas.openxmlformats.org/wordprocessingml/2006/main"',
          xml_content,
      )
      prefix = ns_match.group(1) if ns_match else 'w'

      p_tag = f'{prefix}:p'
      t_tag = f'{prefix}:t'

      # Run elements other than text, mapped the same way as python-docx's
      # Run.text. A <w:br> adds a newline unless it is a page or column break.
      run_elements = {
          f'{prefix}:tab': '\t',
          f'{prefix}:ptab': '\t',
          f'{prefix}:br': '\n',
          f'{prefix}:cr': '\n',
          f'{prefix}:noBreakHyphen': '-',
      }
      # An attribute name starts after whitespace, so a long run of other
      # characters is tried once rather than from every position.
      attribute = re.compile(
          r'(?<!\S)([^\s=]+)\s*=\s*(?:"([^"]*)"|\'([^\']*)\')'
      )
      break_type = f'{prefix}:type'
      # Elements whose content is not document text: tab stop definitions
      # (<w:tabs> holds <w:tab> elements too), and tracked deletions and moves,
      # whose text is in <w:delText>. A self-closing <w:del/> only marks a
      # deleted paragraph mark and is ignored.
      skipped_elements = {
          f'{prefix}:tabs',
          f'{prefix}:del',
          f'{prefix}:moveFrom',
      }
      # One tag (closing slash, name, the rest of the tag) or the text between
      # tags. Quoted attribute values may contain '>'. The rest of the tag
      # starts with whitespace or '/', so it never overlaps the name, and the
      # pattern stays linear on malformed input.
      token = re.compile(
          r'<(/?)([^\s/<>]+)'
          r'([\s/][^<>"\']*(?:(?:"[^<"]*"|\'[^<\']*\')[^<>"\']*)*)?>'
          r'|([^<]+)'
      )

      paragraphs = []
      # Match only the paragraph tag itself, not other tags that share its
      # prefix (e.g. <w:proofErr>, <w:pPr>, <w:permStart>). Exclude '<' so
      # unclosed tags cannot cause O(n^2) scanning on untrusted input.
      for p in re.split(rf'<{p_tag}(?:\s[^<>]*|/)?>', xml_content):
        pieces = []
        has_text = False
        in_text = False
        skip_depth = 0
        for closing, name, attributes, text in token.findall(p):
          self_closing = attributes.endswith('/')
          if text:
            if in_text and not skip_depth:
              pieces.append(text)
          elif name in skipped_elements:
            if closing:
              skip_depth = max(skip_depth - 1, 0)
            elif not self_closing:
              skip_depth += 1
          elif skip_depth:
            continue
          elif name == t_tag:
            in_text = not closing and not self_closing
            has_text = has_text or in_text
          elif name in run_elements and not closing:
            if name == f'{prefix}:br' and any(
                key == break_type and (value or other) in ('page', 'column')
                for key, value, other in attribute.findall(attributes)
            ):
              continue
            pieces.append(run_elements[name])
        if has_text or pieces:
          paragraphs.append(
              _XML_REFERENCE_PATTERN.sub(_decode_xml_reference, ''.join(pieces))
          )

      return '\n'.join(paragraphs)
  except (zipfile.BadZipFile, KeyError, struct.error) as e:
    logger.debug('Failed to parse docx layout: %s', e)
    return None


def _parse_spreadsheet(data: bytes) -> str:
  """Parses a spreadsheet into a markdown representation.

  Args:
    data: The bytes content of the spreadsheet file (e.g., XLSX).

  Returns:
    A markdown string representing the spreadsheet, capped at 100 rows.
    Each sheet is rendered as a separate markdown table with a heading.
    Returns "[Empty Spreadsheet]" if the spreadsheet contains no data.
    Returns "[Error parsing spreadsheet: {e}]" if an error occurs during
    parsing, including details of the exception.
  """
  try:
    import pandas as pd

    with pd.ExcelFile(io.BytesIO(data)) as xl:
      output = []

      # Process each sheet
      for sheet_name in xl.sheet_names:
        df = xl.parse(sheet_name)
        if df.empty:
          continue
        # Cap rows to avoid exceeding context window limits
        max_rows = 100
        total_rows = len(df)

        if total_rows > max_rows:
          df_display = df.head(max_rows)
          truncation_notice = (
              f'\n\n[Output is limited to the first {max_rows} rows. Total '
              f'rows: {total_rows}]'
          )
        else:
          df_display = df
          truncation_notice = ''

        # Convert to markdown table
        markdown_table = df_display.to_markdown(
            index=False, numalign='left', stralign='left'
        )

        if markdown_table:
          markdown_table += truncation_notice

        output.append(f'### Sheet: {sheet_name}\n\n{markdown_table}')

      if not output:
        return '[Empty Spreadsheet]'

      return '\n\n'.join(output)

  except ImportError as e:
    logger.warning(f'Missing dependency for spreadsheet parsing: {e!r}')
    return (
        f'[Missing dependency: {e!r}. Pandas and its support libraries are'
        ' required to parse spreadsheets. Please install them using `pip'
        ' install pandas openpyxl tabulate xlrd`.]'
    )
  except ValueError as e:
    logger.warning(f'Invalid spreadsheet format or data: {e!r}')
    return f'[Invalid spreadsheet format: {e!r}]'
  except Exception as e:
    logger.warning(f'Failed to parse spreadsheet: {e!r}')
    return f'[Error parsing spreadsheet: {e!r}]'


def as_safe_part_for_llm(
    artifact: types.Part,
    artifact_name: str,
    enable_spreadsheet_parsing: bool = False,
) -> types.Part:
  """Returns a Part that is safe to send to an LLM.

  Useful for providing standard safety conversions for user-uploaded artifacts.

  Args:
    artifact: The artifact to convert to a safe Part.
    artifact_name: The name of the artifact.

  Returns:
    A safe Part for Gemini.
  """
  inline_data = artifact.inline_data
  if inline_data is None:
    return artifact

  mime_type = _normalize_mime_type(inline_data.mime_type)
  if inline_data.mime_type and _is_inline_mime_type_supported(mime_type):
    base, sep, params = inline_data.mime_type.partition(';')
    canonical_mime_type = f'{base.strip().lower()}{sep}{params}'
    if inline_data.mime_type == canonical_mime_type:
      return artifact
    return artifact.model_copy(
        update={
            'inline_data': inline_data.model_copy(
                update={'mime_type': canonical_mime_type}
            )
        }
    )

  mime_type = mime_type or 'application/octet-stream'
  data = inline_data.data
  if data is None:
    return types.Part.from_text(
        text=(
            f'[Artifact: {artifact_name}, type: {mime_type}. '
            'No inline data was provided.]'
        )
    )

  if isinstance(data, str):
    decoded = _maybe_base64_to_bytes(data)
    if decoded is None:
      return types.Part.from_text(text=data)
    data = decoded

  # Attempt DOCX extraction if file seems to be a docx document.
  is_docx = mime_type in (
      'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
      'application/octet-stream',
  ) or artifact_name.lower().endswith('.docx')
  if is_docx:
    extracted_text = _try_extract_docx_text(data)
    if extracted_text is not None:
      return types.Part.from_text(text=extracted_text)

  # Fallback to general text extraction
  is_text_like = (
      mime_type.startswith('text/')
      or mime_type in _TEXT_LIKE_MIME_TYPES
      or artifact_name.lower().endswith(('.csv', '.txt', '.json', '.xml'))
  )
  if is_text_like:
    try:
      return types.Part.from_text(text=data.decode('utf-8'))
    except UnicodeDecodeError:
      return types.Part.from_text(text=data.decode('utf-8', errors='replace'))

  if enable_spreadsheet_parsing and (
      mime_type in _SPREADSHEET_MIME_TYPES
      or artifact_name.lower().endswith(('.xlsx', '.xls'))
  ):
    return types.Part.from_text(text=_parse_spreadsheet(data))

  size_kb = len(data) / 1024
  return types.Part.from_text(
      text=(
          f'[Binary artifact: {artifact_name}, '
          f'type: {mime_type}, size: {size_kb:.1f} KB. '
          'Content cannot be displayed inline.]'
      )
  )


ProcessArtifactCallback: TypeAlias = Callable[
    [types.Part, str],
    types.Part | None | Awaitable[types.Part | None],
]
ProcessArtifactNamesCallback: TypeAlias = Callable[
    [list[str]],
    list[str] | Awaitable[list[str]],
]


def _resolve_requested_artifact_name(
    requested_name: str, available_names: set[str]
) -> str | None:
  """Maps a name the model asked for onto one the current session really has.

  The model chooses the name, so it is untrusted input: it is only honoured
  when the artifact service just listed it for this app, user and session.
  Backends key their storage on those identifiers joined with the filename, so
  one that normalises or splits the joined key could resolve a name that was
  never listed into a different scope.

  Args:
      requested_name: The artifact name supplied by the model.
      available_names: Names listed for the current scope, which is also the
        list the model was shown.

  Returns:
      The name to load, or None if the request does not match anything in
      scope.
  """
  if requested_name in available_names:
    return requested_name
  # User-scoped artifacts are often listed with their "user:" prefix and
  # models routinely drop it when echoing the name back. Conversely,
  # FileArtifactService lists an artifact saved with session_id=None under
  # its bare name, but a model may request it with the "user:" prefix.
  if requested_name.startswith(_USER_NAMESPACE_PREFIX):
    bare_name = requested_name.removeprefix(_USER_NAMESPACE_PREFIX)
    if bare_name in available_names:
      return requested_name
  else:
    prefixed_name = f'{_USER_NAMESPACE_PREFIX}{requested_name}'
    if prefixed_name in available_names:
      return prefixed_name
  return None


class LoadArtifactsTool(BaseTool):
  """A tool that loads the artifacts and adds them to the session."""

  def __init__(
      self,
      *,
      process_artifact: ProcessArtifactCallback | None = None,
      process_artifact_names: ProcessArtifactNamesCallback | None = None,
      enable_spreadsheet_parsing: bool = False,
  ) -> None:
    """Initializes the tool.

    Args:
      process_artifact: An optional sync or async callable with signature
        `(artifact: types.Part, artifact_name: str) -> types.Part | None |
        Awaitable[types.Part | None]`. Allows artifact parts to be customized or
        filtered before being added to the LLM request. `artifact_name` is the
        name the artifact was loaded under, which carries the `user:` prefix for
        a user-scoped artifact even when the model omitted it. If `None`
        (default), the built-in safety conversion (`as_safe_part_for_llm`) is
        used to convert unsupported formats (e.g., extracting text from
        DOCX/CSV/JSON/plain text or replacing binary data with safe placeholder
        descriptions). If a custom function is supplied, it bypasses default
        safety conversions; returning `None` skips the artifact so it is omitted
        from the request. If a custom callback raises an exception, the error is
        logged and the artifact is skipped.
      process_artifact_names: An optional sync or async callable with signature
        `(artifact_names: list[str]) -> list[str]`. The callback must return a
        list of strings (a subset of `artifact_names`); sets or other
        collections are not accepted. The returned names are exposed to the
        LLM and are the only names the tool will load, except when loading a
        bare name falls back to a user-scoped artifact as described below.
        This can be used to hide artifacts that are intended only for control
        code. The callback may be invoked more than once per request and
        should be cheap and deterministic. Note that loading a bare name will
        not fall back to a user-scoped artifact if that prefixed name was
        withheld by the callback (i.e., present in the listing but absent from
        the returned names). If the callback raises an exception,
        the error is logged and no artifacts are exposed for the request.
      enable_spreadsheet_parsing: Whether to enable spreadsheet parsing files
        (e.g., .xlsx, .xls) into text. Defaults to False.
    """
    super().__init__(
        name='load_artifacts',
        description=("""Loads artifacts into the session for this request.

NOTE: Call when you need access to artifacts (for example, uploads saved by the
web UI)."""),
    )
    self._process_artifact: ProcessArtifactCallback | None = process_artifact
    self._process_artifact_names: ProcessArtifactNamesCallback | None = (
        process_artifact_names
    )
    self._enable_spreadsheet_parsing: bool = enable_spreadsheet_parsing

  def _get_declaration(self) -> types.FunctionDeclaration | None:
    if is_feature_enabled(FeatureName.JSON_SCHEMA_FOR_FUNC_DECL):
      return types.FunctionDeclaration(
          name=self.name,
          description=self.description,
          parameters_json_schema={
              'type': 'object',
              'properties': {
                  'artifact_names': {
                      'type': 'array',
                      'items': {'type': 'string'},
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
                'artifact_names': types.Schema(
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
    raw_artifact_names = args.get('artifact_names', [])
    # Any sequence is accepted, because a caller that builds the args itself
    # may pass a tuple.
    if (
        isinstance(raw_artifact_names, (str, bytes))
        or not isinstance(raw_artifact_names, Sequence)
        or not all(isinstance(name, str) for name in raw_artifact_names)
    ):
      return {
          'error': "'artifact_names' must be a list of strings.",
          'error_code': 'INVALID_ARGUMENTS',
      }
    artifact_names = [
        name for name in raw_artifact_names if isinstance(name, str)
    ]
    if self._process_artifact_names is not None:
      allowed_artifact_names, _ = await self._get_artifact_names(tool_context)
      allowed_set = set(allowed_artifact_names)
      artifact_names = [
          name
          for name in artifact_names
          if _resolve_requested_artifact_name(name, allowed_set) is not None
      ]
    return {
        'artifact_names': artifact_names,
        'status': (
            'artifact contents temporarily inserted and removed. to access'
            ' these artifacts, call load_artifacts tool again.'
        ),
    }

  async def _get_artifact_names(
      self, tool_context: ToolContext
  ) -> tuple[list[str], set[str]]:
    artifact_names = await tool_context.list_artifacts()
    raw_names = set(artifact_names) if artifact_names is not None else set()
    if self._process_artifact_names is None:
      return (
          list(artifact_names) if artifact_names is not None else [],
          raw_names,
      )

    try:
      raw_name_list = list(artifact_names) if artifact_names is not None else []
      processed_names = self._process_artifact_names(raw_name_list)
      if inspect.isawaitable(processed_names):
        processed_names = await processed_names
      if not isinstance(processed_names, list):
        raise TypeError(
            'process_artifact_names callback must return a list of strings,'
            f' got {type(processed_names).__name__}.'
        )
      return [name for name in processed_names if name in raw_names], raw_names
    except Exception:  # pylint: disable=broad-exception-caught
      logger.exception('Failed to process artifact names, skipping.')
      return [], raw_names

  @override
  async def process_llm_request(
      self, *, tool_context: ToolContext, llm_request: LlmRequest
  ) -> None:
    await super().process_llm_request(
        tool_context=tool_context,
        llm_request=llm_request,
    )
    await self._append_artifacts_to_llm_request(
        tool_context=tool_context, llm_request=llm_request
    )

  async def _append_artifacts_to_llm_request(
      self, *, tool_context: ToolContext, llm_request: LlmRequest
  ) -> None:
    artifact_names, raw_names = await self._get_artifact_names(tool_context)
    if not artifact_names:
      return

    instruction_text = f"""You have a list of artifacts:
  {json.dumps(artifact_names)}

  When the user asks questions about any of the artifacts, you should call the
  `load_artifacts` function to load the artifact. Always call load_artifacts
  before answering questions related to the artifacts, regardless of whether the
  artifacts have been loaded before. Do not depend on prior answers about the
  artifacts.
  """
    llm_request._append_dynamic_instructions([instruction_text])

    # Attach the content of the artifacts if the model requests them.
    # This only adds the content to the model request, instead of the session.
    if llm_request.contents and llm_request.contents[-1].parts:
      available_names = set(artifact_names)
      withheld_names = raw_names - available_names
      for part in llm_request.contents[-1].parts:
        function_response = part.function_response
        if function_response and function_response.name == 'load_artifacts':
          response = function_response.response or {}
          raw_artifact_names = response.get('artifact_names', [])
          if (
              isinstance(raw_artifact_names, (str, bytes))
              or not isinstance(raw_artifact_names, Sequence)
              or not all(isinstance(name, str) for name in raw_artifact_names)
          ):
            logger.warning(
                'Ignoring invalid artifact_names in load_artifacts response.'
            )
            continue
          for requested_name in raw_artifact_names:
            artifact_name = _resolve_requested_artifact_name(
                requested_name, available_names
            )
            if artifact_name is None:
              logger.warning(
                  'Artifact "%s" is not available in this session, skipping',
                  requested_name,
              )
              continue

            if (
                self._process_artifact_names is not None
                and artifact_name not in available_names
                and artifact_name.startswith(_USER_NAMESPACE_PREFIX)
            ):
              artifact_name = artifact_name.removeprefix(_USER_NAMESPACE_PREFIX)

            artifact = await tool_context.load_artifact(artifact_name)

            # A backend may list a user-scoped artifact under its bare name, in
            # which case the session scope searched above does not hold it. The
            # retry stays within this user because the name was listed for them,
            # unless the user-scoped name was explicitly withheld by a callback.
            user_prefixed_name = f'{_USER_NAMESPACE_PREFIX}{artifact_name}'
            if (
                artifact is None
                and not artifact_name.startswith(_USER_NAMESPACE_PREFIX)
                and user_prefixed_name not in withheld_names
            ):
              artifact_name = user_prefixed_name
              artifact = await tool_context.load_artifact(artifact_name)

            if artifact is None:
              logger.warning('Artifact "%s" not found, skipping', artifact_name)
              continue

            # The resolved name, so a callback that filters on scope sees the
            # name the artifact was really loaded under. The prompt text below
            # keeps the model's own wording, as the other ADK languages do.
            if self._process_artifact is not None:
              try:
                artifact_part = self._process_artifact(artifact, artifact_name)
                if inspect.isawaitable(artifact_part):
                  artifact_part = await artifact_part
              except Exception:  # pylint: disable=broad-exception-caught
                logger.exception(
                    'Failed to process artifact "%s", skipping.', artifact_name
                )
                continue
            else:
              # The model's own wording, because this name is interpolated into
              # placeholder text the model reads. The suffix heuristics inside
              # are unaffected by the prefix.
              artifact_part = as_safe_part_for_llm(
                  artifact, requested_name, self._enable_spreadsheet_parsing
              )

            if artifact_part is None:
              continue
            if artifact_part is not artifact:
              mime_type = (
                  artifact.inline_data.mime_type
                  if artifact.inline_data
                  else None
              )
              logger.debug(
                  'Transformed artifact "%s" (mime_type=%s) to Part',
                  artifact_name,
                  mime_type,
              )

            llm_request.contents.append(
                types.Content(
                    role='user',
                    parts=[
                        types.Part.from_text(
                            text=f'Artifact {requested_name} is:'
                        ),
                        artifact_part,
                    ],
                )
            )


load_artifacts_tool = LoadArtifactsTool()
