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

import base64
import io
import logging
import time
from typing import Any
from typing import cast
from unittest import mock
import zipfile

from google.adk.features import FeatureName
from google.adk.features._feature_registry import temporary_feature_override
from google.adk.models._transient_user_content import append_tool_content
from google.adk.models._transient_user_content import is_tool_appended_content
from google.adk.models._transient_user_content import is_transient_user_content
from google.adk.models.llm_request import LlmRequest
from google.adk.tools.load_artifacts_tool import _maybe_base64_to_bytes
from google.adk.tools.load_artifacts_tool import load_artifacts_tool
from google.adk.tools.load_artifacts_tool import LoadArtifactsTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types
import pandas as pd
import pytest


class _StubToolContext:
  """Minimal ToolContext stub for LoadArtifactsTool tests."""

  def __init__(
      self,
      artifacts_by_name: dict[str, types.Part],
      out_of_scope_artifacts_by_name: dict[str, types.Part] | None = None,
  ):
    """Stubs the artifact service.

    Args:
        artifacts_by_name: Artifacts in scope, which list_artifacts reports.
        out_of_scope_artifacts_by_name: Artifacts the backend would return for a
          name outside the current scope but that list_artifacts does not
          report, modelling a backend whose keying does not isolate scopes.
    """
    self._artifacts_by_name = artifacts_by_name
    self._out_of_scope_artifacts_by_name = out_of_scope_artifacts_by_name or {}
    self.loaded_names: list[str] = []

  async def list_artifacts(self) -> list[str]:
    return list(self._artifacts_by_name.keys())

  async def load_artifact(self, name: str) -> types.Part | None:
    self.loaded_names.append(name)
    if name in self._artifacts_by_name:
      return self._artifacts_by_name[name]
    return self._out_of_scope_artifacts_by_name.get(name)


@pytest.mark.asyncio
async def test_load_artifacts_converts_unsupported_mime_to_text():
  """Unsupported inline MIME types are converted to text parts."""
  artifact_name = 'test.csv'
  csv_bytes = b'col1,col2\n1,2\n'
  artifact = types.Part(
      inline_data=types.Blob(data=csv_bytes, mime_type='application/csv')
  )

  tool_context = _StubToolContext({artifact_name: artifact})
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='load_artifacts',
                          response={'artifact_names': [artifact_name]},
                      )
                  )
              ],
          )
      ]
  )

  await load_artifacts_tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  assert llm_request.contents[-1].parts[0].text == (
      f'Artifact {artifact_name} is:'
  )
  artifact_part = llm_request.contents[-1].parts[1]
  assert artifact_part.inline_data is None
  assert artifact_part.text == csv_bytes.decode('utf-8')


@pytest.mark.asyncio
async def test_load_artifacts_multi_part_traversal():
  """Function response is found when not at parts[0]."""
  artifact_name = 'test.txt'
  artifact = types.Part.from_text(text='artifact content')

  tool_context = _StubToolContext({artifact_name: artifact})
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part.from_text(text='prior text part'),
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='load_artifacts',
                          response={'artifact_names': [artifact_name]},
                      )
                  ),
              ],
          )
      ]
  )

  await load_artifacts_tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  assert len(llm_request.contents) == 2
  assert (
      llm_request.contents[-1].parts[0].text == f'Artifact {artifact_name} is:'
  )
  assert llm_request.contents[-1].parts[1].text == 'artifact content'


@pytest.mark.asyncio
async def test_load_artifacts_converts_base64_unsupported_mime_to_text():
  """Unsupported base64 string data is converted to text parts."""
  artifact_name = 'test.csv'
  csv_bytes = b'col1,col2\n1,2\n'
  csv_base64 = base64.b64encode(csv_bytes).decode('ascii')
  artifact = types.Part(
      inline_data=types.Blob(data=csv_base64, mime_type='application/csv')
  )

  tool_context = _StubToolContext({artifact_name: artifact})
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='load_artifacts',
                          response={'artifact_names': [artifact_name]},
                      )
                  )
              ],
          )
      ]
  )

  await load_artifacts_tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  artifact_part = llm_request.contents[-1].parts[1]
  assert artifact_part.inline_data is None
  assert artifact_part.text == csv_bytes.decode('utf-8')


@pytest.mark.asyncio
async def test_load_artifacts_converts_csv_octet_stream_to_text():
  """CSV files streamed as octet-stream are extracted using text fallback."""
  artifact_name = 'test.csv'
  csv_bytes = b'col1,col2\n1,2\n'
  artifact = types.Part(
      inline_data=types.Blob(
          data=csv_bytes, mime_type='application/octet-stream'
      )
  )

  tool_context = _StubToolContext({artifact_name: artifact})
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='load_artifacts',
                          response={'artifact_names': [artifact_name]},
                      )
                  )
              ],
          )
      ]
  )

  await load_artifacts_tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  artifact_part = llm_request.contents[-1].parts[1]
  assert artifact_part.inline_data is None
  assert artifact_part.text == csv_bytes.decode('utf-8')


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('xml_text', 'expected_text'),
    [
        ('Hello DOCX', 'Hello DOCX'),
        ('Research &amp; Development', 'Research & Development'),
        ('x &lt; 5 &amp;&amp; y &gt; 1', 'x < 5 && y > 1'),
        ('&quot;Hello&quot; &apos;world&apos;', '"Hello" \'world\''),
        ('&#20013;&#x6587; &#x1F600;', '中文 😀'),
        ('Literal &amp;lt; and &amp;#65;', 'Literal &lt; and &#65;'),
        ('&#x80;', '\x80'),
        ('&unknown; &#0; &#x110000;', '&unknown; &#0; &#x110000;'),
        ('&#xD800;', '&#xD800;'),
        ('&#9;&#10;&#13;&#xE000;&#xFFFD;', '\t\n\r\ue000\ufffd'),
        ('&#x1F; &#xDFFF; &#xFFFE;', '&#x1F; &#xDFFF; &#xFFFE;'),
        ('&#' + '9' * 5000 + ';', '&#' + '9' * 5000 + ';'),
        ('&#00000065;&#x00000041;', 'AA'),
        ('&#1114111;', '\U0010ffff'),
    ],
)
async def test_load_artifacts_converts_docx_to_text(xml_text, expected_text):
  """DOCX binary payloads are extracted to raw text."""
  artifact_name = 'document.docx'

  # Create a minimal valid docx in memory
  docx_bytes_io = io.BytesIO()
  with zipfile.ZipFile(docx_bytes_io, 'w') as zf:
    zf.writestr(
        'word/document.xml',
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<w:document'
        ' xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f'<w:body><w:p><w:t>{xml_text}</w:t></w:p></w:body></w:document>',
    )

  docx_bytes = docx_bytes_io.getvalue()

  artifact = types.Part(
      inline_data=types.Blob(
          data=docx_bytes, mime_type='application/octet-stream'
      )
  )

  tool_context = _StubToolContext({artifact_name: artifact})
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='load_artifacts',
                          response={'artifact_names': [artifact_name]},
                      )
                  )
              ],
          )
      ]
  )

  await load_artifacts_tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  artifact_part = llm_request.contents[-1].parts[1]
  assert artifact_part.inline_data is None
  assert artifact_part.text == expected_text


@pytest.mark.asyncio
async def test_load_artifacts_converts_docx_octet_stream_inline_file_to_text():
  """DOCX binary payloads named 'inline-file' with octet-stream are extracted."""
  artifact_name = 'inline-file'

  # Create a minimal valid docx in memory
  docx_bytes_io = io.BytesIO()
  with zipfile.ZipFile(docx_bytes_io, 'w') as zf:
    zf.writestr(
        'word/document.xml',
        b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<w:document'
        b' xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:t>Hello'
        b' Inline DOCX</w:t></w:p></w:body></w:document>',
    )

  docx_bytes = docx_bytes_io.getvalue()

  artifact = types.Part(
      inline_data=types.Blob(
          data=docx_bytes, mime_type='application/octet-stream'
      )
  )

  tool_context = _StubToolContext({artifact_name: artifact})
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='load_artifacts',
                          response={'artifact_names': [artifact_name]},
                      )
                  )
              ],
          )
      ]
  )

  await load_artifacts_tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  artifact_part = llm_request.contents[-1].parts[1]
  assert artifact_part.inline_data is None
  assert artifact_part.text == 'Hello Inline DOCX'


@pytest.mark.asyncio
async def test_load_artifacts_fallback_for_invalid_docx_octet_stream():
  """Invalid DOCX with octet-stream falls back to binary placeholder."""
  artifact_name = 'inline-file'
  invalid_docx_bytes = b'not a zip file'

  artifact = types.Part(
      inline_data=types.Blob(
          data=invalid_docx_bytes, mime_type='application/octet-stream'
      )
  )

  tool_context = _StubToolContext({artifact_name: artifact})
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='load_artifacts',
                          response={'artifact_names': [artifact_name]},
                      )
                  )
              ],
          )
      ]
  )

  await load_artifacts_tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  artifact_part = llm_request.contents[-1].parts[1]
  assert artifact_part.inline_data is None
  assert 'Binary artifact' in artifact_part.text
  assert 'Content cannot be displayed inline' in artifact_part.text


@pytest.mark.asyncio
async def test_load_artifacts_converts_docx_with_custom_namespace_prefix_to_text():
  """DOCX binary payloads with non-standard namespace prefix are extracted."""
  artifact_name = 'document.docx'

  # Create a minimal valid docx in memory with custom namespace prefix 'ns0'
  docx_bytes_io = io.BytesIO()
  with zipfile.ZipFile(docx_bytes_io, 'w') as zf:
    zf.writestr(
        'word/document.xml',
        b'<?xml version="1.0" encoding="UTF-8"'
        b' standalone="yes"?>\n<ns0:document'
        b' xmlns:ns0="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><ns0:body><ns0:p><ns0:t>Hello'
        b' Custom Prefix</ns0:t></ns0:p></ns0:body></ns0:document>',
    )

  docx_bytes = docx_bytes_io.getvalue()

  artifact = types.Part(
      inline_data=types.Blob(
          data=docx_bytes, mime_type='application/octet-stream'
      )
  )

  tool_context = _StubToolContext({artifact_name: artifact})
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='load_artifacts',
                          response={'artifact_names': [artifact_name]},
                      )
                  )
              ],
          )
      ]
  )

  await load_artifacts_tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  artifact_part = llm_request.contents[-1].parts[1]
  assert artifact_part.inline_data is None
  assert artifact_part.text == 'Hello Custom Prefix'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('prefix', 'body_xml', 'expected_text'),
    [
        pytest.param(
            'w',
            (
                '<w:p>'
                '<w:pPr><w:jc w:val="left"/></w:pPr>'
                '<w:r><w:t xml:space="preserve">The quick </w:t></w:r>'
                '<w:proofErr w:type="spellStart"/>'
                '<w:r><w:t>brwn</w:t></w:r>'
                '<w:proofErr w:type="spellEnd"/>'
                '<w:r><w:t xml:space="preserve"> fox </w:t></w:r>'
                '<w:proofErr w:type="gramStart"/>'
                '<w:r><w:t>jumps</w:t></w:r>'
                '<w:proofErr w:type="gramEnd"/>'
                '<w:r><w:t>.</w:t></w:r>'
                '</w:p>'
                '<w:p/>'
                '<w:p w:rsidR="00A1"><w:r><w:t>Second'
                ' paragraph.</w:t></w:r></w:p>'
                '<w:p><w:r><w:t>Third paragraph.</w:t></w:r></w:p>'
            ),
            'The quick brwn fox jumps.\nSecond paragraph.\nThird paragraph.',
            id='proofing_marks_and_attributed_paragraph',
        ),
        pytest.param(
            'w',
            (
                '<w:p><w:r><w:t>Intro.</w:t></w:r></w:p>'
                '<w:p\n  w:rsidR="0002">'
                '<w:permStart w:id="1"/>'
                '<w:r><w:t xml:space="preserve">Protected </w:t></w:r>'
                '<w:permEnd w:id="1"/>'
                '<w:r><w:t>text</w:t></w:r>'
                '</w:p>'
                '<w:sectPr><w:pgSz w:w="12240"/></w:sectPr>'
            ),
            'Intro.\nProtected text',
            id='other_p_prefixed_tags_and_multiline_open',
        ),
        pytest.param(
            'ns0',
            (
                '<ns0:p>'
                '<ns0:pPr><ns0:pStyle ns0:val="Heading1"/></ns0:pPr>'
                '<ns0:r><ns0:t xml:space="preserve">Hello </ns0:t></ns0:r>'
                '<ns0:proofErr ns0:type="spellStart"/>'
                '<ns0:r><ns0:t>wrld</ns0:t></ns0:r>'
                '<ns0:proofErr ns0:type="spellEnd"/>'
                '</ns0:p>'
                '<ns0:p ns0:rsidR="00B2"><ns0:r><ns0:t>Next'
                ' line.</ns0:t></ns0:r></ns0:p>'
            ),
            'Hello wrld\nNext line.',
            id='custom_namespace_prefix_with_proofing_marks',
        ),
    ],
)
async def test_load_artifacts_keeps_docx_paragraph_whole_at_p_prefixed_tags(
    prefix: str, body_xml: str, expected_text: str
):
  """Tags sharing the paragraph tag prefix do not split a DOCX paragraph."""
  artifact_name = 'document.docx'
  ns = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
  xml_doc = (
      '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
      f'<{prefix}:document xmlns:{prefix}="{ns}">'
      f'<{prefix}:body>{body_xml}</{prefix}:body>'
      f'</{prefix}:document>'
  )

  docx_bytes_io = io.BytesIO()
  with zipfile.ZipFile(docx_bytes_io, 'w') as zf:
    zf.writestr('word/document.xml', xml_doc)

  artifact = types.Part(
      inline_data=types.Blob(
          data=docx_bytes_io.getvalue(),
          mime_type=(
              'application/vnd.openxmlformats-officedocument'
              '.wordprocessingml.document'
          ),
      )
  )

  tool_context = _StubToolContext({artifact_name: artifact})
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='load_artifacts',
                          response={'artifact_names': [artifact_name]},
                      )
                  )
              ],
          )
      ]
  )

  await load_artifacts_tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  artifact_part = llm_request.contents[-1].parts[1]
  assert artifact_part.inline_data is None
  assert artifact_part.text == expected_text


@pytest.mark.asyncio
async def test_load_artifacts_docx_ignores_many_unclosed_tags_in_linear_time():
  """Many unclosed <w:p / <w:t sequences do not cause quadratic backtracking."""
  artifact_name = 'malformed.docx'
  xml_doc = (
      '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
      '<w:document'
      ' xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
      '<w:body>'
      '<w:p><w:r><w:t>Still extracted</w:t></w:r></w:p>'
      + '<w:t ' * 50_000
      + '<w:p ' * 50_000
  )

  docx_bytes_io = io.BytesIO()
  with zipfile.ZipFile(docx_bytes_io, 'w') as zf:
    zf.writestr('word/document.xml', xml_doc)

  artifact = types.Part(
      inline_data=types.Blob(
          data=docx_bytes_io.getvalue(),
          mime_type=(
              'application/vnd.openxmlformats-officedocument'
              '.wordprocessingml.document'
          ),
      )
  )
  tool_context = _StubToolContext({artifact_name: artifact})
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='load_artifacts',
                          response={'artifact_names': [artifact_name]},
                      )
                  )
              ],
          )
      ]
  )

  start = time.monotonic()
  await load_artifacts_tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )
  elapsed = time.monotonic() - start

  artifact_part = llm_request.contents[-1].parts[1]
  assert artifact_part.inline_data is None
  assert artifact_part.text == 'Still extracted'
  # Takes <10 ms with [^<>]* vs. >9 s with lookahead [^>]* or plain [^>]*.
  assert elapsed < 2.0


async def _load_docx_document_xml(document_xml: str) -> str:
  """Runs a docx with the given word/document.xml through the tool."""
  artifact_name = 'document.docx'
  docx_bytes_io = io.BytesIO()
  with zipfile.ZipFile(docx_bytes_io, 'w') as zf:
    zf.writestr('word/document.xml', document_xml)

  artifact = types.Part(
      inline_data=types.Blob(
          data=docx_bytes_io.getvalue(),
          mime_type=(
              'application/vnd.openxmlformats-officedocument'
              '.wordprocessingml.document'
          ),
      )
  )
  tool_context = _StubToolContext({artifact_name: artifact})
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='load_artifacts',
                          response={'artifact_names': [artifact_name]},
                      )
                  )
              ],
          )
      ]
  )

  await load_artifacts_tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )
  return llm_request.contents[-1].parts[1].text


@pytest.mark.asyncio
async def test_load_artifacts_keeps_docx_tabs_line_breaks_and_hyphens():
  """Run elements for tabs, line breaks and hyphens become their characters."""
  # The first paragraph defines tab stops, which use <w:tab> too but are not
  # text. Page and column breaks add nothing, as in python-docx.
  text = await _load_docx_document_xml(
      '<w:document'
      ' xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
      '<w:body><w:p><w:pPr><w:tabs><w:tab w:val="left" w:pos="2880"/>'
      '<w:tab w:val="right" w:pos="8640"/></w:tabs></w:pPr><w:r>'
      '<w:t>Name:</w:t><w:tab/><w:t>Ada</w:t></w:r></w:p><w:p><w:r>'
      '<w:t>123 Main Street</w:t><w:br/><w:t>Springfield</w:t><w:cr/>'
      '<w:t>USA</w:t></w:r></w:p><w:p><w:r><w:t>Send an e</w:t>'
      '<w:noBreakHyphen/><w:t>mail.</w:t><w:br w:type="page"/></w:r></w:p>'
      '</w:body></w:document>'
  )

  assert text == (
      'Name:\tAda\n123 Main Street\nSpringfield\nUSA\nSend an e-mail.'
  )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('run_element', 'expected_text'),
    [
        ('<w:tab/>', 'A\tB'),
        ('<w:ptab w:relativeTo="margin" w:alignment="right"/>', 'A\tB'),
        ('<w:br/>', 'A\nB'),
        ('<w:br w:type="textWrapping"/>', 'A\nB'),
        ('<w:cr/>', 'A\nB'),
        ('<w:noBreakHyphen/>', 'A-B'),
        ('<w:br w:type="page"/>', 'AB'),
        ('<w:br w:type = "column"/>', 'AB'),
        (
            (
                '<w:br xmlns:x="urn:x" x:note=" w:type=\'page\'"'
                ' w:type="textWrapping"/>'
            ),
            'A\nB',
        ),
    ],
)
async def test_load_artifacts_maps_docx_run_elements(
    run_element, expected_text
):
  """Each run element maps to the same text as in python-docx's Run.text."""
  text = await _load_docx_document_xml(
      '<w:document'
      ' xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
      f'<w:body><w:p><w:r><w:t>A</w:t>{run_element}<w:t>B</w:t></w:r></w:p>'
      '</w:body></w:document>'
  )

  assert text == expected_text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('run_element', 'expected_text'),
    [
        ('<w:tab/>', 'A\n\t\nB'),
        ('<w:br/>', 'A\n\n\nB'),
        ('<w:noBreakHyphen/>', 'A\n-\nB'),
        ('<w:br w:type="page"/>', 'A\nB'),
    ],
    ids=['tab', 'line-break', 'non-breaking-hyphen', 'page-break'],
)
async def test_load_artifacts_maps_docx_run_only_paragraphs(
    run_element: str, expected_text: str
) -> None:
  """A run that produces text is kept even without a text element."""
  text = await _load_docx_document_xml(
      '<w:document'
      ' xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
      '<w:body><w:p><w:r><w:t>A</w:t></w:r></w:p>'
      f'<w:p><w:r>{run_element}</w:r></w:p>'
      '<w:p><w:r><w:t>B</w:t></w:r></w:p></w:body></w:document>'
  )

  assert text == expected_text


@pytest.mark.asyncio
async def test_load_artifacts_skips_breaks_in_docx_tracked_deletions():
  """Tabs and breaks in deleted or moved runs are skipped, like their text."""
  # The self-closing <w:del/> marks a deleted paragraph mark and must not be
  # read as the start of a deletion, even with '>' in an attribute value.
  text = await _load_docx_document_xml(
      '<w:document'
      ' xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
      '<w:body><w:p><w:pPr><w:rPr><w:del w:id="1" w:author="A>B"'
      ' w:date="2026-01-01T00:00:00Z"/></w:rPr></w:pPr><w:r><w:t>Keep'
      ' this</w:t></w:r><w:del w:id="2" w:author="A"'
      ' w:date="2026-01-01T00:00:00Z"><w:r><w:tab/><w:br/>'
      '<w:delText>removed</w:delText></w:r></w:del><w:r><w:t'
      ' xml:space="preserve">, this</w:t></w:r><w:moveFrom w:id="3"'
      ' w:author="A" w:date="2026-01-01T00:00:00Z"><w:r><w:tab/>'
      '<w:delText>moved</w:delText></w:r></w:moveFrom><w:r><w:t'
      ' xml:space="preserve"> and this.</w:t></w:r></w:p></w:body>'
      '</w:document>'
  )

  assert text == 'Keep this, this and this.'


@pytest.mark.asyncio
async def test_load_artifacts_decodes_xml_entities_with_docx_run_elements():
  """XML references decode once alongside tabs/breaks; escaped tags stay text."""
  text = await _load_docx_document_xml(
      '<w:document'
      ' xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
      '<w:body><w:p><w:r><w:t>Research &amp; Development</w:t><w:tab/>'
      '<w:t>A&#9;B</w:t><w:br/><w:t>Literal &lt;w:tab/&gt; and'
      ' &lt;w:br/&gt;</w:t></w:r></w:p></w:body></w:document>'
  )

  assert text == 'Research & Development\tA\tB\nLiteral <w:tab/> and <w:br/>'


@pytest.mark.asyncio
async def test_load_artifacts_maps_docx_run_elements_with_custom_prefix():
  """Custom WordprocessingML namespace prefixes work for run elements too."""
  text = await _load_docx_document_xml(
      '<ns0:document'
      ' xmlns:ns0="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
      '<ns0:body><ns0:p><ns0:pPr><ns0:tabs><ns0:tab ns0:val="left"'
      ' ns0:pos="2880"/></ns0:tabs></ns0:pPr><ns0:r><ns0:t>Name:</ns0:t>'
      '<ns0:tab/><ns0:t>Ada</ns0:t><ns0:br/><ns0:t>Line 2</ns0:t>'
      '<ns0:br ns0:type="page"/><ns0:t>End</ns0:t></ns0:r><ns0:del'
      ' ns0:id="1"><ns0:r><ns0:tab/><ns0:delText>gone</ns0:delText></ns0:r>'
      '</ns0:del></ns0:p></ns0:body></ns0:document>'
  )

  assert text == 'Name:\tAda\nLine 2End'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('mime_type', 'expected_mime_type'),
    [
        ('application/pdf', 'application/pdf'),
        ('APPLICATION/PDF', 'application/pdf'),
        ('Image/PNG; charset=UTF-8', 'image/png; charset=UTF-8'),
    ],
)
async def test_load_artifacts_keeps_supported_mime_types(
    mime_type: str, expected_mime_type: str
) -> None:
  """Supported inline MIME types are kept with a normalized MIME type."""
  artifact_name = 'test.pdf'
  artifact = types.Part(
      inline_data=types.Blob(data=b'%PDF-1.4', mime_type=mime_type)
  )

  tool_context = _StubToolContext({artifact_name: artifact})
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='load_artifacts',
                          response={'artifact_names': [artifact_name]},
                      )
                  )
              ],
          )
      ]
  )

  await load_artifacts_tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  artifact_part = llm_request.contents[-1].parts[1]
  assert artifact_part.inline_data is not None
  assert artifact_part.inline_data.mime_type == expected_mime_type
  assert artifact.inline_data is not None
  assert artifact.inline_data.mime_type == mime_type


@pytest.mark.asyncio
async def test_load_artifacts_finds_its_response_after_another_tool_appended():
  """The response content is still found once another tool appended to it."""
  artifact_name = 'test.pdf'
  artifact = types.Part(
      inline_data=types.Blob(data=b'%PDF-1.4', mime_type='application/pdf')
  )

  tool_context = _StubToolContext({artifact_name: artifact})
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='load_artifacts',
                          response={'artifact_names': [artifact_name]},
                      )
                  ),
              ],
          ),
      ]
  )
  append_tool_content(
      llm_request,
      types.Content(
          role='user',
          parts=[
              types.Part.from_text(text='Resource res1 is:'),
              types.Part.from_text(text='hello content'),
          ],
      ),
  )

  await load_artifacts_tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  assert llm_request.contents[-1].parts[0].text == (
      f'Artifact {artifact_name} is:'
  )
  assert llm_request.contents[-1].parts[1].inline_data is not None
  assert is_tool_appended_content(llm_request, llm_request.contents[-1])
  assert not is_transient_user_content(llm_request, llm_request.contents[-1])


@pytest.mark.asyncio
async def test_load_artifacts_finds_its_response_after_transient_context():
  """A loader still finds its response behind ADK-inserted transient content."""
  artifact_name = 'test.pdf'
  artifact = types.Part(
      inline_data=types.Blob(data=b'%PDF-1.4', mime_type='application/pdf')
  )

  tool_context = _StubToolContext({artifact_name: artifact})
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='load_artifacts',
                          response={'artifact_names': [artifact_name]},
                      )
                  ),
              ],
          ),
      ]
  )
  llm_request._insert_transient_user_content([
      types.Content(
          role='user',
          parts=[
              types.Part.from_text(
                  text='<PAST_CONVERSATIONS>prior turn</PAST_CONVERSATIONS>'
              )
          ],
      )
  ])

  await load_artifacts_tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  assert llm_request.contents[-1].parts[0].text == (
      f'Artifact {artifact_name} is:'
  )
  assert llm_request.contents[-1].parts[1].inline_data is not None
  assert is_tool_appended_content(llm_request, llm_request.contents[-1])


@pytest.mark.asyncio
async def test_load_artifacts_matches_custom_tool_name():
  """A prefixed or renamed LoadArtifactsTool matches its own responses."""
  artifact_name = 'test.pdf'
  artifact = types.Part(
      inline_data=types.Blob(data=b'%PDF-1.4', mime_type='application/pdf')
  )

  tool = LoadArtifactsTool()
  tool.name = 'custom_load_artifacts'
  tool_context = _StubToolContext({artifact_name: artifact})
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='custom_load_artifacts',
                          response={'artifact_names': [artifact_name]},
                      )
                  ),
              ],
          ),
      ]
  )

  await tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  assert llm_request.contents[-1].parts[0].text == (
      f'Artifact {artifact_name} is:'
  )
  assert llm_request.contents[-1].parts[1].inline_data is not None


@pytest.mark.asyncio
async def test_load_artifacts_skips_earlier_response_behind_user_message():
  """A following user message stops re-attaching even without a model reply."""
  artifact_name = 'test.pdf'
  artifact = types.Part(
      inline_data=types.Blob(data=b'%PDF-1.4', mime_type='application/pdf')
  )

  tool_context = _StubToolContext({artifact_name: artifact})
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role='user', parts=[types.Part.from_text(text='read test.pdf')]
          ),
          types.Content(
              role='model',
              parts=[
                  types.Part(
                      function_call=types.FunctionCall(
                          name='load_artifacts',
                          args={'artifact_names': [artifact_name]},
                      )
                  )
              ],
          ),
          types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='load_artifacts',
                          response={'artifact_names': [artifact_name]},
                      )
                  ),
              ],
          ),
          types.Content(
              role='user',
              parts=[types.Part.from_text(text='unrelated question')],
          ),
      ]
  )

  await load_artifacts_tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  assert len(llm_request.contents) == 4


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'mime_type',
    [
        'image/svg+xml',
        'image/svg',
        'application/svg+xml',
        'image/xml',
        'Image/SVG+XML; charset=UTF-8',
        'APPLICATION/SVG+XML',
    ],
)
async def test_load_artifacts_converts_svg_to_text(mime_type):
  """SVG/XML image variants are rejected by Gemini with 400 INVALID_ARGUMENT,
  so they must fall through to the text-conversion path instead of being
  forwarded as inline image data.
  """
  artifact_name = 'logo.svg'
  svg_bytes = (
      b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10">'
      b'<circle cx="5" cy="5" r="4"/></svg>'
  )
  artifact = types.Part(
      inline_data=types.Blob(data=svg_bytes, mime_type=mime_type)
  )

  tool_context = _StubToolContext({artifact_name: artifact})
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='load_artifacts',
                          response={'artifact_names': [artifact_name]},
                      )
                  )
              ],
          )
      ]
  )

  await load_artifacts_tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  artifact_part = llm_request.contents[-1].parts[1]
  # The SVG must NOT be forwarded as inline image data — Gemini would 400.
  assert artifact_part.inline_data is None
  # And the original SVG markup is delivered as a text part instead.
  assert artifact_part.text == svg_bytes.decode('utf-8')


def test_maybe_base64_to_bytes_decodes_standard_base64():
  """Standard base64 encoded strings are decoded correctly."""
  original = b'hello world'
  encoded = base64.b64encode(original).decode('ascii')
  assert _maybe_base64_to_bytes(encoded) == original


def test_maybe_base64_to_bytes_decodes_urlsafe_base64():
  """URL-safe base64 encoded strings are decoded correctly."""
  original = b'\xfb\xff\xfe'  # bytes that produce +/ in std but -_ in urlsafe
  encoded = base64.urlsafe_b64encode(original).decode('ascii')
  assert _maybe_base64_to_bytes(encoded) == original


@pytest.mark.parametrize('data', ['x', 'good days', 'hello world!'])
def test_maybe_base64_to_bytes_returns_none_for_invalid(data):
  """Invalid base64 strings return None."""
  assert _maybe_base64_to_bytes(data) is None


def test_get_declaration_with_json_schema_feature_enabled():
  """Test that _get_declaration uses parameters_json_schema when feature is enabled."""
  with temporary_feature_override(FeatureName.JSON_SCHEMA_FOR_FUNC_DECL, True):
    declaration = load_artifacts_tool._get_declaration()

  assert declaration.name == 'load_artifacts'
  assert declaration.parameters is None
  assert declaration.parameters_json_schema == {
      'type': 'object',
      'properties': {
          'artifact_names': {
              'type': 'array',
              'items': {'type': 'string'},
          },
      },
  }


@pytest.mark.asyncio
async def test_load_artifacts_rejects_non_string_artifact_names():
  result = await load_artifacts_tool.run_async(
      args={'artifact_names': ['valid.txt', 123]},
      tool_context=_StubToolContext({}),
  )

  assert result['error_code'] == 'INVALID_ARGUMENTS'


@pytest.mark.asyncio
async def test_load_artifacts_registers_dynamic_instructions():
  """load_artifacts registers instructions in llm_request._dynamic_instructions."""
  tool_context = _StubToolContext(
      {'doc.txt': types.Part.from_text(text='hello')},
  )
  llm_request = LlmRequest()
  await load_artifacts_tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  assert len(llm_request._dynamic_instructions) == 1
  assert 'You have a list of artifacts' in llm_request._dynamic_instructions[0]
  assert llm_request.config.system_instruction is None
  assert len(llm_request.contents) == 0


@pytest.mark.asyncio
async def test_load_artifacts_hides_filtered_names_and_contents():
  """Filtered artifacts are omitted from both instructions and LLM contents."""
  visible_name = 'visible.txt'
  hidden_name = 'internal.txt'

  def filter_artifact_names(artifact_names: list[str]) -> list[str]:
    return [name for name in artifact_names if name == visible_name]

  tool = LoadArtifactsTool(process_artifact_names=filter_artifact_names)
  tool_context = _StubToolContext({
      visible_name: types.Part.from_text(text='visible content'),
      hidden_name: types.Part.from_text(text='hidden content'),
  })
  tool_response = await tool.run_async(
      args={'artifact_names': [visible_name, hidden_name]},
      tool_context=cast(ToolContext, tool_context),
  )
  assert tool_response['artifact_names'] == [visible_name]
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='load_artifacts',
                          response=tool_response,
                      )
                  )
              ],
          )
      ]
  )

  await tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  instruction = llm_request._dynamic_instructions[0]
  assert visible_name in instruction
  assert hidden_name not in instruction
  assert len(llm_request.contents) == 2
  assert llm_request.contents[-1].parts[0].text == (
      f'Artifact {visible_name} is:'
  )
  assert llm_request.contents[-1].parts[1].text == 'visible content'


@pytest.mark.asyncio
async def test_load_artifacts_accepts_async_process_artifact_names():
  """Async artifact-name callbacks filter names before LLM context assembly."""
  artifact_names_seen = []

  async def filter_artifact_names(artifact_names: list[str]) -> list[str]:
    artifact_names_seen.extend(artifact_names)
    return ['visible.txt']

  tool = LoadArtifactsTool(process_artifact_names=filter_artifact_names)
  tool_context = _StubToolContext({
      'visible.txt': types.Part.from_text(text='visible content'),
      'internal.txt': types.Part.from_text(text='hidden content'),
  })
  llm_request = LlmRequest()

  await tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  assert artifact_names_seen == ['visible.txt', 'internal.txt']
  assert 'visible.txt' in llm_request._dynamic_instructions[0]
  assert 'internal.txt' not in llm_request._dynamic_instructions[0]


@pytest.mark.asyncio
async def test_load_artifacts_process_artifact_names_exception_logged(caplog):
  """When callback raises, error is logged and empty name list is returned."""

  def failing_filter(artifact_names: list[str]) -> list[str]:
    raise ValueError('Filtering failed!')

  tool = LoadArtifactsTool(process_artifact_names=failing_filter)
  tool_context = _StubToolContext({
      'test.txt': types.Part.from_text(text='content'),
  })
  with caplog.at_level(logging.ERROR):
    response = await tool.run_async(
        args={'artifact_names': ['test.txt']},
        tool_context=cast(ToolContext, tool_context),
    )
  assert response['artifact_names'] == []
  assert 'Failed to process artifact names, skipping.' in caplog.text

  llm_request = LlmRequest()
  await tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )
  assert not llm_request._dynamic_instructions
  assert not llm_request.contents


@pytest.mark.asyncio
async def test_load_artifacts_process_artifact_names_rejects_set(caplog):
  """When callback returns a set, error is logged and empty list is returned."""

  def set_filter(artifact_names: list[str]) -> Any:
    return set(artifact_names)

  tool = LoadArtifactsTool(process_artifact_names=set_filter)
  tool_context = _StubToolContext({
      'test.txt': types.Part.from_text(text='content'),
  })
  with caplog.at_level(logging.ERROR):
    response = await tool.run_async(
        args={'artifact_names': ['test.txt']},
        tool_context=cast(ToolContext, tool_context),
    )
  assert response['artifact_names'] == []
  assert 'Failed to process artifact names, skipping.' in caplog.text

  llm_request = LlmRequest()
  await tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )
  assert not llm_request._dynamic_instructions
  assert not llm_request.contents


def test_load_artifacts_tool_keyword_only():
  """process_artifact must be passed as keyword argument."""
  with pytest.raises(TypeError):
    LoadArtifactsTool(lambda art, name: art)  # type: ignore[call-arg]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'tool',
    [
        LoadArtifactsTool(),
        LoadArtifactsTool(process_artifact=None),
        load_artifacts_tool,
    ],
    ids=['default_constructor', 'explicit_none', 'singleton_instance'],
)
async def test_load_artifacts_tool_default_process_artifact(
    tool: LoadArtifactsTool,
):
  """Default LoadArtifactsTool instances use safe conversion for unsupported artifacts."""
  artifact_name = 'data.csv'
  csv_bytes = b'col1,col2\n1,2\n'
  artifact = types.Part(
      inline_data=types.Blob(data=csv_bytes, mime_type='application/csv')
  )
  tool_context = _StubToolContext({artifact_name: artifact})
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='load_artifacts',
                          response={'artifact_names': [artifact_name]},
                      )
                  )
              ],
          )
      ]
  )
  await tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )
  assert len(llm_request.contents) == 2
  assert (
      llm_request.contents[-1].parts[0].text == f'Artifact {artifact_name} is:'
  )
  assert llm_request.contents[-1].parts[1].text == csv_bytes.decode('utf-8')
  assert llm_request.contents[-1].parts[1].inline_data is None


@pytest.mark.asyncio
async def test_load_artifacts_with_custom_process_artifact():
  """Custom process_artifact transforms artifact parts before adding to LLM request."""
  called_args = []

  def custom_filter(artifact: types.Part, artifact_name: str) -> types.Part:
    called_args.append((artifact, artifact_name))
    return types.Part.from_text(
        text=f'Custom transformed content for {artifact_name}'
    )

  tool = LoadArtifactsTool(process_artifact=custom_filter)
  artifact_name = 'data.csv'
  artifact = types.Part(
      inline_data=types.Blob(
          data=b'col1,col2\n1,2\n', mime_type='application/csv'
      )
  )
  tool_context = _StubToolContext({artifact_name: artifact})
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='load_artifacts',
                          response={'artifact_names': [artifact_name]},
                      )
                  )
              ],
          )
      ]
  )

  await tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  assert len(called_args) == 1
  assert called_args[0][0] is artifact
  assert called_args[0][1] == artifact_name

  assert len(llm_request.contents) == 2
  assert (
      llm_request.contents[-1].parts[0].text == f'Artifact {artifact_name} is:'
  )
  assert (
      llm_request.contents[-1].parts[1].text
      == f'Custom transformed content for {artifact_name}'
  )


@pytest.mark.asyncio
async def test_load_artifacts_with_async_custom_process_artifact():
  """Async custom process_artifact transforms artifact parts."""
  called_args = []

  async def async_filter(
      artifact: types.Part, artifact_name: str
  ) -> types.Part:
    called_args.append((artifact, artifact_name))
    return types.Part.from_text(
        text=f'Async transformed content for {artifact_name}'
    )

  tool = LoadArtifactsTool(process_artifact=async_filter)
  artifact_name = 'data.csv'
  artifact = types.Part(
      inline_data=types.Blob(
          data=b'col1,col2\n1,2\n', mime_type='application/csv'
      )
  )
  tool_context = _StubToolContext({artifact_name: artifact})
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='load_artifacts',
                          response={'artifact_names': [artifact_name]},
                      )
                  )
              ],
          )
      ]
  )

  await tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  assert len(called_args) == 1
  assert called_args[0][0] is artifact
  assert called_args[0][1] == artifact_name

  assert len(llm_request.contents) == 2
  assert (
      llm_request.contents[-1].parts[0].text == f'Artifact {artifact_name} is:'
  )
  assert (
      llm_request.contents[-1].parts[1].text
      == f'Async transformed content for {artifact_name}'
  )


@pytest.mark.asyncio
async def test_load_artifacts_custom_process_artifact_exception_skipped():
  """When process_artifact raises an exception, it is logged and the artifact is skipped."""

  def failing_filter(artifact: types.Part, artifact_name: str) -> types.Part:
    if artifact_name == 'error.txt':
      raise ValueError('Transformation failed!')
    return artifact

  tool = LoadArtifactsTool(process_artifact=failing_filter)
  art1 = types.Part.from_text(text='error content')
  art2 = types.Part.from_text(text='good content')
  tool_context = _StubToolContext({
      'error.txt': art1,
      'good.txt': art2,
  })
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='load_artifacts',
                          response={
                              'artifact_names': ['error.txt', 'good.txt']
                          },
                      )
                  )
              ],
          )
      ]
  )

  await tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  assert len(llm_request.contents) == 2
  assert llm_request.contents[1].parts[0].text == 'Artifact good.txt is:'
  assert llm_request.contents[1].parts[1] is art2


@pytest.mark.asyncio
async def test_load_artifacts_custom_filter_multiple_artifacts():
  """Custom filter processes multiple requested artifacts independently."""

  def custom_filter(artifact: types.Part, artifact_name: str) -> types.Part:
    if artifact_name.endswith('.txt'):
      return types.Part.from_text(text=f'PROCESSED_TXT: {artifact.text}')
    return types.Part.from_text(text=f'PROCESSED_OTHER: {artifact_name}')

  tool = LoadArtifactsTool(process_artifact=custom_filter)
  art1 = types.Part.from_text(text='hello world')
  art2 = types.Part(
      inline_data=types.Blob(data=b'%PDF-1.4', mime_type='application/pdf')
  )
  tool_context = _StubToolContext({
      'notes.txt': art1,
      'doc.pdf': art2,
  })
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='load_artifacts',
                          response={'artifact_names': ['notes.txt', 'doc.pdf']},
                      )
                  )
              ],
          )
      ]
  )

  await tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  assert len(llm_request.contents) == 3
  assert llm_request.contents[1].parts[0].text == 'Artifact notes.txt is:'
  assert llm_request.contents[1].parts[1].text == 'PROCESSED_TXT: hello world'
  assert llm_request.contents[2].parts[0].text == 'Artifact doc.pdf is:'
  assert llm_request.contents[2].parts[1].text == 'PROCESSED_OTHER: doc.pdf'


@pytest.mark.asyncio
async def test_load_artifacts_custom_filter_passthrough_selected_artifacts():
  """Custom filter can pass through selected artifacts unchanged."""

  def custom_filter(artifact: types.Part, artifact_name: str) -> types.Part:
    if artifact_name == 'custom.txt':
      return types.Part.from_text(text='rewritten')
    return artifact

  tool = LoadArtifactsTool(process_artifact=custom_filter)
  art1 = types.Part.from_text(text='original')
  art2 = types.Part.from_text(text='untouched')
  tool_context = _StubToolContext({
      'custom.txt': art1,
      'other.txt': art2,
  })
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='load_artifacts',
                          response={
                              'artifact_names': ['custom.txt', 'other.txt']
                          },
                      )
                  )
              ],
          )
      ]
  )

  await tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  assert len(llm_request.contents) == 3
  assert llm_request.contents[1].parts[1].text == 'rewritten'
  assert llm_request.contents[2].parts[1] is art2


@pytest.mark.asyncio
async def test_load_artifacts_custom_filter_returns_none_skips_artifact():
  """When custom filter returns None, the artifact is skipped and omitted from contents."""

  def custom_filter(
      artifact: types.Part, artifact_name: str
  ) -> types.Part | None:
    if artifact_name == 'skip.txt':
      return None
    return artifact

  tool = LoadArtifactsTool(process_artifact=custom_filter)
  art1 = types.Part.from_text(text='skip me')
  art2 = types.Part.from_text(text='keep me')
  tool_context = _StubToolContext({
      'skip.txt': art1,
      'keep.txt': art2,
  })
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='load_artifacts',
                          response={'artifact_names': ['skip.txt', 'keep.txt']},
                      )
                  )
              ],
          )
      ]
  )

  await tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  # Only keep.txt should be appended; skip.txt should be omitted.
  assert len(llm_request.contents) == 2
  assert llm_request.contents[1].parts[0].text == 'Artifact keep.txt is:'
  assert llm_request.contents[1].parts[1] is art2


@pytest.mark.asyncio
async def test_load_artifacts_callback_gets_resolver_prefixed_name():
  """Custom callback receives the prefixed name the resolver matched.

  The artifact is listed as user:doc.txt, so the resolver maps the model's
  bare request onto it and the first load succeeds; the user: retry below is
  covered by test_load_artifacts_callback_gets_retried_user_prefixed_name.
  """
  called_args = []

  def custom_filter(artifact: types.Part, artifact_name: str) -> types.Part:
    called_args.append((artifact, artifact_name))
    return types.Part.from_text(text=f'Transformed {artifact_name}')

  tool = LoadArtifactsTool(process_artifact=custom_filter)
  artifact = types.Part.from_text(text='user-scoped data')
  tool_context = _StubToolContext({'user:doc.txt': artifact})
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='load_artifacts',
                          response={'artifact_names': ['doc.txt']},
                      )
                  )
              ],
          )
      ]
  )

  await tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  assert len(called_args) == 1
  assert called_args[0][0] is artifact
  assert called_args[0][1] == 'user:doc.txt'

  assert len(llm_request.contents) == 2
  # The prompt text keeps the name the model used, the callback does not.
  assert llm_request.contents[1].parts[0].text == 'Artifact doc.txt is:'
  assert llm_request.contents[1].parts[1].text == 'Transformed user:doc.txt'


@pytest.mark.asyncio
async def test_load_artifacts_custom_callback_returns_non_part_raises():
  """When custom callback returns a non-Part object, an error is raised when building Content."""

  def invalid_filter(artifact: types.Part, artifact_name: str) -> Any:
    del artifact, artifact_name
    return 12345

  tool = LoadArtifactsTool(process_artifact=invalid_filter)  # type: ignore[arg-type]
  artifact = types.Part.from_text(text='content')
  tool_context = _StubToolContext({'data.txt': artifact})
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='load_artifacts',
                          response={'artifact_names': ['data.txt']},
                      )
                  )
              ],
          )
      ]
  )

  with pytest.raises((ValueError, TypeError)):
    await tool.process_llm_request(
        tool_context=tool_context, llm_request=llm_request
    )


@pytest.mark.asyncio
async def test_load_artifacts_parses_spreadsheet():
  """Spreadsheet artifacts are parsed into markdown."""
  artifact_name = 'test.xlsx'
  df = pd.DataFrame({'col1': [1, 2], 'col2': ['a', 'b']})
  output = io.BytesIO()
  # Use openpyxl as engine since it is in deps
  with pd.ExcelWriter(output, engine='openpyxl') as writer:
    df.to_excel(writer, sheet_name='Sheet1', index=False)
  xlsx_bytes = output.getvalue()

  artifact = types.Part(
      inline_data=types.Blob(
          data=xlsx_bytes,
          mime_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
      )
  )

  tool_context = _StubToolContext({artifact_name: artifact})
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='load_artifacts',
                          response={'artifact_names': [artifact_name]},
                      )
                  )
              ],
          )
      ]
  )

  custom_tool = LoadArtifactsTool(enable_spreadsheet_parsing=True)
  await custom_tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  _, artifact_part = llm_request.contents[-1].parts
  assert artifact_part.inline_data is None

  # Check for Markdown table content
  # We expect something like:
  # ### Sheet: Sheet1
  #
  # | col1 | col2 |
  # | :--- | :--- |
  # | 1    | a    |
  # | 2    | b    |

  markdown_output = artifact_part.text

  assert 'Sheet1' in markdown_output
  assert '| col1' in markdown_output
  assert '| col2' in markdown_output
  assert '| 1' in markdown_output
  assert '| a' in markdown_output
  assert '| 2' in markdown_output
  assert '| b' in markdown_output


@pytest.mark.asyncio
@mock.patch('pandas.ExcelFile')
async def test_load_artifacts_parses_xls_spreadsheet(mock_excel_file_cls):
  """Spreadsheet artifacts (.xls) are parsed into markdown."""
  artifact_name = 'test.xls'
  xls_bytes = b'dummy_xls_content'

  # Mock ExcelFile context manager
  mock_xl = mock.MagicMock()
  mock_xl.__enter__.return_value = mock_xl
  mock_xl.sheet_names = ['Sheet1']
  mock_xl.parse.return_value = pd.DataFrame(
      {'col1': [1, 2], 'col2': ['a', 'b']}
  )
  mock_excel_file_cls.return_value = mock_xl

  artifact = types.Part(
      inline_data=types.Blob(
          data=xls_bytes,
          mime_type='application/vnd.ms-excel',
      )
  )

  tool_context = _StubToolContext({artifact_name: artifact})
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='load_artifacts',
                          response={'artifact_names': [artifact_name]},
                      )
                  )
              ],
          )
      ]
  )

  custom_tool = LoadArtifactsTool(enable_spreadsheet_parsing=True)
  await custom_tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  _, artifact_part = llm_request.contents[-1].parts
  assert artifact_part.inline_data is None

  markdown_output = artifact_part.text

  assert 'Sheet1' in markdown_output
  assert '| col1' in markdown_output
  assert '| col2' in markdown_output
  assert '| 1' in markdown_output
  assert '| a' in markdown_output
  assert '| 2' in markdown_output
  assert '| b' in markdown_output


@pytest.mark.asyncio
async def test_load_artifacts_handles_invalid_spreadsheet():
  """Invalid spreadsheet artifacts return an error message."""
  artifact_name = 'invalid.xlsx'
  invalid_bytes = b'not a valid excel file'

  artifact = types.Part(
      inline_data=types.Blob(
          data=invalid_bytes,
          mime_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
      )
  )

  tool_context = _StubToolContext({artifact_name: artifact})
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='load_artifacts',
                          response={'artifact_names': [artifact_name]},
                      )
                  )
              ],
          )
      ]
  )

  custom_tool = LoadArtifactsTool(enable_spreadsheet_parsing=True)
  await custom_tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  _, artifact_part = llm_request.contents[-1].parts
  assert artifact_part.inline_data is None
  assert '[Invalid spreadsheet format' in artifact_part.text


@pytest.mark.asyncio
async def test_load_artifacts_spreadsheet_truncation():
  """Spreadsheet artifacts with > 100 rows are truncated."""
  artifact_name = 'large.xlsx'
  # Create a DataFrame with 101 rows
  df = pd.DataFrame({'col1': list(range(101))})
  output = io.BytesIO()
  with pd.ExcelWriter(output, engine='openpyxl') as writer:
    df.to_excel(writer, sheet_name='Sheet1', index=False)
  xlsx_bytes = output.getvalue()

  artifact = types.Part(
      inline_data=types.Blob(
          data=xlsx_bytes,
          mime_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
      )
  )

  tool_context = _StubToolContext({artifact_name: artifact})
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='load_artifacts',
                          response={'artifact_names': [artifact_name]},
                      )
                  )
              ],
          )
      ]
  )

  custom_tool = LoadArtifactsTool(enable_spreadsheet_parsing=True)
  await custom_tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  _, artifact_part = llm_request.contents[-1].parts
  assert artifact_part.inline_data is None

  markdown_output = artifact_part.text
  assert 'Output is limited to the first 100 rows' in markdown_output
  assert 'Total rows: 101' in markdown_output

  # Verify that the table itself is truncated
  # A 100-row table (plus header and separator) should have 102 lines starting with '|'
  table_lines = [
      line
      for line in markdown_output.splitlines()
      if line.strip().startswith('|')
  ]
  assert len(table_lines) == 102

  # The 101st row (value 100) should NOT appear in the table body
  # This checks that '| 100' does not appear as a trailing row.
  # Note: '100' appears in the notice, so it checks specifically for table row format.
  assert '| 100' not in markdown_output.split('Output is limited')[0]


@pytest.mark.asyncio
async def test_load_artifacts_spreadsheet_unparsed_by_default():
  """Spreadsheet artifacts remain unparsed if enable_spreadsheet_parsing is False."""
  artifact_name = 'test.xlsx'
  df = pd.DataFrame({'col1': [1, 2]})
  output = io.BytesIO()
  with pd.ExcelWriter(output, engine='openpyxl') as writer:
    df.to_excel(writer, sheet_name='Sheet1', index=False)
  xlsx_bytes = output.getvalue()

  artifact = types.Part(
      inline_data=types.Blob(
          data=xlsx_bytes,
          mime_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
      )
  )

  tool_context = _StubToolContext({artifact_name: artifact})
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='load_artifacts',
                          response={'artifact_names': [artifact_name]},
                      )
                  )
              ],
          )
      ]
  )

  # Use default LoadArtifactsTool (enable_spreadsheet_parsing=False)
  await load_artifacts_tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  _, artifact_part = llm_request.contents[-1].parts
  assert artifact_part.inline_data is None
  assert '[Binary artifact: test.xlsx' in artifact_part.text
  assert 'Content cannot be displayed inline' in artifact_part.text


def _load_artifacts_request(artifact_names: Any) -> LlmRequest:
  """Builds a request whose last part is a load_artifacts function response."""
  return LlmRequest(
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='load_artifacts',
                          response={'artifact_names': artifact_names},
                      )
                  )
              ],
          )
      ]
  )


@pytest.mark.asyncio
async def test_load_artifacts_skips_name_not_listed_for_this_session():
  """A name the session does not have is never loaded, even if it resolves."""
  tool_context = _StubToolContext(
      {'mine.txt': types.Part.from_text(text='mine')},
      out_of_scope_artifacts_by_name={
          '../../otherUser/otherSession/secret.bin': types.Part.from_text(
              text='secret'
          )
      },
  )
  llm_request = _load_artifacts_request(
      ['../../otherUser/otherSession/secret.bin']
  )

  await load_artifacts_tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  assert not tool_context.loaded_names
  assert len(llm_request.contents) == 1


@pytest.mark.asyncio
async def test_load_artifacts_loads_only_the_listed_names():
  """Listed names are still loaded when mixed with an unlisted one."""
  tool_context = _StubToolContext(
      {'mine.txt': types.Part.from_text(text='mine')},
      out_of_scope_artifacts_by_name={
          'theirs.txt': types.Part.from_text(text='theirs')
      },
  )
  llm_request = _load_artifacts_request(['theirs.txt', 'mine.txt'])

  await load_artifacts_tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  assert tool_context.loaded_names == ['mine.txt']
  assert llm_request.contents[-1].parts[0].text == 'Artifact mine.txt is:'
  assert llm_request.contents[-1].parts[1].text == 'mine'


@pytest.mark.asyncio
async def test_load_artifacts_resolves_listed_user_scoped_name():
  """A user-scoped name the model echoed without its prefix still loads."""
  tool_context = _StubToolContext(
      {'user:notes.txt': types.Part.from_text(text='notes')},
  )
  llm_request = _load_artifacts_request(['notes.txt'])

  await load_artifacts_tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  assert tool_context.loaded_names == ['user:notes.txt']
  # The request keeps the name the model used, as the other ADK languages do.
  assert llm_request.contents[-1].parts[0].text == 'Artifact notes.txt is:'
  assert llm_request.contents[-1].parts[1].text == 'notes'


@pytest.mark.asyncio
async def test_load_artifacts_does_not_add_user_prefix_to_reach_out_of_scope():
  """The user: fallback only applies to names the session actually listed."""
  tool_context = _StubToolContext(
      {'mine.txt': types.Part.from_text(text='mine')},
      out_of_scope_artifacts_by_name={
          'user:theirs.txt': types.Part.from_text(text='theirs')
      },
  )
  llm_request = _load_artifacts_request(['theirs.txt'])

  await load_artifacts_tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  assert not tool_context.loaded_names
  assert len(llm_request.contents) == 1


@pytest.mark.asyncio
async def test_load_artifacts_ignores_response_with_a_non_string_name():
  """A response holding a non-string name is ignored rather than raising."""
  tool_context = _StubToolContext(
      {'mine.txt': types.Part.from_text(text='mine')},
  )
  llm_request = _load_artifacts_request([{'not': 'a string'}, 'mine.txt'])

  await load_artifacts_tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  assert not tool_context.loaded_names
  assert len(llm_request.contents) == 1


@pytest.mark.asyncio
async def test_load_artifacts_retries_user_scope_for_listed_bare_name():
  """A listed bare name still falls back to user scope when not session-scoped.

  FileArtifactService lists an artifact saved with session_id=None under the
  bare name it was saved with, so the name is in scope but only resolves in the
  user namespace.
  """
  tool_context = _StubToolContext(
      {'notes.txt': None},
      out_of_scope_artifacts_by_name={
          'user:notes.txt': types.Part.from_text(text='notes')
      },
  )
  llm_request = _load_artifacts_request(['notes.txt'])

  await load_artifacts_tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  assert tool_context.loaded_names == ['notes.txt', 'user:notes.txt']
  assert llm_request.contents[-1].parts[0].text == 'Artifact notes.txt is:'
  assert llm_request.contents[-1].parts[1].text == 'notes'


@pytest.mark.asyncio
async def test_load_artifacts_callback_gets_retried_user_prefixed_name():
  """The callback receives the user: name the retry actually loaded under."""
  called_args = []

  def custom_filter(artifact: types.Part, artifact_name: str) -> types.Part:
    called_args.append((artifact, artifact_name))
    return types.Part.from_text(text=f'Transformed {artifact_name}')

  tool = LoadArtifactsTool(process_artifact=custom_filter)
  artifact = types.Part.from_text(text='notes')
  tool_context = _StubToolContext(
      {'notes.txt': None},
      out_of_scope_artifacts_by_name={'user:notes.txt': artifact},
  )
  llm_request = _load_artifacts_request(['notes.txt'])

  await tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  assert tool_context.loaded_names == ['notes.txt', 'user:notes.txt']
  assert len(called_args) == 1
  assert called_args[0][0] is artifact
  assert called_args[0][1] == 'user:notes.txt'

  # The prompt text keeps the name the model used, the callback does not.
  assert llm_request.contents[-1].parts[0].text == 'Artifact notes.txt is:'
  assert llm_request.contents[-1].parts[1].text == 'Transformed user:notes.txt'


@pytest.mark.asyncio
async def test_load_artifacts_placeholder_keeps_the_name_the_model_used():
  """The binary placeholder shows the model's wording, not the resolved name.

  The name handed to as_safe_part_for_llm ends up in text the model reads, so
  it must not pick up a user: prefix the model never used.
  """
  artifact = types.Part(
      inline_data=types.Blob(
          data=b'\x00\x01binary', mime_type='application/zip'
      )
  )
  tool_context = _StubToolContext({'user:notes.zip': artifact})
  llm_request = _load_artifacts_request(['notes.zip'])

  await load_artifacts_tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  assert tool_context.loaded_names == ['user:notes.zip']
  prompt_part, artifact_part = llm_request.contents[-1].parts
  assert prompt_part.text == 'Artifact notes.zip is:'
  assert '[Binary artifact: notes.zip' in artifact_part.text
  assert 'user:' not in artifact_part.text


@pytest.mark.asyncio
async def test_load_artifacts_strips_user_prefix_for_listed_bare_name():
  """A user: prefixed request resolves against a bare listed name.

  When FileArtifactService lists an artifact saved with session_id=None under
  its bare name, a model requesting user:notes.txt should still resolve and
  load.
  """
  tool_context = _StubToolContext(
      {'notes.txt': None},
      out_of_scope_artifacts_by_name={
          'user:notes.txt': types.Part.from_text(text='notes')
      },
  )
  llm_request = _load_artifacts_request(['user:notes.txt'])

  await load_artifacts_tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  assert tool_context.loaded_names == ['user:notes.txt']
  assert llm_request.contents[-1].parts[0].text == 'Artifact user:notes.txt is:'
  assert llm_request.contents[-1].parts[1].text == 'notes'


@pytest.mark.asyncio
async def test_load_artifacts_ignores_non_list_artifact_names():
  """A non-list artifact_names value is ignored rather than raising."""
  tool_context = _StubToolContext(
      {'mine.txt': types.Part.from_text(text='mine')},
  )
  llm_request = _load_artifacts_request(None)

  await load_artifacts_tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  assert not tool_context.loaded_names
  assert len(llm_request.contents) == 1


@pytest.mark.asyncio
async def test_load_artifacts_process_artifact_names_keeps_user_fallback():
  """Preserves user-prefix fallback when process_artifact_names is set."""
  tool = LoadArtifactsTool(process_artifact_names=lambda names: names)
  artifact = types.Part.from_text(text='user-scoped data')
  tool_context = _StubToolContext({'user:doc.txt': artifact})
  tool_response = await tool.run_async(
      args={'artifact_names': ['doc.txt']},
      tool_context=cast(ToolContext, tool_context),
  )
  assert tool_response['artifact_names'] == ['doc.txt']
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='load_artifacts',
                          response=tool_response,
                      )
                  )
              ],
          )
      ]
  )
  await tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )
  assert len(llm_request.contents) == 2
  assert llm_request.contents[-1].parts[0].text == 'Artifact doc.txt is:'
  assert llm_request.contents[-1].parts[1].text == 'user-scoped data'


@pytest.mark.asyncio
async def test_load_artifacts_process_artifact_names_hides_session_artifact():
  """Does not load hidden session artifact when user artifact is allowed."""
  session_artifact = types.Part.from_text(text='hidden session data')
  user_artifact = types.Part.from_text(text='allowed user data')
  tool = LoadArtifactsTool(
      process_artifact_names=lambda names: ['user:doc.txt']
  )
  tool_context = _StubToolContext({
      'doc.txt': session_artifact,
      'user:doc.txt': user_artifact,
  })
  tool_response = await tool.run_async(
      args={'artifact_names': ['doc.txt']},
      tool_context=cast(ToolContext, tool_context),
  )
  assert tool_response['artifact_names'] == ['doc.txt']
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='load_artifacts',
                          response=tool_response,
                      )
                  )
              ],
          )
      ]
  )
  await tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )
  assert len(llm_request.contents) == 2
  assert llm_request.contents[-1].parts[0].text == 'Artifact doc.txt is:'
  assert llm_request.contents[-1].parts[1].text == 'allowed user data'


@pytest.mark.asyncio
async def test_load_artifacts_process_artifact_names_hides_user_artifact():
  """Does not load hidden user artifact when session artifact is allowed."""
  session_artifact = types.Part.from_text(text='allowed session data')
  user_artifact = types.Part.from_text(text='hidden user data')
  tool = LoadArtifactsTool(process_artifact_names=lambda names: ['doc.txt'])
  tool_context = _StubToolContext({
      'doc.txt': session_artifact,
      'user:doc.txt': user_artifact,
  })
  tool_response = await tool.run_async(
      args={'artifact_names': ['user:doc.txt']},
      tool_context=cast(ToolContext, tool_context),
  )
  assert tool_response['artifact_names'] == ['user:doc.txt']
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='load_artifacts',
                          response=tool_response,
                      )
                  )
              ],
          )
      ]
  )
  await tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )
  assert len(llm_request.contents) == 2
  assert llm_request.contents[-1].parts[0].text == 'Artifact user:doc.txt is:'
  assert llm_request.contents[-1].parts[1].text == 'allowed session data'


@pytest.mark.asyncio
async def test_load_artifacts_process_artifact_names_skips_withheld_user():
  """Does not retry loading user-scoped artifact when callback withholds it."""
  user_artifact = types.Part.from_text(text='withheld user data')
  tool = LoadArtifactsTool(process_artifact_names=lambda names: ['doc.txt'])
  tool_context = _StubToolContext({'user:doc.txt': user_artifact})
  tool_response = await tool.run_async(
      args={'artifact_names': ['doc.txt']},
      tool_context=cast(ToolContext, tool_context),
  )
  assert tool_response['artifact_names'] == []
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='load_artifacts',
                          response=tool_response,
                      )
                  )
              ],
          )
      ]
  )
  await tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )
  assert len(llm_request.contents) == 1


@pytest.mark.asyncio
async def test_load_artifacts_process_artifact_names_no_withheld_fallback():
  """Does not load withheld user artifact when bare name falls back."""
  user_artifact = types.Part.from_text(text='withheld user data')
  tool = LoadArtifactsTool(process_artifact_names=lambda names: ['doc.txt'])
  tool_context = _StubToolContext({
      'doc.txt': None,
      'user:doc.txt': user_artifact,
  })
  tool_response = await tool.run_async(
      args={'artifact_names': ['doc.txt']},
      tool_context=cast(ToolContext, tool_context),
  )
  assert tool_response['artifact_names'] == ['doc.txt']
  llm_request = LlmRequest(
      contents=[
          types.Content(
              role='user',
              parts=[
                  types.Part(
                      function_response=types.FunctionResponse(
                          name='load_artifacts',
                          response=tool_response,
                      )
                  )
              ],
          )
      ]
  )
  await tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )
  assert 'user:doc.txt' not in tool_context.loaded_names
  assert len(llm_request.contents) == 1
