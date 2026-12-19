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
import datetime
from decimal import Decimal
import enum
import json
import uuid

from google.adk.utils.content_utils import _filter_media_history
from google.adk.utils.content_utils import _filter_media_parts
from google.adk.utils.content_utils import _is_adk_live_artifact_part
from google.adk.utils.content_utils import extract_text_from_content
from google.adk.utils.content_utils import filter_audio_parts
from google.adk.utils.content_utils import is_audio_part
from google.adk.utils.content_utils import SKIP_THOUGHT_SIGNATURE_VALIDATOR
from google.adk.utils.content_utils import to_user_content
from google.genai import types
from pydantic import Base64Bytes
from pydantic import BaseModel
from pydantic import Field
from pydantic_core import PydanticSerializationError
import pytest


def test_skip_thought_signature_validator_wire_value():
  # The backend recognizes this exact byte string to bypass validation;
  # changing it would break every replayed synthetic part.
  assert SKIP_THOUGHT_SIGNATURE_VALIDATOR == b'skip_thought_signature_validator'


def test_skip_thought_signature_validator_assignable_to_part():
  part = types.Part(
      text='injected',
      thought_signature=SKIP_THOUGHT_SIGNATURE_VALIDATOR,
  )
  assert part.thought_signature == SKIP_THOUGHT_SIGNATURE_VALIDATOR


def test_to_user_content_str_input_becomes_user_text():
  content = to_user_content('hello')
  assert content.role == 'user'
  assert content.parts[0].text == 'hello'


def test_to_user_content_input_is_normalized_to_user_role():
  original = types.Content(role='model', parts=[types.Part(text='hi')])
  content = to_user_content(original)
  assert content.role == 'user'
  assert content.parts[0].text == 'hi'


def test_to_user_content_basemodel_input_is_json():
  class _M(BaseModel):
    a: int

  content = to_user_content(_M(a=1))
  assert content.role == 'user'
  assert '"a":1' in content.parts[0].text.replace(' ', '')


def test_to_user_content_dict_input_is_json():
  content = to_user_content({'a': 1})
  assert content.role == 'user'
  assert content.parts[0].text.replace(' ', '') == '{"a":1}'


def test_to_user_content_other_input_is_str():
  content = to_user_content(42)
  assert content.role == 'user'
  assert content.parts[0].text == '42'


def test_to_user_content_dict_input_preserves_non_ascii():
  """Non-ASCII input must reach the LLM as-is, not as \\uXXXX escapes.

  Escaping (json.dumps' default ensure_ascii=True) turns each non-Latin
  character into a ``\\uXXXX`` sequence, which bloats prompt tokens and
  degrades model responses for non-English inputs.
  """
  content = to_user_content({'query': 'שלום עולם', 'city': '北京'})
  text = content.parts[0].text
  assert 'שלום עולם' in text
  assert '北京' in text
  assert '\\u' not in text


def test_to_user_content_list_input_preserves_non_ascii():
  content = to_user_content(['שלום', '你好'])
  text = content.parts[0].text
  assert 'שלום' in text
  assert '你好' in text
  assert '\\u' not in text


def test_to_user_content_dict_with_rich_types_serializes_to_json():
  """Dicts with rich Python types serialize to UTF-8 JSON text."""

  class _Color(enum.Enum):
    RED = 'red'

  ref = uuid.UUID('12345678-1234-5678-1234-567812345678')
  content = to_user_content({
      'start': datetime.date(2026, 10, 17),
      'at': datetime.datetime(2026, 10, 17, 12, 34, 56),
      'amount': Decimal('12.50'),
      'ref': ref,
      'color': _Color.RED,
      'tags': {'a'},
      'city': '北京',
  })

  text = content.parts[0].text
  assert content.role == 'user'
  assert '北京' in text
  assert '\\u' not in text
  assert json.loads(text) == {
      'start': '2026-10-17',
      'at': '2026-10-17T12:34:56',
      'amount': '12.50',
      'ref': str(ref),
      'color': 'red',
      'tags': ['a'],
      'city': '北京',
  }


def test_to_user_content_dict_with_non_string_keys_serializes_to_json():
  ref = uuid.UUID('12345678-1234-5678-1234-567812345678')
  content = to_user_content({
      datetime.date(2026, 10, 17): 'launch',
      ref: 2,
  })

  assert json.loads(content.parts[0].text) == {
      '2026-10-17': 'launch',
      str(ref): 2,
  }


def test_to_user_content_list_with_rich_types_serializes_to_json():
  ref = uuid.UUID('12345678-1234-5678-1234-567812345678')
  content = to_user_content(
      [datetime.date(2026, 10, 17), Decimal('12.50'), ref]
  )

  assert json.loads(content.parts[0].text) == [
      '2026-10-17',
      '12.50',
      str(ref),
  ]


def test_to_user_content_nested_aliased_basemodel_uses_field_names():
  class _Aliased(BaseModel):
    my_field: str = Field(alias='myField')

  content = to_user_content({'item': _Aliased(myField='value')})

  assert json.loads(content.parts[0].text) == {'item': {'my_field': 'value'}}


def test_to_user_content_base64_bytes_not_double_encoded():
  class _Payload(BaseModel):
    data: Base64Bytes

  encoded = base64.b64encode(b'\xff\xfe').decode()
  dumped = _Payload.model_validate({'data': encoded}).model_dump(
      exclude_none=True
  )
  content = to_user_content(dumped)

  assert json.loads(content.parts[0].text) == {'data': encoded}


def test_to_user_content_unserializable_object_in_dict_raises():
  class _Opaque:
    pass

  with pytest.raises(PydanticSerializationError):
    to_user_content({'bad': _Opaque()})


def _blob_part(mime_type: str) -> types.Part:
  return types.Part(
      inline_data=types.Blob(mime_type=mime_type, data=b'\x00\x01')
  )


def _file_part(mime_type: str) -> types.Part:
  return types.Part(
      file_data=types.FileData(file_uri='files/clip', mime_type=mime_type)
  )


def test_is_audio_part_inline_audio_mime_is_audio():
  assert is_audio_part(_blob_part('audio/pcm')) is True


def test_is_audio_part_file_data_audio_mime_is_audio():
  assert is_audio_part(_file_part('audio/wav')) is True


@pytest.mark.parametrize('make_part', [_blob_part, _file_part])
@pytest.mark.parametrize('mime_type', ['Audio/WAV', 'AUDIO/pcm;rate=16000'])
def test_audio_detection_and_history_filter_ignore_mime_type_case(
    make_part, mime_type
):
  part = make_part(mime_type)
  history = [types.Content(role='user', parts=[types.Part(text='keep'), part])]
  assert is_audio_part(part) is True
  assert _filter_media_history(history)[0].parts == [types.Part(text='keep')]


def test_is_audio_part_non_audio_mime_is_not_audio():
  # Only the 'audio/' top-level type counts; video and image blobs must
  # survive so they still reach the model.
  assert is_audio_part(_blob_part('image/png')) is False
  assert is_audio_part(_file_part('video/mp4')) is False


def test_is_audio_part_mime_containing_audio_but_not_prefixed_is_not_audio():
  # The check is a prefix match on the top-level type, not a substring
  # match, so 'application/audio-ish' is not audio.
  assert is_audio_part(_blob_part('application/audio-ish')) is False


def test_is_audio_part_text_part_is_not_audio():
  assert is_audio_part(types.Part(text='hello')) is False


def test_is_audio_part_blob_without_mime_type_is_not_audio():
  # An unlabelled blob cannot be proven to be audio, so it is kept.
  part = types.Part(inline_data=types.Blob(data=b'\x00\x01'))
  assert is_audio_part(part) is False


def test_filter_audio_parts_drops_audio_and_keeps_role_and_order():
  content = types.Content(
      role='user',
      parts=[
          types.Part(text='before'),
          _blob_part('audio/pcm'),
          _file_part('audio/wav'),
          types.Part(text='after'),
      ],
  )

  filtered = filter_audio_parts(content)

  assert filtered is not None
  assert filtered.role == 'user'
  assert [p.text for p in filtered.parts] == ['before', 'after']


def test_filter_audio_parts_all_audio_returns_none():
  # A content whose every part is audio has nothing left to send, so the
  # caller is told to drop the whole content rather than send an empty one.
  content = types.Content(role='user', parts=[_blob_part('audio/pcm')])
  assert filter_audio_parts(content) is None


def test_filter_audio_parts_empty_parts_returns_none():
  assert filter_audio_parts(types.Content(role='user', parts=[])) is None


def test_filter_audio_parts_does_not_mutate_input():
  content = types.Content(
      role='user',
      parts=[types.Part(text='keep'), _blob_part('audio/pcm')],
  )

  filter_audio_parts(content)

  assert len(content.parts) == 2
  assert content.parts[1].inline_data.mime_type == 'audio/pcm'


def test_is_adk_live_artifact_part_adk_live_references_match_any_type():
  """`artifact://` references under `_adk_live/` match, media or not."""
  audio_ref = types.Part(
      file_data=types.FileData(
          file_uri='artifact://app/u/s/_adk_live/input_audio_1.pcm#0',
          mime_type='audio/pcm',
      )
  )
  zip_ref = types.Part(
      file_data=types.FileData(
          file_uri='artifact://app/u/s/_adk_live/input_media_1.zip#0',
          mime_type='application/zip',
      )
  )

  assert _is_adk_live_artifact_part(audio_ref)
  assert _is_adk_live_artifact_part(zip_ref)


@pytest.mark.parametrize(
    'part',
    [
        pytest.param(
            types.Part(
                file_data=types.FileData(
                    file_uri='artifact://app/u/s/custom_bundle.zip#0',
                    mime_type='APPLICATION/ZIP; charset=binary',
                )
            ),
            id='artifact_outside_adk_live',
        ),
        pytest.param(
            types.Part(
                file_data=types.FileData(
                    file_uri='gs://bucket/_adk_live/frame.jpeg',
                    mime_type='image/jpeg',
                )
            ),
            id='non_artifact_uri',
        ),
        pytest.param(types.Part(file_data=types.FileData()), id='no_uri'),
        pytest.param(types.Part(text='hello'), id='text'),
    ],
)
def test_is_adk_live_artifact_part_other_parts_do_not_match(part: types.Part):
  """Only `artifact://` URIs with an `_adk_live/` path segment are internal."""
  assert not _is_adk_live_artifact_part(part)


def test_filter_media_parts_drops_audio_and_keeps_image_and_video():
  """Audio goes; image, video and other parts stay, in order."""
  text_before = types.Part(text='before')
  inline_image = _blob_part('image/png')
  inline_video = _blob_part('video/mp4')
  user_image_ref = types.Part(
      file_data=types.FileData(
          file_uri='gs://bucket/photo.jpeg', mime_type='image/jpeg'
      )
  )
  video_ref = _file_part('video/webm')
  text_after = types.Part(text='after')
  content = types.Content(
      role='user',
      parts=[
          text_before,
          _blob_part('audio/pcm'),
          inline_image,
          inline_video,
          _file_part('audio/wav'),
          user_image_ref,
          video_ref,
          text_after,
      ],
  )

  filtered = _filter_media_parts(content)

  assert filtered is not None
  assert filtered.role == 'user'
  assert filtered.parts == [
      text_before,
      inline_image,
      inline_video,
      user_image_ref,
      video_ref,
      text_after,
  ]


def test_filter_media_parts_drops_adk_live_references_of_any_type():
  """`_adk_live` references go whatever their MIME type, images included."""
  text_part = types.Part(text='Describe this')
  adk_live_zip = types.Part(
      file_data=types.FileData(
          file_uri='artifact://app/u/s/_adk_live/input_media_1.zip#0',
          mime_type='application/zip',
      )
  )
  adk_live_image = types.Part(
      file_data=types.FileData(
          file_uri='artifact://app/u/s/_adk_live/input_frame_1.jpeg#0',
          mime_type='image/jpeg',
      )
  )
  content = types.Content(
      role='user', parts=[text_part, adk_live_zip, adk_live_image]
  )

  filtered = _filter_media_parts(content)

  assert filtered is not None
  assert filtered.parts == [text_part]


def test_filter_media_parts_all_filtered_returns_none():
  """Content with nothing left is dropped rather than sent empty."""
  adk_live_zip = types.Part(
      file_data=types.FileData(
          file_uri='artifact://app/u/s/_adk_live/input_media_1.zip#0',
          mime_type='application/zip',
      )
  )
  content = types.Content(
      role='user', parts=[_blob_part('audio/pcm'), adk_live_zip]
  )

  assert _filter_media_parts(content) is None


def test_filter_media_history_filters_each_content_and_drops_empty_ones():
  """Roles and order are kept; contents with nothing left are left out."""
  user_text = types.Content(role='user', parts=[types.Part(text='hi')])
  user_audio = types.Content(role='user', parts=[_file_part('audio/pcm')])
  model_text_and_audio = types.Content(
      role='model',
      parts=[types.Part(text='hello'), _blob_part('audio/pcm')],
  )

  filtered = _filter_media_history(
      [user_text, user_audio, model_text_and_audio]
  )

  assert filtered == [
      user_text,
      types.Content(role='model', parts=[types.Part(text='hello')]),
  ]


def test_filter_media_parts_empty_parts_returns_none():
  assert _filter_media_parts(types.Content(role='user', parts=[])) is None


def test_filter_media_parts_does_not_mutate_input():
  content = types.Content(
      role='user',
      parts=[types.Part(text='keep'), _blob_part('audio/pcm')],
  )

  _filter_media_parts(content)

  assert len(content.parts) == 2
  assert content.parts[1].inline_data.mime_type == 'audio/pcm'


def test_extract_text_from_content_concatenates_text_parts_verbatim():
  # Parts are joined with no separator by default: the model emits a single
  # logical string that is chunked arbitrarily across parts.
  content = types.Content(
      role='model',
      parts=[types.Part(text='hello '), types.Part(text='world')],
  )
  assert extract_text_from_content(content) == 'hello world'


def test_extract_text_from_content_with_splitter():
  content = types.Content(
      role='user',
      parts=[
          types.Part.from_bytes(data=b'data', mime_type='image/png'),
          types.Part(text='hello'),
          types.Part(text='world'),
      ],
  )
  assert extract_text_from_content(content, splitter=' ') == 'hello world'


def test_extract_text_from_content_omits_thought_parts():
  content = types.Content(
      role='model',
      parts=[
          types.Part(text='reasoning', thought=True),
          types.Part(text='answer'),
      ],
  )
  assert extract_text_from_content(content) == 'answer'


def test_extract_text_from_content_none_returns_empty_string():
  assert extract_text_from_content(None) == ''


def test_extract_text_from_content_without_text_parts_returns_empty_string():
  content = types.Content(role='user', parts=[_blob_part('audio/pcm')])
  assert extract_text_from_content(content) == ''
