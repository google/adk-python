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

import unicodedata

from google.adk.memory import _utils
import pytest


@pytest.mark.parametrize(
    'char,expected',
    [
        ('a', True),
        ('Z', True),
        ('7', True),
        ('_', True),
        ('é', True),
        ('İ', True),
        (' ', False),
        ('-', False),
        ('ข', False),
        ('ह', False),
        ('私', False),
        ('\u0307', False),  # COMBINING DOT ABOVE
    ],
)
def test_is_latin(char, expected):
  assert _utils.is_latin(char) is expected


@pytest.mark.parametrize(
    'char,expected',
    [
        ('\u0e49', True),  # THAI CHARACTER MAI THO (Mn)
        ('\u093f', True),  # DEVANAGARI VOWEL SIGN I (Mc)
        ('\ufe0f', True),  # VARIATION SELECTOR-16 (Mn)
        ('\u20e3', True),  # COMBINING ENCLOSING KEYCAP (Me)
        ('a', False),
        ('ข', False),
        ('_', False),
        (' ', False),
    ],
)
def test_is_mark(char, expected):
  assert _utils.is_mark(char) is expected


@pytest.mark.parametrize(
    'text,extra_chars,expected',
    [
        ('hello_world 123!', '', ['hello_world', '123']),
        # Thai vowel and tone marks stay attached to the word
        ('ข้าว', '', ['ข้าว']),
        ('ข้าวผัดอร่อยมาก', '', ['ข้าวผัดอร่อยมาก']),
        # Devanagari (Hindi) vowel signs and anusvara stay attached
        ('मुझे हिंदी पसंद है', '', ['मुझे', 'हिंदी', 'पसंद', 'है']),
        # Bengali and Tamil vowel signs and virama
        ('আমি ভাত খাই', '', ['আমি', 'ভাত', 'খাই']),
        ('தமிழ் எனக்கு பிடிக்கும்', '', ['தமிழ்', 'எனக்கு', 'பிடிக்கும்']),
        # Leading orphan marks (e.g. emoji variation selector U+FE0F) are dropped
        ('❤️', '', []),
        ('Dogs ❤️', '', ['Dogs']),
        ('\u0301abc', '', ['abc']),
        # Keycap emoji keeps combining marks attached to the base digit
        ('Room 1️⃣ is free', '', ['Room', '1️⃣', 'is', 'free']),
        # extra_chars preserves SQLite-specific characters like '%'
        ('50% off', '', ['50', 'off']),
        ('50% off', '%', ['50%', 'off']),
        # Zero-width joiners inside a word keep it whole
        ('র\u200d্যাব এসেছে', '', ['র\u200d্যাব', 'এসেছে']),
        ('کتاب\u200cها', '', ['کتاب\u200cها']),
        # Joiners at the start or end of a word, or alone, are dropped
        ('\u200cরাজ\u200d', '', ['রাজ']),
        ('👨\u200d👩\u200d👧', '', []),
    ],
)
def test_extract_word_tokens(text, extra_chars, expected):
  normalized = unicodedata.normalize('NFC', text)
  assert (
      _utils.extract_word_tokens(normalized, extra_chars=extra_chars)
      == expected
  )


@pytest.mark.parametrize(
    'word,expected',
    [
        # Positive: pure ASCII (fast path)
        ('a', ['a']),
        ('Python', ['Python']),
        ('foo_bar_123', ['foo_bar_123']),
        # Positive: pure non-Latin scripts with combining marks stay whole
        ('ข้าวผัดอร่อยมาก', ['ข้าวผัดอร่อยมาก']),
        ('हिंदी', ['हिंदी']),
        ('ভাত', ['ভাত']),
        ('தமிழ்', ['தமிழ்']),
        # Positive: keycap emoji keeps combining marks attached to '1'
        ('1️⃣', ['1️⃣']),
        # Positive: Latin with non-precomposed / stacked combining marks
        ('ọ̀rọ̀', ['ọ̀rọ̀']),
        ('q\u0323\u0302', ['q\u0323\u0302']),
        # Positive: mixed Latin and non-Latin splits cleanly with marks kept
        ('ฉันใช้Pythonเขียนโปรแกรม', ['ฉันใช้', 'Python', 'เขียนโปรแกรม']),
        ('私はPythonを使う', ['私は', 'Python', 'を使う']),
        ('İstanbul旅行', ['İstanbul', '旅行']),
        ('हिंदीPython', ['हिंदी', 'Python']),
        ('ọ̀rọ̀ข้าว', ['ọ̀rọ̀', 'ข้าว']),
        ('aขbคc', ['a', 'ข', 'b', 'ค', 'c']),
        # Positive: non-Latin base + variation selector stays together
        ('❤️', ['❤️']),
        # Positive: ASCII punctuation between non-ASCII Latin runs splits cleanly
        ('café/bar', ['café', '/', 'bar']),
        # Negative / boundary: empty and marks-only inputs return []
        ('', []),
        ('\ufe0f', []),
        ('\u0301\u0308\ufe0f', []),
        # Negative / boundary: leading orphan marks are dropped
        ('\u0301abc', ['abc']),
        ('\ufe0f\u0301Python', ['Python']),
        ('\u0e49ข้าว', ['ข้าว']),
        # Zero-width joiners stay attached and do not start a run
        ('র\u200d্যাব', ['র\u200d্যাব']),
        ('क्\u200cषPython', ['क्\u200cष', 'Python']),
        # Joiners at a run boundary are dropped, not kept as their own run
        ('Python\u200dक्ष', ['Python', 'क्ष']),
        ('\u200d\u200c', []),
    ],
)
def test_split_script_runs(word, expected):
  normalized = unicodedata.normalize('NFC', word)
  assert _utils.split_script_runs(normalized) == expected


def test_split_script_runs_does_not_leak_fragments():
  """Negative checks ensuring combining marks never split base tokens."""
  # Keycap emoji must not leak bare '1'
  assert '1' not in _utils.split_script_runs('1️⃣')
  # Yoruba word with combining marks must not fragment into partial pieces
  assert 'ọ' not in _utils.split_script_runs('ọ̀rọ̀')
  # Thai word must not split at tone mark
  assert 'ข' not in _utils.split_script_runs('ข้าว')
  # Empty and mark-only inputs must not produce empty or mark-only tokens
  assert _utils.split_script_runs('') == []
  assert _utils.split_script_runs('\ufe0f') == []
  # Un-normalized NFD Latin + CJK keeps combining acute attached to 'e'
  nfd_mixed = unicodedata.normalize('NFD', 'café旅行')
  assert _utils.split_script_runs(nfd_mixed) == [
      unicodedata.normalize('NFD', 'café'),
      '旅行',
  ]
