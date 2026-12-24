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

from datetime import datetime
import functools
import itertools
import re
import unicodedata

# Digit keycap emoji: a digit, an optional U+FE0F, and U+20E3.
_DIGIT_KEYCAP = re.compile('[0-9]\ufe0f?\u20e3')


def format_timestamp(timestamp: float) -> str:
  """Formats the timestamp of the memory entry."""
  return datetime.fromtimestamp(timestamp).isoformat()


def is_latin(c: str) -> bool:
  """Returns whether a character is ASCII word-like or in the Latin script."""
  if c.isascii():
    return c.isalnum() or c == '_'
  return unicodedata.name(c, '').startswith('LATIN')


def is_mark(c: str) -> bool:
  """Returns whether a character is a Unicode combining mark (category M*)."""
  return not c.isascii() and unicodedata.category(c).startswith('M')


# Combining marks count as word characters: \w alone would split a word at
# them, such as the Thai vowel and tone marks in ข้าว.
def _is_word_char(c: str, extra_chars: str = '') -> bool:
  return c.isalnum() or c == '_' or c in extra_chars or is_mark(c)


def extract_word_tokens(text: str, *, extra_chars: str = '') -> list[str]:
  """Returns word tokens from NFC-normalized text, keeping combining marks.

  A digit keycap emoji is a token of its own, so ``'1️⃣Install'`` yields
  ``'1️⃣'`` and ``'Install'``.

  Args:
    text: An NFC-normalized string.
    extra_chars: Additional characters to treat as part of a word (e.g. ``'%'``
      for SQLite LIKE escaping).
  """
  predicate = (
      _is_word_char
      if not extra_chars
      else functools.partial(_is_word_char, extra_chars=extra_chars)
  )
  text = _DIGIT_KEYCAP.sub(r' \g<0> ', text)
  words: list[str] = []
  for is_word, group in itertools.groupby(text, predicate):
    if not is_word:
      continue
    # Marks with no letter before them are dropped: the emoji variation
    # selector U+FE0F is a mark, and as a word it would match any emoji.
    word = ''.join(itertools.dropwhile(is_mark, group))
    if word:
      words.append(word)
  return words


def split_script_runs(word: str) -> list[str]:
  """Splits a word into Latin and non-Latin runs, keeping marks attached.

  Combining marks stay attached to the preceding script run instead of starting
  a new run, so tokens like keycap emoji ``'1️⃣'`` or Latin words with
  combining marks (e.g. ``'ọ̀rọ̀'``) are not fragmented. Leading orphan marks
  with no preceding base character are dropped.

  Args:
    word: A single token or whitespace-delimited word.
  """
  if word and word.isascii():
    return [word]

  word = ''.join(itertools.dropwhile(is_mark, word))
  if not word:
    return []

  runs: list[str] = []
  start, in_latin = 0, is_latin(word[0])
  for i in range(1, len(word)):
    if not is_mark(word[i]) and is_latin(word[i]) != in_latin:
      runs.append(word[start:i])
      start, in_latin = i, not in_latin
  runs.append(word[start:])
  return runs
