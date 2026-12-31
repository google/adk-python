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

"""Policy controlling which A2A file URIs may reach the model."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Iterable
import dataclasses
import enum
import re
from typing import Any
from urllib.parse import unquote
from urllib.parse import urlsplit


class DisallowedAction(str, enum.Enum):
  """What to do with an A2A file part whose URI the policy does not admit."""

  PLACEHOLDER = 'placeholder'
  DROP = 'drop'
  REJECT = 'reject'


@dataclasses.dataclass(frozen=True)
class FileUriContext:
  """File reference received over A2A, passed to policy checks."""

  uri: str
  mime_type: str | None = None
  name: str | None = None


class DisallowedFileUriError(Exception):
  """Raised when a REJECT file URI policy meets a disallowed URI."""

  def __init__(
      self, message: str = 'A2A file URI is not allowed by the file URI policy'
  ) -> None:
    super().__init__(message)


_DENIED_SCHEMES = frozenset({'file', 'data', 'javascript', 'ftp', 'jar'})
_DENIED_HOSTS = frozenset({
    'localhost',
    'metadata',
    'metadata.goog',
    'metadata.google',
    'metadata.google.internal',
    'instance-data',
})
_DENIED_HOST_SUFFIXES = (
    '.localhost',
    '.local',
    '.internal',
    '.metadata.goog',
    '.svc',
)
_DENIED_ENCODINGS = ('%2e', '%2f', '%5c')
_DENIED_HTTP_ENCODINGS = ('%2e', '%5c')
_SEGMENT_SUFFIX_RE = re.compile(r'[;?#]')
_SCHEME_RE = re.compile(r'^[a-z][a-z0-9+.-]*$')
_FILES_API_NAME_RE = re.compile(r'^files/[a-z0-9-]{1,64}$')
_OPENAI_FILE_ID_RE = re.compile(r'^(?:file|assistant)-[A-Za-z0-9_-]{1,64}$')
_GCS_BUCKET_RE = re.compile(r'^[a-z0-9][a-z0-9._-]{1,220}[a-z0-9]$')
_HOST_AND_PORT_RE = re.compile(r'^([a-z0-9._-]+)(?::([0-9]{1,5}))?$')
_ILLEGAL_PATH_CHARS = frozenset(' "<>[]^`{|}')
_HEX_DIGITS = frozenset('0123456789abcdefABCDEF')


@dataclasses.dataclass(frozen=True)
class _ParsedUri:
  scheme: str
  authority: str
  raw_path: str
  has_query_or_fragment: bool


def _encode_path_chars(path: str) -> str:
  out: list[str] = []
  n = len(path)
  for i, ch in enumerate(path):
    is_escape = (
        ch == '%'
        and i + 2 < n
        and path[i + 1] in _HEX_DIGITS
        and path[i + 2] in _HEX_DIGITS
    )
    if ch in _ILLEGAL_PATH_CHARS or (ch == '%' and not is_escape):
      out.append(f'%{ord(ch):02X}')
    else:
      out.append(ch)
  return ''.join(out)


def _is_denied_authority(scheme: str, authority: str) -> bool:
  if not authority or not authority.isascii():
    return True
  host = authority.lower()
  if scheme == 'gs':
    return _GCS_BUCKET_RE.fullmatch(host) is None

  match = _HOST_AND_PORT_RE.fullmatch(host)
  if match is None:
    return True
  host = match.group(1).rstrip('.')
  port_str = match.group(2)
  if port_str is not None and not 1 <= int(port_str) <= 65535:
    return True
  if not host or host in _DENIED_HOSTS or host.endswith(_DENIED_HOST_SUFFIXES):
    return True
  last_label = host.rsplit('.', 1)[-1]
  return last_label.isdigit() or last_label.startswith('0x')


def _has_denied_path_layer(
    path: str, denied_encodings: tuple[str, ...]
) -> bool:
  if '//' in path or '\\' in path:
    return True
  if any(ord(c) < 0x20 or ord(c) == 0x7F for c in path):
    return True
  lower = path.lower()
  if any(enc in lower for enc in denied_encodings):
    return True
  for segment in path.split('/'):
    if _SEGMENT_SUFFIX_RE.split(segment, maxsplit=1)[0] in ('.', '..'):
      return True
  return False


def _is_denied_path(scheme: str, raw_path: str) -> bool:
  raw_encodings = (
      _DENIED_HTTP_ENCODINGS
      if scheme in ('http', 'https')
      else _DENIED_ENCODINGS
  )
  current = raw_path
  for depth in range(4):
    encodings = raw_encodings if depth == 0 else _DENIED_ENCODINGS
    if _has_denied_path_layer(current, encodings):
      return True
    decoded = unquote(current)
    if decoded == current:
      return False
    current = decoded
  return (
      _has_denied_path_layer(current, _DENIED_ENCODINGS)
      or unquote(current) != current
  )


def _parse_safe(raw: str | None) -> _ParsedUri | None:
  if not raw or any(ord(c) < 0x20 or ord(c) == 0x7F for c in raw):
    return None
  sep = raw.find('://')
  if sep <= 0:
    return None
  raw_scheme = raw[:sep]
  if not raw_scheme.isascii():
    return None
  scheme = raw_scheme.lower()
  if not _SCHEME_RE.fullmatch(scheme) or scheme in _DENIED_SCHEMES:
    return None

  rest = raw[sep + 3 :]
  if scheme == 'gs':
    # GCS treats '?' and '#' as literal object-name characters, not delimiters.
    slash = rest.find('/')
    if slash == -1:
      authority, raw_path = rest, ''
    else:
      authority, raw_path = rest[:slash], rest[slash:]
    has_query_or_fragment = '?' in raw_path or '#' in raw_path
    encoded_path = _encode_path_chars(raw_path)
  else:
    slash = rest.find('/')
    if slash == -1:
      candidate = raw
    else:
      candidate = raw[: sep + 3 + slash] + _encode_path_chars(rest[slash:])
    try:
      parts = urlsplit(candidate)
    except ValueError:
      return None
    authority = parts.netloc
    encoded_path = parts.path
    has_query_or_fragment = bool(parts.query or parts.fragment) or (
        '?' in rest or '#' in rest
    )

  if _is_denied_authority(scheme, authority):
    return None
  if _is_denied_path(scheme, encoded_path):
    return None

  return _ParsedUri(
      scheme=scheme,
      authority=authority.lower(),
      raw_path=encoded_path,
      has_query_or_fragment=has_query_or_fragment,
  )


def _is_under(uri: _ParsedUri, prefix: _ParsedUri) -> bool:
  return (
      uri.scheme == prefix.scheme
      and uri.authority == prefix.authority
      and uri.raw_path.startswith(prefix.raw_path)
  )


def _is_provider_file_id(uri: str) -> bool:
  return bool(
      _FILES_API_NAME_RE.fullmatch(uri) or _OPENAI_FILE_ID_RE.fullmatch(uri)
  )


class FileUriPolicy:
  """Decides which file URIs received over A2A may reach the model.

  Model backends fetch file URIs with the agent's credentials, so a URI chosen
  by a caller or remote agent can read anything the agent can access. A policy
  built with no arguments admits no URIs and replaces each with a text
  placeholder.
  """

  def __init__(
      self,
      *,
      allowed_prefixes: Iterable[str] = (),
      predicate: Callable[[FileUriContext], bool] | None = None,
      on_disallowed: DisallowedAction = DisallowedAction.PLACEHOLDER,
  ) -> None:
    if not isinstance(on_disallowed, DisallowedAction):
      raise TypeError(
          f'on_disallowed must be a DisallowedAction, got {on_disallowed!r}'
      )
    parsed_prefixes: list[_ParsedUri] = []
    for prefix in allowed_prefixes:
      parsed = _parse_safe(prefix)
      if (
          parsed is None
          or parsed.has_query_or_fragment
          or not parsed.raw_path.endswith('/')
      ):
        raise ValueError(
            'Allowed file URI prefix must be an absolute URI with an'
            ' authority, no query or fragment, and a path ending in "/"'
        )
      parsed_prefixes.append(parsed)

    self._allow_all = False
    self._allowed_prefixes = tuple(parsed_prefixes)
    self._predicate = predicate
    self._on_disallowed = on_disallowed

  @classmethod
  def _make_allow_all(cls, on_disallowed: DisallowedAction) -> FileUriPolicy:
    if not isinstance(on_disallowed, DisallowedAction):
      raise TypeError(
          f'on_disallowed must be a DisallowedAction, got {on_disallowed!r}'
      )
    policy = cls.__new__(cls)
    policy._allow_all = True
    policy._allowed_prefixes = ()
    policy._predicate = None
    policy._on_disallowed = on_disallowed
    return policy

  @classmethod
  def allow_all(
      cls,
      *,
      on_disallowed: DisallowedAction = DisallowedAction.PLACEHOLDER,
  ) -> FileUriPolicy:
    """Admits every file URI except those that are never safe to fetch.

    Use only when every A2A caller and remote agent is trusted with the
    agent's credentials.
    """
    if on_disallowed is DisallowedAction.PLACEHOLDER:
      return _ALLOW_ALL_POLICY
    return cls._make_allow_all(on_disallowed)

  @classmethod
  def allow_prefixes(
      cls,
      *prefixes: str,
      on_disallowed: DisallowedAction = DisallowedAction.PLACEHOLDER,
  ) -> FileUriPolicy:
    """Admits file URIs under any of the given prefixes."""
    return cls(allowed_prefixes=prefixes, on_disallowed=on_disallowed)

  @property
  def on_disallowed(self) -> DisallowedAction:
    """Action converters take when a file URI is not admitted."""
    return self._on_disallowed

  def is_allowed(self, context: FileUriContext) -> bool:
    """Returns whether the file reference in ``context`` may reach the model."""
    if _is_provider_file_id(context.uri):
      return self._allow_all or (
          self._predicate is not None and bool(self._predicate(context))
      )
    parsed = _parse_safe(context.uri)
    if parsed is None:
      return False
    if self._allow_all:
      return True
    for prefix in self._allowed_prefixes:
      if _is_under(parsed, prefix):
        return True
    return self._predicate is not None and bool(self._predicate(context))

  def __eq__(self, other: object) -> bool:
    if not isinstance(other, FileUriPolicy):
      return NotImplemented
    return (
        self._allow_all == other._allow_all
        and self._allowed_prefixes == other._allowed_prefixes
        and self._predicate == other._predicate
        and self._on_disallowed == other._on_disallowed
    )

  def __hash__(self) -> int:
    return hash((
        self._allow_all,
        self._allowed_prefixes,
        self._predicate,
        self._on_disallowed,
    ))

  def __repr__(self) -> str:
    if self._allow_all:
      return f'FileUriPolicy.allow_all(on_disallowed={self._on_disallowed!r})'
    prefixes = tuple(
        f'{p.scheme}://{p.authority}{p.raw_path}'
        for p in self._allowed_prefixes
    )
    return (
        f'FileUriPolicy(allowed_prefixes={prefixes!r},'
        f' predicate={self._predicate!r},'
        f' on_disallowed={self._on_disallowed!r})'
    )

  def __deepcopy__(self, memo: dict[int, Any] | None = None) -> FileUriPolicy:
    del memo
    return self


DEFAULT_POLICY = FileUriPolicy()
"""The policy applied when none is set; it admits no file URIs."""

_ALLOW_ALL_POLICY = FileUriPolicy._make_allow_all(DisallowedAction.PLACEHOLDER)
