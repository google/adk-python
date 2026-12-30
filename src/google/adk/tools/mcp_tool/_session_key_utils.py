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

"""Internal helpers for event-loop-scoped MCP session keys."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from collections.abc import Mapping
import functools
import inspect
import types
from typing import Any
from typing import cast
from typing import TypeVar

_T = TypeVar('_T')


def loop_scoped_key(session_key: str) -> str:
  """Scopes a session key to the running event loop, if there is one.

  A session is bound to the loop that created it, so a manager driven from
  several loops pools one session per loop.

  Args:
      session_key: The key from ``_generate_session_key``.

  Returns:
      The pool key for the running loop.
  """
  try:
    loop = asyncio.get_running_loop()
  except RuntimeError:
    return session_key
  return f'{session_key}@loop{id(loop)}'


def strip_loop_scope(session_key: _T) -> _T:
  """Removes the running event loop's ``@loop<id>`` suffix, if present.

  Args:
      session_key: A pool key returned by ``_session_key_for``.

  Returns:
      The key with the running loop's scope suffix removed, or the original
      value unchanged when not a string or outside a running event loop.
  """
  if not isinstance(session_key, str):
    return session_key
  try:
    loop = asyncio.get_running_loop()
  except RuntimeError:
    return session_key
  # `isinstance(session_key, str)` above ensures `_T` is `str` on this path.
  return cast(_T, session_key.removesuffix(f'@loop{id(loop)}'))


def call_with_session_key(
    method: Callable[..., _T],
    *args: Any,
    session_key: object = None,
    **kwargs: Any,
) -> _T:
  """Calls ``method``, forwarding ``session_key`` only when accepted.

  Existing fakes and subclasses that implement the older signatures without a
  ``session_key`` parameter keep working unchanged.

  Args:
      method: The callable to invoke.
      *args: Positional arguments forwarded to ``method``.
      session_key: Optional pool key to forward as a keyword argument when
        ``method`` accepts it.
      **kwargs: Additional keyword arguments forwarded to ``method``.

  Returns:
      The return value of ``method``.
  """
  if session_key is not None and _accepts_session_key(method, len(args)):
    return method(*args, session_key=session_key, **kwargs)
  return method(*args, **kwargs)


def _params_accept_session_key(
    params: Mapping[str, inspect.Parameter],
    num_positional: int = 0,
) -> bool:
  """Returns whether ``params`` accept ``session_key`` as a keyword arg."""
  positional_index = 0
  has_var_keyword = False
  for param in params.values():
    if param.name == 'session_key':
      if param.kind == inspect.Parameter.KEYWORD_ONLY:
        return True
      if param.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD:
        return positional_index >= num_positional
      # POSITIONAL_ONLY cannot be passed by keyword, though **kwargs may still
      # accept a keyword argument of the same name.
    if param.kind in (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    ):
      positional_index += 1
    elif param.kind == inspect.Parameter.VAR_KEYWORD:
      has_var_keyword = True
  return has_var_keyword


@functools.lru_cache(maxsize=64)
def _func_accepts_session_key(
    func: types.FunctionType,
    num_positional: int,
) -> bool:
  try:
    return _params_accept_session_key(
        inspect.signature(func).parameters, num_positional
    )
  except (TypeError, ValueError):
    return False


def _accepts_session_key(
    method: Callable[..., Any], num_positional: int = 0
) -> bool:
  """Returns whether ``method`` accepts a ``session_key`` keyword argument."""
  if isinstance(method, types.MethodType) and isinstance(
      method.__func__, types.FunctionType
  ):
    return _func_accepts_session_key(method.__func__, num_positional + 1)
  try:
    return _params_accept_session_key(
        inspect.signature(method).parameters, num_positional
    )
  except (TypeError, ValueError):
    return False
