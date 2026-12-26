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

"""Asserts that every async generator a scenario iterates is closed.

ADK's instrumentation stores state in contextvars, which raise "ContextVar was
created in a different Context" if a generator is left suspended, so every
iteration has to go through ``contextlib.aclosing``.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from collections.abc import Iterator
from contextlib import aclosing
from contextlib import contextmanager
import inspect
import sys
from types import CodeType
from typing import Any
import weakref


@contextmanager
def aclosing_wrapping_assertions() -> Iterator[None]:
  """Context manager that asserts every async generator is wrapped in ``aclosing``.

  Tracks generators entered via ``contextlib.aclosing`` in O(1) instead of
  scanning GC referrers. On exit the original ``aclosing`` methods and ``sys``
  async-gen hooks are restored.
  """
  prev_firstiter, prev_finalizer = sys.get_asyncgen_hooks()
  orig_aenter = aclosing.__aenter__
  orig_aexit = aclosing.__aexit__
  active: weakref.WeakKeyDictionary[AsyncGenerator[Any, Any], int] = (
      weakref.WeakKeyDictionary()
  )
  entered: weakref.WeakKeyDictionary[Any, AsyncGenerator[Any, Any]] = (
      weakref.WeakKeyDictionary()
  )

  async def tracked_aenter(self: Any) -> Any:
    thing = await orig_aenter(self)
    if not inspect.isasyncgen(thing):
      return thing
    entered[self] = thing
    active[thing] = active.get(thing, 0) + 1
    return thing

  async def tracked_aexit(self: Any, *exc_info: object) -> None:
    try:
      await orig_aexit(self, *exc_info)
    finally:
      thing = entered.pop(self, None)
      if thing is not None:
        count = active.get(thing, 0)
        if count <= 1:
          active.pop(thing, None)
        else:
          active[thing] = count - 1

  def wrapped_firstiter(coro: AsyncGenerator[object, object]):
    if _is_async_context_manager():
      if prev_firstiter:
        prev_firstiter(coro)
      return

    assert coro in active, _no_aclosing_assertion_error(coro)

    if prev_firstiter:
      prev_firstiter(coro)

  aclosing.__aenter__ = tracked_aenter  # type: ignore[method-assign,assignment]
  aclosing.__aexit__ = tracked_aexit  # type: ignore[method-assign,assignment]
  sys.set_asyncgen_hooks(wrapped_firstiter, prev_finalizer)
  try:
    yield
  finally:
    sys.set_asyncgen_hooks(prev_firstiter, prev_finalizer)
    aclosing.__aenter__ = orig_aenter  # type: ignore[method-assign]
    aclosing.__aexit__ = orig_aexit  # type: ignore[method-assign]


def _no_aclosing_assertion_error(coro: AsyncGenerator[object, object]) -> str:
  first_iter_loc = ""
  definition_loc = ""

  if (f := inspect.currentframe()) and (f := f.f_back) and (f := f.f_back):
    first_iter_loc = f'file "{f.f_code.co_filename}" line "{f.f_lineno}"'
  if (ag_code := getattr(coro, "ag_code", None)) and isinstance(
      ag_code, CodeType
  ):
    definition_loc = (
        f'file "{ag_code.co_filename}" line "{ag_code.co_firstlineno}"'
    )

  header_str = f'Async generator "{coro.__name__}" is not wrapped in aclosing'
  first_iter_str = (
      f"first iterated in {first_iter_loc}" if first_iter_loc else ""
  )
  definition_str = f"defined in {definition_loc}" if definition_loc else ""
  instruction_str = """
Wrap the iteration in the following code snippet before iterating:

async with contextlib.aclosing(...) as agen:
  async for ... as agen:
     ...
"""

  return "\n".join(
      part
      for part in [
          header_str,
          first_iter_str,
          definition_str,
          instruction_str,
      ]
      if part
  )


def _is_async_context_manager() -> bool:
  """Checks if this function was invoked by contextlib.asynccontextmanager."""
  frame = inspect.currentframe()
  while frame:
    if (
        frame.f_code.co_name == "__aenter__"
        and "contextlib" in frame.f_code.co_filename
    ):
      return True
    frame = frame.f_back
  return False
