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

"""Internal retry helpers for MCP session operations."""

from __future__ import annotations

import asyncio
import collections
from collections.abc import Callable
import functools
import logging
from typing import Any


def has_cancelled_error_context(
    exc: BaseException,
    *,
    idempotent: bool = False,
) -> bool:
  """Returns True if `exc` carries an `asyncio.CancelledError` in its chain.

  With `idempotent=False` (the default used by
  `mcp_session_manager.retry_on_errors`), both `__cause__` and `__context__`
  are walked unconditionally.

  With `idempotent=True` (used by `McpToolset.get_tools()` and
  `McpTool._create_session()`):
  - Ignores the internal `CancelledError` attached as `TimeoutError.__cause__`
    by Python 3.11+ `asyncio.wait_for()` and `asyncio.timeout()`.
  - Skips `__context__` when `__suppress_context__` is True (e.g.
    `anyio.TaskGroup.__aexit__()` raising `ExceptionGroup(...) from None`
    after cancelling sibling tasks, `asyncio.wait_for()`, or
    `asyncio.timeout()`).
  - Descends into `BaseExceptionGroup.exceptions` so a group wrapping a
    `CancelledError` or a member caused by one is not retried.

  Note that timeouts raised via `anyio.fail_after()` (`TimeoutError` with
  `__cause__=None` and an unsuppressed `CancelledError` `__context__`) remain
  unretried intentionally under both modes.

  Args:
    exc: Exception instance to inspect for cancellation context.
    idempotent: If True, apply the relaxed rules for idempotent MCP calls
      described above.
  """
  seen: set[int] = set()
  queue = collections.deque([exc])
  while queue:
    current = queue.popleft()
    if id(current) in seen:
      continue
    seen.add(id(current))
    if isinstance(current, asyncio.CancelledError):
      return True
    if idempotent and isinstance(current, BaseExceptionGroup):
      queue.extend(current.exceptions)
    if current.__cause__ is not None and not (
        idempotent
        and isinstance(current, TimeoutError)
        and isinstance(current.__cause__, asyncio.CancelledError)
    ):
      queue.append(current.__cause__)
    if current.__context__ is not None and (
        not idempotent or not current.__suppress_context__
    ):
      queue.append(current.__context__)
  return False


def make_retry_on_errors(
    *,
    retry_logger: logging.Logger,
    idempotent: bool = False,
) -> Callable[[Callable[..., Any]], Any]:
  """Builds a retry-once decorator for MCP calls on non-cancellation errors.

  Args:
    retry_logger: Logger used to record retry attempts.
    idempotent: If True, retry idempotent operations on `asyncio.wait_for()`
      and `asyncio.timeout()` timeouts and suppressed `CancelledError` contexts
      while inspecting `BaseExceptionGroup.exceptions`.

  Returns:
    A decorator that retries an async method once on non-cancellation errors.
  """

  # Return `Any` (matching `mcp_session_manager.retry_on_errors`) so subclasses
  # that narrow `get_tools()` to `list[McpTool]` keep type-checking cleanly.
  def decorator(func: Callable[..., Any]) -> Any:
    @functools.wraps(func)
    async def wrapper(self: Any, *args: Any, **kwargs: Any) -> Any:
      try:
        return await func(self, *args, **kwargs)
      except Exception as e:
        task = asyncio.current_task()
        if task is not None and task.cancelling() > 0:
          raise
        if has_cancelled_error_context(e, idempotent=idempotent):
          raise
        retry_logger.info("Retrying %s due to error: %s", func.__name__, e)
        return await func(self, *args, **kwargs)

    return wrapper

  return decorator
