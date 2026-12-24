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

"""Utilities for ADK context management.

This module is for ADK internal use only.
Please do not rely on the implementation details.
"""

from __future__ import annotations

from contextlib import aclosing
import inspect
from types import UnionType
from typing import Any
from typing import Callable
from typing import get_args
from typing import get_origin
from typing import TYPE_CHECKING
from typing import Union

from ._callable_utils import get_best_effort_type_hints
from ._callable_utils import lru_cache_allowing_unhashable

if TYPE_CHECKING:
  from ..agents.base_agent import BaseAgent
  from ..agents.readonly_context import ReadonlyContext
  from ..workflow._base_node import BaseNode

# Re-export aclosing for backward compatibility
Aclosing = aclosing


def _is_context_type(annotation: Any) -> bool:
  """Check if an annotation is the Context type.

  This checks if the annotation is exactly Context or a type alias of Context
  (e.g., ToolContext, CallbackContext). Also handles Optional[Context] types.

  Args:
    annotation: The type annotation to check.

  Returns:
    True if the annotation is the Context type, False otherwise.
  """
  from ..agents.context import Context

  if annotation is inspect.Parameter.empty:
    return False

  # Handle Optional[Context] and Union types (both Union[X, None] and X | None)
  origin = get_origin(annotation)
  if origin is Union or origin is UnionType:
    args = get_args(annotation)
    return any(
        _is_context_type(arg) for arg in args if not isinstance(arg, type(None))
    )

  # Check if it's exactly the Context type (or an alias like ToolContext)
  return annotation is Context


@lru_cache_allowing_unhashable(maxsize=1024)
def find_context_parameter(func: Callable[..., Any]) -> str | None:
  """Find the parameter name that has a Context type annotation.

  This function inspects the signature of a callable and returns the name
  of the first parameter that is annotated with Context or a type alias of
  Context (e.g., ToolContext, CallbackContext).

  Args:
    func: The callable to inspect.

  Returns:
    The parameter name if found, None otherwise.
  """
  if func is None:
    return None
  try:
    signature = inspect.signature(func)
  except (ValueError, TypeError):
    return None
  # Resolve string annotations (e.g., 'Context')
  try:
    type_hints = get_best_effort_type_hints(func)
  except Exception:
    # Type hint resolution can still fail on unusual callables or descriptors.
    # In such cases, fall back to inspecting parameter annotations directly.
    type_hints = {}

  for name, param in signature.parameters.items():
    annotation = type_hints.get(name, param.annotation)
    if _is_context_type(annotation):
      return name
  return None


def create_tool_listing_context(
    agent: BaseAgent | BaseNode | None = None,
) -> ReadonlyContext:
  """Creates a read-only context for listing tools outside an invocation.

  Metadata callers such as app-info, agent cards, and the agent graph list an
  agent's tools without a session. Toolsets that derive per-request headers
  from a `ReadonlyContext` still need one to run, so give them a context
  backed by an empty, unstored session instead of omitting the context.

  Args:
    agent: Agent whose tools are being listed, when known.

  Returns:
    A ReadonlyContext whose session has no id, user, or state.
  """
  # Imported here to avoid a circular import through agent modules.
  from ..agents.invocation_context import InvocationContext
  from ..agents.invocation_context import new_invocation_context_id
  from ..agents.readonly_context import ReadonlyContext
  from ..sessions.in_memory_session_service import InMemorySessionService
  from ..sessions.session import Session

  return ReadonlyContext(
      InvocationContext(
          session_service=InMemorySessionService(),
          invocation_id=new_invocation_context_id(),
          agent=agent,
          session=Session(id='', app_name='', user_id=''),
      )
  )
