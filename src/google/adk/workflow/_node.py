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

"""A wrapper class and @node decorator for creating workflow nodes."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from collections.abc import Callable
from collections.abc import Iterator
from collections.abc import Mapping
import contextlib
from typing import Any
from typing import Literal
from typing import overload
from typing import TYPE_CHECKING
from typing import TypeVar

from pydantic import Field
from pydantic import model_validator
from pydantic import PrivateAttr
from typing_extensions import override

from . import _base_node as base_node
from . import _function_node as function_node
from . import _graph as definitions
from . import _parallel_worker as parallel_worker_lib
from ._errors import WorkflowConfigurationError
from ._errors import WorkflowInvariantError
from ._retry_config import RetryConfig
from .utils import _workflow_graph_utils as workflow_graph_utils

if TYPE_CHECKING:
  from ..agents.context import Context
  from ..auth.auth_tool import AuthConfig

T = TypeVar('T', bound=Callable[..., Any])


@overload
def node(
    *,
    name: str | None = None,
    rerun_on_resume: bool | None = None,
    retry_config: RetryConfig | None = None,
    timeout: float | None = None,
    parallel_worker: bool = False,
    max_parallel_workers: int | None = None,
    auth_config: AuthConfig | None = None,
    require_confirmation: bool | Callable[..., bool] | None = None,
    parameter_binding: Literal['state', 'node_input'] = 'state',
) -> Callable[
    [T], function_node.FunctionNode | parallel_worker_lib._ParallelWorker
]:
  ...


@overload
def node(
    node_like: definitions.NodeLike,
    *,
    name: str | None = None,
    rerun_on_resume: bool | None = None,
    retry_config: RetryConfig | None = None,
    timeout: float | None = None,
    parallel_worker: bool = False,
    max_parallel_workers: int | None = None,
    auth_config: AuthConfig | None = None,
    require_confirmation: bool | Callable[..., bool] | None = None,
    parameter_binding: Literal['state', 'node_input'] = 'state',
) -> base_node.BaseNode:
  ...


def node(
    node_like: definitions.NodeLike | None = None,
    *,
    name: str | None = None,
    rerun_on_resume: bool | None = None,
    retry_config: RetryConfig | None = None,
    timeout: float | None = None,
    parallel_worker: bool = False,
    max_parallel_workers: int | None = None,
    auth_config: AuthConfig | None = None,
    require_confirmation: bool | Callable[..., bool] | None = None,
    parameter_binding: Literal['state', 'node_input'] = 'state',
) -> Any:
  """Decorator or function to wrap a NodeLike in a node or override its properties.

  This can be used as a decorator on a function:
  @node
  async def my_func(): ...

  @node()
  async def my_func2(): ...

  @node(name='my_node', rerun_on_resume=True)
  async def my_func3(): ...

  @node(require_confirmation=True)
  def remove_file(): ...

  Or as a function on a NodeLike:
  my_node = node(my_func, name='other_name')

  Args:
    node_like: The item to be wrapped as a node. Can be a BaseNode, BaseAgent,
      BaseTool, or callable.
    name: If provided, overrides the name of the wrapped node.
    rerun_on_resume: If provided, overrides the rerun_on_resume property of the
      wrapped node.
    retry_config: If provided, overrides the retry_config property of the
      wrapped node.
    timeout: If provided, overrides the timeout property of the wrapped node.
    parallel_worker: If True, wraps the node in a _ParallelWorker.
    auth_config: If provided, the framework requests user authentication before
      running the node. Requires rerun_on_resume=True.
    require_confirmation: If provided, requests user confirmation before running
      the node. Can be a boolean or a callable predicate returning a boolean.
      Automatically enables rerun_on_resume=True when not explicitly set.
    parameter_binding: How function parameters are bound. ``'state'`` (default)
      binds parameters from ``ctx.state``. ``'node_input'`` binds parameters
      from ``node_input`` dict and infers ``input_schema`` / ``output_schema``
      from the function signature (used when the node acts as an agent's tool).

  Returns:
    If used as a decorator factory (@node() or @node(...)), returns a decorator.
    If used as a decorator (@node) or function (node(node_like, ...)), returns
    a BaseNode instance.

  Raises:
    WorkflowConfigurationError: If max_parallel_workers is set without
      parallel_worker=True, or is less than 1.
  """

  if max_parallel_workers is not None:
    if not parallel_worker:
      raise WorkflowConfigurationError(
          'max_parallel_workers can only be set when parallel_worker is True.'
      )
    if max_parallel_workers < 1:
      raise WorkflowConfigurationError(
          'max_parallel_workers must be greater than or equal to 1.'
      )

  if node_like is None:
    # If no node_like is provided, return a decorator factory.
    return lambda func: node(
        func,
        name=name,
        rerun_on_resume=rerun_on_resume,
        retry_config=retry_config,
        timeout=timeout,
        parallel_worker=parallel_worker,
        max_parallel_workers=max_parallel_workers,
        auth_config=auth_config,
        require_confirmation=require_confirmation,
        parameter_binding=parameter_binding,
    )

  built_node = workflow_graph_utils.build_node(
      node_like,
      name=name,
      rerun_on_resume=rerun_on_resume,
      retry_config=retry_config,
      timeout=timeout,
      auth_config=auth_config,
      require_confirmation=require_confirmation,
      parameter_binding=parameter_binding,
  )
  if parallel_worker:
    return parallel_worker_lib._ParallelWorker(
        node=built_node, max_parallel_workers=max_parallel_workers
    )
  return built_node


class Node(base_node.BaseNode):
  """A node class designed for subclassing.

  Subclasses can directly benefit from advanced flags like parallel_worker
  by implementing the run_node_impl() method.

  Attributes:
    parallel_worker: Whether to run this node once per item of a list input.
    max_parallel_workers: The maximum number of items to run at once. None is
      not an unset value waiting to be filled in later: it means no limit on
      concurrency, so the field stays optional.
  """

  parallel_worker: bool = Field(default=False, frozen=True)
  max_parallel_workers: int | None = Field(default=None, frozen=True)
  # None until _configure_parallel_worker runs, and set there only when
  # parallel_worker is enabled. A node that is not a parallel worker never has
  # an inner node, so this cannot be made required.
  _inner_node: parallel_worker_lib._ParallelWorker | None = PrivateAttr(
      default=None
  )
  # Preserves the per-item rerun_on_resume value before parallel_worker mode
  # sets it to True on the outer node.
  _item_rerun_on_resume: bool = PrivateAttr(default=False)

  @model_validator(mode='after')
  def _validate_parallel_worker_config(self) -> Node:
    if self.max_parallel_workers is not None:
      if not self.parallel_worker:
        raise WorkflowConfigurationError(
            'max_parallel_workers can only be set when parallel_worker is True.'
        )
      if self.max_parallel_workers < 1:
        raise WorkflowConfigurationError(
            'max_parallel_workers must be greater than or equal to 1.'
        )
    return self

  def _configure_parallel_worker(self) -> None:
    self._item_rerun_on_resume = self.rerun_on_resume
    self._inner_node = None
    if not self.parallel_worker:
      return
    # Wrap a clone of the current node in a _ParallelWorker, disabling
    # parallel_worker on the clone to avoid infinite recursion when its run()
    # method is called while preserving subclass identity and behavior.
    worker_node = self.model_copy(
        update={
            'parallel_worker': False,
            'max_parallel_workers': None,
        }
    )
    self._inner_node = parallel_worker_lib._ParallelWorker(
        node=worker_node,
        max_parallel_workers=self.max_parallel_workers,
    )
    # Synchronize rerun_on_resume with the inner node without marking an unset
    # field as explicitly set on the outer model.
    self.__dict__['rerun_on_resume'] = self._inner_node.rerun_on_resume

  def model_post_init(self, __context: Any) -> None:
    super().model_post_init(__context)
    self._configure_parallel_worker()

  @override
  def model_copy(
      self, *, update: Mapping[str, Any] | None = None, deep: bool = False
  ) -> Node:
    """Clones the node with updated fields."""
    resolved_update: dict[str, Any] = dict(update) if update is not None else {}
    clear_rerun_set = (
        'rerun_on_resume' not in self.model_fields_set
        and 'rerun_on_resume' not in resolved_update
    )
    if 'rerun_on_resume' not in resolved_update:
      resolved_update['rerun_on_resume'] = (
          self._item_rerun_on_resume
          if self.parallel_worker
          else self.rerun_on_resume
      )
    copied = super().model_copy(update=resolved_update, deep=deep)
    if clear_rerun_set:
      copied.model_fields_set.discard('rerun_on_resume')
    copied._configure_parallel_worker()
    return copied

  @override
  def _iter_static_children(self) -> Iterator[base_node.BaseNode]:
    """Yields the inner node if configured as a parallel worker."""
    if self._inner_node is not None:
      yield self._inner_node

  async def run_node_impl(
      self, *, ctx: Context, node_input: Any
  ) -> AsyncGenerator[Any, None]:
    """Implement this method when designing a child class that inherits from Node.

    Subclasses can directly benefit from advanced flags like parallel_worker
    by providing their custom execution logic here.
    """
    raise NotImplementedError('run_node_impl must be implemented.')
    yield

  @override
  async def _run_impl(
      self, *, ctx: Context, node_input: Any
  ) -> AsyncGenerator[Any, None]:
    """Dispatches to run_node_impl() or parallel_worker inner node."""
    if self.parallel_worker:
      if self._inner_node is None:
        raise WorkflowInvariantError(
            'inner_node is not initialized for parallel worker.'
        )
      agen = self._inner_node.run(ctx=ctx, node_input=node_input)
    else:
      agen = self.run_node_impl(ctx=ctx, node_input=node_input)
    async with contextlib.aclosing(agen) as agen:
      async for output in agen:
        yield output
