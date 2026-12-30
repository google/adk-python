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

import asyncio
import functools
import types
from unittest import mock

from google.adk.tools.mcp_tool._session_key_utils import call_with_session_key
from google.adk.tools.mcp_tool._session_key_utils import strip_loop_scope
from google.adk.tools.mcp_tool.mcp_session_manager import MCPSessionManager
import pytest


class TestCallWithSessionKey:
  """Verifies backward-compatible session_key forwarding."""

  def test_forwards_session_key_when_accepted_and_non_none(self):
    """Forwards session_key when the callable accepts it as a keyword arg."""
    seen = []

    def fn(headers=None, *, session_key=None):
      seen.append((headers, session_key))
      return "ok"

    assert call_with_session_key(fn, {"a": "1"}, session_key="k1") == "ok"
    assert seen == [({"a": "1"}, "k1")]

  def test_omits_session_key_when_none(self):
    """Does not pass session_key when the value is None."""
    seen = []

    def fn(headers=None, **kwargs):
      seen.append((headers, kwargs))

    call_with_session_key(fn, {"a": "1"}, session_key=None)
    assert seen == [({"a": "1"}, {})]

  def test_omits_session_key_for_old_signature_methods_and_subclasses(self):
    """Omits session_key for bound subclass methods with the old signature."""

    class _LegacyManager(MCPSessionManager):

      def __init__(self):
        self.ended = []

      def _end_session_use(self, headers=None):
        self.ended.append(headers)

    mgr = _LegacyManager()
    call_with_session_key(
        mgr._end_session_use, {"a": "1"}, session_key="key@loop1"
    )
    assert mgr.ended == [{"a": "1"}]

  def test_omits_session_key_for_positional_only_parameter(self):
    """Omits session_key when positional-only and there is no **kwargs."""
    seen = []

    def fn(session_key=None, /):
      seen.append(session_key)

    call_with_session_key(fn, "pos", session_key="kw")
    assert seen == ["pos"]

  def test_forwards_session_key_for_positional_only_with_var_keyword(self):
    """Forwards session_key to **kwargs when session_key is positional-only."""
    seen = []

    def fn(session_key, /, **kwargs):
      seen.append((session_key, kwargs))

    call_with_session_key(fn, "pos", session_key="kw")
    assert seen == [("pos", {"session_key": "kw"})]

  def test_forwards_session_key_to_var_keyword_callable(self):
    """Forwards session_key when the callable accepts **kwargs."""
    seen = []

    def fn(headers=None, **kwargs):
      seen.append((headers, kwargs))

    call_with_session_key(fn, None, session_key="k2")
    assert seen == [(None, {"session_key": "k2"})]

  def test_handles_unhashable_method_type(self):
    """Falls back cleanly when MethodType wraps an unhashable callable."""
    seen = []

    class _UnhashableAccepting:
      __hash__ = None

      def __call__(self, target, headers=None, *, session_key=None):
        seen.append((target, headers, session_key))

    class _UnhashableLegacy:
      __hash__ = None

      def __call__(self, target, headers=None):
        seen.append((target, headers))

    target = object()
    accepting = types.MethodType(_UnhashableAccepting(), target)
    legacy = types.MethodType(_UnhashableLegacy(), target)

    call_with_session_key(accepting, {"a": "1"}, session_key="k1")
    call_with_session_key(legacy, {"b": "2"}, session_key="k2")
    assert seen == [(target, {"a": "1"}, "k1"), (target, {"b": "2"})]

  def test_omits_session_key_when_bound_first_arg_is_named_session_key(self):
    """Bound first parameter named session_key counts as already bound."""
    seen = []
    target = object()

    bound_plain = types.MethodType(
        lambda session_key, headers=None: seen.append((session_key, headers)),
        target,
    )
    bound_kwargs = types.MethodType(
        lambda session_key, headers=None, **kw: seen.append(
            (session_key, headers, kw)
        ),
        target,
    )

    call_with_session_key(bound_plain, session_key="k1")
    call_with_session_key(bound_plain, {"a": "1"}, session_key="k2")
    call_with_session_key(bound_kwargs, {"b": "2"}, session_key="k3")
    assert seen == [
        (target, None),
        (target, {"a": "1"}),
        (target, {"b": "2"}, {}),
    ]

  def test_omits_session_key_on_positional_collision(self):
    """Omits session_key when a positional arg already binds it."""
    seen_plain = []
    seen_kwargs = []

    def fn_plain(session_key=None):
      seen_plain.append(session_key)

    def fn_kwargs(session_key=None, **kwargs):
      seen_kwargs.append((session_key, kwargs))

    call_with_session_key(fn_plain, "pos", session_key="kw")
    call_with_session_key(fn_plain, session_key="kw")
    call_with_session_key(fn_kwargs, "pos", session_key="kw")
    assert seen_plain == ["pos", "kw"]
    assert seen_kwargs == [("pos", {})]

  def test_handles_create_autospec_methods(self):
    """Respects create_autospec signatures for both new and legacy managers."""

    class _LegacyApi:

      def _end_session_use(self, headers=None):
        del headers

    new_mock = mock.create_autospec(MCPSessionManager, instance=True)
    legacy_mock = mock.create_autospec(_LegacyApi, instance=True)

    call_with_session_key(
        new_mock._end_session_use, {"a": "1"}, session_key="k1"
    )
    call_with_session_key(
        legacy_mock._end_session_use, {"b": "2"}, session_key="k2"
    )

    new_mock._end_session_use.assert_called_once_with(
        {"a": "1"}, session_key="k1"
    )
    legacy_mock._end_session_use.assert_called_once_with({"b": "2"})

  def test_handles_staticmethod(self):
    """Forwards or omits session_key for @staticmethod callables."""
    seen = []

    class _Holder:

      @staticmethod
      def accepting(headers=None, *, session_key=None):
        seen.append(("accepting", headers, session_key))

      @staticmethod
      def legacy(headers=None):
        seen.append(("legacy", headers))

    holder = _Holder()
    call_with_session_key(holder.accepting, {"a": "1"}, session_key="k1")
    call_with_session_key(holder.legacy, {"b": "2"}, session_key="k2")
    assert seen == [("accepting", {"a": "1"}, "k1"), ("legacy", {"b": "2"})]

  def test_handles_functools_partial(self):
    """Inspects functools.partial signatures including bound positional args."""
    seen = []

    def accepting(prefix, headers=None, *, session_key=None):
      seen.append((prefix, headers, session_key))

    def legacy(prefix, headers=None):
      seen.append((prefix, headers))

    def pos_param(prefix, session_key=None):
      seen.append((prefix, session_key))

    call_with_session_key(
        functools.partial(accepting, "p1"), {"a": "1"}, session_key="k1"
    )
    call_with_session_key(
        functools.partial(legacy, "p2"), {"b": "2"}, session_key="k2"
    )
    call_with_session_key(
        functools.partial(pos_param, "p3"), "pos", session_key="k3"
    )
    call_with_session_key(functools.partial(pos_param, "p4"), session_key="k4")
    assert seen == [
        ("p1", {"a": "1"}, "k1"),
        ("p2", {"b": "2"}),
        ("p3", "pos"),
        ("p4", "k4"),
    ]


class TestStripLoopScope:
  """Verifies strip_loop_scope removes only the running loop's suffix."""

  def test_returns_unchanged_for_non_string_and_outside_loop(self):
    """Leaves non-strings and keys outside an event loop unchanged."""
    marker = object()
    assert strip_loop_scope(marker) is marker
    assert strip_loop_scope("session_abc@loop123") == "session_abc@loop123"

  @pytest.mark.asyncio
  async def test_strips_only_running_loop_suffix(self):
    """Strips the active loop's suffix while leaving other suffixes intact."""
    loop_id = id(asyncio.get_running_loop())
    assert strip_loop_scope(f"session_abc@loop{loop_id}") == "session_abc"
    assert (
        strip_loop_scope(f"session_abc@loop{loop_id + 1}")
        == f"session_abc@loop{loop_id + 1}"
    )
