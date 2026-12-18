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

"""PEP 562 support for packages that re-export heavyweight submodules."""

from __future__ import annotations

from collections.abc import Callable
from collections.abc import Mapping
import importlib
import importlib.util
import sys
from typing import Any


def accessors(
    module_globals: dict[str, Any],
    members: Mapping[str, str],
) -> tuple[Callable[[str], Any], Callable[[], list[str]]]:
  """Builds a package's ``__getattr__`` and ``__dir__``.

  Args:
    module_globals: The calling package's ``globals()``. Resolved members are
      written back into it, so each submodule is imported at most once.
    members: Exported name to the relative module that defines it.
  """
  package: str = module_globals['__name__']

  def module_getattr(name: str) -> Any:
    if name in members:
      module = importlib.import_module(members[name], package)
      value = getattr(module, name)
      module_globals[name] = value
      return value

    # Protocol probes ask for dunders that a package never resolves lazily,
    # and a failed import is not cached, so answering them here would repeat
    # the whole finder walk on every copy, pickle or introspection call.
    if name.startswith('__') and name.endswith('__'):
      raise AttributeError(f'module {package!r} has no attribute {name!r}')

    # Importing a subpackage eagerly used to bind it on its parent, so
    # ``package.subpackage`` resolved without importing it by name first.
    # Resolve it on demand to keep that working, which the import system
    # then caches by binding the submodule on this package.
    submodule = f'{package}.{name}'
    try:
      return importlib.import_module(submodule)
    except ModuleNotFoundError as error:
      # Anything missing deeper than this name is a real dependency error and
      # has to keep its own message rather than becoming a typo report.
      if error.name != submodule:
        raise
      raise AttributeError(
          f'module {package!r} has no attribute {name!r}'
      ) from None

  def module_dir() -> list[str]:
    return sorted(set(module_globals) | set(module_globals.get('__all__', ())))

  return module_getattr, module_dir


def exported_dir(
    module_globals: dict[str, Any],
    requires: Mapping[str, str] | None = None,
) -> list[str]:
  """Builds a hand-written package ``__dir__``, hiding lazy exports from freezegun.

  ``freezegun`` calls ``getattr()`` on every name in ``dir(module)`` while
  ``datetime`` is patched. A lazy export listed there gets imported under
  ``FakeDatetime``, and ``anthropic``'s pydantic models then fail to build,
  so ``freeze_time()`` raises. ``google.adk.plugins`` keeps the same guard.

  ``help()`` and ``inspect.getmembers()`` also ``getattr()`` every listed
  name and skip only ``AttributeError``, so a lazy export whose optional
  dependency is not installed is left out: listing it would turn their
  ``ImportError`` into a failure of the whole call. ``find_spec`` checks for
  the dependency without importing it.

  Call it directly from the package's ``__dir__``: it reads the frame that
  called ``dir()``.

  Args:
    module_globals: The calling package's ``globals()``.
    requires: Lazy export to the top-level module it cannot be imported
      without, for exports that need an optional dependency.
  """
  caller = sys._getframe(2).f_globals.get('__name__', '')
  if caller == 'freezegun' or caller.startswith('freezegun.'):
    return sorted(module_globals)
  names = set(module_globals) | set(module_globals.get('__all__', ()))
  for name, module in (requires or {}).items():
    if name not in module_globals and not is_available(module):
      names.discard(name)
  return sorted(names)


def is_available(module: str) -> bool:
  """Reports whether ``module`` can be imported, without importing it."""
  try:
    return importlib.util.find_spec(module) is not None
  except ValueError:
    # Already in sys.modules with no __spec__, as a test stub such as
    # types.ModuleType() or MagicMock() is. Importing the export from a stub
    # still fails, so leave it out, as dir() did before these packages had
    # a __dir__.
    return False
