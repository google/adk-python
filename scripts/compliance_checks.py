#!/usr/bin/env python3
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

"""Runs compliance checks on ADK source files.

This script is used as a pre-commit hook and in CI to enforce coding standards.
"""

import argparse
import ast
import os
import pathlib
import re
import sys

# Legacy files that still hardcode a non-mTLS googleapis.com endpoint. A file
# belongs here only while it would fail the mTLS check; once it passes on its
# own, drop its entry so the check applies again. Do not add new files to this
# list. All new code must support mTLS.
_EXCLUDED_FROM_MTLS = {
    'contributing/samples/environment_and_skills/e2b_environment/agent.py',
    'contributing/samples/integrations/gcp_auth/agent.py',
    'contributing/samples/integrations/integration_connector_euc_agent/agent.py',
    'contributing/samples/integrations/oauth_calendar_agent/agent.py',
    'contributing/samples/mcp/mcp_service_account_agent/agent.py',
    'contributing/samples/models/interactions_api/main.py',
    'contributing/samples/multimodal/static_non_text_content/agent.py',
    'src/google/adk/auth/auth_credential.py',
    'src/google/adk/integrations/bigquery/metadata_tool.py',
    'src/google/adk/tools/_google_credentials.py',
    'src/google/adk/tools/apihub_tool/clients/apihub_client.py',
    'src/google/adk/tools/google_api_tool/google_api_toolset.py',
    'tests/unittests/auth/test_credential_manager.py',
    'tests/unittests/flows/llm_flows/tools/test_functions_request_euc.py',
    'tests/unittests/tools/application_integration_tool/test_application_integration_toolset.py',
    'tests/unittests/tools/data_agent/test_data_agent_tool.py',
    'tests/unittests/tools/google_api_tool/test_docs_batchupdate.py',
    'tests/unittests/tools/openapi_tool/auth/credential_exchangers/test_service_account_exchanger.py',
    'tests/unittests/tools/openapi_tool/openapi_spec_parser/test_openapi_toolset.py',
    'tests/unittests/tools/test_base_google_credentials_manager.py',
    'tests/unittests/workflow/utils/test_workflow_hitl_utils.py',
}

# The legacy label-only decorator modules. google.adk.a2a.experimental builds
# a2a_experimental on google.adk.utils.feature_decorator.
_LEGACY_FEATURE_DECORATOR_MODULES = frozenset({
    'google.adk.a2a.experimental',
    'google.adk.utils.feature_decorator',
})

# Files that still import one of the legacy label-only decorator modules. A
# file belongs here only while it still imports one; once its units graduate
# or move to a FeatureName, drop its entry so the check applies again. Do not
# add new files to this list. New code gates features with the decorators in
# google.adk.features.
_LEGACY_FEATURE_DECORATOR_USERS = {
    'src/google/adk/a2a/experimental.py',
    'src/google/adk/optimization/gepa_root_agent_optimizer.py',
    'src/google/adk/optimization/gepa_root_agent_prompt_optimizer.py',
}

# google.adk.utils.feature_decorator itself and the legacy modules' own tests,
# which are not users of the decorators.
_LEGACY_FEATURE_DECORATOR_HOME = {
    'src/google/adk/utils/feature_decorator.py',
    'tests/unittests/a2a/test_experimental.py',
    'tests/unittests/utils/test_feature_decorator.py',
}

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]

# Imports of another ADK module's private (`_`-prefixed) name that predate the
# private-name check, one `<file>: <module>.<name>` per line. A line belongs
# there only while its import still exists; the change that renames the helper
# or drops the import deletes it. Do not add new imports to the list.
_PRIVATE_NAME_IMPORT_ALLOWLIST = (
    _REPO_ROOT / 'scripts' / 'private_name_import_allowlist.txt'
)


def check_logger(content: str) -> bool:
  # Forbidden: getLogger(__name__) without the 'google_adk.' prefix.
  pattern = re.compile(r'logger\s*=\s*logging\.getLogger\(__name__\)')
  return not pattern.search(content)


def check_future_annotations(content: str, filename: str) -> bool:
  # Exclude: __init__.py, version.py, tests/, contributing/samples/
  if (
      filename.endswith('__init__.py')
      or filename.endswith('version.py')
      or 'tests/' in filename
      or 'contributing/samples/' in filename
  ):
    return True
  return 'from __future__ import annotations' in content


def check_cli_import(content: str, filename: str) -> bool:
  # Exclude: cli/, apihub_toolset.py, tests/, contributing/samples/
  if (
      'cli/' in filename
      or filename.endswith('apihub_toolset.py')
      or 'tests/' in filename
      or 'contributing/samples/' in filename
  ):
    return True
  # Pattern: ^from.*\bcli\b.*import.*$ (multiline)
  pattern = re.compile(r'^from.*\bcli\b.*import.*$', re.MULTILINE)
  return not pattern.search(content)


# An internal shortlink resolves for nobody reading this repository. Anchored
# so that a public URL with a '/go/' path segment, or a Go file name, is not
# mistaken for one.
_INTERNAL_LINK_RE = re.compile(r'(?<![/.\w])go/[a-z0-9][-a-z0-9_]*')


def check_internal_links(content: str) -> bool:
  return not _INTERNAL_LINK_RE.search(content)


def check_mtls(content: str, filename: str) -> bool:
  if filename in _EXCLUDED_FROM_MTLS:
    return True
  urls = re.findall(
      r'https?://[a-zA-Z0-9.-]+\.googleapis\.com[^"\'\s]*', content
  )
  non_scope_urls = [
      url
      for url in urls
      if not re.match(r'https?://www\.googleapis\.com/auth(/|$)', url)
  ]
  if non_scope_urls:
    return '.mtls.googleapis.com' in content
  return True


def _package_of(filename: str) -> list[str] | None:
  """The dotted package a file under src/ belongs to, as a list of names.

  Returns None for files outside src/, whose relative imports cannot reach
  google.adk.
  """
  parts = pathlib.PurePosixPath(filename).parts
  for i in range(len(parts) - 1):
    if parts[i] == 'src' and parts[i + 1] == 'google':
      # A module and an __init__.py both resolve relative imports against the
      # directory they sit in.
      return list(parts[i + 1 : -1])
  return None


def _resolve_import_from(node: ast.ImportFrom, filename: str) -> str | None:
  """The absolute module a `from ... import` statement imports from."""
  if not node.level:
    return node.module
  package = _package_of(filename)
  if package is None or node.level - 1 > len(package):
    return None
  base = package[: len(package) - (node.level - 1)]
  return '.'.join(base + ([node.module] if node.module else []))


def _imports_legacy_feature_decorator(content: str, filename: str) -> bool:
  """Reports whether a file imports a legacy label-only decorator module.

  Those are google.adk.utils.feature_decorator and google.adk.a2a.experimental.
  Relative imports are resolved against the file's package, so
  `from .feature_decorator import experimental` inside src/google/adk/utils/
  counts as well as the absolute and parenthesized spellings.
  """
  try:
    tree = ast.parse(content)
  except SyntaxError:
    # The formatter and the type checker both report syntax errors already.
    return False
  for node in ast.walk(tree):
    if isinstance(node, ast.Import):
      if any(
          alias.name == module or alias.name.startswith(module + '.')
          for alias in node.names
          for module in _LEGACY_FEATURE_DECORATOR_MODULES
      ):
        return True
    elif isinstance(node, ast.ImportFrom):
      module = _resolve_import_from(node, filename)
      if module is None:
        continue
      if module in _LEGACY_FEATURE_DECORATOR_MODULES or any(
          f'{module}.{alias.name}' in _LEGACY_FEATURE_DECORATOR_MODULES
          for alias in node.names
      ):
        return True
  return False


def check_legacy_feature_decorator_import(content: str, filename: str) -> bool:
  """Reports whether a file stays off the legacy feature decorators.

  The decorators in google.adk.utils.feature_decorator share their names with
  the registry-backed ones in google.adk.features but take a message instead
  of a FeatureName, so importing the wrong one compiles and quietly leaves the
  unit ungated. google.adk.a2a.experimental builds a2a_experimental on the same
  module, for A2A code that has since graduated.
  """
  if (
      filename in _LEGACY_FEATURE_DECORATOR_USERS
      or filename in _LEGACY_FEATURE_DECORATOR_HOME
  ):
    return True
  return not _imports_legacy_feature_decorator(content, filename)


def _is_private_name(name: str) -> bool:
  """Whether a name is private by the leading-underscore convention."""
  return name.startswith('_') and not (
      name.startswith('__') and name.endswith('__')
  )


def _source_location(filename: str) -> tuple[pathlib.Path, str] | None:
  """Locates a file under src/google/.

  Args:
    filename: The file's path, relative to the repository root or absolute.

  Returns:
    The src/ directory the file sits in, resolved against the repository root
    when the path is relative, and the file's path starting at src/. None for
    files outside src/.
  """
  parts = pathlib.PurePosixPath(filename).parts
  for i in range(len(parts) - 1):
    if parts[i] == 'src' and parts[i + 1] == 'google':
      src_dir = pathlib.Path(*parts[: i + 1])
      if not src_dir.is_absolute():
        src_dir = _REPO_ROOT / src_dir
      return src_dir, str(pathlib.PurePosixPath(*parts[i:]))
  return None


def _is_module(src_dir: pathlib.Path, dotted: str) -> bool:
  """Whether a dotted name is a module or package under src_dir."""
  path = src_dir.joinpath(*dotted.split('.'))
  return (
      path.with_name(path.name + '.py').is_file()
      or (path / '__init__.py').is_file()
  )


def find_private_name_imports(
    content: str, filename: str
) -> list[tuple[int, str]]:
  """Finds imports of another ADK module's private names.

  A leading underscore keeps a name inside the module that defines it. A
  helper that other ADK modules need drops the underscore instead, and stays
  internal by living in a `_` module that no __init__.py exports. Importing a
  private module, as in `from . import _lazy`, is fine.

  Files outside src/ are not checked, because tests may import the private
  names of the module under test.

  Args:
    content: The file's source.
    filename: The file's path, which places its relative imports.

  Returns:
    One (line number, `module.name`) pair per private name imported, sorted.
  """
  location = _source_location(filename)
  if location is None:
    return []
  src_dir, _ = location
  try:
    tree = ast.parse(content)
  except SyntaxError:
    # The formatter and the type checker both report syntax errors already.
    return []
  found: list[tuple[int, str]] = []
  for node in ast.walk(tree):
    if not isinstance(node, ast.ImportFrom):
      continue
    module = _resolve_import_from(node, filename) or ''
    if module != 'google.adk' and not module.startswith('google.adk.'):
      continue
    for alias in node.names:
      dotted = f'{module}.{alias.name}'
      if _is_private_name(alias.name) and not _is_module(src_dir, dotted):
        found.append((node.lineno, dotted))
  return sorted(found)


def _load_private_name_import_allowlist() -> dict[str, set[str]]:
  """Maps each allowlisted file to the private names it may still import."""
  allowlist: dict[str, set[str]] = {}
  text = _PRIVATE_NAME_IMPORT_ALLOWLIST.read_text(encoding='utf-8')
  for line in text.splitlines():
    line = line.split('#', 1)[0].strip()
    if not line:
      continue
    path, _, name = line.partition(': ')
    allowlist.setdefault(path, set()).add(name.strip())
  return allowlist


def check_private_name_imports(
    content: str,
    filename: str,
    allowlist: dict[str, set[str]] | None = None,
) -> tuple[list[tuple[int, str]], list[str]]:
  """Checks one file's imports of other ADK modules' private names.

  Args:
    content: The file's source.
    filename: The file's path.
    allowlist: The parsed allowlist; read from disk when not given.

  Returns:
    The imports the allowlist does not cover, as (line number, `module.name`)
    pairs, and the allowlist entries for this file that no longer match an
    import. Reporting stale entries is what keeps the allowlist shrinking.
  """
  location = _source_location(filename)
  if location is None:
    return [], []
  _, path = location
  if allowlist is None:
    allowlist = _load_private_name_import_allowlist()
  allowed = allowlist.get(path, set())
  found = find_private_name_imports(content, filename)
  unlisted = [(lineno, name) for lineno, name in found if name not in allowed]
  stale = sorted(allowed - {name for _, name in found})
  return unlisted, stale


# Methods on a FastAPI app or router that register a request handler.
_ROUTE_DECORATOR_METHODS = frozenset({
    'api_route',
    'delete',
    'get',
    'head',
    'options',
    'patch',
    'post',
    'put',
    'trace',
    'websocket',
    'websocket_route',
})


def _is_route_decorator(node: ast.expr) -> bool:
  """Reports whether a decorator registers a FastAPI route."""
  if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
    return False
  if node.func.attr not in _ROUTE_DECORATOR_METHODS:
    return False
  # A routing decorator always takes the path as its first argument. Requiring
  # one keeps unrelated calls such as @cache.get('key') out of the check.
  return (
      bool(node.args)
      and isinstance(node.args[0], ast.Constant)
      and isinstance(node.args[0].value, str)
      and node.args[0].value.startswith('/')
  )


def _decorator_label(node: ast.expr) -> str:
  """The dotted name of a decorator, without its arguments."""
  return ast.unparse(node.func if isinstance(node, ast.Call) else node)


def check_route_decorator_order(content: str) -> list[tuple[int, str]]:
  """Finds decorators stacked above a FastAPI routing decorator.

  Decorators apply bottom-up, and a routing decorator registers the handler it
  receives and then returns it unchanged. Anything above one therefore wraps a
  function the route no longer refers to, so it never runs for a request. A
  guard written that way is silently absent.

  Returns:
    One (line number, decorator name) pair per offending decorator.
  """
  try:
    tree = ast.parse(content)
  except SyntaxError:
    # The formatter and the type checker both report syntax errors already.
    return []

  offenders: list[tuple[int, str]] = []
  for node in ast.walk(tree):
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
      continue
    route_index = next(
        (
            i
            for i, decorator in enumerate(node.decorator_list)
            if _is_route_decorator(decorator)
        ),
        None,
    )
    if route_index is None:
      continue
    offenders.extend(
        (decorator.lineno, _decorator_label(decorator))
        for decorator in node.decorator_list[:route_index]
    )
  return offenders


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('files', nargs='*', help='Files to check')
  args = parser.parse_args()

  failed = False
  private_name_allowlist = _load_private_name_import_allowlist()
  for f in args.files:
    # Skip directories if they are passed accidentally
    if not os.path.isfile(f):
      continue
    try:
      with open(f, 'r', encoding='utf-8') as file:
        content = file.read()
    except Exception as e:  # pylint: disable=broad-except
      print(f'Error reading {f}: {e}')
      continue

    # Run checks
    if not check_logger(content):
      print(
          f"❌ {f}: Found forbidden use of 'logger ="
          " logging.getLogger(__name__)'. Please use 'logger ="
          ' logging.getLogger("google_adk." + __name__)\' instead.'
      )
      failed = True

    if not check_future_annotations(content, f):
      print(f"❌ {f}: Missing 'from __future__ import annotations'.")
      failed = True

    if not check_cli_import(content, f):
      print(
          f'❌ {f}: Do not import from the cli package outside of the cli'
          ' package.'
      )
      failed = True

    if not check_mtls(content, f):
      print(
          f'❌ {f}: Found hardcoded googleapis.com endpoints without mTLS'
          ' support.'
      )
      failed = True

    if not check_internal_links(content):
      print(
          f'❌ {f}: Found an internal shortlink, which resolves for nobody'
          ' reading this repository. Say what it says in plain words instead.'
      )
      failed = True

    if not check_legacy_feature_decorator_import(content, f):
      print(
          f'❌ {f}: Imports a legacy label-only decorator module'
          ' (google.adk.utils.feature_decorator or'
          ' google.adk.a2a.experimental). Gate new features with the'
          ' decorators in google.adk.features, which take a FeatureName.'
      )
      failed = True

    for lineno, decorator in check_route_decorator_order(content):
      print(
          f'❌ {f}:{lineno}: @{decorator} sits above a FastAPI routing'
          ' decorator, so it never runs for a request. Move the routing'
          ' decorator to the top of the stack.'
      )
      failed = True

    unlisted, stale = check_private_name_imports(
        content, f, private_name_allowlist
    )
    for lineno, name in unlisted:
      print(
          f'❌ {f}:{lineno}: Imports {name}, which is private to its module.'
          ' If other ADK modules need it, drop the leading underscore where'
          ' it is defined. It stays internal while its module is a `_` file'
          ' that no __init__.py exports. See'
          ' .agents/skills/adk-style/references/visibility.md.'
      )
      failed = True
    for name in stale:
      print(
          f'❌ {f}: No longer imports {name}. Delete its line from'
          f' scripts/{_PRIVATE_NAME_IMPORT_ALLOWLIST.name}.'
      )
      failed = True

  if failed:
    sys.exit(1)
  sys.exit(0)


if __name__ == '__main__':
  main()
