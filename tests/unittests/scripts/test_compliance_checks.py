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

import os
import pathlib

import pytest

from scripts import compliance_checks

# A filename that is not in the exclusion list, so check_mtls runs the real
# check instead of short-circuiting on the exclusion.
_UNEXCLUDED_NAME = 'unexcluded.py'

_REPO_ROOT = pathlib.Path(compliance_checks.__file__).resolve().parents[1]


def test_check_mtls_ignores_oauth_scope() -> None:
  content = 'scope = "https://www.googleapis.com/auth/cloud-platform"\n'
  assert compliance_checks.check_mtls(content, 'test_file.py') is True


def test_check_mtls_detects_missing_mtls() -> None:
  content = 'endpoint = "https://storage.googleapis.com"\n'
  assert compliance_checks.check_mtls(content, 'test_file.py') is False


def test_check_mtls_passes_with_mtls() -> None:
  content = (
      'endpoint = "https://storage.googleapis.com"\n'
      'mtls_endpoint = "https://storage.mtls.googleapis.com"\n'
  )
  assert compliance_checks.check_mtls(content, 'test_file.py') is True


def test_mtls_exclusions_are_all_still_needed() -> None:
  assert _UNEXCLUDED_NAME not in compliance_checks._EXCLUDED_FROM_MTLS
  redundant: list[str] = []
  for path in sorted(compliance_checks._EXCLUDED_FROM_MTLS):
    source = _REPO_ROOT / path
    if not source.is_file():
      continue
    content = source.read_text(encoding='utf-8')
    if compliance_checks.check_mtls(content, _UNEXCLUDED_NAME):
      redundant.append(path)
  assert not redundant, (
      'These files pass the mTLS check on their own; drop them from'
      f' _EXCLUDED_FROM_MTLS: {redundant}'
  )


# Assembled rather than written out, so that this file does not trip the very
# check it is testing.
_INTERNAL_LINK = 'go' + '/some-design-doc'


def test_check_internal_links_detects_a_shortlink() -> None:
  content = f'# lives in the experimental namespace of {_INTERNAL_LINK}\n'
  assert not compliance_checks.check_internal_links(content)


def test_check_internal_links_allows_a_public_url_with_a_go_path() -> None:
  content = 'url = "https://example.com/go/somewhere"\n'
  assert compliance_checks.check_internal_links(content)


def test_check_internal_links_allows_a_go_file_name() -> None:
  content = 'path = "internal/registry.go/../main.go"\n'
  assert compliance_checks.check_internal_links(content)


def _shipped_source_files() -> list[pathlib.Path]:
  """Every .py file under src/, following symlinked directories.

  Path.rglob does not descend into symlinked directories before Python 3.13,
  and some checkouts lay out src/google/adk as one symlink per subpackage.
  Such a checkout can also hold files that are never released, so a failure
  that only names one of those is not a release blocker.
  """
  found: list[pathlib.Path] = []
  for directory, _, filenames in os.walk(_REPO_ROOT / 'src', followlinks=True):
    found.extend(
        pathlib.Path(directory) / name
        for name in filenames
        if name.endswith('.py')
    )
  return sorted(found)


def test_no_shipped_source_file_has_an_internal_link() -> None:
  offenders = [
      str(path.relative_to(_REPO_ROOT))
      for path in _shipped_source_files()
      if not compliance_checks.check_internal_links(
          path.read_text(encoding='utf-8')
      )
  ]
  assert not offenders, (
      'These files ship an internal shortlink that no reader outside Google'
      f' can resolve: {offenders}'
  )


# Unlisted files in a few packages, so relative imports resolve the way they do
# for real source files.
_UNLISTED_IN_UTILS = 'src/google/adk/utils/_unlisted.py'
_UNLISTED_IN_AUTH = 'src/google/adk/auth/_unlisted.py'
_UNLISTED_IN_A2A = 'src/google/adk/a2a/_unlisted.py'
_UNLISTED_IN_A2A_UTILS = 'src/google/adk/a2a/utils/_unlisted.py'


@pytest.mark.parametrize(
    ('content', 'filename'),
    [
        (
            'from google.adk.utils.feature_decorator import experimental\n',
            _UNLISTED_IN_AUTH,
        ),
        (
            'from ..utils.feature_decorator import experimental\n',
            _UNLISTED_IN_AUTH,
        ),
        (
            'from .feature_decorator import working_in_progress\n',
            _UNLISTED_IN_UTILS,
        ),
        ('from . import feature_decorator\n', _UNLISTED_IN_UTILS),
        ('from google.adk.utils import feature_decorator\n', _UNLISTED_IN_AUTH),
        (
            'from ..utils import env_utils, feature_decorator\n',
            _UNLISTED_IN_AUTH,
        ),
        (
            (
                'from ..utils import (\n    env_utils,\n   '
                ' feature_decorator,\n)\n'
            ),
            _UNLISTED_IN_AUTH,
        ),
        ('import google.adk.utils.feature_decorator\n', _UNLISTED_IN_AUTH),
        (
            'import google.adk.utils.feature_decorator as fd\n',
            _UNLISTED_IN_AUTH,
        ),
        (
            'from google.adk.a2a.experimental import a2a_experimental\n',
            _UNLISTED_IN_AUTH,
        ),
        (
            'from ..experimental import a2a_experimental\n',
            _UNLISTED_IN_A2A_UTILS,
        ),
        ('from . import experimental\n', _UNLISTED_IN_A2A),
        ('from google.adk.a2a import experimental\n', _UNLISTED_IN_AUTH),
        ('import google.adk.a2a.experimental\n', _UNLISTED_IN_AUTH),
        (
            # Outside src/ a relative import resolves to nothing, and the
            # check must still look at the imports after it.
            (
                'from .. import testing_utils\n'
                'from google.adk.a2a.experimental import a2a_experimental\n'
            ),
            'tests/unittests/a2a/test_unlisted.py',
        ),
    ],
)
def test_legacy_feature_decorator_import_detects_every_spelling(
    content: str, filename: str
) -> None:
  assert not compliance_checks.check_legacy_feature_decorator_import(
      content, filename
  )


def test_legacy_feature_decorator_import_allows_look_alike_imports() -> None:
  content = (
      'from ..features import FeatureName\n'
      'from ..features import experimental\n'
      'from google.adk.features._feature_decorator import stable\n'
      'from ..utils import env_utils  # was feature_decorator\n'
      'from ..a2a.utils.agent_to_a2a import to_a2a\n'
      'MODULE = "google.adk.utils.feature_decorator"\n'
  )
  assert compliance_checks.check_legacy_feature_decorator_import(
      content, _UNLISTED_IN_AUTH
  )


@pytest.mark.parametrize(
    ('content', 'filename'),
    [
        (
            (
                'from google.adk.utils.feature_decorator import'
                ' _make_feature_decorator\n'
            ),
            'src/google/adk/a2a/experimental.py',
        ),
        (
            'from google.adk.a2a.experimental import a2a_experimental\n',
            'tests/unittests/a2a/test_experimental.py',
        ),
    ],
)
def test_legacy_feature_decorator_import_skips_listed_files(
    content: str, filename: str
) -> None:
  assert compliance_checks.check_legacy_feature_decorator_import(
      content, filename
  )


def test_legacy_feature_decorator_users_are_all_still_needed() -> None:
  redundant: list[str] = []
  for path in sorted(compliance_checks._LEGACY_FEATURE_DECORATOR_USERS):
    source = _REPO_ROOT / path
    # A deleted or renamed file is just as stale as one that migrated.
    if not source.is_file() or not (
        compliance_checks._imports_legacy_feature_decorator(
            source.read_text(encoding='utf-8'), path
        )
    ):
      redundant.append(path)
  assert not redundant, (
      'These files no longer import the legacy feature decorators; drop them'
      f' from _LEGACY_FEATURE_DECORATOR_USERS: {redundant}'
  )


def test_legacy_feature_decorator_home_files_all_exist() -> None:
  missing = sorted(
      path
      for path in compliance_checks._LEGACY_FEATURE_DECORATOR_HOME
      if not (_REPO_ROOT / path).is_file()
  )
  assert not missing, (
      'These files no longer exist; drop them from'
      f' _LEGACY_FEATURE_DECORATOR_HOME: {missing}'
  )


def test_no_unlisted_source_file_imports_the_legacy_feature_decorators() -> (
    None
):
  offenders: list[str] = []
  for path in _shipped_source_files():
    relative_path = str(path.relative_to(_REPO_ROOT))
    content = path.read_text(encoding='utf-8')
    if not compliance_checks.check_legacy_feature_decorator_import(
        content, relative_path
    ):
      offenders.append(relative_path)
  assert not offenders, (
      'These files import a legacy label-only decorator module'
      ' (google.adk.utils.feature_decorator or google.adk.a2a.experimental);'
      f' use google.adk.features instead: {offenders}'
  )


def test_route_decorator_order_flags_a_guard_above_the_route() -> None:
  # The shape that left /builder/save unguarded: the route registers the raw
  # handler, so working_in_progress never binds.
  content = (
      '@working_in_progress(block_usage=True)\n'
      '@app.post("/builder/save")\n'
      'async def save(): ...\n'
  )
  assert compliance_checks.check_route_decorator_order(content) == [
      (1, 'working_in_progress')
  ]


def test_route_decorator_order_accepts_a_guard_below_the_route() -> None:
  content = (
      '@app.post("/builder/save")\n'
      '@working_in_progress(block_usage=True)\n'
      'async def save(): ...\n'
  )
  assert compliance_checks.check_route_decorator_order(content) == []


def test_route_decorator_order_flags_every_decorator_above_the_route() -> None:
  content = (
      '@experimental\n'
      '@deprecated("gone soon")\n'
      '@router.websocket("/live")\n'
      'async def live(): ...\n'
  )
  assert compliance_checks.check_route_decorator_order(content) == [
      (1, 'experimental'),
      (2, 'deprecated'),
  ]


def test_route_decorator_order_allows_a_second_route_below_the_first() -> None:
  # Registering one handler under two paths is fine; both decorators run.
  content = (
      '@app.get("/eval-sets")\n'
      '@app.get("/eval_sets")\n'
      'async def list_eval_sets(): ...\n'
  )
  assert compliance_checks.check_route_decorator_order(content) == []


def test_route_decorator_order_ignores_calls_that_take_no_path() -> None:
  # @cache.get('key') is not a route, so nothing here is out of order.
  content = '@retry\n@cache.get("some-key")\ndef load(): ...\n'
  assert compliance_checks.check_route_decorator_order(content) == []


def test_route_decorator_order_ignores_non_routing_methods() -> None:
  # A path-shaped argument is not enough; the method has to register a route.
  content = (
      '@deprecated("gone soon")\n@app.mount("/static")\ndef assets(): ...\n'
  )
  assert compliance_checks.check_route_decorator_order(content) == []


def test_route_decorator_order_ignores_unparsable_content() -> None:
  assert compliance_checks.check_route_decorator_order('def (:\n') == []


# An unlisted file two packages down, so relative imports resolve against real
# package directories.
_UNLISTED_IN_MCP_TOOL = 'src/google/adk/tools/mcp_tool/_unlisted.py'
_HELPER = 'google.adk.tools._some_module._helper'


@pytest.mark.parametrize(
    ('content', 'expected'),
    [
        ('from .._some_module import _helper\n', _HELPER),
        ('from google.adk.tools._some_module import _helper\n', _HELPER),
        ('from .._some_module import _helper as helper\n', _HELPER),
        ('from .._some_module import helper, _helper\n', _HELPER),
        (
            'if TYPE_CHECKING:\n  from .._some_module import _helper\n',
            _HELPER,
        ),
        ('def load():\n  from .._some_module import _helper\n', _HELPER),
        # A public module's private names are just as private.
        (
            'from ..some_module import _helper\n',
            'google.adk.tools.some_module._helper',
        ),
    ],
)
def test_private_name_import_detects_every_spelling(
    content: str, expected: str
) -> None:
  found = compliance_checks.find_private_name_imports(
      content, _UNLISTED_IN_MCP_TOOL
  )
  assert [name for _, name in found] == [expected]


@pytest.mark.parametrize(
    ('content', 'filename'),
    [
        # Any ADK module may import a private module.
        ('from ...utils import _lazy\n', _UNLISTED_IN_MCP_TOOL),
        ('from google.adk.utils import _lazy\n', _UNLISTED_IN_MCP_TOOL),
        ('from .._some_module import helper\n', _UNLISTED_IN_MCP_TOOL),
        ('from google.adk import __version__\n', _UNLISTED_IN_MCP_TOOL),
        # Another package's private names are not ADK's to police.
        ('from typing import _SpecialForm\n', _UNLISTED_IN_MCP_TOOL),
        # Tests may import the private names of the module under test.
        (
            'from google.adk.tools._some_module import _helper\n',
            'tests/unittests/tools/test_some_module.py',
        ),
        ('from .. import (\n', _UNLISTED_IN_MCP_TOOL),
    ],
)
def test_private_name_import_allows_everything_else(
    content: str, filename: str
) -> None:
  assert not compliance_checks.find_private_name_imports(content, filename)


def test_private_name_import_skips_listed_imports() -> None:
  content = 'from .._some_module import _helper, _other\n'
  allowlist = {_UNLISTED_IN_MCP_TOOL: {_HELPER}}
  assert compliance_checks.check_private_name_imports(
      content, _UNLISTED_IN_MCP_TOOL, allowlist
  ) == ([(1, 'google.adk.tools._some_module._other')], [])


def test_private_name_import_reports_entries_that_no_longer_match() -> None:
  allowlist = {_UNLISTED_IN_MCP_TOOL: {_HELPER}}
  assert compliance_checks.check_private_name_imports(
      'from .._some_module import helper\n', _UNLISTED_IN_MCP_TOOL, allowlist
  ) == ([], [_HELPER])


def _private_name_import_allowlist_lines() -> list[str]:
  """The allowlist's entries in file order, without comments."""
  text = compliance_checks._PRIVATE_NAME_IMPORT_ALLOWLIST.read_text(
      encoding='utf-8'
  )
  lines = (line.split('#', 1)[0].strip() for line in text.splitlines())
  return [line for line in lines if line]


def test_private_name_import_allowlist_is_sorted_without_duplicates() -> None:
  lines = _private_name_import_allowlist_lines()
  assert lines == sorted(set(lines))


def test_private_name_import_allowlist_entries_are_all_still_needed() -> None:
  stale: list[str] = []
  allowlist = compliance_checks._load_private_name_import_allowlist()
  for path, names in sorted(allowlist.items()):
    source = _REPO_ROOT / path
    imported: set[str] = set()
    # A deleted or renamed file is just as stale as one that dropped the
    # import.
    if source.is_file():
      found = compliance_checks.find_private_name_imports(
          source.read_text(encoding='utf-8'), path
      )
      imported = {name for _, name in found}
    stale.extend(f'{path}: {name}' for name in sorted(names - imported))
  assert not stale, (
      'These imports are gone; delete their lines from'
      f' scripts/private_name_import_allowlist.txt: {stale}'
  )


def test_no_source_file_imports_an_unlisted_private_name() -> None:
  offenders: list[str] = []
  allowlist = compliance_checks._load_private_name_import_allowlist()
  for path in _shipped_source_files():
    relative_path = str(path.relative_to(_REPO_ROOT))
    unlisted, _ = compliance_checks.check_private_name_imports(
        path.read_text(encoding='utf-8'), relative_path, allowlist
    )
    offenders.extend(
        f'{relative_path}:{lineno}: {name}' for lineno, name in unlisted
    )
  assert not offenders, (
      'These files import a name that is private to another module. Drop the'
      f' leading underscore where it is defined instead: {offenders}'
  )
