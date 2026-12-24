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
from __future__ import annotations

import json
import os
import re
from typing import Any
from typing import Final

import click
from packaging.requirements import InvalidRequirement
from packaging.requirements import Requirement

# app_name is interpolated into the generated Dockerfile (COPY/RUN instructions
# and CMD) by _DOCKERFILE_TEMPLATE. It defaults to the basename of the agent
# source folder, so its value can come from a directory name the deploying
# developer did not choose (a cloned or shared agent template). Restrict it to a
# plain identifier before it reaches the template so it cannot break out of a
# Dockerfile instruction or container path.
_APP_NAME_PATTERN: Final[re.Pattern[str]] = re.compile(
    r'^[A-Za-z0-9_-][A-Za-z0-9_.-]{0,62}$'
)

_DEFAULT_PYTHON_VERSION: Final[str] = '3.11'

_PYTHON_VERSION_PATTERN: Final[re.Pattern[str]] = re.compile(
    r'^3\.(1[1-9]|[2-9][0-9])(\.[0-9]+)?$'
)


def _validate_app_name(app_name: str) -> str:
  """Validates the deploy app name before it is written into a Dockerfile.

  Args:
    app_name: The app name, either passed via --app_name or derived from the
      agent source folder basename.

  Returns:
    The validated app name, unchanged.

  Raises:
    click.ClickException: If the app name is not a plain identifier.
  """
  if not _APP_NAME_PATTERN.fullmatch(app_name):
    raise click.ClickException(
        f'Invalid app name {app_name!r}. The app name is used in the generated'
        ' Dockerfile and must contain only letters, digits, hyphens,'
        ' underscores, and periods (1-63 characters, starting with a letter,'
        ' digit, hyphen, or underscore).'
    )
  return app_name


def _validate_python_version(python_version: str) -> str:
  """Validates the Python version before it is written into a Dockerfile.

  Args:
    python_version: The Python version (e.g. '3.11', '3.12', '3.12.1').

  Returns:
    The validated Python version, unchanged.

  Raises:
    click.ClickException: If the Python version is not a valid 3.11+ version
      string.
  """
  if not _PYTHON_VERSION_PATTERN.fullmatch(python_version):
    raise click.ClickException(
        f'Invalid python_version {python_version!r}. Expected a Python 3.11+'
        ' version string such as "3.11", "3.12", or "3.12.1".'
    )
  return python_version


def _validate_dockerfile_literal(name: str, value: Any) -> str:
  """Validates a value interpolated into a single-line Dockerfile instruction.

  A value containing a newline would end the instruction it is embedded in and
  let the remainder be parsed as additional Dockerfile instructions (for
  example an extra `RUN`).

  Args:
    name: The name of the value, used in the error message.
    value: The value to validate.

  Returns:
    The value as a string, unchanged.

  Raises:
    click.ClickException: If the value spans more than one line.
  """
  text = str(value)
  if '\n' in text or '\r' in text:
    raise click.ClickException(
        f'Invalid {name}: {text!r}. Value must not contain line breaks.'
    )
  return text


def _to_exec_form(instruction: str, args: list[str]) -> str:
  """Renders a Dockerfile instruction in exec (JSON array) form.

  Exec form is passed straight to `execve` rather than to `/bin/sh -c`, so no
  shell metacharacter in `args` (`$(...)`, backticks, `;`, `&&`, ...) is ever
  interpreted.

  Args:
    instruction: The Dockerfile instruction, e.g. `RUN` or `CMD`.
    args: The argv to run.

  Returns:
    The rendered instruction, e.g. `RUN ["pip", "install", "wheel"]`.
  """
  return f'{instruction} {json.dumps(args)}'


_DOCKERFILE_TEMPLATE: Final[str] = """
FROM python:{python_version}-slim
WORKDIR /app

# Create a non-root user
RUN adduser --disabled-password --gecos "" myuser

# Optional Agent Gateway intercept CA (Cloud Build build-arg)
ARG AGENT_GATEWAY_ROOT_CERTIFICATES
RUN if [ -n "$AGENT_GATEWAY_ROOT_CERTIFICATES" ]; then \\
      mkdir -p /usr/local/share/ca-certificates && \\
      echo "$AGENT_GATEWAY_ROOT_CERTIFICATES" > /usr/local/share/ca-certificates/agw-ca.crt && \\
      update-ca-certificates; \\
    fi
ENV REQUESTS_CA_BUNDLE=/etc/ssl/certs/ca-certificates.crt
ENV SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
ENV GRPC_DEFAULT_SSL_ROOTS_FILE_PATH=/etc/ssl/certs/ca-certificates.crt

# Switch to the non-root user
USER myuser

# Set up environment variables - Start
ENV PATH="/home/myuser/.local/bin:$PATH"
{extra_env_vars}
# Set up environment variables - End

# Install ADK - Start
{install_adk}
# Install ADK - End

# Copy agent - Start
{extra_packages_copy}{install_agent_deps_pre}

# Set permission
COPY --chown=myuser:myuser "agents/{app_name}/" "/app/agents/{app_name}/"
# Copy agent - End{install_agent_deps_post}
{reinstall_extra_packages}
# Remove dev_server.py to ensure production-safe endpoints only (disabling dev endpoints in production)
# Shell form on purpose: this instruction interpolates nothing, and `|| true`
# is shell syntax. Do not add a `{{...}}` placeholder to it without moving it to
# exec form first.
RUN python -c "import os, glob, google.adk.cli as cli; d = os.path.dirname(cli.__file__); [os.remove(f) for f in glob.glob(os.path.join(d, 'dev_server*'))]; [os.remove(f) for f in glob.glob(os.path.join(d, '__pycache__', 'dev_server*'))]" || true

EXPOSE {port}

{start_command}
"""


def _render_start_command(
    app_name: str,
    start_command_args: list[str],
    *,
    validate_agent_import: bool = False,
) -> str:
  """Renders the container `CMD` instruction in exec form.

  When `validate_agent_import` is True, runs the `adk` CLI in-process and wraps
  `fast_api.get_fast_api_app` so `app_name` is preloaded once on the server's
  own `AgentLoader` (or directly via `AgentLoader` if `get_fast_api_app`
  predates `agent_loader`) before `uvicorn` binds `PORT`. Running at container
  startup rather than in `RUN` ensures runtime `env_vars`, `secret_env_vars`,
  and the runtime service account are present without baking secrets into image
  layers, while warming the server's `AgentLoader` cache avoids loading the
  agent a second time on the first request. If loading fails, the process exits
  non-zero before binding `PORT`, failing the deployment health check while
  leaving any existing revision serving.

  Args:
    app_name: The name of the app; must pass `_validate_app_name`.
    start_command_args: The `adk` command and its arguments.
    validate_agent_import: Whether to preload and validate `app_name` at
      container startup before binding `PORT`.

  Returns:
    A `CMD` instruction in exec form.
  """
  if not validate_agent_import:
    return _to_exec_form('CMD', start_command_args)
  _validate_app_name(app_name)
  code = (
      'import inspect\n'
      'import sys\n'
      'from google.adk.cli import fast_api\n'
      '_orig_get_fast_api_app = fast_api.get_fast_api_app\n'
      'def _get_fast_api_app(*args, **kwargs):\n'
      '  fast_api.get_fast_api_app = _orig_get_fast_api_app\n'
      '  _params = inspect.signature(_orig_get_fast_api_app).parameters\n'
      '  _supports_loader = (\n'
      '      "agent_loader" in _params\n'
      '      or any(\n'
      '          p.kind == inspect.Parameter.VAR_KEYWORD\n'
      '          for p in _params.values()\n'
      '      )\n'
      '  )\n'
      '  loader = None\n'
      '  if _supports_loader:\n'
      '    loader = kwargs.get("agent_loader")\n'
      '    if loader is None and "agents_dir" in kwargs:\n'
      '      try:\n'
      '        from google.adk.cli.utils.agent_loader import AgentLoader\n'
      '      except ImportError:\n'
      '        AgentLoader = None\n'
      '      loader_cls = (\n'
      '          fast_api.NestedAgentLoader\n'
      '          if kwargs.get("web") and hasattr(fast_api,'
      ' "NestedAgentLoader")\n'
      '          else getattr(fast_api, "AgentLoader", AgentLoader)\n'
      '      )\n'
      '      if loader_cls is not None:\n'
      '        loader = loader_cls(kwargs["agents_dir"])\n'
      '        kwargs["agent_loader"] = loader\n'
      '  app = _orig_get_fast_api_app(*args, **kwargs)\n'
      '  if loader is not None:\n'
      f'    loader.load_agent("{app_name}")\n'
      '  elif "agents_dir" in kwargs:\n'
      '    try:\n'
      '      from google.adk.cli.utils.agent_loader import AgentLoader\n'
      '    except ImportError:\n'
      '      pass\n'
      '    else:\n'
      f'      AgentLoader(kwargs["agents_dir"]).load_agent("{app_name}")\n'
      '  return app\n'
      'fast_api.get_fast_api_app = _get_fast_api_app\n'
      'from google.adk.cli.cli_tools_click import main\n'
      'sys.argv = sys.argv[1:]\n'
      'sys.exit(main())'
  )
  return _to_exec_form('CMD', ['python', '-c', code, *start_command_args])


def _render_install_agent_deps(
    app_name: str, requirements_txt_path: str, fallback: str
) -> str:
  """Renders the instruction installing the agent's own requirements.

  Args:
    app_name: The name of the app; must pass `_validate_app_name`.
    requirements_txt_path: Path to the staged `requirements.txt`.
    fallback: What to emit when the agent ships no `requirements.txt`.

  Returns:
    A `RUN` instruction in exec form, or `fallback`.
  """
  if not os.path.exists(requirements_txt_path):
    return fallback
  _validate_app_name(app_name)
  return _to_exec_form(
      'RUN',
      ['pip', 'install', '-r', f'/app/agents/{app_name}/requirements.txt'],
  )


_ARCHIVE_EXTENSIONS: Final[tuple[str, ...]] = (
    '.whl',
    '.zip',
    '.tar',
    '.tar.gz',
    '.tgz',
    '.tar.bz2',
    '.tbz',
    '.tar.xz',
    '.txz',
    '.tlz',
    '.tar.lz',
    '.tar.lzma',
)
_COMMENT_RE: Final[re.Pattern[str]] = re.compile(r'(^|\s+)#.*$')


def _is_normal_requirement(line: str) -> bool:
  """Returns True if line is a standard named requirement from an index."""
  try:
    req = Requirement(line)
  except InvalidRequirement:
    return False
  return req.url is None and not req.name.lower().endswith(_ARCHIVE_EXTENSIONS)


def _has_local_path_dependency(requirements_content: str) -> bool:
  """Returns True if requirements.txt may reference local paths or files."""
  for raw_line in requirements_content.splitlines():
    if raw_line.endswith('\\'):
      return True
    line = _COMMENT_RE.sub('', raw_line).strip()
    if not line:
      continue
    if not _is_normal_requirement(line):
      return True
  return False


def inspect_requirements(requirements_txt_path: str) -> tuple[bool, bool]:
  """Returns (has_requirements, has_local_deps) for a requirements.txt path."""
  if not os.path.exists(requirements_txt_path):
    return False, False
  try:
    with open(requirements_txt_path, 'r', encoding='utf-8') as f:
      return True, _has_local_path_dependency(f.read())
  except (OSError, UnicodeDecodeError):
    return True, True


def _agent_deps_install_layer(
    app_name: str,
    has_requirements: bool,
    has_local_deps: bool = False,
) -> str:
  """Returns Dockerfile lines that install agent deps.

  When has_local_deps is False and has_requirements is True, requirements.txt
  is copied as its own layer so pip install is cached when source changes.
  When has_local_deps is True, source must be copied before pip install.
  """
  if not has_requirements:
    return '# No requirements.txt found.'
  _validate_app_name(app_name)
  dest = f'/app/agents/{app_name}/requirements.txt'
  run_install = _to_exec_form('RUN', ['pip', 'install', '-r', dest])
  if has_local_deps:
    return run_install
  return (
      f'COPY --chown=myuser:myuser "agents/{app_name}/requirements.txt"'
      f' "{dest}"\n'
      f'{run_install}'
  )


def agent_deps_install_layers(
    app_name: str,
    has_requirements: bool,
    has_local_deps: bool = False,
) -> tuple[str, str]:
  """Returns (pre, post) Dockerfile blocks for installing agent deps."""
  layer = _agent_deps_install_layer(app_name, has_requirements, has_local_deps)
  block = (
      f'\n\n# Install Agent Deps - Start\n{layer}\n# Install Agent Deps - End'
  )
  if has_local_deps:
    return '', block
  return block, ''


def _render_dockerfile(
    *,
    app_name: str,
    port: Any,
    command: str,
    install_agent_deps: str = '',
    install_agent_deps_pre: str = '',
    install_agent_deps_post: str = '',
    service_options: list[str],
    trace_to_cloud_option: str,
    otel_to_cloud_option: str,
    allow_origins: list[str] | None,
    adk_version: str,
    host_option: str,
    a2a_option: str,
    trigger_sources_option: str,
    trigger_oidc_audience_option: str = '',
    trigger_oidc_service_accounts_option: str = '',
    gemini_enterprise_option: str = '',
    express_mode_option: str = '',
    extra_packages_copy: str = '',
    reinstall_extra_packages: str = '',
    extra_env_vars: str = '',
    python_version: str = _DEFAULT_PYTHON_VERSION,
    validate_agent_import: bool = False,
) -> str:
  """Renders the Dockerfile used by every `adk deploy` target.

  `RUN` and `CMD` are emitted in exec form so that the generated Dockerfile
  never hands an interpolated value to a shell, neither at build time nor at
  container start time.

  Args:
    app_name: The name of the app; must pass `_validate_app_name`.
    port: The port the ADK api server listens on.
    command: The `adk` subcommand plus its own flags, space separated. This is
      an ADK-internal literal, never a user supplied value.
    install_agent_deps: The already-rendered instruction that installs the
      agent's own requirements, or a comment if there are none.
    service_options: Session/artifact/memory service flags, one per entry.
    trace_to_cloud_option: `--trace_to_cloud` or an empty string.
    otel_to_cloud_option: `--otel_to_cloud` or an empty string.
    allow_origins: Origins for CORS, each emitted as its own `--allow_origins`
      entry.
    adk_version: The ADK version to install in the image.
    host_option: `--host=...` or an empty string.
    a2a_option: `--a2a` or an empty string.
    trigger_sources_option: `--trigger_sources=...` or an empty string.
    trigger_oidc_audience_option: `--trigger_oidc_audience=...` or an empty
      string.
    trigger_oidc_service_accounts_option: `--trigger_oidc_service_accounts=...`
      or an empty string.
    gemini_enterprise_option: `--gemini_enterprise_app_name=...` or an empty
      string.
    express_mode_option: `--express_mode` or an empty string.
    extra_packages_copy: Extra `COPY`/`ENV`/`RUN` instructions staged before
      `install_agent_deps`, or an empty string.
    reinstall_extra_packages: Post-requirements `RUN` instruction that
      reinstalls extra packages with `--force-reinstall --no-deps`, or an empty
      string.
    extra_env_vars: Extra `ENV` lines, or an empty string.
    python_version: The Python version for the base image (default: '3.11').
    validate_agent_import: Whether to wrap `CMD` so `app_name` is preloaded on
      the server's `AgentLoader` at container startup before binding `PORT`
      (default: False).

  Returns:
    The Dockerfile contents.
  """
  _validate_app_name(app_name)
  adk_version = _validate_dockerfile_literal('adk_version', adk_version)
  port = _validate_dockerfile_literal('port', port)

  # Every entry below is one argv entry. Values are never split on whitespace
  # and never quoted: exec form passes them to the process verbatim.
  start_command_args = ['adk', *command.split(), f'--port={port}']
  start_command_args.extend(
      option.strip()
      for option in (
          host_option,
          *service_options,
          trace_to_cloud_option,
          otel_to_cloud_option,
          *(f'--allow_origins={origin}' for origin in allow_origins or ()),
          a2a_option,
          trigger_sources_option,
          trigger_oidc_audience_option,
          trigger_oidc_service_accounts_option,
          gemini_enterprise_option,
          express_mode_option,
      )
      if option and option.strip()
  )
  start_command_args.append('/app/agents')

  start_command = _render_start_command(
      app_name,
      start_command_args,
      validate_agent_import=validate_agent_import,
  )
  extras = ['a2a']
  if trace_to_cloud_option or otel_to_cloud_option:
    # gcp has the exporters both flags import, otel-gcp the instrumentation.
    extras += ['gcp', 'otel-gcp']
  install_adk = _to_exec_form(
      'RUN',
      ['pip', 'install', f'google-adk[{",".join(extras)}]=={adk_version}'],
  )

  if (
      install_agent_deps
      and not install_agent_deps_pre
      and not install_agent_deps_post
  ):
    install_agent_deps_post = (
        f'\n\n# Install Agent Deps - Start\n{install_agent_deps}\n# Install'
        ' Agent Deps - End'
    )

  return _DOCKERFILE_TEMPLATE.format(
      python_version=_validate_python_version(python_version),
      app_name=app_name,
      port=port,
      install_adk=install_adk,
      install_agent_deps_pre=install_agent_deps_pre,
      install_agent_deps_post=install_agent_deps_post,
      extra_packages_copy=extra_packages_copy,
      reinstall_extra_packages=reinstall_extra_packages,
      extra_env_vars=extra_env_vars,
      start_command=start_command,
  )
