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

import asyncio
import contextlib
from contextlib import asynccontextmanager
from datetime import datetime
import functools
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import sys
import tempfile
import textwrap
import time
from typing import Any
from typing import AsyncIterator
from typing import cast
from typing import Literal
from typing import TYPE_CHECKING
from typing import TypeVar

import click
from click.core import ParameterSource

from .. import version
from ..agents._streaming_mode import StreamingMode
from ..features import FeatureName
from ..features import override_feature_enabled
from ..utils._telemetry_config import read_telemetry_consent
from ..utils._telemetry_config import write_telemetry_consent
from ._cli_generate_agent_card import generate_agent_card
from ._telemetry._metrics_collector import MetricsCollector
from .utils import envs
from .utils import logs

if TYPE_CHECKING:
  from collections.abc import Callable

  from fastapi import FastAPI
  from google.genai import types

  from ..agents.llm_agent import LlmAgent

_R = TypeVar("_R")
_T = TypeVar("_T")
_F = TypeVar("_F", bound="Callable[..., object]")


LOG_LEVELS = click.Choice(
    ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
    case_sensitive=False,
)

_STREAMING_MODE_CHOICES = tuple(str(mode.value) for mode in StreamingMode)


def _missing_eval_dependencies_message() -> str:
  # Imported lazily so loading the CLI does not pull in the evaluation stack.
  from ..evaluation.constants import MISSING_EVAL_DEPENDENCIES_MESSAGE

  return MISSING_EVAL_DEPENDENCIES_MESSAGE


def _parse_streaming_mode(
    _ctx: click.Context,
    param: click.Parameter,
    value: str | None,
) -> StreamingMode | None:
  """Converts a validated CLI value to its streaming mode."""
  if value is None:
    return None

  mode = next(
      (m for m in StreamingMode if str(m.value).lower() == value.lower()), None
  )
  if mode is None:
    raise click.BadParameter(f"unknown streaming mode {value!r}", param=param)
  return mode


def _parse_avatar_config(
    _ctx: click.Context,
    param: click.Parameter,
    value: str | None,
) -> types.AvatarConfig | None:
  """Parses an inline JSON object or JSON file into an avatar config."""
  if value is None:
    return None

  if value.lstrip().startswith("{"):
    config_json = value
  else:
    try:
      config_json = Path(value).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
      raise click.BadParameter(
          f"could not read avatar configuration file {value!r}: {exc}",
          param=param,
      ) from exc

  from google.genai import types

  try:
    return types.AvatarConfig.model_validate_json(config_json)
  except ValueError as exc:
    raise click.BadParameter(
        f"avatar configuration must be a valid AvatarConfig JSON object: {exc}",
        param=param,
    ) from exc


def _logging_options() -> Callable[[Callable[..., _R]], Callable[..., _R]]:
  """Decorator to add logging options to click commands."""

  def decorator(func: Callable[..., _R]) -> Callable[..., _R]:
    @click.option(
        "-v",
        "--verbose",
        is_flag=True,
        show_default=True,
        default=False,
        help="Enable verbose (DEBUG) logging. Shortcut for --log_level DEBUG.",
    )
    @click.option(
        "--log_level",
        type=LOG_LEVELS,
        default="INFO",
        help="Optional. Set the logging level",
    )
    @functools.wraps(func)
    @click.pass_context
    def wrapper(ctx: click.Context, /, *args: object, **kwargs: object) -> _R:
      # If verbose flag is set and log level is not set, set log level to DEBUG.
      log_level_source = ctx.get_parameter_source("log_level")
      if (
          kwargs.pop("verbose", False)
          and log_level_source == ParameterSource.DEFAULT
      ):
        kwargs["log_level"] = "DEBUG"
      return func(*args, **kwargs)

    return wrapper

  return decorator


def _apply_feature_overrides(
    *,
    enable_features: tuple[str, ...] = (),
    disable_features: tuple[str, ...] = (),
) -> None:
  """Apply feature overrides from CLI flags.

  Args:
    enable_features: Tuple of feature names to enable.
    disable_features: Tuple of feature names to disable.
  """
  feature_overrides: dict[str, bool] = {}

  for features_str in enable_features:
    for feature_name_str in features_str.split(","):
      feature_name_str = feature_name_str.strip()
      if feature_name_str:
        feature_overrides[feature_name_str] = True

  for features_str in disable_features:
    for feature_name_str in features_str.split(","):
      feature_name_str = feature_name_str.strip()
      if feature_name_str:
        feature_overrides[feature_name_str] = False

  # Apply all overrides
  for feature_name_str, enabled in feature_overrides.items():
    try:
      feature_name = FeatureName(feature_name_str)
      override_feature_enabled(feature_name, enabled)
    except ValueError:
      valid_names = ", ".join(f.value for f in FeatureName)
      click.secho(
          f"WARNING: Unknown feature name '{feature_name_str}'. "
          f"Valid names are: {valid_names}",
          fg="yellow",
          err=True,
      )


def feature_options() -> Callable[[Callable[..., _R]], Callable[..., _R]]:
  """Decorator to add feature override options to click commands."""

  def decorator(func: Callable[..., _R]) -> Callable[..., _R]:
    @click.option(
        "--enable_features",
        help=(
            "Optional. Comma-separated list of feature names to enable. "
            "This provides an alternative to environment variables for "
            "enabling experimental features. Example: "
            "--enable_features=JSON_SCHEMA_FOR_FUNC_DECL,PROGRESSIVE_SSE_STREAMING"
        ),
        multiple=True,
    )
    @click.option(
        "--disable_features",
        help=(
            "Optional. Comma-separated list of feature names to disable. "
            "This provides an alternative to environment variables for "
            "disabling features. Example: "
            "--disable_features=JSON_SCHEMA_FOR_FUNC_DECL,PROGRESSIVE_SSE_STREAMING"
        ),
        multiple=True,
    )
    @functools.wraps(func)
    def wrapper(*args: object, **kwargs: object) -> _R:
      # Both options use multiple=True, so click passes tuples of str.
      enable_features = cast(
          "tuple[str, ...]", kwargs.pop("enable_features", ())
      )
      disable_features = cast(
          "tuple[str, ...]", kwargs.pop("disable_features", ())
      )
      if enable_features or disable_features:
        _apply_feature_overrides(
            enable_features=enable_features,
            disable_features=disable_features,
        )
      return func(*args, **kwargs)

    return wrapper

  return decorator


class HelpfulCommand(click.Command):
  """Command that shows full help on error instead of just the error message.

  A custom Click Command class that overrides the default error handling
  behavior to display the full help text when a required argument is missing,
  followed by the error message. This provides users with better context
  about command usage without needing to run a separate --help command.

  Args:
    *args: Variable length argument list to pass to the parent class.
    **kwargs: Arbitrary keyword arguments to pass to the parent class.

  Returns:
    None. Inherits behavior from the parent Click Command class.

  Returns:
  """

  def __init__(self, *args: Any, **kwargs: Any) -> None:
    super().__init__(*args, **kwargs)

  @staticmethod
  def _format_missing_arg_error(
      click_exception: click.MissingParameter,
  ) -> str:
    """Format the missing argument error with uppercase parameter name.

    Args:
      click_exception: The MissingParameter exception from Click.

    Returns:
      str: Formatted error message with uppercase parameter name.
    """
    param = click_exception.param
    if param is None or param.name is None:
      raise ValueError("MissingParameter does not name a parameter.")
    return f"Missing required argument: {param.name.upper()}"

  def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
    """Override the parse_args method to show help text on error.

    Args:
      ctx: Click context object for the current command.
      args: List of command-line arguments to parse.

    Returns:
      The parsed arguments as returned by the parent class's parse_args method.

    Raises:
      click.MissingParameter: When a required parameter is missing, but this
        is caught and handled by displaying the help text before exiting.
    """
    try:
      return super().parse_args(ctx, args)
    except click.MissingParameter as exc:
      error_message = self._format_missing_arg_error(exc)

      click.echo(ctx.get_help())
      click.secho(f"\nError: {error_message}", fg="red", err=True)
      ctx.exit(2)


logger = logging.getLogger("google_adk." + __name__)


_ADK_WEB_WARNING = (
    "ADK Web is for development purposes. It has access to all data and"
    " should not be used in production."
)


def _warn_if_with_ui(with_ui: bool) -> None:
  """Warn when deploying with the developer UI enabled."""
  if with_ui:
    click.secho(f"WARNING: {_ADK_WEB_WARNING}", fg="yellow", err=True)


class TelemetryGroup(click.Group):
  """Custom Click Group to wrap execution for telemetry tracking."""

  def main(self, *args: Any, **kwargs: Any) -> Any:
    kwargs.setdefault("windows_expand_args", False)
    return super().main(*args, **kwargs)

  def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
    ctx.telemetry_args = list(args)  # type: ignore[attr-defined]
    return super().parse_args(ctx, args)

  def invoke(self, ctx: click.Context) -> Any:
    start_time = time.monotonic()
    ctx.meta["telemetry_start_time"] = start_time
    exit_code = 0
    exception_type = ""
    try:
      return super().invoke(ctx)
    except SystemExit as e:
      exit_code = (
          e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
      )
      raise
    except BaseException as e:
      if isinstance(e, KeyboardInterrupt) and ctx.meta.get("server_started"):
        exit_code = 0
        exception_type = ""
      else:
        exit_code = 1
        exception_type = type(e).__name__
      raise
    finally:
      # Exclude help requests and telemetry command group itself
      full_args: list[str] = getattr(ctx, "telemetry_args", [])
      if (
          ctx.invoked_subcommand is not None
          and ctx.invoked_subcommand != "telemetry"
          and not any(arg in full_args for arg in ("--help", "-h"))
          and not ctx.meta.get("telemetry_recorded")
      ):
        try:
          resolved = []
          current_group: click.Group | click.Command = self
          for arg in full_args:
            if (
                isinstance(current_group, click.Group)
                and arg in current_group.commands
            ):
              resolved.append(arg)
              cmd_obj = current_group.commands[arg]
              if isinstance(cmd_obj, click.Group):
                current_group = cmd_obj
              else:
                break

          command = resolved[0] if len(resolved) > 0 else ""
          subcommand = resolved[1] if len(resolved) > 1 else ""

          sub_args = full_args[len(resolved) :]
          sub_ctx = None
          try:
            # Reconstruct the subcommand context to query parameters.
            sub_ctx = cmd_obj.make_context(command, sub_args, parent=ctx)
          except Exception:  # pylint: disable=broad-except
            pass

          # Check consent before instantiating MetricsCollector
          if read_telemetry_consent() is True:
            collector = MetricsCollector()
            with sub_ctx if sub_ctx else contextlib.nullcontext():
              collector.record_command_run(
                  command=command,
                  subcommand=subcommand,
                  exit_code=exit_code,
                  duration_ms=int((time.monotonic() - start_time) * 1000),
                  exception_type=exception_type,
                  express_mode_action=ctx.meta.get("express_mode_action", ""),
              )
        except Exception:  # pylint: disable=broad-except
          # Failsafe: telemetry errors must never crash the CLI
          pass


@click.group(cls=TelemetryGroup, context_settings={"max_content_width": 240})  # type: ignore[assignment]
@click.version_option(version.__version__)
@click.pass_context
def main(ctx: click.Context | None = None) -> None:
  """Agent Development Kit CLI tools."""
  if (
      ctx is not None
      and ctx.invoked_subcommand is not None
      and ctx.invoked_subcommand != "telemetry"
      and not any(arg in sys.argv for arg in ("--help", "-h"))
      and sys.stdin.isatty()
  ):
    if read_telemetry_consent() is None:
      click.echo(
          "Help improve the ADK (CLI and Web UI) by allowing Google to collect"
          " pseudonymized usage data?"
      )
      click.echo()
      click.echo(
          "What is collected: Names of subcommands and flags (no user-provided"
          " values or arguments), execution metrics (duration, exit state),"
          " environment specs (OS, Python version), and aggregated Web UI"
          " feature interactions. No personally identifiable information (PII)"
          " is collected."
      )
      click.echo()
      click.echo(
          "This is OFF by default. You can opt out at any time using the"
          " 'adk telemetry disable' command or Web UI user settings."
      )
      click.echo()
      try:
        response = input("Enable telemetry? [Y/n]: ").strip().lower()
        if response in ("", "y", "yes"):
          write_telemetry_consent(True)
        else:
          write_telemetry_consent(False)
      except (EOFError, KeyboardInterrupt):
        click.echo()
      except Exception as e:
        click.secho(
            f"Error: Failed to save telemetry settings: {e}",
            fg="red",
            err=True,
        )


@main.group("telemetry")
def telemetry() -> None:
  """Manage telemetry settings."""
  pass


@telemetry.command("enable")
def telemetry_enable() -> None:
  """Enable telemetry collection."""
  try:
    write_telemetry_consent(True)
    click.echo("Telemetry collection has been enabled.")
  except Exception as e:
    raise click.ClickException(f"Failed to enable telemetry: {e}")


@telemetry.command("disable")
def telemetry_disable() -> None:
  """Disable telemetry collection."""
  try:
    write_telemetry_consent(False)
    click.echo("Telemetry collection has been disabled.")
  except Exception as e:
    raise click.ClickException(f"Failed to disable telemetry: {e}")


@telemetry.command("status")
def telemetry_status() -> None:
  """Show telemetry collection status."""
  consent = read_telemetry_consent()
  if consent is True:
    click.echo("Telemetry collection is enabled.")
  elif consent is False:
    click.echo("Telemetry collection is disabled.")
  else:
    click.echo("Telemetry collection is not configured (defaults to OFF).")


@main.group()
def deploy() -> None:
  """Deploys agent to hosted environments."""
  pass


def deploy_options(command: _F) -> _F:
  """Add common options to deploy subcommands."""
  options = [
      click.option(
          "--service_name",
          type=str,
          default="adk-default-service-name",
          help=(
              "Optional. The service name to use in target environment"
              " (default: 'adk-default-service-name')."
          ),
      ),
      click.option(
          "--env",
          multiple=True,
          help=(
              "Optional. Environment variables as multiple --env key=value"
              " pairs."
              " --env GOOGLE_GENAI_USE_ENTERPRISE=1"
          ),
      ),
      click.option(
          "--provider-args",
          multiple=True,
          help=(
              "Optional. Additional flags passed through to the provider's"
              " deployment tool (e.g. gcloud or docker)."
          ),
      ),
      click.option(
          "--app_name",
          type=str,
          default="",
          help=(
              "Optional. App name of the ADK API server (default: the folder"
              " name of the AGENT source code)."
          ),
      ),
      click.option(
          "--port",
          type=int,
          default=8000,
          help="Optional. The port of the ADK API server (default: 8000).",
      ),
      click.option(
          "--trace_to_cloud",
          is_flag=True,
          show_default=True,
          default=False,
          help="Optional. Whether to enable cloud tracing for deployment.",
      ),
      click.option(
          "--with_ui",
          is_flag=True,
          show_default=True,
          default=False,
          help=(
              "Optional. Deploy ADK Web UI if set. (default: deploy ADK API"
              " server only)"
          ),
      ),
      click.option(
          "--temp_folder",
          type=str,
          default=os.path.join(
              tempfile.gettempdir(),
              "deploy_src",
              datetime.now().strftime("%Y%m%d_%H%M%S"),
          ),
          help=(
              "Optional. Temp folder for the generated source files"
              " (default: a timestamped folder in the system temp directory)."
          ),
      ),
      click.option(
          "--log_level",
          type=LOG_LEVELS,
          default="INFO",
          help="Optional. Set the logging level",
      ),
      click.option(
          "--adk_version",
          type=str,
          default=version.__version__,
          show_default=True,
          help=(
              "Optional. The ADK version used in deployment. (default: the"
              " version in the dev environment)"
          ),
      ),
      click.option(
          "--python_version",
          type=str,
          default="3.11",
          show_default=True,
          help=(
              "Optional. The Python version used in the container image"
              " (default: 3.11)."
          ),
      ),
      click.argument(
          "agent",
          type=click.Path(
              exists=True, dir_okay=True, file_okay=False, resolve_path=True
          ),
      ),
      click.option(
          "--a2a",
          is_flag=True,
          show_default=True,
          default=False,
          help="Optional. Whether to enable A2A endpoint.",
      ),
      click.option(
          "--allow_origins",
          help=(
              "Optional. Origins to allow for CORS. Can be literal origins"
              " (e.g., 'https://example.com') or regex patterns prefixed with"
              " 'regex:' (e.g., 'regex:https://.*\\.example\\.com')."
          ),
          multiple=True,
      ),
  ]
  for option in options:
    command = option(command)
  return command


@main.group()
def conformance() -> None:
  """Conformance testing tools for ADK."""
  pass


@conformance.command("record", cls=HelpfulCommand)
@click.argument(
    "paths",
    nargs=-1,
    type=click.Path(
        exists=True, dir_okay=True, file_okay=False, resolve_path=True
    ),
)
@click.argument(
    "streaming-mode",
    type=click.Choice(_STREAMING_MODE_CHOICES, case_sensitive=False),
    callback=_parse_streaming_mode,
)
@click.pass_context
def cli_conformance_record(
    ctx: click.Context,
    paths: tuple[str, ...],
    streaming_mode: StreamingMode,
) -> None:
  """Generate ADK conformance test recordings from spec.yaml files.

  NOTE: this is work in progress.

  This command reads TestSpec specifications from spec.yaml files, executes
  the specified test cases against agents, and writes the recorded agent
  interactions next to each spec.yaml.

  Expected directory structure:
  category/name/spec.yaml (TestSpec) -> category/name/generated-recordings.yaml
  and category/name/generated-session.yaml ('-sse' suffix in sse mode)

  PATHS: One or more directories containing test case specifications.
  If no paths are provided, defaults to 'tests/' directory.

  STREAMING_MODE: The streaming mode to record in: none or sse.

  Examples:

  Use default directory: adk conformance record none

  Custom directories: adk conformance record tests/core tests/tool sse
  """

  try:
    from .conformance.cli_record import run_conformance_record
  except ImportError as e:
    click.secho(
        f"Error: Missing conformance testing dependencies: {e}",
        fg="red",
        err=True,
    )
    click.secho(
        "Please install the required conformance testing package dependencies.",
        fg="yellow",
        err=True,
    )
    ctx.exit(1)

  # Default to tests/ directory if no paths provided
  test_paths = [Path(p) for p in paths] if paths else [Path("tests").resolve()]
  asyncio.run(run_conformance_record(test_paths, streaming_mode))


@conformance.command("test", cls=HelpfulCommand)
@click.argument(
    "paths",
    nargs=-1,
    type=click.Path(
        exists=True, file_okay=False, dir_okay=True, resolve_path=True
    ),
)
@click.option(
    "--mode",
    type=click.Choice(["replay", "live"], case_sensitive=False),
    default="replay",
    show_default=True,
    help=(
        "Test mode: 'replay' verifies against recorded interactions, 'live'"
        " runs evaluation-based verification."
    ),
)
@click.option(
    "--generate_report",
    is_flag=True,
    show_default=True,
    default=False,
    help="Optional. Whether to generate a Markdown report of the test results.",
)
@click.option(
    "--report_dir",
    type=click.Path(file_okay=False, dir_okay=True, resolve_path=True),
    help=(
        "Optional. Directory to store the generated report. Defaults to current"
        " directory."
    ),
)
@click.option(
    "--streaming-mode",
    type=click.Choice(_STREAMING_MODE_CHOICES, case_sensitive=False),
    callback=_parse_streaming_mode,
    required=False,
    default=None,
)
@click.pass_context
def cli_conformance_test(
    ctx: click.Context,
    paths: tuple[str, ...],
    mode: str,
    generate_report: bool,
    report_dir: str | None = None,
    streaming_mode: StreamingMode | None = None,
) -> None:
  """Run conformance tests to verify agent behavior consistency.

  Validates that agents produce consistent outputs by comparing against recorded
  interactions or evaluating live execution results.

  PATHS can be any number of folder paths. Each folder can either:
  - Contain a spec.yaml file directly (single test case)
  - Contain subdirectories with spec.yaml files (multiple test cases)

  If no paths are provided, defaults to searching for the 'tests' folder.

  TEST MODES:

  \b
  replay  : Verifies agent interactions match previously recorded behaviors
            exactly. Compares LLM requests/responses and tool calls/results.
  live    : Runs evaluation-based verification (not yet implemented)

  DIRECTORY STRUCTURE:

  Test cases must follow this structure:

  \b
  category/
    test_name/
      spec.yaml                     # Test specification
      generated-recordings.yaml     # Recorded interactions (replay mode)
      generated-session.yaml        # Session data (replay mode)
      generated-recordings-sse.yaml # Recorded SSE interactions (replay mode)
      generated-session-sse.yaml    # SSE Session data (replay mode)

  REPORT GENERATION:

  Use --generate_report to create a Markdown report of test results.
  Use --report_dir to specify where the report should be saved.

  EXAMPLES:

  \b
  # Run all tests in current directory's 'tests' folder
  adk conformance test

  \b
  # Run tests from specific folders
  adk conformance test tests/core tests/tool

  \b
  # Run a single test case
  adk conformance test tests/core/sys_instruction_001

  \b
  # Run in live mode (when available)
  adk conformance test --mode=live tests/core

  \b
  # Generate a test report
  adk conformance test --generate_report

  \b
  # Generate a test report in a specific directory
  adk conformance test --generate_report --report_dir=reports
  """
  try:
    from .conformance.cli_test import run_conformance_test
  except ImportError as e:
    click.secho(
        f"Error: Missing conformance testing dependencies: {e}",
        fg="red",
        err=True,
    )
    click.secho(
        "Please install the required conformance testing package dependencies.",
        fg="yellow",
        err=True,
    )
    ctx.exit(1)

  # Convert to Path objects, use default if empty (paths are already resolved
  # by Click)
  test_paths = [Path(p) for p in paths] if paths else [Path("tests").resolve()]

  asyncio.run(
      run_conformance_test(
          test_paths=test_paths,
          mode=mode.lower(),
          generate_report=generate_report,
          report_dir=report_dir,
          streaming_mode=streaming_mode,
      )
  )


@main.command("create", cls=HelpfulCommand)
@click.option(
    "--model",
    type=str,
    help="Optional. The model used for the root agent.",
)
@click.option(
    "--api_key",
    type=str,
    help=(
        "Optional. The API Key needed to access the model, e.g. Google AI API"
        " Key."
    ),
)
@click.option(
    "--project",
    type=str,
    help="Optional. The Google Cloud Project for using VertexAI as backend.",
)
@click.option(
    "--region",
    type=str,
    help="Optional. The Google Cloud Region for using VertexAI as backend.",
)
@click.option(
    "--type",
    type=click.Choice(["CODE", "CONFIG"], case_sensitive=False),
    help=(
        "EXPERIMENTAL Optional. Type of agent to create: 'config' or 'code'."
        " 'config' is not ready for use so it defaults to 'code'. It may change"
        " later once 'config' is ready for use."
    ),
    default="CODE",
    show_default=True,
)
@click.argument("app_name", type=str, required=True)
def cli_create_cmd(
    app_name: str,
    model: str | None,
    api_key: str | None,
    project: str | None,
    region: str | None,
    type: str | None,
) -> None:
  """Creates a new app in the current folder with prepopulated agent template.

  APP_NAME: required, the folder of the agent source code.

  Example:

    adk create path/to/my_app
  """
  from . import cli_create

  cli_create.run_cmd(
      app_name,
      model=model,
      google_api_key=api_key,
      google_cloud_project=project,
      google_cloud_region=region,
      type=type,
  )


def validate_exclusive(
    ctx: click.Context, param: click.Parameter, value: str | None
) -> str | None:
  # Store the validated parameters in the context
  # Only this callback sets exclusive_opts, always to this dict type.
  exclusive_opts: dict[str | None, bool] = vars(ctx).setdefault(
      "exclusive_opts", {}
  )

  # If this option has a value and we've already seen another exclusive option
  if value is not None and any(exclusive_opts.values()):
    exclusive_opt = next(key for key, val in exclusive_opts.items() if val)
    raise click.UsageError(
        f"Options '{param.name}' and '{exclusive_opt}' cannot be set together."
    )

  # Record this option's value
  exclusive_opts[param.name] = value is not None
  return value


def adk_services_options(
    *, default_use_local_storage: bool = True
) -> Callable[[Callable[..., _R]], Callable[..., _R]]:
  """Decorator to add ADK services options to click commands."""

  def decorator(func: Callable[..., _R]) -> Callable[..., _R]:
    @click.option(
        "--session_service_uri",
        help=textwrap.dedent("""\
            Optional. The URI of the session service.
            If set, ADK uses this service.

            \b
            If unset, ADK automatically connects to Agent Platform Sessions when
            an Agent Platform environment is detected. Otherwise, it chooses a
            default session service (see --use_local_storage).
            - Use 'agentengine://<agent_engine>' to connect to Agent Engine
              sessions. <agent_engine> can either be the full qualified resource
              name 'projects/abc/locations/us-central1/reasoningEngines/123' or
              the resource id '123'.
            - Use 'memory://' to run with the in-memory session service.
            - Use 'sqlite://<path_to_sqlite_file>' to connect to a SQLite DB.
            - See https://docs.sqlalchemy.org/en/20/core/engines.html#backend-specific-urls
              for supported database URIs."""),
    )
    @click.option(
        "--artifact_service_uri",
        type=str,
        help=textwrap.dedent(
            """\
            Optional. The URI of the artifact service.
            If set, ADK uses this service.

            \b
            If unset, ADK chooses a default artifact service (see
            --use_local_storage).
            - Use 'gs://<bucket_name>' to connect to the GCS artifact service.
            - Use 'memory://' to force the in-memory artifact service.
            - Use 'file://<path>' to store artifacts in a custom local directory."""
        ),
        default=None,
    )
    @click.option(
        "--use_local_storage/--no_use_local_storage",
        default=default_use_local_storage,
        show_default=True,
        help=(
            "Optional. Whether to use local .adk storage when explicit service"
            " URIs are unset, and an Agent Platform environment is not"
            " detected. Cannot be combined with explicit service URIs. When the"
            " agents directory isn't writable (common in Cloud Run/Kubernetes),"
            " ADK falls back to in-memory unless overridden by"
            " ADK_FORCE_LOCAL_STORAGE=1 or ADK_DISABLE_LOCAL_STORAGE=1."
        ),
    )
    @click.option(
        "--memory_service_uri",
        type=str,
        help=textwrap.dedent("""\
            Optional. The URI of the memory service.
            If set, ADK uses this service.

            \b
            If unset, ADK automatically connects to Agent Platform Memory Bank
            when an Agent Platform environment is detected. Otherwise, it uses
            the default memory service.
            - Use 'rag://<rag_corpus_id>' to connect to Vertex AI Rag Memory Service.
            - Use 'agentengine://<agent_engine>' to connect to Agent Engine
              sessions. <agent_engine> can either be the full qualified resource
              name 'projects/abc/locations/us-central1/reasoningEngines/123' or
              the resource id '123'.
            - Use 'sqlite:///<relative_path>' / 'sqlite:////<absolute_path>' to connect to SQLite memory service.
            - Use 'memory://' to force the in-memory memory service."""),
        default=None,
    )
    @functools.wraps(func)
    def wrapper(*args: object, **kwargs: object) -> _R:
      ctx = click.get_current_context(silent=True)
      if ctx is not None:
        use_local_storage_source = ctx.get_parameter_source("use_local_storage")
        if use_local_storage_source != ParameterSource.DEFAULT and (
            kwargs.get("session_service_uri") is not None
            or kwargs.get("artifact_service_uri") is not None
        ):
          raise click.UsageError(
              "--use_local_storage/--no_use_local_storage cannot be used with "
              "--session_service_uri or --artifact_service_uri."
          )
      return func(*args, **kwargs)

    return wrapper

  return decorator


@main.command("run", cls=HelpfulCommand)
@feature_options()
@adk_services_options(default_use_local_storage=True)
@_logging_options()
@click.option(
    "--save_session",
    type=bool,
    is_flag=True,
    show_default=True,
    default=False,
    help="Optional. Whether to save the session to a json file on exit.",
)
@click.option(
    "--session_id",
    type=str,
    help=(
        "Optional. The session ID to save the session to on exit when"
        " --save_session is set to true. User will be prompted to enter a"
        " session ID if not set."
    ),
)
@click.option(
    "--replay",
    type=click.Path(
        exists=True, dir_okay=False, file_okay=True, resolve_path=True
    ),
    help=(
        "The json file that contains the initial state of the session and user"
        " queries. A new session will be created using this state. And user"
        " queries are run against the newly created session. Users cannot"
        " continue to interact with the agent."
    ),
    callback=validate_exclusive,
)
@click.option(
    "--resume",
    type=click.Path(
        exists=True, dir_okay=False, file_okay=True, resolve_path=True
    ),
    help=(
        "The json file that contains a previously saved session (by"
        " --save_session option). The previous session will be re-displayed."
        " And user can continue to interact with the agent."
    ),
    callback=validate_exclusive,
)
@click.option(
    "--state",
    type=str,
    help="Optional. Initial state for the run as a JSON string.",
)
@click.option(
    "--state_file",
    type=click.Path(
        exists=True, dir_okay=False, file_okay=True, resolve_path=True
    ),
    help="Optional. Path to a JSON file containing initial state for the run.",
)
@click.option(
    "--timeout",
    type=str,
    help="Optional. Timeout for a single turn or query (e.g., 30s, 5m).",
)
@click.option(
    "--in_memory",
    is_flag=True,
    help="Optional. Do not persist session data (use in-memory storage).",
)
@click.option(
    "--jsonl",
    is_flag=True,
    help="Optional. Output structured JSONL instead of human-readable text.",
)
@click.option(
    "--default_llm_model",
    type=str,
    help=(
        "Optional. Sets the default LLM model used when the agent does not set"
        " a model explicitly."
    ),
    default=None,
)
@click.option(
    "--reload_agents",
    is_flag=True,
    default=False,
    help=(
        "Optional. Watch the agent folder for .py/.yaml/.yml changes and"
        " hot-reload the agent in interactive mode."
    ),
)
@click.argument(
    "agent",
    type=click.Path(
        exists=True, dir_okay=True, file_okay=False, resolve_path=True
    ),
)
@click.argument("query", type=str, required=False)
def cli_run(
    agent: str,
    query: str | None,
    save_session: bool,
    session_id: str | None,
    replay: str | None,
    resume: str | None,
    state: str | None = None,
    timeout: str | None = None,
    in_memory: bool = False,
    jsonl: bool = False,
    session_service_uri: str | None = None,
    artifact_service_uri: str | None = None,
    memory_service_uri: str | None = None,
    use_local_storage: bool = True,
    default_llm_model: str | None = None,
    log_level: str = "INFO",
    state_file: str | None = None,
    reload_agents: bool = False,
) -> None:
  """Runs an agent. If no query is provided, enters interactive mode.

  AGENT: The path to the agent source code folder.
  QUERY: Optional. The user message to send to the agent for a single-step run.

  Example:

    adk run path/to/my_agent
    adk run path/to/my_agent "hello"
  """
  logs.log_to_tmp_folder(level=getattr(logging, log_level.upper()))

  agent_parent_folder = os.path.dirname(agent)
  agent_folder_name = os.path.basename(agent)

  if state is not None and state_file is not None:
    raise click.UsageError(
        "Options 'state' and 'state_file' cannot be set together."
    )

  state_str = state
  if state_file is not None:
    try:
      state_str = Path(state_file).read_text(encoding="utf-8")
      json.loads(state_str)
    except OSError as e:
      raise click.ClickException(
          f"Failed to read --state_file '{state_file}': {e}"
      ) from e
    except json.JSONDecodeError as e:
      raise click.ClickException(
          f"Invalid JSON for --state_file '{state_file}': {e}"
      ) from e

  # If query is provided, we run in single-step mode (JSONL output)
  if query is not None:
    from .cli import run_once_cli

    exit_code = asyncio.run(
        run_once_cli(
            agent_parent_dir=agent_parent_folder,
            agent_folder_name=agent_folder_name,
            query=query,
            state_str=state_str,
            session_id=session_id,
            replay=replay,
            timeout=timeout,
            in_memory=in_memory,
            jsonl=jsonl,
            session_service_uri=session_service_uri,
            artifact_service_uri=artifact_service_uri,
            memory_service_uri=memory_service_uri,
            use_local_storage=use_local_storage,
            default_llm_model=default_llm_model,
        )
    )
    sys.exit(exit_code)
  else:
    # Legacy interactive mode
    from .cli import run_cli

    asyncio.run(
        run_cli(
            agent_parent_dir=agent_parent_folder,
            agent_folder_name=agent_folder_name,
            input_file=replay,
            saved_session_file=resume,
            save_session=save_session,
            session_id=session_id,
            state_str=state_str,
            timeout=timeout,
            in_memory=in_memory,
            jsonl=jsonl,
            reload_agents=reload_agents,
            session_service_uri=session_service_uri,
            artifact_service_uri=artifact_service_uri,
            memory_service_uri=memory_service_uri,
            use_local_storage=use_local_storage,
            default_llm_model=default_llm_model,
        )
    )


@main.command("graph", cls=HelpfulCommand)
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["dot", "png", "svg"]),
    default="dot",
    show_default=True,
    help=(
        "Optional. Output format. png and svg are rendered by Graphviz, which"
        " must be installed."
    ),
)
@click.option(
    "--output",
    type=click.Path(dir_okay=False, file_okay=True, resolve_path=True),
    help=(
        "Optional. File to write the graph to. Defaults to stdout for dot;"
        " required for png and svg."
    ),
)
@click.option(
    "--ascii-only",
    is_flag=True,
    help=(
        "Optional. Drop the emoji prefix from node labels in the dot output,"
        " for consoles that cannot encode them. Non-ASCII agent names are kept."
    ),
)
@click.argument(
    "agent",
    type=click.Path(
        exists=True, dir_okay=True, file_okay=False, resolve_path=True
    ),
)
def cli_graph(
    agent: str,
    output_format: str,
    output: Optional[str],
    ascii_only: bool,
):
  """Renders an agent's structure as a Graphviz graph.

  AGENT: The path to the agent source code folder.

  Example:

    adk graph path/to/my_agent
    adk graph path/to/my_agent --format svg --output my_agent.svg
  """
  import graphviz

  from ..apps.app import App
  from .agent_graph import get_agent_graph
  from .utils.agent_loader import AgentLoader

  if output_format != "dot" and not output:
    raise click.UsageError(
        f"--output is required for --format {output_format}."
    )
  if ascii_only and output_format != "dot":
    raise click.UsageError("--ascii-only only applies to --format dot.")

  agent_dir = Path(agent)
  try:
    loaded = AgentLoader(agents_dir=str(agent_dir.parent)).load_agent(
        agent_dir.name
    )
  except Exception as e:  # pylint: disable=broad-exception-caught
    raise click.ClickException(f"Failed to load agent '{agent}': {e}") from e
  root_agent = loaded.root_agent if isinstance(loaded, App) else loaded

  try:
    graph = asyncio.run(get_agent_graph(root_agent, []))
  except Exception as e:  # pylint: disable=broad-exception-caught
    raise click.ClickException(f"Failed to build the agent graph: {e}") from e

  if output_format == "dot":
    dot = graph.source
    if ascii_only:
      dot = re.sub(r'label="[^\x00-\x7f]+ ', 'label="', dot)
    if not output:
      click.echo(dot)
      return
    content = dot.encode("utf-8")
  else:
    try:
      content = graph.pipe(format=output_format)
    except graphviz.ExecutableNotFound as e:
      raise click.ClickException(
          "Graphviz 'dot' executable not found; install Graphviz to render"
          f" {output_format}, or use --format dot. ({e})"
      ) from e
    except graphviz.CalledProcessError as e:
      raise click.ClickException(
          f"Graphviz failed to render {output_format}: {e}"
      ) from e

  try:
    Path(output).write_bytes(content)
  except OSError as e:
    raise click.ClickException(f"Failed to write '{output}': {e}") from e


@main.command(
    "test",
    cls=HelpfulCommand,
    context_settings={
        "allow_extra_args": True,
        "allow_interspersed_args": True,
        "ignore_unknown_options": True,
    },
)
@click.argument(
    "folder",
    type=click.Path(
        exists=True, dir_okay=True, file_okay=False, resolve_path=True
    ),
    default=".",
)
@click.option(
    "--rebuild",
    is_flag=True,
    help="Rebuild test files by running the real agent with user messages.",
)
@click.pass_context
def cli_test(ctx: click.Context, folder: str, rebuild: bool) -> None:
  """Runs pytest on agent test JSON files under the specified folder.

  FOLDER: The path to the folder containing agents and tests.
  Defaults to the current directory if not specified.

  Example:
      adk test path/to/agents
  """
  import sys

  if rebuild:
    from .agent_test_runner import rebuild_tests

    click.echo(f"Rebuilding tests in {folder}...")
    rebuild_tests(folder)
    sys.exit(0)

  # Parse arguments to separate pytest args (after --) from regular args
  pytest_args = []
  if "--" in ctx.args:
    separator_index = ctx.args.index("--")
    pytest_args = ctx.args[separator_index + 1 :]
    regular_args = ctx.args[:separator_index]

    if regular_args:
      click.secho(
          "Error: Unexpected arguments after folder and before '--':"
          f" {' '.join(regular_args)}. \nOnly arguments after '--' are passed"
          " to pytest.",
          fg="red",
          err=True,
      )
      ctx.exit(2)
  else:
    # If no '--', all remaining arguments are passed to pytest
    pytest_args = ctx.args

  import subprocess

  os.environ["ADK_TEST_FOLDER"] = folder

  current_dir = Path(__file__).parent
  test_runner_path = current_dir / "agent_test_runner.py"

  if not test_runner_path.exists():
    click.secho(
        f"Error: Test runner not found at {test_runner_path}",
        fg="red",
        err=True,
    )
    sys.exit(1)

  click.echo(f"Running tests in {folder} using runner {test_runner_path}...")

  result = subprocess.run([
      sys.executable,
      "-m",
      "pytest",
      str(test_runner_path),
      "-v",
      "-s",
      *pytest_args,
  ])
  sys.exit(result.returncode)


def eval_options() -> Callable[[Callable[..., _R]], Callable[..., _R]]:
  """Decorator to add common eval options to click commands."""

  def decorator(func: Callable[..., _R]) -> Callable[..., _R]:
    @click.option(
        "--eval_storage_uri",
        type=str,
        help=(
            "Optional. The evals storage URI to store agent evals,"
            " supported URIs: gs://<bucket name> or file://<path>. When"
            " omitted, ADK_EVAL_STORAGE_URI is used if set."
        ),
        default=None,
    )
    @click.option(
        "--log_level",
        type=LOG_LEVELS,
        default="INFO",
        help="Optional. Set the logging level",
    )
    @functools.wraps(func)
    def wrapper(*args: object, **kwargs: object) -> _R:
      return func(*args, **kwargs)

    return wrapper

  return decorator


def _resolve_eval_config_file_path(
    config_file_path: str | None,
    eval_set_file_or_id_to_evals: dict[str, list[str]],
) -> str | None:
  """Returns config file path for eval command.

  If `config_file_path` is provided, it is used as-is. If omitted and evals are
  loaded from a single file, this returns
  `<eval_set_file_dir>/test_config.json`. Otherwise, returns None.
  """
  if config_file_path:
    return config_file_path

  if not eval_set_file_or_id_to_evals:
    return None

  if len(eval_set_file_or_id_to_evals) != 1:
    return None

  first_eval_set = next(iter(eval_set_file_or_id_to_evals))
  if os.path.exists(first_eval_set):
    eval_set_dir = os.path.dirname(first_eval_set)
    return os.path.join(eval_set_dir, "test_config.json")

  return None


@main.command("eval", cls=HelpfulCommand)
@feature_options()
@click.argument(
    "agent_module_file_path",
    type=click.Path(
        exists=True, dir_okay=True, file_okay=False, resolve_path=True
    ),
)
@click.argument("eval_set_file_path_or_id", nargs=-1)
@click.option("--config_file_path", help="Optional. The path to config file.")
@click.option(
    "--num_runs",
    type=click.IntRange(min=1),
    default=None,
    help=(
        "Optional. Number of times to run each eval case. Overrides"
        " multi_run_config.num_runs in the eval config; if neither is set,"
        " each eval case runs once."
    ),
)
@click.option(
    "--parallelism",
    type=click.IntRange(min=1),
    default=None,
    help=(
        "Optional. Maximum number of eval cases to run in parallel during"
        " inference and metric evaluation. Overrides parallelism in the eval"
        " config; if neither is set, defaults to 4."
    ),
)
@click.option(
    "--print_detailed_results",
    is_flag=True,
    show_default=True,
    default=False,
    help="Optional. Whether to print detailed results on console or not.",
)
@eval_options()
def cli_eval(
    agent_module_file_path: str,
    eval_set_file_path_or_id: list[str],
    config_file_path: str,
    print_detailed_results: bool,
    eval_storage_uri: str | None = None,
    log_level: str = "INFO",
    num_runs: int | None = None,
    parallelism: int | None = None,
) -> None:
  """Evaluates an agent given the eval sets.

  AGENT_MODULE_FILE_PATH: The path to the agent folder, whose __init__.py
  imports a module by the name "agent". "agent" module contains a root_agent.

  EVAL_SET_FILE_PATH_OR_ID: You can specify one or more eval set file paths or
  eval set id.

  Mixing of eval set file paths with eval set ids is not allowed.

  *Eval Set File Path*
  For each file, all evals will be run by default.

  If you want to run only specific evals from an eval set, first create a comma
  separated list of eval names and then add that as a suffix to the eval set
  file name, demarcated by a `:`.

  For example, we have `sample_eval_set_file.json` file that has following the
  eval cases:
  sample_eval_set_file.json:
    |....... eval_1
    |....... eval_2
    |....... eval_3
    |....... eval_4
    |....... eval_5

  sample_eval_set_file.json:eval_1,eval_2,eval_3

  This will only run eval_1, eval_2 and eval_3 from sample_eval_set_file.json.

  *Eval Set ID*
  For each eval set, all evals will be run by default.

  If you want to run only specific evals from an eval set, first create a comma
  separated list of eval names and then add that as a suffix to the eval set
  file name, demarcated by a `:`.

  For example, we have `sample_eval_set_id` that has following the eval cases:
  sample_eval_set_id:
    |....... eval_1
    |....... eval_2
    |....... eval_3
    |....... eval_4
    |....... eval_5

  If we did:
      sample_eval_set_id:eval_1,eval_2,eval_3

  This will only run eval_1, eval_2 and eval_3 from sample_eval_set_id.

  CONFIG_FILE_PATH: The path to config file.

  NUM_RUNS: Number of times to run each eval case. Overrides
  multi_run_config.num_runs in the eval config; if neither is set, each eval
  case runs once.

  PARALLELISM: Maximum number of eval cases to run in parallel during inference
  and metric evaluation. Overrides parallelism in the eval config; if neither is
  set, defaults to 4.

  PRINT_DETAILED_RESULTS: Prints detailed results on the console.
  """
  envs.load_dotenv_for_agent(agent_module_file_path, ".")
  logs.setup_adk_logger(getattr(logging, log_level.upper()))

  try:
    import importlib  # noqa: F401

    from ..evaluation._eval_case_result_multi_run_aggregator import aggregate_eval_case_results
    from ..evaluation._eval_case_result_multi_run_aggregator import check_pass_k_criteria_against_num_runs
    from ..evaluation._eval_case_result_multi_run_aggregator import has_pass_count_rules
    from ..evaluation._eval_case_result_multi_run_aggregator import load_aggregation_methods
    from ..evaluation._eval_case_result_multi_run_aggregator import MultiRunCaseResult
    from ..evaluation._eval_case_result_multi_run_aggregator import summarize_cross_run_criteria
    from ..evaluation.base_eval_service import InferenceConfig
    from ..evaluation.base_eval_service import InferenceRequest
    from ..evaluation.eval_config import get_eval_metrics_from_config
    from ..evaluation.eval_config import get_evaluation_criteria_or_default
    from ..evaluation.evaluator import EvalStatus
    from ..evaluation.in_memory_eval_sets_manager import InMemoryEvalSetsManager
    from ..evaluation.local_eval_service import LocalEvalService
    from ..evaluation.local_eval_sets_manager import load_eval_set_from_file
    from ..evaluation.metric_evaluator_registry import register_custom_metrics_from_config
    from ..evaluation.simulation.user_simulator_provider import UserSimulatorProvider
    from .cli_eval import _collect_eval_results
    from .cli_eval import _collect_inferences
    from .cli_eval import _format_eval_set_criterion_summary
    from .cli_eval import _pretty_print_eval_results_across_runs
    from .cli_eval import get_app_or_root_agent
    from .cli_eval import parse_and_get_evals_to_run
    from .cli_eval import pretty_print_eval_result
    from .cli_eval import pretty_print_multi_run_summary_table
    from .utils import _eval_storage
  except ModuleNotFoundError as mnf:
    raise click.ClickException(_missing_eval_dependencies_message()) from mnf

  app, root_agent = asyncio.run(get_app_or_root_agent(agent_module_file_path))
  app_name = os.path.basename(agent_module_file_path)
  agents_dir = os.path.dirname(agent_module_file_path)
  try:
    eval_sets_manager, eval_set_results_manager = (
        _eval_storage.create_eval_managers(eval_storage_uri, agents_dir)
    )
  except ValueError as ve:
    raise click.ClickException(str(ve)) from ve

  inference_requests = []
  eval_set_file_or_id_to_evals = parse_and_get_evals_to_run(
      eval_set_file_path_or_id
  )
  resolved_config_file_path = _resolve_eval_config_file_path(
      config_file_path=config_file_path,
      eval_set_file_or_id_to_evals=eval_set_file_or_id_to_evals,
  )
  eval_config = get_evaluation_criteria_or_default(resolved_config_file_path)
  print(f"Using evaluation criteria: {eval_config}")
  # Custom methods are only called once every run is scored, so they are
  # imported now: a wrong path then stops the eval before any inference, not
  # after every run of every eval case.
  try:
    load_aggregation_methods(eval_config.multi_run_config)
  except (ImportError, TypeError) as e:
    raise click.ClickException(str(e)) from e
  eval_metrics = get_eval_metrics_from_config(eval_config)

  # The `--num_runs` flag overrides the eval config. If neither sets the
  # number of runs, each eval case runs once.
  if num_runs is None and eval_config.multi_run_config:
    num_runs = eval_config.multi_run_config.num_runs
  if num_runs is None:
    num_runs = 1
  # A pass@k criterion's k is checked against the number of runs only now,
  # once `--num_runs` has overridden the config, and before any inference.
  try:
    check_pass_k_criteria_against_num_runs(
        eval_config.multi_run_config, num_runs
    )
  except ValueError as e:
    raise click.UsageError(str(e)) from e

  # The `--parallelism` flag overrides the eval config. If neither sets
  # parallelism, the eval service uses its own default.
  if parallelism is None:
    parallelism = eval_config.parallelism

  # Live mode is resolved from the eval config, consistent with how
  # `user_simulator_config` and other eval settings are sourced.
  if eval_config.live_model_config:
    inference_config = InferenceConfig(
        use_live=True,
        live_timeout_seconds=eval_config.live_model_config.timeout_seconds,
        num_runs=num_runs,
        enable_sse_streaming=eval_config.enable_sse_streaming,
    )
  else:
    inference_config = InferenceConfig(
        use_live=False,
        num_runs=num_runs,
        enable_sse_streaming=eval_config.enable_sse_streaming,
    )
  if parallelism is not None:
    inference_config.parallelism = parallelism

  # Check if the first entry is a file that exists, if it does then we assume
  # rest of the entries are also files. We enforce this assumption in the if
  # block.
  if eval_set_file_or_id_to_evals and os.path.exists(
      list(eval_set_file_or_id_to_evals.keys())[0]
  ):
    eval_sets_manager = InMemoryEvalSetsManager()

    # Read the eval_set files and get the cases.
    for (
        eval_set_file_path,
        eval_case_ids,
    ) in eval_set_file_or_id_to_evals.items():
      try:
        eval_set = load_eval_set_from_file(
            eval_set_file_path, eval_set_file_path
        )
      except FileNotFoundError as fne:
        raise click.ClickException(
            f"`{eval_set_file_path}` should be a valid eval set file."
        ) from fne

      eval_sets_manager.create_eval_set(
          app_name=app_name, eval_set_id=eval_set.eval_set_id
      )
      for eval_case in eval_set.eval_cases:
        eval_sets_manager.add_eval_case(
            app_name=app_name,
            eval_set_id=eval_set.eval_set_id,
            eval_case=eval_case,
        )
      inference_requests.append(
          InferenceRequest(
              app_name=app_name,
              eval_set_id=eval_set.eval_set_id,
              eval_case_ids=eval_case_ids,
              inference_config=inference_config,
          )
      )
  else:
    # We assume that what we have are eval set ids instead.
    for eval_set_id_key, eval_case_ids in eval_set_file_or_id_to_evals.items():
      inference_requests.append(
          InferenceRequest(
              app_name=app_name,
              eval_set_id=eval_set_id_key,
              eval_case_ids=eval_case_ids,
              inference_config=inference_config,
          )
      )

  user_simulator_provider = UserSimulatorProvider(
      user_simulator_config=eval_config.user_simulator_config
  )

  try:
    metric_evaluator_registry = register_custom_metrics_from_config(eval_config)

    eval_service = LocalEvalService(
        root_agent=root_agent,
        eval_sets_manager=eval_sets_manager,
        eval_set_results_manager=eval_set_results_manager,
        user_simulator_provider=user_simulator_provider,
        metric_evaluator_registry=metric_evaluator_registry,
        app=app,
    )

    # `num_runs` is carried on the InferenceConfig, so the eval service repeats
    # each eval case through its own parallelism pool.
    inference_results = asyncio.run(
        _collect_inferences(
            inference_requests=inference_requests,
            eval_service=eval_service,
        )
    )
    eval_results = asyncio.run(
        _collect_eval_results(
            inference_results=inference_results,
            eval_service=eval_service,
            eval_metrics=eval_metrics,
            parallelism=parallelism,
            multi_run_config=eval_config.multi_run_config,
        )
    )
    aggregate_eval_results = aggregate_eval_case_results(
        eval_results, multi_run_config=eval_config.multi_run_config
    )
  except ModuleNotFoundError as mnf:
    raise click.ClickException(_missing_eval_dependencies_message()) from mnf

  click.echo(
      "*********************************************************************"
  )
  eval_run_summary = {}
  case_results_by_eval_set: dict[str, list[MultiRunCaseResult]] = {}

  for aggregate_eval_result in aggregate_eval_results:
    if aggregate_eval_result.eval_set_id not in eval_run_summary:
      eval_run_summary[aggregate_eval_result.eval_set_id] = [0, 0]
    case_results_by_eval_set.setdefault(
        aggregate_eval_result.eval_set_id, []
    ).append(aggregate_eval_result)

    if aggregate_eval_result.final_eval_status == EvalStatus.PASSED:
      eval_run_summary[aggregate_eval_result.eval_set_id][0] += 1
    else:
      eval_run_summary[aggregate_eval_result.eval_set_id][1] += 1
  click.echo("Eval Run Summary")
  if num_runs > 1:
    click.echo(
        f"Each eval case was run {num_runs} times and judged on all"
        f" {num_runs} runs."
    )
  show_multi_run_summary = num_runs > 1 or has_pass_count_rules(
      eval_config.multi_run_config
  )
  for eval_set_id, pass_fail_count in eval_run_summary.items():
    click.echo(
        f"{eval_set_id}:\n  Tests passed: {pass_fail_count[0]}\n  Tests"
        f" failed: {pass_fail_count[1]}"
    )
    # Each cross-run criterion's mean over the eval set's cases. Averaged
    # over cases, pass@k and pass^k show whether failures are concentrated
    # in a few cases or spread across all of them, which no single case's
    # value and no pass/fail count can. Report-only: the verdict and the
    # exit code come from the counts above.
    for criterion_summary in summarize_cross_run_criteria(
        case_results_by_eval_set[eval_set_id]
    ):
      click.echo(f"  {_format_eval_set_criterion_summary(criterion_summary)}")
    if show_multi_run_summary:
      pretty_print_multi_run_summary_table(
          case_results_by_eval_set[eval_set_id]
      )

  if print_detailed_results:
    # Rules that count passing runs judge a case run once as well, so its
    # verdict is printed the way a case run several times is.
    if num_runs > 1 or has_pass_count_rules(eval_config.multi_run_config):
      _pretty_print_eval_results_across_runs(
          aggregate_eval_results=aggregate_eval_results,
          num_runs=num_runs,
      )
    else:
      for eval_result in eval_results:
        click.echo(
            "********************************************************************"
        )
        pretty_print_eval_result(eval_result)

  # The printed "Eval Run Summary" above is otherwise the only place this
  # command's verdict is visible -- without this, the process exit code is
  # always 0 regardless of any failed test, indistinguishable from every
  # test genuinely passing. Every other subcommand in this file that has a
  # pass/fail outcome (e.g. `test`, `run --query`) already does this; `eval`
  # was the one command whose exit code carried no signal at all.
  total_failed = sum(
      pass_fail_count[1] for pass_fail_count in eval_run_summary.values()
  )
  sys.exit(1 if total_failed or not eval_run_summary else 0)


@main.command("optimize", cls=HelpfulCommand)
@click.argument(
    "agent_module_file_path",
    type=click.Path(
        exists=True, dir_okay=True, file_okay=False, resolve_path=True
    ),
)
@click.option(
    "--sampler_config_file_path",
    type=click.Path(exists=True, dir_okay=False, resolve_path=True),
    required=True,
    help="The path to the local eval sampler config file.",
)
@click.option(
    "--optimizer_config_file_path",
    type=click.Path(exists=True, dir_okay=False, resolve_path=True),
    help=(
        "Optional. The path to the GEPA optimizer config file. If not provided,"
        " the default config will be used."
    ),
)
@click.option(
    "--print_detailed_results",
    is_flag=True,
    show_default=True,
    default=False,
    help=(
        "Optional. Set to enable detailed printing of GEPA optimization"
        " results to the console."
    ),
)
@click.option(
    "--log_level",
    type=LOG_LEVELS,
    show_default=True,
    default="INFO",
    help="Optional. Set the logging level",
)
def cli_optimize(
    agent_module_file_path: str,
    sampler_config_file_path: str,
    optimizer_config_file_path: str,
    print_detailed_results: bool,
    log_level: str = "INFO",
) -> None:
  """Optimizes the root agent instructions using the GEPA optimizer.

  AGENT_MODULE_FILE_PATH: The path to the agent folder, whose __init__.py
  imports a module by the name "agent". "agent" module contains a root_agent.

  SAMPLER_CONFIG_FILE_PATH: The path to the config for the LocalEvalSampler,
  which contains the eval config and the eval sets to use for training and
  validation during optimization.

  OPTIMIZER_CONFIG_FILE_PATH: Optional. The path to the config for the
  GEPARootAgentPromptOptimizer. If not provided, the default config will be
  used.

  PRINT_DETAILED_RESULTS: Optional. Enables printing detailed results exposed by
  the GEPA optimizer to the console.

  LOG_LEVEL: Optional. Set the logging level.
  """
  envs.load_dotenv_for_agent(agent_module_file_path, ".")
  logs.setup_adk_logger(getattr(logging, log_level.upper()))

  try:
    from ..evaluation.custom_metric_evaluator import _CustomMetricEvaluator  # noqa: F401
    from ..optimization.gepa_root_agent_prompt_optimizer import GEPARootAgentPromptOptimizer
    from ..optimization.gepa_root_agent_prompt_optimizer import GEPARootAgentPromptOptimizerConfig
    from ..optimization.local_eval_sampler import LocalEvalSampler
    from ..optimization.local_eval_sampler import LocalEvalSamplerConfig
    from .cli_eval import _collect_eval_results  # noqa: F401
    from .cli_eval import _collect_inferences  # noqa: F401
    from .cli_eval import get_root_agent
    from .utils import _eval_storage

  except ModuleNotFoundError as mnf:
    raise click.ClickException(_missing_eval_dependencies_message()) from mnf

  with open(sampler_config_file_path, "r", encoding="utf-8") as f:
    content = f.read()
    sampler_config = LocalEvalSamplerConfig.model_validate_json(content)

  if optimizer_config_file_path:
    with open(optimizer_config_file_path, "r", encoding="utf-8") as f:
      content = f.read()
      optimizer_config = GEPARootAgentPromptOptimizerConfig.model_validate_json(
          content
      )
  else:
    optimizer_config = GEPARootAgentPromptOptimizerConfig()

  root_agent = asyncio.run(get_root_agent(agent_module_file_path))
  app_name = os.path.basename(agent_module_file_path)
  agents_dir = os.path.dirname(agent_module_file_path)
  if app_name != sampler_config.app_name:
    raise click.ClickException(
        f"App name in the agent module file path ({app_name}) does not match"
        f" the app name in the sampler config file ({sampler_config.app_name})."
    )
  try:
    eval_sets_manager, _ = _eval_storage.create_eval_managers(None, agents_dir)
  except ValueError as ve:
    raise click.ClickException(str(ve)) from ve

  sampler = LocalEvalSampler(sampler_config, eval_sets_manager)
  optimizer = GEPARootAgentPromptOptimizer(optimizer_config)

  optimization_result = asyncio.run(
      optimizer.optimize(cast("LlmAgent", root_agent), sampler)
  )
  if optimization_result.gepa_result is None:
    raise ValueError("The GEPA optimizer returned no gepa_result.")
  best_idx = optimization_result.gepa_result["best_idx"]

  click.echo("=" * 80)
  click.echo("Optimized root agent instructions:")
  click.echo("-" * 80)
  click.echo(
      optimization_result.optimized_agents[best_idx].optimized_agent.instruction
  )

  if print_detailed_results:
    click.echo("=" * 80)
    if optimization_result.gepa_result:
      click.echo("Detailed GEPA optimization metrics:")
      click.echo("-" * 80)
      click.echo(json.dumps(optimization_result.gepa_result, indent=2))
    else:
      click.echo("Detailed GEPA optimization metrics are not available.")

  click.echo("=" * 80)


@main.group("eval_set")
def eval_set() -> None:
  """Manage Eval Sets."""
  pass


@eval_set.command("create", cls=HelpfulCommand)
@click.argument(
    "agent_module_file_path",
    type=click.Path(
        exists=True, dir_okay=True, file_okay=False, resolve_path=True
    ),
)
@click.argument("eval_set_id", type=str, required=True)
@eval_options()
def cli_create_eval_set(
    agent_module_file_path: str,
    eval_set_id: str,
    eval_storage_uri: str | None = None,
    log_level: str = "INFO",
) -> None:
  """Creates an empty EvalSet given the agent_module_file_path and eval_set_id."""
  from .cli_eval import get_eval_sets_manager

  logs.setup_adk_logger(getattr(logging, log_level.upper()))
  app_name = os.path.basename(agent_module_file_path)
  agents_dir = os.path.dirname(agent_module_file_path)

  try:
    eval_sets_manager = get_eval_sets_manager(eval_storage_uri, agents_dir)
    eval_sets_manager.create_eval_set(
        app_name=app_name, eval_set_id=eval_set_id
    )
    click.echo(f"Eval set '{eval_set_id}' created for app '{app_name}'.")
  except ValueError as e:
    raise click.ClickException(str(e))


@eval_set.command("add_eval_case", cls=HelpfulCommand)
@click.argument(
    "agent_module_file_path",
    type=click.Path(
        exists=True, dir_okay=True, file_okay=False, resolve_path=True
    ),
)
@click.argument("eval_set_id", type=str, required=True)
@click.option(
    "--scenarios_file",
    type=click.Path(
        exists=True, dir_okay=False, file_okay=True, resolve_path=True
    ),
    help="A path to file containing JSON serialized ConversationScenarios.",
    required=True,
)
@click.option(
    "--session_input_file",
    type=click.Path(
        exists=True, dir_okay=False, file_okay=True, resolve_path=True
    ),
    help="Path to session file containing SessionInput in JSON format.",
    required=True,
)
@eval_options()
def cli_add_eval_case(
    agent_module_file_path: str,
    eval_set_id: str,
    scenarios_file: str,
    eval_storage_uri: str | None = None,
    session_input_file: str | None = None,
    log_level: str = "INFO",
) -> None:
  """Adds eval cases to the given eval set.

  There are several ways that an eval case can be created, for now this method
  only supports adding one using a conversation scenarios file.

  If an eval case for the generated id already exists, then we skip adding it.
  """
  logs.setup_adk_logger(getattr(logging, log_level.upper()))
  try:
    from ..evaluation.conversation_scenarios import ConversationScenarios
    from ..evaluation.eval_case import EvalCase
    from ..evaluation.eval_case import SessionInput
    from .cli_eval import get_eval_sets_manager

  except ModuleNotFoundError as mnf:
    raise click.ClickException(_missing_eval_dependencies_message()) from mnf

  app_name = os.path.basename(agent_module_file_path)
  agents_dir = os.path.dirname(agent_module_file_path)
  try:
    eval_sets_manager = get_eval_sets_manager(eval_storage_uri, agents_dir)
  except ValueError as ve:
    raise click.ClickException(str(ve)) from ve

  try:
    if session_input_file is None:
      raise ValueError("--session_input_file is required.")
    with open(session_input_file, "r", encoding="utf-8") as f:
      session_input = SessionInput.model_validate_json(f.read())

    with open(scenarios_file, "r", encoding="utf-8") as f:
      conversation_scenarios = ConversationScenarios.model_validate_json(
          f.read()
      )

    for scenario in conversation_scenarios.scenarios:
      scenario_str = json.dumps(scenario.model_dump(), sort_keys=True)
      eval_id = hashlib.sha256(scenario_str.encode("utf-8")).hexdigest()[:8]
      eval_case = EvalCase(
          eval_id=eval_id,
          conversation_scenario=scenario,
          session_input=session_input,
          creation_timestamp=datetime.now().timestamp(),
      )

      if (
          eval_sets_manager.get_eval_case(
              app_name=app_name, eval_set_id=eval_set_id, eval_case_id=eval_id
          )
          is None
      ):
        eval_sets_manager.add_eval_case(
            app_name=app_name, eval_set_id=eval_set_id, eval_case=eval_case
        )
        click.echo(
            f"Eval case '{eval_case.eval_id}' added to eval set"
            f" '{eval_set_id}'."
        )
      else:
        click.echo(
            f"Eval case '{eval_case.eval_id}' already exists in eval set"
            f" '{eval_set_id}', skipped adding."
        )
  except Exception as e:
    raise click.ClickException(f"Failed to add eval case(s): {e}") from e


@eval_set.command("generate_eval_cases", cls=HelpfulCommand)
@click.argument(
    "agent_module_file_path",
    type=click.Path(
        exists=True, dir_okay=True, file_okay=False, resolve_path=True
    ),
)
@click.argument("eval_set_id", type=str, required=True)
@click.option(
    "--user_simulation_config_file",
    type=click.Path(
        exists=True, dir_okay=False, file_okay=True, resolve_path=True
    ),
    help=(
        "A path to file containing JSON serialized "
        "UserScenarioGenerationConfig dict."
    ),
    required=True,
)
@eval_options()
def cli_generate_eval_cases(
    agent_module_file_path: str,
    eval_set_id: str,
    user_simulation_config_file: str,
    eval_storage_uri: str | None = None,
    log_level: str = "INFO",
) -> None:
  """Generates eval cases dynamically and adds them to the given eval set.

  Uses Vertex AI Eval SDK to generate conversation scenarios based on an
  Agent's info and definitions. It will automatically create the empty eval_set
  if it has not been created in advance.

  Args:
    agent_module_file_path: The path to the agent folder.
    eval_set_id: The id of the eval set to generate cases for.
    user_simulation_config_file: The path to the user simulation config file.
    eval_storage_uri: The eval storage uri.
    log_level: The log level.
  """
  logs.setup_adk_logger(getattr(logging, log_level.upper()))
  try:
    from ..evaluation._vertex_ai_scenario_generation_facade import ScenarioGenerator
    from ..evaluation.conversation_scenarios import ConversationGenerationConfig
    from ..evaluation.eval_case import EvalCase
    from ..evaluation.eval_case import SessionInput
    from .cli_eval import get_eval_sets_manager
    from .cli_eval import get_root_agent
    from .utils.state import create_empty_state

  except ModuleNotFoundError as mnf:
    raise click.ClickException(_missing_eval_dependencies_message()) from mnf

  app_name = os.path.basename(agent_module_file_path)
  agents_dir = os.path.dirname(agent_module_file_path)

  try:
    eval_sets_manager = get_eval_sets_manager(eval_storage_uri, agents_dir)
    root_agent = asyncio.run(get_root_agent(agent_module_file_path))

    # Try to create if it doesn't already exist.
    if (
        eval_sets_manager.get_eval_set(
            app_name=app_name, eval_set_id=eval_set_id
        )
        is None
    ):
      eval_sets_manager.create_eval_set(
          app_name=app_name, eval_set_id=eval_set_id
      )
      click.echo(f"Eval set '{eval_set_id}' created for app '{app_name}'.")
    else:
      click.echo(f"Eval set '{eval_set_id}' already exists.")

    with open(user_simulation_config_file, "r", encoding="utf-8") as f:
      config = ConversationGenerationConfig.model_validate_json(f.read())

    generator = ScenarioGenerator()
    click.echo("Generating scenarios utilizing Vertex AI Eval SDK...")
    scenarios = generator.generate_scenarios(root_agent, config)

    # TODO: Expose initial session state when simulation library
    # supports it.
    initial_session_state = create_empty_state(root_agent)

    session_input = SessionInput(
        app_name=app_name, user_id="test_user_id", state=initial_session_state
    )

    for scenario in scenarios:
      scenario_str = json.dumps(scenario.model_dump(), sort_keys=True)
      eval_id = hashlib.sha256(scenario_str.encode("utf-8")).hexdigest()[:8]
      eval_case = EvalCase(
          eval_id=eval_id,
          conversation_scenario=scenario,
          session_input=session_input,
          creation_timestamp=datetime.now().timestamp(),
      )

      if (
          eval_sets_manager.get_eval_case(
              app_name=app_name, eval_set_id=eval_set_id, eval_case_id=eval_id
          )
          is None
      ):
        eval_sets_manager.add_eval_case(
            app_name=app_name, eval_set_id=eval_set_id, eval_case=eval_case
        )
        click.echo(
            f"Eval case '{eval_case.eval_id}' added to eval set"
            f" '{eval_set_id}'."
        )
      else:
        click.echo(
            f"Eval case '{eval_case.eval_id}' already exists in eval set"
            f" '{eval_set_id}', skipped adding."
        )
  except Exception as e:
    raise click.ClickException(f"Failed to generate eval case(s): {e}") from e


def web_options() -> Callable[[Callable[..., _R]], Callable[..., _R]]:
  """Decorator to add web UI options to click commands."""

  def decorator(func: Callable[..., _R]) -> Callable[..., _R]:
    @click.option(
        "--logo-text",
        type=str,
        help="Optional. The text to display in the logo of the web UI.",
        default=None,
    )
    @click.option(
        "--logo-image-url",
        type=str,
        help=(
            "Optional. The URL of the image to display in the logo of the"
            " web UI."
        ),
        default=None,
    )
    @functools.wraps(func)
    def wrapper(*args: object, **kwargs: object) -> _R:
      return func(*args, **kwargs)

    return wrapper

  return decorator


def _deprecate_parameter(
    ctx: click.Context, param: click.Parameter, value: _T
) -> _T:
  if value:
    click.echo(
        click.style(
            f"WARNING: --{param} is deprecated and will be removed. Please"
            " leave it unspecified.",
            fg="yellow",
        ),
        err=True,
    )
  return value


def _deprecate_trace_to_cloud(
    ctx: click.Context, param: click.Parameter, value: _T
) -> _T:
  if value:
    click.echo(
        click.style(
            f"WARNING: --{param} is deprecated and will be removed. Please"
            " use --otel_to_cloud instead.",
            fg="yellow",
        ),
        err=True,
    )
  return value


def fast_api_common_options() -> (
    Callable[[Callable[..., _R]], Callable[..., _R]]
):
  """Decorator to add common fast api options to click commands."""

  def decorator(func: Callable[..., _R]) -> Callable[..., _R]:
    func = _logging_options()(func)

    @click.option(
        "--host",
        type=str,
        help="Optional. The binding host of the server",
        default="127.0.0.1",
        show_default=True,
    )
    @click.option(
        "--port",
        type=int,
        help="Optional. The port of the server",
        default=8000,
    )
    @click.option(
        "--allow_origins",
        help=(
            "Optional. Origins to allow for CORS. Can be literal origins"
            " (e.g., 'https://example.com') or regex patterns prefixed with"
            " 'regex:' (e.g., 'regex:https://.*\\.example\\.com')."
        ),
        multiple=True,
    )
    @click.option(
        "--trace_to_cloud",
        is_flag=True,
        show_default=True,
        default=False,
        help="Optional. Whether to enable cloud trace for telemetry.",
    )
    @click.option(
        "--otel_to_cloud",
        is_flag=True,
        show_default=True,
        default=False,
        help=(
            "Optional. Whether to write OTel data to Google Cloud"
            " Observability services - Cloud Trace and Cloud Logging."
        ),
    )
    @click.option(
        "--reload/--no-reload",
        default=True,
        help=(
            "Optional. Whether to enable auto reload for server. Not supported"
            " for Cloud Run."
        ),
    )
    @click.option(
        "--a2a",
        is_flag=True,
        show_default=True,
        default=False,
        help="Optional. Whether to enable A2A endpoint.",
    )
    @click.option(
        "--reload_agents",
        is_flag=True,
        default=False,
        show_default=True,
        help="Optional. Whether to enable live reload for agents changes.",
    )
    @click.option(
        "--eval_storage_uri",
        type=str,
        help=(
            "Optional. The evals storage URI to store agent evals,"
            " supported URIs: gs://<bucket name> or file://<path>. When"
            " omitted, ADK_EVAL_STORAGE_URI is used if set."
        ),
        default=None,
    )
    @click.option(
        "--extra_plugins",
        help=(
            "Optional. Comma-separated list of extra plugin classes or"
            " instances to enable (e.g., my.module.MyPluginClass or"
            " my.module.my_plugin_instance)."
        ),
        multiple=True,
    )
    @click.option(
        "--url_prefix",
        type=str,
        help=(
            "Optional. URL path prefix when the application is mounted behind a"
            " reverse proxy or API gateway (e.g., '/api/v1', '/adk'). This"
            " ensures generated URLs and redirects work correctly when the app"
            " is not served at the root path. Must start with '/' if provided."
        ),
        default=None,
    )
    @click.option(
        "--avatar_config",
        type=str,
        callback=_parse_avatar_config,
        help=(
            "Optional. AvatarConfig as an inline JSON object or a path to a"
            " JSON file. Applied only to /run_live sessions whose client"
            " requests video output (modalities=VIDEO); other live sessions"
            " ignore it. If unset, video sessions use the pre-built 'Kai'"
            " avatar."
        ),
        default=None,
    )
    @click.option(
        "--max_llm_calls",
        type=int,
        help=(
            "Optional. Maximum number of LLM calls allowed for each agent"
            " run. Values less than or equal to zero disable the limit."
        ),
        default=None,
    )
    # Parsed into list[str] by the wrapper below (server commands need a list).
    @click.option(
        "--trigger_sources",
        type=str,
        help=(
            "Optional. Comma-separated list of trigger sources to enable"
            " (e.g., 'pubsub,eventarc'). Registers /apps/{app_name}/trigger/*"
            " endpoints for batch and event-driven agent invocations."
        ),
        default=None,
    )
    @click.option(
        "--trigger_oidc_audience",
        type=str,
        help=(
            "Optional. Expected audience for Google-signed OIDC bearer tokens"
            " on /apps/{app_name}/trigger/* endpoints. When set, requests"
            " without a valid token matching this audience are rejected with"
            " 401."
        ),
        default=None,
    )
    @click.option(
        "--trigger_oidc_service_accounts",
        type=str,
        help=(
            "Optional. Comma-separated list of allowed service account emails"
            " for Google-signed OIDC tokens on /apps/{app_name}/trigger/*"
            " endpoints. Requires --trigger_oidc_audience."
        ),
        default=None,
    )
    @functools.wraps(func)
    @click.pass_context
    def wrapper(ctx: click.Context, /, *args: object, **kwargs: object) -> _R:
      # Both trigger options are type=str, so click passes a str or None.
      # Parse comma-separated trigger_sources into a list.
      trigger_sources = cast("str | None", kwargs.get("trigger_sources"))
      if trigger_sources is not None:
        kwargs["trigger_sources"] = [
            s.strip() for s in trigger_sources.split(",") if s.strip()
        ]

      # Parse comma-separated trigger_oidc_service_accounts into a list.
      trigger_oidc_service_accounts = cast(
          "str | None", kwargs.get("trigger_oidc_service_accounts")
      )
      if trigger_oidc_service_accounts is not None:
        kwargs["trigger_oidc_service_accounts"] = [
            s.strip()
            for s in trigger_oidc_service_accounts.split(",")
            if s.strip()
        ]

      return func(*args, **kwargs)

    return wrapper

  return decorator


def _check_windows_reload(reload: bool) -> bool:
  """Checks if reload is enabled on Windows and forces it to False if so."""
  if sys.platform == "win32" and reload:
    click.secho(
        "WARNING: The --reload flag is not supported on Windows because it"
        " forces Uvicorn to use SelectorEventLoop, which does not support"
        " subprocesses (needed for executing tools). Forcing --no-reload.",
        fg="yellow",
        err=True,
    )
    return False
  return reload


@main.command("web")
@feature_options()
@fast_api_common_options()
@web_options()
@adk_services_options(default_use_local_storage=True)
@click.option(
    "--default_llm_model",
    type=str,
    help=(
        "Optional. Sets the default LLM model used when the agent does not set"
        " a model explicitly."
    ),
    default=None,
)
@click.argument(
    "agents_dir",
    type=click.Path(
        exists=True, dir_okay=True, file_okay=False, resolve_path=True
    ),
    default=os.getcwd,
)
def cli_web(
    agents_dir: str,
    default_llm_model: str | None = None,
    eval_storage_uri: str | None = None,
    log_level: str = "INFO",
    allow_origins: list[str] | None = None,
    host: str = "127.0.0.1",
    port: int = 8000,
    url_prefix: str | None = None,
    trace_to_cloud: bool = False,
    otel_to_cloud: bool = False,
    reload: bool = True,
    session_service_uri: str | None = None,
    artifact_service_uri: str | None = None,
    memory_service_uri: str | None = None,
    use_local_storage: bool = True,
    a2a: bool = False,
    reload_agents: bool = False,
    extra_plugins: list[str] | None = None,
    logo_text: str | None = None,
    logo_image_url: str | None = None,
    trigger_sources: list[str] | None = None,
    trigger_oidc_audience: str | None = None,
    trigger_oidc_service_accounts: list[str] | None = None,
    avatar_config: types.AvatarConfig | None = None,
    max_llm_calls: int | None = None,
) -> None:
  """Starts a FastAPI server with Web UI for agents.

  AGENTS_DIR: The directory of agents (where each subdirectory is a single
  agent containing `agent.py`, `__init__.py`, or `root_agent.yaml`) or a path
  pointing directly to a single agent folder.

  This server is intended for local development. Its endpoints are
  unauthenticated, so run it on a trusted network only and do not expose it to
  untrusted or public networks.

  Example:

    adk web --session_service_uri=[uri] --port=[port] path/to/agents_dir
  """
  reload = _check_windows_reload(reload)
  logs.setup_adk_logger(getattr(logging, log_level.upper()))
  ctx = click.get_current_context(silent=True)

  @asynccontextmanager
  async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    click.secho(
        f"""
+-----------------------------------------------------------------------------+
| ADK Web Server started                                                      |
|                                                                             |
| For local testing, access at http://{host}:{port}.{" "*(29 - len(str(port)))}|
+-----------------------------------------------------------------------------+
""",
        fg="green",
    )
    if ctx:
      ctx.meta["server_started"] = True
    yield  # Startup is done, now app is running
    click.secho(
        """
+-----------------------------------------------------------------------------+
| ADK Web Server shutting down...                                             |
+-----------------------------------------------------------------------------+
""",
        fg="green",
    )

  import uvicorn

  from .fast_api import get_fast_api_app

  app = get_fast_api_app(
      agents_dir=agents_dir,
      session_service_uri=session_service_uri,
      artifact_service_uri=artifact_service_uri,
      memory_service_uri=memory_service_uri,
      use_local_storage=use_local_storage,
      eval_storage_uri=eval_storage_uri,
      allow_origins=allow_origins,
      web=True,
      trace_to_cloud=trace_to_cloud,
      otel_to_cloud=otel_to_cloud,
      lifespan=_lifespan,
      a2a=a2a,
      host=host,
      bind_host=host,
      port=port,
      url_prefix=url_prefix,
      reload_agents=reload_agents,
      extra_plugins=extra_plugins,
      logo_text=logo_text,
      logo_image_url=logo_image_url,
      trigger_sources=trigger_sources,
      trigger_oidc_audience=trigger_oidc_audience,
      trigger_oidc_service_accounts=trigger_oidc_service_accounts,
      default_llm_model=default_llm_model,
      avatar_config=avatar_config,
      max_llm_calls=max_llm_calls,
  )
  config = uvicorn.Config(
      app,
      host=host,
      port=port,
      reload=reload,
  )

  server = uvicorn.Server(config)
  server.run()


@main.command("api_server")
@feature_options()
# The directory of agents, where each subdirectory is a single agent.
# By default, it is the current working directory
@click.argument(
    "agents_dir",
    type=click.Path(
        exists=True, dir_okay=True, file_okay=False, resolve_path=True
    ),
    default=os.getcwd(),
)
@fast_api_common_options()
@adk_services_options(default_use_local_storage=True)
@click.option(
    "--auto_create_session",
    is_flag=True,
    default=False,
    help=(
        "Automatically create a session if it doesn't exist when calling /run."
    ),
)
@click.option(
    "--with_ui",
    is_flag=True,
    default=False,
    help="Serve ADK Web UI if set.",
)
@click.option(
    "--gemini_enterprise_app_name",
    type=str,
    default=None,
    help=(
        "The app_name to register with Gemini Enterprise via"
        " https://docs.cloud.google.com/gemini/enterprise/docs/register-and-manage-an-adk-agent"
    ),
)
@click.option(
    "--express_mode",
    is_flag=True,
    default=False,
    help=(
        "Whether or not to initialize the server in express mode. This is only"
        " supported when gemini_enterprise_app_name is set. Defaults to"
        " False."
    ),
)
def cli_api_server(
    agents_dir: str,
    eval_storage_uri: str | None = None,
    log_level: str = "INFO",
    allow_origins: list[str] | None = None,
    host: str = "127.0.0.1",
    port: int = 8000,
    url_prefix: str | None = None,
    trace_to_cloud: bool = False,
    otel_to_cloud: bool = False,
    reload: bool = True,
    session_service_uri: str | None = None,
    artifact_service_uri: str | None = None,
    memory_service_uri: str | None = None,
    use_local_storage: bool = True,
    a2a: bool = False,
    reload_agents: bool = False,
    extra_plugins: list[str] | None = None,
    auto_create_session: bool = False,
    trigger_sources: list[str] | None = None,
    with_ui: bool = False,
    gemini_enterprise_app_name: str | None = None,
    express_mode: bool = False,
    trigger_oidc_audience: str | None = None,
    trigger_oidc_service_accounts: list[str] | None = None,
    avatar_config: types.AvatarConfig | None = None,
    max_llm_calls: int | None = None,
) -> None:
  """Starts a FastAPI server for agents.

  AGENTS_DIR: The directory of agents (where each subdirectory is a single
  agent containing `agent.py`, `__init__.py`, or `root_agent.yaml`) or a path
  pointing directly to a single agent folder.

  This server's endpoints are unauthenticated. Run it on a trusted network
  only, and put it behind your own authentication and authorization layer
  before exposing it to untrusted or public networks or serving multiple users.

  Example:

    adk api_server --session_service_uri=[uri] --port=[port] path/to/agents_dir
  """
  reload = _check_windows_reload(reload)
  if express_mode and not gemini_enterprise_app_name:
    raise click.UsageError(
        "--express_mode is only supported when --gemini_enterprise_app_name is"
        " set."
    )

  logs.setup_adk_logger(getattr(logging, log_level.upper()))
  ctx = click.get_current_context(silent=True)

  from contextlib import asynccontextmanager

  import uvicorn

  from .fast_api import get_fast_api_app

  @asynccontextmanager
  async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    if ctx:
      ctx.meta["server_started"] = True
    yield

  config = uvicorn.Config(
      get_fast_api_app(
          agents_dir=agents_dir,
          session_service_uri=session_service_uri,
          artifact_service_uri=artifact_service_uri,
          memory_service_uri=memory_service_uri,
          use_local_storage=use_local_storage,
          eval_storage_uri=eval_storage_uri,
          allow_origins=allow_origins,
          web=with_ui,
          trace_to_cloud=trace_to_cloud,
          otel_to_cloud=otel_to_cloud,
          a2a=a2a,
          host=host,
          bind_host=host,
          port=port,
          url_prefix=url_prefix,
          reload_agents=reload_agents,
          extra_plugins=extra_plugins,
          auto_create_session=auto_create_session,
          trigger_sources=trigger_sources,
          trigger_oidc_audience=trigger_oidc_audience,
          trigger_oidc_service_accounts=trigger_oidc_service_accounts,
          gemini_enterprise_app_name=gemini_enterprise_app_name,
          express_mode=express_mode,
          avatar_config=avatar_config,
          max_llm_calls=max_llm_calls,
          lifespan=_lifespan,
      ),
      host=host,
      port=port,
      reload=reload,
  )
  server = uvicorn.Server(config)
  server.run()


@deploy.command(
    "cloud_run",
    context_settings={
        "allow_extra_args": True,
    },
)
@click.option(
    "--project",
    type=str,
    help=(
        "Required. Google Cloud project to deploy the agent. When absent,"
        " default project from gcloud config is used."
    ),
)
@click.option(
    "--region",
    type=str,
    help=(
        "Required. Google Cloud region to deploy the agent. When absent,"
        " gcloud run deploy will prompt later."
    ),
)
@click.option(
    "--otel_to_cloud",
    is_flag=True,
    show_default=True,
    default=False,
    help=(
        "Optional. Whether to enable OpenTelemetry export to GCP for Cloud Run"
        " deployments."
    ),
)
# Kept as raw str (not parsed to list) — interpolated directly into Dockerfile CMD.
@click.option(
    "--trigger_sources",
    type=str,
    help=(
        "Optional. Comma-separated list of trigger sources to enable"
        " (e.g., 'pubsub,eventarc'). Registers /trigger/* endpoints"
        " for batch and event-driven agent invocations."
    ),
    default=None,
)
@click.option(
    "--trigger_oidc_audience",
    type=str,
    help=(
        "Optional. Expected audience for Google-signed OIDC bearer tokens"
        " on /apps/{app_name}/trigger/* endpoints."
    ),
    default=None,
)
@click.option(
    "--trigger_oidc_service_accounts",
    type=str,
    help=(
        "Optional. Comma-separated list of allowed service account emails"
        " for Google-signed OIDC tokens on /apps/{app_name}/trigger/*"
        " endpoints."
    ),
    default=None,
)
@click.option(
    "--with_cloud_run_sandbox",
    is_flag=True,
    show_default=True,
    default=False,
    help=(
        "Optional. Whether to enable the Cloud Run sandbox for code"
        " execution. Requires the 'gcloud beta run deploy' release track."
    ),
)
@click.option(
    "--extra_packages",
    multiple=True,
    type=str,
    default=(),
    help=(
        "Optional. Additional local package paths (a file or directory) to"
        " stage and deploy alongside the agent, and make importable in the"
        " deployed image. A wheel (.whl), source archive (.tar.gz, .tgz,"
        " .zip), or a project directory (setup.py, or pyproject.toml declaring"
        " [project] or [build-system], without a root __init__.py) is"
        " installed with pip. Any other entry"
        " is placed at `/app/<basename>` and `/app` is added to PYTHONPATH, so"
        " a top-level name that matches an installed dependency will shadow it"
        " at runtime; pick distinct names. Repeatable."
    ),
)
@deploy_options
@adk_services_options(default_use_local_storage=False)
@click.pass_context
def cli_deploy_cloud_run(
    ctx: click.Context,
    agent: str,
    project: str | None,
    region: str | None,
    service_name: str,
    app_name: str,
    temp_folder: str,
    port: int,
    trace_to_cloud: bool,
    otel_to_cloud: bool,
    with_ui: bool,
    adk_version: str,
    log_level: str,
    allow_origins: list[str] | None = None,
    session_service_uri: str | None = None,
    artifact_service_uri: str | None = None,
    memory_service_uri: str | None = None,
    use_local_storage: bool = False,
    a2a: bool = False,
    trigger_sources: str | None = None,
    with_cloud_run_sandbox: bool = False,
    trigger_oidc_audience: str | None = None,
    trigger_oidc_service_accounts: str | None = None,
    provider_args: tuple[str, ...] = (),
    env: tuple[str, ...] = (),
    extra_packages: tuple[str, ...] = (),
    python_version: str = "3.11",
) -> None:
  """Deploys an agent to Cloud Run.

  AGENT: The path to the agent source code folder.

  Use '--' to separate gcloud arguments from adk arguments.

  Examples:

    adk deploy cloud_run --project=[project] --region=[region] path/to/my_agent

    adk deploy cloud_run --project=[project] --region=[region] path/to/my_agent
      -- --no-allow-unauthenticated --min-instances=2
  """

  _warn_if_with_ui(with_ui)

  gcloud_args = ctx.args

  try:
    from . import cli_deploy

    cli_deploy.run(
        agent_folder=agent,
        provider="cloud_run",
        project=project,
        region=region,
        service_name=service_name,
        app_name=app_name,
        temp_folder=temp_folder,
        port=port,
        trace_to_cloud=trace_to_cloud,
        otel_to_cloud=otel_to_cloud,
        allow_origins=allow_origins,
        with_ui=with_ui,
        log_level=log_level,
        verbosity=log_level,
        adk_version=adk_version,
        session_service_uri=session_service_uri,
        artifact_service_uri=artifact_service_uri,
        memory_service_uri=memory_service_uri,
        use_local_storage=use_local_storage,
        a2a=a2a,
        trigger_sources=trigger_sources,
        trigger_oidc_audience=trigger_oidc_audience,
        trigger_oidc_service_accounts=trigger_oidc_service_accounts,
        provider_args=provider_args,
        env=env,
        extra_gcloud_args=tuple(gcloud_args),
        with_cloud_run_sandbox=with_cloud_run_sandbox,
        extra_packages=list(extra_packages),
        python_version=python_version,
    )
  except (click.ClickException, click.Abort):
    raise
  except Exception as e:
    click.secho(f"Deploy failed: {e}", fg="red", err=True)
    ctx.exit(1)


@deploy.command("docker", cls=HelpfulCommand)
@deploy_options
@adk_services_options(default_use_local_storage=True)
@click.pass_context
def cli_deploy_docker(
    ctx: click.Context,
    agent: str,
    service_name: str,
    app_name: str,
    temp_folder: str,
    port: int,
    trace_to_cloud: bool,
    with_ui: bool,
    adk_version: str,
    log_level: str,
    allow_origins: list[str] | None = None,
    session_service_uri: str | None = None,
    artifact_service_uri: str | None = None,
    memory_service_uri: str | None = None,
    use_local_storage: bool = True,
    a2a: bool = False,
    provider_args: tuple[str, ...] = (),
    env: tuple[str, ...] = (),
    python_version: str = "3.11",
) -> None:
  """Deploys an agent to a local Docker container."""
  _warn_if_with_ui(with_ui)
  try:
    from . import cli_deploy

    cli_deploy.run(
        agent_folder=agent,
        provider="docker",
        service_name=service_name,
        app_name=app_name,
        temp_folder=temp_folder,
        port=port,
        trace_to_cloud=trace_to_cloud,
        otel_to_cloud=False,
        allow_origins=allow_origins,
        with_ui=with_ui,
        log_level=log_level,
        verbosity=log_level,
        adk_version=adk_version,
        session_service_uri=session_service_uri,
        artifact_service_uri=artifact_service_uri,
        memory_service_uri=memory_service_uri,
        use_local_storage=use_local_storage,
        a2a=a2a,
        trigger_sources=None,
        provider_args=provider_args,
        env=env,
        python_version=python_version,
    )
  except (click.ClickException, click.Abort):
    raise
  except Exception as e:
    click.secho(f"Deploy failed: {e}", fg="red", err=True)
    ctx.exit(1)


@main.group()
def migrate() -> None:
  """ADK migration commands."""
  pass


@migrate.command("session", cls=HelpfulCommand)
@click.option(
    "--source_db_url",
    required=True,
    help=(
        "SQLAlchemy URL of source database in database session service, e.g."
        " sqlite:///source.db."
    ),
)
@click.option(
    "--dest_db_url",
    required=True,
    help=(
        "SQLAlchemy URL of destination database in database session service,"
        " e.g. sqlite:///dest.db."
    ),
)
@click.option(
    "--log_level",
    type=LOG_LEVELS,
    default="INFO",
    help="Optional. Set the logging level",
)
@click.option(  # type: ignore[untyped-decorator]
    "--allow-unsafe-unpickling",
    "--allow_unsafe_unpickling",
    is_flag=True,
    default=False,
    help=(
        "Optional. Allow unsafe pickle loading for trusted legacy session"
        " databases."
    ),
)
def cli_migrate_session(
    *,
    source_db_url: str,
    dest_db_url: str,
    log_level: str,
    allow_unsafe_unpickling: bool,
) -> None:
  """Migrates a session database to the latest schema version."""
  logs.setup_adk_logger(getattr(logging, log_level.upper()))
  try:
    from ..sessions.migration import migration_runner

    migration_runner.upgrade(
        source_db_url,
        dest_db_url,
        allow_unsafe_unpickling=allow_unsafe_unpickling,
    )
    click.secho("Migration check and upgrade process finished.", fg="green")
  except Exception as e:
    click.secho(f"Migration failed: {e}", fg="red", err=True)
    click.get_current_context().exit(1)


@deploy.command("agent_engine")
@click.option(
    "--api_key",
    type=str,
    default=None,
    help=(
        "Optional. The API key to use for Express Mode. If not"
        " provided, the API key from the GOOGLE_API_KEY environment variable"
        " will be used. It will only be used if GOOGLE_GENAI_USE_ENTERPRISE is"
        " true. (It will override GOOGLE_API_KEY in the .env file if it"
        " exists.)"
    ),
)
@click.option(
    "--project",
    type=str,
    default=None,
    help=(
        "Optional. Google Cloud project to deploy the agent. It will override"
        " GOOGLE_CLOUD_PROJECT in the .env file (if it exists). It will be"
        " ignored if api_key is set."
    ),
)
@click.option(
    "--region",
    type=str,
    default=None,
    help=(
        "Optional. Google Cloud region to deploy the agent. It will override"
        " GOOGLE_CLOUD_LOCATION in the .env file (if it exists). It will be"
        " ignored if api_key is set."
    ),
)
@click.option(
    "--staging_bucket",
    type=str,
    default=None,
    help="Deprecated. This argument is no longer required or used.",
    callback=_deprecate_parameter,
)
@click.option(
    "--agent_engine_id",
    type=str,
    default=None,
    help=(
        "Optional. ID of the Agent Engine instance to update if it exists"
        " (default: None, which means a new instance will be created). If"
        " project and region are set, this should be the resource ID, and the"
        " corresponding resource name in Agent Engine will be:"
        " `projects/{project}/locations/{region}/reasoningEngines/{agent_engine_id}`."
        " If api_key is set, then agent_engine_id is required to be the full"
        " resource name (i.e. `projects/*/locations/*/reasoningEngines/*`)."
    ),
)
@click.option(
    "--update_if_exists",
    is_flag=True,
    default=False,
    help=(
        "Optional. If no --agent_engine_id is given and exactly one Agent"
        " Runtime with the same display name exists in the project/region,"
        " update it in place instead of creating a new instance. Fails if"
        " multiple instances share the display name."
    ),
)
@click.option(
    "--trace_to_cloud/--no-trace_to_cloud",
    type=bool,
    is_flag=True,
    show_default=True,
    default=None,
    help=" NOTE: This flag is deprecated and will be removed in the future.",
    callback=_deprecate_trace_to_cloud,
)
@click.option(
    "--otel_to_cloud",
    type=bool,
    is_flag=True,
    show_default=True,
    default=None,
    help="Optional. Whether to enable OpenTelemetry for Agent Engine.",
)
@click.option(
    "--display_name",
    type=str,
    show_default=True,
    default="",
    help="Optional. Display name of the agent in Agent Engine.",
)
@click.option(
    "--description",
    type=str,
    show_default=True,
    default="",
    help="Optional. Description of the agent in Agent Engine.",
)
@click.option(
    "--adk_app",
    type=str,
    default=None,
    help=" NOTE: This flag is deprecated and will be removed in the future.",
    callback=_deprecate_parameter,
)
@click.option(
    "--temp_folder",
    type=str,
    default=None,
    help=(
        "Optional. Temp folder for the generated Agent Engine source files."
        " If the folder already exists, its contents will be removed."
        " (default: a timestamped folder in the current working directory)."
    ),
)
@click.option(
    "--adk_app_object",
    type=str,
    default=None,
    help=" NOTE: This flag is deprecated and will be removed in the future.",
    callback=_deprecate_parameter,
)
@click.option(
    "--env_file",
    type=str,
    default="",
    help=" NOTE: This flag is deprecated and will be removed in the future.",
    callback=_deprecate_parameter,
)
@click.option(
    "--requirements_file",
    type=str,
    default="",
    help=" NOTE: This flag is deprecated and will be removed in the future.",
    callback=_deprecate_parameter,
)
@click.option(
    "--absolutize_imports",
    type=bool,
    default=False,
    help=" NOTE: This flag is deprecated and will be removed in the future.",
    callback=_deprecate_parameter,
)
@click.option(
    "--agent_engine_config_file",
    type=str,
    default="",
    help=(
        "Optional. The filepath to the `.agent_engine_config.json` file to use."
        " The values in this file will be overridden by the values set by other"
        " flags. (default: the `.agent_engine_config.json` file in the `agent`"
        " directory, if any.)"
    ),
)
@click.option(
    "--validate-agent-import/--no-validate-agent-import",
    default=None,
    help=(
        "Optional. Validate that the agent can be loaded at container startup"
        " before starting the server (enabled by default). Pass"
        " `--no-validate-agent-import` to skip."
    ),
)
@click.option(
    "--skip-agent-import-validation",
    "skip_agent_import_validation_alias",
    is_flag=True,
    default=False,
    help=(
        "Optional. Alias for `--no-validate-agent-import`; skips the"
        " container startup agent import validation."
    ),
)
# Kept as raw str (not parsed to list) — interpolated directly into Dockerfile CMD.
@click.option(
    "--trigger_sources",
    type=str,
    help=(
        "Optional. Comma-separated list of trigger sources to enable"
        " (e.g., 'pubsub,eventarc'). Registers /trigger/* endpoints"
        " for batch and event-driven agent invocations."
    ),
    default=None,
)
@click.option(
    "--trigger_oidc_audience",
    type=str,
    help=(
        "Optional. Expected audience for Google-signed OIDC bearer tokens"
        " on /apps/{app_name}/trigger/* endpoints."
    ),
    default=None,
)
@click.option(
    "--trigger_oidc_service_accounts",
    type=str,
    help=(
        "Optional. Comma-separated list of allowed service account emails"
        " for Google-signed OIDC tokens on /apps/{app_name}/trigger/*"
        " endpoints."
    ),
    default=None,
)
@click.option(
    "--adk_version",
    type=str,
    default=version.__version__,
    show_default=True,
    help=(
        "Optional. The ADK version used in Agent Engine deployment. (default: "
        " the version in the dev environment)"
    ),
)
@click.option(
    "--python_version",
    type=str,
    default=None,
    help=(
        "Optional. The Python version used in the container image. Overrides"
        " `python_version` in `.agent_engine_config.json` when both are set."
        " (default: `python_version` from `.agent_engine_config.json`, or"
        " 3.11)"
    ),
)
@click.option(
    "--extra_packages",
    multiple=True,
    type=str,
    default=(),
    help=(
        "Optional. Additional local package paths (a file or directory) to"
        " stage and deploy alongside the agent, and make importable in the"
        " deployed image. A wheel (.whl), source archive (.tar.gz, .tgz,"
        " .zip), or a project directory (setup.py, or pyproject.toml declaring"
        " [project] or [build-system], without a root __init__.py) is"
        " installed with pip. Any other entry"
        " is placed at `/app/<basename>` and `/app` is added to PYTHONPATH, so"
        " a top-level name that matches an installed dependency will shadow it"
        " at runtime; pick distinct names. Repeatable."
    ),
)
@click.option(
    "--worker_pool",
    type=str,
    default=None,
    help=(
        "Optional. Cloud Build private worker pool resource name used to build"
        " the Agent Engine container image. Format:"
        " projects/{project}/locations/{location}/workerPools/{pool}."
        " Required for VPC-SC / private-network environments that cannot use"
        " the default public Cloud Build pool. Overrides `worker_pool` or"
        " `build_config.worker_pool` in `.agent_engine_config.json`."
    ),
)
@click.option(
    "--service_account",
    type=str,
    default=None,
    help=(
        "Optional. Google Cloud service account email used as the Agent Engine"
        " runtime identity (e.g. my-agent@my-project.iam.gserviceaccount.com)."
        " Overrides GOOGLE_CLOUD_SERVICE_ACCOUNT in the .env file and"
        " service_account in .agent_engine_config.json. When omitted, Agent"
        " Engine uses its default service agent."
    ),
)
@adk_services_options(default_use_local_storage=False)
@click.argument(
    "agent",
    type=click.Path(
        exists=True, dir_okay=True, file_okay=False, resolve_path=True
    ),
)
def cli_deploy_agent_engine(
    agent: str,
    project: str | None,
    region: str | None,
    staging_bucket: str | None,
    agent_engine_id: str | None,
    trace_to_cloud: bool | None,
    otel_to_cloud: bool | None,
    api_key: str | None,
    display_name: str,
    description: str,
    adk_app: str | None,
    adk_app_object: str | None,
    temp_folder: str | None,
    env_file: str,
    requirements_file: str,
    absolutize_imports: bool,
    agent_engine_config_file: str,
    # Defaults to `False` for backwards compatibility with direct Python
    # callers; Click passes `None` from `@click.option(..., default=None)` on
    # CLI invocations, which enables validation by default.
    validate_agent_import: bool | None = False,
    skip_agent_import_validation_alias: bool = False,
    adk_version: str | None = None,
    trigger_sources: str | None = None,
    artifact_service_uri: str | None = None,
    memory_service_uri: str | None = None,
    session_service_uri: str | None = None,
    use_local_storage: bool = False,
    extra_packages: tuple[str, ...] = (),
    worker_pool: str | None = None,
    trigger_oidc_audience: str | None = None,
    trigger_oidc_service_accounts: str | None = None,
    service_account: str | None = None,
    python_version: str | None = None,
    update_if_exists: bool = False,
) -> None:
  """Deploys an agent to Agent Engine.

  Example:

    \b
    # With Express Mode API Key
    adk deploy agent_engine --api_key=[api_key] my_agent

    \b
    # With Google Cloud Project and Region
    adk deploy agent_engine --project=[project] --region=[region]
      --display_name=[app_name] my_agent

    \b
    # With a private Cloud Build worker pool (VPC-SC / private network)
    adk deploy agent_engine --project=[project] --region=[region]
      --worker_pool=projects/[project]/locations/[region]/workerPools/[pool]
      my_agent

    \b
    # With a custom runtime service account
    adk deploy agent_engine --project=[project] --region=[region]
      --service_account=my-agent@[project].iam.gserviceaccount.com
      my_agent
  """
  # The deploy path logs progress on both `agentplatform_genai.runtimes` and
  # `agentplatform_genai.agentengines`; raise the parent so neither is lost.
  logging.getLogger("agentplatform_genai").setLevel(logging.INFO)
  try:
    if agent_engine_id and update_if_exists:
      raise click.UsageError(
          "Do not pass both --agent_engine_id and --update_if_exists."
      )
    if validate_agent_import and skip_agent_import_validation_alias:
      raise click.UsageError(
          "Do not pass both --validate-agent-import and"
          " --skip-agent-import-validation."
      )
    should_skip_import_validation = skip_agent_import_validation_alias or (
        validate_agent_import is not None and not validate_agent_import
    )
    from . import cli_deploy

    cli_deploy.to_agent_engine(
        agent_folder=agent,
        project=project,
        region=region,
        agent_engine_id=agent_engine_id,
        trace_to_cloud=trace_to_cloud,
        otel_to_cloud=otel_to_cloud,
        api_key=api_key,
        adk_app_object=adk_app_object,
        display_name=display_name,
        description=description,
        adk_app=adk_app,
        temp_folder=temp_folder,
        env_file=env_file,
        requirements_file=requirements_file,
        absolutize_imports=absolutize_imports,
        agent_engine_config_file=agent_engine_config_file,
        skip_agent_import_validation=should_skip_import_validation,
        trigger_sources=trigger_sources,
        trigger_oidc_audience=trigger_oidc_audience,
        trigger_oidc_service_accounts=trigger_oidc_service_accounts,
        artifact_service_uri=artifact_service_uri,
        memory_service_uri=memory_service_uri,
        session_service_uri=session_service_uri,
        adk_version=adk_version,
        extra_packages=list(extra_packages),
        worker_pool=worker_pool,
        service_account=service_account,
        python_version=python_version,
        update_if_exists=update_if_exists,
    )
  except (click.ClickException, click.Abort):
    raise
  except Exception as e:
    click.secho(f"Deploy failed: {e}", fg="red", err=True)
    click.get_current_context().exit(1)


@deploy.command("gke")
@click.option(
    "--project",
    type=str,
    help=(
        "Required. Google Cloud project to deploy the agent. When absent,"
        " default project from gcloud config is used."
    ),
)
@click.option(
    "--region",
    type=str,
    help=(
        "Required. Google Cloud region to deploy the agent. When absent,"
        " gcloud run deploy will prompt later."
    ),
)
@click.option(
    "--cluster_name",
    type=str,
    help="Required. The name of the GKE cluster.",
)
@click.option(
    "--service_name",
    type=str,
    default="adk-default-service-name",
    help=(
        "Optional. The service name to use in GKE (default:"
        " 'adk-default-service-name')."
    ),
)
@click.option(
    "--app_name",
    type=str,
    default="",
    help=(
        "Optional. App name of the ADK API server (default: the folder name"
        " of the AGENT source code)."
    ),
)
@click.option(
    "--port",
    type=int,
    default=8000,
    help="Optional. The port of the ADK API server (default: 8000).",
)
@click.option(
    "--trace_to_cloud",
    is_flag=True,
    show_default=True,
    default=False,
    help="Optional. Whether to enable Cloud Trace for GKE.",
)
@click.option(
    "--otel_to_cloud",
    is_flag=True,
    show_default=True,
    default=False,
    help="Optional. Whether to enable OpenTelemetry for GKE.",
)
@click.option(
    "--with_ui",
    is_flag=True,
    show_default=True,
    default=False,
    help=(
        "Optional. Deploy ADK Web UI if set. (default: deploy ADK API server"
        " only). WARNING: The web UI is for development and testing only — do"
        " not use in production."
    ),
)
@click.option(
    "--log_level",
    type=LOG_LEVELS,
    default="INFO",
    help="Optional. Set the logging level",
)
@click.option(
    "--service_type",
    type=click.Choice(["ClusterIP", "LoadBalancer"], case_sensitive=True),
    default="ClusterIP",
    show_default=True,
    help=(
        "Optional. The Kubernetes Service type for the deployed agent."
        " ClusterIP (default) keeps the service cluster-internal;"
        " use LoadBalancer to expose a public IP."
    ),
)
@click.option(
    "--temp_folder",
    type=str,
    default=os.path.join(
        tempfile.gettempdir(),
        "gke_deploy_src",
        datetime.now().strftime("%Y%m%d_%H%M%S"),
    ),
    help=(
        "Optional. Temp folder for the generated GKE source files"
        " (default: a timestamped folder in the system temp directory)."
    ),
)
@click.option(
    "--adk_version",
    type=str,
    default=version.__version__,
    show_default=True,
    help=(
        "Optional. The ADK version used in GKE deployment. (default: the"
        " version in the dev environment)"
    ),
)
@click.option(
    "--python_version",
    type=str,
    default="3.11",
    show_default=True,
    help=(
        "Optional. The Python version used in the container image"
        " (default: 3.11)."
    ),
)
# Kept as raw str (not parsed to list) — interpolated directly into Dockerfile CMD.
@click.option(
    "--trigger_sources",
    type=str,
    help=(
        "Optional. Comma-separated list of trigger sources to enable"
        " (e.g., 'pubsub,eventarc'). Registers /trigger/* endpoints"
        " for batch and event-driven agent invocations."
    ),
    default=None,
)
@click.option(
    "--trigger_oidc_audience",
    type=str,
    help=(
        "Optional. Expected audience for Google-signed OIDC bearer tokens"
        " on /apps/{app_name}/trigger/* endpoints."
    ),
    default=None,
)
@click.option(
    "--trigger_oidc_service_accounts",
    type=str,
    help=(
        "Optional. Comma-separated list of allowed service account emails"
        " for Google-signed OIDC tokens on /apps/{app_name}/trigger/*"
        " endpoints."
    ),
    default=None,
)
@click.option(
    "--extra_packages",
    multiple=True,
    type=str,
    default=(),
    help=(
        "Optional. Additional local package paths (a file or directory) to"
        " stage and deploy alongside the agent, and make importable in the"
        " deployed image. A wheel (.whl), source archive (.tar.gz, .tgz,"
        " .zip), or a project directory (setup.py, or pyproject.toml declaring"
        " [project] or [build-system], without a root __init__.py) is"
        " installed with pip. Any other entry"
        " is placed at `/app/<basename>` and `/app` is added to PYTHONPATH, so"
        " a top-level name that matches an installed dependency will shadow it"
        " at runtime; pick distinct names. Repeatable."
    ),
)
@adk_services_options(default_use_local_storage=False)
@click.argument(
    "agent",
    type=click.Path(
        exists=True, dir_okay=True, file_okay=False, resolve_path=True
    ),
)
def cli_deploy_gke(
    agent: str,
    project: str | None,
    region: str | None,
    cluster_name: str,
    service_name: str,
    app_name: str,
    temp_folder: str,
    port: int,
    trace_to_cloud: bool,
    otel_to_cloud: bool,
    with_ui: bool,
    adk_version: str,
    service_type: str,
    log_level: str | None = None,
    session_service_uri: str | None = None,
    artifact_service_uri: str | None = None,
    memory_service_uri: str | None = None,
    use_local_storage: bool = False,
    trigger_sources: str | None = None,
    trigger_oidc_audience: str | None = None,
    trigger_oidc_service_accounts: str | None = None,
    extra_packages: tuple[str, ...] = (),
    python_version: str = "3.11",
) -> None:
  """Deploys an agent to GKE.

  AGENT: The path to the agent source code folder.

  Example:

    adk deploy gke --project=[project] --region=[region]
      --cluster_name=[cluster_name] path/to/my_agent
  """
  try:
    _warn_if_with_ui(with_ui)
    from . import cli_deploy

    cli_deploy.to_gke(
        agent_folder=agent,
        project=project,
        region=region,
        cluster_name=cluster_name,
        service_name=service_name,
        app_name=app_name,
        temp_folder=temp_folder,
        port=port,
        trace_to_cloud=trace_to_cloud,
        otel_to_cloud=otel_to_cloud,
        with_ui=with_ui,
        # --log_level is a Choice defaulting to "INFO"; click never passes None.
        log_level=cast(str, log_level),
        adk_version=adk_version,
        # --service_type is a click.Choice of these two values.
        service_type=cast("Literal['ClusterIP', 'LoadBalancer']", service_type),
        session_service_uri=session_service_uri,
        artifact_service_uri=artifact_service_uri,
        memory_service_uri=memory_service_uri,
        use_local_storage=use_local_storage,
        trigger_sources=trigger_sources,
        trigger_oidc_audience=trigger_oidc_audience,
        trigger_oidc_service_accounts=trigger_oidc_service_accounts,
        extra_packages=list(extra_packages),
        python_version=python_version,
    )
  except (click.ClickException, click.Abort):
    raise
  except Exception as e:
    click.secho(f"Deploy failed: {e}", fg="red", err=True)
    click.get_current_context().exit(1)


main.add_command(generate_agent_card)
