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

"""Utilities for instruction templates and session state injection."""

from __future__ import annotations

import logging
import re
from typing import Awaitable
from typing import Callable

from google.genai import types
from typing_extensions import TypeAlias

from ....agents.readonly_context import ReadonlyContext
from ....sessions.state import State
from ....tools import load_artifacts_tool

__all__ = [
    'InstructionProvider',
    'inject_session_state',
]

logger = logging.getLogger('google_adk.' + __name__)

# Type alias for agent instruction providers: a callable that receives a
# ReadonlyContext and returns an instruction string (sync or async).
InstructionProvider: TypeAlias = Callable[
    [ReadonlyContext], str | Awaitable[str]
]

_TEMPLATE_VAR_PATTERN = re.compile(r'(?<![\$\{\\]){+[^{}]*}+')


def _artifact_to_text(artifact: object, artifact_name: str) -> str:
  """Renders a loaded artifact as instruction text."""
  if isinstance(artifact, types.Part):
    safe = load_artifacts_tool.as_safe_part_for_llm(artifact, artifact_name)
    if safe.text is not None:
      return safe.text
  return str(artifact)


async def inject_session_state(
    template: str,
    readonly_context: ReadonlyContext,
    use_jinja2: bool = False,
) -> str:
  """Populates values in the instruction template, e.g. state, artifact, etc.

  This method is intended to be used in InstructionProvider based instruction
  and global_instruction which are called with readonly_context.

  e.g.
  ```
  ...
  from google.adk.flows.llm_flows.prompt import inject_session_state

  async def build_instruction(
      readonly_context: ReadonlyContext,
  ) -> str:
    return await inject_session_state(
        'You can inject a state variable like {var_name} or an artifact '
        '{artifact.file_name} into the instruction template.',
        readonly_context,
    )

  agent = Agent(
      model="gemini-3.5-flash",
      name="agent",
      instruction=build_instruction,
  )
  ```

  For more expressive templates with conditionals and loops, set
  ``use_jinja2=True``.  Session state variables are available directly by
  name (``{{ var_name }}``) and under the read-only ``state`` mapping (e.g.
  ``{{ state['user:name'] }}``) for keys containing colons, and artifacts can be
  loaded with the async ``artifact`` helper (``{{ artifact("file_name") }}``).

  e.g.
  ```
  async def build_instruction(
      readonly_context: ReadonlyContext,
  ) -> str:
    return await inject_session_state(
        '{% if user_name %}Hello {{ user_name }}!{% endif %}',
        readonly_context,
        use_jinja2=True,
    )
  ```

  Args:
    template: The instruction template.
    readonly_context: The read-only context.
    use_jinja2: If True, render the template with Jinja2 instead of the
      default regex-based engine.  Defaults to False for backward
      compatibility.  Jinja2 is an optional dependency and must be installed
      separately to use this.

  Returns:
    The instruction template with values populated.
  """
  if use_jinja2:
    return await _render_with_jinja2(template, readonly_context)
  return await _render_with_regex(template, readonly_context)


async def _render_with_regex(
    template: str,
    readonly_context: ReadonlyContext,
) -> str:
  """Renders *template* using the legacy regex-based substitution engine."""

  # The substitution pattern requires a '{', so a template without one can
  # never match. Return it as-is to avoid the regex scan on every LLM call,
  # which is the common case for static instructions.
  if '{' not in template:
    return template

  invocation_context = readonly_context._invocation_context

  async def _async_sub(
      pattern: re.Pattern[str],
      repl_async_fn: Callable[[re.Match[str]], Awaitable[str]],
      string: str,
  ) -> str:
    result = []
    last_end = 0
    for match in re.finditer(pattern, string):
      result.append(string[last_end : match.start()])
      replacement = await repl_async_fn(match)
      result.append(replacement)
      last_end = match.end()
    result.append(string[last_end:])
    return ''.join(result)

  async def _replace_match(match: re.Match[str]) -> str:
    var_name = match.group().lstrip('{').rstrip('}').strip()
    optional = False
    if var_name.endswith('?'):
      optional = True
      var_name = var_name.removesuffix('?')
    if var_name.startswith('artifact.'):
      var_name = var_name.removeprefix('artifact.')
      if invocation_context.artifact_service is None:
        raise ValueError('Artifact service is not initialized.')
      artifact = await invocation_context.artifact_service.load_artifact(
          app_name=invocation_context.session.app_name,
          user_id=invocation_context.session.user_id,
          session_id=invocation_context.session.id,
          filename=var_name,
      )
      if artifact is None:
        if optional:
          logger.debug(
              'Artifact %s not found, replacing with empty string', var_name
          )
          return ''
        else:
          raise KeyError(
              f"Artifact '{var_name}' not found in agent"
              f" '{readonly_context.agent_name}'."
          )
      return _artifact_to_text(artifact, var_name)
    else:
      if not _is_valid_state_name(var_name):
        return str(match.group())
      if var_name in invocation_context.session.state:
        value = invocation_context.session.state[var_name]
        if value is None:
          return ''
        return str(value)
      else:
        if optional:
          logger.debug(
              'Context variable %s not found, replacing with empty string',
              var_name,
          )
          return ''
        else:
          raise KeyError(
              f'Context variable not found: `{var_name}` in agent'
              f" '{readonly_context.agent_name}'."
          )

  return await _async_sub(_TEMPLATE_VAR_PATTERN, _replace_match, template)


async def _render_with_jinja2(
    template: str,
    readonly_context: ReadonlyContext,
) -> str:
  """Renders *template* using a sandboxed Jinja2 environment.

  Session state variables are exposed as top-level template variables and
  under the read-only ``state`` mapping (e.g. ``{{ state['user:name'] }}``).
  Artifacts can be loaded with the ``artifact(filename)`` async callable
  available inside the template.

  Jinja2 is not a required dependency, so it is imported here rather than at
  module scope, where it would be pulled in by every import of this package.

  Args:
    template: A Jinja2 template string.
    readonly_context: The read-only context.

  Returns:
    The rendered string.

  Raises:
    ImportError: If the optional jinja2 package is not installed.
  """
  try:
    import jinja2
    from jinja2.sandbox import SandboxedEnvironment
  except ImportError as e:
    raise ImportError(
        'Rendering an instruction with Jinja2 requires the optional jinja2'
        ' package. Install it with: pip install jinja2'
    ) from e

  invocation_context = readonly_context._invocation_context

  async def _load_artifact(filename: str) -> str:
    if invocation_context.artifact_service is None:
      raise ValueError('Artifact service is not initialized.')
    artifact = await invocation_context.artifact_service.load_artifact(
        app_name=invocation_context.session.app_name,
        user_id=invocation_context.session.user_id,
        session_id=invocation_context.session.id,
        filename=filename,
    )
    if artifact is None:
      raise KeyError(
          f"Artifact '{filename}' not found in agent"
          f" '{readonly_context.agent_name}'."
      )
    return _artifact_to_text(artifact, filename)

  class _FalsyStrictUndefined(jinja2.StrictUndefined):
    """Fails when a missing variable is rendered, but tests as false.

    Plain ``StrictUndefined`` also fails on a truth test, so the documented
    ``{% if user_name %}`` guard raised exactly when ``user_name`` was absent.
    """

    def __bool__(self) -> bool:
      return False

  env = SandboxedEnvironment(
      enable_async=True,
      undefined=_FalsyStrictUndefined,
      autoescape=False,
  )
  jinja_template = env.from_string(template)

  context_vars = dict(invocation_context.session.state)
  context_vars['state'] = readonly_context.state
  context_vars['artifact'] = _load_artifact

  return await jinja_template.render_async(**context_vars)


def _is_valid_state_name(var_name: str) -> bool:
  """Checks if the variable name is a valid state name.

  Valid state is either:
    - Valid identifier
    - <Valid prefix>:<Valid identifier>
  All the others will just return as it is.

  Args:
    var_name: The variable name to check.

  Returns:
    True if the variable name is a valid state name, False otherwise.
  """
  parts = var_name.split(':')
  if len(parts) == 1:
    return var_name.isidentifier()

  if len(parts) == 2:
    prefixes = [State.APP_PREFIX, State.USER_PREFIX, State.TEMP_PREFIX]
    if (parts[0] + ':') in prefixes:
      return parts[1].isidentifier()
  return False
