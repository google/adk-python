# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may in obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import importlib
import inspect as _inspect
from typing import Any
from typing import TYPE_CHECKING

from .base_plugin import BasePlugin
from .plugin_manager import PluginManager

if TYPE_CHECKING:
  from ..tools.model_consult._force_escalation_plugin import ForceEscalationPlugin
  from ..tools.model_consult._observability_plugin import ModelConsultObservabilityPlugin
  from ._bigquery_agent_analytics_eval_sql import build_eval_session_query_sql
  from ._bigquery_agent_analytics_eval_sql import build_eval_turn_query_sql
  from ._callback_helpers import ToolResultClassification
  from ._callback_helpers import ToolResultClassifier
  from ._reflect_retry_model_plugin import ReflectAndRetryModelPlugin
  from ._tool_call_integrity_plugin import ToolCallIntegrityError
  from ._tool_call_integrity_plugin import ToolCallIntegrityPlugin
  from ._tool_result_context_plugin import OffloadPolicy
  from ._tool_result_context_plugin import ToolResultContextConfig
  from ._tool_result_context_plugin import ToolResultContextPlugin
  from .auto_tracing_plugin import AutoTracingPlugin
  from .bigquery_agent_analytics_plugin import BigQueryAgentAnalyticsPlugin
  from .context_filter_plugin import ContextFilterPlugin
  from .debug_logging_plugin import DebugLoggingPlugin
  from .global_instruction_plugin import GlobalInstructionPlugin
  from .logging_plugin import LoggingPlugin
  from .reflect_retry_tool_plugin import ReflectAndRetryToolPlugin
  from .save_files_as_artifacts_plugin import SaveFilesAsArtifactsPlugin

__all__ = [
    "AutoTracingPlugin",
    "BasePlugin",
    "BigQueryAgentAnalyticsPlugin",
    "ContextFilterPlugin",
    "DebugLoggingPlugin",
    "ForceEscalationPlugin",
    "GlobalInstructionPlugin",
    "LoggingPlugin",
    "ModelConsultObservabilityPlugin",
    "OffloadPolicy",
    "PluginManager",
    "ReflectAndRetryModelPlugin",
    "ReflectAndRetryToolPlugin",
    "SaveFilesAsArtifactsPlugin",
    "ToolCallIntegrityError",
    "ToolCallIntegrityPlugin",
    "ToolResultClassification",
    "ToolResultClassifier",
    "ToolResultContextConfig",
    "ToolResultContextPlugin",
    "build_eval_session_query_sql",
    "build_eval_turn_query_sql",
]

_LAZY_MEMBERS: dict[str, str] = {
    "AutoTracingPlugin": "auto_tracing_plugin",
    "BigQueryAgentAnalyticsPlugin": "bigquery_agent_analytics_plugin",
    "ContextFilterPlugin": "context_filter_plugin",
    "DebugLoggingPlugin": "debug_logging_plugin",
    "ForceEscalationPlugin": "..tools.model_consult._force_escalation_plugin",
    "GlobalInstructionPlugin": "global_instruction_plugin",
    "LoggingPlugin": "logging_plugin",
    "ModelConsultObservabilityPlugin": (
        "..tools.model_consult._observability_plugin"
    ),
    "OffloadPolicy": "_tool_result_context_plugin",
    "ReflectAndRetryModelPlugin": "_reflect_retry_model_plugin",
    "ReflectAndRetryToolPlugin": "reflect_retry_tool_plugin",
    "SaveFilesAsArtifactsPlugin": "save_files_as_artifacts_plugin",
    "ToolCallIntegrityError": "_tool_call_integrity_plugin",
    "ToolCallIntegrityPlugin": "_tool_call_integrity_plugin",
    "ToolResultClassification": "_callback_helpers",
    "ToolResultClassifier": "_callback_helpers",
    "ToolResultContextConfig": "_tool_result_context_plugin",
    "ToolResultContextPlugin": "_tool_result_context_plugin",
    # Need only the standard library, unlike BigQueryAgentAnalyticsPlugin.
    "build_eval_session_query_sql": "_bigquery_agent_analytics_eval_sql",
    "build_eval_turn_query_sql": "_bigquery_agent_analytics_eval_sql",
}


def __getattr__(name: str) -> Any:
  if name in _LAZY_MEMBERS:
    target = _LAZY_MEMBERS[name]
    module_name = target if target.startswith(".") else f".{target}"
    try:
      module = importlib.import_module(module_name, __name__)
    except ModuleNotFoundError as e:
      if name == "BigQueryAgentAnalyticsPlugin":
        from ..utils._dependency import missing_extra

        raise missing_extra(
            "google-cloud-bigquery", "bigquery-analytics"
        ) from e
      raise
    return vars(module)[name]
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
  """Lists module attributes, exposing lazy exports except to freezegun.

  When called directly from ``freezegun``, omits lazy exports:
  ``freezegun``'s ``sys.modules`` attribute scanner calls ``getattr()`` on
  every entry in ``dir(module)`` while ``datetime`` is monkey-patched, which
  otherwise eagerly imports ``pandas``/``pyarrow`` via
  ``BigQueryAgentAnalyticsPlugin`` and triggers a ``pandas``/``NaTType``
  ``SIGABRT`` on Python 3.14. Future refactors (such as migrating to
  ``google.adk.utils._lazy.accessors``) must preserve this guard.

  Returns:
    ``sorted(globals())`` when called from ``freezegun`` or a ``freezegun.*``
    submodule; otherwise ``sorted(set(globals()) | set(__all__))`` so lazily
    imported exports remain discoverable via ``dir()``, IDE tab completion, and
    Sphinx autodoc without eagerly loading optional plugin modules, while
    preserving module dunders and already-loaded submodules.
  """
  caller = None
  frame = _inspect.currentframe()
  try:
    caller = frame.f_back if frame is not None else None
    caller_module = (
        str(caller.f_globals.get("__name__", "")) if caller is not None else ""
    )
  finally:
    del caller, frame
  if caller_module == "freezegun" or caller_module.startswith("freezegun."):
    return sorted(globals())
  return sorted(set(globals()) | set(__all__))
