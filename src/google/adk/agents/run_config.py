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

import logging
import os
import sys
from typing import Any
import warnings

from google.genai import types
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import field_validator
from pydantic import model_validator

from ..models._service_tier import ServiceTier
from ..sessions.base_session_service import GetSessionConfig
from ..telemetry.context import TelemetryConfig
from ._streaming_mode import StreamingMode

logger = logging.getLogger('google_adk.' + __name__)

_DEFAULT_MAX_LLM_CALLS = 500


def _default_max_llm_calls() -> int:
  """Resolves the default max LLM calls limit from environment or fallback."""
  if env_val := os.getenv('ADK_MAX_LLM_CALLS'):
    try:
      return int(env_val)
    except ValueError:
      logger.warning(
          'Invalid value for ADK_MAX_LLM_CALLS env var: %s. Using default %s.',
          env_val,
          _DEFAULT_MAX_LLM_CALLS,
      )
  return _DEFAULT_MAX_LLM_CALLS


class ToolThreadPoolConfig(BaseModel):
  """Configuration for the tool thread pool executor.

  Set through `RunConfig.tool_thread_pool_config`. Outside live mode,
  synchronous `FunctionTool` and `FunctionNode` callables (including callable
  `require_confirmation` predicates) run on the pool in both `LlmAgent` tool
  calls and direct `Workflow` execution.

  Without this config, the synchronous functions of the Google Cloud toolsets
  (BigQuery, Bigtable, Data Agent, Pub/Sub, Spanner and Cloud Storage) still
  run off the event loop, on a default pool of 4 workers shared by every
  invocation on that event loop. Set `max_workers` here to give them more.

  Timeout and retry caveat: Python threads cannot be forcibly preempted, so if
  a node or caller times out (`NodeTimeoutError`) or cancels while a synchronous
  callable is in flight, awaiting resumes immediately on schedule while the
  worker thread continues running until the call returns (holding a
  `max_workers` slot and potentially overlapping with retry attempts).

  Attributes:
    max_workers: Maximum number of worker threads in the pool. Defaults to 4.
  """

  model_config = ConfigDict(
      extra='forbid',
  )

  max_workers: int = Field(
      default=4,
      description='Maximum number of worker threads in the pool.',
      ge=1,
  )


class RunConfig(BaseModel):
  """Configs for runtime behavior of agents.

  The configs here will be overridden by agent-specific configurations.
  """

  model_config = ConfigDict(
      extra='forbid',
  )
  """The pydantic model config."""

  speech_config: types.SpeechConfig | None = None
  """Speech configuration for the live agent."""

  http_options: types.HttpOptions | None = None
  """HTTP options for the agent execution (e.g. custom headers)."""

  labels: dict[str, str] | None = None
  """User labels for the current invocation (e.g. for billing/attribution)."""

  service_tier: ServiceTier | str | None = None
  """Serving tier for the model calls of this run.

  Reaches models that call the interactions API through `Gemini`, and nothing
  else. A model on the generate_content path has no serving tier of its own
  and ignores it. `ManagedAgent` ignores it too, despite being on the
  interactions API: it calls `interactions.create` from its own execution
  loop instead of going through a model, so it never reads this. Leave unset
  to use the default tier.

  A plain string is accepted alongside the enum, so a tier the backend adds
  before ADK learns about it still works; unknown values are rejected by the
  backend.

  `ServiceTier.DEFERRED` queues each model call to run on off-peak capacity,
  so it waits for room instead of being turned away when capacity is tight.
  ADK waits for the queued result before yielding, which means the run takes
  as long as the queue does, and an agent that calls tools queues once per
  turn rather than once per run. It cannot be combined with
  `StreamingMode.SSE`.
  """

  response_modalities: list[types.Modality] | None = None
  """The output modalities. If not set, it defaults to AUDIO."""

  avatar_config: types.AvatarConfig | None = None
  """Avatar configuration for the live agent."""

  save_input_blobs_as_artifacts: bool = Field(
      default=False,
      deprecated=True,
      description=(
          'Whether or not to save the input blobs as artifacts. DEPRECATED: Use'
          ' SaveFilesAsArtifactsPlugin instead for better control and'
          ' flexibility. See google.adk.plugins.SaveFilesAsArtifactsPlugin.'
      ),
  )

  support_cfc: bool = False
  """
  Whether to support CFC (Compositional Function Calling). Only applicable for
  StreamingMode.SSE. If it's true. the LIVE API will be invoked. Since only LIVE
  API supports CFC

  .. warning::
      This feature is **experimental** and its API or behavior may change
      in future releases.
  """

  streaming_mode: StreamingMode = StreamingMode.NONE
  """Streaming mode, None or StreamingMode.SSE or StreamingMode.BIDI."""

  output_audio_transcription: types.AudioTranscriptionConfig | None = Field(
      default_factory=types.AudioTranscriptionConfig
  )
  """Output transcription for live agents with audio response."""

  input_audio_transcription: types.AudioTranscriptionConfig | None = Field(
      default_factory=types.AudioTranscriptionConfig
  )
  """Input transcription for live agents with audio input from user."""

  realtime_input_config: types.RealtimeInputConfig | None = None
  """Realtime input config for live agents with audio input from user."""

  explicit_vad_signal: bool | None = None
  """Whether to enable explicit voice activity detection (VAD) signals from the model."""

  translation_config: types.TranslationConfig | None = None
  """Configures real-time speech-to-speech translation.

  Only supported by translation models such as
  `gemini-3.5-live-translate-preview`.
  """

  enable_affective_dialog: bool | None = None
  """If enabled, the model will detect emotions and adapt its responses accordingly."""

  proactivity: types.ProactivityConfig | None = None
  """Configures the proactivity of the model. This allows the model to respond proactively to the input and to ignore irrelevant input."""

  session_resumption: types.SessionResumptionConfig | None = None
  """Configures session resumption mechanism."""

  history_config: types.HistoryConfig | None = None
  """Configures the exchange of history between the client and the server."""

  context_window_compression: types.ContextWindowCompressionConfig | None = None
  """Configuration for context window compression. If set, this will enable context window compression for LLM input."""

  save_live_blob: bool = False
  """Saves live video and audio data to session and artifact service."""

  enable_live_context_updates: bool = True
  """Updates a live model's system instruction and tools when session state changes or a model turn ends."""

  tool_thread_pool_config: ToolThreadPoolConfig | None = None
  """Configuration for running tools in a thread pool.

  When set, tool executions will run in a separate thread pool executor
  instead of the main event loop, for the tools described below. When None
  (default), tools run in the main event loop, except the synchronous
  functions of the Google Cloud toolsets, which run on a default pool of 4
  workers per event loop; set `max_workers` to raise that limit. One pool
  serves every invocation running on the same event loop and is shut down
  once that loop is gone, so its worker threads do not outlive it.

  In live mode, this helps keep the event loop responsive for:
  - User interruptions to be processed immediately
  - Model responses to continue being received

  In live mode, both sync and async tools are supported. Async tools are run
  in a new event loop within the background thread, which helps catch blocking
  I/O mistakenly used inside async functions.

  Outside live mode, synchronous `FunctionTool` and `FunctionNode` callables
  use the pool — whether called by an `LlmAgent` or run directly as `Workflow`
  nodes — and only their own synchronous callables run there: the tool or node
  function, synchronous generator steps, and a synchronous callable
  `require_confirmation`. Argument handling and callbacks stay on the event
  loop, and async tools and async nodes run on the event loop as they do
  without this config. Parallel synchronous calls then overlap, so their
  functions must be safe to run at the same time and on a thread other than the
  event loop's.

  IMPORTANT - GIL (Global Interpreter Lock) Considerations:

  Thread pool HELPS with (GIL is released):
  - Blocking I/O: time.sleep(), network calls, file I/O, database queries
  - C extensions: numpy, hashlib, image processing libraries
  - Async functions containing blocking I/O (common user mistake)

  Thread pool does NOT help with (GIL is held):
  - Pure Python CPU-bound code: loops, calculations, recursive algorithms
  - The GIL prevents true parallel execution for Python bytecode

  Cancelling an invocation drops a tool call that has not started yet, but
  Python cannot stop a thread that is already running, so a started call keeps
  its worker thread until it returns.

  For CPU-intensive Python code, consider alternatives:
  - Use C extensions that release the GIL
  - Break work into chunks with periodic `await asyncio.sleep(0)`
  - Use multiprocessing (ProcessPoolExecutor) for true parallelism

  Example:
    ```python
    from google.adk.agents.run_config import RunConfig, ToolThreadPoolConfig

    # Enable thread pool with default settings
    run_config = RunConfig(
        tool_thread_pool_config=ToolThreadPoolConfig(),
    )

    # Enable thread pool with custom max_workers
    run_config = RunConfig(
        tool_thread_pool_config=ToolThreadPoolConfig(max_workers=8),
    )
    ```
  """

  save_live_audio: bool = Field(
      default=False,
      deprecated=True,
      description=(
          'DEPRECATED: Use save_live_blob instead. If set to True, it saves'
          ' live video and audio data to session and artifact service.'
      ),
  )

  max_llm_calls: int = Field(
      default_factory=_default_max_llm_calls,
      description=(
          'A limit on the total number of llm calls for a given run. Can be'
          ' overridden by ADK_MAX_LLM_CALLS environment variable.'
      ),
  )
  """
  A limit on the total number of llm calls for a given run.

  This limit can be overridden by setting the `ADK_MAX_LLM_CALLS` environment
  variable.

  Valid Values:
    - More than 0 and less than sys.maxsize: The bound on the number of llm
      calls is enforced, if the value is set in this range.
    - Less than or equal to 0: This allows for unbounded number of llm calls.
  """

  custom_metadata: dict[str, Any] | None = None
  """Custom metadata for the current invocation."""

  telemetry: TelemetryConfig | None = None
  """Per-request OpenTelemetry configuration.

  Overrides the process-global telemetry env vars for the duration of this
  invocation. Each ``None`` field on the
  :class:`~google.adk.telemetry.TelemetryConfig` falls back to its
  corresponding env var. Lets multi-tenant hosts toggle telemetry knobs per
  request without leaking configuration across concurrent invocations.

  .. warning::
      Experimental; API may change.
  """

  get_session_config: GetSessionConfig | None = None
  """Configuration for controlling which events are fetched when loading
  a session.

  When set, the Runner will pass this configuration to the session service's
  ``get_session`` method, allowing the caller to limit the events returned
  (e.g. via ``num_recent_events`` or ``after_timestamp``).  This is especially
  useful in combination with ``EventsCompactionConfig`` to avoid loading the
  full event history on every invocation.

  A run that resumes an invocation also loads that invocation's own events, so
  that its finished steps do not run again.

  Ignored by ``Runner.rewind_async``, which always loads the full session
  history.

  Example::

      from google.adk.agents.run_config import RunConfig
      from google.adk.sessions.base_session_service import GetSessionConfig

      run_config = RunConfig(
          get_session_config=GetSessionConfig(num_recent_events=50),
      )
  """

  model_input_context: list[types.Content] | None = None
  """Transient context to include in the model input for this invocation.

  The Runner does not persist these contents to the session. They are only
  added to the LLM request assembled for the current invocation, which lets
  callers provide per-turn context without changing the conversation history.
  """

  include_thoughts_from_other_agents: bool = False
  """Whether to include other agents' thought parts in LLM context.

  By default, thoughts from other agents are excluded when their messages are
  reformatted as user context for the current agent. Enable this only when
  agents are expected to share internal reasoning with one another.
  """

  @model_validator(mode='before')
  @classmethod
  def check_for_deprecated_save_live_audio(cls, data: Any) -> Any:
    """If save_live_audio is passed, use it to set save_live_blob."""
    if isinstance(data, dict) and 'save_live_audio' in data:
      warnings.warn(
          'The `save_live_audio` config is deprecated and will be removed in a'
          ' future release. Please use `save_live_blob` instead.',
          DeprecationWarning,
          stacklevel=2,
      )
      if data['save_live_audio']:
        data['save_live_blob'] = True
    return data

  @field_validator('max_llm_calls', mode='after')
  @classmethod
  def validate_max_llm_calls(cls, value: int) -> int:
    if value >= sys.maxsize:
      raise ValueError(f'max_llm_calls should be less than {sys.maxsize}.')
    elif value <= 0:
      logger.warning(
          'max_llm_calls is less than or equal to 0. This will result in'
          ' no enforcement on total number of llm calls that will be made for a'
          ' run. This may not be ideal, as this could result in a never'
          ' ending communication between the model and the agent in certain'
          ' cases.',
      )

    return value

  @model_validator(mode='after')
  def validate_service_tier_streaming(self) -> RunConfig:
    """Rejects a deferred run that also asks to stream.

    A deferred create returns an interaction id as soon as the work is
    accepted rather than a result, so there is nothing to stream. The
    interactions transport refuses the combination too, but by then a caller
    such as `/run_sse` has already opened its response; failing here lets the
    caller reject the request up front instead.
    """
    if (
        self.service_tier == ServiceTier.DEFERRED
        and self.streaming_mode == StreamingMode.SSE
    ):
      raise ValueError(
          "service_tier='deferred' cannot be used with StreamingMode.SSE. A"
          ' deferred request is queued to run on off-peak capacity and returns'
          ' an interaction id instead of a result, so there is nothing to'
          ' stream.'
      )
    return self
