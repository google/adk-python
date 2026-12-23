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

"""Per-request OpenTelemetry configuration types.

:class:`TelemetryConfig` (attached to ``RunConfig.telemetry``) is the single
source of truth for how each telemetry knob resolves. Its ``resolved_*`` /
``should_*`` properties own the precedence ladder (admin lock > per-request
field > ``OTEL_*`` env var > default); the decision functions in
``_experimental_semconv`` and ``tracing`` are thin wrappers over them.

Setting ``ADK_TELEMETRY_IGNORE_RUN_CONFIG`` to ``'1'`` / ``'true'`` makes the
properties ignore the per-request fields and fall back to the env vars.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
import enum
import logging
import os
from typing import Any
from typing import get_args as get_literals
from typing import Literal
from typing import TypeAlias

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import field_validator
from pydantic import PrivateAttr
from pydantic import StrictBool
from typing_extensions import TypeIs

from ._schema_version import resolve_schema_version
from ._schema_version import SCHEMA_VERSION_SEMCONV_ALIGNED

logger = logging.getLogger('google_adk.' + __name__)

ADK_TELEMETRY_IGNORE_RUN_CONFIG = 'ADK_TELEMETRY_IGNORE_RUN_CONFIG'
OTEL_SEMCONV_STABILITY_OPT_IN = 'OTEL_SEMCONV_STABILITY_OPT_IN'
OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT = (
    'OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT'
)
# Legacy ADK span-content knob; unlike the OTel env var above, it defaults on.
ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS = 'ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS'

# Blanket opt-in for all experimental telemetry features at once.
ADK_EXPERIMENTAL_TELEMETRY = 'ADK_EXPERIMENTAL_TELEMETRY'

# Names the experimental telemetry features to enable.
_ADK_EXPERIMENTAL_TELEMETRY_FEATURES = 'ADK_EXPERIMENTAL_TELEMETRY_FEATURES'

# Controls where user.id is stored (NO_CONTENT|EVENT_ONLY|SPAN_ONLY|SPAN_AND_EVENT).
ADK_STORE_USER_ID = 'ADK_STORE_USER_ID'

# Token in OTEL_SEMCONV_STABILITY_OPT_IN that selects experimental GenAI semconv.
_GENAI_EXPERIMENTAL_OPT_IN = 'gen_ai_latest_experimental'

# Env values (lowercased) treated as "on" / "off" for boolean env vars.
_TRUTHY_ENV_VALUES = frozenset({'1', 'true'})
_FALSY_ENV_VALUES = frozenset({'0', 'false'})

_ExperimentalFeature: TypeAlias = Literal[
    'skills',
    'workflow',
    'context_cache',
    'grounding',
    'mcp',
    'token_usage',
    'compaction',
    'reasoning',
]

# Stores unrecognized experimental features to warn only once per feature
_warnings_cache: deque[str] = deque(maxlen=64)


class ContentCapturingMode(enum.Enum):
  """Mirror of ``opentelemetry.util.genai.types.ContentCapturingMode``.

  Defined locally rather than imported because ``opentelemetry-util-genai``
  is an optional, in-development dependency. Values are the canonical states
  for ``OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT``.

  Members:
    NO_CONTENT: No content captured (matches env value ``''``).
    EVENT_ONLY: Content on the emitted LogRecord only.
    SPAN_ONLY: Content on the active span only.
    SPAN_AND_EVENT: Content on both the LogRecord and the active span.
  """

  NO_CONTENT = 'NO_CONTENT'
  EVENT_ONLY = 'EVENT_ONLY'
  SPAN_ONLY = 'SPAN_ONLY'
  SPAN_AND_EVENT = 'SPAN_AND_EVENT'


def _is_span_bearing(mode: ContentCapturingMode) -> bool:
  """Whether ``mode`` routes content onto the span (``SPAN_ONLY`` / ``SPAN_AND_EVENT``)."""
  return mode in (
      ContentCapturingMode.SPAN_ONLY,
      ContentCapturingMode.SPAN_AND_EVENT,
  )


def _read_experimental_genai_semconv() -> bool:
  """Reads ``OTEL_SEMCONV_STABILITY_OPT_IN``."""
  opt_ins = os.getenv(OTEL_SEMCONV_STABILITY_OPT_IN)
  if not opt_ins:
    return False
  return _GENAI_EXPERIMENTAL_OPT_IN in (x.strip() for x in opt_ins.split(','))


def _read_content_capturing_mode() -> ContentCapturingMode:
  """Reads ``OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT``."""
  stripped = os.getenv(
      OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT, ''
  ).strip()
  # Back-compat: the old env path was boolean; a truthy value means EVENT_ONLY.
  if stripped.lower() in _TRUTHY_ENV_VALUES:
    return ContentCapturingMode.EVENT_ONLY
  try:
    return ContentCapturingMode(stripped.upper())
  except ValueError:
    return ContentCapturingMode.NO_CONTENT


def _read_add_content_to_legacy_spans() -> bool:
  """Reads ``ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS`` (defaults on)."""
  env_value = (
      os.getenv(ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS, 'true').strip().lower()
  )
  return env_value not in _FALSY_ENV_VALUES


def _read_emit_experimental_telemetry() -> bool:
  """Reads ``ADK_EXPERIMENTAL_TELEMETRY`` (defaults off)."""
  env_value = os.getenv(ADK_EXPERIMENTAL_TELEMETRY, 'false').strip().lower()
  return env_value in _TRUTHY_ENV_VALUES


def _is_experimental_feature(feature: str) -> TypeIs[_ExperimentalFeature]:
  return feature in get_literals(_ExperimentalFeature)


def _read_enabled_experimental_features() -> frozenset[_ExperimentalFeature]:
  """Reads ``ADK_EXPERIMENTAL_TELEMETRY_FEATURES`` (defaults to no features)."""
  env_value = os.getenv(_ADK_EXPERIMENTAL_TELEMETRY_FEATURES, '').split(',')
  features = _normalize_experimental_features(env_value)
  return features or frozenset()


def _normalize_experimental_features(
    values: Iterable[str] | None,
) -> frozenset[_ExperimentalFeature] | None:
  """Warns and filters out unrecognized experimental features."""
  if values is None:
    return None
  features: set[_ExperimentalFeature] = set()
  for feature in values:
    stripped = feature.strip().lower()
    if not stripped:
      continue
    if _is_experimental_feature(stripped):
      features.add(stripped)
    elif stripped not in _warnings_cache:
      _warnings_cache.append(stripped)
      logger.warning(
          'Ignoring unrecognized experimental telemetry feature: %s',
          stripped,
      )
  if len(features) == 0:
    return None
  return frozenset(features)


def _read_ignore_per_request() -> bool:
  """Reads ``ADK_TELEMETRY_IGNORE_RUN_CONFIG`` (defaults off)."""
  lock = os.getenv(ADK_TELEMETRY_IGNORE_RUN_CONFIG, '').strip().lower()
  return lock in _TRUTHY_ENV_VALUES


def _read_store_user_id() -> ContentCapturingMode | None:
  """Reads ``ADK_STORE_USER_ID`` (defaults to ``None``, unset)."""
  stripped = os.getenv(ADK_STORE_USER_ID, '').strip()
  if not stripped:
    return None
  try:
    return ContentCapturingMode(stripped.upper())
  except ValueError:
    cache_key = f'{ADK_STORE_USER_ID}:{stripped}'
    if cache_key not in _warnings_cache:
      _warnings_cache.append(cache_key)
      logger.warning(
          'Ignoring unrecognized %s value: %s',
          ADK_STORE_USER_ID,
          stripped,
      )
    return None


class TelemetryConfig(BaseModel):
  """Per-request OpenTelemetry configuration.

  Attached to an invocation via ``RunConfig.telemetry``. Any field left as
  ``None`` falls back to its corresponding env var (an ``OTEL_*`` var, plus the
  default-on ``ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS`` for legacy spans, and
  default-off ``ADK_EXPERIMENTAL_TELEMETRY`` for experimental telemetry).
  ``frozen=True`` lets the same config be shared safely across concurrent
  invocations. Every env fallback is read once, at construction, so a config
  is a decision rather than a live view of the environment and no
  ``os.environ`` change can gate half of one run's telemetry. Construct a new
  config to pick up a new environment.

  Limitations:
    * When ``opentelemetry-instrumentation-google-genai`` is installed and
      wraps ``google.genai.Models.generate_content``, span creation is
      delegated to that library, which reads its own OTel env vars; per-request
      overrides are inoperative for the inference span (but still apply to
      ADK-owned spans).

  Attributes:
    genai_semconv_stability_opt_in: Override for
      ``OTEL_SEMCONV_STABILITY_OPT_IN``. ``'experimental'`` opts in to the
      experimental GenAI semconv attributes; ``'stable'`` keeps the legacy path.
      ``'stable'`` has no env-var equivalent (the env path infers stable from
      the absence of ``'gen_ai_latest_experimental'`` in the CSV).
    capture_message_content: Override for
      ``OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT``. Pass a
      :class:`ContentCapturingMode` member; the env-var path accepts the
      matching uppercase string.
    adk_experimental_telemetry_opt_in: Override for
      ``ADK_EXPERIMENTAL_TELEMETRY``.
    experimental_features_opt_in: Override for
      ``ADK_EXPERIMENTAL_TELEMETRY_FEATURES``.
  """

  model_config = ConfigDict(frozen=True, extra='forbid')

  genai_semconv_stability_opt_in: Literal['stable', 'experimental'] | None = (
      None
  )
  capture_message_content: ContentCapturingMode | None = None
  adk_experimental_telemetry_opt_in: StrictBool | None = None
  experimental_features_opt_in: frozenset[str] | None = None

  _env_experimental_genai_semconv: bool = PrivateAttr()
  _env_content_capturing_mode: ContentCapturingMode = PrivateAttr()
  _env_add_content_to_legacy_spans: bool = PrivateAttr()
  _env_emit_experimental_telemetry: bool = PrivateAttr()
  _env_enabled_experimental_features: frozenset[str] = PrivateAttr()
  _env_ignore_per_request: bool = PrivateAttr()
  _env_schema_version: int = PrivateAttr()
  _env_store_user_id: ContentCapturingMode | None = PrivateAttr()

  def model_post_init(self, context: Any, /) -> None:
    """Resolves the env-backed answers now, rather than on first read."""
    del context  # Unused.
    self._env_experimental_genai_semconv = _read_experimental_genai_semconv()
    self._env_content_capturing_mode = _read_content_capturing_mode()
    self._env_add_content_to_legacy_spans = _read_add_content_to_legacy_spans()
    self._env_emit_experimental_telemetry = _read_emit_experimental_telemetry()
    self._env_enabled_experimental_features = (
        _read_enabled_experimental_features()
    )
    self._env_ignore_per_request = _read_ignore_per_request()
    self._env_schema_version = resolve_schema_version()
    self._env_store_user_id = _read_store_user_id()

  def __eq__(self, other: object) -> bool:
    """Compares the fields, ignoring the env fallbacks cached beside them."""
    if other.__class__ is not self.__class__:
      return NotImplemented
    return self.__dict__ == other.__dict__

  def __hash__(self) -> int:
    return hash((self.__class__, tuple(self.__dict__.values())))

  @field_validator('experimental_features_opt_in', mode='after')
  @classmethod
  def _validate_experimental_features(
      cls,
      values: frozenset[str] | None,
  ) -> frozenset[str] | None:
    return _normalize_experimental_features(values)

  @property
  def _ignore_per_request(self) -> bool:
    """Whether the admin lock (``ADK_TELEMETRY_IGNORE_RUN_CONFIG``) was set.

    When set, the per-request fields are ignored and resolution falls back to
    the ``OTEL_*`` env vars.
    """
    return self._env_ignore_per_request

  @property
  def should_use_experimental_genai_semconv(self) -> bool:
    """Whether to emit experimental GenAI semconv attributes.

    Precedence: admin lock > ``genai_semconv_stability_opt_in`` >
    ``OTEL_SEMCONV_STABILITY_OPT_IN`` env var > schema default (experimental
    on v2, stable on v1).
    """
    if (
        not self._ignore_per_request
        and self.genai_semconv_stability_opt_in is not None
    ):
      return self.genai_semconv_stability_opt_in == 'experimental'
    if self._env_experimental_genai_semconv:
      return True
    return self._env_schema_version >= SCHEMA_VERSION_SEMCONV_ALIGNED

  @property
  def resolved_content_capturing_mode(self) -> ContentCapturingMode:
    """The effective GenAI content-capturing mode.

    Precedence: admin lock > ``capture_message_content`` >
    ``OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT`` env var (legacy
    ``'true'`` / ``'1'`` coerce to ``EVENT_ONLY``) > ``NO_CONTENT``. Env values
    outside the four-state set fall back to ``NO_CONTENT``.
    """
    if (
        not self._ignore_per_request
        and self.capture_message_content is not None
    ):
      return self.capture_message_content
    return self._env_content_capturing_mode

  @property
  def content_capturing_mode_value(self) -> str:
    """:attr:`resolved_content_capturing_mode` as the canonical string.

    Returns ``''`` for ``NO_CONTENT`` (matching the historical env-var
    contract) and the member value otherwise.
    """
    mode = self.resolved_content_capturing_mode
    return '' if mode is ContentCapturingMode.NO_CONTENT else mode.value

  @property
  def should_add_content_to_logs(self) -> bool:
    """Whether content goes on emitted LogRecords (``EVENT_ONLY`` / ``SPAN_AND_EVENT``)."""
    return self.resolved_content_capturing_mode in (
        ContentCapturingMode.EVENT_ONLY,
        ContentCapturingMode.SPAN_AND_EVENT,
    )

  @property
  def store_user_id_mode(self) -> ContentCapturingMode | None:
    """The configured ``ADK_STORE_USER_ID`` mode, or ``None`` if unset."""
    return self._env_store_user_id

  @property
  def should_add_user_id_to_spans(self) -> bool:
    """Whether ``user.id`` goes on inference spans."""
    if self._env_store_user_id is None:
      return False
    return _is_span_bearing(self._env_store_user_id)

  @property
  def should_add_user_id_to_logs(self) -> bool:
    """Whether ``user.id`` goes on emitted inference log records.

    Uses ``ADK_STORE_USER_ID`` when set; otherwise falls back to
    :attr:`should_add_content_to_logs`.
    """
    if self._env_store_user_id is not None:
      return self._env_store_user_id in (
          ContentCapturingMode.EVENT_ONLY,
          ContentCapturingMode.SPAN_AND_EVENT,
      )
    return self.should_add_content_to_logs

  @property
  def should_add_content_to_experimental_spans(self) -> bool:
    """Whether content goes on semconv spans (inference, and v2 tool spans).

    OTel-spec routing: true for the span-bearing modes (``SPAN_ONLY`` /
    ``SPAN_AND_EVENT``). Distinct from the legacy ADK knob in
    :attr:`should_add_content_to_legacy_spans`, which has its own env fallback.
    """
    return _is_span_bearing(self.resolved_content_capturing_mode)

  @property
  def should_add_content_to_legacy_spans(self) -> bool:
    """Whether content goes on ADK-owned (legacy) spans.

    Separate knob from the OTel content env var. A per-request
    ``capture_message_content`` uses the OTel-spec span routing; otherwise this
    falls back to ``ADK_CAPTURE_MESSAGE_CONTENT_IN_SPANS``, which defaults on.
    """
    if (
        not self._ignore_per_request
        and self.capture_message_content is not None
    ):
      return _is_span_bearing(self.capture_message_content)
    return self._env_add_content_to_legacy_spans

  @property
  def should_emit_experimental_telemetry(self) -> bool:
    """Whether experimental telemetry is enabled as a whole.

    Experimental telemetry includes all spans, logs, metrics, and attributes
    whose meaning or format is subject to change, or is not yet available via
    standard OTel knobs. It is divided into features, and which of them a
    signal belongs to is internal to ADK; this answers only for the blanket
    opt-in that turns on every feature at once. A feature list is not a blanket
    opt-in, so ``ADK_EXPERIMENTAL_TELEMETRY_FEATURES=<features>`` reads as off
    here even though it does enable those features.

    Precedence: admin lock > ``adk_experimental_telemetry_opt_in`` >
    ``ADK_EXPERIMENTAL_TELEMETRY`` env var > ``False``.
    """
    if (
        not self._ignore_per_request
        and self.adk_experimental_telemetry_opt_in is not None
    ):
      return self.adk_experimental_telemetry_opt_in
    return self._env_emit_experimental_telemetry

  def _experimental_feature_enabled(
      self, feature: _ExperimentalFeature
  ) -> bool:
    """Whether the named experimental feature is enabled.

    See :attr:`should_emit_experimental_telemetry` for what is experimental
    telemetry.

    Precedence: admin lock > ``adk_experimental_telemetry_opt_in`` >
    ``experimental_features_opt_in`` > the two env vars > ``False``.

    Args:
      feature: The name of the experimental feature.

    Returns:
      True if the feature is enabled, False otherwise.
    """
    if not self._ignore_per_request:
      if self.adk_experimental_telemetry_opt_in is not None:
        return self.adk_experimental_telemetry_opt_in
      if self.experimental_features_opt_in is not None:
        return feature in self.experimental_features_opt_in
    return (
        feature in self._env_enabled_experimental_features
        or self._env_emit_experimental_telemetry
    )
