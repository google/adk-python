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

from typing import TypedDict

from ..features import FeatureName
from ..features import is_feature_enabled


class SseStreamingKwargs(TypedDict, total=False):
  enable_sse_streaming: bool


def sse_streaming_kwargs(enable_sse_streaming: bool) -> SseStreamingKwargs:
  """Returns keyword arguments forwarding `enable_sse_streaming` when True."""
  if enable_sse_streaming:
    return {"enable_sse_streaming": True}
  return {}


def validate_enable_sse_streaming(enable_sse_streaming: bool) -> None:
  """Rejects invalid or unsupported SSE streaming configurations."""
  if not isinstance(enable_sse_streaming, bool):
    raise ValueError(
        f"Unsupported enable_sse_streaming: {enable_sse_streaming!r}. Expected"
        " a bool."
    )
  if enable_sse_streaming and not is_feature_enabled(
      FeatureName.PROGRESSIVE_SSE_STREAMING
  ):
    raise ValueError(
        "enable_sse_streaming=True requires"
        " FeatureName.PROGRESSIVE_SSE_STREAMING to be enabled; non-progressive"
        " SSE emits multiple non-partial usage events per model call."
    )
