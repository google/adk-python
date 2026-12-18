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

from typing import TYPE_CHECKING

from .base_retrieval_tool import BaseRetrievalTool

if TYPE_CHECKING:
  from .files_retrieval import FilesRetrieval as FilesRetrieval
  from .llama_index_retrieval import LlamaIndexRetrieval as LlamaIndexRetrieval
  from .vertex_ai_rag_retrieval import VertexAiRagRetrieval as VertexAiRagRetrieval

__all__ = [
    "BaseRetrievalTool",
    "FilesRetrieval",
    "LlamaIndexRetrieval",
    "VertexAiRagRetrieval",
]


# Lazy exports that need an optional dependency, by the module they import.
_OPTIONAL_DEPENDENCIES: dict[str, str] = {
    "FilesRetrieval": "llama_index",
}


def __getattr__(name: str) -> object:
  if name == "FilesRetrieval":
    try:
      from .files_retrieval import FilesRetrieval

      return FilesRetrieval
    except ImportError as e:
      raise ImportError(
          "FilesRetrieval requires additional dependencies. "
          'Please install with: pip install "google-adk[extensions]"'
      ) from e
  elif name == "LlamaIndexRetrieval":
    try:
      from .llama_index_retrieval import LlamaIndexRetrieval

      return LlamaIndexRetrieval
    except ImportError as e:
      raise ImportError(
          "LlamaIndexRetrieval requires additional dependencies. "
          'Please install with: pip install "google-adk[extensions]"'
      ) from e
  elif name == "VertexAiRagRetrieval":
    try:
      from .vertex_ai_rag_retrieval import VertexAiRagRetrieval

      return VertexAiRagRetrieval
    except ImportError as e:
      raise ImportError(
          "VertexAiRagRetrieval requires additional dependencies. "
          'Please install with: pip install "google-adk[extensions]"'
      ) from e
  raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


def __dir__() -> list[str]:
  from ...utils._lazy import exported_dir

  return exported_dir(globals(), _OPTIONAL_DEPENDENCIES)
