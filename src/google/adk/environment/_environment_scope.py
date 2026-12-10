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

"""Scopes an environment can keep its resources in."""

from __future__ import annotations

import enum


class EnvironmentScope(str, enum.Enum):
  """Which agent runs share one resource of an environment.

  A resource is whatever ``initialize`` sets up, such as a sandbox or a
  working directory.
  """

  SHARED = "shared"
  """All runs that use the environment instance share one resource.

  When the agent runs as several instances, such as replicas of a server,
  each instance has its own resource, and a restarted process starts with a
  new one, unless the environment is given an existing resource, as
  ``AgentEngineEnvironment`` is through ``sandbox_name``.
  """

  USER = "user"
  """Each user has their own resource, shared by all sessions of the user."""

  SESSION = "session"
  """Each session has its own resource."""
