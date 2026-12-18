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

__all__ = ['A2aTaskRejectedError']


class A2aTaskRejectedError(Exception):
  """Raise from an agent or tool to decline an A2A task for policy reasons.

  The reason is sent verbatim to the caller. Only include information that
  is safe to disclose to the remote peer.
  """

  def __init__(self, reason: str) -> None:
    super().__init__(reason)
    self.reason = reason
