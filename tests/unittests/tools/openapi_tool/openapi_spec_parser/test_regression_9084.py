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

from google.adk.tools.openapi_tool.openapi_spec_parser.openapi_toolset import OpenAPIToolset


def test_get_tool_honors_tool_filter():
  """get_tool() returns None for tools excluded by tool_filter."""
  spec = {
      "openapi": "3.0.0",
      "info": {"title": "Demo API", "version": "1.0.0"},
      "servers": [{"url": "https://api.example.com"}],
      "paths": {
          "/events": {
              "get": {
                  "operationId": "list_events",
                  "responses": {"200": {"description": "ok"}},
              },
              "delete": {
                  "operationId": "delete_event",
                  "responses": {"200": {"description": "ok"}},
              },
          }
      },
  }
  toolset = OpenAPIToolset(spec_dict=spec, tool_filter=["list_events"])

  allowed = toolset.get_tool("list_events")
  assert allowed is not None
  assert allowed.name == "list_events"

  excluded = toolset.get_tool("delete_event")
  assert excluded is None
