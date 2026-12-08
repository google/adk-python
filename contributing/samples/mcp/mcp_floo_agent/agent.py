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

import os

from google.adk.agents.llm_agent import LlmAgent
from google.adk.tools.mcp_tool.mcp_session_manager import StreamableHTTPConnectionParams
from google.adk.tools.mcp_tool.mcp_toolset import McpToolset

# Floo's MCP server is remote: there is no local server to start.
# Authenticate with a Floo API key from the FLOO_KEY environment variable
# (the server also supports OAuth). See https://getfloo.com/docs/guides/mcp
_floo_key = os.environ.get('FLOO_KEY')
_headers = {'Authorization': f'Bearer {_floo_key}'} if _floo_key else {}

root_agent = LlmAgent(
    name='floo_assistant',
    instruction="""\
Help the user build and run production web apps on Floo.

Floo provides hosting, Postgres, sign-in for people and agents, scheduled
jobs, file storage, secrets and logs, managed through its MCP tools
(list_orgs, list_apps, create_app, plan_deploy, list_deploys, get_logs,
set_env_var, and more). Use those tools to create and deploy apps, inspect
deploys and logs, and report what you did.
    """,
    tools=[
        McpToolset(
            connection_params=StreamableHTTPConnectionParams(
                url='https://api.getfloo.com/mcp',
                headers=_headers,
            ),
        )
    ],
)
