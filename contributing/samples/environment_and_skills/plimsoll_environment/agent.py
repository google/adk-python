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

"""An agent that runs generated code in a self-hosted Plimsoll sandbox."""

from __future__ import annotations

from google.adk import Agent
from google.adk.integrations.plimsoll import PlimsollEnvironment
from google.adk.tools.environment import EnvironmentToolset

root_agent = Agent(
    name="plimsoll_coding_agent",
    description=(
        "A coding agent that executes commands and edits files in a"
        " self-hosted Plimsoll sandbox."
    ),
    instruction="""\
You are a coding assistant. Work only through the environment tools, which run
inside a Plimsoll sandbox rather than on the user's machine. The sandbox has
no network access.

For each request:
1. Inspect relevant files before changing them.
2. Write the smallest script or data file needed to solve the request.
3. Execute the script and use its actual output in your answer.
4. If a command fails, read stderr, fix the problem, and retry.

The sandbox can be replaced by an empty one between requests. If a file from
an earlier request is missing, say so and create it again.
""",
    tools=[
        EnvironmentToolset(
            # One sandbox for the whole process: a single-user demo. Reads
            # PLIMSOLL_URL and PLIMSOLL_TOKEN, and refuses a sandbox weaker
            # than the kernel tier, such as Docker without gVisor. ADK closes
            # the environment when a Runner over this agent closes;
            # reopen_after_close lets the next tool call open a new, empty
            # sandbox instead of raising.
            environment=PlimsollEnvironment(
                minimum_isolation="kernel", reopen_after_close=True
            )
        )
    ],
)
