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

"""A live agent whose instruction and tools change during the session."""

from typing import get_args
from typing import Literal

from google.adk.agents.llm_agent import Agent
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.base_toolset import BaseToolset
from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.tool_context import ToolContext

# Set by the application. Not part of session state.
BANKERS_AVAILABLE = False


Language = Literal['English', 'Spanish', 'French']


def set_language(language: Language, tool_context: ToolContext) -> dict:
  """Sets the language of the conversation."""
  if language not in get_args(Language):
    return {'error': 'Unsupported language.'}
  tool_context.state['language'] = language
  return {'language': language}


def verify_identity(code: str, tool_context: ToolContext) -> dict:
  """Verifies the caller with their one-time code."""
  verified = code == '0000'
  if verified:
    tool_context.state['verified'] = True
  return {'verified': verified}


def get_balance() -> dict:
  """Returns the caller's account balance."""
  return {'balance': 1250.0}


def connect_to_banker() -> dict:
  """Connects the caller to a banker."""
  return {'connected': True}


def instruction(context: ReadonlyContext) -> str:
  language = context.state.get('language', 'English')
  bankers = 'available' if BANKERS_AVAILABLE else 'not available'
  return (
      "You are a bank's phone assistant. Keep answers short.\n"
      f'Reply in {language}.\n'
      f'Bankers are {bankers}.'
  )


class AccountTools(BaseToolset):
  """Lists tools from session state and BANKERS_AVAILABLE."""

  def __init__(self) -> None:
    # Lists the tools at each rebuild, not once per live session.
    super().__init__(disable_invocation_cache=True)
    self._verify_identity = FunctionTool(verify_identity)
    self._get_balance = FunctionTool(get_balance)
    self._connect_to_banker = FunctionTool(connect_to_banker)

  async def get_tools(
      self, readonly_context: ReadonlyContext | None = None
  ) -> list[BaseTool]:
    verified = readonly_context and readonly_context.state.get('verified')
    tools: list[BaseTool] = [
        self._get_balance if verified else self._verify_identity
    ]
    if BANKERS_AVAILABLE:
      tools.append(self._connect_to_banker)
    return tools


root_agent = Agent(
    model='gemini-3.8-live',
    name='bank_agent',
    instruction=instruction,
    tools=[set_language, AccountTools()],
)
