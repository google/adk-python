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

import dataclasses
from pathlib import Path
from typing import Any
from typing import Callable
from typing import Optional
from typing import Union

from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.sequential_agent import SequentialAgent
from google.adk.models.llm_request import LlmRequest
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types
import pytest


class _TestingTool(BaseTool):

  def __init__(
      self,
      declaration: Optional[types.FunctionDeclaration] = None,
  ):
    super().__init__(name='test_tool', description='test_description')
    self.declaration = declaration

  def _get_declaration(self) -> Optional[types.FunctionDeclaration]:
    return self.declaration


async def _create_tool_context() -> ToolContext:
  session_service = InMemorySessionService()
  session = await session_service.create_session(
      app_name='test_app', user_id='test_user'
  )
  agent = SequentialAgent(name='test_agent')
  invocation_context = InvocationContext(
      invocation_id='invocation_id',
      agent=agent,
      session=session,
      session_service=session_service,
  )
  return ToolContext(invocation_context)


@pytest.mark.asyncio
async def test_process_llm_request_no_declaration():
  tool = _TestingTool()
  tool_context = await _create_tool_context()
  llm_request = LlmRequest()

  await tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  assert llm_request.config == types.GenerateContentConfig()


@pytest.mark.asyncio
async def test_process_llm_request_with_declaration():
  declaration = types.FunctionDeclaration(
      name='test_tool',
      description='test_description',
      parameters=types.Schema(
          type=types.Type.STRING,
          title='param_1',
      ),
  )
  tool = _TestingTool(declaration)
  llm_request = LlmRequest()
  tool_context = await _create_tool_context()

  await tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  assert llm_request.config.tools[0].function_declarations == [declaration]


@pytest.mark.asyncio
async def test_process_llm_request_with_builtin_tool():
  declaration = types.FunctionDeclaration(
      name='test_tool',
      description='test_description',
      parameters=types.Schema(
          type=types.Type.STRING,
          title='param_1',
      ),
  )
  tool = _TestingTool(declaration)
  llm_request = LlmRequest(
      config=types.GenerateContentConfig(
          tools=[types.Tool(google_search=types.GoogleSearch())]
      )
  )
  tool_context = await _create_tool_context()

  await tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  # function_declaration is added to another types.Tool without builtin tool.
  assert llm_request.config.tools[1].function_declarations == [declaration]


@pytest.mark.asyncio
async def test_process_llm_request_with_builtin_tool_and_another_declaration():
  declaration = types.FunctionDeclaration(
      name='test_tool',
      description='test_description',
      parameters=types.Schema(
          type=types.Type.STRING,
          title='param_1',
      ),
  )
  tool = _TestingTool(declaration)
  llm_request = LlmRequest(
      config=types.GenerateContentConfig(
          tools=[
              types.Tool(google_search=types.GoogleSearch()),
              types.Tool(function_declarations=[types.FunctionDeclaration()]),
          ]
      )
  )
  tool_context = await _create_tool_context()

  await tool.process_llm_request(
      tool_context=tool_context, llm_request=llm_request
  )

  # function_declaration is added to existing types.Tool with function_declaration.
  assert llm_request.config.tools[1].function_declarations[1] == declaration


def test_defers_response_flag():
  """Tests that _defers_response defaults to False and can be set by subclasses."""

  class SimpleTool(BaseTool):

    async def run_async(self, **kwargs):
      pass

  t = SimpleTool(name='test', description='desc')
  assert t._defers_response is False

  t2 = SimpleTool(name='test2', description='desc')
  t2._defers_response = True
  assert t2._defers_response is True


def _sample_handler(value: str) -> str:
  return value


def test_from_config_resolves_parametrized_callable():
  """A ``Callable[..., ...]`` arg is resolved, not skipped as unsupported."""
  from google.adk.tools.tool_configs import ToolArgsConfig

  class CallbackTool(BaseTool):

    def __init__(self, handler: Callable[[str], str]):
      super().__init__(name='callback_tool', description='desc')
      self.handler = handler

    async def run_async(self, **kwargs):
      pass

  config = ToolArgsConfig(handler=f'{__name__}._sample_handler')
  tool = CallbackTool.from_config(config, '')

  assert tool.handler is _sample_handler


def test_from_config_skips_list_of_non_class():
  """Non-class ``list`` element types are skipped, not an issubclass error."""
  from google.adk.tools.tool_configs import ToolArgsConfig

  class ListTool(BaseTool):

    def __init__(
        self,
        unions: Optional[list[Union[int, str]]] = None,
        anys: Optional[list[Any]] = None,
    ):
      super().__init__(name='list_tool', description='desc')
      self.unions = unions
      self.anys = anys

    async def run_async(self, **kwargs):
      pass

  config = ToolArgsConfig(unions=[1, 'two'], anys=[1, 'two'])
  tool = ListTool.from_config(config, '')

  assert tool.unions is None
  assert tool.anys is None


def test_from_config_unwraps_pep604_optional_args():
  """``T | None`` args are mapped like ``Optional[T]``, not dropped."""
  from google.adk.tools.tool_configs import ToolArgsConfig

  class SearchTool(BaseTool):

    def __init__(
        self,
        *,
        top_k: int | None = None,
        corpora: list[str] | None = None,
        threshold: float | None = None,
        corpus: Optional[str] = None,
    ):
      super().__init__(name='search', description='desc')
      self.top_k = top_k
      self.corpora = corpora
      self.threshold = threshold
      self.corpus = corpus

    async def run_async(self, **kwargs):
      pass

  config = ToolArgsConfig(
      top_k=5, corpora=['contracts'], threshold=0.4, corpus='legal'
  )
  tool = SearchTool.from_config(config, '')

  assert tool.top_k == 5
  assert tool.corpora == ['contracts']
  assert tool.threshold == 0.4
  assert tool.corpus == 'legal'


def test_from_config_skips_non_optional_pep604_unions():
  """Multi-type ``X | Y`` unions are skipped, not unwrapped as optional."""
  from google.adk.tools.tool_configs import ToolArgsConfig

  class UnionTool(BaseTool):

    def __init__(
        self,
        *,
        either: int | str | None = None,
        pair: int | str = 'default',
    ):
      super().__init__(name='union_tool', description='desc')
      self.either = either
      self.pair = pair

    async def run_async(self, **kwargs):
      pass

  config = ToolArgsConfig(either=5, pair=5)
  tool = UnionTool.from_config(config, '')

  assert tool.either is None
  assert tool.pair == 'default'


def test_vertex_ai_rag_retrieval_from_config_keeps_pep604_args():
  """VertexAiRagRetrieval's ``X | None`` args survive a YAML tool config."""
  from google.adk.tools.retrieval import vertex_ai_rag_retrieval
  from google.adk.tools.tool_configs import ToolArgsConfig

  corpus = 'projects/p/locations/us-central1/ragCorpora/123'
  config = ToolArgsConfig(
      name='retrieve_contracts',
      description='Retrieves contract clauses.',
      rag_corpora=[corpus],
      similarity_top_k=5,
      vector_distance_threshold=0.4,
  )

  tool = vertex_ai_rag_retrieval.VertexAiRagRetrieval.from_config(config, '')

  assert tool.vertex_rag_store.rag_corpora == [corpus]
  assert tool.vertex_rag_store.similarity_top_k == 5
  assert tool.vertex_rag_store.vector_distance_threshold == 0.4


def test_response_scheduling_defaults_to_none():
  """response_scheduling defaults to None, preserving existing behavior."""

  class SimpleTool(BaseTool):

    async def run_async(self, **kwargs):
      pass

  t = SimpleTool(name='test', description='desc')
  assert t.response_scheduling is None


def test_behavior_defaults_to_none():
  """behavior defaults to None, preserving existing behavior."""

  class SimpleTool(BaseTool):

    async def run_async(self, **kwargs):
      pass

  t = SimpleTool(name='test', description='desc')
  assert t.behavior is None


def test_from_config_parses_path_argument():
  """A ``pathlib.Path`` arg is built from the config value, not skipped."""
  from google.adk.tools.tool_configs import ToolArgsConfig

  class PathTool(BaseTool):

    def __init__(self, workspace: Path):
      super().__init__(name='path_tool', description='desc')
      self.workspace = workspace

    async def run_async(self, **kwargs):
      pass

  config = ToolArgsConfig(workspace='/tmp/workspace')
  tool = PathTool.from_config(config, '')

  assert tool.workspace == Path('/tmp/workspace')


@dataclasses.dataclass(frozen=True)
class _DataclassPolicy:
  allowed_prefixes: tuple[str, ...] = ('*',)
  timeout_seconds: Optional[int] = 30
  workspace: Optional[Path] = None
  labels: list[str] = dataclasses.field(default_factory=list)


def test_from_config_parses_dataclass_argument():
  """A plain ``@dataclass`` arg is built and its fields are coerced."""
  from google.adk.tools.tool_configs import ToolArgsConfig

  class DataclassTool(BaseTool):

    def __init__(self, policy: Optional[_DataclassPolicy] = None):
      super().__init__(name='dataclass_tool', description='desc')
      self.policy = policy

    async def run_async(self, **kwargs):
      pass

  config = ToolArgsConfig(
      policy={
          'allowed_prefixes': ['ls', 'cat'],
          'timeout_seconds': 5,
          'workspace': '/tmp/workspace',
      }
  )
  tool = DataclassTool.from_config(config, '')

  assert tool.policy == _DataclassPolicy(
      allowed_prefixes=('ls', 'cat'),
      timeout_seconds=5,
      workspace=Path('/tmp/workspace'),
  )


def test_from_config_parses_bash_tool_policy(tmp_path):
  """ExecuteBashTool.from_config keeps the configured command allowlist."""
  from google.adk.tools.bash_tool import ExecuteBashTool
  from google.adk.tools.tool_configs import ToolArgsConfig

  config = ToolArgsConfig(
      workspace=str(tmp_path),
      policy={'allowed_command_prefixes': ['ls', 'cat']},
  )
  tool = ExecuteBashTool.from_config(config, str(tmp_path / 'agent.yaml'))

  assert tool._policy.allowed_command_prefixes == ('ls', 'cat')
  assert tool._workspace == tmp_path


def test_from_config_resolves_relative_path_against_config_dir(tmp_path):
  """A relative path arg is resolved against the config file's directory."""
  from google.adk.tools.tool_configs import ToolArgsConfig

  class PathTool(BaseTool):

    def __init__(self, workspace: Path):
      super().__init__(name='path_tool', description='desc')
      self.workspace = workspace

    async def run_async(self, **kwargs):
      pass

  (tmp_path / 'workspace').mkdir()
  config = ToolArgsConfig(workspace='workspace')
  tool = PathTool.from_config(config, str(tmp_path / 'agent.yaml'))

  assert tool.workspace == tmp_path / 'workspace'
  assert tool.workspace.is_absolute()


def test_from_config_rejects_unknown_dataclass_field():
  """A misspelled dataclass field raises instead of being dropped."""
  from google.adk.tools.tool_configs import ToolArgsConfig

  class DataclassTool(BaseTool):

    def __init__(self, policy: Optional[_DataclassPolicy] = None):
      super().__init__(name='dataclass_tool', description='desc')
      self.policy = policy

    async def run_async(self, **kwargs):
      pass

  config = ToolArgsConfig(
      policy={'allowed_prefixes': ['ls'], 'timeout_second': 5}
  )

  with pytest.raises(ValueError, match='timeout_second'):
    DataclassTool.from_config(config, '')


def test_from_config_loads_bash_tool_from_agent_yaml(tmp_path):
  """A real agent YAML keeps the relative workspace and the bash policy."""
  from google.adk.agents import config_agent_utils

  (tmp_path / 'sandbox').mkdir()
  config_file = tmp_path / 'agent.yaml'
  config_file.write_text(
      """\
name: bash_agent
model: gemini-2.5-flash
instruction: test
tools:
  - name: google.adk.tools.bash_tool.ExecuteBashTool
    args:
      workspace: ./sandbox
      policy:
        allowed_command_prefixes: ["ls", "cat"]
""",
      encoding='utf-8',
  )

  agent = config_agent_utils.from_config(str(config_file))
  tool = agent.tools[0]

  assert tool._workspace == tmp_path / 'sandbox'
  assert tool._policy.allowed_command_prefixes == ('ls', 'cat')


def test_from_config_rejects_unknown_policy_key_from_agent_yaml(tmp_path):
  """A typo in a policy key fails the load instead of allowing everything."""
  from google.adk.agents import config_agent_utils

  config_file = tmp_path / 'agent.yaml'
  config_file.write_text(
      """\
name: bash_agent
model: gemini-2.5-flash
instruction: test
tools:
  - name: google.adk.tools.bash_tool.ExecuteBashTool
    args:
      policy:
        allowed_command_prefix: ["ls", "cat"]
""",
      encoding='utf-8',
  )

  with pytest.raises(ValueError, match='allowed_command_prefix'):
    config_agent_utils.from_config(str(config_file))


def test_from_config_rejects_string_for_tuple_field():
  """A bare string for a tuple field raises instead of per-character entries."""
  from google.adk.tools.tool_configs import ToolArgsConfig

  class DataclassTool(BaseTool):

    def __init__(self, policy: Optional[_DataclassPolicy] = None):
      super().__init__(name='dataclass_tool', description='desc')
      self.policy = policy

    async def run_async(self, **kwargs):
      pass

  config = ToolArgsConfig(policy={'allowed_prefixes': 'ls *'})

  with pytest.raises(ValueError, match='allowed_prefixes'):
    DataclassTool.from_config(config, '')


def test_from_config_rejects_string_for_list_field():
  """A bare string for a list field raises instead of per-character entries."""
  from google.adk.tools.tool_configs import ToolArgsConfig

  class DataclassTool(BaseTool):

    def __init__(self, policy: Optional[_DataclassPolicy] = None):
      super().__init__(name='dataclass_tool', description='desc')
      self.policy = policy

    async def run_async(self, **kwargs):
      pass

  config = ToolArgsConfig(policy={'labels': 'ls'})

  with pytest.raises(ValueError, match='labels'):
    DataclassTool.from_config(config, '')


def test_from_config_rejects_non_mapping_dataclass_argument():
  """A scalar for a dataclass arg raises instead of being dropped."""
  from google.adk.tools.tool_configs import ToolArgsConfig

  class DataclassTool(BaseTool):

    def __init__(self, policy: Optional[_DataclassPolicy] = None):
      super().__init__(name='dataclass_tool', description='desc')
      self.policy = policy

    async def run_async(self, **kwargs):
      pass

  config = ToolArgsConfig(policy='ls')

  with pytest.raises(ValueError, match='policy'):
    DataclassTool.from_config(config, '')


def test_from_config_rejects_string_for_list_argument():
  """A bare string for a list arg raises instead of becoming a string."""
  from google.adk.tools.tool_configs import ToolArgsConfig

  class ListTool(BaseTool):

    def __init__(self, corpora: Optional[list[str]] = None):
      super().__init__(name='list_tool', description='desc')
      self.corpora = corpora

    async def run_async(self, **kwargs):
      pass

  config = ToolArgsConfig(corpora='contracts')

  with pytest.raises(ValueError, match='corpora'):
    ListTool.from_config(config, '')


def test_from_config_rejects_string_policy_field_from_agent_yaml(tmp_path):
  """A bare string for a policy sequence fails the YAML load."""
  from google.adk.agents import config_agent_utils

  config_file = tmp_path / 'agent.yaml'
  config_file.write_text(
      """\
name: bash_agent
model: gemini-2.5-flash
instruction: test
tools:
  - name: google.adk.tools.bash_tool.ExecuteBashTool
    args:
      policy:
        allowed_command_prefixes: "ls *"
""",
      encoding='utf-8',
  )

  with pytest.raises(ValueError, match='allowed_command_prefixes'):
    config_agent_utils.from_config(str(config_file))


def test_from_config_rejects_non_mapping_policy_from_agent_yaml(tmp_path):
  """A scalar policy fails the YAML load instead of allowing everything."""
  from google.adk.agents import config_agent_utils

  config_file = tmp_path / 'agent.yaml'
  config_file.write_text(
      """\
name: bash_agent
model: gemini-2.5-flash
instruction: test
tools:
  - name: google.adk.tools.bash_tool.ExecuteBashTool
    args:
      policy: ls
""",
      encoding='utf-8',
  )

  with pytest.raises(ValueError, match='BashToolPolicy'):
    config_agent_utils.from_config(str(config_file))


def test_from_config_keeps_default_policy_for_null_from_agent_yaml(tmp_path):
  """An explicit null policy keeps the default policy."""
  from google.adk.agents import config_agent_utils
  from google.adk.tools.bash_tool import BashToolPolicy

  config_file = tmp_path / 'agent.yaml'
  config_file.write_text(
      """\
name: bash_agent
model: gemini-2.5-flash
instruction: test
tools:
  - name: google.adk.tools.bash_tool.ExecuteBashTool
    args:
      policy: null
""",
      encoding='utf-8',
  )

  agent = config_agent_utils.from_config(str(config_file))

  assert agent.tools[0]._policy == BashToolPolicy()
