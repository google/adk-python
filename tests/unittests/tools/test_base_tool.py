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

import collections
import collections.abc
import dataclasses
import pathlib
from typing import Annotated
from typing import Any
from typing import Callable
from typing import Literal
from typing import Optional
from typing import Union

from fastapi.openapi.models import HTTPBearer
from google.adk.agents import config_agent_utils
from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.sequential_agent import SequentialAgent
from google.adk.auth.auth_credential import AuthCredential
from google.adk.auth.auth_credential import AuthCredentialTypes
from google.adk.auth.auth_schemes import AuthScheme
from google.adk.auth.auth_tool import AuthConfig
from google.adk.models.llm_request import LlmRequest
from google.adk.sessions.in_memory_session_service import InMemorySessionService
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.tool_configs import ToolArgsConfig
from google.adk.tools.tool_context import ToolContext
from google.genai import types
import pydantic
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import field_validator
from pydantic import model_validator
from pydantic import ValidationError
from pydantic_core import core_schema
import pytest
from typing_extensions import TypedDict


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

  class CallbackTool(BaseTool):

    def __init__(self, handler: Callable[[str], str]):
      super().__init__(name='callback_tool', description='desc')
      self.handler = handler

    async def run_async(self, **kwargs):
      pass

  config = ToolArgsConfig(handler=f'{__name__}._sample_handler')
  tool = CallbackTool.from_config(config, '')

  assert tool.handler is _sample_handler


def test_from_config_validates_list_of_non_class() -> None:
  """Non-class ``list`` element types are validated, not skipped or errored."""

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

  assert tool.unions == [1, 'two']
  assert tool.anys == [1, 'two']


def test_from_config_unwraps_pep604_optional_args():
  """``T | None`` args are mapped like ``Optional[T]``, not dropped."""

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


def test_from_config_validates_non_optional_pep604_unions() -> None:
  """Multi-type ``X | Y`` unions are validated, not skipped."""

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

  assert tool.either == 5
  assert tool.pair == 5


def test_vertex_ai_rag_retrieval_from_config_keeps_pep604_args():
  """VertexAiRagRetrieval's ``X | None`` args survive a YAML tool config."""
  from google.adk.tools.retrieval import vertex_ai_rag_retrieval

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


_NOT_CALLABLE = 42
_UNSUPPORTED = 'Unsupported parsing for argument'
_ForeignPath = (
    pathlib.WindowsPath
    if isinstance(pathlib.PurePath(), pathlib.PurePosixPath)
    else pathlib.PosixPath
)


def _requires_approval(value: str) -> bool:
  return value == 'sensitive'


class _FakePath:

  def __init__(self, value: str | bytes) -> None:
    self._value = value

  def __fspath__(self) -> str | bytes:
    return self._value


class _Opaque:
  pass


@dataclasses.dataclass(frozen=True)
class _InnerPolicy:
  prefixes: tuple[str, ...] = ('*',)


@dataclasses.dataclass(frozen=True)
class _OuterPolicy:
  inner: _InnerPolicy


class _AllowExtraModel(BaseModel):
  model_config = ConfigDict(extra='allow')
  name: str = 'default'


class _IgnoreExtraModel(BaseModel):
  model_config = ConfigDict(extra='ignore')
  name: str = 'default'


class _DefaultModel(BaseModel):
  name: str = 'default'


class _ForbidExtraModel(BaseModel):
  model_config = ConfigDict(extra='forbid')
  name: str = 'default'


class _SmallAllowModel(BaseModel):
  model_config = ConfigDict(extra='allow')
  a: int


class _BigAllowModel(BaseModel):
  model_config = ConfigDict(extra='allow')
  a: int
  b: int


class _CatAllowModel(BaseModel):
  model_config = ConfigDict(extra='allow')
  pet_type: Literal['cat']
  meows: int = 1


class _DogAllowModel(BaseModel):
  model_config = ConfigDict(extra='allow')
  pet_type: Literal['dog']
  barks: int = 1


class _CatForbidModel(BaseModel):
  model_config = ConfigDict(extra='forbid')
  pet_type: Literal['cat']
  meows: int = 1


class _DogForbidModel(BaseModel):
  model_config = ConfigDict(extra='forbid')
  pet_type: Literal['dog']
  barks: int = 1


class _ForbidWrapperModel(BaseModel):
  model_config = ConfigDict(extra='forbid')
  cred: AuthCredential
  policy: _InnerPolicy | None = None


@dataclasses.dataclass
class _DcWrapper:
  cred: AuthCredential
  forbid_model: _ForbidExtraModel | None = None


class _PlainTypedDict(TypedDict):
  name: str


class _DefaultWrapperModel(BaseModel):
  policy: _InnerPolicy | None = None
  plain_td: _PlainTypedDict | None = None


@pydantic.with_config(ConfigDict(extra='allow'))
class _AllowTypedDict(TypedDict):
  name: str


@pydantic.dataclasses.dataclass(config=ConfigDict(extra='allow'))
class _PydanticAllowDc:
  name: str


class _DeferredForbidModel(BaseModel):
  model_config = ConfigDict(defer_build=True, extra='forbid')
  name: str = 'default'


class _UnresolvedRefModel(BaseModel):
  missing: 'NoSuchConfigType'  # type: ignore[name-defined]


class _BrokenSchemaType:

  @classmethod
  def __get_pydantic_core_schema__(
      cls, source_type: Any, handler: Any
  ) -> core_schema.CoreSchema:
    del source_type, handler
    return core_schema.definition_reference_schema('missing-ref')


class _ForwardParentModel(BaseModel):
  child: '_ForwardChildModel | None' = None
  name: str = 'default'


class _ForwardChildModel(BaseModel):
  model_config = ConfigDict(extra='forbid')
  value: int


class _MutatingBeforeModel(BaseModel):
  new_key: int

  @model_validator(mode='before')
  @classmethod
  def _rename_old(cls, data: Any) -> Any:
    if isinstance(data, dict) and 'old_key' in data:
      data['new_key'] = data.pop('old_key')
    return data


class _WrapModel(BaseModel):
  value: int

  @model_validator(mode='wrap')
  @classmethod
  def _coerce_int(cls, data: Any, handler: Any) -> Any:
    if isinstance(data, int):
      return handler({'value': data})
    return handler(data)


class _FrozenModel(BaseModel):
  model_config = ConfigDict(frozen=True)
  value: int


@dataclasses.dataclass
class _DcWithPostInit:
  item: _FrozenModel
  doubled: int = 0

  def __post_init__(self) -> None:
    self.doubled = self.item.value * 2


class _ConfigTool(BaseTool):

  def __init__(
      self,
      opaque: _Opaque | None = None,
      untyped=None,
      foreign: _ForeignPath | None = None,  # type: ignore[valid-type]
      unresolved: _UnresolvedRefModel | None = None,
      broken_schema: _BrokenSchemaType | None = None,
      items_tuple: tuple[str, ...] = (),
      items_list: list[str] | None = None,
      items_set: set[str] | None = None,
      bare_list: list | None = None,
      bare_set: set | None = None,
      policy: _InnerPolicy | None = None,
      outer: _OuterPolicy | None = None,
      plain_td: _PlainTypedDict | None = None,
      allow_td: _AllowTypedDict | None = None,
      pydantic_allow_dc: _PydanticAllowDc | None = None,
      allow_model: _AllowExtraModel | None = None,
      allow_models: list[_AllowExtraModel] | None = None,
      allow_or_int: _AllowExtraModel | int | None = None,
      ignore_model: _IgnoreExtraModel | None = None,
      default_model: _DefaultModel | None = None,
      forbid_model: _ForbidExtraModel | None = None,
      deferred_forbid: _DeferredForbidModel | None = None,
      forward_parent: _ForwardParentModel | None = None,
      mutating_before: _MutatingBeforeModel | None = None,
      wrap_model: _WrapModel | None = None,
      frozen_set: set[_FrozenModel] | None = None,
      dc_post_init: _DcWithPostInit | None = None,
      auth_config: AuthConfig | None = None,
      auth_credential: AuthCredential | None = None,
      auth_scheme: AuthScheme | None = None,
      small_or_big: _SmallAllowModel | _BigAllowModel | None = None,
      pet: (
          Annotated[
              _CatAllowModel | _DogAllowModel, Field(discriminator='pet_type')
          ]
          | None
      ) = None,
      forbid_pet: (
          Annotated[
              _CatForbidModel | _DogForbidModel,
              Field(discriminator='pet_type'),
          ]
          | None
      ) = None,
      wrapper: _ForbidWrapperModel | None = None,
      default_wrapper: _DefaultWrapperModel | None = None,
      dc_wrapper: _DcWrapper | None = None,
      root: pathlib.Path | None = None,
      extra: list[pathlib.Path] | None = None,
      pair: tuple[pathlib.Path, ...] | None = None,
      path_set: set[pathlib.Path] | None = None,
      path_frozenset: frozenset[pathlib.Path] | None = None,
      path_dict: dict[str, pathlib.Path] | None = None,
      path_deque: collections.deque[pathlib.Path] | None = None,
      path_seq: collections.abc.Sequence[pathlib.Path] | None = None,
      path_mseq: collections.abc.MutableSequence[pathlib.Path] | None = None,
      path_abc_set: collections.abc.Set[pathlib.Path] | None = None,
      path_mset: collections.abc.MutableSet[pathlib.Path] | None = None,
      path_map: collections.abc.Mapping[str, pathlib.Path] | None = None,
      path_mmap: collections.abc.MutableMapping[str, pathlib.Path] | None = (
          None
      ),
      path_collection: collections.abc.Collection[pathlib.Path] | None = None,
      path_or_int: int | pathlib.Path | None = None,
      posix: pathlib.PurePosixPath | None = None,
      windows: pathlib.PureWindowsPath | None = None,
      annotated: Annotated[pathlib.Path, 'doc'] | None = None,
      limit: Annotated[int, Field(gt=0)] = 1,
      gate: bool | Callable[..., bool] | None = True,
      opt: Callable[[str], str] | None = None,
      handlers: list[Callable[[str], str]] | None = None,
      handler_deque: collections.deque[Callable[[str], str]] | None = None,
      bare_abc: collections.abc.Callable | None = None,
      bare_typing: Callable | None = None,
      cb_or_str: Callable[..., str] | str | None = None,
      str_or_cb: str | Callable[..., str] | None = None,
      ann_cb_or_str: Annotated[Callable[..., str], 'doc'] | str | None = None,
      ann_str_or_cb: Annotated[str, 'doc'] | Callable[..., str] | None = None,
  ):
    attrs = {k: v for k, v in locals().items() if k != 'self'}
    BaseTool.__init__(self, name='cfg', description='desc')
    self.__dict__.update(attrs)


class _KwargsTool(BaseTool):

  def __init__(self, **extra: int):
    super().__init__(name='kw', description='desc')
    self.extra = extra


class _UntypedKwargsTool(BaseTool):

  def __init__(self, **extra):
    super().__init__(name='ukw', description='desc')


def _from_cfg(cfg_path: str = '', **kwargs: Any) -> _ConfigTool:
  return _ConfigTool.from_config(ToolArgsConfig(**kwargs), cfg_path)


@pytest.mark.parametrize(
    ('tool_cls', 'args', 'pattern'),
    [
        (_ConfigTool, {'cnt': 2}, 'Unknown arguments.*cnt'),
        (_ConfigTool, {'self': 'bad'}, 'Unknown arguments.*self'),
        (_KwargsTool, {'self': 1}, 'Unknown arguments.*self'),
        (_ConfigTool, {'opaque': {}}, _UNSUPPORTED),
        (_ConfigTool, {'untyped': 'x'}, _UNSUPPORTED),
        (_ConfigTool, {'foreign': 'sub'}, _UNSUPPORTED),
        (_ConfigTool, {'unresolved': {'missing': 1}}, _UNSUPPORTED),
        (_ConfigTool, {'broken_schema': {}}, _UNSUPPORTED),
        (_ConfigTool, {'path_collection': ['sub']}, _UNSUPPORTED),
        (_UntypedKwargsTool, {'k': 1}, _UNSUPPORTED),
    ],
)
def test_from_config_rejects_unknown_and_unsupported_args(
    tool_cls: type[BaseTool], args: dict[str, Any], pattern: str
) -> None:
  """Unknown keys and unsupported or untyped annotations raise ValueError."""
  with pytest.raises(ValueError, match=pattern):
    tool_cls.from_config(ToolArgsConfig(**args), '')


@pytest.mark.parametrize(
    'field', ['items_tuple', 'items_list', 'items_set', 'bare_list', 'bare_set']
)
@pytest.mark.parametrize('bad_value', ['ls *', b'ls *', {'*': 1}])
def test_from_config_rejects_scalar_or_mapping_for_collections(
    field: str, bad_value: Any
) -> None:
  """Scalar strings, bytes, and mappings fail validation for sequence/set args."""
  with pytest.raises(ValueError):
    _from_cfg(**{field: bad_value})


@pytest.mark.parametrize(
    ('tool_cls', 'args', 'expected_detail'),
    [
        (_ConfigTool, {'policy': {'typo': ['ls']}}, 'typo:'),
        (_ConfigTool, {'outer': {'inner': {'typo': ['ls']}}}, 'inner.typo:'),
        (_ConfigTool, {'policy': 'ls'}, 'dictionary'),
        (_ConfigTool, {'plain_td': {'name': 'ok', 'typo': 1}}, 'typo:'),
        (_ConfigTool, {'forbid_model': {'typo': 1}}, 'typo:'),
        (_ConfigTool, {'deferred_forbid': {'typo': 1}}, 'typo:'),
        (
            _ConfigTool,
            {'forward_parent': {'child': {'value': 1, 'typo': 2}}},
            'child.typo:',
        ),
        (_ConfigTool, {'allow_or_int': {'name': 123}}, 'name:'),
        (_ConfigTool, {'forbid_pet': {'pet_type': 'cat', 'typo': 1}}, 'typo:'),
        (
            _ConfigTool,
            {'wrapper': {'cred': {'auth_type': 'apiKey'}, 'typo': 1}},
            'typo:',
        ),
        (
            _ConfigTool,
            {
                'wrapper': {
                    'cred': {'auth_type': 'apiKey'},
                    'policy': {'typo': ['ls']},
                }
            },
            'policy.typo:',
        ),
        (
            _ConfigTool,
            {'dc_wrapper': {'cred': {'auth_type': 'apiKey'}, 'typo': 1}},
            'typo:',
        ),
        (
            _ConfigTool,
            {
                'dc_wrapper': {
                    'cred': {'auth_type': 'apiKey'},
                    'forbid_model': {'typo': 1},
                }
            },
            'forbid_model.typo:',
        ),
        (_ConfigTool, {'limit': 0}, 'greater than 0'),
        (_ConfigTool, {'gate': f'{__name__}._NOT_CALLABLE'}, 'callable'),
        (
            _ConfigTool,
            {'gate': f'{__name__}._does_not_exist'},
            'Invalid fully qualified name',
        ),
        (_ConfigTool, {'path_or_int': {}}, 'not a valid path'),
        (_ConfigTool, {'path_dict': {'k[0]': 123}}, 'k[0]:'),
        (_KwargsTool, {'retries': 'bad'}, 'valid integer'),
        *(
            (_ConfigTool, {'root': bad}, 'path')
            for bad in (123, True, b'sub', _FakePath(b'sub'), ['sub'], {'a': 1})
        ),
    ],
)
def test_from_config_rejects_invalid_values(
    tmp_path: pathlib.Path,
    tool_cls: type[BaseTool],
    args: dict[str, Any],
    expected_detail: str,
) -> None:
  """Invalid config values raise ValueError with clean, actionable error paths."""
  with pytest.raises(ValueError) as exc_info:
    tool_cls.from_config(ToolArgsConfig(**args), str(tmp_path / 'agent.yaml'))
  msg = str(exc_info.value)
  assert not isinstance(exc_info.value, ValidationError)
  assert tool_cls.__name__ in msg
  assert next(iter(args)) in msg
  assert expected_detail in msg
  assert '0.' not in msg
  assert 'functools.partial' not in msg
  assert 'function-before[' not in msg
  assert 'function-plain[' not in msg
  assert 'lax-or-strict[' not in msg


def test_from_config_validates_dataclasses_callables_and_kwargs() -> None:
  """Dataclasses, TypedDicts, callables, Annotated constraints, and kwargs validate."""
  fqn = f'{__name__}._sample_handler'
  tool = _from_cfg(
      policy={'prefixes': ['ls', 'cat']},
      outer={'inner': {'prefixes': ['pwd']}},
      plain_td={'name': 'ok'},
      limit=3,
      gate=None,
      opt=fqn,
      handlers=[fqn],
      handler_deque=[fqn],
      bare_abc=fqn,
      bare_typing=fqn,
  )
  assert tool.policy == _InnerPolicy(prefixes=('ls', 'cat'))
  assert tool.outer == _OuterPolicy(inner=_InnerPolicy(prefixes=('pwd',)))
  assert tool.plain_td == {'name': 'ok'}
  assert tool.limit == 3
  assert tool.gate is None
  assert tool.opt is _sample_handler
  assert tool.handlers == [_sample_handler]
  assert tool.handler_deque == collections.deque([_sample_handler])
  assert tool.bare_abc is _sample_handler
  assert tool.bare_typing is _sample_handler
  assert _from_cfg(policy=None).policy is None
  assert _KwargsTool.from_config(ToolArgsConfig(retries=2), '').extra == {
      'retries': 2
  }


def test_from_config_honors_model_and_pydantic_extra_configs() -> None:
  """BaseModel, Pydantic dataclass, and configured TypedDict keep their own config."""
  tool = _from_cfg(
      allow_model={'name': 'ok', 'custom': 7},
      allow_models=[{'name': 'item', 'extra_field': 'yes'}],
      allow_or_int={'name': 'union', 'extra_field': 9},
      ignore_model={'name': 'ok', 'ignored': 1},
      default_model={'name': 'ok', 'ignored': 1},
      allow_td={'name': 'ok', 'custom': 5},
      pydantic_allow_dc={'name': 'ok', 'custom': 6},
      auth_credential={'auth_type': 'apiKey', 'custom_ext': 'v'},
      auth_config={
          'auth_scheme': {
              'type': 'http',
              'scheme': 'bearer',
              'bearerFormat': 'JWT',
          },
          'custom_ext': 'v',
      },
      wrapper={'cred': {'auth_type': 'apiKey', 'vendor_hint': 'v'}},
      default_wrapper={
          'policy': {'typo': ['ls']},
          'plain_td': {'name': 'ok', 'typo': 1},
      },
      dc_wrapper={'cred': {'auth_type': 'apiKey', 'vendor_hint': 'v'}},
  )
  assert tool.allow_model == _AllowExtraModel(name='ok', custom=7)
  assert tool.allow_model.custom == 7
  assert tool.allow_models == [_AllowExtraModel(name='item', extra_field='yes')]
  assert tool.allow_or_int == _AllowExtraModel(name='union', extra_field=9)
  assert tool.ignore_model == _IgnoreExtraModel(name='ok')
  assert not hasattr(tool.ignore_model, 'ignored')
  assert tool.default_model == _DefaultModel(name='ok')
  assert not hasattr(tool.default_model, 'ignored')
  assert tool.allow_td == {'name': 'ok', 'custom': 5}
  assert tool.pydantic_allow_dc.name == 'ok'
  assert tool.pydantic_allow_dc.custom == 6
  assert isinstance(tool.auth_credential, AuthCredential)
  assert tool.auth_credential.auth_type == AuthCredentialTypes.API_KEY
  assert tool.auth_credential.custom_ext == 'v'
  assert isinstance(tool.auth_config, AuthConfig)
  assert isinstance(tool.auth_config.auth_scheme, HTTPBearer)
  assert tool.auth_config.custom_ext == 'v'
  assert tool.wrapper.cred.vendor_hint == 'v'
  assert tool.default_wrapper == _DefaultWrapperModel(
      policy=_InnerPolicy(), plain_td={'name': 'ok'}
  )
  assert not hasattr(tool.default_wrapper.policy, 'typo')
  assert tool.dc_wrapper.cred.vendor_hint == 'v'
  assert _from_cfg(allow_model=None, allow_or_int=5).allow_or_int == 5


def test_from_config_validates_in_a_single_pass() -> None:
  """Model validators run once in a single validation pass."""
  calls: list[int] = []

  class _CountingModel(BaseModel):
    value: int

    @field_validator('value')
    @classmethod
    def _record(cls, v: int) -> int:
      calls.append(v)
      return v

  class _CountingTool(BaseTool):

    def __init__(self, item: _CountingModel):
      super().__init__(name='cnt', description='desc')
      self.item = item

  counted = _CountingTool.from_config(ToolArgsConfig(item={'value': 7}), '')
  assert calls == [7]
  assert isinstance(counted.item, _CountingModel)
  assert counted.item.value == 7


def test_from_config_supports_forward_ref_frozen_and_validator_types() -> None:
  """Forward-ref, before/wrap validator, frozen, and post_init types work."""
  tool = _from_cfg(
      forward_parent={'name': 'p', 'child': {'value': 2}},
      mutating_before={'old_key': 3},
      wrap_model=4,
      frozen_set=[{'value': 5}],
      dc_post_init={'item': {'value': 6}},
  )
  assert tool.forward_parent == _ForwardParentModel(
      name='p', child=_ForwardChildModel(value=2)
  )
  assert tool.mutating_before == _MutatingBeforeModel(new_key=3)
  assert tool.wrap_model == _WrapModel(value=4)
  assert tool.frozen_set == {_FrozenModel(value=5)}
  assert tool.dc_post_init == _DcWithPostInit(
      item=_FrozenModel(value=6), doubled=12
  )


def test_from_config_preserves_union_matching_and_discriminators() -> None:
  """Smart union scoring and discriminated unions work with extra='allow' models."""
  tool = _from_cfg(
      auth_scheme={
          'type': 'http',
          'scheme': 'bearer',
          'bearerFormat': 'JWT',
          'x-ext': 'v',
      },
      small_or_big={'a': 1, 'b': 2},
      pet={'pet_type': 'cat', 'meows': 3, 'extra_k': 'hi'},
      forbid_pet={'pet_type': 'cat', 'meows': 2},
  )
  assert isinstance(tool.auth_scheme, HTTPBearer)
  assert tool.auth_scheme.bearerFormat == 'JWT'
  assert tool.auth_scheme.model_extra == {'x-ext': 'v'}
  assert tool.small_or_big == _BigAllowModel(a=1, b=2)
  assert tool.pet == _CatAllowModel(pet_type='cat', meows=3, extra_k='hi')
  assert tool.pet.extra_k == 'hi'
  assert tool.forbid_pet == _CatForbidModel(pet_type='cat', meows=2)


def test_from_config_skips_callable_resolution_in_str_unions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Unions combining Callable and str keep strings verbatim without importing."""
  resolved: list[str] = []

  def _record_resolve(name: str) -> Any:
    resolved.append(name)
    raise ValueError(f'Unexpected callable import for {name!r}')

  monkeypatch.setattr(
      config_agent_utils, 'resolve_fully_qualified_name', _record_resolve
  )
  tool = _from_cfg(
      cb_or_str='os.getcwd',
      str_or_cb='os.getcwd',
      ann_cb_or_str='os.getcwd',
      ann_str_or_cb='os.getcwd',
  )
  assert resolved == []
  assert tool.cb_or_str == 'os.getcwd'
  assert tool.str_or_cb == 'os.getcwd'
  assert tool.ann_cb_or_str == 'os.getcwd'
  assert tool.ann_str_or_cb == 'os.getcwd'


def test_from_config_resolves_paths(tmp_path: pathlib.Path) -> None:
  """Path parameters and standard path containers resolve against config_abs_path."""
  cfg_path = str(tmp_path / 'agent.yaml')
  abs_dir = tmp_path / 'absolute'
  tool = _from_cfg(
      cfg_path,
      root='sub/dir',
      extra=['a', str(abs_dir)],
      pair=['p'],
      path_set=['s'],
      path_frozenset=['fs'],
      path_dict={'k': 'd'},
      path_deque=['dq'],
      path_seq=['sq'],
      path_mseq=['msq'],
      path_abc_set=['as'],
      path_mset=['ms'],
      path_map={'k': 'm'},
      path_mmap={'k': 'mm'},
      posix='rel/posix',
      windows=r'rel\win',
      annotated='ann',
  )
  assert tool.root == tmp_path / 'sub' / 'dir'
  assert tool.extra == [tmp_path / 'a', abs_dir]
  assert tool.pair == (tmp_path / 'p',)
  assert tool.path_set == {tmp_path / 's'}
  assert tool.path_frozenset == frozenset({tmp_path / 'fs'})
  assert tool.path_dict == {'k': tmp_path / 'd'}
  assert tool.path_deque == collections.deque([tmp_path / 'dq'])
  assert tool.path_seq == [tmp_path / 'sq']
  assert tool.path_mseq == [tmp_path / 'msq']
  assert tool.path_abc_set == frozenset({tmp_path / 'as'})
  assert tool.path_mset == {tmp_path / 'ms'}
  assert tool.path_map == {'k': tmp_path / 'm'}
  assert tool.path_mmap == {'k': tmp_path / 'mm'}
  assert tool.annotated == tmp_path / 'ann'
  assert isinstance(tool.posix, pathlib.PurePosixPath)
  assert isinstance(tool.windows, pathlib.PureWindowsPath)
  if isinstance(pathlib.PurePath(), pathlib.PurePosixPath):
    assert tool.posix == pathlib.PurePosixPath(tmp_path) / 'rel/posix'
    assert tool.windows == pathlib.PureWindowsPath(r'rel\win')
  assert _from_cfg(cfg_path, root=None).root is None
  assert _from_cfg(cfg_path, root=str(abs_dir)).root == abs_dir
  assert _from_cfg('', root='sub').root == pathlib.Path('sub')
  assert _from_cfg(cfg_path, root=_FakePath('fsp')).root == tmp_path / 'fsp'


@pytest.mark.parametrize(
    ('require_confirmation', 'arg', 'expected'),
    [
        (True, 'x', True),
        (False, 'x', False),
        (f'{__name__}._requires_approval', 'sensitive', True),
        (f'{__name__}._requires_approval', 'safe', False),
    ],
)
@pytest.mark.asyncio
async def test_from_config_function_tool_require_confirmation(
    require_confirmation: bool | str, arg: str, expected: bool
) -> None:
  """FunctionTool.from_config accepts bool or callable require_confirmation."""
  tool = FunctionTool.from_config(
      ToolArgsConfig(
          func=f'{__name__}._sample_handler',
          require_confirmation=require_confirmation,
      ),
      '',
  )
  ctx = await _create_tool_context()
  assert await tool.check_require_confirmation({'value': arg}, ctx) is expected


def test_from_config_function_tool_invalid_require_confirmation_error() -> None:
  """Invalid require_confirmation callable names raise a plain ValueError."""
  with pytest.raises(ValueError) as exc_info:
    FunctionTool.from_config(
        ToolArgsConfig(
            func=f'{__name__}._sample_handler',
            require_confirmation='no_such_pkg.x',
        ),
        '',
    )
  msg = str(exc_info.value)
  assert not isinstance(exc_info.value, ValidationError)
  assert 'FunctionTool' in msg
  assert 'require_confirmation' in msg
  assert 'Invalid fully qualified name: no_such_pkg.x' in msg
