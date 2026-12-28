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
import datetime
from enum import Enum
from enum import IntEnum
from http import HTTPStatus
import re
from typing import Annotated
from typing import Any
from typing import Literal

from google.adk.features import FeatureName
from google.adk.features._feature_registry import temporary_feature_override
from google.adk.tools import _automatic_function_calling_util
from google.adk.tools import _function_parameter_parse_util
from google.adk.tools.tool_context import ToolContext
from google.adk.utils.variant_utils import GoogleLLMVariant
from google.genai import types
# TODO: crewai requires python 3.10 as minimum
# from crewai_tools import FileReadTool
from pydantic import AfterValidator
from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import create_model
from pydantic import Field
from pydantic import field_serializer
from pydantic import field_validator
from pydantic import RootModel
import pytest


class _Level(IntEnum):
  LOW = 1
  HIGH = 2


class _Settings(BaseModel):
  level: _Level = _Level.HIGH


class _Amount(BaseModel):
  level: int = 0


class _Wrapper(BaseModel):
  value: _Settings | _Amount = _Settings()


class _Levels(RootModel[list[_Level]]):
  pass


class _Second(BaseModel):
  kind: Literal['second'] = 'second'
  level: _Level = _Level.LOW


class _Counter(BaseModel):
  kind: Literal['counter'] = 'counter'
  level: int = 0


class _Aliased(BaseModel):
  level: _Level = Field(default=_Level.LOW, serialization_alias='lvl')


class _Letter(Enum):
  A = 'a'


class _OtherLetter(Enum):
  A = 'a'


class _Ranges(BaseModel):
  ranges: dict[tuple[int, int], str] = {(1, 2): 'a'}


class _Base64(BaseModel):
  model_config = ConfigDict(ser_json_bytes='base64')

  data: bytes = b'\xff'


class _Base64Holder(BaseModel):
  inner: _Base64 = _Base64()


class _Base64WithLetter(_Base64):
  letter: _Letter = _Letter.A


class _Base64WithLetterHolder(BaseModel):
  inner: _Base64WithLetter = _Base64WithLetter()


class _JsonSerialized(BaseModel):
  n: int = 3

  @field_serializer('n', when_used='json')
  def _serialize_n(self, n: int) -> str:
    return f'n={n}'


class _JsonSerializedHolder(BaseModel):
  inner: _JsonSerialized = _JsonSerialized()


class _JsonSerializedWithLetter(_JsonSerialized):
  letter: _Letter = _Letter.A


class _JsonSerializedWithLetterHolder(BaseModel):
  inner: _JsonSerializedWithLetter = _JsonSerializedWithLetter()


@dataclasses.dataclass
class _InnerHttp:
  status: int = HTTPStatus.OK


class _MixedDataclassBase64Holder(BaseModel):
  items: list[_InnerHttp | _Base64] = [_InnerHttp(), _Base64()]


@dataclasses.dataclass
class _UnsetDataclass:
  unset: int = dataclasses.field(init=False, repr=False)
  x: int = 1


class _UnsetDataclassModel(BaseModel):
  dc: _UnsetDataclass = Field(default_factory=_UnsetDataclass)


class _Status(BaseModel):
  status: int = HTTPStatus.OK


class _Flags(BaseModel):
  flags: int | None = re.IGNORECASE


class _Validated(BaseModel):
  status: int = HTTPStatus.OK
  flags: Annotated[int, AfterValidator(int)] = re.IGNORECASE

  @field_validator('status')
  @classmethod
  def _check_status(cls, status: int) -> int:
    return status


def _fallback_default(annotation: Any, default: Any) -> Any:
  """Returns the declared default of a parameter that falls back to pydantic.

  The tuple parameter makes every parameter of the function fall back to
  pydantic schema generation.
  """

  def func(value: annotation = default, pair: tuple[str, int] = None):
    return value

  function_decl = _automatic_function_calling_util.build_function_declaration(
      func=func
  )
  return function_decl.parameters.properties['value'].default


class TestBuildFunctionDeclarationLegacy:

  @pytest.fixture(autouse=True)
  def disable_feature_flag(self):
    """Disable the JSON_SCHEMA_FOR_FUNC_DECL feature flag for legacy tests."""
    with temporary_feature_override(
        FeatureName.JSON_SCHEMA_FOR_FUNC_DECL, False
    ):
      yield

  def test_string_input(self):
    def simple_function(input_str: str) -> str:
      return {'result': input_str}

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=simple_function
    )

    assert function_decl.name == 'simple_function'
    assert function_decl.parameters.type == 'OBJECT'
    assert function_decl.parameters.properties['input_str'].type == 'STRING'

  def test_int_input(self):
    def simple_function(input_str: int) -> str:
      return {'result': input_str}

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=simple_function
    )

    assert function_decl.name == 'simple_function'
    assert function_decl.parameters.type == 'OBJECT'
    assert function_decl.parameters.properties['input_str'].type == 'INTEGER'

  def test_float_input(self):
    def simple_function(input_str: float) -> str:
      return {'result': input_str}

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=simple_function
    )

    assert function_decl.name == 'simple_function'
    assert function_decl.parameters.type == 'OBJECT'
    assert function_decl.parameters.properties['input_str'].type == 'NUMBER'

  def test_bool_input(self):
    def simple_function(input_str: bool) -> str:
      return {'result': input_str}

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=simple_function
    )

    assert function_decl.name == 'simple_function'
    assert function_decl.parameters.type == 'OBJECT'
    assert function_decl.parameters.properties['input_str'].type == 'BOOLEAN'

  def test_array_input(self):
    def simple_function(input_str: list[str]) -> str:
      return {'result': input_str}

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=simple_function
    )

    assert function_decl.name == 'simple_function'
    assert function_decl.parameters.type == 'OBJECT'
    assert function_decl.parameters.properties['input_str'].type == 'ARRAY'

  def test_dict_input(self):
    def simple_function(input_str: dict[str, str]) -> str:
      return {'result': input_str}

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=simple_function, variant=GoogleLLMVariant.VERTEX_AI
    )

    assert function_decl.name == 'simple_function'
    assert function_decl.parameters.type == 'OBJECT'
    assert function_decl.parameters.properties['input_str'].type == 'OBJECT'
    assert (
        function_decl.parameters.properties[
            'input_str'
        ].additional_properties.type
        == 'STRING'
    )

  def test_dict_input_with_int_values(self):
    def simple_function(input_str: dict[str, int]) -> str:
      return {'result': input_str}

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=simple_function, variant=GoogleLLMVariant.VERTEX_AI
    )

    assert function_decl.name == 'simple_function'
    assert function_decl.parameters.type == 'OBJECT'
    assert function_decl.parameters.properties['input_str'].type == 'OBJECT'
    assert (
        function_decl.parameters.properties[
            'input_str'
        ].additional_properties.type
        == 'INTEGER'
    )

  def test_dict_input_with_any_values(self):
    def simple_function(input_str: dict[str, Any]) -> str:
      return {'result': input_str}

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=simple_function, variant=GoogleLLMVariant.VERTEX_AI
    )

    assert function_decl.name == 'simple_function'
    assert function_decl.parameters.type == 'OBJECT'
    assert function_decl.parameters.properties['input_str'].type == 'OBJECT'
    assert (
        function_decl.parameters.properties[
            'input_str'
        ].additional_properties.type
        is None
    )

  def test_dict_input_omits_additional_properties_on_google_ai(self):
    """Google AI rejects a declaration that carries additional_properties."""

    def simple_function(input_str: dict[str, str]) -> str:
      return str(input_str)

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=simple_function, variant=GoogleLLMVariant.GEMINI_API
    )

    schema = function_decl.parameters.properties['input_str']
    assert schema.type == 'OBJECT'
    assert schema.additional_properties is None

  def test_list_of_dict_input_omits_additional_properties_on_google_ai(self):
    """The dict nested inside a list is declared the same way."""

    def simple_function(fruits: list[dict[str, str]]) -> str:
      return str(fruits)

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=simple_function, variant=GoogleLLMVariant.GEMINI_API
    )

    schema = function_decl.parameters.properties['fruits'].items
    assert schema.type == 'OBJECT'
    assert schema.additional_properties is None

  def test_untyped_dict_input(self):
    def simple_function(input_str: dict) -> str:
      return {'result': input_str}

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=simple_function
    )

    assert function_decl.name == 'simple_function'
    assert function_decl.parameters.type == 'OBJECT'
    assert function_decl.parameters.properties['input_str'].type == 'OBJECT'
    assert (
        function_decl.parameters.properties['input_str'].additional_properties
        is None
    )

  def test_list_of_dict_input(self):
    """Test list[dict[str, str]] emits proper schema with additional_properties."""

    def simple_function(fruits: list[dict[str, str]]) -> str:
      return str(fruits)

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=simple_function, variant=GoogleLLMVariant.VERTEX_AI
    )

    assert function_decl.name == 'simple_function'
    assert function_decl.parameters.type == 'OBJECT'
    assert function_decl.parameters.properties['fruits'].type == 'ARRAY'
    assert function_decl.parameters.properties['fruits'].items.type == 'OBJECT'
    assert (
        function_decl.parameters.properties[
            'fruits'
        ].items.additional_properties.type
        == 'STRING'
    )

  def test_basemodel_input(self):
    class CustomInput(BaseModel):
      input_str: str

    def simple_function(input: CustomInput) -> str:
      return {'result': input}

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=simple_function
    )

    assert function_decl.name == 'simple_function'
    assert function_decl.parameters.type == 'OBJECT'
    assert function_decl.parameters.properties['input'].type == 'OBJECT'
    assert (
        function_decl.parameters.properties['input']
        .properties['input_str']
        .type
        == 'STRING'
    )

  def test_basemodel_required_fields(self):
    class SearchRequest(BaseModel):
      query: str
      max_results: int
      filter: str = ''

    def search(request: SearchRequest) -> list:
      return []

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=search
    )

    inner = function_decl.parameters.properties['request']
    assert set(inner.required) == {'query', 'max_results'}
    assert 'filter' not in (inner.required or [])

  def test_basemodel_all_optional_fields_no_required(self):
    class Config(BaseModel):
      timeout: int = 30
      retries: int = 3

    def run(config: Config) -> str:
      return ''

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=run
    )

    inner = function_decl.parameters.properties['config']
    assert not inner.required

  def test_nested_basemodel_required_fields(self):
    class Inner(BaseModel):
      x: int
      y: int = 0

    class Outer(BaseModel):
      inner: Inner
      label: str = ''

    def process(data: Outer) -> str:
      return ''

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=process
    )

    outer = function_decl.parameters.properties['data']
    assert set(outer.required) == {'inner'}
    assert 'label' not in (outer.required or [])

    inner = outer.properties['inner']
    assert set(inner.required) == {'x'}
    assert 'y' not in (inner.required or [])

  def test_toolcontext_ignored(self):
    def simple_function(input_str: str, tool_context: ToolContext) -> str:
      return {'result': input_str}

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=simple_function, ignore_params=['tool_context']
    )

    assert function_decl.name == 'simple_function'
    assert function_decl.parameters.type == 'OBJECT'
    assert function_decl.parameters.properties['input_str'].type == 'STRING'
    assert 'tool_context' not in function_decl.parameters.properties

  def test_get_required_fields_no_properties_returns_empty_list(self):
    # A schema without properties must yield [] rather than None for any
    # caller that relies on the declared list[str] return.
    assert (
        _function_parameter_parse_util._get_required_fields(
            types.Schema(type='OBJECT')
        )
        == []
    )
    assert (
        _function_parameter_parse_util._get_required_fields(
            types.Schema(type='OBJECT', properties={})
        )
        == []
    )

  def test_build_declaration_includes_required_parameters(self):
    def simple_function(input_str: str) -> str:
      return {'result': input_str}

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=simple_function
    )

    assert function_decl.parameters.required == ['input_str']

  def test_build_declaration_marks_optional_without_default_as_required(self):
    def optional_no_default(name: str, nickname: str | None) -> str:
      return name

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=optional_no_default
    )

    assert function_decl.parameters.required == ['name', 'nickname']

  def test_build_declaration_omits_optional_with_none_default(self):
    def optional_none_default(
        name: str, nickname: str | None = None, x: Any = None
    ) -> str:
      return name

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=optional_none_default
    )

    assert function_decl.parameters.required == ['name']

  def test_all_parameters_ignored_results_in_no_parameters_schema(self):
    def only_context(tool_context: ToolContext) -> str:
      return ''

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=only_context, ignore_params=['tool_context']
    )

    # No parameters remain after ignoring tool_context, so the declaration
    # carries no parameter schema instead of one with required=None.
    assert function_decl.parameters is None

  def test_basemodel(self):
    class SimpleFunction(BaseModel):
      input_str: str
      custom_input: int

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=SimpleFunction, ignore_params=['custom_input']
    )

    assert function_decl.name == 'SimpleFunction'
    assert function_decl.parameters.type == 'OBJECT'
    assert function_decl.parameters.properties['input_str'].type == 'STRING'
    assert 'custom_input' not in function_decl.parameters.properties

  def test_nested_basemodel_input(self):
    class ChildInput(BaseModel):
      input_str: str

    class CustomInput(BaseModel):
      child: ChildInput

    def simple_function(input: CustomInput) -> str:
      return {'result': input}

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=simple_function
    )

    assert function_decl.name == 'simple_function'
    assert function_decl.parameters.type == 'OBJECT'
    assert function_decl.parameters.properties['input'].type == 'OBJECT'
    assert (
        function_decl.parameters.properties['input'].properties['child'].type
        == 'OBJECT'
    )
    assert (
        function_decl.parameters.properties['input']
        .properties['child']
        .properties['input_str']
        .type
        == 'STRING'
    )

  def test_basemodel_with_nested_basemodel(self):
    class ChildInput(BaseModel):
      input_str: str

    class CustomInput(BaseModel):
      child: ChildInput

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=CustomInput, ignore_params=['custom_input']
    )

    assert function_decl.name == 'CustomInput'
    assert function_decl.parameters.type == 'OBJECT'
    assert function_decl.parameters.properties['child'].type == 'OBJECT'
    assert (
        function_decl.parameters.properties['child']
        .properties['input_str']
        .type
        == 'STRING'
    )
    assert 'custom_input' not in function_decl.parameters.properties

  def test_list(self):
    def simple_function(
        input_str: list[str], input_dir: list[dict[str, str]]
    ) -> str:
      return {'result': input_str}

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=simple_function, variant=GoogleLLMVariant.VERTEX_AI
    )

    assert function_decl.name == 'simple_function'
    assert function_decl.parameters.type == 'OBJECT'
    assert function_decl.parameters.properties['input_str'].type == 'ARRAY'
    assert (
        function_decl.parameters.properties['input_str'].items.type == 'STRING'
    )
    assert function_decl.parameters.properties['input_dir'].type == 'ARRAY'
    assert (
        function_decl.parameters.properties['input_dir'].items.type == 'OBJECT'
    )
    assert (
        function_decl.parameters.properties[
            'input_dir'
        ].items.additional_properties.type
        == 'STRING'
    )

  def test_enums(self):

    class InputEnum(Enum):
      AGENT = 'agent'
      TOOL = 'tool'

    def simple_function(input: InputEnum = InputEnum.AGENT):
      return input.value

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=simple_function
    )

    assert function_decl.name == 'simple_function'
    assert function_decl.parameters.type == 'OBJECT'
    assert function_decl.parameters.properties['input'].type == 'STRING'
    assert function_decl.parameters.properties['input'].default == 'agent'
    assert function_decl.parameters.properties['input'].enum == [
        'agent',
        'tool',
    ]

    def simple_function_with_wrong_enum(input: InputEnum = 'WRONG_ENUM'):
      return input.value

    with pytest.raises(ValueError):
      _automatic_function_calling_util.build_function_declaration(
          func=simple_function_with_wrong_enum
      )

  def test_int_enum(self):
    """An IntEnum parameter declares its values as strings."""

    class Level(IntEnum):
      LOW = 1
      HIGH = 2

    def set_level(level: Level = Level.LOW):
      return level.value

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=set_level
    )

    level_schema = function_decl.parameters.properties['level']
    assert level_schema.type == 'STRING'
    assert level_schema.enum == ['1', '2']
    assert level_schema.default == '1'
    # The declaration must be valid for types.Schema's own contract: an
    # `enum` field on a STRING schema must contain only strings.
    types.Schema(type=level_schema.type, enum=level_schema.enum)

  def test_int_enum_rejects_non_member_default(self):
    """An IntEnum parameter rejects a non-member default value."""

    class Level(IntEnum):
      LOW = 1
      HIGH = 2

    def set_level_with_invalid_string_default(level: Level = '1'):
      return level.value

    with pytest.raises(ValueError):
      _automatic_function_calling_util.build_function_declaration(
          func=set_level_with_invalid_string_default
      )

  def test_enum_unserializable_value_raises_value_error(self):
    """An Enum with non-serializable value raises ValueError on declaration."""

    class UnserializableEnum(Enum):
      UNSERIALIZABLE = object()

    def set_val(val: UnserializableEnum = UnserializableEnum.UNSERIALIZABLE):
      return val

    with pytest.raises(ValueError):
      _automatic_function_calling_util.build_function_declaration(func=set_val)

  def test_bool_enum(self):
    """A bool Enum parameter declares its values as json-encoded strings."""

    class BoolEnum(Enum):
      YES = True
      NO = False

    def set_flag(flag: BoolEnum = BoolEnum.YES):
      return flag.value

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=set_flag
    )

    flag_schema = function_decl.parameters.properties['flag']
    assert flag_schema.type == 'STRING'
    assert flag_schema.enum == ['true', 'false']
    assert flag_schema.default == 'true'

  def test_render_enum_value(self):
    """_render_enum_value converts values to string or raises ValueError."""

    class SampleEnum(Enum):
      STR = 'hello'
      NUM = 42
      FLAG = True
      UNSERIALIZABLE = object()

    assert (
        _function_parameter_parse_util._render_enum_value('hello', SampleEnum)
        == 'hello'
    )
    assert (
        _function_parameter_parse_util._render_enum_value(42, SampleEnum)
        == '42'
    )
    assert (
        _function_parameter_parse_util._render_enum_value(True, SampleEnum)
        == 'true'
    )
    with pytest.raises(ValueError, match='is not serializable'):
      _function_parameter_parse_util._render_enum_value(
          SampleEnum.UNSERIALIZABLE.value, SampleEnum
      )

  def test_enum_fallback_with_member_default(self):
    """An Enum falling back to pydantic succeeds with a member default."""

    class DateEnum(Enum):
      EPOCH = datetime.date(1970, 1, 1)

    def set_date(date: DateEnum = DateEnum.EPOCH):
      return date

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=set_date
    )
    date_schema = function_decl.parameters.properties['date']
    assert date_schema.enum == ['1970-01-01']
    assert date_schema.default == '1970-01-01'

  def test_enum_fallback_rejects_invalid_default(self):
    """An Enum falling back to pydantic rejects an invalid default value."""

    class DateEnum(Enum):
      EPOCH = datetime.date(1970, 1, 1)

    def set_date_invalid(date: DateEnum = datetime.date(2000, 1, 1)):
      return date

    with pytest.raises(ValueError):
      _automatic_function_calling_util.build_function_declaration(
          func=set_date_invalid
      )

  @pytest.mark.parametrize(
      'variant', [GoogleLLMVariant.GEMINI_API, GoogleLLMVariant.VERTEX_AI]
  )
  def test_int_enum_falling_back_to_pydantic(self, variant):
    """An IntEnum declares its values as strings when its function falls back.

    The tuple parameter makes every parameter of the function fall back to
    pydantic schema generation.
    """

    class Level(IntEnum):
      LOW = 1
      HIGH = 2

    def set_level(level: Level = Level.HIGH, pair: tuple[str, int] = None):
      return level.value

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=set_level, variant=variant
    )

    level_schema = function_decl.parameters.properties['level']
    assert level_schema.type == 'STRING'
    assert level_schema.enum == ['1', '2']
    assert level_schema.default == '2'

  @pytest.mark.parametrize(
      'annotation',
      [
          Annotated[_Level, Field(description='The level.')],
          _Level | None,
          _Level | str,
          str | _Level,
      ],
      ids=['annotated', 'optional', 'union', 'union_str_first'],
  )
  def test_wrapped_int_enum_default_falling_back_to_pydantic(self, annotation):
    """An IntEnum default in Annotated or a union is one of the enum values."""
    assert _fallback_default(annotation, _Level.HIGH) == '2'

  @pytest.mark.parametrize(
      'annotation, default, expected',
      [
          (list[_Level], [_Level.HIGH], ['2']),
          (tuple[_Level, int], (_Level.HIGH, 1), ['2', 1]),
          (list[_Level], {_Level.HIGH}, ['2']),
          (dict[str, _Level], {'a': _Level.HIGH}, {'a': '2'}),
          (dict[_Level, int], {_Level.HIGH: 1}, {'2': 1}),
          (
              dict[tuple[int, int], _Level],
              {(1, 2): _Level.HIGH},
              {(1, 2): '2'},
          ),
      ],
      ids=['list', 'tuple', 'set', 'dict_value', 'dict_key', 'tuple_key'],
  )
  def test_int_enum_in_container_default_falling_back_to_pydantic(
      self, annotation, default, expected
  ):
    """An IntEnum in a container default is one of the enum values."""
    assert _fallback_default(annotation, default) == expected

  def test_enum_set_default_falling_back_to_pydantic_is_sorted(self):
    """An Enum set default is emitted as a sorted list."""

    class Color(Enum):
      RED = 'red'
      GREEN = 'green'
      BLUE = 'blue'
      GRAY = 'gray'

    default = {Color.RED, Color.GREEN, Color.BLUE, Color.GRAY}

    assert _fallback_default(list[Color], default) == [
        'blue',
        'gray',
        'green',
        'red',
    ]

  @pytest.mark.parametrize(
      'annotation, default, expected',
      [
          (_Settings, _Settings(level=_Level.LOW), {'level': '1'}),
          (
              _Wrapper,
              _Wrapper(value=_Amount(level=2)),
              {'value': {'level': 2}},
          ),
          (_Levels, _Levels([_Level.HIGH]), ['2']),
          (_Aliased, _Aliased(level=_Level.HIGH), {'level': '2'}),
      ],
      ids=['model', 'nested_model', 'root_model', 'serialization_alias'],
  )
  def test_int_enum_in_model_default_falling_back_to_pydantic(
      self, annotation, default, expected
  ):
    """Enum members in a model default are their string values."""
    assert _fallback_default(annotation, default) == expected

  @pytest.mark.parametrize(
      'annotation, default, expected',
      [
          (str | list[_Level], [_Level.HIGH], ['2']),
          (list[_Level] | _Settings, _Settings(), {'level': '2'}),
          (_Settings | _Amount, _Amount(level=2), {'level': 2}),
          (Any | dict[_Level, int], {_Level.HIGH: 1}, {'2': 1}),
          (
              tuple[int] | tuple[int, _Level],
              (1, _Level.HIGH),
              [1, '2'],
          ),
      ],
      ids=[
          'str_or_list',
          'list_or_model',
          'model_of_other_member',
          'any_or_dict',
          'tuples',
      ],
  )
  def test_int_enum_in_union_default_falling_back_to_pydantic(
      self, annotation, default, expected
  ):
    """Enum members in a union default are their string values."""
    assert _fallback_default(annotation, default) == expected

  @pytest.mark.parametrize(
      'default, expected',
      [
          (_Second(level=_Level.HIGH), {'kind': 'second', 'level': '2'}),
          (_Counter(level=2), {'kind': 'counter', 'level': 2}),
      ],
      ids=['enum_field', 'int_field'],
  )
  def test_int_enum_in_discriminated_union_default_falling_back_to_pydantic(
      self, default, expected
  ):
    """Enum members in a discriminated union default are their string values."""

    class First(BaseModel):
      kind: Literal['first'] = 'first'
      level: _Level = _Level.LOW

    annotation = Annotated[
        First | _Second | _Counter, Field(discriminator='kind')
    ]

    assert _fallback_default(annotation, default) == expected

  def test_int_enum_model_field_default_falling_back_to_pydantic(self):
    """An IntEnum model field default is one of the enum values."""

    def set_settings(settings: _Settings = None, pair: tuple[str, int] = None):
      return settings

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=set_settings
    )

    settings_schema = function_decl.parameters.properties['settings']
    assert settings_schema.properties['level'].default == '2'

  @pytest.mark.parametrize(
      'annotation, default, expected',
      [(_Level, 2, '2'), (_Letter, _OtherLetter.A, 'a')],
      ids=['raw_value', 'member_of_other_enum'],
  )
  def test_enum_default_by_value_falling_back_to_pydantic(
      self, annotation, default, expected
  ):
    """A bare Enum default given by value is its member's string value."""
    assert _fallback_default(annotation, default) == expected

  @pytest.mark.parametrize(
      'annotation, default',
      [
          (int, HTTPStatus.OK),
          (int | None, HTTPStatus.OK),
          (Annotated[int, Field(ge=0)], re.IGNORECASE),
      ],
      ids=['int', 'optional_int', 'annotated_int'],
  )
  def test_int_enum_default_of_int_falling_back_to_pydantic_is_kept(
      self, annotation, default
  ):
    """An IntEnum default of an int parameter is declared as an integer."""
    assert _fallback_default(annotation, default) == default.value

  @pytest.mark.parametrize(
      'model, field, expected',
      [
          (_Ranges, 'ranges', {'1,2': 'a'}),
          (_Base64Holder, 'inner', {'data': '_w=='}),
          (_JsonSerializedHolder, 'inner', {'n': 'n=3'}),
          (
              _Base64WithLetterHolder,
              'inner',
              {'data': '_w==', 'letter': 'a'},
          ),
          (
              _JsonSerializedWithLetterHolder,
              'inner',
              {'n': 'n=3', 'letter': 'a'},
          ),
          (_Status, 'status', 200),
          (_Flags, 'flags', 2),
          (_Validated, 'status', 200),
          (_Validated, 'flags', 2),
          (
              _MixedDataclassBase64Holder,
              'items',
              [{'status': 200}, {'data': '_w=='}],
          ),
      ],
      ids=[
          'tuple_keys',
          'base64_bytes',
          'json_serializer',
          'base64_bytes_with_str_enum',
          'json_serializer_with_str_enum',
          'int',
          'flag',
          'field_validator',
          'after_validator',
          'mixed_dataclass_and_base64',
      ],
  )
  def test_model_field_default_without_enum_value_falling_back_to_pydantic(
      self, model, field, expected
  ):
    """A model field default with no Enum value to declare is kept."""

    def func(value: model = None, pair: tuple[str, int] = None):
      return value

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=func
    )

    model_schema = function_decl.parameters.properties['value']
    assert model_schema.properties[field].default == expected

  def test_unorderable_set_model_field_default_falling_back_to_pydantic(self):
    """An unorderable set model field default is emitted as a list."""

    class Mixed(BaseModel):
      values: list[_Level | str | float] = {_Level.HIGH, 'a', 1.5}

    def func(value: Mixed = None, pair: tuple[str, int] = None):
      return value

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=func
    )

    default = (
        function_decl.parameters.properties['value']
        .properties['values']
        .default
    )
    assert sorted(default, key=str) == [1.5, '2', 'a']

  @pytest.mark.parametrize(
      'field, expected',
      [('levels', ['2']), ('settings', {'level': '2'})],
      ids=['root_model', 'model'],
  )
  def test_model_overriding_iter_field_default_falling_back_to_pydantic(
      self, field, expected
  ):
    """A model field default whose model overrides `__iter__` is rendered."""

    class IterableLevels(RootModel[list[_Level]]):

      def __iter__(self):
        return iter(self.root)

    class IterableSettings(BaseModel):
      level: _Level = _Level.HIGH

      def __iter__(self):
        return iter([self.level])

    class IterableHolder(BaseModel):
      levels: IterableLevels = IterableLevels([_Level.HIGH])
      settings: IterableSettings = IterableSettings()

    def func(value: IterableHolder = None, pair: tuple[str, int] = None):
      return value

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=func
    )

    model_schema = function_decl.parameters.properties['value']
    assert model_schema.properties[field].default == expected

  def test_dataclass_in_model_field_default_falling_back_to_pydantic(self):
    """An Enum member in a dataclass in a model field default is rendered."""

    @dataclasses.dataclass
    class Inner:
      level: _Level = _Level.HIGH

    class Holder(BaseModel):
      inner: list[Inner] = [Inner()]

    class Outer(BaseModel):
      holder: Holder = Holder()

    def func(value: Outer = None, pair: tuple[str, int] = None):
      return value

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=func
    )

    model_schema = function_decl.parameters.properties['value']
    assert model_schema.properties['holder'].default == {
        'inner': [{'level': '2'}]
    }

  @pytest.mark.parametrize(
      'base', [_Base64, _UnsetDataclassModel], ids=['base64', 'unset_dataclass']
  )
  def test_unencodable_model_field_default_falling_back_to_pydantic(self, base):
    """A model field default that cannot be encoded is left out."""

    class WithLevel(base):
      level: _Level = _Level.HIGH

    class WithLevelHolder(BaseModel):
      inner: WithLevel = WithLevel()

    def func(value: WithLevelHolder = None, pair: tuple[str, int] = None):
      return value

    with pytest.warns(UserWarning, match='non-serializable-default'):
      function_decl = (
          _automatic_function_calling_util.build_function_declaration(func=func)
      )

    inner_schema = function_decl.parameters.properties['value'].properties[
        'inner'
    ]
    assert inner_schema.default is None
    assert inner_schema.properties['level'].default == '2'

  @pytest.mark.parametrize(
      'annotation, default', [(int, 'a'), (bool, 0)], ids=['int', 'bool']
  )
  def test_fallback_keeps_default_of_another_type(self, annotation, default):
    """A default not of its parameter's type is emitted as before."""

    def func(value: annotation = default, pair: tuple[str, int] = None):
      return value

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=func
    )

    assert function_decl.parameters.properties['value'].default == default
    assert 'value' not in function_decl.parameters.required

  @pytest.mark.parametrize(
      'variant', [GoogleLLMVariant.GEMINI_API, GoogleLLMVariant.VERTEX_AI]
  )
  def test_model_field_named_default_falling_back_to_pydantic(self, variant):
    """A model field named `default` is declared like any other field."""

    class Range(BaseModel):
      default: tuple[int, int] = (0, 10)

    def set_range(value: Range, pair: tuple[str, int] = None):
      return value

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=set_range, variant=variant
    )

    default_schema = function_decl.parameters.properties['value'].properties[
        'default'
    ]
    assert default_schema.type == 'ARRAY'
    assert [schema.type for schema in default_schema.items.any_of] == [
        'INTEGER',
        'INTEGER',
    ]

  def test_union_default_with_any_member_falling_back_to_pydantic_is_kept(
      self,
  ):
    """A default only an Any union member accepts is emitted as JSON."""
    assert _fallback_default(Any | int, (1, 2)) == [1, 2]

  def test_nested_int_enum_falling_back_to_pydantic(self):
    """An IntEnum nested in a fallback parameter declares string values."""

    class Level(IntEnum):
      LOW = 1
      HIGH = 2

    def set_levels(levels: list[Level], pair: tuple[str, int] = None):
      return levels

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=set_levels
    )

    items_schema = function_decl.parameters.properties['levels'].items
    assert items_schema.type == 'STRING'
    assert items_schema.enum == ['1', '2']

  def test_basemodel_list(self):
    class ChildInput(BaseModel):
      input_str: str

    class CustomInput(BaseModel):
      child: ChildInput

    def simple_function(input_str: list[CustomInput]) -> str:
      return {'result': input_str}

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=simple_function
    )

    assert function_decl.name == 'simple_function'
    assert function_decl.parameters.type == 'OBJECT'
    assert function_decl.parameters.properties['input_str'].type == 'ARRAY'
    assert (
        function_decl.parameters.properties['input_str'].items.type == 'OBJECT'
    )
    assert (
        function_decl.parameters.properties['input_str']
        .items.properties['child']
        .type
        == 'OBJECT'
    )
    assert (
        function_decl.parameters.properties['input_str']
        .items.properties['child']
        .properties['input_str']
        .type
        == 'STRING'
    )

  # TODO: comment out this test for now as crewai requires python 3.10 as minimum
  # def test_crewai_tool():
  #   docs_tool = CrewaiTool(
  #       name='directory_read_tool',
  #       description='use this to find files for you.',
  #       tool=FileReadTool(),
  #   )
  #   function_decl = docs_tool.get_declaration()
  #   assert function_decl.name == 'directory_read_tool'
  #   assert function_decl.parameters.type == 'OBJECT'
  #   assert function_decl.parameters.properties['file_path'].type == 'STRING'

  def test_function_no_return_annotation_gemini_api(self):
    """Test function with no return annotation using GEMINI_API variant."""

    def function_no_return(param: str):
      """A function with no return annotation."""
      return None

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=function_no_return, variant=GoogleLLMVariant.GEMINI_API
    )

    assert function_decl.name == 'function_no_return'
    assert function_decl.parameters.type == 'OBJECT'
    assert function_decl.parameters.properties['param'].type == 'STRING'
    # GEMINI_API should not have response schema
    assert function_decl.response is None

  def test_function_no_return_annotation_vertex_ai(self):
    """Test function with no return annotation using VERTEX_AI variant."""

    def function_no_return(param: str):
      """A function with no return annotation."""
      return None

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=function_no_return, variant=GoogleLLMVariant.VERTEX_AI
    )

    assert function_decl.name == 'function_no_return'
    assert function_decl.parameters.type == 'OBJECT'
    assert function_decl.parameters.properties['param'].type == 'STRING'
    # VERTEX_AI should have response schema for functions with no return annotation
    # Changed: Now uses Any type instead of NULL for no return annotation
    assert function_decl.response is not None
    assert (
        function_decl.response.type is None
    )  # Any type maps to None in schema

  def test_function_explicit_none_return_vertex_ai(self):
    """Test function with explicit None return annotation using VERTEX_AI variant."""

    def function_none_return(param: str) -> None:
      """A function that explicitly returns None."""
      pass

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=function_none_return, variant=GoogleLLMVariant.VERTEX_AI
    )

    assert function_decl.name == 'function_none_return'
    assert function_decl.parameters.type == 'OBJECT'
    assert function_decl.parameters.properties['param'].type == 'STRING'
    # VERTEX_AI should have response schema for explicit None return
    assert function_decl.response is not None
    assert function_decl.response.type == types.Type.NULL

  def test_function_explicit_none_return_gemini_api(self):
    """Test function with explicit None return annotation using GEMINI_API variant."""

    def function_none_return(param: str) -> None:
      """A function that explicitly returns None."""
      pass

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=function_none_return, variant=GoogleLLMVariant.GEMINI_API
    )

    assert function_decl.name == 'function_none_return'
    assert function_decl.parameters.type == 'OBJECT'
    assert function_decl.parameters.properties['param'].type == 'STRING'
    # GEMINI_API should not have response schema
    assert function_decl.response is None

  def test_function_regular_return_type_vertex_ai(self):
    """Test function with regular return type using VERTEX_AI variant."""

    def function_string_return(param: str) -> str:
      """A function that returns a string."""
      return param

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=function_string_return, variant=GoogleLLMVariant.VERTEX_AI
    )

    assert function_decl.name == 'function_string_return'
    assert function_decl.parameters.type == 'OBJECT'
    assert function_decl.parameters.properties['param'].type == 'STRING'
    # VERTEX_AI should have response schema for string return
    assert function_decl.response is not None
    assert function_decl.response.type == types.Type.STRING

  def test_int_enum_return_type_falling_back_to_pydantic_vertex_ai(self):
    """A return type with an IntEnum and a tuple declares string enum values."""

    class Result(BaseModel):
      level: _Level
      pair: tuple[str, int]

    def get_result(param: str) -> Result:
      return Result(level=_Level.LOW, pair=(param, 1))

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=get_result, variant=GoogleLLMVariant.VERTEX_AI
    )

    level_schema = function_decl.response.properties['level']
    assert level_schema.type == 'STRING'
    assert level_schema.enum == ['1', '2']

  def test_function_with_no_response_annotations(self):
    """Test a function that has no response annotations."""

    def transfer_to_agent(agent_name: str, tool_context: ToolContext):
      """Transfer the question to another agent."""
      tool_context.actions.transfer_to_agent = agent_name

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=transfer_to_agent,
        ignore_params=['tool_context'],
        variant=GoogleLLMVariant.VERTEX_AI,
    )

    assert function_decl.name == 'transfer_to_agent'
    assert function_decl.parameters.type == 'OBJECT'
    assert function_decl.parameters.properties['agent_name'].type == 'STRING'
    assert 'tool_context' not in function_decl.parameters.properties
    # This function has no return annotation, so it gets Any type instead of NULL
    # Changed: Now uses Any type instead of NULL for no return annotation
    assert function_decl.response is not None
    assert (
        function_decl.response.type is None
    )  # Any type maps to None in schema

  def test_transfer_to_agent_tool_with_enum_constraint(self):
    """Test TransferToAgentTool adds enum constraint to agent_name."""
    from google.adk.tools.transfer_to_agent_tool import TransferToAgentTool

    agent_names = ['agent_a', 'agent_b', 'agent_c']
    tool = TransferToAgentTool(agent_names=agent_names)

    function_decl = tool._get_declaration()

    assert function_decl.name == 'transfer_to_agent'
    assert function_decl.parameters.type == 'OBJECT'
    assert function_decl.parameters.properties['agent_name'].type == 'STRING'
    assert function_decl.parameters.properties['agent_name'].enum == agent_names
    assert 'tool_context' not in function_decl.parameters.properties

  def test_callable_object_is_declared_under_its_class_name(self):
    """A callable object has no __name__ and falls back to its class name."""

    class Calc:
      """Adds two numbers."""

      def __call__(self, a: int, b: int) -> int:
        return a + b

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=Calc()
    )

    assert function_decl.name == 'Calc'
    assert function_decl.parameters.properties['a'].type == 'INTEGER'

  def test_callable_object_reaches_the_response_schema_branch(self):
    """Only non-GEMINI_API variants build a response schema, which also names
    the callable."""

    class Calc:
      """Adds two numbers."""

      def __call__(self, a: int, b: int):
        return a + b

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=Calc(), variant=GoogleLLMVariant.VERTEX_AI
    )

    assert function_decl.name == 'Calc'
    assert function_decl.response is not None

  def test_annotated_field_metadata_preserved(self):
    """Test Annotated[T, Field(...)] metadata reaches the schema."""

    def legacy_annotated_function(
        count: Annotated[int, Field(description='How many widgets', ge=1)],
    ) -> str:
      return str(count)

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=legacy_annotated_function
    )

    count_schema = function_decl.parameters.properties['count']
    assert count_schema.description == 'How many widgets'
    assert count_schema.minimum == 1


class TestBuildFunctionDeclarationWithJsonSchema:
  """Tests for build_function_declaration when JSON_SCHEMA_FOR_FUNC_DECL is enabled."""

  @pytest.fixture(autouse=True)
  def enable_feature_flag(self):
    """Enable the JSON_SCHEMA_FOR_FUNC_DECL feature flag for all tests."""
    with temporary_feature_override(
        FeatureName.JSON_SCHEMA_FOR_FUNC_DECL, True
    ):
      yield

  def test_basic_string_parameter(self):
    """Test basic string parameter with feature flag enabled."""

    def greet(name: str) -> str:
      """Greet someone."""
      return f'Hello, {name}!'

    decl = _automatic_function_calling_util.build_function_declaration(greet)

    assert decl.name == 'greet'
    assert decl.description == 'Greet someone.'
    assert decl.parameters_json_schema == {
        'properties': {'name': {'title': 'Name', 'type': 'string'}},
        'required': ['name'],
        'title': 'greetParams',
        'type': 'object',
    }

  def test_multiple_parameter_types(self):
    """Test multiple parameter types with feature flag enabled."""

    def create_user(name: str, age: int, active: bool) -> str:
      """Create a new user."""
      return f'Created {name}'

    decl = _automatic_function_calling_util.build_function_declaration(
        create_user
    )

    schema = decl.parameters_json_schema
    assert schema['properties'] == {
        'name': {'title': 'Name', 'type': 'string'},
        'age': {'title': 'Age', 'type': 'integer'},
        'active': {'title': 'Active', 'type': 'boolean'},
    }
    assert set(schema['required']) == {'name', 'age', 'active'}

  def test_list_parameter(self):
    """Test list parameter with feature flag enabled."""

    def sum_numbers(numbers: list[int]) -> int:
      """Sum a list of numbers."""
      return sum(numbers)

    decl = _automatic_function_calling_util.build_function_declaration(
        sum_numbers
    )

    schema = decl.parameters_json_schema
    assert schema['properties']['numbers'] == {
        'items': {'type': 'integer'},
        'title': 'Numbers',
        'type': 'array',
    }

  def test_dict_parameter(self):
    """Test dict parameter with feature flag enabled."""

    def process_data(data: dict[str, str]) -> str:
      """Process a dictionary."""
      return str(data)

    decl = _automatic_function_calling_util.build_function_declaration(
        process_data
    )

    schema = decl.parameters_json_schema
    assert schema['properties']['data'] == {
        'additionalProperties': {'type': 'string'},
        'title': 'Data',
        'type': 'object',
    }

  def test_dict_parameter_with_any(self):
    """Test dict[str, Any] parameter with feature flag enabled."""

    def process_data(data: dict[str, Any]) -> str:
      """Process a dictionary."""
      return str(data)

    decl = _automatic_function_calling_util.build_function_declaration(
        process_data
    )

    schema = decl.parameters_json_schema
    assert schema['properties']['data'] == {
        'additionalProperties': True,
        'title': 'Data',
        'type': 'object',
    }

  def test_untyped_dict_parameter(self):
    """Test untyped dict parameter with feature flag enabled."""

    def process_data(data: dict) -> str:
      """Process a dictionary."""
      return str(data)

    decl = _automatic_function_calling_util.build_function_declaration(
        process_data
    )

    schema = decl.parameters_json_schema
    assert schema['properties']['data'] == {
        'additionalProperties': True,
        'title': 'Data',
        'type': 'object',
    }

  def test_optional_parameter(self):
    """Test optional parameter with feature flag enabled."""

    def search(query: str, limit: int | None = None) -> str:
      """Search for something."""
      return query

    decl = _automatic_function_calling_util.build_function_declaration(search)

    schema = decl.parameters_json_schema
    assert schema['required'] == ['query']
    assert 'query' in schema['properties']
    assert 'limit' in schema['properties']

  def test_enum_parameter(self):
    """Test enum parameter with feature flag enabled."""

    class Color(Enum):
      RED = 'red'
      GREEN = 'green'
      BLUE = 'blue'

    def set_color(color: Color) -> str:
      """Set the color."""
      return color.value

    decl = _automatic_function_calling_util.build_function_declaration(
        set_color
    )

    schema = decl.parameters_json_schema
    assert schema['properties']['color'] == {
        '$ref': '#/$defs/Color',
    }
    assert schema['$defs']['Color'] == {
        'enum': ['red', 'green', 'blue'],
        'title': 'Color',
        'type': 'string',
    }

  def test_tool_context_ignored(self):
    """Test that tool_context is ignored."""

    def my_tool(query: str, tool_context: ToolContext) -> str:
      """A tool that uses context."""
      return query

    decl = _automatic_function_calling_util.build_function_declaration(
        my_tool, ignore_params=['tool_context']
    )

    schema = decl.parameters_json_schema
    assert set(schema['properties'].keys()) == {'query'}
    assert 'tool_context' not in schema['properties']

  def test_gemini_api_no_response_schema(self):
    """Test that GEMINI_API variant does not include response schema."""

    def get_data() -> dict[str, int]:
      """Get some data."""
      return {'count': 42}

    decl = _automatic_function_calling_util.build_function_declaration(
        get_data, variant=GoogleLLMVariant.GEMINI_API
    )

    # GEMINI_API should not have response_json_schema: the API rejects it.
    assert decl.response_json_schema is None

  @pytest.mark.parametrize(
      'variant, expect_response_schema',
      [
          (GoogleLLMVariant.GEMINI_API, False),
          (GoogleLLMVariant.VERTEX_AI, True),
      ],
  )
  def test_response_schema_by_variant(self, variant, expect_response_schema):
    """Test response schema generation based on the LLM variant."""

    def get_data() -> dict[str, int]:
      """Get some data."""
      return {'count': 42}

    decl = _automatic_function_calling_util.build_function_declaration(
        get_data, variant=variant
    )

    assert (decl.response_json_schema is not None) == expect_response_schema

  def test_pydantic_model_parameter(self):
    """Test Pydantic model parameter with feature flag enabled."""

    class Address(BaseModel):
      street: str
      city: str

    def save_address(address: Address) -> str:
      """Save an address."""
      return f'Saved address in {address.city}'

    decl = _automatic_function_calling_util.build_function_declaration(
        save_address
    )

    assert decl.parameters_json_schema is not None
    assert 'address' in decl.parameters_json_schema['properties']

  def test_no_parameters(self):
    """Test function with no parameters."""

    def get_time() -> str:
      """Get current time."""
      return '12:00'

    decl = _automatic_function_calling_util.build_function_declaration(get_time)

    assert decl.name == 'get_time'
    assert decl.parameters_json_schema is None

  def test_docstring_preserved(self):
    """Test that docstring is preserved as description."""

    def well_documented(x: int) -> int:
      """This is a well-documented function.

      It does something useful.
      """
      return x

    decl = _automatic_function_calling_util.build_function_declaration(
        well_documented
    )

    assert 'well-documented function' in decl.description
    assert 'something useful' in decl.description

  def test_default_values(self):
    """Test parameters with default values."""

    def greet(name: str = 'World') -> str:
      """Greet someone."""
      return f'Hello, {name}!'

    decl = _automatic_function_calling_util.build_function_declaration(greet)

    schema = decl.parameters_json_schema
    assert schema['properties']['name']['default'] == 'World'
    assert 'name' not in schema.get('required', [])

  def test_annotated_field_metadata_preserved(self):
    """Test Annotated[T, Field(...)] metadata reaches the schema."""

    def json_schema_annotated_function(
        count: Annotated[int, Field(description='How many widgets', ge=1)],
    ) -> str:
      return str(count)

    function_decl = _automatic_function_calling_util.build_function_declaration(
        func=json_schema_annotated_function
    )

    count_schema = function_decl.parameters_json_schema['properties']['count']
    assert count_schema['description'] == 'How many widgets'
    assert count_schema['minimum'] == 1


class TestBuildFunctionDeclarationFromSchemaDict:
  """Tests for the declaration builders that take a JSON schema dict.

  These are the entry points used by tool wrappers that already own a schema
  for their arguments instead of a Python signature to introspect.
  """

  def test_util_maps_schema_type_names_to_gemini_types(self):
    def tool_func(city: str) -> str:
      return city

    schema = {
        'properties': {
            'city': {'type': 'str'},
            'scores': {'type': 'tuple', 'items': {'type': 'float'}},
            'meta': {'type': 'Dict'},
            'anything': {'type': 'Any'},
        }
    }

    decl = _automatic_function_calling_util.build_function_declaration_util(
        False, 'lookup', 'Look a city up.', tool_func, schema
    )

    assert decl.name == 'lookup'
    assert decl.description == 'Look a city up.'
    assert decl.parameters.type == 'OBJECT'
    properties = decl.parameters.properties
    assert properties['city'].type == 'STRING'
    # Array element types are mapped too, not just the container.
    assert properties['scores'].type == 'ARRAY'
    assert properties['scores'].items.type == 'NUMBER'
    assert properties['meta'].type == 'OBJECT'
    assert properties['anything'].type == 'TYPE_UNSPECIFIED'

  def test_util_maps_unrecognized_type_name_to_type_unspecified(self):
    def tool_func(value: str) -> str:
      return value

    decl = _automatic_function_calling_util.build_function_declaration_util(
        False,
        'lookup',
        'Look something up.',
        tool_func,
        {'properties': {'value': {'type': 'complex128'}}},
    )

    assert decl.parameters.properties['value'].type == 'TYPE_UNSPECIFIED'

  def test_util_omits_parameters_when_schema_has_no_properties(self):
    def tool_func() -> str:
      return 'pong'

    decl = _automatic_function_calling_util.build_function_declaration_util(
        False, 'ping', 'Ping the service.', tool_func, {'properties': {}}
    )

    # A parameterless tool must not advertise an empty OBJECT schema.
    assert decl.parameters is None
    assert decl.name == 'ping'
    assert decl.description == 'Ping the service.'

  def test_util_sets_response_schema_from_return_annotation_for_vertexai(self):
    def tool_func(count: int) -> str:
      return str(count)

    decl = _automatic_function_calling_util.build_function_declaration_util(
        True,
        'stringify',
        'Stringify a count.',
        tool_func,
        {'properties': {'count': {'type': 'integer'}}},
    )

    assert decl.response.type == 'STRING'

  def test_util_omits_response_schema_when_not_vertexai(self):
    def tool_func(count: int) -> str:
      return str(count)

    decl = _automatic_function_calling_util.build_function_declaration_util(
        False,
        'stringify',
        'Stringify a count.',
        tool_func,
        {'properties': {'count': {'type': 'integer'}}},
    )

    # The Gemini API surface does not accept a response schema.
    assert decl.response is None

  def test_for_langchain_normalizes_properties_for_the_gemini_api(self):
    def tool_func(name: str) -> str:
      return name

    # Langchain hands over the `properties` block of its argument model's JSON
    # schema, which still carries pydantic's titles, defaults and unions.
    args = {
        'name': {'title': 'Name', 'type': 'string'},
        'nickname': {
            'anyOf': [{'type': 'string'}, {'type': 'null'}],
            'default': None,
            'title': 'Nickname',
        },
        'count': {'default': 3, 'title': 'Count', 'type': 'integer'},
    }

    decl = _automatic_function_calling_util.build_function_declaration_for_langchain(
        False, 'greet', 'Greet someone.', tool_func, args
    )

    properties = decl.parameters.properties
    assert set(properties) == {'name', 'nickname', 'count'}
    assert properties['name'].type == 'STRING'
    assert properties['count'].type == 'INTEGER'
    # An optional parameter collapses to its single non-null member type.
    assert properties['nickname'].type == 'STRING'
    # Only the parameter without a default is required of the model.
    assert decl.parameters.required == ['name']
    # None of the keywords the Gemini API surface rejects may survive.
    for property_schema in properties.values():
      assert property_schema.any_of is None
      assert property_schema.title is None
      assert property_schema.default is None
      assert property_schema.nullable is None

  def test_for_crewai_reads_properties_out_of_a_full_model_schema(self):
    class GreetArgs(BaseModel):
      name: str
      nickname: str | None = None
      count: int = 3

    def tool_func(name: str) -> str:
      return name

    # CrewAI hands over the whole `model_json_schema()`, not just its
    # `properties` block, so the schema's own top-level keys must not be
    # mistaken for parameters.
    decl = _automatic_function_calling_util.build_function_declaration_for_params_for_crewai(
        False,
        'greet',
        'Greet someone.',
        tool_func,
        GreetArgs.model_json_schema(),
    )

    properties = decl.parameters.properties
    assert set(properties) == {'name', 'nickname', 'count'}
    assert properties['name'].type == 'STRING'
    assert properties['nickname'].type == 'STRING'
    assert properties['count'].type == 'INTEGER'

  def test_for_crewai_marks_parameters_without_a_default_as_required(self):
    class GreetArgs(BaseModel):
      name: str
      count: int = 3

    def tool_func(name: str) -> str:
      return name

    decl = _automatic_function_calling_util.build_function_declaration_for_params_for_crewai(
        False,
        'greet',
        'Greet someone.',
        tool_func,
        GreetArgs.model_json_schema(),
    )

    assert decl.parameters.required == ['name']

  def test_for_langchain_collapses_a_union_to_its_first_non_null_member(self):
    class TagArgs(BaseModel):
      tags: list[str] | int

    def tool_func(tags) -> str:
      return str(tags)

    util = _automatic_function_calling_util
    decl = util.build_function_declaration_for_langchain(
        False,
        'tag',
        'Tag something.',
        tool_func,
        TagArgs.model_json_schema()['properties'],
    )

    schema = decl.parameters.properties['tags']
    assert schema.type == 'ARRAY'
    assert schema.items is not None
    assert schema.items.type == 'STRING'
    assert schema.any_of is None

  def test_for_crewai_collapses_a_union_to_its_first_non_null_member(self):
    class TagArgs(BaseModel):
      count: int | str

    def tool_func(count) -> str:
      return str(count)

    util = _automatic_function_calling_util
    decl = util.build_function_declaration_for_params_for_crewai(
        False,
        'tag',
        'Tag something.',
        tool_func,
        TagArgs.model_json_schema(),
    )

    schema = decl.parameters.properties['count']
    assert schema.type == 'INTEGER'
    assert schema.any_of is None


def _build_adapter_declaration(
    adapter: str, schema: dict[str, Any]
) -> types.FunctionDeclaration:
  def tool_func(**kwargs):
    return kwargs

  util = _automatic_function_calling_util
  if adapter == 'langchain':
    return util.build_function_declaration_for_langchain(
        False, 'tool', 'Run a tool.', tool_func, schema['properties']
    )
  return util.build_function_declaration_for_params_for_crewai(
      False, 'tool', 'Run a tool.', tool_func, schema
  )


@pytest.mark.parametrize('adapter', ['langchain', 'crewai'])
@pytest.mark.parametrize('name', ['prefixItems', 'unevaluatedItems'])
@pytest.mark.parametrize('include_other', [False, True])
def test_adapter_preserves_parameter_named_like_tuple_keyword(
    adapter: str, name: str, include_other: bool
):
  fields = {'other': (str, ...)} if include_other else {}
  fields[name] = (str, ...)
  schema = create_model('Args', **fields).model_json_schema()

  parameters = _build_adapter_declaration(adapter, schema).parameters

  assert parameters is not None
  assert set(parameters.properties) == set(fields)
  assert set(parameters.required) == set(fields)
  assert parameters.properties[name].type == 'STRING'


def test_normalize_tuple_schema_preserves_nested_property_names():
  schema = {
      'type': 'object',
      'properties': {
          'outer': {
              'type': 'object',
              'properties': {
                  'prefixItems': {
                      'type': 'array',
                      'prefixItems': [{'type': 'string'}],
                      'unevaluatedItems': False,
                  },
                  'unevaluatedItems': {'type': 'integer'},
              },
          },
      },
  }

  normalized = (
      _function_parameter_parse_util._normalize_tuple_schema_for_genai_schema(
          schema
      )
  )

  assert normalized['properties']['outer']['properties'] == {
      'prefixItems': {'type': 'array', 'items': {'type': 'string'}},
      'unevaluatedItems': {'type': 'integer'},
  }


@pytest.mark.parametrize('adapter', ['langchain', 'crewai'])
@pytest.mark.parametrize(
    ('annotation', 'nested', 'item_types'),
    [
        (tuple[float, float], False, ['NUMBER']),
        (tuple[str, int], False, ['STRING', 'INTEGER']),
        (tuple[float, float] | None, False, ['NUMBER']),
        (list[tuple[float, float]], True, ['NUMBER']),
        (tuple[()], False, []),
        (list[tuple[()]], True, []),
    ],
    ids=[
        'fixed',
        'heterogeneous',
        'nullable',
        'nested',
        'empty',
        'nested-empty',
    ],
)
def test_adapter_declares_tuple_parameters(
    adapter: str,
    annotation: Any,
    nested: bool,
    item_types: list[str],
):
  """Adapters declare tuple arguments using supported array schemas."""
  args_schema = create_model('TupleArgs', coordinates=(annotation, ...))
  declaration = _build_adapter_declaration(
      adapter, args_schema.model_json_schema()
  )

  parameter = declaration.parameters.properties['coordinates']
  assert parameter.type == 'ARRAY'
  tuple_schema = parameter.items if nested else parameter
  assert tuple_schema.type == 'ARRAY'
  expected_length = 2 if item_types else 0
  assert tuple_schema.min_items == expected_length
  assert tuple_schema.max_items == expected_length
  if not item_types:
    assert tuple_schema.items is None
    return
  if len(item_types) == 1:
    assert tuple_schema.items.type == item_types[0]
  else:
    assert [item.type for item in tuple_schema.items.any_of] == item_types
