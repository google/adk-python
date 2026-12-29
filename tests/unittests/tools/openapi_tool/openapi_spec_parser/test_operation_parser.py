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

from fastapi.openapi.models import MediaType
from fastapi.openapi.models import Operation
from fastapi.openapi.models import Parameter
from fastapi.openapi.models import Reference
from fastapi.openapi.models import RequestBody
from fastapi.openapi.models import Response
from fastapi.openapi.models import Schema
from google.adk.tools.openapi_tool.common.common import ApiParameter
from google.adk.tools.openapi_tool.openapi_spec_parser.operation_parser import OperationParser
import pytest


@pytest.fixture
def sample_operation() -> Operation:
  """Fixture to provide a sample OpenAPI Operation object."""
  return Operation(
      operationId='test_operation',
      summary='Test Summary',
      description='Test Description',
      parameters=[
          Parameter(**{
              'name': 'param1',
              'in': 'query',
              'schema': Schema(type='string'),
              'description': 'Parameter 1',
          }),
          Parameter(**{
              'name': 'param2',
              'in': 'header',
              'schema': Schema(type='string'),
              'description': 'Parameter 2',
          }),
      ],
      requestBody=RequestBody(
          content={
              'application/json': MediaType(
                  schema=Schema(
                      type='object',
                      properties={
                          'prop1': Schema(
                              type='string', description='Property 1'
                          ),
                          'prop2': Schema(
                              type='integer', description='Property 2'
                          ),
                      },
                  )
              )
          },
          description='Request body description',
      ),
      responses={
          '200': Response(
              description='Success',
              content={
                  'application/json': MediaType(schema=Schema(type='string'))
              },
          ),
          '400': Response(description='Client Error'),
      },
      security=[{'oauth2': ['resource: read', 'resource: write']}],
  )


def test_operation_parser_initialization(sample_operation):
  """Test initialization of OperationParser."""
  parser = OperationParser(sample_operation)
  assert parser._operation == sample_operation
  assert len(parser._params) == 4  # 2 params + 2 request body props
  assert parser._return_value is not None


def test_process_operation_parameters(sample_operation):
  """Test _process_operation_parameters method."""
  parser = OperationParser(sample_operation, should_parse=False)
  parser._process_operation_parameters()
  assert len(parser._params) == 2
  assert parser._params[0].original_name == 'param1'
  assert parser._params[0].param_location == 'query'
  assert parser._params[1].original_name == 'param2'
  assert parser._params[1].param_location == 'header'


def test_process_operation_parameters_keeps_style_and_explode():
  operation = Operation(
      operationId='listTickets',
      parameters=[
          Parameter(**{
              'name': 'filter',
              'in': 'query',
              'style': 'deepObject',
              'explode': True,
              'schema': Schema(type='object'),
          }),
          Parameter(**{
              'name': 'q',
              'in': 'query',
              'schema': Schema(type='string'),
          }),
      ],
  )
  parser = OperationParser(operation)
  params = parser.get_parameters()
  assert (params[0].style, params[0].explode) == (
      'deepObject',
      True,
  )
  assert (params[1].style, params[1].explode) == (None, None)


def test_process_request_body(sample_operation):
  """Test _process_request_body method."""
  parser = OperationParser(sample_operation, should_parse=False)
  parser._process_request_body()
  assert len(parser._params) == 2  # 2 properties in request body
  assert parser._params[0].original_name == 'prop1'
  assert parser._params[0].param_location == 'body'
  assert parser._params[1].original_name == 'prop2'
  assert parser._params[1].param_location == 'body'


def test_required_request_body_properties_are_required_parameters():
  """Required body properties appear in the generated parameter schema."""
  operation = Operation(
      operationId='createSpace',
      requestBody=RequestBody(
          content={
              'application/json': MediaType(
                  schema=Schema(
                      type='object',
                      required=['spaceName'],
                      properties={
                          'spaceName': Schema(type='string'),
                          'description': Schema(type='string'),
                      },
                  )
              )
          }
      ),
  )

  parser = OperationParser(operation)

  assert parser.get_json_schema()['required'] == ['space_name']


def test_request_body_skips_read_only_properties_and_keeps_writable_ones():
  """readOnly body properties are omitted while writable ones and responses stay intact."""
  shared_schema = Schema(
      type='object',
      required=[
          'recordId',
          'summary',
          'editableNote',
          'secretToken',
      ],
      properties={
          'recordId': Schema(type='string', readOnly=True),
          'createdAt': Schema(type='string', readOnly=True),
          'summary': Schema(type='string'),
          'editableNote': Schema(type='string', readOnly=False),
          'secretToken': Schema(type='string', writeOnly=True),
          'optionalTag': Schema(type='string'),
      },
  )
  operation = Operation(
      operationId='createRecord',
      requestBody=RequestBody(
          content={'application/json': MediaType(schema=shared_schema)}
      ),
      responses={
          '201': Response(
              description='Created',
              content={'application/json': MediaType(schema=shared_schema)},
          )
      },
  )

  parser = OperationParser(operation)

  assert [p.original_name for p in parser.get_parameters()] == [
      'summary',
      'editableNote',
      'secretToken',
      'optionalTag',
  ]
  json_schema = parser.get_json_schema()
  assert set(json_schema['properties']) == {
      'summary',
      'editable_note',
      'secret_token',
      'optional_tag',
  }
  assert json_schema['required'] == [
      'summary',
      'editable_note',
      'secret_token',
  ]
  return_schema = parser.get_return_value().param_schema
  assert isinstance(return_schema, Schema)
  assert return_schema.properties is not None
  assert 'recordId' in return_schema.properties
  assert 'createdAt' in return_schema.properties
  assert return_schema.required == [
      'recordId',
      'summary',
      'editableNote',
      'secretToken',
  ]


def test_request_body_with_only_read_only_properties_yields_no_params():
  """An object request body containing only readOnly fields exposes no params."""
  operation = Operation(
      operationId='createEmpty',
      requestBody=RequestBody(
          content={
              'application/json': MediaType(
                  schema=Schema(
                      type='object',
                      required=['recordId'],
                      properties={
                          'recordId': Schema(type='string', readOnly=True),
                      },
                  )
              )
          }
      ),
  )

  parser = OperationParser(operation)

  assert parser.get_parameters() == []
  assert parser.get_json_schema()['properties'] == {}
  assert parser.get_json_schema()['required'] == []


def test_request_body_all_of_strips_read_only_properties_and_required():
  """allOf request bodies omit readOnly properties and required entries."""
  base_schema = Schema(
      type='object',
      required=['recordId', 'tenantId'],
      properties={
          'recordId': Schema(type='string', readOnly=True),
          'createdAt': Schema(type='string', readOnly=True),
          'tenantId': Schema(type='string'),
      },
  )
  extension_schema = Schema(
      type='object',
      required=['recordId', 'summary', 'editableNote', 'secretToken'],
      properties={
          'summary': Schema(type='string'),
          'editableNote': Schema(type='string', readOnly=False),
          'secretToken': Schema(type='string', writeOnly=True),
          'parent': Schema(
              type='object',
              required=['recordId'],
              properties={
                  'recordId': Schema(type='string'),
              },
          ),
      },
  )
  shared_all_of = Schema(allOf=[base_schema, extension_schema])
  operation = Operation(
      operationId='createAllOfRecord',
      requestBody=RequestBody(
          content={'application/json': MediaType(schema=shared_all_of)}
      ),
      responses={
          '201': Response(
              description='Created',
              content={'application/json': MediaType(schema=shared_all_of)},
          )
      },
  )

  parser = OperationParser(operation)

  params = parser.get_parameters()
  assert [(p.original_name, p.py_name) for p in params] == [('body', 'body')]

  json_schema = parser.get_json_schema()
  all_of = json_schema['properties']['body']['allOf']
  assert set(all_of[0]['properties']) == {'tenantId'}
  assert all_of[0]['required'] == ['tenantId']
  assert set(all_of[1]['properties']) == {
      'summary',
      'editableNote',
      'secretToken',
      'parent',
  }
  assert all_of[1]['required'] == ['summary', 'editableNote', 'secretToken']
  # Nested child property with the same name stays writable.
  assert 'recordId' in all_of[1]['properties']['parent']['properties']
  assert all_of[1]['properties']['parent']['required'] == ['recordId']

  # Shared response schema is not mutated.
  return_schema = parser.get_return_value().param_schema
  assert isinstance(return_schema, Schema)
  assert return_schema.allOf is not None
  return_base = return_schema.allOf[0]
  assert isinstance(return_base, Schema)
  assert return_base.properties is not None
  assert 'recordId' in return_base.properties
  assert 'createdAt' in return_base.properties
  assert return_base.required == ['recordId', 'tenantId']
  return_ext = return_schema.allOf[1]
  assert isinstance(return_ext, Schema)
  assert return_ext.required == [
      'recordId',
      'summary',
      'editableNote',
      'secretToken',
  ]


def test_request_body_all_of_base_with_only_read_only_clears_properties():
  """An allOf base schema with only readOnly fields drops properties/required."""
  operation = Operation(
      operationId='createFromReadOnlyBase',
      requestBody=RequestBody(
          content={
              'application/json': MediaType(
                  schema=Schema(
                      allOf=[
                          Schema(
                              type='object',
                              required=['recordId'],
                              properties={
                                  'recordId': Schema(
                                      type='string', readOnly=True
                                  ),
                              },
                          ),
                          Schema(
                              type='object',
                              required=['summary'],
                              properties={
                                  'summary': Schema(type='string'),
                              },
                          ),
                      ]
                  )
              )
          }
      ),
  )

  parser = OperationParser(operation)

  all_of = parser.get_json_schema()['properties']['body']['allOf']
  assert 'properties' not in all_of[0]
  assert 'required' not in all_of[0]
  assert set(all_of[1]['properties']) == {'summary'}
  assert all_of[1]['required'] == ['summary']


def test_request_body_array_strips_read_only_item_properties_and_required():
  """Array request bodies strip readOnly properties from item schemas."""
  item_schema = Schema(
      type='object',
      required=['recordId', 'summary', 'editableNote', 'secretToken'],
      properties={
          'recordId': Schema(type='string', readOnly=True),
          'createdAt': Schema(type='string', readOnly=True),
          'summary': Schema(type='string'),
          'editableNote': Schema(type='string', readOnly=False),
          'secretToken': Schema(type='string', writeOnly=True),
      },
  )
  shared_array_schema = Schema(type='array', items=item_schema)
  operation = Operation(
      operationId='batchCreateRecords',
      requestBody=RequestBody(
          content={'application/json': MediaType(schema=shared_array_schema)}
      ),
      responses={
          '201': Response(
              description='Created',
              content={
                  'application/json': MediaType(schema=shared_array_schema)
              },
          )
      },
  )

  parser = OperationParser(operation)

  params = parser.get_parameters()
  assert [(p.original_name, p.py_name) for p in params] == [('array', 'array')]

  items_schema = parser.get_json_schema()['properties']['array']['items']
  assert set(items_schema['properties']) == {
      'summary',
      'editableNote',
      'secretToken',
  }
  assert items_schema['required'] == [
      'summary',
      'editableNote',
      'secretToken',
  ]

  # Shared response schema is not mutated.
  return_schema = parser.get_return_value().param_schema
  assert isinstance(return_schema, Schema)
  assert isinstance(return_schema.items, Schema)
  assert return_schema.items.properties is not None
  assert 'recordId' in return_schema.items.properties
  assert 'createdAt' in return_schema.items.properties
  assert return_schema.items.required == [
      'recordId',
      'summary',
      'editableNote',
      'secretToken',
  ]


def test_request_body_nested_object_and_all_of_ref_strip_read_only():
  """Nested object fields and allOf-wrapped readOnly fields are stripped."""
  operation = Operation(
      operationId='createNested',
      requestBody=RequestBody(
          content={
              'application/json': MediaType(
                  schema=Schema(
                      type='object',
                      required=['wrappedId', 'metadata'],
                      properties={
                          'wrappedId': Schema(
                              allOf=[Schema(type='string', readOnly=True)],
                              description='Server-assigned identifier',
                          ),
                          'metadata': Schema(
                              type='object',
                              required=['etag', 'label'],
                              properties={
                                  'etag': Schema(type='string', readOnly=True),
                                  'label': Schema(type='string'),
                              },
                          ),
                      },
                  )
              )
          }
      ),
  )

  parser = OperationParser(operation)

  json_schema = parser.get_json_schema()
  assert set(json_schema['properties']) == {'metadata'}
  assert json_schema['required'] == ['metadata']
  metadata_schema = json_schema['properties']['metadata']
  assert set(metadata_schema['properties']) == {'label'}
  assert metadata_schema['required'] == ['label']


def test_process_request_body_array():
  """Test _process_request_body method with array schema."""
  operation = Operation(
      requestBody=RequestBody(
          content={
              'application/json': MediaType(
                  schema=Schema(
                      type='array',
                      items=Schema(
                          type='object',
                          properties={
                              'item_prop1': Schema(
                                  type='string', description='Item Property 1'
                              ),
                              'item_prop2': Schema(
                                  type='integer', description='Item Property 2'
                              ),
                          },
                      ),
                  )
              )
          }
      )
  )

  parser = OperationParser(operation, should_parse=False)
  parser._process_request_body()
  assert len(parser._params) == 1
  assert parser._params[0].original_name == 'array'
  assert parser._params[0].param_location == 'body'
  # Check that schema is correctly propagated and is a dictionary
  assert parser._params[0].param_schema.type == 'array'
  assert parser._params[0].param_schema.items.type == 'object'
  assert 'item_prop1' in parser._params[0].param_schema.items.properties
  assert 'item_prop2' in parser._params[0].param_schema.items.properties
  assert (
      parser._params[0].param_schema.items.properties['item_prop1'].description
      == 'Item Property 1'
  )
  assert (
      parser._params[0].param_schema.items.properties['item_prop2'].description
      == 'Item Property 2'
  )


def test_process_request_body_no_name():
  """Test _process_request_body with a schema that has no properties (unnamed)"""
  operation = Operation(
      requestBody=RequestBody(
          content={'application/json': MediaType(schema=Schema(type='string'))}
      )
  )
  parser = OperationParser(operation, should_parse=False)
  parser._process_request_body()
  assert len(parser._params) == 1
  assert parser._params[0].original_name == ''  # No name
  assert parser._params[0].param_location == 'body'


def test_process_request_body_one_of_schema_assigns_name():
  """Ensures oneOf bodies result in a named parameter."""
  operation = Operation(
      operationId='one_of_request',
      requestBody=RequestBody(
          content={
              'application/json': MediaType(
                  schema=Schema(
                      oneOf=[
                          Schema(
                              type='object',
                              properties={
                                  'type': Schema(type='string'),
                                  'stage': Schema(type='string'),
                              },
                          )
                      ],
                      discriminator={'propertyName': 'type'},
                  )
              )
          }
      ),
      responses={'200': Response(description='ok')},
  )
  parser = OperationParser(operation)
  params = parser.get_parameters()
  assert len(params) == 1
  assert params[0].original_name == 'body'
  assert params[0].py_name == 'body'
  schema = parser.get_json_schema()
  assert 'body' in schema['properties']
  assert '' not in schema['properties']


def test_process_request_body_empty_object():
  """Test _process_request_body with a schema that is of type object but with no properties."""
  operation = Operation(
      requestBody=RequestBody(
          content={'application/json': MediaType(schema=Schema(type='object'))}
      )
  )
  parser = OperationParser(operation, should_parse=False)
  parser._process_request_body()
  assert len(parser._params) == 0


def test_dedupe_param_names(sample_operation):
  """Test _dedupe_param_names method."""
  parser = OperationParser(sample_operation, should_parse=False)
  # Add duplicate named parameters.
  parser._params = [
      ApiParameter(original_name='test', param_location='', param_schema={}),
      ApiParameter(original_name='test', param_location='', param_schema={}),
      ApiParameter(original_name='test', param_location='', param_schema={}),
  ]
  parser._dedupe_param_names()
  assert parser._params[0].py_name == 'test'
  assert parser._params[1].py_name == 'test_0'
  assert parser._params[2].py_name == 'test_1'


def test_process_return_value(sample_operation):
  """Test _process_return_value method."""
  parser = OperationParser(sample_operation, should_parse=False)
  parser._process_return_value()
  assert parser._return_value is not None
  assert parser._return_value.type_hint == 'str'


def test_process_return_value_no_2xx(sample_operation):
  """Tests _process_return_value when no 2xx response exists."""
  operation_no_2xx = Operation(
      responses={'400': Response(description='Client Error')}
  )
  parser = OperationParser(operation_no_2xx, should_parse=False)
  parser._process_return_value()
  assert parser._return_value is not None
  assert parser._return_value.type_hint == 'Any'


def test_process_return_value_multiple_2xx(sample_operation):
  """Tests _process_return_value when multiple 2xx responses exist."""
  operation_multi_2xx = Operation(
      responses={
          '201': Response(
              description='Success',
              content={
                  'application/json': MediaType(schema=Schema(type='integer'))
              },
          ),
          '202': Response(
              description='Success',
              content={'text/plain': MediaType(schema=Schema(type='string'))},
          ),
          '200': Response(
              description='Success',
              content={
                  'application/pdf': MediaType(schema=Schema(type='boolean'))
              },
          ),
          '400': Response(
              description='Failure',
              content={
                  'application/xml': MediaType(schema=Schema(type='object'))
              },
          ),
      }
  )

  parser = OperationParser(operation_multi_2xx, should_parse=False)
  parser._process_return_value()

  assert parser._return_value is not None
  # Take the content type of the 200 response since it's the smallest response
  # code
  assert parser._return_value.param_schema.type == 'boolean'


def test_process_return_value_no_content(sample_operation):
  """Test when 2xx response has no content"""
  operation_no_content = Operation(
      responses={'200': Response(description='Success', content={})}
  )
  parser = OperationParser(operation_no_content, should_parse=False)
  parser._process_return_value()
  assert parser._return_value.type_hint == 'Any'


def test_process_return_value_no_schema(sample_operation):
  """Tests when the 2xx response's content has no schema."""
  operation_no_schema = Operation(
      responses={
          '200': Response(
              description='Success',
              content={'application/json': MediaType(schema=None)},
          )
      }
  )
  parser = OperationParser(operation_no_schema, should_parse=False)
  parser._process_return_value()
  assert parser._return_value.type_hint == 'Any'


def test_get_function_name(sample_operation):
  """Test get_function_name method."""
  parser = OperationParser(sample_operation)
  assert parser.get_function_name() == 'test_operation'


def test_get_function_name_missing_id():
  """Tests get_function_name when operationId is missing"""
  operation = Operation()  # No ID
  parser = OperationParser(operation)
  with pytest.raises(ValueError, match='Operation ID is missing'):
    parser.get_function_name()


def test_get_return_type_hint(sample_operation):
  """Test get_return_type_hint method."""
  parser = OperationParser(sample_operation)
  assert parser.get_return_type_hint() == 'str'


def test_get_return_type_value(sample_operation):
  """Test get_return_type_value method."""
  parser = OperationParser(sample_operation)
  assert parser.get_return_type_value() == str


def test_get_return_value_requires_parsing(sample_operation):
  parser = OperationParser(sample_operation, should_parse=False)

  with pytest.raises(RuntimeError, match='has not been parsed'):
    parser.get_return_value()


def test_get_parameters(sample_operation):
  """Test get_parameters method."""
  parser = OperationParser(sample_operation)
  params = parser.get_parameters()
  assert len(params) == 4  # Correct count after processing
  assert all(isinstance(p, ApiParameter) for p in params)


def test_get_return_value(sample_operation):
  """Test get_return_value method."""
  parser = OperationParser(sample_operation)
  return_value = parser.get_return_value()
  assert isinstance(return_value, ApiParameter)


def test_get_auth_scheme_name(sample_operation):
  """Test get_auth_scheme_name method."""
  parser = OperationParser(sample_operation)
  assert parser.get_auth_scheme_name() == 'oauth2'


def test_get_auth_scheme_name_no_security():
  """Test get_auth_scheme_name when no security is present."""
  operation = Operation(responses={})
  parser = OperationParser(operation)
  assert parser.get_auth_scheme_name() == ''


def test_get_auth_scheme_name_empty_requirement():
  operation = Operation(responses={}, security=[{}])
  parser = OperationParser(operation)

  assert parser.get_auth_scheme_name() == ''


def test_get_auth_scheme_name_optional_security_listed_first():
  """An empty requirement makes auth optional, so no scheme is required."""
  operation = Operation(responses={}, security=[{}, {'apiKey': []}])
  parser = OperationParser(operation)
  assert parser.get_auth_scheme_name() == ''


def test_get_auth_scheme_name_optional_security_listed_last():
  """The empty requirement makes auth optional wherever it appears."""
  operation = Operation(responses={}, security=[{'apiKey': []}, {}])
  parser = OperationParser(operation)
  assert parser.get_auth_scheme_name() == ''


def test_get_pydoc_string(sample_operation):
  """Test get_pydoc_string method."""
  parser = OperationParser(sample_operation)
  pydoc_string = parser.get_pydoc_string()
  assert 'Test Summary' in pydoc_string
  assert 'Args:' in pydoc_string
  assert 'param1 (str): Parameter 1' in pydoc_string
  assert 'prop1 (str): Property 1' in pydoc_string
  assert 'Returns (str):' in pydoc_string
  assert 'Success' in pydoc_string


def test_get_json_schema(sample_operation):
  """Test get_json_schema method."""
  parser = OperationParser(sample_operation)
  json_schema = parser.get_json_schema()
  assert json_schema['title'] == 'test_operation_Arguments'
  assert json_schema['type'] == 'object'
  assert 'param1' in json_schema['properties']
  assert 'prop1' in json_schema['properties']
  # By default nothing is required unless explicitly stated
  assert 'required' not in json_schema or json_schema['required'] == []


def test_get_signature_parameters(sample_operation):
  """Test get_signature_parameters method."""
  parser = OperationParser(sample_operation)
  signature_params = parser.get_signature_parameters()
  assert len(signature_params) == 4
  assert signature_params[0].name == 'param1'
  assert signature_params[0].annotation == str
  assert signature_params[2].name == 'prop1'
  assert signature_params[2].annotation == str


def test_get_annotations(sample_operation):
  """Test get_annotations method."""
  parser = OperationParser(sample_operation)
  annotations = parser.get_annotations()
  assert len(annotations) == 5  # 4 parameters + return
  assert annotations['param1'] == str
  assert annotations['prop1'] == str
  assert annotations['return'] == str


def test_load():
  """Test the load classmethod."""
  operation = Operation(operationId='my_op')  # Minimal operation
  params = [
      ApiParameter(
          original_name='p1',
          param_location='',
          param_schema={'type': 'integer'},
      )
  ]
  return_value = ApiParameter(
      original_name='', param_location='', param_schema={'type': 'string'}
  )

  parser = OperationParser.load(operation, params, return_value)

  assert isinstance(parser, OperationParser)
  assert parser._operation == operation
  assert parser._params == params
  assert parser._return_value == return_value
  assert (
      parser.get_function_name() == 'my_op'
  )  # Check that the operation is loaded


def test_operation_parser_with_dict():
  """Test initialization of OperationParser with a dictionary."""
  operation_dict = {
      'operationId': 'test_dict_operation',
      'parameters': [
          {'name': 'dict_param', 'in': 'query', 'schema': {'type': 'string'}}
      ],
      'responses': {
          '200': {
              'description': 'Dict Success',
              'content': {'application/json': {'schema': {'type': 'string'}}},
          }
      },
  }
  parser = OperationParser(operation_dict)
  assert parser._operation.operationId == 'test_dict_operation'
  assert len(parser._params) == 1
  assert parser._params[0].original_name == 'dict_param'
  assert parser._return_value.type_hint == 'str'
