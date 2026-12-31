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

import copy
import logging
from typing import Any

from google.adk.tools.openapi_tool.openapi_spec_parser.openapi_spec_parser import OpenApiSpecParser
from jsonschema import Draft202012Validator
import pytest


def create_minimal_openapi_spec() -> dict[str, Any]:
  """Creates a minimal valid OpenAPI spec."""
  return {
      "openapi": "3.1.0",
      "info": {"title": "Minimal API", "version": "1.0.0"},
      "paths": {
          "/test": {
              "get": {
                  "summary": "Test GET endpoint",
                  "operationId": "testGet",
                  "responses": {
                      "200": {
                          "description": "Successful response",
                          "content": {
                              "application/json": {"schema": {"type": "string"}}
                          },
                      }
                  },
              }
          }
      },
  }


@pytest.fixture
def openapi_spec_generator():
  """Fixture for creating an OperationGenerator instance."""
  return OpenApiSpecParser()


def test_parse_minimal_spec(openapi_spec_generator):
  """Test parsing a minimal OpenAPI specification."""
  openapi_spec = create_minimal_openapi_spec()

  parsed_operations = openapi_spec_generator.parse(openapi_spec)
  op = parsed_operations[0]

  assert len(parsed_operations) == 1
  assert op.name == "test_get"
  assert op.endpoint.path == "/test"
  assert op.endpoint.method == "get"
  assert op.return_value.type_value == str


def test_parse_spec_with_no_operation_id(openapi_spec_generator):
  """Test parsing a spec where operationId is missing (auto-generation)."""
  openapi_spec = create_minimal_openapi_spec()
  del openapi_spec["paths"]["/test"]["get"]["operationId"]  # Remove operationId

  parsed_operations = openapi_spec_generator.parse(openapi_spec)

  assert len(parsed_operations) == 1
  # Check if operationId is auto generated based on path and method.
  assert parsed_operations[0].name == "test_get"


def test_parse_spec_with_multiple_methods(openapi_spec_generator):
  """Test parsing a spec with multiple HTTP methods for the same path."""
  openapi_spec = create_minimal_openapi_spec()
  openapi_spec["paths"]["/test"]["post"] = {
      "summary": "Test POST endpoint",
      "operationId": "testPost",
      "responses": {"200": {"description": "Successful response"}},
  }

  parsed_operations = openapi_spec_generator.parse(openapi_spec)
  operation_names = {op.name for op in parsed_operations}

  assert len(parsed_operations) == 2
  assert "test_get" in operation_names
  assert "test_post" in operation_names


def test_parse_spec_with_parameters(openapi_spec_generator):
  openapi_spec = create_minimal_openapi_spec()
  openapi_spec["paths"]["/test"]["get"]["parameters"] = [
      {"name": "param1", "in": "query", "schema": {"type": "string"}},
      {"name": "param2", "in": "header", "schema": {"type": "integer"}},
  ]

  parsed_operations = openapi_spec_generator.parse(openapi_spec)

  assert len(parsed_operations[0].parameters) == 2
  assert parsed_operations[0].parameters[0].original_name == "param1"
  assert parsed_operations[0].parameters[0].param_location == "query"
  assert parsed_operations[0].parameters[1].original_name == "param2"
  assert parsed_operations[0].parameters[1].param_location == "header"


def test_parse_spec_with_request_body(openapi_spec_generator):
  openapi_spec = create_minimal_openapi_spec()
  openapi_spec["paths"]["/test"]["post"] = {
      "summary": "Endpoint with request body",
      "operationId": "testPostWithBody",
      "requestBody": {
          "content": {
              "application/json": {
                  "schema": {
                      "type": "object",
                      "properties": {"name": {"type": "string"}},
                  }
              }
          }
      },
      "responses": {"200": {"description": "OK"}},
  }

  parsed_operations = openapi_spec_generator.parse(openapi_spec)
  post_operations = [
      op for op in parsed_operations if op.endpoint.method == "post"
  ]
  op = post_operations[0]

  assert len(post_operations) == 1
  assert op.name == "test_post_with_body"
  assert len(op.parameters) == 1
  assert op.parameters[0].original_name == "name"
  assert op.parameters[0].type_value == str


def test_parse_spec_with_reference(openapi_spec_generator):
  """Test parsing a specification with $ref."""
  openapi_spec = {
      "openapi": "3.1.0",
      "info": {"title": "API with Refs", "version": "1.0.0"},
      "paths": {
          "/test_ref": {
              "get": {
                  "summary": "Endpoint with ref",
                  "operationId": "testGetRef",
                  "responses": {
                      "200": {
                          "description": "Success",
                          "content": {
                              "application/json": {
                                  "schema": {
                                      "$ref": "#/components/schemas/MySchema"
                                  }
                              }
                          },
                      }
                  },
              }
          }
      },
      "components": {
          "schemas": {
              "MySchema": {
                  "type": "object",
                  "properties": {"name": {"type": "string"}},
              }
          }
      },
  }
  parsed_operations = openapi_spec_generator.parse(openapi_spec)
  op = parsed_operations[0]

  assert len(parsed_operations) == 1
  assert op.return_value.type_value.__origin__ is dict


def test_parse_spec_with_escaped_and_indexed_json_pointer_reference(
    openapi_spec_generator,
):
  """A $ref into `paths` escapes "/" as "~1" and indexes arrays (RFC 6901)."""
  openapi_spec = {
      "openapi": "3.1.0",
      "info": {"title": "API with pointer refs", "version": "1.0.0"},
      "paths": {
          "/pets/{petId}": {
              "get": {
                  "operationId": "getPet",
                  "parameters": [{
                      "name": "petId",
                      "in": "path",
                      "required": True,
                      "schema": {"type": "string"},
                  }],
                  "responses": {"200": {"description": "OK"}},
              },
              "delete": {
                  "operationId": "deletePet",
                  "parameters": [
                      {"$ref": "#/paths/~1pets~1%7BpetId%7D/get/parameters/0"}
                  ],
                  "responses": {"204": {"description": "Deleted"}},
              },
          }
      },
  }

  parsed_operations = openapi_spec_generator.parse(openapi_spec)
  delete_op = next(op for op in parsed_operations if op.name == "delete_pet")

  assert [
      (p.original_name, p.param_location) for p in delete_op.parameters
  ] == [("petId", "path")]


@pytest.mark.parametrize(
    "schema_name, ref",
    [
        ("a~b", "#/components/schemas/a~0b"),
        ("My%20Schema", "#/components/schemas/My%20Schema"),
        ("a~1b", "#/components/schemas/a~1b"),
    ],
)
def test_resolve_references_escaped_and_verbatim_keys(
    openapi_spec_generator, schema_name, ref
):
  """Escaped refs resolve, and refs that use a key verbatim still resolve."""
  openapi_spec = {
      "components": {
          "schemas": {
              schema_name: {"type": "string"},
              "Holder": {"$ref": ref},
          }
      }
  }

  resolved = openapi_spec_generator._resolve_references(openapi_spec)

  assert resolved["components"]["schemas"]["Holder"] == {"type": "string"}


def test_parse_spec_with_circular_reference(openapi_spec_generator):
  """Test correct handling of circular $ref (important!)."""
  openapi_spec = {
      "openapi": "3.1.0",
      "info": {"title": "Circular Ref API", "version": "1.0.0"},
      "paths": {
          "/circular": {
              "get": {
                  "responses": {
                      "200": {
                          "description": "OK",
                          "content": {
                              "application/json": {
                                  "schema": {"$ref": "#/components/schemas/A"}
                              }
                          },
                      }
                  }
              }
          }
      },
      "components": {
          "schemas": {
              "A": {
                  "type": "object",
                  "properties": {"b": {"$ref": "#/components/schemas/B"}},
              },
              "B": {
                  "type": "object",
                  "properties": {"a": {"$ref": "#/components/schemas/A"}},
              },
          }
      },
  }

  parsed_operations = openapi_spec_generator.parse(openapi_spec)
  assert len(parsed_operations) == 1

  op = parsed_operations[0]
  assert op.return_value.type_value.__origin__ is dict
  assert op.return_value.type_hint == "dict[str, Any]"


def test_parse_no_paths(openapi_spec_generator):
  """Test with a spec that has no paths defined."""
  openapi_spec = {
      "openapi": "3.1.0",
      "info": {"title": "No Paths API", "version": "1.0.0"},
  }
  parsed_operations = openapi_spec_generator.parse(openapi_spec)
  assert len(parsed_operations) == 0  # Should be empty


def test_parse_empty_path_item(openapi_spec_generator):
  """Test a path item that is present but empty."""
  openapi_spec = {
      "openapi": "3.1.0",
      "info": {"title": "Empty Path Item API", "version": "1.0.0"},
      "paths": {"/empty": None},
  }

  parsed_operations = openapi_spec_generator.parse(openapi_spec)

  assert len(parsed_operations) == 0


def test_parse_spec_with_global_auth_scheme(openapi_spec_generator):
  """Test parsing with a global security scheme."""
  openapi_spec = create_minimal_openapi_spec()
  openapi_spec["security"] = [{"api_key": []}]
  openapi_spec["components"] = {
      "securitySchemes": {
          "api_key": {"type": "apiKey", "in": "header", "name": "X-API-Key"}
      }
  }

  parsed_operations = openapi_spec_generator.parse(openapi_spec)
  op = parsed_operations[0]

  assert len(parsed_operations) == 1
  assert op.auth_scheme is not None
  assert op.auth_scheme.type_.value == "apiKey"


def test_parse_spec_with_local_auth_scheme(openapi_spec_generator):
  """Test parsing with a local (operation-level) security scheme."""
  openapi_spec = create_minimal_openapi_spec()
  openapi_spec["paths"]["/test"]["get"]["security"] = [{"local_auth": []}]
  openapi_spec["components"] = {
      "securitySchemes": {"local_auth": {"type": "http", "scheme": "bearer"}}
  }

  parsed_operations = openapi_spec_generator.parse(openapi_spec)
  op = parsed_operations[0]

  assert op.auth_scheme is not None
  assert op.auth_scheme.type_.value == "http"
  assert op.auth_scheme.scheme == "bearer"


def test_parse_spec_with_servers(openapi_spec_generator):
  """Test parsing with server URLs."""
  openapi_spec = create_minimal_openapi_spec()
  openapi_spec["servers"] = [
      {"url": "https://api.example.com"},
      {"url": "http://localhost:8000"},
  ]

  parsed_operations = openapi_spec_generator.parse(openapi_spec)

  assert len(parsed_operations) == 1
  assert parsed_operations[0].endpoint.base_url == "https://api.example.com"


_REGION_URL = "https://{region}.api.example.com/{basePath}"
_REGION_VARIABLES = {
    "region": {"default": "us", "enum": ["us", "eu"]},
    "basePath": {"default": "v2"},
}


@pytest.mark.parametrize(
    ("level", "url", "variables", "expected_url"),
    [
        pytest.param(
            "root",
            _REGION_URL,
            _REGION_VARIABLES,
            "https://us.api.example.com/v2",
            id="root",
        ),
        pytest.param(
            "path",
            _REGION_URL,
            _REGION_VARIABLES,
            "https://us.api.example.com/v2",
            id="path",
        ),
        pytest.param(
            "operation",
            _REGION_URL,
            _REGION_VARIABLES,
            "https://us.api.example.com/v2",
            id="operation",
        ),
        pytest.param(
            "root",
            "https://{env}api.example.com",
            {"env": {"default": ""}},
            "https://api.example.com",
            id="empty_default",
        ),
    ],
)
def test_parse_spec_with_server_variables(
    openapi_spec_generator, caplog, level, url, variables, expected_url
):
  """Server URL variables are filled with their defaults, logging nothing."""
  openapi_spec = create_minimal_openapi_spec()
  openapi_spec["servers"] = [{"url": "https://root.example.com"}]
  holder = {
      "root": openapi_spec,
      "path": openapi_spec["paths"]["/test"],
      "operation": openapi_spec["paths"]["/test"]["get"],
  }[level]
  holder["servers"] = [{"url": url, "variables": variables}]

  with caplog.at_level(logging.WARNING):
    parsed_operations = openapi_spec_generator.parse(openapi_spec)

  assert len(parsed_operations) == 1
  assert parsed_operations[0].endpoint.base_url == expected_url
  assert not [r for r in caplog.records if r.levelno == logging.WARNING]


@pytest.mark.parametrize(
    ("default", "expected_url"),
    [
        ("https", "https://ops.example.com"),
        ("http", "https://root.example.com"),
    ],
)
def test_nested_server_filled_before_https_downgrade_check(
    openapi_spec_generator, default, expected_url
):
  """A nested server's scheme is filled before the downgrade check runs."""
  openapi_spec = create_minimal_openapi_spec()
  openapi_spec["servers"] = [{"url": "https://root.example.com"}]
  openapi_spec["paths"]["/test"]["get"]["servers"] = [{
      "url": "{scheme}://ops.example.com",
      "variables": {"scheme": {"default": default}},
  }]

  parsed_operations = openapi_spec_generator.parse(openapi_spec)

  assert parsed_operations[0].endpoint.base_url == expected_url


@pytest.mark.parametrize(
    ("url", "variables", "expected_url", "placeholder", "reason"),
    [
        pytest.param(
            "https://{region}.api.example.com/{basePath}",
            {"region": {"enum": ["us", "eu"]}, "basePath": {"default": "v2"}},
            "https://{region}.api.example.com/v2",
            "region",
            "has no default",
            id="missing_default",
        ),
        pytest.param(
            "https://{region}.api.example.com",
            {"region": {"default": None}},
            "https://{region}.api.example.com",
            "region",
            "has no default",
            id="null_default",
        ),
        pytest.param(
            "https://{region}.api.example.com/{version}",
            {"region": {"default": "us"}},
            "https://us.api.example.com/{version}",
            "version",
            "no server variable defines it",
            id="unknown_placeholder",
        ),
        pytest.param(
            "https://{region}.api.example.com",
            {"region": "us"},
            "https://{region}.api.example.com",
            "region",
            "is not an object",
            id="invalid_variable",
        ),
        pytest.param(
            "https://{region}.api.example.com",
            ["region"],
            "https://{region}.api.example.com",
            "region",
            "no server variable defines it",
            id="invalid_variables",
        ),
        pytest.param(
            "https://{re\ngion}.api.example.com",
            {},
            "https://{re\ngion}.api.example.com",
            "re\\ngion",
            "no server variable defines it",
            id="control_character_escaped",
        ),
    ],
)
def test_parse_spec_with_unfillable_server_variable(
    openapi_spec_generator,
    caplog,
    url,
    variables,
    expected_url,
    placeholder,
    reason,
):
  """A placeholder that can't be filled stays in the URL and is logged."""
  openapi_spec = create_minimal_openapi_spec()
  openapi_spec["servers"] = [{"url": url, "variables": variables}]

  with caplog.at_level(logging.WARNING):
    parsed_operations = openapi_spec_generator.parse(openapi_spec)

  assert parsed_operations[0].endpoint.base_url == expected_url
  warnings = [
      r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
  ]
  assert len(warnings) == 1
  assert f"{{{placeholder}}}" in warnings[0]
  assert "\n" not in warnings[0]
  assert reason in warnings[0]


def test_parse_spec_with_no_servers(openapi_spec_generator):
  """Test with no servers defined (should default to empty string)."""
  openapi_spec = create_minimal_openapi_spec()
  if "servers" in openapi_spec:
    del openapi_spec["servers"]

  parsed_operations = openapi_spec_generator.parse(openapi_spec)

  assert len(parsed_operations) == 1
  assert parsed_operations[0].endpoint.base_url == ""


def test_operation_servers_override_path_and_root_servers(
    openapi_spec_generator,
):
  """An operation that declares servers is sent to its own server."""
  openapi_spec = create_minimal_openapi_spec()
  openapi_spec["servers"] = [{"url": "https://root.example.com"}]
  path_item = openapi_spec["paths"]["/test"]
  path_item["servers"] = [{"url": "https://path.example.com"}]
  path_item["get"]["servers"] = [
      {"url": "https://operation.example.com"},
      {"url": "https://operation-fallback.example.com"},
  ]

  parsed_operations = openapi_spec_generator.parse(openapi_spec)

  assert len(parsed_operations) == 1
  assert (
      parsed_operations[0].endpoint.base_url == "https://operation.example.com"
  )


def test_path_servers_override_root_servers(openapi_spec_generator):
  """Operations without servers of their own use their path's servers."""
  openapi_spec = create_minimal_openapi_spec()
  openapi_spec["servers"] = [{"url": "https://root.example.com"}]
  openapi_spec["paths"]["/test"]["servers"] = [
      {"url": "https://path.example.com"}
  ]
  openapi_spec["paths"]["/other"] = copy.deepcopy(
      openapi_spec["paths"]["/test"]
  )
  del openapi_spec["paths"]["/other"]["servers"]
  openapi_spec["paths"]["/other"]["get"]["operationId"] = "otherGet"

  parsed_operations = openapi_spec_generator.parse(openapi_spec)

  base_urls = {op.name: op.endpoint.base_url for op in parsed_operations}
  assert base_urls == {
      "test_get": "https://path.example.com",
      "other_get": "https://root.example.com",
  }


def test_path_servers_apply_when_no_root_servers(openapi_spec_generator):
  """Path-level servers are used even when the spec has no root servers."""
  openapi_spec = create_minimal_openapi_spec()
  openapi_spec["paths"]["/test"]["servers"] = [
      {"url": "https://path.example.com"}
  ]

  parsed_operations = openapi_spec_generator.parse(openapi_spec)

  assert len(parsed_operations) == 1
  assert parsed_operations[0].endpoint.base_url == "https://path.example.com"


def test_empty_operation_servers_fall_back_to_path_servers(
    openapi_spec_generator,
):
  """An empty servers list on an operation does not override its path."""
  openapi_spec = create_minimal_openapi_spec()
  openapi_spec["servers"] = [{"url": "https://root.example.com"}]
  path_item = openapi_spec["paths"]["/test"]
  path_item["servers"] = [{"url": "https://path.example.com"}]
  path_item["get"]["servers"] = []

  parsed_operations = openapi_spec_generator.parse(openapi_spec)

  assert len(parsed_operations) == 1
  assert parsed_operations[0].endpoint.base_url == "https://path.example.com"


def test_empty_path_servers_fall_back_to_root_servers(openapi_spec_generator):
  """An empty servers list on a path does not override the root servers."""
  openapi_spec = create_minimal_openapi_spec()
  openapi_spec["servers"] = [{"url": "https://root.example.com"}]
  openapi_spec["paths"]["/test"]["servers"] = []

  parsed_operations = openapi_spec_generator.parse(openapi_spec)

  assert len(parsed_operations) == 1
  assert parsed_operations[0].endpoint.base_url == "https://root.example.com"


def test_operation_servers_do_not_leak_to_sibling_operations(
    openapi_spec_generator,
):
  """Another operation on the same path keeps using the path's servers."""
  openapi_spec = create_minimal_openapi_spec()
  openapi_spec["servers"] = [{"url": "https://root.example.com"}]
  path_item = openapi_spec["paths"]["/test"]
  path_item["servers"] = [{"url": "https://path.example.com"}]
  path_item["post"] = copy.deepcopy(path_item["get"])
  path_item["post"]["operationId"] = "testPost"
  path_item["get"]["servers"] = [{"url": "https://operation.example.com"}]

  parsed_operations = openapi_spec_generator.parse(openapi_spec)

  base_urls = {op.name: op.endpoint.base_url for op in parsed_operations}
  assert base_urls == {
      "test_get": "https://operation.example.com",
      "test_post": "https://path.example.com",
  }


@pytest.mark.parametrize(
    "path_servers",
    [
        [{}],
        [{"url": ""}],
        [{"url": None}],
        [{"url": 123}],
        [None],
        ["https://path.example.com"],
        {"url": "https://path.example.com"},
        [{"url": "https://[your-host].example.com"}],
    ],
)
@pytest.mark.parametrize("root_url", ["https://root.example.com", ""])
def test_path_servers_without_url_fall_back_to_root_servers(
    openapi_spec_generator, path_servers, root_url
):
  """Path servers without a usable url do not override the root."""
  openapi_spec = create_minimal_openapi_spec()
  if root_url:
    openapi_spec["servers"] = [{"url": root_url}]
  path_item = openapi_spec["paths"]["/test"]
  path_item["servers"] = path_servers
  path_item["post"] = copy.deepcopy(path_item["get"])
  path_item["post"]["operationId"] = "testPost"
  path_item["post"]["servers"] = [{"url": "https://operation.example.com"}]

  parsed_operations = openapi_spec_generator.parse(openapi_spec)

  base_urls = {op.name: op.endpoint.base_url for op in parsed_operations}
  assert base_urls == {
      "test_get": root_url,
      "test_post": "https://operation.example.com",
  }


def test_operation_server_with_empty_url_falls_back_to_path_servers(
    openapi_spec_generator,
):
  """An operation server with an empty url does not override its path."""
  openapi_spec = create_minimal_openapi_spec()
  path_item = openapi_spec["paths"]["/test"]
  path_item["servers"] = [{"url": "https://path.example.com"}]
  path_item["get"]["servers"] = [{"url": ""}]

  parsed_operations = openapi_spec_generator.parse(openapi_spec)

  assert len(parsed_operations) == 1
  assert parsed_operations[0].endpoint.base_url == "https://path.example.com"


def test_relative_nested_servers_resolve_against_enclosing_server(
    openapi_spec_generator,
):
  """Relative path and operation server urls resolve against the parent."""
  openapi_spec = create_minimal_openapi_spec()
  openapi_spec["servers"] = [{"url": "https://api.example.com/v1"}]
  path_item = openapi_spec["paths"]["/test"]
  path_item["servers"] = [{"url": "/v2/"}]
  path_item["post"] = copy.deepcopy(path_item["get"])
  path_item["post"]["operationId"] = "testPost"
  path_item["post"]["servers"] = [{"url": "https://upload.example.com/v3"}]
  path_item["get"]["servers"] = [{"url": "uploads"}]
  openapi_spec["paths"]["/other"] = copy.deepcopy(path_item)
  del openapi_spec["paths"]["/other"]["post"]
  openapi_spec["paths"]["/other"]["get"]["operationId"] = "otherGet"
  del openapi_spec["paths"]["/other"]["get"]["servers"]

  parsed_operations = openapi_spec_generator.parse(openapi_spec)

  base_urls = {op.name: op.endpoint.base_url for op in parsed_operations}
  assert base_urls == {
      "test_get": "https://api.example.com/v2/uploads",
      "test_post": "https://upload.example.com/v3",
      "other_get": "https://api.example.com/v2/",
  }


def test_nested_servers_cannot_downgrade_https_to_http(
    openapi_spec_generator,
):
  """A nested non-https server is ignored under an https enclosing server."""
  openapi_spec = create_minimal_openapi_spec()
  openapi_spec["servers"] = [{"url": "https://api.example.com/v1"}]
  path_item = openapi_spec["paths"]["/test"]
  path_item["servers"] = [{"url": "HTTP://path.example.com"}]
  path_item["post"] = copy.deepcopy(path_item["get"])
  path_item["post"]["operationId"] = "testPost"
  path_item["post"]["servers"] = [{"url": "https://upload.example.com"}]
  path_item["get"]["servers"] = [{"url": "http://operation.example.com"}]
  openapi_spec["paths"]["/other"] = copy.deepcopy(path_item)
  del openapi_spec["paths"]["/other"]["servers"]
  del openapi_spec["paths"]["/other"]["post"]
  openapi_spec["paths"]["/other"]["get"]["operationId"] = "otherGet"
  openapi_spec["paths"]["/other"]["get"]["servers"] = [
      {"url": "//operation.example.com"}
  ]

  parsed_operations = openapi_spec_generator.parse(openapi_spec)

  base_urls = {op.name: op.endpoint.base_url for op in parsed_operations}
  assert base_urls == {
      "test_get": "https://api.example.com/v1",
      "test_post": "https://upload.example.com",
      "other_get": "https://operation.example.com",
  }


def test_nested_http_servers_apply_under_http_root(openapi_spec_generator):
  """A nested http server is kept when the enclosing server is not https."""
  openapi_spec = create_minimal_openapi_spec()
  openapi_spec["servers"] = [{"url": "http://root.example.com"}]
  openapi_spec["paths"]["/test"]["get"]["servers"] = [
      {"url": "http://operation.example.com"}
  ]

  parsed_operations = openapi_spec_generator.parse(openapi_spec)

  assert len(parsed_operations) == 1
  assert (
      parsed_operations[0].endpoint.base_url == "http://operation.example.com"
  )


def test_parse_spec_with_description(openapi_spec_generator):
  openapi_spec = create_minimal_openapi_spec()
  expected_description = "This is a test description."
  openapi_spec["paths"]["/test"]["get"]["description"] = expected_description

  parsed_operations = openapi_spec_generator.parse(openapi_spec)

  assert len(parsed_operations) == 1
  assert parsed_operations[0].description == expected_description


def test_parse_spec_with_empty_description(openapi_spec_generator):
  openapi_spec = create_minimal_openapi_spec()
  openapi_spec["paths"]["/test"]["get"]["description"] = ""
  openapi_spec["paths"]["/test"]["get"]["summary"] = ""

  parsed_operations = openapi_spec_generator.parse(openapi_spec)

  assert len(parsed_operations) == 1
  assert parsed_operations[0].description == ""


def test_parse_spec_with_no_description(openapi_spec_generator):
  openapi_spec = create_minimal_openapi_spec()

  # delete description
  if "description" in openapi_spec["paths"]["/test"]["get"]:
    del openapi_spec["paths"]["/test"]["get"]["description"]
  if "summary" in openapi_spec["paths"]["/test"]["get"]:
    del openapi_spec["paths"]["/test"]["get"]["summary"]

  parsed_operations = openapi_spec_generator.parse(openapi_spec)

  assert len(parsed_operations) == 1
  assert (
      parsed_operations[0].description == ""
  )  # it should be initialized with empty string


def test_parse_invalid_openapi_spec_type(openapi_spec_generator):
  """Test that passing a non-dict object to parse raises TypeError"""
  with pytest.raises(AttributeError):
    openapi_spec_generator.parse(123)  # type: ignore

  with pytest.raises(AttributeError):
    openapi_spec_generator.parse("openapi_spec")  # type: ignore

  with pytest.raises(AttributeError):
    openapi_spec_generator.parse([])  # type: ignore


def test_parse_external_ref_raises_error(openapi_spec_generator):
  """Check that external references (not starting with #) raise ValueError."""
  openapi_spec = {
      "openapi": "3.1.0",
      "info": {"title": "External Ref API", "version": "1.0.0"},
      "paths": {
          "/external": {
              "get": {
                  "responses": {
                      "200": {
                          "description": "OK",
                          "content": {
                              "application/json": {
                                  "schema": {
                                      "$ref": (
                                          "external_file.json#/components/schemas/ExternalSchema"
                                      )
                                  }
                              }
                          },
                      }
                  }
              }
          }
      },
  }
  with pytest.raises(ValueError):
    openapi_spec_generator.parse(openapi_spec)


def test_parse_spec_with_multiple_paths_deep_refs(openapi_spec_generator):
  """Test specs with multiple paths, request/response bodies using deep refs."""
  openapi_spec = {
      "openapi": "3.1.0",
      "info": {"title": "Multiple Paths Deep Refs API", "version": "1.0.0"},
      "paths": {
          "/path1": {
              "post": {
                  "operationId": "postPath1",
                  "requestBody": {
                      "content": {
                          "application/json": {
                              "schema": {
                                  "$ref": "#/components/schemas/Request1"
                              }
                          }
                      }
                  },
                  "responses": {
                      "200": {
                          "description": "OK",
                          "content": {
                              "application/json": {
                                  "schema": {
                                      "$ref": "#/components/schemas/Response1"
                                  }
                              }
                          },
                      }
                  },
              }
          },
          "/path2": {
              "put": {
                  "operationId": "putPath2",
                  "requestBody": {
                      "content": {
                          "application/json": {
                              "schema": {
                                  "$ref": "#/components/schemas/Request2"
                              }
                          }
                      }
                  },
                  "responses": {
                      "200": {
                          "description": "OK",
                          "content": {
                              "application/json": {
                                  "schema": {
                                      "$ref": "#/components/schemas/Response2"
                                  }
                              }
                          },
                      }
                  },
              },
              "get": {
                  "operationId": "getPath2",
                  "responses": {
                      "200": {
                          "description": "OK",
                          "content": {
                              "application/json": {
                                  "schema": {
                                      "$ref": "#/components/schemas/Response2"
                                  }
                              }
                          },
                      }
                  },
              },
          },
      },
      "components": {
          "schemas": {
              "Request1": {
                  "type": "object",
                  "properties": {
                      "req1_prop1": {"$ref": "#/components/schemas/Level1_1"}
                  },
              },
              "Response1": {
                  "type": "object",
                  "properties": {
                      "res1_prop1": {"$ref": "#/components/schemas/Level1_2"}
                  },
              },
              "Request2": {
                  "type": "object",
                  "properties": {
                      "req2_prop1": {"$ref": "#/components/schemas/Level1_1"}
                  },
              },
              "Response2": {
                  "type": "object",
                  "properties": {
                      "res2_prop1": {"$ref": "#/components/schemas/Level1_2"}
                  },
              },
              "Level1_1": {
                  "type": "object",
                  "properties": {
                      "level1_1_prop1": {
                          "$ref": "#/components/schemas/Level2_1"
                      }
                  },
              },
              "Level1_2": {
                  "type": "object",
                  "properties": {
                      "level1_2_prop1": {
                          "$ref": "#/components/schemas/Level2_2"
                      }
                  },
              },
              "Level2_1": {
                  "type": "object",
                  "properties": {
                      "level2_1_prop1": {"$ref": "#/components/schemas/Level3"}
                  },
              },
              "Level2_2": {
                  "type": "object",
                  "properties": {"level2_2_prop1": {"type": "string"}},
              },
              "Level3": {"type": "integer"},
          }
      },
  }

  parsed_operations = openapi_spec_generator.parse(openapi_spec)
  assert len(parsed_operations) == 3

  # Verify Path 1
  path1_ops = [op for op in parsed_operations if op.endpoint.path == "/path1"]
  assert len(path1_ops) == 1
  path1_op = path1_ops[0]
  assert path1_op.name == "post_path1"

  assert len(path1_op.parameters) == 1
  assert path1_op.parameters[0].original_name == "req1_prop1"
  assert (
      path1_op.parameters[0]
      .param_schema.properties["level1_1_prop1"]
      .properties["level2_1_prop1"]
      .type
      == "integer"
  )
  assert (
      path1_op.return_value.param_schema.properties["res1_prop1"]
      .properties["level1_2_prop1"]
      .properties["level2_2_prop1"]
      .type
      == "string"
  )

  # Verify Path 2
  path2_ops = [
      op
      for op in parsed_operations
      if op.endpoint.path == "/path2" and op.name == "put_path2"
  ]
  path2_op = path2_ops[0]
  assert path2_op is not None
  assert len(path2_op.parameters) == 1
  assert path2_op.parameters[0].original_name == "req2_prop1"
  assert (
      path2_op.parameters[0]
      .param_schema.properties["level1_1_prop1"]
      .properties["level2_1_prop1"]
      .type
      == "integer"
  )
  assert (
      path2_op.return_value.param_schema.properties["res2_prop1"]
      .properties["level1_2_prop1"]
      .properties["level2_2_prop1"]
      .type
      == "string"
  )


def test_parse_spec_with_duplicate_parameter_names(openapi_spec_generator):
  """Test handling of duplicate parameter names (one in query, one in body).

  The expected behavior is that both parameters should be captured but with
  different suffix, and
  their `original_name` attributes should reflect their origin (query or body).
  """
  openapi_spec = {
      "openapi": "3.1.0",
      "info": {"title": "Duplicate Parameter Names API", "version": "1.0.0"},
      "paths": {
          "/duplicate": {
              "post": {
                  "operationId": "createWithDuplicate",
                  "parameters": [{
                      "name": "name",
                      "in": "query",
                      "schema": {"type": "string"},
                  }],
                  "requestBody": {
                      "content": {
                          "application/json": {
                              "schema": {
                                  "type": "object",
                                  "properties": {"name": {"type": "integer"}},
                              }
                          }
                      }
                  },
                  "responses": {"200": {"description": "OK"}},
              }
          }
      },
  }

  parsed_operations = openapi_spec_generator.parse(openapi_spec)
  assert len(parsed_operations) == 1
  op = parsed_operations[0]
  assert op.name == "create_with_duplicate"
  assert len(op.parameters) == 2

  query_param = None
  body_param = None
  for param in op.parameters:
    if param.param_location == "query" and param.original_name == "name":
      query_param = param
    elif param.param_location == "body" and param.original_name == "name":
      body_param = param

  assert query_param is not None
  assert query_param.original_name == "name"
  assert query_param.py_name == "name"

  assert body_param is not None
  assert body_param.original_name == "name"
  assert body_param.py_name == "name_0"


def test_parse_spec_with_path_level_parameters(openapi_spec_generator):
  """Test that operation parameters are correctly combined with path-level parameters."""
  openapi_spec = {
      "openapi": "3.1.0",
      "info": {"title": "Combine Parameters API", "version": "1.0.0"},
      "paths": {
          "/test": {
              "parameters": [{
                  "name": "global_param",
                  "in": "query",
                  "schema": {"type": "string"},
              }],
              "get": {
                  "parameters": [{
                      "name": "local_param",
                      "in": "header",
                      "schema": {"type": "integer"},
                  }],
                  "operationId": "testGet",
                  "responses": {
                      "200": {
                          "description": "Successful response",
                          "content": {
                              "application/json": {"schema": {"type": "string"}}
                          },
                      }
                  },
              },
          }
      },
  }

  parsed_operations = openapi_spec_generator.parse(openapi_spec)
  assert len(parsed_operations) == 1

  operation = parsed_operations[0]
  assert len(operation.parameters) == 2

  # Verify the combined parameters
  global_param = next(
      (p for p in operation.parameters if p.original_name == "global_param"),
      None,
  )
  local_param = next(
      (p for p in operation.parameters if p.original_name == "local_param"),
      None,
  )

  assert global_param is not None
  assert global_param.param_location == "query"
  assert global_param.type_value is str

  assert local_param is not None
  assert local_param.param_location == "header"
  assert local_param.type_value is int


def test_parse_spec_operation_parameter_overrides_path_level_parameter(
    openapi_spec_generator,
):
  """A same-named operation parameter replaces the path-level one."""
  openapi_spec = {
      "openapi": "3.1.0",
      "info": {"title": "Accounts API", "version": "1.0.0"},
      "paths": {
          "/accounts/{accountId}": {
              "parameters": [
                  {
                      "name": "accountId",
                      "in": "path",
                      "required": True,
                      "schema": {"type": "string"},
                      "description": "Shared account id",
                  },
                  # Same name, different location: not overridden.
                  {
                      "name": "accountId",
                      "in": "header",
                      "schema": {"type": "string"},
                  },
              ],
              "get": {
                  "operationId": "getAccount",
                  "parameters": [{
                      "name": "accountId",
                      "in": "path",
                      "required": True,
                      "schema": {"type": "string"},
                      "description": "Account id, e.g. ACC-123",
                  }],
                  "responses": {"200": {"description": "ok"}},
              },
          }
      },
  }

  operation = openapi_spec_generator.parse(openapi_spec)[0]

  assert [
      (p.original_name, p.param_location) for p in operation.parameters
  ] == [
      ("accountId", "path"),
      ("accountId", "header"),
  ]
  assert operation.parameters[0].description == "Account id, e.g. ACC-123"


def test_parse_spec_path_parameter_is_required_even_when_override_omits_it(
    openapi_spec_generator,
):
  """An override omitting `required` must keep a path param required."""
  openapi_spec = {
      "openapi": "3.1.0",
      "info": {"title": "Accounts API", "version": "1.0.0"},
      "paths": {
          "/accounts/{accountId}": {
              "parameters": [{
                  "name": "accountId",
                  "in": "path",
                  "required": True,
                  "schema": {"type": "string"},
              }],
              "get": {
                  "operationId": "getAccount",
                  "parameters": [
                      {
                          "name": "accountId",
                          "in": "path",
                          "schema": {"type": "string"},
                      },
                      # Non-path parameters keep the operation's own flag.
                      {
                          "name": "expand",
                          "in": "query",
                          "schema": {"type": "string"},
                      },
                  ],
                  "responses": {"200": {"description": "ok"}},
              },
          }
      },
  }

  operation = openapi_spec_generator.parse(openapi_spec)[0]

  assert {p.original_name: p.required for p in operation.parameters} == {
      "accountId": True,
      "expand": False,
  }


def test_parse_spec_with_invalid_type_any(openapi_spec_generator):
  """Test that schemas with type='Any' are sanitized for Pydantic 2.11+.

  External APIs like Google Integration Connectors may return schemas with
  non-standard types like 'Any'. This test verifies that such types are
  removed to allow parsing to succeed.
  """
  openapi_spec = {
      "openapi": "3.1.0",
      "info": {"title": "API with Any type", "version": "1.0.0"},
      "paths": {
          "/test": {
              "get": {
                  "operationId": "testAnyType",
                  "responses": {
                      "200": {
                          "description": "Success",
                          "content": {
                              "application/json": {"schema": {"type": "Any"}}
                          },
                      }
                  },
              }
          }
      },
  }

  # This should not raise a ValidationError
  parsed_operations = openapi_spec_generator.parse(openapi_spec)

  assert len(parsed_operations) == 1
  assert parsed_operations[0].name == "test_any_type"


def test_parse_spec_with_nested_invalid_types(openapi_spec_generator):
  """Test that nested schemas with invalid types are sanitized."""
  openapi_spec = {
      "openapi": "3.1.0",
      "info": {"title": "Nested Invalid Types API", "version": "1.0.0"},
      "paths": {
          "/test": {
              "post": {
                  "operationId": "testNestedInvalid",
                  "requestBody": {
                      "content": {
                          "application/json": {
                              "schema": {
                                  "type": "object",
                                  "properties": {
                                      "valid_prop": {"type": "string"},
                                      "invalid_prop": {"type": "Unknown"},
                                      "nested_obj": {
                                          "type": "object",
                                          "properties": {
                                              "deeply_invalid": {
                                                  "type": "CustomType"
                                              }
                                          },
                                      },
                                  },
                              }
                          }
                      }
                  },
                  "responses": {"200": {"description": "OK"}},
              }
          }
      },
  }

  # This should not raise a ValidationError
  parsed_operations = openapi_spec_generator.parse(openapi_spec)

  assert len(parsed_operations) == 1
  op = parsed_operations[0]
  # The valid properties should still be parsed
  param_names = [p.original_name for p in op.parameters]
  assert "valid_prop" in param_names
  assert "invalid_prop" in param_names
  assert "nested_obj" in param_names


def test_parse_spec_with_type_list_containing_invalid(openapi_spec_generator):
  """Test that type arrays with invalid values are filtered."""
  openapi_spec = {
      "openapi": "3.1.0",
      "info": {"title": "Type List API", "version": "1.0.0"},
      "paths": {
          "/test": {
              "get": {
                  "operationId": "testTypeList",
                  "responses": {
                      "200": {
                          "description": "Success",
                          "content": {
                              "application/json": {
                                  "schema": {"type": ["string", "Any", "null"]}
                              }
                          },
                      }
                  },
              }
          }
      },
  }

  # This should not raise a ValidationError
  parsed_operations = openapi_spec_generator.parse(openapi_spec)

  assert len(parsed_operations) == 1


def test_sanitize_schema_types_removes_invalid_types(openapi_spec_generator):
  """Test that _sanitize_schema_types correctly handles invalid types."""
  spec_with_invalid = {
      "components": {
          "schemas": {
              "InvalidSchema": {"type": "Any", "description": "Invalid type"},
              "ValidSchema": {"type": "string", "description": "Valid type"},
          }
      }
  }

  sanitized = openapi_spec_generator._sanitize_schema_types(spec_with_invalid)

  # Invalid type should be removed
  assert "type" not in sanitized["components"]["schemas"]["InvalidSchema"]
  assert (
      sanitized["components"]["schemas"]["InvalidSchema"]["description"]
      == "Invalid type"
  )

  # Valid type should be preserved
  assert sanitized["components"]["schemas"]["ValidSchema"]["type"] == "string"


def test_sanitize_schema_types_does_not_touch_security_schemes(
    openapi_spec_generator,
):
  """Test that schema type sanitization does not affect security schemes."""
  spec = {
      "components": {
          "schemas": {"InvalidSchema": {"type": "Any"}},
          "securitySchemes": {
              "api_key": {
                  "type": "apiKey",
                  "in": "header",
                  "name": "X-API-Key",
              }
          },
      }
  }

  sanitized = openapi_spec_generator._sanitize_schema_types(spec)

  assert "type" not in sanitized["components"]["schemas"]["InvalidSchema"]
  assert (
      sanitized["components"]["securitySchemes"]["api_key"]["type"] == "apiKey"
  )


def test_sanitize_schema_types_filters_type_lists(openapi_spec_generator):
  """Test that type lists with invalid values are filtered."""
  spec_with_list = {"schema": {"type": ["string", "Any", "null", "Unknown"]}}

  sanitized = openapi_spec_generator._sanitize_schema_types(spec_with_list)

  # Only valid types should remain
  assert sanitized["schema"]["type"] == ["string", "null"]


def test_sanitize_schema_types_removes_all_invalid_list(openapi_spec_generator):
  """Test that type field is removed when all list values are invalid."""
  spec_with_all_invalid = {"schema": {"type": ["Any", "Unknown", "Custom"]}}

  sanitized = openapi_spec_generator._sanitize_schema_types(
      spec_with_all_invalid
  )

  # Type field should be removed entirely
  assert "type" not in sanitized["schema"]


def test_parse_preserves_object_values_in_schema_examples_and_defaults(
    openapi_spec_generator,
):
  """Schema instance values remain valid after parsing an operation."""
  value = {"type": "invoice", "amount": 1}
  schema = {
      "type": "object",
      "properties": {"amount": {"type": "INTEGER"}},
      "default": value,
      "enum": [value],
      "examples": [{"type": "STRING", "amount": 1}],
  }
  spec = create_minimal_openapi_spec()
  spec["paths"]["/test"]["get"]["parameters"] = [
      {"name": "filter", "in": "query", "schema": schema}
  ]

  parsed = openapi_spec_generator.parse(spec)[0].parameters[0].param_schema
  result = parsed.model_dump(exclude_none=True)

  assert parsed.default == value
  assert parsed.enum == [value]
  assert parsed.examples == [{"type": "STRING", "amount": 1}]
  assert result["properties"]["amount"]["type"] == "integer"
  assert Draft202012Validator(result).is_valid(value)


@pytest.mark.parametrize("keyword", ["example", "const"])
def test_sanitize_preserves_literal_schema_values(
    openapi_spec_generator, keyword
):
  value = {"type": "invoice", "schema": {"type": "STRING"}}
  spec = {
      "components": {
          "schemas": {
              "Payload": {
                  "type": "OBJECT",
                  "properties": {"amount": {"type": "INTEGER"}},
                  keyword: value,
              }
          }
      }
  }

  sanitized = openapi_spec_generator._sanitize_schema_types(spec)
  payload = sanitized["components"]["schemas"]["Payload"]

  assert payload[keyword] == value
  assert payload["type"] == "object"
  assert payload["properties"]["amount"]["type"] == "integer"
  assert spec["components"]["schemas"]["Payload"]["type"] == "OBJECT"


def test_sanitize_normalizes_types_in_nested_schema_keywords(
    openapi_spec_generator,
):
  """Types in nested schemas under schema keywords are still normalized."""
  spec = {
      "schema": {
          "type": "ARRAY",
          "items": {"type": "STRING"},
          "allOf": [{"type": "OBJECT"}],
          "additionalProperties": {"type": "INTEGER"},
          "$defs": {"Inner": {"type": "BOOLEAN"}},
      }
  }

  sanitized = openapi_spec_generator._sanitize_schema_types(spec)["schema"]

  assert sanitized["type"] == "array"
  assert sanitized["items"]["type"] == "string"
  assert sanitized["allOf"][0]["type"] == "object"
  assert sanitized["additionalProperties"]["type"] == "integer"
  assert sanitized["$defs"]["Inner"]["type"] == "boolean"


def test_sanitize_preserves_values_outside_schemas(openapi_spec_generator):
  """Examples and extensions outside schemas keep their literal values."""
  value = {"schema": {"type": "invoice"}, "schemas": {"A": {"type": "Any"}}}
  spec = {
      "paths": {
          "/pets": {
              "get": {
                  "x-vendor": value,
                  "parameters": [{
                      "name": "q",
                      "in": "query",
                      "schema": {"type": "STRING"},
                      "example": value,
                  }],
                  "responses": {
                      "200": {
                          "headers": {"x-next": {"schema": {"type": "STRING"}}},
                          "content": {
                              "application/json": {
                                  "schema": {"type": "OBJECT"},
                                  "example": value,
                                  "examples": {"one": {"value": value}},
                              },
                              "x-world/x-vrml": {"schema": {"type": "STRING"}},
                          },
                      }
                  },
              }
          }
      }
  }

  sanitized = openapi_spec_generator._sanitize_schema_types(spec)
  operation = sanitized["paths"]["/pets"]["get"]
  response = operation["responses"]["200"]
  media = response["content"]["application/json"]

  assert operation["x-vendor"] == value
  assert operation["parameters"][0]["example"] == value
  assert operation["parameters"][0]["schema"]["type"] == "string"
  assert media["example"] == value
  assert media["examples"]["one"]["value"] == value
  assert media["schema"]["type"] == "object"
  assert response["headers"]["x-next"]["schema"]["type"] == "string"
  assert response["content"]["x-world/x-vrml"]["schema"]["type"] == "string"
