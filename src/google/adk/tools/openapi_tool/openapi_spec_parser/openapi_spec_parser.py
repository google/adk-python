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

from __future__ import annotations

import copy
import logging
import re
from typing import Any
from typing import cast
from typing import Literal
from urllib.parse import urljoin
from urllib.parse import urlparse

from fastapi.openapi.models import Operation
from pydantic import BaseModel

from ....auth.auth_credential import AuthCredential
from ....auth.auth_schemes import AuthScheme
from ..._gemini_schema_util import _resolve_json_pointer
from ..._gemini_schema_util import _to_snake_case
from ..common.common import ApiParameter
from .operation_parser import _required_scheme_name
from .operation_parser import OperationParser

# Valid JSON Schema types as per OpenAPI 3.0/3.1 specification.
#
# These are the only types accepted by Pydantic 2.11+ for Schema.type.
_VALID_SCHEMA_TYPES: frozenset[str] = frozenset({
    "array",
    "boolean",
    "integer",
    "null",
    "number",
    "object",
    "string",
})

_SCHEMA_CONTAINER_KEYS: frozenset[str] = frozenset({"schema", "schemas"})
_SCHEMA_MAP_KEYS: frozenset[str] = frozenset({
    "$defs",
    "definitions",
    "dependentSchemas",
    "patternProperties",
    "properties",
})
_SCHEMA_LIST_KEYS: frozenset[str] = frozenset({
    "allOf",
    "anyOf",
    "oneOf",
    "prefixItems",
})
_NESTED_SCHEMA_KEYS: frozenset[str] = frozenset({
    "additionalItems",
    "additionalProperties",
    "contains",
    "contentSchema",
    "else",
    "if",
    "items",
    "not",
    "propertyNames",
    "then",
    "unevaluatedItems",
    "unevaluatedProperties",
})

_INSTANCE_VALUE_KEYS: frozenset[str] = frozenset({"example", "examples"})
_NAMED_MAP_KEYS: frozenset[str] = frozenset({
    "callbacks",
    "content",
    "encoding",
    "headers",
    "links",
    "parameters",
    "pathItems",
    "requestBodies",
    "responses",
    "webhooks",
})

_SchemaPosition = Literal[
    "other", "schema", "schema_map", "schema_list", "name_map", "value"
]


logger = logging.getLogger("google_adk." + __name__)


def _server_url(url: str, variables: object) -> str:
  """Returns a server URL with each variable set to its default.

  A server URL such as ``https://{region}.example.com`` is a template, and
  OpenAPI requires the default value to be used when no other is supplied.
  A placeholder that has no variable, or whose variable is not an object with
  a non-null ``default``, is left as is and a warning is logged, since requests
  to that URL will fail.
  """
  if not isinstance(variables, dict):
    variables = {}

  def _default(match: re.Match[str]) -> str:
    name = match.group(1)
    variable = variables.get(name)
    default = variable.get("default") if isinstance(variable, dict) else None
    if default is not None:
      return str(default)
    if variable is None:
      reason = "no server variable defines it"
    elif not isinstance(variable, dict):
      reason = "its server variable is not an object"
    else:
      reason = "its server variable has no default"
    logger.warning(
        "Cannot fill placeholder %r in server URL %r: %s. Requests will be"
        " sent to the URL with the placeholder unfilled.",
        match.group(0),
        url,
        reason,
    )
    return match.group(0)

  return re.sub(r"\{([^{}]+)\}", _default, url)


def _first_server_url(servers: object) -> str | None:
  """Returns the first server's URL with known defaults filled, or None."""
  if not isinstance(servers, list) or not servers:
    return None
  if not isinstance(servers[0], dict):
    return None
  url: object = servers[0].get("url")
  if not isinstance(url, str) or not url:
    return None
  return _server_url(url, servers[0].get("variables"))


def _resolve_server_url(servers: object, enclosing_url: str) -> str:
  """Returns the first server URL, resolved against the enclosing URL."""
  url = _first_server_url(servers)
  if url is None:
    return enclosing_url
  try:
    resolved_url = urljoin(enclosing_url, url)
    enclosing_scheme = urlparse(enclosing_url).scheme
    resolved_scheme = urlparse(resolved_url).scheme
  except ValueError:
    return enclosing_url
  if enclosing_scheme == "https" and resolved_scheme != "https":
    return enclosing_url
  return resolved_url


class OperationEndpoint(BaseModel):
  base_url: str
  path: str
  method: str


class ParsedOperation(BaseModel):
  name: str
  description: str
  endpoint: OperationEndpoint
  operation: Operation
  parameters: list[ApiParameter]
  return_value: ApiParameter
  auth_scheme: AuthScheme | None = None
  auth_credential: AuthCredential | None = None
  additional_context: Any | None = None


class OpenApiSpecParser:
  """Generates Python code, JSON schema, and callables for an OpenAPI operation.

  This class takes an OpenApiOperation object and provides methods to generate:
  1. A string representation of a Python function that handles the operation.
  2. A JSON schema representing the input parameters of the operation.
  3. A callable Python object (a function) that can execute the operation.
  """

  def __init__(self, *, preserve_property_names: bool = False):
    """Initializes the OpenApiSpecParser.

    Args:
        preserve_property_names: If True, preserve the original property names
          from the OpenAPI spec instead of converting them to snake_case.
    """
    self._preserve_property_names = preserve_property_names

  def parse(self, openapi_spec_dict: dict[str, Any]) -> list[ParsedOperation]:
    """Extracts an OpenAPI spec dict into a list of ParsedOperation objects.

    ParsedOperation objects are further used for generating RestApiTool.

    Args:
        openapi_spec_dict: A dictionary representing the OpenAPI specification.

    Returns:
        A list of ParsedOperation objects.
    """

    openapi_spec_dict = self._resolve_references(openapi_spec_dict)
    openapi_spec_dict = self._sanitize_schema_types(openapi_spec_dict)
    operations = self._collect_operations(openapi_spec_dict)
    return operations

  def _sanitize_schema_types(
      self, openapi_spec: dict[str, Any]
  ) -> dict[str, Any]:
    """Recursively sanitizes schema types in an OpenAPI specification.

    Pydantic 2.11+ strictly validates that schema types are one of:
    'array', 'boolean', 'integer', 'null', 'number', 'object', 'string'.

    External APIs (like Google Integration Connectors) may return schemas
    with non-standard types like 'Any'. This method removes or converts
    such invalid types to ensure compatibility.

    Args:
        openapi_spec: A dictionary representing the OpenAPI specification.

    Returns:
        A dictionary with invalid schema types removed or sanitized.
    """
    openapi_spec = copy.deepcopy(openapi_spec)

    def sanitize_type_field(schema_dict: dict[str, Any]) -> None:
      if "type" not in schema_dict:
        return

      type_value = schema_dict["type"]
      if isinstance(type_value, str):
        normalized_type = type_value.lower()
        if normalized_type in _VALID_SCHEMA_TYPES:
          schema_dict["type"] = normalized_type
          return

        del schema_dict["type"]
        return

      if isinstance(type_value, list):
        valid_types = []
        for entry in type_value:
          if not isinstance(entry, str):
            continue

          normalized_entry = entry.lower()
          if normalized_entry not in _VALID_SCHEMA_TYPES:
            continue

          if normalized_entry not in valid_types:
            valid_types.append(normalized_entry)

        if valid_types:
          schema_dict["type"] = valid_types
        else:
          del schema_dict["type"]

    def sanitize_recursive(obj: Any, *, position: _SchemaPosition) -> Any:
      # Keywords such as default, enum and examples hold instance data.
      if position == "value":
        return obj
      if isinstance(obj, dict):
        if position == "schema":
          sanitize_type_field(obj)

        for key, value in obj.items():
          child_position: _SchemaPosition = (
              "value" if position == "schema" else "other"
          )
          if position == "schema_map":
            child_position = "schema"
          elif position == "schema":
            if key in _NESTED_SCHEMA_KEYS:
              child_position = "schema"
            elif key in _SCHEMA_MAP_KEYS:
              child_position = "schema_map"
            elif key in _SCHEMA_LIST_KEYS:
              child_position = "schema_list"
          elif position == "name_map":
            # Keys here are user-chosen names, such as a header named "x-next".
            child_position = "other"
          elif key in _SCHEMA_CONTAINER_KEYS:
            child_position = "schema" if key == "schema" else "schema_map"
          elif key in _INSTANCE_VALUE_KEYS or (
              isinstance(key, str) and key.startswith("x-")
          ):
            child_position = "value"
          elif key in _NAMED_MAP_KEYS:
            child_position = "name_map"
          obj[key] = sanitize_recursive(value, position=child_position)
        return obj
      elif isinstance(obj, list):
        list_position: _SchemaPosition = (
            "schema" if position == "schema_list" else "other"
        )
        return [
            sanitize_recursive(item, position=list_position) for item in obj
        ]
      else:
        return obj

    sanitize_recursive(openapi_spec, position="other")
    return openapi_spec

  def _collect_operations(
      self, openapi_spec: dict[str, Any]
  ) -> list[ParsedOperation]:
    """Collects operations from an OpenAPI spec."""
    operations = []

    # Taking first server url, or default to empty string if not present
    root_base_url = _first_server_url(openapi_spec.get("servers")) or ""

    # Get global security scheme (if any).
    global_scheme_name = _required_scheme_name(openapi_spec.get("security"))

    auth_schemes = openapi_spec.get("components", {}).get("securitySchemes", {})

    for path, path_item in openapi_spec.get("paths", {}).items():
      if path_item is None:
        continue

      # Path-level servers override the root servers for this path.
      path_base_url = _resolve_server_url(
          path_item.get("servers"), root_base_url
      )

      for method in (
          "get",
          "post",
          "put",
          "delete",
          "patch",
          "head",
          "options",
          "trace",
      ):
        operation_dict = path_item.get(method)
        if operation_dict is None:
          continue

        # Append path-level parameters. An operation-level parameter with the
        # same name and location overrides the path-level one, so appending
        # both would ask the model for the same value twice.
        operation_parameters = operation_dict.get("parameters", [])
        overridden = {
            (parameter["name"], parameter.get("in"))
            for parameter in operation_parameters
            if isinstance(parameter, dict) and "name" in parameter
        }
        operation_dict["parameters"] = operation_parameters + [
            parameter
            for parameter in path_item.get("parameters", [])
            if not isinstance(parameter, dict)
            or (parameter.get("name"), parameter.get("in")) not in overridden
        ]

        # If operation ID is missing, assign an operation id based on path
        # and method
        if "operationId" not in operation_dict:
          temp_id = _to_snake_case(f"{path}_{method}")
          operation_dict["operationId"] = temp_id

        # Operation-level servers override the path and root servers.
        base_url = _resolve_server_url(
            operation_dict.get("servers"), path_base_url
        )

        url = OperationEndpoint(base_url=base_url, path=path, method=method)
        operation = Operation.model_validate(operation_dict)
        operation_parser = OperationParser(
            operation,
            preserve_property_names=self._preserve_property_names,
        )

        # Check for operation-specific auth scheme. An operation that declares
        # security of its own overrides the global requirement, including when
        # it declares that no auth is needed.
        auth_scheme_name = operation_parser.get_auth_scheme_name()
        if not auth_scheme_name and operation.security is None:
          auth_scheme_name = global_scheme_name
        auth_scheme = (
            auth_schemes.get(auth_scheme_name) if auth_scheme_name else None
        )

        parsed_op = ParsedOperation(
            name=operation_parser.get_function_name(),
            description=operation.description or operation.summary or "",
            endpoint=url,
            operation=operation,
            parameters=operation_parser.get_parameters(),
            return_value=operation_parser.get_return_value(),
            auth_scheme=auth_scheme,
            auth_credential=None,  # Placeholder
            additional_context={},
        )
        operations.append(parsed_op)

    return operations

  def _resolve_references(self, openapi_spec: dict[str, Any]) -> dict[str, Any]:
    """Recursively resolves all $ref references in an OpenAPI specification.

    Handles circular references correctly.

    Args:
        openapi_spec: A dictionary representing the OpenAPI specification.

    Returns:
        A dictionary representing the OpenAPI specification with all references
        resolved.
    """

    openapi_spec = copy.deepcopy(openapi_spec)  # Work on a copy
    resolved_cache: dict[str, object] = {}  # Cache resolved references

    def resolve_ref(ref_string: str, current_doc: dict[str, Any]) -> object:
      """Resolves a single $ref string."""
      if ref_string.split("/")[0] != "#":
        raise ValueError(f"External references not supported: {ref_string}")
      # A JSON Pointer escapes "/" and "~" in keys as "~1" and "~0" (RFC 6901),
      # as in a ref into `paths`, and indexes arrays by position.
      resolved = _resolve_json_pointer(ref_string, current_doc)
      if resolved is not None:
        return resolved
      # Some specs use keys verbatim in refs without escaping them (e.g. a
      # schema named "My%20Schema"), so fall back to an unescaped lookup.
      current = current_doc
      for part in ref_string.split("/")[1:]:
        if not isinstance(current, dict) or part not in current:
          return None
        current = current[part]
      return current

    def recursive_resolve(
        obj: object,
        current_doc: dict[str, Any],
        seen_refs: set[str] | None = None,
    ) -> object:
      """Recursively resolves references, handling circularity.

      Args:
          obj: The object to traverse.
          current_doc:  Document to search for refs.
          seen_refs: A set to track already-visited references (for circularity
            detection).

      Returns:
          The resolved object.
      """
      if seen_refs is None:
        seen_refs = set()  # Initialize the set if it's the first call

      if isinstance(obj, dict):
        if "$ref" in obj and isinstance(obj["$ref"], str):
          ref_string = obj["$ref"]

          # Check for circularity
          if ref_string in seen_refs and ref_string not in resolved_cache:
            # Circular reference detected! Return a *copy* of the object,
            # but *without* the $ref.  This breaks the cycle while
            # still maintaining the overall structure.
            return {k: v for k, v in obj.items() if k != "$ref"}

          seen_refs.add(ref_string)  # Add the reference to the set

          # Check if we have a cached resolved value
          if ref_string in resolved_cache:
            return copy.deepcopy(resolved_cache[ref_string])

          resolved_value = resolve_ref(ref_string, current_doc)
          if resolved_value is not None:
            # Recursively resolve the *resolved* value,
            # passing along the 'seen_refs' set
            resolved_value = recursive_resolve(
                resolved_value, current_doc, seen_refs
            )
            resolved_cache[ref_string] = resolved_value
            return copy.deepcopy(resolved_value)  # return the cached result
          else:
            return obj  # return original if no resolved value.

        else:
          new_dict: dict[object, object] = {}
          for key, value in obj.items():
            new_dict[key] = recursive_resolve(value, current_doc, seen_refs)
          return new_dict

      elif isinstance(obj, list):
        return [recursive_resolve(item, current_doc, seen_refs) for item in obj]
      else:
        return obj

    # An OpenAPI document's root is an object and is never itself a $ref.
    return cast(dict[str, Any], recursive_resolve(openapi_spec, openapi_spec))
