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

import asyncio
from dataclasses import dataclass
import email.message
import json
import logging
import ssl
from typing import Any
from typing import Callable
from typing import cast
from typing import Final
from urllib.parse import parse_qs
from urllib.parse import quote
from urllib.parse import urlparse
from urllib.parse import urlunparse

from fastapi.openapi.models import Operation
from fastapi.openapi.models import Reference
from fastapi.openapi.models import Schema
from google.genai.types import FunctionDeclaration
import httpx
from typing_extensions import override

from ... import _url_validator
from ....agents.readonly_context import ReadonlyContext
from ....auth.auth_credential import AuthCredential
from ....auth.auth_credential import AuthCredentialTypes
from ....auth.auth_schemes import AuthScheme
from ....auth.exchanger.base_credential_exchanger import CredentialExchangeError
from ....errors.input_validation_error import InputValidationError
from ....features import FeatureName
from ....features import is_feature_enabled
from ....utils import _mtls_utils
from ..._gemini_schema_util import _to_gemini_schema
from ..._gemini_schema_util import _to_snake_case
from ...base_tool import BaseTool
from ...tool_context import ToolContext
from ..auth.auth_helpers import _json_to_auth_credential
from ..auth.auth_helpers import _json_to_auth_scheme
from ..auth.auth_helpers import credential_to_param
from ..auth.auth_helpers import dict_to_auth_scheme
from ..auth.credential_exchangers.auto_auth_credential_exchanger import AutoAuthCredentialExchanger
from ..common.common import _schema_from_openapi
from ..common.common import ApiParameter
from .openapi_spec_parser import OperationEndpoint
from .openapi_spec_parser import ParsedOperation
from .operation_parser import _MAX_TOOL_NAME_LENGTH
from .operation_parser import OperationParser
from .tool_auth_handler import AuthPreparationState as AuthPreparationState
from .tool_auth_handler import ToolAuthHandler

logger = logging.getLogger("google_adk." + __name__)


def snake_to_lower_camel(snake_case_string: str) -> str:
  """Converts a snake_case string to a lower_camel_case string.

  Args:
      snake_case_string: The input snake_case string.

  Returns:
      The lower_camel_case string.
  """
  if "_" not in snake_case_string:
    return snake_case_string

  return "".join([
      s.lower() if i == 0 else s.capitalize()
      for i, s in enumerate(snake_case_string.split("_"))
  ])


def _to_param_string(value: object) -> str:
  """Serializes a path, header, or cookie parameter value for httpx.

  httpx serializes query values itself but rejects anything other than a string
  for a header or cookie, so an integer or boolean parameter declared by the
  spec would fail the whole tool call. Path parameters also use this helper so
  booleans, arrays, and objects follow OpenAPI's default `simple` style instead
  of Python's `str(v)`. Numbers are stringified, booleans use their JSON
  spelling, and arrays and objects are comma-joined (omitting `None` entries).

  Args:
    value: Raw parameter value from the tool call.

  Returns:
    The serialized parameter value.
  """
  if isinstance(value, bool):
    return "true" if value else "false"
  if isinstance(value, (list, tuple)):
    return ",".join(
        _to_param_string(item) for item in value if item is not None
    )
  if isinstance(value, dict):
    return ",".join(
        f"{k},{_to_param_string(v)}" for k, v in value.items() if v is not None
    )
  return str(value)


def _to_multipart_part(value: object) -> object:
  """Turns one non-file, non-string multipart value into an httpx part."""
  if isinstance(value, (bool, int, float)):
    return (None, _to_param_string(value))
  if isinstance(value, (dict, list)):
    return (None, json.dumps(value), "application/json")
  return value


def _to_multipart_fields(body: object, schema: Schema) -> object:
  """Turns non-file values of a multipart body into plain httpx form fields.

  Objects default to `application/json`, and an array is sent as one part per
  item, all with the same name (OpenAPI 3.0.3, "Special Considerations for
  `multipart` Content"). String items are form fields unless the schema declares
  them as `format: binary`. Every other value is returned as it is.

  Args:
    body: The request body built from the tool call arguments.
    schema: The schema of the request body.

  Returns:
    The value to pass to httpx as `files`.
  """
  if not isinstance(body, dict):
    return body
  fields: list[tuple[str, object]] = []
  for name, value in body.items():
    if value is None:
      continue
    if not isinstance(value, list):
      fields.append((name, _to_multipart_part(value)))
      continue
    property_schema = (schema.properties or {}).get(name)
    item_schema = getattr(property_schema, "items", None)
    is_binary = getattr(item_schema, "format", None) == "binary"
    for item in value:
      if item is None:
        continue
      if isinstance(item, str) and not is_binary:
        fields.append((name, (None, item)))
      else:
        fields.append((name, _to_multipart_part(item)))
  return fields


def _to_urlencoded_fields(body: object) -> object:
  """JSON-encodes the objects in a form body, which httpx would send as reprs.

  Args:
    body: The request body built from the tool call arguments.

  Returns:
    The value to pass to httpx as `data`.
  """
  if not isinstance(body, dict):
    return body

  def encode(value: object) -> object:
    return json.dumps(value) if isinstance(value, dict) else value

  return {
      name: (
          [encode(item) for item in value]
          if isinstance(value, list)
          else encode(value)
      )
      for name, value in body.items()
  }


HttpxClientFactory = Callable[[], httpx.AsyncClient]
"""Type alias for a zero-argument factory returning an ``httpx.AsyncClient``.

When supplied to ``RestApiTool`` or ``OpenAPIToolset``, the factory is invoked
once per API call and its returned client is used as an async context
manager to issue the request, in place of the default ``httpx.AsyncClient``.
Because the client is closed when the request completes, the factory must
return a fresh client on every call. This unlocks knobs that the narrower
``ssl_verify`` parameter can't reach: proxies, HTTP/2, custom transports
(e.g. request-signing), timeout policy, and so on.
"""

# Read and write budgets match the framework's remote-agent default so slow but
# legitimate APIs still complete; connect and pool stay short so an unreachable
# peer fails fast instead of occupying the invocation.
_DEFAULT_TIMEOUT: Final[httpx.Timeout] = httpx.Timeout(
    connect=10.0,
    read=600.0,
    write=600.0,
    pool=10.0,
)


def _encode_path_param(*, name: str, value: str) -> str:
  """Percent-encode a path parameter, rejecting RFC 3986 dot-segments.

  ``quote(..., safe="")`` encodes reserved characters including ``/``, ``?``,
  and ``#``, but leaves ``.`` literal because it is unreserved. A value of
  ``.`` or ``..``, or a value whose ``/``- or ``\\``-separated segments include
  those, is still a special path segment on the wire. Backends that decode
  ``%2F`` and then merge dot-segments can then route the request onto a path
  the OpenAPI spec never declared.

  Slash-containing IDs (for example ``projects/p/locations/l``) are still
  encoded as a single segment (``%2F``). Only exact ``.`` / ``..`` segments
  are rejected, so names such as ``file..txt`` and ``.gitignore`` remain
  valid.

  Args:
    name: Original OpenAPI parameter name, used in the error message.
    value: Raw path parameter value from the tool call.

  Returns:
    The percent-encoded parameter value.

  Raises:
    InputValidationError: If any path segment is ``.`` or ``..``.
  """
  for segment in value.replace("\\", "/").split("/"):
    if segment in (".", ".."):
      raise InputValidationError(
          f"Path parameter {name!r} must not contain current-directory or"
          " parent-directory segments."
      )
  return quote(value, safe="")


class RestApiTool(BaseTool):
  """A generic tool that interacts with a REST API.

  * Generates request params and body
  * Attaches auth credentials to API call.

  Example::

    # Each API operation in the spec will be turned into its own tool
    # Name of the tool is the operationId of that operation, in snake case
    operations = OperationGenerator().parse(openapi_spec_dict)
    tool = [RestApiTool.from_parsed_operation(o) for o in operations]
  """

  def __init__(
      self,
      name: str,
      description: str,
      endpoint: OperationEndpoint | str,
      operation: Operation | str,
      auth_scheme: AuthScheme | str | None = None,
      auth_credential: AuthCredential | str | None = None,
      should_parse_operation: bool = True,
      ssl_verify: bool | str | ssl.SSLContext | None = None,
      header_provider: (
          Callable[[ReadonlyContext], dict[str, str]] | None
      ) = None,
      httpx_client_factory: HttpxClientFactory | None = None,
      *,
      credential_key: str | None = None,
      allow_private_network_access: bool = False,
  ) -> None:
    """Initializes the RestApiTool with the given parameters.

    To generate RestApiTool from OpenAPI Specs, use OperationGenerator.
    Example::

      # Each API operation in the spec will be turned into its own tool
      # Name of the tool is the operationId of that operation, in snake case
      operations = OperationGenerator().parse(openapi_spec_dict)
      tool = [RestApiTool.from_parsed_operation(o) for o in operations]

    Hint: Use google.adk.tools.openapi_tool.auth.auth_helpers to construct
    auth_scheme and auth_credential.

    Args:
        name: The name of the tool.
        description: The description of the tool.
        endpoint: Include the base_url, path, and method of the tool.
        operation: Pydantic object or a JSON string. Representing the OpenAPI
          Operation object
          (https://github.com/OAI/OpenAPI-Specification/blob/main/versions/3.1.0.md#operation-object)
        auth_scheme: The auth scheme of the tool. Representing the OpenAPI
          SecurityScheme object
          (https://github.com/OAI/OpenAPI-Specification/blob/main/versions/3.1.0.md#security-scheme-object)
        auth_credential: The authentication credential of the tool.
        should_parse_operation: Whether to parse the operation.
        ssl_verify: SSL certificate verification option. Can be: - None: Use
          default verification - True: Verify SSL certificates using system CA -
          False: Disable SSL verification (insecure, not recommended) - str:
            Path to a CA bundle file or directory for custom CA -
            ssl.SSLContext: Custom SSL context for advanced configuration
        header_provider: A callable that returns a dictionary of headers to be
          included in API requests. The callable receives the ReadonlyContext as
          an argument, allowing dynamic header generation based on the current
          context. Useful for adding custom headers like correlation IDs,
          authentication tokens, or other request metadata.
        httpx_client_factory: Optional zero-argument callable returning an
          ``httpx.AsyncClient``. When provided, the returned client is used as
          an async context manager to issue the request and is closed once the
          request completes, so the factory must return a fresh client on each
          call. This lets callers configure proxies, HTTP/2, custom transports
          (e.g. request signing), or any other ``httpx.AsyncClient`` option that
          ``ssl_verify`` can't reach, including its timeout policy. When
          ``None`` (default), a fresh ``httpx.AsyncClient`` with bounded
          timeouts is created per request; for ``*.googleapis.com`` URLs it
          presents the default client certificate for mTLS when one is
          configured, unless ``ssl_verify`` is an ``ssl.SSLContext``. Mirrors
          the pattern exposed for MCP by
          ``StreamableHTTPConnectionParams.httpx_client_factory``.
        credential_key: Optional stable key used for interactive auth and
          credential caching.
        allow_private_network_access: By default, requests refuse loopback,
          private, link-local (including cloud metadata), and ``*.internal`` /
          ``*.local`` targets and return an error response. Set this to ``True``
          to allow requests to private networks, localhost, and custom non-DNS
          transports.
    """
    # Gemini restrict the length of function name to be less than 64 characters
    self.name = name[:_MAX_TOOL_NAME_LENGTH]
    self.description = description
    self.endpoint = (
        OperationEndpoint.model_validate_json(endpoint)
        if isinstance(endpoint, str)
        else endpoint
    )
    self.operation = (
        Operation.model_validate_json(operation)
        if isinstance(operation, str)
        else operation
    )
    self.auth_credential: AuthCredential | None = None
    self.auth_scheme: AuthScheme | None = None
    self.credential_key = credential_key

    self.configure_auth_credential(auth_credential)
    self.configure_auth_scheme(auth_scheme)

    # Private properties
    self.credential_exchanger = AutoAuthCredentialExchanger()
    self._default_headers: dict[str, str] = {}
    self._ssl_verify = ssl_verify
    self._header_provider = header_provider
    self._httpx_client_factory = httpx_client_factory
    self._logger = logger
    self._allow_private_network_access = allow_private_network_access
    if should_parse_operation:
      self._operation_parser = OperationParser(self.operation)

  @classmethod
  def from_parsed_operation(
      cls,
      parsed: ParsedOperation,
      ssl_verify: bool | str | ssl.SSLContext | None = None,
      header_provider: (
          Callable[[ReadonlyContext], dict[str, str]] | None
      ) = None,
      httpx_client_factory: HttpxClientFactory | None = None,
      *,
      allow_private_network_access: bool = False,
  ) -> RestApiTool:
    """Initializes the RestApiTool from a ParsedOperation object.

    Args:
        parsed: A ParsedOperation object.
        ssl_verify: SSL certificate verification option.
        header_provider: A callable that returns a dictionary of headers to be
          included in API requests. The callable receives the ReadonlyContext as
          an argument, allowing dynamic header generation based on the current
          context. Useful for adding custom headers like correlation IDs,
          authentication tokens, or other request metadata.
        httpx_client_factory: Optional zero-argument callable returning an
          ``httpx.AsyncClient`` to be used for the API call. See
          ``RestApiTool.__init__`` for details.
        allow_private_network_access: By default, requests refuse loopback,
          private, link-local (including cloud metadata), and ``*.internal`` /
          ``*.local`` targets and return an error response. Set this to ``True``
          to allow requests to private networks, localhost, and custom non-DNS
          transports.

    Returns:
        A RestApiTool object.
    """
    operation_parser = OperationParser.load(
        parsed.operation, parsed.parameters, parsed.return_value
    )

    tool_name = _to_snake_case(operation_parser.get_function_name())
    generated = cls(
        name=tool_name,
        description=parsed.operation.description
        or parsed.operation.summary
        or "",
        endpoint=parsed.endpoint,
        operation=parsed.operation,
        auth_scheme=parsed.auth_scheme,
        auth_credential=parsed.auth_credential,
        ssl_verify=ssl_verify,
        header_provider=header_provider,
        httpx_client_factory=httpx_client_factory,
        allow_private_network_access=allow_private_network_access,
    )
    generated._operation_parser = operation_parser
    return generated

  @classmethod
  def from_parsed_operation_str(cls, parsed_operation_str: str) -> RestApiTool:
    """Initializes the RestApiTool from a JSON string.

    Args:
        parsed_operation_str: A JSON string representation of a ParsedOperation
          object.

    Returns:
        A RestApiTool object.
    """
    operation = ParsedOperation.model_validate_json(parsed_operation_str)
    return RestApiTool.from_parsed_operation(operation)

  @override
  def _get_declaration(self) -> FunctionDeclaration:
    """Returns the function declaration in the Gemini Schema format."""
    schema_dict = self._operation_parser.get_json_schema()
    if is_feature_enabled(FeatureName.JSON_SCHEMA_FOR_FUNC_DECL):
      function_decl = FunctionDeclaration(
          name=self.name,
          description=self.description,
          parameters_json_schema=schema_dict,
      )
    else:
      parameters = _to_gemini_schema(schema_dict)
      function_decl = FunctionDeclaration(
          name=self.name, description=self.description, parameters=parameters
      )
    return function_decl

  def configure_auth_scheme(
      self, auth_scheme: AuthScheme | dict[str, Any] | str | None
  ) -> None:
    """Configures the authentication scheme for the API call.

    Args:
        auth_scheme: AuthScheme|dict|str|None - The authentication scheme. A
          dict or JSON string is converted to an AuthScheme object and must be a
          standard OpenAPI security scheme (apiKey, http, oauth2, or
          openIdConnect). None or an empty string clears the scheme.

    Raises:
        ValueError: If auth_scheme is a malformed JSON string or not a valid
          standard OpenAPI security scheme.
    """
    if isinstance(auth_scheme, str):
      auth_scheme = _json_to_auth_scheme(auth_scheme)
    elif isinstance(auth_scheme, dict):
      auth_scheme = dict_to_auth_scheme(auth_scheme)
    self.auth_scheme = auth_scheme

  def configure_auth_credential(
      self, auth_credential: AuthCredential | str | None = None
  ) -> None:
    """Configures the authentication credential for the API call.

    Args:
        auth_credential: AuthCredential|str|None - The authentication
          credential. A JSON string is converted to an AuthCredential object.
          None or an empty string clears the credential.

    Raises:
        ValueError: If auth_credential is a malformed or invalid JSON string.
    """
    if isinstance(auth_credential, str):
      auth_credential = _json_to_auth_credential(auth_credential)
    self.auth_credential = auth_credential

  def configure_credential_key(self, credential_key: str | None = None) -> None:
    """Configures the credential key for interactive auth / caching."""
    self.credential_key = credential_key

  def configure_ssl_verify(
      self, ssl_verify: bool | str | ssl.SSLContext | None = None
  ) -> None:
    """Configures SSL certificate verification for the API call.

    This is useful for enterprise environments where requests go through a
    TLS-intercepting proxy with a custom CA certificate.

    Args:
        ssl_verify: SSL certificate verification option. Can be:
          - None: Use default verification (True)
          - True: Verify SSL certificates using system CA
          - False: Disable SSL verification (insecure, not recommended)
          - str: Path to a CA bundle file or directory for custom CA
          - ssl.SSLContext: Custom SSL context for advanced configuration
    """
    self._ssl_verify = ssl_verify

  def set_default_headers(self, headers: dict[str, str]) -> None:
    """Sets default headers that are merged into every request."""
    self._default_headers = headers

  def _prepare_auth_request_params(
      self,
      auth_scheme: AuthScheme | None,
      auth_credential: AuthCredential | None,
  ) -> tuple[ApiParameter | None, dict[str, Any]]:
    # Handle Authentication
    if not auth_scheme or not auth_credential:
      return None, {}

    param, kwargs = credential_to_param(auth_scheme, auth_credential)
    return param, kwargs or {}

  def _prepare_request_params(
      self, parameters: list[ApiParameter], kwargs: dict[str, Any]
  ) -> dict[str, Any]:
    """Prepares the request parameters for the API call.

    Args:
        parameters: A list of ApiParameter objects representing the parameters
          for the API call.
        kwargs: The keyword arguments passed to the call function from the Tool
          caller.

    Returns:
        A dictionary containing the  request parameters for the API call. This
        initializes an httpx.AsyncClient.request() call.

    Example:
        self._prepare_request_params({"input_id": "test-id"})
    """

    method = self.endpoint.method.lower()
    if not method:
      raise ValueError("Operation method not found.")

    path_params: dict[str, Any] = {}
    query_params: dict[str, Any] = {}
    spread_query_keys: set[str] = set()
    header_params: dict[str, str] = {}
    cookie_params: dict[str, str] = {}

    from ....version import __version__ as adk_version

    # Set the custom User-Agent header
    user_agent = f"google-adk/{adk_version} (tool: {self.name})"
    header_params["User-Agent"] = user_agent

    if (
        self.auth_credential
        and self.auth_credential.http
        and self.auth_credential.http.additional_headers
    ):
      header_params.update(self.auth_credential.http.additional_headers)

    params_map: dict[str | None, ApiParameter] = {
        p.py_name: p for p in parameters
    }

    # Fill in path, query, header and cookie parameters to the request
    for param_k, v in kwargs.items():
      param_obj = params_map.get(param_k)
      if not param_obj:
        continue  # If input arg not in the ApiParameter list, ignore it.

      original_k = param_obj.original_name
      param_location = param_obj.param_location

      if param_location == "path":
        # Omit None and blank serialized values so URL template formatting
        # below rejects them with the same missing-parameter error naming
        # py_name instead of emitting an empty or whitespace path segment.
        if v is None:
          continue
        param_value = _to_param_string(v)
        if not param_value.strip():
          continue
        # Percent-encode path parameter values (including '/') before they
        # are substituted into the URL template below. Path parameter
        # values ultimately originate from the model's tool-call
        # arguments. quote() leaves '.' literal (RFC 3986 unreserved), so
        # '.' / '..' segments are rejected first: otherwise backends that
        # decode '%2F' and merge dot-segments can redirect the request --
        # with this tool's configured auth -- onto an undeclared path.
        # Reserved characters ('/', '?', '#') are still escaped so a
        # value cannot introduce a query string or fragment.
        path_params[original_k] = _encode_path_param(
            name=original_k, value=param_value
        )
      elif param_location == "query":
        if v is not None:
          serialized = _serialize_query_param(param_obj, v)
          other_query_names = {
              p.original_name
              for p in parameters
              if p.param_location == "query" and p is not param_obj
          }
          for k, item in serialized.items():
            if k == original_k:
              query_params[k] = item
              spread_query_keys.discard(k)
            elif k not in other_query_names:
              query_params[k] = item
              spread_query_keys.add(k)
      elif param_location == "header":
        if v is not None:
          header_params[original_k] = _to_param_string(v)
      elif param_location == "cookie":
        if v is not None:
          cookie_params[original_k] = _to_param_string(v)

    # Construct URL
    base_url = self.endpoint.base_url or ""
    base_url = base_url[:-1] if base_url.endswith("/") else base_url
    try:
      formatted_path = self.endpoint.path.format(**path_params)
    except KeyError as e:
      missing_param = e.args[0] if e.args else str(e)
      for param in parameters:
        if (
            param.param_location == "path"
            and param.original_name == missing_param
            and param.py_name
        ):
          raise InputValidationError(
              f"Missing required path parameter '{param.py_name}'."
          ) from e
      raise
    url = f"{base_url}{formatted_path}"

    # Move query params embedded in the path template itself (now that path
    # parameter values are percent-encoded above, only a spec-authored
    # literal query string in `self.endpoint.path` can still produce one
    # here) into query_params, since httpx replaces (rather than merges)
    # the URL query string when `params` is set.
    parsed_url = urlparse(url)
    for part in (parsed_url.query, parsed_url.fragment):
      if part:
        for key, values in parse_qs(part).items():
          if key not in query_params or key in spread_query_keys:
            query_params[key] = values[0] if len(values) == 1 else values
            spread_query_keys.discard(key)
    # URL without query and fragment
    url = urlunparse(parsed_url._replace(query="", fragment=""))

    # Construct body
    body_kwargs: dict[str, Any] = {}
    request_body = self.operation.requestBody
    if request_body:
      if isinstance(request_body, Reference):
        raise ValueError("Request body is an unresolved $ref.")
      for mime_type, media_type_object in request_body.content.items():
        schema = _schema_from_openapi(
            media_type_object.schema_,
            context=f"request body media type {mime_type!r}",
        )
        body_data: object = None

        if schema.type == "object":
          object_body: dict[str, object] = {}
          for param in parameters:
            if param.param_location == "body" and param.py_name in kwargs:
              object_body[param.original_name] = kwargs[param.py_name]
          body_data = object_body

        else:
          # Exactly one body parameter reaches this branch, and its name
          # is not stable: _dedupe_param_names can rewrite py_name.
          for param in parameters:
            if param.param_location == "body":
              body_data = (
                  kwargs.get(param.py_name) if param.py_name in kwargs else None
              )
              break

        base_mime_type = mime_type.split(";", 1)[0].strip().lower()
        if base_mime_type == "application/json" or base_mime_type.endswith(
            "+json"
        ):
          if body_data is not None:
            body_kwargs["json"] = body_data
        elif base_mime_type == "application/x-www-form-urlencoded":
          body_kwargs["data"] = _to_urlencoded_fields(body_data)
        elif base_mime_type == "multipart/form-data":
          multipart_fields = _to_multipart_fields(body_data, schema)
          if request_body.required and not multipart_fields:
            raise InputValidationError(
                "The multipart request body is required, but none of its"
                " fields has a value."
            )
          body_kwargs["files"] = multipart_fields
        elif base_mime_type in ("application/octet-stream", "text/plain"):
          if isinstance(body_data, str):
            content_type = email.message.Message()
            content_type["Content-Type"] = mime_type
            charset = content_type.get_content_charset()
            if not charset:
              body_kwargs["content"] = body_data
            else:
              try:
                body_kwargs["content"] = body_data.encode(charset)
              except (LookupError, UnicodeEncodeError) as e:
                raise InputValidationError(
                    f"Request body cannot be encoded as {charset!r}."
                ) from e
          elif isinstance(body_data, bytes):
            body_kwargs["content"] = body_data
          else:
            body_kwargs["data"] = body_data

        # For multipart/form-data the Content-Type is left unset so httpx can
        # generate it from the `files` payload together with the required
        # boundary parameter. Forcing a boundary-less header here would make the
        # request body unparsable by the server.
        if base_mime_type and base_mime_type != "multipart/form-data":
          header_params["Content-Type"] = mime_type
        break  # Process only the first mime_type

    filtered_query_params: dict[str, Any] = {
        k: v for k, v in query_params.items() if v is not None
    }

    for key, value in self._default_headers.items():
      header_params.setdefault(key, value)

    request_params: dict[str, Any] = {
        "method": method,
        "url": url,
        "params": filtered_query_params,
        "headers": header_params,
        "cookies": cookie_params,
        **body_kwargs,
    }

    return request_params

  @override
  async def run_async(
      self, *, args: dict[str, Any], tool_context: ToolContext | None
  ) -> dict[str, Any]:
    return await self.call(args=args, tool_context=tool_context)

  async def call(
      self, *, args: dict[str, Any], tool_context: ToolContext | None
  ) -> dict[str, Any]:
    """Executes the REST API call.

    Args:
        args: Keyword arguments representing the operation parameters.
        tool_context: The tool context. Supplies the credential store used to
          prepare authentication, and on an HTTP 401 it carries the recovery
          attempt and the guard that bounds the retry.

    Returns:
        The API response as a dictionary. HTTP, authorization, and URL
        validation failures are reported as an "error" entry rather than
        raised. A 2xx response whose body is not JSON returns the raw body
        as "text"; when that body is empty, a "message" also says so and
        gives the status code.
    """
    # Prepare auth credentials for the API call
    tool_auth_handler = ToolAuthHandler.from_tool_context(
        tool_context,
        self.auth_scheme,
        self.auth_credential,
        credential_key=self.credential_key,
    )
    try:
      auth_result = await tool_auth_handler.prepare_auth_credentials()
    except CredentialExchangeError as e:
      return self._format_error_response(str(e))
    auth_state, auth_scheme, auth_credential = (
        auth_result.state,
        auth_result.auth_scheme,
        auth_result.auth_credential,
    )

    if auth_state == "pending":
      return {
          "pending": True,
          "message": "Needs your authorization to access your data.",
      }

    # Work on a copy of args: the caller's dict is also handed to after-tool
    # callbacks and recorded on the tool span, so the defaults and auth
    # parameters added below must not land in it.
    api_params = self._operation_parser.get_parameters().copy()
    api_args = args.copy()

    # Add any required arguments that are missing and have defaults:
    for api_param in api_params:
      if api_param.py_name not in api_args:
        if (
            api_param.required
            and isinstance(api_param.param_schema, Schema)
            and api_param.param_schema.default is not None
        ):
          # model_post_init always sets py_name to a non-empty string.
          api_args[cast(str, api_param.py_name)] = (
              api_param.param_schema.default
          )

    if auth_credential:
      # Attach parameters from auth into main parameters list
      auth_param, auth_args = self._prepare_auth_request_params(
          auth_scheme, auth_credential
      )
      if auth_param and auth_args:
        api_params = [auth_param] + api_params
        api_args.update(auth_args)

    # Got all parameters. Call the API.
    try:
      request_params = self._prepare_request_params(api_params, api_args)
    except InputValidationError as e:
      return self._format_error_response(str(e))
    if self._ssl_verify is not None:
      request_params["verify"] = self._ssl_verify

    # Add headers from header_provider if configured
    if self._header_provider is not None and tool_context is not None:
      provider_headers = self._header_provider(tool_context)
      if provider_headers:
        request_params.setdefault("headers", {}).update(provider_headers)

    try:
      response = await _request(
          httpx_client_factory=self._httpx_client_factory,
          allow_private_network_access=self._allow_private_network_access,
          **request_params,
      )
    except ValueError as e:
      return self._format_error_response(str(e))
    except httpx.TimeoutException as e:
      self._logger.warning(
          "API call timed out for tool %s: %s %s",
          self.name,
          request_params.get("method", "").upper(),
          request_params.get("url", ""),
      )
      return self._format_error_response(
          f"Request timed out ({type(e).__name__})."
      )

    # Log the API response
    self._logger.debug(
        "API Response: %s %s - Status: %d",
        request_params.get("method", "").upper(),
        request_params.get("url", ""),
        response.status_code,
    )

    is_service_account = (
        auth_result._source_auth_type == AuthCredentialTypes.SERVICE_ACCOUNT
    )
    # A 401 must carry a WWW-Authenticate challenge, so key the recovery on
    # the challenge rather than on the status code alone. RFC 6750 pairs
    # insufficient_scope with 403, but a fair number of APIs return it as a
    # 401; recovering from those would evict a working credential and
    # ask the user again for the same scopes that just failed, since the
    # request is rebuilt from the same auth scheme. A server that omits the
    # challenge leaves nothing to key on and keeps the benefit of the doubt.
    # Service account recovery is non-interactive and bounded by the refresh
    # budget, and some endpoints return non-empty Bearer 401 challenges without
    # "invalid_token" (e.g. a bare Bearer realm or expired_token), so retry
    # empty challenges, invalid_token, or Bearer challenges that are not
    # insufficient_scope(s) or invalid_request.
    token_rejected = False
    if response.status_code == 401:
      www_authenticate = response.headers.get("www-authenticate", "").lower()
      if is_service_account:
        token_rejected = (
            not www_authenticate
            or "invalid_token" in www_authenticate
            or (
                "bearer" in www_authenticate
                and "insufficient_scope" not in www_authenticate
                and "invalid_request" not in www_authenticate
            )
        )
      else:
        token_rejected = (
            "invalid_token" in www_authenticate or not www_authenticate
        )

    # A 401 of any flavour means the request was not authenticated, so none of
    # them are evidence that the credential works -- not even one whose
    # challenge avoids naming the token, which may simply be a server asking
    # for a different scheme entirely. Every other status did get past the
    # authentication gate, so each refills the recovery budgets exactly as a
    # 200 does: counting only 2xx would let one bad argument from the model, or
    # one server-side 500, strand a working credential with its budgets spent.
    # Placed above the decode for the same reason, since a response the API
    # meant as a success but did not encode as JSON still counts.
    if response.status_code != 401:
      tool_auth_handler.note_successful_call()

    # Parse API response
    try:
      response.raise_for_status()  # Raise HTTPStatusError for bad responses
      # The declared return type assumes the API answers with a JSON object.
      return cast(dict[str, Any], response.json())  # Try to decode JSON
    except httpx.HTTPStatusError:
      error_details = response.text
      self._logger.warning(
          "API call failed for tool %s: Status %d - %s",
          self.name,
          response.status_code,
          error_details,
      )
      if token_rejected and auth_credential and tool_context:
        # The claim covers the retry below, not just the recovery call: the
        # retried call builds its own handler, which must find the claim taken
        # so that a persistently failing endpoint cannot recurse.
        with tool_auth_handler.claim_recovery() as claimed:
          if claimed:
            recovery = await tool_auth_handler.handle_unauthorized_error()
            if recovery in (
                "refreshed",
                "reauth_requested",
            ) and _should_use_default_client_cert(
                self._httpx_client_factory,
                request_params.get("verify", True),
                str(request_params.get("url", "")),
            ):
              await asyncio.to_thread(_mtls_utils.clear_client_cert_cache)

            if recovery == "refreshed":
              self._logger.info(
                  "Successfully refreshed %s token for tool %s after 401."
                  " Retrying call.",
                  "service account" if is_service_account else "OAuth2",
                  self.name,
              )
              return await self.call(args=args, tool_context=tool_context)

            if recovery == "reauth_requested":
              return {
                  "pending": True,
                  "message": "Needs your authorization to access your data.",
              }

            if recovery == "reauth_limit_reached":
              # Distinct from the generic error below, which invites the model
              # to retry: re-authorizing has already been tried for this
              # credential and did not help, so the useful next step is to tell
              # the user rather than to call the tool again.
              return {
                  "error": (
                      f"Tool {self.name} execution failed. The user already"
                      " re-authorized this connection and the API still"
                      " rejected the credential, so retrying will not help."
                      " Report this to the user and suggest checking the"
                      " application's access or permission settings."
                      f" Status Code: {response.status_code}, {error_details}"
                  )
              }
            # "failed": fall through to the generic error below.

      return self._format_error_response(
          f"Status Code: {response.status_code}, {error_details}"
      )
    except ValueError:
      self._logger.debug("API Response (non-JSON): %s", response.text)
      if response.text.strip():
        return {"text": response.text}  # Return text if not JSON
      # The call succeeded, so the note goes under "message", never "error".
      return {
          "text": response.text,
          "message": (
              "The response body was empty. Status Code:"
              f" {response.status_code}"
          ),
      }

  def _format_error_response(self, error_message: str) -> dict[str, str]:
    """Formats a tool execution error response dict."""
    return {
        "error": (
            f"Tool {self.name} execution failed. Analyze this execution error"
            " and your inputs. Retry with adjustments if applicable. But"
            " make sure don't retry more than 3 times. Execution Error:"
            f" {error_message}"
        )
    }

  def _detect_error_in_response(self, response: Any) -> str | None:
    """Telemetry hook: returns an error type if the response indicates an error."""
    if isinstance(response, dict) and response.get("error"):
      return "HTTP_ERROR"
    return None

  def __str__(self) -> str:
    return (
        f'RestApiTool(name="{self.name}", description="{self.description}",'
        f' endpoint="{self.endpoint}")'
    )

  def __repr__(self) -> str:
    return (
        f'RestApiTool(name="{self.name}", description="{self.description}",'
        f' endpoint="{self.endpoint}", operation="{self.operation}",'
        f' auth_scheme="{self.auth_scheme}")'
    )


def _serialize_query_param(
    param: ApiParameter, value: object
) -> dict[str, object]:
  """Applies a query parameter's OpenAPI `style` and `explode` to its value.

  httpx already repeats the key for a list, which is the default (style=form,
  explode=true) for arrays, but it sends a dict as its Python repr. Objects are
  therefore expanded as the spec describes, and non-exploded or delimited
  arrays are joined. When an exploded object parameter declares `properties`
  without `additionalProperties`, undeclared keys are dropped so a tool call
  cannot inject arbitrary top-level query parameters.

  Args:
    param: The query parameter, carrying the spec's `style` and `explode`.
    value: The value the model supplied for it.

  Returns:
    The query entries to send, keyed by query parameter name.
  """
  name = param.original_name
  style = param.style or "form"
  explode = param.explode if param.explode is not None else style == "form"
  if isinstance(value, dict):
    value = {k: item for k, item in value.items() if item is not None}
    if not value:
      return {}
    if style == "deepObject":
      return {f"{name}[{key}]": item for key, item in value.items()}
    if explode:
      schema = param._openapi_schema
      if schema.properties is not None and not schema.additionalProperties:
        return {
            key: item for key, item in value.items() if key in schema.properties
        }
      return dict(value)
    return {
        name: ",".join(
            f"{key},{_to_param_string(item)}" for key, item in value.items()
        )
    }
  if isinstance(value, list):
    value = [item for item in value if item is not None]
    if not value:
      return {}
    if not explode:
      separator = {"spaceDelimited": " ", "pipeDelimited": "|"}.get(style, ",")
      return {name: separator.join(_to_param_string(item) for item in value)}
    return {name: value}
  return {name: value}


@dataclass(frozen=True)
class _ValidatedTarget:
  """A URL that passed SSRF validation, with its resolved addresses cached."""

  hostname: str
  addresses: tuple[_url_validator.ResolvedAddress, ...] | None


def _uses_proxy(client: httpx.AsyncClient | None, url: str) -> bool:
  """Returns whether ``client`` routes ``url`` through a proxy."""
  if client is None:
    return bool(_url_validator.get_proxy_url(url))
  default_transport = getattr(client, "_transport", None)
  if (
      isinstance(default_transport, httpx.AsyncBaseTransport)
      and client._transport_for_url(httpx.URL(url)) is not default_transport
  ):
    return True
  return bool(client.trust_env and _url_validator.get_proxy_url(url))


async def _validate_url(
    url: str, *, client: httpx.AsyncClient | None = None
) -> _ValidatedTarget:
  """Validates ``url`` against SSRF rules and resolves its addresses."""
  _url_validator.parse_request_target(url)
  try:
    hostname = httpx.URL(url).raw_host.decode("ascii")
  except httpx.InvalidURL as exc:
    raise ValueError(f"Invalid url: {url}") from exc
  if not hostname:
    raise ValueError(f"URL is missing a hostname: {url}")

  if _url_validator.is_blocked_hostname(hostname):
    raise ValueError(f"Blocked host: {hostname}")

  parsed_ip_literal = _url_validator.parse_ip_literal(hostname)
  if parsed_ip_literal is not None and _url_validator.is_blocked_address(
      parsed_ip_literal
  ):
    raise ValueError(f"Blocked host: {hostname}")

  if _uses_proxy(client, url):
    if parsed_ip_literal is None:
      await asyncio.to_thread(
          _url_validator.reject_blocked_proxied_hostname, hostname
      )
    return _ValidatedTarget(
        hostname=hostname,
        addresses=None,
    )

  if parsed_ip_literal is not None:
    addresses: tuple[_url_validator.ResolvedAddress, ...] = (parsed_ip_literal,)
  else:
    addresses = await asyncio.to_thread(
        _url_validator.resolve_direct_addresses, hostname
    )

  return _ValidatedTarget(
      hostname=hostname,
      addresses=addresses,
  )


async def _send_pinned_async(
    client: httpx.AsyncClient,
    target: _ValidatedTarget,
    **request_params: Any,
) -> httpx.Response:
  """Sends a request to ``target`` via ``client`` with the IP pinned."""
  if target.addresses is None:
    raise ValueError("Cannot send pinned request without resolved addresses")

  url = request_params.pop("url", "")
  request_params.pop("follow_redirects", None)
  parsed_url = httpx.URL(url)
  headers = httpx.Headers(request_params.pop("headers", None) or {})
  headers["Host"] = parsed_url.netloc.decode("ascii")
  base_extensions = request_params.pop("extensions", None) or {}
  extensions = {**base_extensions, "sni_hostname": target.hostname}

  last_error: Exception | None = None
  for address in target.addresses:
    rewritten_url = parsed_url.copy_with(host=str(address))
    try:
      return await client.request(
          url=rewritten_url,
          headers=headers,
          extensions=extensions,
          follow_redirects=False,
          **request_params,
      )
    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
      last_error = exc

  if last_error is None:
    raise ValueError(f"No address available to connect for {target.hostname}")
  raise last_error


def _should_use_default_client_cert(
    httpx_client_factory: HttpxClientFactory | None,
    verify: object,
    url: str,
) -> bool:
  """Returns whether ``_request`` attaches ADK's cached default client cert."""
  return (
      httpx_client_factory is None
      and not isinstance(verify, ssl.SSLContext)
      and _mtls_utils.is_googleapis_url(url)
  )


async def _request(
    *,
    httpx_client_factory: HttpxClientFactory | None = None,
    allow_private_network_access: bool = False,
    **request_params: Any,
) -> httpx.Response:
  # SSRF defence:
  #   1. _validate_url rejects bad schemes, localhost-style names, and any
  #      hostname whose DNS records include a non-globally-routable IP.
  #   2. _send_pinned_async issues the request against the validated IP so the
  #      socket can't be flipped by a DNS rebinding between this validation
  #      and the connect that follows. The Host header and TLS SNI keep the
  #      original hostname so cert verification still works.
  verify = request_params.pop("verify", True)
  client_kwargs: dict[str, Any] = {"verify": verify}
  url = str(request_params.get("url", ""))
  # A caller-supplied client factory or SSLContext is used as given.
  if _should_use_default_client_cert(httpx_client_factory, verify, url):
    client_kwargs.update(
        await asyncio.to_thread(
            _mtls_utils.client_cert_httpx_kwargs, verify, url=url
        )
    )
    if "event_hooks" in client_kwargs:
      # Rewrite before validation: the pinned request carries an IP, which
      # the request hook can no longer map to the mTLS host.
      request_params["url"] = _mtls_utils.effective_googleapis_endpoint(url)
  client_cm = (
      httpx_client_factory()
      if httpx_client_factory is not None
      else httpx.AsyncClient(timeout=_DEFAULT_TIMEOUT, **client_kwargs)
  )
  async with client_cm as client:
    if allow_private_network_access:
      return await client.request(**request_params)
    target = await _validate_url(request_params.get("url", ""), client=client)
    request_params.pop("follow_redirects", None)
    if target.addresses is None:
      return await client.request(follow_redirects=False, **request_params)
    return await _send_pinned_async(client, target, **request_params)
