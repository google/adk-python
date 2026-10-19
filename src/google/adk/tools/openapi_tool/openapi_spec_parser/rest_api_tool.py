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
import logging
import ssl
from typing import Any
from typing import Callable
from typing import Dict
from typing import List
from typing import Literal
from typing import Optional
from typing import Tuple
from typing import Union
from urllib.parse import parse_qs
from urllib.parse import urlparse
from urllib.parse import urlunparse

from fastapi.openapi.models import Operation
from fastapi.openapi.models import Schema
from google.genai.types import FunctionDeclaration
import httpx
from typing_extensions import override

from ....agents.readonly_context import ReadonlyContext
from ....auth.auth_credential import AuthCredential
from ....auth.auth_schemes import AuthScheme
from ....features import FeatureName
from ....features import is_feature_enabled
from ..._gemini_schema_util import _to_gemini_schema
from ..._gemini_schema_util import _to_snake_case
from ..._url_validator import _get_proxy_url
from ..._url_validator import _is_blocked_address
from ..._url_validator import _is_blocked_hostname
from ..._url_validator import _parse_ip_literal
from ..._url_validator import _parse_request_target
from ..._url_validator import _reject_blocked_proxied_hostname
from ..._url_validator import _resolve_direct_addresses
from ..._url_validator import _ResolvedAddress
from ...base_tool import BaseTool
from ...tool_context import ToolContext
from ..auth.auth_helpers import credential_to_param
from ..auth.auth_helpers import dict_to_auth_scheme
from ..auth.credential_exchangers.auto_auth_credential_exchanger import AutoAuthCredentialExchanger
from ..common.common import ApiParameter
from .openapi_spec_parser import OperationEndpoint
from .openapi_spec_parser import ParsedOperation
from .operation_parser import OperationParser
from .tool_auth_handler import ToolAuthHandler

logger = logging.getLogger("google_adk." + __name__)


def snake_to_lower_camel(snake_case_string: str):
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


AuthPreparationState = Literal["pending", "done"]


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
      endpoint: Union[OperationEndpoint, str],
      operation: Union[Operation, str],
      auth_scheme: Optional[Union[AuthScheme, str]] = None,
      auth_credential: Optional[Union[AuthCredential, str]] = None,
      should_parse_operation=True,
      ssl_verify: Optional[Union[bool, str, ssl.SSLContext]] = None,
      header_provider: Optional[
          Callable[[ReadonlyContext], Dict[str, str]]
      ] = None,
      *,
      credential_key: Optional[str] = None,
      allow_private_network_access: bool = False,
  ):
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
        operation: Pydantic object or a dict. Representing the OpenAPI Operation
          object
          (https://github.com/OAI/OpenAPI-Specification/blob/main/versions/3.1.0.md#operation-object)
        auth_scheme: The auth scheme of the tool. Representing the OpenAPI
          SecurityScheme object
          (https://github.com/OAI/OpenAPI-Specification/blob/main/versions/3.1.0.md#security-scheme-object)
        auth_credential: The authentication credential of the tool.
        should_parse_operation: Whether to parse the operation.
        ssl_verify: SSL certificate verification option. Can be:
          - None: Use default verification
          - True: Verify SSL certificates using system CA
          - False: Disable SSL verification (insecure, not recommended)
          - str: Path to a CA bundle file or directory for custom CA
          - ssl.SSLContext: Custom SSL context for advanced configuration
        header_provider: A callable that returns a dictionary of headers to be
          included in API requests. The callable receives the ReadonlyContext as
          an argument, allowing dynamic header generation based on the current
          context. Useful for adding custom headers like correlation IDs,
          authentication tokens, or other request metadata.
        credential_key: Optional stable key used for interactive auth and
          credential caching.
        allow_private_network_access: By default, requests refuse loopback,
          private, link-local (including cloud metadata), and ``*.internal`` /
          ``*.local`` targets and return an error response. Set this to ``True``
          to allow requests to private networks, localhost, and custom non-DNS
          transports.
    """
    # Gemini restrict the length of function name to be less than 64 characters
    self.name = name[:60]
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
    self.auth_credential, self.auth_scheme = None, None
    self.credential_key = credential_key

    self.configure_auth_credential(auth_credential)
    self.configure_auth_scheme(auth_scheme)

    # Private properties
    self.credential_exchanger = AutoAuthCredentialExchanger()
    self._default_headers: Dict[str, str] = {}
    self._ssl_verify = ssl_verify
    self._header_provider = header_provider
    self._logger = logger
    self._allow_private_network_access = allow_private_network_access
    if should_parse_operation:
      self._operation_parser = OperationParser(self.operation)

  @classmethod
  def from_parsed_operation(
      cls,
      parsed: ParsedOperation,
      ssl_verify: Optional[Union[bool, str, ssl.SSLContext]] = None,
      header_provider: Optional[
          Callable[[ReadonlyContext], Dict[str, str]]
      ] = None,
      *,
      allow_private_network_access: bool = False,
  ) -> "RestApiTool":
    """Initializes the RestApiTool from a ParsedOperation object.

    Args:
        parsed: A ParsedOperation object.
        ssl_verify: SSL certificate verification option.
        header_provider: A callable that returns a dictionary of headers to be
          included in API requests. The callable receives the ReadonlyContext as
          an argument, allowing dynamic header generation based on the current
          context. Useful for adding custom headers like correlation IDs,
          authentication tokens, or other request metadata.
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
        allow_private_network_access=allow_private_network_access,
    )
    generated._operation_parser = operation_parser
    return generated

  @classmethod
  def from_parsed_operation_str(
      cls, parsed_operation_str: str
  ) -> "RestApiTool":
    """Initializes the RestApiTool from a dict.

    Args:
        parsed: A dict representation of a ParsedOperation object.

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
      self, auth_scheme: Union[AuthScheme, Dict[str, Any]]
  ):
    """Configures the authentication scheme for the API call.

    Args:
        auth_scheme: AuthScheme|dict -: The authentication scheme. The dict is
          converted to a AuthScheme object.
    """
    if isinstance(auth_scheme, dict):
      auth_scheme = dict_to_auth_scheme(auth_scheme)
    self.auth_scheme = auth_scheme

  def configure_auth_credential(
      self, auth_credential: Optional[Union[AuthCredential, str]] = None
  ):
    """Configures the authentication credential for the API call.

    Args:
        auth_credential: AuthCredential|dict - The authentication credential.
          The dict is converted to an AuthCredential object.
    """
    if isinstance(auth_credential, str):
      auth_credential = AuthCredential.model_validate_json(auth_credential)
    self.auth_credential = auth_credential

  def configure_credential_key(self, credential_key: Optional[str] = None):
    """Configures the credential key for interactive auth / caching."""
    self.credential_key = credential_key

  def configure_ssl_verify(
      self, ssl_verify: Optional[Union[bool, str, ssl.SSLContext]] = None
  ):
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

  def set_default_headers(self, headers: Dict[str, str]):
    """Sets default headers that are merged into every request."""
    self._default_headers = headers

  def _prepare_auth_request_params(
      self,
      auth_scheme: AuthScheme,
      auth_credential: AuthCredential,
  ) -> Tuple[List[ApiParameter], Dict[str, Any]]:
    # Handle Authentication
    if not auth_scheme or not auth_credential:
      return

    return credential_to_param(auth_scheme, auth_credential)

  def _prepare_request_params(
      self, parameters: List[ApiParameter], kwargs: Dict[str, Any]
  ) -> Dict[str, Any]:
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

    path_params: Dict[str, Any] = {}
    query_params: Dict[str, Any] = {}
    header_params: Dict[str, Any] = {}
    cookie_params: Dict[str, Any] = {}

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

    params_map: Dict[str, ApiParameter] = {p.py_name: p for p in parameters}

    # Fill in path, query, header and cookie parameters to the request
    for param_k, v in kwargs.items():
      param_obj = params_map.get(param_k)
      if not param_obj:
        continue  # If input arg not in the ApiParameter list, ignore it.

      original_k = param_obj.original_name
      param_location = param_obj.param_location

      if param_location == "path":
        path_params[original_k] = v
      elif param_location == "query":
        if v:
          query_params[original_k] = v
      elif param_location == "header":
        header_params[original_k] = v
      elif param_location == "cookie":
        cookie_params[original_k] = v

    # Construct URL
    base_url = self.endpoint.base_url or ""
    base_url = base_url[:-1] if base_url.endswith("/") else base_url
    url = f"{base_url}{self.endpoint.path.format(**path_params)}"

    # Move query params embedded in the path into query_params, since httpx
    # replaces (rather than merges) the URL query string when `params` is set.
    parsed_url = urlparse(url)
    if parsed_url.query or parsed_url.fragment:
      for key, values in parse_qs(parsed_url.query).items():
        query_params.setdefault(key, values[0] if len(values) == 1 else values)
      url = urlunparse(parsed_url._replace(query="", fragment=""))

    # Construct body
    body_kwargs: Dict[str, Any] = {}
    request_body = self.operation.requestBody
    if request_body:
      for mime_type, media_type_object in request_body.content.items():
        schema = media_type_object.schema_
        body_data = None

        if schema.type == "object":
          body_data = {}
          for param in parameters:
            if param.param_location == "body" and param.py_name in kwargs:
              body_data[param.original_name] = kwargs[param.py_name]

        elif schema.type == "array":
          for param in parameters:
            if param.param_location == "body" and param.py_name == "array":
              body_data = kwargs.get("array")
              break
        else:  # like string
          for param in parameters:
            # original_name = '' indicating this param applies to the full body.
            if param.param_location == "body" and not param.original_name:
              body_data = (
                  kwargs.get(param.py_name) if param.py_name in kwargs else None
              )
              break

        if mime_type == "application/json" or mime_type.endswith("+json"):
          if body_data is not None:
            body_kwargs["json"] = body_data
        elif mime_type == "application/x-www-form-urlencoded":
          body_kwargs["data"] = body_data
        elif mime_type == "multipart/form-data":
          body_kwargs["files"] = body_data
        elif mime_type == "application/octet-stream":
          body_kwargs["data"] = body_data
        elif mime_type == "text/plain":
          body_kwargs["data"] = body_data

        if mime_type:
          header_params["Content-Type"] = mime_type
        break  # Process only the first mime_type

    filtered_query_params: Dict[str, Any] = {
        k: v for k, v in query_params.items() if v is not None
    }

    for key, value in self._default_headers.items():
      header_params.setdefault(key, value)

    request_params: Dict[str, Any] = {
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
      self, *, args: dict[str, Any], tool_context: Optional[ToolContext]
  ) -> Dict[str, Any]:
    return await self.call(args=args, tool_context=tool_context)

  async def call(
      self, *, args: dict[str, Any], tool_context: Optional[ToolContext]
  ) -> Dict[str, Any]:
    """Executes the REST API call.

    Args:
        args: Keyword arguments representing the operation parameters.
        tool_context: The tool context (not used here, but required by the
          interface).

    Returns:
        The API response as a dictionary. HTTP, authorization, and URL
        validation failures are reported as an "error" entry rather than
        raised.
    """
    # Prepare auth credentials for the API call
    tool_auth_handler = ToolAuthHandler.from_tool_context(
        tool_context,
        self.auth_scheme,
        self.auth_credential,
        credential_key=self.credential_key,
    )
    auth_result = await tool_auth_handler.prepare_auth_credentials()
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

    # Attach parameters from auth into main parameters list
    api_params, api_args = self._operation_parser.get_parameters().copy(), args

    # Add any required arguments that are missing and have defaults:
    for api_param in api_params:
      if api_param.py_name not in api_args:
        if (
            api_param.required
            and isinstance(api_param.param_schema, Schema)
            and api_param.param_schema.default is not None
        ):
          api_args[api_param.py_name] = api_param.param_schema.default

    if auth_credential:
      # Attach parameters from auth into main parameters list
      auth_param, auth_args = self._prepare_auth_request_params(
          auth_scheme, auth_credential
      )
      if auth_param and auth_args:
        api_params = [auth_param] + api_params
        api_args.update(auth_args)

    # Got all parameters. Call the API.
    request_params = self._prepare_request_params(api_params, api_args)
    if self._ssl_verify is not None:
      request_params["verify"] = self._ssl_verify

    # Add headers from header_provider if configured
    if self._header_provider is not None and tool_context is not None:
      provider_headers = self._header_provider(tool_context)
      if provider_headers:
        request_params.setdefault("headers", {}).update(provider_headers)

    try:
      response = await _request(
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

    # Parse API response
    try:
      response.raise_for_status()  # Raise HTTPStatusError for bad responses
      return response.json()  # Try to decode JSON
    except httpx.HTTPStatusError:
      error_details = response.content.decode("utf-8")
      self._logger.warning(
          "API call failed for tool %s: Status %d - %s",
          self.name,
          response.status_code,
          error_details,
      )
      return self._format_error_response(
          f"Status Code: {response.status_code}, {error_details}"
      )
    except ValueError:
      self._logger.debug("API Response (non-JSON): %s", response.text)
      return {"text": response.text}  # Return text if not JSON

  def _format_error_response(self, error_message: str) -> Dict[str, str]:
    """Formats a tool execution error response dict."""
    return {
        "error": (
            f"Tool {self.name} execution failed. Analyze this execution error"
            " and your inputs. Retry with adjustments if applicable. But"
            " make sure don't retry more than 3 times. Execution Error:"
            f" {error_message}"
        )
    }

  def __str__(self):
    return (
        f'RestApiTool(name="{self.name}", description="{self.description}",'
        f' endpoint="{self.endpoint}")'
    )

  def __repr__(self):
    return (
        f'RestApiTool(name="{self.name}", description="{self.description}",'
        f' endpoint="{self.endpoint}", operation="{self.operation}",'
        f' auth_scheme="{self.auth_scheme}")'
    )


@dataclass(frozen=True)
class _ValidatedTarget:
  """A URL that passed SSRF validation, with its resolved addresses cached."""

  hostname: str
  addresses: tuple[_ResolvedAddress, ...] | None


def _uses_proxy(client: httpx.AsyncClient | None, url: str) -> bool:
  """Returns whether ``client`` routes ``url`` through a proxy."""
  if client is None:
    return bool(_get_proxy_url(url))
  default_transport = getattr(client, "_transport", None)
  if (
      isinstance(default_transport, httpx.AsyncBaseTransport)
      and client._transport_for_url(httpx.URL(url)) is not default_transport
  ):
    return True
  return bool(client.trust_env and _get_proxy_url(url))


async def _validate_url(
    url: str, *, client: httpx.AsyncClient | None = None
) -> _ValidatedTarget:
  """Validates ``url`` against SSRF rules and resolves its addresses."""
  _parse_request_target(url)
  try:
    hostname = httpx.URL(url).raw_host.decode("ascii")
  except httpx.InvalidURL as exc:
    raise ValueError(f"Invalid url: {url}") from exc
  if not hostname:
    raise ValueError(f"URL is missing a hostname: {url}")

  if _is_blocked_hostname(hostname):
    raise ValueError(f"Blocked host: {hostname}")

  parsed_ip_literal = _parse_ip_literal(hostname)
  if parsed_ip_literal is not None and _is_blocked_address(parsed_ip_literal):
    raise ValueError(f"Blocked host: {hostname}")

  if _uses_proxy(client, url):
    if parsed_ip_literal is None:
      await asyncio.to_thread(_reject_blocked_proxied_hostname, hostname)
    return _ValidatedTarget(
        hostname=hostname,
        addresses=None,
    )

  if parsed_ip_literal is not None:
    addresses: tuple[_ResolvedAddress, ...] = (parsed_ip_literal,)
  else:
    addresses = await asyncio.to_thread(_resolve_direct_addresses, hostname)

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


async def _request(
    *,
    allow_private_network_access: bool = False,
    **request_params,
) -> httpx.Response:
  # SSRF defence:
  #   1. _validate_url rejects bad schemes, localhost-style names, and any
  #      hostname whose DNS records include a non-globally-routable IP.
  #   2. _send_pinned_async issues the request against the validated IP so the
  #      socket can't be flipped by a DNS rebinding between this validation
  #      and the connect that follows. The Host header and TLS SNI keep the
  #      original hostname so cert verification still works.
  verify = request_params.pop("verify", True)
  async with httpx.AsyncClient(verify=verify, timeout=None) as client:
    if allow_private_network_access:
      return await client.request(**request_params)
    target = await _validate_url(request_params.get("url", ""), client=client)
    request_params.pop("follow_redirects", None)
    if target.addresses is None:
      return await client.request(follow_redirects=False, **request_params)
    return await _send_pinned_async(client, target, **request_params)
