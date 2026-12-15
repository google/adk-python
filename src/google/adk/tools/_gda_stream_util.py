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

import json
import re
from typing import Any

from google.auth.credentials import Credentials
from google.auth.transport import requests as auth_requests
import requests

from ..utils import _mtls_utils

GDA_CLIENT_ID = "GOOGLE_ADK"
_GDA_CLIENT_TOOL_TOKEN_PREFIX = "gda-tool/"
_GDA_CLIENT_TOOL_NAME_RE = re.compile(r"\A[A-Za-z0-9_-]{1,64}\Z")
PROJECT_ID_PATTERN = (
    r"(?:[a-zA-Z0-9][a-zA-Z0-9-]*(?:\.[a-zA-Z0-9][a-zA-Z0-9-]*)+:)?"
    r"[a-zA-Z0-9][a-zA-Z0-9_.-]*"
)
_PROJECT_ID_RE = re.compile(rf"\A{PROJECT_ID_PATTERN}\Z")

_GDA_DEFAULT_TEMPLATE = "https://geminidataanalytics.googleapis.com"
_GDA_MTLS_TEMPLATE = "https://geminidataanalytics.mtls.googleapis.com"
_GDA_REP_TEMPLATE = "https://geminidataanalytics.{location}.rep.googleapis.com"
_GDA_REP_MTLS_TEMPLATE = (
    "https://geminidataanalytics.{location}.rep.mtls.googleapis.com"
)
_GDA_REGIONAL_TEMPLATE = "https://geminidataanalytics-{location}.googleapis.com"
_GDA_REGIONAL_MTLS_TEMPLATE = (
    "https://geminidataanalytics-{location}.mtls.googleapis.com"
)


def validate_project_id(project_id: str) -> None:
  """Raises ValueError if project_id is not a valid GCP project ID."""
  if not isinstance(project_id, str) or not _PROJECT_ID_RE.match(project_id):
    raise ValueError(
        "Invalid project_id format. Expected alphanumeric characters,"
        " hyphens, underscores, or periods (with an optional 'domain:'"
        f" prefix), got: '{project_id}'"
    )


def get_gda_endpoint(
    location: str | None = None,
    api_endpoint: str | None = None,
) -> str:
  """Returns the GDA API endpoint based on location and mTLS configuration."""
  if api_endpoint:
    endpoint = (
        api_endpoint if "://" in api_endpoint else f"https://{api_endpoint}"
    )
    return _mtls_utils.effective_googleapis_endpoint(endpoint)

  loc = (location or "").lower().strip()
  if not loc or loc == "global":
    return _mtls_utils.get_api_endpoint(
        location="",
        default_template=_GDA_DEFAULT_TEMPLATE,
        mtls_template=_GDA_MTLS_TEMPLATE,
    )
  if loc in ("eu", "us"):
    return _mtls_utils.get_api_endpoint(
        location=loc,
        default_template=_GDA_REP_TEMPLATE,
        mtls_template=_GDA_REP_MTLS_TEMPLATE,
    )
  return _mtls_utils.get_api_endpoint(
      location=loc,
      default_template=_GDA_REGIONAL_TEMPLATE,
      mtls_template=_GDA_REGIONAL_MTLS_TEMPLATE,
  )


def get_gda_session(
    credentials: Credentials,
    location: str | None = None,
    api_endpoint: str | None = None,
) -> tuple[requests.Session, str]:
  """Creates an AuthorizedSession and returns it with the correct endpoint.

  Args:
      credentials: The credentials to use for the request.
      location: Optional location of the Data Agent.
      api_endpoint: Optional custom endpoint override.

  Returns:
      A tuple containing the authorized requests Session and the GDA endpoint.
  """
  session = auth_requests.AuthorizedSession(credentials=credentials)
  endpoint = get_gda_endpoint(location=location, api_endpoint=api_endpoint)

  if _mtls_utils.use_client_cert_effective():
    session.configure_mtls_channel()

  return session, endpoint


def gda_headers(tool_name: str) -> dict[str, str]:
  """Returns the standard headers used for GDA API requests."""
  if not isinstance(tool_name, str) or not _GDA_CLIENT_TOOL_NAME_RE.match(
      tool_name
  ):
    raise ValueError(f"Invalid GDA client tool name: {tool_name!r}")
  return {
      "Content-Type": "application/json",
      # Lowercase so AuthorizedSession appends cred-type/* without overwriting.
      "x-goog-api-client": (
          f"{GDA_CLIENT_ID} {_GDA_CLIENT_TOOL_TOKEN_PREFIX}{tool_name}"
      ),
  }


def get_stream(
    session: requests.Session,
    url: str,
    ca_payload: dict[str, Any],
    headers: dict[str, str],
    max_query_result_rows: int,
) -> list[dict[str, Any]]:
  """Sends a JSON request to a streaming API and returns a list of messages."""
  accumulator = ""
  messages = []
  data_msg_idx = -1

  with session.post(url, json=ca_payload, headers=headers, stream=True) as resp:
    resp.raise_for_status()
    for line in resp.iter_lines():
      if not line:
        continue

      decoded_line = line.decode("utf-8")

      if decoded_line == "[{":
        accumulator = "{"
      elif decoded_line == "}]":
        accumulator += "}"
      elif decoded_line == ",":
        continue
      else:
        accumulator += decoded_line

      try:
        data_json = json.loads(accumulator)
      except ValueError:
        continue

      accumulator = ""

      if not isinstance(data_json, dict):
        messages.append(data_json)
        continue

      processed_msg = None
      data_result = _extract_data_result(data_json)
      if data_result is not None:
        processed_msg = _format_data_retrieved(
            data_result, max_query_result_rows
        )
        if data_msg_idx >= 0:
          messages[data_msg_idx] = {
              "Data Retrieved": "Intermediate result omitted"
          }
        data_msg_idx = len(messages)
      elif isinstance(data_json.get("systemMessage"), dict):
        processed_msg = data_json["systemMessage"]
      else:
        processed_msg = data_json

      if processed_msg is not None:
        messages.append(processed_msg)

  return messages


def _extract_data_result(msg: dict[str, Any]) -> dict[str, Any] | None:
  """Attempts to find the result.data deep inside the generic dict."""
  sm = msg.get("systemMessage")
  if not isinstance(sm, dict):
    return None
  data = sm.get("data")
  if not isinstance(data, dict):
    return None
  result = data.get("result")
  if not isinstance(result, dict):
    return None
  if "data" in result and isinstance(result["data"], list):
    return result
  return None


def _format_data_retrieved(
    result: dict[str, Any], max_rows: int
) -> dict[str, Any]:
  """Transforms the raw result dict into the simplified Toolbox format."""
  raw_data = result.get("data", [])

  fields = []
  schema = result.get("schema")
  if isinstance(schema, dict):
    schema_fields = schema.get("fields")
    if isinstance(schema_fields, list):
      fields = schema_fields

  headers = []
  for f in fields:
    if isinstance(f, dict):
      name = f.get("name")
      if isinstance(name, str):
        headers.append(name)

  if not headers and raw_data:
    first_row = raw_data[0]
    if isinstance(first_row, dict):
      headers = list(first_row.keys())

  total_rows = len(raw_data)
  num_to_display = min(total_rows, max_rows)

  rows = []
  for r in raw_data[:num_to_display]:
    if isinstance(r, dict):
      row = [r.get(h) for h in headers]
      rows.append(row)

  summary = f"Showing all {total_rows} rows."
  if total_rows > max_rows:
    summary = f"Showing the first {num_to_display} of {total_rows} total rows."

  return {
      "Data Retrieved": {
          "headers": headers,
          "rows": rows,
          "summary": summary,
      }
  }
