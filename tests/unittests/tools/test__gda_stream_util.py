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
import unittest
from unittest import mock

from google.adk.tools import _gda_stream_util
from google.auth.transport.requests import AuthorizedSession
from google.oauth2 import credentials as oauth2_credentials
import pytest


class MockResponse:

  def __init__(self, lines):
    self._lines = lines

  def iter_lines(self):
    return iter(self._lines)

  def raise_for_status(self):
    pass

  def __enter__(self):
    return self

  def __exit__(self, *args):
    pass


class GdaStreamUtilTest(unittest.TestCase):

  def test_extract_data_result_success(self):
    msg = {
        "systemMessage": {"data": {"result": {"data": [1, 2], "schema": {}}}}
    }
    self.assertEqual(
        _gda_stream_util._extract_data_result(msg),
        {"data": [1, 2], "schema": {}},
    )

  def test_extract_data_result_failure(self):
    self.assertIsNone(_gda_stream_util._extract_data_result({}))
    self.assertIsNone(
        _gda_stream_util._extract_data_result({"systemMessage": None})
    )
    self.assertIsNone(
        _gda_stream_util._extract_data_result({"systemMessage": {"data": None}})
    )
    self.assertIsNone(
        _gda_stream_util._extract_data_result(
            {"systemMessage": {"data": {"result": None}}}
        )
    )
    self.assertIsNone(
        _gda_stream_util._extract_data_result(
            {"systemMessage": {"data": {"result": {"no_data": 1}}}}
        )
    )

  def test_format_data_retrieved_simple(self):
    result = {
        "data": [{"col1": "val1", "col2": 10}],
        "schema": {"fields": [{"name": "col1"}, {"name": "col2"}]},
    }
    formatted = _gda_stream_util._format_data_retrieved(result, 10)
    self.assertEqual(
        formatted,
        {
            "Data Retrieved": {
                "headers": ["col1", "col2"],
                "rows": [["val1", 10]],
                "summary": "Showing all 1 rows.",
            }
        },
    )

  def test_format_data_retrieved_truncation(self):
    result = {
        "data": [{"col1": f"val{i}"} for i in range(5)],
        "schema": {"fields": [{"name": "col1"}]},
    }
    formatted = _gda_stream_util._format_data_retrieved(result, 2)
    self.assertEqual(
        formatted,
        {
            "Data Retrieved": {
                "headers": ["col1"],
                "rows": [["val0"], ["val1"]],
                "summary": "Showing the first 2 of 5 total rows.",
            }
        },
    )

  def test_format_data_retrieved_missing_schema(self):
    result = {"data": [{"col1": "val1"}], "schema": None}
    formatted = _gda_stream_util._format_data_retrieved(result, 10)
    self.assertEqual(
        formatted,
        {
            "Data Retrieved": {
                "headers": ["col1"],
                "rows": [["val1"]],
                "summary": "Showing all 1 rows.",
            }
        },
    )

  def test_get_stream(self):
    stream_lines = [
        b"[{",
        b'"systemMessage": {"text": "msg1"}',
        b"}",
        b",",
        b"{",
        (
            b'"systemMessage": { "data": { "result": { "data": [{"a":1}],'
            b' "schema": {"fields":[{"name":"a"}]}}}}'
        ),
        b"}",
        b",",
        b"{",
        (
            b'"systemMessage": { "data": { "result": { "data": [{"b":2}],'
            b' "schema": {"fields":[{"name":"b"}]}}}}'
        ),
        b"}",
        b",",
        b"{",
        b'"systemMessage": {"text": "msg4"}',
        b"}]",
    ]
    mock_session = mock.MagicMock()
    mock_session.post.return_value = MockResponse(stream_lines)
    messages = _gda_stream_util.get_stream(mock_session, "url", {}, {}, 10)
    self.assertEqual(len(messages), 4)
    self.assertEqual(messages[0], {"text": "msg1"})
    self.assertEqual(
        messages[1], {"Data Retrieved": "Intermediate result omitted"}
    )
    self.assertEqual(
        messages[2],
        {
            "Data Retrieved": {
                "headers": ["b"],
                "rows": [[2]],
                "summary": "Showing all 1 rows.",
            }
        },
    )
    self.assertEqual(messages[3], {"text": "msg4"})

  @mock.patch.object(
      _gda_stream_util._mtls_utils, "get_api_endpoint", autospec=True
  )
  @mock.patch.object(
      _gda_stream_util._mtls_utils, "use_client_cert_effective", autospec=True
  )
  @mock.patch.object(
      _gda_stream_util.auth_requests, "AuthorizedSession", autospec=True
  )
  def test_get_gda_session_use_client_cert(
      self, mock_authorized_session, mock_use_client_cert, mock_get_api_endpoint
  ):
    mock_session = mock.MagicMock()
    mock_authorized_session.return_value = mock_session
    mock_use_client_cert.return_value = True
    mock_get_api_endpoint.return_value = (
        "https://geminidataanalytics.mtls.googleapis.com"
    )

    creds = mock.MagicMock()
    session, endpoint = _gda_stream_util.get_gda_session(creds)

    self.assertEqual(session, mock_session)
    self.assertEqual(
        endpoint, "https://geminidataanalytics.mtls.googleapis.com"
    )
    mock_session.configure_mtls_channel.assert_called_once()
    mock_get_api_endpoint.assert_called_once_with(
        location="",
        default_template="https://geminidataanalytics.googleapis.com",
        mtls_template="https://geminidataanalytics.mtls.googleapis.com",
    )

  @mock.patch.object(
      _gda_stream_util._mtls_utils, "get_api_endpoint", autospec=True
  )
  @mock.patch.object(
      _gda_stream_util._mtls_utils, "use_client_cert_effective", autospec=True
  )
  @mock.patch.object(
      _gda_stream_util.auth_requests, "AuthorizedSession", autospec=True
  )
  def test_get_gda_session_no_client_cert(
      self, mock_authorized_session, mock_use_client_cert, mock_get_api_endpoint
  ):
    mock_session = mock.MagicMock()
    mock_authorized_session.return_value = mock_session
    mock_use_client_cert.return_value = False
    mock_get_api_endpoint.return_value = (
        "https://geminidataanalytics.googleapis.com"
    )

    creds = mock.MagicMock()
    session, endpoint = _gda_stream_util.get_gda_session(creds)

    self.assertEqual(session, mock_session)
    self.assertEqual(endpoint, "https://geminidataanalytics.googleapis.com")
    mock_session.configure_mtls_channel.assert_not_called()
    mock_get_api_endpoint.assert_called_once_with(
        location="",
        default_template="https://geminidataanalytics.googleapis.com",
        mtls_template="https://geminidataanalytics.mtls.googleapis.com",
    )

  @mock.patch.object(
      _gda_stream_util._mtls_utils, "get_api_endpoint", autospec=True
  )
  @mock.patch.object(
      _gda_stream_util._mtls_utils, "use_client_cert_effective", autospec=True
  )
  @mock.patch.object(
      _gda_stream_util.auth_requests, "AuthorizedSession", autospec=True
  )
  def test_get_gda_session_mtls_endpoint_without_client_cert_does_not_raise(
      self, mock_authorized_session, mock_use_client_cert, mock_get_api_endpoint
  ):
    """GOOGLE_API_USE_MTLS_ENDPOINT=always without a provisioned client cert.

    Matches gcp_utils.py and the other ADK mTLS call sites: the session is
    returned unconfigured rather than raising. google-auth's own
    AuthorizedSession.configure_mtls_channel() is a no-op under the same
    condition, so this defers the decision to the auth library.
    """
    mock_session = mock.MagicMock()
    mock_authorized_session.return_value = mock_session
    mock_use_client_cert.return_value = False
    mock_get_api_endpoint.return_value = (
        "https://geminidataanalytics.mtls.googleapis.com"
    )

    creds = mock.MagicMock()
    session, endpoint = _gda_stream_util.get_gda_session(creds)

    self.assertEqual(session, mock_session)
    self.assertEqual(
        endpoint, "https://geminidataanalytics.mtls.googleapis.com"
    )
    mock_session.configure_mtls_channel.assert_not_called()

  @mock.patch.object(
      _gda_stream_util._mtls_utils, "get_api_endpoint", autospec=True
  )
  def test_get_gda_endpoint_locations(self, mock_get_api_endpoint):
    mock_get_api_endpoint.side_effect = (
        lambda location, default_template, mtls_template: default_template.format(
            location=location
        )
        if location
        else default_template
    )
    self.assertEqual(
        _gda_stream_util.get_gda_endpoint(location="eu"),
        "https://geminidataanalytics.eu.rep.googleapis.com",
    )
    self.assertEqual(
        _gda_stream_util.get_gda_endpoint(location="us"),
        "https://geminidataanalytics.us.rep.googleapis.com",
    )
    self.assertEqual(
        _gda_stream_util.get_gda_endpoint(location="us-central1"),
        "https://geminidataanalytics-us-central1.googleapis.com",
    )
    self.assertEqual(
        _gda_stream_util.get_gda_endpoint(location="global"),
        "https://geminidataanalytics.googleapis.com",
    )

  def test_get_gda_endpoint_refuses_location_that_hijacks_the_host(self):
    """The location reaches the hostname, so it must stay a plain token."""
    with self.assertRaises(ValueError):
      _gda_stream_util.get_gda_endpoint(location="x.attacker.example#")

  @mock.patch.object(
      _gda_stream_util._mtls_utils,
      "effective_googleapis_endpoint",
      autospec=True,
  )
  def test_get_gda_endpoint_custom_override(self, mock_effective_endpoint):
    mock_effective_endpoint.side_effect = lambda ep: ep
    self.assertEqual(
        _gda_stream_util.get_gda_endpoint(api_endpoint="custom.googleapis.com"),
        "https://custom.googleapis.com",
    )
    self.assertEqual(
        _gda_stream_util.get_gda_endpoint(api_endpoint="https://foo.bar.com"),
        "https://foo.bar.com",
    )


@pytest.mark.parametrize(
    "tool_name",
    [
        "list_accessible_data_agents",
        "get_data_agent_info",
        "ask_data_agent",
        "create_data_agent",
        "update_data_agent",
        "delete_data_agent",
        "ask_data_insights",
        "custom-tool-1",
        "a" * 64,
    ],
)
def test_gda_headers_valid(tool_name):
  """Valid tool names are appended to GOOGLE_ADK as a gda-tool/ token."""
  assert _gda_stream_util.gda_headers(tool_name) == {
      "Content-Type": "application/json",
      "x-goog-api-client": f"GOOGLE_ADK gda-tool/{tool_name}",
  }


@pytest.mark.parametrize(
    "bad_tool_name",
    [
        "",
        None,
        "bad/name",
        "has space",
        "user@example.com",
        "a" * 65,
        "ask_data_agent\n",
        "ask_data_insights\n",
        "ask_data_agent\r\nX-Injected: 1",
    ],
)
def test_gda_headers_invalid(bad_tool_name):
  """Malformed or header-injecting tool names raise ValueError."""
  with pytest.raises(ValueError, match="Invalid GDA client tool name"):
    _gda_stream_util.gda_headers(bad_tool_name)


@pytest.mark.parametrize(
    ("method", "tool_name"),
    [("GET", "ask_data_agent"), ("POST", "ask_data_insights")],
)
def test_gda_headers_preserved_by_authorized_session(method, tool_name):
  """AuthorizedSession keeps the ADK tokens when it appends cred-type/*."""
  captured = []

  def _fake_send(prepared, **kwargs):
    del kwargs
    captured.append(prepared)
    return mock.Mock(status_code=200, ok=True)

  with AuthorizedSession(
      credentials=oauth2_credentials.Credentials(token="fake-token")
  ) as session:
    with mock.patch.object(session, "send", side_effect=_fake_send):
      session.request(
          method,
          "https://geminidataanalytics.googleapis.com/v1/test",
          headers=_gda_stream_util.gda_headers(tool_name),
      )

  tokens = captured[0].headers["x-goog-api-client"].split()
  assert "GOOGLE_ADK" in tokens
  assert f"gda-tool/{tool_name}" in tokens
  assert any(t.startswith("cred-type/") for t in tokens)


@pytest.mark.parametrize(
    "project_id",
    [
        "my-project",
        "example.com:my-project",
        "google.com:my-project",
    ],
)
def test_validate_project_id_valid(project_id):
  """Plain and legacy domain-scoped project IDs are accepted."""
  _gda_stream_util.validate_project_id(project_id)


@pytest.mark.parametrize(
    "bad_project_id",
    [
        "",
        "..",
        "p/locations/global",
        "proj:chat",
        "example.com:",
        ":my-project",
        "example..com:p",
        "example.com:a:b",
        "example.com:..",
        "test-project\n",
        None,
        123,
    ],
)
def test_validate_project_id_invalid(bad_project_id):
  """Malformed or non-string project IDs raise ValueError."""
  with pytest.raises(ValueError, match="Invalid project_id format"):
    _gda_stream_util.validate_project_id(bad_project_id)


if __name__ == "__main__":
  unittest.main()
