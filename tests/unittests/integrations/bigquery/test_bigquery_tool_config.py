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

import warnings

from google.adk.features._feature_registry import _WARNED_FEATURES
from google.adk.integrations.bigquery.config import BigQueryToolConfig
import pytest


@pytest.fixture(autouse=True)
def reset_warned_features():
  """Reset warned features before each test."""
  _WARNED_FEATURES.clear()


def test_bigquery_tool_config_invalid_property():
  """Test BigQueryToolConfig raises exception when setting invalid property."""
  with pytest.raises(
      ValueError,
  ):
    BigQueryToolConfig(non_existent_field="some value")


def test_bigquery_tool_config_invalid_application_name():
  """Test BigQueryToolConfig raises exception with invalid application name."""
  with pytest.raises(
      ValueError,
      match="Application name should not contain spaces.",
  ):
    BigQueryToolConfig(application_name="my agent")


def test_bigquery_tool_config_max_query_result_rows_default():
  """Test BigQueryToolConfig max_query_result_rows default value."""
  config = BigQueryToolConfig()
  assert config.max_query_result_rows == 50


def test_bigquery_tool_config_max_query_result_rows_custom():
  """Test BigQueryToolConfig max_query_result_rows custom value."""
  config = BigQueryToolConfig(max_query_result_rows=100)
  assert config.max_query_result_rows == 100


def test_bigquery_tool_config_valid_maximum_bytes_billed():
  """Test BigQueryToolConfig raises exception with valid max bytes billed."""
  config = BigQueryToolConfig(maximum_bytes_billed=10_485_760)
  assert config.maximum_bytes_billed == 10_485_760


def test_bigquery_tool_config_invalid_maximum_bytes_billed():
  """Test BigQueryToolConfig raises exception with invalid max bytes billed."""
  with pytest.raises(
      ValueError,
      match=(
          "In BigQuery on-demand pricing, charges are rounded up to the nearest"
          " MB, with a minimum 10 MB data processed per table referenced by the"
          " query, and with a minimum 10 MB data processed per query. So"
          " max_bytes_billed must be set >=10485760."
      ),
  ):
    BigQueryToolConfig(maximum_bytes_billed=10_485_759)


def test_bigquery_tool_config_valid_kms_key_name():
  """Test BigQueryToolConfig accepts a Cloud KMS key resource name."""
  key = "projects/p/locations/us/keyRings/r/cryptoKeys/k"
  config = BigQueryToolConfig(kms_key_name=key)
  assert config.kms_key_name == key


@pytest.mark.parametrize(
    "key",
    [
        pytest.param("k", id="bare-key-id"),
        pytest.param(
            "projects/p/locations/us/keyRings/r/cryptoKeys/k/cryptoKeyVersions/1",
            id="key-version",
        ),
        pytest.param("projects/p/locations/us/keyRings/r", id="key-ring"),
    ],
)
def test_bigquery_tool_config_invalid_kms_key_name(key):
  """Test BigQueryToolConfig rejects a value that is not a key resource name."""
  with pytest.raises(ValueError, match="kms_key_name must be a Cloud KMS key"):
    BigQueryToolConfig(kms_key_name=key)


@pytest.mark.parametrize(
    "labels",
    [
        pytest.param(
            {"environment": "test", "team": "data"},
            id="valid-labels",
        ),
        pytest.param(
            {},
            id="empty-labels",
        ),
        pytest.param(
            None,
            id="none-labels",
        ),
    ],
)
def test_bigquery_tool_config_valid_labels(labels):
  """Test BigQueryToolConfig accepts valid labels."""
  config = BigQueryToolConfig(job_labels=labels)
  assert config.job_labels == labels


@pytest.mark.parametrize(
    ("labels", "message"),
    [
        pytest.param(
            "invalid",
            "Input should be a valid dictionary",
            id="invalid-type",
        ),
        pytest.param(
            {123: "value"},
            "Input should be a valid string",
            id="non-str-key",
        ),
        pytest.param(
            {"key": 123},
            "Input should be a valid string",
            id="non-str-value",
        ),
        pytest.param(
            {"": "value"},
            "Label keys cannot be empty",
            id="empty-label-key",
        ),
        pytest.param(
            {"adk-bigquery-test": "value"},
            'Label key cannot start with "adk-bigquery-"',
            id="internal-label-key",
        ),
        pytest.param(
            {f"key_{i}": "value" for i in range(21)},
            "Only up to 20 job labels can be provided",
            id="too-many-labels",
        ),
    ],
)
def test_bigquery_tool_config_invalid_labels(labels, message):
  """Test BigQueryToolConfig raises an exception with invalid labels."""
  with pytest.raises(
      ValueError,
      match=message,
  ):
    BigQueryToolConfig(job_labels=labels)


def test_bigquery_tool_config_accepts_exactly_twenty_labels():
  """Twenty labels is the documented limit, so it must be allowed."""
  labels = {f"key_{i}": "value" for i in range(20)}
  config = BigQueryToolConfig(job_labels=labels)
  assert config.job_labels == labels


def test_bigquery_tool_config_allows_reserved_prefix_inside_a_key():
  """Only a leading "adk-bigquery-" is reserved, not the substring."""
  labels = {"team-adk-bigquery-owner": "value"}
  config = BigQueryToolConfig(job_labels=labels)
  assert config.job_labels == labels


def test_bigquery_tool_config_default_project_matching_compute_project():
  """The common single-project setup sets both ids to the same project."""
  config = BigQueryToolConfig(
      compute_project_id="my-project", default_project_id="my-project"
  )
  assert config.default_project_id == "my-project"


def test_bigquery_tool_config_default_project_conflicting_compute_project():
  """A default the compute guardrail would reject is a config error."""
  with pytest.raises(
      ValueError,
      match="cannot differ from compute_project_id",
  ):
    BigQueryToolConfig(
        compute_project_id="compute-project", default_project_id="data-project"
    )


def test_bigquery_tool_config_job_timeout_ms_default():
  """Test BigQueryToolConfig sets no job timeout by default."""
  config = BigQueryToolConfig()
  assert config.job_timeout_ms is None


def test_bigquery_tool_config_valid_job_timeout_ms():
  """Test BigQueryToolConfig accepts a positive job timeout."""
  config = BigQueryToolConfig(job_timeout_ms=30_000)
  assert config.job_timeout_ms == 30_000


@pytest.mark.parametrize("job_timeout_ms", [0, -1])
def test_bigquery_tool_config_invalid_job_timeout_ms(job_timeout_ms):
  """Test BigQueryToolConfig rejects a job timeout that is not positive."""
  with pytest.raises(
      ValueError,
      match="job_timeout_ms must be a positive number of milliseconds.",
  ):
    BigQueryToolConfig(job_timeout_ms=job_timeout_ms)
