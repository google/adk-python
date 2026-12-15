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

"""Tests for the shared SQLAlchemy column types."""

from __future__ import annotations

import datetime
import json
import re
from unittest import mock

from google.adk.sessions.schemas import v1
from google.adk.sessions.schemas.shared import DynamicJSON
from google.adk.sessions.schemas.shared import PreciseTimestamp
from google.adk.sessions.schemas.v1 import _KeyString
import pytest
from sqlalchemy import Dialect
from sqlalchemy import Text
from sqlalchemy.dialects import mysql
from sqlalchemy.dialects import postgresql
from sqlalchemy.dialects import sqlite
from sqlalchemy.dialects.mysql import mariadb
from sqlalchemy.schema import CreateTable


def _dialect(name: str) -> mock.Mock:
  """Builds a stand-in dialect whose only relevant trait is its name."""
  dialect = mock.Mock()
  dialect.name = name
  return dialect


@pytest.fixture
def dynamic_json():
  return DynamicJSON()


@pytest.fixture
def precise_timestamp():
  return PreciseTimestamp()


@pytest.mark.parametrize(
    "dialect_name, expected_type",
    [
        ("postgresql", postgresql.JSON),
        ("mysql", mysql.LONGTEXT),
        ("mariadb", mysql.LONGTEXT),
        ("sqlite", Text),
    ],
)
def test_dynamic_json_load_dialect_impl(
    dynamic_json, dialect_name, expected_type
):
  """Each dialect gets the column type that round-trips JSON as written."""
  dialect = _dialect(dialect_name)

  impl = dynamic_json.load_dialect_impl(dialect)

  dialect.type_descriptor.assert_called_once()
  # The dialect is handed an instance, so compare its type rather than the
  # class object.
  (requested_type,), _ = dialect.type_descriptor.call_args
  assert type(requested_type) is expected_type
  assert impl == dialect.type_descriptor.return_value


def test_dynamic_json_serializes_to_json_text_for_non_postgresql(dynamic_json):
  """Dialects without a JSON column store a JSON string and read it back."""
  dialect = _dialect("sqlite")
  value = {"key": "value", "nested": [1, 2, {"deep": True}]}

  bound = dynamic_json.process_bind_param(value, dialect)

  assert isinstance(bound, str)
  assert json.loads(bound) == value
  assert dynamic_json.process_result_value(bound, dialect) == value


def test_dynamic_json_keeps_non_ascii_text_unescaped_on_sqlite(dynamic_json):
  """On SQLite, non-ASCII text is stored as-is, not as \\uXXXX escapes."""
  dialect = _dialect("sqlite")
  value = {"greeting": "こんにちは", "nested": ["世界"]}

  bound = dynamic_json.process_bind_param(value, dialect)

  assert "こんにちは" in bound
  assert "\\u" not in bound
  assert dynamic_json.process_result_value(bound, dialect) == value


def test_dynamic_json_escapes_lone_surrogates_for_sqlite(dynamic_json):
  """On SQLite, text that cannot be encoded as UTF-8 is stored escaped."""
  dialect = _dialect("sqlite")
  value = {"greeting": "こんにちは", "broken": "\ud800"}

  bound = dynamic_json.process_bind_param(value, dialect)

  assert bound.isascii()
  assert "\\ud800" in bound
  assert dynamic_json.process_result_value(bound, dialect) == value


@pytest.mark.parametrize("dialect_name", ["mysql", "mssql", "oracle"])
def test_dynamic_json_escapes_non_ascii_text_for_other_dialects(
    dynamic_json, dialect_name
):
  """TEXT columns that may not be UTF-8 keep the ASCII-only escaped form."""
  dialect = _dialect(dialect_name)
  value = {"greeting": "こんにちは"}

  bound = dynamic_json.process_bind_param(value, dialect)

  assert bound == '{"greeting": "\\u3053\\u3093\\u306b\\u3061\\u306f"}'
  assert dynamic_json.process_result_value(bound, dialect) == value


def test_dynamic_json_passes_values_through_for_postgresql(dynamic_json):
  """JSON accepts and returns Python objects, so no conversion happens."""
  dialect = _dialect("postgresql")
  value = {"key": "value"}

  assert dynamic_json.process_bind_param(value, dialect) is value
  assert dynamic_json.process_result_value(value, dialect) is value


@pytest.mark.parametrize("dialect_name", ["sqlite", "postgresql"])
def test_dynamic_json_keeps_none_as_sql_null(dynamic_json, dialect_name):
  """None must stay NULL rather than becoming the JSON string 'null'."""
  dialect = _dialect(dialect_name)

  assert dynamic_json.process_bind_param(None, dialect) is None
  assert dynamic_json.process_result_value(None, dialect) is None


def test_precise_timestamp_load_dialect_impl_mysql_keeps_microseconds(
    precise_timestamp,
):
  """MySQL needs an explicit fractional-seconds precision of 6."""
  dialect = _dialect("mysql")

  impl = precise_timestamp.load_dialect_impl(dialect)

  assert impl == dialect.type_descriptor.return_value
  (requested_type,), _ = dialect.type_descriptor.call_args
  assert isinstance(requested_type, mysql.DATETIME)
  assert requested_type.fsp == 6


def test_precise_timestamp_load_dialect_impl_defaults_to_datetime(
    precise_timestamp,
):
  """Other dialects keep the plain DateTime implementation."""
  dialect = _dialect("sqlite")

  assert precise_timestamp.load_dialect_impl(dialect) is precise_timestamp.impl
  dialect.type_descriptor.assert_not_called()


@pytest.mark.parametrize(
    "raw_value",
    [1767322475.123456, 1767322475],
    ids=["float", "int"],
)
def test_precise_timestamp_result_processor_reads_epoch_as_utc(
    precise_timestamp, raw_value
):
  """A numeric column value is a Unix epoch and must come back as UTC."""
  process = precise_timestamp.result_processor(_dialect("sqlite"), None)

  result = process(raw_value)

  assert result == datetime.datetime.fromtimestamp(
      raw_value, datetime.timezone.utc
  )
  assert result.tzinfo is datetime.timezone.utc


def test_precise_timestamp_result_processor_keeps_none(precise_timestamp):
  """A NULL column stays None instead of becoming the epoch."""
  process = precise_timestamp.result_processor(_dialect("sqlite"), None)

  assert process(None) is None


def test_precise_timestamp_result_processor_delegates_non_numeric_values(
    precise_timestamp,
):
  """Values the driver hands back untouched go through the DateTime impl."""
  expected = datetime.datetime(2026, 1, 2, 3, 4, 5, 123456)
  impl = mock.Mock()
  impl.result_processor.return_value = lambda value: expected
  precise_timestamp.impl = impl

  process = precise_timestamp.result_processor(_dialect("mysql"), None)

  assert process("2026-01-02 03:04:05.123456") == expected


def test_precise_timestamp_uses_datetime2_on_mssql():
  """SQL Server's legacy DATETIME rounds to ~3.33ms, which destroys the
  microsecond update marker used by the optimistic-concurrency check."""
  from sqlalchemy.dialects import mssql as mssql_dialect

  ts = PreciseTimestamp()
  impl = ts.load_dialect_impl(mssql_dialect.dialect())
  assert isinstance(impl, mssql_dialect.DATETIME2)
  assert impl.precision == 6


def test_dynamic_json_compiles_to_longtext_on_mariadb(
    dynamic_json: DynamicJSON,
) -> None:
  """MariaDB compiles DynamicJSON to LONGTEXT."""
  dialect = mariadb.MariaDBDialect()

  impl = dynamic_json.load_dialect_impl(dialect)

  assert isinstance(impl, mysql.LONGTEXT)
  assert str(impl.compile(dialect=dialect)) == "LONGTEXT"


def test_precise_timestamp_compiles_to_datetime6_on_mariadb(
    precise_timestamp: PreciseTimestamp,
) -> None:
  """MariaDB compiles PreciseTimestamp to DATETIME(6)."""
  dialect = mariadb.MariaDBDialect()

  impl = precise_timestamp.load_dialect_impl(dialect)

  assert isinstance(impl, mysql.DATETIME)
  assert impl.fsp == 6
  assert str(impl.compile(dialect=dialect)) == "DATETIME(6)"


def _mysql_dialect(
    server_version: tuple[int, ...] | None = None, *, is_mariadb: bool = False
) -> Dialect:
  dialect = mysql.dialect()
  dialect.server_version_info = server_version
  dialect.is_mariadb = is_mariadb
  return dialect


@pytest.mark.parametrize(
    "dialect, expected_collation",
    [
        (_mysql_dialect((8, 4, 3)), "utf8mb4_0900_bin"),
        (_mysql_dialect((8, 0, 17)), "utf8mb4_0900_bin"),
        (_mysql_dialect((8, 0, 16)), "utf8mb4_bin"),
        (_mysql_dialect((5, 7, 44)), "utf8mb4_bin"),
        (_mysql_dialect(), "utf8mb4_bin"),
        (_mysql_dialect((11, 4, 2), is_mariadb=True), "utf8mb4_nopad_bin"),
        (mariadb.MariaDBDialect(), "utf8mb4_nopad_bin"),
    ],
)
def test_key_string_uses_exact_collation_on_mysql_and_mariadb(
    dialect, expected_collation
):
  """Keys differing only in case, accents or trailing spaces stay distinct."""
  impl = _KeyString(128).load_dialect_impl(dialect)

  assert isinstance(impl, mysql.VARCHAR)
  assert impl.length == 128
  assert impl.charset == "utf8mb4"
  assert impl.collation == expected_collation


@pytest.mark.parametrize(
    "dialect", [postgresql.dialect(), sqlite.dialect()], ids=lambda d: d.name
)
def test_key_string_is_plain_varchar_on_other_dialects(dialect):
  """Backends that already compare keys exactly get no collation."""
  ddl = str(CreateTable(v1.StorageSession.__table__).compile(dialect=dialect))

  assert "user_id VARCHAR(128) NOT NULL" in ddl
  assert "COLLATE" not in ddl


@pytest.mark.parametrize(
    "table, key_columns",
    [
        (v1.StorageSession.__table__, ["app_name", "user_id", "id"]),
        (
            v1.StorageEvent.__table__,
            ["id", "app_name", "user_id", "session_id"],
        ),
        (v1.StorageAppState.__table__, ["app_name"]),
        (v1.StorageUserState.__table__, ["app_name", "user_id"]),
    ],
    ids=lambda value: getattr(value, "name", None),
)
def test_v1_key_columns_use_exact_collation_on_mysql(table, key_columns):
  """Every v1 key column, including both sides of the events foreign key."""
  ddl = str(CreateTable(table).compile(dialect=_mysql_dialect((8, 4, 3))))

  for column in key_columns:
    assert re.search(
        rf"\b{column} VARCHAR\(128\) CHARACTER SET utf8mb4 COLLATE"
        r" utf8mb4_0900_bin NOT NULL",
        ddl,
    )
