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
"""Offline tests for the SQLite query boundary (no ADK or API key needed)."""

try:
  from contributing.samples.self_healing_sql_agent import database
except ModuleNotFoundError:
  import database


def test_get_schema_lists_employees_columns():
  schema = database.get_schema()

  assert schema["table"] == "employees"
  assert {column["name"] for column in schema["columns"]} == {
      "id", "name", "department", "salary"
  }


def test_select_returns_expected_rows():
  result = database.run_select_query(
      "SELECT name FROM employees WHERE department = 'Engineering'"
  )

  assert {row["name"] for row in result["rows"]} == {
      "Asha Verma", "Ravi Kumar"
  }
  assert result["truncated"] is False


def test_with_query_is_supported():
  result = database.run_select_query(
      "WITH engineering AS ("
      " SELECT name, salary FROM employees WHERE department = 'Engineering'"
      ") SELECT name FROM engineering ORDER BY salary DESC"
  )

  assert [row["name"] for row in result["rows"]] == [
      "Asha Verma", "Ravi Kumar"
  ]


def test_semicolon_inside_string_literal_is_supported():
  result = database.run_select_query("SELECT 'hello; world' AS message")

  assert result["rows"] == [{"message": "hello; world"}]


def test_multiple_statements_are_rejected():
  result = database.run_select_query(
      "SELECT * FROM employees; DROP TABLE employees"
  )

  assert "error" in result
  assert "rows" in database.run_select_query("SELECT * FROM employees")


def test_write_statement_is_rejected_and_data_is_unchanged():
  result = database.run_select_query(
      "UPDATE employees SET salary = 1 WHERE id = 1"
  )

  assert "error" in result
  rows = database.run_select_query(
      "SELECT salary FROM employees WHERE id = 1"
  )["rows"]
  assert rows == [{"salary": 95000}]


def test_cte_cannot_hide_a_write_statement():
  result = database.run_select_query(
      "WITH selected AS (SELECT id FROM employees) "
      "DELETE FROM employees WHERE id IN (SELECT id FROM selected)"
  )

  assert "error" in result
  assert len(database.run_select_query("SELECT * FROM employees")["rows"]) == 6


def test_query_cannot_disable_query_only_mode():
  result = database.run_select_query("PRAGMA query_only = OFF")

  assert "error" in result
  assert "error" in database.run_select_query(
      "DELETE FROM employees WHERE id = 1"
  )


def test_sql_errors_are_returned_to_the_caller():
  result = database.run_select_query(
      "SELECT not_a_column FROM employees"
  )

  assert "error" in result
  assert "not_a_column" in result["error"]


def test_empty_query_is_rejected():
  assert "error" in database.run_select_query("  ")


def test_results_are_limited_to_fifty_rows():
  result = database.run_select_query(
      "WITH RECURSIVE numbers(value) AS ("
      " SELECT 1 UNION ALL SELECT value + 1 FROM numbers WHERE value < 60"
      ") SELECT value FROM numbers"
  )

  assert len(result["rows"]) == database.MAX_RESULT_ROWS
  assert result["truncated"] is True
