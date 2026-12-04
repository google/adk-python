# Self-Healing SQL Analyst

A small, local text-to-SQL sample showing how an ADK workflow can recover from
SQL errors. It uses an in-memory SQLite database seeded with six employee rows;
no database server or cloud database is required. An LLM API credential is
still required to run the agents.

This sample was proposed for issue #8098.

## Workflow

```text
root_agent (SequentialAgent)
├── SelfHealingSqlLoop (LoopAgent, max_iterations=5)
│   ├── SqlWriterAgent    (LlmAgent)  -> writes or repairs a SELECT query
│   └── SqlExecutorAgent  (BaseAgent) -> executes and checks the query
└── SqlAnswerAgent        (LlmAgent)  -> explains the rows and prints the SQL
```

1. `SqlWriterAgent` receives the user's question and the `employees` schema.
2. `SqlExecutorAgent` runs the generated SQL using `database.run_select_query`.
3. On an SQL error, the executor stores the error in session state. The loop
   continues, and the writer receives the previous query and error.
4. On success, the executor stores the rows and escalates to stop the loop.
5. The loop is bounded by `MAX_ITERATIONS` (five attempts). The answer agent
   then reports the result or the final error and includes the SQL.

The executor is deterministic rather than LLM-backed: SQL execution and
success/failure decisions do not need an LLM.

## Read-only SQL boundary

`database.py` owns the SQLite connection and query boundary. The database is
seeded before read-only protections are enabled. Query execution then uses:

- SQLite `PRAGMA query_only = ON`;
- a SQLite authorizer that permits only read/query operations and denies
  writes, DDL, PRAGMA changes, `ATTACH`, and other non-read operations;
- `cursor.execute`, which accepts one statement and rejects multiple
  statements;
- a lock around the shared in-memory connection;
- a maximum of 50 returned rows, with a `truncated` flag when more rows exist.

The query boundary does not rely on checking whether the SQL text starts with
`SELECT`. SQLite parses the statement, so valid `WITH` queries and semicolons
inside string literals are supported, while write operations are denied even
when wrapped in a CTE.

This is a teaching sample with a fixed, process-local database, not a complete
multi-tenant production database service.

## Sample data

| id | name | department | salary |
|---:|---|---|---:|
| 1 | Asha Verma | Engineering | 95000 |
| 2 | Ravi Kumar | Engineering | 88000 |
| 3 | Meera Shah | Sales | 72000 |
| 4 | Sahil Gupta | Sales | 69000 |
| 5 | Priya Nair | Marketing | 76000 |
| 6 | Devika Rao | Marketing | 81000 |

## Run

From the repository root, install the repository's documented ADK dependencies
and configure Google Gen AI credentials as described by the ADK setup guide.
For example, with the API-key mode:

```shell
export GOOGLE_API_KEY="YOUR_API_KEY"
adk run contributing/samples/self_healing_sql_agent
```

To use a different model supported by the configured ADK backend, set
`GOOGLE_GENAI_MODEL` before starting the sample. The default is
`gemini-2.5-flash`.

You can also use the command-line runner:

```shell
python -m contributing.samples.self_healing_sql_agent.main \
  "Who are the top 2 earners in Engineering?"
```

## Tests

The SQLite boundary tests run offline; they do not import ADK or call an LLM:

```shell
pytest contributing/samples/self_healing_sql_agent/tests -q
```

They cover schema exposure, normal SELECT queries, CTEs, semicolons in string
literals, multiple-statement rejection, write/DDL protection, attempted
read-only bypass, SQL errors, empty input, and the 50-row result cap.

The ADK loop itself should additionally be exercised with an integration test
in an environment with the repository's pinned ADK dependencies and a test
model or mocked model response. A live Gemini run is a manual smoke test, not
an offline unit test.
