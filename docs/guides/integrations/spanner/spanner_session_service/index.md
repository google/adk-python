# SpannerSessionService

Use `SpannerSessionService` to keep sessions in a GoogleSQL database across
runner processes. The service uses the native Cloud Spanner client.

## Get started

Install `google-adk[spanner]`. Create the following tables and index once in
a new database before starting the runner. The foreign key removes a
session's events when you delete the session.

```sql
CREATE TABLE app_states (
  app_name STRING(128) NOT NULL,
  state JSON NOT NULL,
  update_time TIMESTAMP NOT NULL
) PRIMARY KEY (app_name);

CREATE TABLE user_states (
  app_name STRING(128) NOT NULL,
  user_id STRING(128) NOT NULL,
  state JSON NOT NULL,
  update_time TIMESTAMP NOT NULL
) PRIMARY KEY (app_name, user_id);

CREATE TABLE sessions (
  app_name STRING(128) NOT NULL,
  user_id STRING(128) NOT NULL,
  id STRING(128) NOT NULL,
  state JSON NOT NULL,
  create_time TIMESTAMP NOT NULL,
  update_time TIMESTAMP NOT NULL
) PRIMARY KEY (app_name, user_id, id);

CREATE TABLE events (
  id STRING(128) NOT NULL,
  app_name STRING(128) NOT NULL,
  user_id STRING(128) NOT NULL,
  session_id STRING(128) NOT NULL,
  invocation_id STRING(256) NOT NULL,
  timestamp TIMESTAMP NOT NULL,
  event_data JSON,
  FOREIGN KEY (app_name, user_id, session_id)
    REFERENCES sessions (app_name, user_id, id) ON DELETE CASCADE
) PRIMARY KEY (id, app_name, user_id, session_id);

CREATE INDEX idx_events_app_user_session_ts_id
  ON events (app_name, user_id, session_id, timestamp DESC, id DESC);
```

Pass a database handle to the service so you can choose the project,
credentials and connection pool. The following example uses Application
Default Credentials and an existing root agent.

```python
from google.adk.integrations.spanner import SpannerSessionService
from google.adk.runners import Runner
from google.cloud import spanner

client = spanner.Client(project="my-project")
database = client.instance("my-instance").database("my-database")
service = SpannerSessionService(database=database)
runner = Runner(app_name="reports", agent=root_agent, session_service=service)
```

## How it works

A session read uses one read-only snapshot for the session, shared state
and events. Listing sessions returns metadata and state in ascending order
of last update time. Set `GetSessionConfig(num_recent_events=0)` to fetch a
single session without downloading its history.

Each write uses a read-write transaction. An append saves the event and its
state changes together. If another writer has advanced the session,
`StaleSessionError` signals that you need to reload the session and reconcile
the change before retrying. Temporary state stays in memory.

## Configuration options

The service accepts one required keyword argument.

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `database` | `google.cloud.spanner_v1.database.Database` | Required | A handle to a provisioned GoogleSQL database. |

Your application owns the client. Reuse the handle across requests so the
client can reuse its session pool.

## Limitations

The tables use the v1 JSON event layout. Legacy v0 pickle tables require a
separate migration. The service does not run DDL or migrate existing tables.
Spanner must be able to represent the state and event payloads as JSON.
Use the [session guide](../../../sessions/session/index.md) to compare
storage backends and state scopes.
