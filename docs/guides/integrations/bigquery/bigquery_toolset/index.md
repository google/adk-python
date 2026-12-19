# BigQueryToolset

The `BigQueryToolset` provides a collection of tools for an agent to interact
with Google BigQuery. It allows agents to inspect metadata, execute SQL queries,
and perform advanced data analysis like forecasting or anomaly detection.

## Introduction

The `BigQueryToolset` simplifies the process of exposing BigQuery capabilities
to an agent by aggregating multiple specialized tools into a single unit. It
manages the instantiation of tools for dataset exploration, table management,
and query execution, ensuring they share consistent authentication and
configuration settings.

Developers use this toolset to build agents that can answer questions about
structured data, generate insights from large datasets, or automate routine
database administrative tasks. The toolset depends on
`BigQueryCredentialsConfig` for managing authentication and
`BigQueryToolConfig` for defining runtime behavior, such as query limits and
write permissions.

## Get started

The following example demonstrates how to initialize the `BigQueryToolset` with
default credentials and provide it to an agent.

```python
import google.auth
import google.auth.transport.requests
from google.adk.agents import LlmAgent
from google.adk.integrations.bigquery import BigQueryCredentialsConfig
from google.adk.integrations.bigquery import BigQueryToolset

# Initialize the toolset with Application Default Credentials (ADC).
credentials, _ = google.auth.default(
    scopes=["https://www.googleapis.com/auth/cloud-platform"]
)
if not credentials.valid:
    credentials.refresh(google.auth.transport.requests.Request())
credentials_config = BigQueryCredentialsConfig(credentials=credentials)
bigquery_toolset = BigQueryToolset(credentials_config=credentials_config)

# The toolset is passed directly to the agent tools list.
agent = LlmAgent(
    name="bigquery_explorer",
    instruction="Help the user explore their BigQuery datasets.",
    tools=[bigquery_toolset],
)
```

## How it works

The `BigQueryToolset` aggregates several specialized BigQuery tools into a
single object that an agent can consume. When the agent calls `get_tools`, the
toolset instantiates `GoogleTool` objects for functions that handle metadata
retrieval, SQL execution, and data insights.

The toolset uses the `BigQueryCredentialsConfig` to authorize these requests and
the `BigQueryToolConfig` to govern how the `execute_sql` tool behaves. If a
`tool_filter` is provided, the toolset compares the name of each discovered tool
against the filter to determine if it should be included in the final list
returned to the agent.

## Configuration options

The toolset introduces the following configuration options in its constructor.

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `tool_filter` | `Optional[Union[ToolPredicate, List[str]]]` | `None` | Filters which tools from the set are available to the agent. |
| `credentials_config` | `Optional[BigQueryCredentialsConfig]` | `None` | The authentication configuration for BigQuery API calls. |
| `bigquery_tool_config` | `Optional[BigQueryToolConfig]` | `None` | Settings for query execution, such as write modes and row limits. |

The `tool_filter` accepts either a list of specific tool names to include or a
`ToolPredicate` callable for dynamic filtering based on the execution context.
Providing a filter is useful when you want to restrict an agent to read-only
metadata tools.

The `credentials_config` manages how the toolset authenticates with Google Cloud
Platform. Pass `credentials_config` (for example, with Application Default
Credentials from `google.auth.default()`) rather than omitting it, because
`ask_data_insights` requires explicit credentials even when ADC is configured.

The `bigquery_tool_config` controls the operational limits of the tools. For
example, it defines the maximum number of rows a query can return,
customer-managed encryption keys (`kms_key_name`), and whether the agent is
allowed to perform write operations. If this is omitted, the toolset uses a
default `BigQueryToolConfig` instance.

## Advanced applications

You can restrict the agent to a specific subset of BigQuery capabilities by
providing a list of tool names to the `tool_filter` parameter. This is helpful
when an agent only needs to perform metadata lookups without the ability to
execute arbitrary SQL.

```python
import google.auth
import google.auth.transport.requests
from google.adk.integrations.bigquery import BigQueryCredentialsConfig
from google.adk.integrations.bigquery import BigQueryToolset

credentials, _ = google.auth.default(
    scopes=["https://www.googleapis.com/auth/bigquery.readonly"]
)
if not credentials.valid:
    credentials.refresh(google.auth.transport.requests.Request())

# Only expose metadata tools to the agent.
metadata_only_filter = [
    "list_dataset_ids",
    "get_dataset_info",
    "list_table_ids",
    "get_table_info",
]

toolset = BigQueryToolset(
    credentials_config=BigQueryCredentialsConfig(credentials=credentials),
    tool_filter=metadata_only_filter,
)
```

### Pairing with built-in BigQuery skills

The `google.adk.integrations.bigquery` package ships with first-party BigQuery
skills (`"bigquery-ai-ml"` and `"bigquery-graph"`) that follow the
[agentskills.io](https://agentskills.io) specification. You can load them via
`get_bigquery_skill` and attach them alongside `BigQueryToolset` using
`SkillToolset` to give your agent curated guidance for BigQuery AI/ML functions
and Graph Query Language (GQL) or SQL/PGQ queries:

```python
import google.auth
import google.auth.transport.requests
from google.adk.agents import LlmAgent
from google.adk.integrations.bigquery import BigQueryCredentialsConfig
from google.adk.integrations.bigquery import BigQueryToolset
from google.adk.integrations.bigquery import get_bigquery_skill
from google.adk.tools.skill_toolset import SkillToolset

credentials, _ = google.auth.default(
    scopes=["https://www.googleapis.com/auth/cloud-platform"]
)
if not credentials.valid:
    credentials.refresh(google.auth.transport.requests.Request())

bigquery_toolset = BigQueryToolset(
    credentials_config=BigQueryCredentialsConfig(credentials=credentials),
)
bigquery_skills = SkillToolset(
    skills=[
        get_bigquery_skill("bigquery-ai-ml"),
        get_bigquery_skill("bigquery-graph"),
    ]
)

agent = LlmAgent(
    name="bigquery_analyst",
    instruction="Analyze BigQuery datasets and run AI/ML or graph queries.",
    tools=[bigquery_toolset, bigquery_skills],
)
```

## Limitations

The toolset is limited to the specific operations defined in its internal tool
modules, such as metadata inspection and SQL execution. It does not support
every BigQuery API feature, such as managing IAM policies or creating
reservation slots.

The `kms_key_name` option on `BigQueryToolConfig` covers `SELECT` results only.
BigQuery rejects a job-level key for DDL, DML, and multi-statement scripts, so
those run without it, requiring a project default key under policies like
`constraints/gcp.restrictNonCmekServices`.

## Related samples

- [bigquery_agent](../../../../../contributing/samples/a2a/a2a_auth/remote_a2a/bigquery_agent/agent.py) - An agent that manages user data on BigQuery using OAuth2.
- [bigquery](../../../../../contributing/samples/integrations/bigquery/agent.py) - A data science agent that answers questions and executes SQL queries.
- [google_api](../../../../../contributing/samples/integrations/google_api/agent.py) - A sample demonstrating general Google API tool integration.
