# BigQuery Integration for ADK

This integration connects the Google Agent Development Kit (ADK) to Google
BigQuery. It provides `BigQueryToolset`—a collection of first-party tools for
dataset and table metadata discovery, guarded SQL execution, BigQuery ML
analytics, conversational data insights, and Dataplex catalog search—along with
pre-packaged BigQuery skills (`bigquery-ai-ml` and `bigquery-graph`) for use
with `SkillToolset`.

> **Import path:** Import from `google.adk.integrations.bigquery`. The legacy
> `google.adk.tools.bigquery` module remains available as a deprecation shim.

## Installation

Install ADK with the `gcp` extra, which includes `google-cloud-bigquery` and
the optional `google-cloud-dataplex` dependency (required only for
`search_catalog`):

```bash
pip install "google-adk[gcp]"
```

## Tools

`BigQueryToolset` exposes the following tools to an agent (filterable via
`tool_filter`):

| Tool | Category | What it does |
| :--- | :--- | :--- |
| `list_dataset_ids` | Metadata | Lists BigQuery dataset IDs in a GCP project. |
| `get_dataset_info` | Metadata | Retrieves metadata about a BigQuery dataset. |
| `list_table_ids` | Metadata | Lists table IDs in a BigQuery dataset. |
| `get_table_info` | Metadata | Retrieves schema and metadata about a BigQuery table. |
| `get_job_info` | Metadata | Retrieves status, configuration, and statistics for a BigQuery job. |
| `execute_sql` | Query | Executes SQL in BigQuery subject to `WriteMode`, billing, and row-limit guardrails (supports `dry_run`). |
| `forecast` | BigQuery ML | Runs time-series forecasting with `AI.FORECAST`. |
| `analyze_contribution` | BigQuery ML | Runs contribution analysis to explain metric changes across segments (requires `WriteMode.PROTECTED` or `WriteMode.ALLOWED`). |
| `detect_anomalies` | BigQuery ML | Detects time-series anomalies using `ARIMA_PLUS` (requires `WriteMode.PROTECTED` or `WriteMode.ALLOWED`). |
| `ask_data_insights` | Conversational | Answers natural-language questions over BigQuery tables via the Gemini Data Analytics API. |
| `search_catalog` | Discovery | Searches BigQuery datasets and tables semantically via Dataplex Catalog. |

## Quick Start

```python
import google.auth
from google.adk.agents import LlmAgent
from google.adk.integrations.bigquery import BigQueryCredentialsConfig
from google.adk.integrations.bigquery import BigQueryToolset
from google.adk.integrations.bigquery.config import BigQueryToolConfig
from google.adk.integrations.bigquery.config import WriteMode

credentials, _ = google.auth.default()

bigquery_toolset = BigQueryToolset(
    credentials_config=BigQueryCredentialsConfig(credentials=credentials),
    bigquery_tool_config=BigQueryToolConfig(
        write_mode=WriteMode.BLOCKED,
        default_project_id="my-gcp-project",
    ),
)

agent = LlmAgent(
    name="bigquery_agent",
    instruction="Answer questions using the BigQuery tools.",
    tools=[bigquery_toolset],
)
```

## Authentication

`BigQueryCredentialsConfig` supports four authentication modes (mutually
exclusive between preexisting `credentials`, `external_access_token_key`, and
interactive OAuth `client_id` / `client_secret`):

- **Application Default Credentials (ADC):** Pass `credentials` from
  `google.auth.default()` for local development, Cloud Run, GKE, or Vertex AI
  Agent Engine.
- **Service account credentials:** Load via
  `google.oauth2.service_account.Credentials.from_service_account_file(...)` and
  pass as `credentials`.
- **External access token:** Pass `external_access_token_key="<state_key>"` to
  read an externally managed OAuth access token from `tool_context.state`.
- **Interactive OAuth 2.0:** Pass `client_id` and `client_secret` (and optional
  `scopes`) for end-user OAuth consent flows.

## Configuration: `BigQueryToolConfig`

`BigQueryToolConfig` configures read/write guardrails, billing caps, defaults,
tracking labels, and encryption settings:

| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `write_mode` | `WriteMode` | `WriteMode.BLOCKED` | `BLOCKED` allows `SELECT` only (`analyze_contribution` and `detect_anomalies` reject calls in this mode); `PROTECTED` allows writes only inside the BigQuery session's anonymous dataset; `ALLOWED` allows all writes. |
| `maximum_bytes_billed` | `int \| None` | `None` | Maximum bytes billed per query (must be `>= 10485760`, i.e., 10 MiB). |
| `job_timeout_ms` | `int \| None` | `None` | Time limit per query in milliseconds, after which BigQuery stops the job and the tool returns an error (must be `> 0`; enforced on a best-effort basis). |
| `max_query_result_rows` | `int` | `50` | Maximum number of rows returned from a query. |
| `application_name` | `str \| None` | `None` | Application identifier added to BigQuery user agent and the `adk-bigquery-application-name` job label (no spaces). |
| `compute_project_id` | `str \| None` | `None` | Guardrail pinning the GCP project used for BigQuery compute jobs. |
| `default_project_id` | `str \| None` | `None` | Default GCP project ID used when the model omits `project_id` (must match `compute_project_id` if both are set). |
| `default_dataset_id` | `str \| None` | `None` | Default BigQuery dataset ID for metadata tools when the model omits `dataset_id`. |
| `location` | `str \| None` | `None` | BigQuery location for data and compute jobs (auto-detected for BigQuery queries if unset; defaults to `"global"` in `search_catalog`). |
| `job_labels` | `dict[str, str] \| None` | `None` | Up to 20 custom BigQuery job labels (`adk-bigquery-*` prefix is reserved). |
| `kms_key_name` | `str \| None` | `None` | Cloud KMS key resource name (`projects/{p}/locations/{l}/keyRings/{kr}/cryptoKeys/{k}`) for CMEK encryption of `SELECT` results. |

> **Field scope:** Query and BigQuery ML tools (`execute_sql`, `forecast`,
> `analyze_contribution`, `detect_anomalies`) enforce all job-level guardrails
> and settings (`write_mode`, `maximum_bytes_billed`, `job_timeout_ms`,
> `max_query_result_rows`, `application_name`, `compute_project_id`,
> `location`, `job_labels`, `kms_key_name`, and `default_project_id`). Metadata tools apply `location`,
> `application_name` (user agent), `default_project_id`, and (where applicable)
> `default_dataset_id`. `ask_data_insights` applies only
> `max_query_result_rows` and `default_project_id`, always uses the `"global"`
> location, and ignores the other job-level fields. `search_catalog` applies
> `application_name` (user agent), `default_project_id`, and `location`
> (falling back to `"global"`), and does not enforce `compute_project_id`.

## Built-in BigQuery Skills

This package includes curated [agentskills.io](https://agentskills.io) skills
(`"bigquery-ai-ml"` and `"bigquery-graph"`) that can be attached alongside
`BigQueryToolset` using `SkillToolset`:

```python
import google.auth
from google.adk.agents import LlmAgent
from google.adk.integrations.bigquery import BigQueryCredentialsConfig
from google.adk.integrations.bigquery import BigQueryToolset
from google.adk.integrations.bigquery import get_bigquery_skill
from google.adk.tools.skill_toolset import SkillToolset

credentials, _ = google.auth.default()

agent = LlmAgent(
    name="bigquery_analyst",
    instruction="Analyze BigQuery data with SQL, AI/ML, and Graph queries.",
    tools=[
        BigQueryToolset(
            credentials_config=BigQueryCredentialsConfig(
                credentials=credentials
            ),
        ),
        SkillToolset(
            skills=[
                get_bigquery_skill("bigquery-ai-ml"),
                get_bigquery_skill("bigquery-graph"),
            ]
        ),
    ],
)
```

## Related Documentation and Samples

- [BigQueryToolset Developer Guide](https://github.com/google/adk-python/blob/main/docs/guides/integrations/bigquery/bigquery_toolset/index.md)
- [BigQuery Sample Agent](https://github.com/google/adk-python/tree/main/contributing/samples/integrations/bigquery)
- [ADK BigQuery Tools Documentation](https://adk.dev/integrations/bigquery/)

## Version History and Feature Availability

Minimum `google-adk` version required for major BigQuery toolset capabilities
(`Release Date` uses the PyPI upload date in UTC). For full release notes and
subsequent updates, see
[CHANGELOG.md](https://github.com/google/adk-python/blob/main/CHANGELOG.md)
and the
[commit history](https://github.com/google/adk-python/commits/main/src/google/adk/integrations/bigquery).

| Capability | ADK Version | Release Date | Author |
| :--- | :--- | :--- | :--- |
| [Add customized `BigQueryTool` wrapper and credentials foundation](https://github.com/google/adk-python/commit/756a32603375f648702e3c4400a033d3746841fa) | [v1.1.0](https://github.com/google/adk-python/releases/tag/v1.1.0) | 2025-05-28 | [@seanzhougoogle](https://github.com/seanzhougoogle) |
| [Add BigQuery first-party tools (`BigQueryToolset`, metadata tools, and `execute_sql`)](https://github.com/google/adk-python/commit/d6c6bb4b2489a8b7a4713e4747c30d6df0c07961) | [v1.1.1](https://github.com/google/adk-python/releases/tag/v1.1.1) | 2025-05-29 | [@shobsi](https://github.com/shobsi) |
| [Use BigQuery OAuth scope by default in `BigQueryCredentialsConfig`](https://github.com/google/adk-python/commit/ba5b80d5d774ff5fdb61bd43b7849057da2b4edf) | [v1.2.0](https://github.com/google/adk-python/releases/tag/v1.2.0) | 2025-06-04 | [@shobsi](https://github.com/shobsi) |
| [Introduce `BigQueryToolConfig` and write-protection modes (`WriteMode`)](https://github.com/google/adk-python/commit/6c999caa41dca3a6ec146ea42b0a794b14238ec2) | [v1.3.0](https://github.com/google/adk-python/releases/tag/v1.3.0) | 2025-06-12 | [@shobsi](https://github.com/shobsi) |
| [Set explicit project ID on the BigQuery client for non-ADC environments](https://github.com/google/adk-python/commit/6d174eba305a51fcf2122c0fd481378752d690ef) | [v1.4.1](https://github.com/google/adk-python/releases/tag/v1.4.1) | 2025-06-19 | [@shobsi](https://github.com/shobsi) |
| [Support ADC and service account credentials in `BigQueryCredentialsConfig`](https://github.com/google/adk-python/commit/2f716ada7fbcf8e03ff5ae16ce26a80ca6fd7bf6) | [v1.4.2](https://github.com/google/adk-python/releases/tag/v1.4.2) | 2025-06-20 | [@shobsi](https://github.com/shobsi) |
| [Support session-scoped protected writes (`WriteMode.PROTECTED`) in `execute_sql`](https://github.com/google/adk-python/commit/dc43d518c90b44932b3fdedd33fca9e6c87704e2) | [v1.6.1](https://github.com/google/adk-python/releases/tag/v1.6.1) | 2025-07-10 | [@shobsi](https://github.com/shobsi) |
| [Handle non-JSON-serializable SQL result values (e.g., `datetime`, `BIGNUMERIC`) in `execute_sql`](https://github.com/google/adk-python/commit/13ff009d34836a80f107cb43a632df15f7c215e4) | [v1.8.0](https://github.com/google/adk-python/releases/tag/v1.8.0) | 2025-07-23 | [@shobsi](https://github.com/shobsi) |
| [Add `ask_data_insights` tool for natural-language BigQuery analytics](https://github.com/google/adk-python/commit/47b88d2b06d247a698915ebf74564dbb5d81153e) | [v1.13.0](https://github.com/google/adk-python/releases/tag/v1.13.0) | 2025-08-27 | Google Team Member |
| [Add `application_name` tracking support to `BigQueryToolConfig`](https://github.com/google/adk-python/commit/11a2ffe35adbae977b49ceccf0e76e20c6dc90b6) | [v1.14.0](https://github.com/google/adk-python/releases/tag/v1.14.0) | 2025-09-10 | [@shobsi](https://github.com/shobsi) |
| [Add `compute_project_id` guardrail to `BigQueryToolConfig`](https://github.com/google/adk-python/commit/2eddc5e4d3cba7f40b34cbde5fde395ce329c07f) | [v1.14.0](https://github.com/google/adk-python/releases/tag/v1.14.0) | 2025-09-10 | [@shobsi](https://github.com/shobsi) |
| [Add `forecast` time-series forecasting tool (`AI.FORECAST`)](https://github.com/google/adk-python/commit/0935a40011a3276ee7f7fa3b91678b4d63f22ba5) | [v1.14.0](https://github.com/google/adk-python/releases/tag/v1.14.0) | 2025-09-10 | Google Team Member |
| [Enforce strict config validation (`extra="forbid"`) in `BigQueryToolConfig` and `BigQueryCredentialsConfig`](https://github.com/google/adk-python/commit/45c1fcc84fe10806d253f0e483d9fdb66bed1c26) | [v1.14.0](https://github.com/google/adk-python/releases/tag/v1.14.0) | 2025-09-10 | [@shobsi](https://github.com/shobsi) |
| [Add `location` configuration to `BigQueryToolConfig`](https://github.com/google/adk-python/commit/4c00b86e33d51b6a728180d8accb81f7a8aa4fc2) | [v1.14.1](https://github.com/google/adk-python/releases/tag/v1.14.1) | 2025-09-15 | [@shobsi](https://github.com/shobsi) |
| [Add `dry_run` support to `execute_sql`](https://github.com/google/adk-python/commit/960eda3d1f2f46dc93a365eb3de03dc3483fe9bb) | [v1.16.0](https://github.com/google/adk-python/releases/tag/v1.16.0) | 2025-10-09 | Google Team Member |
| [Add `analyze_contribution` BigQuery ML contribution analysis tool](https://github.com/google/adk-python/commit/4bb089d386d4e8133e9aadbba5c42d31ff281cf6) | [v1.16.0](https://github.com/google/adk-python/releases/tag/v1.16.0) | 2025-10-09 | [@hmchen-github](https://github.com/hmchen-github) |
| [Add `detect_anomalies` BigQuery ML anomaly detection tool](https://github.com/google/adk-python/commit/9851340ad1df86d6f5c21e8984199573f239bb2b) | [v1.18.0](https://github.com/google/adk-python/releases/tag/v1.18.0) | 2025-11-05 | Google Team Member |
| [Add `get_job_info` metadata tool](https://github.com/google/adk-python/commit/64294572c1c93590aa3c221015a5cb9b440ee948) | [v1.18.0](https://github.com/google/adk-python/releases/tag/v1.18.0) | 2025-11-05 | [@dongyuj1](https://github.com/dongyuj1) |
| [Add per-tool user agent and job labels for BigQuery API calls](https://github.com/google/adk-python/commit/c0be1df0521cfd4b84585f404d4385b80d08ba59) | [v1.19.0](https://github.com/google/adk-python/releases/tag/v1.19.0) | 2025-11-20 | [@shobsi](https://github.com/shobsi) |
| [Add `maximum_bytes_billed` guardrail to `BigQueryToolConfig`](https://github.com/google/adk-python/commit/ffbb0b37e128de50ebf57d76cba8b743a8b970d5) | [v1.19.0](https://github.com/google/adk-python/releases/tag/v1.19.0) | 2025-11-20 | Google Team Member |
| [Prevent `detect_anomalies` and `analyze_contribution` from mutating shared `write_mode` config](https://github.com/google/adk-python/commit/5adbf95a0ab0657dd7df5c4a6bac109d424d436e) | [v1.19.0](https://github.com/google/adk-python/releases/tag/v1.19.0) | 2025-11-20 | [@shobsi](https://github.com/shobsi) |
| [Propagate `application_name` as the `adk-bigquery-application-name` job label](https://github.com/google/adk-python/commit/f13a11e1dc27c5aa46345154fbe0eecfe1690cbb) | [v1.19.0](https://github.com/google/adk-python/releases/tag/v1.19.0) | 2025-11-20 | [@shobsi](https://github.com/shobsi) |
| [Add custom `job_labels` support to `BigQueryToolConfig`](https://github.com/google/adk-python/commit/b807d62fe35a5de4e1efd37f38230edcf5f992ad) | [v1.20.0](https://github.com/google/adk-python/releases/tag/v1.20.0) | 2025-12-03 | [@Faraaz1994](https://github.com/Faraaz1994) |
| [Support externally managed access tokens (`external_access_token_key`)](https://github.com/google/adk-python/commit/3cf43e3842d9987499ea70d6f63d6e1c4d4a07db) | [v1.25.0](https://github.com/google/adk-python/releases/tag/v1.25.0) | 2026-02-11 | [@shobsi](https://github.com/shobsi) |
| [Add `search_catalog` semantic discovery tool via Dataplex Catalog](https://github.com/google/adk-python/commit/82c2eefb27313c5b11b9e9382f626f543c53a29e) | [v1.27.0](https://github.com/google/adk-python/releases/tag/v1.27.0) | 2026-03-12 | [@sahaajaaa](https://github.com/sahaajaaa) |
| [Enforce job-label limits and reserved `adk-bigquery-*` prefix](https://github.com/google/adk-python/commit/8c4ff74e7d70cf940f54f6d7735f001495ce75d5) | [v1.27.0](https://github.com/google/adk-python/releases/tag/v1.27.0) | 2026-03-12 | [@shobsi](https://github.com/shobsi) |
| [Auto-refresh directly provided credentials when token is missing (`GoogleCredentialsManager`)](https://github.com/google/adk-python/commit/1445ad5069841e446328e0856553f69a6699f0f4) | [v1.29.0](https://github.com/google/adk-python/releases/tag/v1.29.0) | 2026-04-09 | [@shobsi](https://github.com/shobsi) |
| [Add built-in `bigquery-ai-ml` first-party skill](https://github.com/google/adk-python/commit/4030c0d0167b348cf2e4c941c8610aa6ede28275) | [v1.29.0](https://github.com/google/adk-python/releases/tag/v1.29.0) | 2026-04-09 | [@haiyuan-eng-google](https://github.com/haiyuan-eng-google) |
| [Promote BigQuery tools to Stable](https://github.com/google/adk-python/commit/abcf14c166baf4f8cc6e919b1eb4c063bf3a92af) | [v1.30.0](https://github.com/google/adk-python/releases/tag/v1.30.0) | 2026-04-13 | [@shobsi](https://github.com/shobsi) |
| [Migrate package to `google.adk.integrations.bigquery`](https://github.com/google/adk-python/commit/162279358c1327a36e69c16f47f2fc3447ed9d0c) | [v2.0.0](https://github.com/google/adk-python/releases/tag/v2.0.0) | 2026-05-19 | [@sasha-gitg](https://github.com/sasha-gitg) et al. |
| [Add built-in `bigquery-graph` skill for GQL and SQL/PGQ queries](https://github.com/google/adk-python/commit/f1a0a1480bbcd3d6a23fbe75630303c9f8a9720d) | [v2.6.0](https://github.com/google/adk-python/releases/tag/v2.6.0) | 2026-07-30 | Google Team Member |
| [Add SQL injection guardrails across BigQuery tools](https://github.com/google/adk-python/commit/d6290a0b2e344a92b8879acfeab02e4252d1b47c) | [v2.8.0](https://github.com/google/adk-python/releases/tag/v2.8.0) | 2026-08-26 | [@shobsi](https://github.com/shobsi) |
| [Support hyphenated column names and stricter table/column identifier validation](https://github.com/google/adk-python/commit/b736b0d142acefd8ac9bc3d7b4acd1ef664c4282) | [v2.9.0](https://github.com/google/adk-python/releases/tag/v2.9.0) | 2026-09-10 | [@shobsi](https://github.com/shobsi) |
| [Add `default_project_id` and `default_dataset_id` to `BigQueryToolConfig`](https://github.com/google/adk-python/commit/6f301fcc6b7a31d61c35d606e8a5968769ffd357) | [v2.10.0](https://github.com/google/adk-python/releases/tag/v2.10.0) | 2026-09-25 | [@wukath](https://github.com/wukath) |
| [Tighten `WriteMode.PROTECTED` to reject writes without a session-dataset destination](https://github.com/google/adk-python/commit/8b883d07147f62f8e9979ec8e6b1205437d60f4f) | [v2.10.0](https://github.com/google/adk-python/releases/tag/v2.10.0) | 2026-09-25 | [@GWeale](https://github.com/GWeale) |
| [Add Cloud KMS (`kms_key_name`) CMEK encryption support](https://github.com/google/adk-python/commit/4d06641e7dff5f2f2fa77feea24f68885110cf6d) | [v2.11.0](https://github.com/google/adk-python/releases/tag/v2.11.0) | 2026-10-02 | [@vishal-bulbule](https://github.com/vishal-bulbule) |
| [Run BigQuery tools off the event loop via async adapter](https://github.com/google/adk-python/commit/497b65b14b3337a0450e7452c215cf1204d3bb7b) | [v2.11.0](https://github.com/google/adk-python/releases/tag/v2.11.0) | 2026-10-02 | [@yumizu-da](https://github.com/yumizu-da) |
| [Encrypt Google credentials in session state with Cloud KMS (`BaseGoogleCredentialsConfig`)](https://github.com/google/adk-python/commit/42a17a9fd2f14d466f8903f2ba776c90e871455f) | [v2.12.0](https://github.com/google/adk-python/releases/tag/v2.12.0) | 2026-10-13 | [@guillaumeblaquiere](https://github.com/guillaumeblaquiere) |
| [Make built-in BigQuery skills discoverable and loadable via `get_bigquery_skill`](https://github.com/google/adk-python/commit/665945db17579b68d0586f482b5d715c3e5f62c5) | [v2.14.0](https://github.com/google/adk-python/releases/tag/v2.14.0) | 2026-11-07 | Google Team Member |
| [Add `search_scope` support to `ask_data_insights`](https://github.com/google/adk-python/commit/9eb6d9d93aff15278f27337348a3cb8e527624fb) | [v2.15.0](https://github.com/google/adk-python/releases/tag/v2.15.0) | 2026-11-20 | Google Team Member |
