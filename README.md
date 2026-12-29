# Agent Development Kit (ADK) 2.0

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/google/adk-python/blob/main/LICENSE)
[![PyPI version](https://img.shields.io/pypi/v/google-adk.svg)](https://pypi.org/project/google-adk/)
[![Python versions](https://img.shields.io/pypi/pyversions/google-adk.svg)](https://pypi.org/project/google-adk/)
[![PyPI downloads](https://static.pepy.tech/badge/google-adk/month)](https://pepy.tech/project/google-adk)
[![Continuous Integration](https://github.com/google/adk-python/actions/workflows/continuous-integration.yml/badge.svg)](https://github.com/google/adk-python/actions/workflows/continuous-integration.yml)
[![Docs](https://img.shields.io/badge/docs-latest-blue.svg)](https://adk.dev/)
[![r/agentdevelopmentkit](https://img.shields.io/badge/Reddit-r%2Fagentdevelopmentkit-FF4500?style=flat&logo=reddit&logoColor=white)](https://www.reddit.com/r/agentdevelopmentkit/)
<a href="https://codewiki.google/github.com/google/adk-python"><img src="https://www.gstatic.com/_/boq-sdlc-agents-ui/_/r/Mvosg4klCA4.svg" alt="Ask Code Wiki" height="20"></a>

<h2 align="center">
  <img src="https://raw.githubusercontent.com/google/adk-python/main/assets/agent-development-kit.png" width="256"/>
</h2>
<h3 align="center">
  An open-source, code-first Python framework for building, evaluating, and deploying sophisticated AI agents with flexibility and control.
</h3>
<h3 align="center">
  Important Links:
  <a href="https://adk.dev/">Docs</a>,
  <a href="https://github.com/google/adk-recipes">Samples</a> &
  <a href="https://github.com/google/adk-web">ADK Web</a>.
</h3>
<h3 align="center">
  ADK in other languages:
  <a href="https://github.com/google/adk-java">ADK Java</a>,
  <a href="https://github.com/google/adk-kotlin">ADK Kotlin</a>,
  <a href="https://github.com/google/adk-go">ADK Go</a> &
  <a href="https://github.com/google/adk-js">ADK TypeScript</a>.
</h3>

Agent Development Kit (ADK) is a flexible and modular framework that applies
software development principles to AI agent creation. It is designed to
simplify building, deploying, and orchestrating agent workflows, from simple
tasks to complex systems. While optimized for Gemini, ADK is
[model-agnostic](https://adk.dev/agents/models/), deployment-agnostic, and
compatible with other frameworks.

## ✨ Key Features

- **Workflow Runtime**: A
  [graph-based execution engine](https://adk.dev/graphs/) for composing
  deterministic execution flows for agentic apps, with support for routing,
  fan-out/fan-in, loops, retry, state management, dynamic nodes,
  human-in-the-loop, and nested workflows.

- **Task API**:
  [Structured agent-to-agent delegation](https://adk.dev/workflows/collaboration/)
  with multi-turn task mode, single-turn controlled output, mixed delegation
  patterns, human-in-the-loop, and task agents as workflow nodes.

- **Modular Multi-Agent Systems**: Design scalable applications by composing
  multiple specialized agents into flexible hierarchies.

- **Rich Tool Ecosystem**: Utilize pre-built tools, custom functions,
  OpenAPI specs, MCP tools or integrate existing tools to give agents diverse
  capabilities, including tight integration with the Google ecosystem.

- **Code-First Development**: Define agent logic, tools, and orchestration
  directly in Python for ultimate flexibility, testability, and versioning.

- **Agent Config**: Build agents without code. Check out the
  [Agent Config](https://adk.dev/agents/config/) feature.

- **Tool Confirmation**: A [tool confirmation flow (HITL)](https://adk.dev/tools-custom/confirmation/) that can guard tool execution with explicit confirmation and custom input.

- **Live and Voice Agents**: Build
  [real-time voice, audio, and video agents](https://adk.dev/live/) with
  bidirectional streaming.

- **Agent2Agent (A2A)**: Expose an agent to other agents, or call remote
  agents, over the [A2A protocol](https://adk.dev/a2a/).

- **Built-in Evaluation**: [Evaluate](https://adk.dev/evaluate/) an agent's
  final response and its step-by-step trajectory against test cases.

- **Deploy Anywhere**: Easily containerize and deploy agents on Cloud Run or
  scale seamlessly with Agent Runtime on Gemini Enterprise Agent Platform
  (formerly Vertex AI Agent Engine).

## 🚀 Installation

### Stable Release (Recommended)

You can install the latest stable version of ADK using `pip`:

```bash
pip install google-adk
```

**Requirements:** Python 3.11+.

For transitive dependency protection, we recommend installing with our companion
constraints files (for Python 3.11 to 3.15).

Choose the constraints file matching your Python version:

```bash
# For example, for Python 3.11
curl -fL -o constraints-3.11.txt https://raw.githubusercontent.com/google/adk-python/main/constraints-3.11.txt &&
  python3.11 -m pip install google-adk -c constraints-3.11.txt &&
  rm constraints-3.11.txt
```

To install optional integrations, you can use the following command:

```bash
pip install "google-adk[extensions]"
```

The release cadence is roughly bi-weekly.

### Development Version

Bug fixes and new features are merged into the main branch on GitHub first. If you need access to changes that haven't been included in an official PyPI release yet, you can install directly from the main branch:

```bash
pip install git+https://github.com/google/adk-python.git@main
```

Note: The development version is built directly from the latest code commits. While it includes the newest fixes and features, it may also contain experimental changes or bugs not present in the stable release. Use it primarily for testing upcoming changes or accessing critical fixes before they are officially released.

## Quick Start

Create an agent project:

```bash
adk create my_agent
```

The command asks which model to use and how to authenticate, for example with
a Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey).
In the `my_agent` folder it writes `agent.py`, `__init__.py`, a `.env` file
that holds the key, and a `.gitignore` that lists `.env`.

> **Beginner Note:** ADK applications are built using two main classes:
> **`Agent`** (defines an AI's instructions, tools, and behavior) and
> **`Workflow`** (orchestrates agents and tasks in a graph-based flow).

`agent.py` defines `root_agent`, the entry point that ADK runs. It can be an
`Agent` or a `Workflow`.

### Agent

```python
from google.adk import Agent

root_agent = Agent(
    name="greeting_agent",
    model="gemini-3.5-flash",
    instruction="You are a helpful assistant. Greet the user warmly.",
)
```

### Workflow

```python
from google.adk import Agent, Workflow

generate_fruit_agent = Agent(
    name="generate_fruit_agent",
    instruction="Return the name of a random fruit. Return only the name.",
)

generate_benefit_agent = Agent(
    name="generate_benefit_agent",
    instruction="Tell me a health benefit about the specified fruit.",
)

root_agent = Workflow(
    name="root_agent",
    edges=[("START", generate_fruit_agent, generate_benefit_agent)],
)
```

### Run Locally

```bash
# Interactive CLI
adk run path/to/my_agent

# Web UI (supports multi-agent directories or pointing directly to a single agent folder)
adk web path/to/agents_dir
```

### Development UI

A built-in development UI to help you test, evaluate, debug, and showcase your agent(s).

[![ADK Web UI](https://raw.githubusercontent.com/google/adk-python/main/assets/adk-web-dev-ui.png)](https://youtu.be/TEjqk0eeNy8)

[![Watch on YouTube](https://img.shields.io/badge/YouTube-Watch%20ADK%20Web%20Demo-FF0000?style=flat&logo=youtube&logoColor=white)](https://youtu.be/TEjqk0eeNy8)

### Evaluate Agents

`adk eval` needs the evaluation dependencies:

```bash
pip install "google-adk[eval]"
```

The bundled sample calls a live model. Set `GOOGLE_API_KEY` for the Gemini API
or configure Vertex AI. See
[how evaluation runs](https://github.com/google/adk-python/blob/main/contributing/samples/evaluation/README.md#how-evaluation-runs)
for details. Then run the sample from the root of a clone of this repo:

```bash
adk eval \
    contributing/samples/evaluation/home_automation_agent \
    contributing/samples/evaluation/basic_criteria/home_automation.evalset.json \
    --config_file_path contributing/samples/evaluation/basic_criteria/eval_config.json
```

### 🚀 Deployment Options

Deploying the Agent Locally with Docker Container:

```bash
adk deploy docker --with_ui <agent-folder>
```

Deploying the Agent in Google Cloud (Cloud Run)

```bash
adk deploy cloud_run --with_ui <agent-folder>
```

To set environment variables on the deployed service, pass `--env` once per
variable:

```bash
adk deploy cloud_run --with_ui --env GOOGLE_GENAI_USE_ENTERPRISE=1 <agent-folder>
```

`adk deploy agent_engine` deploys to
[Agent Runtime](https://adk.dev/deploy/agent-runtime/) and `adk deploy gke` to
[Google Kubernetes Engine](https://adk.dev/deploy/gke/). See
[Deploying Your Agent](https://adk.dev/deploy/) for every option.

## 📚 Documentation

- **Getting Started**: https://adk.dev/
- **Guides**: See
  [`docs/guides/`](https://github.com/google/adk-python/tree/main/docs/guides)
  for task-oriented walkthroughs of agents, tools, events, plugins, and
  workflows.
- **Samples**: See
  [`contributing/samples/`](https://github.com/google/adk-python/tree/main/contributing/samples)
  for runnable example agents.

## 🤝 Contributing

We welcome contributions from the community! Whether it's bug reports, feature requests, documentation improvements, or code contributions, please see our:

- [General contribution guideline and flow](https://adk.dev/community/contributing-guide/).
- [Code Contributing Guidelines](https://github.com/google/adk-python/blob/main/CONTRIBUTING.md) to get started.

## Community Repo

We have the [adk-python-community repo](https://github.com/google/adk-python-community) that is home to a growing ecosystem of community-contributed tools, third-party
service integrations, and deployment scripts that extend the core capabilities
of the ADK.

## Vibe Coding

If you want to develop an agent via vibe coding, the [llms.txt](https://adk.dev/llms.txt) and [llms-full.txt](https://adk.dev/llms-full.txt) files published on the ADK documentation site can be used as context for an LLM. The former is a summarized version, while the latter contains the full documentation for LLMs with a large context window.

## 📄 License

This project is licensed under the Apache 2.0 License — see the
[LICENSE](https://github.com/google/adk-python/blob/main/LICENSE) file for details.

______________________________________________________________________

*Happy Agent Building!*
