# How to contribute

We'd love to accept your patches and contributions to this project.

- [How to contribute](#how-to-contribute)
- [Before you begin](#before-you-begin)
  - [Sign our Contributor License Agreement](#sign-our-contributor-license-agreement)
  - [Review our community guidelines](#review-our-community-guidelines)
  - [Code reviews](#code-reviews)
  - [How an accepted pull request lands](#how-an-accepted-pull-request-lands)
- [Contribution workflow](#contribution-workflow)
  - [Finding Issues to Work On](#finding-issues-to-work-on)
  - [Requirement for PRs](#requirement-for-prs)
  - [Large or Complex Changes](#large-or-complex-changes)
  - [When We May Close a PR Early](#when-we-may-close-a-pr-early)
  - [CLA and Inactive PR Follow-Up](#cla-and-inactive-pr-follow-up)
  - [Testing Requirements](#testing-requirements)
    - [Unit Tests](#unit-tests)
    - [Manual End-to-End (E2E) Tests](#manual-end-to-end-e2e-tests)
  - [Documentation](#documentation)
- [Development Setup](#development-setup)
- [Contributing Resources](#contributing-resources)
- [AI-Assisted Development](#ai-assisted-development)

## Before you begin

### Sign our Contributor License Agreement

Contributions to this project must be accompanied by a
[Contributor License Agreement](https://cla.developers.google.com/about) (CLA).
You (or your employer) retain the copyright to your contribution; this simply
gives us permission to use and redistribute your contributions as part of the
project.

If you or your current employer have already signed the Google CLA (even if it
was for a different project), you probably don't need to do it again.

Visit <https://cla.developers.google.com/> to see your current agreements or to
sign a new one.

If the `cla/google` check fails after you have signed, check that:

1. Every commit's author email (`git log --format='%ae'`) matches an email on
   both your Google CLA and your [GitHub account](https://github.com/settings/emails)
   (not a GitHub `noreply` address unless registered on the CLA).
1. No commit message includes a `Co-Authored-By:` trailer for an AI assistant
   or another email without a signed CLA.

### Review our community guidelines

This project follows
[Google's Open Source Community Guidelines](https://opensource.google/conduct/).

### Code reviews

All submissions, including submissions by project members, require review. We
use GitHub pull requests for this purpose. Consult
[GitHub Help](https://help.github.com/articles/about-pull-requests/) for more
information on using pull requests.

### How an accepted pull request lands

ADK is developed in an internal repository and mirrored to GitHub with
[Copybara](https://github.com/google/copybara). An accepted pull request is
often landed internally and then mirrored back out, with your authorship
preserved on the resulting commit. GitHub shows that as a *closed* pull request
rather than a merged one, and your change appears on `main` as a separate
commit.

So a closed pull request does not on its own mean the change was rejected. When
a pull request lands this way, we comment on it with the commit that carries
your change and add the `merged` label. If a pull request is closed without
either, please ask on it.

## Contribution workflow

### Finding Issues to Work On

- Browse issues labeled **`good first issue`** (newcomer-friendly) or **`help wanted`** (general contributions).
- For other issues, please kindly ask before contributing to avoid
  duplication.

### Requirement for PRs

- All PRs, other than small documentation or typo fixes, should have an Issue
  associated. If a relevant issue doesn't exist, please create one first or
  (except for [Large or Complex Changes](#large-or-complex-changes)) describe
  the bug or feature directly within the PR description, following the
  structure of our issue templates.
- Keep PRs small and focused—one concern per PR. Most quickly reviewed PRs
  keep production source additions under ~300 lines. If a PR adds more than
  ~500 lines of non-generated production source code or touches 15+ non-test,
  non-generated files for a non-mechanical change, maintainers may ask you to
  split it into smaller, self-contained PRs first. Unit tests, auto-generated
  fixtures or golden files, dead-code deletions, and constraint file updates
  (`constraints-*.txt`) do not count against this size guideline—thorough tests
  are always welcome.
- Keep new source files private by default: every new `.py` file under
  `src/google/adk/` must start with a leading `_` (re-export intentional public
  symbols through `__init__.py` and `__all__`), and name helpers shared across
  modules without a leading `_` inside a `_`-prefixed file (see
  `.agents/skills/adk-style/references/visibility.md`).
- For bug fixes or features, please provide logs or screenshots after the fix
  is applied to help reviewers better understand the fix.
- Please include a `Testing Plan` section in your PR describing the exact
  tests you ran and their passing results. See [Testing Requirements](#testing-requirements)
  for more details.

### Large or Complex Changes

Before investing significant effort in any of the following higher-impact
changes, please open a brief GitHub Issue to align on direction with
maintainers (no formal RFC template is required):

- Adding new top-level public APIs (`__all__` exports), CLI commands, FastAPI
  endpoints, or changing existing public base-class or persisted model
  signatures (`Runner`, `BaseAgent`, `LlmAgent`, `BaseNode`, `Workflow`,
  `BasePlugin`, `BaseSessionService`, `BaseArtifactService`,
  `BaseMemoryService`, `Event`, `EventActions`, `LlmResponse`, `Session`,
  `ArtifactVersion`, `MemoryEntry`, or SQLAlchemy `sessions/schemas/` tables).
- Adding new third-party dependencies (`pyproject.toml` / `constraints-*.txt`)
  or introducing a new package under `src/google/adk/integrations/` (for
  community-maintained third-party integrations, see
  [adk-python-community](https://github.com/google/adk-python-community)).
- Adding a new standalone sample directory under `contributing/samples/` (for
  standalone end-to-end sample apps, see
  [adk-recipes](https://github.com/google/adk-recipes)).

### When We May Close a PR Early

To keep review turnaround fast for everyone, maintainers may politely close a
PR early (with an explanation and an invitation to discuss or reopen) when it
falls into one of these patterns:

- **Architectural mismatch or breaking public contracts:**
  - Building a parallel orchestration loop or side-channel state machine
    instead of composing through ADK's `BaseNode` / `Workflow` or `BasePlugin`
    extension points.
  - Adding feature-specific flags or transient internal bookkeeping fields to
    core runtime classes (`Runner`, `LlmAgent`) or persisted models (`Event`,
    `EventActions`, `LlmResponse`, `Session`, `ArtifactVersion`, `MemoryEntry`)
    when a `BasePlugin`, `RunConfig`, `custom_metadata`, or service decorator
    is the right boundary.
  - Breaking existing public APIs or base-class method signatures without a
    deprecation path, or relying on single-process global memory state for
    durable or multi-instance concerns.
- **Unfocused, multi-concern PRs:** Bundling unrelated bug fixes, features, or
  broad formatting churn into a single PR.
- **Unverified submissions or weak tests (including unreviewed AI-generated
  PRs):** We welcome AI-assisted development (see
  [AI-Assisted Development](#ai-assisted-development)), provided the author
  personally understands, runs, and takes ownership of every line in the diff.
  PRs that contradict their diff, leave only unmodified template boilerplate
  without problem/solution/verification details, lack reproducible test
  evidence, rely on synthetic bugs that only reproduce by mocking out the
  changed unit itself or contradicting real ADK or SDK behavior (standard
  offline mocks of external network or LLM boundaries are expected), or add
  unrelated tests or tests that permanently skip in CI (for example,
  `pytest.importorskip` on packages not included in the `test` extra) under
  `tests/unittests/` may be closed early.
- **Low-value churn, promotional content, or duplicates:** Inserting
  third-party commercial promotions or issue-discussion notes into `docs/` or
  `contributing/samples/`, adding translated copies of `README.md` (this
  repository maintains English as the single source of truth), or duplicating
  an open PR or behavior already fixed on `main`.

### CLA and Inactive PR Follow-Up

- **Unsigned CLA:** Google cannot review or import contributions until the
  `cla/google` check passes. If a PR stays open for **30 days** without a
  passing CLA, maintainers may post a reminder with troubleshooting steps; if
  it remains unresolved after a **14-day grace period**, we may politely
  close the PR to keep the queue tidy.
- **Inactive Drafts, conflicts, or pending revisions:** When a PR is waiting on
  contributor updates (Draft status, unresolved merge conflicts, or requested
  changes) and receives no response for **14 days** after a maintainer
  follow-up comment, maintainers may close it to keep the queue tidy.
- Closing an inactive or CLA-pending PR is never a permanent rejection—once
  your CLA passes or your branch is rebased and ready, please comment to
  reopen it or open a new PR.

### Testing Requirements

To maintain code quality and prevent regressions, all code changes must include
comprehensive tests and, when applicable, verifiable end-to-end (E2E) evidence.

#### Unit Tests

Please add or update unit tests for your change. Please include a summary of
passed `pytest` results.

Requirements for unit tests:

- **Coverage:** Cover new features, edge cases, error conditions, and typical
  use cases.
- **Location:** Add or update tests under `tests/unittests/`, following
  existing naming conventions (e.g., `test_<module>_<feature>.py`).
- **Framework:** Use `pytest`. Tests should be:
  - Fast and isolated.
  - Written clearly with descriptive names.
  - Free of external dependencies (use mocks or fixtures as needed).
- **Quality:** Aim for high readability and maintainability; include
  docstrings or comments for complex scenarios.

#### Manual End-to-End (E2E) Tests

Manual E2E tests ensure integrated flows work as intended. Your tests should
cover all scenarios. Sometimes, it's also good to ensure relevant functionality
is not impacted.

Depending on your change:

- **ADK Web:**

  - Use the `adk web` to verify functionality.
  - Capture and attach relevant screenshots demonstrating the UI/UX changes
    or outputs.
  - Label screenshots clearly in your PR description.

- **Runner:**

  - Provide the testing setup. For example, the agent definition, and the
    runner setup.
  - Execute the `runner` tool to reproduce workflows.
  - Include the command used and console output showing test results.
  - Highlight sections of the log that directly relate to your change.

### Documentation

For any changes that impact user-facing documentation (guides, API reference,
tutorials), please open a PR in the
[adk-docs](https://github.com/google/adk-docs) repository to update the relevant
part before or alongside your code PR.

## Development Setup

1. **Clone the repository:**

   ```shell
   gh repo clone google/adk-python
   cd adk-python
   ```

1. **Install uv:**

   Check out
   [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/).

1. **Setup Development Tools:**

   We use `pre-commit` for code formatting and license enforcement,
   `tox` with `tox-uv` for isolated multi-version testing, and
   `addlicense` for Apache 2.0 license headers.

   ```shell
   uv tool install pre-commit
   uv tool install tox --with tox-uv
   ```

   Optionally, install Google's `addlicense` tool for license header
   checks (requires Go):

   ```shell
   go install github.com/google/addlicense@latest
   ```

   If `addlicense` is not installed, the pre-commit hook will be
   skipped and CI will catch missing headers.

   Install the git hooks to automatically format and check your code
   before committing:

   ```shell
   pre-commit install
   ```

   The pre-commit hooks run formatters (`ruff`, `isort`, `pyink`,
   `addlicense`, `mdformat`) and checks (`codespell`, ADK compliance and
   documentation checks) automatically on each commit. See
   `.pre-commit-config.yaml` for the full list.

1. **Create virtual environment and install dependencies:**

   ```shell
   uv venv --python "python3.11" ".venv"
   source .venv/bin/activate
   uv sync --all-extras
   ```

1. **Run unit tests locally (Fast):**

   If you just want to run tests quickly while developing, run `pytest`:

   ```shell
   pytest ./tests/unittests
   ```

1. **Run multi-version unit tests (Required before PR):**

   ADK guarantees compatibility across Python versions. You must run the full test suite across all supported versions using `tox`. This will execute tests in pristine, isolated environments.

   ```shell
   tox
   ```

   _(Note: `uv` will automatically download any Python interpreters you are missing!)_

1. **Auto-format the code:**

   If you installed the git hooks in Step 3, this happens automatically on commit. To run it manually across all files:

   ```shell
   pre-commit run --all-files
   ```

1. **Build the wheel file:**

   ```shell
   uv build
   ```

1. **Test the locally built wheel file:** Have a simple testing folder setup as
   mentioned in the
   [quickstart](https://adk.dev/get-started/).

   Then following below steps to test your changes:

   Create a clean venv and activate it:

   ```shell
   VENV_PATH=~/venvs/adk-quickstart
   ```

   ```shell
   command -v deactivate >/dev/null 2>&1 && deactivate
   ```

   ```shell
   rm -rf $VENV_PATH \
     && python3 -m venv $VENV_PATH \
     && source $VENV_PATH/bin/activate
   ```

   Install the locally built wheel file:

   ```shell
   pip install dist/google_adk-<version>-py3-none-any.whl
   ```

## Contributing Resources

[Contributing folder](https://github.com/google/adk-python/tree/main/contributing)
has resources that are helpful for contributors.

## AI-Assisted Development

This repo includes built-in skills for AI coding agents
(Antigravity, Gemini CLI, Claude Code, and others) to help with ADK
development:

- **`adk-setup`** — Set up the local development environment: install
  dependencies, configure pre-commit hooks, verify the setup.
- **`adk-agent-builder`** — Build, test, and iterate on ADK agents:
  function nodes, LLM agent nodes, routing, fan-out, human-in-the-loop,
  and session state.
- **`adk-architecture`** — ADK internals: the runner, node contracts,
  context, resumption, observability.
- **`adk-debug`** — Debug ADK agents: inspect sessions, trace event
  flows, check LLM requests/responses, diagnose tool call issues.
  Supports both `adk web` (browser UI) and `adk run` (CLI) workflows.
- **`adk-style`** — Codebase conventions: Python idioms, imports,
  typing, Pydantic usage.
- **`adk-review`** — Review local changes for errors, style compliance,
  and missing tests before opening a pull request.
- **`adk-git`** — Git operations and the commit message conventions
  this repo uses.
- **`adk-sample-creator`** — Author a new sample under
  `contributing/samples/`.
- **`adk-unit-design`**, **`adk-unit-guide`** — Write code unit design
  documents and code unit guides.
- **`adk-verify-snippets`** — Extract the Python code blocks from a
  Markdown file and check that they still run.

These skills live in `.agents/skills/`. Each one is a directory holding
a `SKILL.md` file plus its reference Markdown, and nothing installs
them: a coding agent started from a clone of this repo picks them up
where they are. To use one outside the repo, copy its directory into
the skills folder your agent reads (commonly `~/.agents/skills/`).

The `AGENTS.md` file provides additional project context that can
be used as LLM input.
