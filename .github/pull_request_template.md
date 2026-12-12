**Please ensure you have read the [contribution guide](https://github.com/google/adk-python/blob/main/CONTRIBUTING.md) before creating a pull request.**

> For larger changes (~500+ lines of non-generated source code), new public APIs, new dependencies, or new `src/google/adk/integrations/` packages, please open a brief issue to align on direction with maintainers first.

### Link to Issue or Description of Change

**1. Link to an existing issue (if applicable):**

- Closes: #_issue_number_
- Related: #_issue_number_

**2. Or, if no issue exists, describe the change:**

_If applicable, please follow the issue templates to provide as much detail as
possible._

**Problem:**
_A clear and concise description of what the problem is._

**Solution:**
_A clear and concise description of what you want to happen and why you choose
this solution._

### Scope & API Impact

- [ ] Adds a new public API (`__all__` export, public class/method, CLI option) or changes a core base-class / persisted model signature.
- [ ] Adds or changes a dependency in `pyproject.toml` / `constraints-*.txt`, or adds a new `src/google/adk/integrations/` package.
- [ ] None of the above (bug fix, private/internal helper, docs, or tests only).

### Testing Plan

_Please describe the tests you ran to verify your changes. Required for all PRs other than small documentation or typo fixes._

**Unit Tests:**

- [ ] I have added or updated unit tests covering observable behavior (not just mocks of the changed code).
- [ ] New and existing unit tests pass locally.

_Please paste the exact `pytest` command and a summary of passing results._

**Manual End-to-End (E2E) Tests:**

_Please provide instructions on how to manually test your changes, including any
necessary setup or configuration. Please provide logs or screenshots to help
reviewers better understand the fix._

### Checklist

- [ ] I have read the [CONTRIBUTING.md](https://github.com/google/adk-python/blob/main/CONTRIBUTING.md) document.
- [ ] I have performed a self-review of my own code.
- [ ] I have commented my code, particularly in hard-to-understand areas.
- [ ] I have added tests that prove my fix is effective or that my feature works.
- [ ] New and existing unit tests pass locally with my changes.
- [ ] I have manually tested my changes end-to-end.
- [ ] Any dependent changes have been merged and published in downstream modules.

### Additional context

_Add any other context or screenshots about the feature request here._
