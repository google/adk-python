**Please ensure you have read the [contribution guide](https://github.com/google/adk-python/blob/main/CONTRIBUTING.md) before creating a pull request.**

> For larger changes (~500+ added lines of non-generated production source
> code), new public APIs, new dependencies, new `src/google/adk/integrations/`
> packages, or new `contributing/samples/` directories, please open a brief
> issue to align on direction with maintainers first.

### Link to Issue or Description of Change

<!-- Link an existing issue if applicable (delete unused lines): -->
- Closes: #
- Related: #

**Problem:**
<!-- A clear and concise description of what the problem is. -->

**Solution:**
<!-- A clear and concise description of what you changed and why. -->

### Scope & API Impact

<!-- Check all that apply; leave unchecked for bug fixes, internal helpers, docs, or tests only. -->
- [ ] Adds a new public API (`__all__` export, public class/method, CLI command/option, FastAPI endpoint) or changes a core base-class or persisted model signature.
- [ ] Adds or changes a dependency in `pyproject.toml` / `constraints-*.txt`, or adds a new `src/google/adk/integrations/` package.
- [ ] Adds a new standalone sample directory under `contributing/samples/`.

### Testing Plan

<!-- Required for all PRs other than small documentation or typo fixes. -->

**Unit Tests:**

- [ ] Added or updated unit tests under `tests/unittests/` covering observable behavior (mocking only external boundaries, not the changed code itself).
- [ ] New and existing unit tests pass locally.

<!-- Paste the exact `pytest` command and a summary of passing results: -->

**Manual End-to-End (E2E) Tests (if applicable):**

<!-- Provide manual test steps, logs, or screenshots if relevant to the change. -->

### Checklist

- [ ] I have read [CONTRIBUTING.md](https://github.com/google/adk-python/blob/main/CONTRIBUTING.md) and performed a self-review of my diff.
- [ ] Pre-commit checks pass on my changed files (`pre-commit run --files <paths>`).

### Additional context

<!-- Add any other context or screenshots about this change here. -->
