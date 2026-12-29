# Visibility Style Guide

ADK defines its visibility boundaries with naming conventions and module structure, since Python has no access modifiers to enforce them.

## Conventions

### 1. Module-Private / Internal Files

- **Private by Default**: All new `.py` module files under `src/google/adk/` must be private by default (prefixed with `_`). This is enforced by a pre-commit hook (`check-new-py-prefix`).
- Even if a file contains symbols intended for the public API, the file itself must have a leading underscore. The symbols are then exposed via the package's `__init__.py`.
- Files intended for internal use within a package or subsystem must also be prefixed with a leading underscore (e.g., `_task_models.py`).
- These files should **never** be imported directly by code outside of the ADK framework. Inside ADK, any module may import from them, `cli/` included.

### 2. Class and Function Visibility

- **Public**: No leading underscore. Other modules may use it. Whether users may use it depends on its file: a name in a `_` file is internal to ADK unless a package's `__init__.py` exports it (see section 4), whereas an unprefixed name in a legacy non-`_` module is public unless `__all__` restricts it.
- **Internal/Private**: Leading underscore (e.g., `_private_method()`). Intended only for use within the defining class or module.
- **Never import another module's `_` name.** If other ADK modules need a helper, drop its leading underscore where it is defined (moving it into a `_` file first if it lives in a legacy non-`_` module). It stays internal as long as it lives in a `_` file that no `__init__.py` exports. Tests may still import the `_` names of the module they test. The `compliance-checks` hook enforces this under `src/`.

### 3. ADK-Internal Code (Package-Private)

Since Python lacks true package-private access, we simulate it by:

- **Not exporting** the symbol in the package's `__init__.py`.
- Using `_`-prefixed modules for internal implementation details.
- Any ADK module may import from these `_` modules, `cli/` included. Code outside ADK should not.
- **Direct Imports Required**: Within the ADK framework, import from the specific module, never from a package's `__init__.py` — see the imports reference.

### 4. Public API Export

- The public API of a package must be explicitly exported in `__init__.py`.
- **Use `__all__`**: The `__init__.py` file should define `__all__` to explicitly list the symbols that are part of the public API.
- **Only public names** (symbols intended for use outside the package) should be imported into `__init__.py` and listed in `__all__`.
- Users should be able to import public symbols directly from the package level, rather than digging into internal modules.

### 5. Implicit Workflow Wrapper Nodes Stay Internal

- A node class whose only job is to wrap an object the user already holds (such as `_ToolNode` for a `BaseTool`) must stay internal: it lives in a `_` file and is **not** exported from `google.adk.workflow`.
- Users pass `NodeLike` targets directly into `Workflow(edges=...)` or `ctx.run_node(...)` (which normalize them via `build_node`), and configure per-node overrides (`name`, `rerun_on_resume`, `retry_config`, `timeout`) through the public `node()` helper (e.g., `node(read_file, name='reader', timeout=30)`).

## Examples

### Exposing a Public Interface

```python
# In src/google/adk/agents/llm/task/_task_agent.py (File is private by default)
class TaskAgent: # Public symbol
    ...

# In src/google/adk/agents/llm/task/__init__.py
from ._task_agent import TaskAgent

__all__ = [
    'TaskAgent',
]
```

### Keeping Implementation Details Private

```python
# In src/google/adk/agents/llm/task/_task_models.py (Internal file)
class TaskRequest(BaseModel): # Public within the module, but module is private
    ...

# In src/google/adk/agents/llm/task/__init__.py
# We DO NOT export TaskRequest here if it is only for internal use within the task package.
```
