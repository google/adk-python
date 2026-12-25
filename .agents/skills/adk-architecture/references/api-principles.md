# API Principles

Guidelines for designing and maintaining the ADK public API surface.

## Public API Surface

The public API surface of ADK includes:
- All public classes, methods, and functions in the `google.adk` namespace.
- The names, required parameters, and expected behavior of all built-in Tools.
- The structure and schema of persisted data (Sessions, Memory, Evaluation datasets).
- The JSON request/response format of the ADK API server.
- The command-line interface (CLI) commands, arguments, and flags.
- The expected file structure for agent definitions (e.g., `agent.py` convention loaded by CLI).

## Design Principles

### 1. Stability and Backward Compatibility
- ADK adheres to Semantic Versioning 2.0.0.
- Any change that forces a developer to alter their existing code to upgrade is a **breaking change** and necessitates a MAJOR version bump.
- Avoid breaking changes whenever possible by using optional parameters and deprecation cycles.
- **Extensible Service Interface Methods (`Config` Parameter Pattern)**:
  For a new public method on an extensible service base class whose operations take flat parameter lists rather than a context or request object (e.g., `BaseSessionService`, `BaseArtifactService`, `BaseMemoryService`, `BaseCredentialService`) where future call options (such as pagination, filtering, or fetch knobs) are expected or uncertain, include an optional `config: <Method>Config | None = None` parameter (the `BaseSessionService.get_session(..., config=...)` signature pattern) using a flat Pydantic `BaseModel` with `ConfigDict(extra='forbid')` — even if the config starts with no fields yet. Hooks that already take a context or request object (`BasePlugin`, `BaseTool`, `BaseToolset`, `BaseLlm`) extend via those objects instead of per-call config parameters.
  - *Rationale*: Adding even an optional parameter with a default value to an existing base-class method breaks downstream subclasses that override it under static type checkers (`bad-override`), forcing either a new method name or a breaking migration for every custom subclass. Accepting a `Config` object up front lets future options be added as fields without changing the method signature.
- **Session, Artifact, and Memory Service Changes**:
  Adding any new field to `Session`, `ArtifactVersion`, `MemoryEntry`, or to their associated service base classes (`BaseSessionService`, `BaseArtifactService`, `BaseMemoryService`) and database schemas is strictly considered a **breaking change** (even if the new field is optional or provides a default value).
  - *Rationale*: There are numerous downstream implementations and custom subclasses across diverse storage backends (e.g. relational databases, key-value stores, document databases, external cloud backends). Downstream storage implementations do not automatically persist, deserialize, or round-trip fields they were not compiled or migrated to handle, leading to silent state loss or deserialization errors when sessions or memories are reloaded.

### 2. Self-Containment
- Each package should be as self-contained as possible to reduce coupling.
- Within the ADK framework, importing from a package's `__init__.py` is **not allowed**. Import from the specific module directly.

### 3. Explicit Exports
- The public API of a package must be explicitly exported in `__init__.py`.
- **Only public names** should be imported into `__init__.py`. This keeps `__init__.py` minimal and prevents accidental exposure of internal implementation details.

### 4. Intuitive Naming
- Public method and class names should be concise and intuitive.
- Private method names can be longer and more self-explanatory to reduce the need for comments.

#### Examples

**Public Naming**
- **Good**: `Runner.run()`, `Session.get_events()`
- **Bad**: `Runner.orchestrate_agent_invocation_loop()`, `Session.retrieve_all_events_from_storage()`

**Private Naming**
- **Good**: `_prepare_context_for_llm()`, `_should_trim_history()`
- **Bad**: `_prep()`, `_trim()`
