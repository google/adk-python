# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import asyncio
import contextlib
import importlib
import json
import logging
import os
from pathlib import Path
import re
import sys
import time
import types as py_types
from typing import Any
from typing import AsyncIterator
from typing import Iterator
from unittest import mock

import dotenv
from google.adk.agents import config_agent_utils
from google.adk.apps.app import App
from google.adk.cli.agent_test_runner import test_agent_replay as _test_agent_replay
from google.adk.cli.utils.agent_loader import AgentLoader
from google.adk.events import Event
from google.adk.tools.computer_use.base_computer import ComputerState
from google.auth.exceptions import DefaultCredentialsError
from google.genai import types
import pytest
import requests
import yaml

from . import testing_utils

REPO_ROOT = Path(__file__).parent.parent.parent
CONTRIBUTING_DIR = REPO_ROOT / "contributing"
SAMPLES_DIR = CONTRIBUTING_DIR / "samples"
WORKFLOWS_DIR = REPO_ROOT / ".github" / "workflows"


@pytest.fixture(autouse=True)
def _load_samples_like_adk_run():
  """Loads samples with the YAML key denylist off, matching `adk run`.

  The denylist is a hosted-web-server guard that fast_api enables globally and
  never resets, so a fast_api test earlier in the process would otherwise leave
  it on and block valid config samples here.
  """
  saved = config_agent_utils._ENFORCE_YAML_KEY_DENYLIST
  config_agent_utils._set_enforce_yaml_key_denylist(False)
  try:
    yield
  finally:
    config_agent_utils._set_enforce_yaml_key_denylist(saved)


def get_test_files():
  """Yields (sample_dir, test_file_path)."""
  if not CONTRIBUTING_DIR.exists():
    return
  # Sort files to ensure deterministic order across pytest-xdist workers
  test_files = sorted(
      CONTRIBUTING_DIR.rglob("tests/*.json"), key=lambda p: p.as_posix()
  )
  for test_file in test_files:
    sample_dir = test_file.parent.parent
    if (
        (sample_dir / "agent.py").exists()
        or (sample_dir / "__init__.py").exists()
        or (sample_dir / "root_agent.yaml").exists()
    ):
      try:
        rel_dir = sample_dir.relative_to(CONTRIBUTING_DIR)
        test_id = f"{rel_dir}/{test_file.name}"
      except ValueError:
        test_id = f"{sample_dir.name}/{test_file.name}"

      if test_file.stem.endswith("_xfail"):
        yield pytest.param(
            sample_dir, test_file, id=test_id, marks=pytest.mark.xfail
        )
      else:
        yield pytest.param(sample_dir, test_file, id=test_id)


@pytest.mark.parametrize(
    "sample_dir, test_file",
    list(get_test_files()),
)
def test_sample(sample_dir: Path, test_file: Path, monkeypatch):
  """Tests a sample by replaying exported session events."""
  _test_agent_replay(sample_dir, test_file, monkeypatch)


# Samples that cannot be loaded offline: they reach an external service, need an
# optional dependency outside [all], or are not an independently loadable root.
SKIP_LOAD = {
    "integrations/agent_registry_agent": "calls Agent Registry API at import",
    "integrations/api_registry_agent": "calls Cloud API Registry at import",
    "integrations/application_integration_agent": (
        "calls Integration Connectors API at import"
    ),
    "integrations/integration_connector_euc_agent": (
        "calls Integration Connectors API at import"
    ),
    "multimodal/static_non_text_content": (
        "uploads a file via the genai API at import"
    ),
    "integrations/authn-adk-all-in-one/adk_agents/agent_openapi_tools": (
        "needs a local identity provider server on :5000"
    ),
    "mcp/mcp_postgres_agent": (
        "needs POSTGRES_CONNECTION_STRING and a postgres server"
    ),
    "code_execution/custom_code_execution": (
        "provisions a Vertex code-interpreter extension at import"
    ),
    "code_execution/vertex_code_execution": (
        "provisions a Vertex code-interpreter extension at import"
    ),
    "integrations/crewai_tool_kwargs": (
        "needs the crewai package (not installed on every Python version)"
    ),
    "integrations/files_retrieval_agent": (
        "needs the llama-index-embeddings-google-genai package"
    ),
    "integrations/toolbox_agent": (
        "needs the toolbox-adk package and a toolbox server"
    ),
    "multimodal/computer_use": "needs the playwright package",
    "integrations/gepa": "experiment package, exposes no root_agent",
    "integrations/slack_agent": (
        "builds its agent inside main(), no module-level root_agent"
    ),
    "integrations/teams_agent": (
        "builds its agent inside main(), no module-level root_agent"
    ),
    "adk_team/adk_documentation": (
        "package dir; its child agents are the samples"
    ),
    "adk_team/adk_answering_agent/gemini_assistant": (
        "sub-agent of adk_answering_agent, not independently loadable"
    ),
    "integrations/oauth_calendar_agent": (
        "fetches the Calendar API (calendar v3) discovery doc at import"
    ),
}

# Samples whose own code is currently broken against the ADK API. Loading them
# fails today; remove the entry once the sample is fixed.
XFAIL_LOAD = {
    "integrations/jira_agent": (
        "ApplicationIntegrationToolset no longer accepts tool_name"
    ),
    "workflows/loop_config": (
        "root_agent.yaml references the nonexistent agent_class Workflow"
    ),
    "models/hello_world_litellm_add_function_to_prompt": (
        "langchain_core requires an explicit import of langchain_core.tools"
    ),
}

_DUMMY_ENV = {
    # Samples in this repo are trusted, so they are allowed to declare a stdio
    # MCP server in their agent config. Loading one does not start the server.
    "ADK_ALLOW_CONFIG_STDIO_MCP_SERVERS": "1",
    "GOOGLE_API_KEY": "dummy-key",
    "GEMINI_API_KEY": "dummy-key",
    "GOOGLE_CLOUD_PROJECT": "dummy-project",
    "GOOGLE_CLOUD_LOCATION": "us-central1",
    "GOOGLE_CLOUD_AGENT_ENGINE_ID": "dummy-agent-engine",
    "OPENAI_API_KEY": "dummy-key",
    "ANTHROPIC_API_KEY": "dummy-key",
    "AZURE_API_KEY": "dummy-key",
    "AZURE_RESOURCE_NAME": "dummy-resource",
    "GITHUB_TOKEN": "dummy-token",
    "VERTEXAI_DATASTORE_ID": "dummy-datastore",
}


def get_sample_dirs():
  """Yields a pytest param per loadable sample directory."""
  if not SAMPLES_DIR.exists():
    return
  sample_dirs = []
  for dirpath, dirnames, filenames in os.walk(SAMPLES_DIR):
    path = Path(dirpath)
    if path.name == "tests":
      dirnames[:] = []
      continue
    if any(
        f in filenames for f in ("agent.py", "__init__.py", "root_agent.yaml")
    ):
      sample_dirs.append(path)
  for sample_dir in sorted(sample_dirs):
    rel = sample_dir.relative_to(SAMPLES_DIR).as_posix()
    if rel in SKIP_LOAD:
      marks = pytest.mark.skip(reason=SKIP_LOAD[rel])
    elif rel in XFAIL_LOAD:
      marks = pytest.mark.xfail(reason=XFAIL_LOAD[rel], strict=False)
    else:
      marks = ()
    yield pytest.param(sample_dir, id=rel, marks=marks)


def _load_root_agent(sample_dir: Path):
  """Loads a sample the way `adk run` does, isolating module side effects."""
  saved_modules = set(sys.modules)
  saved_path = list(sys.path)
  sys.path.insert(0, str(sample_dir.parent))
  try:
    loader = AgentLoader(str(sample_dir.parent))
    loader.remove_agent_from_cache(sample_dir.name)
    agent_or_app = loader.load_agent(sample_dir.name)
    return (
        agent_or_app.root_agent
        if isinstance(agent_or_app, App)
        else agent_or_app
    )
  finally:
    sys.path[:] = saved_path
    # Evict only the sample's own modules so the next sample reloads cleanly,
    # while leaving third-party libraries cached (re-importing libraries with
    # global registries, e.g. opentelemetry, breaks on reload).
    prefix = sample_dir.name
    for name in set(sys.modules) - saved_modules:
      module = sys.modules.get(name)
      file = getattr(module, "__file__", None)
      if (
          name == prefix
          or name.startswith(prefix + ".")
          or (
              file
              and Path(file).resolve().is_relative_to(SAMPLES_DIR.resolve())
          )
      ):
        del sys.modules[name]


@pytest.mark.parametrize("sample_dir", list(get_sample_dirs()))
def test_sample_loads(sample_dir: Path, monkeypatch):
  """Smoke test: every sample's agent imports and constructs a root agent."""
  for key, value in _DUMMY_ENV.items():
    monkeypatch.setenv(key, value)
  import google.auth
  import google.auth.credentials
  import google.auth.transport
  from google.auth.transport import mtls

  class _DummyCredentials(google.auth.credentials.Credentials):

    def __init__(self) -> None:
      super().__init__()
      self.token: str | None = "dummy-token"

    def refresh(self, request: google.auth.transport.Request) -> None:
      self.token = "dummy-token"

  def _dummy_default(
      *args: object, **kwargs: object
  ) -> tuple[_DummyCredentials, str]:
    return _DummyCredentials(), "dummy-project"

  real_default = google.auth.default
  monkeypatch.setattr(google.auth, "default", _dummy_default)
  # Modules that ran `from google.auth import default` before this test hold
  # their own reference to the real function.
  for module_name, module in list(sys.modules.items()):
    if module_name.startswith("google.adk."):
      for attr, value in list(getattr(module, "__dict__", {}).items()):
        if value is real_default:
          monkeypatch.setattr(module, attr, _dummy_default)
  monkeypatch.setattr(
      mtls,
      "has_default_client_cert_source",
      lambda: False,
  )
  root_agent = _load_root_agent(sample_dir)
  assert root_agent is not None, f"{sample_dir} loaded no root agent"
  assert getattr(
      root_agent, "name", None
  ), f"{sample_dir} root agent has no name"


def test_knowledge_agent_requires_datastore_env(monkeypatch):
  """The knowledge agent takes its data store from the environment."""
  for key, value in _DUMMY_ENV.items():
    monkeypatch.setenv(key, value)
  monkeypatch.delenv("VERTEXAI_DATASTORE_ID")
  with pytest.raises(RuntimeError, match="VERTEXAI_DATASTORE_ID") as exc_info:
    _load_root_agent(SAMPLES_DIR / "adk_team" / "adk_knowledge_agent")
  assert isinstance(exc_info.value.__cause__, ValueError)


@pytest.mark.parametrize(
    "sample", ["adk_stale_agent", "adk_issue_monitoring_agent"]
)
def test_issue_maintenance_agents_retry_model_errors(sample: str, monkeypatch):
  """A transient model error must not fail the issue maintenance job."""
  for key, value in _DUMMY_ENV.items():
    monkeypatch.setenv(key, value)
  root_agent = _load_root_agent(SAMPLES_DIR / "adk_team" / sample)
  retry_options = root_agent.canonical_model.retry_options
  assert retry_options is not None and retry_options.attempts > 1


@contextlib.contextmanager
def _sample_module(sample_dir: Path, module_name: str) -> Iterator[Any]:
  """Imports one module of a sample package and evicts it afterwards."""
  prefix = sample_dir.name
  saved_path = list(sys.path)
  sys.path.insert(0, str(sample_dir.parent))
  try:
    yield importlib.import_module(f"{prefix}.{module_name}")
  finally:
    sys.path[:] = saved_path
    for name in list(sys.modules):
      if name == prefix or name.startswith(prefix + "."):
        del sys.modules[name]


@pytest.mark.parametrize(
    "sample", ["human_in_loop", "tool_human_in_the_loop_config"]
)
@pytest.mark.parametrize("decision", [None, "rejected", "approved"])
@pytest.mark.parametrize("amount", [100, 200])
async def test_reimbursement_requires_confirmation(sample, decision, amount):
  """Reimbursements of $100+ pause until the confirmation is answered."""
  root_agent = _load_root_agent(SAMPLES_DIR / "hitl" / sample)
  model = testing_utils.MockModel.create([])
  root_agent.model = model
  runner = testing_utils.InMemoryRunner(root_agent)
  args = {"purpose": "travel", "amount": amount}
  message = testing_utils.UserContent(f"Please reimburse ${amount} for travel")

  if decision is not None:
    model.responses.extend(
        testing_utils.MockModel.create([
            types.Part.from_function_call(name="ask_for_approval", args=args),
            "Waiting for the manager.",
        ]).responses
    )
    events = await runner.run_async(message)
    approval_call = next(
        call
        for event in events
        for call in event.get_function_calls()
        if call.name == "ask_for_approval"
    )
    message = testing_utils.UserContent(
        types.Part(
            function_response=types.FunctionResponse(
                id=approval_call.id,
                name=approval_call.name,
                response={
                    "status": decision,
                    "ticketId": "reimbursement-ticket-001",
                },
            )
        )
    )

  model.responses.extend(
      testing_utils.MockModel.create([
          types.Part.from_function_call(name="reimburse", args=args),
          "Done.",
      ]).responses
  )
  events = await runner.run_async(message)
  responses = [
      response.response
      for event in events
      for response in event.get_function_responses()
      if response.name == "reimburse"
  ]
  assert responses and all("error" in response for response in responses)
  assert not any(
      part.text
      for event in events
      if event.content
      for part in event.content.parts or []
  )
  confirmation = next(
      call
      for event in events
      for call in event.get_function_calls()
      if call.name == "adk_request_confirmation"
  )
  events = await runner.run_async(
      testing_utils.UserContent(
          types.Part(
              function_response=types.FunctionResponse(
                  id=confirmation.id,
                  name=confirmation.name,
                  response={"confirmed": decision == "approved"},
              )
          )
      )
  )
  responses = [
      response.response
      for event in events
      for response in event.get_function_responses()
      if response.name == "reimburse"
  ]
  assert len(responses) == 1
  if decision == "approved":
    assert responses == [{"status": "ok"}]
  else:
    assert "error" in responses[0]


@pytest.mark.parametrize(
    "sample", ["human_in_loop", "tool_human_in_the_loop_config"]
)
async def test_small_reimbursement_needs_no_confirmation(sample):
  """Reimbursements under $100 pay out without a confirmation."""
  root_agent = _load_root_agent(SAMPLES_DIR / "hitl" / sample)
  root_agent.model = testing_utils.MockModel.create([
      types.Part.from_function_call(
          name="reimburse", args={"purpose": "meals", "amount": 50}
      ),
      "Done.",
  ])
  events = await testing_utils.InMemoryRunner(root_agent).run_async(
      "Please reimburse $50 for meals"
  )
  assert [
      call.name for event in events for call in event.get_function_calls()
  ] == ["reimburse"]
  assert [
      response.response
      for event in events
      for response in event.get_function_responses()
  ] == [{"status": "ok"}]


@pytest.mark.parametrize(
    "approval, purpose, amount, calls, paid",
    [
        (False, "conference travel", 200, 1, 1),
        (True, "conference travel", 200, 1, 2),
        (True, " Conference Travel", 200, 1, 2),
        (True, "conference travel", 300, 1, 1),
        (True, "other travel", 200, 1, 1),
        (True, "conference travel", 200, 2, 2),
    ],
)
async def test_reimbursement_main_confirms_only_approved_ticket(
    approval, purpose, amount, calls, paid, monkeypatch
):
  """main.py confirms only one reimbursement matching the approved ticket."""
  sample_dir = SAMPLES_DIR / "hitl" / "human_in_loop"
  responses = [
      [
          types.Part.from_function_call(
              name="reimburse", args={"purpose": "meals", "amount": 50}
          )
      ],
      [types.Part(text="Meals reimbursed.")],
  ]
  if approval:
    responses.extend([
        [
            types.Part.from_function_call(
                name="ask_for_approval",
                args={"purpose": "conference travel", "amount": 200},
            )
        ],
        [types.Part(text="Waiting for the manager.")],
    ])
  responses.append([
      types.Part.from_function_call(
          name="reimburse", args={"purpose": purpose, "amount": amount}
      )
      for _ in range(calls)
  ])
  responses.extend([[types.Part(text="Done.")]] * calls)
  with _sample_module(sample_dir, "agent") as agent_module:
    agent_module.root_agent.model = testing_utils.MockModel.create(responses)
    # main.py imports agent directly so it can also be run as a script.
    monkeypatch.setitem(sys.modules, "agent", agent_module)
    with _sample_module(sample_dir, "main") as main_module:
      await main_module.main()
      session = await main_module.session_service.get_session(
          app_name=main_module.APP_NAME,
          user_id=main_module.USER_ID,
          session_id=main_module.SESSION_ID,
      )
  assert (
      sum(
          response.name == "reimburse" and response.response == {"status": "ok"}
          for event in session.events
          for response in event.get_function_responses()
      )
      == paid
  )
  confirmations = [
      response
      for event in session.events
      for response in event.get_function_responses()
      if response.name == "adk_request_confirmation"
  ]
  assert len(confirmations) == calls
  assert sum(response.response["confirmed"] for response in confirmations) == (
      paid - 1
  )


@pytest.mark.parametrize(
    "failing_issue, expected_exit_code", [(None, 0), (2, 1)]
)
async def test_stale_agent_reports_failed_audits(
    failing_issue: int | None,
    expected_exit_code: int,
    monkeypatch,
    caplog,
):
  """The stale agent must not count a failed audit as processed."""
  for key, value in _DUMMY_ENV.items():
    monkeypatch.setenv(key, value)

  issues = [1, 2, 3]
  audited: list[int] = []

  class _FakeSession:
    id = "fake-session"

  class _FakeSessionService:

    async def create_session(
        self, *, user_id: str, app_name: str
    ) -> _FakeSession:
      return _FakeSession()

  class _FakeRunner:
    """Stands in for InMemoryRunner, failing the audit of one issue."""

    def __init__(self, *, agent: Any, app_name: str) -> None:
      self.session_service = _FakeSessionService()

    async def run_async(
        self, *, user_id: str, session_id: str, new_message: types.Content
    ) -> AsyncIterator[Event]:
      issue_number = int(new_message.parts[0].text.split("#")[1].rstrip("."))
      audited.append(issue_number)
      if issue_number == failing_issue:
        raise RuntimeError("model backend unavailable")
      yield Event(
          author="agent",
          content=types.Content(
              role="model", parts=[types.Part(text="No action needed.")]
          ),
      )

  with _sample_module(
      SAMPLES_DIR / "adk_team" / "adk_stale_agent", "main"
  ) as main_module:
    monkeypatch.setattr(main_module, "InMemoryRunner", _FakeRunner)
    monkeypatch.setattr(main_module, "SLEEP_BETWEEN_CHUNKS", 0)
    monkeypatch.setattr(
        main_module,
        "get_old_open_issue_numbers",
        lambda owner, repo, days_old=None: list(issues),
    )
    with caplog.at_level(logging.INFO, logger="google_adk"):
      exit_code = await main_module.main()

  assert exit_code == expected_exit_code
  # Every issue is still audited: one failure must not abort the batch.
  assert sorted(audited) == issues
  expected_successes = 3 if failing_issue is None else 2
  assert f"Successfully processed {expected_successes} issues." in caplog.text
  assert ("Failed to process 1 issues." in caplog.text) == (
      failing_issue is not None
  )


@pytest.mark.parametrize(
    "failing_issue, expected_exit_code", [(None, 0), (4, 1)]
)
async def test_issue_monitoring_agent_separates_skips_from_failures(
    failing_issue: int | None,
    expected_exit_code: int,
    monkeypatch,
    caplog,
):
  """A skipped issue is not a failure, and a failed one is not a success."""
  for key, value in _DUMMY_ENV.items():
    monkeypatch.setenv(key, value)

  reviewed: list[int] = []

  class _FakeSession:
    id = "fake-session"

  class _FakeSessionService:

    async def create_session(
        self, *, user_id: str, app_name: str
    ) -> _FakeSession:
      return _FakeSession()

  class _FakeRunner:
    """Stands in for InMemoryRunner, failing the audit of one issue."""

    def __init__(self, *, agent: Any, app_name: str) -> None:
      self.session_service = _FakeSessionService()

    async def run_async(
        self, *, user_id: str, session_id: str, new_message: types.Content
    ) -> AsyncIterator[Event]:
      text = new_message.parts[0].text
      issue_number = int(text.split("#")[1].split(":")[0])
      reviewed.append(issue_number)
      if issue_number == failing_issue:
        raise RuntimeError("model backend unavailable")
      yield Event(
          author="agent",
          content=types.Content(
              role="model", parts=[types.Part(text="Not spam.")]
          ),
      )

  with _sample_module(
      SAMPLES_DIR / "adk_team" / "adk_issue_monitoring_agent", "main"
  ) as main_module:
    # 1 and 4 are audited, 2 is skipped because the bot already alerted on it,
    # 3 is skipped because only a maintainer has written on it.
    details = {
        n: {"user": {"login": "maintainer"}, "body": "tracking"} for n in (2, 3)
    }
    details[1] = {"user": {"login": "outsider"}, "body": "buy things"}
    details[4] = {"user": {"login": "outsider"}, "body": "buy more things"}
    comments = {
        2: [{
            "user": {"login": main_module.BOT_NAME},
            "body": main_module.BOT_ALERT_SIGNATURE,
        }],
        3: [{"user": {"login": "maintainer"}, "body": "still looking"}],
    }

    monkeypatch.setattr(main_module, "InMemoryRunner", _FakeRunner)
    monkeypatch.setattr(main_module, "SLEEP_BETWEEN_CHUNKS", 0)
    monkeypatch.setattr(
        main_module,
        "get_repository_maintainers",
        lambda owner, repo: ["maintainer"],
    )
    monkeypatch.setattr(
        main_module, "get_target_issues", lambda owner, repo: [1, 2, 3, 4]
    )
    monkeypatch.setattr(
        main_module,
        "get_issue_details",
        lambda owner, repo, issue_number: details[issue_number],
    )
    monkeypatch.setattr(
        main_module,
        "get_issue_comments",
        lambda owner, repo, issue_number: comments.get(issue_number, []),
    )
    with caplog.at_level(logging.INFO, logger="google_adk"):
      exit_code = await main_module.main()

  assert exit_code == expected_exit_code
  # Every reviewable issue still reaches the agent: one failure must not abort
  # the batch.
  assert sorted(reviewed) == [1, 4]
  expected_successes = 2 if failing_issue is None else 1
  assert f"Successfully processed {expected_successes} issues." in caplog.text
  assert "Skipped 2 issues." in caplog.text
  assert ("Failed to process 1 issues." in caplog.text) == (
      failing_issue is not None
  )


@pytest.mark.parametrize(
    "sample_name, discovery_name",
    [
        ("adk_stale_agent", "get_old_open_issue_numbers"),
        ("adk_issue_monitoring_agent", "get_target_issues"),
    ],
)
def test_issue_discovery_propagates_page_failure(
    sample_name: str, discovery_name: str, monkeypatch
):
  """A search that dies mid-pagination must not look like a short result."""
  for key, value in _DUMMY_ENV.items():
    monkeypatch.setenv(key, value)

  full_page = [{"number": n} for n in range(1, 101)]

  def _get_request(url: str, params: dict[str, Any] | None = None) -> Any:
    if (params or {}).get("page", 1) > 1:
      raise requests.exceptions.ConnectionError("connection reset")
    return {"items": full_page} if "search" in url else full_page

  with _sample_module(
      SAMPLES_DIR / "adk_team" / sample_name, "utils"
  ) as utils_module:
    monkeypatch.setattr(utils_module, "get_request", _get_request)
    with pytest.raises(requests.exceptions.ConnectionError):
      getattr(utils_module, discovery_name)("google", "adk-python")


@pytest.mark.parametrize(
    "assignable, expected",
    [
        ({"alice", "bob"}, ["alice", "bob", "alice", "bob"]),
        ({"alice"}, ["alice", "alice", "alice", "alice"]),
    ],
)
def test_pr_triage_owners_take_turns_by_pr_number(
    assignable: set[str], expected: list[str], monkeypatch
):
  """A component's owners take turns, passing over any GitHub cannot assign."""
  for key, value in _DUMMY_ENV.items():
    monkeypatch.setenv(key, value)
  assigned: list[str] = []

  def _post_request(url: str, payload: Any) -> dict[str, Any]:
    del url
    assigned.extend(payload["assignees"])
    return {}

  with _sample_module(
      SAMPLES_DIR / "adk_team" / "adk_pr_triaging_agent", "agent"
  ) as agent_module:
    monkeypatch.setitem(agent_module.LABEL_TO_OWNER, "tools", ["alice", "bob"])
    monkeypatch.setattr(
        agent_module, "is_assignable", lambda login: login in assignable
    )
    monkeypatch.setattr(agent_module, "post_request", _post_request)
    for pr_number in (10, 11, 12, 13):
      agent_module.assign_owner_to_pr(pr_number, "tools")
  assert assigned == expected


def test_pr_triage_skips_a_pr_no_owner_can_take(monkeypatch):
  """A PR none of the component's owners can be assigned is reported skipped."""
  for key, value in _DUMMY_ENV.items():
    monkeypatch.setenv(key, value)
  posted: list[str] = []
  with _sample_module(
      SAMPLES_DIR / "adk_team" / "adk_pr_triaging_agent", "agent"
  ) as agent_module:
    monkeypatch.setitem(agent_module.LABEL_TO_OWNER, "tools", ["alice", "bob"])
    monkeypatch.setattr(agent_module, "is_assignable", lambda login: False)
    monkeypatch.setattr(
        agent_module, "post_request", lambda url, payload: posted.append(url)
    )
    result = agent_module.assign_owner_to_pr(11, "tools")
  assert result["status"] == "skipped"
  assert result["owners"] == ["alice", "bob"]
  assert posted == []


async def test_playwright_computer_sleeps_asynchronously(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  """PlaywrightComputer must await asyncio.sleep instead of time.sleep."""
  slept: list[float] = []

  async def _fake_async_sleep(delay: float) -> None:
    slept.append(delay)

  monkeypatch.setattr(asyncio, "sleep", _fake_async_sleep)
  monkeypatch.setattr(time, "sleep", lambda _: None)

  class _FakePage:
    url = "https://example.com"

    def __init__(self) -> None:
      self.evaluated: list[str] = []

    async def set_viewport_size(self, size: dict[str, int]) -> None:
      del size

    async def wait_for_load_state(self) -> None:
      pass

    async def screenshot(self, *, type: str, full_page: bool) -> bytes:
      assert type == "png"
      assert not full_page
      return b"png-bytes"

    async def evaluate(self, script: str) -> None:
      self.evaluated.append(script)

  page = _FakePage()

  class _FakeContext:

    def __init__(self) -> None:
      self.pages = [page]

  class _FakeBrowser:

    async def new_context(self) -> _FakeContext:
      return _FakeContext()

  class _FakeChromium:

    async def launch(self, *, args: list[str], headless: bool) -> _FakeBrowser:
      del args, headless
      return _FakeBrowser()

  class _FakePlaywright:

    def __init__(self) -> None:
      self.chromium = _FakeChromium()

    async def start(self) -> _FakePlaywright:
      return self

  playwright_pkg = py_types.ModuleType("playwright")
  async_api_mod = py_types.ModuleType("playwright.async_api")
  setattr(async_api_mod, "async_playwright", _FakePlaywright)
  termcolor_mod = py_types.ModuleType("termcolor")
  setattr(termcolor_mod, "cprint", lambda *_args, **_kwargs: None)
  monkeypatch.setitem(sys.modules, "playwright", playwright_pkg)
  monkeypatch.setitem(sys.modules, "playwright.async_api", async_api_mod)
  monkeypatch.setitem(sys.modules, "termcolor", termcolor_mod)

  with _sample_module(
      SAMPLES_DIR / "multimodal" / "computer_use", "playwright"
  ) as playwright_module:
    computer = playwright_module.PlaywrightComputer(
        screen_size=(1280, 936), highlight_mouse=False
    )
    await computer.initialize()
    await computer.highlight_mouse(10, 20)
    assert page.evaluated == []
    assert slept == []

    state = await computer.current_state()
    assert state == ComputerState(
        screenshot=b"png-bytes", url="https://example.com"
    )
    assert slept == [0.5]

    highlighted = playwright_module.PlaywrightComputer(
        screen_size=(1280, 936), highlight_mouse=True
    )
    await highlighted.initialize()
    await highlighted.highlight_mouse(10, 20)
    assert len(page.evaluated) == 1
    assert slept == [0.5, 1]


def test_gemini_assistant_search_uses_adc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  """search_gemini_api_docs uses ADC instead of parsing ADK_GCP_SA_KEY."""
  monkeypatch.delenv("ADK_GCP_SA_KEY", raising=False)
  monkeypatch.setenv("VERTEXAI_DATASTORE_ID", "dummy-datastore")
  monkeypatch.setenv("GEMINI_API_DATASTORE_ID", "projects/p/dataStores/gemini")

  class _FakeDocument:
    derived_struct_data = {
        "title": "Gemini API",
        "link": "https://example.com/gemini",
        "snippets": [{"snippet": "example snippet"}],
    }

  class _FakeItem:
    document = _FakeDocument()

  class _FakeResponse:
    results = [_FakeItem()]

  with mock.patch.object(dotenv, "load_dotenv", autospec=True):
    with _sample_module(
        SAMPLES_DIR / "adk_team" / "adk_answering_agent",
        "gemini_assistant.agent",
    ) as gemini_agent:
      with mock.patch.object(
          gemini_agent.discoveryengine, "SearchServiceClient", autospec=True
      ) as mock_client_cls:
        mock_client_cls.return_value.search.return_value = _FakeResponse()
        result = gemini_agent.search_gemini_api_docs(["generate content"])

  mock_client_cls.assert_called_once_with()
  assert result == {
      "status": "success",
      "results": [{
          "title": "Gemini API",
          "url": "https://example.com/gemini",
          "snippets": ["example snippet"],
      }],
  }


def test_gemini_assistant_search_returns_error_without_adc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  """search_gemini_api_docs returns an error dict when ADC is unavailable."""
  monkeypatch.delenv("ADK_GCP_SA_KEY", raising=False)
  monkeypatch.setenv("VERTEXAI_DATASTORE_ID", "dummy-datastore")
  monkeypatch.setenv("GEMINI_API_DATASTORE_ID", "projects/p/dataStores/gemini")

  with mock.patch.object(dotenv, "load_dotenv", autospec=True):
    with _sample_module(
        SAMPLES_DIR / "adk_team" / "adk_answering_agent",
        "gemini_assistant.agent",
    ) as gemini_agent:
      with mock.patch.object(
          gemini_agent.discoveryengine,
          "SearchServiceClient",
          autospec=True,
          side_effect=DefaultCredentialsError("ADC not configured"),
      ):
        result = gemini_agent.search_gemini_api_docs(["generate content"])

  assert result["status"] == "error"
  assert "ADC not configured" in result["error_message"]


def test_answering_agent_defers_github_token_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Importing adk_answering_agent does not require GITHUB_TOKEN until GraphQL calls."""
  monkeypatch.delenv("GITHUB_TOKEN", raising=False)
  monkeypatch.setenv("VERTEXAI_DATASTORE_ID", "dummy-datastore")

  with mock.patch.object(dotenv, "load_dotenv", autospec=True):
    with _sample_module(
        SAMPLES_DIR / "adk_team" / "adk_answering_agent", "utils"
    ) as utils_module:
      with pytest.raises(ValueError, match="GITHUB_TOKEN"):
        utils_module.run_graphql_query("query { viewer { login } }", {})


def test_answering_agent_sends_github_token_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
  """run_graphql_query sends the GITHUB_TOKEN authorization header."""
  monkeypatch.setenv("GITHUB_TOKEN", "test-gh-token")
  monkeypatch.setenv("VERTEXAI_DATASTORE_ID", "dummy-datastore")

  with mock.patch.object(dotenv, "load_dotenv", autospec=True):
    with _sample_module(
        SAMPLES_DIR / "adk_team" / "adk_answering_agent", "utils"
    ) as utils_module:
      with mock.patch.object(
          utils_module.requests, "post", autospec=True
      ) as mock_post:
        mock_post.return_value.json.return_value = {"data": {"ok": True}}
        result = utils_module.run_graphql_query("query { ok }", {"x": 1})

  assert result == {"data": {"ok": True}}
  _, kwargs = mock_post.call_args
  assert kwargs["headers"]["Authorization"] == "token test-gh-token"


_CREDENTIAL_ACTIONS = (
    "google-github-actions/auth@",
    "webfactory/ssh-agent@",
)
_INSTALL_COMMAND_RE = re.compile(
    r"\b(pip\s+install|uv\s+sync|uv\s+build)\b"
    r"|scripts/verify_release_artifact\.py\b"
)
_RAW_PIP_INSTALL_RE = re.compile(r"(?<!uv\s)\bpip\s+install\b")
_UV_SYSTEM_INSTALL_RE = re.compile(r"\buv\s+pip\s+install\b[^\n]*--system\b")


def _secret_keys(mapping: object) -> list[str]:
  if not isinstance(mapping, dict):
    return []
  return sorted(
      key for key, value in mapping.items() if "secrets." in str(value)
  )


def _strip_shell_comments(script: str) -> str:
  return "\n".join(
      line for line in script.splitlines() if not line.lstrip().startswith("#")
  )


def _workflow_install_credential_violations(workflow_path: Path) -> list[str]:
  """Returns violations where a workflow installs packages with auth/secrets."""
  workflow = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))
  workflow_secrets = _secret_keys(workflow.get("env"))
  violations: list[str] = []

  for job_name, job in (workflow.get("jobs") or {}).items():
    job_secrets = _secret_keys(job.get("env"))
    prior_credential_steps: list[str] = []
    for step in job.get("steps") or []:
      step_name = step.get("name") or step.get("uses") or "<unnamed>"
      uses = str(step.get("uses") or "")
      step_with = step.get("with") or {}
      step_secrets = _secret_keys(step.get("env")) + _secret_keys(step_with)

      run_script = _strip_shell_comments(str(step.get("run") or ""))
      if _INSTALL_COMMAND_RE.search(run_script):
        if prior_credential_steps:
          violations.append(
              f"{job_name}/{step_name}: installs packages after"
              f" {prior_credential_steps}"
          )
        exposed = workflow_secrets + job_secrets + step_secrets
        if exposed:
          violations.append(
              f"{job_name}/{step_name}: installs packages with secrets in env"
              f" {exposed}"
          )
        if _RAW_PIP_INSTALL_RE.search(run_script):
          violations.append(
              f"{job_name}/{step_name}: uses raw pip install instead of uv"
          )
        if (
            _UV_SYSTEM_INSTALL_RE.search(run_script)
            and "--exclude-newer" not in run_script
        ):
          violations.append(
              f"{job_name}/{step_name}: uv pip install --system missing"
              " --exclude-newer"
          )

      persisted_checkout = uses.startswith(
          "actions/checkout@"
      ) and step_with.get("persist-credentials", True) not in (False, "false")
      if (
          uses.startswith(_CREDENTIAL_ACTIONS)
          or persisted_checkout
          or step_secrets
      ):
        prior_credential_steps.append(step_name)
  return violations


def _get_workflow_files() -> list[Path]:
  if not WORKFLOWS_DIR.exists():
    return []
  return sorted(
      [*WORKFLOWS_DIR.glob("*.yml"), *WORKFLOWS_DIR.glob("*.yaml")],
      key=lambda p: p.name,
  )


@pytest.mark.parametrize(
    "workflow_path",
    _get_workflow_files(),
    ids=lambda p: p.name,
)
def test_workflow_installs_dependencies_without_credentials(
    workflow_path: Path,
) -> None:
  """Workflows install Python packages via uv before loading auth or secrets."""
  assert not _workflow_install_credential_violations(workflow_path)


def _step_env_keys(
    workflow_name: str, job_name: str, step_name: str
) -> set[str]:
  workflow = yaml.safe_load(
      (WORKFLOWS_DIR / workflow_name).read_text(encoding="utf-8")
  )
  for step in workflow["jobs"][job_name]["steps"]:
    if step.get("name") == step_name:
      return set((step.get("env") or {}).keys())
  raise AssertionError(f"step {step_name!r} not found in {workflow_name}")


def _get_forbidden_workflow_env_cases() -> list[tuple[str, str, str, str]]:
  if not WORKFLOWS_DIR.exists():
    return []
  return [
      (
          "discussion_answering.yml",
          "agent-answer-questions",
          "Run Answering Script",
          "ADK_GCP_SA_KEY",
      ),
      (
          "upload-adk-docs-to-vertex-ai-search.yml",
          "upload-adk-docs-to-vertex-ai-search",
          "Run Answering Script",
          "GITHUB_TOKEN",
      ),
  ]


@pytest.mark.parametrize(
    "workflow_name, job_name, step_name, forbidden_key",
    _get_forbidden_workflow_env_cases(),
)
def test_answering_workflows_omit_unused_secrets(
    workflow_name: str,
    job_name: str,
    step_name: str,
    forbidden_key: str,
) -> None:
  """Answering bot workflows do not pass unused raw keys or PATs to scripts."""
  assert forbidden_key not in _step_env_keys(workflow_name, job_name, step_name)


_PLIMSOLL_SAMPLE = (
    SAMPLES_DIR / "environment_and_skills" / "plimsoll_environment"
)
_PLIMSOLL_NO_NOTE = "cat: note.txt: No such file or directory"


def _plimsoll_sample(
    monkeypatch, gates: dict[str, asyncio.Event] | None = None
) -> tuple[Any, Any, list[Any]]:
  """The Plimsoll sample over a mocked client, with a scripted model.

  Returns the sample's agent, the client its environment builds, and the
  sandboxes that client opened, each with files of its own. For "keep WORD"
  the model writes WORD to note.txt, waits for the word's gate if it has one,
  and runs `cat note.txt`; for "show" it only runs that. It answers with what
  the command printed.
  """
  from google.adk.models.base_llm import BaseLlm
  from google.adk.models.llm_response import LlmResponse

  plimsoll_client = pytest.importorskip("plimsoll_client")
  sandboxes = []

  def open_session(**kwargs):
    del kwargs
    # The environment holds one sandbox at a time.
    assert all(sandbox.close.called for sandbox in sandboxes)
    sandbox = mock.MagicMock(name=f"Session {len(sandboxes)}")
    sandbox.isolation = "kernel"
    sandbox.stopped = None
    sandbox.ended = None
    sandbox.files = {}
    sandboxes.append(sandbox)
    return sandbox

  def workspace(session, **kwargs):
    del kwargs
    files = session.files

    def write(path, data, *, cancel):
      del cancel
      assert not session.close.called
      # The environment sends the path resolved against the working
      # directory; the files are kept by their names in it.
      assert path.startswith("/work/")
      files[path.removeprefix("/work/")] = data

    def run(argv, *, env, timeout, cancel):
      del env, timeout, cancel
      assert argv == ["sh", "-c", "cat note.txt"]
      assert not session.close.called
      found = "note.txt" in files
      return py_types.SimpleNamespace(
          exit_code=0 if found else 1,
          stdout_text=files["note.txt"].decode() if found else "",
          stderr_text="" if found else _PLIMSOLL_NO_NOTE,
          timed_out=False,
          stdout_truncated=False,
          stderr_truncated=False,
          result=py_types.SimpleNamespace(isolation="kernel", record=None),
      )

    return mock.MagicMock(root="/work", write=write, run=run)

  client = mock.MagicMock(name="Client")
  client.describe.return_value = py_types.SimpleNamespace(
      provider="docker",
      supports_sessions=True,
      session_environment=py_types.SimpleNamespace(max_timeout_ms=60_000),
  )
  client.open_session.side_effect = open_session
  monkeypatch.setattr(plimsoll_client, "Workspace", workspace)
  # The sample's environment builds its client from these two variables.
  monkeypatch.setenv("PLIMSOLL_URL", "http://plimsoll.test:8746")
  monkeypatch.setenv("PLIMSOLL_TOKEN", "a-token")
  monkeypatch.setattr(
      plimsoll_client,
      "Client",
      mock.Mock(
          side_effect=lambda url, token: {
              ("http://plimsoll.test:8746", "a-token"): client
          }[url, token]
      ),
  )

  class NoteModel(BaseLlm):
    model: str = "note"

    async def generate_content_async(self, llm_request, stream=False):
      turn = []
      for content in llm_request.contents:
        if content.role == "user" and any(p.text for p in content.parts or []):
          turn = [content]
        else:
          turn.append(content)
      words = turn[0].parts[0].text.split()
      answers = [
          part.function_response.response
          for content in turn
          for part in content.parts or []
          if part.function_response
      ]
      if words[0] == "keep" and not answers:
        part = types.Part.from_function_call(
            name="WriteFile", args={"path": "note.txt", "content": words[-1]}
        )
      elif len(answers) < (2 if words[0] == "keep" else 1):
        if gates and words[-1] in gates:
          await gates[words[-1]].wait()
        part = types.Part.from_function_call(
            name="Execute", args={"command": "cat note.txt"}
        )
      else:
        answer = answers[-1]
        part = types.Part.from_text(
            text=answer.get("stdout") or answer.get("stderr") or str(answer)
        )
      yield LlmResponse(content=types.Content(role="model", parts=[part]))

  root_agent = _load_root_agent(_PLIMSOLL_SAMPLE)
  root_agent.model = NoteModel()
  return root_agent, client, sandboxes


async def _plimsoll_turn(
    runner, text: str, session_id: str | None = None, user_id: str = "ann"
):
  """Runs one turn, in a new session of the user unless one is named.

  Returns the agent's last text and the session's ID.
  """
  if session_id is None:
    session = await runner.session_service.create_session(
        app_name=runner.app_name, user_id=user_id
    )
    session_id = session.id
  texts = [
      part.text
      async for event in runner.run_async(
          user_id=user_id,
          session_id=session_id,
          new_message=types.UserContent(text),
      )
      if event.content
      for part in event.content.parts or []
      if part.text
  ]
  return texts[-1], session_id


async def test_plimsoll_sample_gives_its_agent_one_environment(monkeypatch):
  """The agent holds one toolset over one environment; listing opens nothing."""
  from google.adk.integrations.plimsoll import PlimsollEnvironment
  from google.adk.tools.environment import EnvironmentToolset

  root_agent, client, sandboxes = _plimsoll_sample(monkeypatch)

  (toolset,) = root_agent.tools
  assert type(toolset) is EnvironmentToolset
  assert type(toolset._environment) is PlimsollEnvironment
  # Listing the tools, as `adk web` does to draw the agent graph.
  assert [tool.name for tool in await toolset.get_tools()] == [
      "Execute",
      "ReadFile",
      "EditFile",
      "WriteFile",
  ]
  client.describe.assert_not_called()
  assert not sandboxes


async def test_plimsoll_sample_keeps_one_sandbox_until_its_runner_closes(
    monkeypatch,
):
  """A tool call opens the sandbox, every user works in it, a close ends it."""
  from google.adk.runners import InMemoryRunner

  root_agent, client, sandboxes = _plimsoll_sample(monkeypatch)

  async with InMemoryRunner(agent=root_agent, app_name="demo") as runner:
    assert not sandboxes
    answer, session_id = await _plimsoll_turn(runner, "keep alpha")
    assert answer == "alpha"
    # The floor the README states, and nothing else asked of the daemon.
    client.open_session.assert_called_once_with(
        minimum_isolation="kernel", lifetime=None, idle_timeout=None, owner=None
    )
    # The file is there on the session's next turn, and for another user.
    assert await _plimsoll_turn(runner, "show", session_id) == (
        "alpha",
        session_id,
    )
    assert (await _plimsoll_turn(runner, "show", user_id="bob"))[0] == "alpha"
    (sandbox,) = sandboxes
    sandbox.close.assert_not_called()

  (sandbox,) = sandboxes
  sandbox.close.assert_called_once()


async def test_plimsoll_sample_opens_an_empty_sandbox_after_a_runner_closed(
    monkeypatch,
):
  """Runners one after another, as `adk eval --parallelism 1` makes them.

  Each Runner's close closes the sandbox, and the next tool call opens a
  new one that holds none of the files of the one before.
  """
  from google.adk.runners import InMemoryRunner

  root_agent, client, sandboxes = _plimsoll_sample(monkeypatch)

  async with InMemoryRunner(agent=root_agent, app_name="demo") as runner:
    assert (await _plimsoll_turn(runner, "keep alpha"))[0] == "alpha"
  (first,) = sandboxes
  first.close.assert_called_once()

  async with InMemoryRunner(agent=root_agent, app_name="demo") as runner:
    # No error says that the sandbox is another one: the file is missing.
    answer, session_id = await _plimsoll_turn(runner, "show")
    assert answer == _PLIMSOLL_NO_NOTE
    _, second = sandboxes
    assert second.files == {}
    assert await _plimsoll_turn(runner, "keep beta", session_id) == (
        "beta",
        session_id,
    )
    second.close.assert_not_called()

  assert client.open_session.call_count == 2
  first.close.assert_called_once()
  second.close.assert_called_once()
  assert first.files == {"note.txt": b"alpha"}
  assert second.files == {"note.txt": b"beta"}


async def test_plimsoll_sample_overlapping_runners_share_one_sandbox(
    monkeypatch,
):
  """Two Runners at once, as `adk eval` runs cases at its default parallelism.

  Both use the one sandbox, so the later write replaces the earlier one's
  file. The first Runner to close closes the sandbox under the other, whose
  next tool call runs in a new, empty sandbox and raises nothing.
  """
  from google.adk.runners import InMemoryRunner

  gates = {"beta": asyncio.Event()}
  root_agent, client, sandboxes = _plimsoll_sample(monkeypatch, gates)

  async def run_beta() -> str:
    async with InMemoryRunner(agent=root_agent, app_name="demo") as runner:
      return (await _plimsoll_turn(runner, "keep beta"))[0]

  # The beta case writes its note, then waits in the middle of its turn.
  beta = asyncio.create_task(run_beta())
  while not sandboxes or "note.txt" not in sandboxes[0].files:
    await asyncio.sleep(0.01)
  assert sandboxes[0].files == {"note.txt": b"beta"}

  async with InMemoryRunner(agent=root_agent, app_name="demo") as runner:
    assert (await _plimsoll_turn(runner, "keep alpha"))[0] == "alpha"
    # The alpha case wrote into the beta case's sandbox, over its file.
    (shared,) = sandboxes
    assert shared.files == {"note.txt": b"alpha"}
    shared.close.assert_not_called()
  # The alpha case's Runner closed the sandbox while the beta case still runs.
  shared.close.assert_called_once()
  assert not beta.done()

  gates["beta"].set()
  assert await beta == _PLIMSOLL_NO_NOTE
  _, fresh = sandboxes
  assert fresh.files == {}
  assert client.open_session.call_count == 2
  shared.close.assert_called_once()
  fresh.close.assert_called_once()
