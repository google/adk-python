# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from unittest.mock import create_autospec
from unittest.mock import MagicMock
from unittest.mock import patch
import warnings

from google.adk.agents.invocation_context import InvocationContext
from google.adk.code_executors.code_execution_utils import CodeExecutionInput
from google.adk.code_executors.gke_code_executor import GkeCodeExecutor
from k8s_agent_sandbox.commands.command_executor import CommandExecutor
from k8s_agent_sandbox.files.filesystem import Filesystem
from k8s_agent_sandbox.models import ExecutionResult
from k8s_agent_sandbox.models import SandboxDirectConnectionConfig
from k8s_agent_sandbox.models import SandboxGatewayConnectionConfig
from k8s_agent_sandbox.sandbox import Sandbox
from kubernetes import client
from kubernetes import config
from kubernetes.client.rest import ApiException
import pytest


@pytest.fixture
def mock_invocation_context() -> InvocationContext:
  """Fixture for a mock InvocationContext."""
  mock = MagicMock(spec=InvocationContext)
  mock.invocation_id = "test-invocation-123"
  return mock


@pytest.fixture(autouse=True)
def mock_k8s_config():
  """Fixture for auto-mocking Kubernetes config loading."""
  with patch(
      "google.adk.code_executors.gke_code_executor.config"
  ) as mock_config:
    # Simulate fallback from in-cluster to kubeconfig
    mock_config.ConfigException = config.ConfigException
    mock_config.load_incluster_config.side_effect = config.ConfigException
    yield mock_config


@pytest.fixture
def mock_k8s_clients():
  """Fixture for mock Kubernetes API clients."""
  with patch(
      "google.adk.code_executors.gke_code_executor.client"
  ) as mock_client_class:
    mock_batch_v1 = MagicMock(spec=client.BatchV1Api)
    mock_created_job = mock_batch_v1.create_namespaced_job.return_value
    mock_created_job.api_version = "batch/v1"
    mock_created_job.kind = "Job"
    mock_created_job.metadata.name = "test-job"
    mock_created_job.metadata.uid = "test-job-uid"
    mock_core_v1 = MagicMock(spec=client.CoreV1Api)
    mock_batch_v1.create_namespaced_job.return_value = client.V1Job(
        api_version="batch/v1",
        kind="Job",
        metadata=client.V1ObjectMeta(name="test-job", uid="test-job-uid"),
    )
    mock_client_class.BatchV1Api.return_value = mock_batch_v1
    mock_client_class.CoreV1Api.return_value = mock_core_v1
    yield {
        "batch_v1": mock_batch_v1,
        "core_v1": mock_core_v1,
    }


def mock_pod(name: str = "test-pod-name", exit_code: int | None = None):
  """Builds a mock Pod, reporting a terminated code container if asked to.

  Args:
    name: The name of the pod.
    exit_code: The status the code container terminated with, or None to
      simulate a pod that reports no terminated container at all.
  """
  pod = MagicMock()
  pod.metadata.name = name
  if exit_code is None:
    pod.status.container_statuses = None
    return pod

  container_status = MagicMock()
  container_status.name = "code-runner"
  container_status.state.terminated.exit_code = exit_code
  pod.status.container_statuses = [container_status]
  return pod


def _make_sandbox_mock(
    *,
    claim_name: str = "sandbox-claim-1234abcd",
    stdout: str = "",
    stderr: str = "",
    exit_code: int = 0,
) -> MagicMock:
  """Builds an autospec'd mock Sandbox with ExecutionResult output."""
  mock_sandbox = create_autospec(Sandbox, instance=True)
  mock_sandbox.claim_name = claim_name
  mock_sandbox.files = create_autospec(Filesystem, instance=True)
  mock_sandbox.commands = create_autospec(CommandExecutor, instance=True)
  mock_sandbox.commands.run.return_value = ExecutionResult(
      stdout=stdout,
      stderr=stderr,
      exit_code=exit_code,
  )
  return mock_sandbox


class TestGkeCodeExecutor:
  """Unit tests for the GkeCodeExecutor."""

  def test_init_defaults(self):
    """Tests that the executor initializes with correct default values."""
    executor = GkeCodeExecutor()
    assert executor.namespace == "default"
    assert executor.image == "python:3.11-slim"
    assert executor.timeout_seconds == 300
    assert executor.cpu_requested == "200m"
    assert executor.mem_limit == "512Mi"
    assert executor.executor_type == "job"

  @patch(
      "google.adk.code_executors.gke_code_executor.SandboxClient",
      autospec=True,
  )
  def test_init_with_overrides(self, mock_sandbox_client):
    """Tests that class attributes can be overridden at instantiation."""
    executor = GkeCodeExecutor(
        namespace="test-ns",
        image="custom-python:latest",
        timeout_seconds=60,
        cpu_limit="1000m",
        executor_type="sandbox",
    )
    assert executor.namespace == "test-ns"
    assert executor.image == "custom-python:latest"
    assert executor.timeout_seconds == 60
    assert executor.cpu_limit == "1000m"
    assert executor.executor_type == "sandbox"
    assert executor.sandbox_template == "python-sandbox-template"
    assert executor.sandbox_warmpool is None

  def test_init_sandbox_warmpool_does_not_warn(self):
    """Tests that sandbox_warmpool initializes without a DeprecationWarning."""
    with warnings.catch_warnings(record=True) as record:
      warnings.simplefilter("always")
      executor = GkeCodeExecutor(
          executor_type="sandbox",
          sandbox_warmpool="my-warmpool",
      )
    assert executor.sandbox_warmpool == "my-warmpool"
    assert not [w for w in record if issubclass(w.category, DeprecationWarning)]

  def test_init_sandbox_template_emits_deprecation_warning(self):
    """Tests that explicit sandbox_template emits a caller-attributed warning."""
    with pytest.warns(DeprecationWarning, match="sandbox_template") as record:
      legacy_executor = GkeCodeExecutor(
          executor_type="sandbox",
          sandbox_template="legacy-pool",
      )
    assert legacy_executor.sandbox_template == "legacy-pool"
    assert record[0].filename == __file__

  @pytest.mark.parametrize("warmpool", ["", "   "])
  def test_init_sandbox_rejects_empty_warmpool(self, warmpool):
    """Tests that empty or whitespace warmpool raises ValueError."""
    with pytest.raises(ValueError, match="sandbox_warmpool"):
      GkeCodeExecutor(executor_type="sandbox", sandbox_warmpool=warmpool)

  def test_init_sandbox_rejects_none_warmpool_and_template(self):
    """Tests that setting both warmpool and template to None raises ValueError."""
    with pytest.warns(DeprecationWarning, match="sandbox_template"):
      with pytest.raises(ValueError, match="sandbox_warmpool"):
        GkeCodeExecutor(
            executor_type="sandbox",
            sandbox_warmpool=None,
            sandbox_template=None,
        )

  def test_init_sandbox_rejects_conflicting_connection_config(self):
    """Tests that setting both gateway_name and connection_config fails."""
    with pytest.raises(
        ValueError,
        match="Cannot set both `sandbox_connection_config` and",
    ):
      GkeCodeExecutor(
          executor_type="sandbox",
          sandbox_gateway_name="my-gateway",
          sandbox_connection_config=SandboxDirectConnectionConfig(
              api_url="http://router:8080"
          ),
      )

  def test_init_backward_compatibility(self):
    """Tests that the executor can be initialized with positional arguments."""
    executor = GkeCodeExecutor(
        "/path/to/kubeconfig",
        "test-context",
        namespace="test-ns",
        image="test-image",
        timeout_seconds=100,
        executor_type="job",
        cpu_requested="100m",
        mem_requested="128Mi",
        cpu_limit="200m",
        mem_limit="256Mi",
    )
    assert executor.namespace == "test-ns"
    assert executor.image == "test-image"
    assert executor.timeout_seconds == 100
    assert executor.executor_type == "job"
    assert executor.cpu_requested == "100m"
    assert executor.mem_requested == "128Mi"
    assert executor.cpu_limit == "200m"
    assert executor.mem_limit == "256Mi"
    assert executor.kubeconfig_path == "/path/to/kubeconfig"
    assert executor.kubeconfig_context == "test-context"

  def test_init_partial_positional_args(self):
    """Tests initialization with partial positional arguments."""
    executor = GkeCodeExecutor("/path/to/kubeconfig")
    assert executor.kubeconfig_path == "/path/to/kubeconfig"
    assert executor.kubeconfig_context is None

  def test_init_mixed_args(self):
    """Tests initialization with mixed positional and keyword arguments."""
    executor = GkeCodeExecutor(
        "/path/to/kubeconfig",
        kubeconfig_context="test-context",
        namespace="test-ns",
    )
    assert executor.kubeconfig_path == "/path/to/kubeconfig"

  def test_init_sandbox_missing_dependency(self):
    """Tests that init raises ImportError if k8s-agent-sandbox is missing."""
    with patch(
        "google.adk.code_executors.gke_code_executor.SandboxClient", None
    ):
      with pytest.raises(ImportError, match="k8s-agent-sandbox not found"):
        GkeCodeExecutor(executor_type="sandbox")

        GkeCodeExecutor(executor_type="sandbox")

  @patch("google.adk.code_executors.gke_code_executor.Watch")
  def test_execute_code_success(
      self,
      mock_watch,
      mock_k8s_clients,
      mock_invocation_context,
  ):
    """Tests the happy path for successful code execution."""
    # Setup Mocks
    mock_job = MagicMock()
    mock_job.status.succeeded = True
    mock_job.status.failed = None
    mock_watch.return_value.stream.return_value = [{"object": mock_job}]

    mock_pod_list = MagicMock()
    mock_pod_list.items = [mock_pod(exit_code=0)]
    mock_k8s_clients["core_v1"].list_namespaced_pod.return_value = mock_pod_list
    mock_k8s_clients["core_v1"].read_namespaced_pod_log.return_value = (
        "hello world"
    )

    # Execute
    executor = GkeCodeExecutor()
    code_input = CodeExecutionInput(code='print("hello world")')
    result = executor.execute_code(mock_invocation_context, code_input)

    # Assert
    assert result.stdout == "hello world"
    assert result.stderr == ""
    assert result.exit_code == 0
    mock_k8s_clients[
        "core_v1"
    ].create_namespaced_config_map.assert_called_once()
    mock_k8s_clients["batch_v1"].create_namespaced_job.assert_called_once()
    mock_k8s_clients["core_v1"].patch_namespaced_config_map.assert_called_once()
    body = mock_k8s_clients[
        "core_v1"
    ].patch_namespaced_config_map.call_args.kwargs["body"]
    assert body == {
        "metadata": {
            "ownerReferences": [
                client.V1OwnerReference(
                    api_version="batch/v1",
                    kind="Job",
                    name="test-job",
                    uid="test-job-uid",
                    controller=True,
                )
            ]
        }
    }
    assert client.ApiClient().sanitize_for_serialization(body) == {
        "metadata": {
            "ownerReferences": [{
                "apiVersion": "batch/v1",
                "controller": True,
                "kind": "Job",
                "name": "test-job",
                "uid": "test-job-uid",
            }]
        }
    }
    mock_k8s_clients["core_v1"].read_namespaced_pod_log.assert_called_once()

  @patch("google.adk.code_executors.gke_code_executor.Watch")
  def test_execute_code_job_failed(
      self,
      mock_watch,
      mock_k8s_clients,
      mock_invocation_context,
  ):
    """Tests the path where the Kubernetes Job fails."""
    mock_job = MagicMock()
    mock_job.status.succeeded = None
    mock_job.status.failed = True
    mock_watch.return_value.stream.return_value = [{"object": mock_job}]
    mock_pod_list = MagicMock()
    mock_pod_list.items = [mock_pod(exit_code=2)]
    mock_k8s_clients["core_v1"].list_namespaced_pod.return_value = mock_pod_list
    mock_k8s_clients["core_v1"].read_namespaced_pod_log.return_value = (
        "Traceback...\nValueError: failure"
    )

    executor = GkeCodeExecutor()
    result = executor.execute_code(
        mock_invocation_context, CodeExecutionInput(code="fail")
    )

    assert result.stdout == ""
    assert "Job failed. Logs:" in result.stderr
    assert "ValueError: failure" in result.stderr
    assert result.exit_code == 2

  @patch("google.adk.code_executors.gke_code_executor.Watch")
  def test_execute_code_job_failed_without_terminated_container(
      self,
      mock_watch,
      mock_k8s_clients,
      mock_invocation_context,
  ):
    """Tests the fallback when the pod reports no terminated container."""
    mock_job = MagicMock()
    mock_job.status.succeeded = None
    mock_job.status.failed = True
    mock_watch.return_value.stream.return_value = [{"object": mock_job}]
    mock_pod_list = MagicMock()
    mock_pod_list.items = [mock_pod(exit_code=None)]
    mock_k8s_clients["core_v1"].list_namespaced_pod.return_value = mock_pod_list
    mock_k8s_clients["core_v1"].read_namespaced_pod_log.return_value = "gone"

    executor = GkeCodeExecutor()
    result = executor.execute_code(
        mock_invocation_context, CodeExecutionInput(code="fail")
    )

    # Nothing reported a status, so the code is narrowed to what the Job's
    # outcome implies.
    assert result.exit_code == 1

  def test_execute_code_api_exception(
      self, mock_k8s_clients, mock_invocation_context
  ):
    """Tests handling of an ApiException from the K8s client."""
    mock_k8s_clients["core_v1"].create_namespaced_config_map.side_effect = (
        ApiException(reason="Test API Error")
    )
    executor = GkeCodeExecutor()
    result = executor.execute_code(
        mock_invocation_context, CodeExecutionInput(code="...")
    )

    assert result.stdout == ""
    assert "Kubernetes API error: Test API Error" in result.stderr
    # The executor failed before the code ran, so there is no status to report.
    assert result.exit_code is None

  @patch("google.adk.code_executors.gke_code_executor.Watch")
  def test_execute_code_timeout(
      self,
      mock_watch,
      mock_k8s_clients,
      mock_invocation_context,
  ):
    """Tests the case where the job watch times out."""
    mock_watch.return_value.stream.return_value = (
        []
    )  # Empty stream simulates timeout
    mock_k8s_clients["core_v1"].read_namespaced_pod_log.return_value = (
        "Still running..."
    )

    executor = GkeCodeExecutor(timeout_seconds=1)
    result = executor.execute_code(
        mock_invocation_context, CodeExecutionInput(code="...")
    )

    assert result.stdout == ""
    assert "Executor timed out" in result.stderr
    assert "did not complete within 1s" in result.stderr
    assert "Pod Logs:\nStill running..." in result.stderr

  def test_create_job_manifest_structure(self, mock_invocation_context):
    """Tests the correctness of the generated Job manifest."""
    executor = GkeCodeExecutor(namespace="test-ns", image="test-img:v1")
    job = executor._create_job_manifest(
        "test-job", "test-cm", mock_invocation_context
    )

    # Check top-level properties
    assert isinstance(job, client.V1Job)
    assert job.api_version == "batch/v1"
    assert job.kind == "Job"
    assert job.metadata.name == "test-job"
    assert job.spec.backoff_limit == 0
    assert job.spec.ttl_seconds_after_finished == 600

    # Check pod template properties
    pod_spec = job.spec.template.spec
    assert pod_spec.restart_policy == "Never"
    assert pod_spec.automount_service_account_token is False
    assert pod_spec.runtime_class_name == "gvisor"
    assert len(pod_spec.tolerations) == 1
    assert pod_spec.tolerations[0].value == "gvisor"
    assert len(pod_spec.volumes) == 1
    assert pod_spec.volumes[0].name == "code-volume"
    assert pod_spec.volumes[0].config_map.name == "test-cm"

    # Check container properties
    container = pod_spec.containers[0]
    assert container.name == "code-runner"
    assert container.image == "test-img:v1"
    assert container.command == ["python3", "/app/code.py"]

    # Check security context
    sec_context = container.security_context
    assert sec_context.run_as_non_root is True
    assert sec_context.run_as_user == 1001
    assert sec_context.allow_privilege_escalation is False
    assert sec_context.read_only_root_filesystem is True
    assert sec_context.capabilities.drop == ["ALL"]

  @patch(
      "google.adk.code_executors.gke_code_executor.SandboxClient",
      autospec=True,
  )
  def test_execute_code_forks_to_sandbox(
      self,
      mock_sandbox_client,
      mock_invocation_context,
      mock_k8s_clients,
  ):
    """Tests execute_code with executor_type='sandbox'.

    Verifies that execute_code uses SandboxClient when executor_type is set to
    'sandbox'.
    """
    mock_sandbox = _make_sandbox_mock(stdout="sandbox stdout")
    mock_client_instance = mock_sandbox_client.return_value
    mock_client_instance.create_sandbox.return_value = mock_sandbox

    executor = GkeCodeExecutor(executor_type="sandbox")
    code_input = CodeExecutionInput(code='print("sandbox")')

    result = executor.execute_code(mock_invocation_context, code_input)

    assert result.stdout == "sandbox stdout"
    assert result.stderr == ""
    assert result.exit_code == 0

    mock_sandbox_client.assert_called_once_with(connection_config=None)
    mock_client_instance.create_sandbox.assert_called_once_with(
        warmpool="python-sandbox-template",
        namespace="default",
        sandbox_ready_timeout=300,
    )
    mock_sandbox.files.write.assert_called_once_with(
        "script.py", code_input.code, timeout=300
    )
    mock_sandbox.commands.run.assert_called_once_with(
        "python3 script.py", timeout=300
    )
    mock_client_instance.delete_sandbox.assert_called_once_with(
        "sandbox-claim-1234abcd", namespace="default"
    )
    mock_k8s_clients["batch_v1"].create_namespaced_job.assert_not_called()

  @patch(
      "google.adk.code_executors.gke_code_executor.SandboxClient",
      autospec=True,
  )
  def test_execute_code_sandbox_with_warmpool_and_gateway(
      self,
      mock_sandbox_client,
      mock_invocation_context,
  ):
    """Tests warmpool, gateway config, namespace, and timeout wiring."""
    mock_sandbox = _make_sandbox_mock(
        claim_name="sandbox-claim-gw", stdout="ok"
    )
    mock_client_instance = mock_sandbox_client.return_value
    mock_client_instance.create_sandbox.return_value = mock_sandbox

    executor = GkeCodeExecutor(
        executor_type="sandbox",
        namespace="agent-ns",
        timeout_seconds=45,
        sandbox_warmpool="python-warmpool",
        sandbox_gateway_name="sandbox-gw",
    )
    result = executor.execute_code(
        mock_invocation_context, CodeExecutionInput(code='print("ok")')
    )

    assert result.stdout == "ok"
    mock_sandbox_client.assert_called_once_with(
        connection_config=SandboxGatewayConnectionConfig(
            gateway_name="sandbox-gw",
            gateway_namespace="agent-ns",
        )
    )
    mock_client_instance.create_sandbox.assert_called_once_with(
        warmpool="python-warmpool",
        namespace="agent-ns",
        sandbox_ready_timeout=45,
    )
    mock_sandbox.files.write.assert_called_once_with(
        "script.py", 'print("ok")', timeout=45
    )
    mock_sandbox.commands.run.assert_called_once_with(
        "python3 script.py", timeout=45
    )
    mock_client_instance.delete_sandbox.assert_called_once_with(
        "sandbox-claim-gw", namespace="agent-ns"
    )

  @patch(
      "google.adk.code_executors.gke_code_executor.SandboxClient",
      autospec=True,
  )
  def test_execute_code_sandbox_with_custom_connection_config(
      self,
      mock_sandbox_client,
      mock_invocation_context,
  ):
    """Tests forwarding a custom sandbox_connection_config directly."""
    mock_sandbox = _make_sandbox_mock(stdout="direct")
    mock_client_instance = mock_sandbox_client.return_value
    mock_client_instance.create_sandbox.return_value = mock_sandbox
    direct_config = SandboxDirectConnectionConfig(
        api_url="http://sandbox-router:8080"
    )

    executor = GkeCodeExecutor(
        executor_type="sandbox",
        sandbox_warmpool="python-warmpool",
        sandbox_connection_config=direct_config,
    )
    result = executor.execute_code(
        mock_invocation_context, CodeExecutionInput(code='print("direct")')
    )

    assert result.stdout == "direct"
    mock_sandbox_client.assert_called_once_with(connection_config=direct_config)

  @patch(
      "google.adk.code_executors.gke_code_executor.SandboxClient",
      autospec=True,
  )
  def test_execute_code_sandbox_connection_error(
      self,
      mock_sandbox_client,
      mock_invocation_context,
  ):
    """Tests handling of exceptions from SandboxClient before creation."""
    mock_client_instance = mock_sandbox_client.return_value
    mock_client_instance.create_sandbox.side_effect = Exception(
        "Connection failed"
    )

    executor = GkeCodeExecutor(executor_type="sandbox")
    code_input = CodeExecutionInput(code='print("sandbox")')

    with pytest.raises(Exception, match="Connection failed"):
      executor.execute_code(mock_invocation_context, code_input)

    mock_client_instance.delete_sandbox.assert_not_called()

  @patch(
      "google.adk.code_executors.gke_code_executor.SandboxClient",
      autospec=True,
  )
  def test_execute_code_sandbox_runtime_error(
      self,
      mock_sandbox_client,
      mock_invocation_context,
  ):
    """Tests handling of RuntimeError from SandboxClient."""
    mock_client_instance = mock_sandbox_client.return_value
    mock_client_instance.create_sandbox.side_effect = RuntimeError(
        "Gateway not found"
    )

    executor = GkeCodeExecutor(executor_type="sandbox")
    code_input = CodeExecutionInput(code='print("sandbox")')

    with pytest.raises(
        RuntimeError, match="Sandbox infrastructure error: Gateway not found"
    ):
      executor.execute_code(mock_invocation_context, code_input)

    mock_client_instance.delete_sandbox.assert_not_called()

  @patch(
      "google.adk.code_executors.gke_code_executor.SandboxClient",
      autospec=True,
  )
  def test_execute_code_sandbox_timeout_error(
      self,
      mock_sandbox_client,
      mock_invocation_context,
  ):
    """Tests handling of TimeoutError and cleanup of claimed sandbox."""
    mock_sandbox = _make_sandbox_mock()
    mock_sandbox.commands.run.side_effect = TimeoutError("Execution timed out")
    mock_client_instance = mock_sandbox_client.return_value
    mock_client_instance.create_sandbox.return_value = mock_sandbox

    executor = GkeCodeExecutor(executor_type="sandbox")
    code_input = CodeExecutionInput(code='print("sandbox")')

    result = executor.execute_code(mock_invocation_context, code_input)

    assert result.stdout == ""
    assert "Sandbox timed out: Execution timed out" in result.stderr
    mock_client_instance.delete_sandbox.assert_called_once_with(
        "sandbox-claim-1234abcd", namespace="default"
    )

  @patch(
      "google.adk.code_executors.gke_code_executor.SandboxClient",
      autospec=True,
  )
  def test_execute_code_sandbox_cleans_up_on_run_error(
      self,
      mock_sandbox_client,
      mock_invocation_context,
  ):
    """Tests that claimed sandbox is deleted if command execution fails."""
    mock_sandbox = _make_sandbox_mock()
    mock_sandbox.commands.run.side_effect = RuntimeError("Runtime crashed")
    mock_client_instance = mock_sandbox_client.return_value
    mock_client_instance.create_sandbox.return_value = mock_sandbox

    executor = GkeCodeExecutor(executor_type="sandbox")
    with pytest.raises(
        RuntimeError, match="Sandbox infrastructure error: Runtime crashed"
    ):
      executor.execute_code(
          mock_invocation_context, CodeExecutionInput(code="1/0")
      )

    mock_client_instance.delete_sandbox.assert_called_once_with(
        "sandbox-claim-1234abcd", namespace="default"
    )

  @patch(
      "google.adk.code_executors.gke_code_executor.SandboxClient",
      autospec=True,
  )
  def test_execute_code_sandbox_inactive_connection_cleans_up(
      self,
      mock_sandbox_client,
      mock_invocation_context,
  ):
    """Tests error handling and cleanup when sandbox engines are inactive."""
    mock_sandbox = _make_sandbox_mock()
    mock_sandbox.files = None
    mock_client_instance = mock_sandbox_client.return_value
    mock_client_instance.create_sandbox.return_value = mock_sandbox

    executor = GkeCodeExecutor(executor_type="sandbox")
    with pytest.raises(
        RuntimeError,
        match="Sandbox infrastructure error: Sandbox connection is not active.",
    ):
      executor.execute_code(
          mock_invocation_context, CodeExecutionInput(code="print(1)")
      )

    mock_client_instance.delete_sandbox.assert_called_once_with(
        "sandbox-claim-1234abcd", namespace="default"
    )

  @patch(
      "google.adk.code_executors.gke_code_executor.SandboxClient",
      autospec=True,
  )
  def test_execute_code_sandbox_preserves_result_when_delete_fails(
      self,
      mock_sandbox_client,
      mock_invocation_context,
  ):
    """Tests that a delete_sandbox error does not mask the execution result."""
    mock_sandbox = _make_sandbox_mock(stdout="computed ok", exit_code=0)
    mock_client_instance = mock_sandbox_client.return_value
    mock_client_instance.create_sandbox.return_value = mock_sandbox
    mock_client_instance.delete_sandbox.side_effect = RuntimeError(
        "cleanup failed"
    )

    executor = GkeCodeExecutor(executor_type="sandbox")
    result = executor.execute_code(
        mock_invocation_context, CodeExecutionInput(code='print("computed ok")')
    )

    assert result.stdout == "computed ok"
    assert result.stderr == ""
    assert result.exit_code == 0
    mock_client_instance.delete_sandbox.assert_called_once_with(
        "sandbox-claim-1234abcd", namespace="default"
    )

  @patch(
      "google.adk.code_executors.gke_code_executor.SandboxClient",
      autospec=True,
  )
  @patch("google.adk.code_executors.gke_code_executor.Watch")
  def test_execute_code_forks_to_job(
      self,
      mock_watch,
      mock_sandbox_client,
      mock_invocation_context,
      mock_k8s_clients,
  ):
    """Tests that execute_code uses K8s Job when executor_type='job'."""
    # Setup K8s Job mocks (success path)
    mock_job = MagicMock()
    mock_job.status.succeeded = True
    mock_watch.return_value.stream.return_value = [{"object": mock_job}]

    mock_k8s_clients["core_v1"].list_namespaced_pod.return_value.items = [
        mock_pod(name="pod-1", exit_code=None)
    ]
    mock_k8s_clients["core_v1"].read_namespaced_pod_log.return_value = (
        "job stdout"
    )

    # Instantiate with job type
    executor = GkeCodeExecutor(executor_type="job")
    code_input = CodeExecutionInput(code='print("job")')

    # Execute
    result = executor.execute_code(mock_invocation_context, code_input)

    # Assertions
    assert result.stdout == "job stdout"
    # No terminated container to read, so the succeeding Job implies 0.
    assert result.exit_code == 0

    # Verify Job path WAS taken
    mock_k8s_clients["batch_v1"].create_namespaced_job.assert_called_once()

    # Verify SandboxClient was NOT used
    mock_sandbox_client.assert_not_called()

  @patch(
      "google.adk.code_executors.gke_code_executor.SandboxClient",
      autospec=True,
  )
  def test_execute_in_sandbox_returns_stderr(
      self,
      mock_sandbox_client,
      mock_invocation_context,
  ):
    """Tests that stderr and exit_code from sandbox run are propagated."""
    mock_sandbox = _make_sandbox_mock(stdout="", stderr="oops\n", exit_code=1)
    mock_client_instance = mock_sandbox_client.return_value
    mock_client_instance.create_sandbox.return_value = mock_sandbox

    executor = GkeCodeExecutor(executor_type="sandbox")
    code_input = CodeExecutionInput(
        code="import sys; print('oops', file=sys.stderr)"
    )

    result = executor.execute_code(mock_invocation_context, code_input)

    assert result.stdout == ""
    assert result.stderr == "oops\n"
    assert result.exit_code == 1
    mock_sandbox.files.write.assert_called_once_with(
        "script.py", code_input.code, timeout=300
    )
    mock_sandbox.commands.run.assert_called_once_with(
        "python3 script.py", timeout=300
    )
    mock_client_instance.delete_sandbox.assert_called_once_with(
        "sandbox-claim-1234abcd", namespace="default"
    )

  def test_execute_code_cleans_up_configmap_on_job_creation_failure(
      self, mock_k8s_clients, mock_invocation_context
  ):
    """Deletes the orphaned ConfigMap when Job creation fails."""
    mock_k8s_clients["batch_v1"].create_namespaced_job.side_effect = (
        ApiException(status=429, reason="Too Many Requests")
    )

    executor = GkeCodeExecutor()
    result = executor.execute_code(
        mock_invocation_context, CodeExecutionInput(code="print(1)")
    )

    assert "Kubernetes API error: Too Many Requests" in result.stderr
    created_name = (
        mock_k8s_clients["core_v1"]
        .create_namespaced_config_map.call_args.kwargs["body"]
        .metadata.name
    )
    mock_k8s_clients[
        "core_v1"
    ].delete_namespaced_config_map.assert_called_once_with(
        name=created_name, namespace="default"
    )

  @patch("google.adk.code_executors.gke_code_executor.Watch")
  def test_execute_code_timeout_without_pod_returns_result(
      self, mock_watch, mock_k8s_clients, mock_invocation_context
  ):
    """Returns a structured error result if a timed-out Job has no Pod."""
    mock_watch.return_value.stream.return_value = []
    mock_k8s_clients["core_v1"].list_namespaced_pod.return_value.items = []

    executor = GkeCodeExecutor(timeout_seconds=1)
    result = executor.execute_code(
        mock_invocation_context, CodeExecutionInput(code="print(1)")
    )

    assert "Executor timed out" in result.stderr
    assert "Pod Logs:\n(unavailable:" in result.stderr
    assert "Could not find Pod for Job" in result.stderr
    mock_k8s_clients["core_v1"].delete_namespaced_config_map.assert_not_called()
