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

import logging
from typing import cast
import uuid
import warnings

import kubernetes as k8s
from kubernetes.watch import Watch
from pydantic import field_validator
from pydantic import model_validator
from typing_extensions import Literal
from typing_extensions import override
from typing_extensions import TYPE_CHECKING

from ..agents.invocation_context import InvocationContext
from .base_code_executor import BaseCodeExecutor
from .code_execution_utils import CodeExecutionInput
from .code_execution_utils import CodeExecutionResult

if TYPE_CHECKING:
  from k8s_agent_sandbox.models import SandboxConnectionConfig
  from k8s_agent_sandbox.models import SandboxGatewayConnectionConfig as _SandboxGatewayConnectionConfig
  from k8s_agent_sandbox.sandbox import Sandbox
  from k8s_agent_sandbox.sandbox_client import SandboxClient as _SandboxClient

SandboxClient: type[_SandboxClient[Sandbox]] | None = None
_SANDBOX_GATEWAY_CONNECTION_CONFIG: (
    type[_SandboxGatewayConnectionConfig] | None
) = None
try:
  from k8s_agent_sandbox import models as _sandbox_models
  from k8s_agent_sandbox import sandbox_client as _sandbox_client_mod

  _imported_sandbox_client: type[_SandboxClient[Sandbox]] = (
      _sandbox_client_mod.SandboxClient
  )
  _imported_gateway_config: type[_SandboxGatewayConnectionConfig] = (
      _sandbox_models.SandboxGatewayConnectionConfig
  )
except (ImportError, AttributeError):
  pass
else:
  SandboxClient = _imported_sandbox_client
  _SANDBOX_GATEWAY_CONNECTION_CONFIG = _imported_gateway_config

# Expose these for tests to monkeypatch.
client = k8s.client
config = k8s.config
ApiException = k8s.client.exceptions.ApiException

logger = logging.getLogger("google_adk." + __name__)

# Name of the Job container that runs the user's code, and so the one whose
# termination status is the status of the execution.
_CODE_CONTAINER_NAME = "code-runner"

_MISSING_SANDBOX_DEPENDENCY_MSG = (
    "k8s-agent-sandbox not found. To use Agent Sandbox, please install"
    " google-adk with the extensions extra: pip install"
    " google-adk[extensions]"
)


class GkeCodeExecutor(BaseCodeExecutor):
  """Executes Python code in a dedicated Pod on GKE.

  This executor supports two modes of execution: 'job' and 'sandbox', which do
  not provide the same isolation.

  Job Mode (default):
  Securely runs code by dynamically creating a Kubernetes Job for each execution
  request. The user's code is mounted via a ConfigMap, and the Pod is hardened
  with a strict security context and resource limits. The Pod also requests the
  gVisor runtime, so this is the mode that isolates the code from the host
  kernel.

  Sandbox Mode:
  Executes code using the Agent Sandbox Client (k8s-agent-sandbox >= 0.5). The
  Pod is claimed from a SandboxWarmPool already installed in the cluster, so its
  runtime class and security context come from that warm pool's template rather
  than from this executor. This mode requires additional infrastructure to be
  deployed in the cluster, specifically:
  - Agent-sandbox controller
  - Sandbox warm pool (e.g., python-sandbox-warmpool)
  - Sandbox router and gateway (or in-cluster connectivity)

  Key Features:
  - In job mode, sandboxed execution using the gVisor runtime and a
    secure-by-default Pod configuration (non-root, no privileges).
  - Ephemeral, per-execution environments using Kubernetes Jobs.
  - Automatic garbage collection of completed Jobs and Pods via TTL.
  - Efficient, event-driven waiting using the Kubernetes watch API.

  RBAC Permissions:
  This executor requires a ServiceAccount with specific RBAC permissions. The
  Role granted to the ServiceAccount must include rules to manage Jobs,
  ConfigMaps, and Pod logs. Below is a minimal set of required permissions:

  rules:
  # For creating/deleting code ConfigMaps and patching ownerReferences
  - apiGroups: [""] # Core API Group
  resources: ["configmaps"]
  verbs: ["create", "delete", "get", "patch"]
  # For watching Job completion status
  - apiGroups: ["batch"]
  resources: ["jobs"]
  verbs: ["get", "list", "watch", "create", "delete"]
  # For retrieving logs from the completed Job's Pod
  - apiGroups: [""] # Core API Group
  resources: ["pods", "pods/log"]
  verbs: ["get", "list"]
  """

  namespace: str = "default"
  image: str = "python:3.11-slim"
  timeout_seconds: int = 300
  executor_type: Literal["job", "sandbox"] = "job"
  cpu_requested: str = "200m"
  mem_requested: str = "256Mi"
  # The maximum CPU the container can use, in "millicores". 1000m is 1 full CPU core.
  cpu_limit: str = "500m"
  mem_limit: str = "512Mi"

  kubeconfig_path: str | None = None
  kubeconfig_context: str | None = None

  # Sandbox configuration
  sandbox_gateway_name: str | None = None
  """Name of the Kubernetes Gateway used to reach the sandbox router.

  When set, a ``SandboxGatewayConnectionConfig`` is constructed for
  ``SandboxClient``. Mutually exclusive with ``sandbox_connection_config``.
  """
  sandbox_template: str | None = "python-sandbox-template"
  """Deprecated alias for ``sandbox_warmpool``.

  Retained for backwards compatibility with earlier ADK releases; pass
  ``sandbox_warmpool`` instead.
  """
  sandbox_warmpool: str | None = None
  """Name of the ``SandboxWarmPool`` to claim sandboxes from in sandbox mode.

  Falls back to ``sandbox_template`` when unset.
  """
  sandbox_connection_config: object | None = None
  """Optional ``k8s_agent_sandbox`` connection configuration passed directly to
  ``SandboxClient``.

  Supports any ``SandboxConnectionConfig`` (for example,
  ``SandboxDirectConnectionConfig``, ``SandboxInClusterConnectionConfig``,
  ``SandboxGatewayConnectionConfig``, or ``SandboxLocalTunnelConnectionConfig``).
  Mutually exclusive with ``sandbox_gateway_name``.
  """

  _batch_v1: k8s.client.BatchV1Api
  _core_v1: k8s.client.CoreV1Api

  def __init__(
      self,
      kubeconfig_path: str | None = None,
      kubeconfig_context: str | None = None,
      **data: object,
  ) -> None:
    """Initializes the executor and the Kubernetes API clients.

    This constructor supports multiple authentication methods:
    1. Explicitly via a kubeconfig file path and context.
    2. Automatically via in-cluster service account (when running in GKE).
    3. Automatically via the default local kubeconfig file (~/.kube/config).
    """
    if "sandbox_template" in data:
      warnings.warn(
          "The `sandbox_template` field is deprecated; use `sandbox_warmpool`"
          " instead.",
          DeprecationWarning,
          stacklevel=2,
      )
    super().__init__(**data)
    self.kubeconfig_path = kubeconfig_path
    self.kubeconfig_context = kubeconfig_context

    if self.kubeconfig_path:
      try:
        logger.info(f"Using explicit kubeconfig from '{self.kubeconfig_path}'.")
        config.load_kube_config(
            config_file=self.kubeconfig_path, context=self.kubeconfig_context
        )
      except config.ConfigException as e:
        logger.error(
            f"Failed to load explicit kubeconfig from {self.kubeconfig_path}",
            exc_info=True,
        )
        raise RuntimeError(
            "Failed to configure Kubernetes client from provided path."
        ) from e
    else:
      try:
        config.load_incluster_config()
        logger.info("Using in-cluster Kubernetes configuration.")
      except config.ConfigException:
        try:
          logger.info(
              "In-cluster config not found. Falling back to default local"
              " kubeconfig."
          )
          config.load_kube_config()
        except config.ConfigException as e:
          logger.error(
              "Could not configure Kubernetes client automatically.",
              exc_info=True,
          )
          raise RuntimeError(
              "Failed to find any valid Kubernetes configuration."
          ) from e

    self._batch_v1 = client.BatchV1Api()
    self._core_v1 = client.CoreV1Api()

  @field_validator("executor_type")
  @classmethod
  def _check_sandbox_dependency(cls, v: str) -> str:
    if v == "sandbox" and SandboxClient is None:
      raise ImportError(_MISSING_SANDBOX_DEPENDENCY_MSG)
    return v

  @model_validator(mode="after")
  def _validate_sandbox_config(self) -> GkeCodeExecutor:
    if self.executor_type == "sandbox":
      if (
          self.sandbox_connection_config is not None
          and self.sandbox_gateway_name
      ):
        raise ValueError(
            "Cannot set both `sandbox_connection_config` and"
            " `sandbox_gateway_name`."
        )
      self._resolve_sandbox_warmpool()
    return self

  def _resolve_sandbox_warmpool(self) -> str:
    """Returns the warm pool name to claim sandboxes from."""
    warmpool = (
        self.sandbox_warmpool
        if self.sandbox_warmpool is not None
        else self.sandbox_template
    )
    if not warmpool or not warmpool.strip():
      raise ValueError(
          "A non-empty `sandbox_warmpool` (or deprecated `sandbox_template`) is"
          " required when `executor_type='sandbox'`."
      )
    return warmpool

  def _build_sandbox_connection_config(
      self,
  ) -> SandboxConnectionConfig | None:
    """Builds the connection configuration for ``SandboxClient``."""
    if self.sandbox_connection_config is not None:
      return cast("SandboxConnectionConfig", self.sandbox_connection_config)
    if self.sandbox_gateway_name:
      if _SANDBOX_GATEWAY_CONNECTION_CONFIG is None:
        raise ImportError(_MISSING_SANDBOX_DEPENDENCY_MSG)
      return _SANDBOX_GATEWAY_CONNECTION_CONFIG(
          gateway_name=self.sandbox_gateway_name,
          gateway_namespace=self.namespace,
      )
    return None

  def _execute_in_sandbox(self, code: str) -> CodeExecutionResult:
    """Executes code using Agent Sandbox Client."""
    if SandboxClient is None:
      raise ImportError(_MISSING_SANDBOX_DEPENDENCY_MSG)
    warmpool = self._resolve_sandbox_warmpool()
    connection_config = self._build_sandbox_connection_config()
    sandbox_client: _SandboxClient[Sandbox] | None = None
    sandbox: Sandbox | None = None
    try:
      sandbox_client = SandboxClient(connection_config=connection_config)
      sandbox = sandbox_client.create_sandbox(
          warmpool=warmpool,
          namespace=self.namespace,
          sandbox_ready_timeout=self.timeout_seconds,
      )
      if sandbox.files is None or sandbox.commands is None:
        raise RuntimeError("Sandbox connection is not active.")
      # Execute the code as a python script
      sandbox.files.write("script.py", code, timeout=self.timeout_seconds)
      result = sandbox.commands.run(
          "python3 script.py", timeout=self.timeout_seconds
      )

      return CodeExecutionResult(
          stdout=result.stdout,
          stderr=result.stderr,
          exit_code=result.exit_code,
      )
    except RuntimeError as e:
      logger.error(
          "SandboxClient failed to initialize or execute in sandbox",
          exc_info=True,
      )
      raise RuntimeError(f"Sandbox infrastructure error: {e}") from e
    except TimeoutError as e:
      logger.error("Sandbox timed out", exc_info=True)
      # Returning a result instead of raising allows the Agent to process
      # the error gracefully.
      return CodeExecutionResult(stderr=f"Sandbox timed out: {e}")
    except Exception as e:
      logger.error("Sandbox execution failed: %s", e, exc_info=True)
      raise
    finally:
      if sandbox_client is not None and sandbox is not None:
        try:
          sandbox_client.delete_sandbox(
              sandbox.claim_name, namespace=self.namespace
          )
        except Exception:
          logger.warning(
              "Failed to delete sandbox claim '%s' in namespace '%s'.",
              sandbox.claim_name,
              self.namespace,
              exc_info=True,
          )

  def _execute_as_job(
      self, code: str, invocation_context: InvocationContext
  ) -> CodeExecutionResult:
    """Orchestrates the secure execution of a code snippet on GKE."""
    job_name = f"adk-exec-{uuid.uuid4().hex[:10]}"
    configmap_name = f"code-src-{job_name}"
    configmap_created = False
    owner_attached = False

    try:
      # The execution process:
      # 1. Create a ConfigMap to mount LLM-generated code into the Pod.
      # 2. Create a Job that runs the code from the ConfigMap.
      # 3. Set the Job as the ConfigMap's owner for automatic cleanup.
      self._create_code_configmap(configmap_name, code)
      configmap_created = True
      job_manifest = self._create_job_manifest(
          job_name, configmap_name, invocation_context
      )
      created_job = self._batch_v1.create_namespaced_job(
          body=job_manifest, namespace=self.namespace
      )
      self._add_owner_reference(created_job, configmap_name)
      owner_attached = True

      logger.info(
          f"Submitted Job '{job_name}' to namespace '{self.namespace}'."
      )
      return self._watch_job_completion(job_name)

    except ApiException as e:
      logger.error(
          "A Kubernetes API error occurred during job"
          f" '{job_name}': {e.reason}",
          exc_info=True,
      )
      return CodeExecutionResult(stderr=f"Kubernetes API error: {e.reason}")
    except TimeoutError as e:
      logger.error(e, exc_info=True)
      try:
        logs = self._get_pod_logs(job_name)
      except RuntimeError as log_err:
        logs = f"(unavailable: {log_err})"
      stderr = f"Executor timed out: {e}\n\nPod Logs:\n{logs}"
      return CodeExecutionResult(stderr=stderr)
    except Exception as e:
      logger.error(
          f"An unexpected error occurred during job '{job_name}': {e}",
          exc_info=True,
      )
      return CodeExecutionResult(
          stderr=f"An unexpected executor error occurred: {e}"
      )
    finally:
      if configmap_created and not owner_attached:
        try:
          self._core_v1.delete_namespaced_config_map(
              name=configmap_name, namespace=self.namespace
          )
        except Exception as cleanup_err:
          logger.warning(
              "Failed to delete orphaned ConfigMap '%s': %s",
              configmap_name,
              cleanup_err,
          )

  @override
  def execute_code(
      self,
      invocation_context: InvocationContext,
      code_execution_input: CodeExecutionInput,
  ) -> CodeExecutionResult:
    """Overrides the base method to route execution based on executor_type."""
    code = code_execution_input.code
    if self.executor_type == "sandbox":
      return self._execute_in_sandbox(code)
    else:
      # Fallback to existing GKE Job logic
      return self._execute_as_job(code, invocation_context)

  def _create_job_manifest(
      self,
      job_name: str,
      configmap_name: str,
      invocation_context: InvocationContext,
  ) -> k8s.client.V1Job:
    """Creates the complete V1Job object with security best practices."""
    # Define the container that will run the code.
    container = k8s.client.V1Container(
        name=_CODE_CONTAINER_NAME,
        image=self.image,
        command=["python3", "/app/code.py"],
        volume_mounts=[
            k8s.client.V1VolumeMount(name="code-volume", mount_path="/app")
        ],
        # Enforce a strict security context.
        security_context=k8s.client.V1SecurityContext(
            run_as_non_root=True,
            run_as_user=1001,
            allow_privilege_escalation=False,
            read_only_root_filesystem=True,
            capabilities=k8s.client.V1Capabilities(drop=["ALL"]),
        ),
        # Set resource limits to prevent abuse.
        resources=k8s.client.V1ResourceRequirements(
            requests={"cpu": self.cpu_requested, "memory": self.mem_requested},
            limits={"cpu": self.cpu_limit, "memory": self.mem_limit},
        ),
    )

    # Use tolerations to request a gVisor node.
    pod_spec = k8s.client.V1PodSpec(
        restart_policy="Never",
        # The pod runs model-generated code, so it must not receive a
        # credential for the cluster it is running in.
        automount_service_account_token=False,
        containers=[container],
        volumes=[
            k8s.client.V1Volume(
                name="code-volume",
                config_map=k8s.client.V1ConfigMapVolumeSource(
                    name=configmap_name
                ),
            )
        ],
        runtime_class_name="gvisor",  # Request the gVisor runtime.
        tolerations=[
            k8s.client.V1Toleration(
                key="sandbox.gke.io/runtime",
                operator="Equal",
                value="gvisor",
                effect="NoSchedule",
            )
        ],
    )

    job_spec = k8s.client.V1JobSpec(
        template=k8s.client.V1PodTemplateSpec(spec=pod_spec),
        backoff_limit=0,  # Do not retry the Job on failure.
        # Kubernetes TTL controller will handle Job/Pod cleanup.
        ttl_seconds_after_finished=600,  # Garbage collect after 10 minutes.
    )

    # Assemble and return the final Job object.
    annotations = {
        "adk.agent.google.com/invocation-id": invocation_context.invocation_id
    }
    return k8s.client.V1Job(
        api_version="batch/v1",
        kind="Job",
        metadata=k8s.client.V1ObjectMeta(
            name=job_name, annotations=annotations
        ),
        spec=job_spec,
    )

  def _watch_job_completion(self, job_name: str) -> CodeExecutionResult:
    """Uses the watch API to efficiently wait for job completion."""
    watch = Watch()
    try:
      for event in watch.stream(
          self._batch_v1.list_namespaced_job,
          namespace=self.namespace,
          field_selector=f"metadata.name={job_name}",
          timeout_seconds=self.timeout_seconds,
      ):
        job = event["object"]
        # The Job reports only whether the pod succeeded, so the status the
        # container terminated with is read from the pod itself. It is absent
        # when the pod never reached a terminated state, and only then is the
        # code narrowed to the one the Job's outcome implies.
        if job.status.succeeded:
          watch.stop()
          logger.info(f"Job '{job_name}' succeeded.")
          logs, exit_code = self._get_pod_logs_and_exit_code(job_name)
          return CodeExecutionResult(
              stdout=logs, exit_code=0 if exit_code is None else exit_code
          )
        if job.status.failed:
          watch.stop()
          logger.error(f"Job '{job_name}' failed.")
          logs, exit_code = self._get_pod_logs_and_exit_code(job_name)
          return CodeExecutionResult(
              stderr=f"Job failed. Logs:\n{logs}",
              exit_code=1 if exit_code is None else exit_code,
          )

      # If the loop finishes without returning, the watch timed out.
      raise TimeoutError(
          f"Job '{job_name}' did not complete within {self.timeout_seconds}s."
      )
    finally:
      watch.stop()

  def _get_pod_logs(self, job_name: str) -> str:
    """Retrieves logs from the pod created by the specified job.

    Raises:
        RuntimeError: If the pod cannot be found or logs cannot be fetched.
    """
    logs, _ = self._get_pod_logs_and_exit_code(job_name)
    return logs

  def _get_pod_logs_and_exit_code(
      self, job_name: str
  ) -> tuple[str, int | None]:
    """Retrieves the logs and exit code of the pod created by the given job.

    Both are read from a single pod lookup, since the status a container
    terminated with is only available for as long as the pod its logs come
    from.

    Returns:
        The pod's logs, and the status the code container exited with, or None
        when the pod reports no terminated container to read it from.

    Raises:
        RuntimeError: If the pod cannot be found or logs cannot be fetched.
    """
    try:
      pods = self._core_v1.list_namespaced_pod(
          namespace=self.namespace,
          label_selector=f"job-name={job_name}",
          limit=1,
      )
      if not pods.items:
        raise RuntimeError(
            f"Could not find Pod for Job '{job_name}' to retrieve logs."
        )

      pod = pods.items[0]
      logs = cast(
          str,
          self._core_v1.read_namespaced_pod_log(
              name=pod.metadata.name, namespace=self.namespace
          ),
      )
      return logs, self._get_container_exit_code(pod)
    except ApiException as e:
      raise RuntimeError(
          f"API error retrieving logs for job '{job_name}': {e.reason}"
      ) from e

  def _get_container_exit_code(self, pod: k8s.client.V1Pod) -> int | None:
    """Reads the status the code container of the given pod exited with.

    Returns:
        The exit code, or None when the container is absent from the pod's
        status or has not reached a terminated state.
    """
    for container_status in pod.status.container_statuses or []:
      if container_status.name != _CODE_CONTAINER_NAME:
        continue
      state = container_status.state
      terminated = state.terminated if state else None
      return terminated.exit_code if terminated else None
    return None

  def _create_code_configmap(self, name: str, code: str) -> None:
    """Creates a ConfigMap to hold the Python code."""
    body = k8s.client.V1ConfigMap(
        metadata=k8s.client.V1ObjectMeta(name=name), data={"code.py": code}
    )
    self._core_v1.create_namespaced_config_map(
        namespace=self.namespace, body=body
    )

  def _add_owner_reference(
      self, owner_job: k8s.client.V1Job, configmap_name: str
  ) -> None:
    """Patches the ConfigMap to be owned by the Job for auto-cleanup."""
    owner_reference = k8s.client.V1OwnerReference(
        api_version=owner_job.api_version,
        kind=owner_job.kind,
        name=owner_job.metadata.name,
        uid=owner_job.metadata.uid,
        controller=True,
    )
    patch_body = {"metadata": {"ownerReferences": [owner_reference]}}

    try:
      self._core_v1.patch_namespaced_config_map(
          name=configmap_name,
          namespace=self.namespace,
          body=patch_body,
      )
      logger.info(
          f"Set Job '{owner_job.metadata.name}' as owner of ConfigMap"
          f" '{configmap_name}'."
      )
    except ApiException as e:
      logger.warning(
          f"Failed to set ownerReference on ConfigMap '{configmap_name}'. "
          f"Manual cleanup is required. Reason: {e.reason}"
      )
