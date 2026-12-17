# FsspecArtifactService

`FsspecArtifactService` is a `BaseArtifactService` that stores artifacts on any
[fsspec](https://filesystem-spec.readthedocs.io/) filesystem, chosen by the URL
you construct it with. One class covers Google Cloud Storage with `gs://` and
Amazon S3 with `s3://`, so an agent moves between them by changing a string.

## Introduction

`GcsArtifactService` reaches Cloud Storage through the Cloud Storage client
library, and ADK has no built-in artifact service for Amazon S3. An application
that keeps its data in S3, or that runs on both clouds, would otherwise need its
own `BaseArtifactService` subclass.

`FsspecArtifactService` hands storage to fsspec, the filesystem interface that
`gcsfs` and `s3fs` implement, and keeps the artifact behavior the same on both
stores: numbered versions, the `user:` filename prefix, MIME types, and
`custom_metadata`.

On Cloud Storage it writes the same object layout and metadata as
`GcsArtifactService`, so the two services read each other's artifacts, and it
works with standard, hierarchical namespace, and Rapid buckets. On S3 it stores
the same content type and metadata, and it can presign download URLs. The same
integration also reaches Azure Blob Storage through `adlfs` and `abfs://` URLs.

The service is experimental. It sits behind
`FeatureName.FSSPEC_ARTIFACT_SERVICE`, which is off by default, so constructing
it raises `RuntimeError` until you set `ADK_ENABLE_FSSPEC_ARTIFACT_SERVICE=1`.

## Get started

Install the extra together with the backend library for your store. The extra
brings in `fsspec` only, because each store has its own library: `gcsfs` for
`gs://` and `s3fs` for `s3://`. Then turn the feature flag on:

```shell
pip install "google-adk[fsspec]" "gcsfs>=2026.12.0"  # or s3fs for Amazon S3
export ADK_ENABLE_FSSPEC_ARTIFACT_SERVICE=1
```

Construct the service with the URL of a bucket, or of a prefix inside one, and
hand it to the `Runner`. A tool saves through its `Context` the same way it does
with every other artifact service:

```python
from google.adk import Context
from google.adk.agents import LlmAgent
from google.adk.integrations.fsspec import FsspecArtifactService
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types


async def save_report(topic: str, ctx: Context) -> dict[str, str | int]:
  """Writes a short report on a topic and stores it as an artifact.

  Args:
    topic: What the report should be about.
  """
  version = await ctx.save_artifact(
      "report.md",
      types.Part.from_bytes(
          data=f"# {topic}".encode(), mime_type="text/markdown"
      ),
  )
  return {"filename": "report.md", "version": version}


agent = LlmAgent(
    name="report_agent",
    instruction="Use save_report to write the report the user asks for.",
    tools=[save_report],
)

# Google Cloud Storage.
artifact_service = FsspecArtifactService("gs://my-bucket/artifacts")

# Amazon S3 is the same class with a different URL.
# artifact_service = FsspecArtifactService("s3://my-bucket/artifacts")

runner = Runner(
    app_name="report_app",
    agent=agent,
    session_service=InMemorySessionService(),
    artifact_service=artifact_service,
)
```

With no other arguments, the backend library finds credentials the way it
normally does. `gcsfs` tries your Google Cloud default credentials and then the
metadata server, and `s3fs` uses the AWS chain of environment variables, shared
configuration files, and instance roles.

## How it works

Each version of an artifact is one object. The payload is the object body, and
the path under `base_url` encodes the scope, the filename, and the version:

```
{base_url}/{app_name}/{user_id}/{session_id}/{filename}/{version}
{base_url}/{app_name}/{user_id}/user/{filename}/{version}
```

The second form holds filenames that start with `user:`, which every session of
that user shares. A save creates the next version number with a create-only
write, so two saves that race get different versions instead of one overwriting
the other.

The MIME type of the part becomes the content type of the object, and
`custom_metadata` becomes object metadata. `load_artifact` rebuilds the original
`types.Part` from them, and `get_artifact_version` reads them without
downloading the payload.

### Cloud Storage and S3 compared

The interface is the same on both stores. The differences come from what each
store accepts:

| Behavior | `gs://` | `s3://` |
| :--- | :--- | :--- |
| Backend library | `gcsfs` 2026.12.0 or newer | `s3fs` |
| `custom_metadata` | Stored and returned as given. | Keys must be HTTP header names, and values printable ASCII with no space at either end. Keys come back lowercased, with `_` as `-`. |
| `get_signed_url` | Passes `method` and `signing_version` to Cloud Storage. | A presigned `GetObject` URL, so `GET` only and no `signing_version`. |
| `get_authenticated_url` | Supported. | Raises `NotImplementedError`. |

S3 carries metadata as HTTP headers, which is why the keys are restricted and
returned in lowercase. A save whose keys S3 would merge into one, or whose
values it cannot store, raises `InputValidationError` instead of losing data.

## Configuration options

The constructor takes the URL, and either options for the backend library or a
filesystem you built yourself.

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `base_url` | `str` | required | Root URL for artifacts. The scheme selects the store, and the path is the bucket and an optional prefix. |
| `**storage_options` | `Any` | none | Keyword arguments passed to the backend library when the service builds the filesystem. |
| `fs` | `fsspec.AbstractFileSystem \| None` | `None` | An existing filesystem to use in place of one built from `base_url`. |

A prefix in `base_url`, such as `gs://my-bucket/staging`, lets several apps or
environments share one bucket. `GcsArtifactService` takes a bucket name only, so
it always writes at the bucket root.

`storage_options` is where credentials, projects, regions, and endpoints go. The
names are those of the backend library, not of ADK:

```python
# Cloud Storage: a project and a service account key file.
gcs_artifacts = FsspecArtifactService(
    "gs://my-bucket/artifacts",
    project="my-project",
    token="/path/to/service-account.json",
)

# Amazon S3: botocore client options, such as the region, go in client_kwargs.
# key, secret, and endpoint_url are keyword arguments of their own.
s3_artifacts = FsspecArtifactService(
    "s3://my-bucket/artifacts",
    client_kwargs={"region_name": "us-east-1"},
)
```

Pass `fs` when your application already holds a configured filesystem. It must
be synchronous, because the service runs each call on a worker thread to keep
the event loop free, and it cannot be combined with `storage_options`, which
would be ignored. Either mistake raises `ValueError`.

## Advanced applications

Beyond saving and loading, the service can hand out download links and take
over a bucket from `GcsArtifactService`.

### Share a download link

A web frontend often needs to show an artifact without proxying its bytes
through your server. `get_signed_url` returns a time-limited URL that anyone
holding it can open, on both Cloud Storage and S3:

```python
import datetime

signed_url = await artifact_service.get_signed_url(
    app_name="report_app",
    user_id="u1",
    session_id="s1",
    filename="report.md",
    expiration=datetime.timedelta(minutes=30),
)
```

`expiration` defaults to one hour, and the call returns `None` when the artifact
does not exist. On Cloud Storage, `get_signed_url` and `get_authenticated_url`
take the same options as on `GcsArtifactService`, which the
[BaseArtifactService guide](../../../artifacts/artifact_service/index.md#direct-url-access-with-gcsartifactservice)
describes.

### Move from GcsArtifactService

Point `FsspecArtifactService("gs://my-bucket")` at the bucket
`GcsArtifactService` used. It loads the existing artifacts and continues their
version numbers, and `GcsArtifactService` reads what it writes, so you can
switch back.

## Limitations

*   **The backend library is yours to install.** The `fsspec` extra does not
    bring in `gcsfs` or `s3fs`. Saving to Cloud Storage with a `gcsfs` older
    than 2026.12.0 raises `ImportError`, because older releases drop the content
    type and metadata on Rapid buckets.
*   **`--artifact_service_uri` does not select it.** `gs://` builds
    `GcsArtifactService`, and `s3` is not a built-in scheme. Register a factory
    for the scheme, as the
    [ServiceRegistry guide](../../../cli/service_registry/index.md) shows.
*   **S3-compatible stores may not version safely.** Create-only writes depend
    on S3 conditional writes. An endpoint that ignores them lets two concurrent
    saves of one filename overwrite the same version.
*   **Filesystems without object metadata store bytes only.** On `file://`,
    `memory://`, and others like them, `text` parts, `file_data` references,
    and `custom_metadata` raise `InputValidationError`, and signed URLs raise
    `NotImplementedError`.

## Related guides

*   [BaseArtifactService](../../../artifacts/artifact_service/index.md) covers
    versioning, the `user:` prefix, and the other artifact services.
*   [Feature flags](../../../features/feature_registry/index.md) covers
    `ADK_ENABLE_<NAME>` and how to set a flag from Python.
