# GeminiDecisionsClassifier

`GeminiDecisionsClassifier` is a `BaseClassifier` that answers typed questions with the Gemini Decisions API. It sends the input and the questions to the API in one request, and returns a calibrated probability distribution for each answer.

## Introduction

Agents make many small decisions with a fixed set of possible answers: which team should handle a ticket, whether a tool call deletes data, or how urgent a request is. An LLM can make these decisions, but it has to generate text to do so. The Decisions API evaluates every question in one forward pass of `gemini-decision-2` and returns probabilities without generating any output tokens, so a decision takes less time and costs less than a model turn.

`google.adk.labs.classifiers` defines the questions that a classifier answers:

- **`Choice`** picks one of N labels.
- **`Binary`** gives the probability that a statement is true. The Decisions API calls this question type `noul`.
- **`Score`** places the input on an ordered scale of levels, starting at 0.

`GeminiDecisionsClassifier` implements `BaseClassifier` for the Decisions API, so it works anywhere that takes a classifier, such as a [`ClassifierNode`](../classifier_node/index.md) in a workflow or a `before_tool_callback` that gates tool calls. You can develop with one classifier and switch to another without changing that code.

The classifier calls the API over `httpx`, which ADK already depends on, so it needs no extra package. It calls the Gemini Developer API with an API key by default, and Vertex AI with Application Default Credentials when you turn Vertex AI on.

`BaseClassifier` is part of `google.adk.labs.classifiers`, an experimental package. Its interface may change between releases, and ADK logs a warning that the `CLASSIFIER` feature is enabled when you use it.

## Get started

Set your Gemini API key in the environment:

```bash
export GOOGLE_API_KEY="your-api-key"
```

This example asks one `Choice` question about a support ticket:

```python
from google.adk.labs.classifiers import Choice
from google.adk.labs.classifiers import GeminiDecisionsClassifier

classifier = GeminiDecisionsClassifier()

response = await classifier.classify(
    input="I was charged twice for my subscription this month.",
    questions={
        "team": Choice(
            instructions="Which team should handle this support ticket?",
            criteria={
                "billing": "Invoices, refunds, or subscription charges",
                "technical": "Bugs, errors, outages, or API problems",
            },
        ),
    },
)

answer = response.answers["team"]
answer.choice          # "billing"
answer.probabilities   # for example, {"billing": 0.98, "technical": 0.02}
answer.confidence      # the probability of the chosen label, here 0.98
```

The keys of `questions` are names that you choose, and `response.answers` uses the same names. The keys of `criteria` are the labels the model can choose from. Every question needs `instructions`, because the model never sees the question names.

To route a workflow on the answer, pass the classifier to a [`ClassifierNode`](../classifier_node/index.md) and connect its route labels to downstream nodes in a `Workflow`:

```python
from google.adk import Agent, Workflow
from google.adk.labs.classifiers import Choice, ClassifierNode, GeminiDecisionsClassifier

classifier = GeminiDecisionsClassifier()

triage = ClassifierNode(
    name="triage",
    classifier=classifier,
    question=Choice(
        instructions="Which team should handle this support ticket?",
        criteria={
            "billing": "Invoices, refunds, or subscription charges",
            "technical": "Bugs, errors, outages, or API problems",
        },
    ),
)

billing_agent = Agent(name="billing_agent", instruction="You are a billing specialist.")
technical_agent = Agent(name="technical_agent", instruction="You are a support engineer.")

root_agent = Workflow(
    name="root_agent",
    edges=[
        ("START", triage),
        (triage, {"billing": billing_agent, "technical": technical_agent}),
    ],
)
```

The keys of `criteria` are the route labels that `Workflow` matches in its edge dictionary, and `ClassifierNode` passes the original ticket through unchanged to the selected agent. See the [`ClassifierNode` guide](../classifier_node/index.md) for `Binary` thresholds, `DEFAULT_ROUTE` fallbacks, and multi-question routing.

### On Vertex AI

On Vertex AI the classifier authenticates with Application Default Credentials instead of an API key, calls the `global` location of your project, and uses `gemini-decision-2` by default:

```python
classifier = GeminiDecisionsClassifier(
    vertexai=True,
    project="my-project",
)
```

Without `vertexai`, `GOOGLE_GENAI_USE_ENTERPRISE=true` in the environment turns Vertex AI on only when no API key is configured, and `GOOGLE_CLOUD_PROJECT` supplies the project. Vertex AI serves the Decisions API from the `global`, `us`, and `eu` locations (`v1` and `v1beta1`). When authenticating with user credentials instead of a service account, set an ADC quota project (`gcloud auth application-default set-quota-project PROJECT_ID`) so requests include `x-goog-user-project`.

## How it works

Each call to `classify` does four things in order:

1. **Converts the questions.** Each question becomes a Decisions question with its `instructions` and `criteria`. A `Choice` is sent as `choice` with its labels, a `Score` as `score` with one description per level, and a `Binary` as `noul`, with its `criteria` as the description of what counts as true. Instructions and criteria that are dictionaries or lists are sent as JSON text.
2. **Converts the input.** Text is sent as is, and a dictionary or list is sent as JSON text. A `types.Content` is sent as a list of content blocks: text parts as text, and inline data or file parts as image, audio, video, or document blocks with their MIME type. Thought parts are skipped.
3. **Sends one request.** All questions go to the Decisions endpoint in one request: `POST /v1beta/decisions` with the API key in the `x-goog-api-key` header on the Gemini Developer API, or `POST /v1beta1/projects/{project}/locations/{location}/decisions` with an OAuth access token on Vertex AI.
4. **Checks the answers.** The classifier checks that every answer has the type its question asked for and that a chosen label is one of the question's labels, then builds one answer per question.

The answers are built as follows:

| Question | Answer | Content |
| :--- | :--- | :--- |
| `Choice` | `ChoiceAnswer` | `choice` is the most likely label, and `probabilities` holds the probability of every label. |
| `Binary` | `BinaryAnswer` | `probability` is the probability that the statement is true, between 0 and 1 (0.01 to 0.99 on `gemini-decision-1`). |
| `Score` | `ScoreAnswer` | `score` is the probability-weighted expected level, and `probabilities` holds the probability of every level. |

Every answer carries the API's `confidence` score in `[0, 1]`: the chosen label's probability for `Choice`, `max(p, 1 - p)` for `Binary`, and how tightly probabilities cluster around `score` for `Score` on `gemini-decision-2` (or the most likely level's probability on `gemini-decision-1`). Use it to decide whether to act on the answer or escalate.

### Blocked input

When the input safety filters block a request, the Gemini Developer API responds with HTTP 400 and an error code such as `safety`, `prohibited_content`, or `jailbreak`. A response with a `prompt_feedback` block reason instead of answers means the same thing, and is how Vertex AI reports a blocked input. The classifier turns that into a `RefusalAnswer` for every question, so your code handles a blocked input the same way it handles a question any classifier declines to answer. Check for it before reading an answer's fields:

```python
from google.adk.labs.classifiers import RefusalAnswer

answer = response.answers["team"]
if isinstance(answer, RefusalAnswer):
    route_to_human()
```

### Errors

`classify` raises an error instead of returning an answer it cannot trust:

- **`ValueError`** before any request is sent, if `questions` is empty, no API key is set on the Gemini Developer API, no valid project is found on Vertex AI, Application Default Credentials would go to a host other than `https://*.googleapis.com`, an option of the other API is set, a question has no `instructions`, a `types.Content` input has a part that is not text, inline data, or a file, or a media part has no MIME type.
- **`google.auth` errors** on Vertex AI, if Application Default Credentials are not set up or cannot be refreshed.
- **`RuntimeError`** if the API responds with an error status other than a blocked input, or with a redirect, which the classifier does not follow so that it never forwards the API key elsewhere. The message includes the status code and the start of the response body, which names the limit a request exceeded, such as too many questions or an invalid question name.
- **`ValueError`** if the response is not what the questions asked for: a missing answer, an answer of the wrong type, a label that is not in the question, probabilities for other options than the question's, or a probability or score out of range. Values within rounding error of the range are clamped to it.

Apart from requiring at least one question, the classifier does not check the API's request limits itself, because the API reports them in its error and they can change. The limits at the time of writing are 1 to 1,000 questions per request, 2 to 255 options per `Choice` or levels per `Score`, and question names of 1 to 64 letters, digits, `_`, or `-`.

## Configuration options

| Option | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `model` | `str` | `"gemini-decision-2"` | The Decisions model. Defaults to `"gemini-decision-2"` on both the Gemini Developer API and Vertex AI. |
| `vertexai` | `bool` or `None` | `None` | Whether to call Vertex AI instead of the Gemini Developer API. See below for the default. |
| `api_key` | `str` or `None` | `None` | The API key. Defaults to `GOOGLE_API_KEY`, then `GEMINI_API_KEY`. Gemini Developer API only. |
| `project` | `str` or `None` | `None` | The Google Cloud project. See below for the default. Vertex AI only. |
| `location` | `str` or `None` | `None` | The Vertex AI location. Defaults to `"global"`. Vertex AI only. |
| `credentials` | `google.auth.credentials.Credentials` or `None` | `None` | The credentials. Defaults to Application Default Credentials. Vertex AI only. |
| `api_version` | `str` or `None` | `None` | The API version. Defaults to `"v1beta"` on the Gemini Developer API and `"v1beta1"` on Vertex AI. |
| `base_url` | `str` or `None` | `None` | The API base URL. See below for the default. |
| `timeout` | `float` or `None` | `None` | Seconds to wait for each request. See below for the default. |
| `http_client` | `httpx.AsyncClient` or `None` | `None` | A client to send requests with. |

### vertexai

When `vertexai` is not set, the classifier uses Vertex AI only if no API key is configured, through `api_key`, `GOOGLE_API_KEY`, or `GEMINI_API_KEY`, and the `GOOGLE_GENAI_USE_ENTERPRISE` environment variable, or the deprecated `GOOGLE_GENAI_USE_VERTEXAI`, is true. A setup with an API key keeps calling the Gemini Developer API, even in an environment set up for Vertex AI models. `api_key` together with `vertexai=True`, or `project`, `location` or `credentials` without Vertex AI, raises a `ValueError`.

### project, location, and credentials

On Vertex AI the classifier picks the project in this order:

1. `project`, if set.
2. The `GOOGLE_CLOUD_PROJECT` environment variable.
3. The project of the Application Default Credentials.
4. The project of the Google Cloud environment the classifier runs in, from the metadata server.

`location` defaults to `"global"`. Vertex AI serves the Decisions API from `"global"`, `"us"`, and `"eu"` (not single-region locations). The classifier does not read `GOOGLE_CLOUD_LOCATION`, because it usually names a single region that other Vertex AI calls use and that does not serve the Decisions API. The multi-region locations `"us"` and `"eu"` go to `aiplatform.{location}.rep.googleapis.com`, and other locations to `{location}-aiplatform.googleapis.com`.

Without `credentials`, the classifier loads Application Default Credentials with the `cloud-platform` scope on the first request in each event loop, and refreshes them off the event loop when they expire. It only sends them to `https://*.googleapis.com` hosts: with a `base_url` or `http_client` base URL that points elsewhere, such as a proxy, pass `credentials` explicitly. A quota project on the credentials goes in the `x-goog-user-project` header. `credentials` is excluded from `model_dump`.

`project`, `location` and `api_version` become part of the request URL, so the classifier rejects values with characters that real ones do not use: `location` and `api_version` take letters, digits, `-` and `_`, and `project` also takes `.` and `:` for domain-scoped project IDs.

### api_key

When `api_key` is not set, the classifier reads `GOOGLE_API_KEY`, then `GEMINI_API_KEY`, on every call. A missing key raises a `ValueError` when you call `classify`, not when you construct the classifier, so you can build an agent before the key is available.

`api_key` is excluded from `model_dump` and from the classifier's `repr`, so it does not end up in logs or serialized configuration.

### base_url

The classifier picks the base URL in this order:

1. `base_url`, if set.
2. The base URL of `http_client`, if it has one.
3. `https://generativelanguage.googleapis.com` on the Gemini Developer API, or the Vertex AI host of `location`.

### timeout

When `timeout` is not set, a request uses the timeout of `http_client`, or 30 seconds when there is no `http_client`. A classifier usually runs in the path of a turn, so a shorter timeout than a model call's keeps a slow request from stalling the whole turn.

### http_client

By default the classifier reuses one `httpx.AsyncClient` per event loop, so calls in the same loop share connections, and a new loop, such as one from a second `asyncio.run`, gets its own client. When a client certificate is configured through `GOOGLE_API_USE_CLIENT_CERTIFICATE`, that client presents it and sends requests to the `.mtls.googleapis.com` host, the same way ADK's other Google API clients do. The certificate is reloaded every few minutes so that a rotated certificate takes effect, and the client is rebuilt when it changes.

Pass your own client to send requests through a proxy or with custom transport settings:

```python
import httpx

client = httpx.AsyncClient(timeout=10.0)
classifier = GeminiDecisionsClassifier(http_client=client)
```

The classifier does not close a client that you pass in, so close it yourself when you are done with it. A client you pass in is used as is, so configure mTLS on it yourself if you need it. `http_client` is excluded from `model_dump`.

## Advanced applications

### Asking several questions at once

One call can ask questions of different types about the same input:

```python
from google.adk.labs.classifiers import Binary, Choice, Score

response = await classifier.classify(
    input=ticket_text,
    questions={
        "team": Choice(
            instructions="Which team should handle this ticket?",
            criteria={"billing": "Charges and refunds", "technical": "Bugs and outages"},
        ),
        "urgency": Score(
            instructions="How urgent is this ticket?",
            criteria=["Can wait", "Needs an answer today", "Production is down"],
        ),
        "angry": Binary(instructions="Is the customer angry?"),
    },
)
```

All three questions go to the API in one request. The input is counted once no matter how many questions you ask, and each question adds only its own instructions and criteria, so one request with several questions costs less than several requests with one question each.

### Classifying images, audio, video, and documents

Pass a `types.Content` to ask questions about media. This example checks a product photo for damage:

```python
from google.genai import types

with open("earcup.jpg", "rb") as f:
    image = f.read()

response = await classifier.classify(
    input=types.Content(
        role="user",
        parts=[
            types.Part.from_text(text="Customer photo for return request #8821."),
            types.Part.from_bytes(data=image, mime_type="image/jpeg"),
        ],
    ),
    questions={
        "damaged": Binary(
            instructions="Does the photo show physical damage to the device? Ignore the packaging.",
        ),
    },
)
```

Inline data goes as base64. A `types.Part.from_uri` part goes as a URI, which can be a Files API URI, a public YouTube URL (for video), a public or signed HTTPS URL, or a `gs://` Cloud Storage URI on Vertex AI (buckets must match the multi-region on the `us` and `eu` endpoints). Set the MIME type to the real format of the data, because the API rejects a generic type or data that does not match its block type.

### Gating tool calls

A `before_tool_callback` can ask a `Binary` question about each tool call and block the call, or ask the user to confirm it, when the probability is high. Pass the tool name and arguments as a dictionary:

```python
response = await classifier.classify(
    input={"tool": tool.name, "args": args},
    questions={
        "risky": Binary(
            instructions="Would this tool call delete or change data?",
        ),
    },
)
answer = response.answers["risky"]
if not isinstance(answer, BinaryAnswer) or answer.probability >= 0.5:
  ...
```

A blocked input gives a `RefusalAnswer`, which has no `probability`, so this check blocks the call on a refusal too.

The [classifier tool gate sample](../../../../../contributing/samples/hitl/classifier_tool_gate/README.md) builds a full callback on this pattern using `GeminiDecisionsClassifier`.

### Including earlier turns

The model sees only the `input` of each call. To classify a message in the context of a conversation, put the earlier turns into the input yourself, for example as a list of `{"role": ..., "text": ...}` dictionaries. The API does not accept conversation history, thought, or tool-call blocks.

## Limitations

- **Preview on Vertex AI.** Vertex AI serves the Decisions API in Preview from the `global`, `us`, and `eu` locations; single-region locations are not supported.
- **Instructions required.** Every question needs `instructions`. Other classifiers treat them as optional.
- **Text instructions only.** Media can appear in the input, not in a question's instructions or criteria.
- **No `gs://` URIs on the Gemini Developer API.** Pass media as a Files API URI, a public YouTube URL (for video), an HTTPS URL, or inline data. On Vertex AI, `gs://` URIs are supported.
- **Thresholds need evaluation.** The probabilities are calibrated, but the right threshold depends on your questions and on what a wrong answer costs. Choose thresholds with an evaluation set.
- **Experimental.** The `google.adk.labs.classifiers` interface may change between releases.

## Related samples

- [classifier_node](../../../../../contributing/samples/workflows/classifier_node/agent.py) - Routes support tickets through two chained `ClassifierNode`s using `GeminiDecisionsClassifier`.
- [classifier_tool_gate](../../../../../contributing/samples/hitl/classifier_tool_gate/agent.py) - Blocks a tool call, or asks the user to confirm it, when `GeminiDecisionsClassifier` judges it risky.
