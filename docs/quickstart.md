---
title: Quickstart
description: Install any-llm and make your first API call in 5 minutes
---

## Requirements

- Python 3.11 or newer
- API keys for your chosen LLM provider

## Installation

```bash
pip install any-llm-sdk[all]  # Install with all provider support
```

### Installing Specific Providers

If you want to install a specific provider from our [supported providers](providers.md):

```bash
pip install any-llm-sdk[mistral]  # For Mistral provider
pip install any-llm-sdk[ollama]   # For Ollama provider
# install multiple providers
pip install any-llm-sdk[mistral,ollama]
```

### Library Integration

If you're building a library, install just the base package (`pip install any-llm-sdk`) and let your users install provider dependencies.

> **API Keys:** Set your provider's API key as an environment variable (e.g., `export MISTRAL_API_KEY="your-key"`) or pass it directly using the `api_key` parameter.

## APIs

### Using the AnyLLM Class

For applications making multiple requests with the same provider, use the `AnyLLM` class to avoid repeated provider instantiation:

```python
import os

from any_llm import AnyLLM

# Make sure you have the appropriate API key set
api_key = os.environ.get('MISTRAL_API_KEY')
if not api_key:
    raise ValueError("Please set MISTRAL_API_KEY environment variable")

llm = AnyLLM.create("mistral")

response = llm.completion(
    model="mistral-small-latest",
    messages=[{"role": "user", "content": "Hello!"}]
)
print(response.choices[0].message.content)

metadata = llm.get_provider_metadata()
print(f"Supports streaming: {metadata.streaming}")
print(f"Supports tools: {metadata.completion}")
```

### API Call

```python
import os

from any_llm import completion

# Make sure you have the appropriate API key set
api_key = os.environ.get('MISTRAL_API_KEY')
if not api_key:
    raise ValueError("Please set MISTRAL_API_KEY environment variable")

# Recommended: separate provider and model parameters
response = completion(
    model="mistral-small-latest",
    provider="mistral",
    messages=[{"role": "user", "content": "Hello!"}]
)
print(response.choices[0].message.content)
```

### When to Choose Which Approach

**Use Direct API Functions (`completion`, `acompletion`) when:**

- Making simple, one-off requests
- Prototyping or writing quick scripts
- You want the simplest possible interface

**Use Provider Class (`AnyLLM.create`) when:**

- Building applications that make multiple requests with the same provider
- You want to avoid repeated provider instantiation overhead

**Finding model names:** Check the [providers page](providers.md) for provider IDs, or use the [`list_models`](api/list-models.md) API to see available models for your provider.

### Bedrock Qwen3 Coder 30B

For `qwen.qwen3-coder-30b-a3b-v1:0`, use `stop` in Completions or `stop_sequences` in Messages.
Bedrock rejects `inferenceConfig.stopSequences` for this model. Any-llm cuts the text locally
at the first match, including across streaming chunks. Usage includes tokens generated after the match.

For this [model](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-qwen-qwen3-coder-30b-a3b-instruct.html),
any-llm sends JSON schemas from `response_format` or Messages `output_format` through
[Converse `outputConfig.textFormat`](https://docs.aws.amazon.com/bedrock/latest/userguide/structured-output.html).
If a stop matches inside the JSON, the result can be incomplete. Validate the complete text
before using it, especially when assembling a stream.

## Custom OpenAI-compatible Endpoints

If your gateway or server speaks the OpenAI API but is not one of the [supported providers](providers.md), point any-llm at it directly with `AnyLLM.create_openai_compatible`. The provider reports the name you give it rather than reporting itself as `openai`, and is used exactly like any other provider instance:

```python
from any_llm import AnyLLM

llm = AnyLLM.create_openai_compatible(
    name="mygateway",
    api_base="https://mygateway.example/v1",
    api_key="your-key",  # optional for keyless local servers
)

response = llm.completion(
    model="some-model",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(response.choices[0].message.content)
```

Capability flags follow the OpenAI-compatible defaults. A capability the endpoint does not implement fails either locally with `NotImplementedError` (for flag-gated capabilities such as batch) or with the endpoint's own error for calls that any-llm forwards. Use this whenever you need an OpenAI-compatible endpoint that any-llm does not ship a dedicated provider for.

A call carrying no `api_key` falls back to the `OPENAI_COMPATIBLE_API_KEY` environment variable, so a keyless local server still works where an operator has set one. A gateway that serves endpoints it did not choose, such as one hosting its tenants' servers, passes `allow_env_api_key=False`: the deployment's key is then never sent to an endpoint someone else named, and the call goes out with the `no-key-required` placeholder instead.

## Streaming

For the [providers that support streaming](providers.md), you can enable it by passing `stream=True`:

```python
output = ""
for chunk in completion(
    model="mistral-small-latest",
    provider="mistral",
    messages=[{"role": "user", "content": "Hello!"}],
    stream=True
):
    chunk_content = chunk.choices[0].delta.content or ""
    print(chunk_content)
    output += chunk_content
```

Ollama, Gemini (including native Gemini models on Vertex AI) and Cohere raise `ProviderError` if a stream closes before the provider's terminal signal (Ollama's `done`, a Gemini finish reason or prompt block, or Cohere's `message-end`). OpenAI-compatible providers, Azure, Bedrock, Cerebras, Groq, HuggingFace, Liner, Mistral, otari, Sarvam, Together and watsonx raise it when a choice has started but the stream closes before that choice's `finish_reason`; for those providers, a stream that sent no choices at all ends normally. In each case, chunks received before the error are still yielded. Anthropic raises it if the stream closes before `message_stop`, for both completion streams and its native `messages(stream=True)` iterator. Catch `ProviderError` around iteration, not just when opening the stream, and don't replay a partial turn as a completed message.

### Rebuilding the message from a stream

To replay a streamed turn, for example to send tool results back, feed the chunks to `ChatCompletionAccumulator`. It assembles the same message a non-streaming call returns: text, reasoning, tool calls, and the `extra_content` that providers use to carry state across turns (Gemini's `thought_signature`, Anthropic's thinking `signature`, DeepSeek's `reasoning_content`).

```python
from any_llm import completion
from any_llm.utils.streaming import ChatCompletionAccumulator

messages = [{"role": "user", "content": "Hello!"}]
accumulator = ChatCompletionAccumulator()
for chunk in completion(
    model="mistral-small-latest",
    provider="mistral",
    messages=messages,
    stream=True
):
    accumulator.add(chunk)

messages.append(accumulator.completion.choices[0].message)
```

`accumulate_chunks` and `aaccumulate_chunks` do the same for a whole stream in one call. Tool-call fragments are grouped by `index` and their `arguments` are joined; a repeated `extra_content` list is joined, and any other repeated key keeps its latest value. Reading `completion` before every choice has a `finish_reason` raises `ValueError`, since a partial turn is not safe to replay. Audio output is not aggregated.

## Multiple Choices

`n` asks for more than one choice in a single completion. `n=1` is OpenAI's default, so any-llm drops it before the request reaches any provider, and clients that always send it (Haystack's `OpenAIChatGenerator`, for example) work everywhere. Any other value is forwarded only to providers that can return several choices: the providers built on the OpenAI-compatible base (including registry gateways and `AnyLLM.create_openai_compatible` endpoints), `cerebras`, `huggingface`, `mistral` and `together`. `vertexai` forwards `n` for its partner models only and refuses values above 1 for Gemini models. `deepseek` drops `n`, like the other fields its API does not define. The rest raise `UnsupportedParameterError` naming `n` instead of silently returning one choice.

## Reasoning

For [providers that support reasoning](providers.md), you can request thinking traces alongside the response using `reasoning_effort`:

```python
from any_llm import completion

response = completion(
    model="claude-sonnet-4-6",
    provider="anthropic",
    messages=[{"role": "user", "content": "How many r's are in strawberry?"}],
    reasoning_effort="high",
)

# Access the model's thinking trace
if response.choices[0].message.reasoning:
    print(response.choices[0].message.reasoning.content)

# The final answer
print(response.choices[0].message.content)
```

Reasoning also works with streaming — each chunk may include `chunk.choices[0].delta.reasoning`.

## Responses

For the [providers that support it](providers.md), `responses` and `aresponses` expose the OpenAI-style Responses API:

```python
from any_llm import AnyLLM

llm = AnyLLM.create("openai")
response = llm.responses(
    model="gpt-5-nano",
    input_data="Explain why the sky is blue.",
)
print(response.output_text)
```

Coverage varies by provider. Check the Responses column in [providers](providers.md), and the notes below for parameters a provider rejects.

When any-llm parses a structured response locally, such as with a dataclass `response_format`,
it parses final-answer messages and messages without a phase into the requested type. Commentary
text stays available in `response.output`.

### Gemini

Gemini maps text-only `responses()` calls to Google's [Interactions API](https://ai.google.dev/gemini-api/docs/interactions). The existing `completion()` method continues to use `generateContent`.

```python
from any_llm import AnyLLM

llm = AnyLLM.create("gemini")
response = llm.responses(
    model="gemini-3.8-flash",
    input_data="Explain why the sky is blue.",
)
print(response.output_text)
```

Pass `stream=True` to `responses()` for a synchronous iterator of Responses events, or await `aresponses()` and consume the returned async iterator.

Gemini text Interactions accept string input, instructions, maximum output tokens, per-request timeouts, and streaming. Omitting `store` uses Google's default storage behavior. Passing `store=True` or `store=False` raises `UnsupportedParameterError`. Other unsupported Responses parameters include media, tools, reasoning controls, structured output, chaining, metadata, and background execution.

## Embeddings

`embedding` and `aembedding` allow you to create vector embeddings from text using the same unified interface across providers.

Not all providers support embeddings - check the [providers documentation](providers.md) to see which ones do.

```python
from any_llm import embedding

result = embedding(
    model="text-embedding-3-small",
    provider="openai",
    inputs="Hello, world!" # can be either string or list of strings
)

# Access the embedding vector
embedding_vector = result.data[0].embedding
print(f"Embedding vector length: {len(embedding_vector)}")
print(f"Tokens used: {result.usage.total_tokens}")
```

### Images, audio and video

Each element of `inputs` is either a string or a list of content parts (the same `text`, `image_url`, `input_audio` and `file` parts used in chat messages). Every element produces one vector, and `data[i].index` matches `inputs[i]`; the parts inside one element are fused into a single vector.

```python
from any_llm import embedding

result = embedding(
    model="gemini-embedding-2",
    provider="gemini",
    inputs=[
        "a car running a red light at night",
        [{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}],
        [{"type": "file", "file": {"file_data": "data:video/mp4;base64,..."}}],
        [
            {"type": "text", "text": "front camera, rain"},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}},
        ],
    ],
)
print(len(result.data))  # 4: one vector per element of inputs
```

A provider advertises what it accepts through `embedding_image`, `embedding_audio` and `embedding_video` in its provider metadata (`SUPPORTS_EMBEDDING_IMAGE`, `SUPPORTS_EMBEDDING_AUDIO` and `SUPPORTS_EMBEDDING_VIDEO` on the class). Passing a modality the provider does not support raises `UnsupportedParameterError` before any request is sent. Today only the `gemini` provider supports non-text embedding inputs; whether a given model accepts a modality (for example `gemini-embedding-001` is text only) is checked by the provider's API.

## Moderation

`moderation` and `amoderation` run a content-safety classifier against input
(or output) text and return a normalized, OpenAI-compatible result.

Not all providers support moderation; calling an unsupported provider raises
`NotImplementedError`. Today, **OpenAI** and **Mistral** implement the API.

```python
from any_llm import moderation

result = moderation(
    model="omni-moderation-latest",
    provider="openai",
    input="I want to hurt someone",
)

print(result.results[0].flagged)       # True
print(result.results[0].categories)    # {"violence": True, ...}
```

Pass `include_raw=True` to populate `ModerationResult.provider_raw` with the
untouched provider response (useful for debugging or provider-specific
fields).

## Tools

`any-llm` supports tool calling for providers that support it. You can pass a list of tools where each tool is either:

1. **Python callable** - Functions with proper docstrings and type annotations
2. **OpenAI Format tool dict** - Already in OpenAI tool format

```python
from any_llm import completion

def get_weather(location: str, unit: str = "F") -> str:
    """Get weather information for a location.

    Args:
        location: The city or location to get weather for
        unit: Temperature unit, either 'C' or 'F'

    Returns:
        Current weather description
    """
    return f"Weather in {location} is sunny and 75{unit}!"

response = completion(
    model="mistral-small-latest",
    provider="mistral",
    messages=[{"role": "user", "content": "What's the weather in Pittsburgh PA?"}],
    tools=[get_weather]
)
```

any-llm automatically converts your Python functions to OpenAI tools format. Functions must have:
- A docstring describing what the function does
- Type annotations for all parameters
- A return type annotation

## Retries

Provider SDKs differ in how often they retry a failed request on their own: the OpenAI and
Anthropic SDKs retry twice by default (honouring `Retry-After`), while the Google GenAI SDK
used by `gemini` and `vertexai` does not retry unless configured to. Set `max_retries` to give
every provider the same retry count, for example `0` when your own code or gateway already
handles retries and failover:

```python
from any_llm import AnyLLM, completion

llm = AnyLLM.create("gemini", max_retries=0)

response = completion(
    model="gpt-4o-mini",
    provider="openai",
    messages=[{"role": "user", "content": "Hello!"}],
    client_args={"max_retries": 0},
)
```

`max_retries` counts retries after the first request, so `0` means one request in total.
Omitting it, or passing `None`, keeps each SDK's own default. Each provider maps the value to
its SDK's native setting:

| Providers | SDK setting |
|-----------|-------------|
| OpenAI-compatible providers (`openai`, `azureopenai`, `deepseek`, `openrouter`, `meta`, registry gateways, `AnyLLM.create_openai_compatible()`, ...), `anthropic`, `azureanthropic`, `vertexaianthropic`, `groq`, `cerebras`, `together`, `cohere` | `max_retries` on the SDK client |
| `gemini`, `vertexai` | `http_options.retry_options.attempts`, set to `max_retries + 1` (`vertexai` partner and Mistral models pass `max_retries` to their OpenAI SDK client) |
| `voyage` | `max_retries` on the SDK client, set to `max_retries + 1` because the SDK counts the first request |
| `sarvam` | `max_retries` in the `request_options` of each request, since the SDK client has no retry setting |

The other providers (`azure`, `bedrock`, `huggingface`, `liner`, `lmstudio`, `mistral`,
`ollama`, `otari`, `sagemaker`, `watsonx`, `xai`) raise `UnsupportedParameterError` for `max_retries`,
because their SDK has no single retry count to set. Configure retries for them through the
SDK's own options in `client_args`, for example `retry_config` for Mistral or a botocore
`Config` for Bedrock. For `gemini` and `vertexai`, `retry_options` that you pass in
`http_options` take precedence over `max_retries`.

## Custom HTTP Clients

An `http_client` passed in `client_args` (or as a keyword to `AnyLLM.create`) goes to the
provider's SDK client unchanged, so it must be one that SDK accepts. The Anthropic SDK is built on
[`httpx2`](https://github.com/pydantic/httpx2), so `anthropic`, `azureanthropic`,
`vertexaianthropic`, and `deepseek` and `meta` (which also build an Anthropic client for their
Messages API) need an `httpx2.AsyncClient`, such as `anthropic.DefaultAsyncHttpxClient(...)`. An
`httpx.AsyncClient` is rejected with a `TypeError` when the provider is created. The OpenAI SDK
3.x is built on `httpx2` too, so one `httpx2.AsyncClient` serves both SDKs.

## Exception Handling

The `any-llm` package provides a unified exception hierarchy that works consistently across all LLM providers.

### Enabling Unified Exceptions

{% hint style="info" %}
**Opt-in Feature:** Unified exception handling is currently **opt-in**. Set the `ANY_LLM_UNIFIED_EXCEPTIONS` environment variable to enable it:
{% endhint %}

```bash
export ANY_LLM_UNIFIED_EXCEPTIONS=1
```

When enabled, provider-specific exceptions are automatically converted to `any-llm` exception types. When disabled (default), the original provider exceptions are raised with a deprecation warning.

To configure a single client without changing the environment for other callers, pass
`unified_exceptions` when creating the provider:

```python
from any_llm import AnyLLM

llm = AnyLLM.create("openai", unified_exceptions=True)
```

An explicit `True` or `False` takes precedence over the environment variable for that
instance, including errors raised while iterating a streaming response or downloading
a file. Omitting the
argument, or passing `None`, preserves the environment-controlled behavior. This option
is also accepted by provider constructors and `AnyLLM.create_openai_compatible()`.

### Basic Usage

```python
from any_llm import completion
from any_llm.exceptions import (
    AnyLLMError,
    AuthenticationError,
    InvalidRequestError,
    ModelNotFoundError,
    ProviderError,
    RateLimitError,
)

try:
    response = completion(
        model="gpt-4",
        provider="openai",
        messages=[{"role": "user", "content": "Hello!"}]
    )
except ModelNotFoundError as e:
    print(f"Model not found: {e.message}")
except RateLimitError as e:
    print(f"Rate limited: {e.message}")
except AuthenticationError as e:
    print(f"Auth failed: {e.message}")
except InvalidRequestError as e:
    print(f"Invalid request: {e.message}")
except ProviderError as e:
    print(f"Provider error: {e.message}")
except AnyLLMError as e:
    print(f"Error: {e.message}")
```

### Accessing Original Exceptions

All unified exceptions preserve the original provider exception for debugging:

```python
from any_llm.exceptions import RateLimitError

messages = [{"role": "user", "content": "Hello!"}]

try:
    response = completion(model="gpt-4", provider="openai", messages=messages)
except RateLimitError as e:
    print(f"Provider: {e.provider_name}")
    print(f"Original exception: {type(e.original_exception)}")
```

### Structured Error Metadata

Unified exceptions also carry the structured HTTP fields the provider reported, so
you can classify a failure without unwrapping `original_exception` and coupling to a
specific SDK's attribute layout:

| Attribute | Meaning |
| --- | --- |
| `status_code` | HTTP status the provider returned |
| `code` | Provider-specific error code from the response body |
| `param` | Request field the provider flagged as the cause |
| `error_type` | Provider-specific error category, such as `"invalid_request_error"` |

```python
from any_llm.exceptions import InvalidRequestError

try:
    response = completion(model="gpt-4", provider="openai", messages=messages)
except InvalidRequestError as e:
    if e.status_code == 400 and e.param == "reasoning_effort":
        print("Retry with reasoning_effort set to 'none'")
```

These fields are populated best-effort from the shapes provider SDKs expose: an
attribute on the exception, or the parsed response body. Coverage varies by provider,
so treat every field as optional. Anything `any-llm` cannot recover is `None`,
including `status_code` for a non-HTTP failure such as a timeout or connection error.

`status_code` also drives which exception type you get. See
[Exceptions](api/exceptions.md) for the full status-to-type mapping.
