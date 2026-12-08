---
title: Provider Types
description: Data models for provider operations
---

The `ProviderMetadata` type describes a provider's capabilities and configuration. It is returned by `AnyLLM.get_provider_metadata()` and `AnyLLM.get_all_provider_metadata()`.

## `ProviderMetadata`

A Pydantic `BaseModel` containing provider information and feature flags.

**Import:** `from any_llm.types.provider import ProviderMetadata`

| Field | Type | Description |
|-------|------|-------------|
| `name` | `str` |  |
| `tier` | `ProviderTier` | Support tier. Defaults to community, so a provider is only advertised as verified once it is listed in VERIFIED_PROVIDERS. |
| `env_key` | `str` |  |
| `env_api_base` | `str \| None` |  |
| `doc_url` | `str` |  |
| `streaming` | `bool` |  |
| `reasoning` | `bool` |  |
| `completion` | `bool` |  |
| `embedding` | `bool` |  |
| `embedding_image` | `bool` |  |
| `embedding_audio` | `bool` |  |
| `embedding_video` | `bool` |  |
| `moderation` | `bool` |  |
| `responses` | `bool` |  |
| `image` | `bool` |  |
| `pdf` | `bool` |  |
| `class_name` | `str` |  |
| `list_models` | `bool` |  |
| `messages` | `bool` |  |
| `messages_native` | `bool` |  |
| `batch_completion` | `bool` |  |
| `image_generation` | `bool` |  |
| `image_edit` | `bool` |  |
| `audio_transcription` | `bool` |  |
| `audio_speech` | `bool` |  |
| `rerank` | `bool` |  |
| `decide` | `bool` | Whether the provider implements the decide API (`decide`/`adecide`). |
| `video_generation` | `bool` | Whether the provider implements the video API (`video_generation`/`retrieve_video`). |
| `files` | `bool` |  |
| `file_operations` | `tuple[Literal['upload', 'list', 'retrieve', 'download', 'delete'], ...]` |  |

## Usage

### Single provider

```python
from any_llm import AnyLLM

llm = AnyLLM.create("openai")
meta = llm.get_provider_metadata()

print(f"Provider: {meta.name}")
print(f"API key env var: {meta.env_key}")
print(f"Supports streaming: {meta.streaming}")
print(f"Supports embedding: {meta.embedding}")
print(f"Supports responses: {meta.responses}")
```

### All providers

```python
from any_llm import AnyLLM

for meta in AnyLLM.get_all_provider_metadata():
    features = []
    if meta.streaming:
        features.append("streaming")
    if meta.embedding:
        features.append("embedding")
    if meta.reasoning:
        features.append("reasoning")
    if meta.responses:
        features.append("responses")
    print(f"{meta.name}: {', '.join(features) or 'completion only'}")
```
