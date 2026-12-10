from typing import Any

import httpx
import pytest
from openai import APIConnectionError

from any_llm import AnyLLM, LLMProvider
from any_llm.exceptions import MissingApiKeyError
from any_llm.types.completion import CreateEmbeddingResponse
from tests.constants import EXPECTED_PROVIDERS


@pytest.mark.asyncio
async def test_embedding_providers_async(
    provider: LLMProvider,
    embedding_provider_model_map: dict[LLMProvider, str],
    provider_client_config: dict[LLMProvider, dict[str, Any]],
) -> None:
    """Test that all embedding-supported providers can generate embeddings successfully."""
    try:
        llm = AnyLLM.create(provider, **provider_client_config.get(provider, {}))
        if not llm.SUPPORTS_EMBEDDING:
            pytest.skip(f"{provider.value} does not support embeddings, skipping")

        model_id = embedding_provider_model_map[provider]
        result = await llm.aembedding(model=model_id, inputs="Hello world")
    except MissingApiKeyError:
        if provider in EXPECTED_PROVIDERS:
            raise
        pytest.skip(f"{provider.value} API key not provided, skipping")
    except (httpx.HTTPStatusError, httpx.ConnectError, APIConnectionError):
        pytest.skip(f"{provider.value} connection failed, skipping")
    except Exception as e:
        # Skip if model doesn't exist or embedding isn't actually supported
        if "model" in str(e).lower() or "embedding" in str(e).lower():
            pytest.skip(f"{provider.value} embedding model not available: {e}")
        raise
    assert isinstance(result, CreateEmbeddingResponse)
    assert len(result.data) > 0
    for entry in result.data:
        assert all(isinstance(v, float) for v in entry.embedding)
    # The Gemini Developer API serves embeddings through batchEmbedContents, whose live response
    # for gemini-embedding-001 carries neither usage metadata nor per-embedding statistics, so a
    # positive count there would need the extra count_tokens request this PR avoids. Vertex keeps
    # the same exemption until its usage is verified live.
    if provider not in (LLMProvider.GEMINI, LLMProvider.VERTEXAI, LLMProvider.LMSTUDIO):
        assert result.usage.prompt_tokens > 0
        assert result.usage.total_tokens > 0


@pytest.mark.asyncio
async def test_gemini_embedding_2_text_batch() -> None:
    """Exercise separate text embeddings against the real Gemini Developer API."""
    try:
        llm = AnyLLM.create(LLMProvider.GEMINI)
    except MissingApiKeyError:
        if LLMProvider.GEMINI in EXPECTED_PROVIDERS:
            raise
        pytest.skip("Gemini API key not provided, skipping live embedding-2 batch test")

    texts = ["A quiet forest", "A busy city", "An open sea"]
    result = await llm.aembedding(model="gemini-embedding-2", inputs=texts)

    assert len(result.data) == 3
    assert [entry.index for entry in result.data] == [0, 1, 2]
    assert all(entry.embedding and all(isinstance(value, float) for value in entry.embedding) for entry in result.data)
    for text, entry in zip(texts, result.data, strict=True):
        single = await llm.aembedding(model="gemini-embedding-2", inputs=text)
        assert entry.embedding == pytest.approx(single.data[0].embedding, abs=1e-3)


# A 64x64 red PNG (the API rejects a 1x1 image as invalid).
_RED_PIXEL_PNG = "iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAcElEQVR4nO3PAQkAAAyEwO9feoshgnABdLep8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3I8QUNyPEFDcjxBQ3M7QGp3PDiCKMcygAAAABJRU5ErkJggg=="


@pytest.mark.asyncio
async def test_gemini_embedding_2_image_and_text_elements() -> None:
    """Embed text, an image, and a fused text+image element against the real Gemini Developer API."""
    try:
        llm = AnyLLM.create(LLMProvider.GEMINI)
    except MissingApiKeyError:
        if LLMProvider.GEMINI in EXPECTED_PROVIDERS:
            raise
        pytest.skip("Gemini API key not provided, skipping live multimodal embedding test")

    image: Any = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_RED_PIXEL_PNG}"}}
    text: Any = {"type": "text", "text": "a red pixel"}
    result = await llm.aembedding(model="gemini-embedding-2", inputs=["a red pixel", [image], [text, image]])

    assert [entry.index for entry in result.data] == [0, 1, 2]
    assert all(entry.embedding and all(isinstance(value, float) for value in entry.embedding) for entry in result.data)
