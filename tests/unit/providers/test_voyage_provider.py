import sys
from contextlib import contextmanager
from unittest.mock import AsyncMock, Mock, patch

import pytest

from any_llm.providers.voyage import VoyageProvider

_SKIP_PYTHON_314 = pytest.mark.skipif(
    sys.version_info >= (3, 14),
    reason="voyageai is not compatible with Python 3.14+ (pydantic v1 breaking changes)",
)


@contextmanager
def mock_voyage_provider():  # type: ignore[no-untyped-def]
    with (
        patch("any_llm.providers.voyage.voyage.AsyncClient", create=True) as mock_async_client,
        patch(
            "any_llm.providers.voyage.utils._create_openai_embedding_response_from_voyage",
            create=True,
        ) as mock_convert_response,
    ):
        mock_convert_response.return_value = {
            "data": [
                {
                    "embedding": [0.1, 0.2, 0.3],
                    "index": 0,
                    "object": "embedding",
                }
            ],
            "model": "voyage-large-2",
            "object": "list",
            "usage": {"prompt_tokens": 5, "total_tokens": 5},
        }

        mock_client = mock_async_client.return_value
        mock_embed_result = Mock()
        mock_embed_result.embeddings = [[0.1, 0.2, 0.3]]
        mock_embed_result.total_tokens = 5
        mock_client.embed = AsyncMock(return_value=mock_embed_result)

        yield mock_async_client


@_SKIP_PYTHON_314
@pytest.mark.asyncio
async def test_embedding_with_single_text() -> None:
    """Test that embedding works correctly with a single text input."""
    api_key = "test-api-key"
    model = "voyage-large-2"
    text = "Hello world"

    with mock_voyage_provider() as mock_async_client:
        provider = VoyageProvider(api_key=api_key)
        await provider.aembedding(model=model, inputs=text)

        mock_async_client.return_value.embed.assert_called_once()
        call_args = mock_async_client.return_value.embed.call_args
        assert call_args[1]["model"] == model
        assert call_args[1]["texts"] == [text]


@_SKIP_PYTHON_314
@pytest.mark.asyncio
async def test_embedding_with_multiple_texts() -> None:
    """Test that embedding works correctly with multiple text inputs."""
    api_key = "test-api-key"
    model = "voyage-large-2"
    texts = ["Hello world", "How are you?", "Good morning"]

    with mock_voyage_provider() as mock_async_client:
        provider = VoyageProvider(api_key=api_key)
        await provider.aembedding(model=model, inputs=texts)

        mock_async_client.return_value.embed.assert_called_once()
        call_args = mock_async_client.return_value.embed.call_args
        assert call_args[1]["model"] == model
        assert call_args[1]["texts"] == texts


@_SKIP_PYTHON_314
@pytest.mark.asyncio
async def test_embedding_with_additional_kwargs() -> None:
    """Test that embedding passes through additional kwargs."""
    api_key = "test-api-key"
    model = "voyage-large-2"
    text = "Hello world"
    truncation = True
    input_type = "document"

    with mock_voyage_provider() as mock_async_client:
        provider = VoyageProvider(api_key=api_key)
        await provider.aembedding(model=model, inputs=text, truncation=truncation, input_type=input_type)

        mock_async_client.return_value.embed.assert_called_once()
        call_args = mock_async_client.return_value.embed.call_args
        assert call_args[1]["model"] == model
        assert call_args[1]["texts"] == [text]
        assert call_args[1]["truncation"] == truncation
        assert call_args[1]["input_type"] == input_type


def test_metadata_does_not_advertise_messages() -> None:
    """Voyage supports embedding and reranking, not chat completions or Messages."""
    metadata = VoyageProvider.get_provider_metadata()
    assert metadata.messages is False
    assert metadata.messages_native is False
    assert metadata.completion is False
    assert metadata.embedding is True
    assert metadata.rerank is True


def test_convert_embedding_params_single_string() -> None:
    """Test that _convert_embedding_params correctly handles a single string."""
    params = "Hello world"
    result = VoyageProvider._convert_embedding_params(params)
    assert result == {"texts": ["Hello world"]}


def test_convert_embedding_params_list_of_strings() -> None:
    """Test that _convert_embedding_params correctly handles a list of strings."""
    params = ["Hello", "world", "test"]
    result = VoyageProvider._convert_embedding_params(params)
    assert result == {"texts": ["Hello", "world", "test"]}


def test_convert_embedding_params_with_kwargs() -> None:
    """Test that _convert_embedding_params correctly handles additional kwargs."""
    params = "Hello world"
    result = VoyageProvider._convert_embedding_params(params, truncation=True, input_type="query")
    expected = {"texts": ["Hello world"], "truncation": True, "input_type": "query"}
    assert result == expected


@_SKIP_PYTHON_314
def test_convert_embedding_response_default_model() -> None:
    """Test that _convert_embedding_response uses default model when not provided."""
    mock_result = Mock()
    mock_result.embeddings = [[0.1, 0.2, 0.3]]
    mock_result.total_tokens = 5

    with patch(
        "any_llm.providers.voyage.voyage._create_openai_embedding_response_from_voyage",
        create=True,
    ) as mock_convert:
        VoyageProvider._convert_embedding_response({"result": mock_result})
        mock_convert.assert_called_once_with("voyage-model", mock_result)


@_SKIP_PYTHON_314
def test_api_base_is_passed_to_client() -> None:
    with mock_voyage_provider() as mock_async_client:
        VoyageProvider(api_key="test-api-key", api_base="https://proxy.example.com")

    mock_async_client.assert_called_once_with(api_key="test-api-key", base_url="https://proxy.example.com")


@_SKIP_PYTHON_314
def test_env_api_base_is_passed_to_client(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOYAGE_API_BASE", "https://env.example.com")

    with mock_voyage_provider() as mock_async_client:
        VoyageProvider(api_key="test-api-key")

    mock_async_client.assert_called_once_with(api_key="test-api-key", base_url="https://env.example.com")


@_SKIP_PYTHON_314
def test_client_args_base_url_is_passed_once() -> None:
    with mock_voyage_provider() as mock_async_client:
        VoyageProvider(api_key="test-api-key", base_url="https://client-args.example.com")

    mock_async_client.assert_called_once_with(api_key="test-api-key", base_url="https://client-args.example.com")


@_SKIP_PYTHON_314
def test_client_args_base_url_takes_precedence_over_api_base() -> None:
    with mock_voyage_provider() as mock_async_client:
        VoyageProvider(
            api_key="test-api-key",
            api_base="https://api-base.example.com",
            base_url="https://client-args.example.com",
        )

    mock_async_client.assert_called_once_with(api_key="test-api-key", base_url="https://client-args.example.com")


@_SKIP_PYTHON_314
def test_no_base_url_is_not_passed_to_client(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VOYAGE_API_BASE", raising=False)

    with mock_voyage_provider() as mock_async_client:
        VoyageProvider(api_key="test-api-key")

    mock_async_client.assert_called_once_with(api_key="test-api-key")


@_SKIP_PYTHON_314
def test_api_base_trailing_slash_is_stripped() -> None:
    with mock_voyage_provider() as mock_async_client:
        VoyageProvider(api_key="test-api-key", api_base="https://proxy.example.com/v1/")

    mock_async_client.assert_called_once_with(api_key="test-api-key", base_url="https://proxy.example.com/v1")
