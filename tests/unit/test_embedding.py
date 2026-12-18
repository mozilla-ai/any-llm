import base64
import struct
import sys
from operator import attrgetter
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest

from any_llm import AnyLLM
from any_llm.api import aembedding, embedding
from any_llm.constants import LLMProvider
from any_llm.exceptions import InvalidRequestError, ProviderError, UnsupportedParameterError
from any_llm.providers.openai.openai import OpenaiProvider
from any_llm.types.completion import CreateEmbeddingResponse, Embedding, Usage
from any_llm.utils.embedding import apply_encoding_format, check_embedding_inputs, pop_encoding_format


def _embedding_response() -> CreateEmbeddingResponse:
    return CreateEmbeddingResponse(
        data=[Embedding(embedding=[0.1, 0.2, 0.3], index=0, object="embedding")],
        model="text-embedding-3-small",
        object="list",
        usage=Usage(prompt_tokens=2, total_tokens=2),
    )


@pytest.mark.asyncio
async def test_embedding_with_api_config() -> None:
    """Test embedding works with API configuration parameters."""
    mock_provider = Mock()
    mock_embedding_response = CreateEmbeddingResponse(
        data=[Embedding(embedding=[0.1, 0.2, 0.3], index=0, object="embedding")],
        model="test-model",
        object="list",
        usage=Usage(prompt_tokens=2, total_tokens=2),
    )
    mock_provider.aembedding = AsyncMock(return_value=mock_embedding_response)

    with patch("any_llm.any_llm.AnyLLM.create") as mock_create:
        mock_create.return_value = mock_provider

        result = await aembedding(
            "openai/test-model", inputs="Hello world", api_key="test_key", api_base="https://test.example.com"
        )

        call_args = mock_create.call_args
        assert call_args[0][0] == LLMProvider.OPENAI
        assert call_args[1]["api_key"] == "test_key"
        assert call_args[1]["api_base"] == "https://test.example.com"

        mock_provider.aembedding.assert_called_once_with("test-model", "Hello world")
        assert result == mock_embedding_response


@pytest.mark.asyncio
async def test_embedding_unsupported_provider_raises_not_implemented(provider: LLMProvider) -> None:
    """Test that calling embedding on a provider that doesn't support it raises NotImplementedError."""
    if sys.version_info >= (3, 14) and provider.value in ("voyage", "watsonx"):
        pytest.skip(f"{provider.value} is not compatible with Python 3.14+")
    cls = AnyLLM.get_provider_class(provider)
    if not cls.SUPPORTS_EMBEDDING:
        with pytest.raises(NotImplementedError, match=None):
            await aembedding(f"{provider.value}/does-not-matter", inputs="Hello world", api_key="test_key")
    else:
        pytest.skip(f"{provider.value} supports embeddings, skipping")


@patch("any_llm.providers.openai.base.AsyncOpenAI")
@pytest.mark.asyncio
async def test_openai_embedding_forwards_dimensions_once(mock_openai_class: MagicMock) -> None:
    """Regression: `dimensions` must reach the OpenAI client exactly once.

    It used to be forwarded both explicitly and via ``**embedding_kwargs``
    (``_convert_embedding_params`` copies it out of ``kwargs``), which raised
    ``got multiple values for keyword argument 'dimensions'`` for every
    embeddings request that set ``dimensions``.
    """
    mock_client = AsyncMock()
    mock_openai_class.return_value = mock_client
    mock_response = _embedding_response()
    mock_client.embeddings.create = AsyncMock(return_value=mock_response)

    provider = OpenaiProvider(api_key="test_key")
    result = await provider._aembedding("text-embedding-3-small", "hello world", dimensions=512)

    assert result == mock_response
    mock_client.embeddings.create.assert_awaited_once_with(
        model="text-embedding-3-small", dimensions=512, input="hello world"
    )


@patch("any_llm.providers.openai.base.AsyncOpenAI")
@pytest.mark.asyncio
async def test_openai_embedding_omits_dimensions_when_absent(mock_openai_class: MagicMock) -> None:
    """When `dimensions` is not passed, it must not be forwarded to the client."""
    mock_client = AsyncMock()
    mock_openai_class.return_value = mock_client
    mock_client.embeddings.create = AsyncMock(return_value=_embedding_response())

    provider = OpenaiProvider(api_key="test_key")
    await provider._aembedding("text-embedding-3-small", "hello world")

    kwargs = mock_client.embeddings.create.await_args.kwargs
    assert "dimensions" not in kwargs
    assert kwargs["model"] == "text-embedding-3-small"
    assert kwargs["input"] == "hello world"


@pytest.mark.parametrize("encoding_format", [None, "float", "base64"])
def test_pop_encoding_format_removes_it_from_kwargs(encoding_format: str | None) -> None:
    kwargs = {"encoding_format": encoding_format, "dimensions": 3}

    assert pop_encoding_format(kwargs, "cohere") == encoding_format
    assert kwargs == {"dimensions": 3}


def test_pop_encoding_format_rejects_unknown_format() -> None:
    with pytest.raises(UnsupportedParameterError, match="encoding_format='int8'"):
        pop_encoding_format({"encoding_format": "int8"}, "cohere")


@pytest.mark.parametrize("encoding_format", [None, "float"])
def test_apply_encoding_format_keeps_floats(encoding_format: str | None) -> None:
    response = _embedding_response()

    assert apply_encoding_format(response, encoding_format) is response  # type: ignore[arg-type]


def test_apply_encoding_format_base64_matches_openai_encoding() -> None:
    result = apply_encoding_format(_embedding_response(), "base64")

    encoded = result.data[0].embedding
    assert isinstance(encoded, str)
    # OpenAI clients decode base64 embeddings as little-endian float32.
    decoded = struct.unpack("<3f", base64.b64decode(encoded))
    assert decoded == pytest.approx([0.1, 0.2, 0.3])
    assert result.model == "text-embedding-3-small"
    assert result.usage.total_tokens == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "embed_method"),
    [
        ("cohere", "client.embed"),
        ("gemini", "client.aio.models.embed_content"),
        ("ollama", "client.embed"),
        ("voyage", "client.embed"),
    ],
)
@pytest.mark.parametrize("encoding_format", ["float", "base64"])
async def test_float_only_providers_do_not_send_encoding_format(
    provider: str, embed_method: str, encoding_format: str
) -> None:
    try:
        llm = AnyLLM.create(provider, api_key="test-key")
    except ImportError as exc:
        pytest.skip(str(exc))
    owner_path, method_name = embed_method.rsplit(".", 1)
    owner = attrgetter(owner_path)(llm)

    with (
        patch.object(owner, method_name, autospec=True) as mock_embed,
        patch.object(type(llm), "_convert_embedding_response", return_value=_embedding_response()),
    ):
        result = await llm._aembedding("embed-model", "hello", encoding_format=encoding_format)

    assert "encoding_format" not in mock_embed.call_args.kwargs
    embedding = result.data[0].embedding
    if encoding_format == "float":
        assert embedding == [0.1, 0.2, 0.3]
    else:
        assert isinstance(embedding, str)
        assert struct.unpack("<3f", base64.b64decode(embedding)) == pytest.approx([0.1, 0.2, 0.3])


def test_base_convert_embedding_params_raises() -> None:
    """The base class default _convert_embedding_params raises NotImplementedError."""
    with pytest.raises(NotImplementedError, match="Subclasses must implement"):
        AnyLLM._convert_embedding_params("text")


def test_base_convert_embedding_response_raises() -> None:
    """The base class default _convert_embedding_response raises NotImplementedError."""
    with pytest.raises(NotImplementedError, match="Subclasses must implement"):
        AnyLLM._convert_embedding_response({})


_TEXT: Any = {"type": "text", "text": "hi"}
_IMAGE: Any = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
_AUDIO: Any = {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}
_VIDEO: Any = {"type": "file", "file": {"file_data": "data:video/mp4;base64,AAAA"}}


def _stub_provider(**flags: bool) -> SimpleNamespace:
    defaults = {"SUPPORTS_EMBEDDING_IMAGE": False, "SUPPORTS_EMBEDDING_AUDIO": False, "SUPPORTS_EMBEDDING_VIDEO": False}
    return SimpleNamespace(PROVIDER_NAME="stub", **{**defaults, **flags})


def test_embedding_modality_flags_default_to_false(provider: LLMProvider) -> None:
    if sys.version_info >= (3, 14) and provider.value in ("voyage", "watsonx"):
        pytest.skip(f"{provider.value} is not compatible with Python 3.14+")
    cls = AnyLLM.get_provider_class(provider)
    expected = provider is LLMProvider.GEMINI
    assert (cls.SUPPORTS_EMBEDDING_IMAGE, cls.SUPPORTS_EMBEDDING_AUDIO, cls.SUPPORTS_EMBEDDING_VIDEO) == (expected,) * 3
    meta = cls.get_provider_metadata()
    assert (meta.embedding_image, meta.embedding_audio, meta.embedding_video) == (expected,) * 3


@pytest.mark.parametrize("inputs", ["hello", ["hello", "world"], []])
def test_check_embedding_inputs_accepts_plain_text_for_any_provider(inputs: str | list[str]) -> None:
    check_embedding_inputs(_stub_provider(), inputs)


def test_check_embedding_inputs_accepts_supported_modalities() -> None:
    provider = _stub_provider(SUPPORTS_EMBEDDING_IMAGE=True, SUPPORTS_EMBEDDING_VIDEO=True)
    check_embedding_inputs(provider, ["text", [_TEXT, _IMAGE], [_VIDEO]])


def test_check_embedding_inputs_text_only_provider_rejects_part_lists() -> None:
    with pytest.raises(UnsupportedParameterError, match="plain text only"):
        check_embedding_inputs(_stub_provider(), [[_TEXT]])


@pytest.mark.parametrize(("part", "modality"), [(_IMAGE, "image"), (_AUDIO, "audio"), (_VIDEO, "video")])
def test_check_embedding_inputs_names_the_unsupported_modality(part: dict[str, Any], modality: str) -> None:
    flags = {f"SUPPORTS_EMBEDDING_{m.upper()}": True for m in ("image", "audio", "video") if m != modality}
    with pytest.raises(UnsupportedParameterError, match=rf"inputs\[1\] {modality} content") as excinfo:
        check_embedding_inputs(_stub_provider(**flags), ["ok", [part]])
    assert modality not in str(excinfo.value).split("Supported embedding inputs:")[1]


def test_check_embedding_inputs_file_modality_comes_from_mime_type_or_filename() -> None:
    provider = _stub_provider(SUPPORTS_EMBEDDING_IMAGE=True)
    by_filename = {"type": "file", "file": {"file_data": "gs://bucket/blob", "filename": "clip.mp4"}}
    with pytest.raises(UnsupportedParameterError, match="video content"):
        check_embedding_inputs(provider, [[by_filename]])
    pdf = {"type": "file", "file": {"file_data": "data:application/pdf;base64,AAAA"}}
    check_embedding_inputs(provider, [[pdf]])


def test_check_embedding_inputs_rejects_malformed_elements() -> None:
    provider = _stub_provider(SUPPORTS_EMBEDDING_IMAGE=True)
    unknown_part: Any = {"type": "video_url"}
    with pytest.raises(InvalidRequestError, match=r"inputs\[0\] must be a string or a list"):
        check_embedding_inputs(provider, [_IMAGE])
    with pytest.raises(InvalidRequestError, match="unknown type 'video_url'"):
        check_embedding_inputs(provider, [[unknown_part]])
    with pytest.raises(InvalidRequestError, match="unknown type None"):
        check_embedding_inputs(provider, [["not a dict"]])
    with pytest.raises(InvalidRequestError, match=r"inputs\[1\] is an empty list of content parts"):
        check_embedding_inputs(provider, ["text", []])


@pytest.mark.parametrize(
    ("part", "message"),
    [
        ({"type": "image_url", "image_url": None}, "image_url content part"),
        ({"type": "image_url", "image_url": {"detail": "low"}}, "image_url content part"),
        ({"type": "file", "file": None}, "file content part"),
    ],
)
def test_check_embedding_inputs_rejects_malformed_payloads(part: dict[str, Any], message: str) -> None:
    provider = _stub_provider(
        SUPPORTS_EMBEDDING_IMAGE=True, SUPPORTS_EMBEDDING_AUDIO=True, SUPPORTS_EMBEDDING_VIDEO=True
    )
    with pytest.raises(InvalidRequestError, match=message):
        check_embedding_inputs(provider, [[part]])


def test_check_embedding_inputs_rejects_bare_part_as_the_whole_input() -> None:
    bare: Any = {"type": "text", "text": "hi"}
    with pytest.raises(InvalidRequestError, match="inputs must be a string or a list"):
        check_embedding_inputs(_stub_provider(SUPPORTS_EMBEDDING_IMAGE=True), bare)


def test_check_embedding_inputs_unknown_part_type_wins_over_missing_capability() -> None:
    unknown_part: Any = {"type": "video_url"}
    with pytest.raises(InvalidRequestError, match="unknown type 'video_url'"):
        check_embedding_inputs(_stub_provider(), [[unknown_part]])


def test_embedding_forwards_valid_inputs_to_the_provider() -> None:
    response = _embedding_response()
    with patch.object(OpenaiProvider, "_embedding", return_value=response) as sent:
        assert embedding("openai/text-embedding-3-small", ["a", "b"], api_key="test_key") is response
    sent.assert_called_once_with("text-embedding-3-small", ["a", "b"])


def test_embedding_rejects_image_for_text_only_provider_before_any_request() -> None:
    with patch.object(OpenaiProvider, "_embedding") as sent:
        with pytest.raises(UnsupportedParameterError, match="plain text only"):
            embedding("openai/text-embedding-3-small", [[_IMAGE]], api_key="test_key")
    sent.assert_not_called()


@pytest.mark.asyncio
async def test_aembedding_rejects_image_for_text_only_provider_before_any_request() -> None:
    llm = AnyLLM.create("openai", api_key="test_key")
    with patch.object(OpenaiProvider, "_aembedding", new_callable=AsyncMock) as sent:
        with pytest.raises(UnsupportedParameterError, match="plain text only"):
            await llm.aembedding("text-embedding-3-small", [[_IMAGE]])
        with pytest.raises(UnsupportedParameterError, match="plain text only"):
            await aembedding("openai/text-embedding-3-small", [[_IMAGE]], api_key="test_key")
    sent.assert_not_called()


@pytest.mark.asyncio
async def test_aembedding_maps_provider_errors_like_instance_api() -> None:
    provider = OpenaiProvider(api_key="test_key", unified_exceptions=True)

    with (
        patch.object(
            OpenaiProvider,
            "_aembedding",
            new_callable=AsyncMock,
            side_effect=RuntimeError("simulated SDK transport failure"),
        ),
        patch("any_llm.api.AnyLLM.create", return_value=provider),
    ):
        with pytest.raises(ProviderError, match="simulated SDK transport failure"):
            await aembedding("openai:test-model", "hello", api_key="test_key")


@pytest.mark.parametrize("part", [{"type": "text"}, {"type": "text", "text": 1}])
def test_check_embedding_inputs_rejects_text_part_without_string_text(part: dict[str, Any]) -> None:
    with pytest.raises(InvalidRequestError, match=r"inputs\[0\] has a text content part without a string 'text'"):
        check_embedding_inputs(_stub_provider(SUPPORTS_EMBEDDING_IMAGE=True), [[part]])
