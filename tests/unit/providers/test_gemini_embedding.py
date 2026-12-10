import base64
import json
import struct
from collections import UserList
from collections.abc import AsyncIterator, Callable, Coroutine
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from google.genai import types
from google.genai.errors import ClientError

from any_llm import AnyLLM
from any_llm.exceptions import InvalidRequestError, UnsupportedParameterError
from any_llm.providers.gemini.utils import _create_openai_embedding_response_from_google
from any_llm.providers.vertexai import VertexaiProvider

if TYPE_CHECKING:
    from any_llm.providers.gemini import GeminiProvider

# google-genai before 3.1 has no EmbedContentResponse.usage_metadata, and its base model forbids
# unknown fields, so fixtures that pass it cannot be built on the versions pyproject still allows.
_SUPPORTS_USAGE_METADATA = "usage_metadata" in types.EmbedContentResponse.model_fields
_USAGE_METADATA_REASON = "google-genai before 3.1 has no EmbedContentResponse.usage_metadata"


_COUNTED_TOKENS = 9


@asynccontextmanager
async def _gemini_provider(
    handler: Callable[[httpx.Request], Coroutine[Any, Any, httpx.Response]],
) -> AsyncIterator["GeminiProvider"]:
    """Build a Developer API provider whose real SDK sends requests to ``handler``.

    The synthetic embed responses here carry no token count, so the provider asks countTokens for
    one; that request is answered here to keep each handler about the request it asserts on.
    """

    async def route(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(":countTokens"):
            return httpx.Response(200, json={"totalTokens": _COUNTED_TOKENS})
        return await handler(request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(route)) as client:
        provider = cast(
            "GeminiProvider",
            AnyLLM.create(
                "gemini",
                api_key="test-api-key",
                vertexai=False,
                http_options=types.HttpOptions(httpx_async_client=client),
            ),
        )
        try:
            yield provider
        finally:
            await provider.client.aio.aclose()


@pytest.mark.parametrize("model", ["gemini-embedding-2", "gemini-embedding-001"])
@pytest.mark.parametrize("inputs", ["hello", ["hello"], ["ASCII first", '東京 "quoted"', "last café 🧪"]])
@pytest.mark.parametrize("encoding_format", ["float", "base64"])
@pytest.mark.asyncio
async def test_gemini_embedding_text_elements_reach_official_sdk_wire(
    model: str, inputs: str | list[str], encoding_format: str
) -> None:
    """Check real SDK wire boundaries separately from synthetic response values."""
    requests: list[dict[str, Any]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        """Return one synthetic vector per request serialized by the real SDK."""
        assert request.url.path == f"/v1beta/models/{model}:batchEmbedContents"
        body = json.loads(request.content)
        requests.extend(body["requests"])
        return httpx.Response(
            200,
            json={"embeddings": [{"values": [float(index), 0.5]} for index in range(len(body["requests"]))]},
        )

    async with _gemini_provider(handler) as provider:
        result = await provider.aembedding(
            model=model,
            inputs=inputs,
            encoding_format=encoding_format,
            config=types.EmbedContentConfig(output_dimensionality=2),
        )

    texts = [inputs] if isinstance(inputs, str) else inputs
    assert [request["content"]["parts"] for request in requests] == [[{"text": text}] for text in texts]
    assert all(request["model"] == f"models/{model}" for request in requests)
    assert all(request["outputDimensionality"] == 2 for request in requests)
    assert result.model == model
    assert result.usage.prompt_tokens == _COUNTED_TOKENS
    assert [entry.index for entry in result.data] == list(range(len(texts)))
    for index, entry in enumerate(result.data):
        if encoding_format == "base64":
            assert isinstance(entry.embedding, str)
            assert struct.unpack("<2f", base64.b64decode(entry.embedding)) == (float(index), 0.5)
        else:
            assert entry.embedding == [float(index), 0.5]


@pytest.mark.asyncio
async def test_gemini_embedding_empty_batch_is_rejected_before_http() -> None:
    """Keep the SDK's empty-input validation ahead of HTTP transport."""

    async def handler(request: httpx.Request) -> httpx.Response:
        """Fail if invalid empty inputs escape the SDK's local validation."""
        pytest.fail(f"Empty batch must not make a request: {request.url}")

    async with _gemini_provider(handler) as provider:
        with pytest.raises(ValueError, match=r"contents.*required"):
            await provider.aembedding(model="gemini-embedding-2", inputs=[])


@pytest.mark.asyncio
async def test_gemini_embedding_preserves_sdk_error() -> None:
    """Keep real SDK client errors visible through the public embedding call."""

    async def handler(request: httpx.Request) -> httpx.Response:
        """Supply a service error payload to the real SDK's error conversion."""
        return httpx.Response(
            400, json={"error": {"code": 400, "message": "invalid text", "status": "INVALID_ARGUMENT"}}
        )

    async with _gemini_provider(handler) as provider:
        with pytest.raises(ClientError, match="invalid text"):
            await provider.aembedding(model="gemini-embedding-2", inputs=["hello"])


@pytest.mark.parametrize("inputs", ["hello", ["first", "second"]])
def test_vertex_embedding_keeps_original_contents(inputs: str | list[str]) -> None:
    """Protect Vertex's shared request shape from Developer API normalization."""
    config = types.EmbedContentConfig(output_dimensionality=2)
    converted = VertexaiProvider._convert_embedding_params(inputs, config=config)
    assert converted["contents"] is inputs
    assert converted["config"] is config


def test_gemini_embedding_converts_any_non_string_sequence() -> None:
    """A Sequence that is not a list or tuple still gets one Content per input."""
    from any_llm.providers.gemini import GeminiProvider

    converted = GeminiProvider._convert_embedding_params(UserList(["a", [{"type": "text", "text": "b"}]]))
    assert [content.parts[0].text for content in converted["contents"]] == ["a", "b"]


_IMAGE_B64 = base64.b64encode(b"\x89PNG fake image bytes").decode()
_AUDIO_B64 = base64.b64encode(b"RIFF fake audio bytes").decode()
_VIDEO_B64 = base64.b64encode(b"fake video bytes").decode()


async def _embed_requests(inputs: Any) -> tuple[list[dict[str, Any]], Any]:
    """Send ``inputs`` through the real SDK and return the wire requests and the response."""
    requests: list[dict[str, Any]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.extend(body["requests"])
        return httpx.Response(200, json={"embeddings": [{"values": [float(i), 0.5]} for i in range(len(requests))]})

    async with _gemini_provider(handler) as provider:
        result = await provider.aembedding(model="gemini-embedding-2", inputs=inputs)
    return requests, result


@pytest.mark.asyncio
async def test_gemini_embedding_image_part_reaches_wire_as_inline_data() -> None:
    image = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_IMAGE_B64}"}}
    requests, result = await _embed_requests([[image]])

    assert [r["content"]["parts"] for r in requests] == [
        [{"inline_data": {"mime_type": "image/png", "data": _IMAGE_B64}}]
    ]
    assert [entry.index for entry in result.data] == [0]


@pytest.mark.asyncio
async def test_gemini_embedding_mixed_inputs_give_one_vector_per_element() -> None:
    image = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_IMAGE_B64}"}}
    audio = {"type": "input_audio", "input_audio": {"data": _AUDIO_B64, "format": "wav"}}
    video = {"type": "file", "file": {"file_data": f"data:video/mp4;base64,{_VIDEO_B64}"}}
    fused = [{"type": "text", "text": "front camera, rain"}, image]
    requests, result = await _embed_requests(["a red car", [image], [audio], [video], fused])

    parts = [r["content"]["parts"] for r in requests]
    assert parts[0] == [{"text": "a red car"}]
    assert parts[1][0]["inline_data"]["mime_type"] == "image/png"
    assert parts[2][0]["inline_data"]["mime_type"] == "audio/wav"
    assert parts[3][0]["inline_data"]["mime_type"] == "video/mp4"
    assert [p.get("text") or p["inline_data"]["mime_type"] for p in parts[4]] == ["front camera, rain", "image/png"]
    assert [entry.index for entry in result.data] == [0, 1, 2, 3, 4]


@pytest.mark.asyncio
async def test_gemini_embedding_tuple_input_gives_one_vector_per_element() -> None:
    image = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_IMAGE_B64}"}}
    requests, result = await _embed_requests(("a red car", [image]))

    assert [r["content"]["parts"][0].get("text") or "image" for r in requests] == ["a red car", "image"]
    assert [entry.index for entry in result.data] == [0, 1]


@pytest.mark.asyncio
async def test_gemini_embedding_file_part_with_url_reaches_wire_as_file_data() -> None:
    video = {"type": "file", "file": {"file_data": "gs://bucket/clip.mp4", "filename": "clip.mp4"}}
    requests, _ = await _embed_requests([[video]])

    assert requests[0]["content"]["parts"][0]["file_data"]["file_uri"] == "gs://bucket/clip.mp4"


@pytest.mark.asyncio
async def test_gemini_embedding_invalid_image_part_is_rejected_before_http() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        pytest.fail(f"An invalid part must not make a request: {request.url}")

    no_url: Any = {"type": "image_url", "image_url": {}}
    async with _gemini_provider(handler) as provider:
        with pytest.raises(InvalidRequestError, match=r"image_url\.url is required"):
            await provider.aembedding(model="gemini-embedding-2", inputs=[[no_url]])


@pytest.mark.parametrize(
    ("part", "message"),
    [
        ({"type": "image_url", "image_url": None}, r"image_url\.url is required"),
        ({"type": "file", "file": None}, r"file\.file_data is required"),
        ({"type": "file", "file": "gs://bucket/clip.mp4"}, r"file\.file_data is required"),
    ],
)
def test_gemini_part_converters_reject_null_or_non_dict_payload(part: Any, message: str) -> None:
    """The converters are shared with completions, which do not go through check_embedding_inputs."""
    from any_llm.providers.gemini.utils import _convert_file_to_part, _convert_image_url_to_part

    convert = _convert_image_url_to_part if part["type"] == "image_url" else _convert_file_to_part
    with pytest.raises(InvalidRequestError, match=message):
        convert(part, "gemini")


@pytest.mark.asyncio
async def test_gemini_embedding_rejects_bare_part_and_unknown_part_type() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        pytest.fail(f"Invalid inputs must not make a request: {request.url}")

    async with _gemini_provider(handler) as provider:
        bare: Any = {"type": "image_url", "image_url": {"url": "https://example.test/a.png"}}
        unknown: Any = {"type": "video_url"}
        with pytest.raises(InvalidRequestError, match=r"inputs\[0\] must be a string or a list"):
            await provider.aembedding(model="gemini-embedding-2", inputs=[bare])
        with pytest.raises(InvalidRequestError, match="unknown type 'video_url'"):
            await provider.aembedding(model="gemini-embedding-2", inputs=[[unknown]])


@pytest.mark.asyncio
async def test_vertex_embedding_rejects_non_text_parts() -> None:
    from google.auth.credentials import AnonymousCredentials

    credentials = AnonymousCredentials()  # type: ignore[no-untyped-call]
    provider = AnyLLM.create("vertexai", project="p", location="us-central1", credentials=credentials)
    image: Any = {"type": "image_url", "image_url": {"url": "https://example.test/a.png"}}
    with pytest.raises(UnsupportedParameterError, match="plain text only"):
        await provider.aembedding(model="gemini-embedding-2", inputs=[[image]])


@pytest.mark.skipif(not _SUPPORTS_USAGE_METADATA, reason=_USAGE_METADATA_REASON)
def test_gemini_embedding_usage_prefers_usage_metadata_prompt_tokens() -> None:
    """Report the response-level prompt token count when the service provides it."""
    result = types.EmbedContentResponse(
        embeddings=[
            types.ContentEmbedding(values=[0.1, 0.2], statistics=types.ContentEmbeddingStatistics(token_count=99))
        ],
        usage_metadata=types.UsageMetadata(prompt_token_count=42),
    )

    usage = _create_openai_embedding_response_from_google("gemini-embedding-2", result).usage

    assert usage.prompt_tokens == 42
    assert usage.total_tokens == 42


def test_gemini_embedding_usage_sums_embedding_statistics() -> None:
    """Fall back to the sum of per-embedding statistics without usage metadata."""
    result = types.EmbedContentResponse(
        embeddings=[
            types.ContentEmbedding(values=[0.1], statistics=types.ContentEmbeddingStatistics(token_count=12)),
            types.ContentEmbedding(values=[0.2], statistics=types.ContentEmbeddingStatistics(token_count=8)),
            types.ContentEmbedding(values=[0.3]),
        ]
    )

    usage = _create_openai_embedding_response_from_google("gemini-embedding-2", result).usage

    assert usage.prompt_tokens == 20
    assert usage.total_tokens == 20


@pytest.mark.skipif(not _SUPPORTS_USAGE_METADATA, reason=_USAGE_METADATA_REASON)
def test_gemini_embedding_usage_falls_back_to_statistics_when_metadata_count_is_missing() -> None:
    """Treat a usage metadata block without a prompt count as unusable."""
    result = types.EmbedContentResponse(
        embeddings=[types.ContentEmbedding(values=[0.1], statistics=types.ContentEmbeddingStatistics(token_count=7))],
        usage_metadata=types.UsageMetadata(),
    )

    usage = _create_openai_embedding_response_from_google("gemini-embedding-2", result).usage

    assert usage.prompt_tokens == 7
    assert usage.total_tokens == 7


def test_gemini_embedding_usage_is_zero_without_any_counts() -> None:
    """Report zero when the response carries no token information at all."""
    result = types.EmbedContentResponse(embeddings=[types.ContentEmbedding(values=[0.1])])

    usage = _create_openai_embedding_response_from_google("gemini-embedding-2", result).usage

    assert usage.prompt_tokens == 0
    assert usage.total_tokens == 0


def test_gemini_embedding_usage_tolerates_response_without_usage_metadata() -> None:
    """Read usage from a response whose SDK predates the usage_metadata field."""
    result = cast(
        "types.EmbedContentResponse",
        SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1], statistics=SimpleNamespace(token_count=5))]),
    )

    usage = _create_openai_embedding_response_from_google("gemini-embedding-001", result).usage

    assert usage.prompt_tokens == 5
    assert usage.total_tokens == 5


def test_gemini_embedding_usage_is_zero_without_usage_metadata_or_statistics() -> None:
    """Report zero when a response carries neither usage metadata nor statistics."""
    result = cast(
        "types.EmbedContentResponse",
        SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1], statistics=None)]),
    )

    usage = _create_openai_embedding_response_from_google("gemini-embedding-001", result).usage

    assert usage.prompt_tokens == 0
    assert usage.total_tokens == 0


@asynccontextmanager
async def _mocked_embedding_models(embed: AsyncMock, count_tokens: AsyncMock) -> AsyncIterator["GeminiProvider"]:
    """Build a Developer API provider with both SDK embedding calls mocked, so call counts are observable."""
    provider = cast("GeminiProvider", AnyLLM.create("gemini", api_key="test-api-key", vertexai=False))
    try:
        with (
            patch.object(provider.client.aio.models, "embed_content", embed),
            patch.object(provider.client.aio.models, "count_tokens", count_tokens),
        ):
            yield provider
    finally:
        await provider.client.aio.aclose()


@pytest.mark.asyncio
async def test_gemini_aembedding_reports_usage_from_sdk_response() -> None:
    """Report token usage through the public embedding call, as in the issue repro."""
    embed = AsyncMock(
        return_value=types.EmbedContentResponse(
            embeddings=[
                types.ContentEmbedding(values=[0.1, 0.2], statistics=types.ContentEmbeddingStatistics(token_count=4))
            ]
        )
    )
    count_tokens = AsyncMock(return_value=types.CountTokensResponse(total_tokens=99))

    async with _mocked_embedding_models(embed, count_tokens) as provider:
        result = await provider.aembedding(model="gemini-embedding-001", inputs="hello")

    assert result.usage.prompt_tokens == 4
    assert result.usage.total_tokens == 4
    embed.assert_awaited_once()
    count_tokens.assert_not_awaited()


@pytest.mark.skipif(not _SUPPORTS_USAGE_METADATA, reason=_USAGE_METADATA_REASON)
@pytest.mark.asyncio
async def test_gemini_aembedding_prefers_usage_metadata_over_counting_tokens() -> None:
    """Report the response-level count as is, without a countTokens request."""
    embed = AsyncMock(
        return_value=types.EmbedContentResponse(
            embeddings=[types.ContentEmbedding(values=[0.1, 0.2])],
            usage_metadata=types.UsageMetadata(prompt_token_count=42),
        )
    )
    count_tokens = AsyncMock(return_value=types.CountTokensResponse(total_tokens=99))

    async with _mocked_embedding_models(embed, count_tokens) as provider:
        result = await provider.aembedding(model="gemini-embedding-001", inputs="hello")

    assert result.usage.prompt_tokens == 42
    assert result.usage.total_tokens == 42
    count_tokens.assert_not_awaited()


@pytest.mark.asyncio
async def test_gemini_aembedding_counts_tokens_when_response_reports_none() -> None:
    """Count the same inputs once when the embed response, as batchEmbedContents does, carries no count."""
    embed = AsyncMock(
        return_value=types.EmbedContentResponse(
            embeddings=[types.ContentEmbedding(values=[0.1]), types.ContentEmbedding(values=[0.2])]
        )
    )
    count_tokens = AsyncMock(return_value=types.CountTokensResponse(total_tokens=7))

    async with _mocked_embedding_models(embed, count_tokens) as provider:
        result = await provider.aembedding(model="gemini-embedding-001", inputs=["hello", "world"])

    assert result.usage.prompt_tokens == 7
    assert result.usage.total_tokens == 7
    assert embed.await_args is not None
    count_tokens.assert_awaited_once()
    assert count_tokens.await_args is not None
    assert count_tokens.await_args.kwargs["model"] == "gemini-embedding-001"
    assert count_tokens.await_args.kwargs["contents"] is embed.await_args.kwargs["contents"]
    assert count_tokens.await_args.kwargs["config"] is None


@pytest.mark.parametrize(
    ("embed_config", "expected_headers"),
    [
        (
            types.EmbedContentConfig(http_options=types.HttpOptions(timeout=1250, headers={"x-route": "any-llm"})),
            {"x-route": "any-llm"},
        ),
        ({"http_options": {"timeout": 1250, "headers": {"x-route": "any-llm"}}}, {"x-route": "any-llm"}),
        (types.EmbedContentConfig(output_dimensionality=2), None),
        ({"output_dimensionality": 2}, None),
        (None, None),
    ],
)
@pytest.mark.asyncio
async def test_gemini_aembedding_counts_tokens_with_the_callers_http_options(
    embed_config: Any, expected_headers: dict[str, str] | None
) -> None:
    """Keep a per-request timeout and headers on the counting request, and nothing else of the embed config."""
    embed = AsyncMock(return_value=types.EmbedContentResponse(embeddings=[types.ContentEmbedding(values=[0.1])]))
    count_tokens = AsyncMock(return_value=types.CountTokensResponse(total_tokens=3))

    async with _mocked_embedding_models(embed, count_tokens) as provider:
        await provider.aembedding(model="gemini-embedding-001", inputs="hello", config=embed_config)

    assert count_tokens.await_args is not None
    config = count_tokens.await_args.kwargs["config"]
    if expected_headers is None:
        assert config is None
    else:
        assert isinstance(config, types.CountTokensConfig)
        assert config.http_options is not None
        assert config.http_options.timeout == 1250
        assert config.http_options.headers == expected_headers


@pytest.mark.asyncio
async def test_gemini_aembedding_reports_zero_when_count_tokens_reports_no_total() -> None:
    """Report zero for a count response that carries no total instead of leaking None into usage."""
    embed = AsyncMock(return_value=types.EmbedContentResponse(embeddings=[types.ContentEmbedding(values=[0.1])]))
    count_tokens = AsyncMock(return_value=types.CountTokensResponse(total_tokens=None))

    async with _mocked_embedding_models(embed, count_tokens) as provider:
        result = await provider.aembedding(model="gemini-embedding-001", inputs="hello")

    assert result.usage.prompt_tokens == 0
    assert result.usage.total_tokens == 0
    count_tokens.assert_awaited_once()


@pytest.mark.asyncio
async def test_gemini_aembedding_does_not_hide_a_count_tokens_failure() -> None:
    """Surface a failed count request: a swallowed one would report a silently wrong zero."""
    embed = AsyncMock(return_value=types.EmbedContentResponse(embeddings=[types.ContentEmbedding(values=[0.1])]))
    count_tokens = AsyncMock(
        side_effect=ClientError(
            400, {"error": {"code": 400, "message": "countTokens unsupported", "status": "INVALID_ARGUMENT"}}
        )
    )

    async with _mocked_embedding_models(embed, count_tokens) as provider:
        with pytest.raises(ClientError, match="countTokens unsupported"):
            await provider.aembedding(model="gemini-embedding-001", inputs="hello")
