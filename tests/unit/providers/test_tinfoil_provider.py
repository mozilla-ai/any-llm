import asyncio
import json
import os
import threading
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest
from openai import AsyncOpenAI

from any_llm import AnyLLM
from any_llm.exceptions import MissingApiKeyError, UnsupportedParameterError
from any_llm.providers.tinfoil import TinfoilProvider
from any_llm.providers.tinfoil.tinfoil import _CALLER_MAX_TOKENS, _label_the_request

ENCLAVE = "router-0.tinfoil.sh"


def _secure_client_mock(http_client: httpx.AsyncClient | None = None) -> MagicMock:
    secure_client = MagicMock()
    secure_client.enclave = ENCLAVE
    secure_client.make_secure_async_http_client.return_value = http_client or httpx.AsyncClient()
    return secure_client


def _attest(provider: Any) -> None:
    """Build the attested client, as the provider's first request would."""
    provider.client  # noqa: B018


def test_default_client_targets_the_discovered_enclave_through_the_attested_http_client() -> None:
    secure_client = _secure_client_mock()
    with patch("any_llm.providers.tinfoil.tinfoil.SecureClient", return_value=secure_client) as secure_cls:
        provider = TinfoilProvider(api_key="test-key")
        _attest(provider)

    secure_cls.assert_called_once_with(base_url=None)
    assert str(provider.client.base_url) == f"https://{ENCLAVE}/v1/"
    assert provider.client.api_key == "test-key"
    assert provider.client._client is secure_client.make_secure_async_http_client.return_value


def test_api_base_is_used_as_the_request_url_and_passed_to_the_verifier() -> None:
    secure_client = _secure_client_mock()
    with patch("any_llm.providers.tinfoil.tinfoil.SecureClient", return_value=secure_client) as secure_cls:
        provider = TinfoilProvider(api_key="test-key", api_base="https://proxy.example.com/v1/")
        _attest(provider)

    secure_cls.assert_called_once_with(base_url="https://proxy.example.com/v1/")
    assert str(provider.client.base_url) == "https://proxy.example.com/v1/"


def test_api_base_is_read_from_the_environment() -> None:
    secure_client = _secure_client_mock()
    with (
        patch.dict(os.environ, {"TINFOIL_API_KEY": "env-key", "TINFOIL_API_BASE": "https://proxy.example.com/v1/"}),
        patch("any_llm.providers.tinfoil.tinfoil.SecureClient", return_value=secure_client) as secure_cls,
    ):
        provider = TinfoilProvider()
        _attest(provider)

    secure_cls.assert_called_once_with(base_url="https://proxy.example.com/v1/")
    assert provider.client.api_key == "env-key"


def test_verification_options_go_to_the_secure_client_and_the_rest_to_openai() -> None:
    secure_client = _secure_client_mock()
    measurement = {"type": "snp", "registers": ["abc"]}
    with patch("any_llm.providers.tinfoil.tinfoil.SecureClient", return_value=secure_client) as secure_cls:
        provider = TinfoilProvider(
            api_key="test-key",
            enclave="inference.tinfoil.sh",
            repo="tinfoilsh/confidential-model-router",
            measurement=measurement,
            transport="tls",
            attestation_bundle_url="https://bundle.example.com",
            user_cache_secret="secret",  # noqa: S106
            max_retries=5,
            default_headers={"X-Test": "1"},
        )
        _attest(provider)

    secure_cls.assert_called_once_with(
        base_url=None,
        enclave="inference.tinfoil.sh",
        repo="tinfoilsh/confidential-model-router",
        measurement=measurement,
        transport="tls",
        attestation_bundle_url="https://bundle.example.com",
        user_cache_secret="secret",  # noqa: S106
    )
    assert provider.client.max_retries == 5
    assert provider.client.default_headers["X-Test"] == "1"


def test_custom_http_client_is_rejected() -> None:
    with (
        patch("any_llm.providers.tinfoil.tinfoil.SecureClient") as secure_cls,
        pytest.raises(UnsupportedParameterError, match="http_client"),
    ):
        TinfoilProvider(api_key="test-key", http_client=httpx.AsyncClient())

    secure_cls.assert_not_called()


def test_missing_api_key_raises_before_contacting_tinfoil() -> None:
    with (
        patch.dict(os.environ, {}, clear=True),
        patch("any_llm.providers.tinfoil.tinfoil.SecureClient") as secure_cls,
        pytest.raises(MissingApiKeyError),
    ):
        TinfoilProvider()

    secure_cls.assert_not_called()


def test_creating_the_provider_contacts_no_enclave() -> None:
    with patch("any_llm.providers.tinfoil.tinfoil.SecureClient") as secure_cls:
        llm = AnyLLM.create("tinfoil", api_key="test-key")

    secure_cls.assert_not_called()
    assert isinstance(llm, TinfoilProvider)
    assert llm.verification_document() is None


@pytest.mark.asyncio
async def test_verification_failure_surfaces_from_the_first_request() -> None:
    llm = AnyLLM.create("tinfoil", api_key="test-key", unified_exceptions=False)
    with (
        patch(
            "any_llm.providers.tinfoil.tinfoil.SecureClient",
            side_effect=ValueError("Failed to fetch router addresses"),
        ),
        pytest.raises(ValueError, match="Failed to fetch router addresses"),
    ):
        await llm.acompletion(model="gpt-oss-120b", messages=[{"role": "user", "content": "Say hi"}])


def _model_list_client(requests: list[httpx.Request]) -> Any:
    """An `AsyncOpenAI` factory whose clients answer a model list from a mock transport."""

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [{"id": "gpt-oss-120b", "object": "model", "created": 1, "owned_by": "tinfoil"}],
            },
        )

    def build(**kwargs: Any) -> AsyncOpenAI:
        http_client: Any = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        return AsyncOpenAI(**kwargs, http_client=http_client)

    return build


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("options", "url"),
    [
        ({}, "https://inference.tinfoil.sh/v1/models"),
        ({"enclave": "router-1.tinfoil.sh"}, "https://router-1.tinfoil.sh/v1/models"),
        ({"api_base": "https://proxy.example.com/v1/"}, "https://proxy.example.com/v1/models"),
    ],
)
async def test_models_are_listed_without_verifying_an_enclave(options: dict[str, Any], url: str) -> None:
    requests: list[httpx.Request] = []
    provider = TinfoilProvider(api_key="test-key", default_headers={"X-Test": "1"}, **options)
    with (
        patch("any_llm.providers.tinfoil.tinfoil.SecureClient") as secure_cls,
        patch("any_llm.providers.tinfoil.tinfoil.AsyncOpenAI", side_effect=_model_list_client(requests)),
    ):
        models = await provider.alist_models()

    secure_cls.assert_not_called()
    assert [model.id for model in models] == ["gpt-oss-120b"]
    assert str(requests[0].url) == url
    assert requests[0].headers["Authorization"] == "Bearer test-key"
    assert requests[0].headers["X-Test"] == "1"
    assert provider.verification_document() is None


@pytest.mark.asyncio
async def test_completion_is_sent_through_the_attested_http_client() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-oss-120b",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}],
            },
        )

    secure_client = _secure_client_mock(httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    with patch("any_llm.providers.tinfoil.tinfoil.SecureClient", return_value=secure_client):
        provider = TinfoilProvider(api_key="test-key")
        _attest(provider)

    response: Any = await provider.acompletion(model="gpt-oss-120b", messages=[{"role": "user", "content": "Say hi"}])

    assert response.choices[0].message.content == "hi"
    assert len(requests) == 1
    assert str(requests[0].url) == f"https://{ENCLAVE}/v1/chat/completions"
    assert requests[0].headers["Authorization"] == "Bearer test-key"
    assert json.loads(requests[0].content)["model"] == "gpt-oss-120b"


def _echo_client(requests: list[httpx.Request]) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-oss-120b",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}],
            },
        )

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


@pytest.mark.asyncio
async def test_completion_names_its_model_in_a_header_for_a_proxy() -> None:
    requests: list[httpx.Request] = []
    secure_client = _secure_client_mock(_echo_client(requests))
    with patch("any_llm.providers.tinfoil.tinfoil.SecureClient", return_value=secure_client):
        provider = TinfoilProvider(api_key="test-key", api_base="https://proxy.example.com/v1/")
        _attest(provider)

    await provider.acompletion(model="gpt-oss-120b", messages=[{"role": "user", "content": "Say hi"}])

    assert requests[0].headers["X-Tinfoil-Model"] == "gpt-oss-120b"


@pytest.mark.asyncio
async def test_a_model_header_the_caller_set_is_kept() -> None:
    requests: list[httpx.Request] = []
    secure_client = _secure_client_mock(_echo_client(requests))
    with patch("any_llm.providers.tinfoil.tinfoil.SecureClient", return_value=secure_client):
        provider = TinfoilProvider(api_key="test-key", default_headers={"X-Tinfoil-Model": "pinned"})
        _attest(provider)

    await provider.acompletion(model="gpt-oss-120b", messages=[{"role": "user", "content": "Say hi"}])

    assert requests[0].headers["X-Tinfoil-Model"] == "pinned"


@pytest.mark.asyncio
@pytest.mark.parametrize("content", [b"", b"not json", b"[1, 2]", b'{"model": 3}', b'{"input": "x"}'])
async def test_a_body_naming_no_model_gets_no_header(content: bytes) -> None:
    request = httpx.Request("POST", "https://proxy.example.com/v1/files", content=content)

    await _label_the_request(request)

    assert "X-Tinfoil-Model" not in request.headers


def test_the_verification_document_is_the_sdks_latest() -> None:
    secure_client = _secure_client_mock()
    first, second = MagicMock(name="first"), MagicMock(name="after a key rotation")
    secure_client.get_verification_document.side_effect = [first, second]
    with patch("any_llm.providers.tinfoil.tinfoil.SecureClient", return_value=secure_client):
        provider = TinfoilProvider(api_key="test-key")
        _attest(provider)

    assert provider.verification_document() is first
    assert provider.verification_document() is second


def test_the_verification_document_is_reachable_from_any_llm_create() -> None:
    secure_client = _secure_client_mock()
    secure_client.get_verification_document.return_value = None
    with patch("any_llm.providers.tinfoil.tinfoil.SecureClient", return_value=secure_client):
        llm = AnyLLM.create("tinfoil", api_key="test-key")
        _attest(llm)

    assert isinstance(llm, TinfoilProvider)
    assert llm.verification_document() is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({"max_tokens": 60}, "60"),
        ({"max_completion_tokens": 200}, "200"),
        ({"max_output_tokens": 300}, "300"),
        ({"max_tokens": 500, "max_completion_tokens": 80}, "80"),
    ],
)
async def test_the_output_limit_is_named_in_a_header_for_a_proxy(fields: dict[str, Any], expected: str) -> None:
    requests: list[httpx.Request] = []
    secure_client = _secure_client_mock(_echo_client(requests))
    with patch("any_llm.providers.tinfoil.tinfoil.SecureClient", return_value=secure_client):
        provider = TinfoilProvider(api_key="test-key", api_base="https://proxy.example.com/v1/")
        _attest(provider)

    await provider.client.post(
        "chat/completions",
        body={"model": "gpt-oss-120b", "messages": [], **fields},
        cast_to=httpx.Response,
    )

    assert requests[0].headers["X-Tinfoil-Max-Output-Tokens"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [None, 0, -5, True, "60", 1.5])
async def test_no_usable_output_limit_sends_no_header(limit: object) -> None:
    body = {"model": "gpt-oss-120b"} if limit is None else {"model": "gpt-oss-120b", "max_tokens": limit}
    request = httpx.Request("POST", "https://proxy.example.com/v1/chat/completions", json=body)

    await _label_the_request(request)

    assert "X-Tinfoil-Max-Output-Tokens" not in request.headers


@pytest.mark.asyncio
async def test_an_output_limit_header_the_caller_set_is_kept() -> None:
    request = httpx.Request(
        "POST",
        "https://proxy.example.com/v1/chat/completions",
        json={"model": "gpt-oss-120b", "max_tokens": 900},
        headers={"X-Tinfoil-Max-Output-Tokens": "50"},
    )

    await _label_the_request(request)

    assert request.headers["X-Tinfoil-Max-Output-Tokens"] == "50"


@pytest.mark.asyncio
async def test_a_streamed_body_is_sent_unlabelled() -> None:
    request = httpx.Request(
        "POST", "https://proxy.example.com/v1/files", files={"file": ("a.jsonl", b"{}")}, data={"purpose": "batch"}
    )

    await _label_the_request(request)

    assert "X-Tinfoil-Model" not in request.headers


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["modèle", "line\nbreak", "a\r\nX-Evil: 1"])
async def test_a_model_name_no_header_can_carry_is_left_to_the_body(model: str) -> None:
    request = httpx.Request("POST", "https://proxy.example.com/v1/chat/completions", json={"model": model})

    await _label_the_request(request)

    assert "X-Tinfoil-Model" not in request.headers


@pytest.mark.asyncio
async def test_the_output_limit_header_names_the_smallest_limit_a_caller_set() -> None:
    """The conversion drops max_tokens when both limits are set, so the header is set before it."""
    requests: list[httpx.Request] = []
    secure_client = _secure_client_mock(_echo_client(requests))
    with patch("any_llm.providers.tinfoil.tinfoil.SecureClient", return_value=secure_client):
        provider = TinfoilProvider(api_key="test-key", api_base="https://proxy.example.com/v1/")
        _attest(provider)

    await provider.acompletion(
        model="gpt-oss-120b",
        messages=[{"role": "user", "content": "Say hi"}],
        max_tokens=60,
        max_completion_tokens=200,
    )

    assert requests[0].headers["X-Tinfoil-Max-Output-Tokens"] == "60"


@pytest.mark.asyncio
async def test_an_output_limit_header_the_caller_passed_is_kept() -> None:
    requests: list[httpx.Request] = []
    secure_client = _secure_client_mock(_echo_client(requests))
    with patch("any_llm.providers.tinfoil.tinfoil.SecureClient", return_value=secure_client):
        provider = TinfoilProvider(api_key="test-key", api_base="https://proxy.example.com/v1/")
        _attest(provider)

    await provider.acompletion(
        model="gpt-oss-120b",
        messages=[{"role": "user", "content": "Say hi"}],
        max_tokens=60,
        extra_headers={"X-Tinfoil-Max-Output-Tokens": "50"},
    )

    assert requests[0].headers["X-Tinfoil-Max-Output-Tokens"] == "50"


@pytest.mark.asyncio
async def test_an_output_limit_header_the_caller_defaulted_is_kept() -> None:
    requests: list[httpx.Request] = []
    secure_client = _secure_client_mock(_echo_client(requests))
    with patch("any_llm.providers.tinfoil.tinfoil.SecureClient", return_value=secure_client):
        provider = TinfoilProvider(
            api_key="test-key",
            api_base="https://proxy.example.com/v1/",
            default_headers={"X-Tinfoil-Max-Output-Tokens": "50"},
        )
        _attest(provider)

    await provider.acompletion(
        model="gpt-oss-120b",
        messages=[{"role": "user", "content": "Say hi"}],
        max_tokens=60,
        max_completion_tokens=200,
    )

    assert requests[0].headers["X-Tinfoil-Max-Output-Tokens"] == "50"


@pytest.mark.asyncio
async def test_an_output_limit_header_the_caller_passed_in_another_case_is_kept() -> None:
    requests: list[httpx.Request] = []
    secure_client = _secure_client_mock(_echo_client(requests))
    with patch("any_llm.providers.tinfoil.tinfoil.SecureClient", return_value=secure_client):
        provider = TinfoilProvider(api_key="test-key", api_base="https://proxy.example.com/v1/")
        _attest(provider)

    await provider.acompletion(
        model="gpt-oss-120b",
        messages=[{"role": "user", "content": "Say hi"}],
        max_tokens=60,
        extra_headers={"x-tinfoil-max-output-tokens": "50"},
    )

    assert requests[0].headers["X-Tinfoil-Max-Output-Tokens"] == "50"


@pytest.mark.asyncio
async def test_an_output_limit_in_extra_body_is_named_too() -> None:
    requests: list[httpx.Request] = []
    secure_client = _secure_client_mock(_echo_client(requests))
    with patch("any_llm.providers.tinfoil.tinfoil.SecureClient", return_value=secure_client):
        provider = TinfoilProvider(api_key="test-key", api_base="https://proxy.example.com/v1/")
        _attest(provider)

    await provider.acompletion(
        model="gpt-oss-120b",
        messages=[{"role": "user", "content": "Say hi"}],
        max_tokens=60,
        extra_body={"max_completion_tokens": 30},
    )

    assert json.loads(requests[0].content)["max_completion_tokens"] == 30
    assert requests[0].headers["X-Tinfoil-Max-Output-Tokens"] == "30"


@pytest.mark.asyncio
async def test_a_completion_without_a_limit_does_not_reuse_the_previous_one() -> None:
    requests: list[httpx.Request] = []
    secure_client = _secure_client_mock(_echo_client(requests))
    with patch("any_llm.providers.tinfoil.tinfoil.SecureClient", return_value=secure_client):
        provider = TinfoilProvider(api_key="test-key", api_base="https://proxy.example.com/v1/")
        _attest(provider)

    await provider.acompletion(
        model="gpt-oss-120b",
        messages=[{"role": "user", "content": "Say hi"}],
        max_tokens=60,
        max_completion_tokens=200,
    )
    await provider.acompletion(model="gpt-oss-120b", messages=[{"role": "user", "content": "Say hi"}])

    assert requests[0].headers["X-Tinfoil-Max-Output-Tokens"] == "60"
    assert "X-Tinfoil-Max-Output-Tokens" not in requests[1].headers


@pytest.mark.asyncio
async def test_a_limit_carried_past_the_conversion_does_not_label_another_request() -> None:
    _CALLER_MAX_TOKENS.set(60)
    request = httpx.Request(
        "POST", "https://proxy.example.com/v1/embeddings", json={"model": "gpt-oss-120b", "input": "hi"}
    )

    await _label_the_request(request)

    assert "X-Tinfoil-Max-Output-Tokens" not in request.headers


@pytest.mark.asyncio
async def test_the_first_request_verifies_off_the_event_loop() -> None:
    requests: list[httpx.Request] = []
    secure_client = _secure_client_mock(_echo_client(requests))
    threads: list[threading.Thread] = []

    def verify(**_: Any) -> MagicMock:
        threads.append(threading.current_thread())
        return secure_client

    provider = TinfoilProvider(api_key="test-key")
    with patch("any_llm.providers.tinfoil.tinfoil.SecureClient", side_effect=verify):
        await provider.acompletion(model="gpt-oss-120b", messages=[{"role": "user", "content": "Say hi"}])

    assert threads
    assert threads[0] is not threading.main_thread()
    assert len(requests) == 1


@pytest.mark.asyncio
async def test_concurrent_first_requests_verify_once() -> None:
    requests: list[httpx.Request] = []
    secure_client = _secure_client_mock(_echo_client(requests))
    provider = TinfoilProvider(api_key="test-key")
    with patch("any_llm.providers.tinfoil.tinfoil.SecureClient", return_value=secure_client) as secure_cls:
        await asyncio.gather(
            *(
                provider.acompletion(model="gpt-oss-120b", messages=[{"role": "user", "content": "Say hi"}])
                for _ in range(3)
            )
        )

    secure_cls.assert_called_once()
    assert len(requests) == 3


def test_a_replaced_client_carries_no_verification_document() -> None:
    secure_client = _secure_client_mock()
    with patch("any_llm.providers.tinfoil.tinfoil.SecureClient", return_value=secure_client):
        provider = TinfoilProvider(api_key="test-key")
        _attest(provider)
    replacement = AsyncOpenAI(api_key="test-key")

    provider.client = replacement

    assert provider.client is replacement
    assert provider.verification_document() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("call", ["responses", "embedding"])
async def test_responses_and_embeddings_verify_before_they_are_sent(call: str) -> None:
    async def sent(*_: Any, **__: Any) -> str:
        return "sent"

    provider = TinfoilProvider(api_key="test-key")
    with (
        patch("any_llm.providers.tinfoil.tinfoil.SecureClient", return_value=_secure_client_mock()) as secure_cls,
        patch(f"any_llm.providers.openai.base.BaseOpenAIProvider._a{call}", side_effect=sent),
    ):
        args = (MagicMock(),) if call == "responses" else ("nomic-embed-text", "Plato")
        result = await getattr(provider, f"_a{call}")(*args)

    secure_cls.assert_called_once()
    assert result == "sent"
