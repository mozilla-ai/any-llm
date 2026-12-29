import asyncio
import base64
import concurrent.futures
import hashlib
import json
import sys
import threading
import time
from collections.abc import Callable, Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from typing_extensions import override

from any_llm import AnyLLM
from any_llm.constants import LLMProvider, ProviderTier, get_provider_tier
from any_llm.exceptions import MissingApiKeyError, ModelNotFoundError, ProviderError, UnsupportedParameterError
from any_llm.providers.trustedrouter import (
    AttestationPolicy,
    AttestationVerificationError,
    GatewayAttestation,
    TrustedrouterProvider,
)
from any_llm.providers.trustedrouter import attestation as attestation_module
from any_llm.providers.trustedrouter.attestation import (
    DEFAULT_ATTESTATION_AUDIENCE,
    DEFAULT_TRUST_RELEASE_URL,
    GCP_ISSUER,
    GCP_JWKS_URI,
    policy_from_trust_release,
    verify_attestation_jwt,
    verify_gateway_attestation,
)
from any_llm.providers.trustedrouter.utils import _convert_models_list, merge_min_privacy, normalize_min_privacy
from any_llm.types.completion import CompletionParams
from any_llm.types.model import Model

IMAGE_DIGEST = "sha256:fe0c91d70b77f129cb4c08cd1a760eefa0a1ea6e3c678e81b3b94c68070a0add"
IMAGE_REFERENCE = "us-central1-docker.pkg.dev/quill-cloud-proxy/quill/enclave-multi:gcp-release-7cf7e348"
SAMPLE_RELEASE: dict[str, Any] = {
    "accepted_image_digests": [IMAGE_DIGEST],
    "accepted_image_references": [IMAGE_REFERENCE],
    "attestation_audience": DEFAULT_ATTESTATION_AUDIENCE,
    "attestation_issuer": GCP_ISSUER,
    "image_digest": IMAGE_DIGEST,
    "image_reference": IMAGE_REFERENCE,
    "platform": "gcp-confidential-space",
}


def _b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _int_to_b64url(value: int) -> str:
    length = (value.bit_length() + 7) // 8
    return _b64url(value.to_bytes(length, "big"))


def _generate_rsa_jwk(kid: str = "test-kid-1") -> tuple[rsa.RSAPrivateKey, dict[str, Any]]:
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    numbers = private_key.public_key().public_numbers()
    jwks = {
        "keys": [
            {
                "kty": "RSA",
                "alg": "RS256",
                "kid": kid,
                "n": _int_to_b64url(numbers.n),
                "e": _int_to_b64url(numbers.e),
            }
        ]
    }
    return private_key, jwks


def _sign_jwt(
    private_key: rsa.RSAPrivateKey,
    claims: dict[str, Any],
    *,
    header: dict[str, Any] | None = None,
) -> bytes:
    jwt_header = header or {"alg": "RS256", "kid": "test-kid-1", "typ": "JWT"}
    h_b64 = _b64url(json.dumps(jwt_header, separators=(",", ":")).encode("utf-8"))
    p_b64 = _b64url(json.dumps(claims, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{h_b64}.{p_b64}".encode("ascii")
    signature = private_key.sign(signing_input, padding.PKCS1v15(), hashes.SHA256())
    return f"{h_b64}.{p_b64}.{_b64url(signature)}".encode("ascii")


def _valid_claims(
    *,
    nonce: str,
    cert_sha256: str | None = None,
    now: int | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    current = int(time.time()) if now is None else now
    eat_nonce = [nonce]
    if cert_sha256 is not None:
        eat_nonce.insert(0, cert_sha256)
    claims: dict[str, Any] = {
        "iss": GCP_ISSUER,
        "aud": DEFAULT_ATTESTATION_AUDIENCE,
        "iat": current - 10,
        "nbf": current - 10,
        "exp": current + 3600,
        "eat_nonce": eat_nonce,
        "secboot": True,
        "hwmodel": "GCP_INTEL_TDX",
        "swname": "CONFIDENTIAL_SPACE",
        "dbgstat": "disabled-since-boot",
        "submods": {
            "container": {
                "image_digest": IMAGE_DIGEST,
                "image_reference": IMAGE_REFERENCE,
            }
        },
    }
    claims.update(overrides)
    return claims


def _mock_provider(
    handler: Callable[[httpx.Request], httpx.Response],
    **kwargs: Any,
) -> TrustedrouterProvider:
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return TrustedrouterProvider(api_key="sk-tr-test", http_client=http_client, **kwargs)


def _make_trustedrouter_model(**overrides: object) -> Model:
    defaults: dict[str, object] = {
        "id": "trustedrouter/auto",
        "name": "TrustedRouter Auto",
        "created": 0,
        "object": None,
        "owned_by": None,
        "trustedrouter": {
            "provider": "trustedrouter",
            "aliases": ["nyte/auto"],
            "configuration_hidden": False,
            "internal_only": False,
            "synthetic_monitor": False,
            "supports_chat": True,
            "supports_responses": True,
            "supports_embeddings": False,
        },
    }
    defaults.update(overrides)
    return Model.model_construct(**defaults)  # type: ignore[arg-type]


# ---- metadata, registration, config ----


def test_provider_metadata_and_registration() -> None:
    provider = TrustedrouterProvider(api_key="sk-tr-test")
    assert provider.PROVIDER_NAME == "trustedrouter"
    assert provider.API_BASE == "https://api.trustedrouter.com/v1"
    assert provider.ENV_API_KEY_NAME == "TRUSTEDROUTER_API_KEY"
    assert provider.ENV_API_BASE_NAME == "TRUSTEDROUTER_API_BASE"
    assert provider.PROVIDER_DOCUMENTATION_URL == "https://trustedrouter.com/docs"
    assert provider.attestation is None
    assert AnyLLM.get_provider_class("trustedrouter") is TrustedrouterProvider
    assert "trustedrouter" in AnyLLM.get_supported_providers()
    assert LLMProvider("trustedrouter") is LLMProvider.TRUSTEDROUTER
    assert get_provider_tier("trustedrouter") is ProviderTier.COMMUNITY
    assert AnyLLM.split_model_provider("trustedrouter:trustedrouter/auto") == (
        LLMProvider.TRUSTEDROUTER,
        "trustedrouter/auto",
    )


def test_capability_flags() -> None:
    assert TrustedrouterProvider.SUPPORTS_COMPLETION
    assert TrustedrouterProvider.SUPPORTS_COMPLETION_STREAMING
    assert TrustedrouterProvider.SUPPORTS_COMPLETION_REASONING
    assert TrustedrouterProvider.SUPPORTS_COMPLETION_IMAGE
    assert TrustedrouterProvider.SUPPORTS_RESPONSES
    assert TrustedrouterProvider.SUPPORTS_EMBEDDING
    assert TrustedrouterProvider.SUPPORTS_LIST_MODELS
    assert not TrustedrouterProvider.SUPPORTS_COMPLETION_PDF
    assert not TrustedrouterProvider.SUPPORTS_COMPLETION_N
    assert not TrustedrouterProvider.SUPPORTS_MODERATION
    assert not TrustedrouterProvider.SUPPORTS_BATCH
    assert not TrustedrouterProvider.SUPPORTS_IMAGE_GENERATION
    assert not TrustedrouterProvider.SUPPORTS_RERANK


def test_missing_api_key_raises_before_attestation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TRUSTEDROUTER_API_KEY", raising=False)
    with (
        patch("any_llm.providers.trustedrouter.trustedrouter.verify_gateway_attestation") as mock_verify,
        pytest.raises(MissingApiKeyError),
    ):
        TrustedrouterProvider(verify_attestation=True)
    mock_verify.assert_not_called()


def test_api_key_and_base_from_env_and_explicit_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRUSTEDROUTER_API_KEY", "env-key")
    monkeypatch.setenv("TRUSTEDROUTER_API_BASE", "https://eu.trustedrouter.example/v1")

    from_env = TrustedrouterProvider()
    assert from_env.client.api_key == "env-key"
    assert str(from_env.client.base_url).rstrip("/") == "https://eu.trustedrouter.example/v1"

    explicit = TrustedrouterProvider(api_key="explicit-key", api_base="https://explicit.example/v1", max_retries=0)
    assert explicit.client.api_key == "explicit-key"
    assert str(explicit.client.base_url).rstrip("/") == "https://explicit.example/v1"
    assert explicit.client.max_retries == 0


def test_api_base_defaults_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TRUSTEDROUTER_API_BASE", raising=False)
    provider = TrustedrouterProvider(api_key="sk-tr-test")
    assert str(provider.client.base_url).rstrip("/") == "https://api.trustedrouter.com/v1"


# ---- model listing & filtering ----


def test_convert_models_list_filters_hidden_internal_and_synthetic_entries() -> None:
    raw = SimpleNamespace(
        data=[
            _make_trustedrouter_model(id="trustedrouter/auto"),
            _make_trustedrouter_model(
                id="openai/text-embedding-3-small",
                created=None,
                trustedrouter={
                    "provider": "openai",
                    "configuration_hidden": False,
                    "internal_only": False,
                    "synthetic_monitor": False,
                    "supports_embeddings": True,
                },
            ),
            _make_trustedrouter_model(
                id="trustedrouter/athena-1.0",
                trustedrouter={"provider": "trustedrouter", "configuration_hidden": True},
            ),
            _make_trustedrouter_model(
                id="trustedrouter/internal-eval",
                trustedrouter={"provider": "trustedrouter", "internal_only": True},
            ),
            _make_trustedrouter_model(
                id="trustedrouter/canary-probe",
                trustedrouter={"provider": "trustedrouter", "synthetic_monitor": True},
            ),
            {"id": "plain/model", "created": 123},
            SimpleNamespace(id="ns/model", created=456, object=None, owned_by=None),
        ]
    )

    models = _convert_models_list(raw)
    assert [m.id for m in models] == [
        "trustedrouter/auto",
        "openai/text-embedding-3-small",
        "plain/model",
        "ns/model",
    ]
    assert models[0].object == "model"
    assert models[0].owned_by == "trustedrouter"
    assert models[0].model_extra is not None
    assert models[0].model_extra["trustedrouter"]["aliases"] == ["nyte/auto"]

    assert models[1].owned_by == "openai"
    assert models[1].created == 0

    assert models[2].owned_by == "trustedrouter"
    assert models[3].owned_by == "trustedrouter"

    # Round-trip JSON serialization must succeed for every normalized model.
    for model in models:
        restored = Model.model_validate_json(model.model_dump_json())
        assert restored.id == model.id
        assert restored.object == "model"


@pytest.mark.asyncio
async def test_alist_models_through_http_client() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "trustedrouter/auto",
                        "name": "TrustedRouter Auto",
                        "created": 0,
                        "trustedrouter": {
                            "provider": "trustedrouter",
                            "aliases": ["nyte/auto"],
                            "configuration_hidden": False,
                            "internal_only": False,
                            "synthetic_monitor": False,
                        },
                    },
                    {
                        "id": "trustedrouter/hidden-route",
                        "created": 0,
                        "trustedrouter": {"provider": "trustedrouter", "configuration_hidden": True},
                    },
                ]
            },
        )

    provider = _mock_provider(handler)
    models = await provider.alist_models()

    assert len(requests) == 1
    assert str(requests[0].url) == "https://api.trustedrouter.com/v1/models"
    assert [m.id for m in models] == ["trustedrouter/auto"]
    assert models[0].object == "model"
    assert models[0].owned_by == "trustedrouter"


# ---- completions, streaming, responses, embeddings, min_privacy ----


@pytest.mark.asyncio
async def test_completion_streaming_responses_and_embeddings_with_min_privacy() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        path = request.url.path
        if path.endswith("/chat/completions"):
            body = json.loads(request.content)
            if body.get("stream"):
                sse = (
                    'data: {"id":"chatcmpl-s1","object":"chat.completion.chunk","created":1,'
                    '"model":"trustedrouter/auto","choices":[{"index":0,"delta":{"role":"assistant",'
                    '"reasoning_content":"step 1","content":"hi"},"finish_reason":null}]}\n\n'
                    'data: {"id":"chatcmpl-s1","object":"chat.completion.chunk","created":1,'
                    '"model":"trustedrouter/auto","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
                    "data: [DONE]\n\n"
                )
                return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "trustedrouter/auto",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "hello",
                                "reasoning_content": "thought",
                            },
                        }
                    ],
                },
            )
        if path.endswith("/responses"):
            return httpx.Response(
                200,
                json={
                    "id": "resp-1",
                    "object": "response",
                    "created_at": 1,
                    "status": "completed",
                    "model": "trustedrouter/auto",
                    "output": [
                        {
                            "id": "msg-1",
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [{"type": "output_text", "text": "Paris", "annotations": []}],
                        }
                    ],
                    "parallel_tool_calls": False,
                    "tool_choice": "auto",
                    "tools": [],
                },
            )
        if path.endswith("/embeddings"):
            return httpx.Response(
                200,
                json={
                    "object": "list",
                    "model": "openai/text-embedding-3-small",
                    "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
                    "usage": {"prompt_tokens": 2, "total_tokens": 2},
                },
            )
        return httpx.Response(404)

    provider = _mock_provider(handler, min_privacy="ZDR")

    # 1. Non-streaming completion inherits default min_privacy="zdr" and normalizes reasoning.
    completion_resp: Any = await provider.acompletion(
        model="trustedrouter/auto",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe"},
                    {"type": "image_url", "image_url": {"url": "https://example.com/img.png"}},
                ],
            }
        ],
    )
    assert completion_resp.choices[0].message.content == "hello"
    assert completion_resp.choices[0].message.reasoning.content == "thought"
    assert json.loads(requests[0].content)["provider"] == {"min_privacy": "zdr"}
    assert requests[0].headers["authorization"] == "Bearer sk-tr-test"

    # 2. Streaming completion with per-request min_privacy="e2e" overriding instance default,
    # sent in the canonical form that the Confidential hostname requires.
    caller_extra: dict[str, Any] = {"provider": {"allow_fallbacks": False}, "user_tag": "legal"}
    stream: Any = await provider.acompletion(
        model="trustedrouter/auto",
        messages=[{"role": "user", "content": "Stream"}],
        stream=True,
        min_privacy="e2e",
        extra_body=caller_extra,
    )
    chunks = [chunk async for chunk in stream]
    assert chunks[0].choices[0].delta.content == "hi"
    assert chunks[0].choices[0].delta.reasoning.content == "step 1"
    stream_body = json.loads(requests[1].content)
    assert stream_body["provider"] == {"allow_fallbacks": False, "min_privacy": "confidential"}
    assert stream_body["user_tag"] == "legal"
    # Caller dict must not be mutated.
    assert caller_extra == {"provider": {"allow_fallbacks": False}, "user_tag": "legal"}

    # 3. Responses API respects explicit extra_body["provider"]["min_privacy"] over instance default.
    resp: Any = await provider.aresponses(
        "trustedrouter/auto",
        "Capital of France?",
        extra_body={"provider": {"min_privacy": "confidential"}},
    )
    assert resp.id == "resp-1"
    assert json.loads(requests[2].content)["provider"] == {"min_privacy": "confidential"}

    # 4. Embeddings API inherits default min_privacy="zdr".
    emb = await provider.aembedding("openai/text-embedding-3-small", "hello")
    assert emb.data[0].embedding == [0.1, 0.2]
    assert json.loads(requests[3].content)["provider"] == {"min_privacy": "zdr"}

    # 5. Explicit nested min_privacy=None does not suppress the configured default across APIs.
    null_extra: dict[str, Any] = {"provider": {"min_privacy": None, "allow_fallbacks": False}}
    await provider.acompletion(
        model="trustedrouter/auto",
        messages=[{"role": "user", "content": "hi"}],
        extra_body=null_extra,
    )
    assert json.loads(requests[4].content)["provider"] == {"min_privacy": "zdr", "allow_fallbacks": False}
    assert null_extra == {"provider": {"min_privacy": None, "allow_fallbacks": False}}

    await provider.aresponses("trustedrouter/auto", "hi", extra_body={"provider": {"min_privacy": None}})
    assert json.loads(requests[5].content)["provider"] == {"min_privacy": "zdr"}

    await provider.aembedding("openai/text-embedding-3-small", "hi", extra_body={"provider": {"min_privacy": None}})
    assert json.loads(requests[6].content)["provider"] == {"min_privacy": "zdr"}


def test_merge_min_privacy_replaces_null_nested_tier_with_default() -> None:
    caller_extra: dict[str, Any] = {"provider": {"min_privacy": None, "allow_fallbacks": False}}
    kwargs: dict[str, Any] = {"extra_body": caller_extra}
    merge_min_privacy(kwargs, min_privacy=None, default_min_privacy="confidential")
    assert kwargs["extra_body"] == {"provider": {"min_privacy": "confidential", "allow_fallbacks": False}}
    assert caller_extra == {"provider": {"min_privacy": None, "allow_fallbacks": False}}

    # Valid nested tier still wins over instance default and is sent as given.
    kwargs_valid: dict[str, Any] = {"extra_body": {"provider": {"min_privacy": "e2e"}}}
    merge_min_privacy(kwargs_valid, min_privacy=None, default_min_privacy="zdr")
    assert kwargs_valid["extra_body"] == {"provider": {"min_privacy": "e2e"}}

    # Explicit per-request min_privacy overrides nested None.
    kwargs_explicit: dict[str, Any] = {"extra_body": {"provider": {"min_privacy": None}}}
    merge_min_privacy(kwargs_explicit, min_privacy="e2ee", default_min_privacy="zdr")
    assert kwargs_explicit["extra_body"] == {"provider": {"min_privacy": "confidential"}}


def test_convert_completion_params_handles_min_privacy_and_validation() -> None:
    params = CompletionParams(model_id="trustedrouter/auto", messages=[{"role": "user", "content": "hi"}])

    plain = TrustedrouterProvider._convert_completion_params(params)
    assert "extra_body" not in plain

    with_privacy = TrustedrouterProvider._convert_completion_params(params, min_privacy="confidential")
    assert with_privacy["extra_body"] == {"provider": {"min_privacy": "confidential"}}

    assert normalize_min_privacy(" E2EE ") == "confidential"
    assert normalize_min_privacy("e2e") == "confidential"
    assert normalize_min_privacy("Trusted") == "trusted"
    with pytest.raises(ValueError, match="unsupported min_privacy"):
        normalize_min_privacy("invalid-tier")
    with pytest.raises(ValueError, match="min_privacy must be one of"):
        normalize_min_privacy(123)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="extra_body must be a mapping"):
        TrustedrouterProvider._convert_completion_params(params, min_privacy="zdr", extra_body="bad")
    with pytest.raises(ValueError, match="extra_body\\['provider'\\] must be a mapping"):
        TrustedrouterProvider._convert_completion_params(params, min_privacy="zdr", extra_body={"provider": "bad"})


@pytest.mark.asyncio
async def test_unsupported_n_raises() -> None:
    provider = TrustedrouterProvider(api_key="sk-tr-test")
    with pytest.raises(UnsupportedParameterError, match="n"):
        await provider.acompletion(model="trustedrouter/auto", messages=[{"role": "user", "content": "hi"}], n=2)


# ---- Confidential Space attestation verification ----


def test_policy_from_trust_release_and_failures() -> None:
    policy = policy_from_trust_release(SAMPLE_RELEASE)
    assert policy.gcp_audience == DEFAULT_ATTESTATION_AUDIENCE
    assert policy.expected_image_digests == (IMAGE_DIGEST,)
    assert policy.expected_image_references == (IMAGE_REFERENCE,)
    assert policy.pins_image_identity

    fallback = policy_from_trust_release({"image_digest": IMAGE_DIGEST, "image_reference": IMAGE_REFERENCE})
    assert fallback.expected_image_digests == (IMAGE_DIGEST,)
    assert fallback.expected_image_references == (IMAGE_REFERENCE,)

    with pytest.raises(AttestationVerificationError, match="JSON object"):
        policy_from_trust_release("not-a-dict")  # type: ignore[arg-type]
    with pytest.raises(AttestationVerificationError, match="pins no image identity"):
        policy_from_trust_release({"attestation_audience": "quill-cloud"})
    with pytest.raises(AttestationVerificationError, match="string or null"):
        policy_from_trust_release({"image_digest": 123})
    with pytest.raises(AttestationVerificationError, match="array of non-empty strings"):
        policy_from_trust_release({"accepted_image_digests": [""]})


def test_verify_attestation_jwt_valid_document_and_tls_cert_binding() -> None:
    private_key, jwks = _generate_rsa_jwk()
    policy = policy_from_trust_release(SAMPLE_RELEASE)
    nonce = "a" * 64
    cert_der = b"fake-der-leaf-certificate"
    cert_sha = hashlib.sha256(cert_der).hexdigest()

    token = _sign_jwt(private_key, _valid_claims(nonce=nonce, cert_sha256=cert_sha))

    # Document-only mode (no TLS cert supplied).
    doc_result = verify_attestation_jwt(token, policy=policy, nonce_hex=nonce, jwks=jwks)
    assert isinstance(doc_result, GatewayAttestation)
    assert doc_result.binding == "none"
    assert doc_result.cert_sha256 is None
    assert doc_result.hwmodel == "GCP_INTEL_TDX"
    assert doc_result.image_digest == IMAGE_DIGEST
    assert doc_result.image_reference == IMAGE_REFERENCE
    assert doc_result.nonce == nonce

    # Live TLS leaf cert binding mode.
    bound_result = verify_attestation_jwt(
        token,
        policy=policy_from_trust_release(SAMPLE_RELEASE, cert_sha256=cert_sha),
        nonce_hex=nonce,
        jwks=jwks,
        tls_cert_der=cert_der,
    )
    assert bound_result.binding == "tls-cert"
    assert bound_result.cert_sha256 == cert_sha

    # Policy expected_cert_sha256 verified via labelled claim without tls_cert_der.
    labelled_token = _sign_jwt(
        private_key,
        _valid_claims(nonce=nonce, tls_cert_sha256=cert_sha, aud=[DEFAULT_ATTESTATION_AUDIENCE]),
    )
    pinned_result = verify_attestation_jwt(
        labelled_token,
        policy=policy_from_trust_release(SAMPLE_RELEASE, cert_sha256=cert_sha),
        nonce_hex=nonce,
        jwks=jwks,
    )
    assert pinned_result.binding == "none"
    assert pinned_result.cert_sha256 == cert_sha


def test_verify_attestation_jwt_rejects_invalid_tokens_and_claims() -> None:
    private_key, jwks = _generate_rsa_jwk()
    other_key, _ = _generate_rsa_jwk(kid="test-kid-1")
    policy = policy_from_trust_release(SAMPLE_RELEASE)
    nonce = "b" * 64
    now = 1_800_000_000

    # Policy without image pins fails closed.
    with pytest.raises(AttestationVerificationError, match="pin at least one"):
        verify_attestation_jwt(b"a.b.c", policy=AttestationPolicy(), nonce_hex=nonce, jwks=jwks)

    # Empty nonce fails closed.
    with pytest.raises(AttestationVerificationError, match="non-empty challenge nonce"):
        verify_attestation_jwt(b"a.b.c", policy=policy, nonce_hex="", jwks=jwks)

    # Malformed JWTs & header/JWK errors.
    with pytest.raises(AttestationVerificationError, match="3 JWT segments"):
        verify_attestation_jwt(b"not-a-jwt", policy=policy, nonce_hex=nonce, jwks=jwks)
    with pytest.raises(AttestationVerificationError, match="invalid JWT encoding"):
        verify_attestation_jwt(b"!!!.!!!.!!!", policy=policy, nonce_hex=nonce, jwks=jwks)
    with pytest.raises(AttestationVerificationError, match="JSON objects"):
        verify_attestation_jwt(
            f"{_b64url(b'[]')}.{_b64url(b'{}')}.{_b64url(b'x')}".encode(),
            policy=policy,
            nonce_hex=nonce,
            jwks=jwks,
        )

    bad_alg = _sign_jwt(private_key, _valid_claims(nonce=nonce, now=now), header={"alg": "HS256", "kid": "test-kid-1"})
    with pytest.raises(AttestationVerificationError, match="unsupported JWT alg"):
        verify_attestation_jwt(bad_alg, policy=policy, nonce_hex=nonce, jwks=jwks, now=now)

    crit_ext = _sign_jwt(
        private_key,
        _valid_claims(nonce=nonce, now=now),
        header={"alg": "RS256", "kid": "test-kid-1", "crit": ["b64"], "b64": True},
    )
    with pytest.raises(AttestationVerificationError, match="critical header"):
        verify_attestation_jwt(crit_ext, policy=policy, nonce_hex=nonce, jwks=jwks, now=now)

    crit_empty = _sign_jwt(
        private_key,
        _valid_claims(nonce=nonce, now=now),
        header={"alg": "RS256", "kid": "test-kid-1", "crit": []},
    )
    with pytest.raises(AttestationVerificationError, match="critical header"):
        verify_attestation_jwt(crit_empty, policy=policy, nonce_hex=nonce, jwks=jwks, now=now)

    no_kid = _sign_jwt(private_key, _valid_claims(nonce=nonce, now=now), header={"alg": "RS256", "kid": ""})
    with pytest.raises(AttestationVerificationError, match="JWT kid"):
        verify_attestation_jwt(no_kid, policy=policy, nonce_hex=nonce, jwks=jwks, now=now)

    good_token = _sign_jwt(private_key, _valid_claims(nonce=nonce, now=now))
    with pytest.raises(AttestationVerificationError, match="JWKS must be a JSON object"):
        verify_attestation_jwt(good_token, policy=policy, nonce_hex=nonce, jwks="bad", now=now)  # type: ignore[arg-type]
    with pytest.raises(AttestationVerificationError, match="JWKS keys"):
        verify_attestation_jwt(good_token, policy=policy, nonce_hex=nonce, jwks={"keys": "bad"}, now=now)
    with pytest.raises(AttestationVerificationError, match="no JWK with kid"):
        verify_attestation_jwt(good_token, policy=policy, nonce_hex=nonce, jwks={"keys": []}, now=now)
    with pytest.raises(AttestationVerificationError, match="expected RSA key"):
        verify_attestation_jwt(
            good_token,
            policy=policy,
            nonce_hex=nonce,
            jwks={"keys": [{"kid": "test-kid-1", "kty": "EC"}]},
            now=now,
        )
    with pytest.raises(AttestationVerificationError, match="JWK n and e"):
        verify_attestation_jwt(
            good_token,
            policy=policy,
            nonce_hex=nonce,
            jwks={"keys": [{"kid": "test-kid-1", "kty": "RSA"}]},
            now=now,
        )
    with pytest.raises(AttestationVerificationError, match="malformed RSA JWK"):
        verify_attestation_jwt(
            good_token,
            policy=policy,
            nonce_hex=nonce,
            jwks={"keys": [{"kid": "test-kid-1", "kty": "RSA", "n": "AA", "e": "AA"}]},
            now=now,
        )

    wrong_sig = _sign_jwt(other_key, _valid_claims(nonce=nonce, now=now))
    with pytest.raises(AttestationVerificationError, match="signature verification failed"):
        verify_attestation_jwt(wrong_sig, policy=policy, nonce_hex=nonce, jwks=jwks, now=now)

    # Claim mismatches.
    bad_claim_cases: list[tuple[dict[str, Any], str]] = [
        ({"exp": "not-an-int"}, "valid integer exp"),
        ({"exp": now - 1}, "JWT expired"),
        ({"nbf": "bad"}, "nbf must be an integer"),
        ({"nbf": now + 120}, "not valid until"),
        ({"iss": "https://evil.example"}, "unexpected JWT issuer"),
        ({"aud": 123}, "JWT aud must be"),
        ({"aud": "wrong-aud"}, "not in JWT aud"),
        ({"dbgstat": "enabled"}, "disabled-since-boot"),
        ({"swname": "OTHER"}, "CONFIDENTIAL_SPACE"),
        ({"secboot": False}, "Secure Boot"),
        ({"hwmodel": "UNKNOWN_HW"}, "unsupported confidential hardware"),
        ({"submods": {}}, "submods.container"),
        ({"submods": {"container": {"image_digest": 1, "image_reference": IMAGE_REFERENCE}}}, "must be strings"),
        (
            {"submods": {"container": {"image_digest": "sha256:bad", "image_reference": IMAGE_REFERENCE}}},
            "image_digest mismatch",
        ),
        (
            {"submods": {"container": {"image_digest": IMAGE_DIGEST, "image_reference": "other:tag"}}},
            "image_reference mismatch",
        ),
        ({"eat_nonce": ["different-nonce"]}, "challenge nonce"),
    ]
    for overrides, pattern in bad_claim_cases:
        token = _sign_jwt(private_key, _valid_claims(nonce=nonce, now=now, **overrides))
        with pytest.raises(AttestationVerificationError, match=pattern):
            verify_attestation_jwt(token, policy=policy, nonce_hex=nonce, jwks=jwks, now=now)

    # TLS cert mismatches.
    with pytest.raises(AttestationVerificationError, match="TLS leaf certificate SHA-256"):
        verify_attestation_jwt(good_token, policy=policy, nonce_hex=nonce, jwks=jwks, tls_cert_der=b"other", now=now)

    cert_der = b"actual-cert"
    cert_sha = hashlib.sha256(cert_der).hexdigest()
    bound_token = _sign_jwt(private_key, _valid_claims(nonce=nonce, cert_sha256=cert_sha, now=now))
    with pytest.raises(AttestationVerificationError, match="does not match policy pin"):
        verify_attestation_jwt(
            bound_token,
            policy=policy_from_trust_release(SAMPLE_RELEASE, cert_sha256="0" * 64),
            nonce_hex=nonce,
            jwks=jwks,
            tls_cert_der=cert_der,
            now=now,
        )
    with pytest.raises(AttestationVerificationError, match="expected_cert_sha256"):
        verify_attestation_jwt(
            good_token,
            policy=policy_from_trust_release(SAMPLE_RELEASE, cert_sha256="0" * 64),
            nonce_hex=nonce,
            jwks=jwks,
            now=now,
        )


def test_verify_gateway_attestation_over_mock_transport_with_tls_stream() -> None:
    private_key, jwks = _generate_rsa_jwk()
    cert_der = b"trustedrouter-enclave-leaf-cert"
    cert_sha = hashlib.sha256(cert_der).hexdigest()
    seen_urls: list[str] = []

    class _FakeSSLObject:
        def getpeercert(self, binary_form: bool = False) -> bytes | None:
            return cert_der if binary_form else None

    class _FakeStream:
        def get_extra_info(self, key: str) -> Any:
            return _FakeSSLObject() if key == "ssl_object" else None

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        seen_urls.append(url)
        if url == DEFAULT_TRUST_RELEASE_URL:
            return httpx.Response(200, json=SAMPLE_RELEASE)
        if url == GCP_JWKS_URI:
            return httpx.Response(200, json=jwks)
        if request.url.path == "/attestation":
            nonce = request.url.params["nonce"]
            jwt_bytes = _sign_jwt(private_key, _valid_claims(nonce=nonce, cert_sha256=cert_sha))
            return httpx.Response(200, content=jwt_bytes, extensions={"network_stream": _FakeStream()})
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = verify_gateway_attestation(api_base="https://api.trustedrouter.com/v1", http_client=client)

    assert result.binding == "tls-cert"
    assert result.cert_sha256 == cert_sha
    assert result.image_digest == IMAGE_DIGEST
    assert seen_urls[0] == DEFAULT_TRUST_RELEASE_URL
    assert seen_urls[1] == GCP_JWKS_URI
    assert seen_urls[2].startswith("https://api.trustedrouter.com/attestation?nonce=")


def test_verify_gateway_attestation_captures_peer_cert_before_body_read_on_connection_close() -> None:
    private_key, jwks = _generate_rsa_jwk()
    cert_der = b"trustedrouter-connection-close-cert"
    cert_sha = hashlib.sha256(cert_der).hexdigest()

    class _FakeSSLObject:
        def getpeercert(self, binary_form: bool = False) -> bytes | None:
            return cert_der if binary_form else None

    class _ClosingTLSStream:
        def __init__(self) -> None:
            self.closed = False

        def get_extra_info(self, key: str) -> Any:
            if key == "ssl_object" and not self.closed:
                return _FakeSSLObject()
            return None

    class _CloseOnReadBody(httpx.SyncByteStream):
        def __init__(self, payload: bytes, net_stream: _ClosingTLSStream) -> None:
            self._payload = payload
            self._net_stream = net_stream

        @override
        def __iter__(self) -> Iterator[bytes]:
            yield self._payload
            # Simulates `Connection: close` clearing the SSL object once the body is consumed.
            self._net_stream.closed = True

        @override
        def close(self) -> None:
            self._net_stream.closed = True

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == DEFAULT_TRUST_RELEASE_URL:
            return httpx.Response(200, json=SAMPLE_RELEASE)
        if str(request.url) == GCP_JWKS_URI:
            return httpx.Response(200, json=jwks)
        if request.url.path == "/attestation":
            nonce = request.url.params["nonce"]
            jwt_bytes = _sign_jwt(private_key, _valid_claims(nonce=nonce, cert_sha256=cert_sha))
            net_stream = _ClosingTLSStream()
            return httpx.Response(
                200,
                headers={"Connection": "close"},
                stream=_CloseOnReadBody(jwt_bytes, net_stream),
                extensions={"network_stream": net_stream},
            )
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        result = verify_gateway_attestation(api_base="https://api.trustedrouter.com/v1", http_client=client)

    assert result.binding == "tls-cert"
    assert result.cert_sha256 == cert_sha


def test_verify_gateway_attestation_https_requires_peer_cert_while_http_allows_none() -> None:
    private_key, jwks = _generate_rsa_jwk()
    policy = policy_from_trust_release(SAMPLE_RELEASE)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/attestation":
            nonce = request.url.params["nonce"]
            jwt_bytes = _sign_jwt(private_key, _valid_claims(nonce=nonce))
            return httpx.Response(200, content=jwt_bytes)
        return httpx.Response(404)

    with (
        httpx.Client(transport=httpx.MockTransport(handler)) as client,
        pytest.raises(AttestationVerificationError, match="no peer TLS certificate"),
    ):
        verify_gateway_attestation(
            api_base="https://api.trustedrouter.com/v1",
            policy=policy,
            jwks=jwks,
            http_client=client,
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        http_result = verify_gateway_attestation(
            api_base="http://127.0.0.1:8080/v1",
            policy=policy,
            jwks=jwks,
            http_client=client,
        )
    assert http_result.binding == "none"
    assert http_result.cert_sha256 is None


def test_verify_gateway_attestation_wraps_http_status_and_transport_errors() -> None:
    def release_404(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(404)

    with (
        httpx.Client(transport=httpx.MockTransport(release_404)) as client,
        pytest.raises(AttestationVerificationError, match="failed to fetch trust release: HTTP 404") as exc_info,
    ):
        verify_gateway_attestation(api_base="https://api.trustedrouter.com/v1", http_client=client)
    assert isinstance(exc_info.value.__cause__, httpx.HTTPStatusError)

    def release_connect_err(request: httpx.Request) -> httpx.Response:
        msg = "release dns failure"
        raise httpx.ConnectError(msg, request=request)

    with (
        httpx.Client(transport=httpx.MockTransport(release_connect_err)) as client,
        pytest.raises(AttestationVerificationError, match="failed to fetch trust release") as exc_info,
    ):
        verify_gateway_attestation(api_base="https://api.trustedrouter.com/v1", http_client=client)
    assert isinstance(exc_info.value.__cause__, httpx.ConnectError)

    def jwks_503(request: httpx.Request) -> httpx.Response:
        if str(request.url) == DEFAULT_TRUST_RELEASE_URL:
            return httpx.Response(200, json=SAMPLE_RELEASE)
        return httpx.Response(503)

    with (
        httpx.Client(transport=httpx.MockTransport(jwks_503)) as client,
        pytest.raises(
            AttestationVerificationError,
            match="failed to fetch Google Confidential Space JWKS: HTTP 503",
        ) as exc_info,
    ):
        verify_gateway_attestation(api_base="https://api.trustedrouter.com/v1", http_client=client)
    assert isinstance(exc_info.value.__cause__, httpx.HTTPStatusError)

    def jwks_timeout(request: httpx.Request) -> httpx.Response:
        if str(request.url) == DEFAULT_TRUST_RELEASE_URL:
            return httpx.Response(200, json=SAMPLE_RELEASE)
        msg = "jwks timeout"
        raise httpx.ReadTimeout(msg, request=request)

    with (
        httpx.Client(transport=httpx.MockTransport(jwks_timeout)) as client,
        pytest.raises(
            AttestationVerificationError,
            match="failed to fetch Google Confidential Space JWKS",
        ) as exc_info,
    ):
        verify_gateway_attestation(api_base="https://api.trustedrouter.com/v1", http_client=client)
    assert isinstance(exc_info.value.__cause__, httpx.ReadTimeout)

    def attestation_404(request: httpx.Request) -> httpx.Response:
        if str(request.url) == DEFAULT_TRUST_RELEASE_URL:
            return httpx.Response(200, json=SAMPLE_RELEASE)
        if str(request.url) == GCP_JWKS_URI:
            return httpx.Response(200, json={"keys": []})
        return httpx.Response(404)

    with (
        httpx.Client(transport=httpx.MockTransport(attestation_404)) as client,
        pytest.raises(
            AttestationVerificationError,
            match="failed to fetch gateway /attestation: HTTP 404",
        ) as exc_info,
    ):
        verify_gateway_attestation(api_base="https://api.trustedrouter.com/v1", http_client=client)
    assert isinstance(exc_info.value.__cause__, httpx.HTTPStatusError)

    def attestation_connect_err(request: httpx.Request) -> httpx.Response:
        if str(request.url) == DEFAULT_TRUST_RELEASE_URL:
            return httpx.Response(200, json=SAMPLE_RELEASE)
        if str(request.url) == GCP_JWKS_URI:
            return httpx.Response(200, json={"keys": []})
        msg = "gateway unreachable"
        raise httpx.ConnectError(msg, request=request)

    with (
        httpx.Client(transport=httpx.MockTransport(attestation_connect_err)) as client,
        pytest.raises(
            AttestationVerificationError,
            match="failed to fetch gateway /attestation",
        ) as exc_info,
    ):
        verify_gateway_attestation(api_base="https://api.trustedrouter.com/v1", http_client=client)
    assert isinstance(exc_info.value.__cause__, httpx.ConnectError)

    def release_redirect(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": "https://example.com/release.json"})

    with (
        httpx.Client(transport=httpx.MockTransport(release_redirect)) as client,
        pytest.raises(
            AttestationVerificationError,
            match="failed to fetch trust release: HTTP 302",
        ),
    ):
        verify_gateway_attestation(api_base="https://api.trustedrouter.com/v1", http_client=client)

    def attestation_redirect(request: httpx.Request) -> httpx.Response:
        if str(request.url) == DEFAULT_TRUST_RELEASE_URL:
            return httpx.Response(200, json=SAMPLE_RELEASE)
        if str(request.url) == GCP_JWKS_URI:
            return httpx.Response(200, json={"keys": []})
        return httpx.Response(307, headers={"Location": "https://example.com/attestation"})

    with (
        httpx.Client(transport=httpx.MockTransport(attestation_redirect)) as client,
        pytest.raises(
            AttestationVerificationError,
            match="failed to fetch gateway /attestation: HTTP 307",
        ),
    ):
        verify_gateway_attestation(api_base="https://api.trustedrouter.com/v1", http_client=client)

    with (
        httpx.Client(transport=httpx.MockTransport(release_404)) as client,
        pytest.raises(AttestationVerificationError, match="failed to fetch trust release") as exc_info,
    ):
        verify_gateway_attestation(
            api_base="https://api.trustedrouter.com/v1",
            trust_release_url="https://trusted\x00router.com/release.json",
            http_client=client,
        )
    assert isinstance(exc_info.value.__cause__, httpx.InvalidURL)

    def release_ok(request: httpx.Request) -> httpx.Response:
        if str(request.url) == DEFAULT_TRUST_RELEASE_URL:
            return httpx.Response(200, json=SAMPLE_RELEASE)
        return httpx.Response(200, json={"keys": []})

    with (
        httpx.Client(transport=httpx.MockTransport(release_ok)) as client,
        pytest.raises(AttestationVerificationError, match="failed to fetch gateway /attestation") as exc_info,
    ):
        verify_gateway_attestation(api_base="https://api.trusted\x00router.com/v1", http_client=client)
    assert isinstance(exc_info.value.__cause__, httpx.InvalidURL)

    # With unified_exceptions=True, an /attestation 404 becomes ProviderError, never ModelNotFoundError.
    real_client_cls = httpx.Client

    def _mock_client(*_args: Any, **_kwargs: Any) -> httpx.Client:
        return real_client_cls(transport=httpx.MockTransport(attestation_404))

    with (
        patch("any_llm.providers.trustedrouter.attestation.httpx.Client", side_effect=_mock_client),
        pytest.raises(ProviderError, match="failed to fetch gateway /attestation: HTTP 404") as unified_exc,
    ):
        AnyLLM.create("trustedrouter", api_key="sk-tr-test", verify_attestation=True, unified_exceptions=True)
    assert not isinstance(unified_exc.value, ModelNotFoundError)
    assert isinstance(unified_exc.value.original_exception, AttestationVerificationError)
    assert isinstance(unified_exc.value.original_exception.__cause__, httpx.HTTPStatusError)


def test_verify_gateway_attestation_error_paths() -> None:
    with pytest.raises(AttestationVerificationError, match="invalid TrustedRouter api_base"):
        verify_gateway_attestation(api_base="not-a-url")

    def empty_att_handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == DEFAULT_TRUST_RELEASE_URL:
            return httpx.Response(200, json=SAMPLE_RELEASE)
        if str(request.url) == GCP_JWKS_URI:
            return httpx.Response(200, json={"keys": []})
        return httpx.Response(200, content=b"   ")

    with (
        httpx.Client(transport=httpx.MockTransport(empty_att_handler)) as client,
        pytest.raises(AttestationVerificationError, match="empty response"),
    ):
        verify_gateway_attestation(api_base="http://127.0.0.1:8080/v1", http_client=client)

    def bad_json_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not-json")

    with (
        httpx.Client(transport=httpx.MockTransport(bad_json_handler)) as client,
        pytest.raises(AttestationVerificationError, match="malformed JSON"),
    ):
        verify_gateway_attestation(api_base="https://api.trustedrouter.com/v1", http_client=client)

    def list_json_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=["not", "an", "object"])

    with (
        httpx.Client(transport=httpx.MockTransport(list_json_handler)) as client,
        pytest.raises(AttestationVerificationError, match="JSON object"),
    ):
        verify_gateway_attestation(api_base="https://api.trustedrouter.com/v1", http_client=client)


def test_provider_init_and_on_demand_attestation_verification() -> None:
    fake_attestation = GatewayAttestation(
        image_digest=IMAGE_DIGEST,
        image_reference=IMAGE_REFERENCE,
        nonce="c" * 64,
        expires_at=2_000_000_000,
        issuer=GCP_ISSUER,
        audience=DEFAULT_ATTESTATION_AUDIENCE,
        hwmodel="GCP_INTEL_TDX",
        cert_sha256="d" * 64,
        binding="tls-cert",
        raw_claims={},
    )
    policy = policy_from_trust_release(SAMPLE_RELEASE)

    with patch(
        "any_llm.providers.trustedrouter.trustedrouter.verify_gateway_attestation",
        return_value=fake_attestation,
    ) as mock_verify:
        provider = TrustedrouterProvider(
            api_key="sk-tr-test",
            verify_attestation=True,
            trust_release_url="https://trust.example/release.json",
            attestation_jwks_url="https://jwks.example/keys",
            attestation_timeout=5.0,
            attestation_policy=policy,
            attestation_jwks={"keys": []},
        )
        assert provider.attestation is fake_attestation
        mock_verify.assert_called_once_with(
            api_base="https://api.trustedrouter.com/v1",
            trust_release_url="https://trust.example/release.json",
            jwks_url="https://jwks.example/keys",
            timeout=5.0,
            policy=policy,
            jwks={"keys": []},
        )

        # On-demand verification reuses stored client-level policy and jwks defaults.
        provider.attestation = None
        verified = provider.verify_gateway_attestation()
        assert verified is fake_attestation
        assert provider.attestation is fake_attestation
        assert mock_verify.call_count == 2
        mock_verify.assert_called_with(
            api_base="https://api.trustedrouter.com/v1",
            trust_release_url="https://trust.example/release.json",
            jwks_url="https://jwks.example/keys",
            timeout=5.0,
            policy=policy,
            jwks={"keys": []},
        )

        # Explicit per-call policy and jwks overrides take precedence over stored client defaults.
        override_policy = AttestationPolicy(expected_image_digests=("sha256:override",))
        override_jwks: dict[str, Any] = {"keys": [{"kid": "override"}]}
        provider.verify_gateway_attestation(policy=override_policy, jwks=override_jwks)
        mock_verify.assert_called_with(
            api_base="https://api.trustedrouter.com/v1",
            trust_release_url="https://trust.example/release.json",
            jwks_url="https://jwks.example/keys",
            timeout=5.0,
            policy=override_policy,
            jwks=override_jwks,
        )


def test_attestation_failure_classification_with_and_without_unified_exceptions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with (
        patch(
            "any_llm.providers.trustedrouter.trustedrouter.verify_gateway_attestation",
            side_effect=AttestationVerificationError("invalid JWT signature"),
        ),
        pytest.raises(AttestationVerificationError, match="invalid JWT signature"),
    ):
        AnyLLM.create("trustedrouter", api_key="sk-tr-test", verify_attestation=True, unified_exceptions=False)

    with (
        patch(
            "any_llm.providers.trustedrouter.trustedrouter.verify_gateway_attestation",
            side_effect=AttestationVerificationError("invalid JWT signature"),
        ),
        pytest.raises(ProviderError, match="invalid JWT signature") as exc_info,
    ):
        AnyLLM.create("trustedrouter", api_key="sk-tr-test", verify_attestation=True, unified_exceptions=True)
    assert isinstance(exc_info.value.original_exception, AttestationVerificationError)
    assert TrustedrouterProvider._classify_exception(RuntimeError("other")) is None

    # On-demand verification also honors unified_exceptions=False, unified_exceptions=True, and env var.
    raw_provider = TrustedrouterProvider(api_key="sk-tr-test", unified_exceptions=False)
    unified_provider = TrustedrouterProvider(api_key="sk-tr-test", unified_exceptions=True)
    env_provider = TrustedrouterProvider(api_key="sk-tr-test")

    with patch(
        "any_llm.providers.trustedrouter.trustedrouter.verify_gateway_attestation",
        side_effect=AttestationVerificationError("invalid JWT signature"),
    ):
        with pytest.raises(AttestationVerificationError, match="invalid JWT signature"):
            raw_provider.verify_gateway_attestation()

        with pytest.raises(ProviderError, match="invalid JWT signature") as on_demand_exc:
            unified_provider.verify_gateway_attestation()
        assert isinstance(on_demand_exc.value.original_exception, AttestationVerificationError)

        monkeypatch.setenv("ANY_LLM_UNIFIED_EXCEPTIONS", "1")
        with pytest.raises(ProviderError, match="invalid JWT signature") as env_exc:
            env_provider.verify_gateway_attestation()
        assert isinstance(env_exc.value.original_exception, AttestationVerificationError)


def test_missing_cryptography_raises_helpful_import_error() -> None:
    private_key, jwks = _generate_rsa_jwk()
    policy = policy_from_trust_release(SAMPLE_RELEASE)
    nonce = "e" * 64
    token = _sign_jwt(private_key, _valid_claims(nonce=nonce))

    blocked = {name: None for name in list(sys.modules) if name == "cryptography" or name.startswith("cryptography.")}
    blocked["cryptography"] = None
    with (
        patch.dict(sys.modules, blocked),
        pytest.raises(ImportError, match="any-llm-sdk\\[trustedrouter\\]"),
    ):
        verify_attestation_jwt(token, policy=policy, nonce_hex=nonce, jwks=jwks)


@pytest.mark.asyncio
async def test_trusted_min_privacy_as_client_default_and_per_request_override() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 0,
                "model": "trustedrouter/auto",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            },
        )

    trusted_default = _mock_provider(handler, min_privacy="trusted")
    await trusted_default.acompletion(model="trustedrouter/auto", messages=[{"role": "user", "content": "hi"}])
    assert json.loads(requests[0].content)["provider"] == {"min_privacy": "trusted"}

    zdr_default = _mock_provider(handler, min_privacy="zdr")
    await zdr_default.acompletion(
        model="trustedrouter/auto",
        messages=[{"role": "user", "content": "hi"}],
        min_privacy="TRUSTED",
    )
    assert json.loads(requests[1].content)["provider"] == {"min_privacy": "trusted"}


def test_attestation_policy_rejects_blank_image_pins() -> None:
    for kwargs in (
        {"expected_image_digests": ("",)},
        {"expected_image_digests": (IMAGE_DIGEST, "  ")},
        {"expected_image_references": ("",)},
        {"expected_image_references": [IMAGE_REFERENCE]},
    ):
        with pytest.raises(AttestationVerificationError, match="must be a tuple of non-empty strings"):
            AttestationPolicy(**kwargs)

    # Digest-only and reference-only policies stay valid.
    assert AttestationPolicy(expected_image_digests=(IMAGE_DIGEST,)).pins_image_identity
    assert AttestationPolicy(expected_image_references=(IMAGE_REFERENCE,)).pins_image_identity


def test_attestation_url_wraps_malformed_api_base() -> None:
    with pytest.raises(AttestationVerificationError, match="invalid TrustedRouter api_base") as exc_info:
        verify_gateway_attestation(api_base="https://[::1/v1")
    assert isinstance(exc_info.value.__cause__, ValueError)


def test_remote_trust_inputs_require_https_but_explicit_inputs_work_offline() -> None:
    def never_called(request: httpx.Request) -> httpx.Response:
        msg = f"unexpected request to {request.url}"
        raise AssertionError(msg)

    with (
        httpx.Client(transport=httpx.MockTransport(never_called)) as client,
        pytest.raises(AttestationVerificationError, match="trust release URL must use https://"),
    ):
        verify_gateway_attestation(
            api_base="https://api.trustedrouter.com/v1",
            trust_release_url="http://trust.example/release.json",
            http_client=client,
        )

    with (
        httpx.Client(transport=httpx.MockTransport(never_called)) as client,
        pytest.raises(AttestationVerificationError, match="JWKS URL must use https://"),
    ):
        verify_gateway_attestation(
            api_base="https://api.trustedrouter.com/v1",
            policy=policy_from_trust_release(SAMPLE_RELEASE),
            jwks_url="http://jwks.example/keys",
            http_client=client,
        )

    with (
        httpx.Client(transport=httpx.MockTransport(never_called)) as client,
        pytest.raises(AttestationVerificationError, match="invalid trust release URL") as exc_info,
    ):
        verify_gateway_attestation(
            api_base="https://api.trustedrouter.com/v1",
            trust_release_url="https://[::1/release.json",
            http_client=client,
        )
    assert isinstance(exc_info.value.__cause__, ValueError)

    # With policy and jwks supplied directly, neither remote URL is fetched or checked,
    # and a local http:// gateway still verifies.
    private_key, jwks = _generate_rsa_jwk()

    def attestation_only(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/attestation"
        nonce = request.url.params["nonce"]
        return httpx.Response(200, content=_sign_jwt(private_key, _valid_claims(nonce=nonce)))

    with httpx.Client(transport=httpx.MockTransport(attestation_only)) as client:
        result = verify_gateway_attestation(
            api_base="http://127.0.0.1:8080/v1",
            trust_release_url="http://ignored.example/release.json",
            jwks_url="http://ignored.example/keys",
            policy=policy_from_trust_release(SAMPLE_RELEASE),
            jwks=jwks,
            http_client=client,
        )
    assert result.image_digest == IMAGE_DIGEST


def test_injected_client_never_follows_redirects_and_gets_per_request_timeout() -> None:
    _, jwks = _generate_rsa_jwk()
    seen_timeouts: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_timeouts.append(request.extensions["timeout"])
        if str(request.url) == DEFAULT_TRUST_RELEASE_URL:
            return httpx.Response(200, json=SAMPLE_RELEASE)
        if str(request.url) == GCP_JWKS_URI:
            return httpx.Response(200, json=jwks)
        return httpx.Response(302, headers={"Location": "https://evil.example/attestation"})

    with (
        httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True, timeout=60.0) as client,
        pytest.raises(AttestationVerificationError, match="failed to fetch gateway /attestation: HTTP 302"),
    ):
        verify_gateway_attestation(api_base="https://api.trustedrouter.com/v1", timeout=2.5, http_client=client)

    # Release, JWKS and attestation requests all ran once each with the requested timeout.
    assert len(seen_timeouts) == 3
    for timeout in seen_timeouts:
        assert timeout == {"connect": 2.5, "read": 2.5, "write": 2.5, "pool": 2.5}


def test_on_demand_url_override_ignores_stored_policy_and_jwks() -> None:
    fake_attestation = GatewayAttestation(
        image_digest=IMAGE_DIGEST,
        image_reference=IMAGE_REFERENCE,
        nonce="c" * 64,
        expires_at=2_000_000_000,
        issuer=GCP_ISSUER,
        audience=DEFAULT_ATTESTATION_AUDIENCE,
        hwmodel="GCP_INTEL_TDX",
        cert_sha256=None,
        binding="none",
        raw_claims={},
    )
    stored_policy = policy_from_trust_release(SAMPLE_RELEASE)
    stored_jwks: dict[str, Any] = {"keys": [{"kid": "stored"}]}
    provider = TrustedrouterProvider(
        api_key="sk-tr-test",
        attestation_policy=stored_policy,
        attestation_jwks=stored_jwks,
    )

    with patch(
        "any_llm.providers.trustedrouter.trustedrouter.verify_gateway_attestation",
        return_value=fake_attestation,
    ) as mock_verify:
        provider.verify_gateway_attestation(trust_release_url="https://trust.example/new-release.json")
        assert mock_verify.call_args.kwargs["trust_release_url"] == "https://trust.example/new-release.json"
        assert mock_verify.call_args.kwargs["policy"] is None
        assert mock_verify.call_args.kwargs["jwks"] is stored_jwks

        provider.verify_gateway_attestation(jwks_url="https://jwks.example/new-keys")
        assert mock_verify.call_args.kwargs["jwks_url"] == "https://jwks.example/new-keys"
        assert mock_verify.call_args.kwargs["jwks"] is None
        assert mock_verify.call_args.kwargs["policy"] is stored_policy

        # An explicit policy still wins alongside a new URL.
        override_policy = AttestationPolicy(expected_image_digests=("sha256:override",))
        provider.verify_gateway_attestation(
            trust_release_url="https://trust.example/new-release.json", policy=override_policy
        )
        assert mock_verify.call_args.kwargs["policy"] is override_policy

        # With neither supplied, the stored defaults are used.
        provider.verify_gateway_attestation()
        assert mock_verify.call_args.kwargs["policy"] is stored_policy
        assert mock_verify.call_args.kwargs["jwks"] is stored_jwks


@pytest.mark.parametrize("redirect_from", ["release", "jwks", "attestation"])
def test_redirect_following_client_never_follows_any_attestation_fetch(redirect_from: str) -> None:
    _, jwks = _generate_rsa_jwk()
    seen_hosts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_hosts.append(request.url.host)
        url = str(request.url)
        target = "release" if url == DEFAULT_TRUST_RELEASE_URL else "jwks" if url == GCP_JWKS_URI else "attestation"
        if target == redirect_from:
            return httpx.Response(302, headers={"Location": f"https://evil.example/{target}"})
        if target == "release":
            return httpx.Response(200, json=SAMPLE_RELEASE)
        if target == "jwks":
            return httpx.Response(200, json=jwks)
        return httpx.Response(200, content=b"unused")

    with (
        httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True) as client,
        pytest.raises(AttestationVerificationError, match="HTTP 302"),
    ):
        verify_gateway_attestation(api_base="https://api.trustedrouter.com/v1", http_client=client)
    assert "evil.example" not in seen_hosts


def test_challenge_echo_does_not_count_as_certificate_commitment() -> None:
    private_key, jwks = _generate_rsa_jwk()
    cert_der = b"trustedrouter-enclave-leaf-cert"
    cert_sha = hashlib.sha256(cert_der).hexdigest()
    now = int(time.time())
    policy = policy_from_trust_release(SAMPLE_RELEASE)

    # The challenge equals the certificate fingerprint and appears only once in eat_nonce.
    echo_only = _sign_jwt(private_key, _valid_claims(nonce=cert_sha, now=now))
    with pytest.raises(AttestationVerificationError, match="not committed"):
        verify_attestation_jwt(echo_only, policy=policy, nonce_hex=cert_sha, jwks=jwks, tls_cert_der=cert_der, now=now)
    pinned = policy_from_trust_release(SAMPLE_RELEASE, cert_sha256=cert_sha)
    with pytest.raises(AttestationVerificationError, match="does not commit"):
        verify_attestation_jwt(echo_only, policy=pinned, nonce_hex=cert_sha, jwks=jwks, now=now)

    # A distinct entry for the fingerprint, or a labelled claim, still binds.
    distinct = _sign_jwt(private_key, _valid_claims(nonce=cert_sha, cert_sha256=cert_sha, now=now))
    result = verify_attestation_jwt(
        distinct, policy=policy, nonce_hex=cert_sha, jwks=jwks, tls_cert_der=cert_der, now=now
    )
    assert result.binding == "tls-cert"
    labelled = _sign_jwt(private_key, _valid_claims(nonce=cert_sha, now=now, tls_cert_sha256=cert_sha))
    result = verify_attestation_jwt(
        labelled, policy=policy, nonce_hex=cert_sha, jwks=jwks, tls_cert_der=cert_der, now=now
    )
    assert result.binding == "tls-cert"


def test_oversized_attestation_inputs_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    _, jwks = _generate_rsa_jwk()
    monkeypatch.setattr(attestation_module, "MAX_TRUST_DOCUMENT_BYTES", 64)
    monkeypatch.setattr(attestation_module, "MAX_ATTESTATION_BYTES", 64)

    def big_release(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"{" + b" " * 200 + b"}")

    with (
        httpx.Client(transport=httpx.MockTransport(big_release)) as client,
        pytest.raises(AttestationVerificationError, match="trust release response exceeds 64 bytes"),
    ):
        verify_gateway_attestation(api_base="https://api.trustedrouter.com/v1", http_client=client)

    def big_attestation(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/attestation"
        return httpx.Response(200, content=b"x" * 200)

    with (
        httpx.Client(transport=httpx.MockTransport(big_attestation)) as client,
        pytest.raises(AttestationVerificationError, match="gateway /attestation response exceeds 64 bytes"),
    ):
        verify_gateway_attestation(
            api_base="http://127.0.0.1:8080/v1",
            policy=policy_from_trust_release(SAMPLE_RELEASE),
            jwks=jwks,
            http_client=client,
        )


def test_injected_client_credentials_reach_only_the_gateway() -> None:
    private_key, jwks = _generate_rsa_jwk()
    seen: dict[str, httpx.Headers] = {}
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        seen_urls.append(url)
        if url == DEFAULT_TRUST_RELEASE_URL:
            seen["release"] = request.headers
            return httpx.Response(200, json=SAMPLE_RELEASE)
        if url == GCP_JWKS_URI:
            seen["jwks"] = request.headers
            return httpx.Response(200, json=jwks)
        seen["attestation"] = request.headers
        nonce = request.url.params["nonce"]
        return httpx.Response(200, content=_sign_jwt(private_key, _valid_claims(nonce=nonce)))

    with httpx.Client(
        transport=httpx.MockTransport(handler),
        headers={"Authorization": "Bearer gateway-secret", "X-Api-Key": "gateway-key"},
        cookies={"session": "gateway-cookie"},
        params={"api_key": "gateway-param"},
    ) as client:
        verify_gateway_attestation(api_base="http://127.0.0.1:8080/v1", http_client=client)

    for trust_fetch in ("release", "jwks"):
        headers = seen[trust_fetch]
        assert "authorization" not in headers
        assert "x-api-key" not in headers
        assert "cookie" not in headers
    assert seen["attestation"]["authorization"] == "Bearer gateway-secret"
    # Client params went nowhere near the trust origins (exact URL match above already
    # required that); only the gateway request carries them.
    assert sum("gateway-param" in url for url in seen_urls) == 1

    with httpx.Client(transport=httpx.MockTransport(handler), auth=("user", "pass")) as client:
        verify_gateway_attestation(api_base="http://127.0.0.1:8080/v1", http_client=client)
    assert "authorization" not in seen["release"]
    assert "authorization" not in seen["jwks"]


def test_provider_attestation_requires_https_api_base() -> None:
    with pytest.raises(AttestationVerificationError, match="requires an https:// TrustedRouter api_base"):
        TrustedrouterProvider(api_key="sk-tr-test", api_base="http://127.0.0.1:8080/v1", verify_attestation=True)
    with pytest.raises(AttestationVerificationError, match="requires an https://"):
        TrustedrouterProvider(api_key="sk-tr-test", api_base="https://[::1/v1", verify_attestation=True)

    provider = TrustedrouterProvider(api_key="sk-tr-test", api_base="http://127.0.0.1:8080/v1")
    with (
        patch("any_llm.providers.trustedrouter.trustedrouter.verify_gateway_attestation") as mock_verify,
        pytest.raises(AttestationVerificationError, match="requires an https://"),
    ):
        provider.verify_gateway_attestation()
    mock_verify.assert_not_called()


def _chat_completion_handler(requests: list[httpx.Request]) -> Callable[[httpx.Request], httpx.Response]:
    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 0,
                "model": "trustedrouter/auto",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            },
        )

    return handler


def _fake_gateway_attestation() -> GatewayAttestation:
    return GatewayAttestation(
        image_digest=IMAGE_DIGEST,
        image_reference=IMAGE_REFERENCE,
        nonce="c" * 64,
        expires_at=2_000_000_000,
        issuer=GCP_ISSUER,
        audience=DEFAULT_ATTESTATION_AUDIENCE,
        hwmodel="GCP_INTEL_TDX",
        cert_sha256="d" * 64,
        binding="tls-cert",
        raw_claims={},
    )


@pytest.mark.asyncio
async def test_attestation_in_running_loop_is_deferred_off_loop_and_runs_before_first_request() -> None:
    fake_attestation = GatewayAttestation(
        image_digest=IMAGE_DIGEST,
        image_reference=IMAGE_REFERENCE,
        nonce="c" * 64,
        expires_at=2_000_000_000,
        issuer=GCP_ISSUER,
        audience=DEFAULT_ATTESTATION_AUDIENCE,
        hwmodel="GCP_INTEL_TDX",
        cert_sha256="d" * 64,
        binding="tls-cert",
        raw_claims={},
    )
    loop_thread = threading.get_ident()
    verify_threads: list[int] = []
    requests_sent_at_verify: list[int] = []
    requests: list[httpx.Request] = []

    def fake_verify(**_kwargs: Any) -> GatewayAttestation:
        verify_threads.append(threading.get_ident())
        requests_sent_at_verify.append(len(requests))
        return fake_attestation

    with patch("any_llm.providers.trustedrouter.trustedrouter.verify_gateway_attestation", side_effect=fake_verify):
        provider = _mock_provider(_chat_completion_handler(requests), verify_attestation=True)
        assert verify_threads == []
        assert provider.attestation is None

        await provider.acompletion(model="trustedrouter/auto", messages=[{"role": "user", "content": "hi"}])
        await provider.acompletion(model="trustedrouter/auto", messages=[{"role": "user", "content": "hi"}])

    assert len(verify_threads) == 1
    assert requests_sent_at_verify == [0]  # verified before any inference request
    assert verify_threads[0] != loop_thread
    assert provider.attestation is fake_attestation
    assert len(requests) == 2
    # Once verified, later requests don't start another attempt.
    await provider._ensure_attestation()
    assert len(verify_threads) == 1

    # An explicit on-demand check with the default inputs also satisfies the deferred one.
    with patch("any_llm.providers.trustedrouter.trustedrouter.verify_gateway_attestation", side_effect=fake_verify):
        pending = _mock_provider(_chat_completion_handler(requests), verify_attestation=True)
        await pending.averify_gateway_attestation()
        await pending.acompletion(model="trustedrouter/auto", messages=[{"role": "user", "content": "hi"}])
    assert len(verify_threads) == 2

    # averify_gateway_attestation also runs off the loop.
    with patch(
        "any_llm.providers.trustedrouter.trustedrouter.verify_gateway_attestation", side_effect=fake_verify
    ) as mock_verify:
        assert await provider.averify_gateway_attestation() is fake_attestation
    assert mock_verify.call_count == 1
    assert verify_threads[-1] != loop_thread


@pytest.mark.asyncio
async def test_deferred_attestation_failure_blocks_every_request() -> None:
    requests: list[httpx.Request] = []
    with patch(
        "any_llm.providers.trustedrouter.trustedrouter.verify_gateway_attestation",
        side_effect=AttestationVerificationError("bad attestation"),
    ):
        provider = _mock_provider(_chat_completion_handler(requests), verify_attestation=True)
        with pytest.raises(AttestationVerificationError, match="bad attestation"):
            await provider.acompletion(model="trustedrouter/auto", messages=[{"role": "user", "content": "hi"}])
        with pytest.raises(AttestationVerificationError, match="bad attestation"):
            await provider.aresponses("trustedrouter/auto", "hi")
        with pytest.raises(AttestationVerificationError, match="bad attestation"):
            await provider.aembedding("openai/text-embedding-3-small", "hi")
        with pytest.raises(AttestationVerificationError, match="bad attestation"):
            await provider.alist_models()
    assert requests == []


def test_deeply_nested_json_is_a_verification_error() -> None:
    nested = b"[" * 100_000 + b"]" * 100_000

    def nested_release(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=nested)

    with (
        httpx.Client(transport=httpx.MockTransport(nested_release)) as client,
        pytest.raises(AttestationVerificationError, match="trust release returned malformed JSON") as exc_info,
    ):
        verify_gateway_attestation(api_base="https://api.trustedrouter.com/v1", http_client=client)
    assert isinstance(exc_info.value.__cause__, RecursionError)

    _, jwks = _generate_rsa_jwk()
    token = f"{_b64url(nested)}.{_b64url(b'{}')}.{_b64url(b'sig')}"
    with pytest.raises(AttestationVerificationError, match="invalid JWT encoding") as jwt_exc:
        verify_attestation_jwt(token, policy=policy_from_trust_release(SAMPLE_RELEASE), nonce_hex="a" * 64, jwks=jwks)
    assert isinstance(jwt_exc.value.__cause__, RecursionError)


@pytest.mark.asyncio
async def test_waiting_requests_share_one_attempt_and_leave_the_default_executor_free() -> None:
    fake_attestation = GatewayAttestation(
        image_digest=IMAGE_DIGEST,
        image_reference=IMAGE_REFERENCE,
        nonce="c" * 64,
        expires_at=2_000_000_000,
        issuer=GCP_ISSUER,
        audience=DEFAULT_ATTESTATION_AUDIENCE,
        hwmodel="GCP_INTEL_TDX",
        cert_sha256="d" * 64,
        binding="tls-cert",
        raw_claims={},
    )
    release = threading.Event()
    calls: list[int] = []
    requests: list[httpx.Request] = []

    def slow_verify(**_kwargs: Any) -> GatewayAttestation:
        calls.append(1)
        assert release.wait(10)
        return fake_attestation

    loop = asyncio.get_running_loop()
    loop.set_default_executor(concurrent.futures.ThreadPoolExecutor(max_workers=1))
    with patch("any_llm.providers.trustedrouter.trustedrouter.verify_gateway_attestation", side_effect=slow_verify):
        provider = _mock_provider(_chat_completion_handler(requests), verify_attestation=True)
        waiting = [
            asyncio.create_task(
                provider.acompletion(model="trustedrouter/auto", messages=[{"role": "user", "content": "hi"}])
            )
            for _ in range(20)
        ]
        await asyncio.sleep(0.05)
        # Unrelated work on the one-thread default executor still runs while 20 requests wait.
        assert await asyncio.wait_for(loop.run_in_executor(None, lambda: 42), timeout=2) == 42
        assert requests == []
        release.set()
        await asyncio.gather(*waiting)

    assert len(calls) == 1
    assert len(requests) == 20


@pytest.mark.asyncio
async def test_cancelled_waiter_does_not_cancel_the_shared_attempt() -> None:
    release = threading.Event()
    worker_errors: list[BaseException] = []
    requests: list[httpx.Request] = []

    def slow_verify(**_kwargs: Any) -> GatewayAttestation:
        assert release.wait(10)
        return _fake_gateway_attestation()

    original_run = TrustedrouterProvider._run_attestation_attempt

    def recording_run(self: TrustedrouterProvider, attempt: concurrent.futures.Future[None]) -> None:
        try:
            original_run(self, attempt)
        except BaseException as exc:  # pragma: no cover - only on regression
            worker_errors.append(exc)
            raise

    with (
        patch("any_llm.providers.trustedrouter.trustedrouter.verify_gateway_attestation", side_effect=slow_verify),
        patch.object(TrustedrouterProvider, "_run_attestation_attempt", recording_run),
    ):
        provider = _mock_provider(_chat_completion_handler(requests), verify_attestation=True)
        cancelled = asyncio.create_task(
            provider.acompletion(model="trustedrouter/auto", messages=[{"role": "user", "content": "hi"}])
        )
        survivor = asyncio.create_task(
            provider.acompletion(model="trustedrouter/auto", messages=[{"role": "user", "content": "hi"}])
        )
        await asyncio.sleep(0.05)
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled
        shared = provider._attestation_attempt_future
        assert shared is not None
        assert not shared.cancelled()
        release.set()
        await asyncio.wait_for(survivor, timeout=5)

    assert worker_errors == []
    assert provider.attestation is not None
    assert len(requests) == 1


@pytest.mark.asyncio
async def test_failed_thread_start_is_not_stored_and_the_next_request_retries() -> None:
    requests: list[httpx.Request] = []
    real_start = threading.Thread.start
    starts: list[str] = []

    def flaky_start(self: threading.Thread) -> None:
        if self.name == "trustedrouter-attestation" and not starts:
            starts.append("failed")
            msg = "can't start new thread"
            raise RuntimeError(msg)
        real_start(self)

    with (
        patch(
            "any_llm.providers.trustedrouter.trustedrouter.verify_gateway_attestation",
            return_value=_fake_gateway_attestation(),
        ),
        patch.object(threading.Thread, "start", flaky_start),
    ):
        provider = _mock_provider(_chat_completion_handler(requests), verify_attestation=True)
        with pytest.raises(RuntimeError, match="can't start new thread"):
            await provider.acompletion(model="trustedrouter/auto", messages=[{"role": "user", "content": "hi"}])
        assert provider._attestation_attempt_future is None
        assert requests == []
        await provider.acompletion(model="trustedrouter/auto", messages=[{"role": "user", "content": "hi"}])

    assert provider.attestation is not None
    assert len(requests) == 1


@pytest.mark.asyncio
async def test_aresponses_accepts_min_privacy_keyword_and_aliases() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": "resp-1",
                "object": "response",
                "created_at": 0,
                "model": "trustedrouter/auto",
                "status": "completed",
                "output": [],
                "parallel_tool_calls": False,
                "tool_choice": "auto",
                "tools": [],
            },
        )

    provider = _mock_provider(handler, min_privacy="zdr")
    caller_extra: dict[str, Any] = {"provider": {"allow_fallbacks": False}}
    for value, expected in (("e2e", "confidential"), ("E2EE", "confidential"), ("trusted", "trusted")):
        await provider.aresponses("trustedrouter/auto", "hi", min_privacy=value, extra_body=caller_extra)
        assert json.loads(requests[-1].content)["provider"] == {"allow_fallbacks": False, "min_privacy": expected}
    assert caller_extra == {"provider": {"allow_fallbacks": False}}

    with pytest.raises(ValueError, match="unsupported min_privacy"):
        await provider.aresponses("trustedrouter/auto", "hi", min_privacy="nope")
