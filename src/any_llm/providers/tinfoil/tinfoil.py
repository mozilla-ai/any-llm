"""Tinfoil: OpenAI-compatible inference served from attested secure enclaves."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import httpx
from openai import AsyncOpenAI
from typing_extensions import override

from any_llm.exceptions import UnsupportedParameterError
from any_llm.providers.openai.base import BaseOpenAIProvider

if TYPE_CHECKING:
    from tinfoil.client import VerificationDocument

    from any_llm.types.completion import CompletionParams

MISSING_PACKAGES_ERROR = None
try:
    from tinfoil import SecureClient
except ImportError as e:
    MISSING_PACKAGES_ERROR = e

SECURE_CLIENT_OPTIONS = ("enclave", "repo", "measurement", "transport", "attestation_bundle_url", "user_cache_secret")
"""Client options that configure Tinfoil's enclave verification rather than the OpenAI client."""

MODEL_HEADER = "X-Tinfoil-Model"
"""Names the request's model in plaintext beside its encrypted body.

A proxy between the client and the enclave reads it to allow-list, price or meter the request,
which it otherwise could not, and the enclave refuses a request whose header names another model
than its body, so the proxy can rely on it.
"""


MAX_OUTPUT_TOKENS_HEADER = "X-Tinfoil-Max-Output-Tokens"
"""Caps the request's output in plaintext beside its encrypted body.

The enclave enforces it in place of the limit inside the body, so a proxy that sets it to bound a
request would otherwise override the caller's own, lower limit. Sending the caller's limit here
keeps it in force and lets the proxy size its hold on it.
"""

_OUTPUT_LIMIT_FIELDS = ("max_tokens", "max_completion_tokens", "max_output_tokens")


async def _label_the_request(request: httpx.Request) -> None:
    """Copy the model and the output limit from the JSON body into headers, which a hook sees before encryption."""
    try:
        content = request.content
    except httpx.RequestNotRead:
        # A streamed body, such as a multipart upload, is not JSON and names neither.
        return
    if not content:
        return
    try:
        body = json.loads(content)
    except ValueError:
        return
    if not isinstance(body, dict):
        return
    model = body.get("model")
    # A header value must be printable ASCII; a model named otherwise is left for the body alone.
    if MODEL_HEADER not in request.headers and isinstance(model, str) and model.isascii() and model.isprintable():
        request.headers[MODEL_HEADER] = model
    limits = [
        body[field]
        for field in _OUTPUT_LIMIT_FIELDS
        if isinstance(body.get(field), int) and not isinstance(body[field], bool) and body[field] > 0
    ]
    if MAX_OUTPUT_TOKENS_HEADER not in request.headers and limits:
        request.headers[MAX_OUTPUT_TOKENS_HEADER] = str(min(limits))


class TinfoilProvider(BaseOpenAIProvider):
    """Provider for Tinfoil, whose OpenAI-compatible API runs inside secure hardware enclaves.

    Requests go through the `tinfoil` SDK's attested HTTP client, which verifies the enclave's
    attestation against the code published in `repo` (or a pinned `measurement`) and then encrypts
    request bodies to the enclave's attested key (`transport="ehbp"`, the default) or pins its TLS
    certificate (`transport="tls"`). A plain OpenAI client pointed at Tinfoil gets none of this,
    which is why this is a provider rather than a registry row.

    Creating the provider makes blocking network calls: without an `enclave`, it asks Tinfoil's
    router list for one, and it verifies that enclave's attestation before the first request.

    `api_base`, when given, is where requests are sent verbatim, as with the SDK's `base_url`; in
    `ehbp` mode it may be a proxy, while in `tls` mode it must be the verified enclave's origin.
    Every request names its model in the `X-Tinfoil-Model` header, and its output limit, when it
    sets one, in `X-Tinfoil-Max-Output-Tokens`, so a proxy can meter it without reading the body.
    The enclave enforces the limit header in place of the limit in the body, so an intermediary
    that rewrites headers can change the effective limit; the header keeps the caller's own limit
    visible to a proxy that honors it.

    `verification_document()` returns the record of that verification, to keep as evidence of
    which enclave and code served the requests, or to compare with what a proxy recorded.
    """

    API_BASE = None
    ENV_API_KEY_NAME = "TINFOIL_API_KEY"
    ENV_API_BASE_NAME = "TINFOIL_API_BASE"
    PROVIDER_NAME = "tinfoil"
    PROVIDER_DOCUMENTATION_URL = "https://docs.tinfoil.sh/sdk/python-sdk"

    SUPPORTS_COMPLETION_REASONING = True
    SUPPORTS_COMPLETION_IMAGE = True
    SUPPORTS_COMPLETION_PDF = False
    SUPPORTS_COMPLETION_N = False
    SUPPORTS_RESPONSES = True
    SUPPORTS_EMBEDDING = True
    SUPPORTS_MODERATION = False

    MISSING_PACKAGES_ERROR = MISSING_PACKAGES_ERROR

    @override
    def _init_client(self, api_key: str | None = None, api_base: str | None = None, **kwargs: Any) -> None:
        if "http_client" in kwargs:
            # The attested HTTP client is what verifies the enclave; replacing it would send
            # requests unverified.
            param = "http_client"
            msg = "Tinfoil requests must go through the tinfoil SDK's attested HTTP client."
            raise UnsupportedParameterError(param, self.PROVIDER_NAME, msg)
        secure_options = {name: kwargs.pop(name) for name in SECURE_CLIENT_OPTIONS if name in kwargs}
        secure_client = SecureClient(base_url=api_base, **secure_options)
        self._secure_client = secure_client
        # The tinfoil SDK builds an httpx client. Newer openai releases annotate `http_client` as an
        # httpx2 client but still accept httpx ones, which is what the SDK's own AsyncTinfoilAI relies on.
        http_client: Any = secure_client.make_secure_async_http_client()
        http_client.event_hooks["request"].append(_label_the_request)
        self.client = AsyncOpenAI(
            base_url=api_base or f"https://{secure_client.enclave}/v1/",
            api_key=api_key,
            http_client=http_client,
            **kwargs,
        )

    @staticmethod
    @override
    def _convert_completion_params(params: CompletionParams, **kwargs: Any) -> dict[str, Any]:
        """Name the caller's smallest output limit, which the conversion discards when both are set.

        The OpenAI client sends ``max_completion_tokens`` alone when a caller sets both limits, so
        the body no longer names the lower one by the time the request hook reads it. The header
        is set here, where the caller's own value is still known.
        """
        converted = BaseOpenAIProvider._convert_completion_params(params, **kwargs)
        limits = [
            value
            for value in (params.max_tokens, params.max_completion_tokens)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0
        ]
        if limits:
            headers = dict(converted.get("extra_headers") or {})
            headers.setdefault(MAX_OUTPUT_TOKENS_HEADER, str(min(limits)))
            converted["extra_headers"] = headers
        return converted

    def verification_document(self) -> VerificationDocument | None:
        """The tinfoil SDK's record of its latest verification of the enclave, or `None` before one.

        It names the enclave host, the code release and measurement, the hardware measurement, the
        enclave's TLS and HPKE keys, each verification step's outcome, and when it ran;
        `to_dict()` and `to_json()` serialize it. The SDK verifies again when the enclave's key
        rotates, so a later call can return a newer record than an earlier one.
        """
        return self._secure_client.get_verification_document()
