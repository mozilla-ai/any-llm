"""Tinfoil: OpenAI-compatible inference served from attested secure enclaves."""

from __future__ import annotations

import asyncio
import json
import threading
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

import httpx
from openai import AsyncOpenAI
from typing_extensions import override

from any_llm.exceptions import UnsupportedParameterError
from any_llm.providers.openai.base import BaseOpenAIProvider

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence

    from openresponses_types import ResponseResource
    from tinfoil.client import VerificationDocument

    from any_llm.types.completion import ChatCompletion, ChatCompletionChunk, CompletionParams, CreateEmbeddingResponse
    from any_llm.types.model import Model
    from any_llm.types.responses import ParsedResponse, Response, ResponsesParams, ResponseStreamEvent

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

PUBLIC_API_BASE = "https://inference.tinfoil.sh/v1/"
"""Where Tinfoil's routers serve the OpenAI API, and so its model list, which needs no attestation."""

_OUTPUT_LIMIT_FIELDS = ("max_tokens", "max_completion_tokens", "max_output_tokens")

_CALLER_MAX_TOKENS: ContextVar[int | None] = ContextVar("tinfoil_caller_max_tokens", default=None)
"""The caller's `max_tokens`, which the conversion discards when a request sets both limits.

The request hook reads the body, where only `max_completion_tokens` survives. Every completion
sets this, including to `None`, so a request cannot inherit the previous one's limit.
"""


def _as_limit(value: object) -> int | None:
    """`value` if a header can carry it as a limit, which only a positive integer can."""
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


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
    limits = [limit for field in _OUTPUT_LIMIT_FIELDS if (limit := _as_limit(body.get(field))) is not None]
    # The conversion drops `max_tokens` from a request that sets both limits, and the value it
    # carried belongs to that request: a body naming `max_completion_tokens` is such a request.
    caller_limit = _CALLER_MAX_TOKENS.get()
    if caller_limit is not None and "max_completion_tokens" in body:
        limits.append(caller_limit)
    # A header the caller set wins. `request.headers` holds the ones the client merged in, from
    # its defaults as well as the request, and membership in it ignores case.
    if MAX_OUTPUT_TOKENS_HEADER not in request.headers and limits:
        request.headers[MAX_OUTPUT_TOKENS_HEADER] = str(min(limits))


class TinfoilProvider(BaseOpenAIProvider):
    """Provider for Tinfoil, whose OpenAI-compatible API runs inside secure hardware enclaves.

    Requests go through the `tinfoil` SDK's attested HTTP client, which verifies the enclave's
    attestation against the code published in `repo` (or a pinned `measurement`) and then encrypts
    request bodies to the enclave's attested key (`transport="ehbp"`, the default) or pins its TLS
    certificate (`transport="tls"`). A plain OpenAI client pointed at Tinfoil gets none of this,
    which is why this is a provider rather than a registry row.

    The first request that needs the enclave makes blocking network calls: without an `enclave`,
    it asks Tinfoil's router list for one, and it verifies that enclave's attestation. Creating the
    provider and listing models make none, since Tinfoil publishes its model list in the clear.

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
        self._api_key = api_key
        self._api_base = api_base
        self._secure_options = {name: kwargs.pop(name) for name in SECURE_CLIENT_OPTIONS if name in kwargs}
        self._client_options = kwargs
        self._secure_client: SecureClient | None = None
        self._attested_client: AsyncOpenAI | None = None
        self._attesting = threading.Lock()

    @override
    def _owned_clients(self) -> list[object]:
        # Read the attribute, not the `client` property, which would verify an enclave just to close it.
        return [] if self._attested_client is None else [self._attested_client]

    # The base class declares `client` as an attribute, which mypy cannot mark as overridden by a property.
    @property  # type: ignore[explicit-override]
    def client(self) -> AsyncOpenAI:
        """The OpenAI client on the attested HTTP client, built and verified on first use.

        Building it blocks on network calls, so the async methods build it in a worker thread first.
        """
        with self._attesting:
            if self._attested_client is None:
                self._attested_client = self._attest_blocking()
        return self._attested_client

    @client.setter
    def client(self, value: AsyncOpenAI) -> None:
        """Replace the client, which then carries no verification document; for tests that stub Tinfoil."""
        self._attested_client = value
        self._secure_client = None

    def _attest_blocking(self) -> AsyncOpenAI:
        """Pick and verify an enclave, and build the OpenAI client on its attested HTTP client."""
        secure_client = SecureClient(base_url=self._api_base, **self._secure_options)
        # The tinfoil SDK builds an httpx client. Newer openai releases annotate `http_client` as an
        # httpx2 client but still accept httpx ones, which is what the SDK's own AsyncTinfoilAI relies on.
        http_client: Any = secure_client.make_secure_async_http_client()
        http_client.event_hooks["request"].append(_label_the_request)
        client = AsyncOpenAI(
            base_url=self._api_base or f"https://{secure_client.enclave}/v1/",
            api_key=self._api_key,
            http_client=http_client,
            **self._client_options,
        )
        self._secure_client = secure_client
        return client

    async def _attest(self) -> None:
        """Build the attested client off the event loop, which its blocking verification would stall."""
        if self._attested_client is None:
            await asyncio.to_thread(lambda: self.client)

    @override
    async def _acompletion(
        self, params: CompletionParams, **kwargs: Any
    ) -> ChatCompletion | AsyncIterator[ChatCompletionChunk]:
        await self._attest()
        return await super()._acompletion(params, **kwargs)

    @override
    async def _aresponses(
        self, params: ResponsesParams, **kwargs: Any
    ) -> ResponseResource | Response | ParsedResponse[Any] | AsyncIterator[ResponseStreamEvent]:
        await self._attest()
        return await super()._aresponses(params, **kwargs)

    @override
    async def _aembedding(self, model: str, inputs: str | list[str], **kwargs: Any) -> CreateEmbeddingResponse:
        await self._attest()
        return await super()._aembedding(model, inputs, **kwargs)

    @override
    async def _alist_models(self, **kwargs: Any) -> Sequence[Model]:
        """Read Tinfoil's model list, which it publishes in the clear, without verifying an enclave."""
        enclave = self._secure_options.get("enclave")
        base_url = self._api_base or (f"https://{enclave}/v1/" if enclave else PUBLIC_API_BASE)
        async with AsyncOpenAI(base_url=base_url, api_key=self._api_key, **self._client_options) as client:
            response = await client.models.list(**kwargs)
        return self._convert_list_models_response(response)

    @staticmethod
    @override
    def _convert_completion_params(params: CompletionParams, **kwargs: Any) -> dict[str, Any]:
        """Carry the caller's `max_tokens` past a conversion that discards it when both limits are set.

        A lone `max_tokens` is renamed to `max_completion_tokens` and the body still names it, so
        only the limit the conversion drops needs carrying to the request hook.
        """
        converted = BaseOpenAIProvider._convert_completion_params(params, **kwargs)
        dropped = params.max_tokens if params.max_completion_tokens is not None else None
        _CALLER_MAX_TOKENS.set(_as_limit(dropped))
        return converted

    def verification_document(self) -> VerificationDocument | None:
        """The tinfoil SDK's record of its latest verification of the enclave, or `None` before one.

        It names the enclave host, the code release and measurement, the hardware measurement, the
        enclave's TLS and HPKE keys, each verification step's outcome, and when it ran;
        `to_dict()` and `to_json()` serialize it. The SDK verifies again when the enclave's key
        rotates, so a later call can return a newer record than an earlier one.
        """
        return None if self._secure_client is None else self._secure_client.get_verification_document()
