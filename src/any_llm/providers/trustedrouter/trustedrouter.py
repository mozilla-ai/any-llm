"""TrustedRouter: OpenAI-compatible LLM router running in GCP Confidential Space."""

from __future__ import annotations

import asyncio
import concurrent.futures
import threading
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from typing_extensions import override

from any_llm.exceptions import AnyLLMError, ProviderError
from any_llm.providers.openai.base import BaseOpenAIProvider
from any_llm.providers.trustedrouter.attestation import (
    DEFAULT_TRUST_RELEASE_URL,
    GCP_JWKS_URI,
    AttestationPolicy,
    AttestationVerificationError,
    GatewayAttestation,
    verify_gateway_attestation,
)
from any_llm.providers.trustedrouter.utils import _convert_models_list, merge_min_privacy, normalize_min_privacy
from any_llm.utils.exception_handler import provider_exception_handler

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Mapping, Sequence

    from openresponses_types import ResponseResource

    from any_llm.types.completion import ChatCompletion, ChatCompletionChunk, CompletionParams, CreateEmbeddingResponse
    from any_llm.types.model import Model
    from any_llm.types.responses import ParsedResponse, Response, ResponsesParams, ResponseStreamEvent


class TrustedrouterProvider(BaseOpenAIProvider):
    """Provider for TrustedRouter, an OpenAI-compatible router in Google Confidential Space.

    TrustedRouter serves chat completions, streaming, Responses API, embeddings, and a live
    model catalog from an OpenAI-compatible gateway running on Intel TDX hardware enclaves.

    Extra client options accepted by ``AnyLLM.create("trustedrouter", ...)``:
    - ``min_privacy``: optional default privacy tier (``"any"``, ``"no_store"``, ``"zdr"``,
      ``"confidential"``, ``"trusted"``, or the aliases ``"e2e"``/``"e2ee"`` for ``"confidential"``)
      merged into ``extra_body["provider"]["min_privacy"]``. Aliases are sent as ``"confidential"``.
      May also be passed per request on ``completion``/``responses``/``embedding``.
    - ``verify_attestation``: when ``True``, fetches ``GET <origin>/attestation?nonce=<hex>``
      and verifies the Google Confidential Space RS256 JWT against Google's JWKS, the release
      manifest at ``trust_release_url``, the fresh challenge nonce, and (for ``https://``
      endpoints) the peer TLS leaf certificate presented on that ``/attestation`` connection.
      Verification applies to the ``/attestation`` fetch only and does not pin the TLS leaf
      certificate on subsequent inference connections made by the underlying OpenAI client.
      Requires an ``https://`` API base, since attestation over ``http://`` can't cover the
      connection that carries the API key and prompts. Off by default to avoid blocking network
      calls during client construction. When the provider is constructed inside a running event
      loop (as the async ``acompletion``/``aresponses``/``aembedding`` helpers do), verification
      runs in a worker thread before the first request instead, and no request is sent unless it
      succeeds. Call ``verify_gateway_attestation()`` or ``await averify_gateway_attestation()``
      at any time to verify on demand.
    - ``trust_release_url``: override the release manifest URL
      (default: ``https://trust.trustedrouter.com/gcp-release.json``).
    - ``attestation_jwks_url``: override Google's Confidential Space JWKS URL.
    - ``attestation_timeout``: timeout in seconds for attestation HTTP fetches (default: ``10.0``).
    - ``attestation_policy`` / ``attestation_jwks``: optional pre-built policy or JWKS dict,
      stored as defaults for subsequent ``verify_gateway_attestation()`` calls unless overridden.
      Passing ``trust_release_url`` (or ``jwks_url``) to ``verify_gateway_attestation()`` without a
      ``policy`` (or ``jwks``) fetches from that URL instead of using the stored default.
    """

    API_BASE = "https://api.trustedrouter.com/v1"
    ENV_API_KEY_NAME = "TRUSTEDROUTER_API_KEY"
    ENV_API_BASE_NAME = "TRUSTEDROUTER_API_BASE"
    PROVIDER_NAME = "trustedrouter"
    PROVIDER_DOCUMENTATION_URL = "https://trustedrouter.com/docs"

    SUPPORTS_COMPLETION = True
    SUPPORTS_COMPLETION_STREAMING = True
    SUPPORTS_COMPLETION_REASONING = True
    SUPPORTS_COMPLETION_IMAGE = True
    SUPPORTS_COMPLETION_PDF = False
    SUPPORTS_COMPLETION_N = False
    SUPPORTS_RESPONSES = True
    SUPPORTS_EMBEDDING = True
    SUPPORTS_MODERATION = False
    SUPPORTS_LIST_MODELS = True
    SUPPORTS_BATCH = False
    SUPPORTS_IMAGE_GENERATION = False
    SUPPORTS_RERANK = False

    _default_min_privacy: str | None = None
    _effective_api_base: str = API_BASE
    _trust_release_url: str = DEFAULT_TRUST_RELEASE_URL
    _attestation_jwks_url: str = GCP_JWKS_URI
    _attestation_timeout: float = 10.0
    _attestation_policy: AttestationPolicy | None = None
    _attestation_jwks: Mapping[str, Any] | None = None
    _attestation_pending: bool = False
    _attestation_attempt_future: concurrent.futures.Future[None] | None = None
    attestation: GatewayAttestation | None = None

    @staticmethod
    @override
    def _classify_exception(exception: Exception) -> type[AnyLLMError] | None:
        if isinstance(exception, AttestationVerificationError):
            return ProviderError
        return None

    @override
    def _init_client(self, api_key: str | None = None, api_base: str | None = None, **kwargs: Any) -> None:
        verify_attestation = bool(kwargs.pop("verify_attestation", False))
        trust_release_url: str = kwargs.pop("trust_release_url", DEFAULT_TRUST_RELEASE_URL)
        attestation_jwks_url: str = kwargs.pop("attestation_jwks_url", GCP_JWKS_URI)
        attestation_timeout: float = kwargs.pop("attestation_timeout", 10.0)
        attestation_policy: AttestationPolicy | None = kwargs.pop("attestation_policy", None)
        attestation_jwks: Mapping[str, Any] | None = kwargs.pop("attestation_jwks", None)
        min_privacy: str | None = kwargs.pop("min_privacy", None)

        self._default_min_privacy = normalize_min_privacy(min_privacy) if min_privacy is not None else None
        self._effective_api_base = api_base or self.API_BASE
        self._trust_release_url = trust_release_url
        self._attestation_jwks_url = attestation_jwks_url
        self._attestation_timeout = attestation_timeout
        self._attestation_policy = attestation_policy
        self._attestation_jwks = attestation_jwks
        self.attestation = None
        self._attestation_lock = threading.Lock()
        self._attestation_pending = False
        self._attestation_attempt_future = None

        if verify_attestation:
            _require_https_api_base(self._effective_api_base)
            if _event_loop_running():
                # Don't block the running loop with network fetches; verify in a worker thread
                # before the first request instead (see _ensure_attestation).
                self._attestation_pending = True
            else:
                self.attestation = verify_gateway_attestation(
                    api_base=self._effective_api_base,
                    trust_release_url=trust_release_url,
                    jwks_url=attestation_jwks_url,
                    timeout=attestation_timeout,
                    policy=attestation_policy,
                    jwks=attestation_jwks,
                )

        super()._init_client(api_key=api_key, api_base=self._effective_api_base, **kwargs)

    def verify_gateway_attestation(
        self,
        *,
        trust_release_url: str | None = None,
        jwks_url: str | None = None,
        timeout: float | None = None,
        policy: AttestationPolicy | None = None,
        jwks: Mapping[str, Any] | None = None,
    ) -> GatewayAttestation:
        """Fetch and verify the gateway's Confidential Space attestation on demand.

        Verifies the JWT, release image pins, fresh challenge nonce, and (for ``https://``
        endpoints) the peer TLS leaf certificate presented during the ``/attestation`` fetch.
        Does not pin TLS certificates on subsequent inference connections made by ``self.client``.
        """
        try:
            _require_https_api_base(self._effective_api_base)
            result = verify_gateway_attestation(
                api_base=self._effective_api_base,
                trust_release_url=self._trust_release_url if trust_release_url is None else trust_release_url,
                jwks_url=self._attestation_jwks_url if jwks_url is None else jwks_url,
                timeout=self._attestation_timeout if timeout is None else timeout,
                policy=policy if policy is not None or trust_release_url is not None else self._attestation_policy,
                jwks=jwks if jwks is not None or jwks_url is not None else self._attestation_jwks,
            )
        except Exception as exc:
            provider_exception_handler(self)(exc)
            raise  # pragma: no cover
        self.attestation = result
        if trust_release_url is None and jwks_url is None and policy is None and jwks is None:
            # Same inputs as the deferred startup check, so it no longer needs to run.
            self._attestation_pending = False
        return result

    async def averify_gateway_attestation(
        self,
        *,
        trust_release_url: str | None = None,
        jwks_url: str | None = None,
        timeout: float | None = None,  # noqa: ASYNC109  # per-request HTTP timeout for the attestation fetches
        policy: AttestationPolicy | None = None,
        jwks: Mapping[str, Any] | None = None,
    ) -> GatewayAttestation:
        """Async ``verify_gateway_attestation()`` that runs the fetches in a worker thread."""
        return await asyncio.to_thread(
            self.verify_gateway_attestation,
            trust_release_url=trust_release_url,
            jwks_url=jwks_url,
            timeout=timeout,
            policy=policy,
            jwks=jwks,
        )

    def _attestation_attempt(self) -> concurrent.futures.Future[None]:
        """Return the deferred attestation already running, or start one on its own thread.

        Every waiting request shares one attempt, so waiting doesn't hold executor threads.
        A failed attempt is replaced by a fresh one on the next request.
        """
        with self._attestation_lock:
            attempt = self._attestation_attempt_future
            if attempt is None or attempt.done():
                attempt = concurrent.futures.Future()
                # A running future can't be cancelled, so a cancelled waiter (asyncio.wrap_future
                # cancels its source) never cancels the attempt the other waiters share.
                attempt.set_running_or_notify_cancel()
                worker = threading.Thread(
                    target=self._run_attestation_attempt,
                    args=(attempt,),
                    name="trustedrouter-attestation",
                    daemon=True,
                )
                try:
                    worker.start()
                except Exception as exc:  # e.g. RuntimeError("can't start new thread")
                    # Not stored, so the next request starts a fresh attempt.
                    attempt.set_exception(exc)
                    return attempt
                self._attestation_attempt_future = attempt
            return attempt

    def _run_attestation_attempt(self, attempt: concurrent.futures.Future[None]) -> None:
        try:
            self.verify_gateway_attestation()
        except Exception as exc:  # handed to every waiting request
            attempt.set_exception(exc)
        else:
            attempt.set_result(None)

    async def _ensure_attestation(self) -> None:
        """Finish attestation deferred from construction before any request is sent (fail closed)."""
        if self._attestation_pending:
            await asyncio.wrap_future(self._attestation_attempt())

    @override
    async def aresponses(self, *args: Any, **kwargs: Any) -> Any:
        """Accept the per-request ``min_privacy`` option, which ``ResponsesParams`` doesn't model.

        It is moved into ``extra_body["provider"]["min_privacy"]`` before the public parameters
        are validated, without changing the caller's dictionaries.
        """
        min_privacy = kwargs.pop("min_privacy", None)
        if min_privacy is not None:
            merge_min_privacy(kwargs, min_privacy=min_privacy, default_min_privacy=None)
        return await super().aresponses(*args, **kwargs)

    @override
    async def _alist_models(self, **kwargs: Any) -> Sequence[Model]:
        await self._ensure_attestation()
        return await super()._alist_models(**kwargs)

    @staticmethod
    @override
    def _convert_list_models_response(response: Any) -> Sequence[Model]:
        """Convert TrustedRouter list models response to filtered, valid Model objects."""
        return _convert_models_list(response)

    @staticmethod
    @override
    def _convert_completion_params(params: CompletionParams, **kwargs: Any) -> dict[str, Any]:
        """Convert CompletionParams to kwargs for TrustedRouter API, including ``min_privacy``."""
        min_privacy = kwargs.pop("min_privacy", None)
        converted_params = BaseOpenAIProvider._convert_completion_params(params, **kwargs)
        merge_min_privacy(converted_params, min_privacy=min_privacy, default_min_privacy=None)
        return converted_params

    @override
    async def _acompletion(
        self, params: CompletionParams, **kwargs: Any
    ) -> ChatCompletion | AsyncIterator[ChatCompletionChunk]:
        min_privacy = kwargs.pop("min_privacy", None)
        merge_min_privacy(kwargs, min_privacy=min_privacy, default_min_privacy=self._default_min_privacy)
        await self._ensure_attestation()
        return await super()._acompletion(params, **kwargs)

    @override
    async def _aresponses(
        self, params: ResponsesParams, **kwargs: Any
    ) -> ResponseResource | Response | ParsedResponse[Any] | AsyncIterator[ResponseStreamEvent]:
        min_privacy = kwargs.pop("min_privacy", None)
        merge_min_privacy(kwargs, min_privacy=min_privacy, default_min_privacy=self._default_min_privacy)
        await self._ensure_attestation()
        return await super()._aresponses(params, **kwargs)

    @override
    async def _aembedding(
        self,
        model: str,
        inputs: str | list[str],
        **kwargs: Any,
    ) -> CreateEmbeddingResponse:
        min_privacy = kwargs.pop("min_privacy", None)
        merge_min_privacy(kwargs, min_privacy=min_privacy, default_min_privacy=self._default_min_privacy)
        await self._ensure_attestation()
        return await super()._aembedding(model, inputs, **kwargs)


def _event_loop_running() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def _require_https_api_base(api_base: str) -> None:
    try:
        scheme = urlsplit(api_base).scheme
    except ValueError:
        scheme = ""
    if scheme != "https":
        msg = (
            f"verify_attestation requires an https:// TrustedRouter api_base, got {api_base!r}; "
            "attestation over http:// can't protect the connection that carries the API key and prompts"
        )
        raise AttestationVerificationError(msg)
