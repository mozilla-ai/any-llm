from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from anthropic import AsyncAnthropic
from openai import AsyncOpenAI
from typing_extensions import override

from any_llm.exceptions import UnsupportedParameterError
from any_llm.providers.openai.base import BaseOpenAIProvider
from any_llm.types.messages import MessageResponse
from any_llm.utils.messages_compat import (
    anthropic_client_kwargs,
    prepare_blocks_for_native_messages,
    sampling_params_in_extra_body,
    stream_native_messages,
)
from any_llm.utils.structured_output import is_structured_output_type

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from anthropic.types.beta.parsed_beta_message import ParsedBetaMessage
    from anthropic.types.parsed_message import ParsedMessage

    from any_llm.types.messages import MessagesParams, MessageStreamEvent

# Meta's Messages docs state these return HTTP 400 (`stop_sequences`, `top_k`) or are simply
# not part of its documented request shape (`container`, plus `prompt_cache_key`, which Meta
# documents only for Chat Completions/Responses). Reject them client-side with a clear error
# instead of letting the SDK or the API surface an opaque 400/TypeError.
_MESSAGES_UNSUPPORTED_PARAMS = ("container", "prompt_cache_key", "stop_sequences", "top_k")


def _derive_anthropic_base(openai_base: str) -> str:
    """Derive the Anthropic SDK base URL from the OpenAI SDK one.

    Meta's OpenAI-compatible endpoints live under `.../v1` (the OpenAI SDK appends
    `/chat/completions`, `/responses`, etc. itself); the Anthropic SDK appends
    `/v1/messages` itself, so it needs the bare host instead. Trailing slashes are
    normalized first so a `.../v1/` override still strips down to the bare host.
    """
    return openai_base.rstrip("/").removesuffix("/v1")


class MetaProvider(BaseOpenAIProvider):
    """Meta Model API provider.

    Chat Completions and Responses are OpenAI-SDK compatible and served through the
    inherited `BaseOpenAIProvider` machinery. The Messages API is served natively through
    the Anthropic SDK, pointed at Meta's Anthropic-compatible endpoint, rather than through
    any-llm's default Messages<->Completions bridge, so that `thinking` blocks and native
    `tool_use` blocks survive the round trip (a bridged conversion would drop both). Meta's
    Messages endpoint documents a narrower field set than genuine Anthropic, though: fields
    it explicitly 400s on or doesn't document at all (`container`, `prompt_cache_key`,
    `stop_sequences`, `top_k`) are rejected client-side rather than forwarded, see `_amessages`.
    """

    PROVIDER_NAME = "meta"
    ENV_API_KEY_NAME = "MODEL_API_KEY"
    ENV_API_BASE_NAME = "META_API_BASE"
    API_BASE = "https://api.meta.ai/v1"
    PROVIDER_DOCUMENTATION_URL = "https://dev.meta.ai/docs"
    PROMPT_CACHE_KEY_SUPPORT = "supported"

    # Flags below are set from https://dev.meta.ai/docs; this is a community-tier provider
    # (no repo-held MODEL_API_KEY), so none of these request paths have been exercised
    # against the live endpoint yet. Whoever runs the live-verification snippet from
    # CONTRIBUTING.md before merge should correct any flag that turns out to be wrong.
    SUPPORTS_COMPLETION_STREAMING = True
    SUPPORTS_COMPLETION = True
    SUPPORTS_RESPONSES = True
    # reasoning_content is documented as redacted-empty for external callers on Chat
    # Completions; flip to True once verified against the live endpoint.
    SUPPORTS_COMPLETION_REASONING = False
    SUPPORTS_COMPLETION_IMAGE = True
    SUPPORTS_COMPLETION_PDF = True
    SUPPORTS_EMBEDDING = False
    SUPPORTS_MODERATION = False
    SUPPORTS_LIST_MODELS = True
    SUPPORTS_BATCH = False
    SUPPORTS_IMAGE_GENERATION = False
    SUPPORTS_RERANK = False
    SUPPORTS_MESSAGES_NATIVE = True

    client: AsyncOpenAI
    _anthropic_client: AsyncAnthropic

    @override
    def _owned_clients(self) -> list[object]:
        return [self.client, self._anthropic_client]

    @override
    def _init_client(self, api_key: str | None = None, api_base: str | None = None, **kwargs: Any) -> None:
        resolved_base = api_base or self.API_BASE
        self.client = AsyncOpenAI(base_url=resolved_base, api_key=api_key, **kwargs)
        # Meta's Anthropic-compatible endpoint expects `Authorization: Bearer`, which the
        # Anthropic SDK only sends via `auth_token`; `api_key` would send `x-api-key` instead.
        self._anthropic_client = AsyncAnthropic(
            auth_token=api_key,
            base_url=_derive_anthropic_base(resolved_base),
            **anthropic_client_kwargs(kwargs),
        )

    @override
    async def _amessages(
        self, params: MessagesParams, **kwargs: Any
    ) -> MessageResponse | ParsedMessage[Any] | ParsedBetaMessage[Any] | AsyncIterator[MessageStreamEvent]:
        """Native Anthropic Messages API pass-through.

        Meta's translation layer does not document support for Anthropic's context
        management or beta primitives, so those are rejected rather than silently dropped.
        Likewise `container` (not documented for Meta Messages), `prompt_cache_key`
        (documented only for Chat Completions/Responses), and `stop_sequences`/`top_k`
        (documented to 400 on Messages) are rejected client-side instead of being forwarded
        to the Anthropic SDK or the Meta endpoint.
        """
        if params.safeguards is not None or params.context_management is not None or params.betas:
            msg = "safeguards, context_management and betas are not supported by the Meta Messages API"
            raise NotImplementedError(msg)

        for param_name in _MESSAGES_UNSUPPORTED_PARAMS:
            if getattr(params, param_name) is not None:
                raise UnsupportedParameterError(param_name, self.PROVIDER_NAME)

        if params.output_format is not None:
            if params.stream:
                # The native path below makes non-streaming calls only, so refuse rather than
                # silently dropping `stream`.
                msg = "stream is not supported for output_format"
                raise ValueError(msg)
            native_kwargs = params.model_dump(
                exclude_none=True, exclude={"output_format", "stream", "betas", "context_management"}
            )
            native_kwargs["messages"] = prepare_blocks_for_native_messages(native_kwargs["messages"])
            native_kwargs.update(kwargs)
            native_kwargs = sampling_params_in_extra_body(native_kwargs)
            if is_structured_output_type(params.output_format):
                return await self._anthropic_client.messages.parse(output_format=params.output_format, **native_kwargs)
            message = await self._anthropic_client.messages.create(
                output_config=cast("Any", params.output_format), **native_kwargs
            )
            return self._convert_native_message_to_response(message)

        api_kwargs = params.model_dump(exclude_none=True, exclude={"betas", "context_management"})
        api_kwargs.pop("stream", None)
        api_kwargs["messages"] = prepare_blocks_for_native_messages(api_kwargs["messages"])
        api_kwargs.update(kwargs)
        api_kwargs = sampling_params_in_extra_body(api_kwargs)

        if params.stream:
            return self._stream_messages_async(**api_kwargs)

        message = await self._anthropic_client.messages.create(**api_kwargs)
        return self._convert_native_message_to_response(message)

    def _stream_messages_async(self, **kwargs: Any) -> AsyncIterator[MessageStreamEvent]:
        """Stream Meta's native /v1/messages endpoint, yielding typed any-llm event models."""
        return stream_native_messages(self._anthropic_client, **kwargs)

    @staticmethod
    def _convert_native_message_to_response(message: Any) -> MessageResponse:
        return MessageResponse.model_validate(message, from_attributes=True)
