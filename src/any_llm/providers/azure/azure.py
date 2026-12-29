from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, cast

from typing_extensions import override

from any_llm.any_llm import AnyLLM
from any_llm.exceptions import MissingApiKeyError, ProviderError
from any_llm.utils.token_limit import resolve_output_token_limit

MISSING_PACKAGES_ERROR = None
try:
    from azure.ai.inference import aio
    from azure.core.credentials import AzureKeyCredential

    from .utils import (
        _convert_model_info_to_list,
        _convert_response,
        _convert_response_format,
        _create_openai_chunk_from_azure_chunk,
        _create_openai_embedding_response_from_azure,
        _ToolCallIndexer,
    )
except ImportError as e:
    MISSING_PACKAGES_ERROR = e

if TYPE_CHECKING:
    from collections.abc import AsyncIterable, AsyncIterator, Sequence

    from azure.ai.inference import aio  # noqa: TC004
    from azure.ai.inference.models import ChatCompletions, EmbeddingsResult, ModelInfo, StreamingChatCompletionsUpdate
    from azure.core.credentials_async import AsyncTokenCredential

    from any_llm.types.completion import ChatCompletion, ChatCompletionChunk, CompletionParams, CreateEmbeddingResponse
    from any_llm.types.model import Model

_BLOCKED_REDIRECT_HEADERS = ["Authorization", "x-ms-authorization-auxiliary", "api-key"]


class AzureProvider(AnyLLM):
    """Azure Provider using the official Azure AI Inference SDK.

    Supports two authentication modes:

    * **API key** (default): Set ``AZURE_API_KEY`` or pass ``api_key``.
    * **Microsoft Entra ID**: Pass a ``credential`` that implements the
      ``azure.core.credentials_async.AsyncTokenCredential`` protocol
      (e.g. ``DefaultAzureCredential``). When a ``credential`` is
      provided the ``api_key`` parameter is ignored. This is the
      recommended authentication method for Microsoft Foundry deployments.
    """

    PROVIDER_NAME = "azure"
    ENV_API_KEY_NAME = "AZURE_API_KEY"
    ENV_API_BASE_NAME = "AZURE_AI_CHAT_ENDPOINT"
    PROVIDER_DOCUMENTATION_URL = (
        "https://learn.microsoft.com/en-us/azure/foundry/foundry-models/concepts/models-sold-directly-by-azure"
    )
    SUPPORTS_COMPLETION_STREAMING = True
    SUPPORTS_COMPLETION_IMAGE = False
    SUPPORTS_COMPLETION_PDF = False
    SUPPORTS_EMBEDDING = True
    SUPPORTS_COMPLETION_REASONING = False
    SUPPORTS_COMPLETION = True
    SUPPORTS_RESPONSES = False
    SUPPORTS_LIST_MODELS = True
    SUPPORTS_BATCH = False
    SUPPORTS_RERANK = False

    # The Azure AI Inference SDK forwards unknown kwargs down azure-core's pipeline, where a
    # `timeout` is swallowed by the retry policy as an absolute retry budget and does not bound a
    # slow response, so it is left unsupported until a real per-request mapping is confirmed.
    # Set timeouts on the client via client_args instead.
    TIMEOUT_SUPPORT = "unsupported"

    MISSING_PACKAGES_ERROR = MISSING_PACKAGES_ERROR

    chat_client: aio.ChatCompletionsClient
    embeddings_client: aio.EmbeddingsClient

    @override
    def _verify_and_set_api_key(self, api_key: str | None = None) -> str | None:
        # Allow api_key to be None when a TokenCredential is used for
        # Microsoft Entra ID authentication.
        if not api_key:
            api_key = os.getenv(self.ENV_API_KEY_NAME)
        return api_key

    @override
    def _owned_clients(self) -> list[object]:
        return [self.chat_client, self.embeddings_client]

    @override
    def _init_client(self, api_key: str | None = None, api_base: str | None = None, **kwargs: Any) -> None:
        token_credential: AsyncTokenCredential | None = kwargs.pop("credential", None)

        if token_credential is not None:
            credential: AzureKeyCredential | AsyncTokenCredential = token_credential
        elif api_key:
            credential = AzureKeyCredential(api_key)
        else:
            raise MissingApiKeyError(self.PROVIDER_NAME, self.ENV_API_KEY_NAME)

        if not api_base:
            msg = (
                "For Azure, api_base is required. Check your deployment page for a URL like this - "
                "https://<model-deployment-name>.<region>.models.ai.azure.com"
            )
            raise ValueError(msg)

        # azure-core removes only its default sensitive headers when a redirect changes domain, and
        # the key travels in `api-key`.
        kwargs.setdefault("blocked_redirect_headers", _BLOCKED_REDIRECT_HEADERS)

        self.chat_client = aio.ChatCompletionsClient(
            endpoint=api_base,
            credential=credential,
            **kwargs,
        )
        self.embeddings_client = aio.EmbeddingsClient(
            endpoint=api_base,
            credential=credential,
            **kwargs,
        )

    async def _stream_completion_async(
        self,
        model: str,
        messages: list[dict[str, Any]],
        **kwargs: Any,
    ) -> AsyncIterator[ChatCompletionChunk]:
        """Handle streaming completion - extracted to avoid generator issues."""
        azure_stream = cast(
            "AsyncIterable[StreamingChatCompletionsUpdate]",
            await self.chat_client.complete(
                model=model,
                messages=messages,
                **kwargs,
            ),
        )

        indexer = _ToolCallIndexer()
        # A choice that started must get a finish_reason. One that has it stays finished, even if a
        # later usage chunk repeats it without one; a stream that sent no choices ends normally.
        started: set[int] = set()
        finished: set[int] = set()
        async for chunk in azure_stream:
            converted = _create_openai_chunk_from_azure_chunk(chunk, indexer)
            for choice in converted.choices:
                started.add(choice.index)
                if choice.finish_reason is not None:
                    finished.add(choice.index)
            yield converted
        if unfinished := started - finished:
            msg = (
                "The stream ended before the provider sent a finish_reason for choice(s) "
                f"{sorted(unfinished)}; the response is incomplete."
            )
            raise ProviderError(msg, provider_name=self.PROVIDER_NAME)

    @override
    async def _acompletion(
        self,
        params: CompletionParams,
        **kwargs: Any,
    ) -> ChatCompletion | AsyncIterator[ChatCompletionChunk]:
        """Create a chat completion using Azure AI Inference SDK."""
        call_kwargs = self._convert_completion_params(params, **kwargs)

        if params.stream:
            return self._stream_completion_async(
                params.model_id,
                params.messages,
                **call_kwargs,
            )

        response: ChatCompletions = cast(
            "ChatCompletions",
            await self.chat_client.complete(
                model=params.model_id,
                messages=params.messages,
                **call_kwargs,
            ),
        )

        return self._convert_completion_response(response)

    @override
    async def _alist_models(self, **kwargs: Any) -> Sequence[Model]:
        """List models via Azure AI Inference's ``/info`` route.

        Azure AI Inference has no catalog-listing endpoint; each endpoint is bound to a single
        deployed model, and ``get_model_info()`` describes that one model. This only works for
        Serverless API and Managed Compute endpoints - Azure raises ``HttpResponseError`` for
        GitHub Models and Azure OpenAI endpoints, which this lets propagate as-is.
        """
        response: ModelInfo = await self.chat_client.get_model_info(**kwargs)
        return self._convert_list_models_response(response)

    @override
    async def _aembedding(
        self,
        model: str,
        inputs: str | list[str],
        **kwargs: Any,
    ) -> CreateEmbeddingResponse:
        """Create embeddings using Azure AI Inference SDK."""
        embedding_kwargs = self._convert_embedding_params({}, **kwargs)

        response: EmbeddingsResult = await self.embeddings_client.embed(
            model=model,
            input=inputs if isinstance(inputs, list) else [inputs],
            **embedding_kwargs,
        )

        return self._convert_embedding_response(response)

    @staticmethod
    @override
    def _convert_completion_params(params: CompletionParams, **kwargs: Any) -> dict[str, Any]:
        """Convert CompletionParams to Azure AI Inference format."""
        if params.reasoning_effort in ("auto", "none"):
            params.reasoning_effort = None

        azure_response_format = None
        if params.response_format:
            azure_response_format = _convert_response_format(params.response_format)

        # stream_options is an OpenAI-only knob (the Messages bridge sets it to
        # request streaming usage); the Azure AI Inference SDK does not model it
        # and forwards unknown kwargs to the transport, which rejects it.
        call_kwargs = params.model_dump(
            exclude_none=True,
            exclude={"model_id", "messages", "response_format", "stream_options", "max_completion_tokens"},
        )
        if azure_response_format:
            call_kwargs["response_format"] = azure_response_format

        call_kwargs.update(kwargs)

        # `complete` has no `max_completion_tokens` argument, but gpt-5 and o-series deployments need that name
        # instead of `max_tokens`, so it goes into the request body through `model_extras`.
        if params.max_completion_tokens is not None:
            call_kwargs.pop("max_tokens", None)
            call_kwargs["model_extras"] = {
                **(call_kwargs.get("model_extras") or {}),
                "max_completion_tokens": resolve_output_token_limit(params),
                # Drops a `max_tokens` default set on the client, which the SDK would send as well.
                "max_tokens": None,
            }
        return call_kwargs

    @staticmethod
    @override
    def _convert_completion_response(response: Any) -> ChatCompletion:
        """Convert Azure ChatCompletions response to OpenAI ChatCompletion format."""
        return _convert_response(response)

    @staticmethod
    @override
    def _convert_completion_chunk_response(response: Any, **kwargs: Any) -> ChatCompletionChunk:
        """Convert Azure StreamingChatCompletionsUpdate to OpenAI ChatCompletionChunk format."""
        return _create_openai_chunk_from_azure_chunk(response)

    @staticmethod
    @override
    def _convert_embedding_params(params: Any, **kwargs: Any) -> dict[str, Any]:
        """Convert embedding parameters to Azure AI Inference format."""
        embedding_kwargs = {}
        if isinstance(params, dict):
            embedding_kwargs.update(params)
        embedding_kwargs.update(kwargs)
        return embedding_kwargs

    @staticmethod
    @override
    def _convert_embedding_response(response: Any) -> CreateEmbeddingResponse:
        """Convert Azure EmbeddingsResult to OpenAI CreateEmbeddingResponse format."""
        return _create_openai_embedding_response_from_azure(response)

    @staticmethod
    @override
    def _convert_list_models_response(response: Any) -> Sequence[Model]:
        """Convert Azure's single ModelInfo (from get_model_info) to an OpenAI Model list."""
        return _convert_model_info_to_list(response)
