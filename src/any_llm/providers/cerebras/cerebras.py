from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

from typing_extensions import override

from any_llm.any_llm import AnyLLM
from any_llm.utils.reasoning import replay_reasoning_content_as_reasoning
from any_llm.utils.streaming import raise_on_incomplete_stream
from any_llm.utils.structured_output import get_strict_json_schema, is_structured_output_type

MISSING_PACKAGES_ERROR = None
try:
    import cerebras.cloud.sdk as cerebras
    from cerebras.cloud.sdk.types.chat.chat_completion import ChatChunkResponse

    from .utils import (
        _convert_models_list,
        _convert_response,
        _create_openai_chunk_from_cerebras_chunk,
    )
except ImportError as e:
    MISSING_PACKAGES_ERROR = e


if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence

    from any_llm.types.completion import ChatCompletion, ChatCompletionChunk, CompletionParams, CreateEmbeddingResponse
    from any_llm.types.model import Model


class CerebrasProvider(AnyLLM):
    """Cerebras Provider using the official Cerebras SDK."""

    PROVIDER_NAME = "cerebras"
    ENV_API_KEY_NAME = "CEREBRAS_API_KEY"
    ENV_API_BASE_NAME = "CEREBRAS_API_BASE"
    PROVIDER_DOCUMENTATION_URL = "https://docs.cerebras.ai/"

    SUPPORTS_COMPLETION_STREAMING = True
    SUPPORTS_COMPLETION = True
    SUPPORTS_COMPLETION_N = True
    SUPPORTS_RESPONSES = False
    SUPPORTS_COMPLETION_REASONING = True
    SUPPORTS_COMPLETION_IMAGE = False
    SUPPORTS_COMPLETION_PDF = False
    SUPPORTS_EMBEDDING = False
    SUPPORTS_LIST_MODELS = True
    SUPPORTS_BATCH = False
    SUPPORTS_RERANK = False

    # The Cerebras SDK accepts a per-request `timeout` on its client calls, so it forwards unchanged.
    TIMEOUT_SUPPORT = "native"
    MAX_RETRIES_SUPPORT = "native"

    MISSING_PACKAGES_ERROR = MISSING_PACKAGES_ERROR

    client: cerebras.AsyncCerebras

    @staticmethod
    @override
    def _convert_completion_params(params: CompletionParams, **kwargs: Any) -> dict[str, Any]:
        # Cerebras does not support providing reasoning effort
        converted_params = params.model_dump(
            exclude_none=True, exclude={"model_id", "messages", "stream", "stream_options"}
        )
        if converted_params.get("reasoning_effort") in ("auto", "none"):
            converted_params.pop("reasoning_effort")
        if params.stream and params.stream_options is not None:
            converted_params["stream_options"] = params.stream_options
        converted_params.update(kwargs)
        return converted_params

    @staticmethod
    @override
    def _convert_completion_response(response: Any) -> ChatCompletion:
        return _convert_response(response)

    @staticmethod
    @override
    def _convert_completion_chunk_response(response: Any, **kwargs: Any) -> ChatCompletionChunk:
        if isinstance(response, ChatChunkResponse):
            return _create_openai_chunk_from_cerebras_chunk(response)
        msg = f"Unsupported chunk type: {type(response)}"
        raise ValueError(msg)

    @staticmethod
    @override
    def _convert_embedding_params(params: Any, **kwargs: Any) -> dict[str, Any]:
        msg = "Cerebras does not support embeddings"
        raise NotImplementedError(msg)

    @staticmethod
    @override
    def _convert_embedding_response(response: Any) -> CreateEmbeddingResponse:
        msg = "Cerebras does not support embeddings"
        raise NotImplementedError(msg)

    @staticmethod
    @override
    def _convert_list_models_response(response: Any) -> Sequence[Model]:
        return _convert_models_list(response)

    @override
    def _init_client(self, api_key: str | None = None, api_base: str | None = None, **kwargs: Any) -> None:
        base_url = kwargs.pop("base_url", None) or api_base or None
        if base_url:
            # The SDK adds /v1 to every request path, so accept bases given with or without it.
            base_url = str(base_url).rstrip("/").removesuffix("/v1")
        self.client = cerebras.AsyncCerebras(api_key=api_key, base_url=base_url, **kwargs)

    async def _stream_completion_async(
        self,
        model: str,
        messages: list[dict[str, Any]],
        **kwargs: Any,
    ) -> AsyncIterator[ChatCompletionChunk]:
        cerebras_stream = await self.client.chat.completions.create(
            model=model,
            messages=messages,  # type: ignore[arg-type]
            stream=True,
            **kwargs,
        )

        stream = cast("cerebras.AsyncStream[ChatCompletion]", cerebras_stream)
        chunks = (self._convert_completion_chunk_response(chunk) async for chunk in stream)
        async for converted in raise_on_incomplete_stream(chunks, self.PROVIDER_NAME):
            yield converted

    @override
    async def _acompletion(
        self,
        params: CompletionParams,
        **kwargs: Any,
    ) -> ChatCompletion | AsyncIterator[ChatCompletionChunk]:
        params.messages = replay_reasoning_content_as_reasoning(params.messages)
        if params.response_format:
            # See https://inference-docs.cerebras.ai/capabilities/structured-outputs for guide to creating schema.
            # Cerebras rejects a strict schema that omits additionalProperties with
            # 400 "'additionalProperties' is required to be supplied and set to false", so the
            # schema has to be the strict variant to match the strict=True we send alongside it.
            if is_structured_output_type(params.response_format):
                params.response_format = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "response_schema",
                        "schema": get_strict_json_schema(params.response_format),
                        "strict": True,
                    },
                }

        completion_kwargs = self._convert_completion_params(params, **kwargs)

        if params.stream:
            return self._stream_completion_async(
                params.model_id,
                params.messages,
                **completion_kwargs,
            )

        response = await self.client.chat.completions.create(
            model=params.model_id,
            messages=params.messages,  # type: ignore[arg-type]
            **completion_kwargs,
        )

        if hasattr(response, "model_dump"):
            response_data = response.model_dump()
        else:
            msg = "Streaming responses are not supported in this context"
            raise ValueError(msg)

        return self._convert_completion_response(response_data)

    @override
    async def _alist_models(self, **kwargs: Any) -> Sequence[Model]:
        models_list = await self.client.models.list(**kwargs)
        return self._convert_list_models_response(models_list)
