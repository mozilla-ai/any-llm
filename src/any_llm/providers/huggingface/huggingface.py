from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from openai import AsyncOpenAI
from openai._streaming import AsyncStream
from openai.types.responses import Response as OpenAIResponse
from openai.types.responses import ResponseStreamEvent
from openresponses_types import ResponseResource
from pydantic import BaseModel
from typing_extensions import override

from any_llm.any_llm import AnyLLM
from any_llm.exceptions import ProviderError
from any_llm.types.completion import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionMessage,
    Choice,
    CompletionParams,
    CompletionUsage,
    CreateEmbeddingResponse,
    Reasoning,
)
from any_llm.types.model import Model
from any_llm.utils.structured_output import build_responses_text_format, is_structured_output_type

MISSING_PACKAGES_ERROR = None
try:
    from huggingface_hub import AsyncInferenceClient, HfApi

    from any_llm.providers.openai.xml_reasoning import wrap_chunks_with_xml_reasoning
    from any_llm.utils.reasoning import normalize_reasoning_from_provider_fields_and_xml_tags

    from .utils import (
        _convert_models_list,
        _convert_params,
        _create_openai_chunk_from_huggingface_chunk,
    )
except ImportError as e:
    MISSING_PACKAGES_ERROR = e

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence

    from huggingface_hub.inference._generated.types import (  # type: ignore[attr-defined]
        ChatCompletionStreamOutput as HuggingFaceChatCompletionStreamOutput,
    )

    from any_llm.types.responses import ParsedResponse, Response, ResponsesParams


def _normalize_tool_calls(tool_calls: list[dict[str, Any]] | None) -> None:
    """Coerce HF tool-call ``function.arguments`` to a string, in place.

    HuggingFace returns ``arguments: null`` for tool calls with no arguments (e.g. a
    parameterless function), but OpenAI's ``ChatCompletionMessage`` requires a string,
    so the raw payload fails validation. Default the missing arguments to ``"{}"``.
    """
    if not tool_calls:
        return
    for tool_call in tool_calls:
        function = tool_call.get("function")
        if isinstance(function, dict) and function.get("arguments") is None:
            function["arguments"] = "{}"


class HuggingfaceProvider(AnyLLM):
    """HuggingFace Provider using the new response conversion utilities."""

    PROVIDER_NAME = "huggingface"
    ENV_API_KEY_NAME = "HF_TOKEN"
    ENV_API_BASE_NAME = "HUGGINGFACE_API_BASE"
    PROVIDER_DOCUMENTATION_URL = "https://huggingface.co/docs/huggingface_hub/package_reference/inference_client"

    # OpenResponses router endpoint for the OpenResponses API
    OPENRESPONSES_ROUTER_URL = "https://evalstate-openresponses.hf.space/v1"

    # Lists every chat model Inference Providers serve, which the Hub's list_models does not filter to
    MODELS_ROUTER_URL = "https://router.huggingface.co/v1"

    SUPPORTS_COMPLETION_STREAMING = True
    SUPPORTS_COMPLETION = True
    SUPPORTS_COMPLETION_N = True
    SUPPORTS_RESPONSES = True
    SUPPORTS_COMPLETION_IMAGE = False
    SUPPORTS_COMPLETION_PDF = False
    SUPPORTS_COMPLETION_REASONING = False
    SUPPORTS_EMBEDDING = False
    SUPPORTS_LIST_MODELS = True
    SUPPORTS_BATCH = False
    SUPPORTS_RERANK = False

    # The HuggingFace client only accepts a timeout at construction, not on the per-request
    # chat_completion call, so a per-request `timeout` cannot be honored.
    TIMEOUT_SUPPORT = "unsupported"

    MISSING_PACKAGES_ERROR = MISSING_PACKAGES_ERROR

    client: AsyncInferenceClient
    responses_client: AsyncOpenAI

    @staticmethod
    @override
    def _convert_completion_params(params: CompletionParams, **kwargs: Any) -> dict[str, Any]:
        """Convert CompletionParams to kwargs for HuggingFace API."""
        return _convert_params(params, **kwargs)

    @staticmethod
    @override
    def _convert_completion_response(response: Any) -> ChatCompletion:
        """Convert HuggingFace response to OpenAI format."""
        # If it's already our ChatCompletion type, return it
        if isinstance(response, ChatCompletion):
            return response
        # Otherwise, validate it as our type
        return ChatCompletion.model_validate(response)

    @staticmethod
    @override
    def _convert_completion_chunk_response(response: Any, **kwargs: Any) -> ChatCompletionChunk:
        """Convert HuggingFace chunk response to OpenAI format."""
        return _create_openai_chunk_from_huggingface_chunk(response, chunk_id=kwargs.get("chunk_id"))

    @staticmethod
    @override
    def _convert_embedding_params(params: Any, **kwargs: Any) -> dict[str, Any]:
        """Convert embedding parameters for HuggingFace."""
        msg = "HuggingFace does not support embeddings"
        raise NotImplementedError(msg)

    @staticmethod
    @override
    def _convert_embedding_response(response: Any) -> CreateEmbeddingResponse:
        """Convert HuggingFace embedding response to OpenAI format."""
        msg = "HuggingFace does not support embeddings"
        raise NotImplementedError(msg)

    @staticmethod
    @override
    def _convert_list_models_response(response: Any) -> Sequence[Model]:
        """Convert HuggingFace list models response to OpenAI format."""
        return _convert_models_list(response)

    @override
    def _owned_clients(self) -> list[object]:
        return [self.client, self.responses_client]

    @override
    def _init_client(self, api_key: str | None = None, api_base: str | None = None, **kwargs: Any) -> None:
        """Create the inference and OpenResponses clients.

        ``bill_to`` names the Hugging Face organization that pays for Inference
        Providers usage; without it, Hugging Face bills the token's own account.
        """
        self.api_key = api_key
        self.api_base = api_base
        bill_to: str | None = kwargs.pop("bill_to", None)
        self.kwargs = kwargs
        inference_kwargs: dict[str, Any] = dict(kwargs)
        responses_kwargs: dict[str, Any] = dict(kwargs)
        if bill_to:
            inference_kwargs["bill_to"] = bill_to
            # AsyncOpenAI takes no bill_to, so it carries the header the inference client sends.
            responses_kwargs["default_headers"] = {"X-HF-Bill-To": bill_to}
        self.client = AsyncInferenceClient(
            base_url=api_base,
            token=api_key,
            **inference_kwargs,
        )
        self.responses_client = AsyncOpenAI(
            base_url=self.OPENRESPONSES_ROUTER_URL,
            api_key=api_key,
            **responses_kwargs,
        )

    async def _stream_completion_async(
        self,
        **kwargs: Any,
    ) -> AsyncIterator[ChatCompletionChunk]:
        response: AsyncIterator[HuggingFaceChatCompletionStreamOutput] = await self.client.chat_completion(**kwargs)

        async def chunk_iterator() -> AsyncIterator[ChatCompletionChunk]:
            # A choice that started must get a finish_reason. One that has it stays finished, even if a
            # later usage chunk repeats it without one; a stream that sent no choices ends normally.
            started: set[int] = set()
            finished: set[int] = set()
            # One id for the whole stream: OpenAI clients group chunks by it, so a
            # fresh id per chunk splits one reply into one message per token.
            stream_id = f"chatcmpl-{uuid.uuid4()}"
            async for chunk in response:
                converted = self._convert_completion_chunk_response(chunk, chunk_id=stream_id)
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

        async for chunk in wrap_chunks_with_xml_reasoning(chunk_iterator()):
            yield chunk

    @override
    async def _acompletion(
        self,
        params: CompletionParams,
        **kwargs: Any,
    ) -> ChatCompletion | AsyncIterator[ChatCompletionChunk]:
        converted_kwargs = self._convert_completion_params(params, **kwargs)

        if params.stream:
            converted_kwargs["stream"] = True
            return self._stream_completion_async(**converted_kwargs)

        response = await self.client.chat_completion(**converted_kwargs)

        data = response
        choices_out: list[Choice] = []
        for i, ch in enumerate(data.get("choices", [])):
            msg = ch.get("message", {})

            normalize_reasoning_from_provider_fields_and_xml_tags(msg)

            reasoning_obj = None
            if msg.get("reasoning") and isinstance(msg["reasoning"], dict):
                if "content" in msg["reasoning"]:
                    reasoning_obj = Reasoning(content=msg["reasoning"]["content"])

            _normalize_tool_calls(msg.get("tool_calls"))
            message = ChatCompletionMessage(
                role="assistant",
                content=msg.get("content"),
                tool_calls=msg.get("tool_calls"),
                reasoning=reasoning_obj,
            )
            choices_out.append(Choice(index=i, finish_reason=ch.get("finish_reason"), message=message))

        usage = None
        if data.get("usage"):
            u = data["usage"]
            usage = CompletionUsage(
                prompt_tokens=u.get("prompt_tokens", 0),
                completion_tokens=u.get("completion_tokens", 0),
                total_tokens=u.get("total_tokens", 0),
            )

        return ChatCompletion(
            id=data.get("id", ""),
            model=params.model_id,
            created=data.get("created", 0),
            object="chat.completion",
            choices=choices_out,
            usage=usage,
        )

    @override
    async def _alist_models(self, **kwargs: Any) -> Sequence[Model]:
        """List the chat models Inference Providers serve, or search the Hub when given its filters.

        With no filters this is the router's listing, whose models a chat
        completion can reach. Hub filters (``search``, ``inference_provider``,
        ``limit`` and the rest of ``HfApi.list_models``) search every repository.
        """
        if not kwargs:
            async with AsyncOpenAI(base_url=self.MODELS_ROUTER_URL, api_key=self.api_key, **self.kwargs) as router:
                page = await router.models.list()
            return [Model.model_validate(model) for model in page.data]
        client = HfApi(token=self.api_key)
        if kwargs.get("inference") is None and kwargs.get("inference_provider") is None:
            kwargs["inference"] = "warm"
        if kwargs.get("limit") is None:
            kwargs["limit"] = 20
        models_list = client.list_models(**kwargs)
        return self._convert_list_models_response(models_list)

    @override
    async def _aresponses(
        self, params: ResponsesParams, **kwargs: Any
    ) -> ResponseResource | Response | ParsedResponse[Any] | AsyncIterator[ResponseStreamEvent]:
        """Call OpenResponses API via HuggingFace router.

        See: https://huggingface.co/docs/inference-providers/guides/responses-api
        """
        response_format = params.response_format
        create_kwargs = params.model_dump(exclude_none=True, exclude={"response_format"})

        if is_structured_output_type(response_format):
            create_kwargs.pop("text", None)
            if issubclass(response_format, BaseModel):
                # openai>=3.42 overloads parse() on parse_as, which the spread kwargs could carry, so mypy infers Any.
                parsed: ParsedResponse[Any] = await self.responses_client.responses.parse(
                    text_format=response_format,
                    **create_kwargs,
                    **kwargs,
                )
                return parsed
            create_kwargs["text"] = build_responses_text_format(response_format)
        elif isinstance(response_format, dict):
            create_kwargs["text"] = {"format": response_format}

        response: Response | AsyncStream[ResponseStreamEvent] = await self.responses_client.responses.create(
            **create_kwargs, **kwargs
        )

        if isinstance(response, OpenAIResponse):
            # Structured output: return the raw Response so the base layer parses it into a ParsedResponse.
            if is_structured_output_type(response_format):
                return response
            return ResponseResource.model_validate(response.model_dump(warnings=False))

        if isinstance(response, AsyncStream):

            async def stream_iterator() -> AsyncIterator[ResponseStreamEvent]:
                async for event in response:
                    yield event

            return stream_iterator()

        msg = f"Responses API returned an unexpected type: {type(response)}"
        raise ValueError(msg)
