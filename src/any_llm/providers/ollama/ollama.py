from __future__ import annotations

import base64
import uuid
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal

from typing_extensions import override

from any_llm.any_llm import AnyLLM
from any_llm.exceptions import InvalidRequestError, ProviderError
from any_llm.logging import logger
from any_llm.utils.embedding import apply_encoding_format, pop_encoding_format
from any_llm.utils.structured_output import get_json_schema, is_structured_output_type

MISSING_PACKAGES_ERROR = None
try:
    from ollama import AsyncClient

    from any_llm.providers.openai.xml_reasoning import wrap_chunks_with_xml_reasoning

    from .utils import (
        _convert_models_list,
        _convert_tool_calls,
        _create_chat_completion_from_ollama_response,
        _create_openai_chunk_from_ollama_chunk,
        _create_openai_embedding_response_from_ollama,
    )
except ImportError as e:
    MISSING_PACKAGES_ERROR = e

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence

    from ollama import AsyncClient  # noqa: TC004
    from ollama import ChatResponse as OllamaChatResponse

    from any_llm.types.completion import ChatCompletion, ChatCompletionChunk, CompletionParams, CreateEmbeddingResponse
    from any_llm.types.model import Model


# Ollama's `think` parameter accepts only low/medium/high levels (plus booleans)
# Reasoning_effort scale is collapsed at the extremes.
REASONING_EFFORT_TO_OLLAMA_THINK: dict[str, str] = {
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "high",
    "max": "high",
}


def _extract_tagged_reasoning(chunks: AsyncIterator[ChatCompletionChunk]) -> AsyncIterator[ChatCompletionChunk]:
    """Split <think> tags out of streamed content, unless Ollama fills its own thinking field."""
    has_native_thinking = False

    def get_content(chunk: ChatCompletionChunk) -> str | None:
        nonlocal has_native_thinking
        delta = chunk.choices[0].delta
        has_native_thinking = has_native_thinking or delta.reasoning is not None
        # With native thinking, a tag in the content is part of the answer.
        return None if has_native_thinking else delta.content

    return wrap_chunks_with_xml_reasoning(chunks, get_content)


class OllamaProvider(AnyLLM):
    """
    Ollama Provider using the new response conversion utilities.

    It uses the ollama sdk.
    Read more here - https://github.com/ollama/ollama-python
    """

    PROVIDER_NAME = "ollama"
    PROVIDER_DOCUMENTATION_URL = "https://github.com/ollama/ollama"
    ENV_API_KEY_NAME = "None"
    ENV_API_BASE_NAME = "OLLAMA_HOST"

    SUPPORTS_COMPLETION_STREAMING = True
    SUPPORTS_COMPLETION = True
    SUPPORTS_RESPONSES = False
    SUPPORTS_COMPLETION_REASONING = True
    SUPPORTS_COMPLETION_IMAGE = True
    SUPPORTS_COMPLETION_PDF = False
    SUPPORTS_EMBEDDING = True
    SUPPORTS_LIST_MODELS = True
    SUPPORTS_BATCH = False
    SUPPORTS_RERANK = False

    # The Ollama client only accepts a timeout at construction, not per request, so a per-request
    # `timeout` cannot be honored.
    TIMEOUT_SUPPORT = "unsupported"

    MISSING_PACKAGES_ERROR = MISSING_PACKAGES_ERROR

    client: AsyncClient

    @staticmethod
    @override
    def _convert_completion_params(params: CompletionParams, **kwargs: Any) -> dict[str, Any]:
        """Convert CompletionParams to kwargs for Ollama API."""
        converted_params = params.model_dump(
            exclude_none=True,
            exclude={"model_id", "messages", "reasoning_effort", "response_format", "stream", "stream_options"},
        )
        if params.reasoning_effort == "none":
            converted_params["think"] = False
        elif params.reasoning_effort is not None and params.reasoning_effort != "auto":
            converted_params["think"] = REASONING_EFFORT_TO_OLLAMA_THINK[params.reasoning_effort]
        converted_params.update(kwargs)

        # Ollama rejects a plain string for slice options, so a single stop sequence must be a list.
        stop = converted_params.get("stop")
        if isinstance(stop, str):
            converted_params["stop"] = [stop]

        max_tokens = converted_params.pop("max_tokens", None)
        max_completion_tokens = converted_params.pop("max_completion_tokens", None)
        requested_max_tokens = max_completion_tokens if max_completion_tokens is not None else max_tokens
        explicit_num_predict = converted_params.get("num_predict")
        if explicit_num_predict is not None:
            if requested_max_tokens is not None:
                logger.warning(
                    "Ignoring the requested output token limit (%s) because num_predict (%s) is set.",
                    requested_max_tokens,
                    explicit_num_predict,
                )
        else:
            if max_tokens is not None and max_completion_tokens is not None:
                logger.warning(
                    "Ignoring max_tokens (%s) in favor of max_completion_tokens (%s).",
                    max_tokens,
                    max_completion_tokens,
                )
            if requested_max_tokens is not None:
                converted_params["num_predict"] = requested_max_tokens

        # Only forward num_ctx when the caller set it. Injecting 32000 OOMs small
        # hosts and overrides Ollama defaults (see jonigl/mcp-client-for-ollama#305).
        num_ctx = converted_params.pop("num_ctx", None)
        if num_ctx is not None:
            converted_params["num_ctx"] = num_ctx
        return converted_params

    @staticmethod
    @override
    def _convert_completion_response(response: Any) -> ChatCompletion:
        """Convert Ollama response to OpenAI format."""
        return _create_chat_completion_from_ollama_response(response)

    @staticmethod
    @override
    def _convert_completion_chunk_response(response: Any, **kwargs: Any) -> ChatCompletionChunk:
        """Convert Ollama chunk response to OpenAI format."""
        return _create_openai_chunk_from_ollama_chunk(response, chunk_id=kwargs.get("chunk_id"))

    @staticmethod
    @override
    def _convert_embedding_params(params: Any, **kwargs: Any) -> dict[str, Any]:
        """Convert embedding parameters for Ollama."""
        converted_params = {"input": params}
        converted_params.update(kwargs)
        return converted_params

    @staticmethod
    @override
    def _convert_embedding_response(response: Any) -> CreateEmbeddingResponse:
        """Convert Ollama embedding response to OpenAI format."""
        return _create_openai_embedding_response_from_ollama(response)

    @staticmethod
    @override
    def _convert_list_models_response(response: Any) -> Sequence[Model]:
        """Convert Ollama list models response to OpenAI format."""
        return _convert_models_list(response)

    @staticmethod
    def _convert_response_format(
        response_format: dict[str, Any] | type | None,
    ) -> Literal["json"] | dict[str, Any] | None:
        """Convert a `response_format` into Ollama's `format` argument.

        Ollama's `format` accepts either the string "json" (unconstrained JSON mode) or a raw
        JSON schema dict (https://docs.ollama.com/capabilities/structured-outputs). OpenAI-style
        dicts (`json_object`, `json_schema`, `text`) are translated accordingly; any other dict
        is assumed to already be a raw schema and passed through unchanged.
        """
        if response_format is None:
            return None
        if is_structured_output_type(response_format):
            return get_json_schema(response_format)
        if isinstance(response_format, dict):
            response_type = response_format.get("type")
            if response_type == "json_schema":
                json_schema = response_format.get("json_schema")
                if json_schema is None or "schema" not in json_schema:
                    msg = "json_schema response_format must include 'json_schema.schema'"
                    raise ValueError(msg)
                schema: dict[str, Any] = json_schema["schema"]
                return schema
            if response_type == "json_object":
                return "json"
            if response_type == "text":
                return None
            return response_format
        return None

    @override
    def _init_client(self, api_key: str | None = None, api_base: str | None = None, **kwargs: Any) -> None:
        self.client = AsyncClient(host=api_base, **kwargs)

    @override
    def _owned_clients(self) -> list[object]:
        # AsyncClient has no close() before ollama 0.6.2, so close the httpx client it wraps.
        return [self.client._client]

    @override
    def _verify_and_set_api_key(self, api_key: str | None = None) -> str | None:
        return api_key

    def _extract_images_from_message(self, message: dict[str, Any]) -> tuple[str, list[bytes]]:
        """
        Extract images from OpenAI format message and return text content + decoded image bytes.

        Args:
            message: OpenAI format message that may contain image_url content

        Returns:
            tuple of (text_content, list_of_image_bytes)

        Raises:
            InvalidRequestError: If a content part is malformed, or is neither text nor a data URI
                image with a valid base64 payload, since Ollama has no field to send it in.
        """
        content = message.get("content", "")
        images = []

        if isinstance(content, list):
            text_parts = []
            for item in content:
                if not isinstance(item, Mapping):
                    msg = f"Content parts must be objects. Got: {type(item).__name__}"
                    raise InvalidRequestError(msg, provider_name=self.PROVIDER_NAME)
                if item.get("type") == "text":
                    text = item.get("text", "")
                    if not isinstance(text, str):
                        msg = f"A text content part needs a string 'text'. Got: {type(text).__name__}"
                        raise InvalidRequestError(msg, provider_name=self.PROVIDER_NAME)
                    text_parts.append(text)
                elif item.get("type") == "image_url":
                    image = item.get("image_url", {})
                    image_url = image.get("url", "") if isinstance(image, Mapping) else None
                    if not isinstance(image_url, str):
                        msg = "An image_url content part needs an 'image_url' object with a string 'url'."
                        raise InvalidRequestError(msg, provider_name=self.PROVIDER_NAME)
                    if not image_url.startswith("data:image/"):
                        msg = f"URL-based images are not supported by Ollama. Please provide a base64 data URI. Got: {image_url[:100]}"
                        raise InvalidRequestError(msg, provider_name=self.PROVIDER_NAME)
                    header, _, base64_data = image_url.partition(",")
                    if not header.endswith(";base64") or not base64_data:
                        msg = f"Malformed data URI: expected 'data:image/<type>;base64,<data>'. Got: {image_url[:100]}"
                        raise InvalidRequestError(msg, provider_name=self.PROVIDER_NAME)
                    # The Ollama SDK reads any image string that names an existing file and sends
                    # its contents, so decode here and hand it bytes it cannot take for a path.
                    try:
                        images.append(base64.b64decode(base64_data, validate=True))
                    except ValueError as exc:
                        msg = f"Data URI image contains invalid base64 data. Got: {image_url[:100]}"
                        raise InvalidRequestError(msg, exc, self.PROVIDER_NAME) from exc
                else:
                    msg = f"Content part type '{item.get('type')}' is not supported by Ollama. Only text and base64 data URI images are."
                    raise InvalidRequestError(msg, provider_name=self.PROVIDER_NAME)
            content = " ".join(text_parts)

        return content, images

    async def _stream_completion_async(
        self,
        model: str,
        messages: list[dict[str, Any]],
        output_format: Literal["json"] | dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatCompletionChunk]:
        """Handle streaming completion - extracted to avoid generator issues."""
        kwargs.pop("stream", None)
        response: AsyncIterator[OllamaChatResponse] = await self.client.chat(
            model=model,
            messages=messages,
            tools=kwargs.pop("tools", None),
            think=kwargs.pop("think", None),
            format=output_format,
            stream=True,
            keep_alive=kwargs.pop("keep_alive", None),
            options=kwargs,
        )
        # Ollama streams each tool call in its own chunk, and the chunk
        # converter (_create_openai_chunk_from_ollama_chunk) stamps every
        # tool-call delta with index=0. A consumer that accumulates streaming
        # deltas by index then concatenates the arguments of distinct tool calls
        # into a single, invalid JSON string. Assign a stream-global,
        # monotonically increasing index so each tool call stays in its own slot.
        tool_call_index = 0
        received_done = False
        # One id for the whole stream: OpenAI clients group chunks by it, so a
        # fresh id per chunk splits one reply into one message per token.
        stream_id = f"chatcmpl-{uuid.uuid4()}"
        async for chunk in response:
            received_done = received_done or chunk.done is True
            converted = self._convert_completion_chunk_response(chunk, chunk_id=stream_id)
            for choice in converted.choices:
                delta = choice.delta
                if delta is not None and delta.tool_calls:
                    for tool_call in delta.tool_calls:
                        tool_call.index = tool_call_index
                        tool_call_index += 1
                # Ollama ends a stream that called a tool with done_reason "stop",
                # usually in a later chunk without tool calls. Report "tool_calls"
                # as the non-streaming conversion and Ollama's OpenAI endpoint do.
                if choice.finish_reason == "stop" and tool_call_index > 0:
                    choice.finish_reason = "tool_calls"
            yield converted

        if not received_done:
            msg = "Completion stream ended before Ollama sent done=true."
            raise ProviderError(msg, provider_name=self.PROVIDER_NAME)

    @override
    async def _acompletion(
        self,
        params: CompletionParams,
        **kwargs: Any,
    ) -> ChatCompletion | AsyncIterator[ChatCompletionChunk]:
        """Create a chat completion using Ollama."""

        output_format = self._convert_response_format(params.response_format)

        # Ollama accepts `tool` role messages and assistant `tool_calls` natively, so both are
        # forwarded as-is. Flattening them into assistant text shows the model a transcript of
        # itself answering with raw JSON, which smaller models copy instead of emitting a real
        # tool call. (https://docs.ollama.com/capabilities/tool-calling)
        tool_names_by_call_id: dict[str, str] = {}
        cleaned_messages = []
        for input_message in params.messages:
            if input_message["role"] == "tool":
                # OpenAI also allows a tool result as a list of content parts, while Ollama
                # takes a plain string, so flatten it the same way user turns are.
                tool_content, tool_images = self._extract_images_from_message(input_message)
                cleaned_message: dict[str, Any] = {
                    "role": "tool",
                    "content": tool_content or "",
                }
                if tool_images:
                    cleaned_message["images"] = tool_images
                # OpenAI identifies a tool result by call id, Ollama by tool name.
                tool_name = input_message.get("name") or tool_names_by_call_id.get(
                    input_message.get("tool_call_id", "")
                )
                if tool_name:
                    cleaned_message["tool_name"] = tool_name
            elif input_message["role"] == "assistant" and input_message.get("tool_calls"):
                tool_calls: list[dict[str, Any]] = input_message["tool_calls"]
                for tool_call in tool_calls:
                    if tool_call.get("id"):
                        tool_names_by_call_id[tool_call["id"]] = tool_call["function"]["name"]
                text_content, images = self._extract_images_from_message(input_message)
                cleaned_message = {
                    "role": "assistant",
                    "content": text_content or "",
                    "tool_calls": _convert_tool_calls(tool_calls),
                }
                if images:
                    cleaned_message["images"] = images
            else:
                cleaned_message = input_message.copy()

                # Ollama takes a plain string for every role, so flatten content parts here too.
                text_content, images = self._extract_images_from_message(input_message)
                if "content" in input_message:
                    cleaned_message["content"] = text_content

                if images:
                    cleaned_message["images"] = images

            cleaned_messages.append(cleaned_message)

        completion_kwargs = self._convert_completion_params(params, **kwargs)

        if params.stream:
            return _extract_tagged_reasoning(
                self._stream_completion_async(
                    params.model_id, cleaned_messages, output_format=output_format, **completion_kwargs
                )
            )

        response: OllamaChatResponse = await self.client.chat(
            model=params.model_id,
            tools=completion_kwargs.pop("tools", None),
            think=completion_kwargs.pop("think", None),
            messages=cleaned_messages,
            format=output_format,
            keep_alive=completion_kwargs.pop("keep_alive", None),
            options=completion_kwargs,
        )
        return self._convert_completion_response(response)

    @override
    async def _aembedding(
        self,
        model: str,
        inputs: str | list[str],
        **kwargs: Any,
    ) -> CreateEmbeddingResponse:
        """Generate embeddings using Ollama."""
        encoding_format = pop_encoding_format(kwargs, self.PROVIDER_NAME)
        embedding_kwargs = self._convert_embedding_params(inputs, **kwargs)
        response = await self.client.embed(
            model=model,
            **embedding_kwargs,
        )
        return apply_encoding_format(self._convert_embedding_response(response), encoding_format)

    @override
    async def _alist_models(self, **kwargs: Any) -> Sequence[Model]:
        models_list = await self.client.list(**kwargs)
        return self._convert_list_models_response(models_list)
