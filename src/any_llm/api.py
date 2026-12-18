from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from typing import Any, Literal, cast

from openresponses_types import ResponseResource

from any_llm import AnyLLM
from any_llm.constants import LLMProvider
from any_llm.types.audio import AudioInput, Transcription
from any_llm.types.batch import Batch, BatchResult
from any_llm.types.completion import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionMessage,
    CreateEmbeddingResponse,
    EmbeddingInputs,
    ReasoningEffort,
)
from any_llm.types.decide import DecideResponse, JSONContent, QuestionsInput
from any_llm.types.image import ImageInput, ImagesResponse
from any_llm.types.messages import MessageResponse, MessageStreamEvent, ParsedBetaMessage, ParsedMessage
from any_llm.types.model import Model
from any_llm.types.moderation import ModerationResponse
from any_llm.types.rerank import RerankResponse
from any_llm.types.responses import ParsedResponse, Response, ResponseInput, ResponseStreamEvent
from any_llm.types.video import VideoJob, VideoOutput
from any_llm.utils.embedding import check_embedding_inputs


def completion(
    model: str,
    messages: list[dict[str, Any] | ChatCompletionMessage],
    *,
    provider: str | LLMProvider | None = None,
    tools: list[dict[str, Any] | Callable[..., Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    max_tokens: int | None = None,
    response_format: dict[str, Any] | type | None = None,
    stream: bool | None = None,
    n: int | None = None,
    stop: str | list[str] | None = None,
    presence_penalty: float | None = None,
    frequency_penalty: float | None = None,
    seed: int | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    user: str | None = None,
    session_label: str | None = None,
    parallel_tool_calls: bool | None = None,
    logprobs: bool | None = None,
    top_logprobs: int | None = None,
    logit_bias: dict[str, float] | None = None,
    stream_options: dict[str, Any] | None = None,
    max_completion_tokens: int | None = None,
    reasoning_effort: ReasoningEffort | None = "auto",
    service_tier: str | None = None,
    prompt_cache_key: str | None = None,
    timeout: float | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> ChatCompletion | Iterator[ChatCompletionChunk]:
    """Create a chat completion.

    Args:
        model: Model identifier. **Recommended**: Use with separate `provider` parameter (e.g., model='gpt-4', provider='openai').
            **Alternative**: Combined format 'provider:model' (e.g., 'openai:gpt-4').
            Legacy format 'provider/model' is also supported but deprecated.
        provider: **Recommended**: Provider name to use for the request (e.g., 'openai', 'mistral').
            When provided, the model parameter should contain only the model name.
        messages: List of messages for the conversation
        tools: List of tools for tool calling. Can be Python callables or OpenAI tool format dicts
        tool_choice: Controls which tools the model can call
        temperature: Controls randomness in the response (0.0 to 2.0)
        top_p: Controls diversity via nucleus sampling (0.0 to 1.0)
        max_tokens: Maximum number of tokens to generate
        response_format: Format specification for the response
        stream: Whether to stream the response
        n: Number of completions to generate
        stop: Stop sequences for generation
        presence_penalty: Penalize new tokens based on presence in text
        frequency_penalty: Penalize new tokens based on frequency in text
        seed: Random seed for reproducible results
        api_key: API key for the provider
        api_base: Base URL for the provider API
        user: Unique identifier for the end user
        session_label: Deprecated, no longer used. Previously used for platform traces.
        parallel_tool_calls: Whether to allow parallel tool calls
        logprobs: Include token-level log probabilities in the response
        top_logprobs: Number of alternatives to return when logprobs are requested
        logit_bias: Bias the likelihood of specified tokens during generation
        stream_options: Additional options controlling streaming behavior
        max_completion_tokens: Maximum number of tokens for the completion
        reasoning_effort: Reasoning effort level for models that support it. "auto" will map to each provider's default.
        service_tier: The service tier to use for this request.
        prompt_cache_key: A key to use when reading from or writing to a provider's prompt cache.
        timeout: Per-request timeout in seconds, passed through to the provider's client/SDK.
            An explicit ``None`` is treated the same as omitting it (the provider's default
            applies), so it cannot request an unbounded timeout. Providers that have no
            per-request timeout raise `UnsupportedParameterError`; set a timeout on their
            client via `client_args` instead.
        client_args: Additional provider-specific arguments that will be passed to the provider's client instantiation.
        **kwargs: Additional provider-specific arguments that will be passed to the provider's API call.

    Returns:
        The completion response from the provider

    """
    if provider is None:
        provider_key, model_id = AnyLLM.split_model_provider(model)
    else:
        provider_key = AnyLLM.resolve_provider_key(provider)
        model_id = model

    llm = AnyLLM.create(
        provider_key,
        api_key=api_key,
        api_base=api_base,
        **client_args or {},
    )
    return llm.completion(
        model=model_id,
        messages=messages,
        tools=tools,
        tool_choice=tool_choice,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        response_format=response_format,
        stream=stream,
        n=n,
        stop=stop,
        presence_penalty=presence_penalty,
        frequency_penalty=frequency_penalty,
        seed=seed,
        user=user,
        parallel_tool_calls=parallel_tool_calls,
        logprobs=logprobs,
        top_logprobs=top_logprobs,
        logit_bias=logit_bias,
        stream_options=stream_options,
        max_completion_tokens=max_completion_tokens,
        reasoning_effort=reasoning_effort,
        service_tier=service_tier,
        prompt_cache_key=prompt_cache_key,
        timeout=timeout,
        **kwargs,
    )


async def acompletion(
    model: str,
    messages: list[dict[str, Any] | ChatCompletionMessage],
    *,
    provider: str | LLMProvider | None = None,
    tools: list[dict[str, Any] | Callable[..., Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    max_tokens: int | None = None,
    response_format: dict[str, Any] | type | None = None,
    stream: bool | None = None,
    n: int | None = None,
    stop: str | list[str] | None = None,
    presence_penalty: float | None = None,
    frequency_penalty: float | None = None,
    seed: int | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    user: str | None = None,
    session_label: str | None = None,
    parallel_tool_calls: bool | None = None,
    logprobs: bool | None = None,
    top_logprobs: int | None = None,
    logit_bias: dict[str, float] | None = None,
    stream_options: dict[str, Any] | None = None,
    max_completion_tokens: int | None = None,
    reasoning_effort: ReasoningEffort | None = "auto",
    service_tier: str | None = None,
    prompt_cache_key: str | None = None,
    timeout: float | None = None,  # noqa: ASYNC109  # forwarded to the provider SDK, which owns the timeout
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> ChatCompletion | AsyncIterator[ChatCompletionChunk]:
    """Create a chat completion asynchronously.

    Args:
        model: Model identifier. **Recommended**: Use with separate `provider` parameter (e.g., model='gpt-4', provider='openai').
            **Alternative**: Combined format 'provider:model' (e.g., 'openai:gpt-4').
            Legacy format 'provider/model' is also supported but deprecated.
        provider: **Recommended**: Provider name to use for the request (e.g., 'openai', 'mistral').
            When provided, the model parameter should contain only the model name.
        messages: List of messages for the conversation
        tools: List of tools for tool calling. Can be Python callables or OpenAI tool format dicts
        tool_choice: Controls which tools the model can call
        temperature: Controls randomness in the response (0.0 to 2.0)
        top_p: Controls diversity via nucleus sampling (0.0 to 1.0)
        max_tokens: Maximum number of tokens to generate
        response_format: Format specification for the response
        stream: Whether to stream the response
        n: Number of completions to generate
        stop: Stop sequences for generation
        presence_penalty: Penalize new tokens based on presence in text
        frequency_penalty: Penalize new tokens based on frequency in text
        seed: Random seed for reproducible results
        api_key: API key for the provider
        api_base: Base URL for the provider API
        user: Unique identifier for the end user
        session_label: Deprecated, no longer used. Previously used for platform traces.
        parallel_tool_calls: Whether to allow parallel tool calls
        logprobs: Include token-level log probabilities in the response
        top_logprobs: Number of alternatives to return when logprobs are requested
        logit_bias: Bias the likelihood of specified tokens during generation
        stream_options: Additional options controlling streaming behavior
        max_completion_tokens: Maximum number of tokens for the completion
        reasoning_effort: Reasoning effort level for models that support it. "auto" will map to each provider's default.
        service_tier: The service tier to use for this request.
        prompt_cache_key: A key to use when reading from or writing to a provider's prompt cache.
        timeout: Per-request timeout in seconds, passed through to the provider's client/SDK.
            An explicit ``None`` is treated the same as omitting it (the provider's default
            applies), so it cannot request an unbounded timeout. Providers that have no
            per-request timeout raise `UnsupportedParameterError`; set a timeout on their
            client via `client_args` instead.
        client_args: Additional provider-specific arguments that will be passed to the provider's client instantiation.
        **kwargs: Additional provider-specific arguments that will be passed to the provider's API call.

    Returns:
        The completion response from the provider

    """
    if provider is None:
        provider_key, model_id = AnyLLM.split_model_provider(model)
    else:
        provider_key = AnyLLM.resolve_provider_key(provider)
        model_id = model

    llm = AnyLLM.create(
        provider_key,
        api_key=api_key,
        api_base=api_base,
        **client_args or {},
    )
    return await llm.acompletion(
        model=model_id,
        messages=messages,
        tools=tools,
        tool_choice=tool_choice,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        response_format=response_format,
        stream=stream,
        n=n,
        stop=stop,
        presence_penalty=presence_penalty,
        frequency_penalty=frequency_penalty,
        seed=seed,
        user=user,
        parallel_tool_calls=parallel_tool_calls,
        logprobs=logprobs,
        top_logprobs=top_logprobs,
        logit_bias=logit_bias,
        stream_options=stream_options,
        max_completion_tokens=max_completion_tokens,
        reasoning_effort=reasoning_effort,
        service_tier=service_tier,
        prompt_cache_key=prompt_cache_key,
        timeout=timeout,
        **kwargs,
    )


def responses(
    model: str,
    input_data: ResponseInput,
    *,
    provider: str | LLMProvider | None = None,
    tools: list[dict[str, Any] | Callable[..., Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
    max_output_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    stream: bool | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    instructions: str | None = None,
    max_tool_calls: int | None = None,
    parallel_tool_calls: bool | None = None,
    reasoning: Any | None = None,
    text: Any | None = None,
    response_format: dict[str, Any] | type | None = None,
    presence_penalty: float | None = None,
    frequency_penalty: float | None = None,
    truncation: str | None = None,
    context_management: list[dict[str, Any]] | None = None,
    store: bool | None = None,
    service_tier: str | None = None,
    user: str | None = None,
    metadata: dict[str, str] | None = None,
    previous_response_id: str | None = None,
    include: list[str] | None = None,
    background: bool | None = None,
    safety_identifier: str | None = None,
    prompt_cache_key: str | None = None,
    prompt_cache_retention: str | None = None,
    conversation: str | dict[str, Any] | None = None,
    timeout: float | None = None,
    extra_body: dict[str, Any] | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> ResponseResource | Response | ParsedResponse[Any] | Iterator[ResponseStreamEvent]:
    """Create a response using the OpenResponses API.

    This implements the OpenResponses specification and returns either
    `openresponses_types.ResponseResource` (for OpenResponses-compliant providers)
    or `openai.types.responses.Response` (for providers using OpenAI's native API, including `openai`).
    If a structured `response_format` type is given, a `ParsedResponse` (with `output_parsed`) is returned.
    If `stream=True`, an iterator of `any_llm.types.responses.ResponseStreamEvent` items is returned.

    Args:
        model: Model identifier. **Recommended**: Use with separate `provider` parameter (e.g., model='gpt-4o', provider='openai').
            **Alternative**: Combined format 'provider:model' (e.g., 'openai:gpt-4o').
            Legacy format 'provider/model' is also supported but deprecated.
        provider: **Recommended**: Provider name to use for the request (e.g., 'openai', 'mistral').
            When provided, the model parameter should contain only the model name.
        input_data: Input text or a list of wire-format Responses items.
            Items are passed through unchanged so prior response output and
            reasoning items can be replayed in a stateless conversation.
        tools: Optional tools for tool calling (Python callables or OpenAI tool dicts)
        tool_choice: Controls which tools the model can call
        max_output_tokens: Maximum number of output tokens to generate
        temperature: Controls randomness in the response (0.0 to 2.0)
        top_p: Controls diversity via nucleus sampling (0.0 to 1.0)
        stream: Whether to stream response events
        api_key: API key for the provider
        api_base: Base URL for the provider API
        instructions: A system (or developer) message inserted into the model's context.
        max_tool_calls: The maximum number of total calls to built-in tools that can be processed in a response. This maximum number applies across all built-in tool calls, not per individual tool. Any further attempts to call a tool by the model will be ignored.
        parallel_tool_calls: Whether to allow the model to run tool calls in parallel.
        reasoning: Configuration options for reasoning models.
        text: Configuration options for a text response from the model. Can be plain text or structured JSON data.
        response_format: Structured-output type. A Pydantic ``BaseModel`` or dataclass returns a ``ParsedResponse``
            with the parsed object in ``output_parsed`` (the analogue of ``client.responses.parse``); a raw
            ``text.format`` dict is passed through unparsed.
        presence_penalty: Penalizes new tokens based on whether they appear in the text so far.
        frequency_penalty: Penalizes new tokens based on their frequency in the text so far.
        truncation: Controls how the service truncates input when it exceeds the model context window.
        context_management: OpenAI Responses context management configuration. Use a
            `compaction` entry with `compact_threshold` to enable server-side compaction;
            see [OpenAI's compaction documentation](https://platform.openai.com/docs/guides/compaction).
        store: Whether to store the response so it can be retrieved later.
        service_tier: The service tier to use for this request.
        user: A unique identifier representing your end user.
        metadata: Key-value pairs for custom metadata (up to 16 pairs).
        previous_response_id: The ID of the response to use as the prior turn for this request.
        include: Items to include in the response (e.g., 'reasoning.encrypted_content').
        background: Whether to run the request in the background and return immediately.
        safety_identifier: A stable identifier used for safety monitoring and abuse detection.
        prompt_cache_key: A key to use when reading from or writing to the prompt cache.
        prompt_cache_retention: How long to retain a prompt cache entry created by this request.
        conversation: The conversation to associate this response with (ID string or ConversationParam object).
        timeout: Per-request timeout in seconds, passed through to the provider's client/SDK.
            An explicit ``None`` is treated the same as omitting it (the provider's default
            applies), so it cannot request an unbounded timeout. Providers that have no
            per-request timeout raise `UnsupportedParameterError`; set a timeout on their
            client via `client_args` instead.
        extra_body: Additional fields to merge into an OpenAI-compatible Responses request body.
        client_args: Additional provider-specific arguments that will be passed to the provider's client instantiation.
        **kwargs: Additional provider-specific arguments that will be passed to the provider's API call.

    Returns:
        Either a `ResponseResource` object (OpenResponses-compliant providers),
        a `Response` object (OpenAI's native API, including `openai`), a `ParsedResponse` (with
        `output_parsed`) when a structured `response_format` type is given, or an
        iterator of `ResponseStreamEvent` (streaming).

    Raises:
        NotImplementedError: If the selected provider does not support the Responses API.

    """
    if provider is None:
        provider_key, model_id = AnyLLM.split_model_provider(model)
    else:
        provider_key = AnyLLM.resolve_provider_key(provider)
        model_id = model

    llm = AnyLLM.create(
        provider_key,
        api_key=api_key,
        api_base=api_base,
        **client_args or {},
    )
    return llm.responses(
        model=model_id,
        input_data=input_data,
        tools=tools,
        tool_choice=tool_choice,
        max_output_tokens=max_output_tokens,
        temperature=temperature,
        top_p=top_p,
        stream=stream,
        instructions=instructions,
        max_tool_calls=max_tool_calls,
        parallel_tool_calls=parallel_tool_calls,
        reasoning=reasoning,
        text=text,
        response_format=response_format,
        presence_penalty=presence_penalty,
        frequency_penalty=frequency_penalty,
        truncation=truncation,
        context_management=context_management,
        store=store,
        service_tier=service_tier,
        user=user,
        metadata=metadata,
        previous_response_id=previous_response_id,
        include=include,
        background=background,
        safety_identifier=safety_identifier,
        prompt_cache_key=prompt_cache_key,
        prompt_cache_retention=prompt_cache_retention,
        conversation=conversation,
        timeout=timeout,
        extra_body=extra_body,
        **kwargs,
    )


async def aresponses(
    model: str,
    input_data: ResponseInput,
    *,
    provider: str | LLMProvider | None = None,
    tools: list[dict[str, Any] | Callable[..., Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
    max_output_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    stream: bool | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    instructions: str | None = None,
    max_tool_calls: int | None = None,
    parallel_tool_calls: bool | None = None,
    reasoning: Any | None = None,
    text: Any | None = None,
    response_format: dict[str, Any] | type | None = None,
    presence_penalty: float | None = None,
    frequency_penalty: float | None = None,
    truncation: str | None = None,
    context_management: list[dict[str, Any]] | None = None,
    store: bool | None = None,
    service_tier: str | None = None,
    user: str | None = None,
    metadata: dict[str, str] | None = None,
    previous_response_id: str | None = None,
    include: list[str] | None = None,
    background: bool | None = None,
    safety_identifier: str | None = None,
    prompt_cache_key: str | None = None,
    prompt_cache_retention: str | None = None,
    conversation: str | dict[str, Any] | None = None,
    timeout: float | None = None,  # noqa: ASYNC109  # forwarded to the provider SDK, which owns the timeout
    extra_body: dict[str, Any] | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> ResponseResource | Response | ParsedResponse[Any] | AsyncIterator[ResponseStreamEvent]:
    """Create a response using the OpenResponses API.

    This implements the OpenResponses specification and returns either
    `openresponses_types.ResponseResource` (for OpenResponses-compliant providers)
    or `openai.types.responses.Response` (for providers using OpenAI's native API, including `openai`).
    If a structured `response_format` type is given, a `ParsedResponse` (with `output_parsed`) is returned.
    If `stream=True`, an iterator of `any_llm.types.responses.ResponseStreamEvent` items is returned.

    Args:
        model: Model identifier. **Recommended**: Use with separate `provider` parameter (e.g., model='gpt-4o', provider='openai').
            **Alternative**: Combined format 'provider:model' (e.g., 'openai:gpt-4o').
            Legacy format 'provider/model' is also supported but deprecated.
        provider: **Recommended**: Provider name to use for the request (e.g., 'openai', 'mistral').
            When provided, the model parameter should contain only the model name.
        input_data: Input text or a list of wire-format Responses items.
            Items are passed through unchanged so prior response output and
            reasoning items can be replayed in a stateless conversation.
        tools: Optional tools for tool calling (Python callables or OpenAI tool dicts)
        tool_choice: Controls which tools the model can call
        max_output_tokens: Maximum number of output tokens to generate
        temperature: Controls randomness in the response (0.0 to 2.0)
        top_p: Controls diversity via nucleus sampling (0.0 to 1.0)
        stream: Whether to stream response events
        api_key: API key for the provider
        api_base: Base URL for the provider API
        instructions: A system (or developer) message inserted into the model's context.
        max_tool_calls: The maximum number of total calls to built-in tools that can be processed in a response. This maximum number applies across all built-in tool calls, not per individual tool. Any further attempts to call a tool by the model will be ignored.
        parallel_tool_calls: Whether to allow the model to run tool calls in parallel.
        reasoning: Configuration options for reasoning models.
        text: Configuration options for a text response from the model. Can be plain text or structured JSON data.
        response_format: Structured-output type. A Pydantic ``BaseModel`` or dataclass returns a ``ParsedResponse``
            with the parsed object in ``output_parsed`` (the analogue of ``client.responses.parse``); a raw
            ``text.format`` dict is passed through unparsed.
        presence_penalty: Penalizes new tokens based on whether they appear in the text so far.
        frequency_penalty: Penalizes new tokens based on their frequency in the text so far.
        truncation: Controls how the service truncates input when it exceeds the model context window.
        context_management: OpenAI Responses context management configuration. Use a
            `compaction` entry with `compact_threshold` to enable server-side compaction;
            see [OpenAI's compaction documentation](https://platform.openai.com/docs/guides/compaction).
        store: Whether to store the response so it can be retrieved later.
        service_tier: The service tier to use for this request.
        user: A unique identifier representing your end user.
        metadata: Key-value pairs for custom metadata (up to 16 pairs).
        previous_response_id: The ID of the response to use as the prior turn for this request.
        include: Items to include in the response (e.g., 'reasoning.encrypted_content').
        background: Whether to run the request in the background and return immediately.
        safety_identifier: A stable identifier used for safety monitoring and abuse detection.
        prompt_cache_key: A key to use when reading from or writing to the prompt cache.
        prompt_cache_retention: How long to retain a prompt cache entry created by this request.
        conversation: The conversation to associate this response with (ID string or ConversationParam object).
        timeout: Per-request timeout in seconds, passed through to the provider's client/SDK.
            An explicit ``None`` is treated the same as omitting it (the provider's default
            applies), so it cannot request an unbounded timeout. Providers that have no
            per-request timeout raise `UnsupportedParameterError`; set a timeout on their
            client via `client_args` instead.
        extra_body: Additional fields to merge into an OpenAI-compatible Responses request body.
        client_args: Additional provider-specific arguments that will be passed to the provider's client instantiation.
        **kwargs: Additional provider-specific arguments that will be passed to the provider's API call.

    Returns:
        Either a `ResponseResource` object (OpenResponses-compliant providers),
        a `Response` object (OpenAI's native API, including `openai`), a `ParsedResponse` (with
        `output_parsed`) when a structured `response_format` type is given, or an
        iterator of `ResponseStreamEvent` (streaming).

    Raises:
        NotImplementedError: If the selected provider does not support the Responses API.

    """
    if provider is None:
        provider_key, model_id = AnyLLM.split_model_provider(model)
    else:
        provider_key = AnyLLM.resolve_provider_key(provider)
        model_id = model

    llm = AnyLLM.create(
        provider_key,
        api_key=api_key,
        api_base=api_base,
        **client_args or {},
    )
    return await llm.aresponses(
        model=model_id,
        input_data=input_data,
        tools=tools,
        tool_choice=tool_choice,
        max_output_tokens=max_output_tokens,
        temperature=temperature,
        top_p=top_p,
        stream=stream,
        instructions=instructions,
        max_tool_calls=max_tool_calls,
        parallel_tool_calls=parallel_tool_calls,
        reasoning=reasoning,
        text=text,
        response_format=response_format,
        presence_penalty=presence_penalty,
        frequency_penalty=frequency_penalty,
        truncation=truncation,
        context_management=context_management,
        store=store,
        service_tier=service_tier,
        user=user,
        metadata=metadata,
        previous_response_id=previous_response_id,
        include=include,
        background=background,
        safety_identifier=safety_identifier,
        prompt_cache_key=prompt_cache_key,
        prompt_cache_retention=prompt_cache_retention,
        conversation=conversation,
        timeout=timeout,
        extra_body=extra_body,
        **kwargs,
    )


def messages(
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    *,
    provider: str | LLMProvider | None = None,
    system: str | list[dict[str, Any]] | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    stream: bool | None = None,
    stop_sequences: list[str] | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    thinking: dict[str, Any] | None = None,
    cache_control: dict[str, Any] | None = None,
    prompt_cache_key: str | None = None,
    service_tier: str | None = None,
    context_management: dict[str, Any] | None = None,
    betas: list[str] | None = None,
    container: str | dict[str, Any] | None = None,
    inference_geo: str | None = None,
    output_format: type | dict[str, Any] | None = None,
    timeout: float | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> MessageResponse | ParsedMessage[Any] | ParsedBetaMessage[Any] | Iterator[MessageStreamEvent]:
    """Create a message using the Anthropic Messages API.

    Args:
        model: Model identifier. **Recommended**: Use with separate `provider` parameter.
            **Alternative**: Combined format 'provider:model'.
        messages: List of messages in Anthropic format.
        max_tokens: Maximum number of tokens to generate.
        provider: Provider name to use for the request.
        system: System prompt (string or list of content blocks with optional cache_control).
        temperature: Controls randomness. Anthropic deprecates this for current Claude models.
        top_p: Controls nucleus sampling. Anthropic deprecates this for current Claude models.
        top_k: Restricts sampling to the top K options. Anthropic deprecates this for current Claude models.
        stream: Whether to stream the response.
        stop_sequences: Custom stop sequences.
        tools: List of tools in Anthropic format.
        tool_choice: Controls which tool the model uses.
        metadata: Request metadata.
        thinking: Thinking/reasoning configuration.
        cache_control: Cache control configuration for prompt caching.
        prompt_cache_key: A key to use when reading from or writing to a provider's prompt cache.
        service_tier: The service tier to use for this request.
        context_management: Anthropic context management configuration. The `compact_20260112`
            strategy requires a supported model. Its `input_tokens` trigger value must be at
            least 50,000 when provided; see [Anthropic's compaction documentation](https://platform.claude.com/docs/en/build-with-claude/compaction).
        betas: Anthropic beta identifiers.
        container: Container identifier, or an object with optional ``id`` and ``skills``.
            A string reuses an existing container. An object selects Skills for a fresh
            container or reuses one while attaching Skills. See
            [Anthropic's Skills container parameter](https://platform.claude.com/docs/en/build-with-claude/skills-guide#container-parameter).
        inference_geo: Anthropic's region to run the request in, such as ``us``. When omitted,
            Anthropic uses the workspace's ``default_inference_geo``. The response reports where
            the request ran in ``usage.inference_geo``. Providers without a matching option raise
            `UnsupportedParameterError`.
        output_format: Structured output, mirroring Anthropic's ``messages.parse``/``output_config``.
            Either a Pydantic ``BaseModel``/dataclass **type** (typed ``parsed_output``) or a raw
            Anthropic ``output_config`` **dict** for non-Pydantic JSON schemas (``parsed_output``
            holds the parsed JSON). Non-streaming calls return Anthropic's ``ParsedMessage``
            for types or mappings with a non-empty schema dict. Mappings without one return
            ``MessageResponse``. Providers with native support can stream schema-constrained
            Messages events.
            Native Anthropic typed beta requests return ``ParsedBetaMessage`` when
            ``context_management`` is set or beta identifiers are supplied.
        timeout: Per-request timeout in seconds, passed through to the provider's client/SDK.
            An explicit ``None`` is treated the same as omitting it (the provider's default
            applies), so it cannot request an unbounded timeout. Providers that have no
            per-request timeout raise `UnsupportedParameterError`; set a timeout on their
            client via `client_args` instead.
        api_key: API key for the provider.
        api_base: Base URL for the provider API.
        client_args: Additional provider-specific arguments for client instantiation.
        **kwargs: Additional provider-specific arguments.

    Returns:
        MessageResponse, or ParsedMessage for a typed or schema-backed `output_format`.
        Native Anthropic typed beta requests return ParsedBetaMessage instead.
        Streaming calls return an iterator of MessageStreamEvent.

    """
    if provider is None:
        provider_key, model_id = AnyLLM.split_model_provider(model)
    else:
        provider_key = AnyLLM.resolve_provider_key(provider)
        model_id = model

    llm = AnyLLM.create(provider_key, api_key=api_key, api_base=api_base, **client_args or {})
    return llm.messages(
        model=model_id,
        messages=messages,
        max_tokens=max_tokens,
        system=system,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        stream=stream,
        stop_sequences=stop_sequences,
        tools=tools,
        tool_choice=tool_choice,
        metadata=metadata,
        thinking=thinking,
        cache_control=cache_control,
        prompt_cache_key=prompt_cache_key,
        service_tier=service_tier,
        context_management=context_management,
        betas=betas,
        container=container,
        inference_geo=inference_geo,
        output_format=output_format,
        timeout=timeout,
        **kwargs,
    )


async def amessages(
    model: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    *,
    provider: str | LLMProvider | None = None,
    system: str | list[dict[str, Any]] | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    stream: bool | None = None,
    stop_sequences: list[str] | None = None,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    thinking: dict[str, Any] | None = None,
    cache_control: dict[str, Any] | None = None,
    prompt_cache_key: str | None = None,
    service_tier: str | None = None,
    context_management: dict[str, Any] | None = None,
    betas: list[str] | None = None,
    container: str | dict[str, Any] | None = None,
    inference_geo: str | None = None,
    output_format: type | dict[str, Any] | None = None,
    timeout: float | None = None,  # noqa: ASYNC109  # forwarded to the provider SDK, which owns the timeout
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> MessageResponse | ParsedMessage[Any] | ParsedBetaMessage[Any] | AsyncIterator[MessageStreamEvent]:
    """Create a message using the Anthropic Messages API asynchronously.

    Args:
        model: Model identifier. **Recommended**: Use with separate `provider` parameter.
            **Alternative**: Combined format 'provider:model'.
        messages: List of messages in Anthropic format.
        max_tokens: Maximum number of tokens to generate.
        provider: Provider name to use for the request.
        system: System prompt (string or list of content blocks with optional cache_control).
        temperature: Controls randomness. Anthropic deprecates this for current Claude models.
        top_p: Controls nucleus sampling. Anthropic deprecates this for current Claude models.
        top_k: Restricts sampling to the top K options. Anthropic deprecates this for current Claude models.
        stream: Whether to stream the response.
        stop_sequences: Custom stop sequences.
        tools: List of tools in Anthropic format.
        tool_choice: Controls which tool the model uses.
        metadata: Request metadata.
        thinking: Thinking/reasoning configuration.
        cache_control: Cache control configuration for prompt caching.
        prompt_cache_key: A key to use when reading from or writing to a provider's prompt cache.
        service_tier: The service tier to use for this request.
        context_management: Anthropic context management configuration. The `compact_20260112`
            strategy requires a supported model. Its `input_tokens` trigger value must be at
            least 50,000 when provided; see [Anthropic's compaction documentation](https://platform.claude.com/docs/en/build-with-claude/compaction).
        betas: Anthropic beta identifiers.
        container: Container identifier, or an object with optional ``id`` and ``skills``.
            A string reuses an existing container. An object selects Skills for a fresh
            container or reuses one while attaching Skills. See
            [Anthropic's Skills container parameter](https://platform.claude.com/docs/en/build-with-claude/skills-guide#container-parameter).
        inference_geo: Anthropic's region to run the request in, such as ``us``. When omitted,
            Anthropic uses the workspace's ``default_inference_geo``. The response reports where
            the request ran in ``usage.inference_geo``. Providers without a matching option raise
            `UnsupportedParameterError`.
        output_format: Structured output, mirroring Anthropic's ``messages.parse``/``output_config``.
            Either a Pydantic ``BaseModel``/dataclass **type** (typed ``parsed_output``) or a raw
            Anthropic ``output_config`` **dict** for non-Pydantic JSON schemas (``parsed_output``
            holds the parsed JSON). Non-streaming calls return Anthropic's ``ParsedMessage``
            for types or mappings with a non-empty schema dict. Mappings without one return
            ``MessageResponse``. Providers with native support can stream schema-constrained
            Messages events.
            Native Anthropic typed beta requests return ``ParsedBetaMessage`` when
            ``context_management`` is set or beta identifiers are supplied.
        timeout: Per-request timeout in seconds, passed through to the provider's client/SDK.
            An explicit ``None`` is treated the same as omitting it (the provider's default
            applies), so it cannot request an unbounded timeout. Providers that have no
            per-request timeout raise `UnsupportedParameterError`; set a timeout on their
            client via `client_args` instead.
        api_key: API key for the provider.
        api_base: Base URL for the provider API.
        client_args: Additional provider-specific arguments for client instantiation.
        **kwargs: Additional provider-specific arguments.

    Returns:
        MessageResponse, or ParsedMessage for a typed or schema-backed `output_format`.
        Native Anthropic typed beta requests return ParsedBetaMessage instead.
        Streaming calls return an async iterator of MessageStreamEvent.

    """
    if provider is None:
        provider_key, model_id = AnyLLM.split_model_provider(model)
    else:
        provider_key = AnyLLM.resolve_provider_key(provider)
        model_id = model

    llm = AnyLLM.create(provider_key, api_key=api_key, api_base=api_base, **client_args or {})
    return await llm.amessages(
        model=model_id,
        messages=messages,
        max_tokens=max_tokens,
        system=system,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        stream=stream,
        stop_sequences=stop_sequences,
        tools=tools,
        tool_choice=tool_choice,
        metadata=metadata,
        thinking=thinking,
        cache_control=cache_control,
        prompt_cache_key=prompt_cache_key,
        service_tier=service_tier,
        context_management=context_management,
        betas=betas,
        container=container,
        inference_geo=inference_geo,
        output_format=output_format,
        timeout=timeout,
        **kwargs,
    )


def embedding(
    model: str,
    inputs: EmbeddingInputs,
    *,
    provider: str | LLMProvider | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> CreateEmbeddingResponse:
    """Create an embedding.

    Args:
        model: Model identifier. **Recommended**: Use with separate `provider` parameter (e.g., model='gpt-4', provider='openai').
            **Alternative**: Combined format 'provider:model' (e.g., 'openai:gpt-4').
            Legacy format 'provider/model' is also supported but deprecated.
        provider: **Recommended**: Provider name to use for the request (e.g., 'openai', 'mistral').
            When provided, the model parameter should contain only the model name.
        inputs: The input to embed: a string, or a list where each element is a string or a list of content parts
            (text, image_url, input_audio, file) that is embedded as one vector
        api_key: API key for the provider
        api_base: Base URL for the provider API
        client_args: Additional provider-specific arguments that will be passed to the provider's client instantiation.
        **kwargs: Additional provider-specific arguments that will be passed to the provider's API call.

    Returns:
        The embedding of the input text

    """
    if provider is None:
        provider_key, model_name = AnyLLM.split_model_provider(model)
    else:
        provider_key = AnyLLM.resolve_provider_key(provider)
        model_name = model

    llm = AnyLLM.create(provider_key, api_key=api_key, api_base=api_base, **client_args or {})
    check_embedding_inputs(llm, inputs)
    return llm._embedding(model_name, cast("str | list[str]", inputs), **kwargs)


async def aembedding(
    model: str,
    inputs: EmbeddingInputs,
    *,
    provider: str | LLMProvider | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> CreateEmbeddingResponse:
    """Create an embedding asynchronously.

    Args:
        model: Model identifier. **Recommended**: Use with separate `provider` parameter (e.g., model='text-embedding-3-small', provider='openai').
            **Alternative**: Combined format 'provider:model' (e.g., 'openai:text-embedding-3-small').
            Legacy format 'provider/model' is also supported but deprecated.
        provider: **Recommended**: Provider name to use for the request (e.g., 'openai', 'mistral').
            When provided, the model parameter should contain only the model name.
        inputs: The input to embed: a string, or a list where each element is a string or a list of content parts
            (text, image_url, input_audio, file) that is embedded as one vector
        api_key: API key for the provider
        api_base: Base URL for the provider API
        client_args: Additional provider-specific arguments that will be passed to the provider's client instantiation.
        **kwargs: Additional provider-specific arguments that will be passed to the provider's API call.

    Returns:
        The embedding of the input text

    """
    if provider is None:
        provider_key, model_name = AnyLLM.split_model_provider(model)
    else:
        provider_key = AnyLLM.resolve_provider_key(provider)
        model_name = model

    llm = AnyLLM.create(provider_key, api_key=api_key, api_base=api_base, **client_args or {})
    check_embedding_inputs(llm, inputs)
    return await llm._aembedding(model_name, cast("str | list[str]", inputs), **kwargs)


def image_generation(
    model: str,
    prompt: str,
    *,
    provider: str | LLMProvider | None = None,
    n: int | None = None,
    size: str | None = None,
    quality: str | None = None,
    style: str | None = None,
    response_format: Literal["url", "b64_json"] | None = None,
    user: str | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> ImagesResponse:
    """Generate an image from a text prompt.

    Args:
        model: Model identifier. **Recommended**: Use with separate `provider` parameter (e.g., model='dall-e-3', provider='openai').
            **Alternative**: Combined format 'provider:model' (e.g., 'openai:dall-e-3').
        provider: Provider name to use for the request (e.g., 'openai').
        prompt: A text description of the desired image(s).
        n: Number of images to generate.
        size: Size of the generated images (e.g., '1024x1024', '1792x1024').
        quality: Quality of the generated images ('standard' or 'hd').
        style: Style of the generated images ('vivid' or 'natural').
        response_format: Format of the generated images ('url' or 'b64_json').
        user: Unique identifier for the end user.
        api_key: API key for the provider.
        api_base: Base URL for the provider API.
        client_args: Additional provider-specific arguments for client instantiation.
        **kwargs: Additional provider-specific arguments.

    Returns:
        The image generation response from the provider.

    """
    if provider is None:
        provider_key, model_name = AnyLLM.split_model_provider(model)
    else:
        provider_key = AnyLLM.resolve_provider_key(provider)
        model_name = model

    llm = AnyLLM.create(provider_key, api_key=api_key, api_base=api_base, **client_args or {})
    return llm._image_generation(
        model_name,
        prompt,
        n=n,
        size=size,
        quality=quality,
        style=style,
        response_format=response_format,
        user=user,
        **kwargs,
    )


async def aimage_generation(
    model: str,
    prompt: str,
    *,
    provider: str | LLMProvider | None = None,
    n: int | None = None,
    size: str | None = None,
    quality: str | None = None,
    style: str | None = None,
    response_format: Literal["url", "b64_json"] | None = None,
    user: str | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> ImagesResponse:
    """Generate an image from a text prompt asynchronously.

    Args:
        model: Model identifier. **Recommended**: Use with separate `provider` parameter (e.g., model='dall-e-3', provider='openai').
            **Alternative**: Combined format 'provider:model' (e.g., 'openai:dall-e-3').
        provider: Provider name to use for the request (e.g., 'openai').
        prompt: A text description of the desired image(s).
        n: Number of images to generate.
        size: Size of the generated images (e.g., '1024x1024', '1792x1024').
        quality: Quality of the generated images ('standard' or 'hd').
        style: Style of the generated images ('vivid' or 'natural').
        response_format: Format of the generated images ('url' or 'b64_json').
        user: Unique identifier for the end user.
        api_key: API key for the provider.
        api_base: Base URL for the provider API.
        client_args: Additional provider-specific arguments for client instantiation.
        **kwargs: Additional provider-specific arguments.

    Returns:
        The image generation response from the provider.

    """
    if provider is None:
        provider_key, model_name = AnyLLM.split_model_provider(model)
    else:
        provider_key = AnyLLM.resolve_provider_key(provider)
        model_name = model

    llm = AnyLLM.create(provider_key, api_key=api_key, api_base=api_base, **client_args or {})
    return await llm.aimage_generation(
        model_name,
        prompt,
        n=n,
        size=size,
        quality=quality,
        style=style,
        response_format=response_format,
        user=user,
        **kwargs,
    )


def image_edit(
    model: str,
    image: ImageInput,
    prompt: str,
    *,
    provider: str | LLMProvider | None = None,
    n: int | None = None,
    size: str | None = None,
    quality: str | None = None,
    response_format: Literal["url", "b64_json"] | None = None,
    user: str | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> ImagesResponse:
    """Edit or extend one or more images from a text prompt.

    Args:
        model: Model identifier. **Recommended**: Use with separate `provider` parameter (e.g., model='gpt-image-1', provider='openai').
            **Alternative**: Combined format 'provider:model' (e.g., 'openai:gpt-image-1').
        image: The image to edit, or a list of images. Each is bytes, a path, a readable binary
            file object, or a `(filename, content, content_type)` tuple. PNG, JPEG and WEBP bytes
            are uploaded under their content type.
        prompt: A text description of the desired image(s).
        provider: Provider name to use for the request (e.g., 'openai').
        n: Number of images to generate.
        size: Size of the generated images (e.g., '1024x1024').
        quality: Quality of the generated images (e.g., 'low', 'medium', 'high').
        response_format: Format of the generated images ('url' or 'b64_json').
        user: Unique identifier for the end user.
        api_key: API key for the provider.
        api_base: Base URL for the provider API.
        client_args: Additional provider-specific arguments for client instantiation.
        **kwargs: Additional provider-specific arguments.

    Returns:
        The image edit response from the provider.

    """
    if provider is None:
        provider_key, model_name = AnyLLM.split_model_provider(model)
    else:
        provider_key = AnyLLM.resolve_provider_key(provider)
        model_name = model

    llm = AnyLLM.create(provider_key, api_key=api_key, api_base=api_base, **client_args or {})
    return llm._image_edit(
        model_name,
        image,
        prompt,
        n=n,
        size=size,
        quality=quality,
        response_format=response_format,
        user=user,
        **kwargs,
    )


async def aimage_edit(
    model: str,
    image: ImageInput,
    prompt: str,
    *,
    provider: str | LLMProvider | None = None,
    n: int | None = None,
    size: str | None = None,
    quality: str | None = None,
    response_format: Literal["url", "b64_json"] | None = None,
    user: str | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> ImagesResponse:
    """Edit or extend one or more images from a text prompt asynchronously.

    Args:
        model: Model identifier. **Recommended**: Use with separate `provider` parameter (e.g., model='gpt-image-1', provider='openai').
            **Alternative**: Combined format 'provider:model' (e.g., 'openai:gpt-image-1').
        image: The image to edit, or a list of images. Each is bytes, a path, a readable binary
            file object, or a `(filename, content, content_type)` tuple. PNG, JPEG and WEBP bytes
            are uploaded under their content type.
        prompt: A text description of the desired image(s).
        provider: Provider name to use for the request (e.g., 'openai').
        n: Number of images to generate.
        size: Size of the generated images (e.g., '1024x1024').
        quality: Quality of the generated images (e.g., 'low', 'medium', 'high').
        response_format: Format of the generated images ('url' or 'b64_json').
        user: Unique identifier for the end user.
        api_key: API key for the provider.
        api_base: Base URL for the provider API.
        client_args: Additional provider-specific arguments for client instantiation.
        **kwargs: Additional provider-specific arguments.

    Returns:
        The image edit response from the provider.

    """
    if provider is None:
        provider_key, model_name = AnyLLM.split_model_provider(model)
    else:
        provider_key = AnyLLM.resolve_provider_key(provider)
        model_name = model

    llm = AnyLLM.create(provider_key, api_key=api_key, api_base=api_base, **client_args or {})
    return await llm.aimage_edit(
        model_name,
        image,
        prompt,
        n=n,
        size=size,
        quality=quality,
        response_format=response_format,
        user=user,
        **kwargs,
    )


def transcription(
    model: str,
    file: AudioInput,
    *,
    provider: str | LLMProvider | None = None,
    filename: str | None = None,
    mime_type: str | None = None,
    language: str | None = None,
    prompt: str | None = None,
    response_format: str | None = None,
    temperature: float | None = None,
    timestamp_granularities: list[str] | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> Transcription:
    """Transcribe audio from a file.

    Args:
        model: Model identifier. **Recommended**: Use with separate `provider` parameter
            (e.g., model='whisper-1', provider='openai').
            **Alternative**: Combined format 'provider:model' (e.g., 'openai:whisper-1').
        file: Audio to transcribe: bytes, a readable binary file object, or a path.
            Supported formats: flac, mp3, mp4, mpeg, mpga, m4a, ogg, wav, webm.
        provider: Provider name to use for the request (e.g., 'openai').
        filename: Name to upload the audio under. Defaults to the path or file object's name,
            else a name derived from the audio format found in the bytes. Providers reject
            audio whose name and content type do not identify its format.
        mime_type: Content type to upload the audio under. Defaults to one guessed from
            `filename`, else from the bytes.
        language: The language of the input audio in ISO-639-1 format.
        prompt: Optional text to guide the model's style or continue a previous segment.
        response_format: Output format: 'json', 'text', 'srt', 'verbose_json', or 'vtt'.
        temperature: Sampling temperature, between 0 and 1.
        timestamp_granularities: Timestamp granularities ('word' and/or 'segment').
            Requires response_format='verbose_json'.
        api_key: API key for the provider.
        api_base: Base URL for the provider API.
        client_args: Additional provider-specific arguments for client instantiation.
        **kwargs: Additional provider-specific arguments.

    Returns:
        The transcription response from the provider.

    """
    if provider is None:
        provider_key, model_name = AnyLLM.split_model_provider(model)
    else:
        provider_key = AnyLLM.resolve_provider_key(provider)
        model_name = model

    llm = AnyLLM.create(provider_key, api_key=api_key, api_base=api_base, **client_args or {})
    return llm._transcription(
        model_name,
        file,
        filename=filename,
        mime_type=mime_type,
        language=language,
        prompt=prompt,
        response_format=response_format,
        temperature=temperature,
        timestamp_granularities=timestamp_granularities,
        **kwargs,
    )


async def atranscription(
    model: str,
    file: AudioInput,
    *,
    provider: str | LLMProvider | None = None,
    filename: str | None = None,
    mime_type: str | None = None,
    language: str | None = None,
    prompt: str | None = None,
    response_format: str | None = None,
    temperature: float | None = None,
    timestamp_granularities: list[str] | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> Transcription:
    """Transcribe audio from a file asynchronously.

    Args:
        model: Model identifier. **Recommended**: Use with separate `provider` parameter
            (e.g., model='whisper-1', provider='openai').
            **Alternative**: Combined format 'provider:model' (e.g., 'openai:whisper-1').
        file: Audio to transcribe: bytes, a readable binary file object, or a path.
            Supported formats: flac, mp3, mp4, mpeg, mpga, m4a, ogg, wav, webm.
        provider: Provider name to use for the request (e.g., 'openai').
        filename: Name to upload the audio under. Defaults to the path or file object's name,
            else a name derived from the audio format found in the bytes. Providers reject
            audio whose name and content type do not identify its format.
        mime_type: Content type to upload the audio under. Defaults to one guessed from
            `filename`, else from the bytes.
        language: The language of the input audio in ISO-639-1 format.
        prompt: Optional text to guide the model's style or continue a previous segment.
        response_format: Output format: 'json', 'text', 'srt', 'verbose_json', or 'vtt'.
        temperature: Sampling temperature, between 0 and 1.
        timestamp_granularities: Timestamp granularities ('word' and/or 'segment').
            Requires response_format='verbose_json'.
        api_key: API key for the provider.
        api_base: Base URL for the provider API.
        client_args: Additional provider-specific arguments for client instantiation.
        **kwargs: Additional provider-specific arguments.

    Returns:
        The transcription response from the provider.

    """
    if provider is None:
        provider_key, model_name = AnyLLM.split_model_provider(model)
    else:
        provider_key = AnyLLM.resolve_provider_key(provider)
        model_name = model

    llm = AnyLLM.create(provider_key, api_key=api_key, api_base=api_base, **client_args or {})
    return await llm.atranscription(
        model_name,
        file,
        filename=filename,
        mime_type=mime_type,
        language=language,
        prompt=prompt,
        response_format=response_format,  # type: ignore[arg-type]
        temperature=temperature,
        timestamp_granularities=timestamp_granularities,  # type: ignore[arg-type]
        **kwargs,
    )


def speech(
    model: str,
    input: str,  # noqa: A002
    voice: str,
    *,
    provider: str | LLMProvider | None = None,
    instructions: str | None = None,
    response_format: str | None = None,
    speed: float | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> bytes:
    """Generate speech from text.

    Args:
        model: Model identifier. **Recommended**: Use with separate `provider` parameter
            (e.g., model='tts-1', provider='openai').
            **Alternative**: Combined format 'provider:model' (e.g., 'openai:tts-1').
        input: The text to generate audio for. Maximum 4096 characters.
        voice: The voice to use for generation (e.g., 'alloy', 'echo', 'shimmer').
        provider: Provider name to use for the request (e.g., 'openai').
        instructions: Additional voice instructions (not supported by all models).
        response_format: Output audio format: 'mp3', 'opus', 'aac', 'flac', 'wav', or 'pcm'.
        speed: Speed of the generated audio (0.25 to 4.0). Default 1.0.
        api_key: API key for the provider.
        api_base: Base URL for the provider API.
        client_args: Additional provider-specific arguments for client instantiation.
        **kwargs: Additional provider-specific arguments.

    Returns:
        The generated audio content as bytes.

    """
    if provider is None:
        provider_key, model_name = AnyLLM.split_model_provider(model)
    else:
        provider_key = AnyLLM.resolve_provider_key(provider)
        model_name = model

    llm = AnyLLM.create(provider_key, api_key=api_key, api_base=api_base, **client_args or {})
    return llm._speech(
        model_name,
        input,
        voice,
        instructions=instructions,
        response_format=response_format,
        speed=speed,
        **kwargs,
    )


async def aspeech(
    model: str,
    input: str,  # noqa: A002
    voice: str,
    *,
    provider: str | LLMProvider | None = None,
    instructions: str | None = None,
    response_format: str | None = None,
    speed: float | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> bytes:
    """Generate speech from text asynchronously.

    Args:
        model: Model identifier. **Recommended**: Use with separate `provider` parameter
            (e.g., model='tts-1', provider='openai').
            **Alternative**: Combined format 'provider:model' (e.g., 'openai:tts-1').
        input: The text to generate audio for. Maximum 4096 characters.
        voice: The voice to use for generation (e.g., 'alloy', 'echo', 'shimmer').
        provider: Provider name to use for the request (e.g., 'openai').
        instructions: Additional voice instructions (not supported by all models).
        response_format: Output audio format: 'mp3', 'opus', 'aac', 'flac', 'wav', or 'pcm'.
        speed: Speed of the generated audio (0.25 to 4.0). Default 1.0.
        api_key: API key for the provider.
        api_base: Base URL for the provider API.
        client_args: Additional provider-specific arguments for client instantiation.
        **kwargs: Additional provider-specific arguments.

    Returns:
        The generated audio content as bytes.

    """
    if provider is None:
        provider_key, model_name = AnyLLM.split_model_provider(model)
    else:
        provider_key = AnyLLM.resolve_provider_key(provider)
        model_name = model

    llm = AnyLLM.create(provider_key, api_key=api_key, api_base=api_base, **client_args or {})
    return await llm.aspeech(
        model_name,
        input,
        voice,
        instructions=instructions,
        response_format=response_format,  # type: ignore[arg-type]
        speed=speed,
        **kwargs,
    )


def moderation(
    model: str,
    input: str | list[str] | list[dict[str, Any]],  # noqa: A002
    *,
    provider: str | LLMProvider | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> ModerationResponse:
    """Run a content-moderation check.

    Args:
        model: Model identifier. **Recommended**: Use with separate `provider`
            parameter (e.g., ``model='omni-moderation-latest', provider='openai'``).
            **Alternative**: Combined format 'provider:model'.
            Legacy format 'provider/model' is also supported but deprecated.
        input: A string, a list of strings, or a list of OpenAI-style content-part
            dicts (for OpenAI ``omni-moderation-*`` multimodal input).
        provider: Provider name to use for the request (e.g., 'openai', 'mistral').
            When provided, ``model`` should contain only the model name.
        api_key: API key for the provider
        api_base: Base URL for the provider API
        client_args: Additional provider-specific arguments passed to the provider's client.
        **kwargs: Additional provider-specific arguments for the API call. Pass
            ``include_raw=True`` to populate ``ModerationResult.provider_raw``.

    Returns:
        A ModerationResponse with one ``ModerationResult`` per input item.

    Raises:
        NotImplementedError: If the chosen provider does not support moderation.

    """
    if provider is None:
        provider_key, model_name = AnyLLM.split_model_provider(model)
    else:
        provider_key = AnyLLM.resolve_provider_key(provider)
        model_name = model

    llm = AnyLLM.create(provider_key, api_key=api_key, api_base=api_base, **client_args or {})
    return llm._moderation(model_name, input, **kwargs)


async def amoderation(
    model: str,
    input: str | list[str] | list[dict[str, Any]],  # noqa: A002
    *,
    provider: str | LLMProvider | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> ModerationResponse:
    """Async version of :func:`moderation`."""
    if provider is None:
        provider_key, model_name = AnyLLM.split_model_provider(model)
    else:
        provider_key = AnyLLM.resolve_provider_key(provider)
        model_name = model

    llm = AnyLLM.create(provider_key, api_key=api_key, api_base=api_base, **client_args or {})
    return await llm._amoderation(model_name, input, **kwargs)


def _resolve_llm(
    model: str,
    provider: str | LLMProvider | None,
    api_key: str | None,
    api_base: str | None,
    client_args: dict[str, Any] | None,
) -> tuple[AnyLLM, str]:
    """Create the provider for ``model`` and return it with the bare model name.

    Called only by the public functions, so the legacy-format warning is raised one frame
    further up than usual to still point at the caller's line.
    """
    if provider is None:
        provider_key, model_name = AnyLLM.split_model_provider(model, stacklevel=4)
    else:
        provider_key = AnyLLM.resolve_provider_key(provider)
        model_name = model

    llm = AnyLLM.create(provider_key, api_key=api_key, api_base=api_base, **client_args or {})
    return llm, model_name


def rerank(
    model: str,
    query: str,
    documents: list[str],
    *,
    top_n: int | None = None,
    max_tokens_per_doc: int | None = None,
    provider: str | LLMProvider | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> RerankResponse:
    """Rerank documents by relevance to a query.

    Args:
        model: Provider-prefixed model ID (e.g., "cohere:rerank-v3.5").
        query: The search query string.
        documents: List of document strings to rerank.
        top_n: Maximum number of results to return. Defaults to all documents.
        max_tokens_per_doc: Per-document token truncation limit.
        provider: Provider name or enum. Inferred from model string if omitted.
        api_key: Provider API key. Falls back to environment variable.
        api_base: Provider API base URL. Falls back to environment variable.
        client_args: Additional arguments passed to the provider client constructor.
        **kwargs: Additional provider-specific parameters.

    Returns:
        RerankResponse with results sorted by relevance_score descending.

    Raises:
        NotImplementedError: If the provider does not support reranking.

    """
    if top_n is not None:
        kwargs["top_n"] = top_n
    if max_tokens_per_doc is not None:
        kwargs["max_tokens_per_doc"] = max_tokens_per_doc
    llm, model_name = _resolve_llm(model, provider, api_key, api_base, client_args)
    return llm._rerank(model_name, query, documents, **kwargs)


async def arerank(
    model: str,
    query: str,
    documents: list[str],
    *,
    top_n: int | None = None,
    max_tokens_per_doc: int | None = None,
    provider: str | LLMProvider | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> RerankResponse:
    """Rerank documents by relevance to a query (async).

    See rerank() for full documentation.
    """
    if top_n is not None:
        kwargs["top_n"] = top_n
    if max_tokens_per_doc is not None:
        kwargs["max_tokens_per_doc"] = max_tokens_per_doc
    llm, model_name = _resolve_llm(model, provider, api_key, api_base, client_args)
    return await llm.arerank(model_name, query, documents, **kwargs)


def decide(
    model: str,
    state: JSONContent,
    questions: QuestionsInput,
    *,
    provider: str | LLMProvider | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    images: list[str] | None = None,
    **kwargs: Any,
) -> DecideResponse:
    """Answer named yes/no, choice, and score questions about a state.

    Args:
        model: Provider-prefixed model ID (e.g., "typesafe:jev-latest").
        state: Text, a JSON object, or an array the questions refer to.
        questions: Names mapped to `Noul`, `Choice` or `Score` questions, their dict forms, or
            objects with the same attributes.
        provider: Provider name or enum. Inferred from model string if omitted.
        api_key: Provider API key. Falls back to environment variable.
        api_base: Provider API base URL. Falls back to environment variable.
        client_args: Additional arguments passed to the provider client constructor.
        images: Images the questions refer to, as data URLs (`data:image/...;base64,...`).
            Providers that do not accept images raise `UnsupportedParameterError`.
        **kwargs: Additional arguments for the call, such as `timeout` in seconds.

    Returns:
        DecideResponse with one answer per question, keyed by question name.

    Raises:
        NotImplementedError: If the provider does not support decide. Raised as is, with or
            without unified exceptions.
        pydantic.ValidationError: If `questions` is not a mapping of valid questions.

    """
    llm, model_name = _resolve_llm(model, provider, api_key, api_base, client_args)
    return llm.decide(model_name, state, questions, images=images, **kwargs)


async def adecide(
    model: str,
    state: JSONContent,
    questions: QuestionsInput,
    *,
    provider: str | LLMProvider | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    images: list[str] | None = None,
    **kwargs: Any,
) -> DecideResponse:
    """Answer named yes/no, choice, and score questions about a state (async).

    See decide() for full documentation.
    """
    llm, model_name = _resolve_llm(model, provider, api_key, api_base, client_args)
    return await llm.adecide(model_name, state, questions, images=images, **kwargs)


def list_models(
    provider: str | LLMProvider,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> Sequence[Model]:
    """List available models for a provider."""
    llm = AnyLLM.create(AnyLLM.resolve_provider_key(provider), api_key=api_key, api_base=api_base, **client_args or {})
    return llm.list_models(**kwargs)


async def alist_models(
    provider: str | LLMProvider,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> Sequence[Model]:
    """List available models for a provider asynchronously."""
    llm = AnyLLM.create(AnyLLM.resolve_provider_key(provider), api_key=api_key, api_base=api_base, **client_args or {})
    return await llm.alist_models(**kwargs)


def create_batch(
    provider: str | LLMProvider,
    input_file_path: str,
    endpoint: str,
    *,
    completion_window: str = "24h",
    metadata: dict[str, str] | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> Batch:
    """Create a batch job.

    Args:
        provider: Provider name to use for the request (e.g., 'openai', 'mistral')
        input_file_path: Path to a local file containing batch requests in JSONL format.
        endpoint: The endpoint to be used for all requests (e.g., '/v1/chat/completions')
        completion_window: The time frame within which the batch should be processed (default: '24h')
        metadata: Optional custom metadata for the batch
        api_key: API key for the provider
        api_base: Base URL for the provider API
        client_args: Additional provider-specific arguments for client instantiation
        **kwargs: Additional provider-specific arguments

    Returns:
        The created batch object

    """
    llm = AnyLLM.create(AnyLLM.resolve_provider_key(provider), api_key=api_key, api_base=api_base, **client_args or {})
    return llm.create_batch(
        input_file_path=input_file_path,
        endpoint=endpoint,
        completion_window=completion_window,
        metadata=metadata,
        **kwargs,
    )


async def acreate_batch(
    provider: str | LLMProvider,
    input_file_path: str,
    endpoint: str,
    *,
    completion_window: str = "24h",
    metadata: dict[str, str] | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> Batch:
    """Create a batch job asynchronously.

    Args:
        provider: Provider name to use for the request (e.g., 'openai', 'mistral')
        input_file_path: Path to a local file containing batch requests in JSONL format.
        endpoint: The endpoint to be used for all requests (e.g., '/v1/chat/completions')
        completion_window: The time frame within which the batch should be processed (default: '24h')
        metadata: Optional custom metadata for the batch
        api_key: API key for the provider
        api_base: Base URL for the provider API
        client_args: Additional provider-specific arguments for client instantiation
        **kwargs: Additional provider-specific arguments

    Returns:
        The created batch object

    """
    llm = AnyLLM.create(AnyLLM.resolve_provider_key(provider), api_key=api_key, api_base=api_base, **client_args or {})
    return await llm.acreate_batch(
        input_file_path=input_file_path,
        endpoint=endpoint,
        completion_window=completion_window,
        metadata=metadata,
        **kwargs,
    )


def retrieve_batch(
    provider: str | LLMProvider,
    batch_id: str,
    *,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> Batch:
    """Retrieve a batch job.

    Args:
        provider: Provider name to use for the request (e.g., 'openai', 'mistral')
        batch_id: The ID of the batch to retrieve
        api_key: API key for the provider
        api_base: Base URL for the provider API
        client_args: Additional provider-specific arguments for client instantiation
        **kwargs: Additional provider-specific arguments

    Returns:
        The batch object

    """
    llm = AnyLLM.create(AnyLLM.resolve_provider_key(provider), api_key=api_key, api_base=api_base, **client_args or {})
    return llm.retrieve_batch(batch_id, **kwargs)


async def aretrieve_batch(
    provider: str | LLMProvider,
    batch_id: str,
    *,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> Batch:
    """Retrieve a batch job asynchronously.

    Args:
        provider: Provider name to use for the request (e.g., 'openai', 'mistral')
        batch_id: The ID of the batch to retrieve
        api_key: API key for the provider
        api_base: Base URL for the provider API
        client_args: Additional provider-specific arguments for client instantiation
        **kwargs: Additional provider-specific arguments

    Returns:
        The batch object

    """
    llm = AnyLLM.create(AnyLLM.resolve_provider_key(provider), api_key=api_key, api_base=api_base, **client_args or {})
    return await llm.aretrieve_batch(batch_id, **kwargs)


def cancel_batch(
    provider: str | LLMProvider,
    batch_id: str,
    *,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> Batch:
    """Cancel a batch job.

    Args:
        provider: Provider name to use for the request (e.g., 'openai', 'mistral')
        batch_id: The ID of the batch to cancel
        api_key: API key for the provider
        api_base: Base URL for the provider API
        client_args: Additional provider-specific arguments for client instantiation
        **kwargs: Additional provider-specific arguments

    Returns:
        The cancelled batch object

    """
    llm = AnyLLM.create(AnyLLM.resolve_provider_key(provider), api_key=api_key, api_base=api_base, **client_args or {})
    return llm.cancel_batch(batch_id, **kwargs)


async def acancel_batch(
    provider: str | LLMProvider,
    batch_id: str,
    *,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> Batch:
    """Cancel a batch job asynchronously.

    Args:
        provider: Provider name to use for the request (e.g., 'openai', 'mistral')
        batch_id: The ID of the batch to cancel
        api_key: API key for the provider
        api_base: Base URL for the provider API
        client_args: Additional provider-specific arguments for client instantiation
        **kwargs: Additional provider-specific arguments

    Returns:
        The cancelled batch object

    """
    llm = AnyLLM.create(AnyLLM.resolve_provider_key(provider), api_key=api_key, api_base=api_base, **client_args or {})
    return await llm.acancel_batch(batch_id, **kwargs)


def list_batches(
    provider: str | LLMProvider,
    *,
    after: str | None = None,
    limit: int | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> Sequence[Batch]:
    """List batch jobs.

    Args:
        provider: Provider name to use for the request (e.g., 'openai', 'mistral')
        after: A cursor for pagination. Returns batches after this batch ID.
        limit: Maximum number of batches to return. When omitted, the provider's own default applies.
        api_key: API key for the provider
        api_base: Base URL for the provider API
        client_args: Additional provider-specific arguments for client instantiation
        **kwargs: Additional provider-specific arguments

    Returns:
        A list of batch objects

    """
    llm = AnyLLM.create(AnyLLM.resolve_provider_key(provider), api_key=api_key, api_base=api_base, **client_args or {})
    return llm.list_batches(after=after, limit=limit, **kwargs)


async def alist_batches(
    provider: str | LLMProvider,
    *,
    after: str | None = None,
    limit: int | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> Sequence[Batch]:
    """List batch jobs asynchronously.

    Args:
        provider: Provider name to use for the request (e.g., 'openai', 'mistral')
        after: A cursor for pagination. Returns batches after this batch ID.
        limit: Maximum number of batches to return. When omitted, the provider's own default applies.
        api_key: API key for the provider
        api_base: Base URL for the provider API
        client_args: Additional provider-specific arguments for client instantiation
        **kwargs: Additional provider-specific arguments

    Returns:
        A list of batch objects

    """
    llm = AnyLLM.create(AnyLLM.resolve_provider_key(provider), api_key=api_key, api_base=api_base, **client_args or {})
    return await llm.alist_batches(after=after, limit=limit, **kwargs)


def retrieve_batch_results(
    provider: str | LLMProvider,
    batch_id: str,
    *,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> BatchResult:
    """Retrieve the results of a completed batch job.

    Args:
        provider: Provider name (e.g., 'openai', 'mistral', 'anthropic', 'otari')
        batch_id: The ID of the batch to retrieve results for.
        api_key: API key for the provider
        api_base: Base URL for the provider API
        client_args: Additional provider-specific arguments for client instantiation
        **kwargs: Additional provider-specific arguments

    Returns:
        The batch results containing per-request outcomes.

    """
    llm = AnyLLM.create(AnyLLM.resolve_provider_key(provider), api_key=api_key, api_base=api_base, **client_args or {})
    return llm.retrieve_batch_results(batch_id, **kwargs)


async def aretrieve_batch_results(
    provider: str | LLMProvider,
    batch_id: str,
    *,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> BatchResult:
    """Retrieve the results of a completed batch job asynchronously.

    Args:
        provider: Provider name (e.g., 'openai', 'mistral', 'anthropic', 'otari')
        batch_id: The ID of the batch to retrieve results for.
        api_key: API key for the provider
        api_base: Base URL for the provider API
        client_args: Additional provider-specific arguments for client instantiation
        **kwargs: Additional provider-specific arguments

    Returns:
        The batch results containing per-request outcomes.

    """
    llm = AnyLLM.create(AnyLLM.resolve_provider_key(provider), api_key=api_key, api_base=api_base, **client_args or {})
    return await llm.aretrieve_batch_results(batch_id, **kwargs)


def video_generation(
    model: str,
    prompt: str,
    *,
    provider: str | LLMProvider | None = None,
    seconds: int | None = None,
    size: str | None = None,
    resolution: str | None = None,
    aspect_ratio: str | None = None,
    seed: int | None = None,
    negative_prompt: str | None = None,
    reference_images: list[str] | None = None,
    reference_audios: list[str] | None = None,
    reference_videos: list[str] | None = None,
    first_frame: str | None = None,
    last_frame: str | None = None,
    generate_audio: bool | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> VideoJob:
    """Start a video generation job.

    Video generation is slow, so the provider returns a job rather than a video. Poll it with
    `retrieve_video`, or wait with `poll_video`, until `VideoJob.done`.

    Args:
        model: Model identifier. **Recommended**: Use with separate `provider` parameter (e.g., model='ByteDance/Seedance-2.0', provider='together').
            **Alternative**: Combined format 'provider:model' (e.g., 'together:ByteDance/Seedance-2.0').
        provider: Provider name to use for the request (e.g., 'together').
        prompt: A text description of the desired video.
        seconds: Length of the video in seconds.
        size: Size of the video as ``WIDTHxHEIGHT`` (e.g., '1280x720'). Not combined with the next two.
        resolution: How sharp, by short side: '480p', '720p', '1080p' or '4k'.
        aspect_ratio: What shape, as ``WIDTH:HEIGHT`` (e.g., '16:9').
        seed: Seed for reproducible generation.
        negative_prompt: What the video should not contain.
        reference_images: Image URLs the video should take its subjects or style from.
        reference_audios: Audio URLs the video should follow, for lip sync, beat-matched motion or a sound track.
        reference_videos: Video URLs the video should take its motion, subjects or style from.
        first_frame: Image URL to start the video from.
        last_frame: Image URL to end the video on.
        generate_audio: Whether the video carries a sound track. None leaves the provider's default.
        api_key: API key for the provider.
        api_base: Base URL for the provider API.
        client_args: Additional provider-specific arguments for client instantiation.
        **kwargs: Additional provider-specific arguments.

    Returns:
        The video job, usually still `queued` or `in_progress`.

    """
    if provider is None:
        provider_key, model_name = AnyLLM.split_model_provider(model)
    else:
        provider_key = AnyLLM.resolve_provider_key(provider)
        model_name = model

    llm = AnyLLM.create(provider_key, api_key=api_key, api_base=api_base, **client_args or {})
    return llm.video_generation(
        model_name,
        prompt,
        seconds=seconds,
        size=size,
        resolution=resolution,
        aspect_ratio=aspect_ratio,
        seed=seed,
        negative_prompt=negative_prompt,
        reference_images=reference_images,
        reference_audios=reference_audios,
        reference_videos=reference_videos,
        first_frame=first_frame,
        last_frame=last_frame,
        generate_audio=generate_audio,
        **kwargs,
    )


async def avideo_generation(
    model: str,
    prompt: str,
    *,
    provider: str | LLMProvider | None = None,
    seconds: int | None = None,
    size: str | None = None,
    resolution: str | None = None,
    aspect_ratio: str | None = None,
    seed: int | None = None,
    negative_prompt: str | None = None,
    reference_images: list[str] | None = None,
    reference_audios: list[str] | None = None,
    reference_videos: list[str] | None = None,
    first_frame: str | None = None,
    last_frame: str | None = None,
    generate_audio: bool | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> VideoJob:
    """Start a video generation job asynchronously.

    Video generation is slow, so the provider returns a job rather than a video. Poll it with
    `aretrieve_video`, or wait with `apoll_video`, until `VideoJob.done`.

    Args:
        model: Model identifier. **Recommended**: Use with separate `provider` parameter (e.g., model='ByteDance/Seedance-2.0', provider='together').
            **Alternative**: Combined format 'provider:model' (e.g., 'together:ByteDance/Seedance-2.0').
        provider: Provider name to use for the request (e.g., 'together').
        prompt: A text description of the desired video.
        seconds: Length of the video in seconds.
        size: Size of the video as ``WIDTHxHEIGHT`` (e.g., '1280x720'). Not combined with the next two.
        resolution: How sharp, by short side: '480p', '720p', '1080p' or '4k'.
        aspect_ratio: What shape, as ``WIDTH:HEIGHT`` (e.g., '16:9').
        seed: Seed for reproducible generation.
        negative_prompt: What the video should not contain.
        reference_images: Image URLs the video should take its subjects or style from.
        reference_audios: Audio URLs the video should follow, for lip sync, beat-matched motion or a sound track.
        reference_videos: Video URLs the video should take its motion, subjects or style from.
        first_frame: Image URL to start the video from.
        last_frame: Image URL to end the video on.
        generate_audio: Whether the video carries a sound track. None leaves the provider's default.
        api_key: API key for the provider.
        api_base: Base URL for the provider API.
        client_args: Additional provider-specific arguments for client instantiation.
        **kwargs: Additional provider-specific arguments.

    Returns:
        The video job, usually still `queued` or `in_progress`.

    """
    if provider is None:
        provider_key, model_name = AnyLLM.split_model_provider(model)
    else:
        provider_key = AnyLLM.resolve_provider_key(provider)
        model_name = model

    llm = AnyLLM.create(provider_key, api_key=api_key, api_base=api_base, **client_args or {})
    return await llm.avideo_generation(
        model_name,
        prompt,
        seconds=seconds,
        size=size,
        resolution=resolution,
        aspect_ratio=aspect_ratio,
        seed=seed,
        negative_prompt=negative_prompt,
        reference_images=reference_images,
        reference_audios=reference_audios,
        reference_videos=reference_videos,
        first_frame=first_frame,
        last_frame=last_frame,
        generate_audio=generate_audio,
        **kwargs,
    )


def retrieve_video(
    provider: str | LLMProvider,
    video_id: str,
    *,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> VideoJob:
    """Retrieve a video job.

    Args:
        provider: Provider name to use for the request (e.g., 'together')
        video_id: The ID of the video job to retrieve
        api_key: API key for the provider
        api_base: Base URL for the provider API
        client_args: Additional provider-specific arguments for client instantiation
        **kwargs: Additional provider-specific arguments

    Returns:
        The video job with its current status, and its outputs once completed.

    """
    llm = AnyLLM.create(AnyLLM.resolve_provider_key(provider), api_key=api_key, api_base=api_base, **client_args or {})
    return llm.retrieve_video(video_id, **kwargs)


async def aretrieve_video(
    provider: str | LLMProvider,
    video_id: str,
    *,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> VideoJob:
    """Retrieve a video job asynchronously.

    Args:
        provider: Provider name to use for the request (e.g., 'together')
        video_id: The ID of the video job to retrieve
        api_key: API key for the provider
        api_base: Base URL for the provider API
        client_args: Additional provider-specific arguments for client instantiation
        **kwargs: Additional provider-specific arguments

    Returns:
        The video job with its current status, and its outputs once completed.

    """
    llm = AnyLLM.create(AnyLLM.resolve_provider_key(provider), api_key=api_key, api_base=api_base, **client_args or {})
    return await llm.aretrieve_video(video_id, **kwargs)


def complete_video_job(
    provider: str | LLMProvider,
    payload: dict[str, Any],
    *,
    model: str | None = None,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
) -> VideoJob:
    """Finish a video job from the callback its provider posted to the caller's webhook.

    The caller serves the webhook and passes the body it receives here. Nothing is sent to the
    provider, so there is no async twin.

    Args:
        provider: Provider that runs the job (e.g., 'deepinfra')
        payload: The JSON body the provider posted to the webhook
        model: The model that rendered the job, for a callback that does not name it
        api_key: API key for the provider
        api_base: Base URL for the provider API
        client_args: Additional provider-specific arguments for client instantiation

    Returns:
        The job the callback describes, usually `completed` or `failed`.

    """
    llm = AnyLLM.create(AnyLLM.resolve_provider_key(provider), api_key=api_key, api_base=api_base, **client_args or {})
    return llm.complete_video_job(payload, model=model)


def poll_video(
    provider: str | LLMProvider,
    video_id: str,
    *,
    poll_interval: float = 5.0,
    timeout: float | None = 600.0,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> VideoJob:
    """Wait for a video job to finish.

    Args:
        provider: Provider name to use for the request (e.g., 'together')
        video_id: The ID of the video job to wait for
        poll_interval: Seconds to wait between retrievals
        timeout: Seconds to wait in total before giving up, or `None` to wait forever
        api_key: API key for the provider
        api_base: Base URL for the provider API
        client_args: Additional provider-specific arguments for client instantiation
        **kwargs: Additional provider-specific arguments passed to each retrieval

    Returns:
        The finished video job. A `failed` job is returned, not raised, so its `error` can be read.

    Raises:
        TimeoutError: If the job is still running after `timeout` seconds.

    """
    llm = AnyLLM.create(AnyLLM.resolve_provider_key(provider), api_key=api_key, api_base=api_base, **client_args or {})
    return llm.poll_video(video_id, poll_interval=poll_interval, timeout=timeout, **kwargs)


async def apoll_video(
    provider: str | LLMProvider,
    video_id: str,
    *,
    poll_interval: float = 5.0,
    timeout: float | None = 600.0,  # noqa: ASYNC109  # total wait across polls, enforced by AnyLLM.apoll_video
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> VideoJob:
    """Wait for a video job to finish asynchronously.

    Args:
        provider: Provider name to use for the request (e.g., 'together')
        video_id: The ID of the video job to wait for
        poll_interval: Seconds to wait between retrievals
        timeout: Seconds to wait in total before giving up, or `None` to wait forever
        api_key: API key for the provider
        api_base: Base URL for the provider API
        client_args: Additional provider-specific arguments for client instantiation
        **kwargs: Additional provider-specific arguments passed to each retrieval

    Returns:
        The finished video job. A `failed` job is returned, not raised, so its `error` can be read.

    Raises:
        TimeoutError: If the job is still running after `timeout` seconds.

    """
    llm = AnyLLM.create(AnyLLM.resolve_provider_key(provider), api_key=api_key, api_base=api_base, **client_args or {})
    return await llm.apoll_video(video_id, poll_interval=poll_interval, timeout=timeout, **kwargs)


def download_video(
    provider: str | LLMProvider,
    output: VideoOutput,
    *,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> bytes:
    """Download a generated video.

    Args:
        provider: Provider that generated the video (e.g., 'together')
        output: One entry of `VideoJob.outputs`
        api_key: API key for the provider
        api_base: Base URL for the provider API
        client_args: Additional provider-specific arguments for client instantiation
        **kwargs: Additional provider-specific arguments

    Returns:
        The video file, usually MP4.

    """
    llm = AnyLLM.create(AnyLLM.resolve_provider_key(provider), api_key=api_key, api_base=api_base, **client_args or {})
    return llm.download_video(output, **kwargs)


async def adownload_video(
    provider: str | LLMProvider,
    output: VideoOutput,
    *,
    api_key: str | None = None,
    api_base: str | None = None,
    client_args: dict[str, Any] | None = None,
    **kwargs: Any,
) -> bytes:
    """Download a generated video asynchronously.

    Args:
        provider: Provider that generated the video (e.g., 'together')
        output: One entry of `VideoJob.outputs`
        api_key: API key for the provider
        api_base: Base URL for the provider API
        client_args: Additional provider-specific arguments for client instantiation
        **kwargs: Additional provider-specific arguments

    Returns:
        The video file, usually MP4.

    """
    llm = AnyLLM.create(AnyLLM.resolve_provider_key(provider), api_key=api_key, api_base=api_base, **client_args or {})
    return await llm.adownload_video(output, **kwargs)
