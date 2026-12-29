from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any, ClassVar, cast
from uuid import uuid4

from typing_extensions import override

from any_llm.any_llm import AnyLLM
from any_llm.exceptions import BatchNotCompleteError, InvalidRequestError, ProviderError, UnsupportedParameterError
from any_llm.types.completion import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionMessage,
    ChatCompletionMessageFunctionToolCall,
    ChatCompletionMessageToolCall,
    Choice,
    CompletionParams,
    CompletionUsage,
    CreateEmbeddingResponse,
    Function,
    Reasoning,
    ReasoningEffort,
)
from any_llm.utils.aio import aclose_quietly
from any_llm.utils.embedding import apply_encoding_format, pop_encoding_format
from any_llm.utils.structured_output import get_json_schema, is_structured_output_type
from any_llm.utils.token_limit import resolve_output_token_limit

MISSING_PACKAGES_ERROR = None
try:
    from google.genai import types

    from .context_cache import ContextCacheUse, prepare_context_cache, report_cache_write
    from .utils import (
        CodeExecutionState,
        _convert_google_batch_job_to_openai_batch,
        _convert_google_batch_output_to_result,
        _convert_messages,
        _convert_models_list,
        _convert_openai_request_to_inlined_request,
        _convert_response_to_response_dict,
        _convert_tool_choice,
        _convert_tool_spec,
        _count_tokens_config,
        _create_openai_chunk_from_google_chunk,
        _create_openai_embedding_response_from_google,
        _enable_server_side_tool_invocations,
        _extract_embedding_prompt_tokens,
        _has_additional_properties,
        _prompt_was_blocked,
    )
except ImportError as e:
    MISSING_PACKAGES_ERROR = e

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Sequence

    from google import genai

    from any_llm.types.batch import Batch, BatchResult
    from any_llm.types.completion import EmbeddingInputs
    from any_llm.types.model import Model

REASONING_EFFORT_TO_THINKING_BUDGETS = {
    "minimal": 1024,
    "low": 1024,
    "medium": 8192,
    "high": 24576,
    "xhigh": 32768,
    "max": 32768,
}
REASONING_EFFORT_TO_THINKING_LEVELS = {
    "minimal": types.ThinkingLevel.MINIMAL,
    "low": types.ThinkingLevel.LOW,
    "medium": types.ThinkingLevel.MEDIUM,
    "high": types.ThinkingLevel.HIGH,
    "xhigh": types.ThinkingLevel.HIGH,
    "max": types.ThinkingLevel.HIGH,
}
_SUPPORTED_BATCH_ENDPOINTS = frozenset({"/v1/chat/completions"})
_ALL_THINKING_LEVELS = frozenset(REASONING_EFFORT_TO_THINKING_LEVELS.values())
# Known model capabilities differ within the Gemini 3 and Gemini 4 families, so these exceptions refine rather
# than replace the permissive version routing used for custom, dated, and newly released model IDs.
# Source: https://ai.google.dev/gemini-api/docs/generate-content/thinking#thinking-levels
# Gemini 4 source: https://docs.cloud.google.com/vertex-ai/generative-ai/docs/thinking
_THINKING_LEVELS_BY_MODEL = {
    # Helium's ID carries no version number, so only this entry routes it to `thinking_level`.
    "gemini-helium": _ALL_THINKING_LEVELS | {types.ThinkingLevel.XHIGH},
    "gemini-4-neon": frozenset(
        {types.ThinkingLevel.LOW, types.ThinkingLevel.MEDIUM, types.ThinkingLevel.HIGH, types.ThinkingLevel.XHIGH}
    ),
    "gemini-4-hydrogen": frozenset(
        {types.ThinkingLevel.LOW, types.ThinkingLevel.MEDIUM, types.ThinkingLevel.HIGH, types.ThinkingLevel.XHIGH}
    ),
    "gemini-4-carbon": frozenset({types.ThinkingLevel.LOW, types.ThinkingLevel.MEDIUM, types.ThinkingLevel.HIGH}),
    "gemini-4-argon": frozenset({types.ThinkingLevel.LOW, types.ThinkingLevel.MEDIUM, types.ThinkingLevel.HIGH}),
    "gemini-3.8-flash": frozenset({types.ThinkingLevel.LOW, types.ThinkingLevel.MEDIUM, types.ThinkingLevel.HIGH}),
    "gemini-3.7-flash": frozenset({types.ThinkingLevel.LOW, types.ThinkingLevel.MEDIUM, types.ThinkingLevel.HIGH}),
    "gemini-3.6-flash": _ALL_THINKING_LEVELS,
    "gemini-3.5-flash": _ALL_THINKING_LEVELS,
    "gemini-3.5-flash-lite": _ALL_THINKING_LEVELS,
    "gemini-3.1-flash-lite": _ALL_THINKING_LEVELS,
    "gemini-3.1-pro-preview": frozenset(
        {types.ThinkingLevel.LOW, types.ThinkingLevel.MEDIUM, types.ThinkingLevel.HIGH}
    ),
    "gemini-3.1-flash-image": frozenset({types.ThinkingLevel.MINIMAL, types.ThinkingLevel.HIGH}),
    "gemini-3.1-flash-lite-image": frozenset({types.ThinkingLevel.MINIMAL, types.ThinkingLevel.HIGH}),
    "gemini-3-flash-preview": _ALL_THINKING_LEVELS,
}
_MAX_THINKING_BUDGET_BY_MODEL = {
    "gemini-2.5-pro": 32768,
    "gemini-2.5-flash": 24576,
    "gemini-2.5-flash-lite": 24576,
}
_GEMINI_VERSION_PATTERN = re.compile(r"(?:^|/)gemini-(\d+)(?:\.(\d+))?")


def _uses_thinking_level(model_id: str) -> bool:
    """Route Gemini 3 and newer to `thinking_level`, including unlisted model IDs."""
    match = _GEMINI_VERSION_PATTERN.search(model_id.lower())
    if match is None:
        return False
    return int(match.group(1)) >= 3


def _matches_known_model(model_name: str, known_model: str) -> bool:
    version_suffix = model_name.removeprefix(known_model)
    return model_name == known_model or (
        model_name.startswith(known_model) and re.fullmatch(r"(?:-\d+)+", version_suffix) is not None
    )


def _known_thinking_levels(model_name: str) -> frozenset[types.ThinkingLevel] | None:
    for known_model, supported_levels in _THINKING_LEVELS_BY_MODEL.items():
        if _matches_known_model(model_name, known_model):
            return supported_levels
    return None


def _known_max_thinking_budget(model_name: str) -> int | None:
    for known_model, max_budget in _MAX_THINKING_BUDGET_BY_MODEL.items():
        if _matches_known_model(model_name, known_model):
            return max_budget
    return None


def _convert_reasoning_effort(
    model_id: str,
    reasoning_effort: ReasoningEffort | None,
    provider_name: str,
) -> types.ThinkingConfig | None:
    if reasoning_effort is None or reasoning_effort == "auto":
        return None

    parameter_name = "reasoning_effort"
    model_name = model_id.rsplit("/", maxsplit=1)[-1].lower()
    supported_levels = _known_thinking_levels(model_name)
    additional_message = f"'{reasoning_effort}' is not available for model '{model_id}'."
    if reasoning_effort == "none":
        if (
            supported_levels is not None
            or _uses_thinking_level(model_id)
            or _matches_known_model(model_name, "gemini-2.5-pro")
        ):
            raise UnsupportedParameterError(parameter_name, provider_name, additional_message)
        return types.ThinkingConfig(thinking_budget=0)

    if supported_levels is not None or _uses_thinking_level(model_id):
        thinking_level = REASONING_EFFORT_TO_THINKING_LEVELS.get(reasoning_effort)
        # Google's OpenAI compatibility contract maps `minimal` to `low` for Gemini 3.1 Pro.
        # Source: https://ai.google.dev/gemini-api/docs/openai#thinking
        if _matches_known_model(model_name, "gemini-3.1-pro-preview") and reasoning_effort == "minimal":
            thinking_level = types.ThinkingLevel.LOW
        # `xhigh` and `max` alias `high` except on models that document a level above it.
        if (
            reasoning_effort in ("xhigh", "max")
            and supported_levels is not None
            and types.ThinkingLevel.XHIGH in supported_levels
        ):
            thinking_level = types.ThinkingLevel.XHIGH
        if thinking_level is None or (supported_levels is not None and thinking_level not in supported_levels):
            raise UnsupportedParameterError(parameter_name, provider_name, additional_message)
        return types.ThinkingConfig(include_thoughts=True, thinking_level=thinking_level)

    thinking_budget = REASONING_EFFORT_TO_THINKING_BUDGETS.get(reasoning_effort)
    if thinking_budget is None:
        raise UnsupportedParameterError(parameter_name, provider_name, additional_message)
    max_budget = _known_max_thinking_budget(model_name)
    if max_budget is not None:
        thinking_budget = min(thinking_budget, max_budget)
    return types.ThinkingConfig(include_thoughts=True, thinking_budget=thinking_budget)


def _convert_response_format(response_format: dict[str, Any] | type | None) -> dict[str, Any]:
    if is_structured_output_type(response_format):
        schema = get_json_schema(response_format)
        schema_key = "response_json_schema" if _has_additional_properties(schema) else "response_schema"
        return {"response_mime_type": "application/json", schema_key: schema}
    if not isinstance(response_format, dict):
        return {}

    response_type = response_format.get("type")
    if response_type == "json_schema":
        return {
            "response_mime_type": "application/json",
            "response_json_schema": response_format["json_schema"]["schema"],
        }
    if response_type == "json_object":
        return {"response_mime_type": "application/json"}
    if response_type in (None, "text"):
        return {}

    msg = f"Unsupported response_format type: {response_type}"
    raise ValueError(msg)


class GoogleProvider(AnyLLM):
    """Base Google Provider class with common functionality for Gemini and Vertex AI."""

    SUPPORTS_COMPLETION_STREAMING = True
    SUPPORTS_COMPLETION = True
    SUPPORTS_RESPONSES = False
    SUPPORTS_COMPLETION_REASONING = True
    SUPPORTS_COMPLETION_IMAGE = True
    SUPPORTS_COMPLETION_PDF = True
    SUPPORTS_EMBEDDING = True
    SUPPORTS_LIST_MODELS = True
    SUPPORTS_BATCH = True
    SUPPORTS_RERANK = False

    # The genai SDK carries timeout on http_options (in milliseconds), not as a request keyword,
    # so it is translated in _convert_completion_params via _merge_timeout_into_http_options.
    TIMEOUT_SUPPORT = "mapped"
    # genai retries only when http_options carries retry_options, so it is mapped in _apply_max_retries.
    MAX_RETRIES_SUPPORT = "mapped"

    BUILT_IN_TOOLS: ClassVar[list[Any] | None] = [types.Tool]
    _READS_CACHE_CONTROL_SIDE_CHANNEL: ClassVar[bool] = True

    MISSING_PACKAGES_ERROR = MISSING_PACKAGES_ERROR

    client: genai.Client

    @staticmethod
    def _merge_timeout_into_http_options(timeout: float, kwargs: dict[str, Any]) -> None:
        """Apply a timeout (seconds) to kwargs["http_options"] as milliseconds.

        Creates http_options if missing and only sets the timeout if one is not already
        configured.
        """
        timeout_ms = int(timeout * 1000)
        http_options = kwargs.get("http_options")

        if http_options is None:
            kwargs["http_options"] = types.HttpOptions(timeout=timeout_ms)
            return

        if isinstance(http_options, dict):
            http_options.setdefault("timeout", timeout_ms)
            return

        if isinstance(http_options, types.HttpOptions) and http_options.timeout is None:
            http_options.timeout = timeout_ms

    @override
    def _owned_clients(self) -> list[object]:
        # genai.Client.close() closes only the sync transport; requests go through the async one on .aio.
        return [self.client.aio, self.client]

    @override
    def _apply_max_retries(self, max_retries: int, client_kwargs: dict[str, Any]) -> None:
        """Set ``http_options.retry_options`` unless the caller already configured one.

        genai counts the first request as an attempt, so ``attempts`` is one more than
        ``max_retries``. The caller's http_options is copied rather than mutated, since it
        may be shared with other clients.
        """
        attempts = max_retries + 1
        http_options = client_kwargs.get("http_options")

        if http_options is None:
            client_kwargs["http_options"] = types.HttpOptions(retry_options=types.HttpRetryOptions(attempts=attempts))
        elif isinstance(http_options, dict):
            client_kwargs["http_options"] = {"retry_options": {"attempts": attempts}, **http_options}
        elif isinstance(http_options, types.HttpOptions) and http_options.retry_options is None:
            client_kwargs["http_options"] = http_options.model_copy(
                update={"retry_options": types.HttpRetryOptions(attempts=attempts)}
            )

    @staticmethod
    @override
    def _convert_completion_params(params: CompletionParams, **kwargs: Any) -> dict[str, Any]:
        """Convert CompletionParams to kwargs for Google API."""
        provider_name = kwargs.pop("provider_name")

        # Ensure timeout is correctly configured if present.
        if (timeout := kwargs.pop("timeout", None)) is not None:
            GoogleProvider._merge_timeout_into_http_options(timeout, kwargs)

        if params.parallel_tool_calls is not None:
            error_message = "parallel_tool_calls"
            raise UnsupportedParameterError(error_message, provider_name)

        kwargs.update(
            {
                option_name: option_value
                for option_name, option_value in (
                    ("frequency_penalty", params.frequency_penalty),
                    ("max_output_tokens", resolve_output_token_limit(params)),
                    ("presence_penalty", params.presence_penalty),
                    ("seed", params.seed),
                    ("service_tier", params.service_tier),
                    ("temperature", params.temperature),
                    ("top_p", params.top_p),
                )
                if option_value is not None
            }
        )

        thinking_config = _convert_reasoning_effort(params.model_id, params.reasoning_effort, provider_name)
        if thinking_config is not None:
            kwargs["thinking_config"] = thinking_config
        if params.tools is not None:
            kwargs["tools"] = _convert_tool_spec(params.tools, provider_name)
        if params.tool_choice is not None:
            kwargs["tool_config"] = _convert_tool_choice(params.tool_choice, provider_name)
        if tools := kwargs.get("tools"):
            if tool_config := _enable_server_side_tool_invocations(tools, kwargs.get("tool_config")):
                kwargs["tool_config"] = tool_config
        if params.stop is not None:
            if isinstance(params.stop, str):
                kwargs["stop_sequences"] = [params.stop]
            else:
                kwargs["stop_sequences"] = params.stop

        kwargs.update(_convert_response_format(params.response_format))

        formatted_messages, system_instruction = _convert_messages(
            params.messages, provider_name=provider_name, model=params.model_id
        )
        if system_instruction:
            kwargs["system_instruction"] = system_instruction

        result_kwargs: dict[str, Any] = {
            "config": types.GenerateContentConfig(**kwargs),
            "contents": formatted_messages,
            "model": params.model_id,
        }

        return result_kwargs

    @staticmethod
    @override
    def _convert_completion_response(response: Any) -> ChatCompletion:
        """Convert Google response data to OpenAI ChatCompletion format."""
        # Expect response to be a tuple of (response_dict, model_id)
        response_dict, model_id = response
        choices_out: list[Choice] = []
        for i, choice_item in enumerate(response_dict.get("choices", [])):
            message_dict: dict[str, Any] = choice_item.get("message", {})
            tool_calls: list[ChatCompletionMessageFunctionToolCall | ChatCompletionMessageToolCall] | None = None
            if message_dict.get("tool_calls"):
                tool_calls_list: list[ChatCompletionMessageFunctionToolCall | ChatCompletionMessageToolCall] = []
                for tc in message_dict["tool_calls"]:
                    tool_calls_list.append(
                        ChatCompletionMessageFunctionToolCall(
                            id=tc.get("id"),
                            type="function",
                            function=Function(
                                name=tc["function"]["name"],
                                arguments=tc["function"]["arguments"],
                            ),
                            extra_content=tc.get("extra_content"),
                        )
                    )
                tool_calls = tool_calls_list

            reasoning_content = message_dict.get("reasoning")
            message = ChatCompletionMessage(
                role="assistant",
                content=message_dict.get("content"),
                refusal=message_dict.get("refusal"),
                tool_calls=tool_calls,
                reasoning=Reasoning(content=reasoning_content) if reasoning_content else None,
                extra_content=message_dict.get("extra_content"),
                images=message_dict.get("images"),
                audio=message_dict.get("audio"),
                annotations=message_dict.get("annotations"),
            )
            from typing import Literal

            choices_out.append(
                Choice(
                    index=i,
                    finish_reason=cast(
                        "Literal['stop', 'length', 'tool_calls', 'content_filter', 'function_call']",
                        choice_item.get("finish_reason", "stop"),
                    ),
                    message=message,
                )
            )

        usage_dict = response_dict.get("usage", {})
        usage = CompletionUsage(
            prompt_tokens=usage_dict.get("prompt_tokens", 0),
            completion_tokens=usage_dict.get("completion_tokens", 0),
            total_tokens=usage_dict.get("total_tokens", 0),
            prompt_tokens_details=usage_dict.get("prompt_tokens_details"),
            completion_tokens_details=usage_dict.get("completion_tokens_details"),
            server_tool_use=usage_dict.get("server_tool_use"),
        )

        return ChatCompletion(
            id=response_dict.get("id", ""),
            model=model_id,
            created=response_dict.get("created", 0),
            object="chat.completion",
            choices=choices_out,
            usage=usage,
        )

    @staticmethod
    @override
    def _convert_completion_chunk_response(response: Any, **kwargs: Any) -> ChatCompletionChunk:
        """Convert Google chunk response to OpenAI format."""
        tool_call_counter = kwargs.get("tool_call_counter")
        code_execution_state = kwargs.get("code_execution_state")
        return _create_openai_chunk_from_google_chunk(
            response, tool_call_counter, code_execution_state, chunk_id=kwargs.get("chunk_id")
        )

    @staticmethod
    @override
    def _convert_embedding_params(params: Any, **kwargs: Any) -> dict[str, Any]:
        """Convert embedding parameters for Google API."""
        converted_params = {"contents": params}
        converted_params.update(kwargs)
        return converted_params

    @staticmethod
    @override
    def _convert_embedding_response(response: Any) -> CreateEmbeddingResponse:
        """Convert Google embedding response to OpenAI format."""
        # We need the model parameter for conversion
        model = response.get("model", "google-model")
        return _create_openai_embedding_response_from_google(model, response["result"], response.get("prompt_tokens"))

    @staticmethod
    @override
    def _convert_list_models_response(response: Any) -> Sequence[Model]:
        """Convert Google list models response to OpenAI format."""
        return _convert_models_list(response)

    @override
    async def _aembedding(
        self,
        model: str,
        inputs: EmbeddingInputs,
        **kwargs: Any,
    ) -> CreateEmbeddingResponse:
        encoding_format = pop_encoding_format(kwargs, self.PROVIDER_NAME)
        embedding_kwargs = self._convert_embedding_params(inputs, **kwargs)
        result = await self.client.aio.models.embed_content(
            model=model,
            **embedding_kwargs,
        )
        prompt_tokens = _extract_embedding_prompt_tokens(result)
        if prompt_tokens is None:
            # batchEmbedContents reports neither usage metadata nor per-embedding statistics, so
            # counting the contents that were just embedded is the only count left to report.
            counted = await self.client.aio.models.count_tokens(
                model=model,
                contents=embedding_kwargs["contents"],
                config=_count_tokens_config(embedding_kwargs.get("config")),
            )
            prompt_tokens = counted.total_tokens or 0

        response_data = {"model": model, "result": result, "prompt_tokens": prompt_tokens}
        return apply_encoding_format(self._convert_embedding_response(response_data), encoding_format)

    @override
    async def _acompletion(
        self,
        params: CompletionParams,
        **kwargs: Any,
    ) -> ChatCompletion | AsyncIterator[ChatCompletionChunk]:
        kwargs["provider_name"] = self.PROVIDER_NAME
        converted_kwargs = self._convert_completion_params(params, **kwargs)
        cache_use = await prepare_context_cache(self.client, self.PROVIDER_NAME, params.messages, converted_kwargs)

        if params.stream:
            response_stream = await self._open_stream_with_context_cache(
                self.client.aio.models.generate_content_stream, cache_use
            )

            async def _stream() -> AsyncIterator[ChatCompletionChunk]:
                tool_call_counter: list[int] = [0]
                code_execution_state = CodeExecutionState()
                # One id for the whole stream: OpenAI clients group chunks by it, so a
                # fresh id per chunk splits one reply into one message per chunk.
                stream_id = f"chatcmpl-{uuid4()}"
                finished = False
                try:
                    async for chunk in response_stream:
                        converted_chunk = self._convert_completion_chunk_response(
                            chunk,
                            tool_call_counter=tool_call_counter,
                            code_execution_state=code_execution_state,
                            chunk_id=stream_id,
                        )
                        # Check the native reason because some terminal reasons have no OpenAI equivalent.
                        finish_reason = chunk.candidates[0].finish_reason if chunk.candidates else None
                        has_finish_reason = finish_reason not in (None, types.FinishReason.FINISH_REASON_UNSPECIFIED)
                        finished = finished or has_finish_reason or _prompt_was_blocked(chunk)
                        report_cache_write(converted_chunk.usage, cache_use)
                        yield converted_chunk
                    if not finished:
                        msg = "The stream ended before the provider sent a finish reason; the response is incomplete."
                        raise ProviderError(msg, provider_name=self.PROVIDER_NAME)
                finally:
                    await aclose_quietly(response_stream)

            return _stream()

        response: types.GenerateContentResponse = await self._send_with_context_cache(
            self.client.aio.models.generate_content, cache_use
        )

        response_dict = _convert_response_to_response_dict(response, provider_name=self.PROVIDER_NAME)
        completion = self._convert_completion_response((response_dict, params.model_id))
        report_cache_write(completion.usage, cache_use)
        return completion

    @staticmethod
    async def _send_with_context_cache(send: Callable[..., Awaitable[Any]], cache_use: ContextCacheUse) -> Any:
        try:
            return await send(**cache_use.request_kwargs)
        except Exception as exc:
            if not cache_use.is_stale_cache_error(exc):
                raise
            cache_use.forget()
            return await send(**cache_use.uncached_kwargs)

    @staticmethod
    async def _open_stream_with_context_cache(
        send: Callable[..., Awaitable[AsyncIterator[types.GenerateContentResponse]]], cache_use: ContextCacheUse
    ) -> AsyncIterator[types.GenerateContentResponse]:
        """Open a stream, reading its first chunk under the stale-cache retry.

        The SDK may not send the request until the stream is first iterated, so a cache that has gone
        only surfaces there.
        """

        async def first_chunk(
            kwargs: dict[str, Any],
        ) -> tuple[AsyncIterator[types.GenerateContentResponse], list[types.GenerateContentResponse]]:
            stream = await send(**kwargs)
            try:
                return stream, [await anext(stream)]
            except StopAsyncIteration:
                return stream, []
            except BaseException:
                await aclose_quietly(stream)
                raise

        try:
            stream, head = await first_chunk(cache_use.request_kwargs)
        except Exception as exc:
            if not cache_use.is_stale_cache_error(exc):
                raise
            cache_use.forget()
            stream, head = await first_chunk(cache_use.uncached_kwargs)

        async def chunks() -> AsyncIterator[types.GenerateContentResponse]:
            try:
                for chunk in head:
                    yield chunk
                async for chunk in stream:
                    yield chunk
            finally:
                await aclose_quietly(stream)

        return chunks()

    @override
    async def _alist_models(self, **kwargs: Any) -> Sequence[Model]:
        models_list = await self.client.aio.models.list(**kwargs)
        # `async for` stops with a bare IndexError on an empty page that still has a nextPageToken.
        models: list[types.Model] = []
        while True:
            models.extend(models_list.page)
            try:
                await models_list.next_page()
            except IndexError:
                break
        return _convert_models_list(models)

    @override
    async def _acreate_batch(
        self,
        input_file_path: str,
        endpoint: str,
        completion_window: str = "24h",
        metadata: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> Batch:
        """Create a batch job using the Google GenAI Batch API.

        Reads a local JSONL file, converts each request from OpenAI format to
        Google ``InlinedRequest`` objects, and submits them as a batch.

        Optional keyword arguments:
            dest: GCS or BigQuery URI for output (e.g. ``gs://bucket/output``).
            display_name: Human-readable name for the batch job.
            model: Model to use for all requests (overrides per-request model).
        """
        import asyncio

        if endpoint not in _SUPPORTED_BATCH_ENDPOINTS:
            msg = f"Google batch API only supports endpoints: {sorted(_SUPPORTED_BATCH_ENDPOINTS)}, got: '{endpoint}'"
            raise InvalidRequestError(msg, provider_name=self.PROVIDER_NAME)

        dest: str | None = kwargs.pop("dest", None)
        display_name: str | None = kwargs.pop("display_name", None)
        model_override: str | None = kwargs.pop("model", None)

        file_content = await asyncio.to_thread(self._read_file, input_file_path)

        inlined_requests: list[types.InlinedRequest] = []
        first_model = model_override or ""
        for line in file_content.strip().split("\n"):
            if not line.strip():
                continue
            entry = json.loads(line)
            req = _convert_openai_request_to_inlined_request(
                entry, provider_name=self.PROVIDER_NAME, model=model_override
            )
            inlined_requests.append(req)
            if not first_model and req.model:
                first_model = req.model

        if not first_model:
            msg = "No model specified: provide a 'model' kwarg or include 'model' in the JSONL request bodies."
            raise ValueError(msg)

        config_kwargs: dict[str, Any] = {}
        if display_name:
            config_kwargs["display_name"] = display_name
        if dest:
            config_kwargs["dest"] = dest

        config = types.CreateBatchJobConfig(**config_kwargs) if config_kwargs else None

        result = await self.client.aio.batches.create(
            model=first_model,
            src=inlined_requests,
            config=config,
        )
        return _convert_google_batch_job_to_openai_batch(result)

    @staticmethod
    def _read_file(path: str) -> str:
        """Read file content synchronously (called via ``asyncio.to_thread``)."""
        from pathlib import Path

        return Path(path).read_text()

    @override
    async def _aretrieve_batch(self, batch_id: str, **kwargs: Any) -> Batch:
        """Retrieve a batch job from the Google GenAI Batch API."""
        result = await self.client.aio.batches.get(name=batch_id)
        return _convert_google_batch_job_to_openai_batch(result)

    @override
    async def _acancel_batch(self, batch_id: str, **kwargs: Any) -> Batch:
        """Cancel a batch job using the Google GenAI Batch API."""
        await self.client.aio.batches.cancel(name=batch_id)
        result = await self.client.aio.batches.get(name=batch_id)
        return _convert_google_batch_job_to_openai_batch(result)

    @override
    async def _alist_batches(
        self,
        after: str | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> Sequence[Batch]:
        """List batch jobs using the Google GenAI Batch API."""
        config_kwargs: dict[str, Any] = {}
        if limit is not None:
            if limit <= 0:
                return []
            config_kwargs["page_size"] = limit
        if after:
            config_kwargs["page_token"] = after

        config = types.ListBatchJobsConfig(**config_kwargs) if config_kwargs else None
        pager = await self.client.aio.batches.list(config=config)
        batches: list[Batch] = []
        async for job in pager:
            batches.append(_convert_google_batch_job_to_openai_batch(job))
            # page_size only caps results per page; the pager auto-follows every page,
            # so enforce limit as a total cap to stop once we have enough.
            if limit is not None and len(batches) >= limit:
                break
        return batches

    @override
    async def _aretrieve_batch_results(self, batch_id: str, **kwargs: Any) -> BatchResult:
        """Retrieve the results of a completed batch job.

        Reads the output JSONL from the GCS location specified in the batch
        job's ``output_info``.  Requires ``google-cloud-storage`` to be
        installed.
        """
        import asyncio

        job = await self.client.aio.batches.get(name=batch_id)

        state_str = job.state.value if job.state else "JOB_STATE_UNSPECIFIED"
        if state_str not in ("JOB_STATE_SUCCEEDED", "JOB_STATE_PARTIALLY_SUCCEEDED"):
            openai_batch = _convert_google_batch_job_to_openai_batch(job)
            raise BatchNotCompleteError(
                batch_id=batch_id,
                status=openai_batch.status or "unknown",
                provider_name=self.PROVIDER_NAME,
            )

        gcs_dir = job.output_info.gcs_output_directory if job.output_info else None
        if not gcs_dir:
            msg = (
                f"Batch '{batch_id}' has no GCS output directory. "
                "Ensure a destination was configured when creating the batch."
            )
            raise ValueError(msg)

        output_lines = await asyncio.to_thread(self._read_gcs_output, gcs_dir)
        return _convert_google_batch_output_to_result(output_lines)

    @staticmethod
    def _read_gcs_output(gcs_dir: str) -> list[str]:
        """Read all JSONL output files from a GCS directory.

        Requires the ``google-cloud-storage`` package.
        """
        try:
            from google.cloud import storage
        except ImportError:
            msg = (
                "google-cloud-storage is required to retrieve batch results from GCS. "
                "Install it with: pip install google-cloud-storage"
            )
            raise ImportError(msg)  # noqa: B904

        if not gcs_dir.startswith("gs://"):
            msg = f"Expected a GCS URI starting with 'gs://', got: {gcs_dir}"
            raise ValueError(msg)

        without_scheme = gcs_dir[len("gs://") :]
        slash_idx = without_scheme.find("/")
        if slash_idx == -1:
            bucket_name = without_scheme
            prefix = ""
        else:
            bucket_name = without_scheme[:slash_idx]
            prefix = without_scheme[slash_idx + 1 :]

        client = storage.Client()  # type: ignore[no-untyped-call]
        bucket = client.bucket(bucket_name)  # type: ignore[no-untyped-call]
        blobs = sorted(bucket.list_blobs(prefix=prefix), key=lambda b: b.name)

        all_lines: list[str] = []
        for blob in blobs:
            if blob.name.endswith(".jsonl") or blob.name.endswith(".json"):
                content = blob.download_as_text()
                all_lines.extend(content.strip().split("\n"))

        return all_lines
