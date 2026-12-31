import asyncio
import json
from collections.abc import AsyncIterable, AsyncIterator, Callable, Sequence
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

from openai import AsyncOpenAI
from openai._streaming import AsyncStream
from openai._types import Omit
from openai.types.chat.chat_completion import ChatCompletion as OpenAIChatCompletion
from openai.types.chat.chat_completion_chunk import ChatCompletionChunk as OpenAIChatCompletionChunk
from openai.types.chat.parsed_chat_completion import ParsedChatCompletion as OpenAIParsedChatCompletion
from openresponses_types import ResponseResource
from pydantic import BaseModel, ValidationError
from typing_extensions import override

from any_llm.any_llm import AnyLLM
from any_llm.exceptions import BatchNotCompleteError, ProviderError, UnsupportedParameterError
from any_llm.logging import logger
from any_llm.providers.openai.utils import (
    _convert_chat_completion,
    _convert_moderation_response_from_openai,
    _convert_parsed_chat_completion,
    _normalize_openai_dict_response,
)
from any_llm.types.audio import AudioSpeechParams, AudioTranscriptionParams, Transcription
from any_llm.types.batch import Batch, BatchResult, BatchResultError, BatchResultItem
from any_llm.types.completion import (
    ChatCompletion,
    ChatCompletionChunk,
    CompletionParams,
    CreateEmbeddingResponse,
    ReasoningEffort,
)
from any_llm.types.decide import DecideResponse, JSONContent, Question
from any_llm.types.image import ImageEditParams, ImageGenerationParams, ImagesResponse
from any_llm.types.messages import (
    MessageResponse,
    MessagesParams,
    MessageStreamEvent,
    ParsedBetaMessage,
    ParsedMessage,
)
from any_llm.types.model import Model
from any_llm.types.moderation import ModerationResponse
from any_llm.types.responses import ParsedResponse, Response, ResponsesParams, ResponseStreamEvent
from any_llm.utils.aio import aclose_quietly
from any_llm.utils.decide import question_to_dict
from any_llm.utils.exception_handler import raise_for_error_chunk
from any_llm.utils.reasoning import strip_extra_content
from any_llm.utils.structured_output import (
    build_responses_text_format,
    get_json_schema,
    get_schema_name,
    get_strict_json_schema,
    is_structured_output_type,
)

from .messages_responses import (
    convert_responses_stream,
    messages_needs_responses,
    messages_params_to_responses_params,
    response_to_message_response,
)

if TYPE_CHECKING:
    from openai._types import RequestOptions


def _validate_listed_model(model: Any) -> Model:
    """Validate one ``/models`` entry, filling the OpenAI fields a gateway left out.

    The OpenAI SDK builds its objects without validating, so an entry missing
    ``owned_by``, ``created`` or ``object`` (TokenHub omits ``owned_by``) only
    fails here, where it would otherwise refuse the whole listing.
    """
    if isinstance(model, Model):
        return model
    data: dict[str, Any] = model.model_dump() if isinstance(model, BaseModel) else dict(model)
    if data.get("object") is None:
        data["object"] = "model"
    if data.get("owned_by") is None:
        data["owned_by"] = "unknown"
    if data.get("created") is None:
        data["created"] = 0
    return Model.model_validate(data)


class OpenAIChunkStream(AsyncIterator[ChatCompletionChunk]):
    """Convert an OpenAI SDK chunk stream and close it on every exit.

    A generator over ``response`` cannot release the HTTP response when it is closed before its
    first read, since ``aclose()`` never enters its body. This iterator holds the SDK stream
    directly, so ``aclose()`` reaches it whether or not anything was read.
    """

    def __init__(
        self,
        response: AsyncStream[OpenAIChatCompletionChunk],
        convert: Callable[[OpenAIChatCompletionChunk], ChatCompletionChunk],
    ) -> None:
        self._response = response
        self._iterator = aiter(response)
        self._convert = convert
        self._closed = False
        self._open_choices: set[int] = set()
        self._finished_choices: set[int] = set()

    @override
    def __aiter__(self) -> "OpenAIChunkStream":
        return self

    @override
    async def __anext__(self) -> ChatCompletionChunk:
        if self._closed:
            raise StopAsyncIteration
        try:
            raw_chunk = await anext(self._iterator)
            raise_for_error_chunk(raw_chunk)
            chunk = self._convert(raw_chunk)
        except StopAsyncIteration:
            await self.aclose()
            if self._open_choices:
                msg = (
                    "The stream ended before the provider sent a finish_reason for choice(s) "
                    f"{sorted(self._open_choices)}; the response is incomplete."
                )
                raise ProviderError(msg) from None
            raise
        except BaseException:
            await self.aclose()
            raise
        for choice in chunk.choices:
            # A finished choice stays finished: LiteLLM repeats it, finish_reason null, on its usage chunk.
            if choice.finish_reason is not None:
                self._open_choices.discard(choice.index)
                self._finished_choices.add(choice.index)
            elif choice.index not in self._finished_choices:
                self._open_choices.add(choice.index)
        return chunk

    async def aclose(self) -> None:
        if not self._closed:
            self._closed = True
            await aclose_quietly(self._response)


class BaseOpenAIProvider(AnyLLM):
    """
    Base provider for OpenAI-compatible services.

    This class provides a common foundation for providers that use OpenAI-compatible APIs.
    Subclasses only need to override configuration defaults and client initialization
    if needed.
    """

    SUPPORTS_COMPLETION_STREAMING = True
    SUPPORTS_COMPLETION = True
    SUPPORTS_COMPLETION_N = True
    SUPPORTS_RESPONSES = False
    SUPPORTS_COMPLETION_REASONING = False
    SUPPORTS_COMPLETION_IMAGE = True
    SUPPORTS_COMPLETION_PDF = True
    SUPPORTS_EMBEDDING = True
    SUPPORTS_MODERATION = True
    SUPPORTS_LIST_MODELS = True
    SUPPORTS_BATCH = False
    SUPPORTS_IMAGE_GENERATION = False
    SUPPORTS_RERANK = False

    DECIDE_PATH: ClassVar[str | None] = None
    """Path of the System One decisions endpoint, relative to the API base, for a provider that
    sets ``SUPPORTS_DECIDE``. It is resolved like a link, so ``../`` leaves the API version."""

    # The OpenAI SDK accepts a per-request `timeout` on its client calls, so it forwards unchanged.
    TIMEOUT_SUPPORT = "native"

    # OpenAI's Chat Completions rejects function tools with a reasoning effort on newer
    # reasoning models, so those Messages requests go to Responses instead. Off by default:
    # other OpenAI-compatible backends accept the combination on Chat Completions, and their
    # Responses endpoints differ in which tool and reasoning fields they support.
    _MESSAGES_TOOLS_THINKING_VIA_RESPONSES = False
    MAX_RETRIES_SUPPORT: Literal["unsupported", "native", "mapped"] = "native"

    _DEFAULT_REASONING_EFFORT: ReasoningEffort | None = None
    _NORMALIZES_RESPONSES: ClassVar[bool] = True
    """Whether a Responses reply is converted to an OpenResponses ``ResponseResource``."""

    client: AsyncOpenAI

    @staticmethod
    @override
    def _convert_completion_params(params: CompletionParams, **kwargs: Any) -> dict[str, Any]:
        """Convert CompletionParams to kwargs for OpenAI API.

        Remaps ``max_tokens`` to ``max_completion_tokens`` to follow the
        current OpenAI spec.  Providers whose API does not accept
        ``max_completion_tokens`` should override this method to remap back.

        Structured-output types are converted to JSON schema dicts when streaming, or
        when using plain dataclasses, since the OpenAI SDK's ``.parse()`` helper only
        supports non-streaming calls and Pydantic BaseModel types. So are models whose class
        name is not a valid schema name, such as the generic ``Page[int]``, because ``.parse()``
        would send that name as is.
        """
        converted_params = params.model_dump(exclude_none=True, exclude={"model_id", "messages"})
        if is_structured_output_type(params.response_format):
            name = get_schema_name(params.response_format.__name__)
            if params.stream or not issubclass(params.response_format, BaseModel):
                converted_params["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": name, "schema": get_json_schema(params.response_format)},
                }
            elif name != params.response_format.__name__:
                converted_params["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": name,
                        "strict": True,
                        "schema": get_strict_json_schema(params.response_format),
                    },
                }
        converted_params.update(kwargs)

        if "max_tokens" in converted_params:
            max_tokens = converted_params.pop("max_tokens")
            if "max_completion_tokens" in converted_params:
                logger.warning(
                    "Ignoring max_tokens (%s) in favor of max_completion_tokens (%s).",
                    max_tokens,
                    converted_params["max_completion_tokens"],
                )
            else:
                converted_params["max_completion_tokens"] = max_tokens

        return converted_params

    @staticmethod
    @override
    def _convert_completion_response(response: Any) -> ChatCompletion:
        """Convert OpenAI response to OpenAI format (passthrough)."""
        if isinstance(response, OpenAIChatCompletion):
            return _convert_chat_completion(response)
            # If it's already our ChatCompletion type, return it
        if isinstance(response, ChatCompletion):
            return response
        # Otherwise, validate it as our type
        return ChatCompletion.model_validate(response)

    @staticmethod
    @override
    def _convert_completion_chunk_response(response: Any, **kwargs: Any) -> ChatCompletionChunk:
        """Convert OpenAI chunk response to OpenAI format (passthrough)."""
        if isinstance(response, OpenAIChatCompletionChunk):
            if not isinstance(response.created, int):
                logger.warning(
                    "API returned an unexpected created type: %s. Setting to int.",
                    type(response.created),
                )
                response.created = int(response.created)
            normalized_chunk = _normalize_openai_dict_response(response.model_dump())
            # Some APIs (i.e. Perplexity) return `chat.completion` without the chunk
            # We can hardcode it as openai expects a literal
            normalized_chunk["object"] = "chat.completion.chunk"
            return ChatCompletionChunk.model_validate(normalized_chunk)
        # If it's already our ChatCompletionChunk type, return it
        if isinstance(response, ChatCompletionChunk):
            return response
        # Otherwise, validate it as our type
        return ChatCompletionChunk.model_validate(response)

    @staticmethod
    @override
    def _convert_embedding_params(params: Any, **kwargs: Any) -> dict[str, Any]:
        """Convert embedding parameters for OpenAI API."""
        converted_params = {"input": params}
        converted_params.update(kwargs)
        return converted_params

    @staticmethod
    @override
    def _convert_embedding_response(response: Any) -> CreateEmbeddingResponse:
        """Convert OpenAI embedding response to OpenAI format (passthrough)."""
        if isinstance(response, CreateEmbeddingResponse):
            return response
        return CreateEmbeddingResponse.model_validate(response)

    @staticmethod
    @override
    def _convert_list_models_response(response: Any) -> Sequence[Model]:
        """Convert OpenAI list models response to OpenAI format (passthrough)."""
        if hasattr(response, "data"):
            # Validate each model in the data
            return [_validate_listed_model(model) for model in response.data]
        # If it's already a sequence of our Model type, return it
        if isinstance(response, (list, tuple)) and all(isinstance(item, Model) for item in response):
            return response
        # Otherwise, validate each item
        return [_validate_listed_model(item) for item in response]

    @override
    def _init_client(self, api_key: str | None = None, api_base: str | None = None, **kwargs: Any) -> None:
        self.client = AsyncOpenAI(
            base_url=api_base or self.API_BASE,
            api_key=api_key,
            **kwargs,
        )

    def _convert_completion_response_async(
        self, response: OpenAIChatCompletion | AsyncStream[OpenAIChatCompletionChunk]
    ) -> ChatCompletion | AsyncIterator[ChatCompletionChunk]:
        """Convert an OpenAI completion response to an AnyLLM completion response.

        The SDK returns the body unparsed as text when a 200 response does not carry a JSON
        content type, so anything that is neither a completion nor a stream is reported as a
        provider fault instead of being iterated.
        """
        if isinstance(response, OpenAIChatCompletion):
            return self._convert_completion_response(response)
        if not isinstance(response, AsyncIterable):
            msg = (
                f"Provider returned a {type(response).__name__} where a chat completion or stream was expected; "
                "a 200 response without a JSON content type is handed back unparsed by the OpenAI SDK."
            )
            raise ProviderError(msg, provider_name=self.PROVIDER_NAME)

        return OpenAIChunkStream(response, self._convert_completion_chunk_response)

    @override
    async def _acompletion(
        self, params: CompletionParams, **kwargs: Any
    ) -> ChatCompletion | AsyncIterator[ChatCompletionChunk]:
        if params.reasoning_effort == "auto":
            params.reasoning_effort = self._DEFAULT_REASONING_EFFORT
        # An OpenAI-compatible base URL may be Gemini's, which needs its thought signatures back.
        params.messages = strip_extra_content(params.messages, keep_namespaces=("google",))

        completion_kwargs = self._convert_completion_params(params, **kwargs)

        response_format = completion_kwargs.get("response_format")
        use_parse = is_structured_output_type(response_format)

        if response_format and not params.stream:
            completion_kwargs.pop("stream", None)

        if use_parse:
            response = await self.client.chat.completions.parse(
                model=params.model_id,
                messages=cast("Any", params.messages),
                **completion_kwargs,
            )
            if isinstance(response, OpenAIParsedChatCompletion):
                return _convert_parsed_chat_completion(response)
        else:
            response = await self.client.chat.completions.create(
                model=params.model_id,
                messages=cast("Any", params.messages),
                **completion_kwargs,
            )
        return self._convert_completion_response_async(response)

    @override
    async def _aresponses(
        self, params: ResponsesParams, **kwargs: Any
    ) -> ResponseResource | Response | ParsedResponse[Any] | AsyncIterator[ResponseStreamEvent]:
        """Call OpenAI Responses API"""
        response_format = params.response_format
        create_kwargs = params.model_dump(exclude_none=True, exclude={"response_format"})

        if is_structured_output_type(response_format):
            # Pydantic models use the native parse() helper (mirrors chat.completions.parse);
            # dataclasses, and models whose class name parse() can't send as the schema name, request
            # schema-conformant JSON via text.format and are parsed by the base layer.
            create_kwargs.pop("text", None)
            has_valid_name = get_schema_name(response_format.__name__) == response_format.__name__
            if issubclass(response_format, BaseModel) and has_valid_name:
                # openai>=3.42 overloads parse() on parse_as, which the spread kwargs could carry, so mypy infers Any.
                parsed: ParsedResponse[Any] = await self.client.responses.parse(
                    text_format=response_format,
                    **create_kwargs,
                    **kwargs,
                )
                return parsed
            create_kwargs["text"] = build_responses_text_format(response_format)
        elif isinstance(response_format, dict):
            create_kwargs["text"] = {"format": response_format}

        response = await self.client.responses.create(**create_kwargs, **kwargs)

        if not isinstance(response, Response | AsyncStream):
            msg = f"Responses API returned an unexpected type: {type(response)}"
            raise ValueError(msg)
        # When a structured response_format was requested, return the raw Response so the base
        # layer can parse it into a ParsedResponse (do not collapse it to a ResponseResource).
        if is_structured_output_type(response_format):
            return response
        # Normalizing providers convert a Response to a ResponseResource, falling back to the Response if that fails.
        if isinstance(response, Response) and self._NORMALIZES_RESPONSES:
            try:
                return ResponseResource.model_validate(response.model_dump(warnings=False))
            except ValidationError as e:
                msg = f"Failed to convert Response to OpenResponse ResponseResource: {e}"
                # Right now we'll just log as info error.
                # but if OpenResponses becomes the standard, this will need to become a warning or error
                logger.info(msg)
                return response
        return response

    @override
    async def _amessages(
        self, params: MessagesParams, **kwargs: Any
    ) -> MessageResponse | ParsedMessage[Any] | ParsedBetaMessage[Any] | AsyncIterator[MessageStreamEvent]:
        """Serve Messages requests with tools and enabled thinking through Responses when opted in."""
        if not (self._MESSAGES_TOOLS_THINKING_VIA_RESPONSES and messages_needs_responses(params)):
            return await super()._amessages(params, **kwargs)

        if params.container is not None:
            msg = "container requires a provider with a native Anthropic Messages API"
            raise NotImplementedError(msg)
        if params.safeguards is not None or params.context_management is not None or params.betas:
            msg = "safeguards, context_management and betas require a provider with a native Anthropic Messages API"
            raise NotImplementedError(msg)
        if params.stop_sequences:
            # The Completions bridge maps these to ``stop``; Responses has no equivalent, and
            # dropping them would change the output without telling the caller.
            param = "stop_sequences"
            msg = (
                "Messages requests with tools and enabled thinking are served by the Responses API, "
                "which has no stop parameter."
            )
            raise UnsupportedParameterError(param, self.PROVIDER_NAME, msg)

        responses_params = messages_params_to_responses_params(params)
        result = await self._aresponses(responses_params, **kwargs)

        if isinstance(result, (Response, ResponseResource)):
            return response_to_message_response(result)

        return convert_responses_stream(result)

    @override
    async def _aembedding(
        self,
        model: str,
        inputs: str | list[str],
        **kwargs: Any,
    ) -> CreateEmbeddingResponse:
        # Classes that inherit from BaseOpenAIProvider may override SUPPORTS_EMBEDDING
        if not self.SUPPORTS_EMBEDDING:
            msg = "This provider does not support embeddings."
            raise NotImplementedError(msg)

        # `_convert_embedding_params` already folds `dimensions` (and any other
        # caller kwargs) into the dict, so spread it straight through — mirroring
        # `_acompletion`, which names only `model`/`messages` and spreads the
        # rest. Forwarding `dimensions` explicitly *as well* passed it twice and
        # raised "got multiple values for keyword argument 'dimensions'".
        embedding_kwargs = self._convert_embedding_params(inputs, **kwargs)
        return self._convert_embedding_response(
            await self.client.embeddings.create(
                model=model,
                **embedding_kwargs,
            )
        )

    @override
    async def _aimage_generation(self, params: ImageGenerationParams, **kwargs: Any) -> ImagesResponse:
        api_kwargs = params.to_api_kwargs()
        api_kwargs.update(kwargs)

        return await self.client.images.generate(  # type: ignore[no-any-return]
            model=params.model_id,
            **api_kwargs,
        )

    @override
    async def _aimage_edit(self, params: ImageEditParams, **kwargs: Any) -> ImagesResponse:
        api_kwargs = params.to_api_kwargs()
        api_kwargs.update(kwargs)

        return await self.client.images.edit(  # type: ignore[no-any-return]
            model=params.model_id,
            image=params.resolve_images(),
            **api_kwargs,
        )

    @override
    async def _atranscription(self, params: AudioTranscriptionParams, **kwargs: Any) -> Transcription:
        api_kwargs = params.to_api_kwargs()
        api_kwargs.update(kwargs)

        result = await self.client.audio.transcriptions.create(
            model=params.model_id,
            file=params.resolve_file().multipart,
            **api_kwargs,
        )
        # The SDK returns the raw body for the text, srt and vtt formats.
        if isinstance(result, str):
            return Transcription(text=result)
        return result  # type: ignore[no-any-return]

    @override
    async def _aspeech(self, params: AudioSpeechParams, **kwargs: Any) -> bytes:
        api_kwargs = params.to_api_kwargs()
        api_kwargs.update(kwargs)

        response = await self.client.audio.speech.create(
            model=params.model_id,
            input=params.input,
            voice=params.voice,
            **api_kwargs,
        )
        return response.content

    @override
    async def _amoderation(
        self,
        model: str,
        input: str | list[str] | list[dict[str, Any]],
        **kwargs: Any,
    ) -> ModerationResponse:
        if not self.SUPPORTS_MODERATION:
            msg = f"Provider {self.PROVIDER_NAME} does not support moderation"
            raise NotImplementedError(msg)

        include_raw = kwargs.pop("include_raw", False)
        model_name = model or "omni-moderation-latest"

        raw = await self.client.moderations.create(
            model=model_name,
            input=cast("Any", input),
            **kwargs,
        )
        return _convert_moderation_response_from_openai(raw, include_raw=include_raw)

    @override
    async def _adecide(
        self, model: str, state: JSONContent, questions: dict[str, Question], **kwargs: Any
    ) -> DecideResponse:
        if self.DECIDE_PATH is None:
            return await super()._adecide(model, state, questions, **kwargs)
        # The OpenAI SDK has no decisions resource, so post through its client to keep the
        # provider's auth, retries and error mapping. A per-request timeout and extra headers are
        # request options there, not body fields.
        options: RequestOptions = {}
        if (timeout := kwargs.pop("timeout", None)) is not None:
            options["timeout"] = timeout
        if (extra_headers := kwargs.pop("extra_headers", None)) is not None:
            options["headers"] = extra_headers
        extra_body = kwargs.pop("extra_body", None) or {}
        body = {
            "model": model,
            "state": state,
            "questions": {name: question_to_dict(question) for name, question in questions.items()},
            **kwargs,
            **extra_body,
        }
        response = await self.client.post(
            str(self.client.base_url.join(self.DECIDE_PATH)),
            body=body,
            cast_to=dict[str, Any],
            options=options,
        )
        try:
            return DecideResponse.model_validate(response)
        except ValidationError as error:
            # The validation error can quote the answers, so it stays on the cause.
            msg = f"{self.PROVIDER_NAME} returned a decisions response that is not valid"
            raise ProviderError(msg, provider_name=self.PROVIDER_NAME) from error

    @override
    async def _alist_models(self, **kwargs: Any) -> Sequence[Model]:
        if not self.SUPPORTS_LIST_MODELS:
            message = f"{self.PROVIDER_NAME} does not support listing models."
            raise NotImplementedError(message)
        response = await self.client.models.list(**kwargs)
        return self._convert_list_models_response(response)

    @override
    async def _acreate_batch(
        self,
        input_file_path: str,
        endpoint: str,
        completion_window: str = "24h",
        metadata: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> Batch:
        """Create a batch job using the OpenAI Batch API.

        This method automatically uploads the file before creating the batch.
        """
        if not self.SUPPORTS_BATCH:
            message = f"{self.PROVIDER_NAME} does not support batch completions."
            raise NotImplementedError(message)

        file_path = Path(input_file_path)
        file_content = await asyncio.to_thread(file_path.read_bytes)

        file_obj = BytesIO(file_content)
        file_obj.name = file_path.name

        uploaded_file = await self.client.files.create(file=file_obj, purpose="batch")

        valid_endpoint = cast(
            "Literal['/v1/chat/completions', '/v1/embeddings', '/v1/completions']",
            endpoint,
        )
        valid_completion_window = cast("Literal['24h']", completion_window)

        return await self.client.batches.create(
            input_file_id=uploaded_file.id,
            endpoint=valid_endpoint,
            completion_window=valid_completion_window,
            metadata=metadata or {},
            **kwargs,
        )

    @override
    async def _aretrieve_batch(self, batch_id: str, **kwargs: Any) -> Batch:
        """Retrieve a batch job using the OpenAI Batch API."""
        if not self.SUPPORTS_BATCH:
            message = f"{self.PROVIDER_NAME} does not support batch completions."
            raise NotImplementedError(message)

        return await self.client.batches.retrieve(batch_id, **kwargs)

    @override
    async def _acancel_batch(self, batch_id: str, **kwargs: Any) -> Batch:
        """Cancel a batch job using the OpenAI Batch API."""
        if not self.SUPPORTS_BATCH:
            message = f"{self.PROVIDER_NAME} does not support batch completions."
            raise NotImplementedError(message)

        return await self.client.batches.cancel(batch_id, **kwargs)

    @override
    async def _alist_batches(
        self,
        after: str | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> Sequence[Batch]:
        """List batch jobs using the OpenAI Batch API."""
        if not self.SUPPORTS_BATCH:
            message = f"{self.PROVIDER_NAME} does not support batch completions."
            raise NotImplementedError(message)

        after_param: str | Omit = after if after is not None else Omit()
        limit_param: int | Omit = limit if limit is not None else Omit()

        response = await self.client.batches.list(
            after=after_param,
            limit=limit_param,
            **kwargs,
        )
        return response.data

    @override
    async def _aretrieve_batch_results(self, batch_id: str, **kwargs: Any) -> BatchResult:
        """Retrieve the results of a completed batch job using the OpenAI Batch API."""
        if not self.SUPPORTS_BATCH:
            message = f"{self.PROVIDER_NAME} does not support batch completions."
            raise NotImplementedError(message)

        batch = await self.client.batches.retrieve(batch_id)
        if batch.status != "completed":
            raise BatchNotCompleteError(
                batch_id=batch_id,
                status=batch.status or "unknown",
                provider_name=self.PROVIDER_NAME,
            )

        if not batch.output_file_id:
            return BatchResult(results=[])

        content = await self.client.files.content(batch.output_file_id)
        results: list[BatchResultItem] = []
        for line in content.text.strip().split("\n"):
            if not line.strip():
                continue
            entry = json.loads(line)
            item = BatchResultItem(custom_id=entry["custom_id"])
            if entry.get("response") and entry["response"].get("status_code") == 200:
                item.result = ChatCompletion(**entry["response"]["body"])
            elif entry.get("error"):
                item.error = BatchResultError(
                    code=entry["error"].get("code", "unknown"),
                    message=entry["error"].get("message", "Unknown error"),
                )
            else:
                item.error = BatchResultError(code="unknown", message="Unexpected response format")
            results.append(item)
        return BatchResult(results=results)
