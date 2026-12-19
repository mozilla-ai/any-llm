from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, TypeVar, cast

from pydantic import BaseModel
from typing_extensions import override

from any_llm.any_llm import AnyLLM
from any_llm.exceptions import UnsupportedParameterError
from any_llm.utils.streaming import raise_on_incomplete_stream
from any_llm.utils.structured_output import get_json_schema, is_structured_output_type
from any_llm.utils.token_limit import resolve_output_token_limit

MISSING_PACKAGES_ERROR = None
try:
    from mistralai.client import Mistral
    from mistralai.client.errors import MistralError
    from mistralai.client.models.responseformat import ResponseFormat
    from mistralai.extra import response_format_from_pydantic_model

    from .utils import (
        _convert_batch_job_to_openai,
        _convert_batch_jobs_list,
        _convert_models_list,
        _create_mistral_completion_from_response,
        _create_openai_chunk_from_mistral_chunk,
        _create_openai_embedding_response_from_mistral,
        _create_openai_moderation_response_from_mistral,
        _parse_completion_window_to_hours,
        _patch_messages,
        _validate_batch_file_models,
    )
except ImportError as e:
    MISSING_PACKAGES_ERROR = e

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Sequence

    from mistralai.client import Mistral  # noqa: TC004
    from mistralai.client.models import APIEndpoint
    from mistralai.client.models.embeddingresponse import EmbeddingResponse

    from any_llm.types.audio import AudioSpeechParams
    from any_llm.types.batch import Batch, BatchResult
    from any_llm.types.completion import ChatCompletion, ChatCompletionChunk, CompletionParams, CreateEmbeddingResponse
    from any_llm.types.model import Model
    from any_llm.types.moderation import ModerationResponse


# Mistral's API accepts a reasoning_effort of only "high" or "none", regardless of the wider
# set its SDK types allow (https://docs.mistral.ai/studio-api/conversations/reasoning). Any
# other value is rejected with "reasoning_effort <value> is not supported for this model,
# supported values: [high, none]". any_llm's ReasoningEffort vocabulary is more granular, so
# every explicit level other than "auto"/"none" collapses onto "high" rather than surfacing a
# 400 for an effort any_llm advertises.
_MISTRAL_REASONING_EFFORT = "high"

# Mistral's speech endpoint encodes pcm, wav, mp3, flac and opus
# (https://docs.mistral.ai/api/endpoint/audio/speech); aac is the one any-llm format it lacks.
_SPEECH_RESPONSE_FORMATS = frozenset({"pcm", "wav", "mp3", "flac", "opus"})


_T = TypeVar("_T")


async def _start_chat(request: Callable[..., Awaitable[_T]], **kwargs: Any) -> _T:
    """Retry only a rejected request, before any stream events can be delivered."""
    try:
        return await request(**kwargs)
    except MistralError as exc:
        if exc.status_code != 400 or kwargs.get("temperature") in (None, 1.0):
            raise
        try:
            body = json.loads(exc.body)
        except ValueError:
            body = None
        message = body.get("message") if isinstance(body, dict) else None
        if not isinstance(message, str) or not message.startswith(
            "temperature is controlled by reasoning_effort for this model"
        ):
            raise
    del kwargs["temperature"]
    return await request(**kwargs)


class MistralProvider(AnyLLM):
    """Mistral Provider using the new response conversion utilities."""

    PROVIDER_NAME = "mistral"
    ENV_API_KEY_NAME = "MISTRAL_API_KEY"
    ENV_API_BASE_NAME = "MISTRAL_API_BASE"
    PROVIDER_DOCUMENTATION_URL = "https://docs.mistral.ai/"

    SUPPORTS_COMPLETION_STREAMING = True
    SUPPORTS_COMPLETION = True
    SUPPORTS_COMPLETION_N = True
    PROMPT_CACHE_KEY_SUPPORT = "supported"
    SUPPORTS_RESPONSES = False
    SUPPORTS_COMPLETION_REASONING = True
    SUPPORTS_COMPLETION_IMAGE = False
    SUPPORTS_COMPLETION_PDF = False
    SUPPORTS_EMBEDDING = True
    SUPPORTS_MODERATION = True
    SUPPORTS_LIST_MODELS = True
    SUPPORTS_BATCH = True
    SUPPORTS_RERANK = False
    SUPPORTS_AUDIO_SPEECH = True

    # _patch_messages folds a replayed reasoning trace back into a thinking chunk.
    _REPLAYS_MESSAGE_REASONING: ClassVar[bool] = True

    # The Mistral SDK names its per-request timeout `timeout_ms`, so the seconds-based value is
    # translated in _convert_completion_params.
    TIMEOUT_SUPPORT = "mapped"

    MISSING_PACKAGES_ERROR = MISSING_PACKAGES_ERROR

    client: Mistral

    @staticmethod
    @override
    def _convert_completion_params(params: CompletionParams, **kwargs: Any) -> dict[str, Any]:
        """Convert CompletionParams to kwargs for Mistral API."""
        converted_params = params.model_dump(
            exclude_none=True,
            exclude={"model_id", "messages", "response_format", "stream", "stream_options", "user"},
        )
        converted_params["messages"] = _patch_messages(params.messages)

        # Mistral names the sampling seed random_seed; its SDK rejects a seed keyword.
        seed = converted_params.pop("seed", None)
        if seed is not None:
            converted_params["random_seed"] = seed

        # Mistral names the output limit max_tokens and does not accept max_completion_tokens.
        converted_params.pop("max_completion_tokens", None)
        max_tokens = resolve_output_token_limit(params)
        if max_tokens is not None:
            converted_params["max_tokens"] = max_tokens

        if params.response_format is not None:
            if isinstance(params.response_format, type) and issubclass(params.response_format, BaseModel):
                converted_params["response_format"] = response_format_from_pydantic_model(params.response_format)
            elif is_structured_output_type(params.response_format):
                converted_params["response_format"] = ResponseFormat.model_validate(
                    {
                        "type": "json_schema",
                        "json_schema": {
                            "name": params.response_format.__name__,
                            "schema": get_json_schema(params.response_format),
                        },
                    }
                )
            elif isinstance(params.response_format, dict):
                converted_params["response_format"] = ResponseFormat.model_validate(params.response_format)

        # An explicit reasoning_effort is all Mistral needs to emit a `thinking` block; every
        # model defaults to not reasoning, so "auto" (leave the choice to Mistral) and "none"
        # both mean send nothing. Note that prompt_mode="reasoning" must not be sent alongside
        # it: Mistral documents that param only for the deprecated native-reasoning magistral
        # models and now rejects it on every model, magistral included, with "Reasoning prompt
        # mode is not enabled for this model".
        reasoning_effort = converted_params.pop("reasoning_effort", None)
        if reasoning_effort is not None and reasoning_effort not in ("auto", "none"):
            converted_params["reasoning_effort"] = _MISTRAL_REASONING_EFFORT

        converted_params.update(kwargs)

        # Mistral's SDK names its per-request timeout `timeout_ms`, so the seconds-based any-llm
        # parameter has to be translated; forwarding it as `timeout` is an unexpected keyword.
        if (timeout := converted_params.pop("timeout", None)) is not None:
            converted_params["timeout_ms"] = int(timeout * 1000)

        return converted_params

    @staticmethod
    @override
    def _convert_completion_response(response: Any) -> ChatCompletion:
        """Convert Mistral response to OpenAI format."""
        # We need the model parameter for conversion
        model = getattr(response, "model", "mistral-model")
        return _create_mistral_completion_from_response(response_data=response, model=model)

    @staticmethod
    @override
    def _convert_completion_chunk_response(response: Any, **kwargs: Any) -> ChatCompletionChunk:
        """Convert Mistral chunk response to OpenAI format."""
        return _create_openai_chunk_from_mistral_chunk(response)

    @staticmethod
    @override
    def _convert_embedding_params(params: Any, **kwargs: Any) -> dict[str, Any]:
        """Convert embedding parameters for Mistral."""
        converted_params = {"inputs": params}
        converted_params.update(kwargs)
        return converted_params

    @staticmethod
    @override
    def _convert_embedding_response(response: Any) -> CreateEmbeddingResponse:
        """Convert Mistral embedding response to OpenAI format."""
        return _create_openai_embedding_response_from_mistral(response)

    @staticmethod
    @override
    def _convert_list_models_response(response: Any) -> Sequence[Model]:
        """Convert Mistral list models response to OpenAI format."""
        return _convert_models_list(response)

    @override
    def _init_client(self, api_key: str | None = None, api_base: str | None = None, **kwargs: Any) -> None:
        self.client = Mistral(
            api_key=api_key,
            server_url=api_base,
            **kwargs,
        )

    async def _stream_completion_async(
        self, model: str, messages: list[dict[str, Any]], **kwargs: Any
    ) -> AsyncIterator[ChatCompletionChunk]:
        mistral_stream = await _start_chat(self.client.chat.stream_async, model=model, messages=messages, **kwargs)

        chunks = (self._convert_completion_chunk_response(event) async for event in mistral_stream)
        async for chunk in raise_on_incomplete_stream(chunks, self.PROVIDER_NAME):
            yield chunk

    @override
    async def _acompletion(
        self, params: CompletionParams, **kwargs: Any
    ) -> ChatCompletion | AsyncIterator[ChatCompletionChunk]:
        completion_kwargs = self._convert_completion_params(params, **kwargs)

        if params.stream:
            return self._stream_completion_async(
                params.model_id,
                **completion_kwargs,
            )

        response = await _start_chat(
            self.client.chat.complete_async,
            model=params.model_id,
            **completion_kwargs,
        )

        return self._convert_completion_response(response)

    @override
    async def _aembedding(
        self,
        model: str,
        inputs: str | list[str],
        **kwargs: Any,
    ) -> CreateEmbeddingResponse:
        embedding_kwargs = self._convert_embedding_params(inputs, **kwargs)
        result: EmbeddingResponse = await self.client.embeddings.create_async(
            model=model,
            **embedding_kwargs,
        )
        return self._convert_embedding_response(result)

    @override
    async def _amoderation(
        self,
        model: str,
        input: str | list[str] | list[dict[str, Any]],
        **kwargs: Any,
    ) -> ModerationResponse:
        if isinstance(input, list) and input and isinstance(input[0], dict):
            msg = f"Provider {self.PROVIDER_NAME} does not support multimodal moderation input"
            raise NotImplementedError(msg)

        include_raw = kwargs.pop("include_raw", False)
        model_name = model or "mistral-moderation-latest"
        inputs = [input] if isinstance(input, str) else list(input)

        raw = await self.client.classifiers.moderate_async(
            model=model_name,
            inputs=cast("Any", inputs),
            **kwargs,
        )
        return _create_openai_moderation_response_from_mistral(raw, include_raw=include_raw)

    @override
    async def _alist_models(self, **kwargs: Any) -> Sequence[Model]:
        models_list = await self.client.models.list_async(**kwargs)
        return self._convert_list_models_response(models_list)

    @override
    async def _aspeech(self, params: AudioSpeechParams, **kwargs: Any) -> bytes:
        """Generate speech with Mistral's Voxtral TTS (``/v1/audio/speech``).

        The endpoint takes ``model`` (``voxtral-mini-tts-2603``), ``input``, a ``voice_id`` that
        names a preset such as ``en_paul_neutral`` or a saved custom voice, and
        ``response_format``; any-llm's ``voice`` is sent as ``voice_id``. Mistral-only fields
        such as ``ref_audio`` pass through ``kwargs``. There is no ``instructions`` or ``speed``
        field, so both raise ``UnsupportedParameterError``, as does ``aac``, the one any-llm
        format Mistral does not encode, and ``stream=True``, which returns an event stream rather
        than one audio payload. Mistral's ``pcm`` is float32 little-endian samples rather
        than the 16-bit samples OpenAI serves, and is returned as the provider encodes it. The
        audio arrives base64-encoded in ``audio_data`` and is decoded here.
        """
        if params.instructions is not None:
            parameter_name = "instructions"
            raise UnsupportedParameterError(parameter_name, self.PROVIDER_NAME)
        if params.speed is not None:
            parameter_name = "speed"
            raise UnsupportedParameterError(parameter_name, self.PROVIDER_NAME)
        if params.response_format is not None and params.response_format not in _SPEECH_RESPONSE_FORMATS:
            parameter_name = "response_format"
            raise UnsupportedParameterError(
                parameter_name,
                self.PROVIDER_NAME,
                f"Mistral speech returns {', '.join(sorted(_SPEECH_RESPONSE_FORMATS))}, "
                f"not {params.response_format!r}.",
            )

        if kwargs.get("stream"):
            parameter_name = "stream"
            raise UnsupportedParameterError(parameter_name, self.PROVIDER_NAME)

        api_kwargs = params.to_api_kwargs()
        api_kwargs.update(kwargs)
        if (timeout := api_kwargs.pop("timeout", None)) is not None:
            api_kwargs["timeout_ms"] = int(timeout * 1000)
        response = await self.client.audio.speech.complete_async(
            model=params.model_id,
            input=params.input,
            voice_id=params.voice,
            **api_kwargs,
        )
        return base64.b64decode(response.audio_data)

    @override
    async def _acreate_batch(
        self,
        input_file_path: str,
        endpoint: str,
        completion_window: str = "24h",
        metadata: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> Batch:
        """Create a batch job using the Mistral Batch API."""
        file_path = Path(input_file_path)
        file_content = await asyncio.to_thread(file_path.read_bytes)

        uploaded_file = await self.client.files.upload_async(
            file={"file_name": file_path.name, "content": file_content},
            purpose="batch",
        )

        timeout_hours = _parse_completion_window_to_hours(completion_window)

        model = kwargs.pop("model", None)
        file_text = file_content.decode("utf-8")

        # Mistral requires model at job level and all requests must use the same model.
        # Validate consistency and extract model from JSONL if not provided.
        validated_model = _validate_batch_file_models(file_text)

        if model is None:
            if validated_model is None:
                msg = (
                    "Model not found in JSONL body and not provided via 'model' kwarg. "
                    "Mistral batch API requires model at job level."
                )
                raise ValueError(msg)
            model = validated_model
        elif validated_model is not None and model != validated_model:
            msg = (
                f"Model mismatch: 'model' kwarg is '{model}' but batch file "
                f"contains requests for model '{validated_model}'"
            )
            raise ValueError(msg)

        valid_endpoint = cast("APIEndpoint", endpoint)
        batch_job = await self.client.batch.jobs.create_async(
            input_files=[uploaded_file.id],
            endpoint=valid_endpoint,
            model=model,
            metadata=metadata,
            timeout_hours=timeout_hours,
            **kwargs,
        )

        return _convert_batch_job_to_openai(batch_job)

    @override
    async def _aretrieve_batch(self, batch_id: str, **kwargs: Any) -> Batch:
        """Retrieve a batch job using the Mistral Batch API."""
        batch_job = await self.client.batch.jobs.get_async(job_id=batch_id, **kwargs)
        return _convert_batch_job_to_openai(batch_job)

    @override
    async def _acancel_batch(self, batch_id: str, **kwargs: Any) -> Batch:
        """Cancel a batch job using the Mistral Batch API."""
        batch_job = await self.client.batch.jobs.cancel_async(job_id=batch_id, **kwargs)
        return _convert_batch_job_to_openai(batch_job)

    @override
    async def _alist_batches(
        self,
        after: str | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> Sequence[Batch]:
        """List batch jobs using the Mistral Batch API.

        Note: Mistral uses page-based pagination, not cursor-based.
        Use `page` kwarg (0-indexed) instead of `after`, and `limit` for page size.

        Args:
            after: Not supported for Mistral. Raises ValueError if provided.
            limit: Page size (number of results per page). Defaults to 100.
            **kwargs: Additional arguments, including `page` (0-indexed page number).

        Returns:
            Sequence of Batch objects for the requested page.

        Raises:
            ValueError: If `after` parameter is provided.
        """
        if after is not None:
            msg = (
                "Mistral batch API uses page-based pagination, not cursor-based. "
                "The 'after' parameter is not supported. "
                "Use 'page' kwarg for pagination and 'limit' for page size. "
            )
            raise ValueError(msg)

        page = kwargs.pop("page", 0)
        page_size = limit if limit is not None else 100

        batch_jobs = await self.client.batch.jobs.list_async(
            page=page,
            page_size=page_size,
            **kwargs,
        )

        return _convert_batch_jobs_list(batch_jobs)

    @override
    async def _aretrieve_batch_results(self, batch_id: str, **kwargs: Any) -> BatchResult:
        """Retrieve the results of a completed batch job using the Mistral Batch API."""
        from any_llm.exceptions import BatchNotCompleteError
        from any_llm.types.batch import BatchResult, BatchResultError, BatchResultItem
        from any_llm.types.completion import ChatCompletion

        batch_job = await self.client.batch.jobs.get_async(job_id=batch_id)
        converted = _convert_batch_job_to_openai(batch_job)
        if converted.status != "completed":
            raise BatchNotCompleteError(
                batch_id=batch_id,
                status=converted.status or "unknown",
                provider_name=self.PROVIDER_NAME,
            )

        if not batch_job.output_file:
            return BatchResult(results=[])

        response = await self.client.files.download_async(file_id=batch_job.output_file)
        results: list[BatchResultItem] = []
        for line in response.text.strip().split("\n"):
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
