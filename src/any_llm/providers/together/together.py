from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from typing_extensions import override

from any_llm.any_llm import AnyLLM
from any_llm.exceptions import BatchNotCompleteError, ProviderError, UnsupportedParameterError
from any_llm.logging import logger
from any_llm.types.batch import BatchResult, BatchResultError, BatchResultItem
from any_llm.utils.embedding import apply_encoding_format, pop_encoding_format
from any_llm.utils.structured_output import get_json_schema, is_structured_output_type
from any_llm.utils.token_limit import resolve_output_token_limit

MISSING_PACKAGES_ERROR = None
try:
    import together
    from together._base_client import make_request_options

    from .utils import (
        _convert_batch_job_to_openai,
        _convert_models_list,
        _convert_together_rerank_response,
        _convert_together_response_to_chat_completion,
        _convert_video_job,
        _create_openai_chunk_from_together_chunk,
        _create_openai_embedding_response_from_together,
    )
except ImportError as e:
    MISSING_PACKAGES_ERROR = e

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence

    from together.types.chat import ChatCompletion as TogetherChatCompletion
    from together.types.chat import ChatCompletionChunk as TogetherChatCompletionChunk

    from any_llm.types.audio import AudioSpeechParams
    from any_llm.types.batch import Batch
    from any_llm.types.completion import (
        ChatCompletion,
        ChatCompletionChunk,
        CompletionParams,
        CreateEmbeddingResponse,
    )
    from any_llm.types.model import Model
    from any_llm.types.rerank import RerankResponse
    from any_llm.types.video import VideoGenerationParams, VideoJob

DEFAULT_SCHEMA_NAME = "response_schema"
_SCHEMA_METADATA_KEYS = ("name", "description", "strict")
# Together's speech endpoint encodes mp3, wav and raw, and serves raw only on a streaming request
# (https://docs.together.ai/reference/audio-speech). So any-llm's pcm has no equivalent on the
# unary call made here, and opus, aac and flac have none at all.
_SPEECH_RESPONSE_FORMATS = frozenset({"mp3", "wav"})
_REQUEST_OPTION_KEYS = ("extra_headers", "extra_query", "extra_body", "timeout")


def _convert_response_format(response_format: dict[str, Any]) -> dict[str, Any]:
    """Convert a dict response_format to one of the two shapes Together documents.

    Together accepts `{"type": "json_object"}` or
    `{"type": "json_schema", "json_schema": {"name": ..., "schema": ...}}`, and rejects a
    `json_schema` payload that has no `name`. Any other dict is passed through untouched.

    See https://docs.together.ai/reference/chat-completions#body-response-format
    """
    if response_format.get("type") != "json_schema":
        return response_format

    json_schema: dict[str, Any] = dict(response_format.get("json_schema") or {})
    if "schema" not in json_schema:
        # Tolerate a bare schema supplied under "json_schema" or next to it at the top level,
        # keeping any name/description/strict the caller left beside it.
        metadata = {key: response_format[key] for key in _SCHEMA_METADATA_KEYS if key in response_format}
        metadata.update({key: json_schema.pop(key) for key in _SCHEMA_METADATA_KEYS if key in json_schema})
        json_schema = {**metadata, "schema": json_schema or response_format.get("schema") or {}}
    json_schema.setdefault("name", DEFAULT_SCHEMA_NAME)
    return {"type": "json_schema", "json_schema": json_schema}


def _match_resolution_spelling(options: dict[str, Any], sent: str) -> None:
    """Spell a caller's ``resolution`` as ``sent`` when both name the same tier.

    any-llm sends a tier as its short side, so ``4k`` goes out as ``2160p`` and ``0720p`` as
    ``720p``. A caller who repeats the shared resolution in another spelling is not changing it.
    """
    value = options.get("resolution")
    if not isinstance(value, str):
        return
    tier = value.lower()
    if tier == "4k":
        tier = "2160p"
    elif tier.endswith("p") and tier[:-1].isdecimal():
        tier = f"{int(tier[:-1])}p"
    if tier == sent.lower():
        options["resolution"] = sent


class TogetherProvider(AnyLLM):
    PROVIDER_NAME = "together"
    ENV_API_KEY_NAME = "TOGETHER_API_KEY"
    ENV_API_BASE_NAME = "TOGETHER_API_BASE"
    PROVIDER_DOCUMENTATION_URL = "https://together.ai/"

    SUPPORTS_COMPLETION_STREAMING = True
    SUPPORTS_COMPLETION = True
    SUPPORTS_COMPLETION_N = True
    PROMPT_CACHE_KEY_SUPPORT = "supported"
    SUPPORTS_RESPONSES = False
    SUPPORTS_COMPLETION_REASONING = True
    SUPPORTS_COMPLETION_IMAGE = True
    SUPPORTS_COMPLETION_PDF = False
    SUPPORTS_EMBEDDING = True
    SUPPORTS_LIST_MODELS = True
    SUPPORTS_BATCH = True
    SUPPORTS_RERANK = True
    SUPPORTS_VIDEO_GENERATION = True
    SUPPORTS_AUDIO_SPEECH = True

    # The Together SDK accepts a per-request `timeout` on its client calls, so it forwards unchanged.
    TIMEOUT_SUPPORT = "native"
    MAX_RETRIES_SUPPORT = "native"

    MISSING_PACKAGES_ERROR = MISSING_PACKAGES_ERROR

    client: together.AsyncTogether

    @staticmethod
    @override
    def _convert_completion_params(params: CompletionParams, **kwargs: Any) -> dict[str, Any]:
        """Convert CompletionParams to kwargs for Together API."""
        converted_params = params.model_dump(
            exclude_none=True,
            exclude={
                "model_id",
                "messages",
                "response_format",
                "stream_options",
                "prompt_cache_key",
                "max_tokens",
                "max_completion_tokens",
            },
        )
        # `chat.completions.create` only knows `max_tokens`, so the OpenAI name is mapped onto it.
        if (limit := resolve_output_token_limit(params)) is not None:
            converted_params["max_tokens"] = limit
        # `chat.completions.create` types stop as a sequence of strings that excludes a bare string.
        if isinstance(converted_params.get("stop"), str):
            converted_params["stop"] = [converted_params["stop"]]
        if converted_params.get("reasoning_effort") in ("auto", "none"):
            converted_params.pop("reasoning_effort")
        if params.response_format is not None:
            if is_structured_output_type(params.response_format):
                converted_params["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": params.response_format.__name__,
                        "schema": get_json_schema(params.response_format),
                    },
                }
            elif isinstance(params.response_format, dict):
                converted_params["response_format"] = _convert_response_format(params.response_format)

        converted_params.update(kwargs)
        # The Together SDK has no stream_options, prompt_cache_key or parallel_tool_calls argument,
        # though the API takes all three; it only reports usage on a stream when
        # stream_options.include_usage is set.
        extra_body: dict[str, Any] = {}
        if params.stream and params.stream_options is not None:
            extra_body["stream_options"] = params.stream_options
        if params.prompt_cache_key is not None:
            extra_body["prompt_cache_key"] = params.prompt_cache_key
        if converted_params.pop("parallel_tool_calls", None) is not None:
            extra_body["parallel_tool_calls"] = params.parallel_tool_calls
        if extra_body:
            converted_params["extra_body"] = {**(converted_params.get("extra_body") or {}), **extra_body}
        return converted_params

    @staticmethod
    @override
    def _convert_completion_response(response: Any) -> ChatCompletion:
        """Convert Together response to OpenAI format."""
        # We need the model parameter for conversion
        model = response.get("model", "together-model")
        return _convert_together_response_to_chat_completion(response, model)

    @staticmethod
    @override
    def _convert_completion_chunk_response(response: Any, **kwargs: Any) -> ChatCompletionChunk:
        """Convert Together chunk response to OpenAI format."""
        return _create_openai_chunk_from_together_chunk(response)

    @staticmethod
    @override
    def _convert_embedding_params(params: Any, **kwargs: Any) -> dict[str, Any]:
        """Convert embedding parameters for Together."""
        converted_params = {"input": params}
        converted_params.update(kwargs)
        return converted_params

    @staticmethod
    @override
    def _convert_embedding_response(response: Any) -> CreateEmbeddingResponse:
        """Convert Together embedding response to OpenAI format."""
        return _create_openai_embedding_response_from_together(response)

    @staticmethod
    @override
    def _convert_list_models_response(response: Any) -> Sequence[Model]:
        """Convert Together list models response to OpenAI format."""
        return _convert_models_list(response)

    @staticmethod
    @override
    def _convert_rerank_params(model: str, query: str, documents: list[str], **kwargs: Any) -> dict[str, Any]:
        """Convert rerank parameters for the Together API.

        Raises:
            UnsupportedParameterError: If `max_tokens_per_doc` or `rank_fields` is provided.
        """
        if kwargs.get("max_tokens_per_doc") is not None:
            msg = "max_tokens_per_doc"
            raise UnsupportedParameterError(
                msg,
                TogetherProvider.PROVIDER_NAME,
                "Together's rerank endpoint has no per-document truncation limit.",
            )
        if kwargs.get("rank_fields") is not None:
            msg = "rank_fields"
            raise UnsupportedParameterError(
                msg,
                TogetherProvider.PROVIDER_NAME,
                "Together only honors rank_fields when documents are JSON objects, "
                "and the rerank signature types documents as list[str].",
            )

        params: dict[str, Any] = {
            "query": query,
            "documents": documents,
        }
        if kwargs.get("top_n") is not None:
            params["top_n"] = kwargs["top_n"]
        for key in ("return_documents",):
            if key in kwargs:
                params[key] = kwargs[key]
        return params

    @staticmethod
    @override
    def _convert_rerank_response(response: Any) -> RerankResponse:
        """Convert a Together rerank response to a normalized RerankResponse."""
        return _convert_together_rerank_response(response)

    @override
    def _init_client(self, api_key: str | None = None, api_base: str | None = None, **kwargs: Any) -> None:
        if api_base is not None:
            # SDK 3.x puts the API version in each path (/v1/chat/completions, /v2/videos), so a
            # base URL ending in /v1, as SDK 2.x expected, would request /v1/v1/chat/completions.
            api_base = api_base.rstrip("/").removesuffix("/v1")
        self.client = together.AsyncTogether(
            api_key=api_key,
            base_url=api_base,
            **kwargs,
        )

    async def _stream_completion_async(
        self,
        model: str,
        messages: list[dict[str, Any]],
        **kwargs: Any,
    ) -> AsyncIterator[ChatCompletionChunk]:
        """Handle streaming completion with reasoning support."""
        from typing import cast

        response = cast(
            "AsyncIterator[TogetherChatCompletionChunk]",
            await self.client.chat.completions.create(
                model=model,
                messages=cast("Any", messages),
                **kwargs,
            ),
        )

        # A choice that started must get a finish_reason. One that has it stays finished, even if a
        # later usage chunk repeats it without one; a stream that sent no choices ends normally.
        started: set[int] = set()
        finished: set[int] = set()
        async for chunk in response:
            converted = self._convert_completion_chunk_response(chunk)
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
        completion_kwargs = self._convert_completion_params(params, **kwargs)
        # Together API rejects empty tool_calls arrays
        cleaned_messages = [{k: v for k, v in msg.items() if k != "tool_calls" or v} for msg in params.messages]

        if params.stream:
            return self._stream_completion_async(
                params.model_id,
                cleaned_messages,
                **completion_kwargs,
            )

        response = cast(
            "TogetherChatCompletion",
            await self.client.chat.completions.create(
                model=params.model_id,
                messages=cast("Any", cleaned_messages),
                **completion_kwargs,
            ),
        )

        return self._convert_completion_response(response.model_dump())

    @override
    async def _aembedding(
        self,
        model: str,
        inputs: str | list[str],
        **kwargs: Any,
    ) -> CreateEmbeddingResponse:
        encoding_format = pop_encoding_format(kwargs, self.PROVIDER_NAME)
        embedding_kwargs = self._convert_embedding_params(inputs, **kwargs)
        response = await self.client.embeddings.create(model=model, **embedding_kwargs)
        return apply_encoding_format(self._convert_embedding_response(response), encoding_format)

    @override
    async def _alist_models(self, **kwargs: Any) -> Sequence[Model]:
        """List the serverless models through ``GET /v1/models``.

        SDK 3.x has no method for this endpoint: its ``models.list`` lists a project's own models,
        and ``models.list_supported`` lists the base models available for dedicated deployments.
        Keyword arguments other than the SDK's request options, such as ``dedicated``, become
        query parameters.
        """
        request_options = {key: kwargs.pop(key) for key in _REQUEST_OPTION_KEYS if key in kwargs}
        models_list = await self.client.get(
            "/v1/models",
            cast_to=list[dict[str, Any]],
            options=make_request_options(query=kwargs, **request_options),
        )
        return self._convert_list_models_response(models_list)

    @override
    async def _aspeech(self, params: AudioSpeechParams, **kwargs: Any) -> bytes:
        """Generate speech through Together's ``/audio/speech`` endpoint.

        Together's TTS models (``hexgrad/Kokoro-82M``, ``canopylabs/orpheus-3b-0.1-ft``,
        ``cartesia/sonic``) take ``model``, ``input``, ``voice`` and ``response_format``; the
        Together-only knobs such as ``language`` and ``sample_rate`` pass through ``kwargs``.
        There is no ``instructions`` or ``speed`` field, so both raise
        ``UnsupportedParameterError``, as do the formats Together does not serve on a unary
        request (opus, aac, flac and pcm).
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
                f"Together speech returns {', '.join(sorted(_SPEECH_RESPONSE_FORMATS))}, "
                f"not {params.response_format!r}.",
            )

        api_kwargs = params.to_api_kwargs()
        api_kwargs.update(kwargs)
        response = await self.client.audio.speech.create(
            model=params.model_id,
            input=params.input,
            voice=params.voice,
            **api_kwargs,
        )
        return cast("bytes", await response.read())

    @override
    async def _arerank(
        self,
        model: str,
        query: str,
        documents: list[str],
        **kwargs: Any,
    ) -> RerankResponse:
        rerank_kwargs = self._convert_rerank_params(model, query, documents, **kwargs)
        response = await self.client.rerank.create(
            model=model,
            **rerank_kwargs,
        )
        return self._convert_rerank_response(response)

    @staticmethod
    def _convert_video_params(params: VideoGenerationParams, **kwargs: Any) -> dict[str, Any]:
        """Convert VideoGenerationParams to kwargs for ``client.videos.create``.

        Together takes the size as ``width``/``height`` (or ``resolution`` and ``ratio``) and the
        length as a string. Image, audio and video inputs go in ``media``: the first and last
        frames as ``frame_images`` entries, and ``reference_images``, ``audio_inputs`` and
        ``reference_videos``. A caller's ``media``, passed as a keyword argument or in
        ``extra_body``, merges with these.

        Raises:
            InvalidRequestError: If a keyword argument, ``extra_body``, ``media`` or a
                ``frame_images`` entry sets a field a shared field set, to another value.

        """
        fields: dict[str, tuple[str, Any]] = {"prompt": ("prompt", params.prompt)}
        media_fields: dict[str, tuple[str, Any]] = {}
        if params.seconds is not None:
            fields["seconds"] = ("seconds", str(params.seconds))
        if (shape := params.parse_shape()) is not None:
            if shape.dimensions is not None:
                width, height = shape.dimensions
                fields["width"], fields["height"] = ("size", width), ("size", height)
            if params.resolution is not None:
                # Some models take only an uppercase tier (Wan 2.7 rejects 720p), so keep the caller's case.
                suffix = "P" if params.resolution.endswith("P") else "p"
                fields["resolution"] = ("resolution", f"{shape.short_side}{suffix}")
            if params.aspect_ratio is not None:
                fields["ratio"] = ("aspect_ratio", params.aspect_ratio)
        if params.generate_audio is not None:
            fields["generate_audio"] = ("generate_audio", params.generate_audio)
        if params.seed is not None:
            fields["seed"] = ("seed", params.seed)
        if params.negative_prompt is not None:
            fields["negative_prompt"] = ("negative_prompt", params.negative_prompt)
        if params.reference_images is not None:
            media_fields["reference_images"] = ("reference_images", params.reference_images)
        if params.reference_audios is not None:
            media_fields["audio_inputs"] = ("reference_audios", params.reference_audios)
        if params.reference_videos is not None:
            videos = [{"video": video} for video in params.reference_videos]
            media_fields["reference_videos"] = ("reference_videos", videos)

        caller_body = dict(kwargs.pop("extra_body", None) or {})
        if "resolution" in fields:
            for options in (kwargs, caller_body):
                _match_resolution_spelling(options, fields["resolution"][1])
        # The SDK merges extra_body over the top-level arguments, so it can change them too, and
        # media there would replace the media below rather than add to it.
        params.check_provider_options({**fields, "model": ("model_id", params.model_id)}, caller_body)
        body_media = dict(caller_body.pop("media", None) or {})
        keyword_media = dict(kwargs.pop("media", None) or {})
        # A video has one first and one last frame, so a caller's entries for either must be the one any-llm sends.
        shared_frames = [
            (role, parameter_name, image)
            for role, parameter_name, image in (
                ("first", "first_frame", params.first_frame),
                ("last", "last_frame", params.last_frame),
            )
            if image is not None
        ]
        # The keyword media replaces extra_body's key by key, so check each one before it can hide a conflict.
        for source in (body_media, keyword_media):
            params.check_provider_options(media_fields, source)
            for role, parameter_name, image in shared_frames:
                field = f"frame_images[{role}]"
                passed = [
                    entry.get("input_image") for entry in source.get("frame_images") or [] if entry.get("frame") == role
                ]
                params.check_provider_options({field: (parameter_name, [image])}, {field: passed} if passed else {})
        caller_media = body_media | keyword_media
        frame_images = list(caller_media.pop("frame_images", None) or [])
        for role, _, image in shared_frames:
            if not any(entry.get("frame") == role for entry in frame_images):
                frame_images.append({"input_image": image, "frame": role})
        media = params.merge_provider_options(media_fields, caller_media)
        if frame_images:
            media["frame_images"] = frame_images

        create_kwargs: dict[str, Any] = {"model": params.model_id}
        if media:
            create_kwargs["media"] = media
        if caller_body:
            create_kwargs["extra_body"] = caller_body
        return create_kwargs | params.merge_provider_options(fields, kwargs)

    @override
    async def _avideo_generation(self, params: VideoGenerationParams, **kwargs: Any) -> VideoJob:
        job = await self.client.videos.create(**self._convert_video_params(params, **kwargs))
        return _convert_video_job(job)

    @override
    async def _aretrieve_video(self, video_id: str, **kwargs: Any) -> VideoJob:
        job = await self.client.videos.retrieve(video_id, **kwargs)
        return _convert_video_job(job)

    @override
    async def _acreate_batch(
        self,
        input_file_path: str,
        endpoint: str,
        completion_window: str = "24h",
        metadata: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> Batch:
        """Create a batch job using the Together Batch API.

        This method uploads the input file before creating the batch.

        Together does not accept batch metadata, so a ``metadata`` argument is ignored.

        Optional keyword arguments:
            model_id: Model to use for all requests in the batch.
            priority: Scheduling priority for the batch.
        """
        if metadata:
            logger.warning("Together batch API does not support metadata, ignoring it.")

        # Together validates uploads against the fine-tuning format unless the check is
        # disabled, and batch JSONL does not satisfy it.
        uploaded_file = await self.client.files.upload(
            file=Path(input_file_path),
            purpose="batch-api",
            check=False,
        )

        created = await self.client.batches.create(
            endpoint=cast("Any", endpoint),
            input_file_id=uploaded_file.id,
            completion_window=completion_window,
            **kwargs,
        )

        if created.job is None:
            msg = f"Together did not return a batch job. Warning: {created.warning or 'none'}"
            raise ProviderError(msg, provider_name=self.PROVIDER_NAME)

        if created.warning:
            logger.warning("Together returned a warning for the created batch: %s", created.warning)

        return _convert_batch_job_to_openai(created.job)

    @override
    async def _aretrieve_batch(self, batch_id: str, **kwargs: Any) -> Batch:
        """Retrieve a batch job using the Together Batch API."""
        batch_job = await self.client.batches.retrieve(batch_id, **kwargs)
        return _convert_batch_job_to_openai(batch_job)

    @override
    async def _acancel_batch(self, batch_id: str, **kwargs: Any) -> Batch:
        """Cancel a batch job using the Together Batch API."""
        batch_job = await self.client.batches.cancel(batch_id, **kwargs)
        return _convert_batch_job_to_openai(batch_job)

    @override
    async def _alist_batches(
        self,
        after: str | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> Sequence[Batch]:
        """List batch jobs using the Together Batch API.

        Together returns every batch in one unpaginated response.

        Args:
            after: Not supported for Together. Raises UnsupportedParameterError if provided.
            limit: Applied client-side to the full response, so it truncates rather than pages.
            **kwargs: Additional provider-specific arguments.

        Returns:
            Sequence of Batch objects, newest first as returned by Together.

        Raises:
            UnsupportedParameterError: If `after` is provided.
        """
        if after is not None:
            msg = "after"
            raise UnsupportedParameterError(
                msg,
                self.PROVIDER_NAME,
                "Together's batch listing is not paginated, so there is no cursor to resume from.",
            )

        batch_jobs = await self.client.batches.list(**kwargs)
        if not batch_jobs:
            return []

        batches = [_convert_batch_job_to_openai(batch_job) for batch_job in batch_jobs]
        return batches[:limit] if limit is not None else batches

    @override
    async def _aretrieve_batch_results(self, batch_id: str, **kwargs: Any) -> BatchResult:
        """Retrieve the results of a completed batch job using the Together Batch API."""
        batch_job = await self.client.batches.retrieve(batch_id, **kwargs)
        converted = _convert_batch_job_to_openai(batch_job)
        if converted.status != "completed":
            raise BatchNotCompleteError(
                batch_id=batch_id,
                status=converted.status or "unknown",
                provider_name=self.PROVIDER_NAME,
            )

        if not batch_job.output_file_id:
            return BatchResult(results=[])

        content = await self.client.files.content(batch_job.output_file_id)
        text = (await content.read()).decode("utf-8")

        results: list[BatchResultItem] = []
        for line in text.strip().split("\n"):
            if not line.strip():
                continue
            entry = json.loads(line)
            item = BatchResultItem(custom_id=entry["custom_id"])
            if entry.get("response") and entry["response"].get("status_code") == 200:
                item.result = self._convert_completion_response(entry["response"]["body"])
            elif entry.get("error"):
                item.error = BatchResultError(
                    code=entry["error"].get("code", "unknown"),
                    message=entry["error"].get("message", "Unknown error"),
                )
            else:
                item.error = BatchResultError(code="unknown", message="Unexpected response format")
            results.append(item)
        return BatchResult(results=results)
