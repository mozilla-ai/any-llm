import asyncio
import io
import os
import re
import wave
from collections.abc import AsyncIterator, Sequence
from typing import Any, ClassVar, cast
from urllib.parse import urlparse

from google import genai
from google.genai import types
from typing_extensions import override

from any_llm.exceptions import MissingApiKeyError, ProviderError, UnsupportedParameterError
from any_llm.types.audio import AudioSpeechParams
from any_llm.types.files import FileOperation
from any_llm.types.image import ImageEditParams, ImageGenerationParams, ImagesResponse
from any_llm.types.responses import Response, ResponsesParams, ResponseStreamEvent
from any_llm.types.video import VideoGenerationParams, VideoJob
from any_llm.utils.aio import aclose_quietly
from any_llm.utils.redirects import async_request_hook, request_hook, strip_headers_on_redirect, with_request_hook

from .base import GoogleProvider
from .files import GeminiFileMethods
from .image import convert_responses_to_images, edit_request, generation_request
from .utils import _convert_embedding_input

_FILES_API_HOST = "generativelanguage.googleapis.com"
_API_KEY_HEADER = "x-goog-api-key"

# Legacy Gemini TTS models return headerless 16-bit mono PCM with the rate
# in the MIME type (for example ``audio/L16;codec=pcm;rate=24000``).
_PCM_RATE_PATTERN = re.compile(r"rate=(\d+)")
_PCM_DEFAULT_RATE = 24000
_PCM_SAMPLE_WIDTH = 2
_PCM_CHANNELS = 1
_SPEECH_RESPONSE_FORMATS = frozenset({"pcm", "wav"})


def _pcm_to_wav(pcm: bytes, mime_type: str | None) -> bytes:
    """Wrap raw 16-bit mono PCM in a RIFF/WAVE container at the rate the MIME type reports."""
    match = _PCM_RATE_PATTERN.search(mime_type or "")
    rate = int(match.group(1)) if match else _PCM_DEFAULT_RATE
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(_PCM_CHANNELS)
        handle.setsampwidth(_PCM_SAMPLE_WIDTH)
        handle.setframerate(rate)
        handle.writeframes(pcm)
    return buffer.getvalue()


def _inline_audio(response: types.GenerateContentResponse) -> types.Blob | None:
    """Return the first inline audio blob in the response, or ``None`` when it carries no audio."""
    for candidate in response.candidates or []:
        parts = candidate.content.parts if candidate.content is not None else None
        for part in parts or []:
            blob = part.inline_data
            if blob is not None and blob.data and (blob.mime_type or "").startswith("audio/"):
                return blob
    return None


_DEFAULT_API_VERSION = "v1beta"


class GeminiProvider(GeminiFileMethods, GoogleProvider):
    """Gemini Provider using the Google GenAI Developer API."""

    PROVIDER_NAME = "gemini"
    PROVIDER_DOCUMENTATION_URL = "https://ai.google.dev/gemini-api/docs"
    ENV_API_KEY_NAME = "GEMINI_API_KEY/GOOGLE_API_KEY"
    ENV_API_BASE_NAME = "GOOGLE_GEMINI_BASE_URL"
    SUPPORTS_RESPONSES = True
    SUPPORTS_EMBEDDING_IMAGE = True
    SUPPORTS_EMBEDDING_AUDIO = True
    SUPPORTS_EMBEDDING_VIDEO = True
    SUPPORTS_VIDEO_GENERATION = True
    SUPPORTS_IMAGE_GENERATION = True
    SUPPORTS_IMAGE_EDIT = True
    SUPPORTS_AUDIO_SPEECH = True
    SUPPORTED_FILE_OPERATIONS: ClassVar[frozenset[FileOperation]] = frozenset({"upload", "list", "retrieve", "delete"})

    _interactions_api_version: str | None

    @override
    def _verify_and_set_api_key(self, api_key: str | None = None) -> str | None:
        if not api_key:
            api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

        if not api_key:
            raise MissingApiKeyError(self.PROVIDER_NAME, self.ENV_API_KEY_NAME)
        return api_key

    @override
    def _init_client(self, api_key: str | None = None, api_base: str | None = None, **kwargs: Any) -> None:
        http_options = kwargs.pop("http_options", None)
        if http_options is None:
            http_options = types.HttpOptions()
        else:
            # Copied rather than mutated, since the caller may share it with other clients.
            http_options = types.HttpOptions.model_validate(http_options).model_copy()
        # google-genai 3 moved its default from v1beta to v1, which does not carry
        # preview models, so a client that names no version (here or through the
        # SDK's own GOOGLE_GENAI_API_VERSION) keeps v1beta, as before.
        # https://ai.google.dev/gemini-api/docs/api-versions
        if http_options.api_version is None and not os.getenv("GOOGLE_GENAI_API_VERSION"):
            http_options.api_version = _DEFAULT_API_VERSION
        if api_base and http_options.base_url is None:
            http_options.base_url = api_base
        self._keep_api_key_on_origin(http_options)
        kwargs["http_options"] = http_options
        self._interactions_api_version = http_options.api_version

        # Ensure timeout is correctly configured if present.
        if (timeout := kwargs.pop("timeout", None)) is not None:
            GoogleProvider._merge_timeout_into_http_options(timeout, kwargs)

        self.client = genai.Client(api_key=api_key, **kwargs)

    @staticmethod
    def _keep_api_key_on_origin(http_options: types.HttpOptions) -> None:
        """Stop a redirect from carrying ``x-goog-api-key`` to another origin.

        genai follows redirects, and neither httpx nor aiohttp removes the key header from them.
        """
        if http_options.httpx_client is not None:
            hooks = http_options.httpx_client.event_hooks["request"]
            if (sync_hook := request_hook(_API_KEY_HEADER)) not in hooks:
                hooks.append(sync_hook)
        else:
            http_options.client_args = with_request_hook(http_options.client_args, request_hook(_API_KEY_HEADER))

        if http_options.httpx_async_client is not None:
            strip_headers_on_redirect(http_options.httpx_async_client, _API_KEY_HEADER)
            return
        async_args = with_request_hook(http_options.async_client_args, async_request_hook(_API_KEY_HEADER))
        # genai sends async requests through aiohttp when it is installed, and passes it only the
        # arguments aiohttp also understands, so the hook does not reach it. `max_redirects` is the
        # one shared argument that helps: at 1, aiohttp raises on the first redirect instead of
        # following it, and httpx follows a single hop with the hook applied.
        async_args.setdefault("max_redirects", 1)
        http_options.async_client_args = async_args

    @staticmethod
    @override
    def _convert_embedding_params(params: Any, **kwargs: Any) -> dict[str, Any]:
        """Keep each input in a batch as a separate Gemini embedding input.

        A flat list is otherwise grouped into one Content by the SDK for models such as
        gemini-embedding-2. A list of content parts becomes one Content, so one vector.
        """
        if isinstance(params, Sequence) and not isinstance(params, (str, bytes)):
            params = [_convert_embedding_input(element, GeminiProvider.PROVIDER_NAME) for element in params]
        return GoogleProvider._convert_embedding_params(params, **kwargs)

    @override
    async def _aresponses(
        self, params: ResponsesParams, **kwargs: Any
    ) -> Response | AsyncIterator[ResponseStreamEvent]:
        if kwargs.pop("extra_body", None) is not None:
            parameter_name = "extra_body"
            raise UnsupportedParameterError(parameter_name, self.PROVIDER_NAME)
        timeout = kwargs.pop("timeout", None)
        create_kwargs = {name: value for name, value in kwargs.items() if value is not None}
        unsupported_parameters = create_kwargs.keys() - {"extra_headers", "extra_query"}
        if unsupported_parameters:
            parameter_name = min(unsupported_parameters)
            raise UnsupportedParameterError(parameter_name, self.PROVIDER_NAME)

        # Vertex shares this package without requiring the Interactions SDK.
        from .interactions import convert_interaction_to_response, convert_responses_params

        create_kwargs = (
            convert_responses_params(
                params,
                self.PROVIDER_NAME,
                api_version=self._interactions_api_version,
            )
            | create_kwargs
        )
        if timeout is not None:
            create_kwargs["timeout"] = timeout
        if params.stream:
            return self._create_interaction_stream(create_kwargs, model=params.model)
        interaction = await self.client.aio.interactions.create(**create_kwargs)
        return convert_interaction_to_response(interaction, fallback_model=params.model)

    async def _create_interaction_stream(
        self, create_kwargs: dict[str, Any], *, model: str
    ) -> AsyncIterator[ResponseStreamEvent]:
        from .interactions_stream import convert_interaction_stream

        stream = await self.client.aio.interactions.create(**create_kwargs)
        converted_stream = convert_interaction_stream(stream, model=model)
        try:
            async for event in converted_stream:
                yield event
        finally:
            await aclose_quietly(converted_stream)

    @override
    async def _aimage_generation(self, params: ImageGenerationParams, **kwargs: Any) -> ImagesResponse:
        request, count = generation_request(params, self.PROVIDER_NAME, **kwargs)
        return await self._generate_images(request, count)

    @override
    async def _aimage_edit(self, params: ImageEditParams, **kwargs: Any) -> ImagesResponse:
        request, count = edit_request(params, self.PROVIDER_NAME, **kwargs)
        return await self._generate_images(request, count)

    async def _generate_images(self, request: dict[str, Any], count: int) -> ImagesResponse:
        # The image models answer one candidate per request, so n images are n concurrent requests.
        tasks = [asyncio.ensure_future(self.client.aio.models.generate_content(**request)) for _ in range(count)]
        try:
            responses = await asyncio.gather(*tasks)
        except BaseException:
            # gather leaves the other requests running when one fails; their images would be billed and dropped.
            for task in tasks:
                task.cancel()
            raise
        return convert_responses_to_images(list(responses), self.PROVIDER_NAME)

    @override
    async def _avideo_generation(self, params: VideoGenerationParams, **kwargs: Any) -> VideoJob:
        # Vertex shares this package without requiring the Interactions SDK.
        from .video import convert_interaction_to_video_job, convert_video_params

        create_kwargs = convert_video_params(
            params, self.PROVIDER_NAME, api_version=self._interactions_api_version, options=kwargs
        )
        interaction = await self.client.aio.interactions.create(**create_kwargs)
        return convert_interaction_to_video_job(interaction, fallback_model=params.model_id)

    @override
    async def _aretrieve_video(self, video_id: str, **kwargs: Any) -> VideoJob:
        from .video import convert_interaction_to_video_job

        if self._interactions_api_version is not None:
            kwargs.setdefault("api_version", self._interactions_api_version)
        interaction = await self.client.aio.interactions.get(video_id, **kwargs)
        return convert_interaction_to_video_job(interaction, fallback_model="")

    @override
    async def _adownload_video(self, url: str, **kwargs: Any) -> bytes:
        # A Files API URI needs the API key, which the SDK's download adds; other URLs are public.
        if urlparse(url).hostname == _FILES_API_HOST:
            return cast("bytes", await self.client.aio.files.download(file=url, **kwargs))
        return await super()._adownload_video(url, **kwargs)

    @override
    async def _aspeech(self, params: AudioSpeechParams, **kwargs: Any) -> bytes:
        """Generate speech with a Gemini TTS model through ``generateContent``.

        Gemini has no speech endpoint. Its TTS models answer a ``generateContent`` call
        configured for audio with a prebuilt voice such as ``Kore``; further
        ``GenerateContentConfig`` fields pass through ``kwargs``. Gemini 3.8 TTS returns native
        WAV, while older preview models return headerless 16-bit mono PCM. For ``wav``,
        the default, native WAV is preserved and raw PCM is wrapped. For ``pcm``, only
        samples are returned. MP3, Opus, AAC and FLAC are not supported by this adapter.
        ``instructions`` and ``speed`` are not translated into Gemini settings.
        See https://ai.google.dev/gemini-api/docs/speech-generation.
        """
        if params.instructions is not None:
            parameter_name = "instructions"
            raise UnsupportedParameterError(
                parameter_name,
                self.PROVIDER_NAME,
                "Gemini takes style direction as part of the text itself, for example `Say cheerfully: ...`.",
            )
        if params.speed is not None:
            parameter_name = "speed"
            raise UnsupportedParameterError(parameter_name, self.PROVIDER_NAME)
        response_format = params.response_format or "wav"
        if response_format not in _SPEECH_RESPONSE_FORMATS:
            parameter_name = "response_format"
            raise UnsupportedParameterError(
                parameter_name,
                self.PROVIDER_NAME,
                f"Gemini speech returns {', '.join(sorted(_SPEECH_RESPONSE_FORMATS))}, not {response_format!r}.",
            )

        config: dict[str, Any] = {
            "response_modalities": ["AUDIO"],
            "speech_config": types.SpeechConfig(
                voice_config=types.VoiceConfig(prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=params.voice))
            ),
        }
        config.update(kwargs)
        if (timeout := config.pop("timeout", None)) is not None:
            self._merge_timeout_into_http_options(timeout, config)
        response: types.GenerateContentResponse = await self.client.aio.models.generate_content(
            model=params.model_id,
            contents=params.input,
            config=types.GenerateContentConfig(**config),
        )
        audio = _inline_audio(response)
        if audio is None or audio.data is None:
            finish_reason = response.candidates[0].finish_reason if response.candidates else None
            block_reason = response.prompt_feedback.block_reason if response.prompt_feedback else None
            msg = (
                f"Gemini returned no audio for model {params.model_id!r} "
                f"(finish_reason={finish_reason}, block_reason={block_reason})."
            )
            raise ProviderError(msg, provider_name=self.PROVIDER_NAME)
        mime_type = (audio.mime_type or "").partition(";")[0].lower()
        if mime_type in {"audio/wav", "audio/x-wav"}:
            if response_format == "wav":
                return audio.data
            try:
                with wave.open(io.BytesIO(audio.data), "rb") as handle:
                    return handle.readframes(handle.getnframes())
            except (EOFError, wave.Error) as exc:
                msg = "Gemini returned invalid WAV audio."
                raise ProviderError(msg, provider_name=self.PROVIDER_NAME) from exc
        if response_format == "pcm":
            return audio.data
        return _pcm_to_wav(audio.data, audio.mime_type)
