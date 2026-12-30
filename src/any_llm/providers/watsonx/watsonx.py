from __future__ import annotations

import sys
import uuid
from typing import TYPE_CHECKING, Any

from typing_extensions import override

from any_llm.any_llm import AnyLLM
from any_llm.exceptions import ProviderError
from any_llm.utils.structured_output import is_structured_output_type

MISSING_PACKAGES_ERROR: ImportError | None = None
PYTHON_VERSION_INCOMPATIBLE = sys.version_info >= (3, 14)

if PYTHON_VERSION_INCOMPATIBLE:
    MISSING_PACKAGES_ERROR = ImportError(
        "The 'ibm-watsonx-ai' package is not compatible with Python 3.14+. "
        "The package has StrEnum compatibility issues with Python 3.14. "
        "Please use Python 3.13 or earlier to use this provider, or wait for an updated ibm-watsonx-ai package."
    )
else:
    try:
        from ibm_watsonx_ai import APIClient as WatsonxClient
        from ibm_watsonx_ai import Credentials
        from ibm_watsonx_ai.foundation_models.inference.model_inference import ModelInference

        from .utils import (
            _convert_models_list,
            _convert_response,
            _convert_streaming_chunk,
            _convert_structured_type_to_watsonx_json,
        )
    except ImportError as e:
        MISSING_PACKAGES_ERROR = e

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Sequence

    from ibm_watsonx_ai import APIClient as WatsonxClient  # noqa: TC004

    from any_llm.types.completion import ChatCompletion, ChatCompletionChunk, CompletionParams, CreateEmbeddingResponse
    from any_llm.types.model import Model


class WatsonxProvider(AnyLLM):
    """IBM Watsonx Provider using the official IBM Watsonx AI SDK."""

    PROVIDER_NAME = "watsonx"
    ENV_API_KEY_NAME = "WATSONX_API_KEY"
    ENV_API_BASE_NAME = "WATSONX_URL"
    PROVIDER_DOCUMENTATION_URL = "https://www.ibm.com/watsonx"

    SUPPORTS_COMPLETION_STREAMING = True
    SUPPORTS_COMPLETION = True
    SUPPORTS_RESPONSES = False
    SUPPORTS_COMPLETION_REASONING = False
    SUPPORTS_COMPLETION_IMAGE = True
    SUPPORTS_COMPLETION_PDF = False
    SUPPORTS_EMBEDDING = False
    SUPPORTS_LIST_MODELS = True
    SUPPORTS_BATCH = False
    SUPPORTS_RERANK = False

    # watsonx merges completion kwargs into its chat payload as generation parameters, so a
    # per-request `timeout` would be mis-sent as an invalid model field rather than honored.
    TIMEOUT_SUPPORT = "unsupported"

    MISSING_PACKAGES_ERROR = MISSING_PACKAGES_ERROR

    @staticmethod
    @override
    def _convert_completion_params(params: CompletionParams, **kwargs: Any) -> dict[str, Any]:
        """Convert CompletionParams to kwargs for Watsonx API."""
        # Watsonx does not support providing reasoning effort.
        # stream_options is an OpenAI-only knob (the Messages bridge sets it to
        # request streaming usage); Watsonx merges the params dict straight into
        # its chat payload, so drop it here as the OpenAI-incompatible providers
        # already do, rather than forward an unsupported field.
        converted_params = params.model_dump(
            exclude_none=True, exclude={"model_id", "messages", "response_format", "stream", "stream_options"}
        )
        if converted_params.get("reasoning_effort") in ("auto", "none"):
            converted_params.pop("reasoning_effort")
        converted_params.update(kwargs)
        # Watsonx reserves tool_choice for naming a specific tool; the OpenAI
        # string choices are sent as tool_choice_option instead.
        if converted_params.get("tool_choice") in ("auto", "none", "required"):
            if "tool_choice_option" not in converted_params:
                converted_params["tool_choice_option"] = converted_params["tool_choice"]
            converted_params.pop("tool_choice")

        return converted_params

    @staticmethod
    @override
    def _convert_completion_response(response: Any) -> ChatCompletion:
        """Convert Watsonx response to OpenAI format."""
        return _convert_response(response)

    @staticmethod
    @override
    def _convert_completion_chunk_response(response: Any, **kwargs: Any) -> ChatCompletionChunk:
        """Convert Watsonx chunk response to OpenAI format."""
        return _convert_streaming_chunk(response, chunk_id=kwargs.get("chunk_id"))

    @staticmethod
    @override
    def _convert_embedding_params(params: Any, **kwargs: Any) -> dict[str, Any]:
        """Convert embedding parameters for Watsonx."""
        msg = "Watsonx does not support embeddings"
        raise NotImplementedError(msg)

    @staticmethod
    @override
    def _convert_embedding_response(response: Any) -> CreateEmbeddingResponse:
        """Convert Watsonx embedding response to OpenAI format."""
        msg = "Watsonx does not support embeddings"
        raise NotImplementedError(msg)

    @staticmethod
    @override
    def _convert_list_models_response(response: Any) -> Sequence[Model]:
        """Convert Watsonx list models response to OpenAI format."""
        return _convert_models_list(response)

    @override
    def _init_client(self, api_key: str | None = None, api_base: str | None = None, **kwargs: Any) -> None:
        # watsonx requires params.model_id to instantiate the client
        # which is not available at this point.
        self.api_key = api_key
        self.api_base = api_base
        self.kwargs = kwargs

    async def _stream_completion_async(
        self,
        model_inference: ModelInference,
        messages: list[dict[str, Any]],
        **kwargs: Any,
    ) -> AsyncIterator[ChatCompletionChunk]:
        """Handle streaming completion - extracted to avoid generator issues."""
        response_stream = await model_inference.achat_stream(
            messages=messages,
            params=kwargs,
        )
        # A choice that started must get a finish_reason. One that has it stays finished, even if a
        # later usage chunk repeats it without one; a stream that sent no choices ends normally.
        started: set[int] = set()
        finished: set[int] = set()
        # One id for the whole stream: OpenAI clients group chunks by it, so a
        # fresh id per chunk splits one reply into one message per token.
        stream_id = f"chatcmpl-{uuid.uuid4()}"
        async for chunk in response_stream:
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

    @override
    async def _acompletion(
        self,
        params: CompletionParams,
        **kwargs: Any,
    ) -> ChatCompletion | AsyncIterator[ChatCompletionChunk]:
        """Create a chat completion using Watsonx."""

        model_inference = ModelInference(
            model_id=params.model_id,
            credentials=Credentials(api_key=self.api_key, url=self.api_base),
            **self.kwargs,
        )

        # Handle response_format by inlining schema guidance into the prompt
        response_format = params.response_format
        if is_structured_output_type(response_format):
            params.messages = _convert_structured_type_to_watsonx_json(response_format, params.messages)

        if params.reasoning_effort in ("auto", "none"):
            params.reasoning_effort = None

        completion_kwargs = self._convert_completion_params(params, **kwargs)

        if params.stream:
            return self._stream_completion_async(model_inference, params.messages, **completion_kwargs)

        response = await model_inference.achat(
            messages=params.messages,
            params=completion_kwargs,
        )

        return self._convert_completion_response(response)

    @override
    async def _alist_models(self, **kwargs: Any) -> Sequence[Model]:
        """
        Fetch available models from the /v1/models endpoint.
        """
        client = WatsonxClient(
            url=self.api_base,
            credentials=Credentials(api_key=self.api_key, url=self.api_base),
            **self.kwargs,
        )
        models_response = client.foundation_models.get_model_specs(**kwargs)

        models_data: dict[str, Any]
        if models_response is None:
            models_data = {"resources": []}
        elif hasattr(models_response, "__iter__") and not isinstance(models_response, dict):
            models_list = list(models_response)
            models_data = {"resources": models_list}
        elif isinstance(models_response, dict):
            models_data = models_response
        else:
            models_data = {"resources": [models_response]}

        return self._convert_list_models_response(models_data)
