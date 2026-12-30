import warnings

import pytest
from openai.lib._parsing._completions import parse_chat_completion
from openai.types.chat.chat_completion import ChatCompletion as OpenAIChatCompletion
from openai.types.chat.chat_completion_chunk import ChatCompletionChunk as OpenAIChatCompletionChunk
from pydantic import BaseModel

from any_llm.exceptions import ProviderError
from any_llm.providers.openai.base import BaseOpenAIProvider
from any_llm.providers.openai.utils import _convert_chat_completion, _convert_parsed_chat_completion
from any_llm.types.completion import ChatCompletion, ChatCompletionChunk, attach_raw_response


class Answer(BaseModel):
    answer: str


def test_convert_parsed_chat_completion_does_not_emit_serializer_warning() -> None:
    """The SDK's parsed response path must not warn while preserving parsed data."""
    raw = OpenAIChatCompletion.model_validate(
        {
            "id": "chatcmpl-offline",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": '{"answer":"Earth"}'},
                }
            ],
        }
    )
    parsed = parse_chat_completion(response_format=Answer, input_tools=[], chat_completion=raw)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        converted = _convert_parsed_chat_completion(parsed)

    assert not any("Pydantic serializer warnings" in str(item.message) for item in caught)
    assert converted.choices[0].message.parsed == Answer(answer="Earth")


def test_convert_chat_completion_with_empty_response() -> None:
    # Simulating the malformed response described in the PR
    # ChatCompletion(id=None, choices=None, created=None, model=None, object='chat.completion', ...)
    openai_response = OpenAIChatCompletion.model_construct(
        id=None,
        choices=None,
        created=None,
        model=None,
        object="chat.completion",
    )

    with pytest.raises(ProviderError) as exc_info:
        _convert_chat_completion(openai_response)

    assert "Provider returned an empty response" in str(exc_info.value)


def test_convert_chat_completion_with_partial_none_response() -> None:
    # If not all THREE (id, choices, model) are None, it should NOT raise ProviderError early.
    # It might fail later if other required fields like 'created' are missing or invalid,
    # but the specific guard being tested here should not trigger.
    openai_response = OpenAIChatCompletion.model_construct(
        id="test-id",
        choices=None,
        created=1234567890,
        model=None,
        object="chat.completion",
    )

    # In this case, it will fail later during ChatCompletion.model_validate(normalized)
    # because 'choices' is None, or during _normalize_openai_dict_response if it expect choices to be a list.

    # Actually _normalize_openai_dict_response handles choices=None:
    # choices = response_dict.get("choices")
    # if isinstance(choices, list): ...

    # But ChatCompletion.model_validate(normalized) will fail because choices is required.
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        _convert_chat_completion(openai_response)


def test_chat_completion_accepts_nonstandard_service_tier() -> None:
    """Providers like OpenRouter may return service_tier values outside the OpenAI literal set."""
    completion = ChatCompletion.model_validate(
        {
            "id": "test-id",
            "object": "chat.completion",
            "created": 1234567890,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "Hello"},
                }
            ],
            "service_tier": "standard",
        }
    )
    assert completion.service_tier == "standard"


def test_chat_completion_chunk_accepts_nonstandard_service_tier() -> None:
    """Providers like OpenRouter may return service_tier values outside the OpenAI literal set."""
    chunk = ChatCompletionChunk.model_validate(
        {
            "id": "test-id",
            "object": "chat.completion.chunk",
            "created": 1234567890,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": "Hi"},
                    "finish_reason": None,
                }
            ],
            "service_tier": "standard",
        }
    )
    assert chunk.service_tier == "standard"


def test_convert_completion_response_with_nonstandard_service_tier() -> None:
    """The full conversion pipeline should handle non-standard service_tier values."""
    openai_response = OpenAIChatCompletion.model_construct(
        id="test-id",
        choices=[
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "Hello"},
            }
        ],
        created=1234567890,
        model="test-model",
        object="chat.completion",
        service_tier="standard",
    )
    result = _convert_chat_completion(openai_response)
    assert result.service_tier == "standard"


def test_convert_chunk_response_with_nonstandard_service_tier() -> None:
    """The chunk conversion pipeline should handle non-standard service_tier values."""
    openai_chunk = OpenAIChatCompletionChunk.model_construct(
        id="test-id",
        choices=[
            {
                "index": 0,
                "delta": {"role": "assistant", "content": "Hi"},
                "finish_reason": None,
            }
        ],
        created=1234567890,
        model="test-model",
        object="chat.completion.chunk",
        service_tier="standard",
    )
    result = BaseOpenAIProvider._convert_completion_chunk_response(openai_chunk)
    assert result.service_tier == "standard"


def test_convert_completion_response_keeps_nonstandard_finish_reason() -> None:
    """A finish_reason outside OpenAI's five values must not lose the whole response."""
    openai_response = OpenAIChatCompletion.model_construct(
        id="test-id",
        choices=[
            {
                "index": 0,
                "finish_reason": "some_new_reason",
                "message": {"role": "assistant", "content": "Hello"},
            }
        ],
        created=1234567890,
        model="test-model",
        object="chat.completion",
    )
    result = _convert_chat_completion(openai_response)
    assert result.choices[0].finish_reason == "some_new_reason"
    assert result.choices[0].message.content == "Hello"


def test_convert_chunk_response_keeps_nonstandard_finish_reason() -> None:
    """Streaming must keep a finish_reason outside OpenAI's five values too."""
    openai_chunk = OpenAIChatCompletionChunk.model_construct(
        id="test-id",
        choices=[{"index": 0, "delta": {"content": "Hi"}, "finish_reason": "some_new_reason"}],
        created=1234567890,
        model="test-model",
        object="chat.completion.chunk",
    )
    result = BaseOpenAIProvider._convert_completion_chunk_response(openai_chunk)
    assert result.choices[0].finish_reason == "some_new_reason"


def _vertex_partner_chunk(usage: dict[str, object]) -> OpenAIChatCompletionChunk:
    return OpenAIChatCompletionChunk.model_construct(
        id="test-id",
        choices=[{"index": 0, "delta": {"role": "assistant", "content": "OK"}, "finish_reason": None}],
        created=1234567890,
        model="qwen/qwen3-235b-a22b-instruct-2507-maas",
        object="chat.completion.chunk",
        usage=usage,
    )


def test_convert_chunk_response_drops_usage_without_token_counts() -> None:
    """Vertex AI's OpenAI-compatible stream sends usage with only extra_properties on every chunk."""
    chunk = _vertex_partner_chunk({"extra_properties": {"google": {"traffic_type": "ON_DEMAND"}}})

    result = BaseOpenAIProvider._convert_completion_chunk_response(chunk)

    assert result.usage is None
    assert result.choices[0].delta.content == "OK"


def test_convert_chunk_response_keeps_usage_with_token_counts() -> None:
    """The last chunk's counts survive, next to the provider's extra_properties."""
    chunk = _vertex_partner_chunk(
        {
            "prompt_tokens": 11,
            "completion_tokens": 2,
            "total_tokens": 13,
            "prompt_tokens_details": {"cached_tokens": 3},
            "extra_properties": {"google": {"traffic_type": "ON_DEMAND"}},
        }
    )

    result = BaseOpenAIProvider._convert_completion_chunk_response(chunk)

    assert result.usage is not None
    assert (result.usage.prompt_tokens, result.usage.completion_tokens, result.usage.total_tokens) == (11, 2, 13)


@pytest.mark.parametrize(
    "audio_piece",
    [
        {"id": "audio_6a98e62e", "transcript": "Sure"},
        {"data": "AAAB//8CAP=="},
        {"expires_at": 1788408898},
    ],
)
def test_convert_chunk_response_keeps_partial_audio_delta(audio_piece: dict[str, object]) -> None:
    """OpenAI streams delta audio fields in separate chunks."""
    openai_chunk = OpenAIChatCompletionChunk.model_validate(
        {
            "id": "chatcmpl-audio",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "gpt-audio-mini",
            "choices": [{"index": 0, "delta": {"role": "assistant", "audio": audio_piece}, "finish_reason": None}],
        }
    )

    result = BaseOpenAIProvider._convert_completion_chunk_response(openai_chunk)

    audio = result.choices[0].delta.audio
    assert audio is not None
    assert audio.model_dump(exclude_none=True) == audio_piece


def test_convert_chat_completion_keeps_only_string_metadata() -> None:
    """A non-string metadata value, as Nebius sends for DeepSeek V4.1, is dropped rather than failing the response."""
    openai_response = OpenAIChatCompletion.construct(
        id="chatcmpl-nebius",
        object="chat.completion",
        created=0,
        model="deepseek-ai/DeepSeek-V4.1-Flash",
        choices=[{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Hello"}}],
        metadata={"weight_versions": [{"version": "default", "start": 0, "end": 57}], "region": "eu-north1"},
    )

    result = _convert_chat_completion(openai_response)

    assert result.metadata == {"region": "eu-north1"}
    assert result.choices[0].message.content == "Hello"


def test_convert_parsed_chat_completion_keeps_only_string_metadata() -> None:
    raw = OpenAIChatCompletion.construct(
        id="chatcmpl-nebius",
        object="chat.completion",
        created=0,
        model="deepseek-ai/DeepSeek-V4.1-Flash",
        choices=[
            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": '{"answer":"Earth"}'}}
        ],
        metadata={"weight_versions": [{"version": "default", "start": 0, "end": 57}]},
    )
    parsed = parse_chat_completion(response_format=Answer, input_tools=[], chat_completion=raw)

    converted = _convert_parsed_chat_completion(parsed)

    assert converted.metadata == {}
    assert converted.choices[0].message.parsed == Answer(answer="Earth")


_RAW_COMPLETION: dict[str, object] = {
    "id": "chatcmpl-raw",
    "object": "chat.completion",
    "created": 0,
    "model": "gpt-4o-mini",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}],
}

_RAW_CHUNK: dict[str, object] = {
    "id": "chatcmpl-raw",
    "object": "chat.completion.chunk",
    "created": 0,
    "model": "gpt-4o-mini",
    "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hi"}, "finish_reason": None}],
}


def test_convert_chat_completion_skips_an_any_llm_completion() -> None:
    existing = ChatCompletion.model_validate(_RAW_COMPLETION)
    sdk = object()
    attach_raw_response(existing, sdk)

    converted = _convert_chat_completion(existing)

    assert converted is not existing
    assert converted.raw_response is None
    assert existing.raw_response is sdk


def test_convert_completion_response_keeps_the_sdk_response() -> None:
    raw = OpenAIChatCompletion.model_validate(_RAW_COMPLETION)

    converted = BaseOpenAIProvider._convert_completion_response(raw)

    assert isinstance(converted, ChatCompletion)
    assert converted.raw_response is raw


def test_convert_chat_completion_keeps_the_sdk_response() -> None:
    raw = OpenAIChatCompletion.model_validate(_RAW_COMPLETION)

    converted = _convert_chat_completion(raw)

    assert converted.raw_response is raw
    assert "raw_response" not in converted.model_dump()


def test_convert_parsed_chat_completion_keeps_the_sdk_response() -> None:
    raw = OpenAIChatCompletion.model_validate(
        {
            **_RAW_COMPLETION,
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": '{"answer":"Earth"}'},
                }
            ],
        }
    )
    parsed = parse_chat_completion(response_format=Answer, input_tools=[], chat_completion=raw)

    converted = _convert_parsed_chat_completion(parsed)

    assert converted.raw_response is parsed
    assert converted.choices[0].message.parsed == Answer(answer="Earth")


def test_convert_chunk_response_keeps_the_sdk_chunk() -> None:
    raw = OpenAIChatCompletionChunk.model_validate(_RAW_CHUNK)

    converted = BaseOpenAIProvider._convert_completion_chunk_response(raw)

    assert converted.raw_response is raw


def test_convert_completion_response_from_dict_has_no_raw_response() -> None:
    converted = BaseOpenAIProvider._convert_completion_response(dict(_RAW_COMPLETION))

    assert isinstance(converted, ChatCompletion)
    assert converted.raw_response is None


def test_convert_chunk_response_from_dict_has_no_raw_response() -> None:
    converted = BaseOpenAIProvider._convert_completion_chunk_response(dict(_RAW_CHUNK))

    assert isinstance(converted, ChatCompletionChunk)
    assert converted.raw_response is None


def test_convert_completion_response_returns_existing_completion() -> None:
    existing = ChatCompletion.model_validate(_RAW_COMPLETION)
    sdk = object()
    attach_raw_response(existing, sdk)

    assert BaseOpenAIProvider._convert_completion_response(existing) is existing
    assert existing.raw_response is sdk


def test_convert_chunk_response_returns_existing_chunk() -> None:
    existing = ChatCompletionChunk.model_validate(_RAW_CHUNK)
    sdk = object()
    attach_raw_response(existing, sdk)

    assert BaseOpenAIProvider._convert_completion_chunk_response(existing) is existing
    assert existing.raw_response is sdk
