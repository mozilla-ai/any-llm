import asyncio
import dataclasses
import json
import re
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal, Self, cast, get_args
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import httpx2
import pytest
from anthropic import APIConnectionError, APIStatusError, transform_schema
from anthropic.lib.streaming import MessageStopEvent as StreamMessageStopEvent
from anthropic.types import (
    CacheCreation,
    ContentBlockDeltaEvent,
    ContentBlockStartEvent,
    ContentBlockStopEvent,
    Message,
    MessageDeltaEvent,
    MessageDeltaUsage,
    MessageStartEvent,
    MessageStopEvent,
    RawMessageStreamEvent,
    ServerToolUsage,
    TextBlock,
    TextDelta,
    Usage,
)
from anthropic.types.model_info import ModelInfo
from anthropic.types.raw_message_delta_event import Delta
from anthropic.types.stop_reason import StopReason
from pydantic import BaseModel
from typing_extensions import override

from any_llm.exceptions import InvalidRequestError, ProviderError, UnsupportedParameterError
from any_llm.providers.anthropic.anthropic import AnthropicProvider
from any_llm.providers.anthropic.utils import (
    DEFAULT_MAX_TOKENS,
    REASONING_EFFORT_TO_ANTHROPIC_EFFORT,
    _convert_messages_for_anthropic,
    _convert_models_list,
    _convert_response,
    _convert_response_format,
    _convert_tool_spec,
    _create_openai_chunk_from_anthropic_chunk,
    _normalize_anthropic_type_arrays,
    _StreamBlockState,
)
from any_llm.types.completion import ChatCompletionMessageFunctionToolCall, CompletionParams, ReasoningEffort
from any_llm.utils.streaming import accumulate_chunks

if TYPE_CHECKING:
    from anthropic.lib.streaming import MessageStreamEvent


@contextmanager
def mock_anthropic_provider():  # type: ignore[no-untyped-def]
    with (
        patch("any_llm.providers.anthropic.anthropic.AsyncAnthropic") as mock_anthropic,
        patch("any_llm.providers.anthropic.base._convert_response"),
    ):
        mock_client = MagicMock()
        mock_anthropic.return_value = mock_client
        mock_client.messages.create = AsyncMock()
        yield mock_anthropic


@pytest.mark.asyncio
async def test_anthropic_client_created_with_api_key_and_api_base() -> None:
    api_key = "test-api-key"
    custom_endpoint = "https://custom-anthropic-endpoint"

    with mock_anthropic_provider() as mock_anthropic:
        provider = AnthropicProvider(api_key=api_key, api_base=custom_endpoint)
        await provider._acompletion(
            CompletionParams(model_id="model-id", messages=[{"role": "user", "content": "Hello"}])
        )

        mock_anthropic.assert_called_once_with(api_key=api_key, base_url=custom_endpoint)


@pytest.mark.asyncio
async def test_anthropic_client_created_without_api_base() -> None:
    api_key = "test-api-key"

    with mock_anthropic_provider() as mock_anthropic:
        provider = AnthropicProvider(api_key=api_key)
        await provider._acompletion(
            CompletionParams(model_id="model-id", messages=[{"role": "user", "content": "Hello"}])
        )

        mock_anthropic.assert_called_once_with(api_key=api_key, base_url=None)


@pytest.mark.asyncio
async def test_completion_with_system_message() -> None:
    api_key = "test-api-key"
    model = "model-id"
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello"},
    ]

    with mock_anthropic_provider() as mock_anthropic:
        provider = AnthropicProvider(api_key=api_key)
        await provider._acompletion(CompletionParams(model_id=model, messages=messages))

        mock_anthropic.return_value.messages.create.assert_called_once_with(
            model=model,
            messages=[{"role": "user", "content": "Hello"}],
            system="You are a helpful assistant.",
            max_tokens=DEFAULT_MAX_TOKENS,
        )


@pytest.mark.asyncio
async def test_completion_with_multiple_system_messages() -> None:
    api_key = "test-api-key"
    model = "model-id"
    messages = [
        {"role": "system", "content": "First part."},
        {"role": "system", "content": "Second part."},
        {"role": "user", "content": "Hello"},
    ]

    with mock_anthropic_provider() as mock_anthropic:
        provider = AnthropicProvider(api_key=api_key)
        await provider._acompletion(CompletionParams(model_id=model, messages=messages))

        mock_anthropic.return_value.messages.create.assert_called_once_with(
            model=model,
            messages=[{"role": "user", "content": "Hello"}],
            system="First part.\nSecond part.",
            max_tokens=DEFAULT_MAX_TOKENS,
        )


@pytest.mark.parametrize(
    ("system_messages", "expected_system"),
    [
        (
            [
                {"role": "system", "content": "First part."},
                {"role": "system", "content": [{"type": "text", "text": "Second part."}]},
            ],
            [{"type": "text", "text": "First part."}, {"type": "text", "text": "Second part."}],
        ),
        (
            [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": "First part.", "cache_control": {"type": "ephemeral"}}],
                },
                {"role": "system", "content": "Second part."},
            ],
            [
                {"type": "text", "text": "First part.", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "Second part."},
            ],
        ),
        (
            [{"role": "system", "content": [{"type": "text", "text": "Only part."}]}],
            [{"type": "text", "text": "Only part."}],
        ),
        (
            [
                {"role": "system", "content": ""},
                {"role": "developer", "content": [{"type": "text", "text": "Second part."}]},
            ],
            [{"type": "text", "text": "Second part."}],
        ),
    ],
)
def test_convert_messages_combines_system_messages_given_as_text_blocks(
    system_messages: list[dict[str, Any]], expected_system: list[dict[str, Any]]
) -> None:
    system, converted = _convert_messages_for_anthropic([*system_messages, {"role": "user", "content": "Hello"}])

    assert system == expected_system
    assert converted == [{"role": "user", "content": "Hello"}]


def test_convert_messages_sends_developer_messages_as_system() -> None:
    system, converted = _convert_messages_for_anthropic(
        [
            {"role": "system", "content": "First part."},
            {"role": "developer", "content": "Second part."},
            {"role": "user", "content": "Hello"},
        ]
    )

    assert system == "First part.\nSecond part."
    assert converted == [{"role": "user", "content": "Hello"}]


@pytest.mark.asyncio
async def test_completion_with_kwargs() -> None:
    api_key = "test-api-key"
    model = "model-id"
    messages = [{"role": "user", "content": "Hello"}]

    with mock_anthropic_provider() as mock_anthropic:
        provider = AnthropicProvider(api_key=api_key)
        await provider._acompletion(
            CompletionParams(model_id=model, messages=messages, max_tokens=100, temperature=0.5)
        )

        mock_anthropic.return_value.messages.create.assert_called_once_with(
            model=model, messages=messages, max_tokens=100, extra_body={"temperature": 0.5}
        )


@pytest.mark.asyncio
async def test_completion_without_timeout_raises_clear_error() -> None:
    """Reproduces issue #1251: without a timeout, a large-max_tokens non-streaming completion
    surfaces an actionable any-llm error instead of the SDK's opaque pre-flight ValueError.

    Uses a real ``AsyncAnthropic`` client so the SDK's client-side check runs; it raises before
    any request is sent. The transport is patched to fail fast so the test stays hermetic even if
    that guard ever changes. Goes through the public ``acompletion`` so the exception-handling
    decorator is exercised too.
    """
    provider = AnthropicProvider(api_key="sk-test")

    with (
        patch.object(
            provider.client, "post", new=AsyncMock(side_effect=AssertionError("network should not be reached"))
        ),
        pytest.raises(InvalidRequestError) as exc_info,
    ):
        await provider.acompletion(
            model="claude-opus-5",
            messages=[{"role": "user", "content": "Hi"}],
            max_tokens=65536,
            stream=False,
        )

    message = str(exc_info.value)
    assert "timeout" in message
    assert "stream=True" in message
    assert isinstance(exc_info.value.original_exception, ValueError)


@pytest.mark.asyncio
async def test_completion_with_timeout_bypasses_nonstreaming_guard() -> None:
    """An explicit timeout lifts the SDK pre-flight guard so the same large request reaches transport."""
    provider = AnthropicProvider(api_key="sk-test")
    params = CompletionParams(
        model_id="claude-opus-5",
        messages=[{"role": "user", "content": "Hi"}],
        max_tokens=65536,
        stream=False,
    )

    # The guard fires before the transport call, so reaching ``post`` proves it was skipped.
    with (
        patch.object(provider.client, "post", new=AsyncMock(side_effect=RuntimeError("reached transport"))),
        pytest.raises(RuntimeError, match="reached transport"),
    ):
        await provider._acompletion(params, timeout=600)


@pytest.mark.asyncio
async def test_completion_reraises_unrelated_value_error() -> None:
    """A ValueError that is not the SDK pre-flight guard propagates unchanged, not translated."""
    unrelated = ValueError("some other problem")

    with mock_anthropic_provider() as mock_anthropic:
        mock_anthropic.return_value.messages.create = AsyncMock(side_effect=unrelated)
        provider = AnthropicProvider(api_key="test-api-key")
        with pytest.raises(ValueError, match="some other problem") as exc_info:
            await provider._acompletion(
                CompletionParams(model_id="model-id", messages=[{"role": "user", "content": "Hi"}], max_tokens=100)
            )

    assert exc_info.value is unrelated


@pytest.mark.asyncio
async def test_completion_renames_stop_to_stop_sequences_list() -> None:
    api_key = "test-api-key"
    model = "model-id"
    messages = [{"role": "user", "content": "Hello"}]

    with mock_anthropic_provider() as mock_anthropic:
        provider = AnthropicProvider(api_key=api_key)
        await provider._acompletion(CompletionParams(model_id=model, messages=messages, stop=["END", "STOP"]))

        mock_anthropic.return_value.messages.create.assert_called_once_with(
            model=model,
            messages=messages,
            max_tokens=DEFAULT_MAX_TOKENS,
            stop_sequences=["END", "STOP"],
        )


@pytest.mark.asyncio
async def test_completion_renames_stop_to_stop_sequences_string() -> None:
    api_key = "test-api-key"
    model = "model-id"
    messages = [{"role": "user", "content": "Hello"}]

    with mock_anthropic_provider() as mock_anthropic:
        provider = AnthropicProvider(api_key=api_key)
        await provider._acompletion(CompletionParams(model_id=model, messages=messages, stop="END"))

        mock_anthropic.return_value.messages.create.assert_called_once_with(
            model=model,
            messages=messages,
            max_tokens=DEFAULT_MAX_TOKENS,
            stop_sequences=["END"],
        )


@pytest.mark.asyncio
async def test_completion_with_tool_choice_required() -> None:
    api_key = "test-api-key"
    model = "model-id"
    messages = [{"role": "user", "content": "Hello"}]

    with mock_anthropic_provider() as mock_anthropic:
        provider = AnthropicProvider(api_key=api_key)
        await provider._acompletion(CompletionParams(model_id=model, messages=messages, tool_choice="required"))

        expected_kwargs = {"tool_choice": {"type": "any", "disable_parallel_tool_use": False}}

        mock_anthropic.return_value.messages.create.assert_called_once_with(
            model=model,
            messages=messages,
            max_tokens=DEFAULT_MAX_TOKENS,
            **expected_kwargs,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("parallel_tool_calls", [None, True, False])
async def test_completion_with_tool_choice_none_sends_only_its_type(parallel_tool_calls: bool | None) -> None:
    """Anthropic refuses disable_parallel_tool_use on a "none" choice, whatever its value."""
    api_key = "test-api-key"
    model = "model-id"
    messages = [{"role": "user", "content": "Hello"}]

    with mock_anthropic_provider() as mock_anthropic:
        provider = AnthropicProvider(api_key=api_key)
        await provider._acompletion(
            CompletionParams(
                model_id=model, messages=messages, tool_choice="none", parallel_tool_calls=parallel_tool_calls
            )
        )

        mock_anthropic.return_value.messages.create.assert_called_once_with(
            model=model,
            messages=messages,
            max_tokens=DEFAULT_MAX_TOKENS,
            tool_choice={"type": "none"},
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool_choice",
    [
        {"type": "function", "function": {"name": "FOO"}},
        {"type": "custom", "custom": {"name": "FOO"}},
    ],
)
@pytest.mark.parametrize("parallel_tool_calls", [True, False])
async def test_completion_with_tool_choice_specific_tool(
    tool_choice: dict[str, Any], parallel_tool_calls: bool
) -> None:
    api_key = "test-api-key"
    model = "model-id"
    messages = [{"role": "user", "content": "Hello"}]
    with mock_anthropic_provider() as mock_anthropic:
        provider = AnthropicProvider(api_key=api_key)
        await provider._acompletion(
            CompletionParams(
                model_id=model,
                messages=messages,
                tool_choice=tool_choice,
                parallel_tool_calls=parallel_tool_calls,
            )
        )

        expected_kwargs = {
            "tool_choice": {
                "type": "tool",
                "name": "FOO",
                "disable_parallel_tool_use": not parallel_tool_calls,
            }
        }

        mock_anthropic.return_value.messages.create.assert_called_once_with(
            model=model,
            messages=messages,
            max_tokens=DEFAULT_MAX_TOKENS,
            **expected_kwargs,
        )


@pytest.mark.asyncio
async def test_completion_with_tool_choice_invalid_format() -> None:
    api_key = "test-api-key"
    model = "model-id"
    messages = [{"role": "user", "content": "Hello"}]
    invalid_tool_choice = {"type": "unknown_type", "unknown": {"name": "FOO"}}
    provider = AnthropicProvider(api_key=api_key)
    with pytest.raises(ValueError, match="Unsupported tool_choice format:"):
        await provider._acompletion(
            CompletionParams(model_id=model, messages=messages, tool_choice=invalid_tool_choice)
        )


@pytest.mark.parametrize("parallel_tool_calls", [True, False])
@pytest.mark.asyncio
async def test_completion_with_tool_choice_and_parallel_tool_calls(parallel_tool_calls: bool) -> None:
    """Test that completion correctly processes tool_choice and parallel_tool_calls."""
    api_key = "test-api-key"
    model = "model-id"
    messages = [{"role": "user", "content": "Hello"}]

    with mock_anthropic_provider() as mock_anthropic:
        provider = AnthropicProvider(api_key=api_key)
        await provider._acompletion(
            CompletionParams(
                model_id=model, messages=messages, tool_choice="auto", parallel_tool_calls=parallel_tool_calls
            ),
        )

        expected_kwargs = {"tool_choice": {"type": "auto", "disable_parallel_tool_use": not parallel_tool_calls}}

        mock_anthropic.return_value.messages.create.assert_called_once_with(
            model=model,
            messages=[{"role": "user", "content": "Hello"}],
            **expected_kwargs,
            max_tokens=DEFAULT_MAX_TOKENS,
        )


@pytest.mark.parametrize("parallel_tool_calls", [True, False])
@pytest.mark.asyncio
async def test_completion_with_parallel_tool_calls_only(parallel_tool_calls: bool) -> None:
    """Test that parallel_tool_calls without tool_choice maps to "auto" instead of forcing tool use."""
    api_key = "test-api-key"
    model = "model-id"
    messages = [{"role": "user", "content": "Hello"}]

    with mock_anthropic_provider() as mock_anthropic:
        provider = AnthropicProvider(api_key=api_key)
        await provider._acompletion(
            CompletionParams(model_id=model, messages=messages, parallel_tool_calls=parallel_tool_calls),
        )

        expected_kwargs = {"tool_choice": {"type": "auto", "disable_parallel_tool_use": not parallel_tool_calls}}

        mock_anthropic.return_value.messages.create.assert_called_once_with(
            model=model,
            messages=[{"role": "user", "content": "Hello"}],
            **expected_kwargs,
            max_tokens=DEFAULT_MAX_TOKENS,
        )


@pytest.mark.asyncio
async def test_completion_inside_agent_loop(agent_loop_messages: list[dict[str, Any]]) -> None:
    api_key = "test-api-key"
    model = "model-id"

    with mock_anthropic_provider() as mock_anthropic:
        provider = AnthropicProvider(api_key=api_key)
        await provider._acompletion(CompletionParams(model_id=model, messages=agent_loop_messages))

        mock_anthropic.return_value.messages.create.assert_called_once_with(
            model=model,
            messages=[
                {"role": "user", "content": "What is the weather like in Salvaterra?"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "tool_use", "id": "foo", "name": "get_weather", "input": {"location": "Salvaterra"}}
                    ],
                },
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "foo", "content": "sunny"}]},
            ],
            max_tokens=DEFAULT_MAX_TOKENS,
        )


@pytest.mark.parametrize("reasoning_effort", [None, *get_args(ReasoningEffort)])
@pytest.mark.asyncio
async def test_completion_with_custom_reasoning_effort(reasoning_effort: ReasoningEffort | None) -> None:
    api_key = "test-api-key"
    model = "model-id"
    messages = [{"role": "user", "content": "Hello"}]

    with mock_anthropic_provider() as mock_anthropic:
        provider = AnthropicProvider(api_key=api_key)
        await provider._acompletion(
            CompletionParams(model_id=model, messages=messages, reasoning_effort=reasoning_effort)
        )

        call_kwargs = mock_anthropic.return_value.messages.create.call_args[1]

        if reasoning_effort is None or reasoning_effort == "none":
            assert call_kwargs["thinking"] == {"type": "disabled"}
        elif reasoning_effort == "auto":
            assert "thinking" not in call_kwargs
        else:
            assert call_kwargs["thinking"] == {"type": "adaptive"}
            assert call_kwargs["output_config"] == {"effort": REASONING_EFFORT_TO_ANTHROPIC_EFFORT[reasoning_effort]}


@pytest.mark.parametrize(
    ("reasoning_effort", "expected_effort"),
    [
        ("minimal", "low"),
        ("low", "low"),
        ("medium", "medium"),
        ("high", "high"),
        ("xhigh", "xhigh"),
        ("max", "max"),
    ],
)
@pytest.mark.asyncio
async def test_reasoning_effort_maps_to_distinct_anthropic_effort(
    reasoning_effort: ReasoningEffort, expected_effort: str
) -> None:
    """Guard against mapping canonical xhigh onto Anthropic's max (see issue #1107).

    Anthropic exposes low < medium < high < xhigh < max as distinct levels, so each
    canonical effort must map to its intended Anthropic level rather than silently
    escalating xhigh to max.
    """
    messages = [{"role": "user", "content": "Hello"}]

    with mock_anthropic_provider() as mock_anthropic:
        provider = AnthropicProvider(api_key="test-api-key")
        await provider._acompletion(
            CompletionParams(model_id="model-id", messages=messages, reasoning_effort=reasoning_effort)
        )

        call_kwargs = mock_anthropic.return_value.messages.create.call_args[1]
        assert call_kwargs["output_config"] == {"effort": expected_effort}


@pytest.mark.parametrize(
    "model",
    [
        "claude-haiku-4-5",
        "claude-haiku-4-5-20251001",
        "claude-sonnet-4-5",
        "claude-opus-4-1-20250805",
        "claude-opus-4@20250514",
        "claude-sonnet-4@20250514",
        "claude-sonnet-4-20250514",
        "claude-3-7-sonnet-latest",
    ],
)
@pytest.mark.asyncio
async def test_reasoning_effort_uses_budget_thinking_on_models_without_adaptive_thinking(model: str) -> None:
    with mock_anthropic_provider() as mock_anthropic:
        provider = AnthropicProvider(api_key="test-api-key")
        await provider._acompletion(
            CompletionParams(
                model_id=model,
                messages=[{"role": "user", "content": "Hello"}],
                reasoning_effort="low",
                max_tokens=16000,
            )
        )

        call_kwargs = mock_anthropic.return_value.messages.create.call_args.kwargs
        assert call_kwargs["thinking"] == {"type": "enabled", "budget_tokens": 2048}
        assert "output_config" not in call_kwargs


@pytest.mark.parametrize(
    ("model", "reasoning_effort", "expected_effort"),
    [
        ("claude-opus-4-5", "low", "low"),
        ("claude-opus-4-5-20251101", "medium", "medium"),
        ("claude-opus-4-5@20251101", "high", "high"),
        ("claude-opus-4-5", "max", "high"),
    ],
)
@pytest.mark.asyncio
async def test_opus_4_5_sends_effort_beside_the_thinking_budget(
    model: str, reasoning_effort: ReasoningEffort, expected_effort: str
) -> None:
    with mock_anthropic_provider() as mock_anthropic:
        provider = AnthropicProvider(api_key="test-api-key")
        await provider._acompletion(
            CompletionParams(
                model_id=model,
                messages=[{"role": "user", "content": "Hello"}],
                reasoning_effort=reasoning_effort,
                max_tokens=64000,
            )
        )

        call_kwargs = mock_anthropic.return_value.messages.create.call_args.kwargs
        assert call_kwargs["thinking"]["type"] == "enabled"
        assert call_kwargs["output_config"] == {"effort": expected_effort}


@pytest.mark.asyncio
async def test_budget_thinking_stays_below_max_tokens() -> None:
    with mock_anthropic_provider() as mock_anthropic:
        provider = AnthropicProvider(api_key="test-api-key")
        await provider._acompletion(
            CompletionParams(
                model_id="claude-haiku-4-5",
                messages=[{"role": "user", "content": "Hello"}],
                reasoning_effort="high",
            )
        )

        call_kwargs = mock_anthropic.return_value.messages.create.call_args.kwargs
        assert call_kwargs["max_tokens"] == DEFAULT_MAX_TOKENS
        assert call_kwargs["thinking"] == {"type": "enabled", "budget_tokens": DEFAULT_MAX_TOKENS - 1024}


@pytest.mark.asyncio
async def test_budget_thinking_with_too_small_max_tokens_raises() -> None:
    with mock_anthropic_provider():
        provider = AnthropicProvider(api_key="test-api-key")
        with pytest.raises(UnsupportedParameterError, match="reasoning_effort with max_tokens below 2048"):
            await provider._acompletion(
                CompletionParams(
                    model_id="claude-haiku-4-5",
                    messages=[{"role": "user", "content": "Hello"}],
                    reasoning_effort="low",
                    max_tokens=2000,
                )
            )


@pytest.mark.parametrize("model", ["claude-opus-4-6", "claude-sonnet-4-6", "claude-opus-4-7", "claude-sonnet-5"])
@pytest.mark.asyncio
async def test_reasoning_effort_uses_adaptive_thinking_on_newer_models(model: str) -> None:
    with mock_anthropic_provider() as mock_anthropic:
        provider = AnthropicProvider(api_key="test-api-key")
        await provider._acompletion(
            CompletionParams(model_id=model, messages=[{"role": "user", "content": "Hello"}], reasoning_effort="low")
        )

        call_kwargs = mock_anthropic.return_value.messages.create.call_args.kwargs
        assert call_kwargs["thinking"] == {"type": "adaptive"}
        assert call_kwargs["output_config"] == {"effort": "low"}


@pytest.mark.asyncio
async def test_completion_with_images() -> None:
    api_key = "test-api-key"
    model = "model-id"

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Some question about these images."},
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,qwertyuiopasdfghjklzxcvbnm"}},
            ],
        }
    ]

    with mock_anthropic_provider() as mock_anthropic:
        provider = AnthropicProvider(api_key=api_key)
        await provider._acompletion(CompletionParams(model_id=model, messages=messages))

        mock_anthropic.return_value.messages.create.assert_called_once_with(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Some question about these images."},
                        {"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": "qwertyuiopasdfghjklzxcvbnm",
                            },
                        },
                    ],
                }
            ],
            max_tokens=DEFAULT_MAX_TOKENS,
        )


@pytest.mark.asyncio
async def test_completion_with_pdf() -> None:
    api_key = "test-api-key"
    model = "model-id"

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is in this PDF?"},
                {
                    "type": "file",
                    "file": {
                        "filename": "document.pdf",
                        "file_data": "data:application/pdf;base64,JVBERi0xLjQKdGVzdA==",
                    },
                },
            ],
        }
    ]

    with mock_anthropic_provider() as mock_anthropic:
        provider = AnthropicProvider(api_key=api_key)
        await provider._acompletion(CompletionParams(model_id=model, messages=messages))

        mock_anthropic.return_value.messages.create.assert_called_once_with(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is in this PDF?"},
                        {
                            "type": "document",
                            "source": {
                                "type": "base64",
                                "media_type": "application/pdf",
                                "data": "JVBERi0xLjQKdGVzdA==",
                            },
                        },
                    ],
                }
            ],
            max_tokens=DEFAULT_MAX_TOKENS,
        )


@pytest.mark.asyncio
async def test_completion_with_pdf_url() -> None:
    api_key = "test-api-key"
    model = "model-id"

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Summarize this PDF."},
                {
                    "type": "file",
                    "file": {
                        "filename": "report.pdf",
                        "file_data": "https://example.com/report.pdf",
                    },
                },
            ],
        }
    ]

    with mock_anthropic_provider() as mock_anthropic:
        provider = AnthropicProvider(api_key=api_key)
        await provider._acompletion(CompletionParams(model_id=model, messages=messages))

        mock_anthropic.return_value.messages.create.assert_called_once_with(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Summarize this PDF."},
                        {
                            "type": "document",
                            "source": {"type": "url", "url": "https://example.com/report.pdf"},
                        },
                    ],
                }
            ],
            max_tokens=DEFAULT_MAX_TOKENS,
        )


@pytest.mark.asyncio
async def test_completion_with_parallel_tool_calls() -> None:
    """Test that parallel tool calls are correctly converted to Anthropic format.

    When an assistant message contains multiple tool calls and their results
    come in consecutive tool messages, each tool result should correctly
    reference its corresponding tool_use_id from the tool message's tool_call_id field.
    """
    api_key = "test-api-key"
    model = "model-id"

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Call first and second tool."},
        {
            "content": "",
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "toolu_014vbRyMX81AhxfBMNYRma3A",
                    "function": {"arguments": "{}", "name": "first_tool"},
                    "type": "function",
                },
                {
                    "id": "toolu_01WhTsYUFmDbsbSZbs9WDciT",
                    "function": {"arguments": '{"query": "test"}', "name": "second_tool"},
                    "type": "function",
                },
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "toolu_014vbRyMX81AhxfBMNYRma3A",
            "content": "First Result",
            "name": "first_tool",
        },
        {
            "role": "tool",
            "tool_call_id": "toolu_01WhTsYUFmDbsbSZbs9WDciT",
            "content": "Second Result",
            "name": "second_tool",
        },
    ]

    with mock_anthropic_provider() as mock_anthropic:
        provider = AnthropicProvider(api_key=api_key)
        await provider._acompletion(CompletionParams(model_id=model, messages=messages))

        mock_anthropic.return_value.messages.create.assert_called_once_with(
            model=model,
            messages=[
                {"role": "user", "content": "Call first and second tool."},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "toolu_014vbRyMX81AhxfBMNYRma3A",
                            "name": "first_tool",
                            "input": {},
                        },
                        {
                            "type": "tool_use",
                            "id": "toolu_01WhTsYUFmDbsbSZbs9WDciT",
                            "name": "second_tool",
                            "input": {"query": "test"},
                        },
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_014vbRyMX81AhxfBMNYRma3A",
                            "content": "First Result",
                        },
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_01WhTsYUFmDbsbSZbs9WDciT",
                            "content": "Second Result",
                        },
                    ],
                },
            ],
            system="You are a helpful assistant.",
            max_tokens=DEFAULT_MAX_TOKENS,
        )


@pytest.mark.asyncio
async def test_completion_with_response_format_basemodel() -> None:
    class MySchema(BaseModel):
        city_name: str

    api_key = "test-api-key"
    model = "model-id"
    messages = [{"role": "user", "content": "Hello"}]

    with mock_anthropic_provider() as mock_anthropic:
        provider = AnthropicProvider(api_key=api_key)
        await provider._acompletion(CompletionParams(model_id=model, messages=messages, response_format=MySchema))

        call_kwargs = mock_anthropic.return_value.messages.create.call_args[1]
        expected_schema = transform_schema(MySchema.model_json_schema())
        assert call_kwargs["output_config"] == {"format": {"type": "json_schema", "schema": expected_schema}}


@pytest.mark.asyncio
async def test_completion_with_response_format_and_reasoning_effort() -> None:
    class MySchema(BaseModel):
        city_name: str

    api_key = "test-api-key"
    model = "claude-opus-4-6"
    messages = [{"role": "user", "content": "Hello"}]

    with mock_anthropic_provider() as mock_anthropic:
        provider = AnthropicProvider(api_key=api_key)
        await provider._acompletion(
            CompletionParams(model_id=model, messages=messages, response_format=MySchema, reasoning_effort="medium")
        )

        call_kwargs = mock_anthropic.return_value.messages.create.call_args[1]
        expected_schema = transform_schema(MySchema.model_json_schema())
        assert call_kwargs["output_config"] == {
            "format": {"type": "json_schema", "schema": expected_schema},
            "effort": "medium",
        }
        assert call_kwargs["thinking"] == {"type": "adaptive"}


@pytest.mark.asyncio
async def test_completion_merges_reasoning_effort_without_mutating_output_config() -> None:
    output_config = {"format": {"type": "json_schema", "schema": {"type": "object"}}}

    with mock_anthropic_provider() as mock_anthropic:
        provider = AnthropicProvider(api_key="test-api-key")
        await provider._acompletion(
            CompletionParams(
                model_id="claude-opus-4-6",
                messages=[{"role": "user", "content": "Hello"}],
                reasoning_effort="medium",
            ),
            output_config=output_config,
        )

        call_kwargs = mock_anthropic.return_value.messages.create.call_args.kwargs
        assert call_kwargs["output_config"] == {
            "format": {"type": "json_schema", "schema": {"type": "object"}},
            "effort": "medium",
        }
        assert output_config == {"format": {"type": "json_schema", "schema": {"type": "object"}}}


@pytest.mark.asyncio
async def test_completion_with_response_format_dict_json_schema() -> None:
    api_key = "test-api-key"
    model = "model-id"
    messages = [{"role": "user", "content": "Hello"}]
    schema = {"type": "object", "properties": {"city_name": {"type": "string"}}, "required": ["city_name"]}
    response_format: dict[str, Any] = {
        "type": "json_schema",
        "json_schema": {"name": "MySchema", "schema": schema},
    }

    with mock_anthropic_provider() as mock_anthropic:
        provider = AnthropicProvider(api_key=api_key)
        await provider._acompletion(
            CompletionParams(model_id=model, messages=messages, response_format=response_format)
        )

        call_kwargs = mock_anthropic.return_value.messages.create.call_args[1]
        assert call_kwargs["output_config"] == {"format": {"type": "json_schema", "schema": transform_schema(schema)}}


def test_convert_response_format_normalizes_type_arrays() -> None:
    schema = {
        "type": "object",
        "properties": {
            "code": {"type": "string"},
            "answer": {"type": ["string", "null"]},
        },
        "required": ["code", "answer"],
        "additionalProperties": False,
    }

    result = _convert_response_format(
        {"type": "json_schema", "json_schema": {"name": "CodeStep", "schema": schema}},
        "anthropic",
    )

    assert result["format"]["schema"]["properties"]["answer"] == {"anyOf": [{"type": "string"}, {"type": "null"}]}


def test_normalize_anthropic_type_arrays_separates_composition_keywords() -> None:
    schema = {
        "type": ["string", "null"],
        "anyOf": [{"type": "string", "maxLength": 20}, {"type": "null"}],
    }

    result = _normalize_anthropic_type_arrays(schema)

    assert result == {
        "allOf": [
            {"anyOf": [{"type": "string"}, {"type": "null"}]},
            {"anyOf": [{"type": "string", "maxLength": 20}, {"type": "null"}]},
        ]
    }


@pytest.mark.parametrize(
    ("composition_keyword", "transformed_keyword"),
    [("anyOf", "anyOf"), ("oneOf", "anyOf"), ("allOf", "allOf")],
)
def test_convert_response_format_keeps_type_arrays_separate_from_composition(
    composition_keyword: str,
    transformed_keyword: str,
) -> None:
    variants = [{"type": "string"}, {"type": "integer"}]
    schema = {"type": ["string", "null"], composition_keyword: variants}

    result = _convert_response_format(
        {"type": "json_schema", "json_schema": {"name": "Composed", "schema": schema}},
        "anthropic",
    )

    assert result["format"]["schema"] == {
        "allOf": [
            {"anyOf": [{"type": "string"}, {"type": "null"}]},
            {transformed_keyword: variants},
        ]
    }


@pytest.mark.parametrize("composition_keyword", ["anyOf", "oneOf", "allOf"])
def test_convert_response_format_rejects_type_array_composition_with_ref(composition_keyword: str) -> None:
    schema = {
        "$defs": {"Value": {"type": "string"}},
        "type": ["string", "null"],
        composition_keyword: [{"$ref": "#/$defs/Value"}],
    }
    response_format = {"type": "json_schema", "json_schema": {"name": "Composed", "schema": schema}}

    with pytest.raises(
        ValueError,
        match=r"Anthropic structured outputs do not support combining type arrays with composition constraints containing \$ref",
    ):
        _convert_response_format(response_format, "anthropic")


@pytest.mark.parametrize(
    "schema_with_ref",
    [
        {"properties": {"value": {"$ref": "#/$defs/Value"}}},
        {"items": [{"$ref": "#/$defs/Value"}]},
        {"not": {"$ref": "#/$defs/Value"}},
    ],
)
def test_normalize_anthropic_type_arrays_rejects_nested_composition_refs(schema_with_ref: dict[str, Any]) -> None:
    schema = {"type": ["object", "null"], "anyOf": [schema_with_ref]}

    with pytest.raises(ValueError, match=r"composition constraints containing \$ref"):
        _normalize_anthropic_type_arrays(schema)


def test_normalize_anthropic_type_arrays_ignores_refs_in_instance_values_and_property_names() -> None:
    composition_schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {"$ref": {"type": "string"}},
        "const": {"$ref": "literal const"},
        "default": {"$ref": "literal default"},
        "examples": [{"$ref": "literal example"}],
        "enum": [{"$ref": "literal enum"}],
    }
    schema = {"type": ["object", "null"], "anyOf": [composition_schema]}

    normalized = _normalize_anthropic_type_arrays(schema)

    assert normalized["allOf"][1] == {"anyOf": [composition_schema]}


def test_normalize_anthropic_type_arrays_keeps_nested_nullable_objects_linear() -> None:
    schema: dict[str, Any] = {"type": "string"}
    for _ in range(16):
        schema = {
            "type": ["object", "null"],
            "properties": {"child": schema},
            "required": ["child"],
            "description": "Nullable node",
        }

    normalized = _normalize_anthropic_type_arrays(schema)

    assert len(json.dumps(normalized)) < len(json.dumps(schema)) * 3
    assert normalized["description"] == "Nullable node"
    assert normalized["anyOf"][1] == {"type": "null"}
    assert "properties" in normalized["anyOf"][0]


def test_convert_response_format_rejects_legacy_definitions() -> None:
    schema = {
        "type": ["object", "null"],
        "definitions": {"Value": {"type": "string"}},
        "properties": {"value": {"$ref": "#/definitions/Value"}},
    }
    response_format = {"type": "json_schema", "json_schema": {"name": "LegacyDefinitions", "schema": schema}}

    expected_error = (
        "The Anthropic SDK schema transformer does not support legacy 'definitions'; "
        "use '$defs' and update '#/definitions/...' references to '#/$defs/...'"
    )
    with pytest.raises(ValueError, match=rf"^{re.escape(expected_error)}$"):
        _convert_response_format(response_format, "anthropic")


def test_convert_response_format_accepts_defs() -> None:
    schema = {
        "$defs": {"Value": {"type": "string"}},
        "type": "object",
        "properties": {"value": {"$ref": "#/$defs/Value"}},
        "required": ["value"],
    }

    result = _convert_response_format(
        {"type": "json_schema", "json_schema": {"name": "ModernDefinitions", "schema": schema}},
        "anthropic",
    )

    assert result["format"]["schema"] == {
        "$defs": {"Value": {"type": "string"}},
        "type": "object",
        "properties": {"value": {"$ref": "#/$defs/Value"}},
        "additionalProperties": False,
        "required": ["value"],
    }


def test_normalize_anthropic_type_arrays_preserves_instance_values() -> None:
    schema = {
        "type": "object",
        "examples": [{"type": []}],
        "default": {"type": ["string", "null"], "definitions": {}},
        "const": {"type": ["integer", "null"]},
        "enum": [{"type": []}, {"type": ["number", "null"]}],
    }

    assert _normalize_anthropic_type_arrays(schema) == schema


def test_normalize_anthropic_type_arrays_recurses_only_through_subschemas() -> None:
    schema = {
        "$defs": {"optionalName": {"type": ["string", "null"]}},
        "allOf": [{"properties": {"count": {"type": ["integer", "null"]}}}],
        "items": {"type": ["boolean", "null"]},
    }

    assert _normalize_anthropic_type_arrays(schema) == {
        "$defs": {"optionalName": {"anyOf": [{"type": "string"}, {"type": "null"}]}},
        "allOf": [
            {
                "properties": {
                    "count": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                }
            }
        ],
        "items": {"anyOf": [{"type": "boolean"}, {"type": "null"}]},
    }


@pytest.mark.parametrize(
    ("type_schema", "error"),
    [
        ({"type": []}, "at least one string type"),
        ({"type": ["string", 1]}, "at least one string type"),
    ],
)
def test_convert_response_format_rejects_invalid_type_arrays(type_schema: dict[str, Any], error: str) -> None:
    response_format = {"type": "json_schema", "json_schema": {"name": "Invalid", "schema": type_schema}}

    with pytest.raises(ValueError, match=error):
        _convert_response_format(response_format, "anthropic")


@pytest.mark.asyncio
async def test_completion_with_response_format_dict_json_object_raises() -> None:
    api_key = "test-api-key"
    model = "model-id"
    messages = [{"role": "user", "content": "Hello"}]

    provider = AnthropicProvider(api_key=api_key)

    with pytest.raises(UnsupportedParameterError, match="json_object"):
        await provider._acompletion(
            CompletionParams(
                model_id=model,
                messages=messages,
                response_format={"type": "json_object"},
            )
        )


@pytest.mark.asyncio
async def test_stream_with_response_format_passes_output_config() -> None:
    api_key = "test-api-key"
    model = "model-id"
    messages = [{"role": "user", "content": "Hello"}]
    schema = {"type": "object", "properties": {"city_name": {"type": "string"}}, "required": ["city_name"]}
    response_format: dict[str, Any] = {
        "type": "json_schema",
        "json_schema": {"name": "Foo", "schema": schema},
    }

    async def stopped_events() -> AsyncIterator[Any]:
        yield MessageStopEvent(type="message_stop")

    @asynccontextmanager
    async def stopped_stream() -> AsyncIterator[AsyncIterator[Any]]:
        yield stopped_events()

    with mock_anthropic_provider() as mock_anthropic:
        mock_anthropic.return_value.messages.stream = Mock(return_value=stopped_stream())
        provider = AnthropicProvider(api_key=api_key)
        stream = cast(
            "AsyncIterator[Any]",
            await provider._acompletion(
                CompletionParams(
                    model_id=model,
                    messages=messages,
                    response_format=response_format,
                    stream=True,
                )
            ),
        )

        async for _ in stream:
            pass

        expected_output_config = {"format": {"type": "json_schema", "schema": transform_schema(schema)}}
        mock_anthropic.return_value.messages.stream.assert_called_once()
        call_kwargs = mock_anthropic.return_value.messages.stream.call_args.kwargs
        assert call_kwargs["model"] == model
        assert call_kwargs["messages"] == messages
        assert call_kwargs["max_tokens"] == DEFAULT_MAX_TOKENS
        assert call_kwargs["output_config"] == expected_output_config


@pytest.mark.asyncio
async def test_completion_with_response_format_dict_unknown_type_raises() -> None:
    api_key = "test-api-key"
    model = "model-id"
    messages = [{"role": "user", "content": "Hello"}]

    provider = AnthropicProvider(api_key=api_key)

    with pytest.raises(ValueError, match="Unsupported response_format type"):
        await provider._acompletion(
            CompletionParams(
                model_id=model,
                messages=messages,
                response_format={"type": "unknown"},
            )
        )


def test_convert_response_format_dataclass() -> None:
    @dataclasses.dataclass
    class CityResponse:
        city_name: str

    result = _convert_response_format(CityResponse, "anthropic")
    assert "format" in result
    assert result["format"]["type"] == "json_schema"
    assert "schema" in result["format"]
    schema = result["format"]["schema"]
    assert "city_name" in schema["properties"]


def test_convert_response_format_non_dict_non_basemodel_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported response_format"):
        _convert_response_format("invalid", "anthropic")  # type: ignore[arg-type]


def test_convert_response_includes_cache_tokens_in_usage() -> None:
    """Test that prompt caching tokens are correctly included in usage calculation.

    When Anthropic returns cache_read_input_tokens or cache_creation_input_tokens,
    these should be added to prompt_tokens and total_tokens for accurate reporting.
    See: https://github.com/mozilla-ai/any-llm/issues/622
    """
    from any_llm.providers.anthropic.utils import _convert_response

    mock_response = MagicMock()
    mock_response.id = "msg_123"
    mock_response.model = "claude-3-haiku"
    mock_response.stop_reason = "end_turn"
    mock_response.content = [MagicMock(type="text", text="Hello!")]
    mock_response.created_at = datetime.now(UTC)

    mock_response.usage = Usage(
        input_tokens=3,
        output_tokens=122,
        cache_read_input_tokens=13332,
        cache_creation_input_tokens=0,
        cache_creation=None,
    )

    result = _convert_response(mock_response)

    expected_prompt_tokens = 3 + 13332 + 0
    expected_total_tokens = expected_prompt_tokens + 122

    assert result.usage is not None
    assert result.usage.prompt_tokens == expected_prompt_tokens
    assert result.usage.completion_tokens == 122
    assert result.usage.total_tokens == expected_total_tokens
    assert result.usage.prompt_tokens_details is not None
    assert result.usage.prompt_tokens_details.cached_tokens == 13332
    assert result.usage.prompt_tokens_details.cache_write_tokens == 0


def test_convert_response_includes_cache_creation_tokens() -> None:
    """Test that cache_creation_input_tokens are included in usage when writing to cache."""
    from any_llm.providers.anthropic.utils import _convert_response

    mock_response = MagicMock()
    mock_response.id = "msg_123"
    mock_response.model = "claude-3-haiku"
    mock_response.stop_reason = "end_turn"
    mock_response.content = [MagicMock(type="text", text="Hello!")]
    mock_response.created_at = datetime.now(UTC)

    mock_response.usage = Usage(
        input_tokens=3,
        output_tokens=122,
        cache_read_input_tokens=0,
        cache_creation_input_tokens=13332,
        cache_creation=CacheCreation(
            ephemeral_5m_input_tokens=12000,
            ephemeral_1h_input_tokens=1332,
        ),
    )

    result = _convert_response(mock_response)

    expected_prompt_tokens = 3 + 0 + 13332
    expected_total_tokens = expected_prompt_tokens + 122

    assert result.usage is not None
    assert result.usage.prompt_tokens == expected_prompt_tokens
    assert result.usage.total_tokens == expected_total_tokens
    assert result.usage.prompt_tokens_details is not None
    assert result.usage.prompt_tokens_details.cached_tokens == 0
    assert result.usage.prompt_tokens_details.cache_write_tokens == 13332
    ttl = result.usage.prompt_tokens_details.cache_creation_token_details
    assert ttl is not None
    assert ttl.ephemeral_5m_input_tokens == 12000
    assert ttl.ephemeral_1h_input_tokens == 1332


def test_convert_response_without_cache_tokens() -> None:
    """Test that usage is correct when no cache tokens are present."""
    from any_llm.providers.anthropic.utils import _convert_response

    mock_response = MagicMock()
    mock_response.id = "msg_123"
    mock_response.model = "claude-3-haiku"
    mock_response.stop_reason = "end_turn"
    mock_response.content = [MagicMock(type="text", text="Hello!")]
    mock_response.created_at = datetime.now(UTC)

    mock_response.usage = Usage(
        input_tokens=100,
        output_tokens=50,
        cache_read_input_tokens=None,
        cache_creation_input_tokens=None,
        cache_creation=None,
    )

    result = _convert_response(mock_response)

    assert result.usage is not None
    assert result.usage.prompt_tokens == 100
    assert result.usage.completion_tokens == 50
    assert result.usage.total_tokens == 150
    assert result.usage.prompt_tokens_details is None


def test_convert_response_preserves_zero_cache_read_tokens() -> None:
    """An explicit zero cache read remains distinguishable from an absent meter."""
    mock_response = MagicMock()
    mock_response.id = "msg_zero-read"
    mock_response.model = "claude-3-haiku"
    mock_response.stop_reason = "end_turn"
    mock_response.content = [MagicMock(type="text", text="Hello!")]
    mock_response.created_at = datetime.now(UTC)
    mock_response.usage = Usage(
        input_tokens=3,
        output_tokens=1,
        cache_read_input_tokens=0,
        cache_creation_input_tokens=None,
        cache_creation=None,
    )

    result = _convert_response(mock_response)

    assert result.usage is not None
    assert result.usage.prompt_tokens_details is not None
    assert result.usage.prompt_tokens_details.cached_tokens == 0


def test_convert_response_maps_server_tool_usage() -> None:
    mock_response = MagicMock()
    mock_response.id = "msg_search"
    mock_response.model = "claude-3-haiku"
    mock_response.stop_reason = "end_turn"
    mock_response.content = [MagicMock(type="text", text="Found it.")]
    mock_response.usage = Usage(
        input_tokens=3,
        output_tokens=1,
        server_tool_use=ServerToolUsage(web_search_requests=3, web_fetch_requests=1),
    )

    result = _convert_response(mock_response)

    assert result.usage is not None
    assert result.usage.server_tool_use is not None
    assert result.usage.server_tool_use.web_search_requests == 3


def test_convert_response_omits_server_tool_usage_when_absent() -> None:
    mock_response = MagicMock()
    mock_response.id = "msg_plain"
    mock_response.model = "claude-3-haiku"
    mock_response.stop_reason = "end_turn"
    mock_response.content = [MagicMock(type="text", text="Hello!")]
    mock_response.usage = Usage(input_tokens=3, output_tokens=1)

    result = _convert_response(mock_response)

    assert result.usage is not None
    assert result.usage.server_tool_use is None


def test_streaming_chunk_maps_server_tool_usage() -> None:
    chunk = MessageStopEvent(type="message_stop")
    chunk.message = MagicMock(  # type: ignore[attr-defined]
        usage=Usage(
            input_tokens=3,
            output_tokens=1,
            server_tool_use=ServerToolUsage(web_search_requests=2, web_fetch_requests=0),
        )
    )

    result = _create_openai_chunk_from_anthropic_chunk(chunk, "claude-3-haiku")

    assert result.usage is not None
    assert result.usage.server_tool_use is not None
    assert result.usage.server_tool_use.web_search_requests == 2


def test_streaming_chunk_includes_cache_tokens_in_usage() -> None:
    """Test that streaming chunks correctly include cache tokens in usage."""
    from anthropic.types import MessageStopEvent, Usage

    from any_llm.providers.anthropic.utils import _create_openai_chunk_from_anthropic_chunk

    usage = Usage(
        input_tokens=3,
        output_tokens=159,
        cache_read_input_tokens=13332,
        cache_creation_input_tokens=0,
    )

    mock_message = MagicMock()
    mock_message.usage = usage

    chunk = MessageStopEvent(type="message_stop")
    chunk.message = mock_message  # type: ignore[attr-defined]

    result = _create_openai_chunk_from_anthropic_chunk(chunk, "claude-3-haiku")

    expected_prompt_tokens = 3 + 13332 + 0
    expected_total_tokens = expected_prompt_tokens + 159

    assert result.usage is not None
    assert result.usage.prompt_tokens == expected_prompt_tokens
    assert result.usage.completion_tokens == 159
    assert result.usage.total_tokens == expected_total_tokens
    assert result.usage.prompt_tokens_details is not None
    assert result.usage.prompt_tokens_details.cached_tokens == 13332
    assert result.usage.prompt_tokens_details.cache_write_tokens == 0
    assert result.choices == []


def test_streaming_chunk_includes_cache_creation_tokens_in_usage() -> None:
    usage = Usage(
        input_tokens=3,
        output_tokens=5,
        cache_read_input_tokens=None,
        cache_creation_input_tokens=12,
        cache_creation=CacheCreation(ephemeral_5m_input_tokens=7, ephemeral_1h_input_tokens=5),
    )
    message = MagicMock(usage=usage)
    chunk = MessageStopEvent(type="message_stop")
    chunk.message = message  # type: ignore[attr-defined]

    result = _create_openai_chunk_from_anthropic_chunk(chunk, "claude-3-haiku")

    assert result.usage is not None
    assert result.usage.prompt_tokens == 15
    assert result.usage.prompt_tokens_details is not None
    assert result.usage.prompt_tokens_details.cached_tokens is None
    assert result.usage.prompt_tokens_details.cache_write_tokens == 12
    ttl = result.usage.prompt_tokens_details.cache_creation_token_details
    assert ttl is not None
    assert ttl.ephemeral_5m_input_tokens == 7
    assert ttl.ephemeral_1h_input_tokens == 5
    assert "cache_creation_input_tokens" not in result.usage.model_dump()


@pytest.mark.asyncio
async def test_completion_strips_openai_specific_fields() -> None:
    """Test that OpenAI-specific fields like 'refusal' are stripped from messages.

    OpenAI responses include fields like 'refusal', 'audio', 'annotations' etc.
    that are not part of Anthropic's API schema. When these messages are forwarded
    to Anthropic, these extra fields must be removed to avoid 400 errors.
    See: messages.X.refusal: Extra inputs are not permitted
    """
    api_key = "test-api-key"
    model = "model-id"
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "Hello"},
        {
            "role": "assistant",
            "content": "I can help with that.",
            "refusal": None,
            "audio": None,
            "function_call": None,
            "annotations": [],
        },
        {"role": "user", "content": "Thanks"},
    ]

    with mock_anthropic_provider() as mock_anthropic:
        provider = AnthropicProvider(api_key=api_key)
        await provider._acompletion(CompletionParams(model_id=model, messages=messages))

        mock_anthropic.return_value.messages.create.assert_called_once_with(
            model=model,
            messages=[
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "I can help with that."},
                {"role": "user", "content": "Thanks"},
            ],
            max_tokens=DEFAULT_MAX_TOKENS,
        )


def test_streaming_chunk_without_cache_tokens() -> None:
    """Test that streaming chunks work correctly without cache tokens."""
    from anthropic.types import MessageStopEvent, Usage

    from any_llm.providers.anthropic.utils import _create_openai_chunk_from_anthropic_chunk

    usage = Usage(
        input_tokens=100,
        output_tokens=50,
        cache_read_input_tokens=None,
        cache_creation_input_tokens=None,
    )

    mock_message = MagicMock()
    mock_message.usage = usage

    chunk = MessageStopEvent(type="message_stop")
    chunk.message = mock_message  # type: ignore[attr-defined]

    result = _create_openai_chunk_from_anthropic_chunk(chunk, "claude-3-haiku")

    assert result.usage is not None
    assert result.usage.prompt_tokens == 100
    assert result.usage.completion_tokens == 50
    assert result.usage.total_tokens == 150
    assert result.usage.prompt_tokens_details is None
    assert result.choices == []


def test_streaming_tool_chunks_preserve_parallel_tool_index() -> None:
    from anthropic.types import ContentBlockDeltaEvent, ContentBlockStartEvent, InputJSONDelta, ToolUseBlock

    from any_llm.providers.anthropic.utils import _create_openai_chunk_from_anthropic_chunk

    open_blocks: dict[int, _StreamBlockState] = {}
    start_chunk = ContentBlockStartEvent(
        type="content_block_start",
        index=1,
        content_block=ToolUseBlock(type="tool_use", id="toolu_456", name="get_weather", input={}),
    )
    start_result = _create_openai_chunk_from_anthropic_chunk(start_chunk, "claude-3-haiku", open_blocks)

    assert start_result.choices[0].delta.tool_calls is not None
    assert start_result.choices[0].delta.tool_calls[0].index == 1
    assert start_result.choices[0].delta.tool_calls[0].id == "toolu_456"
    assert start_result.choices[0].delta.tool_calls[0].function is not None
    assert start_result.choices[0].delta.tool_calls[0].function.name == "get_weather"

    delta_chunk = ContentBlockDeltaEvent(
        type="content_block_delta",
        index=1,
        delta=InputJSONDelta(type="input_json_delta", partial_json='{"city":"Rome"}'),
    )
    delta_result = _create_openai_chunk_from_anthropic_chunk(delta_chunk, "claude-3-haiku", open_blocks)

    assert delta_result.choices[0].delta.tool_calls is not None
    assert delta_result.choices[0].delta.tool_calls[0].index == 1
    assert delta_result.choices[0].delta.tool_calls[0].function is not None
    assert delta_result.choices[0].delta.tool_calls[0].function.arguments == '{"city":"Rome"}'


@pytest.mark.parametrize(
    "tool_name",
    [
        "web_search",
        "web_fetch",
        "code_execution",
        "bash_code_execution",
        "text_editor_code_execution",
        "tool_search_tool_regex",
        "tool_search_tool_bm25",
    ],
)
def test_streaming_server_tool_use_is_emitted_whole_on_stop(
    tool_name: Literal[
        "web_search",
        "web_fetch",
        "code_execution",
        "bash_code_execution",
        "text_editor_code_execution",
        "tool_search_tool_regex",
        "tool_search_tool_bm25",
    ],
) -> None:
    from anthropic.types import InputJSONDelta, ServerToolUseBlock

    open_blocks: dict[int, _StreamBlockState] = {}
    events: list[RawMessageStreamEvent] = [
        ContentBlockStartEvent(
            type="content_block_start",
            index=0,
            content_block=ServerToolUseBlock(type="server_tool_use", id="srvtoolu_1", name=tool_name, input={}),
        ),
        ContentBlockDeltaEvent(
            type="content_block_delta",
            index=0,
            delta=InputJSONDelta(type="input_json_delta", partial_json='{"query":'),
        ),
        ContentBlockDeltaEvent(
            type="content_block_delta",
            index=0,
            delta=InputJSONDelta(type="input_json_delta", partial_json='"any-llm"}'),
        ),
        ContentBlockStopEvent(type="content_block_stop", index=0),
    ]

    deltas = [
        _create_openai_chunk_from_anthropic_chunk(event, "claude-3-haiku", open_blocks).choices[0].delta
        for event in events
    ]

    assert all(delta.tool_calls is None for delta in deltas)
    assert all(delta.extra_content is None for delta in deltas[:-1])
    assert deltas[-1].extra_content == {
        "anthropic": {
            "content_blocks": [
                {"type": "server_tool_use", "id": "srvtoolu_1", "name": tool_name, "input": {"query": "any-llm"}}
            ]
        }
    }
    assert open_blocks == {}


def test_streaming_server_tool_result_is_emitted_whole_on_stop() -> None:
    from anthropic.types import WebSearchToolResultBlock, WebSearchToolResultError

    open_blocks: dict[int, _StreamBlockState] = {}
    result_block = WebSearchToolResultBlock(
        type="web_search_tool_result",
        tool_use_id="srvtoolu_1",
        content=WebSearchToolResultError(type="web_search_tool_result_error", error_code="max_uses_exceeded"),
    )
    start = ContentBlockStartEvent(type="content_block_start", index=1, content_block=result_block)
    stop = ContentBlockStopEvent(type="content_block_stop", index=1)

    start_delta = _create_openai_chunk_from_anthropic_chunk(start, "claude-3-haiku", open_blocks).choices[0].delta
    stop_delta = _create_openai_chunk_from_anthropic_chunk(stop, "claude-3-haiku", open_blocks).choices[0].delta

    assert start_delta.extra_content is None
    assert stop_delta.extra_content == {
        "anthropic": {"content_blocks": [result_block.model_dump(mode="json", exclude_none=True)]}
    }


def test_streaming_server_tool_use_keeps_start_input_when_streamed_input_is_not_json() -> None:
    from anthropic.types import InputJSONDelta, ServerToolUseBlock, TextDelta

    open_blocks: dict[int, _StreamBlockState] = {}
    events: list[RawMessageStreamEvent] = [
        ContentBlockStartEvent(
            type="content_block_start",
            index=0,
            content_block=ServerToolUseBlock(type="server_tool_use", id="srvtoolu_1", name="web_search", input={}),
        ),
        ContentBlockDeltaEvent(
            type="content_block_delta",
            index=0,
            delta=InputJSONDelta(type="input_json_delta", partial_json='{"query":'),
        ),
        ContentBlockDeltaEvent(type="content_block_delta", index=0, delta=TextDelta(type="text_delta", text="ignored")),
        ContentBlockStopEvent(type="content_block_stop", index=0),
    ]

    deltas = [
        _create_openai_chunk_from_anthropic_chunk(event, "claude-3-haiku", open_blocks).choices[0].delta
        for event in events
    ]

    assert all(delta.content is None for delta in deltas[1:])
    assert deltas[-1].extra_content == {
        "anthropic": {
            "content_blocks": [{"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {}}]
        }
    }


def test_streaming_redacted_thinking_blocks_remain_hidden() -> None:
    from anthropic.types import RedactedThinkingBlock

    open_blocks: dict[int, _StreamBlockState] = {}
    events: list[RawMessageStreamEvent] = [
        ContentBlockStartEvent(
            type="content_block_start",
            index=0,
            content_block=RedactedThinkingBlock(type="redacted_thinking", data="encrypted"),
        ),
        ContentBlockStopEvent(type="content_block_stop", index=0),
    ]

    results = [_create_openai_chunk_from_anthropic_chunk(event, "claude-3-haiku", open_blocks) for event in events]

    assert all(result.choices[0].delta.content is None for result in results)
    assert all(result.choices[0].delta.reasoning is None for result in results)
    assert results[-1].choices[0].delta.extra_content == {
        "anthropic": {"thinking_blocks": [{"type": "redacted_thinking", "data": "encrypted"}]}
    }


def test_streaming_input_json_delta_without_start_event_is_not_a_tool_call() -> None:
    from anthropic.types import InputJSONDelta

    event = ContentBlockDeltaEvent(
        type="content_block_delta",
        index=0,
        delta=InputJSONDelta(type="input_json_delta", partial_json='{"query":"any-llm"}'),
    )

    delta = _create_openai_chunk_from_anthropic_chunk(event, "claude-3-haiku").choices[0].delta

    assert delta.tool_calls is None
    assert delta.extra_content is None


def test_streaming_thinking_signature_delta_sets_extra_content() -> None:
    """The encrypted thinking signature must be surfaced on the streaming delta's extra_content."""
    from anthropic.types import ContentBlockDeltaEvent, SignatureDelta

    from any_llm.providers.anthropic.utils import _create_openai_chunk_from_anthropic_chunk

    delta_chunk = ContentBlockDeltaEvent(
        type="content_block_delta",
        index=0,
        delta=SignatureDelta(type="signature_delta", signature="sig-12345"),
    )
    result = _create_openai_chunk_from_anthropic_chunk(delta_chunk, "claude-3-haiku")

    assert result.choices[0].delta.extra_content == {"anthropic": {"signature": "sig-12345"}}


def test_streaming_thinking_delta_does_not_set_extra_content() -> None:
    """A plain thinking_delta (no signature yet) should not set extra_content."""
    from anthropic.types import ContentBlockDeltaEvent, ThinkingDelta

    from any_llm.providers.anthropic.utils import _create_openai_chunk_from_anthropic_chunk

    delta_chunk = ContentBlockDeltaEvent(
        type="content_block_delta",
        index=0,
        delta=ThinkingDelta(type="thinking_delta", thinking="Let me think..."),
    )
    result = _create_openai_chunk_from_anthropic_chunk(delta_chunk, "claude-3-haiku")

    assert result.choices[0].delta.extra_content is None
    assert result.choices[0].delta.reasoning is not None
    assert result.choices[0].delta.reasoning.content == "Let me think..."


def test_non_streaming_response_preserves_multiple_tool_calls() -> None:
    from anthropic.types import Message, ToolUseBlock, Usage

    from any_llm.providers.anthropic.utils import _convert_response

    response = Message(
        id="msg_123",
        type="message",
        role="assistant",
        model="claude-3-haiku",
        stop_reason="tool_use",
        content=[
            ToolUseBlock(type="tool_use", id="toolu_1", name="get_weather", input={"city": "Rome"}),
            ToolUseBlock(type="tool_use", id="toolu_2", name="get_time", input={"timezone": "UTC"}),
        ],
        usage=Usage(input_tokens=10, output_tokens=5),
    )

    result = _convert_response(response)

    assert result.choices[0].finish_reason == "tool_calls"
    assert result.choices[0].message.tool_calls is not None
    assert len(result.choices[0].message.tool_calls) == 2
    assert result.choices[0].message.tool_calls[0].id == "toolu_1"
    assert isinstance(result.choices[0].message.tool_calls[0], ChatCompletionMessageFunctionToolCall)
    assert result.choices[0].message.tool_calls[0].function is not None
    assert result.choices[0].message.tool_calls[0].function.name == "get_weather"
    assert result.choices[0].message.tool_calls[1].id == "toolu_2"
    assert isinstance(result.choices[0].message.tool_calls[1], ChatCompletionMessageFunctionToolCall)
    assert result.choices[0].message.tool_calls[1].function is not None
    assert result.choices[0].message.tool_calls[1].function.name == "get_time"


@pytest.mark.parametrize("stop_reason", get_args(StopReason))
def test_non_streaming_response_maps_every_anthropic_stop_reason(stop_reason: StopReason) -> None:
    """Every stop reason the API can return needs an explicit OpenAI finish_reason.

    An unmapped one falls back to "stop", which tells callers the model answered normally
    when it actually refused or ran out of context.
    """
    from anthropic.types import Message, TextBlock, Usage

    from any_llm.providers.anthropic.utils import _convert_response

    expected_finish_reasons: dict[str, str] = {
        "end_turn": "stop",
        "stop_sequence": "stop",
        "pause_turn": "stop",
        "max_tokens": "length",
        "model_context_window_exceeded": "length",
        "tool_use": "tool_calls",
        "refusal": "content_filter",
    }
    # These raise instead of finishing: the reply must not be read as a result.
    expected_errors = {"schema_enforcement_failed"}
    assert stop_reason in expected_finish_reasons.keys() | expected_errors, (
        f"New Anthropic stop reason {stop_reason!r} needs a finish_reason mapping or an error."
    )

    # model_construct so that older SDKs, which do not type every reason, can build the message.
    response = Message.model_construct(
        id="msg_123",
        type="message",
        role="assistant",
        model="claude-3-haiku",
        stop_reason=stop_reason,
        content=[TextBlock(type="text", text="Hello")],
        usage=Usage(input_tokens=10, output_tokens=5),
    )

    if stop_reason in expected_errors:
        with pytest.raises(ProviderError, match="didn't match the schema") as raised:
            _convert_response(response)
        assert raised.value.code == stop_reason
        return

    result = _convert_response(response)

    assert result.choices[0].finish_reason == expected_finish_reasons[stop_reason]
    assert result.choices[0].message.refusal == (
        "Response blocked by Anthropic content filtering." if stop_reason == "refusal" else None
    )


def test_non_streaming_response_without_stop_reason_finishes_as_stop() -> None:
    """A response with no stop_reason at all still needs a valid finish_reason."""
    from anthropic.types import Message, TextBlock, Usage

    from any_llm.providers.anthropic.utils import _convert_response

    response = Message(
        id="msg_123",
        type="message",
        role="assistant",
        model="claude-3-haiku",
        stop_reason=None,
        content=[TextBlock(type="text", text="Hello")],
        usage=Usage(input_tokens=10, output_tokens=5),
    )

    result = _convert_response(response)

    assert result.choices[0].finish_reason == "stop"
    assert result.choices[0].message.refusal is None


@pytest.mark.parametrize(
    ("stop_reason", "expected_finish_reason", "expected_refusal"),
    [
        ("end_turn", "stop", None),
        ("max_tokens", "length", None),
        ("stop_sequence", "stop", None),
        ("pause_turn", "stop", None),
        ("tool_use", "tool_calls", None),
        ("model_context_window_exceeded", "length", None),
        ("refusal", "content_filter", "Response blocked by Anthropic content filtering."),
        (None, None, None),
    ],
)
def test_streaming_message_delta_preserves_terminal_reason(
    stop_reason: StopReason | None, expected_finish_reason: str | None, expected_refusal: str | None
) -> None:
    from anthropic.types import MessageDeltaEvent, MessageDeltaUsage
    from anthropic.types.raw_message_delta_event import Delta

    from any_llm.providers.anthropic.utils import _create_openai_chunk_from_anthropic_chunk

    chunk = MessageDeltaEvent(
        type="message_delta",
        delta=Delta(stop_reason=stop_reason, stop_sequence=None),
        usage=MessageDeltaUsage(output_tokens=5),
    )

    result = _create_openai_chunk_from_anthropic_chunk(chunk, "claude-sonnet-4-5")

    assert result.choices[0].finish_reason == expected_finish_reason
    assert result.choices[0].delta.refusal == expected_refusal


def test_non_streaming_refusal_preserves_stop_details() -> None:
    from anthropic.types import Message, RefusalStopDetails, TextBlock, Usage

    from any_llm.providers.anthropic.utils import _convert_response

    response = Message(
        id="msg_refusal",
        type="message",
        role="assistant",
        model="claude-sonnet-4-5",
        stop_reason="refusal",
        stop_details=RefusalStopDetails(type="refusal", category="bio", explanation="Request declined."),
        content=[TextBlock(type="text", text="Request declined.")],
        usage=Usage(input_tokens=10, output_tokens=5),
    )

    result = _convert_response(response)

    assert result.choices[0].message.extra_content == {
        "anthropic": {
            "stop_details": {
                "type": "refusal",
                "category": "bio",
                "explanation": "Request declined.",
            }
        }
    }


def test_streaming_refusal_preserves_stop_details() -> None:
    from anthropic.types import MessageDeltaEvent, MessageDeltaUsage, RefusalStopDetails
    from anthropic.types.raw_message_delta_event import Delta

    from any_llm.providers.anthropic.utils import _create_openai_chunk_from_anthropic_chunk

    chunk = MessageDeltaEvent(
        type="message_delta",
        delta=Delta(
            stop_reason="refusal",
            stop_sequence=None,
            stop_details=RefusalStopDetails(type="refusal", category="bio", explanation="Request declined."),
        ),
        usage=MessageDeltaUsage(output_tokens=5),
    )

    result = _create_openai_chunk_from_anthropic_chunk(chunk, "claude-sonnet-4-5")

    assert result.choices[0].delta.extra_content == {
        "anthropic": {
            "stop_details": {
                "type": "refusal",
                "category": "bio",
                "explanation": "Request declined.",
            }
        }
    }


@pytest.mark.parametrize(
    ("stop_reason", "expected_finish_reason"),
    [("end_turn", "stop"), ("tool_use", "tool_calls"), ("refusal", "content_filter")],
)
def test_stream_sequence_has_one_terminal_reason(stop_reason: StopReason, expected_finish_reason: str) -> None:
    events: list[RawMessageStreamEvent] = [
        ContentBlockStopEvent(type="content_block_stop", index=0),
        MessageDeltaEvent(
            type="message_delta",
            delta=Delta(stop_reason=stop_reason, stop_sequence=None),
            usage=MessageDeltaUsage(output_tokens=1),
        ),
        MessageStopEvent(type="message_stop"),
    ]

    results = [_create_openai_chunk_from_anthropic_chunk(event, "claude-sonnet-4-5") for event in events]

    assert [choice.finish_reason for result in results for choice in result.choices if choice.finish_reason] == [
        expected_finish_reason
    ]


def test_non_streaming_response_preserves_thinking_signature() -> None:
    """The encrypted thinking signature must be surfaced on the message's extra_content."""
    from anthropic.types import Message, ThinkingBlock, ToolUseBlock, Usage

    from any_llm.providers.anthropic.utils import _convert_response

    response = Message(
        id="msg_123",
        type="message",
        role="assistant",
        model="claude-3-haiku",
        stop_reason="tool_use",
        content=[
            ThinkingBlock(type="thinking", thinking="Let me reason...", signature="sig-12345"),
            ToolUseBlock(type="tool_use", id="toolu_1", name="get_weather", input={"city": "Rome"}),
        ],
        usage=Usage(input_tokens=10, output_tokens=5),
    )

    result = _convert_response(response)

    assert result.choices[0].message.reasoning is not None
    assert result.choices[0].message.reasoning.content == "Let me reason..."
    assert result.choices[0].message.extra_content == {
        "anthropic": {
            "signature": "sig-12345",
            "thinking_blocks": [{"type": "thinking", "thinking": "Let me reason...", "signature": "sig-12345"}],
        }
    }


def test_non_streaming_response_without_thinking_has_no_extra_content() -> None:
    from anthropic.types import Message, TextBlock, Usage

    from any_llm.providers.anthropic.utils import _convert_response

    response = Message(
        id="msg_123",
        type="message",
        role="assistant",
        model="claude-3-haiku",
        stop_reason="end_turn",
        content=[TextBlock(type="text", text="Hello")],
        usage=Usage(input_tokens=10, output_tokens=5),
    )

    result = _convert_response(response)

    assert result.choices[0].message.extra_content is None


def test_non_streaming_response_empty_thinking_signature_has_no_extra_content() -> None:
    """An empty (falsy) signature, e.g. display='omitted' before the signature streams in, should not be stored."""
    from anthropic.types import Message, ThinkingBlock, Usage

    from any_llm.providers.anthropic.utils import _convert_response

    response = Message(
        id="msg_123",
        type="message",
        role="assistant",
        model="claude-3-haiku",
        stop_reason="end_turn",
        content=[ThinkingBlock(type="thinking", thinking="", signature="")],
        usage=Usage(input_tokens=10, output_tokens=5),
    )

    result = _convert_response(response)

    assert result.choices[0].message.extra_content is None


def test_non_streaming_response_keeps_text_alongside_redacted_thinking() -> None:
    """Anthropic encrypts thinking its safety systems flag, and the block has no readable text.

    The response still carries the answer, so the conversion must skip the redacted block
    rather than failing the whole completion.
    """
    from anthropic.types import Message, RedactedThinkingBlock, TextBlock, Usage

    from any_llm.providers.anthropic.utils import _convert_response

    response = Message(
        id="msg_123",
        type="message",
        role="assistant",
        model="claude-3-haiku",
        stop_reason="end_turn",
        content=[
            RedactedThinkingBlock(type="redacted_thinking", data="EroBCkYIBBgCKkA"),
            TextBlock(type="text", text="Here is the answer."),
        ],
        usage=Usage(input_tokens=10, output_tokens=5),
    )

    result = _convert_response(response)

    assert result.choices[0].message.content == "Here is the answer."
    assert result.choices[0].message.reasoning is None
    assert result.choices[0].message.extra_content == {
        "anthropic": {"thinking_blocks": [{"type": "redacted_thinking", "data": "EroBCkYIBBgCKkA"}]}
    }


def test_non_streaming_response_keeps_visible_thinking_next_to_redacted_thinking() -> None:
    """A partially redacted turn keeps the readable thinking and its replayable signature."""
    from anthropic.types import Message, RedactedThinkingBlock, TextBlock, ThinkingBlock, Usage

    from any_llm.providers.anthropic.utils import _convert_response

    response = Message(
        id="msg_123",
        type="message",
        role="assistant",
        model="claude-3-haiku",
        stop_reason="end_turn",
        content=[
            ThinkingBlock(type="thinking", thinking="Let me reason...", signature="sig-12345"),
            RedactedThinkingBlock(type="redacted_thinking", data="EroBCkYIBBgCKkA"),
            TextBlock(type="text", text="Here is the answer."),
        ],
        usage=Usage(input_tokens=10, output_tokens=5),
    )

    result = _convert_response(response)

    assert result.choices[0].message.content == "Here is the answer."
    assert result.choices[0].message.reasoning is not None
    assert result.choices[0].message.reasoning.content == "Let me reason..."
    assert result.choices[0].message.extra_content == {
        "anthropic": {
            "signature": "sig-12345",
            "thinking_blocks": [
                {"type": "thinking", "thinking": "Let me reason...", "signature": "sig-12345"},
                {"type": "redacted_thinking", "data": "EroBCkYIBBgCKkA"},
            ],
        }
    }


def test_non_streaming_response_preserves_server_tool_blocks() -> None:
    """Provider-executed invocations and results remain available without becoming client tool calls."""
    from anthropic.types import (
        Message,
        ServerToolUseBlock,
        TextBlock,
        Usage,
        WebSearchToolResultBlock,
        WebSearchToolResultError,
    )

    from any_llm.providers.anthropic.utils import _convert_response

    response = Message(
        id="msg_123",
        type="message",
        role="assistant",
        model="claude-3-haiku",
        stop_reason="end_turn",
        content=[
            ServerToolUseBlock(type="server_tool_use", id="srvtoolu_1", name="web_search", input={"query": "any-llm"}),
            WebSearchToolResultBlock(
                type="web_search_tool_result",
                tool_use_id="srvtoolu_1",
                content=WebSearchToolResultError(type="web_search_tool_result_error", error_code="max_uses_exceeded"),
            ),
            TextBlock(type="text", text="Here is the answer."),
        ],
        usage=Usage(input_tokens=10, output_tokens=5),
    )

    result = _convert_response(response)

    assert result.choices[0].message.content == "Here is the answer."
    assert result.choices[0].message.tool_calls is None
    assert result.choices[0].message.extra_content == {
        "anthropic": {
            "content_blocks": [
                {
                    "type": "server_tool_use",
                    "id": "srvtoolu_1",
                    "name": "web_search",
                    "input": {"query": "any-llm"},
                },
                {
                    "type": "web_search_tool_result",
                    "tool_use_id": "srvtoolu_1",
                    "content": {
                        "type": "web_search_tool_result_error",
                        "error_code": "max_uses_exceeded",
                    },
                },
            ]
        }
    }


def test_convert_messages_replays_thinking_block_with_tool_call() -> None:
    """Anthropic requires the unmodified thinking block (with signature) to be replayed
    alongside the tool_use block when continuing a turn that used extended thinking."""
    from any_llm.providers.anthropic.utils import _convert_messages_for_anthropic

    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "What's the weather in Paris?"},
        {
            "role": "assistant",
            "content": None,
            "reasoning": "Let me check the weather tool.",
            "extra_content": {"anthropic": {"signature": "sig-12345"}},
            "tool_calls": [
                {
                    "id": "toolu_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "toolu_1", "content": '{"temp": "20C"}'},
    ]

    _, converted = _convert_messages_for_anthropic(messages)

    assistant_message = converted[1]
    assert assistant_message["role"] == "assistant"
    assert assistant_message["content"][0] == {
        "type": "thinking",
        "thinking": "Let me check the weather tool.",
        "signature": "sig-12345",
    }
    assert assistant_message["content"][1] == {
        "type": "tool_use",
        "id": "toolu_1",
        "name": "get_weather",
        "input": {"city": "Paris"},
    }


def _two_thinking_blocks_tool_turn() -> Message:
    """A Claude 5.5+ tool turn: reasoning, then a progress update in a thinking block of its own, then the call."""
    from anthropic.types import RedactedThinkingBlock, ThinkingBlock, ToolUseBlock

    return Message(
        id="msg_123",
        type="message",
        role="assistant",
        model="claude-sonnet-5-6",
        stop_reason="tool_use",
        content=[
            ThinkingBlock(type="thinking", thinking="", signature="sig-reasoning"),
            RedactedThinkingBlock(type="redacted_thinking", data="redacted-data"),
            ThinkingBlock(type="thinking", thinking="", signature="sig-progress-update"),
            ToolUseBlock(type="tool_use", id="toolu_1", name="get_weather", input={"city": "Paris"}),
        ],
        usage=Usage(input_tokens=10, output_tokens=5),
    )


_TWO_THINKING_BLOCKS_REPLAY = [
    {"type": "thinking", "thinking": "", "signature": "sig-reasoning"},
    {"type": "redacted_thinking", "data": "redacted-data"},
    {"type": "thinking", "thinking": "", "signature": "sig-progress-update"},
    {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Paris"}},
]


def _replayed_assistant_turn(message: Any) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "What's the weather in Paris?"},
        message.model_dump(exclude_none=True),
        {"role": "tool", "tool_call_id": "toolu_1", "content": "Sunny"},
    ]
    _, converted = _convert_messages_for_anthropic(messages)
    return cast("list[dict[str, Any]]", converted[1]["content"])


def test_convert_messages_replays_every_thinking_block_of_a_tool_turn() -> None:
    """Anthropic rejects a tool turn whose thinking blocks were merged or dropped, so all of them are replayed in order."""
    message = _convert_response(_two_thinking_blocks_tool_turn()).choices[0].message

    assert _replayed_assistant_turn(message) == _TWO_THINKING_BLOCKS_REPLAY


def test_streamed_tool_turn_replays_every_thinking_block() -> None:
    from anthropic.types import (
        InputJSONDelta,
        RedactedThinkingBlock,
        SignatureDelta,
        ThinkingBlock,
        ThinkingDelta,
        ToolUseBlock,
    )

    events: list[RawMessageStreamEvent] = []
    for index, signature in ((0, "sig-reasoning"), (2, "sig-progress-update")):
        events += [
            ContentBlockStartEvent(
                type="content_block_start",
                index=index,
                content_block=ThinkingBlock(type="thinking", thinking="", signature=""),
            ),
            ContentBlockDeltaEvent(
                type="content_block_delta", index=index, delta=ThinkingDelta(type="thinking_delta", thinking="")
            ),
            ContentBlockDeltaEvent(
                type="content_block_delta",
                index=index,
                delta=SignatureDelta(type="signature_delta", signature=signature),
            ),
            ContentBlockStopEvent(type="content_block_stop", index=index),
        ]
        if index == 0:
            events += [
                ContentBlockStartEvent(
                    type="content_block_start",
                    index=1,
                    content_block=RedactedThinkingBlock(type="redacted_thinking", data="redacted-data"),
                ),
                ContentBlockStopEvent(type="content_block_stop", index=1),
            ]
    events += [
        ContentBlockStartEvent(
            type="content_block_start",
            index=3,
            content_block=ToolUseBlock(type="tool_use", id="toolu_1", name="get_weather", input={}),
        ),
        ContentBlockDeltaEvent(
            type="content_block_delta",
            index=3,
            delta=InputJSONDelta(type="input_json_delta", partial_json='{"city": "Paris"}'),
        ),
        ContentBlockStopEvent(type="content_block_stop", index=3),
        MessageDeltaEvent(
            type="message_delta",
            delta=Delta(stop_reason="tool_use", stop_sequence=None),
            usage=MessageDeltaUsage(output_tokens=5),
        ),
    ]
    open_blocks: dict[int, _StreamBlockState] = {}
    chunks = [_create_openai_chunk_from_anthropic_chunk(event, "claude-sonnet-5-6", open_blocks) for event in events]

    message = accumulate_chunks(chunks).choices[0].message

    assert _replayed_assistant_turn(message) == _TWO_THINKING_BLOCKS_REPLAY


def _thinking(name: str) -> dict[str, Any]:
    return {"type": "thinking", "thinking": f"thought {name}. ", "signature": f"sig-{name}"}


def _redacted(name: str) -> dict[str, Any]:
    return {"type": "redacted_thinking", "data": f"redacted-{name}"}


def _text(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def _tool_use(name: str) -> dict[str, Any]:
    return {"type": "tool_use", "id": f"toolu_{name}", "name": "get_weather", "input": {"city": name}}


_SERVER_TOOL_BLOCKS: list[dict[str, Any]] = [
    {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "weather"}},
    {
        "type": "web_search_tool_result",
        "tool_use_id": "srvtoolu_1",
        "content": {"type": "web_search_tool_result_error", "error_code": "max_uses_exceeded"},
    },
]


def _claude_reply(blocks: list[dict[str, Any]]) -> Message:
    has_tool_use = any(block["type"] == "tool_use" for block in blocks)
    return Message.model_validate(
        {
            "id": "msg_123",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-5-6",
            "stop_reason": "tool_use" if has_tool_use else "end_turn",
            "content": blocks,
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }
    )


def _split(value: str) -> tuple[str, str]:
    return value[: len(value) // 2], value[len(value) // 2 :]


def _stream_events(reply: Message) -> Iterator[RawMessageStreamEvent]:
    """Stream ``reply`` the way Anthropic does: an empty block, its deltas in two parts, then a stop."""
    for index, block in enumerate(reply.content):
        start = block.model_dump(mode="json", exclude_none=True)
        deltas: list[dict[str, Any]] = []
        if block.type == "text":
            start["text"] = ""
            deltas = [{"type": "text_delta", "text": part} for part in _split(block.text)]
        elif block.type == "thinking":
            start |= {"thinking": "", "signature": ""}
            deltas = [{"type": "thinking_delta", "thinking": part} for part in _split(block.thinking)]
            deltas.append({"type": "signature_delta", "signature": block.signature})
        elif block.type in ("tool_use", "server_tool_use"):
            arguments = json.dumps(start["input"])
            start["input"] = {}
            deltas = [{"type": "input_json_delta", "partial_json": part} for part in _split(arguments)]
        yield ContentBlockStartEvent.model_validate(
            {"type": "content_block_start", "index": index, "content_block": start}
        )
        for delta in deltas:
            yield ContentBlockDeltaEvent.model_validate({"type": "content_block_delta", "index": index, "delta": delta})
        yield ContentBlockStopEvent(type="content_block_stop", index=index)
    yield MessageDeltaEvent(
        type="message_delta",
        delta=Delta(stop_reason=reply.stop_reason, stop_sequence=None),
        usage=MessageDeltaUsage(output_tokens=5),
    )


def _stored_message(blocks: list[dict[str, Any]], *, streamed: bool) -> dict[str, Any]:
    """Convert a Claude reply and return the assistant message a caller keeps in its history."""
    reply = _claude_reply(blocks)
    if streamed:
        open_blocks: dict[int, _StreamBlockState] = {}
        completion = accumulate_chunks(
            _create_openai_chunk_from_anthropic_chunk(event, reply.model, open_blocks)
            for event in _stream_events(reply)
        )
    else:
        completion = _convert_response(reply)
    return completion.choices[0].message.model_dump(exclude_none=True)


def _sent_blocks(message: dict[str, Any]) -> list[dict[str, Any]]:
    """Send ``message`` back with its tool results and return the blocks of the assistant turn.

    Server tool blocks are left out, and text blocks in a row count as one, since only the
    relative order of thinking, text and client tool calls matters here.
    """
    history: list[dict[str, Any]] = [
        {"role": "user", "content": "What's the weather?"},
        message,
        *({"role": "tool", "tool_call_id": call["id"], "content": "Sunny"} for call in message.get("tool_calls") or []),
        {"role": "user", "content": "Go on."},
    ]
    _, converted = _convert_messages_for_anthropic(history)
    # The same history is sent again on every later turn, so converting it must not change it.
    assert _convert_messages_for_anthropic(history)[1] == converted

    content = converted[1]["content"]
    sent: list[dict[str, Any]] = []
    for block in [_text(content)] if isinstance(content, str) else content:
        if block["type"] == "text":
            assert block["text"], "Anthropic rejects empty text blocks"
            if sent and sent[-1]["type"] == "text":
                sent[-1] = _text(sent[-1]["text"] + block["text"])
                continue
        if block["type"] in ("thinking", "redacted_thinking", "text", "tool_use"):
            sent.append(block)
    return sent


@pytest.mark.parametrize("json_round_trip", [False, True], ids=["dumped", "json"])
@pytest.mark.parametrize("streamed", [False, True], ids=["response", "stream"])
@pytest.mark.parametrize(
    ("blocks", "expected"),
    [
        pytest.param(blocks := [_thinking("a"), _text("Hi. "), _tool_use("Paris")], blocks, id="thinking-text-tool"),
        pytest.param(
            blocks := [_thinking("a"), _tool_use("Paris"), _thinking("b"), _tool_use("Rome")],
            blocks,
            id="thinking-between-tools",
        ),
        pytest.param(
            blocks := [
                _thinking("a"),
                _text("Checking \u2600\ufe0f. "),
                _redacted("b"),
                _thinking("c"),
                _tool_use("Paris"),
            ],
            blocks,
            id="text-between-thinking",
        ),
        pytest.param(
            blocks := [_text("First. "), _thinking("a"), _tool_use("Paris"), _text("Then. "), _tool_use("Rome")],
            blocks,
            id="text-first-and-between-tools",
        ),
        pytest.param(
            blocks := [_text("Paris. "), _tool_use("Paris"), _text("Rome. "), _tool_use("Rome")],
            blocks,
            id="no-thinking",
        ),
        pytest.param(
            blocks := [_thinking("a"), _text("Part one. "), _redacted("b"), _text("Part two.")],
            blocks,
            id="ends-in-text-without-tools",
        ),
        pytest.param(
            [_thinking("a"), _text("One. "), _text("Two. "), _thinking("b"), _tool_use("Paris")],
            [_thinking("a"), _text("One. Two. "), _thinking("b"), _tool_use("Paris")],
            id="consecutive-text",
        ),
        pytest.param(
            [
                _thinking("a"),
                _text("Hi. "),
                {"type": "thinking", "thinking": "unsigned", "signature": ""},
                _text(""),
                _redacted("b"),
                _tool_use("Paris"),
            ],
            [_thinking("a"), _text("Hi. "), _redacted("b"), _tool_use("Paris")],
            id="unsigned-thinking-and-empty-text-are-dropped",
        ),
        pytest.param(
            [
                _thinking("a"),
                _text("Searching. "),
                *_SERVER_TOOL_BLOCKS,
                _thinking("b"),
                _text("Found it. "),
                _tool_use("Paris"),
            ],
            [_thinking("a"), _text("Searching. "), _thinking("b"), _text("Found it. "), _tool_use("Paris")],
            id="server-tool",
        ),
    ],
)
def test_turn_is_sent_back_in_the_order_claude_produced_it(
    blocks: list[dict[str, Any]], expected: list[dict[str, Any]], streamed: bool, json_round_trip: bool
) -> None:
    """Anthropic rejects a turn whose thinking blocks moved relative to the blocks around them."""
    message = _stored_message(blocks, streamed=streamed)
    if json_round_trip:
        message = json.loads(json.dumps(message))

    assert _sent_blocks(message) == expected


_EDITED_TURN = [
    _thinking("a"),
    _text("Paris first. "),
    _tool_use("Paris"),
    _redacted("b"),
    _text("Then Rome. "),
    _tool_use("Rome"),
]


@pytest.mark.parametrize("streamed", [False, True], ids=["response", "stream"])
@pytest.mark.parametrize(
    ("edit", "expected_indexes"),
    [
        pytest.param(lambda message: message["tool_calls"].pop(0), [0, 1, 3, 4, 5], id="first-tool-call-removed"),
        pytest.param(lambda message: message["tool_calls"].pop(), [0, 1, 2, 3, 4], id="last-tool-call-removed"),
        pytest.param(lambda message: message.pop("tool_calls"), [0, 1, 3, 4], id="all-tool-calls-removed"),
        pytest.param(lambda message: message.update(tool_calls=[]), [0, 1, 3, 4], id="tool-calls-emptied"),
        pytest.param(lambda message: message.update(content=""), [0, 2, 3, 5], id="text-emptied"),
        pytest.param(lambda message: message.update(content=None), [0, 2, 3, 5], id="text-none"),
        pytest.param(lambda message: message.pop("content"), [0, 2, 3, 5], id="text-removed"),
    ],
)
def test_turn_with_removed_parts_keeps_the_order_of_the_rest(
    edit: Callable[[dict[str, Any]], object], expected_indexes: list[int], streamed: bool
) -> None:
    message = _stored_message(_EDITED_TURN, streamed=streamed)
    edit(message)

    assert _sent_blocks(message) == [_EDITED_TURN[index] for index in expected_indexes]


def _openai_tool_call(name: str) -> dict[str, Any]:
    arguments = json.dumps({"city": name})
    return {"id": f"toolu_{name}", "type": "function", "function": {"name": "get_weather", "arguments": arguments}}


@pytest.mark.parametrize("streamed", [False, True], ids=["response", "stream"])
@pytest.mark.parametrize(
    ("edited_fields", "expected_text", "expected_cities"),
    [
        pytest.param({"content": "Hm."}, "Hm.", ["Paris", "Rome"], id="shorter-text"),
        pytest.param(
            {"content": "A much longer text. " * 5}, "A much longer text. " * 5, ["Paris", "Rome"], id="longer-text"
        ),
        pytest.param(
            {"tool_calls": [_openai_tool_call(city) for city in ("Paris", "Rome", "Oslo")]},
            "Paris first. Then Rome. ",
            ["Paris", "Rome", "Oslo"],
            id="tool-call-added",
        ),
        pytest.param(
            {"content": "New.", "tool_calls": [_openai_tool_call("Oslo")]},
            "New.",
            ["Oslo"],
            id="text-and-tool-calls-replaced",
        ),
        pytest.param({"content": "New.", "tool_calls": None}, "New.", [], id="text-changed-and-tool-calls-removed"),
    ],
)
def test_turn_with_changed_parts_sends_the_current_text_and_tool_calls_once(
    edited_fields: dict[str, Any], expected_text: str, expected_cities: list[str], streamed: bool
) -> None:
    """Where changed text goes is open, but nothing may be lost, repeated or taken from the original reply."""
    message = _stored_message(_EDITED_TURN, streamed=streamed) | edited_fields

    sent = _sent_blocks(message)

    assert [block for block in sent if "thinking" in block["type"]] == [_thinking("a"), _redacted("b")]
    assert "".join(block["text"] for block in sent if block["type"] == "text") == expected_text
    assert [block for block in sent if block["type"] == "tool_use"] == [_tool_use(city) for city in expected_cities]


@pytest.mark.parametrize("streamed", [False, True], ids=["response", "stream"])
def test_turn_with_text_edited_to_the_same_length_is_sent_whole(streamed: bool) -> None:
    """Edited text is not cut at the original block boundaries, so a whitespace-only piece is not dropped."""
    message = _stored_message(_EDITED_TURN, streamed=streamed)
    edited = " " * 13 + "x" * 11
    assert len(edited) == len(message["content"])
    message["content"] = edited

    sent = _sent_blocks(message)

    assert "".join(block["text"] for block in sent if block["type"] == "text") == edited


@pytest.mark.parametrize("streamed", [False, True], ids=["response", "stream"])
def test_turn_with_tool_calls_keeps_text_given_as_a_list_of_parts(streamed: bool) -> None:
    message = _stored_message(_EDITED_TURN, streamed=streamed)
    message["content"] = [{"type": "text", "text": "Paris first. "}, {"type": "text", "text": "Then Rome. "}]

    assert _sent_blocks(message) == _EDITED_TURN


@pytest.mark.parametrize("streamed", [False, True], ids=["response", "stream"])
def test_turn_without_tool_calls_keeps_the_place_of_text_given_as_a_list_of_parts(streamed: bool) -> None:
    blocks = [_thinking("a"), _text("First. "), _redacted("b"), _text("Last.")]
    message = _stored_message(blocks, streamed=streamed)
    message["content"] = [{"type": "text", "text": "First. "}, {"type": "text", "text": "Last."}]

    assert _sent_blocks(message) == blocks


@pytest.mark.parametrize("streamed", [False, True], ids=["response", "stream"])
@pytest.mark.parametrize("with_tools", [False, True], ids=["text-only", "tools"])
def test_list_text_keeps_its_fields_and_place(with_tools: bool, streamed: bool) -> None:
    """Fields on a text part, such as cache_control, go back with that part."""
    blocks = [_thinking("a"), _text("First. "), _redacted("b"), _text("Last.")]
    if with_tools:
        blocks.append(_tool_use("Paris"))
    message = _stored_message(blocks, streamed=streamed)
    cached = {"type": "text", "text": "Last.", "cache_control": {"type": "ephemeral"}}
    message["content"] = [{"type": "text", "text": "First. "}, cached]

    sent = _sent_blocks(message)

    assert cached in sent
    assert sent.index(cached) > sent.index(_redacted("b"))


@pytest.mark.parametrize("streamed", [False, True], ids=["response", "stream"])
@pytest.mark.parametrize("with_tools", [False, True], ids=["text-only", "tools"])
def test_list_text_with_a_whitespace_part_keeps_its_place(with_tools: bool, streamed: bool) -> None:
    """A whitespace-only part still counts when matching the stored text, and is not sent."""
    blocks = [_thinking("a"), _text("First"), _redacted("b"), _text(" "), _thinking("c"), _text("Last")]
    if with_tools:
        blocks.append(_tool_use("Paris"))
    message = _stored_message(blocks, streamed=streamed)
    cached = {"type": "text", "text": "Last", "cache_control": {"type": "ephemeral"}}
    message["content"] = [{"type": "text", "text": "First"}, {"type": "text", "text": " "}, cached]

    sent = _sent_blocks(message)

    assert sent.index(cached) > sent.index(_thinking("c"))
    assert {"type": "text", "text": " "} not in sent


@pytest.mark.parametrize("streamed", [False, True], ids=["response", "stream"])
def test_edited_list_text_keeps_its_fields(streamed: bool) -> None:
    blocks = [_thinking("a"), _text("First. "), _redacted("b"), _text("Last."), _tool_use("Paris")]
    message = _stored_message(blocks, streamed=streamed)
    cached = {"type": "text", "text": "Changed.", "cache_control": {"type": "ephemeral"}}
    message["content"] = [cached]

    sent = _sent_blocks(message)

    assert cached in sent
    assert [block for block in sent if "thinking" in block["type"]] == [_thinking("a"), _redacted("b")]


def test_whitespace_only_list_text_is_not_sent_with_tool_calls() -> None:
    """Anthropic rejects a text block that is only whitespace."""
    message: dict[str, Any] = {
        "role": "assistant",
        "content": [{"type": "text", "text": " "}, {"type": "text", "text": "\n"}],
        "reasoning": "thought a. ",
        "extra_content": {"anthropic": {"signature": "sig-a"}},
        "tool_calls": [_openai_tool_call("Paris")],
    }

    assert _sent_blocks(message) == [_thinking("a"), _tool_use("Paris")]


@pytest.mark.parametrize("streamed", [False, True], ids=["response", "stream"])
@pytest.mark.parametrize("kept", [slice(0, 0), slice(0, 1), slice(1, 2)], ids=["none", "first", "last"])
def test_turn_with_removed_thinking_blocks_still_sends_everything_else_once(kept: slice, streamed: bool) -> None:
    message = _stored_message(_EDITED_TURN, streamed=streamed)
    anthropic_extra = message["extra_content"]["anthropic"]
    anthropic_extra["thinking_blocks"] = anthropic_extra["thinking_blocks"][kept]

    sent = _sent_blocks(message)

    assert [block for block in sent if "thinking" in block["type"]] == [_thinking("a"), _redacted("b")][kept]
    assert "".join(block["text"] for block in sent if block["type"] == "text") == "Paris first. Then Rome. "
    assert [block for block in sent if block["type"] == "tool_use"] == [_tool_use("Paris"), _tool_use("Rome")]


@pytest.mark.parametrize("cities", [["Paris", "Rome"], []], ids=["tools", "text-only"])
@pytest.mark.parametrize(
    ("anthropic_extra", "expected_thinking"),
    [
        pytest.param({"signature": "sig-a"}, [_thinking("a")], id="signature-only"),
        pytest.param(
            {"signature": "sig-c", "thinking_blocks": [_thinking("a"), _redacted("b"), _thinking("c")]},
            [_thinking("a"), _redacted("b"), _thinking("c")],
            id="thinking-blocks",
        ),
        pytest.param(
            {"content_blocks": _SERVER_TOOL_BLOCKS, "signature": "sig-a", "thinking_blocks": [_thinking("a")]},
            [_thinking("a")],
            id="server-tool",
        ),
    ],
)
def test_message_stored_without_block_order_is_sent_as_thinking_text_tools(
    anthropic_extra: dict[str, Any], expected_thinking: list[dict[str, Any]], cities: list[str]
) -> None:
    """Histories saved by earlier versions have no block order and keep converting the way they did."""
    message: dict[str, Any] = {
        "role": "assistant",
        "content": "Checking. ",
        "reasoning": "thought a. ",
        "extra_content": {"anthropic": anthropic_extra},
    }
    if cities:
        message["tool_calls"] = [_openai_tool_call(city) for city in cities]

    assert _sent_blocks(message) == [*expected_thinking, _text("Checking. "), *(_tool_use(city) for city in cities)]


def test_convert_messages_replays_assistant_text_between_thinking_and_tool_use() -> None:
    """A turn that thought, spoke and then called a tool replays in that order, as Claude produced it."""
    from any_llm.providers.anthropic.utils import _convert_messages_for_anthropic

    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "Tell me your plan, then get the weather."},
        {
            "role": "assistant",
            "content": "I will look up the weather in Paris.",
            "reasoning": "The user wants a plan first.",
            "extra_content": {"anthropic": {"signature": "sig-12345"}},
            "tool_calls": [
                {
                    "id": "toolu_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                }
            ],
        },
    ]

    _, converted = _convert_messages_for_anthropic(messages)

    assert [block["type"] for block in converted[1]["content"]] == ["thinking", "text", "tool_use"]
    assert converted[1]["content"][1] == {"type": "text", "text": "I will look up the weather in Paris."}


@pytest.mark.parametrize("content", [None, ""])
def test_convert_messages_tool_call_turn_without_text_emits_only_tool_use(content: str | None) -> None:
    """No empty text block is fabricated for a tool-call turn with nothing to say (Anthropic rejects them)."""
    from any_llm.providers.anthropic.utils import _convert_messages_for_anthropic

    messages: list[dict[str, Any]] = [
        {
            "role": "assistant",
            "content": content,
            "tool_calls": [
                {"id": "toolu_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}},
            ],
        },
    ]

    _, converted = _convert_messages_for_anthropic(messages)

    assert [block["type"] for block in converted[0]["content"]] == ["tool_use"]


def test_convert_messages_tool_call_with_empty_arguments_sends_empty_input() -> None:
    """A streamed call to a tool with no parameters accumulates arguments == "", which replays as input {}."""
    from any_llm.providers.anthropic.utils import _convert_messages_for_anthropic

    messages: list[dict[str, Any]] = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "toolu_1", "type": "function", "function": {"name": "get_time", "arguments": ""}},
            ],
        },
    ]

    _, converted = _convert_messages_for_anthropic(messages)

    assert converted[0]["content"] == [{"type": "tool_use", "id": "toolu_1", "name": "get_time", "input": {}}]


def test_convert_messages_keeps_text_when_tool_calls_is_empty() -> None:
    """An assistant turn with text and an empty tool_calls list keeps its text instead of sending content: []."""
    from any_llm.providers.anthropic.utils import _convert_messages_for_anthropic

    messages: list[dict[str, Any]] = [{"role": "assistant", "content": "I will check the weather.", "tool_calls": []}]

    _, converted = _convert_messages_for_anthropic(messages)

    assert converted[0]["content"] == [{"type": "text", "text": "I will check the weather."}]


def test_convert_messages_does_not_mutate_list_content() -> None:
    content = [{"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}}]
    messages: list[dict[str, Any]] = [{"role": "user", "content": content}]

    _, converted = _convert_messages_for_anthropic(messages)

    assert messages[0]["content"] is content
    assert messages == [{"role": "user", "content": content}]
    assert converted == [
        {
            "role": "user",
            "content": [{"type": "image", "source": {"type": "url", "url": "https://example.com/cat.png"}}],
        }
    ]


def test_convert_messages_replays_thinking_block_with_text() -> None:
    """A plain-text assistant message that carries a thinking signature should also replay it.

    Also covers the dict-shaped ``{"content": str}`` form of ``reasoning``, as opposed to the
    plain string form used in test_convert_messages_replays_thinking_block_with_tool_call.
    """
    from any_llm.providers.anthropic.utils import _convert_messages_for_anthropic

    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "What is 2 + 2?"},
        {
            "role": "assistant",
            "content": "The answer is 4.",
            "reasoning": {"content": "2 + 2 = 4."},
            "extra_content": {"anthropic": {"signature": "sig-67890"}},
        },
    ]

    _, converted = _convert_messages_for_anthropic(messages)

    assistant_message = converted[1]
    assert assistant_message["content"] == [
        {"type": "thinking", "thinking": "2 + 2 = 4.", "signature": "sig-67890"},
        {"type": "text", "text": "The answer is 4."},
    ]


def test_convert_messages_replays_thinking_block_with_list_content() -> None:
    """An assistant message whose content is already a list of blocks (not a plain string) should
    have the thinking block prepended to the existing blocks, not replace them."""
    from any_llm.providers.anthropic.utils import _convert_messages_for_anthropic

    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "Describe this image."},
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "It's a cat."}],
            "reasoning": "Looking at the image.",
            "extra_content": {"anthropic": {"signature": "sig-list"}},
        },
    ]

    _, converted = _convert_messages_for_anthropic(messages)

    assistant_message = converted[1]
    assert assistant_message["content"] == [
        {"type": "thinking", "thinking": "Looking at the image.", "signature": "sig-list"},
        {"type": "text", "text": "It's a cat."},
    ]


def test_extract_anthropic_thinking_signature_ignores_non_string_signature() -> None:
    """A malformed signature (non-string) should be treated as absent, not crash."""
    from any_llm.providers.anthropic.utils import _extract_anthropic_thinking_signature

    message = {"extra_content": {"anthropic": {"signature": 12345}}}

    assert _extract_anthropic_thinking_signature(message) is None


def test_build_anthropic_thinking_block_defaults_to_empty_thinking_text() -> None:
    """When a signature is present but reasoning is missing or malformed, thinking text defaults to ''."""
    from any_llm.providers.anthropic.utils import _build_anthropic_thinking_block

    message = {"extra_content": {"anthropic": {"signature": "sig-no-reasoning"}}}

    assert _build_anthropic_thinking_block(message) == {
        "type": "thinking",
        "thinking": "",
        "signature": "sig-no-reasoning",
    }


def test_convert_messages_without_thinking_signature_unchanged() -> None:
    """Without a signature, assistant messages should be forwarded unchanged (no thinking block)."""
    from any_llm.providers.anthropic.utils import _convert_messages_for_anthropic

    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello there!"},
    ]

    _, converted = _convert_messages_for_anthropic(messages)

    assert converted[1] == {"role": "assistant", "content": "Hello there!"}


def test_convert_messages_ignores_unrelated_extra_content() -> None:
    """An extra_content dict without an 'anthropic' key (e.g. from a different provider) should be a no-op."""
    from any_llm.providers.anthropic.utils import _convert_messages_for_anthropic

    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "Hi"},
        {
            "role": "assistant",
            "content": "Hello there!",
            "reasoning": "Greeting the user.",
            "extra_content": {"google": {"thought_signature": "unrelated"}},
        },
    ]

    _, converted = _convert_messages_for_anthropic(messages)

    assert converted[1] == {"role": "assistant", "content": "Hello there!"}


def test_convert_messages_replays_thinking_block_with_none_content() -> None:
    """A reasoning-only assistant turn (content=None, no tool_calls) must not crash on replay.

    Regression test: message.get("content") can be explicitly None rather than a string or
    list, e.g. for a turn that only produced reasoning and no visible text or tool call.
    """
    from any_llm.providers.anthropic.utils import _convert_messages_for_anthropic

    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "Just think about it, don't answer."},
        {
            "role": "assistant",
            "content": None,
            "reasoning": "Thinking without responding.",
            "extra_content": {"anthropic": {"signature": "sig-none-content"}},
        },
    ]

    _, converted = _convert_messages_for_anthropic(messages)

    assistant_message = converted[1]
    assert assistant_message["content"] == [
        {"type": "thinking", "thinking": "Thinking without responding.", "signature": "sig-none-content"},
    ]


def test_convert_messages_replays_thinking_block_with_empty_string_content() -> None:
    """An empty string content (as opposed to None) should behave the same: only the thinking block is kept."""
    from any_llm.providers.anthropic.utils import _convert_messages_for_anthropic

    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "Just think about it, don't answer."},
        {
            "role": "assistant",
            "content": "",
            "reasoning": "Thinking without responding.",
            "extra_content": {"anthropic": {"signature": "sig-empty-content"}},
        },
    ]

    _, converted = _convert_messages_for_anthropic(messages)

    assistant_message = converted[1]
    assert assistant_message["content"] == [
        {"type": "thinking", "thinking": "Thinking without responding.", "signature": "sig-empty-content"},
    ]


@pytest.mark.parametrize(
    "tool_type",
    [
        "web_search_20250305",
        "web_search_20260209",
        "web_search_20260318",
        "web_fetch_20250910",
        "web_fetch_20260209",
        "web_fetch_20260309",
        "web_fetch_20260318",
        "code_execution_20250522",
        "code_execution_20250825",
        "code_execution_20260120",
        "code_execution_20260521",
        "tool_search_tool_bm25",
        "tool_search_tool_bm25_20251119",
        "tool_search_tool_regex",
        "tool_search_tool_regex_20251119",
    ],
)
def test_convert_tool_spec_preserves_server_tools(tool_type: str) -> None:
    tool = {"type": tool_type, "name": "native_tool", "cache_control": {"type": "ephemeral"}}

    converted = _convert_tool_spec([tool])

    assert converted == [tool]
    assert converted[0] is not tool
    assert tool["cache_control"] == {"type": "ephemeral"}


def test_convert_tool_spec_preserves_mixed_tool_order_and_options() -> None:
    search = {
        "type": "web_search_20250305",
        "name": "web_search",
        "max_uses": 1,
        "allowed_domains": ["python.org"],
        "user_location": {"type": "approximate", "country": "US"},
    }
    function = {"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}
    fetch = {"type": "web_fetch_20250910", "name": "web_fetch", "max_content_tokens": 1000}

    converted = _convert_tool_spec([search, function, fetch])

    assert converted == [
        search,
        {
            "name": "ping",
            "description": "",
            "input_schema": {"type": "object", "properties": {}, "required": []},
        },
        fetch,
    ]
    assert function == {"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}


@pytest.mark.parametrize(
    "tool",
    [
        {"type": "custom", "name": "native_tool", "input_schema": {"type": "object"}},
        {"type": "web_search"},
        {"type": "web_search_unknown_version", "name": "web_search", "future_option": {"enabled": True}},
        {"type": "bash_20250124", "name": "bash"},
        {"name": "missing_type"},
        {"type": None},
        {"type": []},
        {"type": {}},
    ],
)
def test_convert_tool_spec_passes_unknown_tools_through_for_api_validation(tool: dict[str, Any]) -> None:
    converted = _convert_tool_spec([tool])

    assert converted == [tool]
    assert converted[0] is not tool


@pytest.mark.parametrize("provider_name", ["anthropic", "azureanthropic", "vertexaianthropic"])
@pytest.mark.parametrize("custom", [{"name": "freeform"}, {}, None])
def test_convert_tool_spec_rejects_openai_custom_tools(provider_name: str, custom: Any) -> None:
    with pytest.raises(UnsupportedParameterError, match="OpenAI custom tools") as exc_info:
        _convert_tool_spec([{"type": "custom", "custom": custom}], provider_name=provider_name)

    assert exc_info.value.provider_name == provider_name


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_completion_rejects_openai_custom_tools_before_sdk_call(stream: bool) -> None:
    with mock_anthropic_provider() as mock_anthropic:
        provider = AnthropicProvider(api_key="test-api-key")
        with (
            patch.object(provider, "_stream_completion_async") as stream_completion,
            pytest.raises(UnsupportedParameterError, match="OpenAI custom tools"),
        ):
            await provider.acompletion(
                model="model-id",
                messages=[{"role": "user", "content": "Hello"}],
                tools=[{"type": "custom", "custom": {"name": "freeform"}}],
                stream=stream,
            )

        mock_anthropic.return_value.messages.create.assert_not_called()
        stream_completion.assert_not_called()


def test_convert_tool_spec_empty_tools() -> None:
    assert _convert_tool_spec([]) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_completion_forwards_server_tools(stream: bool) -> None:
    search = {"type": "web_search_20250305", "name": "web_search", "max_uses": 1}
    with mock_anthropic_provider() as mock_anthropic:
        provider = AnthropicProvider(api_key="test-api-key")
        with patch.object(provider, "_stream_completion_async", return_value=AsyncMock()) as stream_completion:
            await provider.acompletion(
                model="model-id",
                messages=[{"role": "user", "content": "Search the web."}],
                tools=[search],
                stream=stream,
            )

        call = stream_completion if stream else mock_anthropic.return_value.messages.create
        assert call.call_args.kwargs["tools"] == [search]


def test_convert_tool_spec_none_parameters() -> None:
    """Regression: parameters=None must not raise 'NoneType' object is not subscriptable."""
    tools = _convert_tool_spec([{"type": "function", "function": {"name": "ping", "parameters": None}}])
    assert len(tools) == 1
    assert tools[0]["name"] == "ping"
    assert tools[0]["input_schema"]["properties"] == {}
    assert tools[0]["input_schema"]["required"] == []


def test_convert_tool_spec_parameters_missing_properties() -> None:
    """Regression: parameters without a 'properties' key must not raise KeyError."""
    tools = _convert_tool_spec([{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}])
    assert len(tools) == 1
    assert tools[0]["input_schema"]["properties"] == {}


def test_convert_tool_spec_preserves_complete_schema() -> None:
    schema = {
        "type": "object",
        "properties": {},
        "required": [],
        "$defs": {"count": {"type": "integer", "minimum": 9007199254740993}},
        "additionalProperties": False,
        "x-future": {"enabled": False},
    }
    tools = _convert_tool_spec(
        [
            {"type": "function", "function": {"name": "ping", "parameters": schema}},
        ]
    )

    assert tools[0]["input_schema"] == schema
    assert tools[0]["input_schema"] is not schema


def test_convert_models_list_uses_created_at() -> None:
    """The normal path: a real Anthropic listing carries created_at."""
    created_at = datetime(2026, 2, 19, tzinfo=UTC)
    model = ModelInfo.construct(id="claude-opus-4-5", type="model", display_name="Opus", created_at=created_at)

    result = _convert_models_list([model])

    assert len(result) == 1
    assert result[0].id == "claude-opus-4-5"
    assert result[0].created == int(created_at.timestamp())
    assert result[0].owned_by == "anthropic"


def test_convert_models_list_missing_created_at() -> None:
    """Regression: created_at=None must not raise "'NoneType' object has no attribute 'timestamp'".

    ModelInfo requires created_at, but an Anthropic-compatible gateway may serve
    /v1/models in the OpenAI shape, which has an integer "created" and no
    "created_at". The SDK constructs the model without validating, so the
    attribute exists and is None, and the whole listing used to fail.
    """
    model = ModelInfo.construct(id="gateway-alias:some-model", type="model", display_name="Alias", created_at=None)

    result = _convert_models_list([model])

    assert len(result) == 1
    assert result[0].id == "gateway-alias:some-model"
    assert result[0].created == 0
    assert result[0].owned_by == "anthropic"


def test_convert_models_list_mixed_created_at() -> None:
    """One entry missing created_at must not discard the entries that have it."""
    created_at = datetime(2026, 2, 19, tzinfo=UTC)
    models = [
        ModelInfo.construct(id="with", type="model", display_name="With", created_at=created_at),
        ModelInfo.construct(id="without", type="model", display_name="Without", created_at=None),
    ]

    result = _convert_models_list(models)

    assert [m.id for m in result] == ["with", "without"]
    assert [m.created for m in result] == [int(created_at.timestamp()), 0]


@pytest.mark.asyncio
async def test_list_models_follows_every_page() -> None:
    requests: list[httpx2.Request] = []

    def model_info(model_id: str) -> dict[str, str]:
        return {"id": model_id, "type": "model", "display_name": model_id, "created_at": "2026-01-01T00:00:00Z"}

    def handle(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        if "after_id" not in request.url.params:
            page = {"data": [model_info("claude-a"), model_info("claude-b")], "has_more": True, "last_id": "claude-b"}
        else:
            page = {"data": [model_info("claude-c")], "has_more": False, "last_id": "claude-c"}
        return httpx2.Response(200, json=page)

    provider = AnthropicProvider(
        api_key="test-key",
        api_base="https://models.test",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handle)),
    )
    try:
        models = await provider.alist_models(limit=2)
    finally:
        await provider.client.close()

    assert [m.id for m in models] == ["claude-a", "claude-b", "claude-c"]
    assert [r.url.params.get("after_id") for r in requests] == [None, "claude-b"]
    assert [r.url.params.get("limit") for r in requests] == ["2", "2"]


def _anthropic_message(**extra: Any) -> Message:
    """Build a spec-shaped Messages response, plus any extra fields an endpoint might send."""
    return Message.model_validate(
        {
            "id": "msg_123",
            "type": "message",
            "role": "assistant",
            "model": "claude-3-haiku",
            "content": [{"type": "text", "text": "hello"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 5},
            **extra,
        }
    )


def test_convert_response_without_created_at() -> None:
    """The Anthropic Messages API carries no timestamp, so created falls back to 0."""
    from any_llm.providers.anthropic.utils import _convert_response

    result = _convert_response(_anthropic_message())

    assert result.created == 0
    assert result.choices[0].message.content == "hello"


def test_convert_response_with_created_at() -> None:
    """When an endpoint does supply a datetime, it is used."""
    from any_llm.providers.anthropic.utils import _convert_response

    created_at = datetime(2026, 2, 19, tzinfo=UTC)

    result = _convert_response(_anthropic_message(created_at=created_at))

    assert result.created == int(created_at.timestamp())


@pytest.mark.parametrize("created_at", [None, 1750000000, "2026-01-01T00:00:00Z"])
def test_convert_response_non_datetime_created_at(created_at: Any) -> None:
    """Regression: a non-datetime created_at must not raise "'NoneType' object has no attribute 'timestamp'".

    Message does not declare created_at, so an Anthropic-compatible endpoint that sends the
    field anyway has it kept as an unvalidated extra attribute holding the raw JSON value.
    A bare hasattr guard passed for these and crashed the whole completion on .timestamp().
    """
    from any_llm.providers.anthropic.utils import _convert_response

    response = _anthropic_message(created_at=created_at)
    assert hasattr(response, "created_at")

    result = _convert_response(response)

    assert result.created == 0
    assert result.choices[0].message.content == "hello"


def test_stream_trailing_usage_chunk_has_no_choices() -> None:
    """Usage arrives on the message_stop chunk after finish_reason, with choices left empty like OpenAI."""
    stop_event = MessageStopEvent(type="message_stop")
    stop_event.message = MagicMock(usage=Usage(input_tokens=12, output_tokens=7))  # type: ignore[attr-defined]
    events: list[RawMessageStreamEvent | MessageStreamEvent] = [
        ContentBlockDeltaEvent(type="content_block_delta", index=0, delta=TextDelta(type="text_delta", text="hi")),
        ContentBlockStopEvent(type="content_block_stop", index=0),
        MessageDeltaEvent(
            type="message_delta",
            delta=Delta(stop_reason="end_turn", stop_sequence=None),
            usage=MessageDeltaUsage(output_tokens=7),
        ),
        stop_event,
    ]

    results = [_create_openai_chunk_from_anthropic_chunk(event, "claude-sonnet-4-5") for event in events]

    finish_index = next(i for i, r in enumerate(results) if r.choices and r.choices[0].finish_reason == "stop")
    usage_chunks = [r for r in results if r.usage is not None]
    assert len(usage_chunks) == 1
    assert results.index(usage_chunks[0]) > finish_index
    assert usage_chunks[0].choices == []
    assert usage_chunks[0].usage is not None
    assert usage_chunks[0].usage.total_tokens == 19


def test_stream_message_stop_without_message_has_no_choices_or_usage() -> None:
    """A raw message_stop event with no accumulated message yields neither choices nor usage."""
    result = _create_openai_chunk_from_anthropic_chunk(MessageStopEvent(type="message_stop"), "claude-sonnet-4-5")

    assert result.choices == []
    assert result.usage is None


@pytest.mark.asyncio
async def test_stream_usage_reaches_openai_style_consumer() -> None:
    """A loop written against OpenAI's stream contract must get text, finish_reason and usage from Anthropic.

    OpenAI reports final usage on a trailing chunk with no choices, so callers read it with
    ``if not chunk.choices``. The same loop has to work unchanged when the provider is Anthropic.
    """
    final_message = Message(
        id="msg_1",
        type="message",
        role="assistant",
        model="claude-sonnet-4-6",
        content=[TextBlock(type="text", text="Hi!")],
        stop_reason="end_turn",
        usage=Usage(input_tokens=13, output_tokens=5),
    )
    events: list[Any] = [
        MessageStartEvent(
            type="message_start",
            message=final_message.model_copy(
                update={"content": [], "stop_reason": None, "usage": Usage(input_tokens=13, output_tokens=0)}
            ),
        ),
        ContentBlockStartEvent(type="content_block_start", index=0, content_block=TextBlock(type="text", text="")),
        ContentBlockDeltaEvent(type="content_block_delta", index=0, delta=TextDelta(type="text_delta", text="Hi")),
        ContentBlockDeltaEvent(type="content_block_delta", index=0, delta=TextDelta(type="text_delta", text="!")),
        ContentBlockStopEvent(type="content_block_stop", index=0),
        MessageDeltaEvent(
            type="message_delta",
            delta=Delta(stop_reason="end_turn", stop_sequence=None),
            usage=MessageDeltaUsage(output_tokens=5),
        ),
        StreamMessageStopEvent(type="message_stop", message=final_message),
    ]

    class FakeMessageStream:
        def __init__(self) -> None:
            self._events = iter(events)

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *args: object) -> None:
            pass

        def __aiter__(self) -> Self:
            return self

        async def __anext__(self) -> Any:
            try:
                return next(self._events)
            except StopIteration:
                raise StopAsyncIteration from None

    provider = AnthropicProvider(api_key="sk-test")
    with patch.object(provider.client.messages, "stream", return_value=FakeMessageStream()):
        stream = await provider.acompletion(
            model="claude-sonnet-4-6", messages=[{"role": "user", "content": "Say hi."}], stream=True
        )
        text = ""
        finish_reasons: list[str] = []
        usage = None
        async for chunk in stream:
            if chunk.choices:
                text += chunk.choices[0].delta.content or ""
                if chunk.choices[0].finish_reason:
                    finish_reasons.append(chunk.choices[0].finish_reason)
            else:
                usage = chunk.usage

    assert text == "Hi!"
    assert finish_reasons == ["stop"]
    assert usage is not None
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (13, 5, 18)


@pytest.mark.asyncio
async def test_stream_accumulates_server_tool_blocks_apart_from_client_tool_calls() -> None:
    from anthropic.types import InputJSONDelta, ServerToolUseBlock, ToolUseBlock

    final_message = Message(
        id="msg_1",
        type="message",
        role="assistant",
        model="claude-sonnet-4-6",
        content=[],
        stop_reason="tool_use",
        usage=Usage(input_tokens=13, output_tokens=5),
    )
    events: list[Any] = [
        ContentBlockStartEvent(
            type="content_block_start",
            index=0,
            content_block=ServerToolUseBlock(type="server_tool_use", id="srvtoolu_1", name="code_execution", input={}),
        ),
        ContentBlockDeltaEvent(
            type="content_block_delta",
            index=0,
            delta=InputJSONDelta(type="input_json_delta", partial_json='{"code":"print(1)"}'),
        ),
        ContentBlockStopEvent(type="content_block_stop", index=0),
        ContentBlockStartEvent(
            type="content_block_start",
            index=1,
            content_block=ToolUseBlock(type="tool_use", id="toolu_1", name="get_weather", input={}),
        ),
        ContentBlockDeltaEvent(
            type="content_block_delta",
            index=1,
            delta=InputJSONDelta(type="input_json_delta", partial_json='{"city":"Rome"}'),
        ),
        ContentBlockStopEvent(type="content_block_stop", index=1),
        MessageDeltaEvent(
            type="message_delta",
            delta=Delta(stop_reason="tool_use", stop_sequence=None),
            usage=MessageDeltaUsage(output_tokens=5),
        ),
        StreamMessageStopEvent(type="message_stop", message=final_message),
    ]

    class FakeMessageStream:
        def __init__(self) -> None:
            self._events = iter(events)

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *args: object) -> None:
            pass

        def __aiter__(self) -> Self:
            return self

        async def __anext__(self) -> Any:
            try:
                return next(self._events)
            except StopIteration:
                raise StopAsyncIteration from None

    provider = AnthropicProvider(api_key="sk-test")
    with patch.object(provider.client.messages, "stream", return_value=FakeMessageStream()):
        stream = await provider.acompletion(
            model="claude-sonnet-4-6",
            messages=[{"role": "user", "content": "Run code and check the weather."}],
            tools=[
                {
                    "type": "function",
                    "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {}}},
                }
            ],
            stream=True,
        )
        results = [chunk async for chunk in stream]

    message = accumulate_chunks(results).choices[0].message
    assert message.tool_calls is not None
    assert len(message.tool_calls) == 1
    client_call = message.tool_calls[0]
    assert isinstance(client_call, ChatCompletionMessageFunctionToolCall)
    assert client_call.id == "toolu_1"
    assert client_call.function.name == "get_weather"
    assert client_call.function.arguments == '{"city":"Rome"}'
    assert message.extra_content == {
        "anthropic": {
            "content_blocks": [
                {
                    "type": "server_tool_use",
                    "id": "srvtoolu_1",
                    "name": "code_execution",
                    "input": {"code": "print(1)"},
                }
            ]
        }
    }


_ANTHROPIC_STREAM_MESSAGE: dict[str, Any] = {
    "id": "msg_01",
    "type": "message",
    "role": "assistant",
    "content": [],
    "model": "model-id",
    "stop_reason": None,
    "stop_sequence": None,
    "usage": {"input_tokens": 10, "output_tokens": 1},
}


def _sse(*events: tuple[str, dict[str, Any]]) -> bytes:
    return "".join(f"event: {name}\ndata: {json.dumps(payload)}\n\n" for name, payload in events).encode()


def _text_stream_events(text: str) -> tuple[tuple[str, dict[str, Any]], ...]:
    return (
        ("message_start", {"type": "message_start", "message": _ANTHROPIC_STREAM_MESSAGE}),
        (
            "content_block_start",
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        ),
        (
            "content_block_delta",
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": text}},
        ),
    )


def _message_delta_event() -> tuple[str, dict[str, Any]]:
    return (
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 2},
        },
    )


def _message_stop_event() -> tuple[str, dict[str, Any]]:
    return ("message_stop", {"type": "message_stop"})


def _streaming_provider(body: bytes, *, stream: httpx2.AsyncByteStream | None = None) -> AnthropicProvider:
    def handle(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path.endswith("/messages")
        headers = {"content-type": "text/event-stream"}
        if stream is not None:
            return httpx2.Response(200, headers=headers, stream=stream)
        return httpx2.Response(200, headers=headers, content=body)

    return AnthropicProvider(
        api_key="test-key",
        api_base="https://anthropic.test",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handle)),
    )


def _chunk_text(chunks: list[Any]) -> str:
    return "".join(choice.delta.content or "" for chunk in chunks for choice in chunk.choices)


def _finish_reasons(chunks: list[Any]) -> list[str]:
    return [choice.finish_reason for chunk in chunks for choice in chunk.choices if choice.finish_reason]


async def _consume(stream: AsyncIterator[Any], chunks: list[Any]) -> None:
    async for chunk in stream:
        chunks.append(chunk)


def _consume_sync(stream: Iterator[Any], chunks: list[Any]) -> None:
    for chunk in stream:
        chunks.append(chunk)


class _ResettingByteStream(httpx2.AsyncByteStream):
    """Yield one SSE payload, then fail the way a dropped connection does."""

    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    @override
    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self._payload
        message = "connection reset"
        raise RuntimeError(message)


@pytest.mark.asyncio
@pytest.mark.parametrize("include_text", [False, True])
async def test_streaming_completion_raises_if_anthropic_never_sends_message_stop(include_text: bool) -> None:
    """A stream that ends without message_stop is incomplete, including an empty body."""
    body = _sse(*_text_stream_events("A traditional")) if include_text else b""
    provider = _streaming_provider(body)
    try:
        stream = await provider.acompletion(
            model="model-id",
            messages=[{"role": "user", "content": "Hello"}],
            stream=True,
            max_tokens=16,
        )
        assert isinstance(stream, AsyncIterator)
        chunks: list[Any] = []
        with pytest.raises(ProviderError, match="before Anthropic sent message_stop") as raised:
            await _consume(stream, chunks)
        assert raised.value.provider_name == "anthropic"
        assert _chunk_text(chunks) == ("A traditional" if include_text else "")
        assert _finish_reasons(chunks) == []
    finally:
        await provider.client.close()


@pytest.mark.asyncio
async def test_streaming_completion_raises_when_stop_reason_arrives_without_message_stop() -> None:
    """message_delta's stop reason is not the terminal signal; message_stop is."""
    body = _sse(
        *_text_stream_events("A traditional"),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        _message_delta_event(),
    )
    provider = _streaming_provider(body)
    try:
        stream = await provider.acompletion(
            model="model-id",
            messages=[{"role": "user", "content": "Hello"}],
            stream=True,
            max_tokens=16,
        )
        assert isinstance(stream, AsyncIterator)
        chunks: list[Any] = []
        with pytest.raises(ProviderError, match="before Anthropic sent message_stop"):
            await _consume(stream, chunks)
        assert _chunk_text(chunks) == "A traditional"
        assert _finish_reasons(chunks) == ["stop"]
    finally:
        await provider.client.close()


@pytest.mark.asyncio
async def test_streaming_completion_accepts_stream_that_sends_message_stop() -> None:
    body = _sse(
        *_text_stream_events("A traditional"),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        _message_delta_event(),
        _message_stop_event(),
    )
    provider = _streaming_provider(body)
    try:
        stream = await provider.acompletion(
            model="model-id",
            messages=[{"role": "user", "content": "Hello"}],
            stream=True,
            max_tokens=16,
        )
        assert isinstance(stream, AsyncIterator)
        chunks = [chunk async for chunk in stream]
        assert _chunk_text(chunks) == "A traditional"
        assert _finish_reasons(chunks) == ["stop"]
        assert chunks[-1].usage is not None
        assert chunks[-1].usage.completion_tokens == 2
    finally:
        await provider.client.close()


@pytest.mark.asyncio
async def test_streaming_completion_propagates_a_dropped_connection() -> None:
    """A transport failure is not reported as a missing message_stop."""
    provider = _streaming_provider(b"", stream=_ResettingByteStream(_sse(*_text_stream_events("A traditional"))))
    try:
        stream = await provider._acompletion(
            CompletionParams(
                model_id="model-id",
                messages=[{"role": "user", "content": "Hello"}],
                stream=True,
                max_tokens=16,
            )
        )
        assert isinstance(stream, AsyncIterator)
        chunks: list[Any] = []
        # anthropic 2.17 wraps a transport error raised mid-stream in APIConnectionError; older versions let it through.
        with pytest.raises((RuntimeError, APIConnectionError)) as exc_info:
            await _consume(stream, chunks)
        transport_error = exc_info.value if isinstance(exc_info.value, RuntimeError) else exc_info.value.__cause__
        assert isinstance(transport_error, RuntimeError)
        assert str(transport_error) == "connection reset"
        assert _chunk_text(chunks) == "A traditional"
    finally:
        await provider.client.close()


@pytest.mark.asyncio
async def test_streaming_completion_stopped_by_the_caller_does_not_raise() -> None:
    """Closing the stream after a partial read is the caller's choice, not a cut-off response."""
    provider = _streaming_provider(_sse(*_text_stream_events("A traditional")))
    try:
        stream = await provider._acompletion(
            CompletionParams(
                model_id="model-id",
                messages=[{"role": "user", "content": "Hello"}],
                stream=True,
                max_tokens=16,
            )
        )
        assert isinstance(stream, AsyncGenerator)
        seen = ""
        async for chunk in stream:
            seen += _chunk_text([chunk])
            if seen:
                break
        await stream.aclose()
        assert seen == "A traditional"
    finally:
        await provider.client.close()


@pytest.mark.asyncio
async def test_streaming_messages_raises_if_anthropic_never_sends_message_stop() -> None:
    provider = _streaming_provider(_sse(*_text_stream_events("A traditional")))
    try:
        stream = await provider.amessages(
            model="model-id",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=16,
            stream=True,
        )
        assert isinstance(stream, AsyncIterator)
        events: list[Any] = []
        with pytest.raises(ProviderError, match="Messages stream ended before Anthropic sent message_stop"):
            await _consume(stream, events)
        assert [event.type for event in events] == ["message_start", "content_block_start", "content_block_delta"]
    finally:
        await provider.client.close()


@pytest.mark.asyncio
async def test_streaming_messages_accepts_stream_that_sends_message_stop() -> None:
    body = _sse(
        *_text_stream_events("A traditional"),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        _message_delta_event(),
        _message_stop_event(),
    )
    provider = _streaming_provider(body)
    try:
        stream = await provider.amessages(
            model="model-id",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=16,
            stream=True,
        )
        assert isinstance(stream, AsyncIterator)
        events = [event async for event in stream]
        assert events[-1].type == "message_stop"
    finally:
        await provider.client.close()


def test_sync_streaming_completion_raises_if_anthropic_never_sends_message_stop() -> None:
    provider = _streaming_provider(_sse(*_text_stream_events("A traditional")))
    try:
        stream = provider.completion(
            model="model-id",
            messages=[{"role": "user", "content": "Hello"}],
            stream=True,
            max_tokens=16,
        )
        assert isinstance(stream, Iterator)
        chunks: list[Any] = []
        with pytest.raises(ProviderError, match="before Anthropic sent message_stop"):
            _consume_sync(stream, chunks)
        assert _chunk_text(chunks) == "A traditional"
    finally:
        asyncio.run(provider.client.close())


def test_sync_streaming_messages_raises_if_anthropic_never_sends_message_stop() -> None:
    provider = _streaming_provider(_sse(*_text_stream_events("A traditional")))
    try:
        stream = provider.messages(
            model="model-id",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=16,
            stream=True,
        )
        assert isinstance(stream, Iterator)
        events: list[Any] = []
        with pytest.raises(ProviderError, match="Messages stream ended before Anthropic sent message_stop"):
            _consume_sync(stream, events)
        assert [event.type for event in events] == ["message_start", "content_block_start", "content_block_delta"]
    finally:
        asyncio.run(provider.client.close())


@pytest.mark.asyncio
async def test_default_n_is_not_sent_to_messages_create() -> None:
    with mock_anthropic_provider() as mock_anthropic:
        provider = AnthropicProvider(api_key="test-api-key")
        await provider.acompletion(model="model-id", messages=[{"role": "user", "content": "Hello"}], n=1)

    mock_anthropic.return_value.messages.create.assert_awaited_once()
    assert "n" not in mock_anthropic.return_value.messages.create.call_args.kwargs


@pytest.mark.asyncio
async def test_default_n_is_not_sent_to_messages_stream() -> None:
    async def stopped_events() -> AsyncIterator[Any]:
        yield MessageStopEvent(type="message_stop")

    @asynccontextmanager
    async def stopped_stream() -> AsyncIterator[AsyncIterator[Any]]:
        yield stopped_events()

    with mock_anthropic_provider() as mock_anthropic:
        mock_anthropic.return_value.messages.stream = Mock(return_value=stopped_stream())
        provider = AnthropicProvider(api_key="test-api-key")
        stream = cast(
            "AsyncIterator[Any]",
            await provider.acompletion(
                model="model-id", messages=[{"role": "user", "content": "Hello"}], n=1, stream=True
            ),
        )
        async for _ in stream:
            pass

    mock_anthropic.return_value.messages.stream.assert_called_once()
    assert "n" not in mock_anthropic.return_value.messages.stream.call_args.kwargs


@pytest.mark.asyncio
async def test_n_greater_than_one_raises_before_calling_anthropic() -> None:
    with mock_anthropic_provider() as mock_anthropic:
        provider = AnthropicProvider(api_key="test-api-key")
        with pytest.raises(UnsupportedParameterError, match="'n' is not supported for anthropic"):
            await provider.acompletion(model="model-id", messages=[{"role": "user", "content": "Hello"}], n=2)

    mock_anthropic.return_value.messages.create.assert_not_called()


@pytest.mark.asyncio
async def test_api_key_is_not_sent_to_the_host_a_redirect_names() -> None:
    seen: dict[str, tuple[str | None, bool]] = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        leaked = any("secret" in value for value in request.headers.values())
        seen[request.url.host] = (request.headers.get("x-api-key"), leaked)
        if request.url.host == "api.example.com":
            return httpx2.Response(307, headers={"location": "https://other.example.net/v1/messages"})
        return httpx2.Response(400, json={})

    http_client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler), follow_redirects=True)
    provider = AnthropicProvider(
        api_key="secret", api_base="https://api.example.com", http_client=http_client, max_retries=0
    )

    with pytest.raises(APIStatusError):
        await provider.client.messages.create(
            model="model-id",
            max_tokens=1,
            messages=[{"role": "user", "content": "hi"}],
            # Anthropic SDK 2.x sends the key as a bearer token, which httpx2 removes by itself.
            # The explicit header makes every SDK version depend on the provider's hook.
            extra_headers={"x-api-key": "secret"},
        )

    assert seen == {"api.example.com": ("secret", True), "other.example.net": (None, False)}


@pytest.mark.parametrize(
    "block_order",
    [
        "thinking",
        [None],
        [{"type": "tool_use", "id": "toolu_Paris"}],
        [{"type": "tool_use", "id": "toolu_Paris"}, {"type": "thinking"}, {"type": "text"}],
        [{"type": "tool_use", "id": "toolu_Paris"}, {"type": "thinking"}, {"type": "text", "length": -1}],
        [{"type": "tool_use", "id": "toolu_Paris"}, {"type": "thinking"}],
    ],
)
def test_unusable_block_order_is_ignored(block_order: Any) -> None:
    message = _stored_message([_thinking("a"), _text("Hi. "), _tool_use("Paris")], streamed=False)
    message["extra_content"]["anthropic"]["block_order"] = block_order

    assert _sent_blocks(message) == [_thinking("a"), _text("Hi. "), _tool_use("Paris")]


@pytest.mark.parametrize("streamed", [False, True], ids=["response", "stream"])
def test_whitespace_between_thinking_blocks_is_not_sent_as_a_text_block(streamed: bool) -> None:
    """Anthropic rejects a text block that is only whitespace."""
    message = _stored_message([_thinking("a"), _text("\n\n"), _thinking("b"), _tool_use("Paris")], streamed=streamed)

    assert _sent_blocks(message) == [_thinking("a"), _thinking("b"), _tool_use("Paris")]


def _schema_failure_events() -> bytes:
    return _sse(
        *_text_stream_events('{"a":'),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "schema_enforcement_failed", "stop_sequence": None},
                "usage": {"output_tokens": 2},
            },
        ),
        _message_stop_event(),
    )


def _schema_failure_provider() -> AnthropicProvider:
    def handle(request: httpx2.Request) -> httpx2.Response:
        message = {
            **_ANTHROPIC_STREAM_MESSAGE,
            "content": [{"type": "text", "text": '{"a":'}],
            "stop_reason": "schema_enforcement_failed",
        }
        return httpx2.Response(200, json=message)

    return AnthropicProvider(
        api_key="test-key",
        api_base="https://anthropic.test",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handle)),
    )


class _SchemaFailureAnswer(BaseModel):
    a: int


@pytest.mark.asyncio
@pytest.mark.parametrize("response_format", [None, _SchemaFailureAnswer])
async def test_completion_raises_on_schema_enforcement_failed(response_format: type[BaseModel] | None) -> None:
    provider = _schema_failure_provider()
    try:
        with pytest.raises(ProviderError, match="Discard the response") as raised:
            await provider.acompletion(
                model="model-id",
                messages=[{"role": "user", "content": "Hello"}],
                response_format=response_format,
                max_tokens=16,
            )
        assert raised.value.code == "schema_enforcement_failed"
        assert raised.value.provider_name == "anthropic"
    finally:
        await provider.client.close()


@pytest.mark.asyncio
async def test_streaming_completion_raises_on_schema_enforcement_failed() -> None:
    provider = _streaming_provider(_schema_failure_events())
    try:
        stream = await provider.acompletion(
            model="model-id",
            messages=[{"role": "user", "content": "Hello"}],
            stream=True,
            max_tokens=16,
        )
        assert isinstance(stream, AsyncIterator)
        chunks: list[Any] = []
        with pytest.raises(ProviderError, match="Discard the response") as raised:
            await _consume(stream, chunks)
        assert raised.value.code == "schema_enforcement_failed"
        assert raised.value.provider_name == "anthropic"
        assert _chunk_text(chunks) == '{"a":'
        assert _finish_reasons(chunks) == []
    finally:
        await provider.client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "output_format",
    [None, {"format": {"type": "json_schema", "schema": {"type": "object", "properties": {}}}}],
)
async def test_messages_passes_schema_enforcement_failed_through(output_format: dict[str, Any] | None) -> None:
    provider = _schema_failure_provider()
    try:
        response = await provider.amessages(
            model="model-id",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=16,
            output_format=output_format,
        )
        assert not isinstance(response, AsyncIterator)
        assert response.stop_reason == "schema_enforcement_failed"
    finally:
        await provider.client.close()


@pytest.mark.asyncio
async def test_messages_stream_passes_schema_enforcement_failed_through() -> None:
    provider = _streaming_provider(_schema_failure_events())
    try:
        stream = await provider.amessages(
            model="model-id",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=16,
            stream=True,
        )
        assert isinstance(stream, AsyncIterator)
        events: list[Any] = []
        await _consume(stream, events)
        assert [event.delta.stop_reason for event in events if event.type == "message_delta"] == [
            "schema_enforcement_failed"
        ]
    finally:
        await provider.client.close()
