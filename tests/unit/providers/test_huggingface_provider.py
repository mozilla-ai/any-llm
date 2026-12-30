from collections.abc import AsyncGenerator
from contextlib import contextmanager
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

import pytest
from openai.types.chat.chat_completion_message_function_tool_call import (
    ChatCompletionMessageFunctionToolCall as OpenAIChatCompletionMessageFunctionToolCall,
)
from openai.types.model import Model as OpenAIModel

from any_llm.exceptions import IncompleteStreamError
from any_llm.providers.huggingface.huggingface import HuggingfaceProvider
from any_llm.providers.huggingface.utils import _create_openai_chunk_from_huggingface_chunk
from any_llm.types.completion import ChatCompletion, ChatCompletionChunk, CompletionParams
from any_llm.types.model import Model


@contextmanager
def mock_huggingface_provider():  # type: ignore[no-untyped-def]
    from huggingface_hub import ChatCompletionOutput

    with (
        patch("any_llm.providers.huggingface.huggingface.AsyncInferenceClient") as mock_huggingface,
    ):
        async_mock = AsyncMock()
        mock_huggingface.return_value = async_mock
        async_mock.chat_completion.return_value = ChatCompletionOutput.parse_obj_as_instance(
            {
                "id": "hf-response-id",
                "created": 0,
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "ok", "tool_calls": None},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            }
        )
        yield mock_huggingface


@pytest.mark.asyncio
async def test_huggingface_with_api_base() -> None:
    api_key = "test-api-key"
    api_base = "https://test.huggingface.co"
    messages = [{"role": "user", "content": "Hello"}]

    with mock_huggingface_provider() as mock_huggingface:
        provider = HuggingfaceProvider(api_key=api_key, api_base=api_base)
        await provider._acompletion(CompletionParams(model_id="model-id", messages=messages, max_tokens=100))
        mock_huggingface.assert_called_with(base_url=api_base, token=api_key)


@pytest.mark.asyncio
async def test_huggingface_with_max_tokens() -> None:
    api_key = "test-api-key"
    messages = [{"role": "user", "content": "Hello"}]

    with mock_huggingface_provider() as mock_huggingface:
        provider = HuggingfaceProvider(api_key=api_key)
        await provider._acompletion(CompletionParams(model_id="model-id", messages=messages, max_tokens=100))

        mock_huggingface.assert_called_with(base_url=None, token=api_key)


async def _chat_completion_kwargs(
    stream: bool,
    *,
    max_tokens: int | None = None,
    max_completion_tokens: int | None = None,
    stop: str | list[str] | None = None,
) -> dict[str, Any]:
    async def empty_stream() -> AsyncGenerator[Any]:
        return
        yield

    with mock_huggingface_provider() as mock_huggingface:
        chat_completion = mock_huggingface.return_value.chat_completion
        if stream:
            chat_completion.return_value = empty_stream()
        provider = HuggingfaceProvider(api_key="test-api-key")
        result = await provider._acompletion(
            CompletionParams(
                model_id="model-id",
                messages=[{"role": "user", "content": "Hello"}],
                stream=stream,
                max_tokens=max_tokens,
                max_completion_tokens=max_completion_tokens,
                stop=stop,
            )
        )
        if stream:
            async for _ in result:  # type: ignore[union-attr]
                pass
    return dict(chat_completion.call_args.kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize(("stop", "expected"), [("END", ["END"]), (["END", "STOP"], ["END", "STOP"])])
async def test_huggingface_stop_is_sent_as_a_list(stream: bool, stop: str | list[str], expected: list[str]) -> None:
    call_kwargs = await _chat_completion_kwargs(stream, stop=stop)

    assert call_kwargs["stop"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
async def test_huggingface_max_completion_tokens_is_sent_as_max_tokens(stream: bool) -> None:
    call_kwargs = await _chat_completion_kwargs(stream, max_completion_tokens=77)

    assert call_kwargs["max_tokens"] == 77
    assert "max_completion_tokens" not in call_kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
async def test_huggingface_max_completion_tokens_wins_over_max_tokens(stream: bool) -> None:
    call_kwargs = await _chat_completion_kwargs(stream, max_tokens=33, max_completion_tokens=77)

    assert call_kwargs["max_tokens"] == 77
    assert "max_completion_tokens" not in call_kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
async def test_huggingface_max_tokens_is_still_sent(stream: bool) -> None:
    call_kwargs = await _chat_completion_kwargs(stream, max_tokens=33)

    assert call_kwargs["max_tokens"] == 33
    assert "max_completion_tokens" not in call_kwargs


@pytest.mark.asyncio
async def test_huggingface_reasoning_effort_travels_in_extra_body() -> None:
    """The inference client has no `reasoning_effort` argument, so it goes through `extra_body`."""
    with mock_huggingface_provider() as mock_huggingface:
        provider = HuggingfaceProvider(api_key="test-api-key")
        await provider._acompletion(
            CompletionParams(
                model_id="deepseek-ai/DeepSeek-V4.1-Flash",
                messages=[{"role": "user", "content": "Hello"}],
                reasoning_effort="high",
            )
        )

    call_kwargs = mock_huggingface.return_value.chat_completion.call_args.kwargs
    assert "reasoning_effort" not in call_kwargs
    assert call_kwargs["extra_body"] == {"reasoning_effort": "high"}


@pytest.mark.asyncio
@pytest.mark.parametrize("reasoning_effort", ["auto", "none"])
async def test_huggingface_unspecified_reasoning_effort_is_dropped(reasoning_effort: str) -> None:
    with mock_huggingface_provider() as mock_huggingface:
        provider = HuggingfaceProvider(api_key="test-api-key")
        await provider._acompletion(
            CompletionParams(
                model_id="deepseek-ai/DeepSeek-V4.1-Flash",
                messages=[{"role": "user", "content": "Hello"}],
                reasoning_effort=reasoning_effort,  # type: ignore[arg-type]
            )
        )

    call_kwargs = mock_huggingface.return_value.chat_completion.call_args.kwargs
    assert "reasoning_effort" not in call_kwargs
    assert "extra_body" not in call_kwargs


@pytest.mark.asyncio
async def test_huggingface_reasoning_effort_merges_with_caller_extra_body() -> None:
    with mock_huggingface_provider() as mock_huggingface:
        provider = HuggingfaceProvider(api_key="test-api-key")
        await provider._acompletion(
            CompletionParams(
                model_id="deepseek-ai/DeepSeek-V4.1-Flash",
                messages=[{"role": "user", "content": "Hello"}],
                reasoning_effort="medium",
            ),
            extra_body={"chat_template_kwargs": {"enable_thinking": True}},
        )

    call_kwargs = mock_huggingface.return_value.chat_completion.call_args.kwargs
    assert call_kwargs["extra_body"] == {
        "chat_template_kwargs": {"enable_thinking": True},
        "reasoning_effort": "medium",
    }


@pytest.mark.asyncio
async def test_huggingface_with_timeout() -> None:
    api_key = "test-api-key"
    messages = [{"role": "user", "content": "Hello"}]
    with mock_huggingface_provider() as mock_huggingface:
        provider = HuggingfaceProvider(api_key=api_key, timeout=10)
        await provider._acompletion(CompletionParams(model_id="model-id", messages=messages, max_tokens=100))
        mock_huggingface.assert_called_with(base_url=None, token=api_key, timeout=10)


def test_huggingface_bill_to_reaches_both_clients() -> None:
    api_key = "test-api-key"
    with (
        patch("any_llm.providers.huggingface.huggingface.AsyncInferenceClient") as mock_inference,
        patch("any_llm.providers.huggingface.huggingface.AsyncOpenAI") as mock_openai,
    ):
        provider = HuggingfaceProvider(api_key=api_key, bill_to="my-org", timeout=10)

    mock_inference.assert_called_once_with(base_url=None, token=api_key, bill_to="my-org", timeout=10)
    mock_openai.assert_called_once_with(
        base_url=HuggingfaceProvider.OPENRESPONSES_ROUTER_URL,
        api_key=api_key,
        default_headers={"X-HF-Bill-To": "my-org"},
        timeout=10,
    )
    assert "bill_to" not in provider.kwargs


def test_huggingface_without_bill_to_bills_the_token_account() -> None:
    api_key = "test-api-key"
    with (
        patch("any_llm.providers.huggingface.huggingface.AsyncInferenceClient") as mock_inference,
        patch("any_llm.providers.huggingface.huggingface.AsyncOpenAI") as mock_openai,
    ):
        HuggingfaceProvider(api_key=api_key)

    mock_inference.assert_called_once_with(base_url=None, token=api_key)
    mock_openai.assert_called_once_with(base_url=HuggingfaceProvider.OPENRESPONSES_ROUTER_URL, api_key=api_key)


@pytest.mark.asyncio
async def test_huggingface_extracts_multiple_tag_types() -> None:
    """Test that different reasoning tag formats are all extracted correctly."""
    from huggingface_hub import ChatCompletionOutput

    api_key = "test-api-key"
    messages = [{"role": "user", "content": "Solve this problem"}]

    test_cases = [
        ("<think>First thought</think>\n\nAnswer", "First thought"),
        ("<thinking>Second thought</thinking>\n\nAnswer", "Second thought"),
        ("<chain_of_thought>Step by step</chain_of_thought>\n\nAnswer", "Step by step"),
    ]

    for content_with_tags, expected_reasoning in test_cases:
        with patch("any_llm.providers.huggingface.huggingface.AsyncInferenceClient") as mock_huggingface:
            async_mock = AsyncMock()
            mock_huggingface.return_value = async_mock
            async_mock.chat_completion.return_value = ChatCompletionOutput.parse_obj_as_instance(
                {
                    "id": "hf-response-id",
                    "created": 0,
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": content_with_tags, "tool_calls": None},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
                }
            )

            provider = HuggingfaceProvider(api_key=api_key)
            result = await provider._acompletion(CompletionParams(model_id="model-id", messages=messages))
            assert isinstance(result, ChatCompletion)
            assert result.choices[0].message.content == "Answer"
            assert result.choices[0].message.reasoning is not None
            assert result.choices[0].message.reasoning.content == expected_reasoning


@pytest.mark.asyncio
async def test_huggingface_extracts_think_tags_streaming() -> None:
    """Test that <think> tags split across chunks are properly extracted in streaming mode."""
    api_key = "test-api-key"
    messages = [{"role": "user", "content": "What is 2+2?"}]

    async def mock_stream() -> AsyncGenerator[Any]:
        from huggingface_hub.inference._generated.types import (  # type: ignore[attr-defined]
            ChatCompletionStreamOutput,
            ChatCompletionStreamOutputChoice,
            ChatCompletionStreamOutputDelta,
        )

        chunks = [
            "<th",
            "ink>",
            "Let me ",
            "calculate",
            " this.",
            "</think>",
            "\n\nThe ",
            "answer ",
            "is 4.",
        ]

        for i, chunk_text in enumerate(chunks):
            yield ChatCompletionStreamOutput(
                id=f"chunk-{i}",
                choices=[
                    ChatCompletionStreamOutputChoice(
                        index=0,
                        delta=ChatCompletionStreamOutputDelta(content=chunk_text, role="assistant"),
                        finish_reason="stop" if i == len(chunks) - 1 else None,
                    )
                ],
                created=0,
                model="test-model",
                system_fingerprint="test-fingerprint",
            )

    with patch("any_llm.providers.huggingface.huggingface.AsyncInferenceClient") as mock_huggingface:
        async_mock = AsyncMock()
        mock_huggingface.return_value = async_mock
        async_mock.chat_completion.return_value = mock_stream()

        provider = HuggingfaceProvider(api_key=api_key)
        result = await provider._acompletion(CompletionParams(model_id="model-id", messages=messages, stream=True))

        full_content = ""
        full_reasoning = ""
        assert hasattr(result, "__aiter__")

        async for chunk in result:
            assert isinstance(chunk, ChatCompletionChunk)
            if len(chunk.choices) > 0:
                if chunk.choices[0].delta.content:
                    full_content += chunk.choices[0].delta.content
                if chunk.choices[0].delta.reasoning:
                    full_reasoning += chunk.choices[0].delta.reasoning.content

        assert full_content.strip() == "The answer is 4."
        assert full_reasoning == "Let me calculate this."


def make_hf_chunk(
    content: str | None = None,
    role: str = "assistant",
    tool_calls: list[Any] | None = None,
    reasoning: dict[str, str] | None = None,
    finish_reason: str | None = "stop",
    usage: dict[str, Any] | None = None,
) -> Mock:
    """Create a mock HuggingFace streaming chunk for testing."""
    delta_mock = Mock()
    delta_mock.content = content
    delta_mock.role = role
    delta_mock.tool_calls = tool_calls
    if reasoning is not None:
        delta_mock.reasoning = reasoning

    choice_mock = Mock()
    choice_mock.index = 0
    choice_mock.delta = delta_mock
    choice_mock.finish_reason = finish_reason

    from huggingface_hub import ChatCompletionStreamOutputUsage

    usage_mock = ChatCompletionStreamOutputUsage.parse_obj_as_instance(usage) if usage else None

    chunk_mock = Mock()
    chunk_mock.choices = [choice_mock]
    chunk_mock.created = 123456
    chunk_mock.model = "test-model"
    chunk_mock.usage = usage_mock

    return chunk_mock


def make_tool_call_mock(
    tc_id: str | None = "call-123",
    index: int | None = 0,
    name: str | None = "function",
    arguments: str = "{}",
    has_function: bool = True,
) -> Mock:
    """Create a mock tool call for testing."""
    tool_call_mock = Mock()
    tool_call_mock.id = tc_id
    tool_call_mock.index = index
    if has_function:
        func_mock = Mock()
        func_mock.name = name
        func_mock.arguments = arguments
        tool_call_mock.function = func_mock
    else:
        tool_call_mock.function = None
    return tool_call_mock


def test_create_openai_chunk_with_tool_calls() -> None:
    """Test streaming chunk handles tool calls correctly."""
    tool_call = make_tool_call_mock(tc_id="call-123", index=0, name="get_weather", arguments='{"location": "Paris"}')
    chunk = make_hf_chunk(
        tool_calls=[tool_call],
        finish_reason="tool_calls",
        usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    )

    result = _create_openai_chunk_from_huggingface_chunk(chunk)

    assert len(result.choices) == 1
    assert result.choices[0].delta.tool_calls is not None
    assert len(result.choices[0].delta.tool_calls) == 1
    tc = result.choices[0].delta.tool_calls[0]
    assert tc.id == "call-123"
    assert tc.index == 0
    assert tc.function is not None
    assert tc.function.name == "get_weather"
    assert tc.function.arguments == '{"location": "Paris"}'


def test_create_openai_chunk_with_tool_calls_missing_id() -> None:
    """Test streaming chunk generates id when tool call id is missing."""
    tool_call = make_tool_call_mock(tc_id=None, index=None, name="search", arguments="{}")
    chunk = make_hf_chunk(tool_calls=[tool_call], finish_reason="tool_calls")

    result = _create_openai_chunk_from_huggingface_chunk(chunk)

    assert result.choices[0].delta.tool_calls is not None
    tc = result.choices[0].delta.tool_calls[0]
    assert tc.id is not None
    assert tc.id.startswith("call_")


def test_create_openai_chunk_with_tool_calls_missing_function() -> None:
    """Test streaming chunk handles tool call without function."""
    tool_call = make_tool_call_mock(tc_id="call-456", index=0, has_function=False)
    chunk = make_hf_chunk(tool_calls=[tool_call], finish_reason="tool_calls")

    result = _create_openai_chunk_from_huggingface_chunk(chunk)

    assert result.choices[0].delta.tool_calls is not None
    tc = result.choices[0].delta.tool_calls[0]
    assert tc.function is not None
    assert tc.function.name == ""
    assert tc.function.arguments == ""


def test_create_openai_chunk_keeps_streamed_tool_call_id_on_first_delta_only() -> None:
    """Argument deltas after a call's first delta carry no id, so clients joining deltas by id see one call."""
    first = make_tool_call_mock(tc_id="call_01a1", index=0, name="get_weather", arguments="")
    second = make_tool_call_mock(tc_id=None, index=0, name=None, arguments="{")
    third = make_tool_call_mock(tc_id=None, index=0, name=None, arguments='"location":"Paris"}')

    deltas = [
        _create_openai_chunk_from_huggingface_chunk(make_hf_chunk(tool_calls=[tc], finish_reason=None))
        .choices[0]
        .delta.tool_calls[0]  # type: ignore[index]
        for tc in (first, second, third)
    ]

    assert [delta.id for delta in deltas] == ["call_01a1", None, None]
    assert [delta.type for delta in deltas] == ["function", None, None]
    assert "".join(delta.function.arguments or "" for delta in deltas) == '{"location":"Paris"}'  # type: ignore[union-attr]


def test_create_openai_chunk_with_reasoning_dict() -> None:
    """Test streaming chunk handles reasoning as dict format."""
    chunk = make_hf_chunk(content="Answer", reasoning={"content": "Thinking..."})

    result = _create_openai_chunk_from_huggingface_chunk(chunk)

    assert result.choices[0].delta.content == "Answer"
    assert result.choices[0].delta.reasoning is not None
    assert result.choices[0].delta.reasoning.content == "Thinking..."


def test_create_openai_chunk_without_usage() -> None:
    """Test streaming chunk handles missing usage metadata."""
    chunk = make_hf_chunk(content="Hello")

    result = _create_openai_chunk_from_huggingface_chunk(chunk)

    assert result.usage is None
    assert result.choices[0].delta.content == "Hello"


@pytest.mark.asyncio
@pytest.mark.parametrize("indexes", [[1], [1, 0], [0], []])
async def test_stream_preserves_choice_indexes(indexes: list[int]) -> None:
    from huggingface_hub.inference._generated.types.chat_completion import (
        ChatCompletionStreamOutput,
        ChatCompletionStreamOutputChoice,
        ChatCompletionStreamOutputDelta,
    )

    async def stream() -> AsyncGenerator[ChatCompletionStreamOutput]:
        yield ChatCompletionStreamOutput(
            id="hf-chunk",
            created=0,
            model="test-model",
            system_fingerprint="",
            choices=[
                ChatCompletionStreamOutputChoice(
                    index=index,
                    delta=ChatCompletionStreamOutputDelta(role="assistant", content=f"choice {index}"),
                    finish_reason="stop",
                )
                for index in indexes
            ],
        )

    with mock_huggingface_provider() as mock_huggingface:
        mock_huggingface.return_value.chat_completion.return_value = stream()
        provider = HuggingfaceProvider(api_key="test-api-key")
        result = await provider.acompletion(
            model="test-model", messages=[{"role": "user", "content": "Hello"}], stream=True, n=2
        )
        chunks = [chunk async for chunk in result]

    assert [(choice.index, choice.delta.content) for chunk in chunks for choice in chunk.choices] == [
        (index, f"choice {index}") for index in indexes
    ]


def _hf_stream_chunk(finish_reason: str | None, *, choices: bool = True) -> Any:
    from huggingface_hub.inference._generated.types.chat_completion import (
        ChatCompletionStreamOutput,
        ChatCompletionStreamOutputChoice,
        ChatCompletionStreamOutputDelta,
    )

    return ChatCompletionStreamOutput(
        id="hf-chunk",
        created=0,
        model="test-model",
        system_fingerprint="",
        choices=[
            ChatCompletionStreamOutputChoice(
                index=0,
                delta=ChatCompletionStreamOutputDelta(role="assistant", content="Hi"),
                finish_reason=finish_reason,
            )
        ]
        if choices
        else [],
    )


async def _hf_completion_stream(chunks: list[Any]) -> AsyncGenerator[ChatCompletionChunk]:
    async def stream() -> AsyncGenerator[Any]:
        for chunk in chunks:
            yield chunk

    with mock_huggingface_provider() as mock_huggingface:
        mock_huggingface.return_value.chat_completion.return_value = stream()
        provider = HuggingfaceProvider(api_key="test-api-key")
        result = await provider.acompletion(
            model="test-model", messages=[{"role": "user", "content": "Hello"}], stream=True
        )
        async for chunk in result:
            yield chunk


@pytest.mark.asyncio
async def test_stream_raises_when_it_ends_before_finish_reason() -> None:
    stream = _hf_completion_stream([_hf_stream_chunk(None), _hf_stream_chunk(None)])

    assert [(await anext(stream)).choices[0].delta.content for _ in range(2)] == ["Hi", "Hi"]
    with pytest.raises(IncompleteStreamError, match=r"finish_reason for choice\(s\) \[0\]"):
        await anext(stream)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "chunks",
    [
        [_hf_stream_chunk(None), _hf_stream_chunk("stop")],
        [_hf_stream_chunk("stop"), _hf_stream_chunk(None)],
        [_hf_stream_chunk("stop"), _hf_stream_chunk(None, choices=False)],
        [],
    ],
    ids=["finished", "choice-repeated-after-finish", "trailing-usage-only", "empty"],
)
async def test_stream_ends_normally(chunks: list[Any]) -> None:
    assert len([chunk async for chunk in _hf_completion_stream(chunks)]) == len(chunks)


@pytest.mark.asyncio
async def test_streamed_chunks_share_one_id() -> None:
    """OpenAI clients group a stream by id, so every chunk must reuse the stream's id."""

    first = [
        chunk
        async for chunk in _hf_completion_stream(
            [_hf_stream_chunk(None), _hf_stream_chunk(None), _hf_stream_chunk("stop")]
        )
    ]
    second = [chunk async for chunk in _hf_completion_stream([_hf_stream_chunk(None), _hf_stream_chunk("stop")])]

    assert len(first) == 3
    assert len({chunk.id for chunk in first}) == 1
    assert first[0].id.startswith("chatcmpl-")
    # Separate completions keep separate ids.
    assert second[0].id != first[0].id


def _make_openai_response(text: str):  # type: ignore[no-untyped-def]
    from openai.types.responses import ResponseOutputMessage, ResponseOutputText

    from any_llm.types.responses import Response

    message = ResponseOutputMessage(
        id="msg-1",
        type="message",
        role="assistant",
        status="completed",
        content=[ResponseOutputText(type="output_text", text=text, annotations=[])],
    )
    return Response(
        id="resp-1",
        created_at=0,
        model="test-model",
        object="response",
        output=[message],
        parallel_tool_calls=False,
        tool_choice="auto",
        tools=[],
    )


@pytest.mark.asyncio
async def test_huggingface_aresponses_basemodel_uses_parse() -> None:
    from pydantic import BaseModel

    from any_llm.types.responses import ParsedResponse
    from any_llm.utils.structured_output import parse_responses_output

    class City(BaseModel):
        city_name: str

    parsed = parse_responses_output(_make_openai_response('{"city_name": "Paris"}'), City)

    with (
        patch("any_llm.providers.huggingface.huggingface.AsyncInferenceClient"),
        patch("any_llm.providers.huggingface.huggingface.AsyncOpenAI") as mock_openai,
    ):
        client = AsyncMock()
        client.responses.parse = AsyncMock(return_value=parsed)
        client.responses.create = AsyncMock()
        mock_openai.return_value = client

        provider = HuggingfaceProvider(api_key="test-api-key")
        result = await provider.aresponses("model", "capital of France?", response_format=City)

    client.responses.parse.assert_awaited_once()
    assert client.responses.parse.call_args.kwargs["text_format"] is City
    client.responses.create.assert_not_called()
    assert isinstance(result, ParsedResponse)
    assert result.output_parsed is not None
    assert result.output_parsed.city_name == "Paris"


@pytest.mark.asyncio
async def test_huggingface_aresponses_dataclass_uses_create_and_is_parsed() -> None:
    import dataclasses

    from any_llm.types.responses import ParsedResponse

    @dataclasses.dataclass
    class City:
        city_name: str

    with (
        patch("any_llm.providers.huggingface.huggingface.AsyncInferenceClient"),
        patch("any_llm.providers.huggingface.huggingface.AsyncOpenAI") as mock_openai,
    ):
        client = AsyncMock()
        client.responses.create = AsyncMock(return_value=_make_openai_response('{"city_name": "Paris"}'))
        client.responses.parse = AsyncMock()
        mock_openai.return_value = client

        provider = HuggingfaceProvider(api_key="test-api-key")
        result = await provider.aresponses("model", "capital of France?", response_format=City)

    client.responses.parse.assert_not_called()
    assert client.responses.create.call_args.kwargs["text"]["format"]["type"] == "json_schema"
    assert isinstance(result, ParsedResponse)
    assert result.output_parsed is not None
    assert result.output_parsed.city_name == "Paris"


@pytest.mark.asyncio
async def test_huggingface_aresponses_dict_passthrough_sets_text_format() -> None:
    with (
        patch("any_llm.providers.huggingface.huggingface.AsyncInferenceClient"),
        patch("any_llm.providers.huggingface.huggingface.AsyncOpenAI") as mock_openai,
        patch("any_llm.providers.huggingface.huggingface.ResponseResource") as mock_resource,
    ):
        client = AsyncMock()
        client.responses.create = AsyncMock(return_value=_make_openai_response("{}"))
        mock_openai.return_value = client
        sentinel = object()
        mock_resource.model_validate.return_value = sentinel

        provider = HuggingfaceProvider(api_key="test-api-key")
        response_format = {"type": "json_schema", "name": "City", "schema": {"type": "object"}}
        result = await provider.aresponses("model", "hi", response_format=response_format)

    assert client.responses.create.call_args.kwargs["text"] == {"format": response_format}
    # Non-structured dict path converts the OpenAI Response into a ResponseResource.
    assert result is sentinel


@pytest.mark.asyncio
async def test_huggingface_aresponses_without_response_format() -> None:
    with (
        patch("any_llm.providers.huggingface.huggingface.AsyncInferenceClient"),
        patch("any_llm.providers.huggingface.huggingface.AsyncOpenAI") as mock_openai,
        patch("any_llm.providers.huggingface.huggingface.ResponseResource") as mock_resource,
    ):
        client = AsyncMock()
        client.responses.create = AsyncMock(return_value=_make_openai_response("{}"))
        mock_openai.return_value = client
        mock_resource.model_validate.return_value = object()

        provider = HuggingfaceProvider(api_key="test-api-key")
        await provider.aresponses("model", "hi")

    client.responses.parse.assert_not_called()
    assert "text" not in client.responses.create.call_args.kwargs


@pytest.mark.asyncio
async def test_huggingface_tool_call_with_null_arguments() -> None:
    """HF returns arguments=None for no-arg tool calls; coerce to a string so parsing succeeds.

    Regression for the agent-loop failure where ChatCompletionMessage validation rejected
    a tool call whose function.arguments was null.
    """
    from huggingface_hub import ChatCompletionOutput

    messages = [{"role": "user", "content": "What is the date?"}]

    with mock_huggingface_provider() as mock_huggingface:
        mock_huggingface.return_value.chat_completion.return_value = ChatCompletionOutput.parse_obj_as_instance(
            {
                "id": "hf-response-id",
                "created": 0,
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call-1",
                                    "type": "function",
                                    "function": {"name": "get_current_date", "arguments": None},
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            }
        )
        provider = HuggingfaceProvider(api_key="test-api-key")
        result = await provider._acompletion(CompletionParams(model_id="model-id", messages=messages))

    assert isinstance(result, ChatCompletion)
    tool_calls = result.choices[0].message.tool_calls
    assert tool_calls is not None
    tool_call = tool_calls[0]
    assert isinstance(tool_call, OpenAIChatCompletionMessageFunctionToolCall)
    assert tool_call.function.arguments == "{}"


@pytest.mark.asyncio
async def test_huggingface_list_models_reads_the_router_listing() -> None:
    served = [Model(id="swiss-ai/Apertus-70B-Instruct-2509", created=0, object="model", owned_by="swiss-ai")]
    with (
        mock_huggingface_provider(),
        patch("any_llm.providers.huggingface.huggingface.AsyncOpenAI") as mock_openai,
        patch("any_llm.providers.huggingface.huggingface.HfApi") as mock_hf_api,
    ):
        router = mock_openai.return_value.__aenter__.return_value
        router.models.list = AsyncMock(return_value=Mock(data=served))
        provider = HuggingfaceProvider(api_key="test-api-key", timeout=10)

        models = await provider._alist_models()

    assert models == served
    mock_openai.assert_any_call(base_url=HuggingfaceProvider.MODELS_ROUTER_URL, api_key="test-api-key", timeout=10)
    mock_hf_api.assert_not_called()


@pytest.mark.asyncio
async def test_huggingface_list_models_returns_any_llm_models_from_the_router() -> None:
    served = [OpenAIModel(id="swiss-ai/Apertus-70B-Instruct-2509", created=0, object="model", owned_by="swiss-ai")]
    with (
        mock_huggingface_provider(),
        patch("any_llm.providers.huggingface.huggingface.AsyncOpenAI") as mock_openai,
    ):
        router = mock_openai.return_value.__aenter__.return_value
        router.models.list = AsyncMock(return_value=Mock(data=served))
        provider = HuggingfaceProvider(api_key="test-api-key")

        models = await provider._alist_models()

    assert [type(model) for model in models] == [Model]
    assert models[0].id == "swiss-ai/Apertus-70B-Instruct-2509"


@pytest.mark.asyncio
async def test_huggingface_list_models_with_hub_filters_searches_the_hub() -> None:
    with (
        mock_huggingface_provider(),
        patch("any_llm.providers.huggingface.huggingface.HfApi") as mock_hf_api,
    ):
        mock_hf_api.return_value.list_models.return_value = [
            Mock(id="swiss-ai/Apertus-v1.5-70B", created_at=None),
        ]
        provider = HuggingfaceProvider(api_key="test-api-key")

        models = await provider._alist_models(search="Apertus")

    mock_hf_api.return_value.list_models.assert_called_once_with(search="Apertus", inference="warm", limit=20)
    assert [model.id for model in models] == ["swiss-ai/Apertus-v1.5-70B"]


_USAGE_WITH_DETAILS = {
    "prompt_tokens": 10,
    "completion_tokens": 5,
    "total_tokens": 15,
    "prompt_tokens_details": {"cached_tokens": 4},
    "completion_tokens_details": {"reasoning_tokens": 2},
}


@pytest.mark.asyncio
async def test_huggingface_completion_keeps_cached_and_reasoning_tokens() -> None:
    from huggingface_hub import ChatCompletionOutput

    with mock_huggingface_provider() as mock_huggingface:
        mock_huggingface.return_value.chat_completion.return_value = ChatCompletionOutput.parse_obj_as_instance(
            {
                "id": "hf-response-id",
                "created": 0,
                "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": _USAGE_WITH_DETAILS,
            }
        )
        provider = HuggingfaceProvider(api_key="test-api-key")
        result = await provider._acompletion(
            CompletionParams(model_id="model-id", messages=[{"role": "user", "content": "Hello"}])
        )

    assert isinstance(result, ChatCompletion)
    usage = result.usage
    assert usage is not None
    assert usage.prompt_tokens_details is not None
    assert usage.prompt_tokens_details.cached_tokens == 4
    assert usage.completion_tokens_details is not None
    assert usage.completion_tokens_details.reasoning_tokens == 2


def test_huggingface_chunk_keeps_cached_and_reasoning_tokens() -> None:
    usage = _create_openai_chunk_from_huggingface_chunk(make_hf_chunk(content="", usage=_USAGE_WITH_DETAILS)).usage

    assert usage is not None
    assert usage.prompt_tokens_details is not None
    assert usage.prompt_tokens_details.cached_tokens == 4
    assert usage.completion_tokens_details is not None
    assert usage.completion_tokens_details.reasoning_tokens == 2
